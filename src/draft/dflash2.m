#import "dflash2.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#import "../kernels/affine.h"
#include "df2_dag.h"

enum {
    kH = 2048,                  /* drafter and target hidden size */
    kKV = 256,                  /* kv heads * head dim */
    kFFN = 6144,
    kBlock = 8,                 /* anchor + 7 mask rows */
    kProposals = DFLASH2_PROPOSALS,
    kRing = DFLASH2_WINDOW,     /* ring slots; every layer keeps the last 2048 context positions */
    kRank = DFLASH2_SELECTOR_RANK,
    kTop = DFLASH2_SELECTOR_TOP_K,
    kChunkLogits = 2048,
    kFeat = DFLASH2_FEATURES,
    kCoef = DFLASH2_CONV_COEF_ROWS,
    kLayers = DFLASH2_LAYERS,
    kTabAppendRows = 64,        /* preallocated append rope-table rows; larger tiles get a one-off table */
    kFusedMaxRows = 64,         /* append rows that share a command buffer and dependency graph with a propose */
    kBarrierResources = 32      /* resources named by one barrier; more use a buffer-scope barrier */
};

_Static_assert(DF2_WALK_TOP == DFLASH2_SELECTOR_TOP_K, "host walk and selector disagree on the candidate count");

/* Mirror of the structs in dflash2.metal (same field order, same padding). */
typedef struct { uint64_t w_off; uint32_t K, N, M, x_stride, y_stride, pad0, pad1; } df2_gemv_args;
typedef struct { uint32_t width, vocab, pad0, pad1; } df2_embed_args;
typedef struct { uint64_t w_off; uint32_t width, in_stride, out_stride; float eps; uint32_t pad0, pad1, pad2; } df2_rms_args;
typedef struct {
    uint64_t w_off;
    uint32_t rows, heads, in_stride, out_stride, ring_mod, ring_pos0, tab_row0;
    float eps;
    uint32_t pad0, pad1, pad2;
} df2_head_args;
typedef struct { uint32_t rows, width, in_stride, out_stride, ring_mod, ring_pos0, pad0, pad1; } df2_ring_args;
typedef struct { uint32_t rows, width, row0, out_stride; } df2_gather_args;
typedef struct {
    uint64_t base_off;
    uint32_t side, rows, width, x_stride, coef_stride, out_stride, pad0, pad1;
} df2_conv_args;
typedef struct { uint32_t pos0, ctx_start, ring_mod, window; float scale; uint32_t pad0, pad1, pad2; } df2_attn_args;
typedef struct { uint32_t vocab, rows, chunks, pad; } df2_topk_args;

/* One dispatch of a pass: encodes itself on the encoder it is given. */
typedef void (^df2_emit)(id<MTLComputeCommandEncoder> e);

/* A validated append: rows [skip, skip + rows) of the tap tile land at positions [first, first + rows). */
typedef struct { uint32_t first, skip, rows; } df2_append_plan;

static const float kEps = 1e-6f;
static const double kRopeTheta = 1e7;

static BOOL df2_fail(NSError **error, NSString *message) {
    if (error)
        *error = [NSError errorWithDomain:@"m1moe.dflash2" code:1 userInfo:@{NSLocalizedDescriptionKey : message}];
    return NO;
}

/* Every plane holds exactly the [rows, cols] matrix and lies inside the buffer: the fast heads index the full
 * native shape without per-row bounds checks. */
static BOOL native_matrix(q4_affine_view v, uint32_t rows, uint32_t cols, NSUInteger bufferBytes) {
    if (v.rows != rows || v.cols != cols || v.group != Q4_GROUP_SIZE || (v.bits != 4 && v.bits != 8)) return NO;
    const uint64_t count = (uint64_t)rows * cols, sb = count / Q4_GROUP_SIZE * 2;
    const q4_range planes[3] = {v.q, v.scale, v.bias};
    const uint64_t need[3] = {count / 8 * v.bits, sb, sb};
    for (int i = 0; i < 3; ++i)
        if (planes[i].bytes != need[i] || planes[i].offset > bufferBytes || need[i] > bufferBytes - planes[i].offset)
            return NO;
    return YES;
}

static id<MTLComputePipelineState> df2_pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString *name,
                                                NSUInteger threads, NSError **error) {
    id<MTLFunction> f = [library newFunctionWithName:name];
    if (!f) {
        df2_fail(error, [NSString stringWithFormat:@"DFlash2: Metal library has no kernel %@", name]);
        return nil;
    }
    id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:f error:error];
    if (p && p.maxTotalThreadsPerThreadgroup < threads) {
        df2_fail(error, [NSString stringWithFormat:@"DFlash2: kernel %@ cannot run %lu threads per group", name,
                                                   (unsigned long)threads]);
        return nil;
    }
    return p;
}

/* Draft-local FP32 tail-MMA lm_head (df2_head_mma_q4 / df2_head_mma_q8): same allowlist as the target's tail MMA
 * (M4/M5 Pro, Apple9, the 248320 x 2048 Q4/Q8 group-64 head); nil leaves the scalar head. The Q4 kernels read codes
 * as uint2/uint4, so the code plane must start 16-byte aligned. */
static id<MTLComputePipelineState> df2_head_mma_pipeline(id<MTLDevice> device, id<MTLLibrary> library, q4_affine_view v) {
    if ((v.bits != 4 && v.bits != 8) || !q4_affine_tail_mma_shape(v) || ((v.scale.offset | v.bias.offset) & 1) ||
        (v.bits == 4 && (v.q.offset & 15)) ||
        (![device.name isEqualToString:@"Apple M4 Pro"] && ![device.name isEqualToString:@"Apple M5 Pro"])) return nil;
    if (@available(macOS 14.0, *)) {
        if (![device supportsFamily:MTLGPUFamilyApple9]) return nil;
        id<MTLFunction> f = [library newFunctionWithName:v.bits == 4 ? @"df2_head_mma_q4" : @"df2_head_mma_q8"];
        id<MTLComputePipelineState> p = f ? [device newComputePipelineStateWithFunction:f error:NULL] : nil;
        if (p && p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= Q4_AFFINE_MMA_THREADS) return p;
    }
    return nil;
}

/* Q4 head over 1 or 2 rows (df2_head_rows{1,2}_q4): built only beside the Q4 MMA head, whose gate it shares. From 3 rows
 * on, the MMA pass is as fast or faster on M5 Pro. */
enum { DF2_HEAD_ROWS_MAX = 2, DF2_HEAD_ROWS_THREADS = 128, DF2_HEAD_ROWS_PER_GROUP = 32 };

static id<MTLComputePipelineState> df2_head_rows_pipeline(id<MTLDevice> device, id<MTLLibrary> library, uint32_t tokens) {
    id<MTLFunction> f = [library newFunctionWithName:[NSString stringWithFormat:@"df2_head_rows%u_q4", tokens]];
    id<MTLComputePipelineState> p = f ? [device newComputePipelineStateWithFunction:f error:NULL] : nil;
    return p && p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= DF2_HEAD_ROWS_THREADS ? p : nil;
}

static BOOL df2_encode_head_mma(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, id<MTLBuffer> weights,
                                q4_affine_view v, id<MTLBuffer> in, NSUInteger inOff, id<MTLBuffer> out, uint32_t tokens) {
    if (tokens < 1 || tokens > 8 || in.length < inOff + (NSUInteger)tokens * v.cols * sizeof(float) ||
        out.length < (NSUInteger)tokens * v.rows * sizeof(float)) return NO;
    const uint64_t offsets[] = {inOff, 0};
    [e setComputePipelineState:p];
    [e setBuffer:weights offset:0 atIndex:0];
    [e setBuffer:in offset:0 atIndex:1];
    [e setBuffer:out offset:0 atIndex:2];
    [e setBytes:&v length:sizeof v atIndex:3];
    [e setBytes:offsets length:sizeof offsets atIndex:4];
    [e setBytes:&tokens length:sizeof tokens atIndex:5];
    const NSUInteger rowsPerTG = v.bits == 8 ? 32 : Q4_AFFINE_MMA_ROWS;
    [e dispatchThreadgroups:MTLSizeMake(v.rows / rowsPerTG, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(Q4_AFFINE_MMA_THREADS, 1, 1)];
    return YES;
}

/* tokens selects the pipeline: p must be df2_head_rows<tokens>_q4. Activations are read as float4. */
static BOOL df2_encode_head_rows(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, id<MTLBuffer> weights,
                                 q4_affine_view v, id<MTLBuffer> in, NSUInteger inOff, id<MTLBuffer> out, uint32_t tokens) {
    if ((tokens - 1u) >= DF2_HEAD_ROWS_MAX || (inOff & 15) || v.rows % DF2_HEAD_ROWS_PER_GROUP ||
        in.length < inOff + (NSUInteger)tokens * v.cols * sizeof(float) ||
        out.length < (NSUInteger)tokens * v.rows * sizeof(float)) return NO;
    const uint64_t offsets[] = {inOff, 0};
    [e setComputePipelineState:p];
    [e setBuffer:weights offset:0 atIndex:0];
    [e setBuffer:in offset:0 atIndex:1];
    [e setBuffer:out offset:0 atIndex:2];
    [e setBytes:&v length:sizeof v atIndex:3];
    [e setBytes:offsets length:sizeof offsets atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(v.rows / DF2_HEAD_ROWS_PER_GROUP, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(DF2_HEAD_ROWS_THREADS, 1, 1)];
    return YES;
}

/* Which lm_head kernel a propose of n rows runs; the dispatch counters key off the same selection. */
typedef enum { DF2_HEAD_SCALAR, DF2_HEAD_TILED, DF2_HEAD_FLOAT_MMA, DF2_HEAD_FLOAT_MMA_SMALL, DF2_HEAD_FLOAT_ROWS } df2_head_kind;

static id<MTLBuffer> df2_buffer(id<MTLDevice> device, NSUInteger bytes, NSString *label, NSError **error) {
    id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) {
        df2_fail(error, [NSString stringWithFormat:@"DFlash2: cannot allocate %@ (%lu bytes)", label, (unsigned long)bytes]);
        return nil;
    }
    b.label = label;
    return b;
}

/* tab[r * 64 + i] = (cos, sin)((position0 + r) * theta^(-2i/128)), computed in double and rounded once. */
static void df2_rope_table(float *tab, uint32_t position0, uint32_t rows) {
    for (uint32_t i = 0; i < 64; ++i) {
        const double inv = pow(kRopeTheta, -2.0 * (double)i / 128.0);
        for (uint32_t r = 0; r < rows; ++r) {
            const double angle = (double)(position0 + r) * inv;
            tab[((size_t)r * 64 + i) * 2 + 0] = (float)cos(angle);
            tab[((size_t)r * 64 + i) * 2 + 1] = (float)sin(angle);
        }
    }
}

static inline void df2_bind(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p) {
    [e setComputePipelineState:p];
}
static inline void df2_buf(id<MTLComputeCommandEncoder> e, id<MTLBuffer> b, NSUInteger offset, NSUInteger index) {
    [e setBuffer:b offset:offset atIndex:index];
}
static inline void df2_groups(id<MTLComputeCommandEncoder> e, NSUInteger x, NSUInteger y, NSUInteger threads) {
    [e dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}
static inline void df2_grid(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, NSUInteger count) {
    [e dispatchThreads:MTLSizeMake(count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)256, p.maxTotalThreadsPerThreadgroup), 1, 1)];
}

/* Declared byte ranges (see df2_dag.h). Buffers nothing in a pass writes are never declared. */
static inline df2_access df2_rd(id<MTLBuffer> b, NSUInteger lo, NSUInteger bytes) {
    return (df2_access){(__bridge const void *)b, lo, lo + bytes, 0};
}
static inline df2_access df2_wr(id<MTLBuffer> b, NSUInteger lo, NSUInteger bytes) {
    return (df2_access){(__bridge const void *)b, lo, lo + bytes, 1};
}
/* Ring rows pos0 ... pos0 + rows - 1 (rows <= kRing) of the plane at byte `base`; a wrapped span is two ranges. */
static uint32_t df2_ring_span(df2_access *out, id<MTLBuffer> b, NSUInteger base, uint32_t pos0, uint32_t rows) {
    const NSUInteger row = (NSUInteger)kKV * sizeof(float);
    const uint32_t slot = pos0 % kRing, head = MIN(rows, (uint32_t)kRing - slot);
    out[0] = df2_wr(b, base + slot * row, head * row);
    if (head == rows) return 1;
    out[1] = df2_wr(b, base, (NSUInteger)(rows - head) * row);
    return 2;
}

@implementation Q4DFlash2 {
    id<MTLDevice> _device;
    id<MTLCommandQueue> _queue;
    dflash2_weights _w;
    BOOL _weightsOpen;
    unsigned _packedBits;
    BOOL _batchedHead;
    BOOL _floatMMAHead;
    id<MTLBuffer> _wbuf, _embedBuf, _lmBuf;
    id<MTLBuffer> _wbufHead;
    uint64_t _wbufBase;
    NSUInteger _wiredWeightBytes, _workingBufferBytes;
    q4_affine_view _embedView, _lmView;

    id<MTLComputePipelineState> _affine, _affineBatch, _affineB1, _pGateUp, _pGemv, _pEmbed, _pRms, _pHead, _pRing, _pGather, _pConv,
        _pAttn, _pSilu, _pTopChunk, _pTopMerge;
    id<MTLComputePipelineState> _lmHeadMMAFloat;
    id<MTLComputePipelineState> _lmHeadRows[DF2_HEAD_ROWS_MAX]; /* [n - 1]: Q4 head over n = 1...3 rows */

    /* context */
    id<MTLBuffer> _ringK, _ringV;
    /* inject chunk work; _kc/_vc hold one [8][256] slice per layer so the ten K/V projections of a chunk are independent */
    id<MTLBuffer> _feats, _fcOut, _hn, _kc, _vc;
    /* block pass work */
    id<MTLBuffer> _ids, _emb, _layerX, _nrm, _coefA, _coefM, _nconv, _qb, _kb, _vb, _ao, _op, _res, _gate6, _up6,
        _act, _dn, _final, _tabBlock, _tabAppend;
    /* selector */
    id<MTLBuffer> _logits, _partV, _partId, _candV, _candId, _gate, _score, _walk, _status;
    NSDictionary<NSString *, id<MTLBuffer>> *_debug;

    /* pass recording: ops are collected with their declared accesses, then levelled and emitted */
    df2_dag *_dag;
    NSMutableArray<df2_emit> *_ops;
    BOOL _deferred;                         /* NO: emit immediately on _imm (serial, program order) */
    id<MTLComputeCommandEncoder> _imm;
    BOOL _concurrent, _fuseRequested;
    uint32_t _passDispatches, _passLevels, _passBarriers;
    uint64_t _totalPassDispatches, _totalPassLevels, _totalPassBarriers, _totalPasses;

    uint32_t _vocab, _length, _start;
    BOOL _haveContext, _broken, _fault;
    /* session prefix: one saved copy of both rings (K then V) and the context they held */
    id<MTLBuffer> _sessionRings;
    uint32_t _sessionLength, _sessionStart;
    double _appendSeconds, _proposeSeconds;
    uint32_t _encodedPackedProjections, _encodedBatchedPackedProjections, _encodedFused;
}

@synthesize vocabSize = _vocab, contextLength = _length, contextStart = _start;
@synthesize weightPayloadSHA256 = _weightPayloadSHA256;
@synthesize packedProjectionDispatches = _packedProjectionDispatches;
@synthesize batchedPackedProjectionDispatches = _batchedPackedProjectionDispatches;
@synthesize batchedHeadDispatches = _batchedHeadDispatches;
@synthesize floatMMAHead = _floatMMAHead;
@synthesize floatMMAHeadDispatches = _floatMMAHeadDispatches;
@synthesize fusedGateUpSiluDispatches = _fusedGateUpSiluDispatches;
@synthesize totalProposeGPUSeconds = _totalProposeGPUSeconds;
@synthesize timedProposeCommandBuffers = _timedProposeCommandBuffers;
@synthesize concurrentDispatch = _concurrent;

- (uint32_t)ringCapacity { return kRing; }
- (BOOL)floatMMAHeadAvailable { return _lmHeadMMAFloat != nil; }
- (uint32_t)maxFusedAppendRows { return kFusedMaxRows; }
- (uint32_t)lastPassDispatches { return _passDispatches; }
- (uint32_t)lastPassLevels { return _passLevels; }
- (uint32_t)lastPassBarriers { return _passBarriers; }
- (uint64_t)totalPassDispatches { return _totalPassDispatches; }
- (uint64_t)totalPassLevels { return _totalPassLevels; }
- (uint64_t)totalPassBarriers { return _totalPassBarriers; }
- (uint64_t)totalPasses { return _totalPasses; }
- (BOOL)fusedGateUp { return _packedBits && _fuseRequested; }
- (void)setFusedGateUp:(BOOL)fused { _fuseRequested = fused; }
- (df2_head_kind)headKindForRows:(uint32_t)n {
    if (_batchedHead && n >= 4) return DF2_HEAD_TILED;
    /* n < 4: the Q4 row kernel when built (n <= 2), else one MMA pass (the scalar head re-reads all 270 MB per row). */
    if (_floatMMAHead && _lmHeadMMAFloat && n <= DF2_HEAD_ROWS_MAX && _lmHeadRows[n - 1]) return DF2_HEAD_FLOAT_ROWS;
    if (_floatMMAHead && _lmHeadMMAFloat) return n >= 4 ? DF2_HEAD_FLOAT_MMA : DF2_HEAD_FLOAT_MMA_SMALL;
    return DF2_HEAD_SCALAR;
}
- (double)lastAppendGPUSeconds { return _appendSeconds; }
- (double)lastProposeGPUSeconds { return _proposeSeconds; }
- (NSDictionary<NSString *, id<MTLBuffer>> *)debugBuffers { return _debug; }
- (NSUInteger)weightPayloadBytes { return (NSUInteger)_w.file_bytes; }
- (NSUInteger)wiredWeightBytes { return _wiredWeightBytes; }
- (NSUInteger)metalAllocatedBytes { return _wiredWeightBytes + _workingBufferBytes; }

+ (NSUInteger)workingBufferBytes {
    const NSUInteger f = sizeof(float);
    const NSUInteger chunks = ((NSUInteger)DFLASH2_VOCAB + kChunkLogits - 1) / kChunkLogits;
    const NSUInteger sizes[] = {
        (NSUInteger)kLayers * kRing * kKV * f,
        (NSUInteger)kLayers * kRing * kKV * f,
        (NSUInteger)kBlock * kFeat * f,
        (NSUInteger)kBlock * kH * f,
        (NSUInteger)kBlock * kH * f,
        (NSUInteger)kLayers * kBlock * kKV * f,
        (NSUInteger)kLayers * kBlock * kKV * f,
        kBlock * sizeof(uint32_t),
        (NSUInteger)kBlock * kH * f,
        (NSUInteger)kLayers * kBlock * kH * f,
        (NSUInteger)kBlock * kH * f,
        (NSUInteger)kBlock * kCoef * f,
        (NSUInteger)kBlock * kCoef * f,
        (NSUInteger)kBlock * kH * f,
        (NSUInteger)kBlock * kH * f,
        (NSUInteger)kBlock * kKV * f,
        (NSUInteger)kBlock * kKV * f,
        (NSUInteger)kBlock * kH * f,
        (NSUInteger)kBlock * kH * f,
        (NSUInteger)kBlock * kH * f,
        (NSUInteger)kBlock * kFFN * f,
        (NSUInteger)kBlock * kFFN * f,
        (NSUInteger)kBlock * kFFN * f,
        (NSUInteger)kBlock * kH * f,
        (NSUInteger)kBlock * kH * f,
        (NSUInteger)kBlock * 64 * 2 * f,
        (NSUInteger)kTabAppendRows * 64 * 2 * f,
        (NSUInteger)kProposals * DFLASH2_VOCAB * f,
        (NSUInteger)kProposals * chunks * kTop * f,
        (NSUInteger)kProposals * chunks * kTop * sizeof(uint32_t),
        (NSUInteger)kProposals * kTop * f,
        (NSUInteger)kProposals * kTop * sizeof(uint32_t),
        (NSUInteger)kProposals * kRank * f,
        (NSUInteger)kProposals * kTop * kTop * f,
        16 * sizeof(uint32_t),
        4 * sizeof(uint32_t),
    };
    const NSUInteger page = (NSUInteger)getpagesize();
    NSUInteger total = 0;
    for (size_t i = 0; i < sizeof sizes / sizeof sizes[0]; ++i)
        total += (sizes[i] + page - 1) / page * page;
    return total;
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                         queue:(id<MTLCommandQueue>)queue
                       library:(id<MTLLibrary>)library
              weightsDirectory:(NSString *)weightsDirectory
                  verifySHA256:(BOOL)verifySHA256
                     embedding:(id<MTLBuffer>)embeddingBuffer
                     embedView:(q4_affine_view)embeddingView
                        lmHead:(id<MTLBuffer>)lmHeadBuffer
                    lmHeadView:(q4_affine_view)lmHeadView
                         error:(NSError **)error {
    return [self initWithDevice:device queue:queue library:library weightsDirectory:weightsDirectory
                   verifySHA256:verifySHA256 packedDirectory:nil bits:0 batchedHead:NO
                      embedding:embeddingBuffer embedView:embeddingView lmHead:lmHeadBuffer lmHeadView:lmHeadView
                          error:error];
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                         queue:(id<MTLCommandQueue>)queue
                       library:(id<MTLLibrary>)library
              weightsDirectory:(NSString *)weightsDirectory
                  verifySHA256:(BOOL)verifySHA256
               packedDirectory:(NSString *)packedDirectory
                          bits:(unsigned)bits
                   batchedHead:(BOOL)batchedHead
                     embedding:(id<MTLBuffer>)embeddingBuffer
                     embedView:(q4_affine_view)embeddingView
                        lmHead:(id<MTLBuffer>)lmHeadBuffer
                    lmHeadView:(q4_affine_view)lmHeadView
                         error:(NSError **)error {
    if (!(self = [super init])) return nil;
    if (!device || !queue || !library || !embeddingBuffer || !lmHeadBuffer || queue.device != device) {
        df2_fail(error, @"DFlash2: device, queue, library, embedding and lm_head are required");
        return nil;
    }
    if (packedDirectory ? (bits != 4 && bits != 8) : (!weightsDirectory || bits != 0)) {
        df2_fail(error, @"DFlash2: provide a packed directory with 4 or 8 bits, or a raw weights directory with 0 bits");
        return nil;
    }
    if (!native_matrix(embeddingView, DFLASH2_VOCAB, kH, embeddingBuffer.length) ||
        !native_matrix(lmHeadView, DFLASH2_VOCAB, kH, lmHeadBuffer.length)) {
        df2_fail(error, @"DFlash2: embedding and lm_head must be native group-64 Q4/Q8 [248320,2048] matrices inside their buffers");
        return nil;
    }
    _device = device;
    _queue = queue;
    _embedBuf = embeddingBuffer;
    _embedView = embeddingView;
    _lmBuf = lmHeadBuffer;
    _lmView = lmHeadView;
    _vocab = DFLASH2_VOCAB;
    _packedBits = bits;
    _batchedHead = batchedHead;
    _concurrent = YES;
    _fuseRequested = YES;
    _dag = calloc(1, sizeof *_dag);
    _ops = [NSMutableArray arrayWithCapacity:DF2_DAG_MAX_OPS];
    if (!_dag) {
        df2_fail(error, @"DFlash2: cannot allocate the dependency graph");
        return nil;
    }

    char msg[512] = "";
    const int load = packedDirectory
        ? dflash2_weights_open_packed(packedDirectory.fileSystemRepresentation, bits, &_w, msg, sizeof msg)
        : dflash2_weights_open(weightsDirectory.fileSystemRepresentation, verifySHA256 ? DFLASH2_OPEN_VERIFY_SHA256 : 0,
                               &_w, msg, sizeof msg);
    if (load) {
        df2_fail(error, [NSString stringWithFormat:@"DFlash2: cannot open weights: %s", msg]);
        return nil;
    }
    _weightsOpen = YES;
    if (_w.payload_sha256[0]) _weightPayloadSHA256 = @(_w.payload_sha256);
    id<MTLBuffer> wHead = nil, wTail = nil;
    uint64_t wBase = 0, wWired = 0;
    if (!dflash2_weights_newMetalBuffers(&_w, device, &wHead, &wTail, &wBase, &wWired)) {
        df2_fail(error, @"DFlash2: Metal refused the memory-mapped weights buffer");
        return nil;
    }
    _wbufHead = wHead;
    _wbuf = wTail;
    _wbufBase = wBase;
    _wiredWeightBytes = (NSUInteger)wWired;
    _wbuf.label = @"dflash2.weights";

    _affine = q4_affine_pipeline(device, library, error);
    if (!_affine) return nil;
    if (bits || batchedHead) {
        _affineBatch = q4_affine_batch_pipeline(device, library, error);
        if (!_affineBatch) return nil;
    }
    if (bits) _affineB1 = q4_affine_b1_pipeline(device, library, NULL); /* nil: M == 1 stays on the baseline kernel */
    _floatMMAHead = YES; /* default FP32 MMA head where the pipeline exists: see dflash2.h */
    if (!batchedHead) _lmHeadMMAFloat = df2_head_mma_pipeline(device, library, lmHeadView); /* nil: scalar head */
    if (_lmHeadMMAFloat && lmHeadView.bits == 4)
        for (uint32_t r = 1; r <= DF2_HEAD_ROWS_MAX; ++r) _lmHeadRows[r - 1] = df2_head_rows_pipeline(device, library, r);
    if (bits) {
        _pGateUp = q4_affine_gate_up_silu_pipeline(device, library, error);
        if (!_pGateUp) return nil;
    } else {
        _pGemv = df2_pipeline(device, library, @"df2_gemv", 128, error);
        if (!_pGemv) return nil;
    }
    struct { NSString *name; NSUInteger threads; __strong id<MTLComputePipelineState> *slot; } kernels[] = {
        {@"df2_embed", 256, &_pEmbed},       {@"df2_rms_rows", 256, &_pRms},
        {@"df2_head_norm_rope", 128, &_pHead}, {@"df2_ring_copy", 1, &_pRing},    {@"df2_gather_feats", 1, &_pGather},
        {@"df2_conv_mix", 1, &_pConv},       {@"df2_attention", 256, &_pAttn},    {@"df2_silu_mul", 1, &_pSilu},
        {@"df2_topk_chunk", 256, &_pTopChunk}, {@"df2_topk_merge", 256, &_pTopMerge},
    };
    for (size_t i = 0; i < sizeof kernels / sizeof kernels[0]; ++i) {
        *kernels[i].slot = df2_pipeline(device, library, kernels[i].name, kernels[i].threads, error);
        if (!*kernels[i].slot) return nil;
    }

    const NSUInteger f = sizeof(float);
    const NSUInteger chunks = (_vocab + kChunkLogits - 1) / kChunkLogits;
    struct { NSString *name; NSUInteger bytes; __strong id<MTLBuffer> *slot; } buffers[] = {
        {@"ring_k", (NSUInteger)kLayers * kRing * kKV * f, &_ringK},
        {@"ring_v", (NSUInteger)kLayers * kRing * kKV * f, &_ringV},
        {@"feats", (NSUInteger)kBlock * kFeat * f, &_feats},
        {@"fc_out", (NSUInteger)kBlock * kH * f, &_fcOut},
        {@"hn", (NSUInteger)kBlock * kH * f, &_hn},
        {@"kc", (NSUInteger)kLayers * kBlock * kKV * f, &_kc},
        {@"vc", (NSUInteger)kLayers * kBlock * kKV * f, &_vc},
        {@"ids", kBlock * sizeof(uint32_t), &_ids},
        {@"emb", (NSUInteger)kBlock * kH * f, &_emb},
        {@"layer_x", (NSUInteger)kLayers * kBlock * kH * f, &_layerX},
        {@"nrm", (NSUInteger)kBlock * kH * f, &_nrm},
        {@"coef_attn", (NSUInteger)kBlock * kCoef * f, &_coefA},
        {@"coef_mlp", (NSUInteger)kBlock * kCoef * f, &_coefM},
        {@"nconv", (NSUInteger)kBlock * kH * f, &_nconv},
        {@"q", (NSUInteger)kBlock * kH * f, &_qb},
        {@"k", (NSUInteger)kBlock * kKV * f, &_kb},
        {@"v", (NSUInteger)kBlock * kKV * f, &_vb},
        {@"attn_out", (NSUInteger)kBlock * kH * f, &_ao},
        {@"o_proj", (NSUInteger)kBlock * kH * f, &_op},
        {@"res", (NSUInteger)kBlock * kH * f, &_res},
        {@"gate6", (NSUInteger)kBlock * kFFN * f, &_gate6},
        {@"up6", (NSUInteger)kBlock * kFFN * f, &_up6},
        {@"act", (NSUInteger)kBlock * kFFN * f, &_act},
        {@"down", (NSUInteger)kBlock * kH * f, &_dn},
        {@"final", (NSUInteger)kBlock * kH * f, &_final},
        {@"rope_block", (NSUInteger)kBlock * 64 * 2 * f, &_tabBlock},
        {@"rope_append", (NSUInteger)kTabAppendRows * 64 * 2 * f, &_tabAppend},
        {@"logits", (NSUInteger)kProposals * _vocab * f, &_logits},
        {@"topk_part_v", (NSUInteger)kProposals * chunks * kTop * f, &_partV},
        {@"topk_part_id", (NSUInteger)kProposals * chunks * kTop * sizeof(uint32_t), &_partId},
        {@"cand_v", (NSUInteger)kProposals * kTop * f, &_candV},
        {@"cand_id", (NSUInteger)kProposals * kTop * sizeof(uint32_t), &_candId},
        {@"gate", (NSUInteger)kProposals * kRank * f, &_gate},
        {@"scores", (NSUInteger)kProposals * kTop * kTop * f, &_score},
        {@"walk", 16 * sizeof(uint32_t), &_walk},
        {@"status", 4 * sizeof(uint32_t), &_status},
    };
    const NSUInteger page = (NSUInteger)getpagesize();
    _workingBufferBytes = 0;
    for (size_t i = 0; i < sizeof buffers / sizeof buffers[0]; ++i) {
        *buffers[i].slot = df2_buffer(device, buffers[i].bytes, [@"dflash2." stringByAppendingString:buffers[i].name], error);
        if (!*buffers[i].slot) return nil;
        _workingBufferBytes += (buffers[i].bytes + page - 1) / page * page;
    }
    _debug = @{
        @"ring_k" : _ringK, @"ring_v" : _ringV, @"layer_x" : _layerX, @"final" : _final, @"logits" : _logits,
        @"cand_ids" : _candId, @"cand_logits" : _candV, @"gate" : _gate, @"scores" : _score, @"walk" : _walk,
        @"status" : _status, @"emb" : _emb, @"context_hidden" : _hn,
    };
    return [self resetWithError:error] ? self : nil;
}

- (instancetype)initWithDecoder:(Q4Decoder *)decoder
               weightsDirectory:(NSString *)weightsDirectory
                        library:(id<MTLLibrary>)library
                          error:(NSError **)error {
    return [self initWithDecoder:decoder weightsDirectory:weightsDirectory library:library
                 packedDirectory:nil bits:0 batchedHead:NO error:error];
}

- (instancetype)initWithDecoder:(Q4Decoder *)decoder
               weightsDirectory:(NSString *)weightsDirectory
                        library:(id<MTLLibrary>)library
                packedDirectory:(NSString *)packedDirectory
                           bits:(unsigned)bits
                    batchedHead:(BOOL)batchedHead
                          error:(NSError **)error {
    /* Embedding and lm_head are the exact matrices the decoder's edges bound and validated against
     * its own pack and resident buffer: nothing is re-resolved from an independent path. */
    id<MTLBuffer> embed = nil, lm = nil;
    q4_affine_view embedView = {0}, lmView = {0};
    Q4NativeEdges *edges = decoder.edges;
    if (!edges || ![edges embeddingBuffer:&embed view:&embedView] || ![edges lmHeadBuffer:&lm view:&lmView] || !embed || !lm) {
        df2_fail(error, @"DFlash2: the decoder exposes no native embedding / lm_head");
        return nil;
    }
    return [self initWithDevice:decoder.queue.device queue:decoder.queue library:library
               weightsDirectory:weightsDirectory verifySHA256:YES packedDirectory:packedDirectory bits:bits
                    batchedHead:batchedHead embedding:embed embedView:embedView lmHead:lm lmHeadView:lmView error:error];
}

- (void)dealloc {
    _wbufHead = nil;
    _wbuf = nil;
    if (_weightsOpen) dflash2_weights_close(&_w);
    free(_dag);
}

- (BOOL)resetWithError:(NSError **)error {
    [self discardSessionPrefix];
    [self clearContext];
    _broken = NO;
    return YES;
}

- (void)clearContext {
    _length = _start = 0;
    _haveContext = NO;
    memset(_ringK.contents, 0, _ringK.length);
    memset(_ringV.contents, 0, _ringV.length);
}

- (NSUInteger)sessionPrefixBytes { return 2 * (NSUInteger)kLayers * kRing * kKV * sizeof(float); }

- (void)discardSessionPrefix {
    _sessionRings = nil;
    _sessionLength = _sessionStart = 0;
}

/* Every pass waits for its command buffer, so no GPU work touches the shared rings between calls. */
- (BOOL)saveSessionPrefix:(uint32_t)length error:(NSError **)error {
    if (![self usable:error]) return NO;
    if (!_haveContext || length <= _start || length > _length ||
        (length < _length && _length - _start > kRing))
        return df2_fail(error, @"DFlash2: session prefix must still be present in the context ring");
    const NSUInteger ring = _ringK.length;
    if (_ringV.length != ring || 2 * ring != self.sessionPrefixBytes)
        return df2_fail(error, @"DFlash2: unexpected ring geometry for a session prefix");
    if (!_sessionRings) {
        _sessionRings = df2_buffer(_device, 2 * ring, @"dflash2.session_rings", error);
        if (!_sessionRings) return NO;
    }
    memcpy(_sessionRings.contents, _ringK.contents, ring);
    memcpy((uint8_t *)_sessionRings.contents + ring, _ringV.contents, ring);
    _sessionLength = length;
    _sessionStart = _start;
    return YES;
}

- (BOOL)rewindSessionPrefix:(uint32_t)length error:(NSError **)error {
    if (![self usable:error]) return NO;
    if (!_haveContext || length < _start || length > _length)
        return df2_fail(error, [NSString stringWithFormat:@"DFlash2: rewind to %u outside the context [%u, %u]",
                                                          length, _start, _length]);
    /* A propose at `length` reads [max(start, length - window + 1), length); a slot survives until position + ring. */
    const uint32_t needed = MAX(_start, length >= DFLASH2_WINDOW - 1 ? length - (DFLASH2_WINDOW - 1) : 0);
    const BOOL intact = (uint64_t)needed + kRing >= _length;
    const BOOL saved = _sessionRings && length == _sessionLength && _start == _sessionStart;
    if (!intact && !saved)
        return df2_fail(error, [NSString stringWithFormat:@"DFlash2: context below %u was overwritten in the ring", length]);
    if (_sessionRings && length < _sessionLength) [self discardSessionPrefix];
    if (length == _start) {
        [self clearContext];
        return YES;
    }
    if (!intact) {
        const NSUInteger ring = _ringK.length;
        memcpy(_ringK.contents, _sessionRings.contents, ring);
        memcpy(_ringV.contents, (const uint8_t *)_sessionRings.contents + ring, ring);
    }
    _length = length;
    return YES;
}

- (BOOL)usable:(NSError **)error {
    return !_broken || df2_fail(error, @"DFlash2: a previous call failed; resetWithError: first");
}

/* ------------------------------------------------------------------ op recording */

/* Adds one dispatch with the byte ranges it reads and writes. Deferred passes record it in program order; an
 * immediate pass (long append) encodes it at once. */
- (void)op:(const df2_access *)acc n:(uint32_t)n emit:(df2_emit)emit {
    if (!_deferred) {
        emit(_imm);
        return;
    }
    (void)df2_dag_add(_dag, acc, n);
    [_ops addObject:[emit copy]];
}


- (id<MTLBuffer>)weightBufferFor:(const dflash2_tensor *)t offset:(uint64_t *)offset {
    if (t->file_offset >= _wbufBase) {
        *offset = t->file_offset - _wbufBase;
        return _wbuf;
    }
    *offset = t->file_offset;
    return _wbufHead;
}

- (id<MTLBuffer>)affineBufferFor:(const dflash2_tensor *)t view:(q4_affine_view *)out {
    q4_affine_view v = t->affine;
    if (t->file_offset >= _wbufBase) {
        v.q.offset -= _wbufBase;
        v.scale.offset -= _wbufBase;
        v.bias.offset -= _wbufBase;
        *out = v;
        return _wbuf;
    }
    *out = v;
    return _wbufHead;
}
/* y[m, n] = W[n, :] . x[m, :]. Shapes are checked against the checkpoint tensor; a mismatch is a
 * programming error and fails the whole call. */
- (void)gemvW:(const dflash2_tensor *)t
            K:(uint32_t)K
            N:(uint32_t)N
            M:(uint32_t)M
            x:(id<MTLBuffer>)x xOff:(NSUInteger)xo xStride:(uint32_t)xs
            y:(id<MTLBuffer>)y yOff:(NSUInteger)yo yStride:(uint32_t)ys {
    /* All call sites read and write contiguous FP32 rows; nonzero xo (selector skips the anchor) is a byte offset. */
    if (t->rank != 2 || t->shape[0] != N || t->shape[1] != K || !M || M > kBlock ||
        t->affine.bits != _packedBits || xs != K || ys != N) {
        _fault = YES;
        return;
    }
    const df2_access acc[] = {df2_rd(x, xo, (NSUInteger)M * K * sizeof(float)),
                              df2_wr(y, yo, (NSUInteger)M * N * sizeof(float))};
    if (_packedBits) {
        q4_affine_view v = {0};
        id<MTLBuffer> wbuf = [self affineBufferFor:t view:&v];
        if (v.rows != N || v.cols != K || !wbuf) {
            _fault = YES;
            return;
        }
        const BOOL tiled = M >= 4;
        id<MTLComputePipelineState> pTile = _affineBatch, pBase = _affine, pB1 = M == 1 ? _affineB1 : nil;
        ++_encodedPackedProjections;
        _encodedBatchedPackedProjections += tiled;
        [self op:acc n:2 emit:^(id<MTLComputeCommandEncoder> e) {
            /* One row: the single-row kernel (same per-row FMA chain as the baseline). Two or three rows: the target's
             * small-batch selection, which honors its batch override. Four or more: the explicit tile. */
            BOOL encoded;
            if (pB1) encoded = q4_affine_encode_b1_f32(e, pB1, wbuf, v, x, xo, y, yo);
            else if (tiled) encoded = q4_affine_encode_tile_f32(e, pTile, wbuf, v, x, xo, y, yo, M);
            else encoded = q4_affine_encode_batched(e, pBase, pTile, wbuf, v, x, xo, y, yo, M, Q4_DTYPE_F32, Q4_DTYPE_F32);
            if (!encoded) self->_fault = YES;
        }];
        return;
    }
    if (K % 256 || N % 16) {
        _fault = YES;
        return;
    }
    uint64_t wOff = 0;
    id<MTLBuffer> wbuf = [self weightBufferFor:t offset:&wOff];
    const df2_gemv_args a = {.w_off = wOff, .K = K, .N = N, .M = M, .x_stride = xs, .y_stride = ys};
    id<MTLComputePipelineState> p = _pGemv;
    [self op:acc n:2 emit:^(id<MTLComputeCommandEncoder> e) {
        df2_bind(e, p);
        df2_buf(e, wbuf, 0, 0);
        df2_buf(e, x, xo, 1);
        df2_buf(e, y, yo, 2);
        [e setBytes:&a length:sizeof a atIndex:3];
        df2_groups(e, (N + 15) / 16, 1, 128);
    }];
}

/* act[m, n] = silu(gate[n, :] . x[m, :]) * (up[n, :] . x[m, :]), all M = 8 rows. Packed: one fused dispatch,
 * counted as the two projections it contains. BF16 raw or fusion off: two projections and the elementwise pass. */
- (void)gateUpSilu:(const dflash2_layer_weights *)L x:(id<MTLBuffer>)x {
    const NSUInteger actBytes = (NSUInteger)kBlock * kFFN * sizeof(float);
    if (!self.fusedGateUp) {
        [self gemvW:&L->gate_proj K:kH N:kFFN M:kBlock x:x xOff:0 xStride:kH y:_gate6 yOff:0 yStride:kFFN];
        [self gemvW:&L->up_proj K:kH N:kFFN M:kBlock x:x xOff:0 xStride:kH y:_up6 yOff:0 yStride:kFFN];
        const df2_access acc[] = {df2_rd(_gate6, 0, actBytes), df2_rd(_up6, 0, actBytes), df2_wr(_act, 0, actBytes)};
        const uint32_t count = kBlock * kFFN;
        id<MTLComputePipelineState> p = _pSilu;
        id<MTLBuffer> gate6 = _gate6, up6 = _up6, act = _act;
        [self op:acc n:3 emit:^(id<MTLComputeCommandEncoder> e) {
            df2_bind(e, p);
            df2_buf(e, gate6, 0, 0);
            df2_buf(e, up6, 0, 1);
            df2_buf(e, act, 0, 2);
            [e setBytes:&count length:sizeof count atIndex:3];
            df2_grid(e, p, count);
        }];
        return;
    }
    const dflash2_tensor *g = &L->gate_proj, *u = &L->up_proj;
    if (g->rank != 2 || g->shape[0] != kFFN || g->shape[1] != kH || g->affine.bits != _packedBits ||
        u->rank != 2 || u->shape[0] != kFFN || u->shape[1] != kH || u->affine.bits != _packedBits ||
        g->affine.rows != kFFN || g->affine.cols != kH || u->affine.rows != kFFN || u->affine.cols != kH) {
        _fault = YES;
        return;
    }
    q4_affine_view gv = {0}, uv = {0};
    id<MTLBuffer> gwbuf = [self affineBufferFor:g view:&gv];
    id<MTLBuffer> uwbuf = [self affineBufferFor:u view:&uv];
    if (!gwbuf || gwbuf != uwbuf) {
        _fault = YES;
        return;
    }
    const df2_access acc[] = {df2_rd(x, 0, (NSUInteger)kBlock * kH * sizeof(float)), df2_wr(_act, 0, actBytes)};
    id<MTLBuffer> wbuf = gwbuf, act = _act;
    id<MTLComputePipelineState> p = _pGateUp;
    _encodedPackedProjections += 2;
    _encodedBatchedPackedProjections += 2;
    ++_encodedFused;
    [self op:acc n:2 emit:^(id<MTLComputeCommandEncoder> e) {
        if (!q4_affine_encode_gate_up_silu_f32(e, p, wbuf, gv, uv, x, 0, act, 0, kBlock)) self->_fault = YES;
    }];
}

- (void)rmsW:(const dflash2_tensor *)t rows:(uint32_t)rows
          in:(id<MTLBuffer>)in inOff:(NSUInteger)io out:(id<MTLBuffer>)out outOff:(NSUInteger)oo {
    if (t->rank != 1 || t->shape[0] != kH) {
        _fault = YES;
        return;
    }
    const NSUInteger bytes = (NSUInteger)rows * kH * sizeof(float);
    const df2_access acc[] = {df2_rd(in, io, bytes), df2_wr(out, oo, bytes)};
    uint64_t wOff = 0;
    id<MTLBuffer> wbuf = [self weightBufferFor:t offset:&wOff];
    const df2_rms_args a = {.w_off = wOff, .width = kH, .in_stride = kH, .out_stride = kH, .eps = kEps};
    id<MTLComputePipelineState> p = _pRms;
    [self op:acc n:2 emit:^(id<MTLComputeCommandEncoder> e) {
        df2_bind(e, p);
        df2_buf(e, in, io, 0);
        df2_buf(e, wbuf, 0, 1);
        df2_buf(e, out, oo, 2);
        [e setBytes:&a length:sizeof a atIndex:3];
        df2_groups(e, rows, 1, 256);
    }];
}

/* Per-head RMS norm plus RoPE of `rows` rows of `heads` heads. ring: rows go to the K ring plane at `outBase`
 * (slot = position % ring); otherwise in place or into `out` at outBase. */
- (void)headNormW:(const dflash2_tensor *)t rows:(uint32_t)rows heads:(uint32_t)heads
               in:(id<MTLBuffer>)in inOff:(NSUInteger)io out:(id<MTLBuffer>)out outBase:(NSUInteger)ob
         ringPos0:(uint32_t)ringPos0 ring:(BOOL)ring tab:(id<MTLBuffer>)tab tabRow0:(uint32_t)tabRow0 {
    if (t->rank != 1 || t->shape[0] != 128) {
        _fault = YES;
        return;
    }
    const NSUInteger bytes = (NSUInteger)rows * heads * 128 * sizeof(float);
    df2_access acc[3] = {df2_rd(in, io, bytes)};
    uint32_t n = 1;
    if (ring) n += df2_ring_span(acc + 1, out, ob, ringPos0, rows);
    else acc[n++] = df2_wr(out, ob, bytes);
    uint64_t wOff = 0;
    id<MTLBuffer> wbuf = [self weightBufferFor:t offset:&wOff];
    const df2_head_args a = {.w_off = wOff, .rows = rows, .heads = heads, .in_stride = heads * 128,
                             .out_stride = heads * 128, .ring_mod = ring ? kRing : 0, .ring_pos0 = ringPos0,
                             .tab_row0 = tabRow0, .eps = kEps};
    id<MTLComputePipelineState> p = _pHead;
    [self op:acc n:n emit:^(id<MTLComputeCommandEncoder> e) {
        df2_bind(e, p);
        df2_buf(e, in, io, 0);
        df2_buf(e, wbuf, 0, 1);
        df2_buf(e, tab, 0, 2);
        df2_buf(e, out, ob, 3);
        [e setBytes:&a length:sizeof a atIndex:4];
        df2_groups(e, (rows * heads + 3) / 4, 1, 128);
    }];
}

- (void)convBase:(const dflash2_tensor *)base x:(id<MTLBuffer>)x coef:(id<MTLBuffer>)coef
        residual:(id<MTLBuffer>)res resOff:(NSUInteger)ro out:(id<MTLBuffer>)out outOff:(NSUInteger)oo {
    if (base->rank != 3 || base->shape[0] != 2 || base->shape[1] != 2 || base->shape[2] != kH) {
        _fault = YES;
        return;
    }
    const NSUInteger bytes = (NSUInteger)kBlock * kH * sizeof(float);
    df2_access acc[4] = {df2_rd(x, 0, bytes), df2_rd(coef, 0, (NSUInteger)kBlock * kCoef * sizeof(float)),
                         df2_wr(out, oo, bytes)};
    if (res) acc[3] = df2_rd(res, ro, bytes);
    uint64_t wOff = 0;
    id<MTLBuffer> wbuf = [self weightBufferFor:base offset:&wOff];
    const df2_conv_args a = {.base_off = wOff, .side = res != nil, .rows = kBlock, .width = kH, .x_stride = kH,
                             .coef_stride = kCoef, .out_stride = kH};
    id<MTLComputePipelineState> p = _pConv;
    [self op:acc n:res ? 4 : 3 emit:^(id<MTLComputeCommandEncoder> e) {
        df2_bind(e, p);
        df2_buf(e, x, 0, 0);
        df2_buf(e, coef, 0, 1);
        df2_buf(e, wbuf, 0, 2);
        df2_buf(e, out, oo, 3);
        [e setBytes:&a length:sizeof a atIndex:4];
        df2_buf(e, res ?: x, ro, 5);
        df2_grid(e, p, (NSUInteger)kBlock * kH);
    }];
}

/* ------------------------------------------------------------------ execution */

/* Emits the recorded ops. Concurrent: dependency levels in program-order-equivalent order, a barrier in front of each
 * level naming the resources it must see (df2_dag.h). Serial: program order on a serial encoder. */
- (void)emitOps:(id<MTLComputeCommandEncoder>)e concurrent:(BOOL)concurrent {
    _passDispatches = (uint32_t)_ops.count;
    _passBarriers = 0;
    if (!concurrent) {
        _passLevels = _passDispatches;
        for (df2_emit emit in _ops) emit(e);
    } else {
        df2_dag_finalize(_dag);
        _passLevels = _dag->n_levels;
        for (uint32_t level = 0; level < _dag->n_levels; ++level) {
            if (level) {
                const void *list[kBarrierResources];
                const uint32_t n = df2_dag_barrier(_dag, level, list, kBarrierResources);
                if (!n || n > kBarrierResources) {
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    id<MTLResource> resources[kBarrierResources];
                    for (uint32_t i = 0; i < n; ++i) resources[i] = (__bridge id<MTLResource>)list[i];
                    [e memoryBarrierWithResources:resources count:n];
                }
                ++_passBarriers;
            }
            for (uint32_t k = _dag->level_start[level]; k < _dag->level_start[level + 1]; ++k) _ops[_dag->order[k]](e);
        }
    }
    _totalPassDispatches += _passDispatches;
    _totalPassLevels += _passLevels;
    _totalPassBarriers += _passBarriers;
    ++_totalPasses;
}

- (BOOL)waitFor:(id<MTLCommandBuffer>)cmd seconds:(double *)seconds error:(NSError **)error {
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) {
        _broken = YES;
        return df2_fail(error, [NSString stringWithFormat:@"DFlash2: GPU command failed: %@",
                                                          cmd.error.localizedDescription ?: @"unknown"]);
    }
    if (seconds) *seconds = cmd.GPUEndTime - cmd.GPUStartTime;
    return YES;
}

/* ------------------------------------------------------------------ committed context */

/* Validates a tap tile against the committed context. Nothing changes. rows == 0: everything was already held. */
- (BOOL)planAppend:(const q4_dflash2_target_taps *)taps plan:(df2_append_plan *)plan error:(NSError **)error {
    if (!taps) return df2_fail(error, @"DFlash2: appendContext needs taps");
    if (taps->feature != Q4_DFLASH2_FEATURE_HC_MIXED_ATTN_READ)
        return df2_fail(error, @"DFlash2: tap feature is not the HC mixed attention read");
    if (!taps->committed) return df2_fail(error, @"DFlash2: tentative taps are not accepted as context");
    if (taps->hiddenSize != kH) return df2_fail(error, @"DFlash2: tap hidden size must be 2048");
    if (!taps->tokenCount) return df2_fail(error, @"DFlash2: tap tile is empty");
    if ((uint64_t)taps->firstToken + taps->tokenCount > UINT32_MAX - kBlock)
        return df2_fail(error, @"DFlash2: position overflow");
    for (uint32_t k = 0; k < Q4_DFLASH2_TAP_COUNT; ++k) {
        if (taps->layers[k] != (uint32_t)DFLASH2_TARGET_LAYER_IDS[k] + 1)
            return df2_fail(error, [NSString stringWithFormat:@"DFlash2: tap slot %u is layer %u, expected %d", k,
                                                              taps->layers[k], DFLASH2_TARGET_LAYER_IDS[k] + 1]);
        const hc_slice r = taps->reads[k];
        if (!r.buffer || r.buffer.device != _device ||
            r.buffer.length < r.offset + (NSUInteger)taps->tokenCount * kH * sizeof(float))
            return df2_fail(error, [NSString stringWithFormat:@"DFlash2: tap slot %u buffer is missing or too small", k]);
    }
    if (_haveContext && taps->firstToken > _length)
        return df2_fail(error, [NSString stringWithFormat:@"DFlash2: tap starts at %u but context ends at %u (gap)",
                                                          taps->firstToken, _length]);
    if (_haveContext && taps->firstToken < _start)
        return df2_fail(error, [NSString stringWithFormat:@"DFlash2: tap starts at %u before the context start %u",
                                                          taps->firstToken, _start]);
    plan->first = _haveContext ? _length : taps->firstToken;
    plan->skip = _haveContext && taps->firstToken < _length ? MIN(_length - taps->firstToken, taps->tokenCount) : 0;
    plan->rows = taps->tokenCount - plan->skip;
    return YES;
}

/* Records the K/V ring update of the tile in 8-row chunks. */
- (void)recordAppend:(const q4_dflash2_target_taps *)taps plan:(df2_append_plan)plan table:(id<MTLBuffer>)table {
    const NSUInteger kvSlice = (NSUInteger)kBlock * kKV * sizeof(float);
    for (uint32_t j0 = 0; j0 < plan.rows; j0 += kBlock) {
        const uint32_t r = MIN((uint32_t)kBlock, plan.rows - j0), pos0 = plan.first + j0;
        {
            const df2_gather_args g = {.rows = r, .width = kH, .row0 = plan.skip + j0, .out_stride = kFeat};
            const df2_access acc[] = {df2_wr(_feats, 0, (NSUInteger)r * kFeat * sizeof(float))};
            id<MTLBuffer> feats = _feats;
            id<MTLComputePipelineState> p = _pGather;
            [self op:acc n:1 emit:^(id<MTLComputeCommandEncoder> e) {
                df2_bind(e, p);
                for (uint32_t k = 0; k < Q4_DFLASH2_TAP_COUNT; ++k) df2_buf(e, taps->reads[k].buffer, taps->reads[k].offset, k);
                df2_buf(e, feats, 0, 5);
                [e setBytes:&g length:sizeof g atIndex:6];
                df2_grid(e, p, (NSUInteger)r * kFeat);
            }];
        }
        [self gemvW:&_w.model.fc K:kFeat N:kH M:r x:_feats xOff:0 xStride:kFeat y:_fcOut yOff:0 yStride:kH];
        [self rmsW:&_w.model.hidden_norm rows:r in:_fcOut inOff:0 out:_hn outOff:0];
        for (uint32_t l = 0; l < kLayers; ++l) {
            const dflash2_layer_weights *L = &_w.model.layer[l];
            const NSUInteger ringOff = (NSUInteger)l * kRing * kKV * sizeof(float), slice = l * kvSlice;
            [self gemvW:&L->k_proj K:kH N:kKV M:r x:_hn xOff:0 xStride:kH y:_kc yOff:slice yStride:kKV];
            [self gemvW:&L->v_proj K:kH N:kKV M:r x:_hn xOff:0 xStride:kH y:_vc yOff:slice yStride:kKV];
            [self headNormW:&L->k_norm rows:r heads:2 in:_kc inOff:slice out:_ringK outBase:ringOff ringPos0:pos0
                       ring:YES tab:table tabRow0:j0];
            df2_access acc[3] = {df2_rd(_vc, slice, (NSUInteger)r * kKV * sizeof(float))};
            const uint32_t n = 1 + df2_ring_span(acc + 1, _ringV, ringOff, pos0, r);
            const df2_ring_args a = {.rows = r, .width = kKV, .in_stride = kKV, .out_stride = kKV, .ring_mod = kRing,
                                     .ring_pos0 = pos0};
            id<MTLBuffer> vc = _vc, ringV = _ringV;
            id<MTLComputePipelineState> p = _pRing;
            [self op:acc n:n emit:^(id<MTLComputeCommandEncoder> e) {
                df2_bind(e, p);
                df2_buf(e, vc, slice, 0);
                df2_buf(e, ringV, ringOff, 1);
                [e setBytes:&a length:sizeof a atIndex:2];
                df2_grid(e, p, (NSUInteger)r * kKV);
            }];
        }
    }
}

/* ------------------------------------------------------------------ block pass + selector */

/* Records the 8-row block pass at position pos0 (context rows [ctxStart, pos0) are in the rings) and the selector
 * over the first n proposals. */
- (void)recordProposeCount:(uint32_t)n pos0:(uint32_t)pos0 ctxStart:(uint32_t)ctxStart {
    const NSUInteger rowBytes = (NSUInteger)kBlock * kH * sizeof(float);
    {
        const df2_embed_args a = {.width = kH, .vocab = _vocab};
        const df2_access acc[] = {df2_wr(_emb, 0, rowBytes)};
        id<MTLBuffer> embedBuf = _embedBuf, ids = _ids, emb = _emb;
        const q4_affine_view embedView = _embedView;
        id<MTLComputePipelineState> p = _pEmbed;
        [self op:acc n:1 emit:^(id<MTLComputeCommandEncoder> e) {
            df2_bind(e, p);
            df2_buf(e, embedBuf, 0, 0);
            [e setBytes:&embedView length:sizeof embedView atIndex:1];
            df2_buf(e, ids, 0, 2);
            [e setBytes:&a length:sizeof a atIndex:3];
            df2_buf(e, emb, 0, 4);
            df2_groups(e, kBlock, 1, 256);
        }];
    }
    for (uint32_t l = 0; l < kLayers; ++l) {
        const dflash2_layer_weights *L = &_w.model.layer[l];
        id<MTLBuffer> xin = l ? _layerX : _emb;
        const NSUInteger xoff = l ? (NSUInteger)(l - 1) * rowBytes : 0;
        const NSUInteger ringOff = (NSUInteger)l * kRing * kKV * sizeof(float);
        const NSUInteger kvBytes = (NSUInteger)kBlock * kKV * sizeof(float);

        [self rmsW:&L->input_norm rows:kBlock in:xin inOff:xoff out:_nrm outOff:0];
        [self gemvW:&L->attn_conv_proj K:kH N:kCoef M:kBlock x:_nrm xOff:0 xStride:kH y:_coefA yOff:0 yStride:kCoef];
        [self convBase:&L->attn_conv_base x:_nrm coef:_coefA residual:nil resOff:0 out:_nconv outOff:0];
        [self gemvW:&L->q_proj K:kH N:kH M:kBlock x:_nconv xOff:0 xStride:kH y:_qb yOff:0 yStride:kH];
        [self gemvW:&L->k_proj K:kH N:kKV M:kBlock x:_nconv xOff:0 xStride:kH y:_kb yOff:0 yStride:kKV];
        [self gemvW:&L->v_proj K:kH N:kKV M:kBlock x:_nconv xOff:0 xStride:kH y:_vb yOff:0 yStride:kKV];
        [self headNormW:&L->q_norm rows:kBlock heads:16 in:_qb inOff:0 out:_qb outBase:0 ringPos0:0 ring:NO tab:_tabBlock
                tabRow0:0];
        [self headNormW:&L->k_norm rows:kBlock heads:2 in:_kb inOff:0 out:_kb outBase:0 ringPos0:0 ring:NO tab:_tabBlock
                tabRow0:0];
        {
            const df2_attn_args a = {.pos0 = pos0, .ctx_start = ctxStart, .ring_mod = kRing, .window = DFLASH2_WINDOW,
                                     .scale = 1.0f / sqrtf(128.0f)};
            const NSUInteger plane = (NSUInteger)kRing * kKV * sizeof(float);
            const df2_access acc[] = {df2_rd(_qb, 0, rowBytes),      df2_rd(_kb, 0, kvBytes),
                                      df2_rd(_vb, 0, kvBytes),       df2_rd(_ringK, ringOff, plane),
                                      df2_rd(_ringV, ringOff, plane), df2_wr(_ao, 0, rowBytes)};
            id<MTLBuffer> qb = _qb, kb = _kb, vb = _vb, ringK = _ringK, ringV = _ringV, ao = _ao;
            id<MTLComputePipelineState> p = _pAttn;
            [self op:acc n:6 emit:^(id<MTLComputeCommandEncoder> e) {
                df2_bind(e, p);
                df2_buf(e, qb, 0, 0);
                df2_buf(e, kb, 0, 1);
                df2_buf(e, vb, 0, 2);
                df2_buf(e, ringK, ringOff, 3);
                df2_buf(e, ringV, ringOff, 4);
                df2_buf(e, ao, 0, 5);
                [e setBytes:&a length:sizeof a atIndex:6];
                df2_groups(e, 16, kBlock, 256);
            }];
        }
        [self gemvW:&L->o_proj K:kH N:kH M:kBlock x:_ao xOff:0 xStride:kH y:_op yOff:0 yStride:kH];
        [self convBase:&L->attn_conv_base x:_op coef:_coefA residual:xin resOff:xoff out:_res outOff:0];

        [self rmsW:&L->post_attn_norm rows:kBlock in:_res inOff:0 out:_nrm outOff:0];
        [self gemvW:&L->mlp_conv_proj K:kH N:kCoef M:kBlock x:_nrm xOff:0 xStride:kH y:_coefM yOff:0 yStride:kCoef];
        [self convBase:&L->mlp_conv_base x:_nrm coef:_coefM residual:nil resOff:0 out:_nconv outOff:0];
        [self gateUpSilu:L x:_nconv];
        [self gemvW:&L->down_proj K:kFFN N:kH M:kBlock x:_act xOff:0 xStride:kFFN y:_dn yOff:0 yStride:kH];
        [self convBase:&L->mlp_conv_base x:_dn coef:_coefM residual:_res resOff:0 out:_layerX outOff:(NSUInteger)l * rowBytes];
    }
    [self rmsW:&_w.model.final_norm rows:kBlock in:_layerX inOff:(NSUInteger)(kLayers - 1) * rowBytes out:_final outOff:0];

    /* Selector: target lm_head over final rows 1...n, top 16, scores. The greedy walk runs on the host. */
    const NSUInteger hiddenBytes = (NSUInteger)kH * sizeof(float);
    {
        const df2_access acc[] = {df2_rd(_final, hiddenBytes, (NSUInteger)n * kH * sizeof(float)),
                                  df2_wr(_logits, 0, (NSUInteger)n * _vocab * sizeof(float))};
        const df2_head_kind kind = [self headKindForRows:n];
        id<MTLBuffer> lmBuf = _lmBuf, final = _final, logits = _logits;
        const q4_affine_view lmView = _lmView;
        id<MTLComputePipelineState> pTile = _affineBatch, pBase = _affine, pFloat = _lmHeadMMAFloat;
        id<MTLComputePipelineState> pRows = n >= 1 && n <= DF2_HEAD_ROWS_MAX ? _lmHeadRows[n - 1] : nil;
        [self op:acc n:2 emit:^(id<MTLComputeCommandEncoder> e) {
            BOOL encoded;
            switch (kind) {
            case DF2_HEAD_FLOAT_ROWS:
                encoded = df2_encode_head_rows(e, pRows, lmBuf, lmView, final, hiddenBytes, logits, n);
                break;
            case DF2_HEAD_FLOAT_MMA:
            case DF2_HEAD_FLOAT_MMA_SMALL:
                encoded = df2_encode_head_mma(e, pFloat, lmBuf, lmView, final, hiddenBytes, logits, n);
                break;
            case DF2_HEAD_TILED:
                encoded = q4_affine_encode_tile_f32(e, pTile, lmBuf, lmView, final, hiddenBytes, logits, 0, n);
                break;
            default:
                encoded = q4_affine_encode(e, pBase, lmBuf, lmView, final, hiddenBytes, logits, 0, n, Q4_DTYPE_F32, Q4_DTYPE_F32);
                break;
            }
            if (!encoded) self->_fault = YES;
        }];
    }
    const uint32_t chunks = (_vocab + kChunkLogits - 1) / kChunkLogits;
    const NSUInteger partBytes = (NSUInteger)n * chunks * kTop * sizeof(float);
    const NSUInteger candBytes = (NSUInteger)n * kTop * sizeof(float);
    const df2_topk_args topk = {.vocab = _vocab, .rows = n, .chunks = chunks};
    {
        const df2_access acc[] = {df2_rd(_logits, 0, (NSUInteger)n * _vocab * sizeof(float)), df2_wr(_partV, 0, partBytes),
                                  df2_wr(_partId, 0, partBytes), df2_wr(_status, 0, 4 * sizeof(uint32_t))};
        id<MTLBuffer> logits = _logits, partV = _partV, partId = _partId, status = _status;
        id<MTLComputePipelineState> p = _pTopChunk;
        [self op:acc n:4 emit:^(id<MTLComputeCommandEncoder> e) {
            df2_bind(e, p);
            df2_buf(e, logits, 0, 0);
            df2_buf(e, partV, 0, 1);
            df2_buf(e, partId, 0, 2);
            df2_buf(e, status, 0, 3);
            [e setBytes:&topk length:sizeof topk atIndex:4];
            df2_groups(e, chunks, n, 256);
        }];
    }
    {
        const df2_access acc[] = {df2_rd(_partV, 0, partBytes), df2_rd(_partId, 0, partBytes),
                                  df2_wr(_candV, 0, candBytes), df2_wr(_candId, 0, candBytes)};
        id<MTLBuffer> partV = _partV, partId = _partId, candV = _candV, candId = _candId;
        id<MTLComputePipelineState> p = _pTopMerge;
        [self op:acc n:4 emit:^(id<MTLComputeCommandEncoder> e) {
            df2_bind(e, p);
            df2_buf(e, partV, 0, 0);
            df2_buf(e, partId, 0, 1);
            df2_buf(e, candV, 0, 2);
            df2_buf(e, candId, 0, 3);
            [e setBytes:&topk length:sizeof topk atIndex:4];
            df2_groups(e, n, 1, 256);
        }];
    }
    [self gemvW:&_w.model.selector_hidden K:kH N:kRank M:n x:_final xOff:hiddenBytes xStride:kH y:_gate yOff:0 yStride:kRank];
}

/* One command buffer for an optional context append and an optional propose. rows == 0 or !propose drops that half.
 * More than kFusedMaxRows append rows run as their own serial pass first. Arguments are already validated. */
- (BOOL)runTaps:(const q4_dflash2_target_taps *)taps plan:(df2_append_plan)plan
        propose:(BOOL)propose anchor:(uint32_t)anchor count:(uint32_t)n tokens:(uint32_t *)tokens
          error:(NSError **)error {
    if (propose && plan.rows > kFusedMaxRows) {
        if (![self runTaps:taps plan:plan propose:NO anchor:0 count:0 tokens:NULL error:error]) return NO;
        plan.rows = 0; /* held now; the propose pass starts from the extended context */
    }
    const uint32_t rows = plan.rows, first = plan.first;
    const uint32_t pos0 = rows ? first + rows : _length;
    const uint32_t ctxStart = _haveContext ? _start : first;
    const BOOL immediate = rows > kFusedMaxRows; /* only a standalone append */

    id<MTLBuffer> table = nil;
    if (rows) {
        /* Only the last ringful survives until the next attention read. Skip whole
         * blocks so the final projection has the same shape and rounding. Keep
         * first/rows above for the logical context, including the skipped prefix. */
        if (rows > kRing) {
            const uint32_t discard = (rows - kRing) / kBlock * kBlock;
            plan.first += discard;
            plan.skip += discard;
            plan.rows -= discard;
        }
        /* Every pass waits for its command buffer, so the GPU never reads _tabAppend while the CPU refills it. */
        table = _tabAppend;
        if (plan.rows > kTabAppendRows) {
            table = df2_buffer(_device, (NSUInteger)plan.rows * 64 * 2 * sizeof(float), @"dflash2.rope_append", error);
            if (!table) return NO;
        }
        df2_rope_table(table.contents, plan.first, plan.rows);
    }
    if (propose) {
        uint32_t *ids = _ids.contents;
        ids[0] = anchor;
        for (uint32_t i = 1; i < kBlock; ++i) ids[i] = DFLASH2_MASK_TOKEN_ID;
        memset(_status.contents, 0, _status.length);
        memset(_walk.contents, 0, _walk.length);
        df2_rope_table(_tabBlock.contents, pos0, kBlock);
    }

    _fault = NO;
    _encodedPackedProjections = _encodedBatchedPackedProjections = _encodedFused = 0;
    _broken = YES; /* until this pass has fully landed */
    _deferred = !immediate;
    df2_dag_reset(_dag);
    [_ops removeAllObjects];

    id<MTLCommandBuffer> cmd = nil;
    if (immediate) {
        cmd = [_queue commandBuffer];
        _imm = [cmd computeCommandEncoder];
    }
    if (rows) [self recordAppend:taps plan:plan table:table];
    if (propose) [self recordProposeCount:n pos0:pos0 ctxStart:ctxStart];
    if (immediate) {
        [_imm endEncoding];
        _imm = nil;
        _passDispatches = _passLevels = _passBarriers = 0;
    } else if (!_fault) {
        const BOOL concurrent = _concurrent && !_dag->overflow;
        cmd = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> e = concurrent ? [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                                    : [cmd computeCommandEncoder];
        [self emitOps:e concurrent:concurrent];
        [e endEncoding];
    }
    [_ops removeAllObjects];
    if (_fault) {
        if (cmd) {
            [cmd commit];
            [cmd waitUntilCompleted];
        }
        return df2_fail(error, propose ? @"DFlash2: internal tensor shape mismatch while encoding the block pass"
                                       : @"DFlash2: internal tensor shape mismatch while encoding context");
    }
    double seconds = 0;
    if (![self waitFor:cmd seconds:&seconds error:error]) return NO;

    if (rows) {
        if (!_haveContext) {
            _haveContext = YES;
            _start = first;
        }
        _length = first + rows;
    }
    if (!propose) {
        _appendSeconds = seconds;
        _packedProjectionDispatches += _encodedPackedProjections;
        _batchedPackedProjectionDispatches += _encodedBatchedPackedProjections;
        _broken = NO;
        return YES;
    }
    _proposeSeconds = seconds;
    if (rows) _appendSeconds = 0; /* the append ran inside the propose pass: its time is part of lastProposeGPUSeconds */

    /* Selector scores on CPU NEON over the mmap'd BF16 codebooks (keeping 242.5 MiB off Metal),
     * followed by the greedy walk; written to the debug buffers before any check so a failed call is inspectable. */
    {
        const uint16_t *pred = _w.model.predecessor.bf16;
        const uint16_t *succ = _w.model.successor.bf16;
        const float *candV = _candV.contents;
        const uint32_t *candId = _candId.contents;
        const float *gate = _gate.contents;
        float *score = _score.contents;
        float pg[kRank];
        for (uint32_t i = 0; i < n; ++i) {
            const float *gi = gate + (size_t)i * kRank;
            const float *cvi = candV + (size_t)i * kTop;
            const uint32_t *cidi = candId + (size_t)i * kTop;
            if (i == 0) {
                memset(score + kTop, 0, (size_t)(kTop - 1) * kTop * sizeof(float));
            }
            const uint32_t pCount = (i == 0) ? 1u : (uint32_t)kTop;
            for (uint32_t p = 0; p < pCount; ++p) {
                const uint32_t pid = (i == 0) ? anchor : candId[(size_t)(i - 1) * kTop + p];
                const BOOL pidOk = pid < _vocab;
                if (pidOk) {
                    const uint16_t *pr = pred + (size_t)pid * kRank;
#if defined(__aarch64__) || defined(__ARM_NEON)
                    for (uint32_t r = 0; r < kRank; r += 8) {
                        uint16x8_t u16 = vld1q_u16(pr + r);
                        float32x4_t p0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u16), 16));
                        float32x4_t p1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u16), 16));
                        vst1q_f32(pg + r, vmulq_f32(p0, vld1q_f32(gi + r)));
                        vst1q_f32(pg + r + 4, vmulq_f32(p1, vld1q_f32(gi + r + 4)));
                    }
#else
                    for (uint32_t r = 0; r < kRank; ++r) {
                        uint32_t bits = (uint32_t)pr[r] << 16;
                        float pf;
                        memcpy(&pf, &bits, sizeof pf);
                        pg[r] = pf * gi[r];
                    }
#endif
                }
                float *dst = score + ((size_t)i * kTop + p) * kTop;
                for (uint32_t c = 0; c < kTop; ++c) {
                    const uint32_t sid = cidi[c];
                    float s = 0.0f;
                    if (pidOk && sid < _vocab) {
                        const uint16_t *sr = succ + (size_t)sid * kRank;
#if defined(__aarch64__) || defined(__ARM_NEON)
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                        for (uint32_t r = 0; r < kRank; r += 16) {
                            uint16x8_t u0 = vld1q_u16(sr + r);
                            uint16x8_t u1 = vld1q_u16(sr + r + 8);
                            float32x4_t s0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16));
                            float32x4_t s1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u0), 16));
                            float32x4_t s2 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1), 16));
                            float32x4_t s3 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u1), 16));
                            a0 = vfmaq_f32(a0, vld1q_f32(pg + r), s0);
                            a1 = vfmaq_f32(a1, vld1q_f32(pg + r + 4), s1);
                            a2 = vfmaq_f32(a2, vld1q_f32(pg + r + 8), s2);
                            a3 = vfmaq_f32(a3, vld1q_f32(pg + r + 12), s3);
                        }
                        s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
                        for (uint32_t r = 0; r < kRank; ++r) {
                            uint32_t bits = (uint32_t)sr[r] << 16;
                            float sf;
                            memcpy(&sf, &bits, sizeof sf);
                            s = fmaf(pg[r], sf, s);
                        }
#endif
                    }
                    dst[c] = cvi[c] + s;
                }
            }
        }
    }
    uint32_t *walk = _walk.contents;
    q4_dflash2_greedy_walk(_score.contents, _candId.contents, n, walk);
    const uint32_t *status = _status.contents;
    if (status[0]) return df2_fail(error, [NSString stringWithFormat:@"DFlash2: %u non-finite logits", status[0]]);
    for (uint32_t i = 0; i < n; ++i)
        if (walk[8 + i] >= _vocab) return df2_fail(error, @"DFlash2: selector produced an out-of-range token");
    memcpy(tokens, walk + 8, n * sizeof(uint32_t));
    _packedProjectionDispatches += _encodedPackedProjections;
    _batchedPackedProjectionDispatches += _encodedBatchedPackedProjections;
    _fusedGateUpSiluDispatches += _encodedFused;
    const df2_head_kind head = [self headKindForRows:n];
    _batchedHeadDispatches += head == DF2_HEAD_TILED;
    _floatMMAHeadDispatches += head == DF2_HEAD_FLOAT_MMA;
    if (isfinite(_proposeSeconds) && _proposeSeconds > 0) {
        _totalProposeGPUSeconds += _proposeSeconds;
        ++_timedProposeCommandBuffers;
    }
    _broken = NO;
    return YES;
}

- (BOOL)checkProposeAnchor:(uint32_t)anchor count:(uint32_t)n tokens:(const uint32_t *)tokens needsContext:(BOOL)needs
                     error:(NSError **)error {
    if (!tokens || n < 1 || n > kProposals) return df2_fail(error, @"DFlash2: propose needs 1...7 proposals and an output");
    if (needs && (!_haveContext || !_length)) return df2_fail(error, @"DFlash2: propose before any committed context");
    if (anchor >= _vocab) return df2_fail(error, [NSString stringWithFormat:@"DFlash2: anchor %u outside the vocabulary", anchor]);
    return YES;
}

- (BOOL)appendContext:(const q4_dflash2_target_taps *)taps
             appended:(uint32_t *)appended
                error:(NSError **)error {
    if (appended) *appended = 0;
    if (![self usable:error]) return NO;
    df2_append_plan plan;
    if (![self planAppend:taps plan:&plan error:error]) return NO;
    if (!plan.rows) return YES; /* everything was already held */
    if (![self runTaps:taps plan:plan propose:NO anchor:0 count:0 tokens:NULL error:error]) return NO;
    if (appended) *appended = plan.rows;
    return YES;
}

- (BOOL)proposeAnchor:(uint32_t)anchor count:(uint32_t)n tokens:(uint32_t *)tokens error:(NSError **)error {
    if (![self usable:error]) return NO;
    if (![self checkProposeAnchor:anchor count:n tokens:tokens needsContext:YES error:error]) return NO;
    return [self runTaps:NULL plan:(df2_append_plan){0, 0, 0} propose:YES anchor:anchor count:n tokens:tokens error:error];
}

- (BOOL)appendContext:(const q4_dflash2_target_taps *)taps
             appended:(uint32_t *)appended
   thenProposeAnchor:(uint32_t)anchor
                count:(uint32_t)n
               tokens:(uint32_t *)tokens
                error:(NSError **)error {
    if (appended) *appended = 0;
    if (![self usable:error]) return NO;
    df2_append_plan plan;
    /* Both halves are validated before either changes anything. A held-only tile leaves the existing context. */
    if (![self planAppend:taps plan:&plan error:error]) return NO;
    if (![self checkProposeAnchor:anchor count:n tokens:tokens needsContext:NO error:error]) return NO;
    if (![self runTaps:taps plan:plan propose:YES anchor:anchor count:n tokens:tokens error:error]) return NO;
    if (appended) *appended = plan.rows;
    return YES;
}
@end
