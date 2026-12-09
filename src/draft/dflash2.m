#import "dflash2.h"

#include <math.h>
#include <string.h>

#import "../kernels/affine.h"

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
    kTabAppendRows = 64         /* preallocated append rope-table rows; larger tiles get a one-off table */
};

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
typedef struct { uint64_t pred_off, succ_off; uint32_t rows, rank, pad0, pad1; } df2_score_args;

static const float kEps = 1e-6f;
static const double kRopeTheta = 1e7;

static BOOL df2_fail(NSError **error, NSString *message) {
    if (error)
        *error = [NSError errorWithDomain:@"m1moe.dflash2" code:1 userInfo:@{NSLocalizedDescriptionKey : message}];
    return NO;
}

static BOOL native_matrix(q4_affine_view v, uint32_t rows, uint32_t cols, NSUInteger bufferBytes) {
    const q4_range planes[3] = {v.q, v.scale, v.bias};
    if (v.rows != rows || v.cols != cols || v.group != Q4_GROUP_SIZE || (v.bits != 4 && v.bits != 8)) return NO;
    for (int i = 0; i < 3; ++i)
        if (planes[i].offset > bufferBytes || planes[i].bytes > bufferBytes - planes[i].offset) return NO;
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

/* Draft-local FP32 tail-MMA lm_head (df2_head_mma_q4): same allowlist as the target's tail MMA (M4/M5 Pro, Apple9, the
 * 248320 x 2048 Q4 group-64 head); nil leaves the scalar head. */
static id<MTLComputePipelineState> df2_head_mma_pipeline(id<MTLDevice> device, id<MTLLibrary> library, q4_affine_view v) {
    if (v.bits != 4 || !q4_affine_tail_mma_shape(v) || ((v.scale.offset | v.bias.offset) & 1) ||
        (![device.name isEqualToString:@"Apple M4 Pro"] && ![device.name isEqualToString:@"Apple M5 Pro"])) return nil;
    if (@available(macOS 14.0, *)) {
        if (![device supportsFamily:MTLGPUFamilyApple9]) return nil;
        id<MTLFunction> f = [library newFunctionWithName:@"df2_head_mma_q4"];
        id<MTLComputePipelineState> p = f ? [device newComputePipelineStateWithFunction:f error:NULL] : nil;
        if (p && p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= Q4_AFFINE_MMA_THREADS) return p;
    }
    return nil;
}

static BOOL df2_encode_head_mma(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, id<MTLBuffer> weights,
                                q4_affine_view v, id<MTLBuffer> in, NSUInteger inOff, id<MTLBuffer> out, uint32_t tokens) {
    if (tokens < 4 || tokens > 8 || in.length < inOff + (NSUInteger)tokens * v.cols * sizeof(float) ||
        out.length < (NSUInteger)tokens * v.rows * sizeof(float)) return NO;
    const uint64_t offsets[] = {inOff, 0};
    [e setComputePipelineState:p];
    [e setBuffer:weights offset:0 atIndex:0];
    [e setBuffer:in offset:0 atIndex:1];
    [e setBuffer:out offset:0 atIndex:2];
    [e setBytes:&v length:sizeof v atIndex:3];
    [e setBytes:offsets length:sizeof offsets atIndex:4];
    [e setBytes:&tokens length:sizeof tokens atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(v.rows / Q4_AFFINE_MMA_ROWS, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(Q4_AFFINE_MMA_THREADS, 1, 1)];
    return YES;
}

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

@implementation Q4DFlash2 {
    id<MTLDevice> _device;
    id<MTLCommandQueue> _queue;
    dflash2_weights _w;
    BOOL _weightsOpen;
    unsigned _packedBits;
    BOOL _batchedHead;
    BOOL _floatMMAHead;
    id<MTLBuffer> _wbuf, _embedBuf, _lmBuf;
    q4_affine_view _embedView, _lmView;

    id<MTLComputePipelineState> _affine, _affineBatch, _pGemv, _pEmbed, _pRms, _pHead, _pRing, _pGather, _pConv, _pAttn, _pSilu,
        _pAdd, _pTopChunk, _pTopMerge, _pScores, _pWalk;
    id<MTLComputePipelineState> _lmHeadMMAFloat;

    /* context */
    id<MTLBuffer> _ringK, _ringV;
    /* inject chunk work */
    id<MTLBuffer> _feats, _fcOut, _hn, _kc, _vc;
    /* block pass work */
    id<MTLBuffer> _ids, _emb, _layerX, _nrm, _coefA, _coefM, _nconv, _qb, _kb, _vb, _ao, _op, _a2, _res, _gate6, _up6,
        _act, _dn, _f2, _final, _tabBlock, _tabAppend;
    /* selector */
    id<MTLBuffer> _logits, _partV, _partId, _candV, _candId, _gate, _score, _walk, _status;
    NSDictionary<NSString *, id<MTLBuffer>> *_debug;

    uint32_t _vocab, _length, _start;
    BOOL _haveContext, _broken, _fault;
    double _appendSeconds, _proposeSeconds;
    uint32_t _encodedPackedProjections, _encodedBatchedPackedProjections;
}

@synthesize vocabSize = _vocab, contextLength = _length, contextStart = _start;
@synthesize weightPayloadSHA256 = _weightPayloadSHA256;
@synthesize packedProjectionDispatches = _packedProjectionDispatches;
@synthesize batchedPackedProjectionDispatches = _batchedPackedProjectionDispatches;
@synthesize batchedHeadDispatches = _batchedHeadDispatches;
@synthesize floatMMAHead = _floatMMAHead;
@synthesize floatMMAHeadDispatches = _floatMMAHeadDispatches;
@synthesize totalProposeGPUSeconds = _totalProposeGPUSeconds;
@synthesize timedProposeCommandBuffers = _timedProposeCommandBuffers;

- (uint32_t)ringCapacity { return kRing; }
- (BOOL)floatMMAHeadAvailable { return _lmHeadMMAFloat != nil; }
- (double)lastAppendGPUSeconds { return _appendSeconds; }
- (double)lastProposeGPUSeconds { return _proposeSeconds; }
- (NSDictionary<NSString *, id<MTLBuffer>> *)debugBuffers { return _debug; }
- (NSUInteger)weightPayloadBytes { return (NSUInteger)_w.file_bytes; }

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
    _wbuf = dflash2_weights_newBuffer(&_w, device);
    if (!_wbuf) {
        df2_fail(error, @"DFlash2: Metal refused the memory-mapped weights buffer");
        return nil;
    }
    _wbuf.label = @"dflash2.weights";

    _affine = q4_affine_pipeline(device, library, error);
    if (!_affine) return nil;
    if (bits || batchedHead) {
        _affineBatch = q4_affine_batch_pipeline(device, library, error);
        if (!_affineBatch) return nil;
    }
    _floatMMAHead = YES; /* default FP32 MMA head where the pipeline exists: see dflash2.h */
    if (!batchedHead) _lmHeadMMAFloat = df2_head_mma_pipeline(device, library, lmHeadView); /* nil: scalar head */
    if (!bits) {
        _pGemv = df2_pipeline(device, library, @"df2_gemv", 128, error);
        if (!_pGemv) return nil;
    }
    struct { NSString *name; NSUInteger threads; __strong id<MTLComputePipelineState> *slot; } kernels[] = {
        {@"df2_embed", 256, &_pEmbed},       {@"df2_rms_rows", 256, &_pRms},
        {@"df2_head_norm_rope", 128, &_pHead}, {@"df2_ring_copy", 1, &_pRing},    {@"df2_gather_feats", 1, &_pGather},
        {@"df2_conv_mix", 1, &_pConv},       {@"df2_attention", 256, &_pAttn},    {@"df2_silu_mul", 1, &_pSilu},
        {@"df2_add", 1, &_pAdd},             {@"df2_topk_chunk", 256, &_pTopChunk}, {@"df2_topk_merge", 256, &_pTopMerge},
        {@"df2_scores", 128, &_pScores},     {@"df2_walk", 1, &_pWalk},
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
        {@"kc", (NSUInteger)kBlock * kKV * f, &_kc},
        {@"vc", (NSUInteger)kBlock * kKV * f, &_vc},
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
        {@"attn_conv", (NSUInteger)kBlock * kH * f, &_a2},
        {@"res", (NSUInteger)kBlock * kH * f, &_res},
        {@"gate6", (NSUInteger)kBlock * kFFN * f, &_gate6},
        {@"up6", (NSUInteger)kBlock * kFFN * f, &_up6},
        {@"act", (NSUInteger)kBlock * kFFN * f, &_act},
        {@"down", (NSUInteger)kBlock * kH * f, &_dn},
        {@"mlp_conv", (NSUInteger)kBlock * kH * f, &_f2},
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
    for (size_t i = 0; i < sizeof buffers / sizeof buffers[0]; ++i) {
        *buffers[i].slot = df2_buffer(device, buffers[i].bytes, [@"dflash2." stringByAppendingString:buffers[i].name], error);
        if (!*buffers[i].slot) return nil;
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
    _wbuf = nil;
    if (_weightsOpen) dflash2_weights_close(&_w);
}

- (BOOL)resetWithError:(NSError **)error {
    _length = _start = 0;
    _haveContext = NO;
    _broken = NO;
    memset(_ringK.contents, 0, _ringK.length);
    memset(_ringV.contents, 0, _ringV.length);
    return YES;
}

- (BOOL)usable:(NSError **)error {
    return !_broken || df2_fail(error, @"DFlash2: a previous call failed; resetWithError: first");
}

/* ------------------------------------------------------------------ encode helpers */

/* y[m, n] = W[n, :] . x[m, :]. Shapes are checked against the checkpoint tensor; a mismatch is a
 * programming error and fails the whole call. */
- (void)gemv:(id<MTLComputeCommandEncoder>)e
           w:(const dflash2_tensor *)t
           K:(uint32_t)K
           N:(uint32_t)N
           M:(uint32_t)M
           x:(id<MTLBuffer>)x xOff:(NSUInteger)xo xStride:(uint32_t)xs
           y:(id<MTLBuffer>)y yOff:(NSUInteger)yo yStride:(uint32_t)ys {
    if (t->rank != 2 || t->shape[0] != N || t->shape[1] != K || !M || M > kBlock ||
        t->affine.bits != _packedBits) {
        _fault = YES;
        return;
    }
    if (_packedBits) {
        /* All affine call sites start at a byte offset into contiguous FP32 rows, not a
         * different leading dimension. Nonzero xo (selector skips the anchor) is supported. */
        const q4_affine_view v = t->affine;
        if (v.rows != N || v.cols != K || xs != K || ys != N) {
            _fault = YES;
            return;
        }
        const BOOL tiled = M >= 4;
        const BOOL encoded = tiled
            ? q4_affine_encode_tile_f32(e, _affineBatch, _wbuf, v, x, xo, y, yo, M)
            : q4_affine_encode(e, _affine, _wbuf, v, x, xo, y, yo, M, Q4_DTYPE_F32, Q4_DTYPE_F32);
        if (!encoded) {
            _fault = YES;
            return;
        }
        ++_encodedPackedProjections;
        _encodedBatchedPackedProjections += tiled;
        return;
    }
    if (K % 256 || N % 16) {
        _fault = YES;
        return;
    }
    const df2_gemv_args a = {.w_off = t->file_offset, .K = K, .N = N, .M = M, .x_stride = xs, .y_stride = ys};
    df2_bind(e, _pGemv);
    df2_buf(e, _wbuf, 0, 0);
    df2_buf(e, x, xo, 1);
    df2_buf(e, y, yo, 2);
    [e setBytes:&a length:sizeof a atIndex:3];
    df2_groups(e, (N + 15) / 16, 1, 128);
}

- (void)rms:(id<MTLComputeCommandEncoder>)e w:(const dflash2_tensor *)t rows:(uint32_t)rows
         in:(id<MTLBuffer>)in inOff:(NSUInteger)io out:(id<MTLBuffer>)out outOff:(NSUInteger)oo {
    if (t->rank != 1 || t->shape[0] != kH) {
        _fault = YES;
        return;
    }
    const df2_rms_args a = {.w_off = t->file_offset, .width = kH, .in_stride = kH, .out_stride = kH, .eps = kEps};
    df2_bind(e, _pRms);
    df2_buf(e, in, io, 0);
    df2_buf(e, _wbuf, 0, 1);
    df2_buf(e, out, oo, 2);
    [e setBytes:&a length:sizeof a atIndex:3];
    df2_groups(e, rows, 1, 256);
}

- (void)headNorm:(id<MTLComputeCommandEncoder>)e w:(const dflash2_tensor *)t rows:(uint32_t)rows heads:(uint32_t)heads
              in:(id<MTLBuffer>)in out:(id<MTLBuffer>)out outOff:(NSUInteger)oo ringPos0:(uint32_t)ringPos0
            ring:(BOOL)ring tab:(id<MTLBuffer>)tab tabRow0:(uint32_t)tabRow0 {
    if (t->rank != 1 || t->shape[0] != 128) {
        _fault = YES;
        return;
    }
    const df2_head_args a = {.w_off = t->file_offset, .rows = rows, .heads = heads, .in_stride = heads * 128,
                             .out_stride = heads * 128, .ring_mod = ring ? kRing : 0, .ring_pos0 = ringPos0,
                             .tab_row0 = tabRow0, .eps = kEps};
    df2_bind(e, _pHead);
    df2_buf(e, in, 0, 0);
    df2_buf(e, _wbuf, 0, 1);
    df2_buf(e, tab, 0, 2);
    df2_buf(e, out, oo, 3);
    [e setBytes:&a length:sizeof a atIndex:4];
    df2_groups(e, (rows * heads + 3) / 4, 1, 128);
}

- (void)conv:(id<MTLComputeCommandEncoder>)e base:(const dflash2_tensor *)base side:(uint32_t)side
        rows:(uint32_t)rows x:(id<MTLBuffer>)x xOff:(NSUInteger)xo coef:(id<MTLBuffer>)coef out:(id<MTLBuffer>)out
      outOff:(NSUInteger)oo {
    if (base->rank != 3 || base->shape[0] != 2 || base->shape[1] != 2 || base->shape[2] != kH) {
        _fault = YES;
        return;
    }
    const df2_conv_args a = {.base_off = base->file_offset, .side = side, .rows = rows, .width = kH, .x_stride = kH,
                             .coef_stride = kCoef, .out_stride = kH};
    df2_bind(e, _pConv);
    df2_buf(e, x, xo, 0);
    df2_buf(e, coef, 0, 1);
    df2_buf(e, _wbuf, 0, 2);
    df2_buf(e, out, oo, 3);
    [e setBytes:&a length:sizeof a atIndex:4];
    df2_grid(e, _pConv, (NSUInteger)rows * kH);
}

- (void)add:(id<MTLComputeCommandEncoder>)e a:(id<MTLBuffer>)a aOff:(NSUInteger)ao b:(id<MTLBuffer>)b
       out:(id<MTLBuffer>)out outOff:(NSUInteger)oo count:(uint32_t)count {
    df2_bind(e, _pAdd);
    df2_buf(e, a, ao, 0);
    df2_buf(e, b, 0, 1);
    df2_buf(e, out, oo, 2);
    [e setBytes:&count length:sizeof count atIndex:3];
    df2_grid(e, _pAdd, count);
}

- (BOOL)run:(id<MTLCommandBuffer>)cmd seconds:(double *)seconds error:(NSError **)error {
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

- (BOOL)appendContext:(const q4_dflash2_target_taps *)taps
             appended:(uint32_t *)appended
                error:(NSError **)error {
    if (appended) *appended = 0;
    if (![self usable:error]) return NO;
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
    const uint32_t first = _haveContext ? _length : taps->firstToken;
    const uint32_t skip = _haveContext && taps->firstToken < _length ? MIN(_length - taps->firstToken, taps->tokenCount) : 0;
    const uint32_t rows = taps->tokenCount - skip;
    if (!rows) return YES; /* everything was already held */

    /* Every append waits for its command buffer, so the GPU never reads _tabAppend while the CPU refills it. */
    id<MTLBuffer> table = _tabAppend;
    if (rows > kTabAppendRows) {
        table = df2_buffer(_device, (NSUInteger)rows * 64 * 2 * sizeof(float), @"dflash2.rope_append", error);
        if (!table) return NO;
    }
    df2_rope_table(table.contents, first, rows);

    _fault = NO;
    _broken = YES; /* until this tile has fully landed */
    id<MTLCommandBuffer> cmd = [_queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    _encodedPackedProjections = _encodedBatchedPackedProjections = 0;
    for (uint32_t j0 = 0; j0 < rows; j0 += kBlock) {
        const uint32_t r = MIN((uint32_t)kBlock, rows - j0);
        const df2_gather_args g = {.rows = r, .width = kH, .row0 = skip + j0, .out_stride = kFeat};
        df2_bind(e, _pGather);
        for (uint32_t k = 0; k < Q4_DFLASH2_TAP_COUNT; ++k) df2_buf(e, taps->reads[k].buffer, taps->reads[k].offset, k);
        df2_buf(e, _feats, 0, 5);
        [e setBytes:&g length:sizeof g atIndex:6];
        df2_grid(e, _pGather, (NSUInteger)r * kFeat);
        [self gemv:e w:&_w.model.fc K:kFeat N:kH M:r x:_feats xOff:0 xStride:kFeat y:_fcOut yOff:0 yStride:kH];
        [self rms:e w:&_w.model.hidden_norm rows:r in:_fcOut inOff:0 out:_hn outOff:0];
        for (uint32_t l = 0; l < kLayers; ++l) {
            const dflash2_layer_weights *L = &_w.model.layer[l];
            const NSUInteger ringOff = (NSUInteger)l * kRing * kKV * sizeof(float);
            [self gemv:e w:&L->k_proj K:kH N:kKV M:r x:_hn xOff:0 xStride:kH y:_kc yOff:0 yStride:kKV];
            [self gemv:e w:&L->v_proj K:kH N:kKV M:r x:_hn xOff:0 xStride:kH y:_vc yOff:0 yStride:kKV];
            [self headNorm:e w:&L->k_norm rows:r heads:2 in:_kc out:_ringK outOff:ringOff ringPos0:first + j0 ring:YES
                       tab:table tabRow0:j0];
            const df2_ring_args a = {.rows = r, .width = kKV, .in_stride = kKV, .out_stride = kKV, .ring_mod = kRing,
                                     .ring_pos0 = first + j0};
            df2_bind(e, _pRing);
            df2_buf(e, _vc, 0, 0);
            df2_buf(e, _ringV, ringOff, 1);
            [e setBytes:&a length:sizeof a atIndex:2];
            df2_grid(e, _pRing, (NSUInteger)r * kKV);
        }
    }
    [e endEncoding];
    if (_fault) {
        [cmd commit];
        [cmd waitUntilCompleted];
        return df2_fail(error, @"DFlash2: internal tensor shape mismatch while encoding context");
    }
    if (![self run:cmd seconds:&_appendSeconds error:error]) return NO;
    _packedProjectionDispatches += _encodedPackedProjections;
    _batchedPackedProjectionDispatches += _encodedBatchedPackedProjections;
    _broken = NO;
    if (!_haveContext) {
        _haveContext = YES;
        _start = first;
    }
    _length = first + rows;
    if (appended) *appended = rows;
    return YES;
}

/* ------------------------------------------------------------------ block pass + selector */

- (BOOL)proposeAnchor:(uint32_t)anchor count:(uint32_t)n tokens:(uint32_t *)tokens error:(NSError **)error {
    if (![self usable:error]) return NO;
    if (!tokens || n < 1 || n > kProposals) return df2_fail(error, @"DFlash2: propose needs 1...7 proposals and an output");
    if (!_haveContext || !_length) return df2_fail(error, @"DFlash2: propose before any committed context");
    if (anchor >= _vocab) return df2_fail(error, [NSString stringWithFormat:@"DFlash2: anchor %u outside the vocabulary", anchor]);

    uint32_t *ids = _ids.contents;
    ids[0] = anchor;
    for (uint32_t i = 1; i < kBlock; ++i) ids[i] = DFLASH2_MASK_TOKEN_ID;
    memset(_status.contents, 0, _status.length);
    memset(_walk.contents, 0, _walk.length);
    df2_rope_table(_tabBlock.contents, _length, kBlock);

    _fault = NO;
    _encodedPackedProjections = _encodedBatchedPackedProjections = 0;
    _broken = YES;
    id<MTLCommandBuffer> cmd = [_queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];

    const NSUInteger rowBytes = (NSUInteger)kBlock * kH * sizeof(float);
    {
        const df2_embed_args a = {.width = kH, .vocab = _vocab};
        df2_bind(e, _pEmbed);
        df2_buf(e, _embedBuf, 0, 0);
        [e setBytes:&_embedView length:sizeof _embedView atIndex:1];
        df2_buf(e, _ids, 0, 2);
        [e setBytes:&a length:sizeof a atIndex:3];
        df2_buf(e, _emb, 0, 4);
        df2_groups(e, kBlock, 1, 256);
    }
    for (uint32_t l = 0; l < kLayers; ++l) {
        const dflash2_layer_weights *L = &_w.model.layer[l];
        id<MTLBuffer> xin = l ? _layerX : _emb;
        const NSUInteger xoff = l ? (NSUInteger)(l - 1) * rowBytes : 0;
        const NSUInteger ringOff = (NSUInteger)l * kRing * kKV * sizeof(float);

        [self rms:e w:&L->input_norm rows:kBlock in:xin inOff:xoff out:_nrm outOff:0];
        [self gemv:e w:&L->attn_conv_proj K:kH N:kCoef M:kBlock x:_nrm xOff:0 xStride:kH y:_coefA yOff:0 yStride:kCoef];
        [self conv:e base:&L->attn_conv_base side:0 rows:kBlock x:_nrm xOff:0 coef:_coefA out:_nconv outOff:0];
        [self gemv:e w:&L->q_proj K:kH N:kH M:kBlock x:_nconv xOff:0 xStride:kH y:_qb yOff:0 yStride:kH];
        [self gemv:e w:&L->k_proj K:kH N:kKV M:kBlock x:_nconv xOff:0 xStride:kH y:_kb yOff:0 yStride:kKV];
        [self gemv:e w:&L->v_proj K:kH N:kKV M:kBlock x:_nconv xOff:0 xStride:kH y:_vb yOff:0 yStride:kKV];
        [self headNorm:e w:&L->q_norm rows:kBlock heads:16 in:_qb out:_qb outOff:0 ringPos0:0 ring:NO tab:_tabBlock tabRow0:0];
        [self headNorm:e w:&L->k_norm rows:kBlock heads:2 in:_kb out:_kb outOff:0 ringPos0:0 ring:NO tab:_tabBlock tabRow0:0];
        {
            const df2_attn_args a = {.pos0 = _length, .ctx_start = _start, .ring_mod = kRing, .window = DFLASH2_WINDOW,
                                     .scale = 1.0f / sqrtf(128.0f)};
            df2_bind(e, _pAttn);
            df2_buf(e, _qb, 0, 0);
            df2_buf(e, _kb, 0, 1);
            df2_buf(e, _vb, 0, 2);
            df2_buf(e, _ringK, ringOff, 3);
            df2_buf(e, _ringV, ringOff, 4);
            df2_buf(e, _ao, 0, 5);
            [e setBytes:&a length:sizeof a atIndex:6];
            df2_groups(e, 16, kBlock, 256);
        }
        [self gemv:e w:&L->o_proj K:kH N:kH M:kBlock x:_ao xOff:0 xStride:kH y:_op yOff:0 yStride:kH];
        [self conv:e base:&L->attn_conv_base side:1 rows:kBlock x:_op xOff:0 coef:_coefA out:_a2 outOff:0];
        [self add:e a:xin aOff:xoff b:_a2 out:_res outOff:0 count:kBlock * kH];

        [self rms:e w:&L->post_attn_norm rows:kBlock in:_res inOff:0 out:_nrm outOff:0];
        [self gemv:e w:&L->mlp_conv_proj K:kH N:kCoef M:kBlock x:_nrm xOff:0 xStride:kH y:_coefM yOff:0 yStride:kCoef];
        [self conv:e base:&L->mlp_conv_base side:0 rows:kBlock x:_nrm xOff:0 coef:_coefM out:_nconv outOff:0];
        [self gemv:e w:&L->gate_proj K:kH N:kFFN M:kBlock x:_nconv xOff:0 xStride:kH y:_gate6 yOff:0 yStride:kFFN];
        [self gemv:e w:&L->up_proj K:kH N:kFFN M:kBlock x:_nconv xOff:0 xStride:kH y:_up6 yOff:0 yStride:kFFN];
        {
            const uint32_t count = kBlock * kFFN;
            df2_bind(e, _pSilu);
            df2_buf(e, _gate6, 0, 0);
            df2_buf(e, _up6, 0, 1);
            df2_buf(e, _act, 0, 2);
            [e setBytes:&count length:sizeof count atIndex:3];
            df2_grid(e, _pSilu, count);
        }
        [self gemv:e w:&L->down_proj K:kFFN N:kH M:kBlock x:_act xOff:0 xStride:kFFN y:_dn yOff:0 yStride:kH];
        [self conv:e base:&L->mlp_conv_base side:1 rows:kBlock x:_dn xOff:0 coef:_coefM out:_f2 outOff:0];
        [self add:e a:_res aOff:0 b:_f2 out:_layerX outOff:(NSUInteger)l * rowBytes count:kBlock * kH];
    }
    [self rms:e w:&_w.model.final_norm rows:kBlock in:_layerX inOff:(NSUInteger)(kLayers - 1) * rowBytes out:_final outOff:0];

    /* Selector: target lm_head over final rows 1...n, top 16, scores, greedy walk. */
    const NSUInteger hiddenBytes = (NSUInteger)kH * sizeof(float);
    const BOOL tiledHead = _batchedHead && n >= 4;
    const BOOL floatHead = !tiledHead && _floatMMAHead && _lmHeadMMAFloat && n >= 4;
    const BOOL headEncoded = floatHead
        ? df2_encode_head_mma(e, _lmHeadMMAFloat, _lmBuf, _lmView, _final, hiddenBytes, _logits, n)
        : tiledHead
        ? q4_affine_encode_tile_f32(e, _affineBatch, _lmBuf, _lmView, _final, hiddenBytes, _logits, 0, n)
        : q4_affine_encode(e, _affine, _lmBuf, _lmView, _final, hiddenBytes, _logits, 0, n, Q4_DTYPE_F32, Q4_DTYPE_F32);
    if (!headEncoded) {
        [e endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        return df2_fail(error, @"DFlash2: cannot encode the lm_head product");
    }
    const uint32_t chunks = (_vocab + kChunkLogits - 1) / kChunkLogits;
    {
        const df2_topk_args a = {.vocab = _vocab, .rows = n, .chunks = chunks};
        df2_bind(e, _pTopChunk);
        df2_buf(e, _logits, 0, 0);
        df2_buf(e, _partV, 0, 1);
        df2_buf(e, _partId, 0, 2);
        df2_buf(e, _status, 0, 3);
        [e setBytes:&a length:sizeof a atIndex:4];
        df2_groups(e, chunks, n, 256);
        df2_bind(e, _pTopMerge);
        df2_buf(e, _partV, 0, 0);
        df2_buf(e, _partId, 0, 1);
        df2_buf(e, _candV, 0, 2);
        df2_buf(e, _candId, 0, 3);
        [e setBytes:&a length:sizeof a atIndex:4];
        df2_groups(e, n, 1, 256);
    }
    [self gemv:e w:&_w.model.selector_hidden K:kH N:kRank M:n x:_final xOff:hiddenBytes xStride:kH y:_gate yOff:0 yStride:kRank];
    {
        const df2_score_args a = {.pred_off = _w.model.predecessor.file_offset, .succ_off = _w.model.successor.file_offset,
                                  .rows = n, .rank = kRank};
        df2_bind(e, _pScores);
        df2_buf(e, _wbuf, 0, 0);
        df2_buf(e, _candV, 0, 1);
        df2_buf(e, _candId, 0, 2);
        df2_buf(e, _gate, 0, 3);
        df2_buf(e, _ids, 0, 4);
        df2_buf(e, _score, 0, 5);
        [e setBytes:&a length:sizeof a atIndex:6];
        df2_groups(e, (NSUInteger)n * kTop * kTop / 4, 1, 128);
        df2_bind(e, _pWalk);
        df2_buf(e, _score, 0, 0);
        df2_buf(e, _candId, 0, 1);
        df2_buf(e, _walk, 0, 2);
        [e setBytes:&n length:sizeof n atIndex:3];
        df2_groups(e, 1, 1, 1);
    }
    [e endEncoding];
    if (_fault) {
        [cmd commit];
        [cmd waitUntilCompleted];
        return df2_fail(error, @"DFlash2: internal tensor shape mismatch while encoding the block pass");
    }
    if (![self run:cmd seconds:&_proposeSeconds error:error]) return NO;
    const uint32_t *status = _status.contents;
    if (status[0]) {
        _broken = YES;
        return df2_fail(error, [NSString stringWithFormat:@"DFlash2: %u non-finite logits", status[0]]);
    }
    const uint32_t *walk = _walk.contents;
    for (uint32_t i = 0; i < n; ++i) {
        if (walk[8 + i] >= _vocab) {
            _broken = YES;
            return df2_fail(error, @"DFlash2: selector produced an out-of-range token");
        }
        tokens[i] = walk[8 + i];
    }
    _packedProjectionDispatches += _encodedPackedProjections;
    _batchedPackedProjectionDispatches += _encodedBatchedPackedProjections;
    _batchedHeadDispatches += tiledHead;
    _floatMMAHeadDispatches += floatHead;
    if (isfinite(_proposeSeconds) && _proposeSeconds > 0) {
        _totalProposeGPUSeconds += _proposeSeconds;
        ++_timedProposeCommandBuffers;
    }
    _broken = NO;
    return YES;
}
@end
