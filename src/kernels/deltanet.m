#import "deltanet.h"
#import "affine.h"
#import "dense_affine.h"
#include <math.h>

// The first slots are the public trace stages; the rest are internal scratch.
enum { Convolved = Q4DeltaNetAfterNorm + 1, Gates, ScratchCount };
enum { ConvKernel, GateKernel, QKKernel, UpdateKernel, NormKernel, CaptureLogKernel, ReplayHistoryKernel, ReplayStateKernel,
       ConvWideKernel, UpdateStagedKernel, KernelCount };

static NSString *const kernel_names[KernelCount] = {@"deltanet_conv", @"deltanet_gates", @"deltanet_qk_l2",
    @"deltanet_update", @"deltanet_norm", @"deltanet_capture_prefix_log", @"deltanet_replay_history",
    @"deltanet_replay_state", @"deltanet_conv_wide", @"deltanet_update_staged"};
// The kernels that have a session-capture variant (function constant deltanet_capture = true).
static const unsigned capture_kernels[] = {ConvKernel, ConvWideKernel, UpdateKernel, UpdateStagedKernel};

// Every kernel is specialized on deltanet_capture; kernels that do not use it ignore the value.
static id<MTLFunction> kernel_function(id<MTLLibrary> library, unsigned kernel, bool capture) {
    MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
    [constants setConstantValue:&capture type:MTLDataTypeBool withName:@"deltanet_capture"];
    return [library newFunctionWithName:kernel_names[kernel] constantValues:constants error:NULL];
}

static _Thread_local __unsafe_unretained id<MTLBuffer> capture_buffer;
static _Thread_local NSUInteger capture_offset;
static _Thread_local uint32_t capture_keep;

void q4_deltanet_set_session_capture(id<MTLBuffer> buffer, NSUInteger offset, uint32_t keep) {
    capture_buffer = buffer;
    capture_offset = offset;
    capture_keep = keep;
}

static void bad_shape(NSError **error) {
    if (error) *error = [NSError errorWithDomain:@"m1moe.deltanet" code:1
                                        userInfo:@{NSLocalizedDescriptionKey: @"Invalid DeltaNet dimensions for this Metal device"}];
}

static BOOL span(id<MTLBuffer> b, uint64_t offset, uint64_t bytes) {
    return offset <= b.length && bytes <= b.length - offset;
}

static BOOL matrix(q4_deltanet_matrix m, id<MTLDevice> device, uint32_t rows, uint32_t cols) {
    return m.buffer.device == device && m.view.rows == rows && m.view.cols == cols;
}

static BOOL dense_bf16(q4_deltanet_raw raw, id<MTLDevice> device, uint32_t rank, const uint32_t *shape) {
    q4_tensor_view v = raw.view;
    if (raw.buffer.device != device || v.dtype != Q4_DTYPE_BF16 || v.rank != rank || (v.range.offset & 3)) return NO;
    uint64_t bytes = sizeof(q4_bf16_bits);
    for (uint32_t i = rank; i-- > 0;) {
        if (v.shape[i] != shape[i] || v.strides[i] != bytes || shape[i] > raw.buffer.length / bytes) return NO;
        bytes *= shape[i];
    }
    return v.range.bytes == bytes && span(raw.buffer, v.range.offset, bytes);
}

static void barrier(id<MTLComputeCommandEncoder> encoder) {
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void grid(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> p,
                 NSUInteger width, NSUInteger height) {
    [encoder dispatchThreads:MTLSizeMake(width, height, 1)
       threadsPerThreadgroup:MTLSizeMake(MIN(width, p.threadExecutionWidth), 1, 1)];
}

static void rows(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> p,
                 NSUInteger width, NSUInteger height) {
    [encoder dispatchThreadgroups:MTLSizeMake(width, height, 1)
            threadsPerThreadgroup:MTLSizeMake(p.threadExecutionWidth, 1, 1)];
}

static BOOL project(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> p,
                    id<MTLComputePipelineState> batch, id<MTLComputePipelineState> const __strong *dense,
                    q4_deltanet_matrix w, id<MTLBuffer> in, NSUInteger inOffset,
                    id<MTLBuffer> out, NSUInteger outOffset, uint32_t tokens) {
    const uint32_t bits = w.view.bits;
    id<MTLComputePipelineState> mma = dense && (bits == 4 || bits == 8) ? dense[bits == 8] : nil;
    if (mma && q4_affine_encode_dense_mma_f32(encoder, mma, w.buffer, w.view, in, inOffset, out, outOffset, tokens))
        return YES;
    return q4_affine_encode_batched(encoder, p, batch, w.buffer, w.view, in, inOffset, out, outOffset, tokens,
                                    Q4_DTYPE_F32, Q4_DTYPE_F32);
}

static BOOL weight_buffer(const q4_deltanet_weights *w, id<MTLBuffer> b) {
    return b == w->qkv.buffer || b == w->z.buffer || b == w->beta.buffer || b == w->alpha.buffer || b == w->out.buffer ||
           b == w->conv.buffer || b == w->a_log.buffer || b == w->dt_bias.buffer || b == w->norm.buffer;
}

@implementation Q4DeltaNet {
    id<MTLDevice> _device;
    id<MTLLibrary> _library;
    id<MTLComputePipelineState> _projector, _batchProjector, _kernels[KernelCount];
    id<MTLComputePipelineState> _denseProjectors[2];
    // Session-capture variants of capture_kernels, specialized on the first capturing encode; _captureLoaded is 1
    // once they are ready and -1 if they cannot match the dispatch geometry of the ordinary kernels.
    id<MTLComputePipelineState> _captureKernels[KernelCount];
    int _captureLoaded;
    q4_deltanet_shape _shape;
    uint32_t _channels, _valueWidth;
    NSUInteger _recurrentBytes;
}

- (instancetype)initWithDevice:(id<MTLDevice>)device library:(id<MTLLibrary>)library
                          shape:(q4_deltanet_shape)s error:(NSError **)error {
    self = [super init];
    if (!self) return nil;
    const uint64_t kw = (uint64_t)s.key_heads * s.key_dim, vw = (uint64_t)s.value_heads * s.value_dim;
    if (!device || library.device != device || !s.hidden || !kw || !vw || !s.conv_width ||
        !isfinite(s.rms_epsilon) || s.rms_epsilon <= 0 || s.value_heads % s.key_heads ||
        s.hidden % Q4_GROUP_SIZE || vw % Q4_GROUP_SIZE || kw > UINT32_MAX / 2 || vw > UINT32_MAX - 2 * kw) {
        bad_shape(error);
        return nil;
    }
    const uint64_t maxElements = device.maxBufferLength / sizeof(float);
    const uint64_t channels = 2 * kw + vw;
    const uint64_t r = (uint64_t)s.key_dim * vw, h = (uint64_t)(s.conv_width - 1) * channels;
    const uint64_t logElems = (s.conv_width > 1 ? 2 * channels : channels) + 2 * (uint64_t)s.value_heads;
    if (r > maxElements || h > maxElements - r || logElems > maxElements) {
        bad_shape(error);
        return nil;
    }
    _shape = s;
    _channels = (uint32_t)channels;
    _valueWidth = (uint32_t)vw;
    _recurrentBytes = r * sizeof(float);
    _stateBytes = (r + h) * sizeof(float);
    _prefixLogRowBytes = (NSUInteger)(logElems * sizeof(float));
    _device = device;
    _library = library;
    _projector = q4_affine_pipeline(device, library, error);
    if (!_projector) return nil;
    _batchProjector = q4_affine_batch_pipeline(device, library, error);
    if (!_batchProjector) return nil;
    _denseProjectors[0] = q4_affine_dense_mma_pipeline(device, library, 4);
    _denseProjectors[1] = q4_affine_dense_mma_pipeline(device, library, 8);
    for (unsigned i = 0; i < KernelCount; ++i) {
        id<MTLFunction> f = kernel_function(library, i, false);
        if (!f) {
            if (error) *error = [NSError errorWithDomain:@"m1moe.deltanet" code:2
                                                userInfo:@{NSLocalizedDescriptionKey: [@"Missing Metal function " stringByAppendingString:kernel_names[i]]}];
            return nil;
        }
        _kernels[i] = [device newComputePipelineStateWithFunction:f error:error];
        if (!_kernels[i]) return nil;
    }
    return self;
}

/* A capturing encode binds the capture variant in place of each ordinary kernel and keeps the ordinary grid and
 * threadgroup sizes, so each variant must have the same SIMD width and fit the ordinary threadgroups (at most 128
 * threads: the wide convolution and the staged update; the others use one SIMD group). */
- (BOOL)loadCaptureKernels {
    @synchronized (self) {
        if (_captureLoaded) return _captureLoaded > 0;
        _captureLoaded = -1;
        for (size_t n = 0; n < sizeof(capture_kernels) / sizeof(capture_kernels[0]); ++n) {
            const unsigned i = capture_kernels[n];
            id<MTLFunction> f = kernel_function(_library, i, true);
            id<MTLComputePipelineState> p = f ? [_device newComputePipelineStateWithFunction:f error:NULL] : nil;
            if (!p || p.threadExecutionWidth != _kernels[i].threadExecutionWidth ||
                p.maxTotalThreadsPerThreadgroup < MIN(_kernels[i].maxTotalThreadsPerThreadgroup, (NSUInteger)128)) return NO;
            _captureKernels[i] = p;
        }
        _captureLoaded = 1;
        return YES;
    }
}

- (NSUInteger)layoutForTokens:(q4_u32)tokens ranges:(q4_range *)ranges {
    const uint64_t heads = _shape.value_heads;
    const uint64_t widths[ScratchCount] = {
        [Q4DeltaNetQKV] = _channels, [Q4DeltaNetZ] = _valueWidth,
        [Q4DeltaNetBetaLogits] = heads, [Q4DeltaNetAlphaLogits] = heads,
        [Q4DeltaNetBeforeNorm] = _valueWidth, [Q4DeltaNetAfterNorm] = _valueWidth,
        [Convolved] = _channels, [Gates] = 2 * heads,
    };
    if (!tokens) return 0;
    const uint64_t limit = _device.maxBufferLength;
    uint64_t offset = 0;
    // QKV, beta and alpha logits are adjacent, so a wide call can produce them as one stacked product whose
    // rows hold channels + 2 * value_heads floats.
    static const unsigned order[ScratchCount] = {Q4DeltaNetQKV, Q4DeltaNetBetaLogits, Q4DeltaNetAlphaLogits, Q4DeltaNetZ,
                                                 Q4DeltaNetBeforeNorm, Q4DeltaNetAfterNorm, Convolved, Gates};
    for (unsigned n = 0; n < ScratchCount; ++n) {
        const unsigned i = order[n];
        const uint64_t rowBytes = widths[i] * sizeof(float);
        if (tokens > (limit - offset) / rowBytes) return 0;
        const uint64_t bytes = tokens * rowBytes;
        if (ranges) ranges[i] = (q4_range){offset, bytes};
        offset += bytes;
    }
    return offset;
}

- (NSUInteger)workspaceBytesForTokens:(q4_u32)tokens {
    return [self layoutForTokens:tokens ranges:NULL];
}

- (q4_range)workspaceRangeForStage:(Q4DeltaNetStage)stage tokens:(q4_u32)tokens {
    q4_range ranges[ScratchCount];
    return stage <= Q4DeltaNetAfterNorm && [self layoutForTokens:tokens ranges:ranges] ? ranges[stage] : (q4_range){0};
}

- (BOOL)encode:(id<MTLComputeCommandEncoder>)e weights:(const q4_deltanet_weights *)w
         input:(id<MTLBuffer>)input inputOffset:(NSUInteger)inputOffset
        output:(id<MTLBuffer>)output outputOffset:(NSUInteger)outputOffset
         state:(id<MTLBuffer>)state workspace:(id<MTLBuffer>)scratch tokens:(q4_u32)tokens {
    return [self encode:e weights:w input:input inputOffset:inputOffset output:output outputOffset:outputOffset
                  state:state workspace:scratch prefixLog:nil prefixOffset:0 tokens:tokens];
}

- (BOOL)encodeWide:(id<MTLCommandBuffer>)cb dense:(Q4DenseAffine *)dense weights:(const q4_deltanet_weights *)w
             input:(id<MTLBuffer>)input inputOffset:(NSUInteger)inputOffset
            output:(id<MTLBuffer>)output outputOffset:(NSUInteger)outputOffset
             state:(id<MTLBuffer>)state workspace:(id<MTLBuffer>)scratch tokens:(q4_u32)tokens {
    return cb && dense && [self encode:nil wide:cb dense:dense weights:w input:input inputOffset:inputOffset
                                output:output outputOffset:outputOffset state:state workspace:scratch
                             prefixLog:nil prefixOffset:0 externalZ:nil externalZOffset:0 beforeNorm:nil tokens:tokens];
}

- (BOOL)wideProjectsZ {
    const q4_deltanet_shape s = _shape;
    return s.key_dim == 128 && s.value_dim == 128 && s.conv_width - 1 <= Q4_DELTANET_CONV_TOKENS && s.value_heads % 2 == 0;
}

- (NSUInteger)wideZSlot { return 3; }

- (BOOL)encodeWideExpand:(id<MTLCommandBuffer>)cb dense:(Q4DenseAffine *)dense weights:(const q4_deltanet_weights *)w
                  zOnly:(BOOL)zOnly {
    if (!cb || !dense || !w || ![self wideProjectsZ]) return NO;
    const q4_dense_affine_source stacked[] = {{w->qkv.buffer, w->qkv.view}, {w->beta.buffer, w->beta.view},
                                              {w->alpha.buffer, w->alpha.view}, {w->z.buffer, w->z.view},
                                              {w->out.buffer, w->out.view}};
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!e) return NO;
    const NSUInteger zBit = (NSUInteger)1 << [self wideZSlot];
    const BOOL ok = [dense encodeExpand:e sources:stacked count:5 slotMask:zOnly ? zBit : ~zBit];
    [e endEncoding];
    return ok;
}

- (BOOL)encodeWide:(id<MTLCommandBuffer>)cb dense:(Q4DenseAffine *)dense weights:(const q4_deltanet_weights *)w
             input:(id<MTLBuffer>)input inputOffset:(NSUInteger)inputOffset
            output:(id<MTLBuffer>)output outputOffset:(NSUInteger)outputOffset
             state:(id<MTLBuffer>)state workspace:(id<MTLBuffer>)scratch tokens:(q4_u32)tokens
         externalZ:(id<MTLBuffer>)z zOffset:(NSUInteger)zOffset
        beforeNorm:(void (^)(id<MTLCommandBuffer>))beforeNorm {
    return cb && dense && z && beforeNorm && [self wideProjectsZ] && !(zOffset & 15) &&
           [self encode:nil wide:cb dense:dense weights:w input:input inputOffset:inputOffset
                 output:output outputOffset:outputOffset state:state workspace:scratch
              prefixLog:nil prefixOffset:0 externalZ:z externalZOffset:zOffset beforeNorm:beforeNorm tokens:tokens];
}

- (BOOL)encode:(id<MTLComputeCommandEncoder>)e weights:(const q4_deltanet_weights *)w
         input:(id<MTLBuffer>)input inputOffset:(NSUInteger)inputOffset
        output:(id<MTLBuffer>)output outputOffset:(NSUInteger)outputOffset
         state:(id<MTLBuffer>)state workspace:(id<MTLBuffer>)scratch
     prefixLog:(id<MTLBuffer>)prefixLog prefixOffset:(NSUInteger)prefixOffset tokens:(q4_u32)tokens {
    return [self encode:e wide:nil dense:nil weights:w input:input inputOffset:inputOffset
                 output:output outputOffset:outputOffset state:state workspace:scratch
              prefixLog:prefixLog prefixOffset:prefixOffset externalZ:nil externalZOffset:0 beforeNorm:nil tokens:tokens];
}

/* wide: the caller has no encoder open (e is nil); qkv, z and out run as GEMMs through gemm between
 * encoders opened here, and no encoder is left open on return. externalZ: the z product is not encoded; the
 * caller computed it elsewhere (the CPU) into [tokens, value_heads * value_dim] FP32 at that buffer and offset
 * after expanding the weights with -encodeWideExpand, and beforeNorm encodes whatever makes it visible (it runs
 * between two encoders, just before the first kernel that reads z). */
- (BOOL)encode:(id<MTLComputeCommandEncoder>)e wide:(id<MTLCommandBuffer>)wide dense:(Q4DenseAffine *)gemm
       weights:(const q4_deltanet_weights *)w
         input:(id<MTLBuffer>)input inputOffset:(NSUInteger)inputOffset
        output:(id<MTLBuffer>)output outputOffset:(NSUInteger)outputOffset
         state:(id<MTLBuffer>)state workspace:(id<MTLBuffer>)scratch
     prefixLog:(id<MTLBuffer>)prefixLog prefixOffset:(NSUInteger)prefixOffset
     externalZ:(id<MTLBuffer>)externalZ externalZOffset:(NSUInteger)externalZOffset
    beforeNorm:(void (^)(id<MTLCommandBuffer>))beforeNorm tokens:(q4_u32)tokens {
    q4_range r[ScratchCount];
    const NSUInteger scratchBytes = [self layoutForTokens:tokens ranges:r];
    const q4_deltanet_shape s = _shape;
    const uint64_t maxElements = _device.maxBufferLength / sizeof(float);
    const uint64_t elems = (uint64_t)tokens * s.hidden;
    if (!scratchBytes || !w || (!e && !wide) || elems > maxElements || ((inputOffset | outputOffset) & 3) ||
        input.device != _device || output.device != _device || state.device != _device || scratch.device != _device ||
        state == scratch || state == input || state == output || scratch == input || scratch == output ||
        !span(input, inputOffset, elems * sizeof(float)) || !span(output, outputOffset, elems * sizeof(float)) ||
        state.length < _stateBytes || scratch.length < scratchBytes ||
        !matrix(w->qkv, _device, _channels, s.hidden) || !matrix(w->z, _device, _valueWidth, s.hidden) ||
        !matrix(w->beta, _device, s.value_heads, s.hidden) || !matrix(w->alpha, _device, s.value_heads, s.hidden) ||
        !matrix(w->out, _device, s.hidden, _valueWidth) ||
        !dense_bf16(w->conv, _device, 3, (uint32_t[]){_channels, 1, s.conv_width}) ||
        !dense_bf16(w->a_log, _device, 1, &s.value_heads) || !dense_bf16(w->dt_bias, _device, 1, &s.value_heads) ||
        !dense_bf16(w->norm, _device, 1, &s.value_dim)) return NO;
    if (prefixLog) {
        if (tokens > Q4_DELTANET_PREFIX_MAX_TOKENS || prefixLog.device != _device ||
            prefixLog == state || prefixLog == scratch || prefixLog == input || prefixLog == output ||
            (prefixOffset & 3) || prefixOffset > prefixLog.length ||
            (tokens > 1 && tokens - 1 > (prefixLog.length - prefixOffset) / _prefixLogRowBytes)) return NO;
    } else if (prefixOffset) return NO;
    const BOOL capture = prefixLog && tokens > 1;
    // Session capture armed on this thread: the state after the first `keep` tokens of this call, stored by the
    // capture variants of the convolution and update kernels in the same dispatches.
    id<MTLBuffer> checkpoint = capture_buffer;
    const NSUInteger checkpointOffset = capture_offset;
    const uint32_t checkpointKeep = capture_keep;
    if (checkpoint) {
        if (checkpoint.device != _device || !checkpointKeep || checkpointKeep > tokens || (checkpointOffset & 3) ||
            !span(checkpoint, checkpointOffset, _stateBytes) || checkpoint == state || checkpoint == scratch ||
            checkpoint == input || checkpoint == output || checkpoint == prefixLog || checkpoint == externalZ ||
            weight_buffer(w, checkpoint) || ![self loadCaptureKernels]) return NO;
    } else if (checkpointOffset || checkpointKeep) return NO;
    // Width 1 has no history; the capture kernels won't dereference the history binding.
    const NSUInteger checkpointHistory = checkpointOffset + (s.conv_width > 1 ? _recurrentBytes : 0);

    id<MTLComputePipelineState> const __strong *dense =
        tokens >= 4 && tokens <= 8 && q4_affine_dense_mma_enabled() ? _denseProjectors : NULL;

    // Wide prefill with 128-wide heads does the convolution, history advance, gates and Q/K normalization in one launch.
    // It takes beta and alpha from the end of each qkv row: the qkv, beta and alpha weight rows are stacked in that
    // order and multiplied together.
    const BOOL fused = wide && [self wideProjectsZ];
    if (externalZ && !fused) return NO;
    const NSUInteger zSlot = fused ? 3 : 1, outSlot = fused ? 4 : 2;
    if (wide) {
        const q4_dense_affine_source stacked[] = {{w->qkv.buffer, w->qkv.view}, {w->beta.buffer, w->beta.view},
                                                  {w->alpha.buffer, w->alpha.view}, {w->z.buffer, w->z.view},
                                                  {w->out.buffer, w->out.view}};
        const q4_dense_affine_source separate[] = {{w->qkv.buffer, w->qkv.view}, {w->z.buffer, w->z.view},
                                                   {w->out.buffer, w->out.view}};
        BOOL ok = YES;
        if (!externalZ) {
            e = [wide computeCommandEncoder];
            if (!e) return NO;
            ok = fused ? [gemm encodeExpand:e sources:stacked count:5] :
                ([gemm encodeExpand:e sources:separate count:3] &&
                 project(e, _projector, _batchProjector, NULL, w->beta, input, inputOffset, scratch, r[Q4DeltaNetBetaLogits].offset, tokens) &&
                 project(e, _projector, _batchProjector, NULL, w->alpha, input, inputOffset, scratch, r[Q4DeltaNetAlphaLogits].offset, tokens));
            [e endEncoding];
        }
        if (!ok || ![gemm encodeMultiply:wide slot:0 count:(fused ? 3 : 1) input:input inputOffset:inputOffset
                                  output:scratch outputOffset:r[Q4DeltaNetQKV].offset tokens:tokens] ||
            (!externalZ && ![gemm encodeMultiply:wide slot:zSlot input:input inputOffset:inputOffset
                                          output:scratch outputOffset:r[Q4DeltaNetZ].offset tokens:tokens])) return NO;
        e = [wide computeCommandEncoder];
        if (!e) return NO;
    } else {
        if (!project(e, _projector, _batchProjector, dense, w->qkv, input, inputOffset, scratch, r[Q4DeltaNetQKV].offset, tokens) ||
            !project(e, _projector, _batchProjector, dense, w->z, input, inputOffset, scratch, r[Q4DeltaNetZ].offset, tokens) ||
            !project(e, _projector, _batchProjector, dense, w->beta, input, inputOffset, scratch, r[Q4DeltaNetBetaLogits].offset, tokens) ||
            !project(e, _projector, _batchProjector, dense, w->alpha, input, inputOffset, scratch, r[Q4DeltaNetAlphaLogits].offset, tokens)) return NO;
        barrier(e);
    }

    if (fused) {
        id<MTLComputePipelineState> conv = (checkpoint ? _captureKernels : _kernels)[ConvWideKernel];
        [e setComputePipelineState:conv];
        [e setBuffer:scratch offset:r[Q4DeltaNetQKV].offset atIndex:0];
        [e setBuffer:w->conv.buffer offset:w->conv.view.range.offset atIndex:1];
        // Width 1 has no history; the kernel won't dereference the binding.
        [e setBuffer:state offset:(s.conv_width > 1 ? _recurrentBytes : 0) atIndex:2];
        [e setBuffer:scratch offset:r[Convolved].offset atIndex:3];
        [e setBuffer:w->a_log.buffer offset:w->a_log.view.range.offset atIndex:4];
        [e setBuffer:w->dt_bias.buffer offset:w->dt_bias.view.range.offset atIndex:5];
        [e setBuffer:scratch offset:r[Gates].offset atIndex:6];
        [e setBytes:&s length:sizeof(s) atIndex:7];
        [e setBytes:&tokens length:sizeof(tokens) atIndex:8];
        if (checkpoint) {
            [e setBuffer:checkpoint offset:checkpointHistory atIndex:9];
            [e setBytes:&checkpointKeep length:sizeof(checkpointKeep) atIndex:10];
        }
        [e dispatchThreadgroups:MTLSizeMake(_channels / 128, (tokens + Q4_DELTANET_CONV_TOKENS - 1) / Q4_DELTANET_CONV_TOKENS, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier(e);
    } else {
        id<MTLComputePipelineState> conv = (checkpoint ? _captureKernels : _kernels)[ConvKernel];
        [e setComputePipelineState:conv];
        [e setBuffer:scratch offset:r[Q4DeltaNetQKV].offset atIndex:0];
        [e setBuffer:w->conv.buffer offset:w->conv.view.range.offset atIndex:1];
        // Width 1 has no history; the kernel won't dereference the binding.
        [e setBuffer:state offset:(s.conv_width > 1 ? _recurrentBytes : 0) atIndex:2];
        [e setBuffer:scratch offset:r[Convolved].offset atIndex:3];
        [e setBytes:&s length:sizeof(s) atIndex:4];
        [e setBytes:&tokens length:sizeof(tokens) atIndex:5];
        if (checkpoint) {
            [e setBuffer:checkpoint offset:checkpointHistory atIndex:6];
            [e setBytes:&checkpointKeep length:sizeof(checkpointKeep) atIndex:7];
        }
        grid(e, conv, _channels, 1);

        [e setComputePipelineState:_kernels[GateKernel]];
        [e setBuffer:scratch offset:r[Q4DeltaNetBetaLogits].offset atIndex:0];
        [e setBuffer:scratch offset:r[Q4DeltaNetAlphaLogits].offset atIndex:1];
        [e setBuffer:w->a_log.buffer offset:w->a_log.view.range.offset atIndex:2];
        [e setBuffer:w->dt_bias.buffer offset:w->dt_bias.view.range.offset atIndex:3];
        [e setBuffer:scratch offset:r[Gates].offset atIndex:4];
        [e setBytes:&s length:sizeof(s) atIndex:5];
        grid(e, _kernels[GateKernel], s.value_heads, tokens);
        barrier(e);

        [e setComputePipelineState:_kernels[QKKernel]];
        [e setBuffer:scratch offset:r[Convolved].offset atIndex:0];
        [e setBytes:&s length:sizeof(s) atIndex:1];
        rows(e, _kernels[QKKernel], 2 * s.key_heads, tokens);
        barrier(e);
    }

    // The fused path also stages the shared q and k rows of the update in threadgroup memory (one threadgroup per head)
    // and carries two columns per thread, so its grid is half as wide as the column count of the per-column kernels.
    id<MTLComputePipelineState> staged = _kernels[UpdateStagedKernel];
    const BOOL sharded = s.key_dim == 128 && s.value_dim % 4 == 0 && _kernels[UpdateKernel].threadExecutionWidth == 32;
    const BOOL useStaged = fused && sharded && s.value_dim == 128 && staged.threadExecutionWidth == 32 &&
                           staged.maxTotalThreadsPerThreadgroup >= Q4_DELTANET_UPDATE_THREADS;
    id<MTLComputePipelineState> update = (checkpoint ? _captureKernels : _kernels)[useStaged ? UpdateStagedKernel : UpdateKernel];
    [e setComputePipelineState:update];
    [e setBuffer:scratch offset:r[Convolved].offset atIndex:0];
    [e setBuffer:scratch offset:r[Gates].offset atIndex:1];
    [e setBuffer:state offset:0 atIndex:2];
    [e setBuffer:scratch offset:r[Q4DeltaNetBeforeNorm].offset atIndex:3];
    [e setBytes:&s length:sizeof(s) atIndex:4];
    [e setBytes:&tokens length:sizeof(tokens) atIndex:5];
    if (checkpoint) {
        [e setBuffer:checkpoint offset:checkpointOffset atIndex:6];
        [e setBytes:&checkpointKeep length:sizeof(checkpointKeep) atIndex:7];
    }
    if (useStaged) {
        [e dispatchThreads:MTLSizeMake((NSUInteger)s.value_dim * 4, s.value_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(Q4_DELTANET_UPDATE_THREADS, 1, 1)];
    } else {
        grid(e, update, (NSUInteger)s.value_dim * (sharded ? 8 : 1), s.value_heads);
    }
    if (capture) {
        const uint32_t capturedRows = tokens - 1;
        const NSUInteger rowElems = _prefixLogRowBytes / sizeof(float);
        id<MTLComputePipelineState> cap = _kernels[CaptureLogKernel];
        [e setComputePipelineState:cap];
        [e setBuffer:scratch offset:r[Q4DeltaNetQKV].offset atIndex:0];
        [e setBuffer:scratch offset:r[Convolved].offset atIndex:1];
        [e setBuffer:scratch offset:r[Gates].offset atIndex:2];
        [e setBuffer:prefixLog offset:prefixOffset atIndex:3];
        [e setBytes:&s length:sizeof(s) atIndex:4];
        [e setBytes:&capturedRows length:sizeof(capturedRows) atIndex:5];
        grid(e, cap, rowElems, capturedRows);
    }
    barrier(e);

    if (externalZ) {
        [e endEncoding];
        beforeNorm(wide);
        e = [wide computeCommandEncoder];
        if (!e) return NO;
    }
    [e setComputePipelineState:_kernels[NormKernel]];
    [e setBuffer:scratch offset:r[Q4DeltaNetBeforeNorm].offset atIndex:0];
    [e setBuffer:externalZ ?: scratch offset:externalZ ? externalZOffset : r[Q4DeltaNetZ].offset atIndex:1];
    [e setBuffer:w->norm.buffer offset:w->norm.view.range.offset atIndex:2];
    [e setBuffer:scratch offset:r[Q4DeltaNetAfterNorm].offset atIndex:3];
    [e setBytes:&s length:sizeof(s) atIndex:4];
    rows(e, _kernels[NormKernel], s.value_heads, tokens);
    barrier(e);

    if (wide) {
        [e endEncoding];
        return [gemm encodeMultiply:wide slot:outSlot input:scratch inputOffset:r[Q4DeltaNetAfterNorm].offset
                             output:output outputOffset:outputOffset tokens:tokens];
    }
    if (!project(e, _projector, _batchProjector, dense, w->out, scratch, r[Q4DeltaNetAfterNorm].offset, output, outputOffset, tokens)) return NO;
    barrier(e);
    return YES;
}

- (BOOL)encodeRestore:(id<MTLComputeCommandEncoder>)e
             snapshot:(id<MTLBuffer>)snapshot snapshotOffset:(NSUInteger)snapshotOffset
            prefixLog:(id<MTLBuffer>)prefixLog prefixOffset:(NSUInteger)prefixOffset
                state:(id<MTLBuffer>)state
                 keep:(q4_u32)keep {
    const q4_deltanet_shape s = _shape;
    if (!e || !snapshot || !prefixLog || !state || !keep || keep >= Q4_DELTANET_PREFIX_MAX_TOKENS ||
        snapshot.device != _device || prefixLog.device != _device || state.device != _device ||
        prefixLog == snapshot || prefixLog == state || (snapshot == state && snapshotOffset != 0) ||
        ((snapshotOffset | prefixOffset) & 3) ||
        !span(snapshot, snapshotOffset, _stateBytes) || state.length < _stateBytes ||
        !span(prefixLog, prefixOffset, (uint64_t)keep * _prefixLogRowBytes)) return NO;

    id<MTLComputePipelineState> replayState = _kernels[ReplayStateKernel];
    [e setComputePipelineState:replayState];
    [e setBuffer:snapshot offset:snapshotOffset atIndex:0];
    [e setBuffer:prefixLog offset:prefixOffset atIndex:1];
    [e setBuffer:state offset:0 atIndex:2];
    [e setBytes:&s length:sizeof(s) atIndex:3];
    [e setBytes:&keep length:sizeof(keep) atIndex:4];
    const BOOL sharded = s.key_dim == 128 && s.value_dim % 4 == 0 && replayState.threadExecutionWidth == 32;
    grid(e, replayState, (NSUInteger)s.value_dim * (sharded ? 8 : 1), s.value_heads);

    if (s.conv_width > 1) {
        id<MTLComputePipelineState> replayHist = _kernels[ReplayHistoryKernel];
        [e setComputePipelineState:replayHist];
        [e setBuffer:snapshot offset:snapshotOffset + _recurrentBytes atIndex:0];
        [e setBuffer:prefixLog offset:prefixOffset atIndex:1];
        [e setBuffer:state offset:_recurrentBytes atIndex:2];
        [e setBytes:&s length:sizeof(s) atIndex:3];
        [e setBytes:&keep length:sizeof(keep) atIndex:4];
        grid(e, replayHist, _channels, 1);
    }
    return YES;
}
@end
