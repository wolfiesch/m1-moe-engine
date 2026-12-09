#import "affine.h"

static _Thread_local BOOL batch_enabled = YES;
static _Thread_local BOOL dense_mma_enabled;
static _Thread_local const q4_affine_b1_scope *b1_scope;

BOOL q4_affine_set_batch_enabled(BOOL enabled) {
    const BOOL previous = batch_enabled;
    batch_enabled = enabled;
    return previous;
}

BOOL q4_affine_dense_mma_enabled(void) {
    return batch_enabled && dense_mma_enabled;
}

BOOL q4_affine_set_dense_mma_enabled(BOOL enabled) {
    const BOOL previous = dense_mma_enabled;
    dense_mma_enabled = enabled;
    return previous;
}

const q4_affine_b1_scope *q4_affine_set_b1_scope(const q4_affine_b1_scope *scope) {
    const q4_affine_b1_scope *previous = b1_scope;
    b1_scope = scope;
    return previous;
}

static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> lib, NSString *name, NSError **error) {
    id<MTLFunction> f = [lib newFunctionWithName:name];
    if (!f) {
        if (error) *error = [NSError errorWithDomain:@"m1moe.affine" code:1
                                           userInfo:@{NSLocalizedDescriptionKey:[@"Missing Metal function " stringByAppendingString:name]}];
        return nil;
    }
    return [device newComputePipelineStateWithFunction:f error:error];
}

id<MTLComputePipelineState> q4_affine_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, NSError **error) {
    return pipeline(device, lib, @"q4_affine_project", error);
}

id<MTLComputePipelineState> q4_affine_batch_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, NSError **error) {
    id<MTLComputePipelineState> p = pipeline(device, lib, @"q4_affine_project_tile", error);
    if (!p) return nil;
    if (p.maxTotalThreadsPerThreadgroup < Q4_AFFINE_BATCH_ROWS * p.threadExecutionWidth) {
        if (error) *error = [NSError errorWithDomain:@"m1moe.affine" code:2
                                           userInfo:@{NSLocalizedDescriptionKey:@"Metal affine tile cannot fit four SIMD-groups"}];
        return nil;
    }
    return p;
}

id<MTLComputePipelineState> q4_affine_b1_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, NSError **error) {
    id<MTLComputePipelineState> p = pipeline(device, lib, @"q4_affine_project_b1", error);
    if (!p) return nil;
    if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < Q4_AFFINE_B1_ROWS * p.threadExecutionWidth) {
        if (error) *error = [NSError errorWithDomain:@"m1moe.affine" code:3
                                           userInfo:@{NSLocalizedDescriptionKey:@"Metal affine B1 candidate requires four SIMD32 groups"}];
        return nil;
    }
    return p;
}

BOOL q4_affine_tail_mma_shape(q4_affine_view v) {
    return v.group == Q4_GROUP_SIZE &&
           ((v.bits == 4 && v.rows == 248320 && v.cols == 2048) ||
            (v.bits == 8 && v.rows == 8192 && v.cols == 256));
}

static BOOL mma_device(id<MTLDevice> device) {
    if (![device.name isEqualToString:@"Apple M4 Pro"] && ![device.name isEqualToString:@"Apple M5 Pro"]) return NO;
    if (@available(macOS 14.0, *)) return [device supportsFamily:MTLGPUFamilyApple9];
    return NO;
}

static BOOL mma_pipeline_shape(id<MTLComputePipelineState> p) {
    return p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= Q4_AFFINE_MMA_THREADS;
}

id<MTLComputePipelineState> q4_affine_tail_mma_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, q4_affine_view v) {
    if (!q4_affine_tail_mma_shape(v) || !mma_device(device)) return nil;
    id<MTLComputePipelineState> p = pipeline(device,lib,v.bits == 4 ? @"affine_mma_q4" : @"affine_mma_q8",NULL);
    return mma_pipeline_shape(p) ? p : nil;
}

static NSString *dense_mma_function(uint32_t bits) {
    switch (bits) {
        case 4: return @"affine_dense_mma_q4";
        case 8: return @"affine_dense_mma_q8";
        default: return nil;
    }
}

id<MTLComputePipelineState> q4_affine_dense_mma_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, uint32_t bits) {
    NSString *name = dense_mma_function(bits);
    if (!name || !mma_device(device) || lib.device != device) return nil;
    id<MTLFunction> f = [lib newFunctionWithName:name];
    if (!f) return nil;
    MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = f;
    desc.label = name;
    id<MTLComputePipelineState> p = [device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone
                                                                      reflection:NULL error:NULL];
    return mma_pipeline_shape(p) && p.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength ? p : nil;
}

static BOOL span(NSUInteger total, q4_range r, uint64_t required) {
    return r.bytes == required && r.offset <= total && required <= total - r.offset;
}
static NSUInteger width(uint32_t kind) {
    return kind == Q4_DTYPE_F32 ? 4 : (kind == Q4_DTYPE_F16 ? 2 : 0);
}
static BOOL activation(NSUInteger total, NSUInteger off, NSUInteger bytes, uint64_t elements) {
    return bytes && off % bytes == 0 && off <= total && elements <= (total - off) / bytes;
}
/* Native group-64 view whose three planes lie inside a buffer of `total` bytes. */
static BOOL view_valid(NSUInteger total, q4_affine_view v) {
    if (!v.rows || !v.cols || v.group != Q4_GROUP_SIZE || v.cols % Q4_GROUP_SIZE || (v.bits != 4 && v.bits != 8)) return NO;
    const uint64_t count = (uint64_t)v.rows * v.cols, sb = count / Q4_GROUP_SIZE * 2;
    return span(total, v.q, count / 8 * v.bits) && span(total, v.scale, sb) && span(total, v.bias, sb) &&
           !((v.scale.offset | v.bias.offset) & 1);
}
typedef enum { BaselineDispatch, BatchDispatch, B1Dispatch, TailMMADispatch, DenseMMADispatch } AffineDispatch;

static BOOL encode(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, AffineDispatch dispatch,
                   id<MTLBuffer> weights, q4_affine_view v,
                   id<MTLBuffer> input, NSUInteger inputOffset, id<MTLBuffer> output, NSUInteger outputOffset,
                   uint32_t tokens, uint32_t inputDtype, uint32_t outputDtype) {
    if (!enc || !p || !weights || !input || !output || !tokens || !view_valid(weights.length, v) ||
        !activation(input.length, inputOffset, width(inputDtype), (uint64_t)tokens * v.cols) ||
        !activation(output.length, outputOffset, width(outputDtype), (uint64_t)tokens * v.rows)) return NO;
    uint64_t offsets[] = {inputOffset, outputOffset}; uint32_t types[] = {inputDtype, outputDtype};
    [enc setComputePipelineState:p];
    [enc setBuffer:weights offset:0 atIndex:0]; [enc setBuffer:input offset:0 atIndex:1]; [enc setBuffer:output offset:0 atIndex:2];
    [enc setBytes:&v length:sizeof v atIndex:3]; [enc setBytes:offsets length:sizeof offsets atIndex:4];
    if (dispatch == BaselineDispatch || dispatch == BatchDispatch) [enc setBytes:types length:sizeof types atIndex:5];
    if (dispatch == BatchDispatch) {
        [enc setBytes:&tokens length:sizeof tokens atIndex:6];
        const NSUInteger rows = ((NSUInteger)v.rows + Q4_AFFINE_BATCH_ROWS - 1) / Q4_AFFINE_BATCH_ROWS;
        const NSUInteger tiles = ((NSUInteger)tokens + Q4_AFFINE_BATCH_TOKENS - 1) / Q4_AFFINE_BATCH_TOKENS;
        [enc dispatchThreadgroups:MTLSizeMake(rows, tiles, 1)
             threadsPerThreadgroup:MTLSizeMake(Q4_AFFINE_BATCH_ROWS * p.threadExecutionWidth, 1, 1)];
    } else if (dispatch == B1Dispatch) {
        const NSUInteger rows = ((NSUInteger)v.rows + Q4_AFFINE_B1_ROWS - 1) / Q4_AFFINE_B1_ROWS;
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(Q4_AFFINE_B1_ROWS * p.threadExecutionWidth, 1, 1)];
    } else if (dispatch == TailMMADispatch || dispatch == DenseMMADispatch) {
        [enc setBytes:&tokens length:sizeof tokens atIndex:5];
        const NSUInteger rows = dispatch == DenseMMADispatch
            ? ((NSUInteger)v.rows + Q4_AFFINE_MMA_ROWS - 1) / Q4_AFFINE_MMA_ROWS
            : v.rows / Q4_AFFINE_MMA_ROWS;
        [enc dispatchThreadgroups:MTLSizeMake(rows,1,1)
             threadsPerThreadgroup:MTLSizeMake(Q4_AFFINE_MMA_THREADS,1,1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(v.rows,tokens,1) threadsPerThreadgroup:MTLSizeMake(p.threadExecutionWidth,1,1)];
    }
    return YES;
}

BOOL q4_affine_encode(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                      id<MTLBuffer> weights, q4_affine_view v,
                      id<MTLBuffer> input, NSUInteger inputOffset, id<MTLBuffer> output, NSUInteger outputOffset,
                      uint32_t tokens, uint32_t inputDtype, uint32_t outputDtype) {
    return encode(enc, p, BaselineDispatch, weights, v, input, inputOffset, output, outputOffset, tokens, inputDtype, outputDtype);
}

BOOL q4_affine_encode_batched(id<MTLComputeCommandEncoder> enc,
                              id<MTLComputePipelineState> baseline, id<MTLComputePipelineState> batch,
                              id<MTLBuffer> weights, q4_affine_view v,
                              id<MTLBuffer> input, NSUInteger inputOffset, id<MTLBuffer> output, NSUInteger outputOffset,
                              uint32_t tokens, uint32_t inputDtype, uint32_t outputDtype) {
    if (tokens == 1 && b1_scope && inputDtype == Q4_DTYPE_F32 && outputDtype == Q4_DTYPE_F32) {
        if (baseline.threadExecutionWidth != b1_scope->pipeline.threadExecutionWidth ||
            !q4_affine_encode_b1_f32(enc, b1_scope->pipeline, weights, v, input, inputOffset, output, outputOffset)) return NO;
        if (b1_scope->dispatches) ++*b1_scope->dispatches;
        return YES;
    }
    const BOOL tiled = batch_enabled && tokens >= 4;
    if (tiled && (!baseline || !batch || batch.threadExecutionWidth != baseline.threadExecutionWidth)) return NO;
    return encode(enc, tiled ? batch : baseline, tiled ? BatchDispatch : BaselineDispatch, weights, v, input, inputOffset, output, outputOffset,
                  tokens, inputDtype, outputDtype);
}

BOOL q4_affine_encode_tile_f32(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> batch,
                               id<MTLBuffer> weights, q4_affine_view v,
                               id<MTLBuffer> input, NSUInteger inputOffset,
                               id<MTLBuffer> output, NSUInteger outputOffset, uint32_t tokens) {
    return tokens >= 4 && encode(enc, batch, BatchDispatch, weights, v, input, inputOffset,
                                 output, outputOffset, tokens, Q4_DTYPE_F32, Q4_DTYPE_F32);
}

BOOL q4_affine_encode_b1_f32(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                             id<MTLBuffer> weights, q4_affine_view v,
                             id<MTLBuffer> input, NSUInteger inputOffset,
                             id<MTLBuffer> output, NSUInteger outputOffset) {
    return encode(enc, p, B1Dispatch, weights, v, input, inputOffset, output, outputOffset,
                  1, Q4_DTYPE_F32, Q4_DTYPE_F32);
}

BOOL q4_affine_encode_tail_mma_f32(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                                   id<MTLBuffer> weights, q4_affine_view v,
                                   id<MTLBuffer> input, NSUInteger inputOffset,
                                   id<MTLBuffer> output, NSUInteger outputOffset, uint32_t tokens) {
    return tokens >= 4 && tokens <= 8 && q4_affine_tail_mma_shape(v) &&
           encode(enc,p,TailMMADispatch,weights,v,input,inputOffset,output,outputOffset,tokens,Q4_DTYPE_F32,Q4_DTYPE_F32);
}

BOOL q4_affine_encode_dense_mma_f32(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                                    id<MTLBuffer> weights, q4_affine_view v,
                                    id<MTLBuffer> input, NSUInteger inputOffset,
                                    id<MTLBuffer> output, NSUInteger outputOffset, uint32_t tokens) {
    if (tokens < 4 || tokens > 8 || !mma_pipeline_shape(p) || p.device != enc.device ||
        ![p.label isEqualToString:dense_mma_function(v.bits)]) return NO;
    return encode(enc,p,DenseMMADispatch,weights,v,input,inputOffset,output,outputOffset,tokens,Q4_DTYPE_F32,Q4_DTYPE_F32);
}

id<MTLComputePipelineState> q4_affine_gate_up_silu_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, NSError **error) {
    id<MTLComputePipelineState> p = pipeline(device, lib, @"q4_affine_project_gate_up_silu_tile", error);
    if (!p) return nil;
    if (p.maxTotalThreadsPerThreadgroup < Q4_AFFINE_BATCH_ROWS * p.threadExecutionWidth) {
        if (error) *error = [NSError errorWithDomain:@"m1moe.affine" code:4
                                           userInfo:@{NSLocalizedDescriptionKey:@"Metal affine gate/up/silu tile cannot fit four SIMD-groups"}];
        return nil;
    }
    return p;
}

BOOL q4_affine_encode_gate_up_silu_f32(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                                       id<MTLBuffer> weights, q4_affine_view gate, q4_affine_view up,
                                       id<MTLBuffer> input, NSUInteger inputOffset,
                                       id<MTLBuffer> output, NSUInteger outputOffset, uint32_t tokens) {
    if (!enc || !p || !weights || !input || !output || tokens < 4 ||
        !view_valid(weights.length, gate) || !view_valid(weights.length, up) ||
        gate.rows != up.rows || gate.cols != up.cols ||
        !activation(input.length, inputOffset, sizeof(float), (uint64_t)tokens * gate.cols) ||
        !activation(output.length, outputOffset, sizeof(float), (uint64_t)tokens * gate.rows)) return NO;
    const uint64_t offsets[] = {inputOffset, outputOffset};
    [enc setComputePipelineState:p];
    [enc setBuffer:weights offset:0 atIndex:0]; [enc setBuffer:input offset:0 atIndex:1]; [enc setBuffer:output offset:0 atIndex:2];
    [enc setBytes:&gate length:sizeof gate atIndex:3]; [enc setBytes:offsets length:sizeof offsets atIndex:4];
    [enc setBytes:&tokens length:sizeof tokens atIndex:5]; [enc setBytes:&up length:sizeof up atIndex:6];
    const NSUInteger rows = ((NSUInteger)gate.rows + Q4_AFFINE_BATCH_ROWS - 1) / Q4_AFFINE_BATCH_ROWS;
    const NSUInteger tiles = ((NSUInteger)tokens + Q4_AFFINE_BATCH_TOKENS - 1) / Q4_AFFINE_BATCH_TOKENS;
    [enc dispatchThreadgroups:MTLSizeMake(rows, tiles, 1)
         threadsPerThreadgroup:MTLSizeMake(Q4_AFFINE_BATCH_ROWS * p.threadExecutionWidth, 1, 1)];
    return YES;
}
