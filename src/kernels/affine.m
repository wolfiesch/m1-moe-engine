#import "affine.h"

static _Thread_local BOOL batch_enabled = YES;

BOOL q4_affine_set_batch_enabled(BOOL enabled) {
    const BOOL previous = batch_enabled;
    batch_enabled = enabled;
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

static BOOL span(NSUInteger total, q4_range r, uint64_t required) {
    return r.bytes == required && r.offset <= total && required <= total - r.offset;
}
static NSUInteger width(uint32_t kind) {
    return kind == Q4_DTYPE_F32 ? 4 : (kind == Q4_DTYPE_F16 ? 2 : 0);
}
static BOOL activation(NSUInteger total, NSUInteger off, NSUInteger bytes, uint64_t elements) {
    return bytes && off % bytes == 0 && off <= total && elements <= (total - off) / bytes;
}
static BOOL encode(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, BOOL tiled,
                   id<MTLBuffer> weights, q4_affine_view v,
                   id<MTLBuffer> input, NSUInteger inputOffset, id<MTLBuffer> output, NSUInteger outputOffset,
                   uint32_t tokens, uint32_t inputDtype, uint32_t outputDtype) {
    if (!enc || !p || !weights || !input || !output || !tokens || !v.rows || !v.cols ||
        v.group != Q4_GROUP_SIZE || v.cols % Q4_GROUP_SIZE || (v.bits != 4 && v.bits != 8)) return NO;
    uint64_t count = (uint64_t)v.rows * v.cols, sb = count / Q4_GROUP_SIZE * 2;
    if (!span(weights.length, v.q, count / 8 * v.bits) || !span(weights.length, v.scale, sb) ||
        !span(weights.length, v.bias, sb) || ((v.scale.offset | v.bias.offset) & 1) ||
        !activation(input.length, inputOffset, width(inputDtype), (uint64_t)tokens * v.cols) ||
        !activation(output.length, outputOffset, width(outputDtype), (uint64_t)tokens * v.rows)) return NO;
    uint64_t offsets[] = {inputOffset, outputOffset}; uint32_t types[] = {inputDtype, outputDtype};
    [enc setComputePipelineState:p];
    [enc setBuffer:weights offset:0 atIndex:0]; [enc setBuffer:input offset:0 atIndex:1]; [enc setBuffer:output offset:0 atIndex:2];
    [enc setBytes:&v length:sizeof v atIndex:3]; [enc setBytes:offsets length:sizeof offsets atIndex:4]; [enc setBytes:types length:sizeof types atIndex:5];
    if (tiled) {
        [enc setBytes:&tokens length:sizeof tokens atIndex:6];
        const NSUInteger rows = ((NSUInteger)v.rows + Q4_AFFINE_BATCH_ROWS - 1) / Q4_AFFINE_BATCH_ROWS;
        const NSUInteger tiles = ((NSUInteger)tokens + Q4_AFFINE_BATCH_TOKENS - 1) / Q4_AFFINE_BATCH_TOKENS;
        [enc dispatchThreadgroups:MTLSizeMake(rows, tiles, 1)
             threadsPerThreadgroup:MTLSizeMake(Q4_AFFINE_BATCH_ROWS * p.threadExecutionWidth, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(v.rows,tokens,1) threadsPerThreadgroup:MTLSizeMake(p.threadExecutionWidth,1,1)];
    }
    return YES;
}

BOOL q4_affine_encode(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                      id<MTLBuffer> weights, q4_affine_view v,
                      id<MTLBuffer> input, NSUInteger inputOffset, id<MTLBuffer> output, NSUInteger outputOffset,
                      uint32_t tokens, uint32_t inputDtype, uint32_t outputDtype) {
    return encode(enc, p, NO, weights, v, input, inputOffset, output, outputOffset, tokens, inputDtype, outputDtype);
}

BOOL q4_affine_encode_batched(id<MTLComputeCommandEncoder> enc,
                              id<MTLComputePipelineState> baseline, id<MTLComputePipelineState> batch,
                              id<MTLBuffer> weights, q4_affine_view v,
                              id<MTLBuffer> input, NSUInteger inputOffset, id<MTLBuffer> output, NSUInteger outputOffset,
                              uint32_t tokens, uint32_t inputDtype, uint32_t outputDtype) {
    const BOOL tiled = batch_enabled && tokens >= 4;
    if (tiled && (!baseline || !batch || batch.threadExecutionWidth != baseline.threadExecutionWidth)) return NO;
    return encode(enc, tiled ? batch : baseline, tiled, weights, v, input, inputOffset, output, outputOffset,
                  tokens, inputDtype, outputDtype);
}
