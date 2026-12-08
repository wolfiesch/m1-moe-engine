#import "affine.h"

id<MTLComputePipelineState> q4_affine_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, NSError **error) {
    id<MTLFunction> f = [lib newFunctionWithName:@"q4_affine_project"];
    if (!f) {
        if (error) *error = [NSError errorWithDomain:@"m1moe.affine" code:1 userInfo:@{NSLocalizedDescriptionKey:@"Missing Metal function q4_affine_project"}];
        return nil;
    }
    return [device newComputePipelineStateWithFunction:f error:error];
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
BOOL q4_affine_encode(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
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
    [enc dispatchThreadgroups:MTLSizeMake(v.rows,tokens,1) threadsPerThreadgroup:MTLSizeMake(p.threadExecutionWidth,1,1)];
    return YES;
}
