#ifndef M1MOE_AFFINE_H
#define M1MOE_AFFINE_H
#import <Metal/Metal.h>
#include "../../include/q4_contract.h"

#ifdef __cplusplus
extern "C" {
#endif
id<MTLComputePipelineState> q4_affine_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, NSError **error);
/* Computes output[t, r] = sum(input[t, c] * decoded_weights[r, c]).
 * All offsets are bytes relative to the supplied buffers. Activations are dense
 * F16 or F32; weights are native affine, group 64. Use distinct input/output
 * storage. Encodes onto the caller's command encoder; does not commit or wait. */
BOOL q4_affine_encode(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                      id<MTLBuffer> weights, q4_affine_view v,
                      id<MTLBuffer> input, NSUInteger inputOffset, id<MTLBuffer> output, NSUInteger outputOffset,
                      uint32_t tokens, uint32_t inputDtype, uint32_t outputDtype);
#ifdef __cplusplus
}
#endif
#endif
