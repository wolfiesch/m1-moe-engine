#ifndef M1MOE_AFFINE_H
#define M1MOE_AFFINE_H
#include "../../include/q4_contract.h"

enum {
    Q4_AFFINE_BATCH_ROWS = 4, Q4_AFFINE_BATCH_TOKENS = 8, Q4_AFFINE_B1_ROWS = 4,
    Q4_AFFINE_MMA_ROWS = 64, Q4_AFFINE_MMA_THREADS = 128
};

#ifndef __METAL_VERSION__
#import <Metal/Metal.h>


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

/* Set the mode for subsequent encodes on this calling thread (initially YES).
 * Returns the previous mode for scoped restoration. NO forces the old GEMV
 * without changing any PSOs, command buffers, or other threads. */
BOOL q4_affine_batch_enabled(void);
BOOL q4_affine_set_batch_enabled(BOOL enabled);

/* Opt-in for target callers on this thread, initially NO. The getter also
 * honors the batch opt-out above. The setter returns the prior dense scope. */
BOOL q4_affine_dense_mma_enabled(void);
BOOL q4_affine_set_dense_mma_enabled(BOOL enabled);

/* As above, but groups four or more token rows in a tiled FP32 projection.
 * Up to three tokens use the unchanged GEMV baseline. No scratch, padding,
 * or format conversion is required from the caller. */
id<MTLComputePipelineState> q4_affine_batch_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, NSError **error);
BOOL q4_affine_encode_batched(id<MTLComputeCommandEncoder> enc,
                              id<MTLComputePipelineState> baseline, id<MTLComputePipelineState> batch,
                              id<MTLBuffer> weights, q4_affine_view v,
                              id<MTLBuffer> input, NSUInteger inputOffset, id<MTLBuffer> output, NSUInteger outputOffset,
                              uint32_t tokens, uint32_t inputDtype, uint32_t outputDtype);

/* Explicit FP32 tile dispatch for four or more token rows. Does not consult
 * or change the target's thread-local batch or B1 settings. */
BOOL q4_affine_encode_tile_f32(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> batch,
                               id<MTLBuffer> weights, q4_affine_view v,
                               id<MTLBuffer> input, NSUInteger inputOffset,
                               id<MTLBuffer> output, NSUInteger outputOffset, uint32_t tokens);

/* Explicit one-token FP32→FP32 candidate. The caller selects it only for
 * that shape and retains q4_affine_encode as the unchanged baseline.
 * Native group-64 Q4/Q8 views and byte offsets have the same contract. */
id<MTLComputePipelineState> q4_affine_b1_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, NSError **error);
BOOL q4_affine_encode_b1_f32(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                             id<MTLBuffer> weights, q4_affine_view v,
                             id<MTLBuffer> input, NSUInteger inputOffset,
                             id<MTLBuffer> output, NSUInteger outputOffset);

/* Selected final mixer-up (Q8 8192x256) / LM head (Q4 248320x2048) only.
 * An unavailable PSO or ineligible view must leave the encoder untouched. */
BOOL q4_affine_tail_mma_shape(q4_affine_view v);
id<MTLComputePipelineState> q4_affine_tail_mma_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, q4_affine_view v);
BOOL q4_affine_encode_tail_mma_f32(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                                   id<MTLBuffer> weights, q4_affine_view v,
                                   id<MTLBuffer> input, NSUInteger inputOffset,
                                   id<MTLBuffer> output, NSUInteger outputOffset, uint32_t tokens);

/* Optional dense group-64 Q4/Q8 candidate for 4–8 FP32 token rows. Uses
 * half MMA operands and FP32 accumulation, preserving packed storage.
 * Pass the pipeline returned for v.bits; NO leaves the encoder untouched.
 * Explicit dispatch does not consult or change the thread-local batch mode. */
id<MTLComputePipelineState> q4_affine_dense_mma_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, uint32_t bits);
/* Dense FP32 [rows, cols] copy of a native affine matrix, for callers that apply it with a GEMM. */
id<MTLComputePipelineState> q4_affine_decode_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, NSError **error);
BOOL q4_affine_encode_decode_f32(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                                 id<MTLBuffer> weights, q4_affine_view v, id<MTLBuffer> output, NSUInteger outputOffset);
BOOL q4_affine_encode_dense_mma_f32(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                                    id<MTLBuffer> weights, q4_affine_view v,
                                    id<MTLBuffer> input, NSUInteger inputOffset,
                                    id<MTLBuffer> output, NSUInteger outputOffset, uint32_t tokens);

/* Gate and up projections of one SwiGLU MLP in one dispatch: output[t, r] = silu(g) * u with
 * g = gate[r, :] . input[t, :] and u = up[r, :] . input[t, :], FP32 in and out. Bit-identical to
 * two q4_affine_encode_tile_f32 dispatches followed by act = g / (1 + exp(-g)) * u. Four or more
 * token rows; gate and up share one weights buffer, rows and cols. Leaves the encoder untouched
 * on NO. */
id<MTLComputePipelineState> q4_affine_gate_up_silu_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, NSError **error);
BOOL q4_affine_encode_gate_up_silu_f32(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                                       id<MTLBuffer> weights, q4_affine_view gate, q4_affine_view up,
                                       id<MTLBuffer> input, NSUInteger inputOffset,
                                       id<MTLBuffer> output, NSUInteger outputOffset, uint32_t tokens);

/* Borrowed on the calling thread until restored. In q4_affine_encode_batched
 * use B1 for one FP32 row and its reduction order for batched FP32 rows.
 * The owner keeps the pipeline and optional dispatch counter alive. NULL
 * disables the scope; the previous scope is returned for nested use. */
typedef struct {
    __unsafe_unretained id<MTLComputePipelineState> pipeline;
    uint64_t *dispatches;
} q4_affine_b1_scope;
const q4_affine_b1_scope *q4_affine_set_b1_scope(const q4_affine_b1_scope *scope);
#ifdef __cplusplus
}
#endif
#endif
#endif
