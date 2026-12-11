#ifndef M1MOE_HC_ENGRAM_H
#define M1MOE_HC_ENGRAM_H

#include "../../include/q4_contract.h"

/* Pointer-free private kernel arguments. All working activations are FP32. */
typedef struct {
    q4_u32 tokens, hidden;
    q4_f32 epsilon;
} hc_tile;

typedef struct {
    q4_affine_view affine;
    q4_tensor_view raw;
} hc_weight_layout;

typedef struct {
    q4_u32 width, heads, row_width, taps, dilation, previous, has_mask, has_indices, has_delta;
} hc_ple_params;

enum {
    HC_VERIFY_MIN_TOKENS = 4, HC_VERIFY_MAX_TOKENS = 8,
    HC_VERIFY_HIDDEN = 2048, HC_VERIFY_RANK = 256
};

#ifdef __OBJC__
#import <Metal/Metal.h>

/* Slices are borrowed offsets in bytes. Weights are dense with offsets
 * relative to buffer, using `affine` when its bits != 0 and `raw` otherwise. */
typedef struct {
    __unsafe_unretained id<MTLBuffer> buffer;
    NSUInteger offset;
} hc_slice;

typedef struct {
    __unsafe_unretained id<MTLBuffer> buffer;
    hc_weight_layout layout;
} hc_weight;

typedef struct {
    hc_weight norm, down, up, inject;
    q4_u32 rank;
} hc_mix_weights;

typedef struct {
    hc_weight rows, key, value, norm_key, norm_query, norm_conv, conv;
    q4_u32 heads, row_width, kernel, dilation;  /* dilation = ngram_size */
} hc_ple_weights;

typedef struct {
    hc_slice indices;     /* optional U32 [tokens,heads]; nil means rows already in hash order */
    hc_slice valid;       /* optional U8 [tokens], same padding mask passed to engram_hash_rows */
    hc_slice history;     /* optional normalized FP32 [previous,4,H], oldest first */
    q4_u32 previous;      /* 0 through (kernel - 1) * dilation; omitted past is zero */
    hc_slice hidden_out;  /* [tokens,4,H]; exact in-place use is allowed */
    hc_slice embedding;   /* optional output [tokens,heads*row_width] in head order */
    hc_slice delta;       /* optional output [tokens,4,H], before adding residual */
    hc_slice next_history; /* optional output [(kernel - 1) * dilation,4,H], not in-place */
    hc_slice evicted_history; /* optional first T - history capacity normalized rows when 0 < capacity < T */
} hc_ple_io;

@interface Q4HCMetal : NSObject
- (instancetype)initWithDevice:(id<MTLDevice>)device
                        library:(id<MTLLibrary>)library error:(NSError **)error;
/* Opt in before encoding, using the exact-order FP32 affine library.
 * Successful preparation is idempotent for this object. */
- (BOOL)prepareVerifyFusionsWithLibrary:(id<MTLLibrary>)lib error:(NSError **)error;
@end

enum {
    HC_VERIFY_DOWN_INJECT_RANK, HC_VERIFY_UP_MIX, HC_VERIFY_COMBINE_NORM, HC_VERIFY_FUSION_COUNT
};
#ifdef M1MOE_HC_VERIFY_WITNESS
/* Snapshot of actual encoded verification fusion dispatches, not submissions. */
void hc_verify_fusion_dispatches(Q4HCMetal *gpu, uint64_t dispatches[HC_VERIFY_FUSION_COUNT]);
#endif

enum {
    HC_B1_DOWN_INJECT_RANK, HC_B1_UP_MIX, HC_B1_COMBINE_NORM, HC_B1_FUSION_COUNT
};
/* Optional B1 pipelines borrowed on the caller's thread. NULL preserves the
 * native path. An unset pipeline disables only its own fusion. */
typedef struct {
    __unsafe_unretained id<MTLComputePipelineState> pipeline[HC_B1_FUSION_COUNT];
    uint64_t *dispatches;
} hc_b1_fusion_scope;
id<MTLComputePipelineState> hc_b1_fusion_pipeline(id<MTLDevice> device, id<MTLLibrary> lib,
                                                  unsigned fusion, NSError **error);
const hc_b1_fusion_scope *hc_set_b1_fusion_scope(const hc_b1_fusion_scope *scope);

NSUInteger hc_mix_workspace_bytes(hc_tile tile, q4_u32 rank);
NSUInteger hc_ple_workspace_bytes(hc_tile tile, const hc_ple_weights *weights);

/* Encode on the caller's ordered compute encoder; never commit or wait. All
 * outputs, inputs and scratch are distinct except where explicitly allowed.
 * Activations are dense [T,4,H] for residuals, [T,H] for mixed/block, and [T,4]
 * for injection (2*sigmoid, not logits). A nil inject weight means head mix. */
BOOL hc_encode_mix(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                   const hc_mix_weights *weights, hc_slice hidden, hc_slice mixed,
                   hc_slice injection, hc_slice workspace);
/* Final no-inject mix only. Try the optional up-projection PSO, with the
 * identical packed/scalar fallback. `usedMMA` reports the dispatch encoded. */
BOOL hc_encode_final_mix(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                         const hc_mix_weights *weights, hc_slice hidden, hc_slice mixed, hc_slice workspace,
                         id<MTLComputePipelineState> upMMA, BOOL *usedMMA);
BOOL hc_encode_combine(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                       hc_slice hidden, hc_slice block, hc_slice injection, hc_slice output);
/* hc_encode_combine with a second block term: output = hidden + (block + extra) * injection. */
BOOL hc_encode_combine_add(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                           hc_slice hidden, hc_slice block, hc_slice extra, hc_slice injection, hc_slice output);
/* On YES, writes both residual output and the next normalizer's result at
 * the start of its HC workspace. On NO, the encoder is untouched. Consume
 * the precomputed norm immediately with hc_encode_mix_from_norm. */
BOOL hc_encode_combine_norm(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                            hc_slice hidden, hc_slice block, hc_slice injection, hc_slice output,
                            const hc_mix_weights *next, hc_slice next_workspace);
BOOL hc_encode_mix_from_norm(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                             const hc_mix_weights *weights, hc_slice hidden, hc_slice mixed,
                             hc_slice injection, hc_slice workspace);

/* Dense prefill mix: the same maths as hc_encode_mix, with the three projections as GEMMs over FP32 copies of
 * the weights. Mixed, injection and every residual are FP32 as before; sums are reassociated by the GEMM. The
 * caller supplies the GEMM (kept out of this file so kernel-only builds need no MPS):
 *   y[t][r] = sum_c x[t][c] * w[r][c]   for t < tokens, r < rows, c < cols,
 * with x rows ldx floats apart, w dense row-major [rows, cols], y rows ldy floats apart. It must end *enc,
 * encode its work on the command buffer it owns, and leave *enc as a fresh encoder on that command buffer. */
typedef BOOL (^hc_gemm_block)(id<MTLComputeCommandEncoder> __strong *enc, hc_slice x, NSUInteger ldx,
                              hc_slice w, hc_slice y, NSUInteger ldy,
                              NSUInteger tokens, NSUInteger rows, NSUInteger cols);
/* YES when `weights` (Q4/Q8 down, up and inject, hidden 2048) and the library support the dense mix. */
BOOL hc_dense_mix_supported(Q4HCMetal *gpu, hc_tile tile, const hc_mix_weights *weights);
/* Workspace layout: norm [T,4H], gate [T,4H], rank+4 projections [T,rank+4]. The norm sits first so
 * hc_encode_combine_norm can feed norm_ready. The decoded weights are shared by every token group of a layer:
 * hc_encode_mix_dense_decode writes them once into `weights` (hc_dense_mix_weight_bytes), and each
 * hc_encode_mix_dense reads them. */
NSUInteger hc_dense_mix_workspace_bytes(hc_tile tile, q4_u32 rank);
NSUInteger hc_dense_mix_weight_bytes(q4_u32 hidden, q4_u32 rank);
BOOL hc_encode_mix_dense_decode(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                                const hc_mix_weights *weights, hc_slice decoded);
BOOL hc_encode_mix_dense(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> __strong *enc, hc_tile tile,
                         const hc_mix_weights *weights, hc_slice hidden, hc_slice mixed, hc_slice injection,
                         hc_slice workspace, hc_slice decoded, BOOL norm_ready, hc_gemm_block gemm);
/* Dense FP32 [rows, cols] copy of a native affine matrix, for dense callers outside this file (NO without the decode kernel). */
BOOL hc_encode_decode_f32(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> weights, q4_affine_view view,
                          id<MTLBuffer> output, NSUInteger offset);

/* Nil weights are an exact bypass returning `hidden` without consuming any
 * PLE inputs or encoding work. Otherwise returns io.hidden_out; nil buffer on
 * invalid inputs. A supplied row index must be less than the rows in weights.
 * Call per sequence (including for packed batches); sequence history must be
 * reset at its start. EOS resets the hash window, not convolution history. */
hc_slice hc_encode_ple(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                       const hc_ple_weights *weights, hc_slice hidden,
                       hc_ple_io io, hc_slice workspace);
#endif
#endif
