#ifndef M1MOE_KERNEL_MOE_H
#define M1MOE_KERNEL_MOE_H

#include "../../include/q4_contract.h"

/* Native weight views: all offsets in a resident view are relative to its
 * resident buffer; all offsets in an expert view are relative to the expert
 * slab, including for experts installed into arbitrary cache slots. */
typedef struct {
    q4_affine_view router, shared_gate, shared_up, shared_down, shared_router;
} moe_resident_views;

typedef struct {
    q4_affine_view gate_up, down;
} moe_expert_view;

typedef struct {
    q4_u32 hidden, intermediate, shared_intermediate, experts;
} moe_shape;

enum { MOE_MAX_EXPERTS = 256, MOE_DOWN_ROWS_PER_SIMD = 2 };

#ifndef __METAL_VERSION__
#import <Metal/Metal.h>

@class M1MoE;

/* All offsets are bytes relative to the supplied workspace base. Each
 * activation is dense FP32; the workspace and output are overwritten per run. */
typedef struct {
    NSUInteger logits;       /* [tokens, experts] */
    NSUInteger shared_logit; /* [tokens], before sigmoid */
    NSUInteger shared_gate;  /* [tokens], sigmoid of shared_logit */
    NSUInteger topk;         /* q4_router_topk[tokens], original global IDs */
    NSUInteger activated;    /* [tokens, 8 * intermediate + shared_intermediate] */
    NSUInteger down;         /* [tokens, 8, hidden], unweighted */
    NSUInteger shared;       /* [tokens, hidden], before shared sigmoid gate */
    NSUInteger routed;       /* [tokens, hidden], weighted routed sum */
    NSUInteger missing;      /* uint32_t[tokens], bit n if top-k slot n was absent */
    NSUInteger bytes;
} moe_workspace;

typedef struct {
    __unsafe_unretained id<MTLBuffer> input, workspace, output;
    NSUInteger input_offset, workspace_offset, output_offset;
} moe_buffers;

#ifdef __cplusplus
extern "C" {
#endif

/* Compiled library must include moe.metal. Resident matrices may mix Q4/Q8;
 * routed expert matrices are Q4. Caller owns buffers and command submission. */
M1MoE *moe_create(id<MTLDevice> device, id<MTLLibrary> library,
                  const moe_resident_views *views, q4_u32 intermediate, NSError **error);
moe_shape moe_get_shape(M1MoE *moe);
BOOL moe_workspace_layout(M1MoE *moe, q4_u32 tokens, moe_workspace *out);
BOOL moe_validate_expert(M1MoE *moe, const moe_expert_view *view, NSUInteger slab_bytes);

/* Workspace base is 256-byte aligned; input is 16-byte aligned, output
 * 4-byte aligned, and all ranges nonoverlapping. Use finite inputs and
 * validated packed weights. The router call needs only input/workspace.
 * Call the expert stage after routing the same token batch. Supply one
 * immutable table entry per global expert ID, at buffer offset 0; validate
 * nonzero entries when installing them. Zero rows mark a missing expert.
 * A miss sets the per-token mask and writes NaNs to the routed and combined
 * outputs rather than returning a partial sum. Keep weights and descriptors
 * stable until GPU completion. In a shared encoder, synchronize with a
 * preceding input producer and with subsequent consumers of the outputs. */
BOOL moe_encode_router(M1MoE *moe, id<MTLComputeCommandEncoder> encoder,
                       id<MTLBuffer> resident, const moe_buffers *buffers, q4_u32 tokens);
BOOL moe_encode_experts(M1MoE *moe, id<MTLComputeCommandEncoder> encoder,
                        id<MTLBuffer> resident, id<MTLBuffer> slab, id<MTLBuffer> experts,
                        const moe_buffers *buffers, q4_u32 tokens);
BOOL moe_encode(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *buffers, q4_u32 tokens);
#ifdef M1MOE_MOE_BENCH_STAGES
typedef enum {
    MOE_STAGE_PROJECT, MOE_STAGE_TOPK, MOE_STAGE_GATE_UP, MOE_STAGE_DOWN, MOE_STAGE_COMBINE, MOE_STAGE_COUNT
} moe_stage;
/* For isolated diagnostics only. Encode each stage in order in a separate
 * command buffer on the same queue. Earlier stage results must be complete. */
BOOL moe_encode_stage(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                      id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *buffers,
                      q4_u32 tokens, moe_stage stage);
#endif
#ifdef __cplusplus
}
#endif
#endif
#endif
