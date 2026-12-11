#ifndef M1MOE_KERNEL_MOE_H
#define M1MOE_KERNEL_MOE_H

#include "../../include/q4_contract.h"
#include "../../include/q4_bitplanes.h"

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

enum { MOE_BATCH_MAX_TOKENS = 512, MOE_BATCH_TILE_TOKENS = 4 };
/* Multi-token router projection: one SIMD per router row and block of up to
 * MOE_ROUTER_TOKENS tokens; the dense prefill's blocked form takes MOE_ROUTER_BLOCK_ROWS rows and up to
 * MOE_ROUTER_BLOCK_TOKENS tokens per SIMD. */
enum { MOE_MAX_EXPERTS = 256, MOE_DOWN_ROWS_PER_SIMD = 2, MOE_DOWN_COMBINE_ROWS = 8, MOE_ROUTER_TOKENS = 2,
       MOE_ROUTER_BLOCK_ROWS = 16, MOE_ROUTER_BLOCK_TOKENS = 4 };
/* Grouped native Q4 reads each routed expert's weights once per tile of up
 * to MOE_GROUP_TILE_TOKENS rows of that expert, and the shared expert's once
 * per tile of rows. Per-token sums keep the scalar path's FP32 order. Each
 * gate/up lane group owns MOE_GROUP_GATE_UP_ROWS adjacent intermediate rows,
 * each down lane group MOE_GROUP_DOWN_PAIRS adjacent output row pairs. */
enum { MOE_GROUP_TILE_TOKENS = 8, MOE_GROUP_SHARED_TOKENS = 2, MOE_GROUP_GATE_UP_ROWS = 1, MOE_GROUP_DOWN_PAIRS = 2 };

// Pointer-free arguments shared by the grouped dispatch planner and projections.
typedef struct { q4_u32 expert, first, count; } moe_batch_tile;
typedef struct { q4_u32 x, y, z; } moe_batch_grid;
/* moe_stream_split_expand: which routed expert, and its down (1) or interleaved gate_up (0) matrix. */
typedef struct { q4_u32 expert, down; } moe_stream_expand_args;
typedef struct {
    q4_u32 tokens, expert_count, low_slots, layer;
    q4_u32 has_eligibility, has_presence, policy, active_k;
    q4_u32 row_groups_x, row_groups_y;
} moe_split_classify_route_args;

typedef enum {
    MOE_SPLIT_BOUNDED_BOTTOM = 0,
    MOE_SPLIT_RESEARCH_ACTUAL_MISSES = 1
} moe_split_policy;

/* One record per token. Masks use natural top-k rank bits, not expert IDs;
 * ids[rank] gives the original global expert ID even on a miss. */
typedef struct {
    q4_u32 layer, token, missing_mask, midpoint_mask, replay_mask;
    q4_u32 ids[Q4_ROUTER_K];
} moe_split_verdict;

#ifndef __METAL_VERSION__
#import <Metal/Metal.h>
#include <stdbool.h>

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

typedef struct {
    __unsafe_unretained id<MTLBuffer> high, low, ready, eligible, verdicts;
    NSUInteger high_offset, ready_offset, eligible_offset, verdicts_offset;
    q4_u32 layer, low_slots;
    const q4bp_geometry *geometry;
    moe_split_policy policy;
    __unsafe_unretained id<MTLBuffer> high_present;
    NSUInteger high_present_offset;
    /* Multiplies the routing weight of admitted midpoint ranks only.
     * Zero selects 1 (legacy midpoint); negative or nonfinite rejects the encode. */
    float midpoint_gain;
    q4_u32 active_k; /* 0 or >= Q4_ROUTER_K uses all Q4_ROUTER_K; 1..Q4_ROUTER_K-1 computes top active_k experts while classifying all Q4_ROUTER_K */
    bool whole_expert_lru; /* high and low share the ready slot index */
} moe_split_buffers;

typedef struct {
    __unsafe_unretained id<MTLBuffer> assign_tok;   /* uint32_t[assignments], token index in [0, macro_tokens) */
    __unsafe_unretained id<MTLBuffer> assign_wt;    /* float[assignments], routing weight */
    __unsafe_unretained id<MTLBuffer> tiles;        /* moe_batch_tile[tile_count] */
    __unsafe_unretained id<MTLBuffer> touched_tok;  /* uint32_t[touched_count], distinct token indices */
    __unsafe_unretained id<MTLBuffer> tok_off;      /* uint32_t[touched_count + 1], CSR offsets into tok_assign */
    __unsafe_unretained id<MTLBuffer> tok_assign;   /* uint32_t[assignments], compact indices per touched token */
    NSUInteger assign_tok_offset, assign_wt_offset, tiles_offset;
    NSUInteger touched_tok_offset, tok_off_offset, tok_assign_offset;
    __unsafe_unretained id<MTLBuffer> activated;    /* float[assignments, intermediate] */
    __unsafe_unretained id<MTLBuffer> down;         /* float[assignments, hidden] */
    q4_u32 assignments, tile_count, touched_count, macro_tokens;
} moe_stream_batch;

#ifdef __cplusplus
extern "C" {
#endif

/* Compiled library must include moe.metal. Resident matrices may mix Q4/Q8;
 * routed expert matrices are Q4. Caller owns buffers and command submission. */
M1MoE *moe_create(id<MTLDevice> device, id<MTLLibrary> library,
                  const moe_resident_views *views, q4_u32 intermediate, NSError **error);
/* Opt-in: creates the standard pipelines plus the split-bitplane pipelines. */
M1MoE *moe_create_split(id<MTLDevice> device, id<MTLLibrary> library,
                        const moe_resident_views *views, q4_u32 intermediate, NSError **error);
moe_shape moe_get_shape(M1MoE *moe);
/* Explicit grouped path. Set split only when using the bitplane cache API.
 * For one token the existing optimized scalar encoder is used unchanged.
 * Native Q4 runs the weights-read-once tiles above. */
M1MoE *moe_create_batched(id<MTLDevice> device, id<MTLLibrary> library,
                          const moe_resident_views *views, q4_u32 intermediate, BOOL split, NSError **error);
/* Preserves every base workspace offset and adds bounded GPU routing/indirect
 * dispatch scratch. Allocate this layout for a grouped encode of 1–512 rows. */
BOOL moe_batched_workspace_layout(M1MoE *moe, q4_u32 tokens, moe_workspace *out);
BOOL moe_batch_grids_offset(M1MoE *moe, q4_u32 tokens, NSUInteger *out_offset);
/* Opt-in native Q4 path: scalar routed projections and directly tiled shared
 * projections. Uses the ordinary workspace and original scalar path at B1. */
M1MoE *moe_create_hybrid(id<MTLDevice> device, id<MTLLibrary> library,
                         const moe_resident_views *views, q4_u32 intermediate, NSError **error);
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
BOOL moe_encode_hybrid(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                       id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *buffers, q4_u32 tokens);

/* Split experts use the q4_bitplanes sidecar layout with expert-local high
 * views (v1 and v3 group64 FP16, or v2 U8/I8 with FP16 row superscales) and
 * dense low slots. A v1 low hit reconstructs base Q4; a v2 low hit uses a lossy
 * 3-bit midpoint. A v3 low hit decodes gate_up as its stored 3-bit code (the
 * v2 arithmetic over FP16 metadata refit for that code) and down as base Q4,
 * which is the format's full decode, so every policy accepts v3. An admitted
 * low miss uses the 2-bit midpoint in every format.
 * Pass checked geometry from q4bp_get_info. In low-only mode high_offset
 * points to this layer's first high record, indexed by expert ID. In
 * whole_expert_lru mode high_offset is zero and both buffers contain
 * low_slots records indexed by the same ready slot. The low buffer
 * begins at dense slot zero (no file header), and may be nil only when
 * low_slots is zero.
 * ready_offset selects this layer's array of one q4_u32 slot per global
 * expert ID. UINT32_MAX marks non-ready; any other out-of-bounds slot
 * requires replay. Pin immutable readiness and weights through completion.
 *
 * In whole-expert mode any miss requires replay: eligible is ignored
 * and research midpoint policy is invalid. A ready slot must pin both
 * records. In low-only mode high-record presence is a caller precondition
 * independent of low readiness. Runtimes enabling normal full-model routing must require
 * a base-verified Q4BP_SCOPE_ALL_LAYERS sidecar. A partial fixture is
 * allowed only after resolving the natural top-k for the exact encoded
 * inputs and checking every selected high record (q4bp_has_expert),
 * including the candidate for midpoint use; if any is absent, refuse or
 * use the original Q4 path instead. A sparse file's zero-filled holes
 * are not resident experts. Buffer bounds alone cannot prove presence.
 *
 * In v1 or v3 bounded mode, eligible is optional. When present, only the q4_u32
 * value 1 admits a missing rank K-1 for that token, never another rank or
 * more than one miss. The caller owns the admission budget and may pass nil
 * to require low readiness for every rank. verdicts contains one
 * moe_split_verdict per token, separate from inputs/workspace/output.
 *
 * MOE_SPLIT_RESEARCH_ACTUAL_MISSES ignores eligible and uses midpoint on
 * all actual low misses, not advertised hits. V2 requires this explicit
 * research policy even when every low slot is ready; bounded mode rejects
 * v2 before encoding. This is not quality qualification or automatic replay.
 * Research requires
 * high_present: a uint32 table from checked high inventory, exactly one
 * entry per global ID at high_present_offset (1 present; other values
 * cause replay for that rank). Bounded mode may also provide this guard.
 * Without it the high-record presence precondition still applies. Invalid
 * ready slot indices and absent/malformed high entries force replay without
 * midpoint; unknown policy values fail before encoding.
 *
 * A replay record clears midpoint_mask, names the missing ranks/IDs and
 * marks that token's routed/output tensors invalid (zeroed); its activated,
 * down, and shared projection scratch is undefined. Workspace missing
 * mirrors replay_mask. An admitted midpoint is valid under the explicit
 * policy only. The caller MUST resolve replay before consuming output,
 * committing decode state, or publishing tokens. Encoding never waits.
 * YES means commands were encoded, not that the lookup was a hit.
 * Use moe_encode_router before the experts-only variant, as for full Q4. */
BOOL moe_encode_split_experts(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                              const moe_split_buffers *split, const moe_buffers *buffers, q4_u32 tokens);
BOOL moe_encode_split(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                      const moe_split_buffers *split, const moe_buffers *buffers, q4_u32 tokens);

/* Same routes and readiness contracts as the scalar entrypoints.
 * No host route synchronization. Scratch uses moe_batched_workspace_layout;
 * activation/down/shared scratch is undefined for a replayed token. */
BOOL moe_encode_batched(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                        id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *buffers, q4_u32 tokens);
BOOL moe_encode_batched_split(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                              const moe_split_buffers *split, const moe_buffers *buffers, q4_u32 tokens);
/* Experts-only form after moe_encode_router, bitwise equal to
 * moe_encode_split_experts for the same routes and readiness when every
 * projection row spans at least 256 columns (all 32 SIMD lanes, as in the
 * model); narrower rows sum in a different order. */
BOOL moe_encode_batched_split_experts(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                                      const moe_split_buffers *split, const moe_buffers *buffers, q4_u32 tokens);

/* Streaming prefill Phase 1: router + top-k + shared expert (writes shared_gate * shared_out to moe_out). */
NSUInteger moe_stream_router_shared_workspace_bytes(M1MoE *moe, q4_u32 tokens);
BOOL moe_encode_router_and_shared_prefill(M1MoE *moe, id<MTLComputeCommandEncoder> encoder,
                                          id<MTLBuffer> resident,
                                          id<MTLBuffer> input, NSUInteger input_offset,
                                          id<MTLBuffer> workspace, NSUInteger workspace_offset,
                                          id<MTLBuffer> topk_out, NSUInteger topk_out_offset,
                                          id<MTLBuffer> moe_out, NSUInteger moe_out_offset,
                                          q4_u32 tokens);
/* Dense form of the same stage for chunks large enough to amortize a weight decode. The router logits and top-k are
 * the streaming kernels unchanged (a reassociated router flips routes and tokens); the shared gate and up rows are
 * decoded to FP32 once per layer (moe_encode_shared_decode) and applied as one GEMM, the shared activation is
 * silu(gate) * up * sigmoid(shared router logit), and the shared down GEMM lands directly in moe_out. Only the
 * shared expert's dot products reassociate.
 * The caller supplies the GEMM (kept out of this file so kernel-only builds need no MPS) and the weight decode:
 *   y[t][r] = sum_c x[t][c] * w[r][c], x rows ldx floats apart, w dense row-major [rows, cols], y rows ldy apart.
 * The GEMM block must end *enc, encode on the command buffer it owns and leave *enc a fresh encoder on it. */
typedef struct {
    __unsafe_unretained id<MTLBuffer> buffer;
    NSUInteger offset;
} moe_slice;
typedef BOOL (^moe_gemm_block)(id<MTLComputeCommandEncoder> __strong *enc, moe_slice x, NSUInteger ldx,
                               moe_slice w, moe_slice y, NSUInteger ldy,
                               NSUInteger tokens, NSUInteger rows, NSUInteger cols);
/* Writes the dense FP32 [rows, cols] copy of a native affine matrix to out at offset. */
typedef BOOL (^moe_decode_block)(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> weights, q4_affine_view view,
                                 id<MTLBuffer> out, NSUInteger offset);
/* YES when the shared expert has the Q4/Q8 geometry the dense form assumes and its kernels exist. */
BOOL moe_dense_shared_supported(M1MoE *moe);
/* Bytes of decoded weights (shared by all tokens) and of per-call workspace for `tokens` rows. */
NSUInteger moe_dense_shared_weight_bytes(M1MoE *moe);
NSUInteger moe_dense_shared_workspace_bytes(M1MoE *moe, q4_u32 tokens);
BOOL moe_encode_shared_decode(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                              id<MTLBuffer> weights, NSUInteger weights_offset, moe_decode_block decode);
/* Zeroes `floats` FP32 values (a multiple of 4) at offset (a multiple of 16) from inside an open compute encoder. */
BOOL moe_encode_zero_f32(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> buffer, NSUInteger offset,
                         NSUInteger floats);
BOOL moe_encode_router_and_shared_prefill_dense(M1MoE *moe, id<MTLComputeCommandEncoder> __strong *encoder,
                                                id<MTLBuffer> resident,
                                                id<MTLBuffer> input, NSUInteger input_offset,
                                                id<MTLBuffer> weights, NSUInteger weights_offset,
                                                id<MTLBuffer> workspace, NSUInteger workspace_offset,
                                                id<MTLBuffer> topk_out, NSUInteger topk_out_offset,
                                                id<MTLBuffer> moe_out, NSUInteger moe_out_offset,
                                                q4_u32 tokens, moe_gemm_block gemm);
/* Byte offset of the shared down matrix [hidden, shared] in the decoded weights; the shared gate and up rows,
 * [2 * shared, hidden], come first. */
NSUInteger moe_dense_shared_down_offset(M1MoE *moe);
/* The router half of the dense form, for a shared expert computed elsewhere (on the CPU): router logits and top-k as
 * in moe_encode_router_and_shared_prefill_dense, and sigmoid of the shared router logit for each token written to
 * shared_gate_out. The workspace is the same one the dense form takes. */
BOOL moe_encode_router_prefill_dense(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                                     id<MTLBuffer> input, NSUInteger input_offset,
                                     id<MTLBuffer> workspace, NSUInteger workspace_offset,
                                     id<MTLBuffer> topk_out, NSUInteger topk_out_offset,
                                     id<MTLBuffer> shared_gate_out, NSUInteger shared_gate_offset,
                                     q4_u32 tokens);
/* Streaming prefill Phase 3: compact split gate/up -> down -> race-free scatter-add into moe_out.
 * All experts referenced by batch->tiles must be pinned and READY in split->ready (verdicts unused).
 * Assignments no tile covers must already hold their rows in batch->down (tile_count may be 0). */
BOOL moe_encode_stream_split_batch(M1MoE *moe, id<MTLComputeCommandEncoder> encoder,
                                   const moe_split_buffers *split,
                                   id<MTLBuffer> input, NSUInteger input_offset,
                                   id<MTLBuffer> moe_out, NSUInteger moe_out_offset,
                                   const moe_stream_batch *batch);
/* YES when split is a geometry and buffer set the streaming Phase 3 kernels accept for this layer. */
BOOL moe_stream_split_valid(M1MoE *moe, const moe_split_buffers *split);

#ifdef M1MOE_MOE_BENCH_STAGES
typedef enum {
    MOE_STAGE_PROJECT, MOE_STAGE_TOPK, MOE_STAGE_GATE_UP, MOE_STAGE_DOWN, MOE_STAGE_COMBINE, MOE_STAGE_COUNT
} moe_stage;
/* For isolated diagnostics only. Encode each stage in order in a separate
 * command buffer on the same queue. Earlier stage results must be complete. */
BOOL moe_encode_stage(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                      id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *buffers,
                      q4_u32 tokens, moe_stage stage);
/* Attribution only: encode the moe_encode phases selected by bit mask (1 router + shared
 * gate/up, 2 top-k + routed gate/up + shared down, 4 routed down + combine). */
BOOL moe_encode_dense_phases(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                             id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *buffers,
                             q4_u32 tokens, unsigned phases);
/* Grouped phases (tokens >= 2): 1 router + shared gate/up, 2 top-k + shared down, 4 route/plan, 8 gate_up, 16 down, 32 combine. */
BOOL moe_encode_batched_phases(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                               id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *buffers,
                               q4_u32 tokens, unsigned phases);
typedef enum {
    MOE_PROJECTION_ROUTED, MOE_PROJECTION_SCALAR_SHARED, MOE_PROJECTION_TILED_SHARED, MOE_PROJECTION_GROUP_PLAN
} moe_projection_scope;
/* Attribution only. Router scratch must already be complete. Scope durations
 * measure isolated dispatches and cannot be added to predict whole calls. */
BOOL moe_encode_projection_scope(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                                 id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *buffers,
                                 q4_u32 tokens, moe_projection_scope scope);
#endif
#ifdef __cplusplus
}
#endif
#endif
#endif
