#ifndef M1MOE_LAYER_H
#define M1MOE_LAYER_H
#import "kernels/deltanet.h"
#import "kernels/hc_engram.h"
#import "kernels/moe.h"
#import "kernels/sparse_attn.h"

/* Prepared immutable weights and pipelines. Exactly one attention variant is
 * present. All resources are borrowed from the caller; none is retained here. */
typedef struct {
    __unsafe_unretained Q4HCMetal *hc;
    __unsafe_unretained Q4DeltaNet *delta;
    __unsafe_unretained Q4SparseAttention *sparse;
    __unsafe_unretained M1MoE *moe;
    hc_mix_weights attn_mix, mlp_mix;
    const hc_ple_weights *ple; /* NULL outside the Engram layer */
    const q4_deltanet_weights *delta_weights;
    __unsafe_unretained id<MTLBuffer> moe_resident, expert_slab, expert_table;
} q4_layer_model;

/* Caller owns per-sequence state, scratch space, synchronization and command
 * buffer submission. Tile inputs/outputs use FP32; no activation readbacks.
 * mid/input/output are [T,HC,H], mixed/block [T,H], inject [T,HC]. Use
 * separate buffers except where the underlying kernels explicitly permit aliasing.
 * Reuse the allocated workspaces over ordered calls. For PLE, the caller
 * provides rows addressed by actual token history and manages conv history. */
typedef struct {
    __unsafe_unretained id<MTLBuffer> mid, mixed, block, inject, hc_work, moe_work;
    __unsafe_unretained id<MTLBuffer> delta_state, delta_work, ple_work;
    __unsafe_unretained Q4SparseAttentionCache *sparse_cache;
    hc_ple_io ple_io;
    /* Delta layers only: optional compact prefix input log for rows 0..T-2,
     * prefixLogRowBytes stride, on the same command buffer as the forward pass. */
    __unsafe_unretained id<MTLBuffer> delta_prefix_log;
    NSUInteger delta_prefix_log_offset;
} q4_layer_frame;

/* Encodes one contiguous tile after its predecessor, with natural K=8 routing.
 * The table must refer to immutable resident experts throughout execution.
 * Check moe_workspace.missing on completion for sparse resident tables.
 * On failure discard the command buffer (never commit partial work). */
BOOL q4_layer_encode(id<MTLCommandBuffer> command, const q4_layer_model *model, const q4_layer_frame *frame,
                     hc_tile tile, q4_u32 first_token, hc_slice input, hc_slice output, NSError **error);

/* Same layer graph, but route the FP32 [T,H] HC mixed read directly to
 * attention_read. This is the actual attention input, after optional PLE
 * and before the attention block, not a stream average or layer output.
 * The caller supplies a distinct slice; no extra copy or dispatch. */
BOOL q4_layer_encode_with_attention_read(id<MTLCommandBuffer> command, const q4_layer_model *model,
                                         const q4_layer_frame *frame, hc_tile tile, q4_u32 first_token,
                                         hc_slice input, hc_slice output, hc_slice attention_read,
                                         NSError **error);

/* Optional range timestamps on devices supporting compute stage sampling.
 * Both slots must belong to the supplied shared sample buffer. A nonzero
 * `stages` is the first of 2*Q4_LAYER_STAGES further slots: the split
 * router and routed passes then give each stage its own encoder and
 * timestamp pair. Attention runs between the mix and residual pairs. */
typedef enum {
    Q4_LAYER_STAGE_MIX = 0,   /* PLE fusion and attention hyper-connection */
    Q4_LAYER_STAGE_RESIDUAL,  /* attention residual, MoE norm and hyper-connection */
    Q4_LAYER_STAGE_ROUTER,
    Q4_LAYER_STAGE_EXPERTS,
    Q4_LAYER_STAGE_COMBINE,
    Q4_LAYER_STAGES
} q4_layer_stage;
typedef struct {
    __unsafe_unretained id<MTLCounterSampleBuffer> samples;
    NSUInteger start, end, stages;
} q4_layer_gpu_range;

id<MTLComputeCommandEncoder> q4_layer_compute_encoder(id<MTLCommandBuffer> command,
    q4_layer_gpu_range range, BOOL start, BOOL end);

/* NULL split selects the ordinary resident expert table. The optional
 * batched candidate is used only for tiles of at least four rows. */
BOOL q4_layer_encode_mode(id<MTLCommandBuffer> command, const q4_layer_model *model,
    const q4_layer_frame *frame, hc_tile tile, q4_u32 first_token, hc_slice input, hc_slice output,
    hc_slice attention_read, const moe_split_buffers *split, BOOL batched,
    q4_layer_gpu_range range, NSError **error);

/* Exact split recovery: stop after actual routing. Keep the same frame
 * resources untouched through completion and q4_layer_encode_routed, whose
 * batched candidate applies to tiles of at least four rows. */
BOOL q4_layer_encode_router(id<MTLCommandBuffer> command, const q4_layer_model *model,
    const q4_layer_frame *frame, hc_tile tile, q4_u32 first_token, hc_slice input,
    hc_slice attention_read, q4_layer_gpu_range range, NSError **error);
/* Prediction only: router lookahead for later layers, never used for results.
 * One serial encoder, encoded on the command buffer that already holds the
 * exact router of the layer owning `source`. Each target layer routes either
 * source->mixed (the source layer's MoE input; remix NO) or its own HC mix of
 * source->mid (remix YES; needs scratch.mixed/inject/hc_work). Predicted top-K
 * lands in scratch.moe_work at scratch.moe_work_offset (moe_workspace_layout of
 * the target, 256-byte aligned), leaving every frame buffer untouched. */
typedef struct {
    __unsafe_unretained id<MTLBuffer> mixed, inject, hc_work, moe_work;
    NSUInteger moe_work_offset;
} q4_layer_lookahead;
BOOL q4_layer_encode_lookahead(id<MTLCommandBuffer> command, const q4_layer_model *const *targets,
    const q4_layer_lookahead *scratch, unsigned count, const q4_layer_frame *source, hc_tile tile,
    BOOL remix, NSError **error);

BOOL q4_layer_encode_routed(id<MTLCommandBuffer> command, const q4_layer_model *model,
    const q4_layer_frame *frame, hc_tile tile, hc_slice output, const moe_split_buffers *split,
    BOOL batched, q4_layer_gpu_range range, NSError **error);
#endif
