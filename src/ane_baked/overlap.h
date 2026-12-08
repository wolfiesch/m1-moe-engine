/* overlap.h -- optional split MoE block: routed experts on the GPU overlapped with the shared expert on the ANE.
 *
 * This is the experiment behind "Option A": instead of one all-Metal moe_encode (router, 8 routed experts
 * AND the shared expert on the GPU), the block is split as
 *
 *     CB A (GPU)  produce : fp32 [S,H] token-major activations -> fp16 channel-major ANE input surface
 *     CB B (GPU)  routed  : router (no shared-logit row) + top-k + gate_up (z = 8) + down (z = 8)
 *     ANE         one fused gated shared-expert evaluation (ane_swiglu), concurrent with CB B
 *     CB C (GPU)  combine : out = routed_sum + shared_gated (read straight from the ANE output surface)
 *
 * CB C waits on an MTLSharedEvent the CPU signals once the ANE evaluation has returned.  Nothing here
 * calls the ANE: the caller passes the two IOSurfaces of the compiled function and a block that runs one
 * synchronous evaluation, so a failed or unsupported ANE function surfaces as a NO + NSError, never as a
 * silent fallback to the GPU shared path.
 *
 * Reuses the pipelines of moe.metal by name (moe_router_project, moe_router_topk, moe_gate_up, moe_down)
 * and the buffer layout of moe_workspace_layout().  The dispatch geometry mirrors src/kernels/moe.m
 * (including M1MOE_MOE_PAIR_DOWN, which MUST match the value moe.m and the metallib were built with).
 * The shared branch is suppressed by construction: the router grid has `experts` rows (so the shared
 * logit row is never computed) and gate_up/down run with a grid depth of 8 (the shared slot is depth 8).
 * moe_down only writes the expert-miss mask in its depth-8 branch, so the combine kernel derives the
 * mask itself from the expert table and NaN-poisons a token exactly as moe_combine does.
 *
 * Layout of the ANE surfaces: one row per channel, S fp16 scalars at byte offset 0 of each row, rows
 * `row_bytes` apart (see swiglu.h).  Only the S logical scalars of each row are ever written. */
#ifndef M1MOE_ANE_BAKED_OVERLAP_H
#define M1MOE_ANE_BAKED_OVERLAP_H

#include "../kernels/moe.h"

typedef struct {
    q4_u32 hidden, tokens, pitch /* fp16 elements per ANE row */, reserved;
} overlap_params;

#ifndef __METAL_VERSION__
#import <Metal/Metal.h>
#include <IOSurface/IOSurfaceRef.h>

@class M1Overlap;

typedef enum {
    OVERLAP_SERIAL = 0,     /* produce -> ANE -> routed -> combine, nothing concurrent (cost of the split) */
    OVERLAP_CONCURRENT = 1  /* ANE evaluation runs while CB B is executing on the GPU */
} overlap_mode;

/* All timestamps are CLOCK_UPTIME_RAW nanoseconds (the mach_absolute_time base Metal uses for
 * GPUStartTime/GPUEndTime); index 0/1/2 = CB A produce / CB B routed / CB C combine. */
typedef struct {
    uint64_t begin_ns, encoded_ns, ane_start_ns, ane_end_ns, signal_ns, end_ns;
    uint64_t commit_ns[3], gpu_start_ns[3], gpu_end_ns[3], handler_ns[3];
    BOOL ane_ok;
} overlap_trace;

#ifdef __cplusplus
extern "C" {
#endif

uint64_t overlap_now_ns(void);

/* ane_input/ane_output: IOSurfaces of one compiled ANE function (hidden rows x row_bytes), aliased as
 * shared no-copy MTLBuffers.  `views` MUST be the pointer-equal contents passed to moe_create. The library
 * must contain moe.metal and overlap.metal. Returns nil (+error) when the alias is not possible. */
M1Overlap *overlap_create(id<MTLDevice> device, id<MTLLibrary> library, M1MoE *moe,
                          const moe_resident_views *views, IOSurfaceRef ane_input,
                          IOSurfaceRef ane_output, NSUInteger row_bytes, NSError **error);

/* Individual encoders (caller owns synchronization between the three stages). */
BOOL overlap_encode_produce(M1Overlap *o, id<MTLComputeCommandEncoder> encoder,
                            const moe_buffers *buffers, q4_u32 tokens);
BOOL overlap_encode_routed(M1Overlap *o, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                           id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *buffers,
                           q4_u32 tokens);
BOOL overlap_encode_combine(M1Overlap *o, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> experts,
                            const moe_buffers *buffers, q4_u32 tokens);

/* Full split block on `queue`, synchronous: encodes the three command buffers, runs `evaluate` (one
 * blocking ANE evaluation, returns NO on failure) between the producer and the combine, fills `trace`.
 * On NO the output buffer must not be used. */
BOOL overlap_run(M1Overlap *o, id<MTLCommandQueue> queue, id<MTLBuffer> resident, id<MTLBuffer> slab,
                 id<MTLBuffer> experts, const moe_buffers *buffers, q4_u32 tokens, overlap_mode mode,
                 BOOL (^evaluate)(void), overlap_trace *trace, NSError **error);

#ifdef __cplusplus
}
#endif
#endif
#endif
