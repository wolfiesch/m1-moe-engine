#import "moe.h"
#include <math.h>

_Static_assert(sizeof(moe_resident_views) == 320, "MoE resident ABI");
_Static_assert(sizeof(moe_expert_view) == 128, "MoE expert ABI");
_Static_assert(sizeof(moe_shape) == 16, "MoE shape ABI");
_Static_assert(sizeof(moe_split_verdict) == 52, "MoE split verdict ABI");
_Static_assert(sizeof(moe_batch_grid) == sizeof(MTLDispatchThreadgroupsIndirectArguments), "MoE indirect ABI");
_Static_assert(sizeof(moe_batch_tile) == 12, "MoE tile ABI");

@interface M1MoE : NSObject {
@public
    moe_shape shape;
    moe_resident_views views;
    NSUInteger resident_bytes, simd_threads;
    id<MTLComputePipelineState> router_project, router_project_tokens, router_topk, gate_up, down, combine;
    id<MTLComputePipelineState> router_shared, topk_gate_up_shared_down, down_combine;
    /* moe_router_shared_gate_up's per-token last-router-row counters; zero between dispatches. */
    id<MTLBuffer> router_done;
    id<MTLComputePipelineState> split_classify, split_gate_up, split_down, split_combine;
    id<MTLComputePipelineState> stream_shared_gate_up, stream_shared_down, stream_dense_shared_act, router_project_block;
    id<MTLComputePipelineState> stream_split_gate_up, stream_split_down, stream_scatter_add, zero_f32x4;
    id<MTLComputePipelineState> group_split_route, group_split_classify_route, group_split_gate_up, group_split_down;
    id<MTLComputePipelineState> group_router_shared_gate_up, group_topk_shared_down, group_route, group_gate_up, group_down;
    id<MTLComputePipelineState> hybrid_gate_up, hybrid_down;
    #ifdef M1MOE_MOE_BENCH_STAGES
    id<MTLComputePipelineState> scalar_shared_gate_up, scalar_shared_down;
    #endif
}
@end
@implementation M1MoE
@end

static BOOL contains(NSUInteger length, NSUInteger offset, NSUInteger bytes) {
    return offset <= length && bytes <= length - offset;
}

static BOOL plane(q4_range range, q4_u64 bytes, q4_u64 alignment, q4_u64 *end) {
    if (range.bytes != bytes || range.offset % alignment || range.offset > UINT64_MAX - bytes) return NO;
    q4_u64 limit = range.offset + bytes;
    if (limit > *end) *end = limit;
    return YES;
}

static BOOL affine(q4_affine_view v, q4_u32 rows, q4_u32 cols, BOOL q4_only, q4_u64 *end) {
    if (!rows || !cols || v.rows != rows || v.cols != cols || cols % Q4_GROUP_SIZE ||
        v.group != Q4_GROUP_SIZE || (v.bits != 4 && (q4_only || v.bits != 8))) return NO;
    q4_u64 elements = (q4_u64)rows * cols;
    q4_u64 metadata = elements / Q4_GROUP_SIZE * sizeof(q4_f16_bits);
    return plane(v.q, elements / (8 / v.bits), v.bits, end) &&
           plane(v.scale, metadata, sizeof(q4_f16_bits), end) &&
           plane(v.bias, metadata, sizeof(q4_f16_bits), end);
}

static NSError *moe_error(NSString *reason) {
    return [NSError errorWithDomain:@"M1MoE" code:1 userInfo:@{NSLocalizedDescriptionKey: reason}];
}

#ifdef M1MOE_MOE_BENCH_STAGES
static id<MTLFunction> scalar_shared_function(id<MTLLibrary> library, NSString *name, bool shared, NSError **error) {
    MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
    [constants setConstantValue:&shared type:MTLDataTypeBool withName:@"scalar_shared_only"];
    return [library newFunctionWithName:name constantValues:constants error:error];
}
#endif

static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                             NSString *name, NSError **error) {
    id<MTLFunction> fn = [library newFunctionWithName:name];
    if (!fn) {
        if (error) *error = moe_error([@"Missing Metal function: " stringByAppendingString:name]);
        return nil;
    }
    #ifdef M1MOE_MOE_BENCH_STAGES
    if (fn.functionConstantsDictionary[@"scalar_shared_only"])
        fn = scalar_shared_function(library, name, false, error);
    if (!fn) return nil;
    #endif
    return [device newComputePipelineStateWithFunction:fn error:error];
}

M1MoE *moe_create(id<MTLDevice> device, id<MTLLibrary> library,
                  const moe_resident_views *views, q4_u32 intermediate, NSError **error) {
    if (error) *error = nil;
    q4_u64 end = 0;
    moe_shape shape = {};
    if (views) shape = (moe_shape){views->router.cols, intermediate, views->shared_gate.rows, views->router.rows};
    if (!device || !library || !views || !intermediate || intermediate % Q4_GROUP_SIZE ||
        intermediate > UINT32_MAX / 2 || shape.experts < Q4_ROUTER_K || shape.experts > MOE_MAX_EXPERTS ||
        !affine(views->router, shape.experts, shape.hidden, NO, &end) ||
        !affine(views->shared_router, 1, shape.hidden, NO, &end) ||
        !affine(views->shared_gate, shape.shared_intermediate, shape.hidden, NO, &end) ||
        !affine(views->shared_up, shape.shared_intermediate, shape.hidden, NO, &end) ||
        !affine(views->shared_down, shape.hidden, shape.shared_intermediate, NO, &end) ||
        end > device.maxBufferLength) {
        if (error) *error = moe_error(@"Invalid MoE dimensions or resident Q4/Q8 views");
        return nil;
    }
    M1MoE *moe = [M1MoE new];
    moe->shape = shape;
    moe->views = *views;
    moe->resident_bytes = (NSUInteger)end;
    moe->router_project = pipeline(device, library, @"moe_router_project", error);
    if (!moe->router_project) return nil;
    moe->router_project_tokens = pipeline(device, library, @"moe_router_project_tokens", error);
    if (!moe->router_project_tokens) return nil;
    moe->router_topk = pipeline(device, library, @"moe_router_topk", error);
    if (!moe->router_topk) return nil;
    moe->gate_up = pipeline(device, library, @"moe_gate_up", error);
    if (!moe->gate_up) return nil;
    moe->down = pipeline(device, library, @"moe_down", error);
    if (!moe->down) return nil;
    moe->combine = pipeline(device, library, @"moe_combine", error);
    if (!moe->combine) return nil;
    moe->router_shared = pipeline(device, library, @"moe_router_shared_gate_up", error);
    if (!moe->router_shared) return nil;
    moe->topk_gate_up_shared_down = pipeline(device, library, @"moe_topk_gate_up_shared_down", error);
    if (!moe->topk_gate_up_shared_down) return nil;
    moe->down_combine = pipeline(device, library, @"moe_down_combine", error);
    if (!moe->down_combine) return nil;
    moe->simd_threads = [device supportsFamily:MTLGPUFamilyApple9] ? 128 : 64;
    if (moe->router_project.threadExecutionWidth != 32 || moe->router_topk.threadExecutionWidth != 32 ||
        moe->router_project_tokens.threadExecutionWidth != 32 ||
        moe->router_project_tokens.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->gate_up.threadExecutionWidth != 32 || moe->down.threadExecutionWidth != 32 ||
        moe->router_project.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->gate_up.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->down.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->combine.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->router_shared.threadExecutionWidth != 32 || moe->topk_gate_up_shared_down.threadExecutionWidth != 32 ||
        moe->down_combine.threadExecutionWidth != 32 ||
        moe->router_shared.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->topk_gate_up_shared_down.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->down_combine.maxTotalThreadsPerThreadgroup < 32 * Q4_ROUTER_K) {
        if (error) *error = moe_error(@"MoE requires SIMD32 and the Apple-family threadgroup geometry");
        return nil;
    }
    return moe;
}

M1MoE *moe_create_split(id<MTLDevice> device, id<MTLLibrary> library,
                        const moe_resident_views *views, q4_u32 intermediate, NSError **error) {
    M1MoE *moe = moe_create(device, library, views, intermediate, error);
    if (!moe) return nil;
    moe->split_classify = pipeline(device, library, @"moe_split_classify", error);
    if (!moe->split_classify) return nil;
    moe->split_gate_up = pipeline(device, library, @"moe_split_gate_up", error);
    if (!moe->split_gate_up) return nil;
    moe->split_down = pipeline(device, library, @"moe_split_down", error);
    if (!moe->split_down) return nil;
    moe->split_combine = pipeline(device, library, @"moe_split_combine", error);
    if (!moe->split_combine) return nil;
    moe->stream_shared_gate_up = pipeline(device, library, @"moe_stream_shared_gate_up", error);
    if (!moe->stream_shared_gate_up) return nil;
    moe->stream_shared_down = pipeline(device, library, @"moe_stream_shared_down", error);
    if (!moe->stream_shared_down) return nil;
    moe->stream_dense_shared_act = pipeline(device, library, @"moe_stream_dense_shared_act", error);
    if (!moe->stream_dense_shared_act) return nil;
    moe->router_project_block = pipeline(device, library, @"moe_router_project_block", error);
    if (!moe->router_project_block) return nil;
    moe->stream_split_gate_up = pipeline(device, library, @"moe_stream_split_gate_up", error);
    if (!moe->stream_split_gate_up) return nil;
    moe->stream_split_down = pipeline(device, library, @"moe_stream_split_down", error);
    if (!moe->stream_split_down) return nil;
    moe->stream_scatter_add = pipeline(device, library, @"moe_stream_scatter_add", error);
    if (!moe->stream_scatter_add) return nil;
    moe->zero_f32x4 = pipeline(device, library, @"moe_zero_f32x4", error);
    if (!moe->zero_f32x4) return nil;
    if (moe->split_gate_up.threadExecutionWidth != 32 || moe->split_down.threadExecutionWidth != 32 ||
        moe->stream_shared_gate_up.threadExecutionWidth != 32 || moe->stream_shared_down.threadExecutionWidth != 32 ||
        moe->stream_dense_shared_act.threadExecutionWidth != 32 ||
        moe->stream_dense_shared_act.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->router_project_block.threadExecutionWidth != 32 ||
        moe->router_project_block.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->stream_split_gate_up.threadExecutionWidth != 32 || moe->stream_split_down.threadExecutionWidth != 32 ||
        moe->split_classify.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->split_gate_up.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->split_down.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->split_combine.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->stream_shared_gate_up.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->stream_shared_down.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->stream_split_gate_up.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->stream_split_down.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->stream_scatter_add.maxTotalThreadsPerThreadgroup < moe->simd_threads) {
        if (error) *error = moe_error(@"Split MoE requires SIMD32 and the Apple-family threadgroup geometry");
        return nil;
    }
    return moe;
}

moe_shape moe_get_shape(M1MoE *moe) {
    return moe->shape;
}

M1MoE *moe_create_batched(id<MTLDevice> device, id<MTLLibrary> library,
                          const moe_resident_views *views, q4_u32 intermediate, BOOL split, NSError **error) {
    M1MoE *moe = split ? moe_create_split(device, library, views, intermediate, error)
                      : moe_create(device, library, views, intermediate, error);
    if (!moe) return nil;
    #define BATCH_PIPELINE(field) \
        do { moe->field = pipeline(device, library, @"moe_" #field, error); if (!moe->field) return nil; } while (0)
    if (split) {
        BATCH_PIPELINE(group_split_route);
        BATCH_PIPELINE(group_split_classify_route);
        BATCH_PIPELINE(group_split_gate_up);
        BATCH_PIPELINE(group_split_down);
    } else {
        BATCH_PIPELINE(group_router_shared_gate_up);
        BATCH_PIPELINE(group_topk_shared_down);
        BATCH_PIPELINE(group_route);
        BATCH_PIPELINE(group_gate_up);
        BATCH_PIPELINE(group_down);
    }
    #undef BATCH_PIPELINE
    // Projections (and the grouped router/top-k beside the shared expert) run
    // one SIMD-group row block per simd_threads threadgroup; routing runs one
    // SIMD per expert.
    id<MTLComputePipelineState> projections[] = {split ? moe->group_split_gate_up : moe->group_gate_up,
                                                split ? moe->group_split_down : moe->group_down,
                                                split ? moe->group_split_gate_up : moe->group_router_shared_gate_up,
                                                split ? moe->group_split_down : moe->group_topk_shared_down};
    for (unsigned i = 0; i < 4; ++i) {
        if (projections[i].threadExecutionWidth != 32 ||
            projections[i].maxTotalThreadsPerThreadgroup < moe->simd_threads) {
            if (error) *error = moe_error(@"Grouped MoE requires SIMD32 and Apple-family threadgroup geometry");
            return nil;
        }
    }
    id<MTLComputePipelineState> route = split ? moe->group_split_route : moe->group_route;
    if (route.threadExecutionWidth != 32 || route.maxTotalThreadsPerThreadgroup < 32 ||
        (split && (moe->group_split_classify_route.threadExecutionWidth != 32 ||
                   moe->group_split_classify_route.maxTotalThreadsPerThreadgroup < 256))) {
        if (error) *error = moe_error(@"Unsupported grouped MoE routing geometry");
        return nil;
    }
    return moe;
}

#ifdef M1MOE_MOE_BENCH_STAGES
static id<MTLComputePipelineState> scalar_shared_pipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                                          NSString *name, NSError **error) {
    id<MTLFunction> fn = scalar_shared_function(library, name, true, error);
    return fn ? [device newComputePipelineStateWithFunction:fn error:error] : nil;
}
#endif

M1MoE *moe_create_hybrid(id<MTLDevice> device, id<MTLLibrary> library,
                         const moe_resident_views *views, q4_u32 intermediate, NSError **error) {
    M1MoE *moe = moe_create(device, library, views, intermediate, error);
    if (!moe) return nil;
    moe->hybrid_gate_up = pipeline(device, library, @"moe_hybrid_gate_up", error);
    if (!moe->hybrid_gate_up) return nil;
    moe->hybrid_down = pipeline(device, library, @"moe_hybrid_down", error);
    if (!moe->hybrid_down) return nil;
    if (moe->hybrid_gate_up.threadExecutionWidth != 32 || moe->hybrid_down.threadExecutionWidth != 32 ||
        moe->hybrid_gate_up.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->hybrid_down.maxTotalThreadsPerThreadgroup < moe->simd_threads) {
        if (error) *error = moe_error(@"Hybrid MoE requires SIMD32 and Apple-family threadgroup geometry");
        return nil;
    }
    #ifdef M1MOE_MOE_BENCH_STAGES
    moe->scalar_shared_gate_up = scalar_shared_pipeline(device, library, @"moe_gate_up", error);
    if (!moe->scalar_shared_gate_up) return nil;
    moe->scalar_shared_down = scalar_shared_pipeline(device, library, @"moe_down", error);
    if (!moe->scalar_shared_down) return nil;
    #endif
    return moe;
}

static BOOL append(NSUInteger *cursor, NSUInteger *offset, NSUInteger tokens, NSUInteger stride) {
    NSUInteger bytes;
    if (__builtin_mul_overflow(tokens, stride, &bytes) ||
        bytes > NSUIntegerMax - *cursor || *cursor + bytes > NSUIntegerMax - 255) return NO;
    *offset = *cursor;
    *cursor = (*cursor + bytes + 255) & ~(NSUInteger)255;
    return YES;
}

BOOL moe_workspace_layout(M1MoE *moe, q4_u32 tokens, moe_workspace *out) {
    if (!moe || !out || !tokens) return NO;
    moe_shape s = moe->shape;
    NSUInteger cursor = 0, hidden_bytes = s.hidden * sizeof(float);
    NSUInteger active = (NSUInteger)s.intermediate * Q4_ROUTER_K + s.shared_intermediate;
    if (!append(&cursor, &out->logits, tokens, s.experts * sizeof(float)) ||
        !append(&cursor, &out->shared_logit, tokens, sizeof(float)) ||
        !append(&cursor, &out->shared_gate, tokens, sizeof(float)) ||
        !append(&cursor, &out->topk, tokens, sizeof(q4_router_topk)) ||
        !append(&cursor, &out->activated, tokens, active * sizeof(float)) ||
        !append(&cursor, &out->down, tokens, Q4_ROUTER_K * hidden_bytes) ||
        !append(&cursor, &out->shared, tokens, hidden_bytes) ||
        !append(&cursor, &out->routed, tokens, hidden_bytes) ||
        !append(&cursor, &out->missing, tokens, sizeof(q4_u32))) return NO;
    out->bytes = cursor;
    return YES;
}

typedef struct { NSUInteger lists, tiles, grids; } batch_workspace;

static BOOL batch_tail(moe_shape shape, q4_u32 tokens, moe_workspace *w, batch_workspace *bw) {
    if (tokens == 1) return YES;
    NSUInteger experts = shape.experts, group = MOE_GROUP_TILE_TOKENS;
    // Tiles hold up to MOE_GROUP_TILE_TOKENS rows of one expert, and each
    // routed expert owns at most one partial tile; the bound adds the shared
    // tiles, which split planes plan over every token.
    NSUInteger routed = MIN(experts, tokens * Q4_ROUTER_K);
    NSUInteger tiles = (tokens * Q4_ROUTER_K + (group - 1) * routed) / group + (tokens + group - 1) / group;
    return append(&w->bytes, &bw->lists, experts * tokens, sizeof(q4_u32)) &&
           append(&w->bytes, &bw->tiles, tiles, sizeof(moe_batch_tile)) &&
           append(&w->bytes, &bw->grids, 2, sizeof(moe_batch_grid));
}

BOOL moe_batched_workspace_layout(M1MoE *moe, q4_u32 tokens, moe_workspace *out) {
    batch_workspace bw;
    return moe && (moe->group_split_route || moe->group_route) && tokens <= MOE_BATCH_MAX_TOKENS &&
           moe_workspace_layout(moe, tokens, out) && batch_tail(moe->shape, tokens, out, &bw);
}

BOOL moe_batch_grids_offset(M1MoE *moe, q4_u32 tokens, NSUInteger *out_offset) {
    moe_workspace w;
    batch_workspace bw = {0};
    if (!moe || !out_offset || tokens < 2 || tokens > MOE_BATCH_MAX_TOKENS ||
        !(moe->group_split_route || moe->group_route) ||
        !moe_workspace_layout(moe, tokens, &w) || !batch_tail(moe->shape, tokens, &w, &bw)) return NO;
    *out_offset = bw.grids;
    return YES;
}

BOOL moe_validate_expert(M1MoE *moe, const moe_expert_view *view, NSUInteger slab_bytes) {
    if (!moe || !view) return NO;
    moe_shape s = moe->shape;
    q4_u64 end = 0;
    return affine(view->gate_up, 2 * s.intermediate, s.hidden, YES, &end) &&
           affine(view->down, s.hidden, s.intermediate, YES, &end) && end <= slab_bytes;
}

static BOOL check_buffers(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                          const moe_buffers *b, q4_u32 tokens, moe_workspace *w, BOOL output) {
    if (!b || !encoder || !moe_workspace_layout(moe, tokens, w) || !b->input || !b->workspace ||
        b->input_offset % 16 || b->workspace_offset % 256 || resident.length < moe->resident_bytes ||
        !contains(b->workspace.length, b->workspace_offset, w->bytes)) return NO;
    // The validated workspace, which holds eight times this span, already bounds the multiplication.
    NSUInteger bytes = (NSUInteger)tokens * moe->shape.hidden * sizeof(float);
    return contains(b->input.length, b->input_offset, bytes) &&
           (!output || (b->output && b->output_offset % sizeof(float) == 0 &&
                        contains(b->output.length, b->output_offset, bytes)));
}

static BOOL check_expert_buffers(M1MoE *moe, id<MTLBuffer> slab, id<MTLBuffer> experts) {
    return slab && experts.length >= moe->shape.experts * sizeof(moe_expert_view);
}

static BOOL split_plane(q4bp_range r, q4_u64 bytes, q4_u64 alignment, q4_u64 *end) {
    return r.offset >= *end && plane((q4_range){r.offset, r.bytes}, bytes, alignment, end);
}

static BOOL split_matrix(q4bp_matrix m, q4_u32 rows, q4_u32 cols, BOOL superscale, q4_u32 lo_bits,
                         q4_u64 *hi_end, q4_u64 *lo_end) {
    if (m.rows != rows || m.cols != cols) return NO;
    q4_u64 elements = (q4_u64)rows * cols;
    q4_u64 meta = elements / Q4BP_GROUP_SIZE;
    q4_u64 align = superscale ? 256 : sizeof(q4_f16_bits);
    if (!split_plane(m.hi, elements / 4, align, hi_end) ||
        !split_plane(m.scale, superscale ? meta : meta * sizeof(q4_f16_bits), align, hi_end) ||
        !split_plane(m.bias, superscale ? meta : meta * sizeof(q4_f16_bits), align, hi_end) ||
        !split_plane(m.lo, elements * lo_bits / 8, lo_bits == 1 ? 1 : sizeof(uint16_t), lo_end))
        return NO;
    if (superscale)
        return split_plane(m.scale_max, (q4_u64)rows * sizeof(q4_f16_bits), align, hi_end) &&
               split_plane(m.bias_max, (q4_u64)rows * sizeof(q4_f16_bits), align, hi_end);
    return !(m.scale_max.offset || m.scale_max.bytes || m.bias_max.offset || m.bias_max.bytes);
}

// F16 layouts: v1 (lo2 on both matrices, or the all-zero legacy initializer)
// and v3 (lo1 on gate_up, lo2 on down).
static BOOL split_f16_layout(const q4bp_geometry *g) {
    if (!g->scale_format && !g->lo_bits && !g->expert_align) return !g->down_lo_bits;
    if (g->scale_format != Q4BP_SCALE_F16 || g->expert_align != Q4BP_PAGE_BYTES) return NO;
    return g->lo_bits == Q4BP_PLANE_BITS ? !g->down_lo_bits
                                         : g->lo_bits == 1 && g->down_lo_bits == Q4BP_PLANE_BITS;
}

static q4_u32 split_lo_bits(const q4bp_geometry *g, BOOL down) {
    return q4bp_matrix_lo_bits(g->lo_bits, g->down_lo_bits, down);
}

static BOOL check_split_buffers(M1MoE *moe, const moe_split_buffers *split, q4_u32 tokens) {
    if (!moe->split_classify || !split || !split->geometry || !split->high || !split->ready || !split->verdicts)
        return NO;
    if (!isfinite(split->midpoint_gain) || split->midpoint_gain < 0.0f) return NO;
    moe_shape s = moe->shape;
    if ((split->policy != MOE_SPLIT_BOUNDED_BOTTOM && split->policy != MOE_SPLIT_RESEARCH_ACTUAL_MISSES) ||
        (split->policy == MOE_SPLIT_RESEARCH_ACTUAL_MISSES && (split->whole_expert_lru || !split->high_present)))
        return NO;
    if (split->high_present && (split->high_present_offset % sizeof(q4_u32) ||
        !contains(split->high_present.length, split->high_present_offset, s.experts * sizeof(q4_u32))))
        return NO;
    const q4bp_geometry *g = split->geometry;
    const q4_u32 high_slots = split->whole_expert_lru ? split->low_slots : s.experts;
    BOOL superscale = g->scale_format == Q4BP_SCALE_U8_SUPERSCALE;
    q4_u64 expert_align = Q4BP_PAGE_BYTES;
    if (superscale) {
        if (split->policy != MOE_SPLIT_RESEARCH_ACTUAL_MISSES) return NO;
        // Records have 256-byte plane alignment, but the whole high layer
        // must still have a page-sized mapping length.
        if (g->hi_record_bytes % 256) return NO;
        if ((g->hi_record_bytes % Q4BP_PAGE_BYTES) * s.experts % Q4BP_PAGE_BYTES == 0)
            expert_align = 256;
        if (g->lo_bits != 1 || g->down_lo_bits || g->expert_align != expert_align ||
            g->hi_stride < g->hi_record_bytes || g->hi_stride - g->hi_record_bytes >= expert_align)
            return NO;
    } else if (!split_f16_layout(g)) {
        return NO;
    }
    q4_u64 hi_end = 0, lo_end = 0;
    if (g->experts != s.experts || g->hidden != s.hidden || g->inter != s.intermediate ||
        g->group != Q4BP_GROUP_SIZE || g->plane_bits != Q4BP_PLANE_BITS ||
        !g->hi_stride || g->hi_stride % expert_align ||
        !g->lo_stride || g->lo_stride % Q4BP_PAGE_BYTES ||
        !split_matrix(g->gate_up, 2 * s.intermediate, s.hidden, superscale, split_lo_bits(g, NO), &hi_end, &lo_end) ||
        !split_matrix(g->down, s.hidden, s.intermediate, superscale, split_lo_bits(g, YES), &hi_end, &lo_end) ||
        hi_end > g->hi_record_bytes || g->hi_record_bytes > g->hi_stride ||
        lo_end > g->lo_blob_bytes || g->lo_blob_bytes > g->lo_stride ||
        (split->whole_expert_lru && split->high_offset != 0) ||
        split->high_offset % Q4BP_PAGE_BYTES || split->high_offset > split->high.length ||
        high_slots > (split->high.length - split->high_offset) / g->hi_stride ||
        (split->low_slots && (!split->low || split->low_slots > split->low.length / g->lo_stride)))
        return NO;
    return split->ready_offset % sizeof(q4_u32) == 0 &&
           contains(split->ready.length, split->ready_offset, s.experts * sizeof(q4_u32)) &&
           split->verdicts_offset % sizeof(q4_u32) == 0 &&
           contains(split->verdicts.length, split->verdicts_offset, (NSUInteger)tokens * sizeof(moe_split_verdict)) &&
           (split->whole_expert_lru || split->policy != MOE_SPLIT_BOUNDED_BOTTOM || !split->eligible ||
            (split->eligible_offset % sizeof(q4_u32) == 0 &&
             contains(split->eligible.length, split->eligible_offset, (NSUInteger)tokens * sizeof(q4_u32))));
}

static void rows(id<MTLComputeCommandEncoder> e, NSUInteger threads, NSUInteger n,
                 q4_u32 tokens, NSUInteger slots) {
    NSUInteger simds = threads / 32;
    [e dispatchThreadgroups:MTLSizeMake((n + simds - 1) / simds, tokens, slots)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

#define WORK(arg, member) [e setBuffer:b->workspace offset:b->workspace_offset + w->member atIndex:arg]
#define BUFFER(arg, buf) [e setBuffer:(buf) offset:0 atIndex:arg]
#define BYTES(arg, value) [e setBytes:&(value) length:sizeof(value) atIndex:arg]

static void encode_project(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                           const moe_buffers *b, q4_u32 tokens, const moe_workspace *w) {
    BOOL blocked = tokens > 1;
    [e setComputePipelineState:blocked ? moe->router_project_tokens : moe->router_project];
    BUFFER(0, resident);
    [e setBuffer:b->input offset:b->input_offset atIndex:1];
    WORK(2, logits);
    WORK(3, shared_logit);
    BYTES(4, moe->views);
    WORK(5, shared_gate);
    if (blocked) BYTES(6, tokens);
    q4_u32 blocks = blocked ? (tokens + MOE_ROUTER_TOKENS - 1) / MOE_ROUTER_TOKENS : 1;
    rows(e, moe->simd_threads, (NSUInteger)moe->shape.experts + 1, blocked ? blocks : tokens, 1);
}

static void encode_topk(M1MoE *moe, id<MTLComputeCommandEncoder> e, const moe_buffers *b,
                        q4_u32 tokens, const moe_workspace *w) {
    [e setComputePipelineState:moe->router_topk];
    WORK(0, logits);
    WORK(1, topk);
    BYTES(2, moe->shape.experts);
    [e dispatchThreadgroups:MTLSizeMake(tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static void encode_router(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                          const moe_buffers *b, q4_u32 tokens, const moe_workspace *w) {
    encode_project(moe, e, resident, b, tokens, w);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_topk(moe, e, b, tokens, w);
}

static void bind_experts(id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident, id<MTLBuffer> slab,
                         id<MTLBuffer> experts, const moe_buffers *b, const moe_workspace *w) {
    BUFFER(0, resident);
    BUFFER(1, slab);
    BUFFER(2, experts);
    WORK(3, topk);
}

static void encode_gate_up(M1MoE *moe, id<MTLComputeCommandEncoder> e, const moe_buffers *b,
                           q4_u32 tokens, const moe_workspace *w, NSUInteger slots,
                           id<MTLComputePipelineState> state) {
    [e setComputePipelineState:state];
    [e setBuffer:b->input offset:b->input_offset atIndex:4];
    WORK(5, activated);
    BYTES(6, moe->views);
    BYTES(7, moe->shape);
    NSUInteger n = slots == Q4_ROUTER_K ? moe->shape.intermediate : slots == 1 ? moe->shape.shared_intermediate
                                  : MAX(moe->shape.intermediate, moe->shape.shared_intermediate);
    rows(e, moe->simd_threads, n, tokens, slots);
}

static void encode_down(M1MoE *moe, id<MTLComputeCommandEncoder> e, const moe_buffers *b,
                        q4_u32 tokens, const moe_workspace *w, NSUInteger slots,
                        id<MTLComputePipelineState> state) {
    [e setComputePipelineState:state];
    WORK(4, activated);
    WORK(5, down);
    WORK(6, shared);
    BYTES(7, moe->views.shared_down);
    BYTES(8, moe->shape);
    WORK(9, missing);
    rows(e, moe->simd_threads, moe->shape.hidden / MOE_DOWN_ROWS_PER_SIMD, tokens, slots);
}

static void encode_tiled_shared(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                                 id<MTLBuffer> experts, const moe_buffers *b, q4_u32 tokens,
                                 const moe_workspace *w, BOOL down) {
    [e setComputePipelineState:down ? moe->hybrid_down : moe->hybrid_gate_up];
    BUFFER(0, resident);
    if (down) {
        WORK(1, activated);
        WORK(2, shared);
        BUFFER(6, experts);
        WORK(7, topk);
        WORK(8, missing);
    } else {
        [e setBuffer:b->input offset:b->input_offset atIndex:1];
        WORK(2, activated);
    }
    BYTES(3, moe->views);
    BYTES(4, moe->shape);
    BYTES(5, tokens);
    q4_u32 tiles = (tokens - 1) / MOE_BATCH_TILE_TOKENS + 1;
    rows(e, moe->simd_threads, down ? moe->shape.hidden / MOE_DOWN_ROWS_PER_SIMD : moe->shape.shared_intermediate,
         tiles, 1);
}

static void encode_combine(M1MoE *moe, id<MTLComputeCommandEncoder> e, const moe_buffers *b,
                           q4_u32 tokens, const moe_workspace *w, const moe_split_buffers *split) {
    [e setComputePipelineState:split ? moe->split_combine : moe->combine];
    WORK(0, topk);
    WORK(1, shared_gate);
    WORK(2, down);
    WORK(3, shared);
    WORK(4, routed);
    [e setBuffer:b->output offset:b->output_offset atIndex:5];
    if (split) {
        [e setBuffer:split->verdicts offset:split->verdicts_offset atIndex:6];
        const float gain = split->midpoint_gain == 0.0f ? 1.0f : split->midpoint_gain;
        BYTES(8, gain);
        const q4_u32 ak = (split->active_k > 0 && split->active_k < Q4_ROUTER_K) ? split->active_k : Q4_ROUTER_K;
        BYTES(9, ak);
    } else {
        WORK(6, missing);
    }
    BYTES(7, moe->shape.hidden);
    [e dispatchThreads:MTLSizeMake(moe->shape.hidden, tokens, 1)
        threadsPerThreadgroup:MTLSizeMake(moe->simd_threads, 1, 1)];
}

static void encode_experts(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                           id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *b,
                           q4_u32 tokens, const moe_workspace *w) {
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    bind_experts(e, resident, slab, experts, b, w);
    encode_gate_up(moe, e, b, tokens, w, Q4_ROUTER_K + 1, moe->gate_up);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_down(moe, e, b, tokens, w, Q4_ROUTER_K + 1, moe->down);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_combine(moe, e, b, tokens, w, NULL);
}

/* Grows the counter buffer encode_dense's router election needs. Fresh counters start at
 * zero; every completed dispatch leaves them at zero again. */
static BOOL ensure_router_done(M1MoE *moe, id<MTLDevice> device, q4_u32 tokens) {
    NSUInteger bytes = (NSUInteger)tokens * sizeof(uint32_t);
    if (moe->router_done.length >= bytes) return YES;
    id<MTLBuffer> buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buffer) return NO;
    memset(buffer.contents, 0, bytes);
    buffer.label = @"MoE router counters";
    moe->router_done = buffer;
    return YES;
}

// moe_encode's schedule (see moe_router_shared_gate_up): the shared expert's gate/up runs beside
// the router (whose last-finishing row selects top-k), its down beside the routed gate/up, and
// routed down folds into the combine. Outputs match encode_router + encode_experts bitwise,
// including the per-slot `down` scratch.
static void encode_dense(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                         id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *b,
                         q4_u32 tokens, const moe_workspace *w, unsigned phases) {
    const moe_shape s = moe->shape;
    const NSUInteger simds = moe->simd_threads / 32;
    const MTLSize group = MTLSizeMake(moe->simd_threads, 1, 1);
    if (phases & 1u) {
    [e setComputePipelineState:moe->router_shared];
    BUFFER(0, resident);
    [e setBuffer:b->input offset:b->input_offset atIndex:1];
    WORK(2, logits);
    WORK(3, shared_logit);
    BYTES(4, moe->views);
    WORK(5, shared_gate);
    WORK(6, activated);
    BYTES(7, moe->shape);
    WORK(8, topk);
    BUFFER(9, moe->router_done);
    NSUInteger router_groups = ((NSUInteger)s.experts + simds) / simds;
    NSUInteger shared_groups = (s.shared_intermediate + simds - 1) / simds;
    [e dispatchThreadgroups:MTLSizeMake(router_groups + shared_groups, tokens, 1) threadsPerThreadgroup:group];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    if (phases & 2u) {
    [e setComputePipelineState:moe->topk_gate_up_shared_down];
    bind_experts(e, resident, slab, experts, b, w);
    [e setBuffer:b->input offset:b->input_offset atIndex:4];
    WORK(5, activated);
    BYTES(6, moe->views);
    BYTES(7, moe->shape);
    WORK(8, shared);
    WORK(9, missing);
    NSUInteger routed_groups = Q4_ROUTER_K * ((s.intermediate + simds - 1) / simds);
    NSUInteger down_groups = (s.hidden / MOE_DOWN_ROWS_PER_SIMD + simds - 1) / simds;
    [e dispatchThreadgroups:MTLSizeMake(routed_groups + down_groups, tokens, 1) threadsPerThreadgroup:group];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    if (!(phases & 4u)) return;
    [e setComputePipelineState:moe->down_combine];
    BUFFER(0, slab);
    BUFFER(1, experts);
    WORK(2, topk);
    WORK(3, activated);
    WORK(4, shared);
    WORK(5, shared_gate);
    WORK(6, routed);
    [e setBuffer:b->output offset:b->output_offset atIndex:7];
    BYTES(8, moe->shape);
    WORK(9, down);
    [e dispatchThreadgroups:MTLSizeMake(s.hidden / MOE_DOWN_COMBINE_ROWS, tokens, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * Q4_ROUTER_K, 1, 1)];
}

static void encode_split_classify(M1MoE *moe, id<MTLComputeCommandEncoder> e, const moe_split_buffers *split,
                                  const moe_buffers *b, q4_u32 tokens, const moe_workspace *w) {
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:moe->split_classify];
    WORK(0, topk);
    [e setBuffer:split->ready offset:split->ready_offset atIndex:1];
    // The readiness table supplies the unused binding in exact-only mode.
    q4_u32 eligible = !split->whole_expert_lru && split->policy == MOE_SPLIT_BOUNDED_BOTTOM && split->eligible != nil;
    [e setBuffer:eligible ? split->eligible : split->ready
           offset:eligible ? split->eligible_offset : split->ready_offset atIndex:2];
    [e setBuffer:split->verdicts offset:split->verdicts_offset atIndex:3];
    WORK(4, missing);
    BYTES(5, moe->shape.experts);
    BYTES(6, split->low_slots);
    BYTES(7, split->layer);
    BYTES(8, eligible);
    q4_u32 presence = split->high_present != nil, policy = split->policy;
    [e setBuffer:presence ? split->high_present : split->ready
           offset:presence ? split->high_present_offset : split->ready_offset atIndex:9];
    BYTES(10, presence);
    BYTES(11, policy);
    [e dispatchThreads:MTLSizeMake(tokens, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(moe->simd_threads, 1, 1)];
}

static void encode_split_experts(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                                 const moe_split_buffers *split, const moe_buffers *b,
                                 q4_u32 tokens, const moe_workspace *w) {
    const q4_u32 ak = (split->active_k > 0 && split->active_k < Q4_ROUTER_K) ? split->active_k : Q4_ROUTER_K;
    const q4_u32 whole_expert_lru = split->whole_expert_lru;
    encode_split_classify(moe, e, split, b, tokens, w);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:moe->split_gate_up];
    BUFFER(0, resident);
    [e setBuffer:split->high offset:split->high_offset atIndex:1];
    // Zero low slots can only produce a midpoint or a replay; neither reads low.
    BUFFER(2, split->low ?: split->high);
    [e setBuffer:split->ready offset:split->ready_offset atIndex:3];
    [e setBuffer:split->verdicts offset:split->verdicts_offset atIndex:4];
    BYTES(5, *split->geometry);
    [e setBuffer:b->input offset:b->input_offset atIndex:6];
    WORK(7, activated);
    BYTES(8, moe->views);
    BYTES(9, moe->shape);
    BYTES(10, ak);
    BYTES(11, whole_expert_lru);
    rows(e, moe->simd_threads, MAX(moe->shape.intermediate, moe->shape.shared_intermediate), tokens, ak + 1);

    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:moe->split_down];
    WORK(6, activated);
    WORK(7, down);
    WORK(8, shared);
    BYTES(9, moe->views.shared_down);
    BYTES(10, moe->shape);
    BYTES(11, ak);
    BYTES(12, whole_expert_lru);
    rows(e, moe->simd_threads, moe->shape.hidden / MOE_DOWN_ROWS_PER_SIMD, tokens, ak + 1);

    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_combine(moe, e, b, tokens, w, split);
}

#define BATCH(arg, member) [e setBuffer:b->workspace offset:b->workspace_offset + bw->member atIndex:arg]
// One dispatch: per-expert token lists, tiles and the indirect grids of both
// projections. Resident experts (experts non-nil) also record native misses;
// split planes (experts nil) read the classifier's replay masks instead and
// plan the shared expert's tiles as well.
static void encode_group_route(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> experts,
                               const moe_buffers *b, q4_u32 tokens, const moe_workspace *w,
                               const batch_workspace *bw, q4_u32 active_k) {
    // A lane group spans one lane per eight-column code word, up to 32, and
    // owns MOE_GROUP_GATE_UP_ROWS intermediate rows or MOE_GROUP_DOWN_PAIRS
    // hidden row pairs. Split grids also cover the shared expert's rows.
    const BOOL split = experts == nil;
    q4_u32 simds = (q4_u32)moe->simd_threads / 32;
    q4_u32 gate_rows = split ? MAX(moe->shape.intermediate, moe->shape.shared_intermediate) : moe->shape.intermediate;
    q4_u32 gate_pairs = 32 / MIN(moe->shape.hidden / 8, 32u) * simds * MOE_GROUP_GATE_UP_ROWS;
    q4_u32 down_pairs = 32 / MIN(gate_rows / 8, 32u) * simds * MOE_GROUP_DOWN_PAIRS;
    q4_u32 row_groups[] = {(gate_rows + gate_pairs - 1) / gate_pairs,
                           (moe->shape.hidden / 2 + down_pairs - 1) / down_pairs};
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:split ? moe->group_split_route : moe->group_route];
    WORK(0, topk);
    if (!split) BUFFER(1, experts);
    WORK(2, missing);
    BATCH(3, lists);
    BATCH(4, tiles);
    BATCH(5, grids);
    BYTES(6, tokens);
    BYTES(7, moe->shape.experts);
    BYTES(8, row_groups);
    if (split) BYTES(9, active_k);
    [e dispatchThreadgroups:MTLSizeMake(moe->shape.experts + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}
// The shared expert beside the router: phase 1 projects the router and the
// shared gate/up, phase 2 runs top-k and the shared down (grid y: token tiles).
static void encode_group_shared(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                                const moe_buffers *b, q4_u32 tokens, const moe_workspace *w, unsigned phases) {
    const moe_shape s = moe->shape;
    const NSUInteger simds = moe->simd_threads / 32, tiles = (tokens + MOE_GROUP_SHARED_TOKENS - 1) / MOE_GROUP_SHARED_TOKENS;
    const MTLSize threads = MTLSizeMake(moe->simd_threads, 1, 1);
    if (phases & 1u) {
        NSUInteger router = ((NSUInteger)s.experts + 1) *
                            ((MOE_GROUP_SHARED_TOKENS + MOE_ROUTER_TOKENS - 1) / MOE_ROUTER_TOKENS);
        NSUInteger rows = 32 / MIN(s.hidden / 8, 32u) * MOE_GROUP_GATE_UP_ROWS * simds;
        [e setComputePipelineState:moe->group_router_shared_gate_up];
        BUFFER(0, resident);
        [e setBuffer:b->input offset:b->input_offset atIndex:1];
        WORK(2, logits);
        WORK(3, shared_logit);
        BYTES(4, moe->views);
        WORK(5, shared_gate);
        WORK(6, activated);
        BYTES(7, moe->shape);
        BYTES(8, tokens);
        [e dispatchThreadgroups:MTLSizeMake((router + simds - 1) / simds + (s.shared_intermediate + rows - 1) / rows,
                                            tiles, 1)
          threadsPerThreadgroup:threads];
    }
    if (phases & 2u) {
        NSUInteger pairs = 32 / MIN(s.shared_intermediate / 8, 32u) * MOE_GROUP_DOWN_PAIRS * simds;
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:moe->group_topk_shared_down];
        BUFFER(0, resident);
        WORK(1, logits);
        WORK(2, topk);
        WORK(3, activated);
        WORK(4, shared);
        BYTES(5, moe->views.shared_down);
        BYTES(6, moe->shape);
        BYTES(7, tokens);
        [e dispatchThreadgroups:MTLSizeMake((MOE_GROUP_SHARED_TOKENS + simds - 1) / simds + (s.hidden / 2 + pairs - 1) / pairs,
                                            tiles, 1)
          threadsPerThreadgroup:threads];
    }
}

static void encode_group_experts(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                                 id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *b,
                                 q4_u32 tokens, const moe_workspace *w, const batch_workspace *bw,
                                 unsigned phases) {
    MTLSize threads = MTLSizeMake(moe->simd_threads, 1, 1);
    NSUInteger grids = b->workspace_offset + bw->grids;
    if (phases & 4u) encode_group_route(moe, e, experts, b, tokens, w, bw, Q4_ROUTER_K);

    if (phases & 8u) {
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:moe->group_gate_up];
        bind_experts(e, resident, slab, experts, b, w);
        BATCH(3, lists);
        [e setBuffer:b->input offset:b->input_offset atIndex:4];
        WORK(5, activated);
        BYTES(6, moe->views);
        BYTES(7, moe->shape);
        BATCH(8, tiles);
        BYTES(9, tokens);
        [e dispatchThreadgroupsWithIndirectBuffer:b->workspace indirectBufferOffset:grids threadsPerThreadgroup:threads];
    }

    if (phases & 16u) {
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:moe->group_down];
        bind_experts(e, resident, slab, experts, b, w);
        BATCH(3, lists);
        WORK(4, activated);
        WORK(5, down);
        WORK(6, shared);
        BYTES(7, moe->shape);
        BATCH(8, tiles);
        BYTES(9, tokens);
        BYTES(10, moe->views.shared_down);
        [e dispatchThreadgroupsWithIndirectBuffer:b->workspace indirectBufferOffset:grids + sizeof(moe_batch_grid)
                           threadsPerThreadgroup:threads];
    }

    if (!(phases & 32u)) return;
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_combine(moe, e, b, tokens, w, NULL);
}

static void encode_group_split_classify_route(M1MoE *moe, id<MTLComputeCommandEncoder> e,
                                              const moe_split_buffers *split, const moe_buffers *b,
                                              q4_u32 tokens, const moe_workspace *w,
                                              const batch_workspace *bw, q4_u32 active_k) {
    const q4_u32 simds = (q4_u32)moe->simd_threads / 32;
    const q4_u32 gate_rows = MAX(moe->shape.intermediate, moe->shape.shared_intermediate);
    const q4_u32 gate_pairs = 32 / MIN(moe->shape.hidden / 8, 32u) * simds * MOE_GROUP_GATE_UP_ROWS;
    const q4_u32 down_pairs = 32 / MIN(gate_rows / 8, 32u) * simds * MOE_GROUP_DOWN_PAIRS;
    const q4_u32 eligible = !split->whole_expert_lru && split->policy == MOE_SPLIT_BOUNDED_BOTTOM && split->eligible != nil;
    const q4_u32 presence = split->high_present != nil;
    const moe_split_classify_route_args args = {
        .tokens = tokens, .expert_count = moe->shape.experts,
        .low_slots = split->low_slots, .layer = split->layer,
        .has_eligibility = eligible, .has_presence = presence,
        .policy = split->policy, .active_k = active_k,
        .row_groups_x = (gate_rows + gate_pairs - 1) / gate_pairs,
        .row_groups_y = (moe->shape.hidden / 2 + down_pairs - 1) / down_pairs,
    };
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:moe->group_split_classify_route];
    WORK(0, topk);
    [e setBuffer:split->ready offset:split->ready_offset atIndex:1];
    [e setBuffer:eligible ? split->eligible : split->ready
           offset:eligible ? split->eligible_offset : split->ready_offset atIndex:2];
    [e setBuffer:split->verdicts offset:split->verdicts_offset atIndex:3];
    WORK(4, missing);
    BATCH(5, lists);
    BATCH(6, tiles);
    BATCH(7, grids);
    [e setBuffer:presence ? split->high_present : split->ready
           offset:presence ? split->high_present_offset : split->ready_offset atIndex:8];
    BYTES(9, args);
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// Routed and shared experts over split planes after the router: classify,
// per-expert tiles, both projections and the combine. Every expert tile
// reads its weights once for up to MOE_GROUP_TILE_TOKENS rows.
static void encode_group_split_experts(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                                       const moe_split_buffers *split, const moe_buffers *b, q4_u32 tokens,
                                       const moe_workspace *w, const batch_workspace *bw) {
    MTLSize threads = MTLSizeMake(moe->simd_threads, 1, 1);
    NSUInteger grids = b->workspace_offset + bw->grids;
    const q4_u32 ak = (split->active_k > 0 && split->active_k < Q4_ROUTER_K) ? split->active_k : Q4_ROUTER_K;
    const q4_u32 whole_expert_lru = split->whole_expert_lru;
    if (tokens <= 32 && moe->group_split_classify_route) {
        encode_group_split_classify_route(moe, e, split, b, tokens, w, bw, ak);
    } else {
        encode_split_classify(moe, e, split, b, tokens, w);
        encode_group_route(moe, e, nil, b, tokens, w, bw, ak);
    }

    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:moe->group_split_gate_up];
    BUFFER(0, resident);
    [e setBuffer:split->high offset:split->high_offset atIndex:1];
    // Zero low slots can only produce a midpoint or a replay; neither reads low.
    [e setBuffer:split->low ?: split->high offset:0 atIndex:2];
    [e setBuffer:split->ready offset:split->ready_offset atIndex:3];
    BATCH(4, lists);
    [e setBuffer:b->input offset:b->input_offset atIndex:5];
    WORK(6, activated);
    BYTES(7, moe->views);
    BYTES(8, moe->shape);
    BATCH(9, tiles);
    BYTES(10, tokens);
    BYTES(11, *split->geometry);
    BYTES(12, whole_expert_lru);
    [e dispatchThreadgroupsWithIndirectBuffer:b->workspace indirectBufferOffset:grids threadsPerThreadgroup:threads];

    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:moe->group_split_down];
    WORK(5, activated);
    WORK(6, down);
    WORK(7, shared);
    BYTES(12, moe->views.shared_down);
    BYTES(13, whole_expert_lru);
    [e dispatchThreadgroupsWithIndirectBuffer:b->workspace indirectBufferOffset:grids + sizeof(moe_batch_grid)
                       threadsPerThreadgroup:threads];

    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_combine(moe, e, b, tokens, w, split);
}

static void encode_batched(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                           id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *b, q4_u32 tokens,
                           const moe_workspace *w, const batch_workspace *bw) {
    encode_group_shared(moe, e, resident, b, tokens, w, 3u);
    encode_group_experts(moe, e, resident, slab, experts, b, tokens, w, bw, ~0u);
}
#undef BATCH
#undef WORK
#undef BUFFER
#undef BYTES

BOOL moe_encode_router(M1MoE *moe, id<MTLComputeCommandEncoder> encoder,
                       id<MTLBuffer> resident, const moe_buffers *b, q4_u32 tokens) {
    moe_workspace w;
    if (!check_buffers(moe, encoder, resident, b, tokens, &w, NO)) return NO;
    encode_router(moe, encoder, resident, b, tokens, &w);
    return YES;
}

BOOL moe_encode_experts(M1MoE *moe, id<MTLComputeCommandEncoder> encoder,
                        id<MTLBuffer> resident, id<MTLBuffer> slab, id<MTLBuffer> experts,
                        const moe_buffers *b, q4_u32 tokens) {
    moe_workspace w;
    if (!check_buffers(moe, encoder, resident, b, tokens, &w, YES) ||
        !check_expert_buffers(moe, slab, experts)) return NO;
    encode_experts(moe, encoder, resident, slab, experts, b, tokens, &w);
    return YES;
}

BOOL moe_encode(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *b, q4_u32 tokens) {
    moe_workspace w;
    if (!check_buffers(moe, encoder, resident, b, tokens, &w, YES) ||
        !check_expert_buffers(moe, slab, experts) || !ensure_router_done(moe, encoder.device, tokens)) return NO;
    encode_dense(moe, encoder, resident, slab, experts, b, tokens, &w, 7u);
    return YES;
}

BOOL moe_encode_hybrid(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                       id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *b, q4_u32 tokens) {
    moe_workspace w;
    if (!moe || !moe->hybrid_gate_up || !check_buffers(moe, e, resident, b, tokens, &w, YES) ||
        !check_expert_buffers(moe, slab, experts)) return NO;
    encode_router(moe, e, resident, b, tokens, &w);
    if (tokens == 1) {
        encode_experts(moe, e, resident, slab, experts, b, tokens, &w);
        return YES;
    }
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    bind_experts(e, resident, slab, experts, b, &w);
    encode_gate_up(moe, e, b, tokens, &w, Q4_ROUTER_K, moe->gate_up);
    encode_tiled_shared(moe, e, resident, experts, b, tokens, &w, NO);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    bind_experts(e, resident, slab, experts, b, &w);
    encode_down(moe, e, b, tokens, &w, Q4_ROUTER_K, moe->down);
    encode_tiled_shared(moe, e, resident, experts, b, tokens, &w, YES);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_combine(moe, e, b, tokens, &w, NULL);
    return YES;
}

BOOL moe_encode_split_experts(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                              const moe_split_buffers *split, const moe_buffers *b, q4_u32 tokens) {
    moe_workspace w;
    if (!check_buffers(moe, encoder, resident, b, tokens, &w, YES) ||
        !check_split_buffers(moe, split, tokens)) return NO;
    encode_split_experts(moe, encoder, resident, split, b, tokens, &w);
    return YES;
}

BOOL moe_encode_split(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                      const moe_split_buffers *split, const moe_buffers *b, q4_u32 tokens) {
    moe_workspace w;
    if (!check_buffers(moe, encoder, resident, b, tokens, &w, YES) ||
        !check_split_buffers(moe, split, tokens)) return NO;
    encode_router(moe, encoder, resident, b, tokens, &w);
    encode_split_experts(moe, encoder, resident, split, b, tokens, &w);
    return YES;
}

BOOL moe_encode_batched(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                        id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *b, q4_u32 tokens) {
    moe_workspace w;
    batch_workspace bw;
    if (!moe || !moe->group_route || tokens > MOE_BATCH_MAX_TOKENS) return NO;
    if (tokens == 1) return moe_encode(moe, encoder, resident, slab, experts, b, tokens);
    if (!check_buffers(moe, encoder, resident, b, tokens, &w, YES) ||
        !check_expert_buffers(moe, slab, experts) ||
        !batch_tail(moe->shape, tokens, &w, &bw) ||
        !contains(b->workspace.length, b->workspace_offset, w.bytes)) return NO;
    encode_batched(moe, encoder, resident, slab, experts, b, tokens, &w, &bw);
    return YES;
}

static BOOL batch_split_ready(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                              const moe_split_buffers *split, const moe_buffers *b, q4_u32 tokens,
                              moe_workspace *w, batch_workspace *bw) {
    return check_buffers(moe, encoder, resident, b, tokens, w, YES) &&
           check_split_buffers(moe, split, tokens) &&
           batch_tail(moe->shape, tokens, w, bw) &&
           contains(b->workspace.length, b->workspace_offset, w->bytes);
}

BOOL moe_encode_batched_split(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                              const moe_split_buffers *split, const moe_buffers *b, q4_u32 tokens) {
    moe_workspace w;
    batch_workspace bw;
    if (!moe || !moe->group_split_route || tokens > MOE_BATCH_MAX_TOKENS) return NO;
    if (tokens == 1) return moe_encode_split(moe, encoder, resident, split, b, tokens);
    if (!batch_split_ready(moe, encoder, resident, split, b, tokens, &w, &bw)) return NO;
    encode_router(moe, encoder, resident, b, tokens, &w);
    encode_group_split_experts(moe, encoder, resident, split, b, tokens, &w, &bw);
    return YES;
}

BOOL moe_encode_batched_split_experts(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                                      const moe_split_buffers *split, const moe_buffers *b, q4_u32 tokens) {
    moe_workspace w;
    batch_workspace bw;
    if (!moe || !moe->group_split_route || tokens > MOE_BATCH_MAX_TOKENS) return NO;
    if (tokens == 1) return moe_encode_split_experts(moe, encoder, resident, split, b, tokens);
    if (!batch_split_ready(moe, encoder, resident, split, b, tokens, &w, &bw)) return NO;
    encode_group_split_experts(moe, encoder, resident, split, b, tokens, &w, &bw);
    return YES;
}

typedef struct {
    NSUInteger logits, shared_logit, shared_gate, shared_act, bytes;
} stream_router_shared_layout;

static BOOL stream_router_shared_layout_compute(M1MoE *moe, q4_u32 tokens, stream_router_shared_layout *out) {
    if (!moe || !out || !tokens) return NO;
    const moe_shape s = moe->shape;
    NSUInteger cursor = 0;
    if (!append(&cursor, &out->logits, tokens, s.experts * sizeof(float)) ||
        !append(&cursor, &out->shared_logit, tokens, sizeof(float)) ||
        !append(&cursor, &out->shared_gate, tokens, sizeof(float)) ||
        !append(&cursor, &out->shared_act, tokens, (NSUInteger)s.shared_intermediate * sizeof(float)))
        return NO;
    out->bytes = cursor;
    return YES;
}

NSUInteger moe_stream_router_shared_workspace_bytes(M1MoE *moe, q4_u32 tokens) {
    stream_router_shared_layout layout;
    return stream_router_shared_layout_compute(moe, tokens, &layout) ? layout.bytes : 0;
}

BOOL moe_encode_router_and_shared_prefill(M1MoE *moe, id<MTLComputeCommandEncoder> e,
                                          id<MTLBuffer> resident,
                                          id<MTLBuffer> input, NSUInteger input_offset,
                                          id<MTLBuffer> workspace, NSUInteger workspace_offset,
                                          id<MTLBuffer> topk_out, NSUInteger topk_out_offset,
                                          id<MTLBuffer> moe_out, NSUInteger moe_out_offset,
                                          q4_u32 tokens) {
    stream_router_shared_layout l;
    if (!moe || !e || !moe->stream_shared_gate_up || !moe->stream_shared_down || !resident ||
        !input || !workspace || !topk_out || !moe_out || !stream_router_shared_layout_compute(moe, tokens, &l))
        return NO;
    const moe_shape s = moe->shape;
    const NSUInteger io_bytes = (NSUInteger)tokens * s.hidden * sizeof(float);
    const NSUInteger topk_bytes = (NSUInteger)tokens * sizeof(q4_router_topk);
    if (resident.length < moe->resident_bytes || input_offset % 16 || workspace_offset % 256 ||
        topk_out_offset % 4 || moe_out_offset % 8 ||
        !contains(input.length, input_offset, io_bytes) ||
        !contains(workspace.length, workspace_offset, l.bytes) ||
        !contains(topk_out.length, topk_out_offset, topk_bytes) ||
        !contains(moe_out.length, moe_out_offset, io_bytes))
        return NO;

    const BOOL blocked = tokens > 1;
    [e setComputePipelineState:blocked ? moe->router_project_tokens : moe->router_project];
    [e setBuffer:resident offset:0 atIndex:0];
    [e setBuffer:input offset:input_offset atIndex:1];
    [e setBuffer:workspace offset:workspace_offset + l.logits atIndex:2];
    [e setBuffer:workspace offset:workspace_offset + l.shared_logit atIndex:3];
    [e setBytes:&moe->views length:sizeof(moe->views) atIndex:4];
    [e setBuffer:workspace offset:workspace_offset + l.shared_gate atIndex:5];
    if (blocked) [e setBytes:&tokens length:sizeof(tokens) atIndex:6];
    const q4_u32 rblocks = blocked ? (tokens + MOE_ROUTER_TOKENS - 1) / MOE_ROUTER_TOKENS : 1;
    rows(e, moe->simd_threads, (NSUInteger)s.experts + 1, blocked ? rblocks : tokens, 1);

    const q4_u32 simds = (q4_u32)moe->simd_threads / 32;
    const q4_u32 tok_tiles = (tokens + MOE_GROUP_TILE_TOKENS - 1) / MOE_GROUP_TILE_TOKENS;
    const q4_u32 gate_pairs = 32 / MIN(s.hidden / 8, 32u) * simds * MOE_GROUP_GATE_UP_ROWS;
    const q4_u32 gate_groups = (s.shared_intermediate + gate_pairs - 1) / gate_pairs;
    [e setComputePipelineState:moe->stream_shared_gate_up];
    [e setBuffer:resident offset:0 atIndex:0];
    [e setBuffer:input offset:input_offset atIndex:1];
    [e setBuffer:workspace offset:workspace_offset + l.shared_act atIndex:2];
    [e setBytes:&moe->views length:sizeof(moe->views) atIndex:3];
    [e setBytes:&s length:sizeof(s) atIndex:4];
    [e setBytes:&tokens length:sizeof(tokens) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(gate_groups, tok_tiles, 1)
      threadsPerThreadgroup:MTLSizeMake(moe->simd_threads, 1, 1)];

    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [e setComputePipelineState:moe->router_topk];
    [e setBuffer:workspace offset:workspace_offset + l.logits atIndex:0];
    [e setBuffer:topk_out offset:topk_out_offset atIndex:1];
    [e setBytes:&s.experts length:sizeof(s.experts) atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    const q4_u32 down_pairs = 32 / MIN(s.shared_intermediate / 8, 32u) * simds * MOE_GROUP_DOWN_PAIRS;
    const q4_u32 down_groups = (s.hidden / 2 + down_pairs - 1) / down_pairs;
    [e setComputePipelineState:moe->stream_shared_down];
    [e setBuffer:resident offset:0 atIndex:0];
    [e setBuffer:workspace offset:workspace_offset + l.shared_act atIndex:1];
    [e setBuffer:workspace offset:workspace_offset + l.shared_gate atIndex:2];
    [e setBuffer:moe_out offset:moe_out_offset atIndex:3];
    [e setBytes:&moe->views.shared_down length:sizeof(moe->views.shared_down) atIndex:4];
    [e setBytes:&s length:sizeof(s) atIndex:5];
    [e setBytes:&tokens length:sizeof(tokens) atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(down_groups, tok_tiles, 1)
      threadsPerThreadgroup:MTLSizeMake(moe->simd_threads, 1, 1)];
    return YES;
}

/* Dense shared-expert layout. The router logits keep the streaming kernels' exact accumulation order (a reassociated
 * router flips routes and, through them, tokens); only the shared expert, which has no discrete decision, runs as
 * GEMMs. Decoded weights: [shared gate; shared up] as one [2S, hidden] matrix, then shared down [hidden, S].
 * Workspace: the streaming router/shared layout (logits, shared logit, shared gate, shared activation) followed by
 * the gate/up projections [tokens, ld]. */
typedef struct {
    stream_router_shared_layout stream;
    NSUInteger rows, ld, proj, bytes, down_weights, weight_bytes;
} dense_shared_layout;

static BOOL dense_shared_layout_compute(M1MoE *moe, q4_u32 tokens, dense_shared_layout *out) {
    if (!moe || !out || !stream_router_shared_layout_compute(moe, tokens, &out->stream)) return NO;
    const moe_shape s = moe->shape;
    out->rows = 2 * (NSUInteger)s.shared_intermediate;
    out->ld = (out->rows + 15) & ~(NSUInteger)15; /* 64-byte rows keep the GEMM output aligned */
    out->down_weights = out->rows * s.hidden * sizeof(float);
    out->weight_bytes = out->down_weights + (NSUInteger)s.hidden * s.shared_intermediate * sizeof(float);
    NSUInteger cursor = out->stream.bytes;
    if (!append(&cursor, &out->proj, tokens, out->ld * sizeof(float))) return NO;
    out->bytes = cursor;
    return YES;
}

static BOOL dense_view_shape(q4_affine_view v, q4_u32 rows, q4_u32 cols) {
    return v.rows == rows && v.cols == cols && v.group == Q4_GROUP_SIZE && (v.bits == 4 || v.bits == 8) && !(cols & 7);
}

BOOL moe_dense_shared_supported(M1MoE *moe) {
    if (!moe || !moe->stream_dense_shared_act || !moe->router_project_tokens || !moe->router_project ||
        !moe->router_topk) return NO;
    const moe_shape s = moe->shape;
    const moe_resident_views *v = &moe->views;
    return dense_view_shape(v->shared_gate, s.shared_intermediate, s.hidden) &&
           dense_view_shape(v->shared_up, s.shared_intermediate, s.hidden) &&
           dense_view_shape(v->shared_down, s.hidden, s.shared_intermediate);
}

NSUInteger moe_dense_shared_weight_bytes(M1MoE *moe) {
    dense_shared_layout l;
    return dense_shared_layout_compute(moe, 1, &l) ? l.weight_bytes : 0;
}

NSUInteger moe_dense_shared_workspace_bytes(M1MoE *moe, q4_u32 tokens) {
    dense_shared_layout l;
    return tokens && dense_shared_layout_compute(moe, tokens, &l) ? l.bytes : 0;
}

BOOL moe_encode_zero_f32(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> buffer, NSUInteger offset,
                         NSUInteger floats) {
    if (!moe || !e || !buffer || !moe->zero_f32x4 || offset % 16 || floats % 4 || !floats ||
        !contains(buffer.length, offset, floats * sizeof(float)) || floats / 4 > UINT32_MAX) return NO;
    const uint32_t count4 = (uint32_t)(floats / 4);
    [e setComputePipelineState:moe->zero_f32x4];
    [e setBuffer:buffer offset:offset atIndex:0];
    [e setBytes:&count4 length:sizeof(count4) atIndex:1];
    [e dispatchThreads:MTLSizeMake(count4, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN(count4, 256u), 1, 1)];
    return YES;
}

BOOL moe_encode_shared_decode(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                              id<MTLBuffer> weights, NSUInteger weights_offset, moe_decode_block decode) {
    dense_shared_layout l;
    if (!e || !resident || !weights || !decode || !moe_dense_shared_supported(moe) ||
        !dense_shared_layout_compute(moe, 1, &l) || resident.length < moe->resident_bytes ||
        weights_offset % sizeof(float) || !contains(weights.length, weights_offset, l.weight_bytes)) return NO;
    const q4_affine_view parts[] = {moe->views.shared_gate, moe->views.shared_up, moe->views.shared_down};
    NSUInteger at = weights_offset;
    for (NSUInteger i = 0; i < sizeof(parts) / sizeof(parts[0]); ++i) {
        if (!decode(e, resident, parts[i], weights, at)) return NO;
        at += (NSUInteger)parts[i].rows * parts[i].cols * sizeof(float);
    }
    return YES;
}

BOOL moe_encode_router_and_shared_prefill_dense(M1MoE *moe, id<MTLComputeCommandEncoder> __strong *encp,
                                                id<MTLBuffer> resident,
                                                id<MTLBuffer> input, NSUInteger input_offset,
                                                id<MTLBuffer> weights, NSUInteger weights_offset,
                                                id<MTLBuffer> workspace, NSUInteger workspace_offset,
                                                id<MTLBuffer> topk_out, NSUInteger topk_out_offset,
                                                id<MTLBuffer> moe_out, NSUInteger moe_out_offset,
                                                q4_u32 tokens, moe_gemm_block gemm) {
    dense_shared_layout l;
    if (!encp || !*encp || !gemm || !resident || !input || !weights || !workspace || !topk_out || !moe_out || !tokens ||
        !moe_dense_shared_supported(moe) || !dense_shared_layout_compute(moe, tokens, &l)) return NO;
    const moe_shape s = moe->shape;
    const NSUInteger io_bytes = (NSUInteger)tokens * s.hidden * sizeof(float);
    if (resident.length < moe->resident_bytes || input_offset % sizeof(float) || weights_offset % sizeof(float) ||
        workspace_offset % 256 || topk_out_offset % 4 || moe_out_offset % sizeof(float) ||
        !contains(input.length, input_offset, io_bytes) ||
        !contains(weights.length, weights_offset, l.weight_bytes) ||
        !contains(workspace.length, workspace_offset, l.bytes) ||
        !contains(topk_out.length, topk_out_offset, (NSUInteger)tokens * sizeof(q4_router_topk)) ||
        !contains(moe_out.length, moe_out_offset, io_bytes)) return NO;

    id<MTLComputeCommandEncoder> e = *encp;
    [e setComputePipelineState:moe->router_project_block];
    [e setBuffer:resident offset:0 atIndex:0];
    [e setBuffer:input offset:input_offset atIndex:1];
    [e setBuffer:workspace offset:workspace_offset + l.stream.logits atIndex:2];
    [e setBuffer:workspace offset:workspace_offset + l.stream.shared_logit atIndex:3];
    [e setBytes:&moe->views length:sizeof(moe->views) atIndex:4];
    [e setBuffer:workspace offset:workspace_offset + l.stream.shared_gate atIndex:5];
    [e setBytes:&tokens length:sizeof(tokens) atIndex:6];
    rows(e, moe->simd_threads, ((NSUInteger)s.experts + MOE_ROUTER_BLOCK_ROWS) / MOE_ROUTER_BLOCK_ROWS,
         (tokens + MOE_ROUTER_BLOCK_TOKENS - 1) / MOE_ROUTER_BLOCK_TOKENS, 1);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:moe->router_topk];
    [e setBuffer:workspace offset:workspace_offset + l.stream.logits atIndex:0];
    [e setBuffer:topk_out offset:topk_out_offset atIndex:1];
    [e setBytes:&s.experts length:sizeof(s.experts) atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if (!gemm(encp, (moe_slice){input, input_offset}, s.hidden, (moe_slice){weights, weights_offset},
              (moe_slice){workspace, workspace_offset + l.proj}, l.ld, tokens, l.rows, s.hidden)) return NO;
    e = *encp;
    const q4_u32 simds = (q4_u32)moe->simd_threads / 32, ld = (q4_u32)l.ld;
    [e setComputePipelineState:moe->stream_dense_shared_act];
    [e setBuffer:workspace offset:workspace_offset + l.proj atIndex:0];
    [e setBuffer:workspace offset:workspace_offset + l.stream.shared_gate atIndex:1];
    [e setBuffer:workspace offset:workspace_offset + l.stream.shared_act atIndex:2];
    [e setBytes:&s length:sizeof(s) atIndex:3];
    [e setBytes:&ld length:sizeof(ld) atIndex:4];
    [e setBytes:&tokens length:sizeof(tokens) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake((tokens + simds - 1) / simds, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(moe->simd_threads, 1, 1)];
    return gemm(encp, (moe_slice){workspace, workspace_offset + l.stream.shared_act}, s.shared_intermediate,
                (moe_slice){weights, weights_offset + l.down_weights}, (moe_slice){moe_out, moe_out_offset},
                s.hidden, tokens, s.hidden, s.shared_intermediate);
}

NSUInteger moe_dense_shared_down_offset(M1MoE *moe) {
    dense_shared_layout l;
    return dense_shared_layout_compute(moe, 1, &l) ? l.down_weights : 0;
}

BOOL moe_encode_router_prefill_dense(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                                     id<MTLBuffer> input, NSUInteger input_offset,
                                     id<MTLBuffer> workspace, NSUInteger workspace_offset,
                                     id<MTLBuffer> topk_out, NSUInteger topk_out_offset,
                                     id<MTLBuffer> shared_gate_out, NSUInteger shared_gate_offset,
                                     q4_u32 tokens) {
    dense_shared_layout l;
    if (!e || !resident || !input || !workspace || !topk_out || !shared_gate_out || !tokens ||
        !moe_dense_shared_supported(moe) || !dense_shared_layout_compute(moe, tokens, &l)) return NO;
    const moe_shape s = moe->shape;
    if (resident.length < moe->resident_bytes || input_offset % sizeof(float) || workspace_offset % 256 ||
        topk_out_offset % 4 || shared_gate_offset % sizeof(float) ||
        !contains(input.length, input_offset, (NSUInteger)tokens * s.hidden * sizeof(float)) ||
        !contains(workspace.length, workspace_offset, l.stream.bytes) ||
        !contains(topk_out.length, topk_out_offset, (NSUInteger)tokens * sizeof(q4_router_topk)) ||
        !contains(shared_gate_out.length, shared_gate_offset, (NSUInteger)tokens * sizeof(float))) return NO;
    [e setComputePipelineState:moe->router_project_block];
    [e setBuffer:resident offset:0 atIndex:0];
    [e setBuffer:input offset:input_offset atIndex:1];
    [e setBuffer:workspace offset:workspace_offset + l.stream.logits atIndex:2];
    [e setBuffer:workspace offset:workspace_offset + l.stream.shared_logit atIndex:3];
    [e setBytes:&moe->views length:sizeof(moe->views) atIndex:4];
    [e setBuffer:shared_gate_out offset:shared_gate_offset atIndex:5];
    [e setBytes:&tokens length:sizeof(tokens) atIndex:6];
    rows(e, moe->simd_threads, ((NSUInteger)s.experts + MOE_ROUTER_BLOCK_ROWS) / MOE_ROUTER_BLOCK_ROWS,
         (tokens + MOE_ROUTER_BLOCK_TOKENS - 1) / MOE_ROUTER_BLOCK_TOKENS, 1);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:moe->router_topk];
    [e setBuffer:workspace offset:workspace_offset + l.stream.logits atIndex:0];
    [e setBuffer:topk_out offset:topk_out_offset atIndex:1];
    [e setBytes:&s.experts length:sizeof(s.experts) atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    return YES;
}

BOOL moe_stream_split_valid(M1MoE *moe, const moe_split_buffers *split) {
    if (!moe || !moe->stream_split_gate_up || !moe->stream_split_down || !moe->stream_scatter_add ||
        !split || !split->geometry || !split->high || !split->low || !split->ready || !split->low_slots)
        return NO;
    const moe_shape s = moe->shape;
    const q4bp_geometry *g = split->geometry;
    if (!split_f16_layout(g)) return NO;
    q4_u64 hi_end = 0, lo_end = 0;
    const q4_u32 high_slots = split->whole_expert_lru ? split->low_slots : s.experts;
    if (g->experts != s.experts || g->hidden != s.hidden || g->inter != s.intermediate ||
        g->group != Q4BP_GROUP_SIZE || g->plane_bits != Q4BP_PLANE_BITS ||
        !g->hi_stride || g->hi_stride % Q4BP_PAGE_BYTES ||
        !g->lo_stride || g->lo_stride % Q4BP_PAGE_BYTES ||
        !split_matrix(g->gate_up, 2 * s.intermediate, s.hidden, NO, split_lo_bits(g, NO), &hi_end, &lo_end) ||
        !split_matrix(g->down, s.hidden, s.intermediate, NO, split_lo_bits(g, YES), &hi_end, &lo_end) ||
        hi_end > g->hi_record_bytes || g->hi_record_bytes > g->hi_stride ||
        lo_end > g->lo_blob_bytes || g->lo_blob_bytes > g->lo_stride ||
        (split->whole_expert_lru && split->high_offset != 0) ||
        split->high_offset % Q4BP_PAGE_BYTES || split->high_offset > split->high.length ||
        high_slots > (split->high.length - split->high_offset) / g->hi_stride ||
        split->low_slots > split->low.length / g->lo_stride)
        return NO;
    return split->ready_offset % sizeof(q4_u32) == 0 &&
           contains(split->ready.length, split->ready_offset, s.experts * sizeof(q4_u32));
}

BOOL moe_encode_stream_split_batch(M1MoE *moe, id<MTLComputeCommandEncoder> e,
                                   const moe_split_buffers *split,
                                   id<MTLBuffer> input, NSUInteger input_offset,
                                   id<MTLBuffer> moe_out, NSUInteger moe_out_offset,
                                   const moe_stream_batch *b) {
    if (!e || !b || !input || !moe_out || !b->assignments || !b->touched_count ||
        !b->macro_tokens || !b->assign_tok || !b->assign_wt || !b->tiles ||
        !b->touched_tok || !b->tok_off || !b->tok_assign || !b->activated || !b->down ||
        !moe_stream_split_valid(moe, split))
        return NO;
    const moe_shape s = moe->shape;
    const NSUInteger macro_bytes = (NSUInteger)b->macro_tokens * s.hidden * sizeof(float);
    const NSUInteger act_bytes = (NSUInteger)b->assignments * s.intermediate * sizeof(float);
    const NSUInteger down_bytes = (NSUInteger)b->assignments * s.hidden * sizeof(float);
    if (input_offset % 16 || moe_out_offset % 4 ||
        !contains(input.length, input_offset, macro_bytes) ||
        !contains(moe_out.length, moe_out_offset, macro_bytes) ||
        b->activated.length < act_bytes || b->down.length < down_bytes ||
        !contains(b->assign_tok.length, b->assign_tok_offset, (NSUInteger)b->assignments * sizeof(q4_u32)) ||
        !contains(b->assign_wt.length, b->assign_wt_offset, (NSUInteger)b->assignments * sizeof(float)) ||
        !contains(b->tiles.length, b->tiles_offset, (NSUInteger)b->tile_count * sizeof(moe_batch_tile)) ||
        !contains(b->touched_tok.length, b->touched_tok_offset, (NSUInteger)b->touched_count * sizeof(q4_u32)) ||
        !contains(b->tok_off.length, b->tok_off_offset, (NSUInteger)(b->touched_count + 1) * sizeof(q4_u32)) ||
        !contains(b->tok_assign.length, b->tok_assign_offset, (NSUInteger)b->assignments * sizeof(q4_u32)))
        return NO;

    const q4_u32 simds = (q4_u32)moe->simd_threads / 32;
    const q4_u32 whole_expert_lru = split->whole_expert_lru;
    const q4_u32 gate_pairs = 32 / MIN(s.hidden / 8, 32u) * simds * MOE_GROUP_GATE_UP_ROWS;
    const q4_u32 gate_groups = (s.intermediate + gate_pairs - 1) / gate_pairs;
    const q4_u32 down_pairs = 32 / MIN(s.intermediate / 8, 32u) * simds * MOE_GROUP_DOWN_PAIRS;
    const q4_u32 down_groups = (s.hidden / 2 + down_pairs - 1) / down_pairs;
    const MTLSize threads = MTLSizeMake(moe->simd_threads, 1, 1);

    if (b->tile_count) {
        [e setComputePipelineState:moe->stream_split_gate_up];
        [e setBuffer:split->high offset:split->high_offset atIndex:0];
        [e setBuffer:split->low offset:0 atIndex:1];
        [e setBuffer:split->ready offset:split->ready_offset atIndex:2];
        [e setBuffer:b->assign_tok offset:b->assign_tok_offset atIndex:3];
        [e setBuffer:input offset:input_offset atIndex:4];
        [e setBuffer:b->activated offset:0 atIndex:5];
        [e setBuffer:b->tiles offset:b->tiles_offset atIndex:6];
        [e setBytes:&s length:sizeof(s) atIndex:7];
        [e setBytes:split->geometry length:sizeof(*split->geometry) atIndex:8];
        [e setBytes:&whole_expert_lru length:sizeof(whole_expert_lru) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(gate_groups, b->tile_count, 1) threadsPerThreadgroup:threads];

        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:moe->stream_split_down];
        [e setBuffer:split->high offset:split->high_offset atIndex:0];
        [e setBuffer:split->low offset:0 atIndex:1];
        [e setBuffer:split->ready offset:split->ready_offset atIndex:2];
        [e setBuffer:b->activated offset:0 atIndex:3];
        [e setBuffer:b->down offset:0 atIndex:4];
        [e setBuffer:b->tiles offset:b->tiles_offset atIndex:5];
        [e setBytes:&s length:sizeof(s) atIndex:6];
        [e setBytes:split->geometry length:sizeof(*split->geometry) atIndex:7];
        [e setBytes:&whole_expert_lru length:sizeof(whole_expert_lru) atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake(down_groups, b->tile_count, 1) threadsPerThreadgroup:threads];

        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    [e setComputePipelineState:moe->stream_scatter_add];
    [e setBuffer:b->down offset:0 atIndex:0];
    [e setBuffer:b->assign_wt offset:b->assign_wt_offset atIndex:1];
    [e setBuffer:b->touched_tok offset:b->touched_tok_offset atIndex:2];
    [e setBuffer:b->tok_off offset:b->tok_off_offset atIndex:3];
    [e setBuffer:b->tok_assign offset:b->tok_assign_offset atIndex:4];
    [e setBuffer:moe_out offset:moe_out_offset atIndex:5];
    [e setBytes:&s.hidden length:sizeof(s.hidden) atIndex:6];
    [e setBytes:&b->touched_count length:sizeof(b->touched_count) atIndex:7];
    [e dispatchThreads:MTLSizeMake(s.hidden, b->touched_count, 1) threadsPerThreadgroup:threads];
    return YES;
}

#ifdef M1MOE_MOE_BENCH_STAGES
BOOL moe_encode_stage(M1MoE *moe, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> resident,
                      id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *b,
                      q4_u32 tokens, moe_stage stage) {
    moe_workspace w;
    if (!check_buffers(moe, encoder, resident, b, tokens, &w, stage == MOE_STAGE_COMBINE)) return NO;
    switch (stage) {
    case MOE_STAGE_PROJECT: encode_project(moe, encoder, resident, b, tokens, &w); return YES;
    case MOE_STAGE_TOPK: encode_topk(moe, encoder, b, tokens, &w); return YES;
    case MOE_STAGE_GATE_UP:
    case MOE_STAGE_DOWN:
        if (!check_expert_buffers(moe, slab, experts)) return NO;
        bind_experts(encoder, resident, slab, experts, b, &w);
        if (stage == MOE_STAGE_GATE_UP) encode_gate_up(moe, encoder, b, tokens, &w, Q4_ROUTER_K + 1, moe->gate_up);
        else encode_down(moe, encoder, b, tokens, &w, Q4_ROUTER_K + 1, moe->down);
        return YES;
    case MOE_STAGE_COMBINE: encode_combine(moe, encoder, b, tokens, &w, NULL); return YES;
    case MOE_STAGE_COUNT: break;
    }
    return NO;
}

BOOL moe_encode_batched_phases(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                               id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *b,
                               q4_u32 tokens, unsigned phases) {
    moe_workspace w;
    batch_workspace bw;
    if (!moe || !moe->group_route || tokens < 2 || tokens > MOE_BATCH_MAX_TOKENS ||
        !check_buffers(moe, e, resident, b, tokens, &w, YES) || !check_expert_buffers(moe, slab, experts) ||
        !batch_tail(moe->shape, tokens, &w, &bw) || !contains(b->workspace.length, b->workspace_offset, w.bytes)) return NO;
    encode_group_shared(moe, e, resident, b, tokens, &w, phases);
    encode_group_experts(moe, e, resident, slab, experts, b, tokens, &w, &bw, phases);
    return YES;
}

BOOL moe_encode_dense_phases(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                             id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *b,
                             q4_u32 tokens, unsigned phases) {
    moe_workspace w;
    if (!check_buffers(moe, e, resident, b, tokens, &w, YES) || !check_expert_buffers(moe, slab, experts) ||
        !ensure_router_done(moe, e.device, tokens)) return NO;
    encode_dense(moe, e, resident, slab, experts, b, tokens, &w, phases);
    return YES;
}

BOOL moe_encode_projection_scope(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                                 id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *b,
                                 q4_u32 tokens, moe_projection_scope scope) {
    moe_workspace w;
    if (!check_buffers(moe, e, resident, b, tokens, &w, NO) ||
        !check_expert_buffers(moe, slab, experts)) return NO;
    switch (scope) {
    case MOE_PROJECTION_GROUP_PLAN: {
        batch_workspace bw;
        if (!moe->group_route || tokens <= 1 || tokens > MOE_BATCH_MAX_TOKENS ||
            !batch_tail(moe->shape, tokens, &w, &bw) ||
            !contains(b->workspace.length, b->workspace_offset, w.bytes)) return NO;
        encode_group_route(moe, e, experts, b, tokens, &w, &bw, Q4_ROUTER_K);
    }
    case MOE_PROJECTION_TILED_SHARED:
        if (!moe->hybrid_gate_up) return NO;
        encode_tiled_shared(moe, e, resident, experts, b, tokens, &w, NO);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_tiled_shared(moe, e, resident, experts, b, tokens, &w, YES);
        return YES;
    case MOE_PROJECTION_ROUTED:
    case MOE_PROJECTION_SCALAR_SHARED: {
        BOOL shared = scope == MOE_PROJECTION_SCALAR_SHARED;
        if (shared && !moe->scalar_shared_gate_up) return NO;
        bind_experts(e, resident, slab, experts, b, &w);
        NSUInteger slots = shared ? 1 : Q4_ROUTER_K;
        encode_gate_up(moe, e, b, tokens, &w, slots, shared ? moe->scalar_shared_gate_up : moe->gate_up);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_down(moe, e, b, tokens, &w, slots, shared ? moe->scalar_shared_down : moe->down);
        return YES;
    }
    }
    return NO;
}
#endif
