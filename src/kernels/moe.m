#import "moe.h"

_Static_assert(sizeof(moe_resident_views) == 320, "MoE resident ABI");
_Static_assert(sizeof(moe_expert_view) == 128, "MoE expert ABI");
_Static_assert(sizeof(moe_shape) == 16, "MoE shape ABI");
_Static_assert(sizeof(moe_split_verdict) == 52, "MoE split verdict ABI");

@interface M1MoE : NSObject {
@public
    moe_shape shape;
    moe_resident_views views;
    NSUInteger resident_bytes, simd_threads;
    id<MTLComputePipelineState> router_project, router_topk, gate_up, down, combine;
    id<MTLComputePipelineState> split_classify, split_gate_up, split_down, split_combine;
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

static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                             NSString *name, NSError **error) {
    id<MTLFunction> fn = [library newFunctionWithName:name];
    if (!fn) {
        if (error) *error = moe_error([@"Missing Metal function: " stringByAppendingString:name]);
        return nil;
    }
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
    moe->router_topk = pipeline(device, library, @"moe_router_topk", error);
    if (!moe->router_topk) return nil;
    moe->gate_up = pipeline(device, library, @"moe_gate_up", error);
    if (!moe->gate_up) return nil;
    moe->down = pipeline(device, library, @"moe_down", error);
    if (!moe->down) return nil;
    moe->combine = pipeline(device, library, @"moe_combine", error);
    if (!moe->combine) return nil;
    moe->simd_threads = [device supportsFamily:MTLGPUFamilyApple9] ? 128 : 64;
    if (moe->router_project.threadExecutionWidth != 32 || moe->router_topk.threadExecutionWidth != 32 ||
        moe->gate_up.threadExecutionWidth != 32 || moe->down.threadExecutionWidth != 32 ||
        moe->router_project.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->gate_up.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->down.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->combine.maxTotalThreadsPerThreadgroup < moe->simd_threads) {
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
    if (moe->split_gate_up.threadExecutionWidth != 32 || moe->split_down.threadExecutionWidth != 32 ||
        moe->split_classify.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->split_gate_up.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->split_down.maxTotalThreadsPerThreadgroup < moe->simd_threads ||
        moe->split_combine.maxTotalThreadsPerThreadgroup < moe->simd_threads) {
        if (error) *error = moe_error(@"Split MoE requires SIMD32 and the Apple-family threadgroup geometry");
        return nil;
    }
    return moe;
}

moe_shape moe_get_shape(M1MoE *moe) {
    return moe->shape;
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

static BOOL split_matrix(q4bp_matrix m, q4_u32 rows, q4_u32 cols, q4_u64 *hi_end, q4_u64 *lo_end) {
    if (m.rows != rows || m.cols != cols) return NO;
    q4_u64 elements = (q4_u64)rows * cols;
    q4_u64 meta = elements / Q4BP_GROUP_SIZE * sizeof(q4_f16_bits);
    return split_plane(m.hi, elements / 4, sizeof(uint16_t), hi_end) &&
           split_plane(m.scale, meta, sizeof(q4_f16_bits), hi_end) &&
           split_plane(m.bias, meta, sizeof(q4_f16_bits), hi_end) &&
           split_plane(m.lo, elements / 4, sizeof(uint16_t), lo_end);
}

static BOOL check_split_buffers(M1MoE *moe, const moe_split_buffers *split, q4_u32 tokens) {
    if (!moe->split_classify || !split || !split->geometry || !split->high || !split->ready || !split->verdicts)
        return NO;
    const q4bp_geometry *g = split->geometry;
    moe_shape s = moe->shape;
    q4_u64 hi_end = 0, lo_end = 0;
    if (g->experts != s.experts || g->hidden != s.hidden || g->inter != s.intermediate ||
        g->group != Q4BP_GROUP_SIZE || g->plane_bits != Q4BP_PLANE_BITS ||
        !g->hi_stride || g->hi_stride % Q4BP_PAGE_BYTES ||
        !g->lo_stride || g->lo_stride % Q4BP_PAGE_BYTES ||
        !split_matrix(g->gate_up, 2 * s.intermediate, s.hidden, &hi_end, &lo_end) ||
        !split_matrix(g->down, s.hidden, s.intermediate, &hi_end, &lo_end) ||
        hi_end > g->hi_record_bytes || g->hi_record_bytes > g->hi_stride ||
        lo_end > g->lo_blob_bytes || g->lo_blob_bytes > g->lo_stride ||
        split->high_offset % Q4BP_PAGE_BYTES || split->high_offset > split->high.length ||
        s.experts > (split->high.length - split->high_offset) / g->hi_stride ||
        (split->low_slots && (!split->low || split->low_slots > split->low.length / g->lo_stride)))
        return NO;
    return split->ready_offset % sizeof(q4_u32) == 0 &&
           contains(split->ready.length, split->ready_offset, s.experts * sizeof(q4_u32)) &&
           split->verdicts_offset % sizeof(q4_u32) == 0 &&
           contains(split->verdicts.length, split->verdicts_offset, (NSUInteger)tokens * sizeof(moe_split_verdict)) &&
           (!split->eligible || (split->eligible_offset % sizeof(q4_u32) == 0 &&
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
    [e setComputePipelineState:moe->router_project];
    BUFFER(0, resident);
    [e setBuffer:b->input offset:b->input_offset atIndex:1];
    WORK(2, logits);
    WORK(3, shared_logit);
    BYTES(4, moe->views);
    WORK(5, shared_gate);
    rows(e, moe->simd_threads, (NSUInteger)moe->shape.experts + 1, tokens, 1);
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
                           q4_u32 tokens, const moe_workspace *w) {
    [e setComputePipelineState:moe->gate_up];
    [e setBuffer:b->input offset:b->input_offset atIndex:4];
    WORK(5, activated);
    BYTES(6, moe->views);
    BYTES(7, moe->shape);
    rows(e, moe->simd_threads, MAX(moe->shape.intermediate, moe->shape.shared_intermediate),
         tokens, Q4_ROUTER_K + 1);
}

static void encode_down(M1MoE *moe, id<MTLComputeCommandEncoder> e, const moe_buffers *b,
                        q4_u32 tokens, const moe_workspace *w) {
    [e setComputePipelineState:moe->down];
    WORK(4, activated);
    WORK(5, down);
    WORK(6, shared);
    BYTES(7, moe->views.shared_down);
    BYTES(8, moe->shape);
    WORK(9, missing);
    rows(e, moe->simd_threads, moe->shape.hidden / MOE_DOWN_ROWS_PER_SIMD, tokens, Q4_ROUTER_K + 1);
}

static void encode_combine(M1MoE *moe, id<MTLComputeCommandEncoder> e, const moe_buffers *b,
                           q4_u32 tokens, const moe_workspace *w, id<MTLComputePipelineState> state) {
    [e setComputePipelineState:state];
    WORK(0, topk);
    WORK(1, shared_gate);
    WORK(2, down);
    WORK(3, shared);
    WORK(4, routed);
    [e setBuffer:b->output offset:b->output_offset atIndex:5];
    WORK(6, missing);
    BYTES(7, moe->shape.hidden);
    [e dispatchThreads:MTLSizeMake(moe->shape.hidden, tokens, 1)
        threadsPerThreadgroup:MTLSizeMake(moe->simd_threads, 1, 1)];
}

static void encode_experts(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                           id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *b,
                           q4_u32 tokens, const moe_workspace *w) {
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    bind_experts(e, resident, slab, experts, b, w);
    encode_gate_up(moe, e, b, tokens, w);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_down(moe, e, b, tokens, w);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_combine(moe, e, b, tokens, w, moe->combine);
}

static void encode_split_experts(M1MoE *moe, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                                 const moe_split_buffers *split, const moe_buffers *b,
                                 q4_u32 tokens, const moe_workspace *w) {
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:moe->split_classify];
    WORK(0, topk);
    [e setBuffer:split->ready offset:split->ready_offset atIndex:1];
    // The readiness table supplies the unused binding in exact-only mode.
    q4_u32 eligible = split->eligible != nil;
    [e setBuffer:eligible ? split->eligible : split->ready
           offset:eligible ? split->eligible_offset : split->ready_offset atIndex:2];
    [e setBuffer:split->verdicts offset:split->verdicts_offset atIndex:3];
    WORK(4, missing);
    BYTES(5, moe->shape.experts);
    BYTES(6, split->low_slots);
    BYTES(7, split->layer);
    BYTES(8, eligible);
    [e dispatchThreads:MTLSizeMake(tokens, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(moe->simd_threads, 1, 1)];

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
    rows(e, moe->simd_threads, MAX(moe->shape.intermediate, moe->shape.shared_intermediate), tokens, Q4_ROUTER_K + 1);

    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:moe->split_down];
    WORK(6, activated);
    WORK(7, down);
    WORK(8, shared);
    BYTES(9, moe->views.shared_down);
    BYTES(10, moe->shape);
    rows(e, moe->simd_threads, moe->shape.hidden / MOE_DOWN_ROWS_PER_SIMD, tokens, Q4_ROUTER_K + 1);

    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_combine(moe, e, b, tokens, w, moe->split_combine);
}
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
        !check_expert_buffers(moe, slab, experts)) return NO;
    encode_router(moe, encoder, resident, b, tokens, &w);
    encode_experts(moe, encoder, resident, slab, experts, b, tokens, &w);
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
        if (stage == MOE_STAGE_GATE_UP) encode_gate_up(moe, encoder, b, tokens, &w);
        else encode_down(moe, encoder, b, tokens, &w);
        return YES;
    case MOE_STAGE_COMBINE: encode_combine(moe, encoder, b, tokens, &w, moe->combine); return YES;
    case MOE_STAGE_COUNT: break;
    }
    return NO;
}
#endif
