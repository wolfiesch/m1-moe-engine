#import "support.h"

enum { H = 384, I = 128, S = 64, B = 9, K = Q4_ROUTER_K, MIXED = 0x89, ALL = (1u << K) - 1 };
enum { IN_OFF = 16, WS_OFF = 256, OUT_OFF = 16, TABLE_OFF = 16 };
static const q4_u32 route[K] = {6, 2, 4, 7, 1, 3, 0, 5};

static NSData *fixture_data(NSString *dir, NSString *name, NSUInteger bytes) {
    NSError *error = nil;
    NSData *data = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:name]
                                         options:NSDataReadingMappedIfSafe error:&error];
    require(data != nil && data.length == bytes, "%s: expected %zu bytes, got %zu (%s)", name.UTF8String,
            bytes, data.length, error.localizedDescription.UTF8String ?: "wrong size");
    return data;
}

static id<MTLBuffer> fixture_buffer(id<MTLDevice> device, NSString *dir, NSString *name,
                                   NSUInteger bytes, NSUInteger offset) {
    NSData *data = fixture_data(dir, name, bytes);
    id<MTLBuffer> dest = buffer(device, offset + bytes);
    memset(dest.contents, 0xa5, offset);
    memcpy(contents_at(dest, offset), data.bytes, bytes);
    return dest;
}

static void check_codes(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> lib, NSString *dir) {
    enum { WORDS = 16, FLOATS = WORDS * 64 };
    id<MTLBuffer> hi = fixture_buffer(device, dir, @"probe-hi", WORDS * 2, 0),
        lo2 = fixture_buffer(device, dir, @"probe-lo2", WORDS * 2, 0),
        lo1 = fixture_buffer(device, dir, @"probe-lo1", WORDS, 0),
        out = buffer(device, FLOATS * sizeof(float));
    NSError *error = nil;
    id<MTLFunction> function = [lib newFunctionWithName:@"moe_test_split_codes"];
    require(function != nil, "missing split code probe");
    id<MTLComputePipelineState> probe = [device newComputePipelineStateWithFunction:function error:&error];
    require(probe != nil, "code probe pipeline: %s", error.localizedDescription.UTF8String ?: "unknown error");
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    [e setComputePipelineState:probe];
    [e setBuffer:hi offset:0 atIndex:0];
    [e setBuffer:lo2 offset:0 atIndex:1];
    [e setBuffer:lo1 offset:0 atIndex:2];
    [e setBuffer:out offset:0 atIndex:3];
    [e dispatchThreads:MTLSizeMake(WORDS, 1, 1) threadsPerThreadgroup:MTLSizeMake(WORDS, 1, 1)];
    finish(cmd, e);
    NSData *gold = fixture_data(dir, @"probe-gold", FLOATS * sizeof(float));
    const float *expected = gold.bytes, *actual = out.contents;
    for (unsigned i = 0; i < FLOATS; ++i)
        require(!memcmp(actual + i, expected + i, sizeof(float)),
                "word=%u mode=%u variant=%s nibble=%u: got %g, want %g", i / 64, i / 16 % 4,
                i / 8 % 2 ? "batch" : "scalar", i % 8, actual[i], expected[i]);
    printf("code probes: %u exact FP32 bit patterns (Exact, Mid3, both Mid2 paths)\n", FLOATS);
}

static q4bp_range plane_range(NSUInteger *off, NSUInteger bytes, NSUInteger align) {
    q4_range r = reserve(off, bytes, align);
    return (q4bp_range){r.offset, r.bytes};
}

static q4bp_matrix split_matrix(unsigned rows, unsigned cols, bool air, unsigned lo_bits,
                                NSUInteger *hi, NSUInteger *lo) {
    NSUInteger n = rows * cols, group_bytes = n / Q4BP_GROUP_SIZE * (air ? 1 : 2);
    q4bp_matrix m = {.rows=rows, .cols=cols};
    m.hi = plane_range(hi, n / 4, 256);
    m.scale = plane_range(hi, group_bytes, 256);
    m.bias = plane_range(hi, group_bytes, 256);
    if (air) {
        m.scale_max = plane_range(hi, rows * 2, 256);
        m.bias_max = plane_range(hi, rows * 2, 256);
    }
    m.lo = plane_range(lo, n * lo_bits / 8, 1);
    return m;
}

// wire: q4_bitplanes version. 1 = FP16 lo2, 2 = superscale lo1, 3 = FP16 with fitted lo1 gate_up and lo2 down.
static q4bp_geometry geometry(unsigned wire, unsigned experts) {
    const bool air = wire == 2;
    NSUInteger hi = 0, lo = 0;
    q4bp_geometry g = {.experts=experts, .hidden=H, .inter=I, .group=Q4BP_GROUP_SIZE,
        .plane_bits=Q4BP_PLANE_BITS, .hi_first=Q4BP_PAGE_BYTES, .lo_first=Q4BP_PAGE_BYTES,
        .lo_bits=wire == 1 ? 2 : 1, .down_lo_bits=wire == 3 ? 2 : 0,
        .scale_format=air ? Q4BP_SCALE_U8_SUPERSCALE : Q4BP_SCALE_F16};
    g.gate_up = split_matrix(2 * I, H, air, g.lo_bits, &hi, &lo);
    g.down = split_matrix(H, I, air, q4bp_matrix_lo_bits(g.lo_bits, g.down_lo_bits, 1), &hi, &lo);
    reserve(&hi, 0, 256);
    g.hi_record_bytes = hi;
    g.lo_blob_bytes = lo;
    g.expert_align = air && (experts * hi) % Q4BP_PAGE_BYTES == 0 ? 256 : Q4BP_PAGE_BYTES;
    reserve(&hi, 0, g.expert_align);
    reserve(&lo, 0, Q4BP_PAGE_BYTES);
    g.hi_stride = hi;
    g.lo_stride = lo;
    return g;
}

static void constant_affine(void *base, q4_affine_view m, uint8_t code_bytes, _Float16 scale, _Float16 bias) {
    memset((uint8_t *)base + m.q.offset, code_bytes, m.q.bytes);
    _Float16 *s = (void *)((uint8_t *)base + m.scale.offset), *b = (void *)((uint8_t *)base + m.bias.offset);
    for (unsigned i = 0; i < m.scale.bytes / sizeof(*s); ++i) {
        s[i] = scale;
        b[i] = bias;
    }
}

static id<MTLBuffer> make_resident(id<MTLDevice> device, moe_resident_views *views, unsigned experts) {
    NSUInteger bytes = 0;
    views->router = affine_layout(&bytes, experts, H, 8);
    views->shared_gate = affine_layout(&bytes, S, H, 4);
    views->shared_up = affine_layout(&bytes, S, H, 8);
    views->shared_down = affine_layout(&bytes, H, S, 4);
    views->shared_router = affine_layout(&bytes, 1, H, 4);
    id<MTLBuffer> resident = buffer(device, bytes);
    constant_affine(resident.contents, views->router, 0, 0, 0);
    _Float16 *bias = contents_at(resident, views->router.bias.offset);
    for (unsigned r = 0; r < K; ++r)
        for (unsigned g = 0; g < H / Q4_GROUP_SIZE; ++g)
            bias[route[r] * (H / Q4_GROUP_SIZE) + g] = (K - r) / 1024.0f;
    constant_affine(resident.contents, views->shared_gate, 0, 0, -1.0f / 128);
    constant_affine(resident.contents, views->shared_up, 3, 1.0f / 512, -1.0f / 512);
    constant_affine(resident.contents, views->shared_down, 0, 0, 1.0f / 128);
    constant_affine(resident.contents, views->shared_router, 0, 0, 0);
    return resident;
}

static void compare(NSString *label, const char *stage, const float *actual, const float *gold, size_t n) {
    double error = 0, norm = 0;
    float peak = 0, max_error = 0;
    size_t worst = 0;
    for (size_t i = 0; i < n; ++i) {
        require(isfinite(actual[i]) && isfinite(gold[i]), "%s %s[%zu] nonfinite", label.UTF8String, stage, i);
        float d = fabsf(actual[i] - gold[i]);
        if (d > max_error) { max_error = d; worst = i; }
        peak = fmaxf(peak, fabsf(gold[i]));
        norm += (double)gold[i] * gold[i];
        error += (double)d * d;
    }
    double rel = sqrt(error / norm);
    require(rel < 3e-5 && max_error < 2e-5f * peak + 1e-7f,
            "%s %s[%zu]: rel_l2=%g max_abs=%g (actual=%g gold=%g peak=%g)",
            label.UTF8String, stage, worst, rel, max_error, actual[worst], gold[worst], peak);
}

typedef BOOL (*native_encoder)(M1MoE *, id<MTLComputeCommandEncoder>, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>,
                               const moe_buffers *, q4_u32);

typedef struct {
    __unsafe_unretained id<MTLCommandQueue> queue;
    __unsafe_unretained id<MTLBuffer> resident, base, table;
    moe_buffers b;
    moe_workspace w;
} Run;

static void check_projection(Run c, M1MoE *m, NSString *name, NSData *gold, unsigned tokens,
                             native_encoder native, const moe_split_buffers *split, unsigned mask) {
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    uint8_t *work = contents_at(c.b.workspace, c.b.workspace_offset);
    float *out = contents_at(c.b.output, c.b.output_offset);
    memset(work, 0xff, c.w.bytes);
    memset(out, 0xff, B * H * sizeof(float));
    if (split) memset(contents_at(split->verdicts, split->verdicts_offset), 0xff, B * sizeof(moe_split_verdict));
    BOOL ok = split ? moe_encode_batched_split(m, e, c.resident, split, &c.b, tokens)
                    : native(m, e, c.resident, c.base, c.table, &c.b, tokens);
    require(ok, "%s B%u refused encode", name.UTF8String, tokens);
    finish(cmd, e);
    moe_workspace w = layout(m, tokens);
    const q4_router_topk *topk = (const void *)(work + w.topk);
    const q4_u32 *replay = (const void *)(work + w.missing);
    for (unsigned t = 0; t < tokens; ++t) {
        require(replay[t] == 0, "%s B%u token %u replay_mask=%#x", name.UTF8String, tokens, t, replay[t]);
        for (unsigned rank = 0; rank < K; ++rank)
            require(topk[t].ids[rank] == route[rank], "%s B%u token %u rank %u got ID %u want %u",
                    name.UTF8String, tokens, t, rank, topk[t].ids[rank], route[rank]);
        if (split) {
            const moe_split_verdict *v = contents_at(split->verdicts, split->verdicts_offset);
            require(v[t].missing_mask == mask && v[t].midpoint_mask == mask && v[t].replay_mask == 0 &&
                    v[t].layer == split->layer && v[t].token == t && !memcmp(v[t].ids, route, sizeof route),
                    "%s B%u token %u: wrong midpoint or verdict", name.UTF8String, tokens, t);
        }
    }
    const float *ref = gold.bytes;
    const unsigned active = K * I + S, downs = K * H;
    NSString *label = [NSString stringWithFormat:@"%@ B%u", name, tokens];
    compare(label, "gate_up+SiLU", (const void *)(work + w.activated), ref, tokens * active);
    compare(label, "down", (const void *)(work + w.down), ref + B * active, tokens * downs);
    compare(label, "shared_down", (const void *)(work + w.shared), ref + B * (active + downs), tokens * H);
    compare(label, "combined", out, ref + B * (active + downs + H), tokens * H);
    printf("%s: Python stage values and masks match\n", label.UTF8String);
}

static void rejected(Run c, M1MoE *m, id<MTLComputeCommandEncoder> e, moe_split_buffers split, const char *case_name) {
    require(!moe_encode_split(m, e, c.resident, &split, &c.b, 1), "scalar accepted %s", case_name);
    require(!moe_encode_batched_split(m, e, c.resident, &split, &c.b, B), "batch accepted %s", case_name);
}

static void check_geometry_rejections(Run c, M1MoE *m, moe_split_buffers split) {
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    q4bp_geometry original = *split.geometry, g = original;
    split.geometry = &g;
    g.scale_format = 0;
    rejected(c, m, e, split, "missing v2 format");
    g = original;
    g.lo_bits = 2;
    rejected(c, m, e, split, "v2 with lo2");
    g = original;
    g.gate_up.lo.bytes *= 2;
    rejected(c, m, e, split, "lo2-sized v2 plane");
    g = original;
    g.gate_up.scale.bytes *= 2;
    rejected(c, m, e, split, "FP16-sized v2 group metadata");
    g = original;
    g.gate_up.bias_max.offset = g.gate_up.scale_max.offset;
    rejected(c, m, e, split, "overlapping row superscales");
    g = original;
    g.gate_up.scale_max.offset += 2;
    rejected(c, m, e, split, "misaligned row superscale plane");
    g = original;
    g.down.bias_max.offset = g.hi_stride;
    rejected(c, m, e, split, "row superscale outside high record");
    g = original;
    g.expert_align = g.expert_align == 256 ? Q4BP_PAGE_BYTES : 256;
    rejected(c, m, e, split, "wrong expert alignment");
    g = original;
    g.hi_stride += g.expert_align;
    rejected(c, m, e, split, "wrong high stride");
    g = original;
    split.high_offset += Q4BP_PAGE_BYTES;
    rejected(c, m, e, split, "truncated high layer after offset");
    split.high_offset -= Q4BP_PAGE_BYTES;
    ++split.low_slots;
    rejected(c, m, e, split, "truncated low slot buffer");
    --split.low_slots;
    split.policy = MOE_SPLIT_BOUNDED_BOTTOM;
    rejected(c, m, e, split, "v2 under bounded/exact policy");
    [e endEncoding];
}

static void check_v3_rejections(Run c, M1MoE *m, moe_split_buffers split) {
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    q4bp_geometry original = *split.geometry, g = original;
    split.geometry = &g;
    g.lo_bits = 2;
    rejected(c, m, e, split, "v3 down width on a lo2 gate_up");
    g = original;
    g.down_lo_bits = 1;
    rejected(c, m, e, split, "v3 with lo1 down");
    g = original;
    g.down_lo_bits = 0;
    rejected(c, m, e, split, "FP16 lo1 without a down width");
    g = original;
    g.gate_up.lo.bytes *= 2;
    rejected(c, m, e, split, "lo2-sized v3 gate_up plane");
    g = original;
    g.down.lo.bytes /= 2;
    rejected(c, m, e, split, "lo1-sized v3 down plane");
    g = original;
    g.scale_format = Q4BP_SCALE_U8_SUPERSCALE;
    rejected(c, m, e, split, "superscale with a down width");
    g = original;
    g.expert_align = 256;
    rejected(c, m, e, split, "v3 with compact alignment");
    [e endEncoding];
}

static void configure_ready(q4_u32 *ready, unsigned mask, unsigned experts) {
    for (unsigned i = 0; i < experts; ++i) ready[i] = UINT32_MAX;
    for (unsigned r = 0; r < K; ++r)
        if (!(mask & (1u << r))) ready[route[r]] = K - 1 - route[r];
}

static void check_guard_replay(Run c, M1MoE *m, const moe_split_buffers *split, unsigned tokens, unsigned mask) {
    id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    require(moe_encode_batched_split(m, e, c.resident, split, &c.b, tokens), "v2 replay refused encode");
    finish(cmd, e);
    moe_workspace w = layout(m, tokens);
    const uint8_t *work = contents_at(c.b.workspace, c.b.workspace_offset);
    const q4_u32 *replay = (const void *)(work + w.missing);
    const float *out = contents_at(c.b.output, c.b.output_offset), *routed = (const void *)(work + w.routed);
    const moe_split_verdict *verdict = contents_at(split->verdicts, split->verdicts_offset);
    for (unsigned t = 0; t < tokens; ++t)
        require(replay[t] == mask && verdict[t].replay_mask == mask && verdict[t].missing_mask == mask &&
                verdict[t].midpoint_mask == 0, "B%u token %u v2 guard produced wrong replay mask", tokens, t);
    for (unsigned i = 0; i < tokens * H; ++i)
        require(out[i] == 0 && routed[i] == 0, "B%u v2 replay published output at %u", tokens, i);
}

static void check_projections(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> lib,
                              NSString *dir, unsigned experts) {
    NSError *error = nil;
    moe_resident_views views;
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> resident = make_resident(device, &views, experts);
    M1MoE *m = moe_create_batched(device, lib, &views, I, YES, &error);
    require(m != nil, "grouped/split pipeline: %s", error.localizedDescription.UTF8String ?: "unknown error");
    moe_workspace w;
    require(moe_batched_workspace_layout(m, B, &w), "grouped workspace unavailable");
    NSUInteger base_bytes = 0;
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> table = buffer(device, experts * sizeof(moe_expert_view));
    memset(table.contents, 0, table.length);
    moe_expert_view *slots = table.contents;
    for (unsigned i = 0; i < K; ++i) slots[i] = expert_layout(&base_bytes, (moe_shape){H, I, S, experts});
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> base = fixture_buffer(device, dir, @"base", base_bytes, 0);
    __attribute__((objc_precise_lifetime)) id<MTLBuffer>
        input = fixture_buffer(device, dir, @"inputs", B * H * sizeof(float), IN_OFF),
        work = buffer(device, WS_OFF + w.bytes), output = buffer(device, OUT_OFF + B * H * sizeof(float)),
        ready_buf = buffer(device, TABLE_OFF + experts * sizeof(q4_u32)),
        presence_buf = buffer(device, TABLE_OFF + experts * sizeof(q4_u32)),
        verdict_buf = buffer(device, TABLE_OFF + B * sizeof(moe_split_verdict));
    Run c = {queue, resident, base, table, {input, work, output, IN_OFF, WS_OFF, OUT_OFF}, w};
    q4_u32 *ready = contents_at(ready_buf, TABLE_OFF), *presence = contents_at(presence_buf, TABLE_OFF);
    for (unsigned i = 0; i < experts; ++i) presence[i] = i < K;
    const NSUInteger gold_bytes = B * (K * I + S + (K + 2) * H) * sizeof(float);

    if (experts == K) {
        NSData *exact = fixture_data(dir, @"exact-gold", gold_bytes);
        M1MoE *hybrid = moe_create_hybrid(device, lib, &views, I, &error);
        require(hybrid != nil, "hybrid pipeline: %s", error.localizedDescription.UTF8String ?: "unknown error");
        // Batched models are split or resident; the native grouped path needs its own.
        M1MoE *grouped = moe_create_batched(device, lib, &views, I, NO, &error);
        require(grouped != nil, "grouped pipeline: %s", error.localizedDescription.UTF8String ?: "unknown error");
        moe_workspace gw;
        require(moe_batched_workspace_layout(grouped, B, &gw) && gw.bytes <= w.bytes,
                "grouped workspace exceeds the split workspace");
        for (unsigned tokens = 1; tokens <= B; tokens += B - 1) {
            check_projection(c, m, @"native scalar", exact, tokens, moe_encode, NULL, 0);
            check_projection(c, grouped, @"native grouped", exact, tokens, moe_encode_batched, NULL, 0);
            check_projection(c, hybrid, @"native hybrid", exact, tokens, moe_encode_hybrid, NULL, 0);
        }
        q4bp_geometry v1 = geometry(1, experts), legacy = v1;
        legacy.lo_bits = legacy.scale_format = legacy.expert_align = 0;
        __attribute__((objc_precise_lifetime)) id<MTLBuffer>
            hi = fixture_buffer(device, dir, @"v1hi", v1.hi_first + experts * v1.hi_stride, 0),
            lo = fixture_buffer(device, dir, @"v1lo", K * v1.lo_stride, 0);
        moe_split_buffers split = {.high=hi, .low=lo, .ready=ready_buf, .verdicts=verdict_buf,
            .high_offset=v1.hi_first, .ready_offset=TABLE_OFF, .verdicts_offset=TABLE_OFF,
            .layer=0, .low_slots=K, .geometry=&v1, .policy=MOE_SPLIT_RESEARCH_ACTUAL_MISSES,
            .high_present=presence_buf, .high_present_offset=TABLE_OFF};
        NSData *mixed = fixture_data(dir, @"v1-mixed-gold", gold_bytes);
        for (unsigned tokens = 1; tokens <= B; tokens += B - 1) {
            configure_ready(ready, 0, experts);
            check_projection(c, m, @"v1 explicit exact", exact, tokens, NULL, &split, 0);
            configure_ready(ready, MIXED, experts);
            split.geometry = &legacy;
            check_projection(c, m, @"v1 legacy mixed", mixed, tokens, NULL, &split, MIXED);
            split.geometry = &v1;
        }
        // v3: fitted 3-bit gate_up (lo1) beside base-exact down (lo2). A low hit is the
        // format's full decode, so the bounded policy accepts it.
        q4bp_geometry v3 = geometry(3, experts);
        __attribute__((objc_precise_lifetime)) id<MTLBuffer>
            hi3 = fixture_buffer(device, dir, @"v3hi", v3.hi_first + experts * v3.hi_stride, 0),
            lo3 = fixture_buffer(device, dir, @"v3lo", K * v3.lo_stride, 0);
        split.high = hi3;
        split.low = lo3;
        split.geometry = &v3;
        configure_ready(ready, 0, experts);
        check_v3_rejections(c, m, split);
        NSData *v3hit = fixture_data(dir, @"v3-hit-gold", gold_bytes);
        split.policy = MOE_SPLIT_BOUNDED_BOTTOM;
        check_projection(c, m, @"v3 bounded hit", v3hit, 1, NULL, &split, 0);
        check_projection(c, m, @"v3 bounded hit", v3hit, B, NULL, &split, 0);
        split.policy = MOE_SPLIT_RESEARCH_ACTUAL_MISSES;
        const unsigned v3masks[] = {0, MIXED, ALL};
        NSString *v3golds[] = {@"v3-hit-gold", @"v3-mixed-gold", @"v3-miss-gold"};
        for (unsigned i = 0; i < sizeof v3masks / sizeof *v3masks; ++i) {
            configure_ready(ready, v3masks[i], experts);
            if (v3masks[i] == ALL) { split.low = nil; split.low_slots = 0; }
            NSData *gold = fixture_data(dir, v3golds[i], gold_bytes);
            NSString *label = [NSString stringWithFormat:@"v3 midpoint_mask=%#x", v3masks[i]];
            check_projection(c, m, label, gold, 1, NULL, &split, v3masks[i]);
            check_projection(c, m, label, gold, B, NULL, &split, v3masks[i]);
        }
    }
    q4bp_geometry v2 = geometry(2, experts);
    NSString *name = [NSString stringWithFormat:@"v2 align=%u", v2.expert_align];
    require(v2.expert_align == (experts == K ? Q4BP_PAGE_BYTES : 256), "fixture failed to exercise both alignments");
    NSUInteger high_offset = experts == K ? Q4BP_PAGE_BYTES : 0;
    __attribute__((objc_precise_lifetime)) id<MTLBuffer>
        hi = fixture_buffer(device, dir, [NSString stringWithFormat:@"v2hi%u", experts],
                           high_offset + experts * v2.hi_stride, 0),
        lo = fixture_buffer(device, dir, @"v2lo", K * v2.lo_stride, 0);
    moe_split_buffers split = {.high=hi, .low=lo, .ready=ready_buf, .verdicts=verdict_buf,
        .high_offset=high_offset, .ready_offset=TABLE_OFF, .verdicts_offset=TABLE_OFF,
        .layer=0, .low_slots=K, .geometry=&v2, .policy=MOE_SPLIT_RESEARCH_ACTUAL_MISSES,
        .high_present=presence_buf, .high_present_offset=TABLE_OFF};
    configure_ready(ready, 0, experts);
    check_geometry_rejections(c, m, split);
    ready[route[1]] = split.low_slots;
    presence[route[4]] = 0;
    check_guard_replay(c, m, &split, 1, (1u << 1) | (1u << 4));
    check_guard_replay(c, m, &split, B, (1u << 1) | (1u << 4));
    presence[route[4]] = 1;
    const unsigned masks[] = {0, MIXED, ALL};
    NSString *fixtures[] = {@"v2-hit-gold", @"v2-mixed-gold", @"v2-miss-gold"};
    for (unsigned i = 0; i < sizeof masks / sizeof *masks; ++i) {
        configure_ready(ready, masks[i], experts);
        if (masks[i] == ALL) { split.low = nil; split.low_slots = 0; }
        NSData *gold = fixture_data(dir, fixtures[i], gold_bytes);
        NSString *label = [NSString stringWithFormat:@"%@ midpoint_mask=%#x", name, masks[i]];
        check_projection(c, m, label, gold, 1, NULL, &split, masks[i]);
        check_projection(c, m, label, gold, B, NULL, &split, masks[i]);
    }
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        require(argc == 3, "usage: air-test METALLIB FIXTURE_DIR");
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLLibrary> lib = load_library(device, argv[1]);
        id<MTLCommandQueue> queue = [device newCommandQueue];
        require(queue != nil, "Metal queue unavailable");
        NSString *dir = [NSString stringWithUTF8String:argv[2]];
        check_codes(device, queue, lib, dir);
        check_projections(device, queue, lib, dir, K);
        check_projections(device, queue, lib, dir, 2 * K);
    }
    return 0;
}
