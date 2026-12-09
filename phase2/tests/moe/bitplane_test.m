#import "support.h"
#include "../../diff/fixture.h"
#include "split_checks.h"

// The real v1 geometry from q4_bitplanes.h's packed expert layout. The fixture
// contains base Q4 planes; the joined sidecar/cache integration tests the file reader.
static const q4bp_geometry geometry = {
    .experts = 256, .hidden = 2048, .inter = 512, .group = 64, .plane_bits = 2,
    .hi_first = Q4BP_PAGE_BYTES, .hi_stride = 983040, .hi_record_bytes = 983040,
    .lo_first = Q4BP_PAGE_BYTES, .lo_stride = 786432, .lo_blob_bytes = 786432,
    .gate_up = {.rows=1024, .cols=2048, .hi={0, 524288}, .scale={524288, 65536},
                .bias={589824, 65536}, .lo={0, 524288}},
    .down = {.rows=2048, .cols=512, .hi={655360, 262144}, .scale={917504, 32768},
             .bias={950272, 32768}, .lo={524288, 262144}},
};

enum { BOTTOM = 1u << (Q4_ROUTER_K - 1) };

static fixture *open_fixture(const char *path) {
    fixture *f = NULL;
    char error[256] = {0};
    require(fixture_open(path, &f, error, sizeof error) == FIXTURE_OK, "%s: %s", path, error);
    return f;
}

static fixture_tensor_view get_tensor(const fixture *f, const char *name, q4_u32 dtype, size_t bytes) {
    fixture_tensor_view t;
    require(fixture_tensor(f, name, &t) == FIXTURE_OK && t.tensor.dtype == dtype && t.tensor.range.bytes == bytes,
            "%s: missing or wrong tensor dtype/size", name);
    return t;
}

static void copy_affine(const fixture *f, const char *base, q4_affine_view v, uint8_t *dst) {
    const char *suffixes[] = {"q", "scale", "bias"};
    q4_range ranges[] = {v.q, v.scale, v.bias};
    char name[160];
    for (size_t i = 0; i < 3; ++i) {
        snprintf(name, sizeof name, "%s.%s", base, suffixes[i]);
        fixture_tensor_view t = get_tensor(f, name, i ? Q4_DTYPE_F16 : Q4_DTYPE_U8, ranges[i].bytes);
        require(t.tensor.rank == 2 && t.tensor.shape[0] == v.rows &&
                t.tensor.shape[1] == (i ? v.cols / Q4_GROUP_SIZE : v.cols / (8 / v.bits)),
                "%s: wrong matrix geometry", name);
        memcpy(dst + ranges[i].offset, t.data, ranges[i].bytes);
    }
}

static void load_expert(const fixture *f, q4_u32 id, moe_expert_view v, uint8_t *dst) {
    char name[64];
    snprintf(name, sizeof name, "layers.0.experts.%u.gate_up", id);
    copy_affine(f, name, v.gate_up, dst);
    snprintf(name, sizeof name, "layers.0.experts.%u.down", id);
    copy_affine(f, name, v.down, dst);
}

static void split_matrix(const uint8_t *base, q4_affine_view v, uint8_t *high, uint8_t *low, q4bp_matrix m) {
    require(v.rows == m.rows && v.cols == m.cols && v.bits == 4 && v.q.bytes == 2 * m.hi.bytes &&
            m.hi.bytes == m.lo.bytes && v.scale.bytes == m.scale.bytes && v.bias.bytes == m.bias.bytes,
            "fixture and split matrix geometry disagree");
    const uint8_t *src = base + v.q.offset;
    uint8_t *hi = high + m.hi.offset, *lo = low + m.lo.offset;
    // Independent scalar fixture packer: simple element indexing, not the Metal word reconstruction.
    for (size_t j = 0; j < m.lo.bytes; ++j) {
        unsigned h = 0, l = 0;
        for (unsigned k = 0; k < 4; ++k) {
            unsigned q = q4_nibble(src[2 * j + k / 2], k);
            h |= (q >> 2) << (2 * k);
            l |= (q & 3u) << (2 * k);
        }
        hi[j] = h;
        lo[j] = l;
        require(q4bp_merge4(hi[j], lo[j]) == (src[2 * j] | (unsigned)src[2 * j + 1] << 8),
                "real fixture changed during split/merge at byte %zu", j);
    }
    memcpy(high + m.scale.offset, base + v.scale.offset, m.scale.bytes);
    memcpy(high + m.bias.offset, base + v.bias.offset, m.bias.bytes);
    require(!memcmp(high + m.scale.offset, base + v.scale.offset, m.scale.bytes) &&
            !memcmp(high + m.bias.offset, base + v.bias.offset, m.bias.bytes), "original FP16 metadata changed");
}

static void split_expert(const uint8_t *base, moe_expert_view v, uint8_t *high, uint8_t *low) {
    split_matrix(base, v.gate_up, high, low, geometry.gate_up);
    split_matrix(base, v.down, high, low, geometry.down);
}

static float midpoint_row(const uint8_t *base, q4_affine_view v, size_t row, const float *x) {
    size_t groups = v.cols / Q4_GROUP_SIZE, meta = row * groups;
    const uint8_t *codes = base + v.q.offset + row * v.cols / 2;
    const _Float16 *scale = (const void *)(base + v.scale.offset);
    const _Float16 *bias = (const void *)(base + v.bias.offset);
    float sum = 0.0f;
    for (size_t k = 0; k < v.cols; ++k) {
        size_t g = meta + k / Q4_GROUP_SIZE;
        float code = (q4_nibble(codes[k / 2], k) & 12u) + 1.5f;
        sum = fmaf(fmaf(scale[g], code, bias[g]), x[k], sum);
    }
    return sum;
}

static void compare_cpu(const char *what, const float *gpu, const float *cpu, size_t count) {
    double err = 0.0, norm = 0.0;
    for (size_t i = 0; i < count; ++i) {
        require(isfinite(gpu[i]) && isfinite(cpu[i]), "%s nonfinite at %zu", what, i);
        double d = (double)gpu[i] - cpu[i];
        err += d * d;
        norm += (double)cpu[i] * cpu[i];
    }
    double relative = sqrt(err / norm);
    require(norm > 0.0 && relative < 4e-5, "%s vs FP32 CPU midpoint relL2=%.8g", what, relative);
    printf("midpoint %s relL2=%.8g\n", what, relative);
}

static void check_midpoint(moe_shape s, const uint8_t *base, moe_expert_view v, const float *x,
                           const q4_router_topk *top, const moe_workspace *w, const uint8_t *exact,
                           const uint8_t *split, const float *output) {
    float activated[s.intermediate], down[s.hidden], combined[s.hidden];
    for (q4_u32 r = 0; r < s.intermediate; ++r) {
        float gate = midpoint_row(base, v.gate_up, 2 * r, x);
        float up = midpoint_row(base, v.gate_up, 2 * r + 1, x);
        activated[r] = (gate * (1.0f / (1.0f + expf(-gate)))) * up;
    }
    size_t rank = Q4_ROUTER_K - 1;
    const float *actual_activated = (const void *)(split + w->activated);
    const float *native_activated = (const void *)(exact + w->activated);
    compare_cpu("gate_up", actual_activated + rank * s.intermediate, activated, s.intermediate);
    require(memcmp(native_activated + rank * s.intermediate, actual_activated + rank * s.intermediate,
                   s.intermediate * sizeof(float)) != 0, "midpoint incorrectly used the ready Q4 codes");
    const float *native_down = (const void *)(exact + w->down);
    const float *native_shared = (const void *)(exact + w->shared);
    float shared_gate = *(const float *)(exact + w->shared_gate);
    for (q4_u32 r = 0; r < s.hidden; ++r) {
        down[r] = midpoint_row(base, v.down, r, activated);
        float routed = 0.0f;
        for (size_t k = 0; k < rank; ++k)
            routed = fmaf(top->weights[k], native_down[k * s.hidden + r], routed);
        routed = fmaf(top->weights[rank], down[r], routed);
        combined[r] = fmaf(shared_gate, native_shared[r], routed);
    }
    const float *actual_down = (const void *)(split + w->down);
    compare_cpu("down", actual_down + rank * s.hidden, down, s.hidden);
    compare_cpu("combined", output, combined, s.hidden);
}

static void run_gpu(const fixture *f, const fixture *oracle, const char *library, q4_u32 tokens) {
    fixture_identity a = fixture_get_identity(f), b = fixture_get_identity(oracle);
    require(a.layer == 0 && b.layer == 0 && !memcmp(a.pack_id, b.pack_id, sizeof a.pack_id),
            "expected matching L00 packed fixtures");
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLLibrary> lib = load_library(device, library);
    require(queue != nil, "Metal command queue unavailable");
    const moe_shape s = {2048, 512, 512, 256};
    NSUInteger resident_bytes = 0;
    moe_resident_views views = resident_layout(&resident_bytes, s);
    id<MTLBuffer> resident = buffer(device, resident_bytes);
    copy_affine(f, "layers.0.mlp.gate.weight", views.router, resident.contents);
    copy_affine(f, "layers.0.mlp.shared_expert.gate_proj.weight", views.shared_gate, resident.contents);
    copy_affine(f, "layers.0.mlp.shared_expert.up_proj.weight", views.shared_up, resident.contents);
    copy_affine(f, "layers.0.mlp.shared_expert.down_proj.weight", views.shared_down, resident.contents);
    copy_affine(f, "layers.0.mlp.shared_expert_gate.weight", views.shared_router, resident.contents);
    M1MoE *moe = make_moe(device, lib, &views, s.intermediate);
    NSError *error = nil;
    M1MoE *split_moe = moe_create_split(device, lib, &views, s.intermediate, &error);
    require(split_moe != nil, "split pipeline: %s", error.localizedDescription.UTF8String ?: "unknown error");
    moe_workspace w = layout(moe, tokens);
    size_t token_bytes = s.hidden * sizeof(float), io_bytes = tokens * token_bytes;
    fixture_tensor_view x = get_tensor(oracle, "moe.in", Q4_DTYPE_F32, 8 * token_bytes);
    // The C descriptors and contents pointers borrow these Objective-C objects.
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> input = buffer(device, 16 + io_bytes);
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> exact_space = buffer(device, 256 + w.bytes);
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> exact_output = buffer(device, 4 + io_bytes);
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> split_space = buffer(device, 256 + w.bytes);
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> split_output = buffer(device, 4 + io_bytes);
    moe_buffers exact_b = {input, exact_space, exact_output, 16, 256, 4};
    moe_buffers split_b = {input, split_space, split_output, 16, 256, 4};
    memcpy(contents_at(input, exact_b.input_offset), x.data, io_bytes);
    uint8_t *exact = contents_at(exact_space, exact_b.workspace_offset);
    uint8_t *split_work = contents_at(split_space, split_b.workspace_offset);
    const float *exact_out = contents_at(exact_output, exact_b.output_offset);
    const float *out = contents_at(split_output, split_b.output_offset);
    memset(exact, 0, w.bytes);
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    require(moe_encode_router(moe, e, resident, &exact_b, tokens), "natural router encode failed");
    finish(cmd, e);
    const q4_router_topk *routes = (const void *)(exact + w.topk);
    fixture_tensor_view ids = get_tensor(oracle, "moe.router.out.2", Q4_DTYPE_I64, 8 * Q4_ROUTER_K * sizeof(int64_t));
    const int64_t *packed_ids = ids.data;
    bool selected[MOE_MAX_EXPERTS] = {false};
    for (q4_u32 t = 0; t < tokens; ++t)
        for (q4_u32 k = 0; k < Q4_ROUTER_K; ++k) {
            q4_u32 id = routes[t].ids[k];
            require(id < s.experts, "natural router ID %u invalid", id);
            bool found = false;
            for (q4_u32 p = 0; p < Q4_ROUTER_K; ++p) found |= packed_ids[t * Q4_ROUTER_K + p] == id;
            require(found, "native routes differ from L00 packed oracle at token %u", t);
            selected[id] = true;
        }

    id<MTLBuffer> table = buffer(device, s.experts * sizeof(moe_expert_view));
    moe_expert_view *entries = table.contents;
    memset(entries, 0, table.length);
    NSUInteger slab_bytes = 0;
    q4_u32 slots = 0;
    for (q4_u32 id = 0; id < s.experts; ++id)
        if (selected[id]) {
            entries[id] = expert_layout(&slab_bytes, s);
            ++slots;
        }
    id<MTLBuffer> slab = buffer(device, slab_bytes);
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> high = buffer(device, geometry.hi_first + s.experts * geometry.hi_stride);
    id<MTLBuffer> low = buffer(device, slots * geometry.lo_stride);
    id<MTLBuffer> ready = buffer(device, 16 + s.experts * sizeof(q4_u32));
    id<MTLBuffer> eligible = buffer(device, 16 + tokens * sizeof(q4_u32));
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> verdicts = buffer(device, 16 + tokens * sizeof(moe_split_verdict));
    moe_split_buffers split = {.high = high, .low = low, .ready = ready, .eligible = eligible, .verdicts = verdicts,
        .high_offset = geometry.hi_first, .ready_offset = 16, .eligible_offset = 16, .verdicts_offset = 16,
        .layer = 0, .low_slots = slots, .geometry = &geometry};
    q4_u32 original[MOE_MAX_EXPERTS], *lookup = contents_at(ready, split.ready_offset);
    q4_u32 *policy = contents_at(eligible, split.eligible_offset);
    moe_split_verdict *verdict = contents_at(verdicts, split.verdicts_offset);
    q4_u32 slot = slots;
    for (q4_u32 id = 0; id < s.experts; ++id) {
        original[id] = UINT32_MAX;
        if (!selected[id]) continue;
        require(moe_validate_expert(moe, &entries[id], slab.length), "invalid native expert %u", id);
        load_expert(f, id, entries[id], slab.contents);
        original[id] = --slot; // Dense cache slots deliberately do not follow expert ID.
        split_expert(slab.contents, entries[id], contents_at(high, split.high_offset + id * geometry.hi_stride),
                     contents_at(low, slot * geometry.lo_stride));
    }
    cmd = [queue commandBuffer];
    e = [cmd computeCommandEncoder];
    require(moe_encode_experts(moe, e, resident, slab, table, &exact_b, tokens), "native expert encode failed");
    finish(cmd, e);

    const q4_u32 first = routes[0].ids[0], bottom = routes[0].ids[Q4_ROUTER_K - 1];
    enum { HIT, MIDPOINT, STRICT, OTHER_RANK, TWO_MISSES, BAD_SLOT, BAD_POLICY, EMPTY };
    const char *cases[] = {"all hit", "admitted bottom", "exact-only bottom", "nonbottom miss", "two misses",
                          "invalid low slot", "unknown eligibility", "zero low slots"};
    const float gain_l00 = checked_split_gain(0), gain_l36 = checked_split_gain(36);
    const struct { unsigned kind; q4_u32 layer; float gain; } scenarios[] = {
        {HIT, 0, 0.0f}, {HIT, 0, 1.0f}, {HIT, 0, gain_l00}, {HIT, 36, gain_l36},
        {MIDPOINT, 0, 0.0f}, {MIDPOINT, 0, 1.0f}, {MIDPOINT, 0, gain_l00}, {MIDPOINT, 36, gain_l36},
        {STRICT, 36, gain_l36}, {OTHER_RANK, 36, gain_l36}, {TWO_MISSES, 36, gain_l36},
        {BAD_SLOT, 36, gain_l36}, {BAD_POLICY, 36, gain_l36}, {EMPTY, 36, gain_l36},
    };
    float legacy_output[s.hidden];
    uint8_t *legacy_projections = malloc(w.routed);
    require(legacy_projections != NULL, "legacy workspace snapshot allocation failed");
    for (size_t i = 0; i < sizeof scenarios / sizeof scenarios[0]; ++i) {
        unsigned c = scenarios[i].kind;
        split.layer = scenarios[i].layer;
        split.midpoint_gain = scenarios[i].gain;
        memcpy(lookup, original, s.experts * sizeof(*lookup));
        memset(policy, 0, tokens * sizeof(*policy));
        policy[0] = c == BAD_POLICY ? 2 : 1;
        split.eligible = c == STRICT ? nil : eligible;
        split.low = c == EMPTY ? nil : low;
        split.low_slots = c == EMPTY ? 0 : slots;
        if (c == MIDPOINT || c == STRICT || c == TWO_MISSES || c == BAD_POLICY) lookup[bottom] = UINT32_MAX;
        if (c == OTHER_RANK || c == TWO_MISSES) lookup[first] = UINT32_MAX;
        if (c == BAD_SLOT) lookup[bottom] = slots;
        if (c == EMPTY) memset(lookup, 0xff, s.experts * sizeof(*lookup));
        memset(split_work, 0, w.bytes);
        memset(contents_at(split_output, split_b.output_offset), 0xff, io_bytes);
        memset(verdict, 0xff, tokens * sizeof(*verdict));
        cmd = [queue commandBuffer];
        e = [cmd computeCommandEncoder];
        if (c == MIDPOINT && split.midpoint_gain == 0.0f) {
            require(moe_encode_router(split_moe, e, resident, &split_b, tokens) &&
                    moe_encode_split_experts(split_moe, e, resident, &split, &split_b, tokens),
                    "router + split expert encode failed");
        } else {
            require(moe_encode_split(split_moe, e, resident, &split, &split_b, tokens), "%s encode failed", cases[c]);
        }
        finish(cmd, e);
        const q4_u32 *replay = (const void *)(split_work + w.missing);
        const float *routed = (const void *)(split_work + w.routed);
        for (q4_u32 t = 0; t < tokens; ++t) {
            q4_u32 missing = 0, midpoint = c == MIDPOINT && t == 0 ? BOTTOM : 0;
            for (q4_u32 k = 0; k < Q4_ROUTER_K; ++k)
                if (lookup[routes[t].ids[k]] >= split.low_slots) missing |= 1u << k;
            q4_u32 denied = missing & ~midpoint;
            require(verdict[t].layer == split.layer && verdict[t].token == t && verdict[t].missing_mask == missing &&
                    verdict[t].midpoint_mask == midpoint && verdict[t].replay_mask == denied && replay[t] == denied &&
                    !memcmp(verdict[t].ids, routes[t].ids, sizeof verdict[t].ids), "%s token %u invalid verdict", cases[c], t);
            const float *y = out + t * s.hidden;
            if (denied) {
                for (q4_u32 j = 0; j < s.hidden; ++j)
                    require(y[j] == 0.0f && routed[t * s.hidden + j] == 0.0f,
                            "%s token %u unsafe replay output", cases[c], t);
            } else if (!midpoint) {
                require(!memcmp(y, exact_out + t * s.hidden, token_bytes), "%s token %u exact hit drift", cases[c], t);
            }
            if (!denied) check_split_combine(cases[c], s, &w, split_work, out, t, midpoint, split.midpoint_gain);
        }
        if (c == HIT) require(!memcmp(split_work, exact, w.bytes), "exact hit intermediate FP32 values differ");
        if (c == MIDPOINT) {
            if (split.midpoint_gain == 0.0f) {
                memcpy(legacy_projections, split_work, w.routed);
                memcpy(legacy_output, out, token_bytes);
                check_midpoint(s, slab.contents, entries[bottom], contents_at(input, exact_b.input_offset), routes, &w,
                               exact, split_work, out);
            } else {
                require(!memcmp(legacy_projections, split_work, w.routed), "midpoint gain changed scalar projections");
                bool same = !memcmp(legacy_output, out, token_bytes);
                require(same == (split.midpoint_gain == 1.0f), "wrong scalar midpoint output change at gain %.9g",
                        split.midpoint_gain);
            }
        }
        printf("fixture=L00 scalar_rows=%u gain_layer=L%02u gain=%.9g case=%s passed\n",
               tokens, split.layer, split.midpoint_gain, cases[c]);
    }
    free(legacy_projections);

    split.low = low;
    split.low_slots = slots;
    split.eligible = eligible;
    memcpy(lookup, original, s.experts * sizeof(*lookup));
    policy[0] = 1;
    reject_split_gains("moe_encode_split", moe_encode_split, split_moe, resident, split, &split_b, tokens);
    reject_split_gains("moe_encode_split_experts", moe_encode_split_experts, split_moe, resident, split, &split_b,
                       tokens);
    cmd = [queue commandBuffer];
    e = [cmd computeCommandEncoder];
    require(!moe_encode_split(moe, e, resident, &split, &split_b, tokens), "default MoE accepted opt-in encode");
    split.ready_offset = ready.length;
    require(!moe_encode_split(split_moe, e, resident, &split, &split_b, tokens), "short readiness table accepted");
    split.ready_offset = 16;
    q4bp_geometry bad = geometry;
    bad.down.hi.offset = geometry.hi_stride - 2;
    split.geometry = &bad;
    require(!moe_encode_split(split_moe, e, resident, &split, &split_b, tokens), "out-of-range high geometry accepted");
    [e endEncoding];
    puts("L00 split MoE exact-hit, bounded-midpoint, fail-closed replay checks passed");
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        bool pack = argc == 3 && !strcmp(argv[1], "pack");
        require(pack || argc == 4, "usage: bitplane-test {pack SOURCE | METALLIB SOURCE PACKED_ORACLE}");
        fixture *f = open_fixture(argv[2]);
        if (pack) {
            NSUInteger bytes = 0;
            moe_expert_view v = expert_layout(&bytes, (moe_shape){2048, 512, 512, 256});
            uint8_t *base = malloc(bytes), *hi = malloc(geometry.hi_stride), *lo = malloc(geometry.lo_stride);
            require(base && hi && lo, "CPU pack buffers unavailable");
            load_expert(f, 2, v, base);
            split_expert(base, v, hi, lo);
            free(base);
            free(hi);
            free(lo);
            puts("L00 expert 2 exact Q4 byte split/merge and original metadata verified (CPU only)");
        } else {
            fixture *oracle = open_fixture(argv[3]);
            run_gpu(f, oracle, argv[1], 1);
            run_gpu(f, oracle, argv[1], 2);
            fixture_close(oracle);
        }
        fixture_close(f);
    }
    return 0;
}
