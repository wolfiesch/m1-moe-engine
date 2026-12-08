#import "support.h"
#include "../../diff/diff.h"

static fixture *open_fixture(const char *path) {
    fixture *f = NULL;
    char error[256];
    require(fixture_open(path, &f, error, sizeof error) == FIXTURE_OK, "%s: %s", path, error);
    return f;
}

static fixture_tensor_view tensor(const fixture *f, const char *name, q4_u32 dtype,
                                  q4_u32 rank, q4_u32 a, q4_u32 b, q4_u32 c) {
    fixture_tensor_view v;
    require(fixture_tensor(f, name, &v) == FIXTURE_OK && v.tensor.dtype == dtype &&
            v.tensor.rank == rank && v.tensor.shape[0] == a && v.tensor.shape[1] == b &&
            (rank == 2 || v.tensor.shape[2] == c), "%s: missing tensor or wrong shape/dtype", name);
    return v;
}

static void copy_affine(const fixture *f, const char *base, q4_affine_view v, id<MTLBuffer> buffer) {
    const char *suffixes[] = {"q", "scale", "bias"};
    q4_range ranges[] = {v.q, v.scale, v.bias};
    char name[160];
    for (size_t i = 0; i < 3; ++i) {
        snprintf(name, sizeof name, "%s.%s", base, suffixes[i]);
        fixture_tensor_view t = tensor(f, name, i == 0 ? Q4_DTYPE_U8 : Q4_DTYPE_F16, 2, v.rows,
                                      i == 0 ? v.cols / (8 / v.bits) : v.cols / Q4_GROUP_SIZE, 0);
        require(t.tensor.range.bytes == ranges[i].bytes, "%s: wrong plane size", name);
        memcpy((uint8_t *)buffer.contents + ranges[i].offset, t.data, ranges[i].bytes);
    }
}

static void compare_f32(const char *name, const float *actual, const float *expected, size_t n) {
    double maxabs = 0, sq = 0, norm = 0;
    for (size_t i = 0; i < n; ++i) {
        require(isfinite(actual[i]) && isfinite(expected[i]), "%s[%zu]: nonfinite", name, i);
        double d = (double)actual[i] - expected[i];
        maxabs = fmax(maxabs, fabs(d));
        sq += d * d;
        norm += (double)expected[i] * expected[i];
    }
    double relative_l2 = sqrt(norm > 0 ? sq / norm : sq);
    printf("%-21s candidate_vs_packed max_abs=%.8g rel_l2=%.8g\n", name, maxabs, relative_l2);
    require(maxabs <= 1e-4 && relative_l2 <= 3e-5, "%s: packed-math budget exceeded", name);
}

static void check_routes(const fixture *f, const fixture *oracle, const q4_router_topk *routes,
                         q4_u32 tokens, q4_u32 experts, bool selected[MOE_MAX_EXPERTS]) {
    fixture_tensor_view ids = tensor(oracle, "moe.router.out.2", Q4_DTYPE_I64, 2, tokens, Q4_ROUTER_K, 0);
    fixture_tensor_view probs = tensor(oracle, "moe.router.out.1", Q4_DTYPE_F32, 2, tokens, Q4_ROUTER_K, 0);
    fixture_tensor_view source_ids = tensor(f, "ref.router_topk", Q4_DTYPE_I16, 2, tokens, Q4_ROUTER_K, 0);
    const int64_t *expected = ids.data;
    const int16_t *source = source_ids.data;
    q4_u32 source_sets = 0;
    float maxabs = 0.0f;
    for (q4_u32 t = 0; t < tokens; ++t) {
        float sum = 0.0f;
        bool same_set = true;
        for (q4_u32 k = 0; k < Q4_ROUTER_K; ++k) {
            size_t i = (size_t)t * Q4_ROUTER_K + k;
            q4_u32 id = routes[t].ids[k];
            require(id < experts && id == expected[i], "packed top-8[%u,%u]: GPU %u != CPU %lld", t, k, id, expected[i]);
            selected[id] = true;
            float w = routes[t].weights[k];
            require(isfinite(w) && w >= 0, "invalid normalized weight for token %u slot %u", t, k);
            maxabs = fmaxf(maxabs, fabsf(w - ((const float *)probs.data)[i]));
            sum += w;
            bool has_expert = false;
            for (q4_u32 j = 0; j < Q4_ROUTER_K; ++j)
                has_expert |= id == (q4_u32)source[t * Q4_ROUTER_K + j];
            same_set &= has_expert;
        }
        require(fabsf(sum - 1.0f) <= 3e-7f, "router token %u weights sum to %.9g", t, sum);
        source_sets += same_set;
    }
    printf("%-21s candidate_vs_packed max_abs=%.8g\n", "moe.router.out.1", maxabs);
    require(maxabs <= 2e-6f, "packed normalized top-k weights exceeded tolerance");
    printf("%-21s candidate_vs_packed exact_order=%u/%u; packed_vs_BF16 exact_set=%u/%u\n",
           "moe.router.out.2", tokens, tokens, source_sets, tokens);
    require(source_sets < tokens, "L00 must exercise packed routing that differs from BF16 routing");
}

static void edge_router(id<MTLDevice> device, id<MTLLibrary> lib, id<MTLCommandQueue> queue) {
    const moe_shape shape = {64, 64, 64, 13};
    NSUInteger bytes = 0;
    moe_resident_views views = resident_layout(&bytes, shape);
    id<MTLBuffer> resident = buffer(device, bytes);
    memset(resident.contents, 0, resident.length);
    _Float16 *bias = (_Float16 *)((uint8_t *)resident.contents + views.router.bias.offset);
    for (q4_u32 row = 0; row < shape.experts; ++row) bias[row] = row == 10 || row == 12 ? 1000 : -960;
    M1MoE *moe = make_moe(device, lib, &views, shape.intermediate);
    moe_workspace w = layout(moe, 1);
    id<MTLBuffer> space = buffer(device, w.bytes);
    id<MTLBuffer> input = buffer(device, shape.hidden * sizeof(float));
    for (q4_u32 i = 0; i < shape.hidden; ++i) ((float *)input.contents)[i] = 1.0f / 64;
    moe_buffers b = {.input = input, .workspace = space};
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    require(moe_encode_router(moe, e, resident, &b, 1), "edge router encode failed");
    finish(cmd, e);
    const q4_router_topk *top = contents_at(space, w.topk);
    const q4_router_topk want = {{10, 12, 0, 1, 2, 3, 4, 5}, {0.5f, 0.5f, 0, 0, 0, 0, 0, 0}};
    require(memcmp(top, &want, sizeof want) == 0, "stable softmax, tie order, or inactive SIMD lanes failed");
    puts("edge router: stable softmax and exact tie order");
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        require(argc == 4, "usage: fixture-test METALLIB SOURCE_FIXTURE PACKED_ORACLE");
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLLibrary> lib = load_library(device, argv[1]);
        id<MTLCommandQueue> queue = [device newCommandQueue];
        require(queue != nil, "Metal command queue unavailable");
        printf("Metal device: %s\n", device.name.UTF8String);
        edge_router(device, lib, queue);
        fixture *f = open_fixture(argv[2]), *oracle = open_fixture(argv[3]);
        fixture_identity source_identity = fixture_get_identity(f), oracle_identity = fixture_get_identity(oracle);
        require(source_identity.layer == 0 && oracle_identity.layer == 0 &&
                !memcmp(source_identity.pack_id, oracle_identity.pack_id, sizeof source_identity.pack_id),
                "expected matching L00 source and oracle pack identities");
        const moe_shape shape = {2048, 512, 512, 256};
        const q4_u32 tokens = 8;
        fixture_tensor_view x = tensor(oracle, "moe.in", Q4_DTYPE_F32, 3, 1, tokens, shape.hidden);
        NSUInteger resident_bytes = 0;
        moe_resident_views views = resident_layout(&resident_bytes, shape);
        id<MTLBuffer> resident = buffer(device, resident_bytes);
        copy_affine(f, "layers.0.mlp.gate.weight", views.router, resident);
        copy_affine(f, "layers.0.mlp.shared_expert.gate_proj.weight", views.shared_gate, resident);
        copy_affine(f, "layers.0.mlp.shared_expert.up_proj.weight", views.shared_up, resident);
        copy_affine(f, "layers.0.mlp.shared_expert.down_proj.weight", views.shared_down, resident);
        copy_affine(f, "layers.0.mlp.shared_expert_gate.weight", views.shared_router, resident);
        M1MoE *moe = make_moe(device, lib, &views, shape.intermediate);
        moe_workspace w = layout(moe, tokens);
        // Nonzero offsets cover use of subranges in larger inference buffers.
        id<MTLBuffer> input = buffer(device, 16 + x.tensor.range.bytes);
        id<MTLBuffer> space = buffer(device, 256 + w.bytes);
        id<MTLBuffer> output = buffer(device, 4 + x.tensor.range.bytes);
        moe_buffers b = {input, space, output, 16, 256, 4};
        memcpy(contents_at(input, b.input_offset), x.data, x.tensor.range.bytes);
        uint8_t *workspace = contents_at(space, b.workspace_offset);

        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
        require(moe_encode_router(moe, e, resident, &b, tokens), "L00 router encode failed");
        finish(cmd, e);
        fixture_tensor_view logits = tensor(oracle, "moe.router.out.0", Q4_DTYPE_F32, 2, tokens, shape.experts, 0);
        fixture_tensor_view bf16 = tensor(f, "ref.router_logits", Q4_DTYPE_BF16, 2, tokens, shape.experts, 0);
        fixture_tensor_view candidate_logits = logits;
        candidate_logits.data = workspace + w.logits;
        diff_metrics budget = {1e-4, 3e-5, 1e-3};
        diff_report report;
        char error[256];
        int status = diff_layer(&candidate_logits, &logits, &bf16, 0.05, &budget, &report, error, sizeof error);
        require(status == DIFF_OK, "L00 router logits: %s", error);
        printf("%-21s candidate_vs_packed max_abs=%.8g rel_l2=%.8g; packed_vs_BF16 max_abs=%.8g rel_l2=%.8g\n",
               "moe.router.out.0", report.kernel_math.maxabs, report.kernel_math.rel_l2,
               report.quant_drift.maxabs, report.quant_drift.rel_l2);
        bool selected[MOE_MAX_EXPERTS] = {false};
        const q4_router_topk *routes = (const void *)(workspace + w.topk);
        check_routes(f, oracle, routes, tokens, shape.experts, selected);

        // Populate only the IDs the actual GPU router emitted (including packed-only IDs).
        id<MTLBuffer> table = buffer(device, shape.experts * sizeof(moe_expert_view));
        moe_expert_view *entries = table.contents;
        memset(entries, 0, table.length);
        NSUInteger slab_bytes = 0;
        for (q4_u32 id = 0; id < shape.experts; ++id)
            if (selected[id]) entries[id] = expert_layout(&slab_bytes, shape);
        id<MTLBuffer> slab = buffer(device, slab_bytes);
        for (q4_u32 id = 0; id < shape.experts; ++id) {
            if (!selected[id]) continue;
            char name[64];
            require(moe_validate_expert(moe, &entries[id], slab.length), "invalid native expert %u view", id);
            snprintf(name, sizeof name, "layers.0.experts.%u.gate_up", id);
            copy_affine(f, name, entries[id].gate_up, slab);
            snprintf(name, sizeof name, "layers.0.experts.%u.down", id);
            copy_affine(f, name, entries[id].down, slab);
        }
        cmd = [queue commandBuffer];
        e = [cmd computeCommandEncoder];
        require(moe_encode_experts(moe, e, resident, slab, table, &b, tokens), "L00 expert encode failed");
        finish(cmd, e);
        const q4_u32 *misses = (const void *)(workspace + w.missing);
        for (q4_u32 t = 0; t < tokens; ++t) require(misses[t] == 0, "L00 token %u missed a loaded expert", t);
        fixture_tensor_view shared_gate = tensor(oracle, "moe.shared_gate.out", Q4_DTYPE_F32, 2, tokens, 1, 0);
        fixture_tensor_view shared = tensor(oracle, "moe.shared.out", Q4_DTYPE_F32, 2, tokens, shape.hidden, 0);
        fixture_tensor_view routed = tensor(oracle, "moe.routed.out", Q4_DTYPE_F32, 2, tokens, shape.hidden, 0);
        fixture_tensor_view combined = tensor(oracle, "moe.out", Q4_DTYPE_F32, 3, 1, tokens, shape.hidden);
        const float *result = contents_at(output, b.output_offset);
        compare_f32("moe.shared_gate.out", (const void *)(workspace + w.shared_logit), shared_gate.data, tokens);
        compare_f32("moe.shared.out", (const void *)(workspace + w.shared), shared.data, tokens * shape.hidden);
        compare_f32("moe.routed.out", (const void *)(workspace + w.routed), routed.data, tokens * shape.hidden);
        compare_f32("moe.out", result, combined.data, tokens * shape.hidden);
        puts("source BF16 MoE outputs not sliced; BF16 comparisons are router-only");

        id<MTLBuffer> split = [device newBufferWithBytes:result length:x.tensor.range.bytes options:MTLResourceStorageModeShared];
        require(split != nil, "split output copy failed");
        memset((void *)result, 0, x.tensor.range.bytes);
        cmd = [queue commandBuffer];
        e = [cmd computeCommandEncoder];
        require(moe_encode(moe, e, resident, slab, table, &b, tokens), "L00 fused encode failed");
        finish(cmd, e);
        require(!memcmp(result, split.contents, x.tensor.range.bytes), "split and fused encodes disagree");

        q4_u32 missing_id = routes[0].ids[3];
        entries[missing_id] = (moe_expert_view){0};
        cmd = [queue commandBuffer];
        e = [cmd computeCommandEncoder];
        require(moe_encode_experts(moe, e, resident, slab, table, &b, tokens), "L00 cache-miss encode failed");
        finish(cmd, e);
        for (q4_u32 t = 0; t < tokens; ++t) {
            q4_u32 mask = 0;
            for (q4_u32 k = 0; k < Q4_ROUTER_K; ++k)
                if (routes[t].ids[k] == missing_id) mask |= 1u << k;
            require(misses[t] == mask, "token %u: wrong expert-miss mask", t);
            size_t j = t * shape.hidden;
            if (mask) {
                const float *routed_result = (const void *)(workspace + w.routed);
                for (q4_u32 h = 0; h < shape.hidden; ++h)
                    require(isnan(result[j + h]) && isnan(routed_result[j + h]), "token %u: partial expert sum was exposed", t);
            } else {
                require(!memcmp(result + j, (const float *)split.contents + j, shape.hidden * sizeof(float)),
                        "token %u: cache miss affected an unrelated token", t);
            }
        }
        fixture_close(oracle);
        fixture_close(f);
        puts("L00 MoE Metal correctness passed (split, fused, cache miss)");
    }
    return 0;
}
