#import "support.h"
#include "../../diff/fixture.h"
#include "batched_cpu.h"

@interface BatchCase : NSObject {
@public
    moe_shape shape;
    moe_resident_views views;
    id<MTLBuffer> resident, slab, table, input;
    q4_u64 expert_bytes;
    const char *name;
}
@end
@implementation BatchCase
@end

static fixture *open_data(const char *path) {
    fixture *f = NULL;
    char err[256] = {0};
    require(fixture_open(path, &f, err, sizeof err) == FIXTURE_OK, "%s: %s", path, err);
    return f;
}

static const void *tensor_data(const fixture *f, const char *name, q4_u32 dtype, size_t bytes) {
    fixture_tensor_view v;
    require(fixture_tensor(f, name, &v) == FIXTURE_OK && v.tensor.dtype == dtype &&
            v.tensor.range.bytes == bytes, "%s: missing or wrong size/dtype", name);
    return v.data;
}

static q4_u64 weight_bytes(q4_affine_view v) { return v.q.bytes + v.scale.bytes + v.bias.bytes; }

static void load_matrix(const fixture *f, const char *key, q4_affine_view v, id<MTLBuffer> b) {
    const char *suffix[] = {"q", "scale", "bias"};
    q4_range range[] = {v.q, v.scale, v.bias};
    for (unsigned i = 0; i < 3; ++i) {
        char name[128];
        snprintf(name, sizeof name, "%s.%s", key, suffix[i]);
        memcpy(contents_at(b, range[i].offset), tensor_data(f, name, i ? Q4_DTYPE_F16 : Q4_DTYPE_U8, range[i].bytes),
               range[i].bytes);
    }
}

static uint32_t random_u32(uint32_t *seed) {
    uint32_t v = *seed;
    v ^= v << 13; v ^= v >> 17; v ^= v << 5;
    return *seed = v;
}

static void fill_matrix(q4_affine_view v, id<MTLBuffer> b, uint32_t *seed) {
    uint32_t *q = contents_at(b, v.q.offset);
    _Float16 *scale = contents_at(b, v.scale.offset), *bias = contents_at(b, v.bias.offset);
    for (size_t i = 0; i < v.q.bytes/sizeof(*q); ++i) q[i] = random_u32(seed);
    for (size_t i = 0; i < v.scale.bytes/sizeof(*scale); ++i) {
        scale[i] = (_Float16)(0.002f + (random_u32(seed) & 255u) * 0.000003f);
        bias[i] = (_Float16)(-7.5f * (float)scale[i]);
    }
}

static BatchCase *make_case(id<MTLDevice> device, moe_shape s, const fixture *real, const fixture *oracle,
                            unsigned max_rows, bool overlap, const char *name) {
    BatchCase *c = [BatchCase new];
    c->shape = s; c->name = name;
    NSUInteger bytes = 0;
    c->views = resident_layout(&bytes, s);
    c->resident = buffer(device, bytes);
    c->input = buffer(device, (NSUInteger)max_rows * s.hidden * sizeof(float));
    c->table = buffer(device, s.experts * sizeof(moe_expert_view));
    moe_expert_view *entries = c->table.contents;
    memset(entries, 0, c->table.length);
    bool active[MOE_MAX_EXPERTS] = {false};
    uint32_t seed = 0xde5ca771u;
    float *x = c->input.contents;
    const char *shared_names[] = {"gate.weight", "shared_expert.gate_proj.weight", "shared_expert.up_proj.weight",
                                  "shared_expert.down_proj.weight", "shared_expert_gate.weight"};
    q4_affine_view rv[] = {c->views.router, c->views.shared_gate, c->views.shared_up, c->views.shared_down,
                           c->views.shared_router};
    if (real) {
        for (unsigned i = 0; i < 5; ++i) {
            char key[128];
            snprintf(key, sizeof key, "layers.0.mlp.%s", shared_names[i]);
            load_matrix(real, key, rv[i], c->resident);
        }
        memcpy(x, tensor_data(oracle, "moe.in", Q4_DTYPE_F32, c->input.length), c->input.length);
        const int64_t *ids = tensor_data(oracle, "moe.router.out.2", Q4_DTYPE_I64, max_rows * Q4_ROUTER_K * sizeof(int64_t));
        for (unsigned i = 0; i < max_rows * Q4_ROUTER_K; ++i) {
            require(ids[i] >= 0 && ids[i] < s.experts, "real L00 route outside model");
            active[ids[i]] = true;
        }
    } else {
        for (unsigned i = 1; i < 5; ++i) fill_matrix(rv[i], c->resident, &seed);
        // Natural routing with independently known winners and nontrivial projections.
        // Disjoint mode covers 32 distinct groups of eight expert IDs at model geometry.
        unsigned groups = s.experts / Q4_ROUTER_K;
        uint8_t *q = contents_at(c->resident, rv[0].q.offset);
        _Float16 *scale = contents_at(c->resident, rv[0].scale.offset);
        memset(q, 0, rv[0].q.bytes);
        memset(contents_at(c->resident, rv[0].bias.offset), 0, rv[0].bias.bytes);
        for (size_t i = 0; i < rv[0].scale.bytes / sizeof(*scale); ++i) scale[i] = 0.03125f;
        for (unsigned id = 0; id < s.experts; ++id) {
            q[id * s.hidden + id / Q4_ROUTER_K] = 8 + id % Q4_ROUTER_K;
            active[id] = !overlap || id < Q4_ROUTER_K;
        }
        for (unsigned row = 0; row < max_rows; ++row) {
            for (unsigned j = 0; j < s.hidden; ++j)
                x[row * s.hidden + j] = j < groups ? 0.0f : ((int)(random_u32(&seed) & 255u) - 127) * 0.0008f;
            x[row * s.hidden + (overlap ? 0 : row % groups)] = 1.0f;
        }
    }
    bytes = 0;
    for (unsigned id = 0; id < s.experts; ++id) if (active[id]) entries[id] = expert_layout(&bytes, s);
    c->slab = buffer(device, bytes);
    for (unsigned id = 0; id < s.experts; ++id) {
        if (!active[id]) continue;
        if (real) {
            char key[128];
            snprintf(key, sizeof key, "layers.0.experts.%u.gate_up", id);
            load_matrix(real, key, entries[id].gate_up, c->slab);
            snprintf(key, sizeof key, "layers.0.experts.%u.down", id);
            load_matrix(real, key, entries[id].down, c->slab);
        } else {
            fill_matrix(entries[id].gate_up, c->slab, &seed);
            fill_matrix(entries[id].down, c->slab, &seed);
        }
        c->expert_bytes = weight_bytes(entries[id].gate_up) + weight_bytes(entries[id].down);
    }
    return c;
}

static uint64_t now_ns(void) { return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW); }

typedef struct { double gpu_ns; uint64_t host_ns; } batch_time;
typedef enum { SCALAR, GROUPED, HYBRID } native_path;
static const char *const path_name[] = {"scalar", "grouped", "hybrid"};
enum { WARM = 4, MEASURED = 8, REAL_ROWS = 8 };

static batch_time finish_sample(id<MTLCommandBuffer> cmd, id<MTLComputeCommandEncoder> e,
                                 const char *name, uint64_t begin, uint64_t deadline) {
    uint64_t before = now_ns();
    require(before < deadline, "%s exceeded bounded test deadline", name);
    finish_before(cmd, e, MIN(5 * (uint64_t)NSEC_PER_SEC, deadline - before));
    return (batch_time){(cmd.GPUEndTime - cmd.GPUStartTime) * 1e9, now_ns() - begin};
}

static batch_time run_native(id<MTLCommandQueue> queue, BatchCase *c, M1MoE *m, const moe_buffers *b,
                              unsigned rows, native_path path, uint64_t deadline) {
    uint64_t begin = now_ns();
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    BOOL (*encode)(M1MoE *, id<MTLComputeCommandEncoder>, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>,
                   const moe_buffers *, q4_u32) = path == HYBRID ? moe_encode_hybrid
                                               : path == GROUPED ? moe_encode_batched : moe_encode;
    require(encode(m, e, c->resident, c->slab, c->table, b, rows),
            "%s rows=%u path=%s failed to encode", c->name, rows, path_name[path]);
    return finish_sample(cmd, e, c->name, begin, deadline);
}

static unsigned tiles(unsigned count, unsigned tile) { return (count + tile - 1) / tile; }

// Grouped and hybrid paths keep the scalar FP32 summation order, so scratch
// and output must match the scalar control bit for bit.
static void verify_native(BatchCase *c, unsigned rows, const moe_workspace *w, const moe_buffers *a,
                          const moe_buffers *b, const int64_t *known, const float *oracle, bool overlap, unsigned tile) {
    const uint8_t *wa = a->workspace.contents, *wb = b->workspace.contents;
    const float *ya = a->output.contents, *yb = b->output.contents;
    const size_t outputs = (size_t)rows * c->shape.hidden;
    require(!memcmp(wa, wb, w->bytes), "%s rows=%u candidate and native FP32 scratch differ", c->name, rows);
    require(!memcmp(ya, yb, outputs * sizeof(float)), "%s rows=%u exact output differs", c->name, rows);
    const q4_router_topk *routes = (const void *)(wa + w->topk);
    const q4_u32 *missing = (const void *)(wa + w->missing);
    unsigned counts[MOE_MAX_EXPERTS] = {0};
    unsigned experts = c->shape.experts;
    double err = 0.0, norm = 0.0;
    for (unsigned t = 0; t < rows; ++t) {
        require(!missing[t], "%s row %u had an unexpected native miss", c->name, t);
        for (unsigned k = 0; k < Q4_ROUTER_K; ++k) {
            unsigned id = routes[t].ids[k];
            require(id < experts, "invalid natural ID");
            if (known) {
                bool has = false;
                for (unsigned j = 0; j < Q4_ROUTER_K; ++j) has |= known[t*Q4_ROUTER_K+j] == id;
                require(has, "real row %u has route outside packed oracle", t);
            } else {
                unsigned g = overlap ? 0 : t % (experts / Q4_ROUTER_K);
                require(id == Q4_ROUTER_K * g + Q4_ROUTER_K - 1 - k, "%s row %u rank %u wrong natural route", c->name, t, k);
            }
            ++counts[id];
        }
        for (unsigned j = 0; j < c->shape.hidden; ++j) {
            unsigned i = t*c->shape.hidden + j;
            require(isfinite(yb[i]), "nonfinite exact output");
            if (oracle) {
                double d = (double)yb[i] - oracle[i];
                err += d*d; norm += (double)oracle[i]*oracle[i];
            }
        }
    }
    unsigned unique = 0, routed_tiles = 0, max_rows = 0;
    for (unsigned id = 0; id < experts; ++id) {
        unique += counts[id] != 0;
        routed_tiles += tiles(counts[id], tile);
        max_rows = MAX(max_rows, counts[id]);
    }
    require(!oracle || sqrt(err/norm) < 3e-5, "real L00 output differs from packed FP32 oracle");
    if (oracle) printf("packed_vs_native_rel_l2=%.8g\n", sqrt(err/norm));
    printf("routing scenario=%s rows=%u routed_rows=%u unique=%u mean_rows_per_expert=%.3f max_for_expert=%u routed_tiles=%u shared_tiles=%u tile_rows=%u exact=bitwise\n",
           c->name, rows, rows*Q4_ROUTER_K, unique, (double)rows*Q4_ROUTER_K/unique, max_rows,
           routed_tiles, tiles(rows, tile), tile);
}

static void run_case(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> lib,
                     BatchCase *c, unsigned rows, native_path path, bool timing, bool overlap, const fixture *oracle) {
    NSError *error = nil;
    M1MoE *m = path == HYBRID ? moe_create_hybrid(device, lib, &c->views, c->shape.intermediate, &error)
                             : moe_create_batched(device, lib, &c->views, c->shape.intermediate, NO, &error);
    require(m != nil, "%s pipeline: %s", path_name[path], error.localizedDescription.UTF8String ?: "unknown error");
    moe_workspace w = layout(m, rows), g = w;
    if (path == GROUPED) {
        require(moe_batched_workspace_layout(m, rows, &g), "grouped workspace failed");
        require(!memcmp(&w, &g, offsetof(moe_workspace, bytes)) && g.bytes >= w.bytes &&
                g.bytes - w.bytes <= 550000, "grouped workspace offsets/bound changed");
        moe_workspace ignored;
        require(!moe_batched_workspace_layout(m, MOE_BATCH_MAX_TOKENS+1, &ignored), "out-of-bounds batch accepted");
    }
    const size_t out_bytes = (size_t)rows*c->shape.hidden*sizeof(float);
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> ws_a = buffer(device, w.bytes), ws_b = buffer(device, g.bytes),
        out_a = buffer(device, out_bytes), out_b = buffer(device, out_bytes);
    moe_buffers b[] = {{c->input, ws_a, out_a, 0, 0, 0}, {c->input, ws_b, out_b, 0, 0, 0}};
    memset(ws_a.contents, 0, ws_a.length); memset(ws_b.contents, 0, ws_b.length);
    memset(out_a.contents, 0xff, out_a.length); memset(out_b.contents, 0xff, out_b.length);
    const int64_t *ids = oracle ? tensor_data(oracle, "moe.router.out.2", Q4_DTYPE_I64,
                                             REAL_ROWS*Q4_ROUTER_K*sizeof(int64_t)) : NULL;
    const float *expected = oracle ? tensor_data(oracle, "moe.out", Q4_DTYPE_F32,
                                                 REAL_ROWS*c->shape.hidden*sizeof(float)) : NULL;
    uint64_t deadline = now_ns() + 25 * (uint64_t)NSEC_PER_SEC;
    run_native(queue, c, m, &b[0], rows, SCALAR, deadline);
    run_native(queue, c, m, &b[1], rows, path, deadline);
    const unsigned tile = path == GROUPED ? MOE_GROUP_TILE_TOKENS : MOE_BATCH_TILE_TOKENS;
    verify_native(c, rows, &w, &b[0], &b[1], ids, expected, overlap, tile);
    if (!timing) return;
    uint64_t bytes = rows * (c->expert_bytes * Q4_ROUTER_K + weight_bytes(c->views.router) +
                             weight_bytes(c->views.shared_router) + weight_bytes(c->views.shared_gate) +
                             weight_bytes(c->views.shared_up) + weight_bytes(c->views.shared_down));
    // Each pair consumes identical inputs; both variants reuse the same immutable
    // weights. The numerator consistently counts logical Q/F16 planes per row.
    for (unsigned pair = 0; pair < WARM + MEASURED; ++pair)
        for (unsigned slot = 0; slot < 2; ++slot) {
            @autoreleasepool {
                unsigned variant = (pair + slot) & 1;
                batch_time t = run_native(queue, c, m, &b[variant], rows, variant ? path : SCALAR, deadline);
                require(t.gpu_ns > 0, "GPU timestamp unavailable");
                printf("%s,%s,%u,%u,%s,%u,%.0f,%llu,%llu,%.6f\n", pair < WARM ? "warmup" : "measured", c->name,
                       rows, pair, path_name[variant ? path : SCALAR], slot, t.gpu_ns, (unsigned long long)t.host_ns,
                       (unsigned long long)bytes, bytes/t.gpu_ns);
            }
        }
    verify_native(c, rows, &w, &b[0], &b[1], ids, expected, overlap, tile);
}

static void check_hybrid_miss(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> lib, BatchCase *c) {
    NSError *error = nil;
    M1MoE *m = moe_create_hybrid(device, lib, &c->views, c->shape.intermediate, &error);
    require(m != nil, "hybrid pipeline: %s", error.localizedDescription.UTF8String ?: "unknown error");
    const unsigned rows = 5;
    moe_workspace w = layout(m, rows);
    size_t row_bytes = c->shape.hidden * sizeof(float);
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> ws_a = buffer(device, w.bytes), ws_b = buffer(device, w.bytes),
        out_a = buffer(device, rows * row_bytes), out_b = buffer(device, rows * row_bytes);
    moe_buffers b[] = {{c->input, ws_a, out_a, 0, 0, 0}, {c->input, ws_b, out_b, 0, 0, 0}};
    memset(ws_a.contents, 0xff, w.bytes);
    memset(ws_b.contents, 0xff, w.bytes);
    moe_expert_view *entries = c->table.contents;
    // In the disjoint case this is rank zero of token 4, the sole token in the tail tile.
    const unsigned id = rows * Q4_ROUTER_K - 1;
    moe_expert_view saved = entries[id];
    entries[id] = (moe_expert_view){0};
    uint64_t deadline = now_ns() + 5 * (uint64_t)NSEC_PER_SEC;
    run_native(queue, c, m, &b[0], rows, SCALAR, deadline);
    run_native(queue, c, m, &b[1], rows, HYBRID, deadline);
    entries[id] = saved;
    const q4_u32 *ma = contents_at(ws_a, w.missing), *mb = contents_at(ws_b, w.missing);
    require(!memcmp(ma, mb, rows * sizeof(*ma)) && mb[rows-1] == 1, "incorrect hybrid missing mask");
    require(!memcmp(out_a.contents, out_b.contents, (rows-1) * row_bytes), "hybrid miss affected another token");
    const float *y = contents_at(out_b, (rows-1) * row_bytes), *r = contents_at(ws_b, w.routed + (rows-1) * row_bytes);
    for (unsigned j = 0; j < c->shape.hidden; ++j)
        require(isnan(y[j]) && isnan(r[j]), "hybrid released a partial sum on a native miss");
    puts("hybrid_native_miss=tail-rank0 invalid_nan=exact");
}

static batch_time run_scope(id<MTLCommandQueue> queue, BatchCase *c, M1MoE *m, const moe_buffers *b,
                             unsigned rows, moe_projection_scope scope, uint64_t deadline) {
    uint64_t begin = now_ns();
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    require(moe_encode_projection_scope(m, e, c->resident, c->slab, c->table, b, rows, scope),
            "%s rows=%u failed to encode attribution scope %u", c->name, rows, scope);
    return finish_sample(cmd, e, c->name, begin, deadline);
}

static void run_attribution(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> lib,
                            BatchCase *c, unsigned rows) {
    NSError *error = nil;
    M1MoE *hybrid = moe_create_hybrid(device, lib, &c->views, c->shape.intermediate, &error);
    require(hybrid != nil, "hybrid pipeline: %s", error.localizedDescription.UTF8String ?: "unknown error");
    M1MoE *grouped = moe_create_batched(device, lib, &c->views, c->shape.intermediate, NO, &error);
    require(grouped != nil, "grouped pipeline: %s", error.localizedDescription.UTF8String ?: "unknown error");
    moe_workspace w = layout(hybrid, rows), bw;
    require(moe_batched_workspace_layout(grouped, rows, &bw), "grouped attribution workspace");
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> ws = buffer(device, bw.bytes),
        out = buffer(device, (NSUInteger)rows*c->shape.hidden*sizeof(float));
    moe_buffers b = {c->input, ws, out, 0, 0, 0};
    uint64_t deadline = now_ns() + 25 * (uint64_t)NSEC_PER_SEC;
    run_native(queue, c, hybrid, &b, rows, SCALAR, deadline);
    size_t act_bytes = sizeof(float)*(Q4_ROUTER_K*c->shape.intermediate+c->shape.shared_intermediate) * rows;
    size_t down_bytes = sizeof(float)*c->shape.hidden*Q4_ROUTER_K*rows;
    size_t shared_bytes = sizeof(float)*c->shape.hidden*rows;
    uint8_t *canonical = malloc(act_bytes + down_bytes + shared_bytes);
    require(canonical != NULL, "attribution reference scratch");
    void *act = contents_at(ws, w.activated), *down = contents_at(ws, w.down), *shared = contents_at(ws, w.shared);
    memcpy(canonical, act, act_bytes); memcpy(canonical + act_bytes, down, down_bytes);
    memcpy(canonical + act_bytes + down_bytes, shared, shared_bytes);
    for (unsigned use_tiled = 0; use_tiled < 2; ++use_tiled) {
        memset(act, 0xff, act_bytes); memset(down, 0xff, down_bytes); memset(shared, 0xff, shared_bytes);
        run_scope(queue, c, hybrid, &b, rows, MOE_PROJECTION_ROUTED, deadline);
        run_scope(queue, c, hybrid, &b, rows, use_tiled ? MOE_PROJECTION_TILED_SHARED : MOE_PROJECTION_SCALAR_SHARED, deadline);
        require(!memcmp(canonical, act, act_bytes) && !memcmp(canonical + act_bytes, down, down_bytes) &&
                !memcmp(canonical + act_bytes + down_bytes, shared, shared_bytes), "attribution projections differ");
    }
    free(canonical);
    const moe_projection_scope scopes[] = {MOE_PROJECTION_ROUTED, MOE_PROJECTION_SCALAR_SHARED,
                                          MOE_PROJECTION_TILED_SHARED, MOE_PROJECTION_GROUP_PLAN};
    const char *const names[] = {"scalar-routed", "scalar-shared", "tiled-shared", "grouped-miss-list-plan"};
    for (unsigned sample = 0; sample < WARM + MEASURED; ++sample)
        for (unsigned slot = 0; slot < 4; ++slot) {
            @autoreleasepool {
                unsigned i = sample & 1 ? 3 - slot : slot;
                batch_time t = run_scope(queue, c, scopes[i] == MOE_PROJECTION_GROUP_PLAN ? grouped : hybrid,
                                         &b, rows, scopes[i], deadline);
                require(t.gpu_ns > 0, "GPU timestamp unavailable");
                printf("%s,%s,%u,%u,%s,%u,%.0f,%llu\n", sample < WARM ? "warmup" : "measured",
                       c->name, rows, sample, names[i], slot, t.gpu_ns, (unsigned long long)t.host_ns);
            }
        }
}

#include "batched_split.h"

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc == 2 && !strcmp(argv[1], "cpu")) { check_batch_cpu(); return 0; }
        if (argc == 3 && !strcmp(argv[1], "split-test")) {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            id<MTLLibrary> lib = load_library(device, argv[2]);
            id<MTLCommandQueue> queue = [device newCommandQueue];
            require(queue != nil, "Metal command queue unavailable");
            check_batched_split(device, queue, lib);
            return 0;
        }
        require(argc == 5 && (!strcmp(argv[1], "test") || !strcmp(argv[1], "bench") ||
                !strcmp(argv[1], "hybrid-test") || !strcmp(argv[1], "hybrid-bench") || !strcmp(argv[1], "attrib") ||
                !strcmp(argv[1], "split-bench")),
                "usage: batched-test {cpu | split-test METALLIB | {test|bench|hybrid-test|hybrid-bench|attrib|split-bench} METALLIB SOURCE_FIXTURE PACKED_ORACLE}");
        bool attribution = !strcmp(argv[1], "attrib"), split_bench = !strcmp(argv[1], "split-bench");
        native_path path = !strncmp(argv[1], "hybrid-", sizeof("hybrid-") - 1) ? HYBRID : GROUPED;
        bool timing = split_bench || !strcmp(argv[1], path == HYBRID ? "hybrid-bench" : "bench");
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLLibrary> lib = load_library(device, argv[2]);
        id<MTLCommandQueue> queue = [device newCommandQueue];
        require(queue != nil, "Metal command queue unavailable");
        NSProcessInfo *p = NSProcessInfo.processInfo;
        printf("device=%s timing=%d thermal_state=%ld low_power=%d command_timeout_s=5 case_timeout_s=25\n",
               device.name.UTF8String, timing, (long)p.thermalState, p.lowPowerModeEnabled);
        if (split_bench) {
            puts("scope=whole MoE call per path, all experts present, one command buffer, no provisioning or I/O; four warmup plus eight paired AB/BA samples per shape");
            puts("phase,scenario,rows,pair,variant,slot,gpu_ns,host_ns");
        } else if (timing) {
            puts("scope=whole synthetic or single-fixture MoE call; one command buffer, no provisioning or I/O; no cache flush/cold claim, four warmup plus eight paired AB/BA samples per shape");
            puts("byte_rate=logical Q/FP16 metadata for each projected token row/GPU time, not physical DRAM traffic");
            puts("phase,scenario,rows,pair,variant,slot,gpu_ns,host_ns,logical_weight_bytes,logical_GB_s");
        } else if (attribution) {
            puts("scope=isolated GPU projection pair or grouped native miss/list/plan; not additive and excludes router/combine");
            puts("phase,scenario,rows,sample,scope,slot,gpu_ns,host_ns");
        }
        const moe_shape s = {2048, 512, 512, 256};
        for (unsigned overlap = 0; overlap < 2; ++overlap) {
            @autoreleasepool {
                unsigned max_rows = attribution || split_bench ? 8 : MOE_BATCH_MAX_TOKENS;
                BatchCase *c = make_case(device, s, NULL, NULL, max_rows, overlap,
                                          overlap ? "seeded-collision" : "seeded-disjoint-first32");
                if (split_bench) {
                    bench_batched_split(device, queue, lib, c);
                    continue;
                }
                if (attribution) {
                    run_attribution(device, queue, lib, c, 8);
                    continue;
                }
                const unsigned rows[] = {1, 4, 8, 16, 17, 256, 512};
                for (unsigned i = 0; i < sizeof rows/sizeof *rows; ++i) {
                    @autoreleasepool {
                        if (!timing || rows[i] != 17) run_case(device, queue, lib, c, rows[i], path, timing, overlap, NULL);
                    }
                }
                if (!overlap && !timing && path == HYBRID) check_hybrid_miss(device, queue, lib, c);
            }
        }
        fixture *source = open_data(argv[3]), *oracle = open_data(argv[4]);
        fixture_identity f = fixture_get_identity(source), o = fixture_get_identity(oracle);
        require(f.layer == 0 && o.layer == 0 && !memcmp(f.pack_id, o.pack_id, sizeof f.pack_id), "wrong L00 pack pair");
        BatchCase *real = make_case(device, s, source, oracle, REAL_ROWS, false, "real-L00-natural");
        if (split_bench) bench_batched_split(device, queue, lib, real);
        else if (attribution) run_attribution(device, queue, lib, real, REAL_ROWS);
        else {
            if (path == HYBRID) run_case(device, queue, lib, real, 1, path, timing, false, oracle);
            run_case(device, queue, lib, real, REAL_ROWS, path, timing, false, oracle);
        }
        fixture_close(source); fixture_close(oracle);
        if (!timing && !attribution && path == GROUPED) check_batched_split(device, queue, lib);
        printf("status=complete thermal_state=%ld low_power=%d\n", (long)p.thermalState, p.lowPowerModeEnabled);
    }
    return 0;
}
