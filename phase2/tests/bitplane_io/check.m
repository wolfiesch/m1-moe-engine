#import "../moe/support.h"
#import "../../../src/cache/bitcache.h"
#include "../../diff/fixture.h"
#include <inttypes.h>

#include "midpoint.h"

static fixture *open_fixture(const char *path) {
    fixture *f = NULL;
    char error[256] = {0};
    require(fixture_open(path, &f, error, sizeof error) == FIXTURE_OK, "%s: %s", path, error);
    return f;
}

static fixture_tensor_view tensor(fixture *f, const char *name, unsigned dtype,
                                  unsigned a, unsigned b, unsigned c) {
    fixture_tensor_view v;
    require(fixture_tensor(f, name, &v) == FIXTURE_OK && v.tensor.dtype == dtype &&
            v.tensor.rank == (c ? 3u : 2u) && v.tensor.shape[0] == a && v.tensor.shape[1] == b &&
            (!c || v.tensor.shape[2] == c), "unexpected tensor %s", name);
    return v;
}

static void copy_resident(fixture *f, id<MTLBuffer> resident, const char *weight, q4_affine_view affine) {
    const q4_range ranges[] = {affine.q, affine.scale, affine.bias};
    const char *const suffix[] = {"q", "scale", "bias"};
    for (unsigned i = 0; i < 3; ++i) {
        char name[128];
        snprintf(name, sizeof name, "layers.0.mlp.%s.weight.%s", weight, suffix[i]);
        const fixture_tensor_view v = tensor(f, name, i ? Q4_DTYPE_F16 : Q4_DTYPE_U8, affine.rows,
                                             i ? affine.cols/Q4_GROUP_SIZE : affine.cols*affine.bits/8, 0);
        require(v.tensor.range.bytes == ranges[i].bytes, "%s wrong plane length", name);
        memcpy(contents_at(resident, ranges[i].offset), v.data, ranges[i].bytes);
    }
}

static void compare(const char *label, const float *actual, const float *expected, size_t n) {
    double maxabs = 0, sq = 0, norm = 0;
    for (size_t i = 0; i < n; ++i) {
        require(isfinite(actual[i]) && isfinite(expected[i]), "%s non-finite at %zu", label, i);
        const double d = (double)actual[i] - expected[i];
        maxabs = fmax(maxabs, fabs(d));
        sq += d*d;
        norm += (double)expected[i]*expected[i];
    }
    const double rel = sqrt(norm ? sq/norm : sq);
    printf("%s max_abs=%.8g rel_l2=%.8g\n", label, maxabs, rel);
    require(maxabs <= 1e-4 && rel <= 3e-5, "%s arithmetic budget exceeded", label);
}

typedef struct {
    __unsafe_unretained M1MoE *moe;
    __unsafe_unretained id<MTLCommandQueue> queue;
    __unsafe_unretained id<MTLBuffer> resident, eligibility, verdict;
    moe_buffers b;
    moe_workspace workspace;
    const q4bp_geometry *g;
    q4_bitcache_key keys[Q4_ROUTER_K];
    uint32_t layer_slot;
} witness;

/* An absent high record in an expert-subset sidecar is a sparse zero hole,
 * never a legal midpoint. Gate all real routes before binding split kernels. */
static bool resolve_routes(const q4bp *sc, const q4_bitcache *cache, uint32_t slot,
                           const q4_router_topk *route, q4_bitcache_key keys[Q4_ROUTER_K]) {
    for (unsigned k = 0; k < Q4_ROUTER_K; ++k) {
        const q4_bitcache_key key = {slot, route->ids[k]};
        q4bp_expert_view expert;
        if (q4bp_expert(sc, slot, key.expert, &expert) != Q4BP_OK ||
            expert.lo_blob.bytes != q4bp_get_info(sc)->geometry.lo_blob_bytes ||
            !q4_bitcache_has_expert(cache, key)) return false;
        keys[k] = key;
    }
    return true;
}

static void ok(int status, const char *action) {
    require(status == 0, "%s: %s (%d)", action, strerror(status), status);
}

static q4_bitcache *open_cache(id<MTLDevice> device, const char *base, const char *split,
                               const q4bp_layer_view *layer, const q4bp_geometry *g) {
    /* One sparse hi layer is fully charged. Reserve room for a small bounded
     * low LRU; the actual slot count includes production metadata charging. */
    q4_bitcache_options options = {.slab = {
        .mem_budget_bytes = layer->hi_experts.bytes + 12*g->lo_blob_bytes + (1u << 20),
        .io_workers = 2, .gpu_pins = 16,
    }, .commands = 4};
    q4_bitcache *cache = NULL;
    ok(q4_bitcache_open(base, split, device, &options, &cache), "opening production bitplane cache");
    const q4_bitcache_sizes size = q4_bitcache_get_sizes(cache);
    require(size.layers == 1 && size.experts_per_layer == g->experts && size.low.slots >= Q4_ROUTER_K &&
            size.low.slot_bytes == g->lo_blob_bytes && size.hi_layer_bytes == layer->hi_experts.bytes,
            "fixture cache geometry/capacity");
    return cache;
}

static q4_bitcache_command *begin(q4_bitcache *cache) {
    q4_bitcache_command *cmd = NULL;
    ok(q4_bitcache_begin(cache, &cmd), "beginning cache command");
    return cmd;
}

static void assert_io(q4_bitcache_command *cmd, const char *label, unsigned reads, unsigned hits,
                      uint64_t expert_bytes) {
    const q4_bitcache_stats s = q4_bitcache_get_stats(cmd);
    require(s.queued == reads && s.reads_completed == reads && s.pread_calls == reads &&
            s.pread_bytes == reads*expert_bytes && s.ready_hits == hits && !s.reads_pending &&
            !s.rejected && !s.read_failures && !s.dedup_pending && !s.backpressure,
            "%s queued=%" PRIu64 " completed=%" PRIu64 " hits=%" PRIu64 " calls=%" PRIu64
            " bytes=%" PRIu64 " pending=%zu rejected=%" PRIu64 " failures=%" PRIu64,
            label, s.queued, s.reads_completed, s.ready_hits, s.pread_calls, s.pread_bytes,
            s.reads_pending, s.rejected, s.read_failures);
    printf("%s unique_expert_reads=%" PRIu64 " pread_calls=%" PRIu64 " pread_bytes=%" PRIu64
           " ready_hits=%" PRIu64 "\n", label, s.reads_completed, s.pread_calls, s.pread_bytes, s.ready_hits);
}

static q4_bitcache_command *prefetched(q4_bitcache *cache, const witness *w, int omit, const char *label) {
    q4_bitcache_command *cmd = begin(cache);
    q4_bitcache_key keys[Q4_ROUTER_K];
    unsigned count = 0;
    for (int rank = 0; rank < Q4_ROUTER_K; ++rank)
        if (rank != omit) keys[count++] = w->keys[rank];
    ok(q4_bitcache_prefetch(cmd, keys, count), "queuing predicted L00 experts");
    ok(q4_bitcache_wait_reads(cmd), "draining attributed preads");
    assert_io(cmd, label, omit < 0 ? 0 : count, omit < 0 ? count : 0, w->g->lo_blob_bytes);
    ok(q4_bitcache_freeze(cmd, w->layer_slot, 1), "freezing readiness table");
    return cmd;
}

static q4_bitcache_command *refill(q4_bitcache *cache, const witness *w, const char *label) {
    q4_bitcache_command *cmd = begin(cache);
    ok(q4_bitcache_freeze_exact(cmd, w->keys, Q4_ROUTER_K), "refilling/pinning exact selected expert set");
    assert_io(cmd, label, 1, Q4_ROUTER_K-1, w->g->lo_blob_bytes);
    return cmd;
}

static void encode(const witness *w, q4_bitcache *cache, q4_bitcache_command *snapshot,
                    const char *label, uint32_t missing, uint32_t midpoint, uint32_t replay) {
    q4_bitcache_matches matches;
    ok(q4_bitcache_count_matches(snapshot, w->keys, Q4_ROUTER_K, &matches), "counting actual routes against snapshot");
    const size_t missing_count = __builtin_popcount(missing);
    require(matches.misses == missing_count && matches.matches == Q4_ROUTER_K-missing_count,
            "%s snapshot did not match the expected residency", label);

    const q4_bitcache_sizes size = q4_bitcache_get_sizes(cache);
    const moe_split_buffers split = {
        .high = q4_bitcache_hi_buffer(cache), .low = q4_bitcache_lo_buffer(cache),
        .ready = q4_bitcache_ready_buffer(snapshot), .eligible = missing ? w->eligibility : nil,
        .verdicts = w->verdict, .geometry = w->g, .layer = 0, .low_slots = (q4_u32)size.low.slots,
        .high_offset = w->layer_slot*size.hi_layer_bytes,
        .ready_offset = w->layer_slot*size.experts_per_layer*sizeof(uint32_t),
    };
    id<MTLCommandBuffer> cb = [w->queue commandBuffer];
    require(cb != nil, "creating Metal command buffer");
    ok(q4_bitcache_encode_wait(cb, snapshot), "encoding frozen snapshot fence");
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    require(e != nil && moe_encode_split_experts(w->moe, e, w->resident, &split, &w->b, 1),
            "%s split expert encode", label);
    [e endEncoding];
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    [cb addCompletedHandler:^(__unused id<MTLCommandBuffer> completed) { dispatch_semaphore_signal(done); }];
    id<MTLSharedEvent> retired = nil;
    ok(q4_bitcache_submit(cb, snapshot, &retired), "submitting pinned snapshot");
    require(dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5*NSEC_PER_SEC)) == 0,
            "%s Metal command timed out", label);
    require(cb.status == MTLCommandBufferStatusCompleted && retired.signaledValue >= 1,
            "%s Metal: %s", label, cb.error.localizedDescription.UTF8String ?: "did not complete/retire");
    q4_bitcache_release(snapshot);

    const moe_split_verdict *v = w->verdict.contents;
    require(v->layer == 0 && v->token == 0 && v->missing_mask == missing && v->midpoint_mask == midpoint &&
            v->replay_mask == replay, "%s wrong verdict {layer=%u,token=%u,missing=0x%x,midpoint=0x%x,replay=0x%x}",
            label, v->layer, v->token, v->missing_mask, v->midpoint_mask, v->replay_mask);
    for (unsigned k = 0; k < Q4_ROUTER_K; ++k)
        require(v->ids[k] == w->keys[k].expert, "%s changed routed expert at rank %u", label, k);
    printf("%s L00 token=0 frozen_hits=%" PRIu64 " missing=0x%02x midpoint=0x%02x replay=0x%02x\n",
           label, matches.matches, missing, midpoint, replay);
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        require(argc == 6, "usage: bitplane-io METALLIB BASE SPLIT L00_SOURCE L00_PACKED_ORACLE");
        fixture *source = open_fixture(argv[4]), *oracle = open_fixture(argv[5]);
        const fixture_identity src_id = fixture_get_identity(source), ref_id = fixture_get_identity(oracle);
        q4bp *sc = NULL;
        char error[256] = {0};
        require(q4bp_open(argv[3], argv[2], &sc, error, sizeof error) == Q4BP_OK, "opening bound sidecar: %s", error);
        const q4bp_info *info = q4bp_get_info(sc);
        const q4bp_geometry *g = &info->geometry;
        require(src_id.layer == 0 && ref_id.layer == 0 && !memcmp(src_id.pack_id, ref_id.pack_id, 16) &&
                !memcmp(info->base_pack_id, src_id.pack_id, 16) && info->base_verified &&
                info->scope == Q4BP_SCOPE_EXPERT_SUBSET && g->lo_blob_bytes == 786432 && g->lo_stride == g->lo_blob_bytes,
                "source, oracle, and sidecar must describe the real L00 split geometry");
        uint32_t slot;
        q4bp_layer_view layer;
        require(q4bp_layer_slot(sc, 0, false, &slot) == Q4BP_OK && q4bp_layer(sc, slot, &layer) == Q4BP_OK &&
                layer.experts_present == Q4_ROUTER_K, "sidecar must contain exactly the eight selected L00 records");

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLLibrary> library = load_library(device, argv[1]);
        __attribute__((objc_precise_lifetime)) id<MTLCommandQueue> queue = [device newCommandQueue];
        require(queue != nil, "creating Metal command queue");
        q4_bitcache *cache = open_cache(device, argv[2], argv[3], &layer, g);
        const q4_bitcache_sizes size = q4_bitcache_get_sizes(cache);
        printf("LRU capacity slots=%zu slot_bytes=%zu slab_bytes=%zu charged_hi_bytes=%" PRIu64 "\n",
               size.low.slots, size.low.slot_bytes, size.low.slab_bytes, size.hi_bytes);
        uint32_t cache_slot;
        ok(q4_bitcache_layer_slot(cache, 0, false, &cache_slot), "locating cache slot");
        require(cache_slot == slot, "cache and sidecar layer slots disagree");

        const moe_shape shape = {g->hidden, g->inter, g->inter, g->experts};
        NSUInteger resident_bytes = 0;
        const moe_resident_views views = resident_layout(&resident_bytes, shape);
        __attribute__((objc_precise_lifetime)) id<MTLBuffer> resident = buffer(device, resident_bytes);
        copy_resident(source, resident, "gate", views.router);
        copy_resident(source, resident, "shared_expert.gate_proj", views.shared_gate);
        copy_resident(source, resident, "shared_expert.up_proj", views.shared_up);
        copy_resident(source, resident, "shared_expert.down_proj", views.shared_down);
        copy_resident(source, resident, "shared_expert_gate", views.shared_router);
        NSError *moe_error = nil;
        __attribute__((objc_precise_lifetime)) M1MoE *moe =
            moe_create_split(device, library, &views, shape.intermediate, &moe_error);
        require(moe != nil, "creating split Metal pipelines: %s", moe_error.localizedDescription.UTF8String ?: "failure");

        const size_t row_bytes = shape.hidden*sizeof(float);
        const float *x = tensor(oracle, "moe.in", Q4_DTYPE_F32, 1, 8, shape.hidden).data;
        const float *weights = tensor(oracle, "moe.router.out.1", Q4_DTYPE_F32, 8, Q4_ROUTER_K, 0).data;
        const int64_t *ids = tensor(oracle, "moe.router.out.2", Q4_DTYPE_I64, 8, Q4_ROUTER_K, 0).data;
        const float *packed_routed = tensor(oracle, "moe.routed.out", Q4_DTYPE_F32, 8, shape.hidden, 0).data;
        const float *packed_total = tensor(oracle, "moe.out", Q4_DTYPE_F32, 1, 8, shape.hidden).data;
        const moe_workspace work = layout(moe, 1);
        __attribute__((objc_precise_lifetime)) id<MTLBuffer>
            input = buffer(device, row_bytes), workspace = buffer(device, work.bytes), output = buffer(device, row_bytes),
            eligibility = buffer(device, sizeof(uint32_t)), verdict = buffer(device, sizeof(moe_split_verdict));
        memcpy(input.contents, x, row_bytes);
        *(uint32_t *)eligibility.contents = 1;
        witness w = {.moe = moe, .queue = queue, .resident = resident, .eligibility = eligibility, .verdict = verdict,
                     .b = {.input = input, .workspace = workspace, .output = output}, .workspace = work,
                     .g = g, .layer_slot = cache_slot};
        id<MTLCommandBuffer> routing = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [routing computeCommandEncoder];
        require(e != nil && moe_encode_router(moe, e, resident, &w.b, 1), "L00 Metal router encode");
        finish(routing, e);
        const q4_router_topk *route = contents_at(workspace, work.topk);
        printf("Metal L00 token 0 ranked experts:");
        for (unsigned k = 0; k < Q4_ROUTER_K; ++k) {
            require(route->ids[k] == ids[k] && fabsf(route->weights[k] - weights[k]) <= 2e-6f,
                    "Metal and packed oracle routing differ at rank %u", k);
            printf(" %u", route->ids[k]);
        }
        putchar('\n');
        require(resolve_routes(sc, cache, slot, route, w.keys), "actual router selected absent high record");

        uint32_t hole = 0;
        while (hole < g->experts && q4bp_has_expert(sc, slot, hole)) ++hole;
        require(hole < g->experts, "sparse L00 sidecar unexpectedly complete");
        q4_router_topk refused = *route;
        refused.ids[Q4_ROUTER_K-1] = hole;
        q4_bitcache_key unused[Q4_ROUTER_K];
        require(!resolve_routes(sc, cache, slot, &refused, unused), "preflight admitted an absent high record");
        printf("sparse high hole expert=%u rejected before split dispatch\n", hole);

        const unsigned last = Q4_ROUTER_K-1;
        const float *routed = contents_at(workspace, work.routed), *total = output.contents;
        q4_bitcache_command *mid = prefetched(cache, &w, last, "cold-midpoint-setup");
        encode(&w, cache, mid, "admitted-last-rank", 1u << last, 1u << last, 0);
        float *rows = malloc(2*row_bytes);
        require(rows != NULL, "allocating CPU witness rows");
        float *exact = rows, *approx = rows + shape.hidden;
        original_expert(source, shape, w.keys[last].expert, x, false, exact);
        original_expert(source, shape, w.keys[last].expert, x, true, approx);
        for (unsigned h = 0; h < shape.hidden; ++h) {
            const float delta = weights[last]*(approx[h] - exact[h]);
            exact[h] = packed_routed[h] + delta;
            approx[h] = packed_total[h] + delta;
        }
        compare("midpoint routed vs CPU rank replacement", routed, exact, shape.hidden);
        compare("midpoint combined vs CPU rank replacement", total, approx, shape.hidden);

        q4_bitcache_release(refill(cache, &w, "all-hit-fill"));
        q4_bitcache_command *warm = prefetched(cache, &w, -1, "warm-reuse");
        encode(&w, cache, warm, "all-hit", 0, 0, 0);
        compare("all-hit routed vs packed FP32 oracle", routed, packed_routed, shape.hidden);
        compare("all-hit combined vs packed FP32 oracle", total, packed_total, shape.hidden);
        memcpy(exact, routed, row_bytes);
        memcpy(approx, total, row_bytes);
        ok(q4_bitcache_destroy(cache), "destroying first low LRU");

        cache = open_cache(device, argv[2], argv[3], &layer, g);
        q4_bitcache_command *nonadmitted = prefetched(cache, &w, 0, "cold-replay-setup");
        encode(&w, cache, nonadmitted, "non-admitted-rank-zero", 1, 0, 1);
        for (unsigned h = 0; h < shape.hidden; ++h)
            require(routed[h] == 0 && total[h] == 0, "replay guard exposed an invalid partial output");
        q4_bitcache_command *replay = refill(cache, &w, "replay-exact-refill");
        encode(&w, cache, replay, "replay-exact", 0, 0, 0);
        require(!memcmp(routed, exact, row_bytes) && !memcmp(total, approx, row_bytes), "refill/replay changed exact outputs");
        puts("exact refill/replay: bitwise match to all-hit routed and combined outputs");
        free(rows);
        ok(q4_bitcache_destroy(cache), "destroying replay low LRU");
        q4bp_close(sc);
        fixture_close(oracle);
        fixture_close(source);
    }
    return 0;
}
