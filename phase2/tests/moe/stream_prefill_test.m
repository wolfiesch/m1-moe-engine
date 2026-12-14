/* Dedicated lightweight synthetic multi-layer split-exact parity & I/O test for
 * Move 1 (Layer-Major Streaming Prefill).
 *
 * Uses a real 4-layer m1moe-pack + lo2 split sidecar (< 10 MiB on disk, < 32 MiB RAM):
 *   L0, L1, L2 = DeltaNet; L1 = PLE/Engram; L3 = SparseAttention (budget=32, dense+sparse!)
 *   H=128, I=64, shared_I=64, E=32, K=8, V=256, HC=4, tileLimit=5, tight LRU=40 slots (<32% of 128).
 */
#import "../../../src/runtime/edges.h"
#import "../../../src/layer.h"
#import "../../../src/cache/bitcache.h"
#import "../../../src/kernels/affine.h"
#import "../../../src/kernels/moe_cpu_shared.h"
#import "../../../src/runtime/cpu_assist.h"
#include "../../../src/runtime/p1_dense.inc"
#include <stdatomic.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
    SynthLayers = 4,
    SynthExperts = 32,
    SynthHidden = 512,
    SynthInter = 512,
    SynthRank = 64,
    SynthVocab = 256,
    SynthTileLimit = 5,
    SynthPromptLen = 96,
    SynthDecodeSteps = 4,
    SynthSubTile = 32,
    SynthAmax = 128,
    SynthSlots = 40, /* 31.25% of 128 total experts (exact min lockstep = tileLimit * 8) */
};

static void die(const char *msg) {
    fprintf(stderr, "FAIL: %s\n", msg);
    exit(1);
}
static void check(BOOL cond, const char *msg) {
    if (!cond) die(msg);
}
static hc_slice whole(id<MTLBuffer> b) { return (hc_slice){b, 0}; }
static NSUInteger align256(NSUInteger x) { return (x + 255u) & ~(NSUInteger)255u; }

typedef struct {
    uint32_t expert, freq;
} expert_freq_t;

static int cmp_freq_desc(const void *a, const void *b) {
    const expert_freq_t *x = a, *y = b;
    if (x->freq != y->freq) return x->freq < y->freq ? 1 : -1;
    return x->expert < y->expert ? -1 : (x->expert > y->expert ? 1 : 0);
}

typedef struct {
    uint32_t expertCount, totalAssignments;
    q4_bitcache_key keys[32];
    bool promote[32];
    uint32_t assignStart[32], assignCount[32];
} synth_batch_t;

/* The shared expert of the streaming prefill as FP32 GEMMs over the whole chunk instead of the quantized per-sub-tile
 * kernels: decoded once per layer, then applied on the GPU (assist nil) or on the CPU beside the routed experts. */
typedef struct {
    Q4P1Gemm *gemm;
    M1CpuAssist *assist;
    int failLayer;               /* >= 0: abandon this layer with its CPU job outstanding (CPU arm only) */
    BOOL failAfterLastBatch;     /* YES: after the last batch, whose command buffer waits on the job; NO: before any batch */
    dispatch_semaphore_t hold;   /* failing layer: a job ahead of the shared expert in the worker waits on this */
    _Atomic uint32_t jobsDone;
} shared_cfg_t;

typedef struct {
    uint64_t pread_calls, pread_bytes, demand_fills, ready_hits, cbs;
    uint64_t decode_pread_bytes, decode_ready_hits, decode_demand_fills;
    uint32_t greedy_tokens[1 + SynthDecodeSteps];
    float final_residual[4 * SynthHidden];
    float final_logits[SynthVocab];
    float taps[2][SynthPromptLen * SynthHidden]; /* layers 1 and 3 */
    uint32_t unique_touched_total;
    const char *error;           /* set when a failure was injected */
    double drain_ms;
    uint32_t jobs_done_at_error, jobs_done_after_drain;
} run_result_t;

typedef struct {
    packfmt *pack;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLBuffer> resident;
    Q4NativeEdges *edges;
    Q4HCMetal *hc;
    Q4DeltaNet *delta;
    Q4SparseAttention *sparse;
    M1MoE *moe[SynthLayers];
    q4_layer_model models[SynthLayers];
    q4_deltanet_weights deltaWeights[SynthLayers];
    hc_ple_weights pleWeights;
    float eps;
    shared_cfg_t *shared;        /* nil: the quantized shared expert */
} synth_model_t;

static BOOL load_res_tensor(packfmt *pack, id<MTLBuffer> buf, int fd, unsigned layer,
                            const char *prefix, const char *name, BOOL affine,
                            packfmt_resident_view *v) {
    char key[192];
    snprintf(key, sizeof key, "model.language_model.layers.%u.%s.%s", layer, prefix, name);
    if (packfmt_resident(pack, key, v) != PACKFMT_OK) return NO;
    return v->fd == fd && v->is_affine == !!affine && buf != nil;
}

static hc_weight res_hc_w(packfmt *pack, id<MTLBuffer> buf, int fd, unsigned layer,
                          const char *prefix, const char *name, BOOL affine) {
    packfmt_resident_view v;
    check(load_res_tensor(pack, buf, fd, layer, prefix, name, affine, &v), name);
    return (hc_weight){buf, {.affine = v.affine, .raw = v.tensor}};
}

static q4_affine_view res_mat(packfmt *pack, id<MTLBuffer> buf, int fd, unsigned layer,
                              const char *prefix, const char *name) {
    packfmt_resident_view v;
    check(load_res_tensor(pack, buf, fd, layer, prefix, name, YES, &v), name);
    return v.affine;
}

static q4_tensor_view res_raw(packfmt *pack, id<MTLBuffer> buf, int fd, unsigned layer,
                              const char *prefix, const char *name) {
    packfmt_resident_view v;
    check(load_res_tensor(pack, buf, fd, layer, prefix, name, NO, &v), name);
    return v.tensor;
}

static void init_model(synth_model_t *m, NSString *packPath, NSDictionary *cfg,
                       id<MTLDevice> device, id<MTLLibrary> lib) {
    *m = (synth_model_t){0};
    m->device = device;
    m->lib = lib;
    m->queue = [device newCommandQueue];
    check(m->queue != nil, "queue");
    char why[256] = {0};
    check(packfmt_open(packPath.fileSystemRepresentation, &m->pack, why, sizeof why) == PACKFMT_OK, why);

    packfmt_resident_view anchor;
    check(packfmt_resident(m->pack, "model.language_model.embed_tokens.weight", &anchor) == PACKFMT_OK, "embed");
    struct stat st;
    check(fstat(anchor.fd, &st) == 0 && st.st_size > 0, "fstat resident");
    m->resident = [device newBufferWithLength:(NSUInteger)st.st_size options:MTLResourceStorageModeShared];
    check(m->resident != nil, "resident buffer");
    ssize_t rd = pread(anchor.fd, m->resident.contents, m->resident.length, 0);
    check(rd == (ssize_t)m->resident.length, "pread resident");
    const int rfd = anchor.fd;

    NSError *err = nil;
    m->eps = [cfg[@"rms_norm_eps"] floatValue];
    m->edges = [[Q4NativeEdges alloc] initWithPack:m->pack device:device library:lib resident:m->resident
                                       textConfig:cfg error:&err];
    check(m->edges != nil, err.localizedDescription.UTF8String ?: "edges");
    m->hc = [[Q4HCMetal alloc] initWithDevice:device library:lib error:&err];
    check(m->hc != nil, err.localizedDescription.UTF8String ?: "hc");
    q4_deltanet_shape dshape = {SynthHidden, 2, 4, 64, 64, 4, m->eps};
    m->delta = [[Q4DeltaNet alloc] initWithDevice:device library:lib shape:dshape error:&err];
    check(m->delta != nil, err.localizedDescription.UTF8String ?: "deltanet");
    q4_sparse_attn_config sconfig = {SynthHidden, 4, 2, 64, 2, 64, 16, 4, 32, m->eps, 10000000.0f};

    for (unsigned l = 0; l < SynthLayers; ++l) {
        q4_layer_model *lm = &m->models[l];
        lm->hc = m->hc;
        lm->moe_resident = m->resident;
        lm->attn_mix = (hc_mix_weights){
            .norm = res_hc_w(m->pack, m->resident, rfd, l, "attn_hyper_connection", "hc_norm.weight", NO),
            .down = res_hc_w(m->pack, m->resident, rfd, l, "attn_hyper_connection", "input_mix_weight_down.weight", YES),
            .up = res_hc_w(m->pack, m->resident, rfd, l, "attn_hyper_connection", "input_mix_weight_up.weight", YES),
            .inject = res_hc_w(m->pack, m->resident, rfd, l, "attn_hyper_connection", "block_inject_weight.weight", YES),
            .rank = SynthRank,
        };
        lm->mlp_mix = (hc_mix_weights){
            .norm = res_hc_w(m->pack, m->resident, rfd, l, "mlp_hyper_connection", "hc_norm.weight", NO),
            .down = res_hc_w(m->pack, m->resident, rfd, l, "mlp_hyper_connection", "input_mix_weight_down.weight", YES),
            .up = res_hc_w(m->pack, m->resident, rfd, l, "mlp_hyper_connection", "input_mix_weight_up.weight", YES),
            .inject = res_hc_w(m->pack, m->resident, rfd, l, "mlp_hyper_connection", "block_inject_weight.weight", YES),
            .rank = SynthRank,
        };
        if (l == 1) {
            m->pleWeights = (hc_ple_weights){
                .key = res_hc_w(m->pack, m->resident, rfd, l, "ple", "key_proj.weight", YES),
                .value = res_hc_w(m->pack, m->resident, rfd, l, "ple", "value_proj.weight", YES),
                .norm_key = res_hc_w(m->pack, m->resident, rfd, l, "ple", "norm_key.weight", NO),
                .norm_query = res_hc_w(m->pack, m->resident, rfd, l, "ple", "norm_query.weight", NO),
                .norm_conv = res_hc_w(m->pack, m->resident, rfd, l, "ple", "norm_conv.weight", NO),
                .conv = res_hc_w(m->pack, m->resident, rfd, l, "ple", "conv1d.weight", NO),
                .heads = 4, .row_width = 128, .kernel = 4, .dilation = 3,
            };
            lm->ple = &m->pleWeights;
        }
        if (l < 3) {
            q4_deltanet_weights *dw = &m->deltaWeights[l];
            dw->qkv = (q4_deltanet_matrix){m->resident, res_mat(m->pack, m->resident, rfd, l, "linear_attn", "in_proj_qkv.weight")};
            dw->z = (q4_deltanet_matrix){m->resident, res_mat(m->pack, m->resident, rfd, l, "linear_attn", "in_proj_z.weight")};
            dw->beta = (q4_deltanet_matrix){m->resident, res_mat(m->pack, m->resident, rfd, l, "linear_attn", "in_proj_b.weight")};
            dw->alpha = (q4_deltanet_matrix){m->resident, res_mat(m->pack, m->resident, rfd, l, "linear_attn", "in_proj_a.weight")};
            dw->out = (q4_deltanet_matrix){m->resident, res_mat(m->pack, m->resident, rfd, l, "linear_attn", "out_proj.weight")};
            dw->conv = (q4_deltanet_raw){m->resident, res_raw(m->pack, m->resident, rfd, l, "linear_attn", "conv1d.weight")};
            dw->a_log = (q4_deltanet_raw){m->resident, res_raw(m->pack, m->resident, rfd, l, "linear_attn", "A_log")};
            dw->dt_bias = (q4_deltanet_raw){m->resident, res_raw(m->pack, m->resident, rfd, l, "linear_attn", "dt_bias")};
            dw->norm = (q4_deltanet_raw){m->resident, res_raw(m->pack, m->resident, rfd, l, "linear_attn", "norm.weight")};
            lm->delta = m->delta;
            lm->delta_weights = dw;
        } else {
            q4_sparse_attn_weights sw = {
                .q_gate = res_mat(m->pack, m->resident, rfd, l, "self_attn", "q_proj.weight"),
                .k = res_mat(m->pack, m->resident, rfd, l, "self_attn", "k_proj.weight"),
                .v = res_mat(m->pack, m->resident, rfd, l, "self_attn", "v_proj.weight"),
                .o = res_mat(m->pack, m->resident, rfd, l, "self_attn", "o_proj.weight"),
                .index_qk = res_mat(m->pack, m->resident, rfd, l, "self_attn", "indexer.index_qk_proj.weight"),
                .q_norm = res_raw(m->pack, m->resident, rfd, l, "self_attn", "q_norm.weight"),
                .k_norm = res_raw(m->pack, m->resident, rfd, l, "self_attn", "k_norm.weight"),
                .index_q_norm = res_raw(m->pack, m->resident, rfd, l, "self_attn", "indexer.q_layernorm.weight"),
                .index_k_norm = res_raw(m->pack, m->resident, rfd, l, "self_attn", "indexer.k_layernorm.weight"),
            };
            m->sparse = q4_sparse_attn_create(device, lib, m->resident, sconfig, sw, &err);
            check(m->sparse != nil, err.localizedDescription.UTF8String ?: "sparse");
            lm->sparse = m->sparse;
        }
        moe_resident_views mv = {
            .router = res_mat(m->pack, m->resident, rfd, l, "mlp", "gate.weight"),
            .shared_gate = res_mat(m->pack, m->resident, rfd, l, "mlp", "shared_expert.gate_proj.weight"),
            .shared_up = res_mat(m->pack, m->resident, rfd, l, "mlp", "shared_expert.up_proj.weight"),
            .shared_down = res_mat(m->pack, m->resident, rfd, l, "mlp", "shared_expert.down_proj.weight"),
            .shared_router = res_mat(m->pack, m->resident, rfd, l, "mlp", "shared_expert_gate.weight"),
        };
        m->moe[l] = moe_create_batched(device, lib, &mv, SynthInter, YES, &err);
        check(m->moe[l] != nil, err.localizedDescription.UTF8String ?: "moe");
        lm->moe = m->moe[l];
    }
}

static q4_bitcache *open_tight_cache(NSString *packPath, NSString *splitPath, id<MTLDevice> dev,
                                     size_t targetSlots, bool wholeLRU) {
    /* Compute exact budget for targetSlots so slab has exactly targetSlots slots. */
    q4bp *reader = NULL;
    check(q4bp_open(splitPath.fileSystemRepresentation, packPath.fileSystemRepresentation, &reader, NULL, 0) == Q4BP_OK, "q4bp_open");
    const q4bp_info *info = q4bp_get_info(reader);
    uint64_t totalLo = 0;
    for (uint32_t l = 0; l < info->layer_count; ++l) totalLo += q4bp_layer_geometry(reader, l)->lo_stride;
    const uint64_t loStride = (totalLo + info->layer_count - 1) / info->layer_count;
    const uint64_t hiStride = info->geometry.hi_stride;
    const uint64_t hiMapped = wholeLRU ? 0 : (uint64_t)info->layer_count * info->geometry.experts * hiStride;
    const uint64_t perSlot = loStride + (wholeLRU ? hiStride : 0);
    q4bp_close(reader);

    /* Start with generous overhead and binary-adjust or compute exact overhead via one probe. */
    q4_bitcache *probe = NULL;
    q4_bitcache_options po = {.slab = {.mem_budget_bytes = hiMapped + (targetSlots + 4) * perSlot + (8u << 20),
                                       .io_workers = 4}, .commands = 64, .whole_expert_lru = wholeLRU};
    check(q4_bitcache_open(packPath.fileSystemRepresentation, splitPath.fileSystemRepresentation, dev, &po, &probe) == 0, "probe cache");
    const q4_bitcache_sizes ps = q4_bitcache_get_sizes(probe);
    const uint64_t baseReserved = wholeLRU ? (ps.low.reserved_bytes - ps.hi_bytes) : ps.low.reserved_bytes;
    const uint64_t exactBudget = baseReserved + ps.low.metadata_bytes + targetSlots * (perSlot + 256);
    check(q4_bitcache_destroy(probe) == 0, "destroy probe");

    q4_bitcache *cache = NULL;
    q4_bitcache_options o = {.slab = {.mem_budget_bytes = exactBudget, .io_workers = 4},
                             .commands = 64, .whole_expert_lru = wholeLRU};
    check(q4_bitcache_open(packPath.fileSystemRepresentation, splitPath.fileSystemRepresentation, dev, &o, &cache) == 0, "open cache");
    const q4_bitcache_sizes s = q4_bitcache_get_sizes(cache);
    /* Allow exact or +/-1 slot due to hash table bucket rounding; enforce <= targetSlots + 2 and >= targetSlots. */
    if (s.low.slots < targetSlots || s.low.slots > targetSlots + 2) {
        fprintf(stderr, "Expected ~%zu slots, got %llu\n", targetSlots, (unsigned long long)s.low.slots);
        exit(1);
    }
    return cache;
}

static size_t synth_arm_slots(NSString *packPath, NSString *splitPath) {
    q4bp *reader = NULL;
    check(q4bp_open(splitPath.fileSystemRepresentation, packPath.fileSystemRepresentation, &reader, NULL, 0) == Q4BP_OK, "q4bp_open");
    const q4bp_info *info = q4bp_get_info(reader);
    const bool hybrid = info->fit_layers > 0 && info->fit_layers < info->layer_count;
    q4bp_close(reader);
    /* Hybrid v4 splits the budget into two equal-density pools; keep >= SynthExperts (32) slots/pool for lockstep tile=5 while remaining tight (50% of 64 experts/pool). */
    return hybrid ? (size_t)SynthExperts * 2 : (size_t)SynthSlots;
}

static void test_bitcache_enqueue_and_demote(NSString *packPath, NSString *splitPath, id<MTLDevice> dev) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    q4_bitcache *cache = open_tight_cache(packPath, splitPath, dev, 16, true);
    const size_t slots = q4_bitcache_get_sizes(cache).low.slots;

    /* 1. Invalid key -> ENOENT, no leaked pins */
    q4_bitcache_command *cmd = NULL;
    check(q4_bitcache_begin(cache, &cmd) == 0, "begin invalid");
    q4_bitcache_key badKey = {99, 0};
    check(q4_bitcache_enqueue_exact(cmd, &badKey, NULL, 1) == ENOENT, "bad key ENOENT");
    q4_bitcache_release(cmd);

    /* 2. Too many unique keys -> E2BIG, no leaked pins */
    q4_bitcache_key many[64];
    for (unsigned i = 0; i < 64; ++i) many[i] = (q4_bitcache_key){i / SynthExperts, i % SynthExperts};
    check(q4_bitcache_begin(cache, &cmd) == 0, "begin E2BIG");
    check(q4_bitcache_enqueue_exact(cmd, many, NULL, slots + 1) == E2BIG, "E2BIG");
    q4_bitcache_release(cmd);

    /* 3. Enqueue without seal -> release cleanly unpins */
    q4_bitcache_key k2[2] = {{0, 0}, {0, 1}};
    check(q4_bitcache_begin(cache, &cmd) == 0, "begin unsealed");
    check(q4_bitcache_enqueue_exact(cmd, k2, NULL, 2) == 0, "enqueue unsealed");
    q4_bitcache_release(cmd);
    check(q4_bitcache_wait_io_idle(cache) == 0, "drain unsealed");

    /* 4. Promote vs Demote LRU ordering test:
     * Pin 4 keys: {0,2},{0,3} promote=true, {0,4},{0,5} promote=false. */
    q4_bitcache_key k4[4] = {{0, 2}, {0, 3}, {0, 4}, {0, 5}};
    bool prom4[4] = {true, true, false, false};
    check(q4_bitcache_begin(cache, &cmd) == 0, "begin demote");
    check(q4_bitcache_enqueue_exact(cmd, k4, prom4, 4) == 0, "enqueue demote");
    check(q4_bitcache_seal_enqueued(cmd) == 0, "seal demote");
    id<MTLCommandBuffer> cb = [q commandBuffer];
    check(q4_bitcache_encode_wait(cb, cmd) == 0, "encode_wait");
    check(q4_bitcache_submit(cb, cmd, NULL) == 0, "submit");
    [cb waitUntilCompleted];
    q4_bitcache_wait_retired(cmd);
    q4_bitcache_release(cmd);

    uint32_t lru[64];
    size_t lruN = 0;
    check(q4_bitcache_copy_ready_lru(cache, lru, 64, &lruN) == 0, "copy_ready_lru");
    /* Promoted keys (2,3) must appear before demoted keys (4,5) in MRU-first LRU! */
    size_t pos2 = 999, pos3 = 999, pos4 = 999, pos5 = 999;
    for (size_t i = 0; i < lruN; ++i) {
        if (lru[i] == 2) pos2 = i;
        if (lru[i] == 3) pos3 = i;
        if (lru[i] == 4) pos4 = i;
        if (lru[i] == 5) pos5 = i;
    }
    check(pos2 < pos4 && pos2 < pos5 && pos3 < pos4 && pos3 < pos5, "promoted keys ahead of demoted keys");

    /* Now fill remaining slots in pool 0 + 2 more (layer 1 experts) to force eviction of the 2 tail entries! */
    size_t fillN = q4_bitcache_active_slots_for_layer(cache, 0) - 2;
    q4_bitcache_key fillKeys[64];
    for (size_t i = 0; i < fillN; ++i) fillKeys[i] = (q4_bitcache_key){1, (uint32_t)i};
    check(q4_bitcache_begin(cache, &cmd) == 0, "begin fill");
    check(q4_bitcache_enqueue_exact(cmd, fillKeys, NULL, fillN) == 0, "enqueue fill");
    check(q4_bitcache_seal_enqueued(cmd) == 0, "seal fill");
    cb = [q commandBuffer];
    check(q4_bitcache_encode_wait(cb, cmd) == 0, "encode_wait fill");
    check(q4_bitcache_submit(cb, cmd, NULL) == 0, "submit fill");
    [cb waitUntilCompleted];
    q4_bitcache_wait_retired(cmd);
    q4_bitcache_release(cmd);

    check(q4_bitcache_copy_ready_lru(cache, lru, 64, &lruN) == 0, "copy_ready_lru post-fill");
    BOOL saw2 = NO, saw3 = NO, saw4 = NO, saw5 = NO;
    for (size_t i = 0; i < lruN; ++i) {
        if (lru[i] == 2) saw2 = YES;
        if (lru[i] == 3) saw3 = YES;
        if (lru[i] == 4) saw4 = YES;
        if (lru[i] == 5) saw5 = YES;
    }
    check(saw2 && saw3, "promoted hot experts survived eviction");
    check(!saw4 && !saw5, "demoted cold experts were evicted first");
    check(q4_bitcache_destroy(cache) == 0, "destroy cache");
    printf("bitcache_enqueue_demote: PASS (slots=%zu, promoted survived, demoted evicted first)\n", slots);
}

static moe_split_buffers make_split(q4_bitcache *cache, unsigned layer, id<MTLBuffer> ready,
                                    id<MTLBuffer> verdicts, bool wholeLRU, uint32_t tileLimit) {
    return (moe_split_buffers){
        .high = wholeLRU ? q4_bitcache_hi_buffer_for_layer(cache, layer) : q4_bitcache_hi_layer_buffer(cache, layer),
        .low = q4_bitcache_lo_buffer_for_layer(cache, layer),
        .ready = ready,
        .verdicts = verdicts,
        .high_offset = 0,
        .ready_offset = (NSUInteger)layer * SynthExperts * sizeof(uint32_t),
        .whole_expert_lru = wholeLRU,
        .verdicts_offset = (NSUInteger)layer * tileLimit * sizeof(moe_split_verdict),
        .layer = layer,
        .low_slots = (q4_u32)q4_bitcache_active_slots_for_layer(cache, layer),
        .geometry = q4_bitcache_layer_geometry(cache, layer),
        .policy = MOE_SPLIT_BOUNDED_BOTTOM,
        .midpoint_gain = 1.0f,
        .active_k = Q4_ROUTER_K,
    };
}

/* Shared helper: run one lockstep tile of <= SynthTileLimit tokens (used by legacy prefill AND post-prefill B1 decode). */
static void run_legacy_tile(synth_model_t *m, q4_bitcache *cache, bool wholeLRU,
                            id<MTLBuffer> __strong deltaState[SynthLayers], Q4SparseAttentionCache *sparseCache,
                            id<MTLBuffer> __strong res[2], id<MTLBuffer> mid, id<MTLBuffer> mixed,
                            id<MTLBuffer> block, id<MTLBuffer> inject, id<MTLBuffer> hcWork,
                            id<MTLBuffer> moeWork, id<MTLBuffer> deltaWork, id<MTLBuffer> verdicts,
                            const uint32_t *ids, uint32_t count, uint32_t cursor,
                            float *tapOut[2], uint32_t tapOffset,
                            BOOL wantOutput, float *outLogits, uint32_t *outGreedy, float *outFinalRes,
                            uint64_t *preadCalls, uint64_t *preadBytes, uint64_t *demandFills,
                            uint64_t *readyHits, uint64_t *cbs, uint8_t touched[SynthLayers][SynthExperts]) {
    NSError *err = nil;
    const hc_tile tile = {count, SynthHidden, m->eps};
    Q4EdgeChunk *chunk = [m->edges beginChunkWithTokenIDs:ids count:count validMask:NULL deferredRows:NO error:&err];
    check(chunk != nil && [m->edges waitForPLE:chunk error:&err], "legacy chunk");
    id<MTLBuffer> tapBuf[2] = {
        tapOut[0] ? [m->device newBufferWithLength:(NSUInteger)count * SynthHidden * sizeof(float) options:MTLResourceStorageModeShared] : nil,
        tapOut[1] ? [m->device newBufferWithLength:(NSUInteger)count * SynthHidden * sizeof(float) options:MTLResourceStorageModeShared] : nil,
    };
    unsigned cur = 0;

    id<MTLCommandBuffer> cb = [m->queue commandBuffer];
    id<MTLComputeCommandEncoder> e0 = [cb computeCommandEncoder];
    check([m->edges encodeIngress:e0 chunk:chunk output:whole(res[0]) error:&err], "ingress");
    [e0 endEncoding];

    for (unsigned l = 0; l < SynthLayers; ++l) {
        q4_layer_model lm = m->models[l];
        q4_layer_frame fr = {
            .mid = mid, .mixed = mixed, .block = block, .inject = inject,
            .hc_work = hcWork, .moe_work = moeWork,
            .delta_state = deltaState[l], .delta_work = l < 3 ? deltaWork : nil,
            .sparse_cache = l == 3 ? sparseCache : nil,
        };
        if (lm.ple) {
            NSUInteger pb = [m->edges pleWorkspaceBytesForChunk:chunk layer:l];
            id<MTLBuffer> pw = [m->device newBufferWithLength:pb options:MTLResourceStorageModePrivate];
            id<MTLComputeCommandEncoder> ep = [cb computeCommandEncoder];
            check([m->edges encodePLE:ep chunk:chunk layer:l hidden:whole(res[cur]) output:whole(res[cur ^ 1])
                            workspace:whole(pw) error:&err], "ple");
            [ep endEncoding];
            cur ^= 1;
            lm.ple = NULL;
        }
        hc_slice attnRead = (l == 1 && tapBuf[0]) ? whole(tapBuf[0]) : ((l == 3 && tapBuf[1]) ? whole(tapBuf[1]) : (hc_slice){0});
        check(q4_layer_encode_router(cb, &lm, &fr, tile, cursor, whole(res[cur]), attnRead, (q4_layer_gpu_range){0}, &err),
              err.localizedDescription.UTF8String ?: "router");
        [cb commit];
        [cb waitUntilCompleted];
        check(cb.status == MTLCommandBufferStatusCompleted, "cb router");
        ++(*cbs);

        moe_workspace ml;
        check(moe_batched_workspace_layout(lm.moe, count, &ml), "moe layout");
        const q4_router_topk *routes = (const void *)((const uint8_t *)moeWork.contents + ml.topk);
        q4_bitcache_key keys[SynthTileLimit * Q4_ROUTER_K];
        for (uint32_t t = 0; t < count; ++t) {
            for (uint32_t k = 0; k < Q4_ROUTER_K; ++k) {
                uint32_t eid = routes[t].ids[k];
                keys[t * Q4_ROUTER_K + k] = (q4_bitcache_key){l, eid};
                if (touched) touched[l][eid] = 1;
            }
        }
        q4_bitcache_command *snap = NULL;
        check(q4_bitcache_begin(cache, &snap) == 0, "begin legacy");
        check(q4_bitcache_freeze_exact(snap, keys, count * Q4_ROUTER_K) == 0, "freeze_exact");
        q4_bitcache_stats st = q4_bitcache_get_stats(snap);
        *preadCalls += st.pread_calls;
        *preadBytes += st.pread_bytes;
        *demandFills += st.reads_completed;
        *readyHits += st.ready_hits;

        cb = [m->queue commandBuffer];
        check(q4_bitcache_encode_wait(cb, snap) == 0, "encode_wait");
        moe_split_buffers sp = make_split(cache, l, q4_bitcache_ready_buffer(snap), verdicts, wholeLRU, SynthTileLimit);
        check(q4_layer_encode_routed(cb, &lm, &fr, tile, whole(res[cur ^ 1]), &sp, YES, (q4_layer_gpu_range){0}, &err),
              err.localizedDescription.UTF8String ?: "routed");
        cur ^= 1;

        Q4EdgeResult *edgeRes = nil;
        if (l + 1 == SynthLayers && wantOutput) {
            id<MTLComputeCommandEncoder> eh = [cb computeCommandEncoder];
            uint32_t lastRow = count - 1;
            edgeRes = [m->edges encodeOutput:eh hidden:whole(res[cur]) tokenCount:count
                                  logitsRows:outLogits ? &lastRow : NULL count:outLogits ? 1 : 0
                                  greedyLast:outGreedy != NULL error:&err];
            check(edgeRes != nil, "encodeOutput");
            [eh endEncoding];
        }
        check(q4_bitcache_submit(cb, snap, NULL) == 0, "submit routed");
        [cb waitUntilCompleted];
        check(cb.status == MTLCommandBufferStatusCompleted, "cb routed");
        q4_bitcache_wait_retired(snap);
        q4_bitcache_release(snap);
        ++(*cbs);

        if (l + 1 == SynthLayers && wantOutput) {
            if (outLogits) memcpy(outLogits, edgeRes.logits.contents, SynthVocab * sizeof(float));
            if (outGreedy) *outGreedy = *(const uint32_t *)edgeRes.greedy.contents;
        }
        if (l + 1 < SynthLayers) cb = [m->queue commandBuffer];
    }
    check([m->edges finishChunk:chunk success:YES error:&err], "finishChunk");
    if (tapOut[0]) memcpy(tapOut[0] + (size_t)tapOffset * SynthHidden, tapBuf[0].contents, (size_t)count * SynthHidden * sizeof(float));
    if (tapOut[1]) memcpy(tapOut[1] + (size_t)tapOffset * SynthHidden, tapBuf[1].contents, (size_t)count * SynthHidden * sizeof(float));
    if (outFinalRes) {
        const NSUInteger rowBytes = 4 * SynthHidden * sizeof(float);
        id<MTLBuffer> tmp = [m->device newBufferWithLength:rowBytes options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> bcb = [m->queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [bcb blitCommandEncoder];
        [bl copyFromBuffer:res[cur] sourceOffset:(NSUInteger)(count - 1) * rowBytes toBuffer:tmp destinationOffset:0 size:rowBytes];
        [bl endEncoding];
        [bcb commit];
        [bcb waitUntilCompleted];
        memcpy(outFinalRes, tmp.contents, rowBytes);
    }
}

static uint64_t now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

/* A prefill that fails while the CPU job of its layer is still outstanding: the way decoder.m's error exit leaves.
 * The helper is drained before anything the job touches is released, then the command buffer that joined on the job,
 * which cannot finish earlier, is allowed to finish and its command record is released. */
static void abandon_with_job_outstanding(shared_cfg_t *sc, run_result_t *out, id<MTLCommandBuffer> joined,
                                         q4_bitcache_command *joinedCmd, q4_bitcache_command *unsubmittedCmd) {
    out->error = "injected prefill failure";
    out->jobs_done_at_error = atomic_load(&sc->jobsDone);
    dispatch_semaphore_t hold = sc->hold;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 150 * NSEC_PER_MSEC), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        dispatch_semaphore_signal(hold);
    });
    const uint64_t t0 = now_ns();
    [sc->assist drain];
    out->drain_ms = (double)(now_ns() - t0) / 1e6;
    out->jobs_done_after_drain = atomic_load(&sc->jobsDone);
    if (joined) {
        const uint64_t deadline = now_ns() + 10ull * NSEC_PER_SEC;
        while (joined.status < MTLCommandBufferStatusCompleted && now_ns() < deadline) usleep(500);
        check(joined.status == MTLCommandBufferStatusCompleted, "the command buffer waiting on the job finishes after the drain");
        q4_bitcache_wait_retired(joinedCmd);
        q4_bitcache_release(joinedCmd);
    }
    if (unsubmittedCmd) q4_bitcache_release(unsubmittedCmd);
}

static void run_turn(synth_model_t *m, q4_bitcache *cache, bool wholeLRU,
                     id<MTLBuffer> __strong deltaState[SynthLayers],
                     Q4SparseAttentionCache * __strong *sparseCachePtr, uint32_t *sparseCapPtr,
                     const uint32_t *prompt, uint32_t promptLen, uint32_t cap,
                     BOOL streaming, uint32_t macroMax, run_result_t *out) {
    memset(out, 0, sizeof *out);
    NSError *err = nil;
    const size_t activeSlots = q4_bitcache_get_sizes(cache).low.slots;
    check([m->edges resetSequence], "reset edges");
    check(promptLen <= SynthPromptLen && cap >= promptLen + SynthDecodeSteps, "turn bounds");

    /* Mirror Q4NativeLayers resetWithCapacity: zero DeltaNet states, grow SparseAttentionCache
     * only on high-water-mark capacity increase (keeping larger s->capacity on shorter turns!). */
    for (unsigned l = 0; l < 3; ++l) {
        if (!deltaState[l])
            deltaState[l] = [m->device newBufferWithLength:m->delta.stateBytes options:MTLResourceStorageModeShared];
        memset(deltaState[l].contents, 0, deltaState[l].length);
    }
    if (!*sparseCachePtr || cap > *sparseCapPtr) {
        *sparseCachePtr = q4_sparse_attn_cache_create(m->sparse, cap, SynthTileLimit, &err);
        check(*sparseCachePtr != nil, "sparseCache");
        *sparseCapPtr = cap;
    }
    Q4SparseAttentionCache *sparseCache = *sparseCachePtr;

    /* Standard tileLimit=5 scratch (used by legacy prefill and post-prefill B1 decode). */
    const NSUInteger hRowBytes = 4 * SynthHidden * sizeof(float);
    id<MTLBuffer> res[2] = {
        [m->device newBufferWithLength:SynthTileLimit * hRowBytes options:MTLResourceStorageModePrivate],
        [m->device newBufferWithLength:SynthTileLimit * hRowBytes options:MTLResourceStorageModePrivate],
    };
    moe_workspace ml;
    check(moe_batched_workspace_layout(m->moe[0], SynthTileLimit, &ml), "ml");
    id<MTLBuffer> mid = [m->device newBufferWithLength:SynthTileLimit * hRowBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> mixed = [m->device newBufferWithLength:SynthTileLimit * SynthHidden * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> block = [m->device newBufferWithLength:SynthTileLimit * SynthHidden * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> inject = [m->device newBufferWithLength:SynthTileLimit * 4 * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> hcWork = [m->device newBufferWithLength:hc_mix_workspace_bytes((hc_tile){SynthTileLimit, SynthHidden, m->eps}, SynthRank) options:MTLResourceStorageModeShared];
    id<MTLBuffer> moeWork = [m->device newBufferWithLength:ml.bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> deltaWork = [m->device newBufferWithLength:[m->delta workspaceBytesForTokens:SynthTileLimit] options:MTLResourceStorageModeShared];
    id<MTLBuffer> verdicts = [m->device newBufferWithLength:SynthLayers * SynthTileLimit * sizeof(moe_split_verdict) options:MTLResourceStorageModeShared];

    const BOOL prevBatch = q4_affine_set_batch_enabled(YES);
    shared_cfg_t *sc = m->shared;
    const BOOL denseShared = sc != NULL, cpuShared = sc && sc->assist != nil;
    uint8_t touched[SynthLayers][SynthExperts] = {{0}};
    uint32_t cursor = 0;

    if (!streaming || promptLen <= SynthTileLimit) {
        /* ---------- Arm A: Legacy Tile-Major (tileLimit = 5) ---------- */
        for (uint32_t s = 0; s < promptLen;) {
            const uint32_t cnt = MIN((uint32_t)SynthTileLimit, promptLen - s);
            const BOOL last = (s + cnt == promptLen);
            float *tapPtrs[2] = {out->taps[0], out->taps[1]};
            run_legacy_tile(m, cache, wholeLRU, deltaState, sparseCache, res, mid, mixed, block, inject,
                            hcWork, moeWork, deltaWork, verdicts, prompt + s, cnt, cursor,
                            tapPtrs, s, last, last ? out->final_logits : NULL,
                            last ? &out->greedy_tokens[0] : NULL, last ? out->final_residual : NULL,
                            &out->pread_calls, &out->pread_bytes, &out->demand_fills, &out->ready_hits, &out->cbs, touched);
            cursor += cnt;
            s += cnt;
        }
    } else {
        /* ---------- Arms B & C: Layer-Major Streaming Prefill ---------- */
        for (uint32_t chunkStart = 0; chunkStart < promptLen;) @autoreleasepool {
            const uint32_t M = MIN(macroMax, promptLen - chunkStart);
            const BOOL lastChunk = (chunkStart + M == promptLen);
            const uint32_t B = MIN((uint32_t)SynthSubTile, M);
            const uint32_t Amax = MIN((uint32_t)SynthAmax, M * Q4_ROUTER_K);
            const uint32_t maxTiles = (Amax + MOE_GROUP_TILE_TOKENS - 1) / MOE_GROUP_TILE_TOKENS + 32 + 1;

            id<MTLBuffer> hStream = [m->device newBufferWithLength:(NSUInteger)M * hRowBytes options:MTLResourceStorageModePrivate];
            id<MTLBuffer> mlpIn = [m->device newBufferWithLength:(NSUInteger)M * SynthHidden * sizeof(float) options:cpuShared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
            id<MTLBuffer> moeOut = [m->device newBufferWithLength:(NSUInteger)M * SynthHidden * sizeof(float) options:MTLResourceStorageModePrivate];
            id<MTLBuffer> mlpInject = [m->device newBufferWithLength:(NSUInteger)M * 4 * sizeof(float) options:MTLResourceStorageModePrivate];
            id<MTLBuffer> topkStream = [m->device newBufferWithLength:(NSUInteger)M * sizeof(q4_router_topk) options:MTLResourceStorageModeShared];
            id<MTLBuffer> tokenIDsBuf = [m->device newBufferWithBytes:prompt + chunkStart length:(NSUInteger)M * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> actCompact = [m->device newBufferWithLength:(NSUInteger)Amax * SynthInter * sizeof(float) options:MTLResourceStorageModePrivate];
            id<MTLBuffer> downCompact = [m->device newBufferWithLength:(NSUInteger)Amax * SynthHidden * sizeof(float) options:MTLResourceStorageModePrivate];
            id<MTLBuffer> tapBuf[2] = {
                [m->device newBufferWithLength:(NSUInteger)M * SynthHidden * sizeof(float) options:MTLResourceStorageModeShared],
                [m->device newBufferWithLength:(NSUInteger)M * SynthHidden * sizeof(float) options:MTLResourceStorageModeShared],
            };

            id<MTLBuffer> preMixed = [m->device newBufferWithLength:(NSUInteger)B * SynthHidden * sizeof(float) options:MTLResourceStorageModePrivate];
            id<MTLBuffer> preBlock = [m->device newBufferWithLength:(NSUInteger)B * SynthHidden * sizeof(float) options:MTLResourceStorageModePrivate];
            id<MTLBuffer> preInject = [m->device newBufferWithLength:(NSUInteger)B * 4 * sizeof(float) options:MTLResourceStorageModePrivate];
            id<MTLBuffer> preHCWork = [m->device newBufferWithLength:hc_mix_workspace_bytes((hc_tile){B, SynthHidden, m->eps}, SynthRank) options:MTLResourceStorageModePrivate];
            id<MTLBuffer> preMoEWork = [m->device newBufferWithLength:moe_stream_router_shared_workspace_bytes(m->moe[0], B) options:MTLResourceStorageModePrivate];
            id<MTLBuffer> sharedW = nil, denseWork = nil, sharedOut = nil, sharedGate = nil;
            NSMutableData *cpuScratch = nil;
            if (denseShared) {
                check(moe_dense_shared_supported(m->moe[0]), "dense shared expert supported");
                sharedW = [m->device newBufferWithLength:moe_dense_shared_weight_bytes(m->moe[0])
                                                 options:cpuShared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
                denseWork = [m->device newBufferWithLength:moe_dense_shared_workspace_bytes(m->moe[0], M) options:MTLResourceStorageModePrivate];
                check(sharedW && denseWork, "dense shared buffers");
            }
            if (cpuShared) {
                sharedOut = [m->device newBufferWithLength:(NSUInteger)M * SynthHidden * sizeof(float) options:MTLResourceStorageModeShared];
                sharedGate = [m->device newBufferWithLength:(NSUInteger)M * sizeof(float) options:MTLResourceStorageModeShared];
                cpuScratch = [NSMutableData dataWithLength:moe_cpu_shared_scratch_floats(moe_get_shape(m->moe[0]).shared_intermediate) * sizeof(float)];
                check(sharedOut && sharedGate && cpuScratch, "cpu shared buffers");
            }
            uint64_t cpuTicket = 0;
            id<MTLBuffer> preDeltaWork = [m->device newBufferWithLength:[m->delta workspaceBytesForTokens:B] options:MTLResourceStorageModePrivate];
            /* Mirror decoder.m: size shared scratch to chunk end (cursor + M <= cap <= sparseCap). */
            Q4SparseAttentionScratch *preSparseScratch = q4_sparse_attn_scratch_create(m->sparse, cursor + M, B, &err);
            check(preSparseScratch != nil, "preSparseScratch");

            const NSUInteger offAssignTok = 0;
            const NSUInteger offAssignWt = align256(offAssignTok + (NSUInteger)Amax * sizeof(uint32_t));
            const NSUInteger offTiles = align256(offAssignWt + (NSUInteger)Amax * sizeof(float));
            const NSUInteger offTouchedTok = align256(offTiles + (NSUInteger)maxTiles * sizeof(moe_batch_tile));
            const NSUInteger offTokOff = align256(offTouchedTok + (NSUInteger)Amax * sizeof(uint32_t));
            const NSUInteger offTokAssign = align256(offTokOff + (NSUInteger)(Amax + 1) * sizeof(uint32_t));
            const NSUInteger metaBytes = align256(offTokAssign + (NSUInteger)Amax * sizeof(uint32_t));
            id<MTLBuffer> metaBuf[2] = {
                [m->device newBufferWithLength:metaBytes options:MTLResourceStorageModeShared],
                [m->device newBufferWithLength:metaBytes options:MTLResourceStorageModeShared],
            };

            uint32_t csrTok[SynthPromptLen * Q4_ROUTER_K];
            float csrWt[SynthPromptLen * Q4_ROUTER_K];
            synth_batch_t batches[256];
            int32_t tokToU[SynthPromptLen];
            uint32_t tokDeg[SynthAmax], tokWrite[SynthAmax];
            for (uint32_t t = 0; t < M; ++t) tokToU[t] = -1;

            for (unsigned l = 0; l < SynthLayers; ++l) {
                const q4_layer_model *lm = &m->models[l];
                /* Phase 1 */
                id<MTLCommandBuffer> cb1 = [m->queue commandBuffer];
                if (cpuTicket) [sc->assist encodeJoin:cpuTicket inCommandBuffer:cb1];
                id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
                if (cpuShared) check(moe_encode_zero_f32(lm->moe, enc1, moeOut, 0, (NSUInteger)M * SynthHidden), "stream output clear");
                if (l == 0) {
                    check([m->edges encodeEmbeddings:enc1 tokenIDs:tokenIDsBuf count:M output:whole(hStream) error:&err], "stream embed");
                    [enc1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                id<MTLBuffer> pleWork = nil;
                for (uint32_t s = 0; s < M; s += B) {
                    const uint32_t b = MIN(B, M - s);
                    const hc_tile subTile = {b, SynthHidden, m->eps};
                    const hc_slice hSlice = {hStream, (NSUInteger)s * hRowBytes};
                    if (lm->ple) {
                        Q4EdgeChunk *pc = [m->edges beginChunkWithTokenIDs:prompt + chunkStart + s count:b validMask:NULL deferredRows:NO error:&err];
                        check(pc != nil && [m->edges markExternalIngressForChunk:pc error:&err] && [m->edges waitForPLE:pc error:&err], "stream ple chunk");
                        NSUInteger pb = [m->edges pleWorkspaceBytesForChunk:pc layer:l];
                        if (pleWork.length < pb) pleWork = [m->device newBufferWithLength:pb options:MTLResourceStorageModePrivate];
                        check([m->edges encodePLE:enc1 chunk:pc layer:l hidden:hSlice output:hSlice workspace:whole(pleWork) error:&err], "stream encodePLE");
                        check([m->edges finishChunk:pc success:YES error:&err], "stream finishChunk");
                    }
                    hc_slice attnRead = (l == 1) ? (hc_slice){tapBuf[0], (NSUInteger)s * SynthHidden * sizeof(float)}
                                      : (l == 3) ? (hc_slice){tapBuf[1], (NSUInteger)s * SynthHidden * sizeof(float)}
                                                 : whole(preMixed);
                    check(hc_encode_mix(lm->hc, enc1, subTile, &lm->attn_mix, hSlice, attnRead, whole(preInject), whole(preHCWork)), "stream attn mix");
                    if (lm->delta) {
                        check([lm->delta encode:enc1 weights:lm->delta_weights input:attnRead.buffer inputOffset:attnRead.offset
                                         output:preBlock outputOffset:0 state:deltaState[l] workspace:preDeltaWork
                                      prefixLog:nil prefixOffset:0 tokens:b], "stream delta");
                    } else {
                        [enc1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        check(q4_sparse_attn_encode_with_scratch(lm->sparse, sparseCache, preSparseScratch, cb1, enc1,
                                                                 cursor + s, b, attnRead.buffer, attnRead.offset,
                                                                 preBlock, 0, &err),
                              err.localizedDescription.UTF8String ?: "stream sparse");
                        [enc1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    const hc_slice mlpInSlice = {mlpIn, (NSUInteger)s * SynthHidden * sizeof(float)};
                    const hc_slice mlpInjSlice = {mlpInject, (NSUInteger)s * 4 * sizeof(float)};
                    const BOOL nr = hc_encode_combine_norm(lm->hc, enc1, subTile, hSlice, whole(preBlock), whole(preInject),
                                                           hSlice, &lm->mlp_mix, whole(preHCWork));
                    if (!nr) check(hc_encode_combine(lm->hc, enc1, subTile, hSlice, whole(preBlock), whole(preInject), hSlice), "stream combine");
                    check((nr ? hc_encode_mix_from_norm : hc_encode_mix)(lm->hc, enc1, subTile, &lm->mlp_mix, hSlice, mlpInSlice, mlpInjSlice, whole(preHCWork)), "stream mlp mix");
                    if (!denseShared)
                        check(moe_encode_router_and_shared_prefill(lm->moe, enc1, lm->moe_resident, mlpIn, mlpInSlice.offset,
                                                                   preMoEWork, 0, topkStream, (NSUInteger)s * sizeof(q4_router_topk),
                                                                   moeOut, (NSUInteger)s * SynthHidden * sizeof(float), b), "stream router+shared");
                }
                if (denseShared) {
                    Q4HCMetal *hcGPU = lm->hc;
                    check(moe_encode_shared_decode(lm->moe, enc1, lm->moe_resident, sharedW, 0,
                                                   ^BOOL(id<MTLComputeCommandEncoder> e, id<MTLBuffer> w, q4_affine_view v, id<MTLBuffer> o, NSUInteger off) {
                                                       return hc_encode_decode_f32(hcGPU, e, w, v, o, off);
                                                   }), "stream shared decode");
                    [enc1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    if (cpuShared)
                        check(moe_encode_router_prefill_dense(lm->moe, enc1, lm->moe_resident, mlpIn, 0, denseWork, 0,
                                                              topkStream, 0, sharedGate, 0, M), "stream dense router");
                    else
                        check(moe_encode_router_and_shared_prefill_dense(lm->moe, &enc1, lm->moe_resident, mlpIn, 0, sharedW, 0, denseWork, 0,
                                                                         topkStream, 0, moeOut, 0, M, [sc->gemm moeBlockForCommandBuffer:cb1]),
                              "stream dense router+shared");
                }
                [enc1 endEncoding];
                [cb1 commit];
                [cb1 waitUntilCompleted];
                check(cb1.status == MTLCommandBufferStatusCompleted, "phase1 cb");
                ++out->cbs;
                if (cpuShared) {
                    /* Weights and input are final: the shared expert runs while the routed experts do. */
                    const float *w = sharedW.contents;
                    const moe_cpu_shared_job job = {
                        .input = mlpIn.contents, .gate_up = w, .down = w + moe_dense_shared_down_offset(lm->moe) / sizeof(float),
                        .gate = sharedGate.contents, .output = sharedOut.contents, .scratch = cpuScratch.mutableBytes,
                        .tokens = M, .hidden = SynthHidden, .shared = moe_get_shape(lm->moe).shared_intermediate,
                    };
                    if (sc->failLayer == (int)l) {
                        dispatch_semaphore_t hold = sc->hold;
                        [sc->assist submit:^{
                            dispatch_semaphore_wait(hold, DISPATCH_TIME_FOREVER);
                            atomic_fetch_add(&sc->jobsDone, 1);
                        }];
                    }
                    cpuTicket = [sc->assist submit:^{
                        moe_cpu_shared_expert(&job);
                        atomic_fetch_add(&sc->jobsDone, 1);
                    }];
                }

                /* Phase 2: CPU Route Grouping */
                const q4_router_topk *routes = topkStream.contents;
                uint32_t freq[SynthExperts] = {0};
                for (uint32_t t = 0; t < M; ++t) {
                    for (uint32_t k = 0; k < Q4_ROUTER_K; ++k) {
                        uint32_t eid = routes[t].ids[k];
                        check(eid < SynthExperts, "eid range");
                        ++freq[eid];
                        touched[l][eid] = 1;
                    }
                }
                uint32_t csrOff[SynthExperts + 1], csrPos[SynthExperts];
                csrOff[0] = 0;
                for (uint32_t e = 0; e < SynthExperts; ++e) { csrPos[e] = csrOff[e]; csrOff[e + 1] = csrOff[e] + freq[e]; }
                for (uint32_t t = 0; t < M; ++t) {
                    for (uint32_t k = 0; k < Q4_ROUTER_K; ++k) {
                        uint32_t e = routes[t].ids[k];
                        uint32_t d = csrPos[e]++;
                        csrTok[d] = t;
                        csrWt[d] = routes[t].weights[k];
                    }
                }
                bool keepExpert[SynthExperts] = {0};
                expert_freq_t af[SynthExperts];
                uint32_t ac = 0;
                for (uint32_t e = 0; e < SynthExperts; ++e) if (freq[e]) af[ac++] = (expert_freq_t){e, freq[e]};
                const size_t poolSlots = q4_bitcache_active_slots_for_layer(cache, l);
                const uint32_t poolLayers = q4_bitcache_pool_layers_for_layer(cache, l);
                const size_t kKeep = poolLayers ? poolSlots / poolLayers : activeSlots / SynthLayers;
                qsort(af, ac, sizeof(expert_freq_t), cmp_freq_desc);
                for (size_t i = 0; i < MIN(kKeep, (size_t)ac); ++i) keepExpert[af[i].expert] = true;

                const uint32_t maxG = (uint32_t)MIN((size_t)32, poolSlots / 2);
                uint32_t numBatches = 0;
                synth_batch_t curB = {0};
                for (uint32_t e = 0; e < SynthExperts; ++e) {
                    uint32_t rem = freq[e], off = csrOff[e];
                    while (rem > 0) {
                        if (curB.expertCount > 0 && (curB.expertCount >= maxG || curB.totalAssignments + rem > Amax)) {
                            batches[numBatches++] = curB;
                            curB = (synth_batch_t){0};
                        }
                        const uint32_t take = MIN(rem, Amax - curB.totalAssignments);
                        const uint32_t idx = curB.expertCount++;
                        curB.keys[idx] = (q4_bitcache_key){l, e};
                        curB.promote[idx] = keepExpert[e];
                        curB.assignStart[idx] = off;
                        curB.assignCount[idx] = take;
                        curB.totalAssignments += take;
                        off += take; rem -= take;
                        if (curB.totalAssignments == Amax || curB.expertCount == maxG) {
                            batches[numBatches++] = curB;
                            curB = (synth_batch_t){0};
                        }
                    }
                }
                if (curB.expertCount > 0) batches[numBatches++] = curB;

                /* Phase 3: Double-buffered Streaming MoE */
                q4_bitcache_command *curCmd = NULL, *nextCmd = NULL, *prevCmd = NULL;
                id<MTLCommandBuffer> prevCB = nil;
                check(q4_bitcache_begin(cache, &curCmd) == 0, "p3 begin 0");
                if (cpuShared && sc->failLayer == (int)l && !sc->failAfterLastBatch) {
                    abandon_with_job_outstanding(sc, out, nil, NULL, curCmd);
                    q4_affine_set_batch_enabled(prevBatch);
                    return;
                }
                check(q4_bitcache_enqueue_exact(curCmd, batches[0].keys, batches[0].promote, batches[0].expertCount) == 0, "p3 enq 0");
                for (uint32_t bi = 0; bi < numBatches; ++bi) {
                    const synth_batch_t *bp = &batches[bi];
                    check(q4_bitcache_seal_enqueued(curCmd) == 0, "p3 seal");
                    q4_bitcache_stats st = q4_bitcache_get_stats(curCmd);
                    out->pread_calls += st.pread_calls;
                    out->pread_bytes += st.pread_bytes;
                    out->demand_fills += st.reads_completed;
                    out->ready_hits += st.ready_hits;

                    if (prevCB) {
                        [prevCB waitUntilCompleted];
                        check(prevCB.status == MTLCommandBufferStatusCompleted, "prevCB");
                        q4_bitcache_wait_retired(prevCmd);
                        q4_bitcache_release(prevCmd);
                        prevCmd = NULL; prevCB = nil;
                        ++out->cbs;
                    }
                    if (bi + 1 < numBatches) {
                        check(q4_bitcache_begin(cache, &nextCmd) == 0, "p3 begin next");
                        check(q4_bitcache_enqueue_exact(nextCmd, batches[bi + 1].keys, batches[bi + 1].promote, batches[bi + 1].expertCount) == 0, "p3 enq next");
                    }

                    id<MTLBuffer> mb = metaBuf[bi & 1];
                    uint8_t *mbase = mb.contents;
                    uint32_t *assignTok = (uint32_t *)(mbase + offAssignTok);
                    float *assignWt = (float *)(mbase + offAssignWt);
                    moe_batch_tile *tiles = (moe_batch_tile *)(mbase + offTiles);
                    uint32_t *touchedTok = (uint32_t *)(mbase + offTouchedTok);
                    uint32_t *tokOff = (uint32_t *)(mbase + offTokOff);
                    uint32_t *tokAssign = (uint32_t *)(mbase + offTokAssign);

                    uint32_t a = 0, tileCount = 0, touchedCount = 0;
                    for (uint32_t ei = 0; ei < bp->expertCount; ++ei) {
                        uint32_t e = bp->keys[ei].expert, start = bp->assignStart[ei], cnt = bp->assignCount[ei], firstA = a;
                        for (uint32_t j = 0; j < cnt; ++j) {
                            uint32_t tok = csrTok[start + j];
                            assignTok[a] = tok; assignWt[a] = csrWt[start + j];
                            int32_t u = tokToU[tok];
                            if (u < 0) { u = (int32_t)touchedCount++; tokToU[tok] = u; touchedTok[u] = tok; tokDeg[u] = 0; }
                            ++tokDeg[u]; ++a;
                        }
                        for (uint32_t off = 0; off < cnt; off += MOE_GROUP_TILE_TOKENS)
                            tiles[tileCount++] = (moe_batch_tile){e, firstA + off, MIN((uint32_t)MOE_GROUP_TILE_TOKENS, cnt - off)};
                    }
                    uint32_t cpos = 0;
                    for (uint32_t u = 0; u < touchedCount; ++u) { tokOff[u] = cpos; tokWrite[u] = cpos; cpos += tokDeg[u]; }
                    tokOff[touchedCount] = cpos;
                    for (uint32_t idx = 0; idx < a; ++idx) tokAssign[tokWrite[tokToU[assignTok[idx]]]++] = idx;
                    for (uint32_t u = 0; u < touchedCount; ++u) tokToU[touchedTok[u]] = -1;

                    id<MTLCommandBuffer> cb = [m->queue commandBuffer];
                    check(q4_bitcache_encode_wait(cb, curCmd) == 0, "p3 encode_wait");
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    moe_split_buffers sp = make_split(cache, l, q4_bitcache_ready_buffer(curCmd), nil, wholeLRU, SynthTileLimit);
                    moe_stream_batch sb = {
                        .assign_tok = mb, .assign_wt = mb, .tiles = mb,
                        .touched_tok = mb, .tok_off = mb, .tok_assign = mb,
                        .assign_tok_offset = offAssignTok, .assign_wt_offset = offAssignWt,
                        .tiles_offset = offTiles, .touched_tok_offset = offTouchedTok,
                        .tok_off_offset = offTokOff, .tok_assign_offset = offTokAssign,
                        .activated = actCompact, .down = downCompact,
                        .assignments = a, .tile_count = tileCount, .touched_count = touchedCount, .macro_tokens = M,
                    };
                    check(moe_encode_stream_split_batch(lm->moe, enc, &sp, mlpIn, 0, moeOut, 0, &sb), "p3 encode batch");
                    if (bi + 1 == numBatches) {
                        if (cpuShared) {
                            /* The combine adds the CPU's shared expert, so it waits for the job. */
                            [enc endEncoding];
                            [sc->assist encodeJoin:cpuTicket inCommandBuffer:cb];
                            enc = [cb computeCommandEncoder];
                            check(hc_encode_combine_add(lm->hc, enc, (hc_tile){M, SynthHidden, m->eps},
                                                        whole(hStream), whole(moeOut), whole(sharedOut), whole(mlpInject), whole(hStream)), "p3 combine+shared");
                        } else {
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            check(hc_encode_combine(lm->hc, enc, (hc_tile){M, SynthHidden, m->eps},
                                                    whole(hStream), whole(moeOut), whole(mlpInject), whole(hStream)), "p3 combine");
                        }
                    }
                    [enc endEncoding];
                    check(q4_bitcache_submit(cb, curCmd, NULL) == 0, "p3 submit");
                    prevCB = cb; prevCmd = curCmd; curCmd = nextCmd; nextCmd = NULL;
                    if (cpuShared && sc->failLayer == (int)l && sc->failAfterLastBatch && bi + 1 == numBatches) {
                        abandon_with_job_outstanding(sc, out, prevCB, prevCmd, NULL);
                        q4_affine_set_batch_enabled(prevBatch);
                        return;
                    }
                }
                if (prevCB) {
                    [prevCB waitUntilCompleted];
                    check(prevCB.status == MTLCommandBufferStatusCompleted, "final prevCB");
                    q4_bitcache_wait_retired(prevCmd);
                    q4_bitcache_release(prevCmd);
                    ++out->cbs;
                }
            }

            if (cpuShared) [sc->assist drain];
            memcpy(out->taps[0] + (size_t)chunkStart * SynthHidden, tapBuf[0].contents, (size_t)M * SynthHidden * sizeof(float));
            memcpy(out->taps[1] + (size_t)chunkStart * SynthHidden, tapBuf[1].contents, (size_t)M * SynthHidden * sizeof(float));

            /* Final row blit + optional head on last macro-chunk. */
            id<MTLBuffer> tmpRow = [m->device newBufferWithLength:hRowBytes options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> headCB = [m->queue commandBuffer];
            id<MTLBlitCommandEncoder> bl = [headCB blitCommandEncoder];
            [bl copyFromBuffer:hStream sourceOffset:(NSUInteger)(M - 1) * hRowBytes toBuffer:res[0] destinationOffset:0 size:hRowBytes];
            [bl copyFromBuffer:hStream sourceOffset:(NSUInteger)(M - 1) * hRowBytes toBuffer:tmpRow destinationOffset:0 size:hRowBytes];
            [bl endEncoding];
            Q4EdgeResult *edgeRes = nil;
            if (lastChunk) {
                id<MTLComputeCommandEncoder> eh = [headCB computeCommandEncoder];
                uint32_t row0 = 0;
                edgeRes = [m->edges encodeOutput:eh hidden:whole(res[0]) tokenCount:1
                                      logitsRows:&row0 count:1 greedyLast:YES error:&err];
                check(edgeRes != nil, "stream head");
                [eh endEncoding];
            }
            [headCB commit];
            [headCB waitUntilCompleted];
            check(headCB.status == MTLCommandBufferStatusCompleted, "headCB");
            ++out->cbs;
            if (lastChunk) {
                memcpy(out->final_residual, tmpRow.contents, hRowBytes);
                memcpy(out->final_logits, edgeRes.logits.contents, SynthVocab * sizeof(float));
                out->greedy_tokens[0] = *(const uint32_t *)edgeRes.greedy.contents;
            }
            cursor += M;
            chunkStart += M;
        }
    }

    for (unsigned l = 0; l < SynthLayers; ++l)
        for (unsigned e = 0; e < SynthExperts; ++e) out->unique_touched_total += touched[l][e];

    /* Follow-up B1 decode steps (proves KV cache, DeltaNet state, PLE history & hot LRU continuity!). */
    uint32_t tok = out->greedy_tokens[0];
    uint64_t decCalls = 0, decCBs = 0;
    for (unsigned step = 0; step < SynthDecodeSteps; ++step) {
        float *noTaps[2] = {NULL, NULL};
        uint32_t nextTok = 0;
        run_legacy_tile(m, cache, wholeLRU, deltaState, sparseCache, res, mid, mixed, block, inject,
                        hcWork, moeWork, deltaWork, verdicts, &tok, 1, cursor, noTaps, 0,
                        YES, NULL, &nextTok, NULL,
                        &decCalls, &out->decode_pread_bytes, &out->decode_demand_fills, &out->decode_ready_hits, &decCBs, NULL);
        out->greedy_tokens[1 + step] = nextTok;
        tok = nextTok;
        ++cursor;
    }

    q4_affine_set_batch_enabled(prevBatch);
}

static void run_arm(synth_model_t *m, NSString *packPath, NSString *splitPath,
                    const uint32_t *prompt, bool wholeLRU, BOOL streaming, uint32_t macroMax,
                    run_result_t *out) {
    q4_bitcache *cache = open_tight_cache(packPath, splitPath, m->device, synth_arm_slots(packPath, splitPath), wholeLRU);
    id<MTLBuffer> deltaState[SynthLayers] = {nil};
    Q4SparseAttentionCache *sparseCache = nil;
    uint32_t sparseCap = 0;
    run_turn(m, cache, wholeLRU, deltaState, &sparseCache, &sparseCap,
             prompt, SynthPromptLen, SynthPromptLen + SynthDecodeSteps + 8,
             streaming, macroMax, out);
    check(q4_bitcache_destroy(cache) == 0, "destroy arm cache");
}

/* One streaming arm with the shared expert as FP32 GEMMs over the whole chunk (GPU, or CPU when cfg has an assist). */
static void run_shared_arm(synth_model_t *m, NSString *packPath, NSString *splitPath,
                           const uint32_t *prompt, bool wholeLRU, uint32_t macroMax,
                           shared_cfg_t *cfg, run_result_t *out) {
    m->shared = cfg;
    run_arm(m, packPath, splitPath, prompt, wholeLRU, YES, macroMax, out);
    m->shared = NULL;
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

/* Helper mirroring decoder.m's @autoreleasepool + __strong NSError * propagation pattern. */
static BOOL encode_sparse_in_pool(Q4SparseAttention *a, Q4SparseAttentionCache *s,
                                  Q4SparseAttentionScratch *sc, id<MTLCommandQueue> q,
                                  uint32_t first, uint32_t tokens,
                                  id<MTLBuffer> inBuf, id<MTLBuffer> outBuf, NSError **error) {
    __strong NSError *localError = nil;
    BOOL ok = YES;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ok = q4_sparse_attn_encode_with_scratch(a, s, sc, cb, enc, first, tokens,
                                                inBuf, 0, outBuf, 0, &localError);
        [enc endEncoding];
        if (ok) {
            [cb commit];
            [cb waitUntilCompleted];
            ok = cb.status == MTLCommandBufferStatusCompleted;
        }
    }
    if (!ok && error) *error = localError;
    return ok;
}

static void test_sparse_scratch_and_error_lifetimes(synth_model_t *m) {
    NSError *err = nil;
    /* Create high-water cache (cap=112) and smaller transient scratch (cap=52). */
    Q4SparseAttentionCache *cache = q4_sparse_attn_cache_create(m->sparse, 112, SynthTileLimit, &err);
    check(cache != nil, "lifetime sparse cache");
    Q4SparseAttentionScratch *smallSc = q4_sparse_attn_scratch_create(m->sparse, 52, 32, &err);
    check(smallSc != nil, "lifetime small scratch");
    id<MTLBuffer> inBuf = [m->device newBufferWithLength:32 * SynthHidden * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> outBuf = [m->device newBufferWithLength:32 * SynthHidden * sizeof(float) options:MTLResourceStorageModeShared];
    memset(inBuf.contents, 0, inBuf.length);

    /* 1) Appending [0..32) then [32..52) into high-water cache (112) with smaller scratch (52) must succeed! */
    check(encode_sparse_in_pool(m->sparse, cache, smallSc, m->queue, 0, 32, inBuf, outBuf, &err),
          err.localizedDescription.UTF8String ?: "smaller scratch chunk 0");
    check(encode_sparse_in_pool(m->sparse, cache, smallSc, m->queue, 32, 20, inBuf, outBuf, &err),
          err.localizedDescription.UTF8String ?: "smaller scratch chunk 1");

    /* 2) Exceeding sc->capacity (first=52, tokens=4 -> end=56 > 52) must fail cleanly across @autoreleasepool
     *    and leave a live, valid NSError (zero NSZombie crash!). */
    err = nil;
    BOOL over = encode_sparse_in_pool(m->sparse, cache, smallSc, m->queue, 52, 4, inBuf, outBuf, &err);
    check(!over && err != nil && err.localizedDescription.length > 0,
          "out-of-range scratch error must survive autoreleasepool drain");

    /* 3) Active speculation on cache: non-zero append with scratch must fail cleanly,
     *    while first==0 sequence restart must clear speculation and succeed! */
    {
        id<MTLCommandBuffer> cb = [m->queue commandBuffer];
        check(q4_sparse_attn_speculation_begin(cache, cb, 4, &err), "begin spec");
        [cb commit];
        [cb waitUntilCompleted];
    }
    err = nil;
    BOOL midSpec = encode_sparse_in_pool(m->sparse, cache, smallSc, m->queue, 52, 4, inBuf, outBuf, &err);
    check(!midSpec && err != nil && err.localizedDescription.length > 0,
          "active speculation mid-sequence with scratch must fail cleanly");
    err = nil;
    check(encode_sparse_in_pool(m->sparse, cache, smallSc, m->queue, 0, 24, inBuf, outBuf, &err),
          err.localizedDescription.UTF8String ?: "first==0 restart must clear stale speculation");

    printf("[sparse_scratch_and_error_lifetimes] PASS (high-water shrink, pool NSError, stale-spec restart)\n");
}

static void test_multiturn_highwatermark(synth_model_t *m, NSString *packPath, NSString *splitPath) {
    /* Directly mirrors dflash2_run --ordered-turns: 6 consecutive turns reusing ONE
     * persistent Q4SparseAttentionCache (high-water capacity), DeltaNet states, and
     * whole-expert LRU bitcache, mixing growing caps, shrinking caps (Turn 2!),
     * short prompts (n <= tileLimit), and sparse-cutoff crossing turns! */
    static const struct { uint32_t promptLen, cap; const char *label; } turns[] = {
        {48,  60, "T0_initial_48"},
        {64,  80, "T1_grow_64"},
        {52,  68, "T2_shrink_52_below_80"},
        { 4,  20, "T3_short_legacy_4"},
        {96, 112, "T4_grow_sparse_96"},
        {50,  66, "T5_shrink_sparse_50_below_112"},
    };
    const unsigned nTurns = (unsigned)(sizeof(turns) / sizeof(turns[0]));

    const size_t mtSlots = synth_arm_slots(packPath, splitPath);
    q4_bitcache *streamCache = open_tight_cache(packPath, splitPath, m->device, mtSlots, true);
    q4_bitcache *legacyCache = open_tight_cache(packPath, splitPath, m->device, mtSlots, true);
    id<MTLBuffer> streamDelta[SynthLayers] = {nil}, legacyDelta[SynthLayers] = {nil};
    Q4SparseAttentionCache *streamSparse = nil, *legacySparse = nil;
    uint32_t streamSparseCap = 0, legacySparseCap = 0;

    run_result_t *rStream = calloc(1, sizeof *rStream);
    run_result_t *rLegacy = calloc(1, sizeof *rLegacy);
    check(rStream && rLegacy, "alloc multiturn results");

    for (unsigned t = 0; t < nTurns; ++t) {
        uint32_t prompt[SynthPromptLen];
        for (uint32_t i = 0; i < turns[t].promptLen; ++i)
            prompt[i] = (i * (31u + t * 17u) + t * 13u + 7u) % (SynthVocab - 1u);

        run_turn(m, streamCache, true, streamDelta, &streamSparse, &streamSparseCap,
                 prompt, turns[t].promptLen, turns[t].cap, YES, SynthPromptLen, rStream);
        run_turn(m, legacyCache, true, legacyDelta, &legacySparse, &legacySparseCap,
                 prompt, turns[t].promptLen, turns[t].cap, NO, SynthTileLimit, rLegacy);

        const float resDiff = max_abs_diff(rLegacy->final_residual, rStream->final_residual, 4 * SynthHidden);
        const float logDiff = max_abs_diff(rLegacy->final_logits, rStream->final_logits, SynthVocab);
        BOOL greedyOK = YES;
        for (unsigned k = 0; k < 1 + SynthDecodeSteps; ++k)
            if (rLegacy->greedy_tokens[k] != rStream->greedy_tokens[k]) greedyOK = NO;

        printf("[multiturn %s] len=%u cap=%u sparse_hwm=%u res_diff=%.2e logits_diff=%.2e greedy=%s\n",
               turns[t].label, turns[t].promptLen, turns[t].cap, streamSparseCap,
               resDiff, logDiff, greedyOK ? "5/5" : "MISMATCH");
        check(resDiff < 1e-4f, "multiturn residual diff < 1e-4");
        check(logDiff < 1e-4f, "multiturn logits diff < 1e-4");
        check(greedyOK, "multiturn greedy 5/5 match");
    }

    free(rStream);
    free(rLegacy);
    check(q4_bitcache_destroy(streamCache) == 0, "destroy multiturn stream cache");
    check(q4_bitcache_destroy(legacyCache) == 0, "destroy multiturn legacy cache");
}

static float result_diff(const run_result_t *a, const run_result_t *b) {
    float d = max_abs_diff(a->final_residual, b->final_residual, 4 * SynthHidden);
    d = fmaxf(d, max_abs_diff(a->final_logits, b->final_logits, SynthVocab));
    d = fmaxf(d, max_abs_diff(a->taps[0], b->taps[0], SynthPromptLen * SynthHidden));
    return fmaxf(d, max_abs_diff(a->taps[1], b->taps[1], SynthPromptLen * SynthHidden));
}

static BOOL same_greedy(const run_result_t *a, const run_result_t *b) {
    for (unsigned i = 0; i < 1 + SynthDecodeSteps; ++i)
        if (a->greedy_tokens[i] != b->greedy_tokens[i]) return NO;
    return YES;
}

/* A hung drain or join must fail the test, not stall it. */
static _Atomic int g_watchdogEpoch;
static void watchdog_arm(unsigned seconds) {
    const int epoch = atomic_fetch_add(&g_watchdogEpoch, 1) + 1;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)seconds * NSEC_PER_SEC),
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        if (atomic_load(&g_watchdogEpoch) == epoch) {
            fprintf(stderr, "stream prefill test: a prefill with a CPU job outstanding did not return\n");
            _exit(3);
        }
    });
}
static void watchdog_disarm(void) { atomic_fetch_add(&g_watchdogEpoch, 1); }

/* The CPU shared expert against the GPU's FP32 form on one layer's decoded weights: 300 rows, more than one block of
 * rows. Errors are relative to the largest output (max) and to the output's rms; the FP64 reference covers three rows. */
static void test_cpu_shared_numerics(synth_model_t *m, Q4P1Gemm *gemm, M1CpuAssist *assist) {
    M1MoE *moe = m->moe[0];
    const q4_layer_model *lm = &m->models[0];
    check(moe_dense_shared_supported(moe), "dense shared expert supported");
    enum { Rows = 300 };
    const uint32_t H = SynthHidden, S = moe_get_shape(moe).shared_intermediate;
    const MTLResourceOptions shared = MTLResourceStorageModeShared;
    id<MTLBuffer> x = [m->device newBufferWithLength:(NSUInteger)Rows * H * sizeof(float) options:shared];
    id<MTLBuffer> w = [m->device newBufferWithLength:moe_dense_shared_weight_bytes(moe) options:shared];
    id<MTLBuffer> work = [m->device newBufferWithLength:moe_dense_shared_workspace_bytes(moe, Rows) options:shared];
    id<MTLBuffer> topk = [m->device newBufferWithLength:(NSUInteger)Rows * sizeof(q4_router_topk) options:shared];
    id<MTLBuffer> gate = [m->device newBufferWithLength:(NSUInteger)Rows * sizeof(float) options:shared];
    id<MTLBuffer> gpuOut = [m->device newBufferWithLength:(NSUInteger)Rows * H * sizeof(float) options:shared];
    id<MTLBuffer> cpuOut = [m->device newBufferWithLength:(NSUInteger)Rows * H * sizeof(float) options:shared];
    check(x && w && work && topk && gate && gpuOut && cpuOut, "numerics buffers");
    float *xp = x.contents;
    uint32_t lcg = 12345u;
    for (size_t i = 0; i < (size_t)Rows * H; ++i) {
        lcg = lcg * 1664525u + 1013904223u;
        xp[i] = (float)(lcg >> 8) / 8388608.0f - 1.0f;
    }
    Q4HCMetal *hcGPU = lm->hc;
    id<MTLCommandBuffer> cb = [m->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    check(moe_encode_shared_decode(moe, enc, lm->moe_resident, w, 0,
                                   ^BOOL(id<MTLComputeCommandEncoder> e, id<MTLBuffer> wb, q4_affine_view v, id<MTLBuffer> o, NSUInteger off) {
                                       return hc_encode_decode_f32(hcGPU, e, wb, v, o, off);
                                   }), "numerics decode");
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    check(moe_encode_router_prefill_dense(moe, enc, lm->moe_resident, x, 0, work, 0, topk, 0, gate, 0, Rows), "numerics router");
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    check(moe_encode_router_and_shared_prefill_dense(moe, &enc, lm->moe_resident, x, 0, w, 0, work, 0, topk, 0, gpuOut, 0, Rows,
                                                     [gemm moeBlockForCommandBuffer:cb]), "numerics gpu shared");
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check(cb.status == MTLCommandBufferStatusCompleted, "numerics command buffer");

    const float *wp = w.contents, *dp = wp + moe_dense_shared_down_offset(moe) / sizeof(float);
    NSMutableData *scratch = [NSMutableData dataWithLength:moe_cpu_shared_scratch_floats(S) * sizeof(float)];
    const moe_cpu_shared_job job = {
        .input = xp, .gate_up = wp, .down = dp, .gate = gate.contents, .output = cpuOut.contents,
        .scratch = scratch.mutableBytes, .tokens = Rows, .hidden = H, .shared = S,
    };
    [assist submit:^{ moe_cpu_shared_expert(&job); }];
    [assist drain];

    const float *g = gpuOut.contents, *c = cpuOut.contents, *gp = gate.contents;
    double maxAbs = 0, maxErr = 0, sumSq = 0, sumErrSq = 0;
    for (size_t i = 0; i < (size_t)Rows * H; ++i) {
        const double err = fabs((double)c[i] - g[i]);
        maxAbs = fmax(maxAbs, fabs(g[i])); maxErr = fmax(maxErr, err);
        sumSq += (double)g[i] * g[i]; sumErrSq += err * err;
    }
    double refMax = 0, refSq = 0, gMax = 0, gSq = 0, cMax = 0, cSq = 0;
    const unsigned refRows[3] = {0, 151, Rows - 1};
    double *act = malloc(S * sizeof(double));
    check(act != NULL, "alloc reference");
    for (unsigned k = 0; k < 3; ++k) {
        const unsigned r = refRows[k];
        for (uint32_t j = 0; j < S; ++j) {
            double dg = 0, du = 0;
            for (uint32_t h = 0; h < H; ++h) {
                dg += (double)wp[(size_t)j * H + h] * xp[(size_t)r * H + h];
                du += (double)wp[(size_t)(S + j) * H + h] * xp[(size_t)r * H + h];
            }
            act[j] = dg / (1.0 + exp(-dg)) * du * gp[r];
        }
        for (uint32_t h = 0; h < H; ++h) {
            double ref = 0;
            for (uint32_t j = 0; j < S; ++j) ref += (double)dp[(size_t)h * S + j] * act[j];
            const double ge = fabs(g[(size_t)r * H + h] - ref), ce = fabs(c[(size_t)r * H + h] - ref);
            refMax = fmax(refMax, fabs(ref)); refSq += ref * ref;
            gMax = fmax(gMax, ge); gSq += ge * ge; cMax = fmax(cMax, ce); cSq += ce * ce;
        }
    }
    free(act);
    const double maxRel = maxErr / maxAbs, rmsRel = sqrt(sumErrSq / sumSq);
    printf("cpu shared expert vs gpu (%d rows): max_rel=%.2e rms_rel=%.2e; vs fp64 (3 rows): gpu max_rel=%.2e rms_rel=%.2e, "
           "cpu max_rel=%.2e rms_rel=%.2e\n", (int)Rows, maxRel, rmsRel, gMax / refMax, sqrt(gSq / refSq),
           cMax / refMax, sqrt(cSq / refSq));
    check(maxRel < 5e-5 && rmsRel < 5e-6, "cpu shared expert within 5e-5 (max) and 5e-6 (rms) of the gpu's");
    check(cMax / refMax < 5e-5, "cpu shared expert within 5e-5 of fp64");
}

#if defined(__aarch64__)
/* Only the first gate/up pair and the last down row are nonzero. Exercise every
 * nibble position, a partial second CPU block, and non-contiguous token IDs. */
static void test_routed_cpu(void) {
    enum { H = 64, N = 257, Plane = H * H / 4, Meta = H * sizeof(__fp16) };
    const q4bp_geometry geom = {
        .hidden = H, .inter = H, .group = 64, .lo_bits = 2,
        .gate_up = {.rows = 2 * H, .cols = H, .scale.offset = 3 * Plane, .bias.offset = 3 * Plane + 2 * Meta},
        .down = {.rows = H, .cols = H, .hi.offset = 2 * Plane, .lo.offset = 2 * Plane,
                 .scale.offset = 3 * Plane + 4 * Meta, .bias.offset = 3 * Plane + 5 * Meta},
    };
    uint8_t hi[3 * Plane + 6 * Meta] = {0}, lo[3 * Plane] = {0};
    for (unsigned i = 0; i < H; ++i) {
        const unsigned code = i % 16;
        hi[i / 4] |= (code >> 2) << (2 * (i % 4));
        lo[i / 4] |= (code & 3) << (2 * (i % 4));
    }
    ((__fp16 *)(hi + geom.gate_up.scale.offset))[0] = 0.25f;
    ((__fp16 *)(hi + geom.gate_up.bias.offset))[1] = 2;
    hi[2 * Plane + (H - 1) * H / 4] = 1;
    lo[2 * Plane + (H - 1) * H / 4] = 1;
    ((__fp16 *)(hi + geom.down.scale.offset))[H - 1] = 0.5f;
    uint32_t tokens[N];
    float weights[N], x[(N + 1) * H] = {0}, out[(N + 1) * H] = {0};
    for (unsigned i = 0; i < N; ++i) {
        tokens[i] = N - i;
        weights[i] = i % 2 ? -0.25f : 0.5f;
        x[tokens[i] * H + i % H] = 1;
        out[tokens[i] * H + H - 1] = 3;
    }
    float *work = malloc(moe_cpu_routed_floats(N, H, H) * sizeof(float));
    float *scratch = malloc(moe_cpu_shared_scratch_floats(H) * sizeof(float));
    check(work && scratch, "CPU routed scratch");
    check(moe_cpu_routed_add(&geom, hi, lo, x, out, tokens, weights, N, work, scratch), "CPU routed gather");
    for (unsigned i = 0; i < N; ++i) {
        const float g = (i % 16) * 0.25f;
        const float expected = 3 + weights[i] * 5 * g / (1 + expf(-g));
        check(fabsf(out[tokens[i] * H + H - 1] - expected) < 1e-5f, "CPU expert weighted scatter");
    }
    check(out[H - 1] == 0, "CPU expert wrote an unrouted token");
    const float bad[] = {65505, -65505, INFINITY, NAN};
    for (unsigned i = 0; i < sizeof(bad) / sizeof(*bad); ++i) {
        x[tokens[N - 1] * H] = bad[i];
        check(!moe_cpu_routed_add(&geom, hi, lo, x, out, tokens, weights, N, work, scratch), "CPU expert FP16 guard");
    }
    free(work);
    free(scratch);
}
#endif

int main(int argc, const char *argv[]) { @autoreleasepool {
    if (argc != 5) die("usage: stream_prefill_test METALLIB CONFIG.json PACK_DIR SPLIT_DIR");
#if defined(__aarch64__)
    test_routed_cpu();
#endif
    NSString *metallibPath = @(argv[1]), *cfgPath = @(argv[2]), *packPath = @(argv[3]), *splitPath = @(argv[4]);
    NSError *err = nil;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    check(dev != nil, "Metal device");
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:metallibPath] error:&err];
    check(lib != nil, err.localizedDescription.UTF8String ?: "metallib");
    NSData *cfgData = [NSData dataWithContentsOfFile:cfgPath options:0 error:&err];
    NSDictionary *cfgRoot = [NSJSONSerialization JSONObjectWithData:cfgData options:0 error:&err];
    NSDictionary *cfg = cfgRoot[@"text_config"];
    check(cfg != nil, "text_config");

    /* Part 1: bitcache enqueue/seal/demote unit test */
    test_bitcache_enqueue_and_demote(packPath, splitPath, dev);

    /* Part 2: 4-layer synthetic multi-token prefill parity & I/O proof */
    synth_model_t model;
    init_model(&model, packPath, cfg, dev, lib);
    Q4P1Gemm *gemm = [[Q4P1Gemm alloc] initWithDevice:dev];
    check(gemm != nil, "MPS matrix multiplication");
    M1CpuAssist *assist = [[M1CpuAssist alloc] initWithDevice:dev label:@"stream prefill test"];
    check(assist != nil, "cpu assist");
    test_cpu_shared_numerics(&model, gemm, assist);

    uint32_t prompt[SynthPromptLen];
    for (uint32_t i = 0; i < SynthPromptLen; ++i) prompt[i] = (i * 37u + 13u) % (SynthVocab - 1u);

    for (int mode = 0; mode < 2; ++mode) {
        const bool wholeLRU = (mode == 1);
        const char *modeName = wholeLRU ? "whole_expert_lru" : "low_only_lru";
        run_result_t *rLegacy = calloc(1, sizeof *rLegacy);
        run_result_t *rPlain  = calloc(1, sizeof *rPlain);
        run_result_t *rSpec   = calloc(1, sizeof *rSpec);
        check(rLegacy && rPlain && rSpec, "alloc results");

        run_arm(&model, packPath, splitPath, prompt, wholeLRU, NO,  SynthTileLimit, rLegacy);
        run_arm(&model, packPath, splitPath, prompt, wholeLRU, YES, SynthPromptLen, rPlain);
        run_arm(&model, packPath, splitPath, prompt, wholeLRU, YES, SynthPromptLen / 2, rSpec);

        const float resDiffPlain = max_abs_diff(rLegacy->final_residual, rPlain->final_residual, 4 * SynthHidden);
        const float resDiffSpec  = max_abs_diff(rLegacy->final_residual, rSpec->final_residual, 4 * SynthHidden);
        const float logDiffPlain = max_abs_diff(rLegacy->final_logits, rPlain->final_logits, SynthVocab);
        const float logDiffSpec  = max_abs_diff(rLegacy->final_logits, rSpec->final_logits, SynthVocab);
        const float tap0DiffPlain = max_abs_diff(rLegacy->taps[0], rPlain->taps[0], SynthPromptLen * SynthHidden);
        const float tap1DiffPlain = max_abs_diff(rLegacy->taps[1], rPlain->taps[1], SynthPromptLen * SynthHidden);
        const float tap0DiffSpec  = max_abs_diff(rLegacy->taps[0], rSpec->taps[0], SynthPromptLen * SynthHidden);
        const float tap1DiffSpec  = max_abs_diff(rLegacy->taps[1], rSpec->taps[1], SynthPromptLen * SynthHidden);
        const float tapMaxDiff = fmaxf(fmaxf(tap0DiffPlain, tap1DiffPlain), fmaxf(tap0DiffSpec, tap1DiffSpec));

        BOOL greedyMatchPlain = YES, greedyMatchSpec = YES;
        for (unsigned i = 0; i < 1 + SynthDecodeSteps; ++i) {
            if (rLegacy->greedy_tokens[i] != rPlain->greedy_tokens[i]) greedyMatchPlain = NO;
            if (rLegacy->greedy_tokens[i] != rSpec->greedy_tokens[i]) greedyMatchSpec = NO;
        }
        const double preadRatio = (double)rLegacy->pread_bytes / (double)rPlain->pread_bytes;
        printf("[%s] unique_touched=%u/128\n", modeName, rPlain->unique_touched_total);
        printf("  Legacy (tile=5):  fills=%llu pread_bytes=%llu cbs=%llu decode_hits=%llu\n",
               (unsigned long long)rLegacy->demand_fills, (unsigned long long)rLegacy->pread_bytes,
               (unsigned long long)rLegacy->cbs, (unsigned long long)rLegacy->decode_ready_hits);
        printf("  Stream (M=96):    fills=%llu pread_bytes=%llu cbs=%llu decode_hits=%llu (%.2fx less pread!)\n",
               (unsigned long long)rPlain->demand_fills, (unsigned long long)rPlain->pread_bytes,
               (unsigned long long)rPlain->cbs, (unsigned long long)rPlain->decode_ready_hits, preadRatio);
        printf("  Stream2 (M=48x2): fills=%llu pread_bytes=%llu cbs=%llu decode_hits=%llu\n",
               (unsigned long long)rSpec->demand_fills, (unsigned long long)rSpec->pread_bytes,
               (unsigned long long)rSpec->cbs, (unsigned long long)rSpec->decode_ready_hits);
        printf("  Parity: res_diff=(%.2e, %.2e) logits_diff=(%.2e, %.2e) taps_diff=%.2e greedy_5tok=(%s, %s)\n",
               resDiffPlain, resDiffSpec, logDiffPlain, logDiffSpec, tapMaxDiff,
               greedyMatchPlain ? "5/5" : "MISMATCH", greedyMatchSpec ? "5/5" : "MISMATCH");

        check(resDiffPlain < 1e-4f && resDiffSpec < 1e-4f, "residual max_abs_diff < 1e-4");
        check(logDiffPlain < 1e-4f && logDiffSpec < 1e-4f, "logits max_abs_diff < 1e-4");
        check(tapMaxDiff < 1e-4f, "taps max_abs_diff < 1e-4");
        check(greedyMatchPlain && greedyMatchSpec, "greedy 5/5 token match (prompt + 4 decode steps)");
        check(rPlain->demand_fills <= rPlain->unique_touched_total, "streaming demand_fills <= 1.0x unique touched experts");
        check(rLegacy->pread_bytes > rPlain->pread_bytes * 3, "streaming reduces pread_bytes by > 3x vs tile-major");
        check(rPlain->cbs < rLegacy->cbs, "streaming uses fewer command buffers than tile-major");

        /* The shared expert as FP32 GEMMs over the whole chunk, on the GPU and on the CPU beside the routed experts. */
        shared_cfg_t gpuCfg = {.gemm = gemm, .failLayer = -1};
        shared_cfg_t cpuCfg = {.assist = assist, .failLayer = -1};
        run_result_t *rGpu = calloc(1, sizeof *rGpu), *rCpu = calloc(1, sizeof *rCpu), *rCpuSpec = calloc(1, sizeof *rCpuSpec);
        check(rGpu && rCpu && rCpuSpec, "alloc shared results");
        run_shared_arm(&model, packPath, splitPath, prompt, wholeLRU, SynthPromptLen, &gpuCfg, rGpu);
        run_shared_arm(&model, packPath, splitPath, prompt, wholeLRU, SynthPromptLen, &cpuCfg, rCpu);
        run_shared_arm(&model, packPath, splitPath, prompt, wholeLRU, SynthPromptLen / 2, &cpuCfg, rCpuSpec);
        const float gpuVsLegacy = result_diff(rLegacy, rGpu);
        const float cpuVsGpu = result_diff(rGpu, rCpu), cpuSpecVsGpu = result_diff(rGpu, rCpuSpec);
        const float cpuVsLegacy = result_diff(rLegacy, rCpu), cpuSpecVsLegacy = result_diff(rLegacy, rCpuSpec);
        const uint32_t cpuJobs = atomic_load(&cpuCfg.jobsDone);
        printf("  Shared expert dense on GPU (M=96) vs legacy: diff=%.2e greedy_5tok=%s\n", gpuVsLegacy,
               same_greedy(rLegacy, rGpu) ? "5/5" : "MISMATCH");
        printf("  Shared expert on CPU (M=96, M=48x2): vs GPU dense diff=(%.2e, %.2e) vs legacy diff=(%.2e, %.2e) "
               "greedy_5tok=(%s, %s) cpu_jobs=%u\n", cpuVsGpu, cpuSpecVsGpu, cpuVsLegacy, cpuSpecVsLegacy,
               same_greedy(rGpu, rCpu) ? "5/5" : "MISMATCH", same_greedy(rGpu, rCpuSpec) ? "5/5" : "MISMATCH", cpuJobs);
        check(gpuVsLegacy < 1e-4f && cpuVsGpu < 1e-4f && cpuSpecVsGpu < 1e-4f &&
              cpuVsLegacy < 1e-4f && cpuSpecVsLegacy < 1e-4f, "cpu shared expert prefill within 1e-4 of the gpu's");
        check(same_greedy(rLegacy, rGpu) && same_greedy(rGpu, rCpu) && same_greedy(rGpu, rCpuSpec), "cpu shared greedy 5/5 token match");
        check(cpuJobs == SynthLayers * 3, "one cpu job per layer and chunk");

        /* A prefill that fails with the layer's CPU job outstanding: before any routed batch is encoded, and after the
         * last one, whose command buffer then waits on the job. The error returns once the helper is drained, and
         * the helper still serves the next prefill. */
        for (int after = 0; after < 2 && !wholeLRU; ++after) {
            shared_cfg_t failCfg = {.assist = assist, .failLayer = 2, .failAfterLastBatch = after, .hold = dispatch_semaphore_create(0)};
            run_result_t *rFail = calloc(1, sizeof *rFail), *rAgain = calloc(1, sizeof *rAgain);
            check(rFail && rAgain, "alloc failure results");
            watchdog_arm(30);
            run_shared_arm(&model, packPath, splitPath, prompt, wholeLRU, SynthPromptLen, &failCfg, rFail);
            watchdog_disarm();
            printf("  Injected failure %s: error=\"%s\" drain=%.0f ms, cpu jobs finished %u -> %u\n",
                   after ? "after the last batch" : "before the first batch", rFail->error ? rFail->error : "(none)",
                   rFail->drain_ms, rFail->jobs_done_at_error, rFail->jobs_done_after_drain);
            check(rFail->error != NULL, "the injected failure returns its error");
            check(rFail->jobs_done_after_drain - rFail->jobs_done_at_error == 2, "the drain waited for the held job and the shared expert job");
            check(rFail->drain_ms >= 100.0, "the drain blocked until the held job finished");
            shared_cfg_t againCfg = {.assist = assist, .failLayer = -1};
            run_shared_arm(&model, packPath, splitPath, prompt, wholeLRU, SynthPromptLen, &againCfg, rAgain);
            check(result_diff(rCpu, rAgain) < 1e-6f && same_greedy(rCpu, rAgain), "the helper serves the prefill after a failed one");
            free(rFail); free(rAgain);
        }
        free(rGpu); free(rCpu); free(rCpuSpec);
        free(rLegacy); free(rPlain); free(rSpec);
    }

    /* Part 3: multi-turn high-water-mark capacity shrink/grow & legacy mix parity */
    test_multiturn_highwatermark(&model, packPath, splitPath);

    /* Part 4: sparse scratch bounds & @autoreleasepool NSError lifetime checks */
    test_sparse_scratch_and_error_lifetimes(&model);

    packfmt_close(model.pack);
    printf("ALL STREAM PREFILL PARITY & IO CHECKS PASSED\n");
    return 0;
} }
