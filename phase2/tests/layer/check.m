/* Integrated one-layer witness. Only source layer-entry states and IDs are fed to Metal.
 * Goldens are opened for comparison after the command buffer completes. */
#include "../../../src/engram.h"
#import "../../../src/layer.h"
#include "../../diff/fixture.h"
#import <Metal/Metal.h>
#include <math.h>
#include <unistd.h>
#define CHECK(x)                                                                                             \
    do {                                                                                                     \
        if (!(x)) {                                                                                          \
            fprintf(stderr, "line %d: %s\n", __LINE__, #x);                                                  \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)
static fixture *openf(NSString *dir) {
    fixture *f = NULL;
    char error[512];
    if (fixture_open(dir.fileSystemRepresentation, &f, error, sizeof(error))) {
        fprintf(stderr, "%s: %s\n", dir.fileSystemRepresentation, error);
        exit(1);
    }
    return f;
}
static fixture_tensor_view tensor(fixture *f, NSString *name) {
    fixture_tensor_view v;
    if (fixture_tensor(f, name.UTF8String, &v)) {
        fprintf(stderr, "missing %s\n", name.UTF8String);
        exit(1);
    }
    return v;
}
static q4_affine_view affine(fixture *f, NSString *name) {
    fixture_tensor_view q = tensor(f, [name stringByAppendingString:@".q"]),
                        s = tensor(f, [name stringByAppendingString:@".scale"]),
                        b = tensor(f, [name stringByAppendingString:@".bias"]);
    uint32_t cols = (uint32_t)s.tensor.shape[1] * Q4_GROUP_SIZE;
    CHECK(cols && q.tensor.rank == 2 && s.tensor.shape[0] == q.tensor.shape[0]);
    return (q4_affine_view){(uint32_t)q.tensor.shape[0],
                            cols,
                            (uint32_t)(8 * q.tensor.shape[1] / cols),
                            Q4_GROUP_SIZE,
                            q.tensor.range,
                            s.tensor.range,
                            b.tensor.range};
}
static NSString *key(NSString *a, NSString *b) { return [a stringByAppendingFormat:@".%@", b]; }
static NSDictionary *jsonFile(NSString *path) {
    NSError *er = nil;
    NSData *d = [NSData dataWithContentsOfFile:path];
    CHECK(d);
    id j = [NSJSONSerialization JSONObjectWithData:d options:0 error:&er];
    CHECK(j && !er);
    return j;
}
static float bf16(uint16_t x) {
    uint32_t word = (uint32_t)x << 16;
    float f;
    memcpy(&f, &word, 4);
    return f;
}
static void runLayer(id<MTLDevice> device, id<MTLLibrary> lib, id<MTLCommandQueue> queue, unsigned layer,
                     NSDictionary *config) {
    NSString *dirname = [NSString stringWithFormat:@"L%02u", layer];
    NSString *dir = [@"phase2/fixtures/" stringByAppendingString:dirname];
    fixture *f = openf(dir);
    NSDictionary *index = jsonFile([dir stringByAppendingPathComponent:@"index.json"]);
    NSString *prefix = [NSString stringWithFormat:@"layers.%u", layer];
    fixture_tensor_view tokens = tensor(f, @"in.input_ids"), entry = tensor(f, @"in.hidden");
    uint32_t T = (uint32_t)tokens.tensor.shape[0], H = [config[@"hidden_size"] unsignedIntValue],
             hc = [config[@"hc_count"] unsignedIntValue];
    CHECK(hc == Q4_HC_STREAMS && entry.tensor.dtype == Q4_DTYPE_BF16 && entry.tensor.shape[0] == T &&
          entry.tensor.shape[1] == H * hc);
    __attribute__((objc_precise_lifetime)) NSMutableArray *buffers = [NSMutableArray array];
    id<MTLBuffer> (^buf)(NSUInteger) = ^id<MTLBuffer>(NSUInteger bytes) {
        CHECK(bytes);
        id<MTLBuffer> v = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        CHECK(v);
        [buffers addObject:v];
        return v;
    };
    /* fixture_open maps the immutable payload; page-round its length for Metal's no-copy ABI.
     * Only index-validated byte ranges are used, and the mapping outlives every command. */
    NSUInteger len = [index[@"payload"][@"bytes"] unsignedIntegerValue], page = (NSUInteger)getpagesize();
    void *base = (void *)((const uint8_t *)tokens.data - tokens.tensor.range.offset);
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> w =
        [device newBufferWithBytesNoCopy:base
                                  length:(len + page - 1) / page * page
                                 options:MTLResourceStorageModeShared
                             deallocator:^(void *address, NSUInteger bytes) {
                               (void)address;
                               (void)bytes;
                               fixture_close(f);
                             }];
    CHECK(w);
    q4_affine_view (^av)(NSString *) = ^q4_affine_view(NSString *name) {
      return affine(f, key(prefix, name));
    };
    fixture_tensor_view (^tv)(NSString *) = ^fixture_tensor_view(NSString *name) {
      return tensor(f, key(prefix, name));
    };
    hc_weight (^aw)(NSString *) = ^hc_weight(NSString *name) {
      return (hc_weight){w, {.affine = av(name)}};
    };
    hc_weight (^rw)(NSString *) = ^hc_weight(NSString *name) {
      return (hc_weight){w, {.raw = tv(name).tensor}};
    };
    hc_mix_weights (^mx)(NSString *) = ^hc_mix_weights(NSString *name) {
      return (hc_mix_weights){
          rw(key(name, @"hc_norm.weight")), aw(key(name, @"input_mix_weight_down.weight")),
          aw(key(name, @"input_mix_weight_up.weight")), aw(key(name, @"block_inject_weight.weight")),
          [config[@"hc_lowrank"] unsignedIntValue]};
    };
    hc_tile tile = {T, H, [config[@"rms_norm_eps"] floatValue]};
    hc_mix_weights mix1 = mx(@"attn_hyper_connection"), mix2 = mx(@"mlp_hyper_connection");
    NSError *er = nil;
    Q4HCMetal *h = [[Q4HCMetal alloc] initWithDevice:device library:lib error:&er];
    CHECK(h && !er);
    [buffers addObject:h];
    NSUInteger stream = (NSUInteger)T * hc * H * 4;
    id<MTLBuffer> a = buf(stream), mid = buf(stream), out = buf(stream), mix = buf(stream / hc),
                  block = buf(stream / hc), inj = buf(T * hc * 4),
                  hws = buf(hc_mix_workspace_bytes(tile, mix1.rank));
    float *init = a.contents;
    for (NSUInteger i = 0; i < stream / 4; i++)
        init[i] = bf16(((const uint16_t *)entry.data)[i]);
    id<MTLCommandBuffer> cb = queue.commandBuffer;
    q4_layer_model model = {.hc = h, .attn_mix = mix1, .mlp_mix = mix2, .moe_resident = w, .expert_slab = w};
    q4_layer_frame frame = {.mid = mid, .mixed = mix, .block = block, .inject = inj, .hc_work = hws};
    hc_ple_weights pw;
    q4_deltanet_weights dw;
    if ([index[@"components"] containsObject:@"ple"]) {
        NSString *stem = @"ple.ple_embedding";
        fixture_tensor_view available = tv(key(stem, @"ngram_embedding.rows.ids"));
        engram_hash_spec hash = {
            [config[@"ngram_size"] unsignedIntValue],       [config[@"heads_per_ngram"] unsignedIntValue],
            [config[@"eos_token_id"] longLongValue],        tv(key(stem, @"layer_multipliers")).data,
            tv(key(stem, @"ngram_heads_vocab_sizes")).data, tv(key(stem, @"ngram_heads_offsets")).data};
        unsigned heads = (hash.ngram_size - 1) * hash.heads_per_ngram;
        CHECK(heads && heads <= 64);
        NSMutableData *hashed = [NSMutableData dataWithLength:T * heads * sizeof(int64_t)];
        id<MTLBuffer> idx = buf(T * heads * 4);
        CHECK(!engram_hash_rows(&hash, tokens.data, T, NULL, 0, NULL, hashed.mutableBytes));
        CHECK(!engram_sparse_indices(hashed.bytes, T * heads, available.data,
                                     (uint32_t)available.tensor.shape[0], idx.contents));
        pw = (hc_ple_weights){aw(key(stem, @"ngram_embedding.rows")),
                              aw(@"ple.key_proj.weight"),
                              aw(@"ple.value_proj.weight"),
                              rw(@"ple.norm_key.weight"),
                              rw(@"ple.norm_query.weight"),
                              rw(@"ple.norm_conv.weight"),
                              rw(@"ple.conv1d.weight"),
                              heads,
                              H / heads,
                              [config[@"ple_conv_kernel_size"] unsignedIntValue],
                              hash.ngram_size};
        model.ple = &pw;
        frame.ple_work = buf(hc_ple_workspace_bytes(tile, &pw));
        frame.ple_io = (hc_ple_io){.indices = {idx, 0}, .hidden_out = {out, 0}};
    }
    if ([index[@"components"] containsObject:@"linear_attn"]) {
        q4_deltanet_matrix (^dm)(NSString *) = ^q4_deltanet_matrix(NSString *k) {
          return (q4_deltanet_matrix){w, av(key(@"linear_attn", k))};
        };
        q4_deltanet_raw (^dr)(NSString *) = ^q4_deltanet_raw(NSString *k) {
          return (q4_deltanet_raw){w, tv(key(@"linear_attn", k)).tensor};
        };
        dw = (q4_deltanet_weights){dm(@"in_proj_qkv.weight"),
                                   dm(@"in_proj_z.weight"),
                                   dm(@"in_proj_b.weight"),
                                   dm(@"in_proj_a.weight"),
                                   dm(@"out_proj.weight"),
                                   dr(@"conv1d.weight"),
                                   dr(@"A_log"),
                                   dr(@"dt_bias"),
                                   dr(@"norm.weight")};
#define U(k) [config[@k] unsignedIntValue]
        q4_deltanet_shape shape = {H,
                                   U("linear_num_key_heads"),
                                   U("linear_num_value_heads"),
                                   U("linear_key_head_dim"),
                                   U("linear_value_head_dim"),
                                   U("linear_conv_kernel_dim"),
                                   tile.epsilon};
        Q4DeltaNet *dn = [[Q4DeltaNet alloc] initWithDevice:device library:lib shape:shape error:&er];
        CHECK(dn && !er);
        id<MTLBuffer> st = buf(dn.stateBytes);
        memset(st.contents, 0, st.length);
        model.delta = dn;
        model.delta_weights = &dw;
        [buffers addObject:dn];
        frame.delta_state = st;
        frame.delta_work = buf([dn workspaceBytesForTokens:T]);
    } else {
        q4_sparse_attn_weights sw = {av(@"self_attn.q_proj.weight"),
                                     av(@"self_attn.k_proj.weight"),
                                     av(@"self_attn.v_proj.weight"),
                                     av(@"self_attn.o_proj.weight"),
                                     av(@"self_attn.indexer.index_qk_proj.weight"),
                                     tv(@"self_attn.q_norm.weight").tensor,
                                     tv(@"self_attn.k_norm.weight").tensor,
                                     tv(@"self_attn.indexer.q_layernorm.weight").tensor,
                                     tv(@"self_attn.indexer.k_layernorm.weight").tensor};
        NSDictionary *rope = config[@"rope_parameters"];
        uint32_t dim = U("head_dim");
        q4_sparse_attn_config sc = {H,
                                    U("num_attention_heads"),
                                    U("num_key_value_heads"),
                                    dim,
                                    U("indexer_n_heads"),
                                    U("indexer_head_dim"),
                                    (uint32_t)(dim * [rope[@"partial_rotary_factor"] floatValue]),
                                    U("indexer_compress_ratio"),
                                    U("indexer_budget"),
                                    tile.epsilon,
                                    [rope[@"rope_theta"] floatValue]};
        Q4SparseAttention *sa = q4_sparse_attn_create(device, lib, w, sc, sw, &er);
        CHECK(sa && !er);
        Q4SparseAttentionCache *cache = q4_sparse_attn_cache_create(sa, T, T, &er);
        CHECK(cache && !er);
        model.sparse = sa;
        frame.sparse_cache = cache;
        [buffers addObject:sa];
        [buffers addObject:cache];
    }
    moe_resident_views mv = {av(@"mlp.gate.weight"), av(@"mlp.shared_expert.gate_proj.weight"),
                             av(@"mlp.shared_expert.up_proj.weight"),
                             av(@"mlp.shared_expert.down_proj.weight"), av(@"mlp.shared_expert_gate.weight")};
    M1MoE *moe = moe_create(device, lib, &mv, U("moe_intermediate_size"), &er);
    CHECK(moe && !er);
    moe_shape ms = moe_get_shape(moe);
    id<MTLBuffer> table = buf(ms.experts * sizeof(moe_expert_view));
    moe_expert_view *ev = table.contents;
    memset(ev, 0, table.length);
    for (NSNumber *ex in index[@"moe"][@"native_union"]) {
        uint32_t i = ex.unsignedIntValue;
        CHECK(i < ms.experts);
        NSString *e = [@"experts." stringByAppendingString:ex.stringValue];
        ev[i] = (moe_expert_view){av(key(e, @"gate_up")), av(key(e, @"down"))};
        CHECK(moe_validate_expert(moe, &ev[i], w.length));
    }
    moe_workspace plan;
    CHECK(moe_workspace_layout(moe, T, &plan));
    id<MTLBuffer> work = buf(plan.bytes);
    model.moe = moe;
    model.expert_table = table;
    frame.moe_work = work;
    [buffers addObject:moe];
    hc_slice src = {a, 0}, dst = {out, 0};
    BOOL encoded = q4_layer_encode(cb, &model, &frame, tile, 0, src, dst, &er);
    if (!encoded)
        NSLog(@"Layer %u: %@", layer, er);
    CHECK(encoded);
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error)
        NSLog(@"%@", cb.error);
    CHECK(cb.status == MTLCommandBufferStatusCompleted);
    fixture *oracle = openf([@"phase2/oracle/results/" stringByAppendingString:dirname]);
    fixture_tensor_view target = tensor(oracle, @"layer.out"), ids = tensor(oracle, @"moe.router.out.2"),
                        gold = tensor(f, @"ref.hidden");
    CHECK(target.tensor.range.bytes == stream && gold.tensor.range.bytes == stream / 2 &&
          ids.tensor.dtype == Q4_DTYPE_I64);
    q4_router_topk *picks = (void *)((char *)work.contents + plan.topk);
    for (uint32_t t = 0; t < T; t++) {
        CHECK(!((uint32_t *)((char *)work.contents + plan.missing))[t]);
        for (int j = 0; j < Q4_ROUTER_K; j++) {
            int found = 0;
            for (int k = 0; k < Q4_ROUTER_K; k++)
                found += picks[t].ids[k] == ((const int64_t *)ids.data)[t * Q4_ROUTER_K + j];
            CHECK(found == 1);
        }
    }
    double diff = 0, rs = 0, gb = 0, br = 0, max = 0;
    for (NSUInteger i = 0; i < stream / 4; i++) {
        double got = ((float *)out.contents)[i], expected = ((const float *)target.data)[i],
               src = bf16(((const uint16_t *)gold.data)[i]);
        CHECK(isfinite(got));
        double e = got - expected;
        diff += e * e;
        rs += expected * expected;
        gb += (got - src) * (got - src);
        br += src * src;
        max = fmax(max, fabs(e));
    }
    printf("L%02u packed_rel_l2=%.9g max_abs=%.9g bf16_rel_l2=%.8g top8_sets=%u/%u\n", layer, sqrt(diff / rs),
           max, sqrt(gb / br), T, T);
    CHECK(sqrt(diff / rs) < 2e-4 && max < 0.001);
    fixture_close(oracle);
}
int main(int argc, char **argv) {
    @autoreleasepool {
        CHECK(argc == 2);
        id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
        NSError *e = nil;
        id<MTLLibrary> lib = [gpu newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&e];
        CHECK(lib && !e);
        id<MTLCommandQueue> q = [gpu newCommandQueue];
        NSDictionary *cfg = jsonFile(@"phase2/fixtures/common/config.json")[@"text_config"];
        for (unsigned i = 0; i < 4; i++)
            @autoreleasepool {
                runLayer(gpu, lib, q, i, cfg);
            }
        return 0;
    }
}
