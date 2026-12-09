#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#import "../../../src/kernels/affine.h"
#import "../../../src/kernels/deltanet.h"
#import "../../../src/kernels/sparse_attn.h"
#import "../../../src/kernels/hc_engram.h"
#import "../../../src/runtime/edges.h"

static int g_checks = 0, g_failures = 0;
#define CHECK(cond, fmt, ...) do { \
    ++g_checks; \
    if (!(cond)) { \
        ++g_failures; \
        fprintf(stderr, "FAIL: " fmt "\n", ##__VA_ARGS__); \
    } \
} while (0)

static uint32_t xorshift(uint32_t *s) { uint32_t x = *s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; return *s = x; }
static uint16_t f32_to_f16(float f) { __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static uint16_t f32_to_bf16(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }
static int cmp_double(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static void fill_f32(float *p, uint64_t n, uint32_t seed, float amp) {
    uint32_t rng = seed ? seed : 1u;
    for (uint64_t i = 0; i < n; ++i)
        p[i] = ((float)(xorshift(&rng) & 65535u) / 32768.0f - 1.0f) * amp;
}

static q4_affine_view append_affine(NSMutableData *blob, uint32_t rows, uint32_t cols, uint32_t bits,
                                    uint32_t qMisalign, uint32_t seed) {
    const uint64_t elems = (uint64_t)rows * cols;
    const uint64_t groups = elems / Q4_GROUP_SIZE;
    const uint64_t qBytes = elems / 8 * bits;
    const uint64_t sBytes = groups * 2;
    uint64_t cur = blob.length;
    uint64_t qOff = ((cur + 255) & ~(uint64_t)255) + qMisalign;
    uint64_t sOff = (qOff + qBytes + 255) & ~(uint64_t)255;
    uint64_t bOff = (sOff + sBytes + 255) & ~(uint64_t)255;
    uint64_t end = (bOff + sBytes + 255) & ~(uint64_t)255;
    [blob setLength:(NSUInteger)end];
    uint8_t *base = (uint8_t *)blob.mutableBytes;
    uint32_t rng = seed ? seed : 0x12345678u;
    for (uint64_t i = 0; i < qBytes; ++i) base[qOff + i] = (uint8_t)(xorshift(&rng) & 0xffu);
    uint16_t *sp = (uint16_t *)(base + sOff), *bp = (uint16_t *)(base + bOff);
    const float mid = bits == 8 ? -128.0f : -8.0f;
    const float scBase = bits == 8 ? 0.002f : 0.03f;
    for (uint64_t g = 0; g < groups; ++g) {
        float sc = scBase + (float)(xorshift(&rng) & 1023u) * (bits == 8 ? 1e-5f : 1e-4f);
        float bi = mid * sc + ((float)(xorshift(&rng) & 255u) - 128.0f) * 1e-4f;
        sp[g] = f32_to_f16(sc);
        bp[g] = f32_to_f16(bi);
    }
    return (q4_affine_view){
        .q = {qOff, qBytes}, .scale = {sOff, sBytes}, .bias = {bOff, sBytes},
        .rows = rows, .cols = cols, .bits = bits, .group = Q4_GROUP_SIZE,
    };
}

static q4_tensor_view append_bf16_1d(NSMutableData *blob, uint32_t dim, uint32_t seed, float amp) {
    uint64_t off = (blob.length + 255) & ~(uint64_t)255;
    uint64_t bytes = (uint64_t)dim * 2;
    [blob setLength:(NSUInteger)((off + bytes + 255) & ~(uint64_t)255)];
    uint16_t *dst = (uint16_t *)((uint8_t *)blob.mutableBytes + off);
    uint32_t rng = seed ? seed : 0x777u;
    for (uint32_t i = 0; i < dim; ++i)
        dst[i] = f32_to_bf16(((float)(xorshift(&rng) & 65535u) / 32768.0f - 1.0f) * amp);
    return (q4_tensor_view){
        .range = {off, bytes}, .dtype = Q4_DTYPE_BF16, .rank = 1,
        .shape = {dim, 0, 0, 0}, .strides = {2, 0, 0, 0},
    };
}

static q4_tensor_view append_bf16_3d(NSMutableData *blob, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t seed, float amp) {
    uint64_t off = (blob.length + 255) & ~(uint64_t)255;
    uint64_t n = (uint64_t)d0 * d1 * d2;
    uint64_t bytes = n * 2;
    [blob setLength:(NSUInteger)((off + bytes + 255) & ~(uint64_t)255)];
    uint16_t *dst = (uint16_t *)((uint8_t *)blob.mutableBytes + off);
    uint32_t rng = seed ? seed : 0x888u;
    for (uint64_t i = 0; i < n; ++i)
        dst[i] = f32_to_bf16(((float)(xorshift(&rng) & 65535u) / 32768.0f - 1.0f) * amp);
    return (q4_tensor_view){
        .range = {off, bytes}, .dtype = Q4_DTYPE_BF16, .rank = 3,
        .shape = {d0, d1, d2, 0}, .strides = {d1 * d2 * 2, d2 * 2, 2, 0},
    };
}

static double rel_l2(const float *ref, const float *got, uint64_t n, double *maxAbsOut) {
    double num = 0, den = 0, ma = 0;
    for (uint64_t i = 0; i < n; ++i) {
        if (!isfinite(ref[i]) || !isfinite(got[i])) {
            if (maxAbsOut) *maxAbsOut = INFINITY;
            return INFINITY;
        }
        double d = (double)got[i] - (double)ref[i];
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
        if (fabs(d) > ma) ma = fabs(d);
    }
    if (maxAbsOut) *maxAbsOut = ma;
    return den > 0 ? sqrt(num / den) : sqrt(num);
}

static uint32_t argmax_f32(const float *p, uint32_t n) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; ++i) if (p[i] > p[best]) best = i;
    return best;
}

static double run_timed(id<MTLCommandQueue> q, uint32_t reps, void (^encodeOne)(id<MTLComputeCommandEncoder>)) {
    double samples[7];
    for (int iter = 0; iter < 10; ++iter) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t r = 0; r < reps; ++r) encodeOne(enc);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String);
                exit(1);
            }
            if (iter >= 3) samples[iter - 3] = (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / (double)reps;
        }
    }
    qsort(samples, 7, sizeof(double), cmp_double);
    return samples[3];
}

typedef struct { const char *name; uint32_t rows, cols, count_per_tile, reps; } Shape;
static const Shape kShapes[] = {
    {"lm_head",          248320, 2048,  1,  1},
    {"delta_qkv/q_gate",   8192, 2048, 40, 10},
    {"delta_z",            4096, 2048, 30, 10},
    {"delta_out/sa_o",     2048, 4096, 40, 10},
    {"sa_kv/idx_q",         512, 2048, 30, 20},
    {"sa_idx_k",            128, 2048, 10, 40},
    {"delta_beta_alpha",     32, 2048, 60, 40},
    {"hc_down",             256, 8192, 81, 20},
    {"hc_up",              8192,  256, 81, 20},
    {"hc_inject",             4, 8192, 80, 40},
};

static void test_parity(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib) {
    NSError *err = nil;
    id<MTLComputePipelineState> pBase = q4_affine_pipeline(dev, lib, &err);
    id<MTLComputePipelineState> pBatch = q4_affine_batch_pipeline(dev, lib, &err);
    id<MTLComputePipelineState> pB1 = q4_affine_b1_pipeline(dev, lib, &err);
    CHECK(pBase && pBatch && pB1, "affine pipelines created");

    const uint32_t edgeShapes[][3] = {
        {1, 64, 0}, {3, 128, 1}, {4, 8192, 0}, {7, 2048, 3}, {16, 1024, 1},
        {17, 512, 0}, {32, 2048, 5}, {33, 256, 0}, {65, 2048, 1}, {128, 2048, 0},
        {131, 1024, 3}, {256, 8192, 0}, {512, 2048, 0}, {515, 2048, 7},
        {1025, 1024, 1}, {2048, 4096, 0}, {4096, 2048, 0}, {8192, 256, 0}, {8192, 2048, 0},
    };
    const uint32_t batches[] = {1, 2, 3, 4, 5, 6, 7, 8, 12};
    double worstRel = 0;
    for (size_t si = 0; si < sizeof(edgeShapes) / sizeof(edgeShapes[0]); ++si) {
        const uint32_t R = edgeShapes[si][0], K = edgeShapes[si][1], mis = edgeShapes[si][2];
        NSMutableData *blob = [NSMutableData data];
        q4_affine_view v = append_affine(blob, R, K, 8, mis, 0x100u + (uint32_t)si);
        id<MTLBuffer> wBuf = [dev newBufferWithBytes:blob.bytes length:blob.length options:MTLResourceStorageModeShared];
        const uint32_t maxB = 12;
        const NSUInteger xOff = (mis & 1) ? 4 : 0, yOff = (mis & 2) ? 4 : 0;
        id<MTLBuffer> xBuf = [dev newBufferWithLength:xOff + (NSUInteger)maxB * K * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> yRef = [dev newBufferWithLength:yOff + (NSUInteger)maxB * R * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> yGot = [dev newBufferWithLength:yOff + (NSUInteger)maxB * R * sizeof(float) options:MTLResourceStorageModeShared];
        fill_f32((float *)((uint8_t *)xBuf.contents + xOff), (uint64_t)maxB * K, 0x900u + (uint32_t)si, 0.5f);

        for (size_t bi = 0; bi < sizeof(batches) / sizeof(batches[0]); ++bi) {
            const uint32_t B = batches[bi];
            memset(yRef.contents, 0, yRef.length);
            memset(yGot.contents, 0, yGot.length);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            CHECK(q4_affine_encode(enc, pBase, wBuf, v, xBuf, xOff, yRef, yOff, B, Q4_DTYPE_F32, Q4_DTYPE_F32), "ref");
            CHECK(q4_affine_encode_batched(enc, pBase, pBatch, wBuf, v, xBuf, xOff, yGot, yOff, B, Q4_DTYPE_F32, Q4_DTYPE_F32), "batched");
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ma = 0, rl = rel_l2((const float *)((uint8_t *)yRef.contents + yOff),
                                       (const float *)((uint8_t *)yGot.contents + yOff), (uint64_t)B * R, &ma);
            if (rl > worstRel) worstRel = rl;
            CHECK(rl < 1e-6, "Q8 parity R=%u K=%u mis=%u B=%u rel_l2=%.2e", R, K, mis, B, rl);
        }
    }
    printf("q8_affine: 19 shapes x 9 batches (B=1..8,12) worst_rel_l2=%.2e\n", worstRel);

    // Q8 lm_head + edges argmax + tail_mma + df2_head_mma_q8
    {
        const uint32_t R = 248320, K = 2048, B = 5;
        NSMutableData *blob = [NSMutableData data];
        q4_affine_view v = append_affine(blob, R, K, 8, 0, 0xCAFEu);
        id<MTLBuffer> wBuf = [dev newBufferWithBytes:blob.bytes length:blob.length options:MTLResourceStorageModeShared];
        id<MTLBuffer> xBuf = [dev newBufferWithLength:(NSUInteger)B * K * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> yRef = [dev newBufferWithLength:(NSUInteger)B * R * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> yGot = [dev newBufferWithLength:(NSUInteger)B * R * sizeof(float) options:MTLResourceStorageModeShared];
        fill_f32((float *)xBuf.contents, (uint64_t)B * K, 0xBEEFu, 0.5f);
        id<MTLComputePipelineState> pTail = q4_affine_tail_mma_pipeline(dev, lib, v);
        id<MTLFunction> fArgP = [lib newFunctionWithName:@"edges_argmax_partial"];
        id<MTLFunction> fArgF = [lib newFunctionWithName:@"edges_argmax_finish"];
        id<MTLComputePipelineState> pArgP = [dev newComputePipelineStateWithFunction:fArgP error:&err];
        id<MTLComputePipelineState> pArgF = [dev newComputePipelineStateWithFunction:fArgF error:&err];
        CHECK(pTail && pArgP && pArgF, "tail_mma and edges argmax pipelines");
        const uint32_t groups = 128;
        id<MTLBuffer> part = [dev newBufferWithLength:(NSUInteger)B * groups * 8 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> idsBuf = [dev newBufferWithLength:(NSUInteger)B * 4 options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            q4_affine_encode(e, pBase, wBuf, v, xBuf, 0, yRef, 0, B, Q4_DTYPE_F32, Q4_DTYPE_F32);
            CHECK(q4_affine_encode_tail_mma_f32(e, pTail, wBuf, v, xBuf, 0, yGot, 0, B), "lm_head tail_mma");
            [e setComputePipelineState:pArgP];
            [e setBuffer:yGot offset:0 atIndex:0]; [e setBuffer:part offset:0 atIndex:1];
            [e setBytes:&R length:4 atIndex:2]; [e setBytes:&groups length:4 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(groups, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [e setComputePipelineState:pArgF];
            [e setBuffer:part offset:0 atIndex:0]; [e setBuffer:idsBuf offset:0 atIndex:1];
            [e setBytes:&groups length:4 atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        double ma = 0, rl = rel_l2((const float *)yRef.contents, (const float *)yGot.contents, (uint64_t)B * R, &ma);
        CHECK(rl < 1e-6, "lm_head tail_mma rel_l2=%.2e", rl);
        const uint32_t *gpuIds = (const uint32_t *)idsBuf.contents;
        for (uint32_t t = 0; t < B; ++t) {
            const uint32_t refId = argmax_f32((const float *)yRef.contents + (size_t)t * R, R);
            CHECK(gpuIds[t] == refId, "edges greedy id t=%u got=%u ref=%u", t, gpuIds[t], refId);
        }
        printf("edges_q8_lm_head: tail_mma rel_l2=%.2e greedy_argmax=5/5\n", rl);
    }

    // DeltaNet, SparseAttn, HC+FinalMix
    const uint32_t B = 5;
    {
        const q4_deltanet_shape s = {.hidden = 2048, .key_heads = 16, .value_heads = 32,
                                     .key_dim = 128, .value_dim = 128, .conv_width = 4, .rms_epsilon = 1e-6f};
        Q4DeltaNet *dn = [[Q4DeltaNet alloc] initWithDevice:dev library:lib shape:s error:&err];
        NSMutableData *blob = [NSMutableData data];
        q4_deltanet_weights w = {
            .qkv = {nil, append_affine(blob, 8192, 2048, 8, 0, 1)}, .z = {nil, append_affine(blob, 4096, 2048, 8, 0, 2)},
            .beta = {nil, append_affine(blob, 32, 2048, 8, 0, 3)}, .alpha = {nil, append_affine(blob, 32, 2048, 8, 0, 4)},
            .out = {nil, append_affine(blob, 2048, 4096, 8, 0, 5)},
            .conv = {nil, append_bf16_3d(blob, 8192, 1, 4, 6, 0.2f)}, .a_log = {nil, append_bf16_1d(blob, 32, 7, 0.1f)},
            .dt_bias = {nil, append_bf16_1d(blob, 32, 8, 0.1f)}, .norm = {nil, append_bf16_1d(blob, 128, 9, 0.1f)},
        };
        id<MTLBuffer> wb = [dev newBufferWithBytes:blob.bytes length:blob.length options:MTLResourceStorageModeShared];
        w.qkv.buffer = w.z.buffer = w.beta.buffer = w.alpha.buffer = w.out.buffer = wb;
        w.conv.buffer = w.a_log.buffer = w.dt_bias.buffer = w.norm.buffer = wb;
        id<MTLBuffer> x = [dev newBufferWithLength:(NSUInteger)B * 2048 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> yRef = [dev newBufferWithLength:(NSUInteger)B * 2048 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> yGot = [dev newBufferWithLength:(NSUInteger)B * 2048 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> st1 = [dev newBufferWithLength:dn.stateBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> st2 = [dev newBufferWithLength:dn.stateBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> wk = [dev newBufferWithLength:[dn workspaceBytesForTokens:B] options:MTLResourceStorageModePrivate];
        fill_f32((float *)x.contents, (uint64_t)B * 2048, 0xD1u, 0.3f);
        memset(st1.contents, 0, st1.length); memset(st2.contents, 0, st2.length);
        q4_affine_set_batch_enabled(NO);
        { id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          CHECK([dn encode:e weights:&w input:x inputOffset:0 output:yRef outputOffset:0 state:st1 workspace:wk tokens:B], "dn ref");
          [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; }
        q4_affine_set_batch_enabled(YES);
        { id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          CHECK([dn encode:e weights:&w input:x inputOffset:0 output:yGot outputOffset:0 state:st2 workspace:wk tokens:B], "dn fast");
          [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; }
        double ma = 0, rl = rel_l2((const float *)yRef.contents, (const float *)yGot.contents, (uint64_t)B * 2048, &ma);
        CHECK(rl < 2e-6, "deltanet rel_l2=%.2e", rl);
        printf("deltanet_q8: B=5 rel_l2=%.2e\n", rl);
    }
    {
        const q4_sparse_attn_config c = {.hidden = 2048, .query_heads = 16, .kv_heads = 2, .head_dim = 256,
            .index_heads = 4, .index_dim = 128, .rope_dims = 64, .compress_ratio = 4, .token_budget = 2048,
            .rms_epsilon = 1e-6f, .rope_theta = 1e7f};
        NSMutableData *blob = [NSMutableData data];
        q4_sparse_attn_weights w = {
            .q_gate = append_affine(blob, 8192, 2048, 8, 0, 11), .k = append_affine(blob, 512, 2048, 8, 0, 12),
            .v = append_affine(blob, 512, 2048, 8, 0, 13), .o = append_affine(blob, 2048, 4096, 8, 0, 14),
            .index_qk = append_affine(blob, 640, 2048, 8, 0, 15), .q_norm = append_bf16_1d(blob, 256, 16, 0.1f),
            .k_norm = append_bf16_1d(blob, 256, 17, 0.1f), .index_q_norm = append_bf16_1d(blob, 128, 18, 0.1f),
            .index_k_norm = append_bf16_1d(blob, 128, 19, 0.1f),
        };
        id<MTLBuffer> wb = [dev newBufferWithBytes:blob.bytes length:blob.length options:MTLResourceStorageModeShared];
        Q4SparseAttention *sa = q4_sparse_attn_create(dev, lib, wb, c, w, &err);
        Q4SparseAttentionCache *c1 = q4_sparse_attn_cache_create(sa, 32, 8, &err);
        Q4SparseAttentionCache *c2 = q4_sparse_attn_cache_create(sa, 32, 8, &err);
        id<MTLBuffer> x = [dev newBufferWithLength:(NSUInteger)B * 2048 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> yRef = [dev newBufferWithLength:(NSUInteger)B * 2048 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> yGot = [dev newBufferWithLength:(NSUInteger)B * 2048 * 4 options:MTLResourceStorageModeShared];
        fill_f32((float *)x.contents, (uint64_t)B * 2048, 0x5Au, 0.3f);
        q4_affine_set_batch_enabled(NO);
        { id<MTLCommandBuffer> cb = [q commandBuffer]; CHECK(q4_sparse_attn_encode(sa, c1, cb, 0, B, x, 0, yRef, 0, nil, 0, &err), "sa ref"); [cb commit]; [cb waitUntilCompleted]; }
        q4_affine_set_batch_enabled(YES);
        { id<MTLCommandBuffer> cb = [q commandBuffer]; CHECK(q4_sparse_attn_encode(sa, c2, cb, 0, B, x, 0, yGot, 0, nil, 0, &err), "sa fast"); [cb commit]; [cb waitUntilCompleted]; }
        double ma = 0, rl = rel_l2((const float *)yRef.contents, (const float *)yGot.contents, (uint64_t)B * 2048, &ma);
        CHECK(rl < 2e-6, "sparse_attn rel_l2=%.2e", rl);
        printf("sparse_attn_q8: B=5 rel_l2=%.2e\n", rl);
    }
    {
        Q4HCMetal *hc = [[Q4HCMetal alloc] initWithDevice:dev library:lib error:&err];
        NSMutableData *blob = [NSMutableData data];
        q4_tensor_view vnorm = append_bf16_1d(blob, 8192, 21, 0.1f);
        q4_affine_view vdown = append_affine(blob, 256, 8192, 8, 0, 22);
        q4_affine_view vup   = append_affine(blob, 8192, 256, 8, 0, 23);
        q4_affine_view vinj  = append_affine(blob, 4, 8192, 8, 0, 24);
        id<MTLBuffer> wb = [dev newBufferWithBytes:blob.bytes length:blob.length options:MTLResourceStorageModeShared];
        hc_mix_weights mw = {.norm = {wb, {.raw = vnorm}}, .down = {wb, {.affine = vdown}},
                             .up = {wb, {.affine = vup}}, .inject = {wb, {.affine = vinj}}, .rank = 256};
        const hc_tile tile = {B, 2048, 1e-6f};
        id<MTLBuffer> hid = [dev newBufferWithLength:(NSUInteger)B * 8192 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> mRef = [dev newBufferWithLength:(NSUInteger)B * 2048 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> mGot = [dev newBufferWithLength:(NSUInteger)B * 2048 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> iRef = [dev newBufferWithLength:(NSUInteger)B * 4 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> iGot = [dev newBufferWithLength:(NSUInteger)B * 4 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> wk = [dev newBufferWithLength:hc_mix_workspace_bytes(tile, 256) options:MTLResourceStorageModePrivate];
        fill_f32((float *)hid.contents, (uint64_t)B * 8192, 0x4Cu, 0.4f);
        q4_affine_set_batch_enabled(NO);
        { id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          CHECK(hc_encode_mix(hc, e, tile, &mw, (hc_slice){hid, 0}, (hc_slice){mRef, 0}, (hc_slice){iRef, 0}, (hc_slice){wk, 0}), "hc ref");
          [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; }
        q4_affine_set_batch_enabled(YES);
        { id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          CHECK(hc_encode_mix(hc, e, tile, &mw, (hc_slice){hid, 0}, (hc_slice){mGot, 0}, (hc_slice){iGot, 0}, (hc_slice){wk, 0}), "hc fast");
          [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; }
        double ma = 0, rlM = rel_l2((const float *)mRef.contents, (const float *)mGot.contents, (uint64_t)B * 2048, &ma);
        double rlI = rel_l2((const float *)iRef.contents, (const float *)iGot.contents, (uint64_t)B * 4, &ma);
        CHECK(rlM < 5e-6 && rlI < 1e-6, "hc_mix relM=%.2e relI=%.2e", rlM, rlI);
        hc_mix_weights fmw = mw; fmw.inject.buffer = nil;
        id<MTLComputePipelineState> upMMA = q4_affine_tail_mma_pipeline(dev, lib, vup);
        BOOL used = NO;
        { id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          CHECK(hc_encode_final_mix(hc, e, tile, &fmw, (hc_slice){hid, 0}, (hc_slice){mGot, 0}, (hc_slice){wk, 0}, upMMA, &used), "hc final");
          [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; }
        CHECK(used, "hc final_mix used pure-FP32 upMMA");
        printf("hc_engram_q8: B=5 mix_rel_l2=%.2e inject_rel_l2=%.2e final_up_mma=%d\n", rlM, rlI, used);
    }
}

static void run_bench(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib) {
    NSError *err = nil;
    id<MTLComputePipelineState> pBase  = q4_affine_pipeline(dev, lib, &err);
    id<MTLComputePipelineState> pBatch = q4_affine_batch_pipeline(dev, lib, &err);
    const uint32_t B = 5;
    printf("%-18s %11s %3s | %8s %8s | %7s | %8s\n", "Shape", "MxK", "cnt", "scalarB5", "q8_fast", "speedup", "rel_l2");
    double totFast = 0;
    for (size_t si = 0; si < sizeof(kShapes) / sizeof(kShapes[0]); ++si) {
        Shape s = kShapes[si];
        NSMutableData *blob = [NSMutableData data];
        q4_affine_view v = append_affine(blob, s.rows, s.cols, 8, 0, 0x300u + (uint32_t)si);
        id<MTLBuffer> wBuf = [dev newBufferWithBytes:blob.bytes length:blob.length options:MTLResourceStorageModeShared];
        id<MTLBuffer> xBuf = [dev newBufferWithLength:(NSUInteger)B * s.cols * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> yRef = [dev newBufferWithLength:(NSUInteger)B * s.rows * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> yGot = [dev newBufferWithLength:(NSUInteger)B * s.rows * sizeof(float) options:MTLResourceStorageModeShared];
        fill_f32((float *)xBuf.contents, (uint64_t)B * s.cols, 0x400u + (uint32_t)si, 0.5f);
        double msBase = run_timed(q, s.reps, ^(id<MTLComputeCommandEncoder> e) {
            q4_affine_encode(e, pBase, wBuf, v, xBuf, 0, yRef, 0, B, Q4_DTYPE_F32, Q4_DTYPE_F32);
        });
        double msFast = run_timed(q, s.reps, ^(id<MTLComputeCommandEncoder> e) {
            q4_affine_encode_batched(e, pBase, pBatch, wBuf, v, xBuf, 0, yGot, 0, B, Q4_DTYPE_F32, Q4_DTYPE_F32);
        });
        double ma = 0, rl = rel_l2((const float *)yRef.contents, (const float *)yGot.contents, (uint64_t)B * s.rows, &ma);
        CHECK(rl < 1e-6, "bench %s rel_l2=%.2e", s.name, rl);
        char dim[32]; snprintf(dim, sizeof dim, "%ux%u", s.rows, s.cols);
        printf("%-18s %11s %3u | %8.4f %8.4f | %6.2fx | %8.2e\n", s.name, dim, s.count_per_tile, msBase, msFast, msBase / msFast, rl);
        totFast += msFast * s.count_per_tile;
    }
    printf("Weighted B=5 Q8 affine total on %s: %.2f ms/tile\n", dev.name.UTF8String, totFast);
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc < 2) { fprintf(stderr, "usage: check_q8 METALLIB [--bench]\n"); return 2; }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&err];
        if (!lib) { fprintf(stderr, "lib err: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        const BOOL doBench = argc >= 3 && !strcmp(argv[2], "--bench");
        if (doBench) run_bench(dev, q, lib);
        else test_parity(dev, q, lib);
        printf("check_q8: %d checks, %d failures\n", g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
}
