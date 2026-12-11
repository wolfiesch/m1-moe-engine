// Wide (GEMM-attended) prefill tiles of the sparse attention against the per-row kernel path, on L03 weights.
// usage: wide_test METALLIB FIXTURE_DIR
// The two paths differ only by float summation order (the projections and score products run as MPS GEMMs in the wide
// path), so a relative L2 gap near 1e-6 is expected and a wrongly packed head, row run or key range shows up as >1e-3.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "phase2/diff/fixture.h"
#include "src/kernels/dense_affine.h"
#include "src/kernels/sparse_attn.h"

enum { HIDDEN = 2048 };

static void need(BOOL ok, NSString *message) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", message.UTF8String);
        exit(1);
    }
}

typedef struct {
    const void *src[24];
    q4_range dst[24];
    size_t count, bytes;
} upload;

static fixture_tensor_view get(fixture *f, NSString *key) {
    fixture_tensor_view t;
    need(fixture_tensor(f, key.UTF8String, &t) == FIXTURE_OK, [@"Missing fixture tensor: " stringByAppendingString:key]);
    return t;
}

static q4_range stage(upload *u, fixture_tensor_view t) {
    q4_range r = {(u->bytes + 3) & ~(size_t)3, t.tensor.range.bytes};
    u->src[u->count] = t.data;
    u->dst[u->count++] = r;
    u->bytes = r.offset + r.bytes;
    return r;
}

static q4_affine_view matrix(fixture *f, upload *u, NSString *name) {
    NSString *base = [@"layers.3.self_attn." stringByAppendingString:name];
    fixture_tensor_view q = get(f, [base stringByAppendingString:@".q"]);
    fixture_tensor_view s = get(f, [base stringByAppendingString:@".scale"]);
    fixture_tensor_view b = get(f, [base stringByAppendingString:@".bias"]);
    const q4_u32 cols = (q4_u32)s.tensor.shape[1] * Q4_GROUP_SIZE;
    q4_affine_view v = {.rows = (q4_u32)q.tensor.shape[0], .cols = cols,
                        .bits = q.tensor.shape[1] == cols ? 8 : 4, .group = Q4_GROUP_SIZE};
    v.q = stage(u, q);
    v.scale = stage(u, s);
    v.bias = stage(u, b);
    return v;
}

static q4_tensor_view norm(fixture *f, upload *u, NSString *name) {
    fixture_tensor_view w = get(f, [@"layers.3.self_attn." stringByAppendingString:name]);
    q4_tensor_view v = w.tensor;
    v.range = stage(u, w);
    return v;
}

static void fill_random(float *p, size_t n, uint64_t seed) {
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1;
    for (size_t i = 0; i < n; ++i) {
        double acc = 0;
        for (int k = 0; k < 4; ++k) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            acc += (double)(s >> 11) / 9007199254740992.0;
        }
        p[i] = (float)((acc - 2.0) * 1.7320508);
    }
}

static void finish(id<MTLCommandBuffer> cmd, NSString *what) {
    [cmd commit];
    [cmd waitUntilCompleted];
    need(cmd.status == MTLCommandBufferStatusCompleted, [what stringByAppendingString:@": command buffer failed"]);
}

// Relative L2 gap between the wide and the per-row result of one tile, and a check that the rows are not trivially zero.
static void compare(const float *wide, const float *ref, size_t n, const char *name, double limit) {
    double diff = 0, mag = 0;
    for (size_t i = 0; i < n; ++i) {
        need(isfinite(wide[i]), [NSString stringWithFormat:@"%s: non-finite wide output at %zu", name, i]);
        const double d = (double)wide[i] - ref[i];
        diff += d * d;
        mag += (double)ref[i] * ref[i];
    }
    need(mag > 0, [NSString stringWithFormat:@"%s: reference output is all zero", name]);
    const double rel = sqrt(diff / mag);
    printf("  %-28s rel_l2 %.3e (limit %.0e)\n", name, rel, limit);
    need(rel <= limit, [NSString stringWithFormat:@"%s: wide path differs from the per-row path", name]);
}

// Runs the same tiles through both paths on separate caches; every tile's output is compared, and later tiles read the
// keys and values the earlier wide tiles cached.
static void check_tiles(id<MTLDevice> device, id<MTLCommandQueue> queue, Q4SparseAttention *a, Q4DenseAffine *dense,
                        const q4_u32 *tiles, size_t tile_count, const char *label) {
    q4_u32 total = 0, widest = 0;
    for (size_t i = 0; i < tile_count; ++i) {
        total += tiles[i];
        widest = MAX(widest, tiles[i]);
    }
    NSError *error = nil;
    Q4SparseAttentionCache *ref_cache = q4_sparse_attn_cache_create(a, total, widest, &error);
    Q4SparseAttentionCache *wide_cache = q4_sparse_attn_cache_create(a, total, widest, &error);
    Q4SparseAttentionScratch *scratch = q4_sparse_attn_scratch_create(a, total, widest, &error);
    need(ref_cache && wide_cache && scratch, error.localizedDescription ?: @"Could not create attention state");
    const size_t bytes = (size_t)total * HIDDEN * sizeof(float);
    id<MTLBuffer> input = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> ref_out = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> wide_out = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    need(input && ref_out && wide_out, @"Could not allocate attention buffers");
    fill_random(input.contents, (size_t)total * HIDDEN, 11);
    memset(ref_out.contents, 0, bytes);
    memset(wide_out.contents, 0, bytes);
    printf("%s\n", label);
    q4_u32 first = 0;
    for (size_t i = 0; i < tile_count; ++i) {
        const NSUInteger offset = (NSUInteger)first * HIDDEN * sizeof(float);
        id<MTLCommandBuffer> ref_cmd = [queue commandBuffer];
        need(q4_sparse_attn_encode(a, ref_cache, ref_cmd, first, tiles[i], input, offset, ref_out, offset, nil, 0, &error),
             error.localizedDescription ?: @"Could not encode the per-row tile");
        finish(ref_cmd, @"per-row tile");
        id<MTLCommandBuffer> wide_cmd = [queue commandBuffer];
        need(q4_sparse_attn_encode_wide(a, wide_cache, scratch, dense, wide_cmd, first, tiles[i], input, offset, wide_out,
                                        offset, &error),
             error.localizedDescription ?: @"Could not encode the wide tile");
        finish(wide_cmd, @"wide tile");
        char name[64];
        snprintf(name, sizeof name, "tile %zu: rows %u..%u", i, first, first + tiles[i] - 1);
        compare((const float *)((const char *)wide_out.contents + offset), (const float *)((const char *)ref_out.contents + offset),
                (size_t)tiles[i] * HIDDEN, name, 2e-4);
        first += tiles[i];
    }
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    @autoreleasepool {
        need(argc == 3, @"usage: wide_test METALLIB FIXTURE_DIR");
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        need(device != nil, @"No Metal device");
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
        need(library != nil, error.localizedDescription ?: @"Could not load the metallib");
        char message[512];
        fixture *fx = NULL;
        need(fixture_open(argv[2], &fx, message, sizeof message) == FIXTURE_OK, @(message));
        id<MTLCommandQueue> queue = [device newCommandQueue];
        Q4DenseAffine *dense = [[Q4DenseAffine alloc] initWithDevice:device library:library error:&error];
        need(dense != nil, error.localizedDescription ?: @"Could not create the dense GEMM helper");

        const q4_sparse_attn_config c = {HIDDEN, 16, 2, 256, 4, 128, 64, 4, 2048, 1e-6f, 1e7f};
        upload u = {0};
        q4_sparse_attn_weights w;
        w.q_gate = matrix(fx, &u, @"q_proj.weight");
        w.k = matrix(fx, &u, @"k_proj.weight");
        w.v = matrix(fx, &u, @"v_proj.weight");
        w.o = matrix(fx, &u, @"o_proj.weight");
        w.index_qk = matrix(fx, &u, @"indexer.index_qk_proj.weight");
        w.q_norm = norm(fx, &u, @"q_norm.weight");
        w.k_norm = norm(fx, &u, @"k_norm.weight");
        w.index_q_norm = norm(fx, &u, @"indexer.q_layernorm.weight");
        w.index_k_norm = norm(fx, &u, @"indexer.k_layernorm.weight");
        id<MTLBuffer> weights = [device newBufferWithLength:u.bytes options:MTLResourceStorageModeShared];
        need(weights != nil, @"Could not allocate the weight upload");
        for (size_t i = 0; i < u.count; ++i) memcpy((char *)weights.contents + u.dst[i].offset, u.src[i], u.dst[i].bytes);
        Q4SparseAttention *a = q4_sparse_attn_create(device, library, weights, c, w, &error);
        need(a != nil, error.localizedDescription ?: @"Could not create the sparse attention");

        // 700 rows form three runs of 234, 234 and 232 query rows, each attending only the keys up to its own last row.
        const q4_u32 one_tile[] = {700};
        check_tiles(device, queue, a, dense, one_tile, 1, "One 700-row tile: three row runs, ragged last run");
        // Later tiles start at a nonzero first row and read keys cached by earlier wide tiles; 33 rows is just above the
        // narrowest tile that takes the GEMM path.
        const q4_u32 ragged[] = {33, 61, 300, 306};
        check_tiles(device, queue, a, dense, ragged, 4, "Tiles of 33, 61, 300 and 306 rows after a cached prefix");
        // Past the 2,048-token selection budget the rows pick key blocks; the 900-row tile reaches 1,924 and the 376-row
        // tile mixes rows below and above the budget.
        const q4_u32 sparse[] = {1024, 900, 376};
        check_tiles(device, queue, a, dense, sparse, 3, "Tiles crossing the 2,048-token budget (sparse rows masked)");
        fixture_close(fx);
    }
    puts("sparse attention wide tiles match the per-row path");
    return 0;
}
