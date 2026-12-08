#import "../../../src/kernels/affine.h"
#include "../../diff/fixture.h"
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Only this executable's optional --bench path collects GPU times. */
enum { MaxTokens = 512, Iterations = 5, Warmups = 2, DispatchTimeout = 10 };

@interface Case : NSObject {
@public
    const char *name;
    q4_affine_view view;
    id<MTLBuffer> weights, input, control, tiled;
    NSUInteger inputOffset, outputOffset;
    uint32_t inputType, outputType;
}
@end
@implementation Case
@end

static void need(BOOL success, NSString *message) {
    if (!success) {
        fprintf(stderr, "%s\n", message.UTF8String);
        exit(1);
    }
}

static id<MTLBuffer> alloc_buffer(id<MTLDevice> device, NSUInteger bytes) {
    id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    need(b != nil, @"Could not allocate affine witness buffer");
    return b;
}

static fixture *open_fixture(const char *dir) {
    fixture *f = NULL;
    char message[256];
    int rc = fixture_open(dir, &f, message, sizeof message);
    need(rc == FIXTURE_OK, [NSString stringWithFormat:@"%s: %s", dir, message]);
    return f;
}

static fixture_tensor_view get(fixture *f, const char *name) {
    fixture_tensor_view v;
    need(fixture_tensor(f, name, &v) == FIXTURE_OK, [NSString stringWithFormat:@"Missing tensor %s", name]);
    return v;
}

static size_t itemsize(uint32_t type) { return type == Q4_DTYPE_F32 ? 4 : 2; }

static void make_buffers(Case *c, id<MTLDevice> d) {
    c->inputOffset = c->inputType == Q4_DTYPE_F32 ? 36 : 6;
    c->outputOffset = c->outputType == Q4_DTYPE_F32 ? 20 : 10;
    c->input = alloc_buffer(d, c->inputOffset + MaxTokens * c->view.cols * itemsize(c->inputType));
    const NSUInteger bytes = c->outputOffset + MaxTokens * c->view.rows * itemsize(c->outputType) + 23;
    c->control = alloc_buffer(d, bytes);
    c->tiled = alloc_buffer(d, bytes);
}

static Case *native_case(id<MTLDevice> d, fixture *f, fixture *oracle, const char *name,
                          const char *matrix, const char *activation) {
    Case *c = [Case new];
    c->name = name;
    const char *planes[] = {"q", "scale", "bias"};
    const uint32_t dtypes[] = {Q4_DTYPE_U8, Q4_DTYPE_F16, Q4_DTYPE_F16};
    fixture_tensor_view v[3];
    q4_range ranges[3];
    size_t bytes = 0;
    for (unsigned i = 0; i < 3; ++i) {
        char key[160];
        snprintf(key, sizeof key, "%s.%s", matrix, planes[i]);
        v[i] = get(f, key);
        need(v[i].tensor.rank == 2 && v[i].tensor.dtype == dtypes[i], @"Unexpected affine plane shape or dtype");
        bytes = (bytes + 3) & ~(size_t)3;
        ranges[i] = (q4_range){bytes, v[i].tensor.range.bytes};
        bytes += ranges[i].bytes;
    }
    const uint32_t cols = (uint32_t)v[1].tensor.shape[1] * Q4_GROUP_SIZE;
    need(cols != 0, @"Empty real affine weight");
    const uint32_t bits = (uint32_t)(v[0].tensor.shape[1] * 8 / cols);
    c->view = (q4_affine_view){(uint32_t)v[0].tensor.shape[0], cols, bits, Q4_GROUP_SIZE,
                               ranges[0], ranges[1], ranges[2]};
    c->inputType = c->outputType = Q4_DTYPE_F32;
    c->weights = alloc_buffer(d, bytes);
    for (unsigned i = 0; i < 3; ++i)
        memcpy((char *)c->weights.contents + ranges[i].offset, v[i].data, ranges[i].bytes);
    make_buffers(c, d);
    fixture_tensor_view x = get(oracle, activation);
    const size_t rowBytes = cols * sizeof(float);
    need(x.tensor.dtype == Q4_DTYPE_F32 && x.tensor.range.bytes == 8 * rowBytes, @"Expected eight real native activation rows");
    char *ptr = (char *)c->input.contents + c->inputOffset;
    for (unsigned t = 0; t < MaxTokens; ++t)
        memcpy(ptr + t * rowBytes, (const char *)x.data + (t % 8) * rowBytes, rowBytes);
    return c;
}

static Case *tail_case(id<MTLDevice> d, uint32_t bits, uint32_t in_type, uint32_t out_type) {
    Case *c = [Case new];
    c->name = bits == 4 ? "Q4-odd" : "Q8-odd";
    c->inputType = in_type;
    c->outputType = out_type;
    enum { Rows = 67, Cols = 320 };
    const NSUInteger qb = Rows * Cols * bits / 8, sb = Rows * Cols / Q4_GROUP_SIZE * 2;
    const q4_range q = {3, qb}, s = {qb + 6, sb}, b = {qb + sb + 10, sb};
    c->view = (q4_affine_view){Rows, Cols, bits, Q4_GROUP_SIZE, q, s, b};
    c->weights = alloc_buffer(d, b.offset + b.bytes + 3);
    unsigned char *w = c->weights.contents;
    for (NSUInteger i = 0; i < q.bytes; ++i) w[q.offset + i] = (unsigned char)((i * 89) ^ (i >> 4));
    _Float16 *scales = (_Float16 *)(w + s.offset), *bias = (_Float16 *)(w + b.offset);
    for (NSUInteger i = 0; i < sb / 2; ++i) {
        scales[i] = (_Float16)((1 + (i % 13)) / 512.f);
        bias[i] = (_Float16)(((int)(i % 17) - 8) / 32.f);
    }
    make_buffers(c, d);
    char *x = (char *)c->input.contents + c->inputOffset;
    for (unsigned i = 0; i < MaxTokens * Cols; ++i) {
        const float a = ((int)((i * 67u + i / 19u) % 257u) - 128) / 53.f;
        if (in_type == Q4_DTYPE_F32) ((float *)x)[i] = a;
        else ((_Float16 *)x)[i] = (_Float16)a;
    }
    return c;
}

typedef struct {
    __unsafe_unretained id<MTLCommandQueue> queue;
    __unsafe_unretained id<MTLComputePipelineState> baseline, batch;
    __unsafe_unretained dispatch_semaphore_t done;
} Runner;

static double launch(Runner r, Case *c, uint32_t tokens, BOOL batched, BOOL timing) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = r.queue.commandBuffer;
        id<MTLComputeCommandEncoder> enc = cb.computeCommandEncoder;
        id<MTLBuffer> output = batched ? c->tiled : c->control;
        const BOOL ok = batched ? q4_affine_encode_batched(enc, r.baseline, r.batch, c->weights, c->view,
                            c->input, c->inputOffset, output, c->outputOffset, tokens, c->inputType, c->outputType)
                       : q4_affine_encode(enc, r.baseline, c->weights, c->view,
                            c->input, c->inputOffset, output, c->outputOffset, tokens, c->inputType, c->outputType);
        need(ok, [NSString stringWithFormat:@"Could not encode %s T=%u batch=%d", c->name, tokens, batched]);
        [enc endEncoding];
        dispatch_semaphore_t done = r.done;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> unused) { (void)unused; dispatch_semaphore_signal(done); }];
        [cb commit];
        need(dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, DispatchTimeout * NSEC_PER_SEC)) == 0,
             @"GPU affine dispatch exceeded its deadline");
        need(cb.status == MTLCommandBufferStatusCompleted, cb.error.localizedDescription ?: @"Affine GPU command failed");
        const double dt = cb.GPUEndTime - cb.GPUStartTime;
        if (timing) need(cb.GPUStartTime > 0 && dt > 0, @"Metal did not return a valid GPU timing interval");
        return dt;
    }
}

static void same(Case *c, uint32_t tokens, BOOL guards) {
    const unsigned char *baseline = c->control.contents, *batch = c->tiled.contents;
    const size_t end = c->outputOffset + (size_t)tokens * c->view.rows * itemsize(c->outputType);
    const size_t size = end - c->outputOffset;
    if (memcmp(baseline + c->outputOffset, batch + c->outputOffset, size)) {
        size_t i = c->outputOffset;
        while (baseline[i] == batch[i]) ++i;
        need(NO, [NSString stringWithFormat:@"%s T=%u: exact affine mismatch at element %zu",
                  c->name, tokens, (i - c->outputOffset) / itemsize(c->outputType)]);
    }
    if (guards) {
        for (size_t i = 0; i < c->outputOffset; ++i)
            need(baseline[i] == 0xa5 && batch[i] == 0xa5, @"Affine wrote before output range");
        for (size_t i = end; i < c->control.length; ++i)
            if (baseline[i] != 0xa5 || batch[i] != 0xa5) need(NO, @"Affine wrote into output tail");
    }
}

static void compare(Runner r, Case *c, uint32_t tokens) {
    memset(c->control.contents, 0xa5, c->control.length);
    memset(c->tiled.contents, 0xa5, c->tiled.length);
    launch(r, c, tokens, NO, NO);
    launch(r, c, tokens, YES, NO);
    same(c, tokens, YES);
}

static void router_check(Case *c, fixture *oracle) {
    fixture_tensor_view v = get(oracle, "moe.router.out.2");
    need(v.tensor.dtype == Q4_DTYPE_I64 && v.tensor.range.bytes == 8 * Q4_ROUTER_K * sizeof(int64_t),
         @"Expected eight real packed oracle expert sets");
    const int64_t *expected = v.data;
    const float *logits = (const float *)((const char *)c->tiled.contents + c->outputOffset);
    for (unsigned t = 0; t < 8; ++t) {
        BOOL seen[256] = {0};
        for (unsigned i = 0; i < Q4_ROUTER_K; ++i) {
            unsigned best = 256;
            for (unsigned e = 0; e < 256; ++e)
                if (!seen[e] && (best == 256 || logits[t * 256 + e] > logits[t * 256 + best])) best = e;
            seen[best] = YES;
        }
        for (unsigned i = 0; i < Q4_ROUTER_K; ++i) {
            int64_t id_ = expected[t * Q4_ROUTER_K + i];
            need(id_ >= 0 && id_ < 256 && seen[id_], @"Packed router oracle ID set changed");
        }
    }
}

static void benchmark(FILE *raw, Runner r, Case *c, uint32_t tokens) {
    for (unsigned i = 0; i <= Warmups + Iterations; ++i) {
        const char *phase = i == 0 ? "first" : (i <= Warmups ? "warmup" : "measured");
        for (unsigned j = 0; j < 2; ++j) {
            const BOOL batch = (i + j) & 1;
            // Record the attempt first so failed/time-limited samples survive.
            fprintf(raw, "%s\t%u\t%u\t%u\t%u\t%s\t%u\t%u\t%s\t\n", c->name, tokens, c->view.rows,
                    c->view.cols, c->view.bits, phase, i, j, batch ? "batched" : "gemv");
            fflush(raw);
            double seconds = launch(r, c, tokens, batch, YES);
            fprintf(raw, "%s\t%u\t%u\t%u\t%u\t%s\t%u\t%u\t%s\t%.9f\n", c->name, tokens, c->view.rows,
                    c->view.cols, c->view.bits, phase, i, j, batch ? "batched" : "gemv", seconds);
            fflush(raw);
        }
        if (i == 0) same(c, tokens, NO);
    }
}

int main(int argc, const char **argv) {
    if (argc != 6 && argc != 8) return 2;
    const BOOL timing = argc == 8 && !strcmp(argv[6], "--bench");
    if (argc == 8 && !timing) return 2;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        need(device != nil, @"Metal GPU unavailable");
        printf("Metal: %s; warmup pairs=%d measured pairs=%d deadline=%ds per dispatch\n",
               device.name.UTF8String, Warmups, Iterations, DispatchTimeout);
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithURL:url error:&error];
        need(lib != nil, error.localizedDescription ?: @"Could not load affine metallib");
        id<MTLComputePipelineState> baseline = q4_affine_pipeline(device, lib, &error);
        id<MTLComputePipelineState> batch = q4_affine_batch_pipeline(device, lib, &error);
        need(baseline && batch, error.localizedDescription ?: @"Could not build affine PSOs");
        id<MTLCommandQueue> queue = device.newCommandQueue;
        need(queue != nil, @"Could not create affine queue");
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        const Runner r = {queue, baseline, batch, done};
        const uint32_t tails[] = {1, 3, 4, 7, 8, 9, 11, 16, 257, 512};
        for (unsigned bits = 4; bits <= 8; bits *= 2)
            for (unsigned mode = 0; mode < 2; ++mode) @autoreleasepool {
                Case *c = tail_case(device, bits, mode ? Q4_DTYPE_F16 : Q4_DTYPE_F32,
                                                 mode ? Q4_DTYPE_F32 : Q4_DTYPE_F16);
                for (unsigned i = 0; i < sizeof tails / sizeof tails[0]; ++i) compare(r, c, tails[i]);
            }
        puts("Q4/Q8 odd rows, 64-column remainder, token tails and mixed F16/F32 offsets match bitwise with guards intact.");

        fixture *f0 = open_fixture(argv[2]), *o0 = open_fixture(argv[3]);
        fixture *f3 = open_fixture(argv[4]), *o3 = open_fixture(argv[5]);
        Case *delta = native_case(device, f0, o0, "L00-delta-qkv-Q4", "layers.0.linear_attn.in_proj_qkv.weight", "attn.in");
        Case *sparse = native_case(device, f3, o3, "L03-index-qk-Q8", "layers.3.self_attn.indexer.index_qk_proj.weight", "attn.in");
        Case *router = native_case(device, f0, o0, "L00-router-Q8", "layers.0.mlp.gate.weight", "moe.router.in");
        compare(r, delta, 8);
        compare(r, sparse, 8);
        compare(r, router, 8);
        router_check(router, o0);
        puts("Real packed L00/L03 matrices match bitwise; every L00 top-8 router set matches the packed CPU oracle.");
        fixture_close(o3);
        fixture_close(f3);
        fixture_close(o0);
        fixture_close(f0);
        if (timing) {
            FILE *raw = fopen(argv[7], "wx");
            need(raw != NULL, @"Cannot create a new GPU sample artifact");
            fputs("case\ttokens\trows\tcols\tbits\tphase\tpair\tpair_order\tpath\tgpu_seconds\n", raw);
            const uint32_t shapes[] = {1, 4, 8, 16, 256, 512};
            for (unsigned i = 0; i < sizeof shapes / sizeof shapes[0]; ++i) {
                benchmark(raw, r, delta, shapes[i]);
                benchmark(raw, r, sparse, shapes[i]);
            }
            need(fclose(raw) == 0, @"Cannot flush GPU sample artifact");
        }
    }
    return 0;
}
