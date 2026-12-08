#import "../../../src/kernels/affine.h"
#include "../../diff/fixture.h"
#include <dispatch/dispatch.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <zlib.h>

enum { Warmups = 3, Pairs = 12, DispatchTimeout = 5, InOffset = 12, OutOffset = 20, Guard = 32 };

typedef struct {
    const char *label, *weight, *activation;
    unsigned layer, rows, cols, bits;
} Shape;

static const Shape shapes[] = {
    {"L00-router-Q8", "model.language_model.layers.0.mlp.gate.weight", "moe.router.in", 0, 256, 2048, 8},
    {"L03-indexer-Q8", "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight", "attn.in", 3, 640, 2048, 8},
    {"L00-delta-qkv-Q4", "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", "attn.in", 0, 8192, 2048, 4},
    // Same-width real activation, not a final-normalized decoder capture.
    {"full-lm-head-Q4", "lm_head.weight", "attn.in", 0, 248320, 2048, 4},
};

typedef struct {
    q4_affine_view view;
    id<MTLBuffer> weights, input, control, candidate;
} Projection;

typedef struct {
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> baseline, candidate;
    dispatch_semaphore_t done;
} Runner;

static void need(BOOL success, NSString *message) {
    if (!success) {
        fprintf(stderr, "%s\n", message.UTF8String);
        exit(1);
    }
}

static id<MTLBuffer> alloc_buffer(id<MTLDevice> device, NSUInteger size) {
    id<MTLBuffer> buf = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
    need(buf != nil, @"Could not allocate isolated projection buffer");
    return buf;
}

static fixture *open_fixture(const char *path, const uint8_t packID[16], unsigned layer) {
    char error[256] = {0};
    fixture *f = NULL;
    int rc = fixture_open(path, &f, error, sizeof error);
    need(rc == FIXTURE_OK, [NSString stringWithFormat:@"Could not validate L%02u activation fixture: %s", layer, error]);
    const fixture_identity id = fixture_get_identity(f);
    need(id.layer == layer && !memcmp(id.pack_id, packID, sizeof id.pack_id), @"Activation fixture pack/layer mismatch");
    return f;
}

static void activations(id<MTLDevice> d, Projection *c) {
    c->input = alloc_buffer(d, InOffset + (NSUInteger)c->view.cols * sizeof(float));
    c->control = alloc_buffer(d, OutOffset + (NSUInteger)c->view.rows * sizeof(float) + Guard);
    c->candidate = alloc_buffer(d, c->control.length);
}

static void load_projection(id<MTLDevice> d, packfmt *pack, fixture *f, const Shape *s, Projection *c) {
    packfmt_resident_view original;
    need(packfmt_resident(pack, s->weight, &original) == PACKFMT_OK && original.is_affine,
         [NSString stringWithFormat:@"Missing native affine weight %s", s->weight]);
    c->view = original.affine;
    need(c->view.rows == s->rows && c->view.cols == s->cols && c->view.bits == s->bits &&
         c->view.group == Q4_GROUP_SIZE, @"Unexpected native projection shape");
    q4_range *planes[] = {&c->view.q, &c->view.scale, &c->view.bias};
    const size_t bytes = c->view.q.bytes + c->view.scale.bytes + c->view.bias.bytes;
    c->weights = alloc_buffer(d, bytes);
    uint8_t *data = c->weights.contents;
    size_t offset = 0;
    uLong crc = crc32(0, Z_NULL, 0);
    for (unsigned i = 0; i < sizeof planes / sizeof planes[0]; ++i) {
        q4_range *plane = planes[i];
        for (size_t done = 0; done < plane->bytes;) {
            const size_t chunk = MIN(plane->bytes - done, 16u * 1024u * 1024u);
            const ssize_t n = pread(original.fd, data + offset + done, chunk, (off_t)(plane->offset + done));
            if (n < 0 && errno == EINTR) continue;
            need(n > 0, @"Short read of native projection plane");
            crc = crc32(crc, data + offset + done, (uInt)n);
            done += (size_t)n;
        }
        plane->offset = offset;
        offset += plane->bytes;
    }
    need(crc == original.crc32, @"Native projection payload CRC mismatch");
    activations(d, c);
    fixture_tensor_view input;
    const size_t rowBytes = (size_t)c->view.cols * sizeof(float);
    need(fixture_tensor(f, s->activation, &input) == FIXTURE_OK && input.tensor.dtype == Q4_DTYPE_F32 &&
         input.tensor.rank > 0 && input.tensor.shape[input.tensor.rank - 1] == c->view.cols &&
         input.tensor.range.bytes >= rowBytes, @"Missing packed CPU FP32 activation row");
    memcpy((uint8_t *)c->input.contents + InOffset, input.data, rowBytes);
    printf("loaded %s: %u x %u native Q%u, %zu resident bytes, CRC32 %08x, L%02u %s row 0\n",
           s->label, s->rows, s->cols, s->bits, bytes, original.crc32, s->layer, s->activation);
}

static void load_tail(id<MTLDevice> d, unsigned bits, unsigned rows, unsigned cols, Projection *c) {
    const size_t qBytes = (size_t)rows * cols * bits / 8;
    const size_t metaBytes = (size_t)rows * (cols / Q4_GROUP_SIZE) * sizeof(uint16_t);
    c->view = (q4_affine_view){ rows, cols, bits, Q4_GROUP_SIZE,
        { 3, qBytes }, { 6 + qBytes, metaBytes }, { 8 + qBytes + metaBytes, metaBytes } };
    c->weights = alloc_buffer(d, c->view.bias.offset + metaBytes);
    uint8_t *bytes = c->weights.contents;
    for (size_t i = 0; i < qBytes; ++i) bytes[c->view.q.offset + i] = (uint8_t)(i * 63 + (i / 16) * 17);
    _Float16 *scale = (_Float16 *)(bytes + c->view.scale.offset), *bias = (_Float16 *)(bytes + c->view.bias.offset);
    for (size_t i = 0; i < metaBytes / sizeof *scale; ++i) {
        scale[i] = (_Float16)((float)(i + 3) / 73.0f);
        bias[i] = (_Float16)(-(float)(i + 5) / 17.0f);
    }
    activations(d, c);
    float *input = (float *)((uint8_t *)c->input.contents + InOffset);
    for (uint32_t i = 0; i < cols; ++i) input[i] = (float)((int)(i * 123u % 211u) - 105) / 59.0f;
}

static double launch(const Runner *r, Projection *c, BOOL candidate, BOOL timing) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = r->queue.commandBuffer;
        id<MTLComputeCommandEncoder> enc = cb.computeCommandEncoder;
        const BOOL ok = candidate
            ? q4_affine_encode_b1_f32(enc, r->candidate, c->weights, c->view, c->input, InOffset, c->candidate, OutOffset)
            : q4_affine_encode(enc, r->baseline, c->weights, c->view, c->input, InOffset, c->control, OutOffset,
                               1, Q4_DTYPE_F32, Q4_DTYPE_F32);
        need(ok, @"Could not encode B1 projection");
        [enc endEncoding];
        dispatch_semaphore_t done = r->done;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> unused) { (void)unused; dispatch_semaphore_signal(done); }];
        [cb commit];
        need(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, DispatchTimeout * NSEC_PER_SEC)),
             @"B1 dispatch exceeded its GPU deadline");
        need(cb.status == MTLCommandBufferStatusCompleted, cb.error.localizedDescription ?: @"B1 GPU command failed");
        const double dt = cb.GPUEndTime - cb.GPUStartTime;
        if (timing) need(cb.GPUStartTime > 0 && dt > 0, @"Metal did not return a valid GPU interval");
        return dt;
    }
}

static void same(Projection *c, const char *label) {
    const uint8_t *a = c->control.contents, *b = c->candidate.contents;
    const uint32_t *base = (const uint32_t *)(a + OutOffset), *test = (const uint32_t *)(b + OutOffset);
    const size_t end = OutOffset + (size_t)c->view.rows * sizeof(float);
    for (unsigned row = 0; row < c->view.rows; ++row) {
        if (base[row] != test[row] || (base[row] & 0x7f800000u) == 0x7f800000u)
            need(NO, [NSString stringWithFormat:@"%s: B1 row %u mismatch, unwritten, or nonfinite (%08x vs %08x)",
                label, row, base[row], test[row]]);
    }
    for (size_t i = 0; i < OutOffset; ++i)
        if (a[i] != 0xa5 || b[i] != 0xa5) need(NO, @"B1 wrote before its output range");
    for (size_t i = end; i < c->control.length; ++i)
        if (a[i] != 0xa5 || b[i] != 0xa5) need(NO, @"B1 wrote into the output tail");
}

static void compare(const Runner *r, Projection *c, const char *label) {
    memset(c->control.contents, 0xa5, c->control.length);
    memset(c->candidate.contents, 0xa5, c->candidate.length);
    uint32_t *a = (uint32_t *)((uint8_t *)c->control.contents + OutOffset);
    uint32_t *b = (uint32_t *)((uint8_t *)c->candidate.contents + OutOffset);
    for (unsigned row = 0; row < c->view.rows; ++row) a[row] = b[row] = 0x7fc0a5a5u;
    launch(r, c, NO, NO);
    launch(r, c, YES, NO);
    same(c, label);
    printf("bitwise %s: all %u finite rows and output guards\n", label, c->view.rows);
}

static void measure(FILE *raw, const Runner *r, Projection *c, const char *label) {
    for (unsigned pair = 0; pair < 1 + Warmups + Pairs; ++pair) {
        const char *phase = pair == 0 ? "first-post-check" : (pair <= Warmups ? "warmup" : "measured");
        for (unsigned slot = 0; slot < 2; ++slot) {
            const BOOL candidate = (pair + slot) & 1u;
            const char *mode = candidate ? "candidate" : "baseline";
            fprintf(raw, "%s\t%s\t%u\t%u\t%s\tstart\t\n", label, phase, pair, slot, mode);
            fflush(raw);
            const double dt = launch(r, c, candidate, YES);
            fprintf(raw, "%s\t%s\t%u\t%u\t%s\tcomplete\t%.9f\n", label, phase, pair, slot, mode, dt);
            fflush(raw);
        }
    }
    same(c, label);
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc != 5 && argc != 6) {
            fprintf(stderr, "usage: b1-check metallib pack oracle-L00 oracle-L03 [raw.tsv]\n");
            return 2;
        }
        setvbuf(stdout, NULL, _IOLBF, 0);
        char error[256] = {0};
        packfmt *pack = NULL;
        const int rc = packfmt_open(argv[2], &pack, error, sizeof error);
        need(rc == PACKFMT_OK, [NSString stringWithFormat:@"Could not open the model pack: %s", error]);
        uint8_t packID[16];
        need(packfmt_pack_id(pack, packID) == PACKFMT_OK, @"Could not identify model pack");
        fixture *f0 = open_fixture(argv[3], packID, 0), *f3 = open_fixture(argv[4], packID, 3);
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        need(device != nil, @"Metal device unavailable");
        NSError *gpuError = nil;
        id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&gpuError];
        need(library != nil, gpuError.localizedDescription);
        Runner r = {device.newCommandQueue, q4_affine_pipeline(device, library, &gpuError), nil, dispatch_semaphore_create(0)};
        need(r.baseline != nil, gpuError.localizedDescription);
        r.candidate = q4_affine_b1_pipeline(device, library, &gpuError);
        need(r.candidate != nil, gpuError.localizedDescription);
        need(r.baseline.threadExecutionWidth == r.candidate.threadExecutionWidth, @"Baseline and candidate SIMD widths differ");
        printf("device %s, SIMD width %lu, baseline/candidate rows per threadgroup 1/%u\n", device.name.UTF8String,
               (unsigned long)r.baseline.threadExecutionWidth, Q4_AFFINE_B1_ROWS);
        @autoreleasepool {
            Projection tail = {0};
            load_tail(device, 4, 5, 64, &tail);
            compare(&r, &tail, "odd-rows-K64-Q4");
            load_tail(device, 8, 3, 192, &tail);
            compare(&r, &tail, "odd-rows-K192-Q8");
        }
        FILE *raw = argc == 6 ? fopen(argv[5], "wx") : NULL;
        if (argc == 6) need(raw != NULL, @"Could not create new raw timing file");
        if (raw) fputs("case\tphase\tpair\tslot\tmode\tevent\tgpu_seconds\n", raw);
        for (unsigned i = 0; i < sizeof shapes / sizeof shapes[0]; ++i) {
            @autoreleasepool {
                const Shape *s = &shapes[i];
                Projection c = {0};
                load_projection(device, pack, s->layer == 0 ? f0 : f3, s, &c);
                compare(&r, &c, s->label);
                if (raw) measure(raw, &r, &c, s->label);
            }
        }
        if (raw) need(fclose(raw) == 0, @"Could not flush all raw timing samples");
        fixture_close(f0);
        fixture_close(f3);
        packfmt_close(pack);
        return 0;
    }
}
