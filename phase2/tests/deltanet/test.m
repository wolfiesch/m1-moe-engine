#import "../../../src/kernels/deltanet.h"
#include "../../diff/fixture.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void require(BOOL ok, const char *message, ...) {
    if (ok) return;
    va_list args;
    va_start(args, message);
    vfprintf(stderr, message, args);
    va_end(args);
    fputc('\n', stderr);
    exit(1);
}

static fixture *open_fixture(const char *directory) {
    fixture *f = NULL;
    char error[256];
    int status = fixture_open(directory, &f, error, sizeof(error));
    require(status == FIXTURE_OK, "%s: %s", directory, error);
    return f;
}

static fixture_tensor_view get(fixture *f, const char *name) {
    fixture_tensor_view v;
    require(fixture_tensor(f, name, &v) == FIXTURE_OK, "missing tensor %s", name);
    return v;
}

static fixture_tensor_view param(fixture *f, const char *name, const char *suffix) {
    char key[128];
    snprintf(key, sizeof(key), "layers.0.linear_attn.%s%s", name, suffix);
    return get(f, key);
}

typedef struct {
    struct { const void *source; q4_range dest; } parts[19];
    size_t count, bytes;
} upload_plan;

static q4_range append(upload_plan *plan, fixture_tensor_view v) {
    const q4_range dest = {(plan->bytes + 3) & ~(size_t)3, v.tensor.range.bytes};
    plan->parts[plan->count].source = v.data;
    plan->parts[plan->count++].dest = dest;
    plan->bytes = dest.offset + dest.bytes;
    return dest;
}

static q4_deltanet_matrix packed(fixture *f, const char *name, uint32_t rows, uint32_t cols, uint32_t bits,
                                upload_plan *plan) {
    const fixture_tensor_view q = param(f, name, ".q"), scale = param(f, name, ".scale"), bias = param(f, name, ".bias");
    require(q.tensor.dtype == Q4_DTYPE_U8 && q.tensor.rank == 2 && q.tensor.shape[0] == rows &&
            q.tensor.shape[1] == (uint64_t)cols * bits / 8, "%s: invalid q plane", name);
    const fixture_tensor_view sb[] = {scale, bias};
    for (unsigned i = 0; i < 2; ++i)
        require(sb[i].tensor.dtype == Q4_DTYPE_F16 && sb[i].tensor.rank == 2 &&
                sb[i].tensor.shape[0] == rows && sb[i].tensor.shape[1] == cols / Q4_GROUP_SIZE,
                "%s: invalid scale/bias plane", name);
    const q4_range codes = append(plan, q), scales = append(plan, scale), biases = append(plan, bias);
    return (q4_deltanet_matrix){nil, {rows, cols, bits, Q4_GROUP_SIZE, codes, scales, biases}};
}

static q4_deltanet_raw raw(fixture *f, const char *name, upload_plan *plan) {
    const fixture_tensor_view v = param(f, name, "");
    q4_tensor_view view = v.tensor;
    view.range = append(plan, v);
    return (q4_deltanet_raw){nil, view};
}

static const float *tensor(fixture *f, const char *name, uint32_t rank, const q4_u64 *shape) {
    fixture_tensor_view v = get(f, name);
    require(v.tensor.dtype == Q4_DTYPE_F32 && v.tensor.rank == rank &&
            memcmp(v.tensor.shape, shape, rank * sizeof(*shape)) == 0, "unexpected F32 shape for %s", name);
    return v.data;
}

static void check_close(const char *name, const float *actual, const float *expect, size_t count,
                        double abs_limit, double rel_limit) {
    double maxabs = 0, dsq = 0, refsq = 0;
    for (size_t i = 0; i < count; ++i) {
        require(isfinite(actual[i]) && isfinite(expect[i]), "%s: non-finite element %zu", name, i);
        const double d = (double)actual[i] - expect[i];
        maxabs = fmax(maxabs, fabs(d));
        dsq += d * d;
        refsq += (double)expect[i] * expect[i];
    }
    const double rel = refsq ? sqrt(dsq / refsq) : (dsq ? INFINITY : 0.0);
    printf("%-34s maxabs=%9.3g rel_l2=%9.3g\n", name, maxabs, rel);
    require(maxabs <= abs_limit && rel <= rel_limit, "%s: exceeds maxabs %.3g / relative L2 %.3g", name, abs_limit, rel_limit);
}

static id<MTLBuffer> buffer(id<MTLDevice> device, NSUInteger length) {
    id<MTLBuffer> b = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
    require(b != nil, "could not allocate %lu Metal buffer bytes", (unsigned long)length);
    return b;
}

static void run_capture(Q4DeltaNet *layer, id<MTLCommandQueue> queue, const q4_deltanet_weights *weights,
                        id<MTLBuffer> input, NSUInteger in_offset, id<MTLBuffer> output, NSUInteger out_offset,
                        id<MTLBuffer> state, id<MTLBuffer> scratch, uint32_t tokens,
                        id<MTLBuffer> prefix, NSUInteger prefix_offset) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    const BOOL ok = prefix
        ? [layer encode:enc weights:weights input:input inputOffset:in_offset output:output outputOffset:out_offset
                   state:state workspace:scratch prefixLog:prefix prefixOffset:prefix_offset tokens:tokens]
        : [layer encode:enc weights:weights input:input inputOffset:in_offset output:output outputOffset:out_offset
                   state:state workspace:scratch tokens:tokens];
    require(ok, "could not encode DeltaNet (%u tokens)", tokens);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    require(cb.status == MTLCommandBufferStatusCompleted, "DeltaNet command failed: %s", cb.error.localizedDescription.UTF8String);
}

static void run(Q4DeltaNet *layer, id<MTLCommandQueue> queue, const q4_deltanet_weights *weights,
                id<MTLBuffer> input, NSUInteger in_offset, id<MTLBuffer> output, NSUInteger out_offset,
                id<MTLBuffer> state, id<MTLBuffer> scratch, uint32_t tokens) {
    run_capture(layer, queue, weights, input, in_offset, output, out_offset, state, scratch, tokens, nil, 0);
}

static void run_restore(Q4DeltaNet *layer, id<MTLCommandQueue> queue,
                        id<MTLBuffer> snapshot, NSUInteger snap_offset,
                        id<MTLBuffer> prefix, NSUInteger prefix_offset,
                        id<MTLBuffer> state, uint32_t keep) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    require([layer encodeRestore:enc snapshot:snapshot snapshotOffset:snap_offset
                       prefixLog:prefix prefixOffset:prefix_offset state:state keep:keep],
            "could not encode DeltaNet restore (keep=%u)", keep);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    require(cb.status == MTLCommandBufferStatusCompleted, "DeltaNet restore failed: %s",
            cb.error.localizedDescription.UTF8String);
}

static void checkpoint_cases(Q4DeltaNet *layer, id<MTLCommandQueue> queue, const q4_deltanet_weights *w,
                             id<MTLBuffer> input, id<MTLBuffer> scratch, NSUInteger row_bytes) {
    enum { Rows = Q4_DELTANET_PREFIX_MAX_TOKENS, Offset = 12, Guard = 16 };
    const NSUInteger state_bytes = layer.stateBytes;
    const NSUInteger log_row_bytes = layer.prefixLogRowBytes;
    require(log_row_bytes > 0 && log_row_bytes < state_bytes, "prefixLogRowBytes (%lu) not compact vs stateBytes (%lu)",
            (unsigned long)log_row_bytes, (unsigned long)state_bytes);
    const NSUInteger arena_bytes = Offset + (Rows - 1) * log_row_bytes + Guard;
    id<MTLBuffer> live = buffer(queue.device, state_bytes);
    id<MTLBuffer> snap = buffer(queue.device, Offset + state_bytes);
    id<MTLBuffer> restored = buffer(queue.device, state_bytes);
    id<MTLBuffer> arena = buffer(queue.device, arena_bytes);
    id<MTLBuffer> output = buffer(queue.device, Rows * row_bytes);
    id<MTLBuffer> expected_output = buffer(queue.device, output.length);
    NSMutableData *states = [NSMutableData dataWithLength:Rows * state_bytes];
    memset(live.contents, 0, state_bytes);
    // An already advanced chunk is shorter than the convolution lookback.
    // Each replayed window must combine surviving history with logged QKV
    // until there are enough new rows to replace it completely.
    run(layer, queue, w, input, 0, output, 0, live, scratch, 2);
    NSData *initial = [NSData dataWithBytes:live.contents length:state_bytes];
    memset(snap.contents, 0xee, Offset);
    memcpy((uint8_t *)snap.contents + Offset, initial.bytes, state_bytes);
    for (unsigned row = 0; row < Rows; ++row) {
        run(layer, queue, w, input, row * row_bytes, expected_output, row * row_bytes, live, scratch, 1);
        memcpy((uint8_t *)states.mutableBytes + row * state_bytes, live.contents, state_bytes);
    }
    const uint8_t *expected = states.bytes;
    uint8_t *slots = arena.contents;
    for (unsigned tokens = 1; tokens <= Rows; ++tokens) {
        memcpy(live.contents, initial.bytes, state_bytes);
        memset(slots, 0xa7, arena_bytes);
        memset(output.contents, 0x5c, output.length);
        run_capture(layer, queue, w, input, 0, output, 0, live, scratch, tokens, arena, Offset);
        require(!memcmp(output.contents, expected_output.contents, tokens * row_bytes),
                "T=%u prefix-log capture changed the forward output", tokens);
        require(!memcmp(live.contents, expected + (tokens - 1) * state_bytes, state_bytes),
                "T=%u prefix-log capture changed the final state", tokens);
        for (NSUInteger i = 0; i < Offset; ++i)
            require(slots[i] == 0xa7, "T=%u prefix log wrote before arena offset", tokens);
        for (NSUInteger i = Offset + (tokens - 1) * log_row_bytes; i < arena_bytes; ++i)
            require(slots[i] == 0xa7, "T=%u prefix log wrote past requested rows", tokens);
        for (unsigned keep = 1; keep < tokens; ++keep) {
            memset(restored.contents, 0x33, state_bytes);
            run_restore(layer, queue, snap, Offset, arena, Offset, restored, keep);
            require(!memcmp(restored.contents, expected + (keep - 1) * state_bytes, state_bytes),
                    "T=%u keep=%u prefix-log replay differs from sequential prefix", tokens, keep);
        }
        if (tokens == Rows) {
            // Also verify in-place replay (snapshot == state, snapshotOffset == 0).
            memcpy(restored.contents, initial.bytes, state_bytes);
            run_restore(layer, queue, restored, 0, arena, Offset, restored, 3);
            require(!memcmp(restored.contents, expected + 2 * state_bytes, state_bytes),
                    "in-place prefix-log replay differs from sequential prefix");
        }
    }

    // Two ordered odd chunks in the *same* command buffer use disjoint
    // slices of the prefix-log arena while reusing live state and scratch.
    enum { First = 3 };
    memcpy(live.contents, initial.bytes, state_bytes);
    memset(slots, 0xa7, arena_bytes);
    id<MTLCommandBuffer> chunks = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [chunks computeCommandEncoder];
    require([layer encode:encoder weights:w input:input inputOffset:0 output:output outputOffset:0
                    state:live workspace:scratch prefixLog:arena prefixOffset:Offset tokens:First] &&
            [layer encode:encoder weights:w input:input inputOffset:First * row_bytes
                   output:output outputOffset:First * row_bytes state:live workspace:scratch
                prefixLog:arena prefixOffset:Offset + First * log_row_bytes tokens:Rows - First],
            "could not capture both ordered odd chunks");
    [encoder endEncoding];
    [chunks commit];
    [chunks waitUntilCompleted];
    require(chunks.status == MTLCommandBufferStatusCompleted, "DeltaNet ordered prefix-log command failed");
    require(!memcmp(output.contents, expected_output.contents, Rows * row_bytes) &&
            !memcmp(live.contents, expected + (Rows - 1) * state_bytes, state_bytes),
            "ordered prefix-log chunks changed output or final state");
    for (NSUInteger j = 0; j < log_row_bytes; ++j)
        require(slots[Offset + (First - 1) * log_row_bytes + j] == 0xa7,
                "first chunk wrote a prefix-log row for its final token");
    for (unsigned keep = 1; keep < First; ++keep) {
        run_restore(layer, queue, snap, Offset, arena, Offset, restored, keep);
        require(!memcmp(restored.contents, expected + (keep - 1) * state_bytes, state_bytes),
                "ordered chunk 1 replay wrong at keep=%u", keep);
    }
    memcpy((uint8_t *)snap.contents + Offset, expected + (First - 1) * state_bytes, state_bytes);
    for (unsigned keep = 1; keep < Rows - First; ++keep) {
        run_restore(layer, queue, snap, Offset, arena, Offset + First * log_row_bytes, restored, keep);
        require(!memcmp(restored.contents, expected + (First + keep - 1) * state_bytes, state_bytes),
                "ordered chunk 2 replay wrong at keep=%u", keep);
    }

    // A B1 caller can pass an empty slice: no GPU slot is bound or written.
    memcpy(live.contents, initial.bytes, state_bytes);
    run_capture(layer, queue, w, input, 0, output, 0, live, scratch, 1, arena, arena_bytes);
    require(!memcmp(live.contents, expected, state_bytes), "B1 with empty prefix-log span changed live state");

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    require(![layer encode:enc weights:w input:input inputOffset:0 output:output outputOffset:0
                     state:live workspace:scratch prefixLog:arena prefixOffset:Offset + 2 tokens:2],
            "misaligned DeltaNet prefix-log span accepted");
    require(![layer encode:enc weights:w input:input inputOffset:0 output:output outputOffset:0
                     state:live workspace:scratch prefixLog:arena prefixOffset:arena_bytes - log_row_bytes + 4 tokens:2],
            "undersized DeltaNet prefix-log span accepted");
    require(![layer encode:enc weights:w input:input inputOffset:0 output:output outputOffset:0
                     state:live workspace:scratch prefixLog:nil prefixOffset:Offset tokens:2],
            "offset without DeltaNet prefix-log buffer accepted");
    require(![layer encode:enc weights:w input:input inputOffset:0 output:output outputOffset:0
                     state:live workspace:scratch prefixLog:live prefixOffset:0 tokens:2],
            "DeltaNet accepted overwriting live state with prefix log");
    require(![layer encodeRestore:enc snapshot:snap snapshotOffset:Offset prefixLog:arena prefixOffset:Offset state:restored keep:0],
            "encodeRestore accepted keep=0");
    require(![layer encodeRestore:enc snapshot:snap snapshotOffset:Offset prefixLog:arena prefixOffset:Offset state:restored keep:Rows],
            "encodeRestore accepted keep>=Rows");
    require(![layer encodeRestore:enc snapshot:restored snapshotOffset:4 prefixLog:arena prefixOffset:Offset state:restored keep:1],
            "encodeRestore accepted aliased snapshot==state with nonzero offset");
    [enc endEncoding];
    puts("DeltaNet prefix-log replay: T=1..8, every nonfinal keep, outputs and complete states bitwise, guards intact");
}

int main(int argc, const char *argv[]) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s metallib L00-fixture-dir L00-packed-oracle-dir\n", argv[0]);
        return 2;
    }
    @autoreleasepool {
        fixture *source = open_fixture(argv[2]), *oracle = open_fixture(argv[3]);
        fixture_identity sid = fixture_get_identity(source), oid = fixture_get_identity(oracle);
        require(sid.layer == 0 && oid.layer == 0 && !memcmp(sid.pack_id, oid.pack_id, sizeof(sid.pack_id)),
                "expected L00 fixture and packed oracle with the same pack identity");

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        require(device != nil, "no Metal device");
        printf("Metal device: %s, native Qwen4 L00, T=8\n", device.name.UTF8String);
        NSError *error = nil;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
        require(library != nil, "loading Metal library: %s", error.localizedDescription.UTF8String);
        // phase2/fixtures/common/config.json, Qwen4-35B-A3B text_config.
        enum { T = 8, H = 2048, KH = 16, VH = 32, D = 128, CV = 4, V = VH * D, C = 2 * KH * D + V };
        q4_deltanet_shape shape = {.hidden = H, .key_heads = KH, .value_heads = VH,
                                  .key_dim = D, .value_dim = D, .conv_width = CV, .rms_epsilon = 1e-6f};
        Q4DeltaNet *layer = [[Q4DeltaNet alloc] initWithDevice:device library:library shape:shape error:&error];
        require(layer != nil, "creating DeltaNet: %s", error.localizedDescription.UTF8String);

        upload_plan upload = {0};
        q4_deltanet_weights w;
        w.qkv = packed(source, "in_proj_qkv.weight", C, H, 4, &upload);
        w.z = packed(source, "in_proj_z.weight", V, H, 4, &upload);
        w.beta = packed(source, "in_proj_b.weight", VH, H, 8, &upload);
        w.alpha = packed(source, "in_proj_a.weight", VH, H, 8, &upload);
        w.out = packed(source, "out_proj.weight", H, V, 4, &upload);
        w.conv = raw(source, "conv1d.weight", &upload);
        w.a_log = raw(source, "A_log", &upload);
        w.dt_bias = raw(source, "dt_bias", &upload);
        w.norm = raw(source, "norm.weight", &upload);
        id<MTLBuffer> weights = buffer(device, upload.bytes);
        for (size_t i = 0; i < upload.count; ++i)
            memcpy((char *)weights.contents + upload.parts[i].dest.offset, upload.parts[i].source, upload.parts[i].dest.bytes);
        w.qkv.buffer = w.z.buffer = w.beta.buffer = w.alpha.buffer = w.out.buffer = weights;
        w.conv.buffer = w.a_log.buffer = w.dt_bias.buffer = w.norm.buffer = weights;
        fixture_close(source);

        const NSUInteger row_bytes = H * sizeof(float), total = T * row_bytes;
        const q4_u64 io_shape[] = {1, T, H};
        const float *x = tensor(oracle, "attn.in", 3, io_shape);
        const float *ref = tensor(oracle, "attn.out", 3, io_shape);
        id<MTLBuffer> input = buffer(device, total), whole = buffer(device, total);
        id<MTLBuffer> streaming = buffer(device, total), chunked = buffer(device, total);
        memcpy(input.contents, x, total);
        memcpy(chunked.contents, x, total);
        id<MTLBuffer> full_state = buffer(device, layer.stateBytes), step_state = buffer(device, layer.stateBytes);
        id<MTLBuffer> chunk_state = buffer(device, layer.stateBytes);
        memset(full_state.contents, 0, layer.stateBytes);
        memset(step_state.contents, 0, layer.stateBytes);
        memset(chunk_state.contents, 0, layer.stateBytes);
        id<MTLBuffer> scratch = buffer(device, [layer workspaceBytesForTokens:T]);
        id<MTLCommandQueue> queue = [device newCommandQueue];
        require(queue != nil, "could not create command queue");

        run(layer, queue, &w, input, 0, whole, 0, full_state, scratch, T);
        puts("Candidate vs independent packed CPU FP32:");
        const struct { Q4DeltaNetStage stage; const char *name; q4_u32 rank; q4_u64 dims[3]; } traces[] = {
            {Q4DeltaNetQKV, "attn.in_proj_qkv.out", 3, {1, T, C}},
            {Q4DeltaNetZ, "attn.in_proj_z.out", 3, {1, T, V}},
            {Q4DeltaNetBetaLogits, "attn.in_proj_b.out", 3, {1, T, VH}},
            {Q4DeltaNetAlphaLogits, "attn.in_proj_a.out", 3, {1, T, VH}},
            {Q4DeltaNetBeforeNorm, "attn.norm.in", 2, {T * VH, D}},
            {Q4DeltaNetAfterNorm, "attn.norm.out", 2, {T * VH, D}},
            {Q4DeltaNetAfterNorm, "attn.out_proj.in", 3, {1, T, V}},
        };
        for (unsigned i = 0; i < sizeof(traces) / sizeof(traces[0]); ++i) {
            const q4_range range = [layer workspaceRangeForStage:traces[i].stage tokens:T];
            size_t count = 1;
            for (unsigned a = 0; a < traces[i].rank; ++a) count *= traces[i].dims[a];
            require(range.bytes == count * sizeof(float), "unexpected scratch size for %s", traces[i].name);
            check_close(traces[i].name, (const float *)((const char *)scratch.contents + range.offset),
                        tensor(oracle, traces[i].name, traces[i].rank, traces[i].dims), count, 0.0001, 0.00001);
        }
        check_close("attn.out_proj.out", whole.contents, tensor(oracle, "attn.out_proj.out", 3, io_shape),
                    T * H, 0.0001, 0.00001);
        check_close("attn.out", whole.contents, ref, T * H, 0.0001, 0.00001);
        puts("Source BF16 attention drift: unavailable (fixture's BF16 reference is layer output, not an attention tap).");

        const size_t state_elements = VH * D * D, history_elements = (CV - 1) * C;
        require(layer.stateBytes == (state_elements + history_elements) * sizeof(float), "incorrect DeltaNet state layout");
        const q4_range qkv_range = [layer workspaceRangeForStage:Q4DeltaNetQKV tokens:T];
        const float *qkv = (const float *)((const char *)scratch.contents + qkv_range.offset);
        check_close("history vs last raw QKV rows", (const float *)full_state.contents + state_elements,
                    qkv + (T - CV + 1) * C, history_elements, 0, 0);

        for (uint32_t t = 0; t < T; ++t)
            run(layer, queue, &w, input, t * row_bytes, streaming, t * row_bytes, step_state, scratch, 1);
        // Split into pieces both shorter than and as long as the causal history,
        // while also passing the same buffer as input and output.
        const uint32_t splits[] = {2, 3, 3};
        uint32_t offset = 0;
        for (unsigned i = 0; i < sizeof(splits) / sizeof(splits[0]); ++i) {
            run(layer, queue, &w, chunked, offset * row_bytes, chunked, offset * row_bytes, chunk_state, scratch, splits[i]);
            offset += splits[i];
        }
        puts("Stateful GPU execution vs one GPU prefill:");
        check_close("T=1 x 8 output", streaming.contents, whole.contents, T * H, 2e-6, 2e-6);
        check_close("T=1 x 8 final state", step_state.contents, full_state.contents, state_elements + history_elements, 2e-6, 2e-6);
        check_close("2+3+3 in-place output", chunked.contents, whole.contents, T * H, 2e-6, 2e-6);
        check_close("2+3+3 final state", chunk_state.contents, full_state.contents, state_elements + history_elements, 2e-6, 2e-6);
        checkpoint_cases(layer, queue, &w, input, scratch, row_bytes);
        fixture_close(oracle);
        puts("DeltaNet L00 checks passed");
    }
    return 0;
}
