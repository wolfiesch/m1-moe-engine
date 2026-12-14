#import "../../../src/kernels/dense_affine.h"
#import "../../../src/runtime/cpu_assist.h"
#import "../../../src/runtime/cpu_z.h"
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

    // Session capture inside one ordinary append: the complete state after every keep of T=1..8 (once together with
    // a prefix log), stored in the stateBytes layout at an offset, with the append's output and final state unchanged
    // and nothing written outside the slot.
    const NSUInteger capture_bytes = Offset + state_bytes + Guard;
    id<MTLBuffer> captured = buffer(queue.device, capture_bytes);
    uint8_t *cap = captured.contents;
    for (unsigned tokens = 1; tokens <= Rows; ++tokens) {
        for (unsigned keep = 1; keep <= tokens; ++keep) {
            const BOOL logged = tokens == Rows && keep == 5;
            memcpy(live.contents, initial.bytes, state_bytes);
            memset(cap, 0xa7, capture_bytes);
            memset(output.contents, 0x5c, output.length);
            q4_deltanet_set_session_capture(captured, Offset, keep);
            run_capture(layer, queue, w, input, 0, output, 0, live, scratch, tokens, logged ? arena : nil, logged ? Offset : 0);
            q4_deltanet_set_session_capture(nil, 0, 0);
            require(!memcmp(output.contents, expected_output.contents, tokens * row_bytes),
                    "T=%u keep=%u session capture changed the forward output", tokens, keep);
            require(!memcmp(live.contents, expected + (tokens - 1) * state_bytes, state_bytes),
                    "T=%u keep=%u session capture changed the final state", tokens, keep);
            require(!memcmp(cap + Offset, expected + (keep - 1) * state_bytes, state_bytes),
                    "T=%u keep=%u captured state differs from the sequential prefix", tokens, keep);
            for (NSUInteger i = 0; i < Offset; ++i) require(cap[i] == 0xa7, "T=%u keep=%u capture wrote before its offset", tokens, keep);
            for (NSUInteger i = Offset + state_bytes; i < capture_bytes; ++i)
                require(cap[i] == 0xa7, "T=%u keep=%u capture wrote past stateBytes", tokens, keep);
        }
    }
    memcpy(live.contents, initial.bytes, state_bytes);
    memset(cap, 0xa7, capture_bytes);
    run(layer, queue, w, input, 0, output, 0, live, scratch, Rows);
    for (NSUInteger i = 0; i < capture_bytes; ++i) require(cap[i] == 0xa7, "a disarmed session capture wrote its slot");
    puts("DeltaNet session capture: T=1..8, every keep 1..T, captured and final states and outputs bitwise, guards intact");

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
    const struct { __unsafe_unretained id<MTLBuffer> buffer; NSUInteger offset; uint32_t keep; const char *what; } bad[] = {
        {captured, Offset, 0, "keep=0"}, {captured, Offset, 3, "keep > tokens"}, {captured, Offset + 2, 1, "a misaligned offset"},
        {captured, capture_bytes - state_bytes + 4, 1, "an undersized span"}, {live, 0, 1, "the live state"},
        {scratch, 0, 1, "the workspace"}, {nil, Offset, 1, "an offset without a buffer"}, {nil, 0, 1, "a keep without a buffer"}};
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); ++i) {
        q4_deltanet_set_session_capture(bad[i].buffer, bad[i].offset, bad[i].keep);
        const BOOL accepted = [layer encode:enc weights:w input:input inputOffset:0 output:output outputOffset:0
                                      state:live workspace:scratch tokens:2];
        q4_deltanet_set_session_capture(nil, 0, 0);
        require(!accepted, "DeltaNet accepted a session capture with %s", bad[i].what);
    }
    [enc endEncoding];
    puts("DeltaNet prefix-log replay: T=1..8, every nonfinal keep, outputs and complete states bitwise, guards intact");
}

/* ---- wide prefill with the z product on the CPU ------------------------------------------------------------------
 * The streaming prefill multiplies the layer input by the z weights with the CPU (Accelerate) while the GPU runs the
 * rest of the layer. The GPU reference runs the whole wide layer on the GPU in tiles; the CPU-assisted run expands
 * the z weights, has each tile's z product started by a signal from the GPU, and makes the first kernel that reads z
 * wait for it. Nothing in the recurrence reads z, so the state must match bit for bit; z and the layer output differ
 * only by the order of the K = 2048 sums. */
enum { WideHidden = 2048, WideZWidth = 4096, WideWatchdogSeconds = 60 };

static dispatch_block_t arm_watchdog(const char *what) {
    dispatch_block_t timeout = dispatch_block_create(0, ^{
        fprintf(stderr, "%s: still blocked after %d s\n", what, WideWatchdogSeconds);
        _exit(1);
    });
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)WideWatchdogSeconds * NSEC_PER_SEC),
                   dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), timeout);
    return timeout;
}

static void disarm_watchdog(dispatch_block_t timeout) { dispatch_block_cancel(timeout); }

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    Q4DeltaNet *layer;
    const q4_deltanet_weights *weights;
} wide_env;

static id<MTLCommandBuffer> new_command_buffer(const wide_env *env) {
    id<MTLCommandBuffer> cb = [env->queue commandBuffer];
    require(cb != nil, "could not create a command buffer");
    return cb;
}

static void require_completed(id<MTLCommandBuffer> cb, const char *what) {
    [cb waitUntilCompleted];
    require(cb.status == MTLCommandBufferStatusCompleted, "%s: command buffer failed: %s", what,
            cb.error.localizedDescription.UTF8String);
}

static Q4DenseAffine *new_dense(const wide_env *env, BOOL hostReadable) {
    NSError *error = nil;
    Q4DenseAffine *dense = [[Q4DenseAffine alloc] initWithDevice:env->device library:env->library error:&error];
    require(dense != nil, "creating the dense GEMM helper: %s", error.localizedDescription.UTF8String);
    dense.hostReadable = hostReadable;
    return dense;
}

static size_t total_tokens(const uint32_t *tiles, size_t count) {
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) total += tiles[i];
    return total;
}

static uint32_t widest_tile(const uint32_t *tiles, size_t count) {
    uint32_t widest = 0;
    for (size_t i = 0; i < count; ++i) widest = MAX(widest, tiles[i]);
    return widest;
}

/* The whole layer on the GPU, one command buffer per tile. Copies each tile's z product out of the workspace. */
static void wide_gpu_layer(const wide_env *env, Q4DenseAffine *dense, id<MTLBuffer> input, const uint32_t *tiles,
                           size_t count, id<MTLBuffer> output, id<MTLBuffer> state, id<MTLBuffer> zOut) {
    id<MTLBuffer> scratch = buffer(env->device, [env->layer workspaceBytesForTokens:widest_tile(tiles, count)]);
    size_t first = 0;
    for (size_t i = 0; i < count; ++i) {
        id<MTLCommandBuffer> cb = new_command_buffer(env);
        require([env->layer encodeWide:cb dense:dense weights:env->weights input:input
                           inputOffset:first * WideHidden * sizeof(float) output:output
                          outputOffset:first * WideHidden * sizeof(float) state:state workspace:scratch tokens:tiles[i]],
                "could not encode GPU wide tile %zu", i);
        [cb commit];
        require_completed(cb, "GPU wide tile");
        const q4_range z = [env->layer workspaceRangeForStage:Q4DeltaNetZ tokens:tiles[i]];
        memcpy((char *)zOut.contents + first * WideZWidth * sizeof(float), (const char *)scratch.contents + z.offset,
               (size_t)tiles[i] * WideZWidth * sizeof(float));
        first += tiles[i];
    }
}

/* What the streaming prefill encodes for one DeltaNet layer with the CPU z product, without a host wait between its
 * command buffers: one for the z weights that also starts tile 0's job, one per further tile that starts its job, one
 * for the other weights, and one per tile that joins on its job before the first kernel that reads z. */
typedef struct {
    id<MTLCommandBuffer> cbs[16];
    size_t count;
    uint64_t tickets[8];
    id<MTLBuffer> scratch;
} wide_cpu_plan;

static void wide_cpu_submit(const wide_env *env, M1CpuAssist *assist, Q4DenseAffine *dense, id<MTLBuffer> input,
                            const uint32_t *tiles, size_t count, id<MTLBuffer> zOut, _Atomic uint64_t *busyNs,
                            wide_cpu_plan *plan) {
    require(count <= 8, "too many tiles");
    id<MTLCommandBuffer> cb = new_command_buffer(env);
    require([env->layer encodeWideExpand:cb dense:dense weights:env->weights zOnly:YES], "could not expand the z weights");
    id<MTLBuffer> zWeights = nil;
    NSUInteger zWeightsOffset = 0;
    uint32_t zRows = 0, zCols = 0;
    require([dense slot:env->layer.wideZSlot buffer:&zWeights offset:&zWeightsOffset rows:&zRows columns:&zCols] &&
            zRows == WideZWidth && zCols == WideHidden, "the CPU cannot read the z weights");
    size_t first = 0;
    for (size_t i = 0; i < count; ++i) {
        if (i) cb = new_command_buffer(env);
        plan->tickets[i] = m1_cpu_z_submit(assist, cb, input, first * WideHidden * sizeof(float), zWeights,
                                           zWeightsOffset, zOut, first * WideZWidth * sizeof(float), tiles[i], zRows,
                                           zCols, busyNs);
        plan->cbs[plan->count++] = cb;
        [cb commit];
        first += tiles[i];
    }
    plan->scratch = buffer(env->device, [env->layer workspaceBytesForTokens:widest_tile(tiles, count)]);
    cb = new_command_buffer(env);
    require([env->layer encodeWideExpand:cb dense:dense weights:env->weights zOnly:NO], "could not expand the weights");
    plan->cbs[plan->count++] = cb;
    [cb commit];
}

/* Encodes tile `index` of the layer, joined on its job. Returns NO when the layer cannot be encoded; the buffer is
 * committed only on success. `outputSkew` misaligns the output offset, which makes the layer refuse the tile. */
static BOOL wide_cpu_tile(const wide_env *env, M1CpuAssist *assist, Q4DenseAffine *dense, wide_cpu_plan *plan,
                          id<MTLBuffer> input, const uint32_t *tiles, size_t index, id<MTLBuffer> output,
                          id<MTLBuffer> state, id<MTLBuffer> zOut, NSUInteger outputSkew) {
    size_t first = 0;
    for (size_t i = 0; i < index; ++i) first += tiles[i];
    id<MTLCommandBuffer> cb = new_command_buffer(env);
    const uint64_t ticket = plan->tickets[index];
    const BOOL ok = [env->layer encodeWide:cb dense:dense weights:env->weights input:input
                               inputOffset:first * WideHidden * sizeof(float) output:output
                              outputOffset:first * WideHidden * sizeof(float) + outputSkew state:state
                                 workspace:plan->scratch tokens:tiles[index]
                                 externalZ:zOut zOffset:first * WideZWidth * sizeof(float)
                                beforeNorm:^(id<MTLCommandBuffer> c) { [assist encodeJoin:ticket inCommandBuffer:c]; }];
    if (!ok) return NO;
    plan->cbs[plan->count++] = cb;
    [cb commit];
    return YES;
}

static void wide_cpu_wait(wide_cpu_plan *plan, const char *what) {
    for (size_t i = 0; i < plan->count; ++i) require_completed(plan->cbs[i], what);
}

/* z: largest error against the largest reference value, and root mean square error against the reference's rms. */
static void compare_wide(const char *name, const float *actual, const float *expect, size_t count, double max_limit,
                         double rms_limit) {
    double peak = 0, maxabs = 0, dsq = 0, refsq = 0;
    size_t differing = 0;
    for (size_t i = 0; i < count; ++i) {
        require(isfinite(actual[i]) && isfinite(expect[i]), "%s: non-finite element %zu", name, i);
        const double d = (double)actual[i] - expect[i];
        differing += actual[i] != expect[i];
        peak = fmax(peak, fabs((double)expect[i]));
        maxabs = fmax(maxabs, fabs(d));
        dsq += d * d;
        refsq += (double)expect[i] * expect[i];
    }
    const double max_rel = peak ? maxabs / peak : (maxabs ? INFINITY : 0.0);
    const double rms_rel = refsq ? sqrt(dsq / refsq) : (dsq ? INFINITY : 0.0);
    printf("%-34s max |d|/max|ref|=%9.3g rms rel=%9.3g (%zu of %zu differ; [0]=%.7g vs %.7g)\n", name, max_rel, rms_rel,
           differing, count, actual[0], expect[0]);
    require(max_rel <= max_limit && rms_rel <= rms_limit, "%s: exceeds %.3g (max) / %.3g (rms)", name, max_limit, rms_limit);
}

static void fill_unwritten(id<MTLBuffer> b) { memset(b.contents, 0xff, b.length); } /* 0xffffffff is a NaN */

static void fill_input(id<MTLBuffer> b, size_t count) {
    float *x = b.contents;
    uint64_t s = 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < count; ++i) {
        float sum = 0;
        for (int k = 0; k < 4; ++k) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            sum += (float)(s >> 40) / (float)(1 << 24) - 0.5f;
        }
        x[i] = sum * 1.7f; /* about unit variance */
    }
}

static void wide_cpu_z_cases(const wide_env *env) {
    const uint32_t tilesA[] = {512, 512, 76}, tilesB[] = {37};
    const struct { const uint32_t *tiles; size_t count; const char *label; } configs[] = {
        {tilesA, 3, "tiles 512+512+76"}, {tilesB, 1, "one 37-token tile"}};
    const size_t stateElements = 32 * 128 * 128 + 3 * (2 * 16 * 128 + 32 * 128);
    for (size_t c = 0; c < sizeof(configs) / sizeof(configs[0]); ++c) {
        const uint32_t *tiles = configs[c].tiles;
        const size_t count = configs[c].count, tokens = total_tokens(tiles, count);
        const NSUInteger ioBytes = tokens * WideHidden * sizeof(float), zBytes = tokens * WideZWidth * sizeof(float);
        printf("CPU z product, %s (%zu tokens) vs GPU:\n", configs[c].label, tokens);
        id<MTLBuffer> input = buffer(env->device, ioBytes);
        fill_input(input, tokens * WideHidden);
        id<MTLBuffer> gpuOut = buffer(env->device, ioBytes), cpuOut = buffer(env->device, ioBytes);
        id<MTLBuffer> gpuZ = buffer(env->device, zBytes), cpuZ = buffer(env->device, zBytes);
        id<MTLBuffer> gpuState = buffer(env->device, env->layer.stateBytes);
        id<MTLBuffer> cpuState = buffer(env->device, env->layer.stateBytes);
        require(env->layer.stateBytes >= stateElements * sizeof(float), "unexpected state size");
        memset(gpuState.contents, 0, env->layer.stateBytes);
        memset(cpuState.contents, 0, env->layer.stateBytes);
        fill_unwritten(cpuZ);

        wide_gpu_layer(env, new_dense(env, NO), input, tiles, count, gpuOut, gpuState, gpuZ);

        M1CpuAssist *assist = [[M1CpuAssist alloc] initWithDevice:env->device label:@"test-z"];
        require(assist != nil, "could not create the CPU helper");
        Q4DenseAffine *dense = new_dense(env, YES);
        _Atomic uint64_t busyNs = 0;
        wide_cpu_plan plan = {0};
        dispatch_block_t watchdog = arm_watchdog("CPU-assisted layer");
        wide_cpu_submit(env, assist, dense, input, tiles, count, cpuZ, &busyNs, &plan);
        for (size_t i = 0; i < count; ++i)
            require(wide_cpu_tile(env, assist, dense, &plan, input, tiles, i, cpuOut, cpuState, cpuZ, 0),
                    "could not encode CPU-assisted tile %zu", i);
        wide_cpu_wait(&plan, "CPU-assisted layer");
        [assist drain];
        disarm_watchdog(watchdog);
        require(atomic_load(&busyNs) > 0, "the CPU did not run the z products");

        compare_wide("z", cpuZ.contents, gpuZ.contents, tokens * WideZWidth, 1e-5, 2e-6);
        {   /* A sample of z in double precision, from the expanded weights the CPU read, bounds each path's own error. */
            id<MTLBuffer> zw = nil;
            NSUInteger zwOffset = 0;
            uint32_t zRows = 0, zCols = 0;
            require([dense slot:env->layer.wideZSlot buffer:&zw offset:&zwOffset rows:&zRows columns:&zCols], "z weights unreadable");
            const float *wz = (const float *)((const char *)zw.contents + zwOffset), *x = input.contents;
            double peak = 0, cpuMax = 0, gpuMax = 0;
            for (size_t t = 0; t < tokens; t += tokens / 5 + 1) {
                for (size_t n = 0; n < WideZWidth; n += 61) {
                    double exact = 0;
                    for (size_t k = 0; k < WideHidden; ++k) exact += (double)x[t * WideHidden + k] * wz[n * WideHidden + k];
                    peak = fmax(peak, fabs(exact));
                    cpuMax = fmax(cpuMax, fabs(((const float *)cpuZ.contents)[t * WideZWidth + n] - exact));
                    gpuMax = fmax(gpuMax, fabs(((const float *)gpuZ.contents)[t * WideZWidth + n] - exact));
                }
            }
            printf("%-34s CPU max |d|/max|exact|=%9.3g, GPU %9.3g (sampled, double precision)\n", "z vs exact", cpuMax / peak, gpuMax / peak);
            require(cpuMax / peak < 1e-5 && gpuMax / peak < 1e-5, "z differs from the double precision product");
        }
        compare_wide("layer output", cpuOut.contents, gpuOut.contents, tokens * WideHidden, 1e-4, 2e-5);
        require(memcmp(cpuState.contents, gpuState.contents, env->layer.stateBytes) == 0,
                "the recurrent state and conv history differ from the GPU path");
        puts("recurrent state and conv history: identical");
    }
}

/* Session capture inside a wide prefill tile, on the GPU and with the CPU z product: one 37-token tile (beyond two
 * convolution blocks and four staged update blocks) after a 2-token tile, so the first keeps reach back into the
 * convolution history. The reference interior states replay the reference tile's own convolved rows and gates one
 * row at a time with encodeRestore, whose update arithmetic is that of the wide path, so every keep is compared bit
 * for bit, along with the tile's unchanged output and final state. */
static void wide_tile(const wide_env *env, Q4DenseAffine *dense, id<MTLBuffer> input, NSUInteger inputOffset,
                      id<MTLBuffer> output, id<MTLBuffer> state, id<MTLBuffer> scratch, uint32_t tokens) {
    id<MTLCommandBuffer> cb = new_command_buffer(env);
    require([env->layer encodeWide:cb dense:dense weights:env->weights input:input inputOffset:inputOffset
                            output:output outputOffset:0 state:state workspace:scratch tokens:tokens],
            "could not encode a %u-token wide tile", tokens);
    [cb commit];
    require_completed(cb, "wide tile");
}

static void wide_capture_cases(const wide_env *env) {
    enum { Warm = 2, Tokens = 37, Offset = 12, Guard = 16, Channels = 2 * 16 * 128 + 32 * 128, Heads = 32 };
    Q4DeltaNet *layer = env->layer;
    const NSUInteger stateBytes = layer.stateBytes, logRow = layer.prefixLogRowBytes;
    const NSUInteger rowBytes = WideHidden * sizeof(float), captureBytes = Offset + stateBytes + Guard;
    require(logRow == (2 * Channels + 2 * Heads) * sizeof(float), "unexpected prefix-log row layout");
    id<MTLBuffer> all = buffer(env->device, (Warm + Tokens) * rowBytes), input = buffer(env->device, Tokens * rowBytes);
    fill_input(all, (Warm + Tokens) * WideHidden);
    memcpy(input.contents, (const char *)all.contents + Warm * rowBytes, Tokens * rowBytes);
    Q4DenseAffine *dense = new_dense(env, NO);
    id<MTLBuffer> scratch = buffer(env->device, [layer workspaceBytesForTokens:Tokens]);
    id<MTLBuffer> state = buffer(env->device, stateBytes), output = buffer(env->device, Tokens * rowBytes);
    id<MTLBuffer> refOut = buffer(env->device, Tokens * rowBytes), captured = buffer(env->device, captureBytes);
    memset(state.contents, 0, stateBytes);
    wide_tile(env, dense, all, 0, output, state, scratch, Warm);
    NSData *initial = [NSData dataWithBytes:state.contents length:stateBytes];
    wide_tile(env, dense, input, 0, refOut, state, scratch, Tokens);
    NSData *final = [NSData dataWithBytes:state.contents length:stateBytes];

    // The reference tile's logged inputs: raw QKV rows (stacked with the beta and alpha logits), then the internal
    // convolved and gate scratch, which follow the public stages.
    const q4_range qkv = [layer workspaceRangeForStage:Q4DeltaNetQKV tokens:Tokens];
    const q4_range after = [layer workspaceRangeForStage:Q4DeltaNetAfterNorm tokens:Tokens];
    const NSUInteger convolved = after.offset + after.bytes, gates = convolved + Tokens * Channels * sizeof(float);
    require(gates + Tokens * 2 * Heads * sizeof(float) == [layer workspaceBytesForTokens:Tokens], "unexpected workspace layout");
    id<MTLBuffer> log = buffer(env->device, Tokens * logRow);
    for (size_t t = 0; t < Tokens; ++t) {
        char *row = (char *)log.contents + t * logRow;
        const char *base = scratch.contents;
        memcpy(row, base + qkv.offset + t * (Channels + 2 * Heads) * sizeof(float), Channels * sizeof(float));
        memcpy(row + Channels * sizeof(float), base + convolved + t * Channels * sizeof(float), Channels * sizeof(float));
        memcpy(row + 2 * Channels * sizeof(float), base + gates + t * 2 * Heads * sizeof(float), 2 * Heads * sizeof(float));
    }
    NSMutableData *states = [NSMutableData dataWithLength:(Tokens + 1) * stateBytes];
    uint8_t *expected = states.mutableBytes;
    memcpy(expected, initial.bytes, stateBytes);
    id<MTLBuffer> snapshot = buffer(env->device, stateBytes), next = buffer(env->device, stateBytes);
    for (size_t t = 0; t < Tokens; ++t) {
        memcpy(snapshot.contents, expected + t * stateBytes, stateBytes);
        run_restore(layer, env->queue, snapshot, 0, log, t * logRow, next, 1);
        memcpy(expected + (t + 1) * stateBytes, next.contents, stateBytes);
    }
    require(!memcmp(expected + Tokens * stateBytes, final.bytes, stateBytes), "row-by-row replay misses the wide final state");

    uint8_t *cap = captured.contents;
    for (uint32_t keep = 1; keep <= Tokens; ++keep) {
        memcpy(state.contents, initial.bytes, stateBytes);
        memset(cap, 0xa7, captureBytes);
        q4_deltanet_set_session_capture(captured, Offset, keep);
        wide_tile(env, dense, input, 0, output, state, scratch, Tokens);
        q4_deltanet_set_session_capture(nil, 0, 0);
        require(!memcmp(output.contents, refOut.contents, Tokens * rowBytes), "keep=%u: capture changed the wide output", keep);
        require(!memcmp(state.contents, final.bytes, stateBytes), "keep=%u: capture changed the wide final state", keep);
        require(!memcmp(cap + Offset, expected + keep * stateBytes, stateBytes), "keep=%u: wide captured state differs", keep);
        for (NSUInteger i = 0; i < Offset; ++i) require(cap[i] == 0xa7, "keep=%u: wide capture wrote before its offset", keep);
        for (NSUInteger i = Offset + stateBytes; i < captureBytes; ++i) require(cap[i] == 0xa7, "keep=%u: wide capture overran", keep);
    }
    puts("Wide session capture: 37-token tile, every keep 1..37, captured and final states and output bitwise");

    const uint32_t tiles[] = {Tokens}, keeps[] = {1, 3, 16, 17, Tokens};
    id<MTLBuffer> z = buffer(env->device, Tokens * WideZWidth * sizeof(float));
    for (size_t k = 0; k < sizeof(keeps) / sizeof(keeps[0]); ++k) {
        M1CpuAssist *assist = [[M1CpuAssist alloc] initWithDevice:env->device label:@"test-z-capture"];
        require(assist != nil, "could not create the CPU helper");
        Q4DenseAffine *cpuDense = new_dense(env, YES);
        _Atomic uint64_t busyNs = 0;
        wide_cpu_plan plan = {0};
        memcpy(state.contents, initial.bytes, stateBytes);
        memset(cap, 0xa7, captureBytes);
        fill_unwritten(z);
        dispatch_block_t watchdog = arm_watchdog("CPU-assisted capture");
        wide_cpu_submit(env, assist, cpuDense, input, tiles, 1, z, &busyNs, &plan);
        q4_deltanet_set_session_capture(captured, Offset, keeps[k]);
        const BOOL ok = wide_cpu_tile(env, assist, cpuDense, &plan, input, tiles, 0, output, state, z, 0);
        q4_deltanet_set_session_capture(nil, 0, 0);
        require(ok, "could not encode the CPU-assisted tile with keep=%u", keeps[k]);
        wide_cpu_wait(&plan, "CPU-assisted capture");
        [assist drain];
        disarm_watchdog(watchdog);
        require(!memcmp(state.contents, final.bytes, stateBytes), "keep=%u: capture changed the CPU z final state", keeps[k]);
        require(!memcmp(cap + Offset, expected + keeps[k] * stateBytes, stateBytes), "keep=%u: CPU z captured state differs", keeps[k]);
        for (NSUInteger i = 0; i < Offset; ++i) require(cap[i] == 0xa7, "keep=%u: CPU z capture wrote before its offset", keeps[k]);
        for (NSUInteger i = Offset + stateBytes; i < captureBytes; ++i) require(cap[i] == 0xa7, "keep=%u: CPU z capture overran", keeps[k]);
    }
    puts("CPU z session capture: keeps 1, 3, 16, 17, 37 bitwise");

    id<MTLCommandBuffer> cb = new_command_buffer(env);
    q4_deltanet_set_session_capture(captured, Offset, Tokens + 1);
    const BOOL beyond = [layer encodeWide:cb dense:dense weights:env->weights input:input inputOffset:0 output:output
                             outputOffset:0 state:state workspace:scratch tokens:Tokens];
    q4_deltanet_set_session_capture(state, 0, 1);
    const BOOL aliased = [layer encodeWide:cb dense:dense weights:env->weights input:input inputOffset:0 output:output
                              outputOffset:0 state:state workspace:scratch tokens:Tokens];
    q4_deltanet_set_session_capture(nil, 0, 0);
    require(!beyond && !aliased, "encodeWide accepted a capture past the tile or onto its live state");
}

/* A prefill that fails while CPU jobs are outstanding must return its error without hanging: the error path drains
 * the helper and waits for the command buffers it committed. Three ways to be outstanding. Each case refuses a tile
 * of the layer (as a failed encode does) and then takes that path under a watchdog. */
static void wide_cpu_failure_cases(const wide_env *env) {
    const uint32_t tiles[] = {64, 64};
    const size_t tokens = 128;
    const NSUInteger ioBytes = tokens * WideHidden * sizeof(float), zBytes = tokens * WideZWidth * sizeof(float);
    id<MTLBuffer> input = buffer(env->device, ioBytes);
    fill_input(input, tokens * WideHidden);
    puts("Failure with CPU jobs outstanding:");

    /* 1: the layer is refused after the jobs were submitted and before the trigger buffer was committed. */
    {
        M1CpuAssist *assist = [[M1CpuAssist alloc] initWithDevice:env->device label:@"test-z-fail"];
        id<MTLBuffer> out = buffer(env->device, ioBytes), z = buffer(env->device, zBytes), st = buffer(env->device, env->layer.stateBytes);
        fill_unwritten(z);
        memset(st.contents, 0, env->layer.stateBytes);
        _Atomic uint64_t busyNs = 0;
        wide_cpu_plan plan = {0};
        Q4DenseAffine *dense = new_dense(env, YES);
        id<MTLCommandBuffer> trigger = new_command_buffer(env);
        require([env->layer encodeWideExpand:trigger dense:dense weights:env->weights zOnly:YES], "could not expand z");
        id<MTLBuffer> zw = nil;
        NSUInteger zwOffset = 0;
        uint32_t zRows = 0, zCols = 0;
        require([dense slot:env->layer.wideZSlot buffer:&zw offset:&zwOffset rows:&zRows columns:&zCols], "z weights unreadable");
        plan.tickets[0] = m1_cpu_z_submit(assist, trigger, input, 0, zw, zwOffset, z, 0, tiles[0], zRows, zCols, &busyNs);
        plan.scratch = buffer(env->device, [env->layer workspaceBytesForTokens:tiles[0]]);
        require(!wide_cpu_tile(env, assist, dense, &plan, input, tiles, 0, out, st, z, 2), "the skewed tile was accepted");
        dispatch_block_t watchdog = arm_watchdog("failure with the trigger buffer uncommitted");
        [assist drain];
        disarm_watchdog(watchdog);
        require(atomic_load(&busyNs) == 0, "a job whose trigger buffer was never committed ran on unwritten input");
        const float *zf = z.contents;
        for (size_t i = 0; i < (size_t)tiles[0] * WideZWidth; ++i) require(isnan(zf[i]), "the skipped job wrote output");
        puts("  trigger buffer never committed: error returned, drain skipped the job, no hang");
    }

    /* 2: the trigger buffer and a joining buffer were committed, then a later tile is refused. The job's output must be
     * complete and right once the committed buffers have been waited for. */
    {
        M1CpuAssist *assist = [[M1CpuAssist alloc] initWithDevice:env->device label:@"test-z-fail"];
        id<MTLBuffer> out = buffer(env->device, ioBytes), z = buffer(env->device, zBytes), st = buffer(env->device, env->layer.stateBytes);
        fill_unwritten(z);
        memset(st.contents, 0, env->layer.stateBytes);
        _Atomic uint64_t busyNs = 0;
        wide_cpu_plan plan = {0};
        Q4DenseAffine *dense = new_dense(env, YES);
        wide_cpu_submit(env, assist, dense, input, tiles, 2, z, &busyNs, &plan);
        require(wide_cpu_tile(env, assist, dense, &plan, input, tiles, 0, out, st, z, 0), "could not encode tile 0");
        require(!wide_cpu_tile(env, assist, dense, &plan, input, tiles, 1, out, st, z, 2), "the skewed tile was accepted");
        dispatch_block_t watchdog = arm_watchdog("failure with committed buffers");
        [assist drain];
        wide_cpu_wait(&plan, "committed buffers after a failure");
        disarm_watchdog(watchdog);
        /* drain skips a job whose signal has not arrived and lets the others finish: each tile's product is whole or
         * untouched, never partly written. */
        const float *zf = z.contents;
        for (size_t t = 0, row = 0; t < 2; row += tiles[t++]) {
            size_t written = 0;
            const size_t n = (size_t)tiles[t] * WideZWidth;
            for (size_t i = 0; i < n; ++i) written += !isnan(zf[row * WideZWidth + i]);
            require(written == 0 || written == n, "tile %zu's z product is partly written", t);
        }
        puts("  committed buffers, later tile refused: error returned, buffers completed, no hang");
    }

    /* 3: a buffer that joins on a job was committed while the buffer that triggers the job never will be. The GPU is
     * blocked on the join until drain gives up on the job. */
    {
        M1CpuAssist *assist = [[M1CpuAssist alloc] initWithDevice:env->device label:@"test-z-fail"];
        id<MTLBuffer> z = buffer(env->device, zBytes);
        fill_unwritten(z);
        _Atomic uint64_t busyNs = 0;
        Q4DenseAffine *dense = new_dense(env, YES);
        id<MTLCommandBuffer> trigger = new_command_buffer(env);
        require([env->layer encodeWideExpand:trigger dense:dense weights:env->weights zOnly:YES], "could not expand z");
        id<MTLBuffer> zw = nil;
        NSUInteger zwOffset = 0;
        uint32_t zRows = 0, zCols = 0;
        require([dense slot:env->layer.wideZSlot buffer:&zw offset:&zwOffset rows:&zRows columns:&zCols], "z weights unreadable");
        const uint64_t ticket = m1_cpu_z_submit(assist, trigger, input, 0, zw, zwOffset, z, 0, tiles[0], zRows, zCols, &busyNs);
        id<MTLCommandBuffer> joiner = new_command_buffer(env);
        [assist encodeJoin:ticket inCommandBuffer:joiner];
        [joiner commit];
        dispatch_block_t watchdog = arm_watchdog("join on a job whose trigger never ran");
        [assist drain];
        require_completed(joiner, "joining buffer");
        disarm_watchdog(watchdog);
        require(atomic_load(&busyNs) == 0, "a job whose trigger buffer was never committed ran on unwritten input");
        puts("  join committed, trigger buffer never committed: drain skipped the job, the joining buffer completed");
    }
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
        wide_env wide = {device, queue, library, layer, &w};
        wide_cpu_z_cases(&wide);
        wide_cpu_failure_cases(&wide);
        wide_capture_cases(&wide);
        fixture_close(oracle);
        puts("DeltaNet L00 checks passed");
    }
    return 0;
}
