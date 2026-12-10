#import "../../../src/runtime/txn.h"
#include "../../diff/fixture.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Use an isolated frame source instead of loading 40 sets of weights. All
 * state buffers, sparse caches, appends and blits are real Metal resources. */
enum { Layers = 40, H = 2048, Capacity = 16, Prefix = 3, Branch = 4, T = 8 };
static const NSUInteger rowBytes = H * sizeof(float);

static void need(BOOL ok, NSString *message) {
    if (!ok) {
        fprintf(stderr, "%s\n", message.UTF8String);
        exit(1);
    }
}

static void complete(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    need(cb.status == MTLCommandBufferStatusCompleted, cb.error.localizedDescription ?: @"Metal did not complete");
}

static BOOL sparse_layer(NSUInteger layer) { return layer % 4 == 3; }

@interface FixtureLayers : NSObject
- (instancetype)initWithDevice:(id<MTLDevice>)device library:(id<MTLLibrary>)lib weights:(id<MTLBuffer>)weights
                          views:(q4_sparse_attn_weights)views;
- (const q4_layer_model *)modelAtLayer:(NSUInteger)layer;
- (BOOL)prepareFrame:(q4_layer_frame *)frame layer:(NSUInteger)layer tokens:(uint32_t)tokens
            capacity:(uint32_t)capacity error:(NSError **)error;
@property(nonatomic, readonly) id<MTLBuffer> residentBuffer;
- (id<MTLBuffer>)outputAtLayer:(NSUInteger)layer;
@end

@implementation FixtureLayers {
    Q4DeltaNet *_delta;
    Q4SparseAttention *_sparse;
    q4_layer_model _models[Layers];
    id<MTLBuffer> _states[Layers], _outputs[Layers];
    Q4SparseAttentionCache *_caches[Layers];
}

- (instancetype)initWithDevice:(id<MTLDevice>)device library:(id<MTLLibrary>)lib weights:(id<MTLBuffer>)weights
                          views:(q4_sparse_attn_weights)views {
    if (!(self = [super init])) return nil;
    _residentBuffer = weights;
    NSError *error = nil;
    const q4_deltanet_shape delta = {H, 16, 32, 128, 128, 4, 1e-6f};
    _delta = [[Q4DeltaNet alloc] initWithDevice:device library:lib shape:delta error:&error];
    need(_delta != nil, error.localizedDescription ?: @"DeltaNet fixture initialization failed");
    // L03 native dimensions with a lower budget so this 8-token witness
    // selects scored blocks and consumes the restored partial index tail.
    const q4_sparse_attn_config qsa = {H, 16, 2, 256, 4, 128, 64, 4, 4, 1e-6f, 1e7f};
    _sparse = q4_sparse_attn_create(device, lib, weights, qsa, views, &error);
    need(_sparse != nil, error.localizedDescription ?: @"Sparse fixture initialization failed");
    for (unsigned layer = 0; layer < Layers; ++layer) {
        if (sparse_layer(layer)) {
            _models[layer].sparse = _sparse;
            _caches[layer] = q4_sparse_attn_cache_create(_sparse, Capacity, T, &error);
            _outputs[layer] = [device newBufferWithLength:T * rowBytes options:MTLResourceStorageModeShared];
            need(_caches[layer] && _outputs[layer], error.localizedDescription ?: @"Cannot allocate sparse fixture state");
        } else {
            _models[layer].delta = _delta;
            // A trailing guard catches any copy outside stateBytes.
            _states[layer] = [device newBufferWithLength:_delta.stateBytes + 4 options:MTLResourceStorageModeShared];
            need(_states[layer] != nil, @"Cannot allocate DeltaNet fixture state");
        }
    }
    return self;
}
- (const q4_layer_model *)modelAtLayer:(NSUInteger)layer { return &_models[layer]; }
- (BOOL)prepareFrame:(q4_layer_frame *)frame layer:(NSUInteger)layer tokens:(uint32_t)tokens
            capacity:(uint32_t)capacity error:(NSError **)error {
    (void)error;
    if (capacity != Capacity || !tokens || tokens > T) return NO;
    frame->delta_state = _states[layer];
    frame->sparse_cache = _caches[layer];
    return YES;
}
- (id<MTLBuffer>)outputAtLayer:(NSUInteger)layer { return _outputs[layer]; }
@end

static q4_layer_frame frame(FixtureLayers *layers, unsigned layer) {
    q4_layer_frame f = {0};
    need([layers prepareFrame:&f layer:layer tokens:1 capacity:Capacity error:NULL], @"Invalid fixture layer");
    return f;
}

static fixture *open_fixture(const char *path) {
    fixture *f = NULL;
    char error[256];
    int result = fixture_open(path, &f, error, sizeof(error));
    need(result == FIXTURE_OK, [NSString stringWithFormat:@"%s: %s", path, error]);
    return f;
}

static fixture_tensor_view tensor(fixture *f, const char *name) {
    fixture_tensor_view v;
    need(fixture_tensor(f, name, &v) == FIXTURE_OK, [NSString stringWithFormat:@"Missing tensor %s", name]);
    return v;
}

typedef struct { fixture *f; fixture_tensor_view views[19]; unsigned n; NSUInteger bytes; } Upload;

static q4_tensor_view weight(Upload *u, const char *name, const char *suffix) {
    char key[128];
    snprintf(key, sizeof(key), "layers.3.self_attn.%s%s", name, suffix);
    fixture_tensor_view v = tensor(u->f, key);
    v.tensor.range.offset = (u->bytes + 3) & ~(NSUInteger)3;
    u->bytes = v.tensor.range.offset + v.tensor.range.bytes;
    u->views[u->n++] = v;
    return v.tensor;
}

static q4_affine_view affine(Upload *u, const char *name) {
    const q4_tensor_view q = weight(u, name, ".q"), s = weight(u, name, ".scale"), b = weight(u, name, ".bias");
    const uint32_t cols = (uint32_t)s.shape[1] * Q4_GROUP_SIZE;
    return (q4_affine_view){(uint32_t)q.shape[0], cols, (uint32_t)(q.shape[1] * 8 / cols),
                            Q4_GROUP_SIZE, q.range, s.range, b.range};
}

static FixtureLayers *load_layers(id<MTLDevice> device, id<MTLLibrary> lib, const char *path) {
    Upload u = {.f = open_fixture(path)};
    q4_sparse_attn_weights views;
    views.q_gate = affine(&u, "q_proj.weight");
    views.k = affine(&u, "k_proj.weight");
    views.v = affine(&u, "v_proj.weight");
    views.o = affine(&u, "o_proj.weight");
    views.index_qk = affine(&u, "indexer.index_qk_proj.weight");
    views.q_norm = weight(&u, "q_norm.weight", "");
    views.k_norm = weight(&u, "k_norm.weight", "");
    views.index_q_norm = weight(&u, "indexer.q_layernorm.weight", "");
    views.index_k_norm = weight(&u, "indexer.k_layernorm.weight", "");
    id<MTLBuffer> weights = [device newBufferWithLength:u.bytes options:MTLResourceStorageModeShared];
    need(weights != nil, @"Cannot allocate fixture weights");
    for (unsigned i = 0; i < u.n; ++i) {
        const fixture_tensor_view v = u.views[i];
        memcpy((char *)weights.contents + v.tensor.range.offset, v.data, v.tensor.range.bytes);
    }
    fixture_close(u.f);
    return [[FixtureLayers alloc] initWithDevice:device library:lib weights:weights views:views];
}

static void fill_delta(FixtureLayers *layers, id<MTLCommandBuffer> cb, uint8_t seed) {
    id<MTLBlitCommandEncoder> blit = cb.blitCommandEncoder;
    need(blit != nil, @"Cannot acquire fixture state blit encoder");
    for (unsigned layer = 0; layer < Layers; ++layer) if (!sparse_layer(layer)) {
        id<MTLBuffer> state = frame(layers, layer).delta_state;
        [blit fillBuffer:state range:NSMakeRange(0, state.length) value:(uint8_t)(seed + layer)];
    }
    [blit endEncoding];
}

static void check_delta(FixtureLayers *layers, uint8_t seed, uint8_t guard) {
    for (unsigned layer = 0; layer < Layers; ++layer) if (!sparse_layer(layer)) {
        id<MTLBuffer> state = frame(layers, layer).delta_state;
        const uint8_t *p = state.contents;
        NSUInteger bytes = [layers modelAtLayer:layer]->delta.stateBytes;
        for (NSUInteger pos = 0; pos < state.length; ++pos) {
            const uint8_t want = (uint8_t)((pos < bytes ? seed : guard) + layer);
            if (p[pos] != want) need(NO, [NSString stringWithFormat:@"Wrong DeltaNet byte %lu in layer %u", (unsigned long)pos, layer]);
        }
    }
}

static void append(FixtureLayers *layers, id<MTLCommandBuffer> cb, id<MTLBuffer> input, uint32_t first, uint32_t tokens) {
    NSError *error = nil;
    for (unsigned layer = 0; layer < Layers; ++layer) if (sparse_layer(layer)) {
        Q4SparseAttention *sparse = [layers modelAtLayer:layer]->sparse;
        BOOL ok = q4_sparse_attn_encode(sparse, frame(layers, layer).sparse_cache, cb, first, tokens,
                                       input, first * rowBytes, [layers outputAtLayer:layer], first * rowBytes, nil, 0, &error);
        need(ok, error.localizedDescription ?: @"Sparse append failed");
    }
}

static void check_selected_prefix(Q4NativeTransaction *txn, FixtureLayers *layers, id<MTLCommandQueue> queue,
                                  id<MTLBuffer> clean, id<MTLBuffer> draft, id<MTLBuffer> reference) {
    const uint32_t keep = 2, end = Prefix + keep;
    Q4DeltaNet *delta = [layers modelAtLayer:0]->delta;
    const NSUInteger stateBytes = delta.stateBytes;
    const NSUInteger rowLogBytes = delta.prefixLogRowBytes;
    const NSUInteger expectedRollback = (Layers - Layers / 4) * stateBytes;
    const NSUInteger expected = (Layers - Layers / 4) * (Branch - 1) * rowLogBytes;
    need([Q4NativeTransaction rollbackSnapshotBytesForLayers:(id)layers] == expectedRollback,
         @"Native rollback snapshot sizing must match total DeltaNet stateBytes");
    need(!txn.prefixCheckpointBytes &&
         [Q4NativeTransaction prefixCapacityBytesForLayers:(id)layers tokens:1] == 0 &&
         [Q4NativeTransaction prefixCapacityBytesForLayers:(id)layers tokens:Branch] == expected,
         @"Native prefix sizing must not allocate and must match compact prefix-log geometry");
    memcpy((char *)draft.contents + Prefix * rowBytes, (const char *)clean.contents + Prefix * rowBytes, keep * rowBytes);
    NSError *error = nil;
    id<MTLCommandBuffer> snapshot = queue.commandBuffer;
    append(layers, snapshot, clean, 0, Prefix);
    fill_delta(layers, snapshot, 0x10);
    need([txn begin:snapshot tokens:Branch capacity:Capacity prefixSnapshots:YES error:&error],
         @"Native prefix reservation failed");
    need(txn.prefixCheckpointBytes == expected, @"Native prefix arena differs from planned capacity");
    complete(snapshot);

    // Stage deterministic finite float prefix-log rows for each DeltaNet layer.
    const NSUInteger layerLogBytes = (Branch - 1) * rowLogBytes;
    id<MTLBuffer> staging = [queue.device newBufferWithLength:expected options:MTLResourceStorageModeShared];
    need(staging != nil, @"Could not allocate prefix-log staging buffer");
    const NSUInteger rowFloats = rowLogBytes / sizeof(float);
    const NSUInteger gateFloats = 64; /* 2 * 32 value heads */
    unsigned dIdx = 0;
    for (unsigned layer = 0; layer < Layers; ++layer) if (!sparse_layer(layer)) {
        float *dst = (float *)((uint8_t *)staging.contents + dIdx * layerLogBytes);
        for (unsigned r = 0; r < Branch - 1; ++r) {
            float *row = dst + r * rowFloats;
            for (NSUInteger j = 0; j < rowFloats - gateFloats; ++j)
                row[j] = 0.01f * (float)(((j + r * 17 + layer * 7) % 19) - 9);
            for (NSUInteger h = 0; h < gateFloats; h += 2) {
                row[rowFloats - gateFloats + h] = 0.25f + 0.01f * (float)((h + r + layer) % 50);
                row[rowFloats - gateFloats + h + 1] = 0.60f + 0.005f * (float)((h + r * 3 + layer) % 60);
            }
        }
        ++dIdx;
    }

    id<MTLCommandBuffer> produced = queue.commandBuffer;
    id<MTLBlitCommandEncoder> blit = produced.blitCommandEncoder;
    need(blit != nil, @"Could not stage Delta prefix-log witnesses");
    dIdx = 0;
    for (unsigned layer = 0; layer < Layers; ++layer) {
        q4_layer_frame f = {0};
        need([layers prepareFrame:&f layer:layer tokens:Branch capacity:Capacity error:&error], @"Invalid prefix fixture frame");
        [txn bindPrefixFrame:&f layer:layer];
        if (sparse_layer(layer)) {
            need(!f.delta_prefix_log && !f.delta_prefix_log_offset, @"Bound Delta prefix log to sparse layer");
        } else {
            need(f.delta_prefix_log.storageMode == MTLStorageModePrivate && f.delta_prefix_log_offset % 4 == 0 &&
                 f.delta_prefix_log_offset + layerLogBytes <= f.delta_prefix_log.length,
                 @"Native Delta prefix-log span invalid");
            [blit copyFromBuffer:staging sourceOffset:dIdx * layerLogBytes
                        toBuffer:f.delta_prefix_log destinationOffset:f.delta_prefix_log_offset size:layerLogBytes];
            ++dIdx;
        }
    }
    [blit endEncoding];
    fill_delta(layers, produced, 0xa0);
    append(layers, produced, draft, Prefix, Branch);
    need(![txn sealPrefixAfterCommand:produced error:&error], @"Sealed an incomplete Delta prefix-log producer");
    complete(produced);

    id<MTLCommandBuffer> restore = queue.commandBuffer;
    need(![txn restorePrefix:keep command:restore error:&error], @"Selected a prefix without sealing producer completion");
    need([txn sealPrefixAfterCommand:produced error:&error], @"Could not seal a completed second command on the original queue");
    id<MTLCommandQueue> otherQueue = queue.device.newCommandQueue;
    need(otherQueue && ![txn restorePrefix:keep command:otherQueue.commandBuffer error:&error],
         @"Restored a prefix on a different queue");
    MTLCommandBufferDescriptor *unretained = [MTLCommandBufferDescriptor new];
    unretained.retainedReferences = NO;
    id<MTLCommandBuffer> unsafeRestore = [queue commandBufferWithDescriptor:unretained];
    need(unsafeRestore && ![txn restorePrefix:keep command:unsafeRestore error:&error],
         @"Restored a prefix with unretained references");
    need(![txn restorePrefix:0 command:restore error:&error] && ![txn restorePrefix:Branch command:restore error:&error],
         @"Partial native prefix accepted a zero or full branch");
    need([txn restorePrefix:keep command:restore error:&error], @"Native prefix selection failed");
    append(layers, restore, clean, end, T - end);
    complete(restore);

    // Verify every DeltaNet layer matches an independent direct encodeRestore from the 0x10+layer snapshot,
    // and that the trailing 4-byte guard in each state buffer remains 0xa0+layer.
    id<MTLBuffer> refSnap = [queue.device newBufferWithLength:stateBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> refState = [queue.device newBufferWithLength:stateBytes options:MTLResourceStorageModeShared];
    need(refSnap && refState, @"Could not allocate reference replay buffers");
    dIdx = 0;
    for (unsigned layer = 0; layer < Layers; ++layer) if (!sparse_layer(layer)) {
        memset(refSnap.contents, (uint8_t)(0x10 + layer), stateBytes);
        id<MTLCommandBuffer> rcb = queue.commandBuffer;
        id<MTLComputeCommandEncoder> renc = rcb.computeCommandEncoder;
        need([delta encodeRestore:renc snapshot:refSnap snapshotOffset:0
                        prefixLog:staging prefixOffset:dIdx * layerLogBytes state:refState keep:keep],
             @"Reference DeltaNet encodeRestore failed");
        [renc endEncoding];
        complete(rcb);
        id<MTLBuffer> actual = frame(layers, layer).delta_state;
        need(!memcmp(actual.contents, refState.contents, stateBytes),
             [NSString stringWithFormat:@"Replayed DeltaNet state mismatch in layer %u", layer]);
        const uint8_t *guard = (const uint8_t *)actual.contents + stateBytes;
        for (NSUInteger g = 0; g < actual.length - stateBytes; ++g)
            need(guard[g] == (uint8_t)(0xa0 + layer),
                 [NSString stringWithFormat:@"DeltaNet replay overwrote trailing guard in layer %u", layer]);
        ++dIdx;
    }
    for (unsigned layer = 0; layer < Layers; ++layer) if (sparse_layer(layer))
        need(!memcmp([layers outputAtLayer:layer].contents, reference.contents, T * rowBytes),
             @"Native selected prefix without replay differs from the independent sparse sequence");

    // Verify resetForNewSequence retains the snapshot and prefix-log arenas when idle/completed.
    need([txn resetForNewSequence], @"resetForNewSequence failed after completed restore");
    need(txn.prefixCheckpointBytes == expected, @"resetForNewSequence dropped retained prefix arena");
    id<MTLCommandBuffer> reuse = queue.commandBuffer;
    need([txn begin:reuse tokens:Branch capacity:Capacity prefixSnapshots:YES error:&error],
         @"Could not begin new branch after resetForNewSequence");
    need(txn.prefixCheckpointBytes == expected, @"Reuse branch reallocated prefix arena");
    complete(reuse);
    need([txn commit:&error], @"Commit failed after resetForNewSequence reuse");
    need([txn resetForNewSequence], @"resetForNewSequence failed from Ready state");
    puts("Native prefix-log replay & resetForNewSequence: all 30 DeltaNet states bitwise, guards and arena reuse intact.");
}

static void check_fused_restart(Q4NativeTransaction *txn, FixtureLayers *layers, id<MTLCommandQueue> queue,
                                id<MTLBuffer> clean, id<MTLBuffer> draft, id<MTLBuffer> reference) {
    NSError *error = nil;
    id<MTLCommandBuffer> cmd = queue.commandBuffer;
    need(![txn restartFromSnapshotOnCommand:cmd tokens:Branch capacity:Capacity prefixSnapshots:NO error:&error],
         @"Fused restart succeeded without an active branch");

    // Seed prefix state (0x10) and open a draft branch that mutates DeltaNet (0x80) and sparse outputs.
    append(layers, cmd, clean, 0, Prefix);
    fill_delta(layers, cmd, 0x10);
    need([txn begin:cmd tokens:Branch capacity:Capacity prefixSnapshots:NO error:&error],
         @"Could not begin draft branch for fused restart");
    fill_delta(layers, cmd, 0x80);
    append(layers, cmd, draft, Prefix, Branch);
    complete(cmd);

    // Reject invalid width before performing the real fused restart.
    cmd = queue.commandBuffer;
    need(![txn restartFromSnapshotOnCommand:cmd tokens:0 capacity:Capacity prefixSnapshots:NO error:&error],
         @"Fused restart accepted zero width");

    // Fused rollback -> verify restart on one CB: restores 0x10 snapshot and opens a new Branch reservation.
    need([txn restartFromSnapshotOnCommand:cmd tokens:Branch capacity:Capacity prefixSnapshots:NO error:&error],
         error.localizedDescription ?: @"Fused restartFromSnapshotOnCommand failed");
    complete(cmd);
    check_delta(layers, 0x10, 0x80);

    // Mutate inside the restarted verify branch, then rollback again to confirm the reused snapshot stayed intact.
    cmd = queue.commandBuffer;
    fill_delta(layers, cmd, 0x55);
    append(layers, cmd, draft, Prefix, Branch);
    complete(cmd);
    cmd = queue.commandBuffer;
    need([txn rollback:cmd error:&error], @"Second rollback after fused restart failed");
    append(layers, cmd, clean, Prefix, T - Prefix);
    complete(cmd);
    check_delta(layers, 0x10, 0x55);
    for (unsigned layer = 0; layer < Layers; ++layer) if (sparse_layer(layer))
        need(!memcmp([layers outputAtLayer:layer].contents, reference.contents, T * rowBytes),
             [NSString stringWithFormat:@"Fused restart sparse output diverged in layer %u", layer]);
    need([txn resetForNewSequence], @"resetForNewSequence failed after fused restart");
    puts("Native fused restartFromSnapshotOnCommand: DeltaNet snapshot reuse and sparse rollback/re-begin verified bitwise.");
}

int main(int argc, const char **argv) {
    if (argc != 4) return 2;
    @autoreleasepool {
        NSError *error = nil;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        id<MTLLibrary> lib = [device newLibraryWithURL:url error:&error];
        need(lib != nil, error.localizedDescription ?: @"Metal library failed");
        id<MTLCommandQueue> queue = device.newCommandQueue;
        FixtureLayers *layers = load_layers(device, lib, argv[2]);
        Q4NativeTransaction *txn = [[Q4NativeTransaction alloc] initWithLayers:(id)layers device:device];
        need(txn != nil, @"Could not create native transaction");

        fixture *oracle = open_fixture(argv[3]);
        const fixture_tensor_view x = tensor(oracle, "attn.in");
        need(x.tensor.dtype == Q4_DTYPE_F32 && x.tensor.range.bytes == T * rowBytes, @"Expected real L03 [1,8,2048] attention input");
        id<MTLBuffer> clean = [device newBufferWithBytes:x.data length:T * rowBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> draft = [device newBufferWithBytes:x.data length:T * rowBytes options:MTLResourceStorageModeShared];
        need(clean && draft && queue, @"Cannot allocate fixture IO");
        for (unsigned t = Prefix; t < Prefix + Branch; ++t)
            memcpy((char *)draft.contents + t * rowBytes, (const char *)x.data + (T - 1 - t) * rowBytes, rowBytes);
        fixture_close(oracle);

        const unsigned last = Layers - 1;
        Q4SparseAttention *sparse = [layers modelAtLayer:last]->sparse;
        Q4SparseAttentionCache *last_cache = frame(layers, last).sparse_cache;
        id<MTLBuffer> reference = [device newBufferWithLength:T * rowBytes options:MTLResourceStorageModeShared];
        Q4SparseAttentionCache *ref_cache = q4_sparse_attn_cache_create(sparse, Capacity, T, &error);
        need(reference && ref_cache, @"Cannot allocate clean sparse reference state");
        id<MTLCommandBuffer> cmd = queue.commandBuffer;
        const uint32_t sizes[] = {Prefix, Branch, T - Prefix - Branch};
        uint32_t at = 0;
        for (unsigned i = 0; i < 3; ++i) {
            BOOL ok = q4_sparse_attn_encode(sparse, ref_cache, cmd, at, sizes[i], clean, at * rowBytes,
                                           reference, at * rowBytes, nil, 0, &error);
            need(ok, error.localizedDescription ?: @"Clean sparse reference failed");
            at += sizes[i];
        }
        append(layers, cmd, clean, 0, Prefix);
        fill_delta(layers, cmd, 0x10);
        complete(cmd);

        cmd = queue.commandBuffer;
        need(![txn begin:cmd tokens:9 capacity:Capacity error:&error], @"Accepted invalid reservation width");
        need([txn begin:cmd tokens:Branch capacity:Capacity error:&error], error.localizedDescription ?: @"Could not begin branch");
        need(![txn begin:cmd tokens:1 capacity:Capacity error:&error], @"Accepted nested branch");
        need(![txn commit:&error], @"Committed before snapshot completed");
        fill_delta(layers, cmd, 0x80);
        append(layers, cmd, draft, Prefix, Branch);
        complete(cmd);
        need(memcmp((const char *)[layers outputAtLayer:last].contents + Prefix * rowBytes,
                    (const char *)reference.contents + Prefix * rowBytes, Branch * rowBytes) != 0,
             @"Draft did not change sparse output");

        cmd = queue.commandBuffer;
        need([txn rollback:cmd error:&error], error.localizedDescription ?: @"Native rollback failed");
        need(![txn begin:queue.commandBuffer tokens:1 capacity:Capacity error:&error], @"New branch bypassed unresolved restore");
        append(layers, cmd, clean, Prefix, Branch);
        complete(cmd);
        check_delta(layers, 0x10, 0x80);

        cmd = queue.commandBuffer;
        need([txn begin:cmd tokens:1 capacity:Capacity error:&error], error.localizedDescription ?: @"Could not begin after restore");
        fill_delta(layers, cmd, 0x40);
        append(layers, cmd, clean, T - 1, 1);
        complete(cmd);
        need([txn commit:&error], error.localizedDescription ?: @"Could not accept complete branch");
        check_delta(layers, 0x40, 0x40);
        for (unsigned layer = 0; layer < Layers; ++layer) if (sparse_layer(layer))
            need(!memcmp([layers outputAtLayer:layer].contents, reference.contents, T * rowBytes),
                 [NSString stringWithFormat:@"Native sparse rollback/replay changed GPU outputs in layer %u", layer]);

        check_selected_prefix(txn, layers, queue, clean, draft, reference);
        check_fused_restart(txn, layers, queue, clean, draft, reference);

        // Force a failure only after the first nine real sparse reservations.
        cmd = queue.commandBuffer;
        need(q4_sparse_attn_speculation_begin(last_cache, cmd, 1, &error), @"Could not create conflicting last reservation");
        complete(cmd);
        cmd = queue.commandBuffer;
        need(![txn begin:cmd tokens:1 capacity:Capacity error:&error], @"Partial sparse begin unexpectedly succeeded");
        need(![txn commit:&error] && ![txn rollback:queue.commandBuffer error:&error] &&
             ![txn begin:queue.commandBuffer tokens:1 capacity:Capacity error:&error], @"Partial begin did not poison the transaction");
        need(q4_sparse_attn_speculation_commit(last_cache, &error), @"Failure disturbed an independent reservation");
        // Verify the coordinator dropped the reservations it successfully opened.
        for (unsigned layer = 3; layer < last; layer += 4) {
            Q4SparseAttentionCache *cache = frame(layers, layer).sparse_cache;
            cmd = queue.commandBuffer;
            need(q4_sparse_attn_speculation_begin(cache, cmd, 1, &error), @"Partial begin stranded a sparse reservation");
            complete(cmd);
            need(q4_sparse_attn_speculation_commit(cache, &error), @"Could not resolve verification reservation");
        }
        need(![txn resetForNewSequence], @"Poisoned transaction unexpectedly survived resetForNewSequence");
        puts("Native transaction: all 30 DeltaNet state ranges restored exactly; 10 sparse rollback/replays match clean GPU output; commit and partial failure passed.");
    }
    return 0;
}
