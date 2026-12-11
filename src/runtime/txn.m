#import "txn.h"
#include <string.h>

enum { LayerCount = 40, DeltaCount = 30, SparseCount = LayerCount - DeltaCount };
typedef struct { NSUInteger offset; unsigned slot; } PrefixSlice;
typedef NS_ENUM(NSUInteger, Phase) { Ready, Active, RestorePending, Invalid };

static BOOL reject(NSError **error, NSString *message) {
    if (error) *error = [NSError errorWithDomain:@"m1moe.native-transaction" code:1
                                        userInfo:@{NSLocalizedDescriptionKey: message}];
    return NO;
}

static BOOL encodable(id<MTLCommandBuffer> command, id<MTLDevice> device) {
    return command.device == device && command.retainedReferences && command.status == MTLCommandBufferStatusNotEnqueued;
}

@implementation Q4NativeTransaction {
    Q4NativeLayers *_layers;
    id<MTLDevice> _device;
    id<MTLBuffer> _snapshot, _delta[DeltaCount];
    Q4DeltaNet *_deltaModel[DeltaCount];
    q4_range _deltaRange[DeltaCount];
    NSUInteger _prefixRowBytes[DeltaCount];
    Q4SparseAttentionCache *_sparse[SparseCount];
    unsigned _reservations;
    id<MTLCommandBuffer> _command;  // Snapshot when Active; restore when RestorePending.
    Phase _phase;
    id<MTLBuffer> _prefix[DeltaCount];
    PrefixSlice _prefixSlice[DeltaCount];
    uint8_t _deltaForLayer[LayerCount]; // 1-based Delta slot, zero for sparse.
    uint32_t _width, _prefixBound, _prefixCapacityWidth;
    BOOL _capturePrefix, _badPrefixBinding;
    id<MTLCommandBuffer> _prefixSeal;
}

- (instancetype)initWithLayers:(Q4NativeLayers *)layers device:(id<MTLDevice>)device {
    if (!(self = [super init]) || !device || layers.residentBuffer.device != device) return nil;
    _layers = layers;
    _device = device;
    return self;
}

+ (NSUInteger)rollbackSnapshotBytesForLayers:(Q4NativeLayers *)layers {
    const NSUInteger limit = layers.residentBuffer.device.maxBufferLength;
    NSUInteger bytes = 0;
    unsigned deltas = 0;
    for (unsigned layer = 0; layer < LayerCount; ++layer) {
        const q4_layer_model *m = [layers modelAtLayer:layer];
        if (!m || !!m->delta == !!m->sparse) return 0;
        if (m->delta) {
            const NSUInteger size = m->delta.stateBytes;
            if (!size || size % 4 || size > limit - bytes) return 0;
            bytes += size;
            ++deltas;
        }
    }
    return deltas == DeltaCount ? bytes : 0;
}

+ (NSUInteger)prefixCapacityBytesForLayers:(Q4NativeLayers *)layers tokens:(uint32_t)width {
    if (width < 2 || width > Q4_NATIVE_TRANSACTION_MAX) return 0;
    const NSUInteger limit = layers.residentBuffer.device.maxBufferLength;
    const uint32_t rows = width - 1;
    NSUInteger bytes = 0;
    unsigned deltas = 0;
    for (unsigned layer = 0; layer < LayerCount; ++layer) {
        const q4_layer_model *m = [layers modelAtLayer:layer];
        if (!m || !!m->delta == !!m->sparse) return 0;
        if (m->delta) {
            const NSUInteger size = m->delta.prefixLogRowBytes;
            if (!size || size % 4 || size > limit / rows || size > limit - bytes) return 0;
            bytes += size;
            ++deltas;
        }
    }
    return deltas == DeltaCount && bytes <= NSUIntegerMax / rows ? bytes * rows : 0;
}

- (void)clearBindings {
    for (unsigned i = 0; i < DeltaCount; ++i) { _delta[i] = nil; _deltaModel[i] = nil; }
    for (unsigned i = 0; i < SparseCount; ++i) _sparse[i] = nil;
    _prefixSeal = nil;
    _capturePrefix = NO;
}

- (BOOL)resetForNewSequence {
    if (_phase == Invalid || _phase == Active) {
        [self invalidate];
        return NO;
    }
    if (_phase == RestorePending) {
        if (_command.status != MTLCommandBufferStatusCompleted) {
            [self invalidate];
            return NO;
        }
        _command = nil;
        _phase = Ready;
    }
    [self clearBindings];
    _prefixBound = 0;
    _badPrefixBinding = NO;
    return YES;
}

- (void)invalidate {
    _phase = Invalid;
    // Abandon the reservations we own. This cannot make an advanced cursor
    // or Delta state valid again: the owning decoder must fully reset.
    for (unsigned i = 0; i < SparseCount; ++i)
        if (_reservations & (1u << i)) q4_sparse_attn_speculation_commit(_sparse[i], NULL);
    _reservations = 0;
    _command = nil;
    [self clearBindings];
}

- (BOOL)completedCommand:(NSError **)error {
    const MTLCommandBufferStatus status = _command.status;
    if (status == MTLCommandBufferStatusCompleted) return YES;
    if (status == MTLCommandBufferStatusError) {
        NSString *message = _command.error.localizedDescription ?: @"Metal transaction command failed";
        [self invalidate];
        return reject(error, message);
    }
    return reject(error, @"Previous transaction command has not completed");
}

- (BOOL)allocatePrefix:(const NSUInteger *)rowBytes width:(uint32_t)width error:(NSError **)error {
    if (_prefixCapacityWidth >= width) return YES;
    const NSUInteger limit = _device.maxBufferLength;
    const uint32_t rows = width - 1;
    NSUInteger lengths[DeltaCount] = {0};
    PrefixSlice layout[DeltaCount];
    unsigned slot = 0;
    for (unsigned i = 0; i < DeltaCount; ++i) {
        if (rowBytes[i] > limit / rows)
            return reject(error, @"One layer's DeltaNet prefix log exceeds the Metal buffer limit");
        const NSUInteger bytes = rowBytes[i] * rows;
        if (bytes > limit - lengths[slot]) ++slot;
        layout[i] = (PrefixSlice){lengths[slot], slot};
        lengths[slot] += bytes;
    }

    // A high-water layout also serves smaller tiles. Previous producers
    // and restores are drained here; drop smaller arenas before growing so
    // the size reported for the largest requested width covers the peak.
    _prefixCapacityWidth = 0;
    for (unsigned i = 0; i < DeltaCount; ++i) _prefix[i] = nil;
    id<MTLBuffer> buffers[DeltaCount];
    for (unsigned i = 0; i <= slot; ++i) {
        buffers[i] = [_device newBufferWithLength:lengths[i] options:MTLResourceStorageModePrivate];
        if (!buffers[i]) return reject(error, @"Could not allocate native DeltaNet prefix checkpoints");
        buffers[i].label = @"DeltaNet intermediate prefix checkpoints";
    }
    for (unsigned i = 0; i <= slot; ++i) _prefix[i] = buffers[i];
    memcpy(_prefixSlice, layout, sizeof layout);
    _prefixCapacityWidth = width;
    return YES;
}

- (NSUInteger)prefixCheckpointBytes {
    NSUInteger bytes = 0;
    for (unsigned i = 0; i < DeltaCount; ++i) bytes += _prefix[i].length;
    return bytes;
}

- (void)bindPrefixFrame:(q4_layer_frame *)frame layer:(uint32_t)layer {
    if (_phase != Active || !_capturePrefix) return;
    if (!frame || layer >= LayerCount) { _badPrefixBinding = YES; return; }
    const uint8_t binding = _deltaForLayer[layer];
    if (!binding) return;
    const unsigned i = binding - 1;
    if (_prefixSeal || frame->delta_state != _delta[i]) {
        frame->delta_prefix_log = nil;
        frame->delta_prefix_log_offset = 0;
        _badPrefixBinding = YES;
        return;
    }
    const PrefixSlice slice = _prefixSlice[i];
    frame->delta_prefix_log = _prefix[slice.slot];
    frame->delta_prefix_log_offset = slice.offset;
    _prefixBound |= 1u << i;
}

- (BOOL)sealPrefixAfterCommand:(id<MTLCommandBuffer>)command error:(NSError **)error {
    if (_phase != Active || !_capturePrefix || _prefixSeal || _badPrefixBinding ||
        _prefixBound != (1u << DeltaCount) - 1)
        return reject(error, @"No active native prefix with every DeltaNet checkpoint bound");
    if (command.commandQueue != _command.commandQueue || !command.retainedReferences ||
        command.status != MTLCommandBufferStatusCompleted)
        return reject(error, @"Seal requires the completed, retained terminal command on the original Metal queue");
    if (![self completedCommand:error]) return NO;
    _prefixSeal = command;
    return YES;
}

- (BOOL)copyDeltaOn:(id<MTLCommandBuffer>)command restoring:(BOOL)restoring error:(NSError **)error {
    id<MTLBlitCommandEncoder> blit = command.blitCommandEncoder;
    if (!blit) return reject(error, @"Could not encode DeltaNet state copy");
    blit.label = restoring ? @"Restore speculative DeltaNet states" : @"Snapshot speculative DeltaNet states";
    for (unsigned i = 0; i < DeltaCount; ++i) {
        const q4_range r = _deltaRange[i];
        if (restoring) {
            [blit copyFromBuffer:_snapshot sourceOffset:r.offset toBuffer:_delta[i] destinationOffset:0 size:r.bytes];
        } else {
            [blit copyFromBuffer:_delta[i] sourceOffset:0 toBuffer:_snapshot destinationOffset:r.offset size:r.bytes];
        }
    }
    [blit endEncoding];
    return YES;
}

- (BOOL)replayDeltaOn:(id<MTLCommandBuffer>)command keep:(uint32_t)keep error:(NSError **)error {
    id<MTLComputeCommandEncoder> enc = command.computeCommandEncoder;
    if (!enc) return reject(error, @"Could not encode DeltaNet prefix replay");
    enc.label = @"Replay speculative DeltaNet prefix";
    BOOL ok = YES;
    for (unsigned i = 0; ok && i < DeltaCount; ++i) {
        const PrefixSlice slice = _prefixSlice[i];
        ok = [_deltaModel[i] encodeRestore:enc
                                  snapshot:_snapshot snapshotOffset:_deltaRange[i].offset
                                 prefixLog:_prefix[slice.slot] prefixOffset:slice.offset
                                     state:_delta[i]
                                      keep:keep];
    }
    [enc endEncoding];
    return ok || reject(error, @"Failed to encode DeltaNet prefix replay");
}

- (BOOL)begin:(id<MTLCommandBuffer>)command tokens:(uint32_t)width capacity:(uint32_t)capacity error:(NSError **)error {
    return [self begin:command tokens:width capacity:capacity prefixSnapshots:NO error:error];
}

- (BOOL)begin:(id<MTLCommandBuffer>)command tokens:(uint32_t)width capacity:(uint32_t)capacity
        prefixSnapshots:(BOOL)prefixSnapshots error:(NSError **)error {
    if (_phase == Invalid) return reject(error, @"Transaction is invalid; reset the sequence and replace it");
    if (_phase == Active) return reject(error, @"A native speculative branch is already active");
    if (!width || width > Q4_NATIVE_TRANSACTION_MAX || width > capacity || !encodable(command, _device))
        return reject(error, @"Invalid transaction width, capacity, or Metal command buffer");
    if (_phase == RestorePending) {
        if (command.commandQueue != _command.commandQueue)
            return reject(error, @"The next branch must follow restoration on its original Metal queue");
        if (![self completedCommand:error]) return NO;
        _command = nil;
        _phase = Ready;
    }

    // Preflight without changing any model state or installing reservations.
    id<MTLBuffer> delta[DeltaCount];
    Q4DeltaNet *deltaModel[DeltaCount];
    q4_range ranges[DeltaCount];
    NSUInteger prefixRowBytes[DeltaCount];
    Q4SparseAttentionCache *sparse[SparseCount];
    uint8_t deltaForLayer[LayerCount] = {0};
    NSUInteger bytes = 0, limit = _device.maxBufferLength;
    unsigned d = 0, s = 0;
    for (unsigned layer = 0; layer < LayerCount; ++layer) {
        const q4_layer_model *m = [_layers modelAtLayer:layer];
        if (!m || !!m->delta == !!m->sparse) return reject(error, @"Invalid attention binding in native transaction");
        q4_layer_frame f = {0};
        if (![_layers prepareFrame:&f layer:layer tokens:width capacity:capacity error:error]) return NO;
        if (m->delta) {
            const NSUInteger size = m->delta.stateBytes;
            const NSUInteger rowSize = m->delta.prefixLogRowBytes;
            if (d == DeltaCount || !size || size % 4 || size > limit - bytes ||
                !rowSize || rowSize % 4 ||
                f.delta_state.device != _device || size > f.delta_state.length)
                return reject(error, @"Invalid DeltaNet state binding in native transaction");
            delta[d] = f.delta_state;
            deltaModel[d] = m->delta;
            prefixRowBytes[d] = rowSize;
            ranges[d++] = (q4_range){bytes, size};
            deltaForLayer[layer] = d;
            bytes += size;
        } else {
            if (s == SparseCount || !f.sparse_cache)
                return reject(error, @"Invalid sparse cache binding in native transaction");
            sparse[s++] = f.sparse_cache;
        }
    }
    if (d != DeltaCount || s != SparseCount) return reject(error, @"Unexpected native transaction layer count");
    if (_snapshot.length < bytes) {
        _snapshot = [_device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!_snapshot) return reject(error, @"Could not allocate native DeltaNet snapshots");
        _snapshot.label = @"DeltaNet speculative state snapshots";
    }
    const BOOL capturePrefix = prefixSnapshots && width > 1;
    if (capturePrefix && ![self allocatePrefix:prefixRowBytes width:width error:error]) return NO;
    memcpy(_deltaForLayer, deltaForLayer, sizeof deltaForLayer);
    _capturePrefix = capturePrefix;
    _width = width;
    _prefixBound = 0;
    _badPrefixBinding = NO;
    for (unsigned i = 0; i < DeltaCount; ++i) {
        _delta[i] = delta[i];
        _deltaModel[i] = deltaModel[i];
        _deltaRange[i] = ranges[i];
        _prefixRowBytes[i] = prefixRowBytes[i];
    }
    for (unsigned i = 0; i < SparseCount; ++i) _sparse[i] = sparse[i];

    if (![self copyDeltaOn:command restoring:NO error:error]) {
        [self invalidate];
        return NO;
    }
    for (unsigned i = 0; i < SparseCount; ++i) {
        const BOOL ok = capturePrefix ? q4_sparse_attn_speculation_begin_prefix(_sparse[i], command, width, error)
                                      : q4_sparse_attn_speculation_begin(_sparse[i], command, width, error);
        if (!ok) {
            [self invalidate];
            return NO;
        }
        _reservations |= 1u << i;
    }
    _command = command;
    _phase = Active;
    return YES;
}

- (BOOL)restoreOn:(id<MTLCommandBuffer>)command keep:(uint32_t)keep error:(NSError **)error {
    if (_phase != Active) return reject(error, @"No active native speculative branch to roll back");
    if (!encodable(command, _device) || command.commandQueue != _command.commandQueue)
        return reject(error, @"Rollback requires a new command buffer on the original Metal queue");
    if (![self completedCommand:error]) return NO;
    const BOOL deltaOK = keep ? [self replayDeltaOn:command keep:keep error:error]
                              : [self copyDeltaOn:command restoring:YES error:error];
    if (!deltaOK) {
        [self invalidate];
        return NO;
    }
    for (unsigned i = 0; i < SparseCount; ++i) {
        const BOOL ok = keep ? q4_sparse_attn_speculation_restore_prefix(_sparse[i], command, keep, error)
                             : q4_sparse_attn_speculation_rollback(_sparse[i], command, error);
        if (!ok) {
            [self invalidate];
            return NO;
        }
        _reservations &= ~(1u << i);
    }
    [self clearBindings];
    _command = command;
    _phase = RestorePending;
    return YES;
}

- (BOOL)rollback:(id<MTLCommandBuffer>)command error:(NSError **)error {
    return [self restoreOn:command keep:0 error:error];
}

- (BOOL)restartFromSnapshotOnCommand:(id<MTLCommandBuffer>)command tokens:(uint32_t)width
                            capacity:(uint32_t)capacity prefixSnapshots:(BOOL)prefixSnapshots
                               error:(NSError **)error {
    if (_phase != Active) return reject(error, @"No active native speculative branch to restart");
    if (!width || width > Q4_NATIVE_TRANSACTION_MAX || width > capacity ||
        !encodable(command, _device) || command.commandQueue != _command.commandQueue)
        return reject(error, @"Invalid transaction width, capacity, or command buffer for fused restart");
    if (![self completedCommand:error]) return NO;
    for (unsigned layer = 0; layer < LayerCount; ++layer) {
        q4_layer_frame f = {0};
        if (![_layers prepareFrame:&f layer:layer tokens:width capacity:capacity error:error]) return NO;
    }
    const BOOL capturePrefix = prefixSnapshots && width > 1;
    if (capturePrefix && ![self allocatePrefix:_prefixRowBytes width:width error:error]) return NO;
    if (![self copyDeltaOn:command restoring:YES error:error]) {
        [self invalidate];
        return NO;
    }
    for (unsigned i = 0; i < SparseCount; ++i) {
        if (!q4_sparse_attn_speculation_rollback(_sparse[i], command, error)) {
            [self invalidate];
            return NO;
        }
        _reservations &= ~(1u << i);
        const BOOL ok = capturePrefix ? q4_sparse_attn_speculation_begin_prefix(_sparse[i], command, width, error)
                                      : q4_sparse_attn_speculation_begin(_sparse[i], command, width, error);
        if (!ok) {
            [self invalidate];
            return NO;
        }
        _reservations |= 1u << i;
    }
    _prefixSeal = nil;
    _capturePrefix = capturePrefix;
    _width = width;
    _prefixBound = 0;
    _badPrefixBinding = NO;
    _command = command;
    _phase = Active;
    return YES;
}

- (BOOL)restorePrefix:(uint32_t)keep command:(id<MTLCommandBuffer>)command error:(NSError **)error {
    if (_phase != Active || !_capturePrefix || !_prefixSeal || _badPrefixBinding || !keep || keep >= _width)
        return reject(error, @"Partial restore requires a sealed native branch and 0 < keep < width");
    return [self restoreOn:command keep:keep error:error];
}

- (BOOL)commit:(NSError **)error {
    if (_phase != Active) return reject(error, @"No active native speculative branch to commit");
    if (![self completedCommand:error]) return NO;
    for (unsigned i = 0; i < SparseCount; ++i) {
        if (!q4_sparse_attn_speculation_commit(_sparse[i], error)) {
            [self invalidate];
            return NO;
        }
        _reservations &= ~(1u << i);
    }
    [self clearBindings];
    _command = nil;
    _phase = Ready;
    return YES;
}
@end
