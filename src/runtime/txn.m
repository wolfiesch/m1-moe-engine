#import "txn.h"

enum { LayerCount = 40, DeltaCount = 30, SparseCount = LayerCount - DeltaCount };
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
    q4_range _deltaRange[DeltaCount];
    Q4SparseAttentionCache *_sparse[SparseCount];
    unsigned _reservations;
    id<MTLCommandBuffer> _command;  // Snapshot when Active; restore when RestorePending.
    Phase _phase;
}

- (instancetype)initWithLayers:(Q4NativeLayers *)layers device:(id<MTLDevice>)device {
    if (!(self = [super init]) || !device || layers.residentBuffer.device != device) return nil;
    _layers = layers;
    _device = device;
    return self;
}

- (void)clearBindings {
    for (unsigned i = 0; i < DeltaCount; ++i) _delta[i] = nil;
    for (unsigned i = 0; i < SparseCount; ++i) _sparse[i] = nil;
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

- (BOOL)copyDeltaOn:(id<MTLCommandBuffer>)command restoring:(BOOL)restoring error:(NSError **)error {
    id<MTLBlitCommandEncoder> blit = command.blitCommandEncoder;
    if (!blit) return reject(error, @"Could not encode DeltaNet state copy");
    blit.label = restoring ? @"Restore speculative DeltaNet states" : @"Snapshot speculative DeltaNet states";
    for (unsigned i = 0; i < DeltaCount; ++i) {
        const q4_range r = _deltaRange[i];
        if (restoring) [blit copyFromBuffer:_snapshot sourceOffset:r.offset toBuffer:_delta[i] destinationOffset:0 size:r.bytes];
        else [blit copyFromBuffer:_delta[i] sourceOffset:0 toBuffer:_snapshot destinationOffset:r.offset size:r.bytes];
    }
    [blit endEncoding];
    return YES;
}

- (BOOL)begin:(id<MTLCommandBuffer>)command tokens:(uint32_t)width capacity:(uint32_t)capacity error:(NSError **)error {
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
    q4_range ranges[DeltaCount];
    Q4SparseAttentionCache *sparse[SparseCount];
    NSUInteger bytes = 0, limit = _device.maxBufferLength;
    unsigned d = 0, s = 0;
    for (unsigned layer = 0; layer < LayerCount; ++layer) {
        const q4_layer_model *m = [_layers modelAtLayer:layer];
        if (!m || !!m->delta == !!m->sparse) return reject(error, @"Invalid attention binding in native transaction");
        q4_layer_frame f = {0};
        if (![_layers prepareFrame:&f layer:layer tokens:width capacity:capacity error:error]) return NO;
        if (m->delta) {
            const NSUInteger size = m->delta.stateBytes;
            if (d == DeltaCount || !size || size % 4 || size > limit - bytes ||
                f.delta_state.device != _device || size > f.delta_state.length)
                return reject(error, @"Invalid DeltaNet state binding in native transaction");
            delta[d] = f.delta_state;
            ranges[d++] = (q4_range){bytes, size};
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
    for (unsigned i = 0; i < DeltaCount; ++i) {
        _delta[i] = delta[i];
        _deltaRange[i] = ranges[i];
    }
    for (unsigned i = 0; i < SparseCount; ++i) _sparse[i] = sparse[i];

    if (![self copyDeltaOn:command restoring:NO error:error]) {
        [self invalidate];
        return NO;
    }
    for (unsigned i = 0; i < SparseCount; ++i) {
        if (!q4_sparse_attn_speculation_begin(_sparse[i], command, width, error)) {
            [self invalidate];
            return NO;
        }
        _reservations |= 1u << i;
    }
    _command = command;
    _phase = Active;
    return YES;
}

- (BOOL)rollback:(id<MTLCommandBuffer>)command error:(NSError **)error {
    if (_phase != Active) return reject(error, @"No active native speculative branch to roll back");
    if (!encodable(command, _device) || command.commandQueue != _command.commandQueue)
        return reject(error, @"Rollback requires a new command buffer on the original Metal queue");
    if (![self completedCommand:error]) return NO;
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
    }
    [self clearBindings];
    _command = command;
    _phase = RestorePending;
    return YES;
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
