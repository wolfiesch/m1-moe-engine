#import "decoder.h"
#import "bind.h"
#import "txn.h"
#include <string.h>

static BOOL reject(NSError **err, NSString *why) {
    if (err) *err = [NSError errorWithDomain:@"m1moe.decoder" code:1
                                    userInfo:@{NSLocalizedDescriptionKey:why}];
    return NO;
}
static hc_slice whole(id<MTLBuffer> b) { return (hc_slice){b,0}; }

/* gufo 962cfde docs/internal/models/qwen4-35b-a3b/README.md, DFlash2:
 * config IDs plus one, then the mixed read actually consumed by attention. */
static const uint32_t tap_layers[Q4_DFLASH2_TAP_COUNT] = {20,24,28,32,36};
enum { TapCommitted, TapTentative };
typedef struct {
    __strong id<MTLBuffer> buffers[2];
    uint32_t first[2], count[2];
    BOOL enabled;
} tap_store;

static void tap_clear(tap_store *s) { s->count[TapCommitted] = s->count[TapTentative] = 0; }

static void tap_enable(tap_store *s, BOOL enabled) {
    if (s->enabled == enabled) return;
    s->enabled = enabled;
    tap_clear(s);
    if (!enabled) s->buffers[TapCommitted] = s->buffers[TapTentative] = nil;
}

static NSUInteger tap_stride(uint32_t tileLimit, uint32_t hidden) {
    return (NSUInteger)tileLimit*hidden*sizeof(float);
}

static id<MTLBuffer> tap_prepare(tap_store *s, id<MTLDevice> device, BOOL verifying,
                                uint32_t tileLimit, uint32_t hidden) {
    if (!s->enabled) return nil;
    const unsigned bank = verifying ? TapTentative : TapCommitted;
    const NSUInteger bytes = Q4_DFLASH2_TAP_COUNT*tap_stride(tileLimit,hidden);
    if (s->buffers[bank].length < bytes)
        s->buffers[bank] = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    return s->buffers[bank];
}

static void tap_record(tap_store *s, BOOL verifying, uint32_t first, uint32_t count) {
    if (!s->enabled) return;
    const unsigned bank = verifying ? TapTentative : TapCommitted;
    s->first[bank] = first;
    s->count[bank] = count;
}

/* A partial or zero keep always discards the tentative bank. Partial replay
 * subsequently records into the committed bank just like a normal append. */
static void tap_resolve(tap_store *s, uint32_t keep) {
    if (!s->count[TapTentative]) return;
    if (keep == s->count[TapTentative]) {
        id<MTLBuffer> previous = s->buffers[TapCommitted];
        s->buffers[TapCommitted] = s->buffers[TapTentative];
        s->buffers[TapTentative] = previous;
        s->first[TapCommitted] = s->first[TapTentative];
        s->count[TapCommitted] = s->count[TapTentative];
    }
    s->count[TapTentative] = 0;
}

static BOOL tap_snapshot(const tap_store *s, uint32_t tileLimit, uint32_t hidden, q4_dflash2_target_taps *out) {
    if (!out) return NO;
    const unsigned bank = s->count[TapTentative] ? TapTentative : TapCommitted;
    if (!s->enabled || !s->count[bank]) { *out = (q4_dflash2_target_taps){0}; return NO; }
    *out = (q4_dflash2_target_taps){.feature=Q4_DFLASH2_FEATURE_HC_MIXED_ATTN_READ,
        .firstToken=s->first[bank],.tokenCount=s->count[bank],.hiddenSize=hidden,.committed=bank==TapCommitted};
    const NSUInteger stride = tap_stride(tileLimit,hidden);
    for (unsigned i = 0; i < Q4_DFLASH2_TAP_COUNT; ++i) {
        out->layers[i] = tap_layers[i];
        out->reads[i] = (hc_slice){s->buffers[bank],i*stride};
    }
    return YES;
}

@implementation Q4Decoder {
    packfmt *_pack;
    id<MTLDevice> _device;
    id<MTLCommandQueue> _queue;
    Q4NativeLayers *_layers;
    Q4NativeEdges *_edges;
    id<MTLBuffer> _residual[2], _pleWork;
    uint32_t _capacity, _cursor, _tileLimit, _maxPositions, _layerCount;
    Q4NativeTransaction *_txn;
    Q4EdgeChunk *_pending;
    uint32_t _ids[Q4_SPARSE_ATTN_SPECULATION_MAX];
    id<MTLBuffer> _lastBuffer, _priorRow;
    uint32_t _lastTileCount;
    tap_store _taps;
}
- (instancetype)initWithPackDirectory:(NSString *)path config:(NSDictionary *)cfg
                               device:(id<MTLDevice>)device library:(id<MTLLibrary>)lib error:(NSError **)error {
    if (!(self = [super init])) return nil;
    if ([cfg[@"num_hidden_layers"] integerValue] != 40 || [cfg[@"hc_count"] integerValue] != 4 ||
        ![cfg[@"max_position_embeddings"] unsignedIntValue]) {
        reject(error,@"Expected a 40-layer, four-stream text configuration"); return nil;
    }
    _maxPositions = [cfg[@"max_position_embeddings"] unsignedIntValue];
    _layerCount = [cfg[@"num_hidden_layers"] unsignedIntValue];
    char why[512] = {0};
    if (packfmt_open(path.fileSystemRepresentation,&_pack,why,sizeof why)) {
        reject(error,[NSString stringWithFormat:@"Invalid pack: %s",why]); return nil;
    }
    _device = device; _queue = [_device newCommandQueue];
    if (!_queue) { reject(error,@"Could not create Metal command queue"); return nil; }
    _layers = [[Q4NativeLayers alloc] initWithPack:_pack config:cfg device:device library:lib error:error];
    if (!_layers) return nil;
    _edges = [[Q4NativeEdges alloc] initWithPack:_pack device:device library:lib resident:_layers.residentBuffer textConfig:cfg error:error];
    if (!_edges) return nil;
    return self;
}
- (void)dealloc { _edges = nil; _layers = nil; if (_pack) packfmt_close(_pack); }
- (uint32_t)vocabSize { return _edges.vocabSize; }
- (hc_slice)lastTileHidden { return whole(_lastBuffer); }
- (uint32_t)lastTileCount { return _lastTileCount; }
- (id<MTLCommandQueue>)queue { return _queue; }
- (Q4NativeEdges *)edges { return _edges; }
- (BOOL)lmHeadBuffer:(id<MTLBuffer> *)buffer view:(q4_affine_view *)view {
    packfmt_resident_view v;
    if (!buffer || !view || packfmt_resident(_pack,"lm_head.weight",&v) || !v.is_affine) return NO;
    *buffer = _layers.residentBuffer; *view = v.affine; return YES;
}
- (BOOL)setDFlash2TapCaptureEnabled:(BOOL)enabled error:(NSError **)error {
    if (_pending) return reject(error,@"Cannot change DFlash2 tap capture during verification");
    tap_enable(&_taps,enabled);
    return YES;
}
- (BOOL)getDFlash2TargetTaps:(q4_dflash2_target_taps *)out {
    if (!_capacity) {
        if (out) *out = (q4_dflash2_target_taps){0};
        return NO;
    }
    return tap_snapshot(&_taps,_tileLimit,_edges.hiddenSize,out);
}
- (BOOL)resetWithCapacity:(uint32_t)capacity error:(NSError **)error {
    _capacity = 0;
    if (_pending) { [_edges finishChunk:_pending success:NO error:NULL]; _pending = nil; }
    [_txn invalidate];
    _txn = nil; _lastBuffer = nil; _lastTileCount = 0;
    tap_clear(&_taps);
    if (!capacity || capacity > _maxPositions) return reject(error,@"Sequence capacity outside model position limit");
    _tileLimit = MIN(32u,capacity);
    if (![_edges resetSequence]) return reject(error,@"Previous Engram tile still active");
    if (![_layers resetWithCapacity:capacity tileLimit:_tileLimit error:error]) return NO;
    NSUInteger bytes = (NSUInteger)_tileLimit * _edges.hiddenSize * 4 * sizeof(float);
    for (int i=0; i<2; ++i) {
        if (_residual[i].length < bytes) _residual[i] = [_device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!_residual[i]) return reject(error,@"Could not allocate decoder residuals");
    }
    _capacity = capacity; _cursor = 0; return YES;
}
- (BOOL)tile:(const uint32_t *)ids count:(uint32_t)n logits:(float *)logits greedy:(uint32_t *)greedy
    verifying:(uint32_t *)targets error:(NSError **)error {
    Q4EdgeChunk *chunk = [_edges beginChunkWithTokenIDs:ids count:n validMask:NULL error:error];
    if (!chunk) return NO;
    BOOL ok = NO;
    id<MTLBuffer> tapBuffer = nil;
    @try {
        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        if (targets) {
            if (!_txn) _txn = [[Q4NativeTransaction alloc] initWithLayers:_layers device:_device];
            if (![_txn begin:cb tokens:n capacity:_capacity error:error]) return NO;
            NSUInteger rowBytes = (NSUInteger)_edges.hiddenSize * 4 * sizeof(float);
            if (!_priorRow) _priorRow = [_device newBufferWithLength:rowBytes options:MTLResourceStorageModePrivate];
            if (!_priorRow) return reject(error,@"Could not checkpoint target hidden row");
            if (_lastBuffer != _priorRow) {
                id<MTLBlitCommandEncoder> blit = cb.blitCommandEncoder;
                [blit copyFromBuffer:_lastBuffer sourceOffset:(_lastTileCount-1)*rowBytes toBuffer:_priorRow destinationOffset:0 size:rowBytes];
                [blit endEncoding];
            }
        }
        id<MTLComputeCommandEncoder> enc = cb.computeCommandEncoder;
        if (!enc) return reject(error,@"Could not begin ingress encoder");
        BOOL ingress = [_edges encodeIngress:enc chunk:chunk output:whole(_residual[0]) error:error];
        [enc endEncoding];
        if (!ingress || ![_edges waitForPLE:chunk error:error]) return NO;
        unsigned cur = 0;
        hc_tile tile = {n,_edges.hiddenSize,_edges.rmsEpsilon};
        if (_taps.enabled && !(tapBuffer = tap_prepare(&_taps,_device,targets != NULL,_tileLimit,tile.hidden)))
            return reject(error,@"Could not allocate DFlash2 attention reads");
        unsigned tapSlot = 0;
        for (unsigned layer=0; layer<_layerCount; ++layer) {
            const q4_layer_model *model = [_layers modelAtLayer:layer];
            if (!model) return reject(error,@"Decoder layer unavailable");
            q4_layer_model bound = *model;
            q4_layer_frame frame = {0};
            if (![_layers prepareFrame:&frame layer:layer tokens:n capacity:_capacity error:error]) return NO;
            if (bound.ple) {
                NSUInteger bytes = [_edges pleWorkspaceBytesForChunk:chunk layer:layer];
                if (bytes > _pleWork.length) _pleWork = [_device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
                if (!bytes || !_pleWork) return reject(error,@"Could not allocate PLE workspace");
                enc = cb.computeCommandEncoder;
                BOOL applied = [_edges encodePLE:enc chunk:chunk layer:layer hidden:whole(_residual[cur])
                                            output:whole(_residual[cur^1]) workspace:whole(_pleWork) error:error];
                [enc endEncoding];
                if (!applied) return NO;
                cur ^= 1; bound.ple = NULL;
            }
            if (tapBuffer && tapSlot < Q4_DFLASH2_TAP_COUNT && layer == tap_layers[tapSlot]) {
                const hc_slice read = {tapBuffer,tapSlot++*tap_stride(_tileLimit,tile.hidden)};
                if (!q4_layer_encode_with_attention_read(cb,&bound,&frame,tile,_cursor,
                                                         whole(_residual[cur]),whole(_residual[cur^1]),read,error))
                    return NO;
            } else if (!q4_layer_encode(cb,&bound,&frame,tile,_cursor,whole(_residual[cur]),whole(_residual[cur^1]),error))
                return NO;
            cur ^= 1;
        }
        Q4EdgeResult *result = nil;
        id<MTLBuffer> decisions = nil;
        if (targets) {
            enc = cb.computeCommandEncoder;
            decisions = [_edges encodeGreedyRows:enc hidden:whole(_residual[cur]) tokenCount:n error:error];
            [enc endEncoding];
            if (!decisions) return NO;
        }
        if (logits || greedy) {
            uint32_t row = n-1;
            enc = cb.computeCommandEncoder;
            result = [_edges encodeOutput:enc hidden:whole(_residual[cur]) tokenCount:n logitsRows:logits ? &row : NULL
                                    count:logits ? 1 : 0 greedyLast:greedy != NULL error:error];
            [enc endEncoding];
            if (!result) return NO;
        }
        [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return reject(error,cb.error.localizedDescription ?: @"Metal decoder did not complete");
        if (logits) memcpy(logits,result.logits.contents,(size_t)_edges.vocabSize*sizeof(float));
        if (greedy) memcpy(greedy,result.greedy.contents,sizeof *greedy);
        if (targets) {
            memcpy(targets,decisions.contents,n*sizeof(*targets));
            memcpy(_ids,ids,n*sizeof(*ids)); _pending = chunk;
        }
        _lastBuffer = _residual[cur]; _lastTileCount = n;
        ok = YES;
    } @finally {
        if ((!targets || !ok) && ![_edges finishChunk:chunk success:ok error:ok ? error : NULL]) ok = NO;
    }
    if (ok && tapBuffer) tap_record(&_taps,targets != NULL,_cursor,n);
    return ok;
}
- (BOOL)append:(const uint32_t *)ids count:(uint32_t)n logits:(float *)logits greedy:(uint32_t *)greedy error:(NSError **)error {
    if (_pending || !ids || !n || !_capacity || n > _capacity-_cursor) return reject(error,@"Invalid append, pending verification or insufficient sequence capacity");
    for (uint32_t start=0; start<n;) @autoreleasepool {
        uint32_t count = MIN(_tileLimit,n-start); BOOL last = count==n-start;
        if (![self tile:ids+start count:count logits:last ? logits : NULL greedy:last ? greedy : NULL verifying:NULL error:error]) {
            _capacity = 0; return NO; /* Some layer state may have advanced; force reset. */
        }
        _cursor += count; start += count;
    }
    return YES;
}
- (BOOL)verifyInputs:(const uint32_t *)ids count:(uint32_t)n argmax:(uint32_t *)rows error:(NSError **)error {
    if (!_cursor || !_capacity || _pending || !rows || !ids || !n || n > Q4_SPARSE_ATTN_SPECULATION_MAX ||
        n > _tileLimit || n > _capacity-_cursor) return reject(error,@"Verify requires a committed prefix and room for 1–8 inputs");
    BOOL ok = [self tile:ids count:n logits:NULL greedy:NULL verifying:rows error:error];
    if (!ok) { [_txn invalidate]; _capacity = 0; }
    return ok;
}
- (BOOL)resolveKeeping:(uint32_t)keep error:(NSError **)error {
    uint32_t n = _pending.tokenCount;
    if (!n || !_capacity || keep>n) return reject(error,@"No such pending target prefix");
    Q4EdgeChunk *chunk = _pending; _pending = nil;
    if (keep == n) {
        BOOL ok = [_txn commit:error];
        if (![_edges finishChunk:chunk success:ok error:ok ? error : NULL] || !ok) { _capacity = 0; return NO; }
        tap_resolve(&_taps,keep);
        _cursor += n; return YES;
    }
    id<MTLCommandBuffer> restore = _queue.commandBuffer;
    BOOL ok = [_txn rollback:restore error:error];
    if (![_edges finishChunk:chunk success:NO error:ok ? error : NULL] || !ok) { _capacity = 0; return NO; }
    [restore commit]; [restore waitUntilCompleted];
    if (restore.status != MTLCommandBufferStatusCompleted) { _capacity = 0; return reject(error,restore.error.localizedDescription ?: @"Target rollback failed"); }
    _lastBuffer = _priorRow; _lastTileCount = 1;
    tap_resolve(&_taps,keep);
    return !keep || [self append:_ids count:keep logits:NULL greedy:NULL error:error];
}
@end
