#import "edges.h"
#import "../kernels/affine.h"
#include "../engram.h"
#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static BOOL failure(NSError **error, NSInteger code, NSString *message) {
    if (error) *error = [NSError errorWithDomain:@"m1moe.edges" code:code
                                        userInfo:@{NSLocalizedDescriptionKey:message}];
    return NO;
}

static BOOL slice_fits(hc_slice s, NSUInteger bytes) {
    return s.buffer && s.offset % sizeof(float) == 0 && s.offset <= s.buffer.length &&
           bytes <= s.buffer.length-s.offset;
}

static uint32_t number_u32(id value) {
    if (![value isKindOfClass:NSNumber.class]) return 0;
    const double d = [value doubleValue];
    return d >= 1 && d <= UINT32_MAX && floor(d) == d ? (uint32_t)d : 0;
}

static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                            NSString *name, NSError **error) {
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (!function) {
        failure(error,PACKFMT_NOT_FOUND,[NSString stringWithFormat:@"Missing Metal function %@",name]);
        return nil;
    }
    return [device newComputePipelineStateWithFunction:function error:error];
}

static BOOL bind_weight(const packfmt *pack, id<MTLBuffer> resident, const char *name,
                        hc_weight *out, NSError **error) {
    packfmt_resident_view v;
    const int rc = packfmt_resident(pack,name,&v);
    if (rc) return failure(error,rc,[NSString stringWithFormat:@"Cannot bind native tensor %s",name]);
    *out = (hc_weight){resident,{.affine=v.affine,.raw=v.tensor}};
    return YES;
}

static BOOL native_matrix(hc_weight w, uint32_t rows, uint32_t cols) {
    const q4_affine_view v = w.layout.affine;
    if ((v.bits != 4 && v.bits != 8) || v.group != Q4_GROUP_SIZE || v.rows != rows ||
        v.cols != cols || cols % Q4_GROUP_SIZE) return NO;
    const q4_range planes[] = {v.q,v.scale,v.bias};
    for (size_t i = 0; i < sizeof planes/sizeof planes[0]; ++i) {
        if (planes[i].offset > w.buffer.length || planes[i].bytes > w.buffer.length-planes[i].offset) return NO;
    }
    return YES;
}

static NSData *read_int64(const packfmt *pack, const char *name, NSUInteger count, NSError **error) {
    packfmt_resident_view v;
    int rc = packfmt_resident(pack,name,&v);
    if (!rc && (v.is_affine || v.tensor.dtype != Q4_DTYPE_I64 || v.tensor.rank != 1 ||
                v.tensor.shape[0] != count || v.tensor.range.bytes != count * sizeof(int64_t))) rc = PACKFMT_INVALID;
    if (rc) {
        failure(error,rc,[NSString stringWithFormat:@"Invalid hash constant tensor %s",name]);
        return nil;
    }
    NSMutableData *data = [NSMutableData dataWithLength:count*sizeof(int64_t)];
    size_t got = 0;
    while (got < data.length) {
        const ssize_t n = pread(v.fd,(char *)data.mutableBytes+got,data.length-got,(off_t)(v.tensor.range.offset+got));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            failure(error,PACKFMT_IO,[NSString stringWithFormat:@"Cannot read hash constant tensor %s",name]);
            return nil;
        }
        got += (size_t)n;
    }
    return data;
}

@interface Q4EdgePLE : NSObject {
@package
    uint32_t layer, rowBits, historyCount;
    hc_ple_weights weights;
    engram_hash_spec hash;
    NSData *mult, *sizes, *offsets;
    id<MTLBuffer> history, nextHistory, prefixHistory, draftSavedHistory;
    BOOL hasHistory, draftSavedHasHistory, sessionHasHistory;
}
@end
@implementation Q4EdgePLE
@end

@interface Q4EdgeTilePLE : NSObject {
@package
    id<MTLBuffer> rows, indices, evictedHistory, workspace;
    NSUInteger workspaceOffset;  /* the hc_encode_ple workspace of the last encode, for an interior capture */
    hc_weight_layout layout;
    NSData *orderedIDs;
    uint32_t unique;
    BOOL encoded, captured;
}
@end
@implementation Q4EdgeTilePLE
@end

@implementation Q4EdgeChunk {
@package
    uint32_t _tokenCount;
    id<MTLBuffer> ids, mask;
    NSDictionary<NSNumber *,Q4EdgeTilePLE *> *ple;
    dispatch_group_t io;
    int ioStatus;
    uint32_t failedLayer;
    BOOL ready, ingressEncoded, deferred, scheduled, prefixPrepared;
    uint32_t prefixKeep;
    id<MTLCommandBuffer> prefixCommand;
    NSData *plannedTail;  /* a staged tile: the token tail its rows were planned against */
    uint32_t captureKeep;  /* nonzero once a session capture is encoded inside this tile */
    NSData *captureTail;   /* the token tail after its first captureKeep tokens */
}
@end

@interface Q4EdgeResult ()
@property(nonatomic, readwrite, nullable) id<MTLBuffer> logits;
@property(nonatomic, readwrite, nullable) id<MTLBuffer> greedy;
@end
@implementation Q4EdgeResult
@end

static Q4EdgePLE *make_ple(const packfmt *pack, id<MTLDevice> device, id<MTLBuffer> resident,
                          uint32_t layer, uint32_t hidden, uint32_t order, uint32_t headsPer,
                          uint32_t dim, uint32_t taps, uint32_t eos, NSError **error) {
    const uint64_t heads = (uint64_t)(order-1)*headsPer, historyCount = (uint64_t)(taps-1)*order;
    if (order < 2 || !headsPer || heads > dim || dim % heads || !taps || historyCount > UINT32_MAX) {
        failure(error,PACKFMT_INVALID,@"Invalid text_config Engram geometry");
        return nil;
    }
    packfmt_engram_view row;
    const int rc = packfmt_engram_row(pack,layer,0,&row);
    if (rc || row.tensor.shape[0] != dim/heads) {
        failure(error,rc ? rc : PACKFMT_INVALID,[NSString stringWithFormat:@"Invalid Engram table for layer %u",layer]);
        return nil;
    }
    Q4EdgePLE *p = [[Q4EdgePLE alloc] init];
    p->layer = layer;
    p->historyCount = (uint32_t)historyCount;
    p->rowBits = row.is_affine ? row.affine.bits : 16;
    p->weights.heads = (uint32_t)heads;
    p->weights.row_width = dim/(uint32_t)heads;
    p->weights.kernel = taps;
    p->weights.dilation = order;
    const NSUInteger historyBytes = (NSUInteger)historyCount*hidden*Q4_HC_STREAMS*sizeof(float);
    if (historyBytes) {
        p->history = [device newBufferWithLength:historyBytes options:MTLResourceStorageModePrivate];
        p->nextHistory = [device newBufferWithLength:historyBytes options:MTLResourceStorageModePrivate];
        if (!p->history || !p->nextHistory) {
            failure(error,PACKFMT_NOMEM,@"Cannot allocate PLE histories"); return nil;
        }
    }
    char name[192];
#define PLE_WEIGHT(field, suffix) do { \
    snprintf(name,sizeof name,"model.language_model.layers.%u.ple.%s",layer,suffix); \
    if (!bind_weight(pack,resident,name,&p->weights.field,error)) return nil; \
} while (0)
    PLE_WEIGHT(key,"key_proj.weight"); PLE_WEIGHT(value,"value_proj.weight");
    PLE_WEIGHT(norm_key,"norm_key.weight"); PLE_WEIGHT(norm_query,"norm_query.weight");
    PLE_WEIGHT(norm_conv,"norm_conv.weight"); PLE_WEIGHT(conv,"conv1d.weight");
#undef PLE_WEIGHT
#define PLE_HASH(field, suffix, count) do { \
    snprintf(name,sizeof name,"model.language_model.layers.%u.ple.ple_embedding.%s",layer,suffix); \
    p->field = read_int64(pack,name,count,error); if (!p->field) return nil; \
} while (0)
    PLE_HASH(mult,"layer_multipliers",order);
    PLE_HASH(sizes,"ngram_heads_vocab_sizes",(NSUInteger)heads);
    PLE_HASH(offsets,"ngram_heads_offsets",(NSUInteger)heads);
#undef PLE_HASH
    p->hash = (engram_hash_spec){order,headsPer,eos,p->mult.bytes,p->sizes.bytes,p->offsets.bytes};
    return p;
}

static int compare_ids(const void *a, const void *b) {
    const int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

static int plan_rows(id<MTLDevice> device, Q4EdgePLE *p, Q4EdgeTilePLE *dst,
                    uint32_t tokens, const int64_t *ids, NSData *tail, const uint8_t *mask) {
    const uint32_t count = tokens*p->weights.heads;
    NSMutableData *requested = [NSMutableData dataWithLength:(NSUInteger)count*sizeof(int64_t)];
    int rc = engram_hash_rows(&p->hash,ids,tokens,tail.bytes,tail.length/sizeof(int64_t),mask,requested.mutableBytes);
    if (rc) return rc;
    NSMutableData *sorted = [requested mutableCopy];
    int64_t *ordered = sorted.mutableBytes;
    qsort(ordered,count,sizeof(*ordered),compare_ids);
    uint32_t unique = 1;
    for (uint32_t i = 1; i < count; ++i) {
        if (ordered[i] != ordered[unique-1]) ordered[unique++] = ordered[i];
    }
    const size_t bytes = engram_row_batch_bytes(unique,p->weights.row_width,p->rowBits);
    if (!bytes) return PACKFMT_INVALID;
    dst->indices = [device newBufferWithLength:(NSUInteger)count*sizeof(uint32_t) options:MTLResourceStorageModeShared];
    dst->rows = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!dst->indices || !dst->rows) return PACKFMT_NOMEM;
    rc = engram_sparse_indices(requested.bytes,count,ordered,unique,dst->indices.contents);
    if (rc) return rc;
    dst->orderedIDs = sorted;
    dst->unique = unique;
    return engram_row_batch_layout(unique,p->weights.row_width,p->rowBits,&dst->layout.affine,&dst->layout.raw);
}

static int fill_rows(const packfmt *pack, Q4EdgePLE *p, Q4EdgeTilePLE *dst) {
    q4_affine_view affine;
    q4_tensor_view raw;
    int rc = engram_read_pack_rows(pack,p->layer,dst->orderedIDs.bytes,dst->unique,
                                   p->weights.row_width,p->rowBits,dst->rows.contents,dst->rows.length,&affine,&raw);
    dst->orderedIDs = nil;
    return rc;
}

/* The token tail after the first `keep` tokens of a tile: the last `capacity` tokens of the old tail then the tile. */
static NSData *next_tail(NSData *tail, uint32_t capacity, const uint32_t *ids, const uint8_t *mask, uint32_t eos,
                         uint32_t keep) {
    const uint32_t added = MIN(capacity,keep);
    const NSUInteger retained = MIN((NSUInteger)capacity-added,tail.length/sizeof(int64_t));
    NSMutableData *next = [NSMutableData dataWithLength:(retained+added)*sizeof(int64_t)];
    int64_t *dst = next.mutableBytes;
    if (retained) memcpy(dst,(const int64_t *)tail.bytes+tail.length/sizeof(int64_t)-retained,
                         retained*sizeof(int64_t));
    for (uint32_t i = 0; i < added; ++i) {
        const uint32_t t = keep-added+i;
        dst[retained+i] = mask && !mask[t] ? eos : ids[t];
    }
    return next;
}

static BOOL same_tail(NSData *a, NSData *b) {
    return a.length == b.length && (!a.length || !memcmp(a.bytes,b.bytes,a.length));
}

static id<MTLBuffer> ensure_private(id<MTLDevice> device, id<MTLBuffer> __strong *slot, NSUInteger bytes) {
    if (*slot && (*slot).length >= bytes) return *slot;
    id<MTLBuffer> buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    if (buffer) *slot = buffer;
    return buffer;
}

@implementation Q4NativeEdges {
    const packfmt *_pack;
    id<MTLDevice> _device;
    id<MTLBuffer> _resident;
    Q4HCMetal *_hc;
    id<MTLComputePipelineState> _embed, _select, _affine, _affineBatch, _argmaxPartial, _argmaxFinish;
    id<MTLComputePipelineState> _finalHCUpMMA, _lmHeadMMA, _pleState;
    hc_weight _embedding, _head;
    hc_mix_weights _mixer;
    NSDictionary<NSNumber *,Q4EdgePLE *> *_ple;
    dispatch_queue_t _prefetchQueue;
    Q4EdgeChunk *_active;
    NSMutableArray<Q4EdgeChunk *> *_staged;
    NSData *_tail, *_draftSavedTail, *_sessionTail;
    BOOL _inDraftSpec, _sessionSaved;
    uint32_t _tailCapacity, _eos;
    id<MTLBuffer> _mixScratch, _mixWorkScratch, _argmaxPartialScratch, _logitsScratch, _selectedScratch;
}

- (instancetype)initWithPack:(const packfmt *)pack device:(id<MTLDevice>)device
                     library:(id<MTLLibrary>)library resident:(id<MTLBuffer>)resident
                  textConfig:(NSDictionary *)config error:(NSError **)error {
    if (!(self = [super init])) return nil;
    _pack = pack; _device = device; _resident = resident;
    _hiddenSize = number_u32(config[@"hidden_size"]);
    _vocabSize = number_u32(config[@"vocab_size"]);
    _mixer.rank = number_u32(config[@"hc_lowrank"]);
    id eps = config[@"rms_norm_eps"];
    _rmsEpsilon = [eps isKindOfClass:NSNumber.class] ? [eps floatValue] : 0;
    NSArray *layers = config[@"ple_layer_ids"];
    if (!pack || !device || !library || !resident || !_hiddenSize || _hiddenSize > UINT32_MAX/Q4_HC_STREAMS ||
        !_vocabSize || !_mixer.rank || number_u32(config[@"hc_count"]) != Q4_HC_STREAMS ||
        !isfinite(_rmsEpsilon) || _rmsEpsilon <= 0 || ![layers isKindOfClass:NSArray.class]) {
        failure(error,PACKFMT_INVALID,@"Invalid native text_config or edge binding"); return nil;
    }
    if (!bind_weight(pack,resident,"model.language_model.embed_tokens.weight",&_embedding,error) ||
        !bind_weight(pack,resident,"lm_head.weight",&_head,error) ||
        !bind_weight(pack,resident,"model.language_model.hyper_connection_mixer.hc_norm.weight",&_mixer.norm,error) ||
        !bind_weight(pack,resident,"model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",&_mixer.down,error) ||
        !bind_weight(pack,resident,"model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",&_mixer.up,error)) return nil;
    if (!native_matrix(_embedding,_vocabSize,_hiddenSize) || !native_matrix(_head,_vocabSize,_hiddenSize)) {
        failure(error,PACKFMT_INVALID,@"Embedding and LM head must be native group64 Q4/Q8 [vocab,hidden]"); return nil;
    }
    if (!(_hc = [[Q4HCMetal alloc] initWithDevice:device library:library error:error]) ||
        !(_affine = q4_affine_pipeline(device,library,error)) ||
        !(_affineBatch = q4_affine_batch_pipeline(device,library,error)) ||
        !(_embed = pipeline(device,library,@"edges_embed_tile",error)) ||
        !(_select = pipeline(device,library,@"edges_select",error)) ||
        !(_argmaxPartial = pipeline(device,library,@"edges_argmax_partial",error)) ||
        !(_argmaxFinish = pipeline(device,library,@"edges_argmax_finish",error))) return nil;
    if (layers.count) {
        const uint32_t nLayers = number_u32(config[@"num_hidden_layers"]);
        id eos = config[@"eos_token_id"];
        if ([eos isKindOfClass:NSArray.class]) eos = [eos firstObject];
        const double e = [eos isKindOfClass:NSNumber.class] ? [eos doubleValue] : -1;
        if (!(e >= 0 && e < _vocabSize && floor(e) == e) || !nLayers) {
            failure(error,PACKFMT_INVALID,@"Invalid EOS or layer count in text_config"); return nil;
        }
        _eos = (uint32_t)e;
        NSMutableDictionary *pts = [NSMutableDictionary dictionaryWithCapacity:layers.count];
        for (id ref in layers) {
            const uint32_t l = number_u32(ref);
            if (!l || l > nLayers || pts[@(l-1)]) {
                failure(error,PACKFMT_INVALID,@"Invalid or duplicate one-based PLE layer ID"); return nil;
            }
            Q4EdgePLE *p = make_ple(pack,device,resident,l-1,_hiddenSize,number_u32(config[@"ngram_size"]),
                number_u32(config[@"heads_per_ngram"]),number_u32(config[@"ple_embed_dim"]),
                number_u32(config[@"ple_conv_kernel_size"]),_eos,error);
            if (!p) return nil;
            pts[@(l-1)] = p;
            _tailCapacity = p->hash.ngram_size-1;
        }
        _ple = pts;
        /* Staged tiles have independent row buffers and immutable input tails. Their reads can
         * overlap; each consumer still waits on its own group and commits in token order. */
        _prefetchQueue = dispatch_queue_create("m1moe.engram.prefetch",DISPATCH_QUEUE_CONCURRENT);
        if (!(_pleState = pipeline(device,library,@"hc_ple_state",error))) return nil;
    }
    return self;
}

- (Q4EdgeChunk *)beginChunkWithTokenIDs:(const uint32_t *)input count:(uint32_t)count
                             validMask:(const uint8_t *)mask error:(NSError **)error {
    return [self beginChunkWithTokenIDs:input count:count validMask:mask deferredRows:NO error:error];
}

- (Q4EdgeChunk *)beginChunkWithTokenIDs:(const uint32_t *)input count:(uint32_t)count
                             validMask:(const uint8_t *)mask deferredRows:(BOOL)deferred error:(NSError **)error {
    if (_active || !input || !count || count > UINT32_MAX/Q4_HC_STREAMS/_hiddenSize) {
        failure(error,PACKFMT_INVALID,@"Expected a nonempty tile with no other active sequence work"); return nil;
    }
    Q4EdgeChunk *chunk = mask || deferred ? nil : [self takeStagedTileForTokenIDs:input count:count];
    if (!chunk) chunk = [self newChunkWithTokenIDs:input count:count validMask:mask deferredRows:deferred tail:_tail
                                             error:error];
    if (!chunk) return nil;
    _active = chunk;
    return chunk;
}

/* Plans and reads a tile's Engram rows on the prefetch queue against `tail`; does not make the tile active. */
- (Q4EdgeChunk *)newChunkWithTokenIDs:(const uint32_t *)input count:(uint32_t)count
                             validMask:(const uint8_t *)mask deferredRows:(BOOL)deferred tail:(NSData *)tail
                                 error:(NSError **)error {
    for (uint32_t i = 0; i < count; ++i) if (input[i] >= _vocabSize) {
        failure(error,PACKFMT_INVALID,[NSString stringWithFormat:@"Token %u outside vocabulary",input[i]]); return nil;
    }
    Q4EdgeChunk *chunk = [Q4EdgeChunk new];
    chunk->_tokenCount = count;
    chunk->ids = [_device newBufferWithBytes:input length:(NSUInteger)count*sizeof(uint32_t) options:MTLResourceStorageModeShared];
    chunk->deferred = deferred;
    if (mask && _ple.count) chunk->mask = [_device newBufferWithBytes:mask length:count options:MTLResourceStorageModeShared];
    if (!chunk->ids || (mask && _ple.count && !chunk->mask)) {
        failure(error,PACKFMT_NOMEM,@"Cannot stage tile tokens"); return nil;
    }
    if (_ple.count) {
        NSMutableDictionary *slots = [NSMutableDictionary dictionaryWithCapacity:_ple.count];
        for (NSNumber *layer in _ple) {
            Q4EdgePLE *p = _ple[layer];
            if (count > UINT32_MAX/p->weights.heads) {
                failure(error,PACKFMT_INVALID,@"Tile Engram lookup count exceeds U32"); return nil;
            }
            slots[layer] = [Q4EdgeTilePLE new];
        }
        chunk->ple = slots;
        chunk->io = dispatch_group_create();
        void (^plan)(void) = ^{
            const uint32_t *source = chunk->ids.contents;
            NSMutableData *tokens = [NSMutableData dataWithLength:(NSUInteger)count*sizeof(int64_t)];
            int64_t *signedIDs = tokens.mutableBytes;
            for (uint32_t i = 0; i < count; ++i) signedIDs[i] = source[i];
            for (NSNumber *layer in self->_ple) {
                Q4EdgePLE *p = self->_ple[layer];
                chunk->ioStatus = plan_rows(self->_device,p,chunk->ple[layer],count,signedIDs,tail,chunk->mask.contents);
                if (chunk->ioStatus) { chunk->failedLayer = p->layer; break; }
            }
        };
        if (deferred) {
            plan();
            if (chunk->ioStatus) {
                failure(error,chunk->ioStatus,@"Cannot plan deferred Engram rows"); return nil;
            }
        }
        dispatch_group_async(chunk->io,_prefetchQueue,^{
            @autoreleasepool {
                if (!deferred) plan();
                for (NSNumber *layer in self->_ple) {
                    if (chunk->ioStatus) break;
                    Q4EdgePLE *p = self->_ple[layer];
                    chunk->ioStatus = fill_rows(self->_pack,p,chunk->ple[layer]);
                    if (chunk->ioStatus) chunk->failedLayer = p->layer;
                }
            }
        });
    }
    return chunk;
}

/* Staged tiles that will not be used. Their queued reads borrow the pack, so they finish before the tiles go. */
- (void)dropStagedTiles {
    for (Q4EdgeChunk *chunk in _staged) if (chunk->io) dispatch_group_wait(chunk->io,DISPATCH_TIME_FOREVER);
    [_staged removeAllObjects];
}

- (void)stageTilesForTokenIDs:(const uint32_t *)input count:(uint32_t)count tile:(uint32_t)tile {
    [self dropStagedTiles];
    if (!_ple.count || !input || !tile) return;
    if (!_staged) _staged = [NSMutableArray array];
    NSData *tail = _tail;
    for (uint32_t s = 0; s < count; s += tile) {
        const uint32_t b = MIN(tile,count-s);
        if (b > UINT32_MAX/Q4_HC_STREAMS/_hiddenSize) break;
        Q4EdgeChunk *chunk = [self newChunkWithTokenIDs:input+s count:b validMask:NULL deferredRows:NO tail:tail error:NULL];
        if (!chunk) break;
        chunk->plannedTail = tail;
        [_staged addObject:chunk];
        if (_tailCapacity) tail = next_tail(tail,_tailCapacity,input+s,NULL,_eos,b);
    }
}

/* The next staged tile when it covers exactly these tokens against the current tail; otherwise nil and the caller plans. */
- (Q4EdgeChunk *)takeStagedTileForTokenIDs:(const uint32_t *)input count:(uint32_t)count {
    Q4EdgeChunk *chunk = _staged.firstObject;
    if (!chunk || chunk->_tokenCount != count || memcmp(chunk->ids.contents,input,(size_t)count*sizeof(uint32_t)) ||
        !same_tail(chunk->plannedTail,_tail)) return nil;
    [_staged removeObjectAtIndex:0];
    return chunk;
}

- (BOOL)preparePrefixCommitForChunk:(Q4EdgeChunk *)chunk error:(NSError **)error {
    if (!chunk || chunk != _active || chunk.tokenCount < 2 || chunk->prefixPrepared ||
        chunk->ingressEncoded || chunk->scheduled)
        return failure(error,PACKFMT_INVALID,@"Expected an unencoded verification tile of width greater than one");
    for (Q4EdgeTilePLE *d in chunk->ple.objectEnumerator) if (d->encoded)
        return failure(error,PACKFMT_INVALID,@"Prefix preparation must precede every PLE encoder");
    const NSUInteger rowBytes = (NSUInteger)_hiddenSize*Q4_HC_STREAMS*sizeof(float);
    for (NSNumber *layer in _ple) {
        const uint32_t capacity = _ple[layer]->historyCount;
        if (!capacity || chunk.tokenCount <= capacity) continue;
        // Preserve only normalized rows that will not already be in nextHistory.
        Q4EdgeTilePLE *d = chunk->ple[layer];
        if (!d->evictedHistory)
            d->evictedHistory = [_device newBufferWithLength:(chunk.tokenCount-capacity)*rowBytes
                                                    options:MTLResourceStorageModePrivate];
        if (!d->evictedHistory) return failure(error,PACKFMT_NOMEM,@"Cannot retain evicted PLE rows");
    }
    chunk->prefixPrepared = YES;
    return YES;
}

- (BOOL)encodeIngress:(id<MTLComputeCommandEncoder>)enc chunk:(Q4EdgeChunk *)chunk
                output:(hc_slice)output error:(NSError **)error {
    if (!chunk || chunk != _active || chunk->ingressEncoded)
        return failure(error,PACKFMT_INVALID,@"Invalid or already encoded ingress tile");
    if (![self encodeEmbeddings:enc tokenIDs:chunk->ids count:chunk.tokenCount output:output error:error]) return NO;
    chunk->ingressEncoded = YES;
    return YES;
}

- (BOOL)markExternalIngressForChunk:(Q4EdgeChunk *)chunk error:(NSError **)error {
    if (!chunk || chunk != _active || chunk->ingressEncoded)
        return failure(error,PACKFMT_INVALID,@"Invalid or already encoded ingress tile");
    chunk->ingressEncoded = YES;
    return YES;
}

- (BOOL)encodeEmbeddings:(id<MTLComputeCommandEncoder>)enc tokenIDs:(id<MTLBuffer>)ids
                    count:(uint32_t)count output:(hc_slice)output error:(NSError **)error {
    const uint32_t width = _hiddenSize*Q4_HC_STREAMS;
    if (!enc || !ids || !count || count > UINT32_MAX/width || (NSUInteger)count*sizeof(uint32_t) > ids.length ||
        !slice_fits(output,(NSUInteger)count*width*sizeof(float)))
        return failure(error,PACKFMT_INVALID,@"Invalid embedding IDs buffer or output tile");
    [enc setComputePipelineState:_embed];
    [enc setBuffer:_resident offset:0 atIndex:0];
    [enc setBytes:&_embedding.layout.affine length:sizeof(q4_affine_view) atIndex:1];
    [enc setBuffer:ids offset:0 atIndex:2];
    [enc setBuffer:output.buffer offset:output.offset atIndex:3];
    [enc dispatchThreads:MTLSizeMake(_hiddenSize,count,1)
        threadsPerThreadgroup:MTLSizeMake(_embed.threadExecutionWidth,1,1)];
    return YES;
}

- (BOOL)waitForPLE:(Q4EdgeChunk *)chunk error:(NSError **)error {
    if (!chunk || chunk != _active) return failure(error,PACKFMT_INVALID,@"Not the active tile");
    if (chunk->io) dispatch_group_wait(chunk->io,DISPATCH_TIME_FOREVER);
    if (chunk->ioStatus) return failure(error,chunk->ioStatus,
        [NSString stringWithFormat:@"Engram prefetch failed for zero-based layer %u",chunk->failedLayer]);
    chunk->ready = YES;
    return YES;
}

- (BOOL)whenRowsReady:(Q4EdgeChunk *)chunk perform:(void (^)(NSError *))submit error:(NSError **)error {
    if (!chunk || chunk != _active || !chunk->deferred || chunk->scheduled || !submit)
        return failure(error,PACKFMT_INVALID,@"Expected an unscheduled deferred Engram chunk");
    chunk->scheduled = YES;
    void (^publish)(void) = ^{
        NSError *rowError = nil;
        if (chunk->ioStatus) failure(&rowError,chunk->ioStatus,
            [NSString stringWithFormat:@"Engram prefetch failed for zero-based layer %u",chunk->failedLayer]);
        chunk->ready = rowError == nil;
        submit(rowError);
    };
    if (chunk->io) dispatch_group_notify(chunk->io,_prefetchQueue,publish);
    else publish();
    return YES;
}

- (NSUInteger)pleWorkspaceBytesForChunk:(Q4EdgeChunk *)chunk layer:(uint32_t)layer {
    Q4EdgePLE *p = _ple[@(layer)];
    return chunk && chunk == _active && p ? hc_ple_workspace_bytes((hc_tile){chunk.tokenCount,_hiddenSize,_rmsEpsilon},&p->weights) : 0;
}

- (BOOL)encodePLE:(id<MTLComputeCommandEncoder>)enc chunk:(Q4EdgeChunk *)chunk layer:(uint32_t)layer
            hidden:(hc_slice)hidden output:(hc_slice)output workspace:(hc_slice)workspace error:(NSError **)error {
    if (!enc || !chunk || chunk != _active || !(chunk->deferred || chunk->ready))
        return failure(error,PACKFMT_INVALID,@"Expected joined or deferred Engram rows");
    Q4EdgePLE *p = _ple[@(layer)];
    Q4EdgeTilePLE *d = chunk->ple[@(layer)];
    if (!p || !d || d->encoded) return failure(error,PACKFMT_INVALID,@"Not an unencoded PLE layer of this tile");
    hc_ple_weights weights = p->weights;
    weights.rows = (hc_weight){d->rows,d->layout};
    const hc_ple_io io = {.indices={d->indices,0}, .valid={chunk->mask,0}, .hidden_out=output,
        .history={p->history,0}, .previous=p->hasHistory ? p->historyCount : 0, .next_history={p->nextHistory,0},
        .evicted_history={chunk->prefixPrepared ? d->evictedHistory : nil,0}};
    const hc_tile tile = {chunk.tokenCount,_hiddenSize,_rmsEpsilon};
    if (!hc_encode_ple(_hc,enc,tile,&weights,hidden,io,workspace).buffer)
        return failure(error,PACKFMT_INVALID,@"Invalid PLE tensor, workspace or slice");
    d->workspace = workspace.buffer;
    d->workspaceOffset = workspace.offset;
    d->encoded = YES;
    return YES;
}

/* The normalized rows hc_encode_ple leaves in its workspace: its key slice, which follows the embedding slice
 * (kernels/hc_engram.m hc_encode_ple: take embedding, then key; `normalized = key`, 16-byte aligned takes). */
- (hc_slice)normalizedRowsOfChunk:(Q4EdgeChunk *)chunk layer:(Q4EdgePLE *)p tile:(Q4EdgeTilePLE *)d {
    const NSUInteger embedding = (NSUInteger)chunk.tokenCount*p->weights.heads*p->weights.row_width*sizeof(float);
    return (hc_slice){d->workspace,d->workspaceOffset+((embedding+15u)&~(NSUInteger)15u)};
}

- (BOOL)captureSessionCheckpointForChunk:(Q4EdgeChunk *)chunk layer:(uint32_t)layer keep:(uint32_t)keep
                                 encoder:(id<MTLComputeCommandEncoder>)enc buffer:(id<MTLBuffer>)buffer
                                  offset:(NSUInteger)offset error:(NSError **)error {
    Q4EdgePLE *p = _ple[@(layer)];
    Q4EdgeTilePLE *d = chunk ? chunk->ple[@(layer)] : nil;
    const NSUInteger bytes = [self sessionCheckpointBytes];
    if (!enc || !chunk || chunk != _active || _inDraftSpec || !p || !d || !d->encoded || d->captured || !keep ||
        keep > chunk.tokenCount || (chunk->captureKeep && keep != chunk->captureKeep) || !buffer ||
        buffer.device != _device || offset % sizeof(float) || offset > buffer.length || buffer.length-offset < bytes)
        return failure(error,PACKFMT_INVALID,
                       @"Expected one capture per encoded PLE layer of the active tile at a single keep and a large enough buffer");
    if (!chunk->captureKeep) {
        /* This command overwrites the checkpoint region; the new checkpoint is published when the tile commits. */
        [self discardSessionCheckpoint];
        chunk->captureTail = _tailCapacity ? next_tail(_tail,_tailCapacity,chunk->ids.contents,chunk->mask.contents,
                                                       _eos,keep) : nil;
        chunk->captureKeep = keep;
    }
    if (p->historyCount) {
        NSUInteger at = offset;
        for (Q4EdgePLE *q in [self sessionLayers]) {
            if (q == p) break;
            at += q->history.length;
        }
        /* The history after the first `keep` rows: the last historyCount rows of old history ++ normalized[0,keep),
         * zero before the sequence start, exactly as hc_encode_ple forms next_history after a whole tile. */
        const hc_slice normalized = [self normalizedRowsOfChunk:chunk layer:p tile:d];
        const uint32_t width = _hiddenSize*Q4_HC_STREAMS, previous = p->hasHistory ? p->historyCount : 0;
        const uint32_t args[] = {width,previous,keep,p->historyCount};
        [enc setComputePipelineState:_pleState];
        [enc setBuffer:normalized.buffer offset:normalized.offset atIndex:0];
        if (previous) [enc setBuffer:p->history offset:0 atIndex:1];
        else [enc setBuffer:normalized.buffer offset:normalized.offset atIndex:1];
        [enc setBuffer:buffer offset:at atIndex:2];
        [enc setBytes:args length:sizeof args atIndex:3];
        [enc dispatchThreads:MTLSizeMake(width,p->historyCount,1)
            threadsPerThreadgroup:MTLSizeMake(_pleState.threadExecutionWidth,1,1)];
    }
    d->captured = YES;
    return YES;
}

- (void)resetUnencodedPLEForChunk:(Q4EdgeChunk *)chunk fromLayer:(uint32_t)layer {
    if (!chunk || chunk != _active) return;
    for (NSNumber *key in chunk->ple)
        if (key.unsignedIntValue >= layer) { chunk->ple[key]->encoded = NO; chunk->ple[key]->captured = NO; }
}

- (BOOL)canCommitChunk:(Q4EdgeChunk *)chunk error:(NSError **)error {
    if (!chunk->ingressEncoded || (_ple.count && !chunk->ready))
        return failure(error,PACKFMT_INVALID,@"Cannot commit an incomplete ingress/PLE tile");
    for (Q4EdgeTilePLE *d in chunk->ple.objectEnumerator) if (!d->encoded)
        return failure(error,PACKFMT_INVALID,@"Cannot commit without encoding every PLE layer");
    return YES;
}

- (BOOL)encodePrefixHistory:(Q4EdgeChunk *)chunk keep:(uint32_t)keep
                    command:(id<MTLCommandBuffer>)cb error:(NSError **)error {
    if (!chunk || chunk != _active || !chunk->prefixPrepared || !keep || keep >= chunk.tokenCount ||
        chunk->prefixCommand || !cb || cb.status > MTLCommandBufferStatusEnqueued)
        return failure(error,PACKFMT_INVALID,@"Expected one strict partial selection on an unsubmitted resolve command");
    if (![self canCommitChunk:chunk error:error]) return NO;
    for (Q4EdgePLE *p in _ple.objectEnumerator) {
        if (!p->historyCount || p->prefixHistory) continue;
        p->prefixHistory = [_device newBufferWithLength:p->nextHistory.length options:MTLResourceStorageModePrivate];
        if (!p->prefixHistory) return failure(error,PACKFMT_NOMEM,@"Cannot allocate selected PLE history");
    }
    id<MTLBlitCommandEncoder> blit = nil;
    const NSUInteger rowBytes = (NSUInteger)_hiddenSize*Q4_HC_STREAMS*sizeof(float);
    for (NSNumber *layer in _ple) {
        Q4EdgePLE *p = _ple[layer];
        const uint32_t capacity = p->historyCount;
        if (!capacity) continue;
        if (!blit) blit = cb.blitCommandEncoder;
        if (!blit) return failure(error,PACKFMT_INVALID,@"Cannot encode the selected PLE history");
        // The selected tail is the old suffix (or zeros), then accepted
        // normalized rows drawn from the evicted rows and the full new tail.
        const uint32_t newRows = MIN(keep,capacity), oldRows = capacity-newRows;
        const uint32_t first = keep-newRows, retained = MIN(chunk.tokenCount,capacity);
        const uint32_t evicted = chunk.tokenCount-retained, earlyEnd = MIN(keep,evicted);
        const uint32_t early = earlyEnd > first ? earlyEnd-first : 0;
        if (oldRows) {
            if (p->hasHistory)
                [blit copyFromBuffer:p->history sourceOffset:(capacity-oldRows)*rowBytes toBuffer:p->prefixHistory
                    destinationOffset:0 size:oldRows*rowBytes];
            else [blit fillBuffer:p->prefixHistory range:NSMakeRange(0,oldRows*rowBytes) value:0];
        }
        if (early) {
            Q4EdgeTilePLE *d = chunk->ple[layer];
            [blit copyFromBuffer:d->evictedHistory sourceOffset:first*rowBytes toBuffer:p->prefixHistory
                destinationOffset:oldRows*rowBytes size:early*rowBytes];
        }
        if (newRows > early) {
            const uint32_t late = capacity-retained+(first+early-evicted);
            [blit copyFromBuffer:p->nextHistory sourceOffset:late*rowBytes toBuffer:p->prefixHistory
                destinationOffset:(oldRows+early)*rowBytes size:(newRows-early)*rowBytes];
        }
    }
    [blit endEncoding];
    chunk->prefixKeep = keep;
    chunk->prefixCommand = cb;
    return YES;
}

- (BOOL)commitChunk:(Q4EdgeChunk *)chunk keep:(uint32_t)keep {
    if (_tailCapacity) _tail = next_tail(_tail,_tailCapacity,chunk->ids.contents,chunk->mask.contents,_eos,keep);
    for (Q4EdgePLE *p in _ple.objectEnumerator) {
        id<MTLBuffer> old = p->history;
        if (keep == chunk.tokenCount) {
            p->history = p->nextHistory;
            p->nextHistory = old;
        } else {
            p->history = p->prefixHistory;
            p->prefixHistory = old;
        }
        p->hasHistory = p->historyCount != 0;
    }
    if (chunk->captureKeep && keep >= chunk->captureKeep) [self publishSessionCaptureOfChunk:chunk];
    chunk->prefixCommand = nil;
    _active = nil;
    return YES;
}

- (BOOL)finishChunk:(Q4EdgeChunk *)chunk success:(BOOL)success error:(NSError **)error {
    if (!chunk || chunk != _active) return failure(error,PACKFMT_INVALID,@"Not the active tile");
    if (!success) {
        if (chunk->io) dispatch_group_wait(chunk->io,DISPATCH_TIME_FOREVER);
        chunk->prefixCommand = nil;
        _active = nil;
        return YES;
    }
    if (chunk->prefixCommand)
        return failure(error,PACKFMT_INVALID,@"A selected prefix cannot be committed as a full tile");
    if (![self canCommitChunk:chunk error:error]) return NO;
    return [self commitChunk:chunk keep:chunk.tokenCount];
}

- (BOOL)finishChunk:(Q4EdgeChunk *)chunk keepingPrefix:(uint32_t)keep error:(NSError **)error {
    if (!chunk || chunk != _active || !keep || keep >= chunk.tokenCount || keep != chunk->prefixKeep ||
        !chunk->prefixCommand || chunk->prefixCommand.status != MTLCommandBufferStatusCompleted)
        return failure(error,PACKFMT_INVALID,@"Expected a completed resolve command for the selected prefix");
    return [self commitChunk:chunk keep:keep];
}

- (BOOL)beginDraftSpeculationOnCommand:(id<MTLCommandBuffer>)cb error:(NSError **)error {
    if (_active || _inDraftSpec || !cb || cb.status > MTLCommandBufferStatusEnqueued)
        return failure(error,PACKFMT_INVALID,@"Cannot begin draft speculation on active edge tile");
    _draftSavedTail = [_tail copy];
    id<MTLBlitCommandEncoder> blit = nil;
    for (Q4EdgePLE *p in _ple.objectEnumerator) {
        p->draftSavedHasHistory = p->hasHistory;
        if (!p->hasHistory || !p->historyCount) continue;
        if (!p->draftSavedHistory) {
            p->draftSavedHistory = [_device newBufferWithLength:p->history.length options:MTLResourceStorageModePrivate];
            if (!p->draftSavedHistory) {
                if (blit) [blit endEncoding];
                _draftSavedTail = nil;
                return failure(error,PACKFMT_NOMEM,@"Cannot allocate draft PLE history snapshot");
            }
        }
        if (!blit) blit = cb.blitCommandEncoder;
        if (!blit) {
            _draftSavedTail = nil;
            return failure(error,PACKFMT_INVALID,@"Cannot encode draft PLE history save");
        }
        [blit copyFromBuffer:p->history sourceOffset:0 toBuffer:p->draftSavedHistory destinationOffset:0 size:p->history.length];
    }
    if (blit) [blit endEncoding];
    _inDraftSpec = YES;
    return YES;
}

- (BOOL)rollbackDraftSpeculationOnCommand:(id<MTLCommandBuffer>)cb error:(NSError **)error {
    if (_active || !_inDraftSpec || !cb || cb.status > MTLCommandBufferStatusEnqueued)
        return failure(error,PACKFMT_INVALID,@"No active draft speculation to roll back");
    _tail = _draftSavedTail;
    _draftSavedTail = nil;
    id<MTLBlitCommandEncoder> blit = nil;
    for (Q4EdgePLE *p in _ple.objectEnumerator) {
        p->hasHistory = p->draftSavedHasHistory;
        if (!p->hasHistory || !p->historyCount) continue;
        if (!blit) blit = cb.blitCommandEncoder;
        if (!blit) return failure(error,PACKFMT_INVALID,@"Cannot encode draft PLE history restore");
        [blit copyFromBuffer:p->draftSavedHistory sourceOffset:0 toBuffer:p->history destinationOffset:0 size:p->history.length];
    }
    if (blit) [blit endEncoding];
    _inDraftSpec = NO;
    return YES;
}

- (BOOL)resetSequence {
    if (_active) return NO;
    _tail = nil;
    [self dropStagedTiles];
    _draftSavedTail = nil;
    _inDraftSpec = NO;
    [self discardSessionCheckpoint];
    for (Q4EdgePLE *p in _ple.objectEnumerator) { p->hasHistory = NO; p->draftSavedHasHistory = NO; }
    return YES;
}

/* Session histories are laid out by ascending PLE layer, each at its full history length. */
- (NSArray<Q4EdgePLE *> *)sessionLayers {
    NSMutableArray<Q4EdgePLE *> *layers = [NSMutableArray array];
    for (NSNumber *key in [_ple.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
        Q4EdgePLE *p = _ple[key];
        if (p->historyCount && p->history) [layers addObject:p];
    }
    return layers;
}

- (NSUInteger)sessionCheckpointBytes {
    NSUInteger bytes = 0;
    for (Q4EdgePLE *p in [self sessionLayers]) bytes += p->history.length;
    return bytes;
}

- (BOOL)restoreSessionCheckpointOnCommand:(id<MTLCommandBuffer>)cb buffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset
                                    error:(NSError **)error {
    /* Without PLE layers the Engram state is empty, so every point is a checkpoint. */
    if (!_sessionSaved && _ple.count) return failure(error,PACKFMT_INVALID,@"No saved edge session checkpoint");
    const NSUInteger bytes = [self sessionCheckpointBytes];
    if (_active || _inDraftSpec || !cb || cb.status != MTLCommandBufferStatusNotEnqueued || !buffer ||
        buffer.device != _device || offset > buffer.length || buffer.length - offset < bytes)
        return failure(error,PACKFMT_INVALID,@"Session checkpoint requires an idle edge sequence and a large enough buffer");
    id<MTLBlitCommandEncoder> blit = nil;
    NSUInteger at = offset;
    for (Q4EdgePLE *p in [self sessionLayers]) {
        if (p->sessionHasHistory) {
            if (!blit) blit = cb.blitCommandEncoder;
            if (!blit) return failure(error,PACKFMT_INVALID,@"Cannot encode PLE session history restore");
            [blit copyFromBuffer:buffer sourceOffset:at toBuffer:p->history destinationOffset:0 size:p->history.length];
        }
        at += p->history.length;
    }
    if (blit) [blit endEncoding];
    [self dropStagedTiles]; /* planned against the abandoned token tail */
    _tail = _sessionTail;
    for (Q4EdgePLE *p in _ple.objectEnumerator) p->hasHistory = p->sessionHasHistory;
    return YES;
}

- (void)discardSessionCheckpoint {
    _sessionTail = nil;
    _sessionSaved = NO;
    for (Q4EdgePLE *p in _ple.objectEnumerator) p->sessionHasHistory = NO;
}

/* A committed tile that kept its captured prefix: the checkpoint is the state after that prefix once every PLE layer
 * was captured after its latest encode. Otherwise the overwritten checkpoint stays discarded. */
- (void)publishSessionCaptureOfChunk:(Q4EdgeChunk *)chunk {
    for (Q4EdgeTilePLE *d in chunk->ple.objectEnumerator) if (!d->captured) return;
    _sessionTail = chunk->captureTail;
    for (Q4EdgePLE *p in _ple.objectEnumerator) p->sessionHasHistory = p->historyCount != 0;
    _sessionSaved = YES;
}

- (BOOL)embeddingBuffer:(id<MTLBuffer> *)buffer view:(q4_affine_view *)view {
    if (!buffer || !view) return NO;
    *buffer = _embedding.buffer;
    *view = _embedding.layout.affine;
    return YES;
}

- (BOOL)lmHeadBuffer:(id<MTLBuffer> *)buffer view:(q4_affine_view *)view {
    if (!buffer || !view) return NO;
    *buffer = _head.buffer;
    *view = _head.layout.affine;
    return YES;
}

- (BOOL)prepareFinalTailMMAWithLibrary:(id<MTLLibrary>)library {
    const q4_affine_view up = _mixer.up.layout.affine, head = _head.layout.affine;
    if (up.bits != 8 || (head.bits != 4 && head.bits != 8) || !q4_affine_tail_mma_shape(up) || !q4_affine_tail_mma_shape(head)) return NO;
    id<MTLComputePipelineState> upPSO = q4_affine_tail_mma_pipeline(_device,library,up);
    id<MTLComputePipelineState> headPSO = upPSO ? q4_affine_tail_mma_pipeline(_device,library,head) : nil;
    if (!headPSO) return NO;
    _finalHCUpMMA = upPSO;
    _lmHeadMMA = headPSO;
    return YES;
}

- (id<MTLBuffer>)encodeFinalMixer:(id<MTLComputeCommandEncoder>)enc hidden:(hc_slice)hidden
                             count:(uint32_t)count upMMA:(id<MTLComputePipelineState>)upMMA
                            usedMMA:(BOOL *)usedMMA error:(NSError **)error {
    const hc_tile tile = {count,_hiddenSize,_rmsEpsilon};
    const NSUInteger workBytes = hc_mix_workspace_bytes(tile,_mixer.rank);
    if (!workBytes || workBytes > _device.maxBufferLength) {
        failure(error,PACKFMT_INVALID,@"Invalid final mixer workspace size"); return nil;
    }
    id<MTLBuffer> mixed = ensure_private(_device,&_mixScratch,(NSUInteger)count*_hiddenSize*sizeof(float));
    id<MTLBuffer> work = ensure_private(_device,&_mixWorkScratch,workBytes);
    if (!mixed || !work) { failure(error,PACKFMT_NOMEM,@"Cannot allocate final mixer workspace"); return nil; }
    /* The final mixer is the output norm (phase1/reference/golden.py:176–186).
     * Its RMSNorm lives inside the four-stream no-inject mix, never after it. */
    if (!hc_encode_final_mix(_hc,enc,tile,&_mixer,hidden,(hc_slice){mixed,0},(hc_slice){work,0},upMMA,usedMMA)) {
        failure(error,PACKFMT_INVALID,@"Cannot encode final mixer"); return nil;
    }
    return mixed;
}

- (BOOL)encodeLogits:(id<MTLComputeCommandEncoder>)enc mixed:(hc_slice)mixed
               output:(id<MTLBuffer>)output count:(uint32_t)count error:(NSError **)error {
    return q4_affine_encode_batched(enc,_affine,_affineBatch,_resident,_head.layout.affine,
                                   mixed.buffer,mixed.offset,output,0,count,Q4_DTYPE_F32,Q4_DTYPE_F32) ||
           failure(error,PACKFMT_INVALID,@"Cannot encode native LM head");
}

- (id<MTLBuffer>)encodeArgmax:(id<MTLComputeCommandEncoder>)enc logits:(hc_slice)logits
                          count:(uint32_t)count error:(NSError **)error {
    const uint32_t groups = MIN(128u,1u+(_vocabSize-1)/256u);
    const NSUInteger partialBytes = (NSUInteger)count*groups*2*sizeof(uint32_t);
    if (partialBytes > _device.maxBufferLength) {
        failure(error,PACKFMT_INVALID,@"Greedy reduction exceeds Metal buffer size"); return nil;
    }
    id<MTLBuffer> ids = [_device newBufferWithLength:(NSUInteger)count*sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> partial = ensure_private(_device,&_argmaxPartialScratch,partialBytes);
    if (!ids || !partial) { failure(error,PACKFMT_NOMEM,@"Cannot allocate greedy reduction"); return nil; }
    [enc setComputePipelineState:_argmaxPartial];
    [enc setBuffer:logits.buffer offset:logits.offset atIndex:0]; [enc setBuffer:partial offset:0 atIndex:1];
    [enc setBytes:&_vocabSize length:sizeof(_vocabSize) atIndex:2];
    [enc setBytes:&groups length:sizeof(groups) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(groups,count,1)
        threadsPerThreadgroup:MTLSizeMake(_argmaxPartial.threadExecutionWidth,1,1)];
    [enc setComputePipelineState:_argmaxFinish];
    [enc setBuffer:partial offset:0 atIndex:0]; [enc setBuffer:ids offset:0 atIndex:1];
    [enc setBytes:&groups length:sizeof(groups) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1,count,1)
        threadsPerThreadgroup:MTLSizeMake(_argmaxFinish.threadExecutionWidth,1,1)];
    return ids;
}

- (id<MTLBuffer>)encodeGreedyRows:(id<MTLComputeCommandEncoder>)enc hidden:(hc_slice)hidden
                              tokenCount:(uint32_t)count error:(NSError **)error {
    return [self encodeGreedyRows:enc hidden:hidden tokenCount:count logits:NULL dispatches:NULL error:error];
}

- (id<MTLBuffer>)encodeGreedyRows:(id<MTLComputeCommandEncoder>)enc hidden:(hc_slice)hidden
                              tokenCount:(uint32_t)count logits:(id<MTLBuffer> __autoreleasing *)capturedLogits
                              dispatches:(Q4EdgeTailDispatches *)dispatches error:(NSError **)error {
    const uint32_t width = _hiddenSize*Q4_HC_STREAMS;
    const NSUInteger rowBytes = (NSUInteger)_vocabSize*sizeof(float);
    if (!enc || !count || count > UINT32_MAX/width || count > _device.maxBufferLength/rowBytes ||
        !slice_fits(hidden,(NSUInteger)count*width*sizeof(float))) {
        failure(error,PACKFMT_INVALID,@"Invalid greedy output tile"); return nil;
    }
    id<MTLBuffer> logits = capturedLogits
        ? [_device newBufferWithLength:(NSUInteger)count*rowBytes options:MTLResourceStorageModeShared]
        : ensure_private(_device,&_logitsScratch,(NSUInteger)count*rowBytes);
    if (!logits) { failure(error,PACKFMT_NOMEM,@"Cannot allocate temporary greedy logits"); return nil; }
    BOOL usedUpMMA = NO;
    id<MTLBuffer> mixed = [self encodeFinalMixer:enc hidden:hidden count:count
                                          upMMA:_finalHCUpMMA usedMMA:&usedUpMMA error:error];
    if (!mixed) return nil;
    const BOOL usedHeadMMA = _lmHeadMMA && q4_affine_encode_tail_mma_f32(enc,_lmHeadMMA,_resident,_head.layout.affine,
                                                                        mixed,0,logits,0,count);
    if (!usedHeadMMA && ![self encodeLogits:enc mixed:(hc_slice){mixed,0} output:logits count:count error:error]) return nil;
    if (dispatches) *dispatches = (usedUpMMA ? Q4EdgeFinalHCUpMMA : 0) | (usedHeadMMA ? Q4EdgeLMHeadMMA : 0);
    id<MTLBuffer> ids = [self encodeArgmax:enc logits:(hc_slice){logits,0} count:count error:error];
    if (ids && capturedLogits) *capturedLogits = logits;
    return ids;
}

- (Q4EdgeResult *)encodeOutput:(id<MTLComputeCommandEncoder>)enc hidden:(hc_slice)hidden
                     tokenCount:(uint32_t)tokenCount logitsRows:(const uint32_t *)requested
                          count:(uint32_t)count greedyLast:(BOOL)greedyLast error:(NSError **)error {
    const uint32_t width = _hiddenSize*Q4_HC_STREAMS;
    if (!enc || !tokenCount || (count && !requested) || (!count && !greedyLast) ||
        !slice_fits(hidden,(NSUInteger)tokenCount*width*sizeof(float))) {
        failure(error,PACKFMT_INVALID,@"Invalid output tensor or requested rows"); return nil;
    }
    const uint32_t last = tokenCount-1;
    uint32_t greedyRow = UINT32_MAX;
    BOOL contiguous = YES;
    uint32_t first = count ? requested[0] : last;
    for (uint32_t i = 0; i < count; ++i) {
        if (requested[i] >= tokenCount) { failure(error,PACKFMT_INVALID,@"Requested logit row outside tile"); return nil; }
        if (requested[i] == last) greedyRow = i;
        if (requested[i] != (uint64_t)first+i) contiguous = NO;
    }
    const BOOL addGreedy = greedyLast && greedyRow == UINT32_MAX;
    if (addGreedy) {
        greedyRow = count;
        if (last != (uint64_t)first+count) contiguous = NO;
    }
    if ((uint64_t)count+addGreedy > UINT32_MAX/width) {
        failure(error,PACKFMT_INVALID,@"Too many output rows for edge workspace"); return nil;
    }
    const uint32_t rows = count+addGreedy;
    const NSUInteger rowBytes = (NSUInteger)_vocabSize*sizeof(float);
    if (rows > _device.maxBufferLength/rowBytes) {
        failure(error,PACKFMT_INVALID,@"Requested logits exceed Metal buffer size"); return nil;
    }
    Q4EdgeResult *result = [Q4EdgeResult new];
    if (count) result.logits = [_device newBufferWithLength:(NSUInteger)count*rowBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> extra = addGreedy ? ensure_private(_device,&_logitsScratch,rowBytes) : nil;
    if ((count && !result.logits) || (addGreedy && !extra)) {
        failure(error,PACKFMT_NOMEM,@"Cannot allocate logit rows"); return nil;
    }
    id<MTLBuffer> selected = nil;
    hc_slice input = {hidden.buffer,hidden.offset+(NSUInteger)first*width*sizeof(float)};
    if (!contiguous) {
        const NSUInteger indexBytes = (NSUInteger)rows*sizeof(uint32_t);
        selected = ensure_private(_device,&_selectedScratch,(NSUInteger)rows*width*sizeof(float));
        if (!selected) { failure(error,PACKFMT_NOMEM,@"Cannot allocate selected final rows"); return nil; }
        [enc setComputePipelineState:_select];
        [enc setBuffer:hidden.buffer offset:hidden.offset atIndex:0];
        if (indexBytes <= 4096) {
            uint32_t stackIndices[1024];
            if (count) memcpy(stackIndices,requested,(NSUInteger)count*sizeof(uint32_t));
            if (addGreedy) stackIndices[count] = last;
            [enc setBytes:stackIndices length:indexBytes atIndex:1];
        } else {
            id<MTLBuffer> indices = [_device newBufferWithLength:indexBytes options:MTLResourceStorageModeShared];
            if (!indices) { failure(error,PACKFMT_NOMEM,@"Cannot allocate selected final rows"); return nil; }
            if (count) memcpy(indices.contents,requested,(NSUInteger)count*sizeof(uint32_t));
            if (addGreedy) ((uint32_t *)indices.contents)[count] = last;
            [enc setBuffer:indices offset:0 atIndex:1];
        }
        [enc setBuffer:selected offset:0 atIndex:2];
        [enc setBytes:&width length:sizeof(width) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(width,rows,1) threadsPerThreadgroup:MTLSizeMake(_select.threadExecutionWidth,1,1)];
        input = (hc_slice){selected,0};
    }
    id<MTLBuffer> mixed = [self encodeFinalMixer:enc hidden:input count:rows upMMA:nil usedMMA:NULL error:error];
    if (!mixed ||
        (count && ![self encodeLogits:enc mixed:(hc_slice){mixed,0} output:result.logits count:count error:error]) ||
        (addGreedy && ![self encodeLogits:enc mixed:(hc_slice){mixed,(NSUInteger)count*_hiddenSize*sizeof(float)}
                                   output:extra count:1 error:error])) return nil;
    if (greedyLast) {
        const hc_slice logits = {addGreedy ? extra : result.logits,addGreedy ? 0 : (NSUInteger)greedyRow*rowBytes};
        result.greedy = [self encodeArgmax:enc logits:logits count:1 error:error];
        if (!result.greedy) return nil;
    }
    return result;
}
@end
