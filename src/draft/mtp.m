#import "mtp.h"

#include <math.h>
#include <string.h>

#import "../kernels/affine.h"
#import "../kernels/hc_engram.h"
#import "../kernels/sparse_attn.h"
#import "../layer.h"
#import "../runtime/decoder.h"

/* Qwen4 text config and the pinned MTP block: one sparse-attention + MoE layer, four residual streams. */
enum {
    kTile = 32,              /* rows per appendTile; the decoder's tile limit */
    kChainMax = Q4_SPARSE_ATTN_SPECULATION_MAX,
    kHistRows = kChainMax + 1,
    kRowBytes = MTP_FLAT * sizeof(float),
    kArgmaxChunk = 2048,
    kGroup = 256
};

typedef struct {
    uint64_t gamma_offset;
    uint32_t width;
    float eps;
    uint32_t vocab, pad;
} mtp_row_args;

typedef struct {
    uint32_t count, chunk;
} mtp_argmax_args;

static BOOL mtp_fail(NSError **error, NSString *message) {
    if (error)
        *error = [NSError errorWithDomain:@"m1moe.mtp" code:1 userInfo:@{NSLocalizedDescriptionKey : message}];
    return NO;
}

static BOOL config_u32(NSDictionary *c, NSString *key, uint32_t want, NSError **error) {
    NSNumber *n = c[key];
    if ([n isKindOfClass:NSNumber.class] && n.doubleValue == (double)want) return YES;
    return mtp_fail(error, [NSString stringWithFormat:@"MTP: text_config %@ must be %u", key, want]);
}

static id<MTLComputePipelineState> mtp_pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString *name,
                                                NSError **error) {
    id<MTLFunction> f = [library newFunctionWithName:name];
    if (!f) {
        mtp_fail(error, [NSString stringWithFormat:@"MTP: Metal library has no kernel %@", name]);
        return nil;
    }
    id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:f error:error];
    if (p && p.maxTotalThreadsPerThreadgroup < kGroup) {
        mtp_fail(error, [NSString stringWithFormat:@"MTP: kernel %@ cannot run %d threads per group", name, kGroup]);
        return nil;
    }
    return p;
}

static id<MTLBuffer> mtp_buffer(id<MTLDevice> device, NSUInteger bytes, NSString *label, NSError **error) {
    id<MTLBuffer> b = bytes && bytes <= device.maxBufferLength
                          ? [device newBufferWithLength:bytes options:MTLResourceStorageModeShared]
                          : nil;
    if (!b) {
        mtp_fail(error, [NSString stringWithFormat:@"MTP: cannot allocate %@ (%lu bytes)", label, (unsigned long)bytes]);
        return nil;
    }
    b.label = label;
    return b;
}

static hc_mix_weights hc_from(id<MTLBuffer> res, const mtp_hc_views *v, BOOL head) {
    hc_mix_weights w = {0};
    w.rank = MTP_LOWRANK;
    w.norm = (hc_weight){.buffer = res, .layout = {.raw = v->norm}};
    w.down = (hc_weight){.buffer = res, .layout = {.affine = v->down}};
    w.up = (hc_weight){.buffer = res, .layout = {.affine = v->up}};
    if (!head) w.inject = (hc_weight){.buffer = res, .layout = {.affine = v->inject}};
    return w;
}

static BOOL native_matrix(q4_affine_view v, uint32_t rows, uint32_t cols, NSUInteger bufferBytes) {
    const q4_range planes[3] = {v.q, v.scale, v.bias};
    if (v.rows != rows || v.cols != cols || v.group != Q4_GROUP_SIZE || (v.bits != 4 && v.bits != 8)) return NO;
    for (int i = 0; i < 3; ++i)
        if (planes[i].offset > bufferBytes || planes[i].bytes > bufferBytes - planes[i].offset) return NO;
    return YES;
}

@implementation Q4MTP {
    id<MTLDevice> _device;
    id<MTLCommandQueue> _queue;
    mtp_weights _w;
    BOOL _weightsLoaded;

    id<MTLBuffer> _resident, _experts, _expertTable, _emb, _lm;
    q4_affine_view _embView, _lmView;
    Q4HCMetal *_hc;
    Q4SparseAttention *_sparse;
    Q4SparseAttentionCache *_cache;
    M1MoE *_moe;
    q4_layer_model _model;
    q4_layer_frame _frame;
    hc_mix_weights _headMix;
    moe_workspace _moeLayout;

    id<MTLComputePipelineState> _affine, _embedNorm, _hiddenNorm, _fuse, _argPartial, _argFinish;
    id<MTLBuffer> _ids, _en, _hn, _fe, _fh, _fused, _next, _head, _logits, _partial, _result, _hist;
    id<MTLBuffer> _mid, _mixed, _block, _inject, _hcWork, _moeWork;
    NSDictionary<NSString *, id<MTLBuffer>> *_debug;

    float _eps;
    uint32_t _vocab, _argGroups, _capacity, _cacheCapacity;
    uint32_t _length, _base, _chainCount, _chain[kChainMax], _lastRows;
    BOOL _haveState, _broken;
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                         queue:(id<MTLCommandQueue>)queue
                       library:(id<MTLLibrary>)library
                  mtpDirectory:(NSString *)mtpDirectory
                        config:(NSDictionary *)c
                     embedding:(id<MTLBuffer>)embeddingBuffer
                     embedView:(q4_affine_view)embeddingView
                        lmHead:(id<MTLBuffer>)lmHeadBuffer
                    lmHeadView:(q4_affine_view)lmHeadView
                         error:(NSError **)error {
    if (!(self = [super init])) return nil;
    if (!device || !queue || !library || !embeddingBuffer || !lmHeadBuffer ||
        ![c isKindOfClass:NSDictionary.class]) {
        mtp_fail(error, @"MTP: incomplete initializer arguments");
        return nil;
    }
    const struct { __unsafe_unretained NSString *key; uint32_t value; } dimensions[] = {
        {@"hidden_size", MTP_HIDDEN}, {@"hc_count", MTP_HC}, {@"hc_lowrank", MTP_LOWRANK},
        {@"num_experts", MTP_EXPERTS}, {@"num_experts_per_tok", Q4_ROUTER_K},
        {@"moe_intermediate_size", MTP_INTER}, {@"shared_expert_intermediate_size", MTP_INTER},
        {@"num_attention_heads", MTP_HEADS}, {@"num_key_value_heads", MTP_KV_HEADS},
        {@"head_dim", MTP_HEAD_DIM}, {@"indexer_n_heads", MTP_INDEX_HEADS},
        {@"indexer_head_dim", MTP_INDEX_DIM}, {@"indexer_compress_ratio", 4}, {@"indexer_budget", 2048},
        {@"vocab_size", lmHeadView.rows},
    };
    for (size_t i = 0; i < sizeof(dimensions) / sizeof(dimensions[0]); ++i)
        if (!config_u32(c, dimensions[i].key, dimensions[i].value, error)) return nil;
    NSDictionary *rope = c[@"rope_parameters"];
    NSNumber *eps = c[@"rms_norm_eps"], *theta = [rope isKindOfClass:NSDictionary.class] ? rope[@"rope_theta"] : nil;
    if (![rope isKindOfClass:NSDictionary.class] || ![rope[@"partial_rotary_factor"] isEqual:@0.25] ||
        ![eps isKindOfClass:NSNumber.class] || ![theta isKindOfClass:NSNumber.class] || !isfinite(eps.floatValue) ||
        eps.floatValue <= 0 || !isfinite(theta.floatValue) || theta.floatValue <= 0) {
        mtp_fail(error, @"MTP: Qwen4 text config needs a quarter rotary head, rms_norm_eps and rope_theta");
        return nil;
    }
    _eps = eps.floatValue;
    _vocab = lmHeadView.rows;
    if (!native_matrix(embeddingView, _vocab, MTP_HIDDEN, embeddingBuffer.length) ||
        !native_matrix(lmHeadView, _vocab, MTP_HIDDEN, lmHeadBuffer.length)) {
        mtp_fail(error, @"MTP: embedding and lm_head must be native group-64 Q4/Q8 [vocab,hidden] inside their buffers");
        return nil;
    }
    _device = device;
    _queue = queue;
    _emb = embeddingBuffer;
    _embView = embeddingView;
    _lm = lmHeadBuffer;
    _lmView = lmHeadView;

    char msg[512] = "";
    if (mtp_weights_load(mtpDirectory.fileSystemRepresentation, &_w, msg, sizeof(msg))) {
        mtp_fail(error, [NSString stringWithFormat:@"MTP weights: %s", msg]);
        return nil;
    }
    _weightsLoaded = YES;
    _resident = [device newBufferWithBytesNoCopy:_w.resident length:_w.resident_bytes
                                         options:MTLResourceStorageModeShared deallocator:nil];
    _experts = [device newBufferWithBytesNoCopy:_w.experts length:_w.expert_bytes
                                        options:MTLResourceStorageModeShared deallocator:nil];
    if (!_resident || !_experts) {
        mtp_fail(error, @"MTP: cannot wrap the packed block weights in Metal buffers");
        return nil;
    }
    _resident.label = @"MTP resident";
    _experts.label = @"MTP experts";
    const mtp_resident_views *v = &_w.views;

    _hc = [[Q4HCMetal alloc] initWithDevice:device library:library error:error];
    if (!_hc) return nil;
    const q4_sparse_attn_config sparse = {MTP_HIDDEN, MTP_HEADS, MTP_KV_HEADS, MTP_HEAD_DIM, MTP_INDEX_HEADS,
                                          MTP_INDEX_DIM, 64, 4, 2048, _eps, theta.floatValue};
    const q4_sparse_attn_weights sw = {v->q, v->k, v->v, v->o, v->index_qk,
                                       v->q_norm, v->k_norm, v->index_q_norm, v->index_k_norm};
    _sparse = q4_sparse_attn_create(device, library, _resident, sparse, sw, error);
    if (!_sparse) return nil;
    const moe_resident_views mv = {v->router, v->shared_gate, v->shared_up, v->shared_down, v->shared_router};
    _moe = moe_create(device, library, &mv, MTP_INTER, error);
    if (!_moe || !moe_workspace_layout(_moe, kTile, &_moeLayout)) {
        if (_moe) mtp_fail(error, @"MTP: cannot size MoE scratch");
        return nil;
    }
    _expertTable = mtp_buffer(device, MTP_EXPERTS * sizeof(moe_expert_view), @"MTP expert descriptors", error);
    if (!_expertTable) return nil;
    moe_expert_view *records = _expertTable.contents;
    for (uint32_t e = 0; e < MTP_EXPERTS; ++e) {
        records[e] = (moe_expert_view){_w.expert_gate_up[e], _w.expert_down[e]};
        if (!moe_validate_expert(_moe, &records[e], _w.expert_bytes)) {
            mtp_fail(error, [NSString stringWithFormat:@"MTP: invalid packed expert %u views", e]);
            return nil;
        }
    }

    const hc_tile tile = {kTile, MTP_HIDDEN, _eps};
    _headMix = hc_from(_resident, &v->head_hc, YES);
    _model.hc = _hc;
    _model.sparse = _sparse;
    _model.moe = _moe;
    _model.attn_mix = hc_from(_resident, &v->attn_hc, NO);
    _model.mlp_mix = hc_from(_resident, &v->mlp_hc, NO);
    _model.moe_resident = _resident;
    _model.expert_slab = _experts;
    _model.expert_table = _expertTable;

    _argGroups = (_vocab + kArgmaxChunk - 1) / kArgmaxChunk;
    const NSUInteger f32 = sizeof(float);
    if (!(_affine = q4_affine_pipeline(device, library, error)) ||
        !(_embedNorm = mtp_pipeline(device, library, @"mtp_embed_norm", error)) ||
        !(_hiddenNorm = mtp_pipeline(device, library, @"mtp_hidden_norm", error)) ||
        !(_fuse = mtp_pipeline(device, library, @"mtp_fuse", error)) ||
        !(_argPartial = mtp_pipeline(device, library, @"mtp_argmax_partial", error)) ||
        !(_argFinish = mtp_pipeline(device, library, @"mtp_argmax_finish", error)))
        return nil;
    if (!(_ids = mtp_buffer(device, kTile * sizeof(uint32_t), @"MTP ids", error)) ||
        !(_en = mtp_buffer(device, kTile * MTP_HIDDEN * f32, @"MTP enorm", error)) ||
        !(_hn = mtp_buffer(device, kTile * kRowBytes, @"MTP hnorm", error)) ||
        !(_fe = mtp_buffer(device, kTile * MTP_HIDDEN * f32, @"MTP fc_embedding", error)) ||
        !(_fh = mtp_buffer(device, kTile * kRowBytes, @"MTP fc_hidden", error)) ||
        !(_fused = mtp_buffer(device, kTile * kRowBytes, @"MTP fused", error)) ||
        !(_next = mtp_buffer(device, kTile * kRowBytes, @"MTP next", error)) ||
        !(_head = mtp_buffer(device, MTP_HIDDEN * f32, @"MTP head", error)) ||
        !(_logits = mtp_buffer(device, (NSUInteger)_vocab * f32, @"MTP logits", error)) ||
        !(_partial = mtp_buffer(device, (NSUInteger)_argGroups * 8, @"MTP argmax partial", error)) ||
        !(_result = mtp_buffer(device, 8, @"MTP argmax result", error)) ||
        !(_hist = mtp_buffer(device, kHistRows * kRowBytes, @"MTP chain residuals", error)) ||
        !(_mid = mtp_buffer(device, kTile * kRowBytes, @"MTP mid", error)) ||
        !(_mixed = mtp_buffer(device, kTile * MTP_HIDDEN * f32, @"MTP mixed", error)) ||
        !(_block = mtp_buffer(device, kTile * MTP_HIDDEN * f32, @"MTP block", error)) ||
        !(_inject = mtp_buffer(device, kTile * MTP_HC * f32, @"MTP inject", error)) ||
        !(_hcWork = mtp_buffer(device, hc_mix_workspace_bytes(tile, MTP_LOWRANK), @"MTP HC scratch", error)) ||
        !(_moeWork = mtp_buffer(device, _moeLayout.bytes, @"MTP MoE scratch", error)))
        return nil;
    _frame.mid = _mid;
    _frame.mixed = _mixed;
    _frame.block = _block;
    _frame.inject = _inject;
    _frame.hc_work = _hcWork;
    _frame.moe_work = _moeWork;
    _debug = @{
        @"fused" : _fused, @"mid" : _mid, @"next" : _next, @"head" : _head, @"logits" : _logits,
        @"moeWork" : _moeWork, @"hist" : _hist, @"mixed" : _mixed, @"block" : _block,
    };
    _broken = YES; /* usable after resetWithCapacity: */
    return self;
}

- (void)dealloc {
    if (_weightsLoaded) {
        _resident = nil;
        _experts = nil;
        mtp_weights_free(&_w);
    }
}

- (uint32_t)length { return _length; }
- (uint32_t)vocabSize { return _vocab; }
- (const mtp_weights *)weights { return &_w; }
- (uint32_t)lastRows { return _lastRows; }
- (NSDictionary<NSString *, id<MTLBuffer>> *)debugBuffers { return _debug; }
- (moe_workspace)moeLayout { return _moeLayout; }

- (BOOL)resetWithCapacity:(uint32_t)capacity error:(NSError **)error {
    if (!capacity || capacity > 1048576) return mtp_fail(error, @"MTP: capacity must be 1...1048576 positions");
    if (!_cache || capacity > _cacheCapacity) {
        Q4SparseAttentionCache *cache = q4_sparse_attn_cache_create(_sparse, capacity, kTile, error);
        if (!cache) return NO;
        _cache = cache;
        _cacheCapacity = capacity;
    }
    _frame.sparse_cache = _cache;
    _capacity = capacity;
    _length = _base = _chainCount = 0;
    _haveState = NO;
    _broken = NO;
    return YES;
}

- (BOOL)usable:(NSError **)error {
    if (_broken) return mtp_fail(error, @"MTP: a previous failure (or no reset) left the sequence invalid; call resetWithCapacity:error:");
    return YES;
}

/* One causal row group. `hidden` is [n,4,H] FP32 (the target's tile, or the MTP chain residuals); ids at
 * _ids + idsOffset. Its last row of post-MoE residual is copied to _hist[histRow]. With `head`, the head
 * mixer, lm_head and greedy argmax follow for that last row. */
- (BOOL)encode:(id<MTLCommandBuffer>)cmd count:(uint32_t)n idsOffset:(NSUInteger)idsOffset first:(uint32_t)first
        hidden:(hc_slice)h histRow:(uint32_t)histRow head:(BOOL)head error:(NSError **)error {
    const mtp_resident_views *v = &_w.views;
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    const mtp_row_args ea = {v->norm_embedding.range.offset, MTP_HIDDEN, _eps, _vocab, 0};
    [e setComputePipelineState:_embedNorm];
    [e setBuffer:_emb offset:0 atIndex:0];
    [e setBytes:&_embView length:sizeof(q4_affine_view) atIndex:1];
    [e setBuffer:_ids offset:idsOffset atIndex:2];
    [e setBuffer:_resident offset:0 atIndex:3];
    [e setBytes:&ea length:sizeof(ea) atIndex:4];
    [e setBuffer:_en offset:0 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
    const mtp_row_args ha = {v->norm_hidden.range.offset, MTP_FLAT, _eps, 0, 0};
    [e setComputePipelineState:_hiddenNorm];
    [e setBuffer:h.buffer offset:h.offset atIndex:0];
    [e setBuffer:_resident offset:0 atIndex:1];
    [e setBytes:&ha length:sizeof(ha) atIndex:2];
    [e setBuffer:_hn offset:0 atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
    if (!q4_affine_encode(e, _affine, _resident, v->fc_embedding, _en, 0, _fe, 0, n, Q4_DTYPE_F32, Q4_DTYPE_F32) ||
        !q4_affine_encode(e, _affine, _resident, v->fc_hidden, _hn, 0, _fh, 0, n * MTP_HC, Q4_DTYPE_F32,
                          Q4_DTYPE_F32)) {
        [e endEncoding];
        return mtp_fail(error, @"MTP: cannot encode eh_proj");
    }
    const uint32_t hidden = MTP_HIDDEN;
    [e setComputePipelineState:_fuse];
    [e setBuffer:_fe offset:0 atIndex:0];
    [e setBuffer:_fh offset:0 atIndex:1];
    [e setBuffer:_fused offset:0 atIndex:2];
    [e setBytes:&hidden length:sizeof(hidden) atIndex:3];
    [e dispatchThreads:MTLSizeMake(MTP_FLAT, n, 1) threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
    [e endEncoding];

    const hc_tile tile = {n, MTP_HIDDEN, _eps};
    if (!q4_layer_encode(cmd, &_model, &_frame, tile, first, (hc_slice){_fused, 0}, (hc_slice){_next, 0}, error))
        return NO;
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    [blit copyFromBuffer:_next sourceOffset:(NSUInteger)(n - 1) * kRowBytes toBuffer:_hist
       destinationOffset:(NSUInteger)histRow * kRowBytes size:kRowBytes];
    [blit endEncoding];
    if (!head) return YES;

    e = [cmd computeCommandEncoder];
    const hc_tile one = {1, MTP_HIDDEN, _eps};
    if (!hc_encode_mix(_hc, e, one, &_headMix, (hc_slice){_next, (NSUInteger)(n - 1) * kRowBytes},
                       (hc_slice){_head, 0}, (hc_slice){nil, 0}, (hc_slice){_hcWork, 0}) ||
        !q4_affine_encode(e, _affine, _lm, _lmView, _head, 0, _logits, 0, 1, Q4_DTYPE_F32, Q4_DTYPE_F32)) {
        [e endEncoding];
        return mtp_fail(error, @"MTP: cannot encode head mixer or lm_head");
    }
    const mtp_argmax_args aa = {_vocab, kArgmaxChunk};
    [e setComputePipelineState:_argPartial];
    [e setBuffer:_logits offset:0 atIndex:0];
    [e setBuffer:_partial offset:0 atIndex:1];
    [e setBytes:&aa length:sizeof(aa) atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(_argGroups, 1, 1) threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
    [e setComputePipelineState:_argFinish];
    [e setBuffer:_partial offset:0 atIndex:0];
    [e setBuffer:_result offset:0 atIndex:1];
    [e setBytes:&_argGroups length:sizeof(_argGroups) atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
    [e endEncoding];
    return YES;
}

- (BOOL)run:(id<MTLCommandBuffer>)cmd error:(NSError **)error {
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) {
        _broken = YES;
        return mtp_fail(error, [NSString stringWithFormat:@"MTP: command buffer failed: %@",
                                                          cmd.error.localizedDescription ?: @"unknown"]);
    }
    return YES;
}

/* After a head step: the greedy token and optional logits; flags missing experts and non-finite logits. */
- (BOOL)collect:(uint32_t)rows argmax:(uint32_t *)argmax logits:(float *)logits error:(NSError **)error {
    const uint32_t *missing = (const uint32_t *)((const char *)_moeWork.contents + _moeLayout.missing);
    for (uint32_t t = 0; t < rows; ++t)
        if (missing[t]) {
            _broken = YES;
            return mtp_fail(error, @"MTP: a routed expert was missing from the resident table");
        }
    const uint32_t *r = _result.contents;
    float value;
    memcpy(&value, &r[1], sizeof(value));
    if (r[0] >= _vocab || !isfinite(value)) {
        _broken = YES;
        return mtp_fail(error, @"MTP: non-finite logits");
    }
    *argmax = r[0];
    if (logits) memcpy(logits, _logits.contents, (size_t)_vocab * sizeof(float));
    _lastRows = rows;
    return YES;
}

- (BOOL)tokenOK:(uint32_t)token error:(NSError **)error {
    return token < _vocab || mtp_fail(error, [NSString stringWithFormat:@"MTP: token %u outside the %u-token vocabulary", token, _vocab]);
}

- (BOOL)appendTile:(const uint32_t *)next
             count:(uint32_t)n
      targetHidden:(hc_slice)hidden
            argmax:(uint32_t *)argmax
            logits:(float *)logits
             error:(NSError **)error {
    if (![self usable:error]) return NO;
    if (!next || !argmax || !n || n > kTile) return mtp_fail(error, @"MTP: appendTile needs 1...32 rows and outputs");
    if (_chainCount) return mtp_fail(error, @"MTP: appendTile with open chain rows; truncateToLength first");
    if (n > _capacity - _length) return mtp_fail(error, @"MTP: sequence capacity exhausted");
    if (!hidden.buffer || hidden.buffer.length < hidden.offset + (NSUInteger)n * kRowBytes)
        return mtp_fail(error, @"MTP: target hidden tile is missing or too small");
    for (uint32_t i = 0; i < n; ++i)
        if (![self tokenOK:next[i] error:error]) return NO;
    memcpy(_ids.contents, next, (size_t)n * sizeof(uint32_t));
    id<MTLCommandBuffer> cmd = [_queue commandBuffer];
    _broken = YES; /* until this tile has fully landed */
    if (![self encode:cmd count:n idsOffset:0 first:_length hidden:hidden histRow:0 head:YES error:error] ||
        ![self run:cmd error:error] || ![self collect:n argmax:argmax logits:logits error:error])
        return NO;
    _broken = NO;
    _length += n;
    _base = _length;
    _haveState = YES;
    return YES;
}

- (BOOL)chainToken:(uint32_t)token argmax:(uint32_t *)argmax logits:(float *)logits error:(NSError **)error {
    if (![self usable:error]) return NO;
    if (!argmax) return mtp_fail(error, @"MTP: chainToken needs an output");
    if (!_haveState) return mtp_fail(error, @"MTP: chainToken before any appendTile");
    if (_chainCount >= kChainMax) return mtp_fail(error, @"MTP: at most 8 chain rows may be open");
    if (_length >= _capacity) return mtp_fail(error, @"MTP: sequence capacity exhausted");
    if (![self tokenOK:token error:error]) return NO;
    ((uint32_t *)_ids.contents)[0] = token;
    id<MTLCommandBuffer> cmd = [_queue commandBuffer];
    _broken = YES;
    if (!_chainCount && !q4_sparse_attn_speculation_begin(_cache, cmd, kChainMax, error)) return NO;
    if (![self encode:cmd count:1 idsOffset:0 first:_length hidden:(hc_slice){_hist, (NSUInteger)_chainCount * kRowBytes}
              histRow:_chainCount + 1 head:YES error:error] ||
        ![self run:cmd error:error] || ![self collect:1 argmax:argmax logits:logits error:error])
        return NO;
    _broken = NO;
    _chain[_chainCount++] = token;
    _length++;
    return YES;
}

- (BOOL)truncateToLength:(uint32_t)len error:(NSError **)error {
    if (![self usable:error]) return NO;
    if (len > _length || len < _base)
        return mtp_fail(error, [NSString stringWithFormat:@"MTP: truncate to %u outside [%u, %u]", len, _base, _length]);
    if (_length == _base) return YES; /* no chain rows are open */
    const uint32_t keep = len - _base;
    if (len == _length) { /* the open chain becomes committed */
        if (!q4_sparse_attn_speculation_commit(_cache, error)) {
            _broken = YES;
            return NO;
        }
    } else {
        id<MTLCommandBuffer> cmd = [_queue commandBuffer];
        _broken = YES;
        if (!q4_sparse_attn_speculation_rollback(_cache, cmd, error)) return NO;
        for (uint32_t j = 0; j < keep; ++j) { /* rebuild the accepted rows exactly as they were first made */
            ((uint32_t *)_ids.contents)[j] = _chain[j];
            if (![self encode:cmd count:1 idsOffset:(NSUInteger)j * sizeof(uint32_t) first:_base + j
                      hidden:(hc_slice){_hist, (NSUInteger)j * kRowBytes} histRow:j + 1 head:NO error:error])
                return NO;
        }
        if (![self run:cmd error:error]) return NO;
        _broken = NO;
    }
    char *hist = _hist.contents;
    if (keep) memcpy(hist, hist + (size_t)keep * kRowBytes, kRowBytes);
    _length = _base = len;
    _chainCount = 0;
    return YES;
}

- (nullable instancetype)initWithDecoder:(Q4Decoder *)decoder
                           packDirectory:(NSString *)packDirectory
                            mtpDirectory:(NSString *)mtpDirectory
                                 library:(id<MTLLibrary>)library
                                  config:(NSDictionary *)textConfig
                                   error:(NSError **)error {
    id<MTLBuffer> lm = nil;
    q4_affine_view lmView = {0};
    if (![decoder lmHeadBuffer:&lm view:&lmView]) {
        mtp_fail(error, @"MTP: the decoder exposes no lm_head");
        return nil;
    }
    packfmt *pack = NULL;
    char msg[256] = "";
    if (packfmt_open(packDirectory.fileSystemRepresentation, &pack, msg, sizeof(msg)) != PACKFMT_OK) {
        mtp_fail(error, [NSString stringWithFormat:@"MTP: cannot open pack: %s", msg]);
        return nil;
    }
    packfmt_resident_view embed;
    const int status = packfmt_resident(pack, "model.language_model.embed_tokens.weight", &embed);
    packfmt_close(pack);
    if (status != PACKFMT_OK || !embed.is_affine) {
        mtp_fail(error, @"MTP: the pack has no native embed_tokens matrix");
        return nil;
    }
    return [self initWithDevice:decoder.queue.device queue:decoder.queue library:library mtpDirectory:mtpDirectory
                         config:textConfig embedding:lm embedView:embed.affine lmHead:lm lmHeadView:lmView
                          error:error];
}
@end
