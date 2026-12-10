#import "bind.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* phase1/pack/FORMAT.md §§5–7 and the pinned Qwen4 text config. The pack
 * keeps HF source names, native row order, and source layer numbering. */
enum {
    LayerCount = 40, ExpertCount = 256, Hidden = 2048, HCRank = 256, HCWidth = Hidden * Q4_HC_STREAMS,
    Intermediate = 512, SharedIntermediate = 512, Vocab = 248320, PositionLimit = 1048576,
    DeltaKH = 16, DeltaVH = 32, DeltaD = 128, DeltaConv = 4,
    DeltaV = DeltaVH * DeltaD, DeltaQKV = 2 * DeltaKH * DeltaD + DeltaV,
    QueryHeads = 16, KVHeads = 2, HeadDim = 256, IndexHeads = 4, IndexDim = 128,
    CompressRatio = 4, IndexBudget = 2048, RopeDims = 64,
    PLELayer = 1, PLEHeadsPerNgram = 8, Ngram = 3, PLETaps = 4,
    PLEWidth = 2048, PLEHeads = PLEHeadsPerNgram * (Ngram - 1), PLERowWidth = PLEWidth / PLEHeads,
};
enum { MidScratch, MixedScratch, BlockScratch, InjectScratch, HCScratch, MoEScratch, DeltaScratch, ScratchCount };

static BOOL bind_error(NSError **error, NSString *message) {
    if (error) *error = [NSError errorWithDomain:@"m1moe.native-layers" code:1
                                        userInfo:@{NSLocalizedDescriptionKey: message}];
    return NO;
}

static BOOL sparse_layer(NSUInteger layer) { return layer % 4 == 3; }

static BOOL text_config(NSDictionary *c, q4_deltanet_shape *delta, q4_sparse_attn_config *sparse, NSError **error) {
    const struct { __unsafe_unretained NSString *key; unsigned value; } dimensions[] = {
        {@"num_hidden_layers", LayerCount}, {@"hidden_size", Hidden}, {@"vocab_size", Vocab},
        {@"max_position_embeddings", PositionLimit}, {@"hc_count", Q4_HC_STREAMS}, {@"hc_lowrank", HCRank},
        {@"num_experts", ExpertCount}, {@"num_experts_per_tok", Q4_ROUTER_K},
        {@"moe_intermediate_size", Intermediate}, {@"shared_expert_intermediate_size", SharedIntermediate},
        {@"linear_num_key_heads", DeltaKH}, {@"linear_num_value_heads", DeltaVH},
        {@"linear_key_head_dim", DeltaD}, {@"linear_value_head_dim", DeltaD}, {@"linear_conv_kernel_dim", DeltaConv},
        {@"num_attention_heads", QueryHeads}, {@"num_key_value_heads", KVHeads}, {@"head_dim", HeadDim},
        {@"indexer_n_heads", IndexHeads}, {@"indexer_head_dim", IndexDim}, {@"indexer_kv_heads", 1},
        {@"indexer_compress_ratio", CompressRatio}, {@"indexer_budget", IndexBudget},
        {@"ple_embed_dim", PLEWidth}, {@"ngram_size", Ngram}, {@"heads_per_ngram", PLEHeadsPerNgram},
        {@"ple_conv_kernel_size", PLETaps}, {@"attention_bias", 0},
    };
    if (![c isKindOfClass:NSDictionary.class]) return bind_error(error, @"Expected a Qwen4 text_config object");
    for (size_t i = 0; i < sizeof(dimensions) / sizeof(dimensions[0]); ++i) {
        const NSString *key = dimensions[i].key;
        NSNumber *n = c[key];
        if (![n isKindOfClass:NSNumber.class] || n.doubleValue != dimensions[i].value)
            return bind_error(error, [NSString stringWithFormat:@"Qwen4 text_config %@ must be %u", key, dimensions[i].value]);
    }
    if (![c[@"model_type"] isEqual:@"qwen4_moe_text"] || ![c[@"hidden_act"] isEqual:@"silu"] ||
        ![c[@"output_gate_type"] isEqual:@"sigmoid"] || ![c[@"ple_layer_ids"] isEqual:@[@(PLELayer + 1)]])
        return bind_error(error, @"Unsupported Qwen4 text model, gate, or PLE layer");
    NSArray *types = c[@"layer_types"];
    if (![types isKindOfClass:NSArray.class] || types.count != LayerCount)
        return bind_error(error, @"Expected 40 Qwen4 text layer types");
    for (NSUInteger layer = 0; layer < LayerCount; ++layer)
        if (![types[layer] isEqual:(sparse_layer(layer) ? @"full_attention" : @"linear_attention")])
            return bind_error(error, [NSString stringWithFormat:@"Unexpected attention type at Qwen4 layer %lu", (unsigned long)layer]);
    NSDictionary *rope = c[@"rope_parameters"];
    if (![rope isKindOfClass:NSDictionary.class] || ![rope[@"rope_type"] isEqual:@"default"] ||
        ![rope[@"partial_rotary_factor"] isEqual:@0.25])
        return bind_error(error, @"Expected Qwen4 text RoPE with a quarter rotary head");
    NSNumber *e = c[@"rms_norm_eps"], *theta = rope[@"rope_theta"];
    if (![e isKindOfClass:NSNumber.class] || ![theta isKindOfClass:NSNumber.class] ||
        !isfinite(e.floatValue) || e.floatValue <= 0 || !isfinite(theta.floatValue) || theta.floatValue <= 0)
        return bind_error(error, @"Invalid Qwen4 RMS epsilon or RoPE theta");
    *delta = (q4_deltanet_shape){Hidden, DeltaKH, DeltaVH, DeltaD, DeltaD, DeltaConv, e.floatValue};
    *sparse = (q4_sparse_attn_config){Hidden, QueryHeads, KVHeads, HeadDim, IndexHeads, IndexDim,
                                      RopeDims, CompressRatio, IndexBudget, e.floatValue, theta.floatValue};
    return YES;
}

static id<MTLBuffer> shared_buffer(id<MTLDevice> d, uint64_t bytes, NSString *label, NSError **error) {
    id<MTLBuffer> b = nil;
    if (bytes && bytes <= d.maxBufferLength)
        b = [d newBufferWithLength:(NSUInteger)bytes options:MTLResourceStorageModeShared];
    if (b) b.label = label;
    else bind_error(error, [NSString stringWithFormat:@"Cannot allocate %@ (%llu bytes)", label, (unsigned long long)bytes]);
    return b;
}

/* Stream each native byte exactly once, straight into Metal shared memory.
 * Bounded calls handle Darwin read limits, EINTR and short reads without a
 * staging arena. Caller supplies a verified pack; no duplicate CRC scan. */
static BOOL read_shared(int fd, uint64_t offset, id<MTLBuffer> buffer, NSError **error) {
    const size_t chunk = 32u * 1024u * 1024u;
    const size_t size = buffer.length;
    char *dest = buffer.contents;
    for (size_t done = 0; done < size;) {
        const ssize_t n = pread(fd, dest + done, MIN(chunk, size - done), (off_t)(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            const int cause = errno;
            return bind_error(error, [NSString stringWithFormat:@"Reading %@ at byte %llu: %s", buffer.label,
                (unsigned long long)(offset + done), n == 0 ? "unexpected EOF" : strerror(cause)]);
        }
        done += (size_t)n;
    }
    return YES;
}

static id<MTLBuffer> read_resident(packfmt *pack, id<MTLDevice> device, int *fd, NSError **error) {
    packfmt_resident_view anchor;
    if (packfmt_resident(pack, "model.language_model.embed_tokens.weight", &anchor) != PACKFMT_OK) {
        bind_error(error, @"Native pack has no text embedding tensor");
        return nil;
    }
    struct stat st;
    if (fstat(anchor.fd, &st) || st.st_size <= Q4_FILE_PAGE_BYTES) {
        bind_error(error, @"Cannot determine native resident file size");
        return nil;
    }
    id<MTLBuffer> b = shared_buffer(device, (uint64_t)st.st_size, @"Qwen4 resident.bin", error);
    if (!b || !read_shared(anchor.fd, 0, b, error)) return nil;
    *fd = anchor.fd;
    return b;
}

typedef struct { packfmt *pack; int fd; unsigned layer; __unsafe_unretained id<MTLBuffer> buffer; } resident_source;

static BOOL contained(q4_range r, uint64_t size) { return r.offset <= size && r.bytes <= size - r.offset; }

static BOOL resident_tensor(resident_source s, const char *prefix, const char *name, BOOL affine,
                            uint32_t rank, const uint32_t *dims, packfmt_resident_view *view, NSError **error) {
    char key[160];
    snprintf(key, sizeof(key), "model.language_model.layers.%u.%s.%s", s.layer, prefix, name);
    const int status = packfmt_resident(s.pack, key, view);
    if (status != PACKFMT_OK)
        return bind_error(error, [NSString stringWithFormat:@"Native resident tensor %s: packfmt status %d", key, status]);
    const q4_tensor_view t = view->tensor;
    const q4_affine_view a = view->affine;
    const NSUInteger size = s.buffer.length;
    BOOL valid = view->fd == s.fd && view->is_affine == !!affine && t.dtype == Q4_DTYPE_BF16 && t.rank == rank;
    for (uint32_t i = 0; i < rank && valid; ++i) valid = t.shape[i] == dims[i];
    if (valid && affine)
        valid = a.rows == dims[0] && a.cols == dims[1] && a.group == Q4_GROUP_SIZE && (a.bits == 4 || a.bits == 8) &&
                contained(a.q, size) && contained(a.scale, size) && contained(a.bias, size);
    if (valid && !affine) valid = !(t.range.offset & 3) && contained(t.range, size);
    return valid || bind_error(error, [NSString stringWithFormat:@"Invalid native weight geometry for %s", key]);
}

static BOOL matrix(resident_source s, const char *prefix, const char *name, uint32_t rows, uint32_t cols,
                   q4_affine_view *view, NSError **error) {
    packfmt_resident_view v;
    if (!resident_tensor(s, prefix, name, YES, 2, (uint32_t[]){rows, cols}, &v, error)) return NO;
    *view = v.affine;
    return YES;
}

static BOOL bf16(resident_source s, const char *prefix, const char *name, uint32_t width, uint32_t taps,
                 q4_tensor_view *view, NSError **error) {
    packfmt_resident_view v;
    if (!resident_tensor(s, prefix, name, NO, taps ? 3 : 1, (uint32_t[]){width, 1, taps}, &v, error)) return NO;
    *view = v.tensor;
    return YES;
}

static BOOL hc_matrix(resident_source s, const char *prefix, const char *name, uint32_t rows, uint32_t cols,
                      hc_weight *w, NSError **error) {
    w->buffer = s.buffer;
    return matrix(s, prefix, name, rows, cols, &w->layout.affine, error);
}

static BOOL hc_bf16(resident_source s, const char *prefix, const char *name, uint32_t taps,
                    hc_weight *w, NSError **error) {
    w->buffer = s.buffer;
    return bf16(s, prefix, name, HCWidth, taps, &w->layout.raw, error);
}

static BOOL hc_mix(resident_source s, const char *prefix, hc_mix_weights *w, NSError **error) {
    w->rank = HCRank;
    return hc_bf16(s, prefix, "hc_norm.weight", 0, &w->norm, error) &&
           hc_matrix(s, prefix, "input_mix_weight_down.weight", HCRank, HCWidth, &w->down, error) &&
           hc_matrix(s, prefix, "input_mix_weight_up.weight", HCWidth, HCRank, &w->up, error) &&
           hc_matrix(s, prefix, "block_inject_weight.weight", Q4_HC_STREAMS, HCWidth, &w->inject, error);
}

static BOOL ple_weights(resident_source s, hc_ple_weights *w, NSError **error) {
    const char *p = "ple";
    w->heads = PLEHeads;
    w->row_width = PLERowWidth;
    w->kernel = PLETaps;
    w->dilation = Ngram;
    return hc_matrix(s, p, "key_proj.weight", HCWidth, PLEWidth, &w->key, error) &&
           hc_matrix(s, p, "value_proj.weight", Hidden, PLEWidth, &w->value, error) &&
           hc_bf16(s, p, "norm_key.weight", 0, &w->norm_key, error) &&
           hc_bf16(s, p, "norm_query.weight", 0, &w->norm_query, error) &&
           hc_bf16(s, p, "norm_conv.weight", 0, &w->norm_conv, error) &&
           hc_bf16(s, p, "conv1d.weight", PLETaps, &w->conv, error);
}

static BOOL delta_weights(resident_source s, q4_deltanet_weights *w, NSError **error) {
    const char *p = "linear_attn";
    w->qkv.buffer = w->z.buffer = w->alpha.buffer = w->beta.buffer = w->out.buffer = s.buffer;
    w->conv.buffer = w->a_log.buffer = w->dt_bias.buffer = w->norm.buffer = s.buffer;
    return matrix(s, p, "in_proj_qkv.weight", DeltaQKV, Hidden, &w->qkv.view, error) &&
           matrix(s, p, "in_proj_z.weight", DeltaV, Hidden, &w->z.view, error) &&
           matrix(s, p, "in_proj_b.weight", DeltaVH, Hidden, &w->beta.view, error) &&
           matrix(s, p, "in_proj_a.weight", DeltaVH, Hidden, &w->alpha.view, error) &&
           matrix(s, p, "out_proj.weight", Hidden, DeltaV, &w->out.view, error) &&
           bf16(s, p, "conv1d.weight", DeltaQKV, DeltaConv, &w->conv.view, error) &&
           bf16(s, p, "A_log", DeltaVH, 0, &w->a_log.view, error) &&
           bf16(s, p, "dt_bias", DeltaVH, 0, &w->dt_bias.view, error) &&
           bf16(s, p, "norm.weight", DeltaD, 0, &w->norm.view, error);
}

static BOOL sparse_weights(resident_source s, q4_sparse_attn_weights *w, NSError **error) {
    const char *p = "self_attn";
    return matrix(s, p, "q_proj.weight", 2 * QueryHeads * HeadDim, Hidden, &w->q_gate, error) &&
           matrix(s, p, "k_proj.weight", KVHeads * HeadDim, Hidden, &w->k, error) &&
           matrix(s, p, "v_proj.weight", KVHeads * HeadDim, Hidden, &w->v, error) &&
           matrix(s, p, "o_proj.weight", Hidden, QueryHeads * HeadDim, &w->o, error) &&
           matrix(s, p, "indexer.index_qk_proj.weight", (IndexHeads + 1) * IndexDim, Hidden, &w->index_qk, error) &&
           bf16(s, p, "q_norm.weight", HeadDim, 0, &w->q_norm, error) &&
           bf16(s, p, "k_norm.weight", HeadDim, 0, &w->k_norm, error) &&
           bf16(s, p, "indexer.q_layernorm.weight", IndexDim, 0, &w->index_q_norm, error) &&
           bf16(s, p, "indexer.k_layernorm.weight", IndexDim, 0, &w->index_k_norm, error);
}

static BOOL moe_weights(resident_source s, moe_resident_views *w, NSError **error) {
    const char *p = "mlp";
    return matrix(s, p, "gate.weight", ExpertCount, Hidden, &w->router, error) &&
           matrix(s, p, "shared_expert.gate_proj.weight", SharedIntermediate, Hidden, &w->shared_gate, error) &&
           matrix(s, p, "shared_expert.up_proj.weight", SharedIntermediate, Hidden, &w->shared_up, error) &&
           matrix(s, p, "shared_expert.down_proj.weight", Hidden, SharedIntermediate, &w->shared_down, error) &&
           matrix(s, p, "shared_expert_gate.weight", 1, Hidden, &w->shared_router, error);
}

static BOOL slab_view(q4_affine_view *v, q4_range blob, uint64_t start) {
    q4_range *const planes[] = {&v->q, &v->scale, &v->bias};
    for (unsigned i = 0; i < sizeof(planes) / sizeof(planes[0]); ++i) {
        q4_range *p = planes[i];
        if (p->offset < blob.offset || !contained((q4_range){p->offset - blob.offset, p->bytes}, blob.bytes)) return NO;
        p->offset -= start;
    }
    return YES;
}

static BOOL read_experts(packfmt *pack, unsigned layer, id<MTLDevice> device, M1MoE *moe, BOOL mmapExperts,
                         id<MTLBuffer> __strong *slab_out, id<MTLBuffer> __strong *table_out, NSError **error) {
    packfmt_expert_view first;
    if (packfmt_expert(pack, layer, false, 0, &first) != PACKFMT_OK ||
        !first.blob.bytes || first.blob.bytes > device.maxBufferLength / ExpertCount)
        return bind_error(error, [NSString stringWithFormat:@"Invalid native expert section for layer %u", layer]);
    const uint64_t bytes = first.blob.bytes * ExpertCount;
    const uint64_t start = first.blob.offset;
    id<MTLBuffer> slab = nil;
    uint64_t slabLimit = bytes;
    const uint64_t viewBase = mmapExperts ? 0 : start;
    if (mmapExperts) {
        struct stat st;
        if (fstat(first.fd, &st) != 0 || st.st_size <= 0 || start > (uint64_t)st.st_size ||
            bytes > (uint64_t)st.st_size - start)
            return bind_error(error, [NSString stringWithFormat:@"Invalid native expert file size for layer %u", layer]);
        const size_t ps = (size_t)getpagesize();
        const size_t mapLen = (((size_t)st.st_size) + ps - 1) & ~(ps - 1);
        void *mapped = mmap(NULL, mapLen, PROT_READ, MAP_PRIVATE, first.fd, 0);
        if (mapped == MAP_FAILED)
            return bind_error(error, [NSString stringWithFormat:@"mmap failed for layer %u: %s", layer, strerror(errno)]);
        slab = [device newBufferWithBytesNoCopy:mapped length:mapLen options:MTLResourceStorageModeShared
                                    deallocator:^(void *ptr, NSUInteger len) { munmap(ptr, len); }];
        if (!slab) {
            munmap(mapped, mapLen);
            return bind_error(error, [NSString stringWithFormat:@"Metal no-copy buffer failed for layer %u (%zu bytes)", layer, mapLen]);
        }
        slab.label = [NSString stringWithFormat:@"L%02u mmap experts", layer];
        slabLimit = mapLen;
    }
    id<MTLBuffer> table = shared_buffer(device, ExpertCount * sizeof(moe_expert_view),
                                       [NSString stringWithFormat:@"L%02u expert descriptors", layer], error);
    if (!table) return NO;
    moe_expert_view *records = table.contents;
    for (uint32_t i = 0; i < ExpertCount; ++i) {
        packfmt_expert_view e;
        if (packfmt_expert(pack, layer, false, i, &e) != PACKFMT_OK || e.fd != first.fd ||
            e.blob.bytes != first.blob.bytes || e.blob.offset != start + (uint64_t)i * first.blob.bytes ||
            !slab_view(&e.gate_up, e.blob, viewBase) || !slab_view(&e.down, e.blob, viewBase))
            return bind_error(error, [NSString stringWithFormat:@"Invalid native expert %u in layer %u", i, layer]);
        records[i] = (moe_expert_view){e.gate_up, e.down};
        if (!moe_validate_expert(moe, &records[i], slabLimit))
            return bind_error(error, [NSString stringWithFormat:@"Invalid native expert %u affine views in layer %u", i, layer]);
    }
    if (!mmapExperts) {
        slab = shared_buffer(device, bytes, [NSString stringWithFormat:@"L%02u resident experts", layer], error);
        if (!slab || !read_shared(first.fd, start, slab, error)) return NO;
    }
    *slab_out = slab;
    *table_out = table;
    return YES;
}

@implementation Q4NativeLayers {
    id<MTLDevice> _device;
    id<MTLBuffer> _resident, _slabs[LayerCount], _tables[LayerCount];
    Q4HCMetal *_hc;
    Q4DeltaNet *_delta;
    Q4SparseAttention *_sparse[LayerCount];
    M1MoE *_moe[LayerCount];
    q4_layer_model _models[LayerCount];
    q4_deltanet_weights _deltaWeights[LayerCount];
    hc_ple_weights _ple;
    float _epsilon;
    BOOL _batchedMoE;
    id<MTLBuffer> _scratch[ScratchCount], _deltaState[LayerCount];
    Q4SparseAttentionCache *_sparseCache[LayerCount];
    uint32_t _capacity, _tileLimit, _sparseCapacity, _sparseTileLimit;
}

- (instancetype)initWithPack:(packfmt *)pack config:(NSDictionary *)config device:(id<MTLDevice>)device
                       library:(id<MTLLibrary>)lib error:(NSError **)error {
    return [self initWithPack:pack config:config device:device library:lib splitExperts:NO batchedMoE:NO error:error];
}

- (instancetype)initWithPack:(packfmt *)pack config:(NSDictionary *)config device:(id<MTLDevice>)device
                       library:(id<MTLLibrary>)lib splitExperts:(BOOL)split batchedMoE:(BOOL)batched
                         error:(NSError **)error {
    return [self initWithPack:pack config:config device:device library:lib splitExperts:split batchedMoE:batched mmapExperts:NO error:error];
}

- (instancetype)initWithPack:(packfmt *)pack config:(NSDictionary *)config device:(id<MTLDevice>)device
                       library:(id<MTLLibrary>)lib splitExperts:(BOOL)split batchedMoE:(BOOL)batched
                          mmapExperts:(BOOL)mmapExperts error:(NSError **)error {
    self = [super init];
    if (!self) return nil;
    if (!pack || !device || lib.device != device) {
        bind_error(error, @"Native layers require a validated pack and same-device Metal library");
        return nil;
    }
    q4_deltanet_shape delta;
    q4_sparse_attn_config sparse;
    if (!text_config(config, &delta, &sparse, error)) return nil;
    packfmt_expert_view unused;
    if (packfmt_expert(pack, LayerCount, false, 0, &unused) != PACKFMT_NOT_FOUND ||
        packfmt_expert(pack, 0, false, ExpertCount, &unused) != PACKFMT_NOT_FOUND) {
        bind_error(error, @"Native pack has more than 40 text layers or 256 experts per layer");
        return nil;
    }

    _device = device;
    _batchedMoE = batched;
    _epsilon = delta.rms_epsilon;
    _hc = [[Q4HCMetal alloc] initWithDevice:device library:lib error:error];
    if (!_hc) return nil;
    _delta = [[Q4DeltaNet alloc] initWithDevice:device library:lib shape:delta error:error];
    if (!_delta) return nil;
    int resident_fd;
    _resident = read_resident(pack, device, &resident_fd, error);
    if (!_resident) return nil;

    for (unsigned layer = 0; layer < LayerCount; ++layer) {
        const resident_source s = {pack, resident_fd, layer, _resident};
        q4_layer_model *m = &_models[layer];
        m->hc = _hc;
        m->moe_resident = _resident;
        if (!hc_mix(s, "attn_hyper_connection", &m->attn_mix, error) ||
            !hc_mix(s, "mlp_hyper_connection", &m->mlp_mix, error)) return nil;
        if (layer == PLELayer) {
            if (!ple_weights(s, &_ple, error)) return nil;
            m->ple = &_ple;
        }
        if (sparse_layer(layer)) {
            q4_sparse_attn_weights w;
            if (!sparse_weights(s, &w, error)) return nil;
            _sparse[layer] = q4_sparse_attn_create(device, lib, _resident, sparse, w, error);
            if (!_sparse[layer]) return nil;
            m->sparse = _sparse[layer];
        } else {
            if (!delta_weights(s, &_deltaWeights[layer], error)) return nil;
            m->delta = _delta;
            m->delta_weights = &_deltaWeights[layer];
        }
        moe_resident_views w;
        if (!moe_weights(s, &w, error)) return nil;
        _moe[layer] = batched ? moe_create_batched(device, lib, &w, Intermediate, split, error) :
                     split ? moe_create_split(device, lib, &w, Intermediate, error) :
                             moe_create(device, lib, &w, Intermediate, error);
        if (!_moe[layer]) return nil;
        m->moe = _moe[layer];
    }
    for (unsigned layer = 0; !split && layer < LayerCount; ++layer) {
        if (!read_experts(pack, layer, device, _moe[layer], mmapExperts, &_slabs[layer], &_tables[layer], error)) return nil;
        _models[layer].expert_slab = _slabs[layer];
        _models[layer].expert_table = _tables[layer];
    }
    return self;
}

- (const q4_layer_model *)modelAtLayer:(NSUInteger)layer { return layer < LayerCount ? &_models[layer] : NULL; }
- (id<MTLBuffer>)residentBuffer { return _resident; }

- (BOOL)resetWithCapacity:(uint32_t)capacity tileLimit:(uint32_t)tileLimit error:(NSError **)error {
    if (!tileLimit || tileLimit > capacity || capacity > PositionLimit)
        return bind_error(error, @"Native sequence limits require 0 < tile limit <= capacity <= max positions");
    moe_workspace moe;
    if (!(_batchedMoE && tileLimit >= 4 ? moe_batched_workspace_layout(_moe[0], tileLimit, &moe) :
                                         moe_workspace_layout(_moe[0], tileLimit, &moe)))
        return bind_error(error, @"Cannot size MoE scratch for this tile limit");
    const hc_tile tile = {tileLimit, Hidden, _epsilon};
    const uint64_t bytes[ScratchCount] = {
        [MidScratch] = (uint64_t)tileLimit * HCWidth * sizeof(float),
        [MixedScratch] = (uint64_t)tileLimit * Hidden * sizeof(float),
        [BlockScratch] = (uint64_t)tileLimit * Hidden * sizeof(float),
        [InjectScratch] = (uint64_t)tileLimit * Q4_HC_STREAMS * sizeof(float),
        [HCScratch] = hc_mix_workspace_bytes(tile, HCRank), [MoEScratch] = moe.bytes,
        [DeltaScratch] = [_delta workspaceBytesForTokens:tileLimit],
    };
    NSString *const labels[ScratchCount] = {@"HC mid", @"layer mixed", @"layer block", @"HC injection",
                                            @"HC scratch", @"MoE scratch", @"DeltaNet scratch"};
    id<MTLBuffer> scratch[ScratchCount];
    for (unsigned i = 0; i < ScratchCount; ++i) {
        scratch[i] = bytes[i] && _scratch[i].length >= bytes[i] ? _scratch[i] : shared_buffer(_device, bytes[i], labels[i], error);
        if (!scratch[i]) return NO;
    }
    const BOOL grow_sparse = capacity > _sparseCapacity || tileLimit > _sparseTileLimit;
    if (grow_sparse) {
        /* Growth discards the old sequence's KV, so drop each layer's old cache before
         * creating its replacement: holding both sets at once would add the whole old
         * KV (10 layers x capacity) to the peak footprint. In-flight command buffers
         * retain the MTLBuffers they use, so the release is safe while work drains.
         * Clear the recorded limits first: if a create fails below, the next reset
         * must rebuild every layer rather than trust a partly released set. */
        _sparseCapacity = _sparseTileLimit = 0;
        _capacity = _tileLimit = 0;
    }
    Q4SparseAttentionCache *sparse[LayerCount] = {nil};
    id<MTLBuffer> delta[LayerCount] = {nil};
    for (unsigned layer = 0; layer < LayerCount; ++layer) {
        if (sparse_layer(layer)) {
            if (grow_sparse) {
                /* The current QSA cache owns layer-local KV, compressed keys,
                 * and private per-tile scratch. No KV zero is needed: first=0
                 * restarts and all consumed positions are rewritten. */
                _sparseCache[layer] = nil;
                sparse[layer] = q4_sparse_attn_cache_create(_sparse[layer], capacity, tileLimit, error);
                if (!sparse[layer]) return NO;
            }
        } else {
            delta[layer] = _deltaState[layer] ?: shared_buffer(_device, _delta.stateBytes,
                        [NSString stringWithFormat:@"L%02u DeltaNet sequence state", layer], error);
            if (!delta[layer]) return NO;
        }
    }
    for (unsigned i = 0; i < ScratchCount; ++i) _scratch[i] = scratch[i];
    for (unsigned layer = 0; layer < LayerCount; ++layer) {
        if (sparse_layer(layer)) {
            if (grow_sparse) _sparseCache[layer] = sparse[layer];
        } else {
            _deltaState[layer] = delta[layer];
            memset(delta[layer].contents, 0, _delta.stateBytes);
        }
    }
    if (grow_sparse) {
        _sparseCapacity = capacity;
        _sparseTileLimit = tileLimit;
    }
    _capacity = capacity;
    _tileLimit = tileLimit;
    return YES;
}

- (BOOL)prepareFrame:(q4_layer_frame *)frame layer:(NSUInteger)layer tokens:(uint32_t)tokens
            capacity:(uint32_t)capacity error:(NSError **)error {
    if (!frame || layer >= LayerCount || !tokens || tokens > _tileLimit || capacity != _capacity)
        return bind_error(error, @"Frame outside native layer or current sequence limits; call reset first");
    frame->mid = _scratch[MidScratch];
    frame->mixed = _scratch[MixedScratch];
    frame->block = _scratch[BlockScratch];
    frame->inject = _scratch[InjectScratch];
    frame->hc_work = _scratch[HCScratch];
    frame->moe_work = _scratch[MoEScratch];
    frame->delta_state = _deltaState[layer];
    frame->delta_work = sparse_layer(layer) ? nil : _scratch[DeltaScratch];
    frame->sparse_cache = _sparseCache[layer];
    return YES;
}
@end
