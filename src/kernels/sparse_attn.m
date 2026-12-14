#import "sparse_attn.h"
#import "affine.h"
#import "dense_affine.h"
#include <math.h>

@interface Q4SparseAttention : NSObject {
@public
    id<MTLDevice> device;
    id<MTLBuffer> weights, frequencies;
    id<MTLComputePipelineState> project, batch_project, norm, norm_pack, pool, save_tail, capture_tail, score, topk, attend,
        indices;
    id<MTLComputePipelineState> dense_project[2];
    id<MTLComputePipelineState> attend_gqa, attend_d256, dense_softmax, dense_gate;
    BOOL fuses_encoder;
    q4_sparse_attn_config config;
    q4_sparse_attn_weights views;
    q4_affine_view index_q, index_k;
}
@end
@implementation Q4SparseAttention
@end

@interface Q4SparseAttentionCache : NSObject {
@public
    Q4SparseAttention *owner;
    q4_u32 capacity, max_batch, next_token;
    id<MTLBuffer> k, v, pooled, tail;
    id<MTLBuffer> q_gate, raw, index_q, scores, selected, gated;
    q4_u32 speculation_start, speculation_end;
    NSUInteger snapshot_bytes;
    id<MTLBuffer> tail_snapshot;
    id<MTLCommandBuffer> prefix_begin, prefix_write;
}
@end
@implementation Q4SparseAttentionCache
@end

@interface Q4SparseAttentionScratch : NSObject {
@public
    id<MTLDevice> device;
    q4_sparse_attn_config config;
    q4_u32 capacity, max_batch;
    id<MTLBuffer> q_gate, raw, index_q, scores, selected, gated;
    id<MTLBuffer> dense_scores, dense_q, dense_o; /* allocated by the first GEMM-attended tile */
}
@end
@implementation Q4SparseAttentionScratch
@end

static BOOL qsa_error(NSError **error, NSString *message) {
    if (error) *error = [NSError errorWithDomain:@"m1moe.sparse-attention" code:1
                                       userInfo:@{NSLocalizedDescriptionKey: message}];
    return NO;
}

static BOOL span(NSUInteger length, q4_range r, q4_u64 bytes) {
    return r.bytes == bytes && r.offset <= length && bytes <= length - r.offset;
}

static BOOL matrix(NSUInteger length, q4_affine_view v, q4_u32 rows, q4_u32 cols) {
    const q4_u64 elements = (q4_u64)rows * cols;
    const q4_u64 metadata = elements / Q4_GROUP_SIZE * 2;
    return v.rows == rows && v.cols == cols && v.group == Q4_GROUP_SIZE &&
        (v.bits == 4 || v.bits == 8) && !((v.scale.offset | v.bias.offset) & 1) &&
        span(length, v.q, elements / 8 * v.bits) &&
        span(length, v.scale, metadata) && span(length, v.bias, metadata);
}

static BOOL norm_vector(NSUInteger length, q4_tensor_view v, q4_u32 dim) {
    return v.dtype == Q4_DTYPE_BF16 && v.rank == 1 && v.shape[0] == dim &&
        v.strides[0] == sizeof(q4_bf16_bits) && v.range.offset % 4 == 0 &&
        span(length, v.range, (q4_u64)dim * sizeof(q4_bf16_bits));
}

static q4_range slice(q4_range r, q4_u32 total, q4_u32 first, q4_u32 rows) {
    const q4_u64 stride = r.bytes / total;
    return (q4_range){r.offset + stride * first, stride * rows};
}

static q4_affine_view select_rows(q4_affine_view v, q4_u32 first, q4_u32 rows) {
    v.q = slice(v.q, v.rows, first, rows);
    v.scale = slice(v.scale, v.rows, first, rows);
    v.bias = slice(v.bias, v.rows, first, rows);
    v.rows = rows;
    return v;
}

static id<MTLComputePipelineState> make_pipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                                 NSString *name, BOOL simd, NSError **error) {
    id<MTLFunction> f = [library newFunctionWithName:name];
    if (!f) {
        qsa_error(error, [@"Missing Metal function " stringByAppendingString:name]);
        return nil;
    }
    id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:f error:error];
    if (p && simd && p.threadExecutionWidth != 32) {
        qsa_error(error, @"QSA requires a 32-lane Metal SIMD group");
        return nil;
    }
    return p;
}

Q4SparseAttention *q4_sparse_attn_create(id<MTLDevice> device, id<MTLLibrary> lib,
                                         id<MTLBuffer> weights, q4_sparse_attn_config c,
                                         q4_sparse_attn_weights w, NSError **error) {
    const q4_u64 qwidth = (q4_u64)c.query_heads * c.head_dim;
    const q4_u64 iqwidth = ((q4_u64)c.index_heads + 1) * c.index_dim;
    if (!device || !lib || lib.device != device || !weights || weights.device != device ||
        !c.hidden || c.hidden % Q4_GROUP_SIZE || !c.kv_heads || !qwidth || qwidth > UINT32_MAX / 2 ||
        qwidth % Q4_GROUP_SIZE || c.query_heads % c.kv_heads || c.head_dim > 256 ||
        !c.index_heads || iqwidth > UINT32_MAX || c.index_dim > 256 || c.rope_dims < 2 ||
        c.rope_dims % 2 || c.rope_dims > c.head_dim || c.rope_dims > c.index_dim ||
        c.compress_ratio < 2 || c.token_budget < c.compress_ratio ||
        (q4_u64)c.token_budget + c.compress_ratio - 1 > INT32_MAX ||
        !isfinite(c.rms_epsilon) || c.rms_epsilon <= 0 || !isfinite(c.rope_theta) || c.rope_theta <= 0) {
        qsa_error(error, @"Invalid Qwen sparse-attention configuration");
        return nil;
    }
    const q4_u32 kvwidth = c.kv_heads * c.head_dim;
    const NSUInteger len = weights.length;
    if (!matrix(len, w.q_gate, (q4_u32)(2 * qwidth), c.hidden) ||
        !matrix(len, w.k, kvwidth, c.hidden) || !matrix(len, w.v, kvwidth, c.hidden) ||
        !matrix(len, w.o, c.hidden, (q4_u32)qwidth) || !matrix(len, w.index_qk, (q4_u32)iqwidth, c.hidden) ||
        !norm_vector(len, w.q_norm, c.head_dim) || !norm_vector(len, w.k_norm, c.head_dim) ||
        !norm_vector(len, w.index_q_norm, c.index_dim) || !norm_vector(len, w.index_k_norm, c.index_dim)) {
        qsa_error(error, @"Sparse-attention weight views do not match the configuration");
        return nil;
    }

    Q4SparseAttention *a = [Q4SparseAttention new];
    a->device = device;
    a->weights = weights;
    a->config = c;
    a->views = w;
    a->index_q = select_rows(w.index_qk, 0, c.index_heads * c.index_dim);
    a->index_k = select_rows(w.index_qk, c.index_heads * c.index_dim, c.index_dim);
    float freq[128];
    for (q4_u32 j = 0; j < c.rope_dims / 2; ++j)
        freq[j] = 1.0f / powf(c.rope_theta, (2.0f * (float)j) / (float)c.rope_dims);
    a->frequencies = [device newBufferWithBytes:freq length:c.rope_dims / 2 * sizeof(float)
                                       options:MTLResourceStorageModeShared];
    if (!a->frequencies) {
        qsa_error(error, @"Could not allocate QSA rotary frequencies");
        return nil;
    }
    a->project = q4_affine_pipeline(device, lib, error);
    if (!a->project) return nil;
    a->batch_project = q4_affine_batch_pipeline(device, lib, error);
    if (!a->batch_project) return nil;
    a->dense_project[0] = q4_affine_dense_mma_pipeline(device, lib, 4);
    a->dense_project[1] = q4_affine_dense_mma_pipeline(device, lib, 8);
    if (!(a->norm = make_pipeline(device, lib, @"qsa_norm_rope", YES, error)) ||
        !(a->pool = make_pipeline(device, lib, @"qsa_pool", YES, error)) ||
        !(a->save_tail = make_pipeline(device, lib, @"qsa_save_tail", NO, error)) ||
        !(a->capture_tail = make_pipeline(device, lib, @"qsa_capture_tail", NO, error)) ||
        !(a->score = make_pipeline(device, lib, @"qsa_score", YES, error)) ||
        !(a->topk = make_pipeline(device, lib, @"qsa_topk", YES, error)) ||
        a->topk.maxTotalThreadsPerThreadgroup < 256 ||
        !(a->attend = make_pipeline(device, lib, @"qsa_attend", YES, error)) ||
        !(a->indices = make_pipeline(device, lib, @"qsa_indices", NO, error))) return nil;
    if (c.head_dim == 256) {
        id<MTLComputePipelineState> p = make_pipeline(device, lib, @"qsa_attend_d256", NO, NULL);
        if (p && p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= 256 &&
            p.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength)
            a->attend_d256 = p;
        if (a->attend_d256 && c.query_heads == QSA_GQA_HEADS * c.kv_heads) {
            id<MTLComputePipelineState> softmax = make_pipeline(device, lib, @"qsa_dense_softmax", NO, NULL);
            id<MTLComputePipelineState> gate = make_pipeline(device, lib, @"qsa_dense_gate", NO, NULL);
            id<MTLComputePipelineState> norm_pack = make_pipeline(device, lib, @"qsa_norm_rope_pack", YES, NULL);
            if (softmax && gate && norm_pack && softmax.maxTotalThreadsPerThreadgroup >= 256 &&
                gate.maxTotalThreadsPerThreadgroup >= 64) {
                a->dense_softmax = softmax;
                a->dense_gate = gate;
                a->norm_pack = norm_pack;
            }
        }
    }
    return a;
}

enum { QSA_GQA_THREADS = 32 * QSA_GQA_HEADS };

static NSUInteger gqa_memory(q4_sparse_attn_config c) {
    return 2 * QSA_GQA_TILE_TOKENS * c.head_dim * sizeof(float);
}

BOOL q4_sparse_attn_prepare_verify_fusions(Q4SparseAttention *a, id<MTLLibrary> lib, NSError **error) {
    if (!a || !lib || lib.device != a->device)
        return qsa_error(error, @"Invalid sparse-attention verify fusion bindings");
    if (!a->fuses_encoder) {
        const q4_sparse_attn_config c = a->config;
        const NSUInteger limit = a->device.maxThreadgroupMemoryLength, shared = gqa_memory(c);
        if (c.query_heads / c.kv_heads == QSA_GQA_HEADS && shared <= limit &&
            a->device.maxThreadsPerThreadgroup.width >= QSA_GQA_THREADS) {
            id<MTLComputePipelineState> p = make_pipeline(a->device, lib, @"qsa_attend_gqa", NO, error);
            if (!p) return NO;
            if (p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= QSA_GQA_THREADS &&
                p.staticThreadgroupMemoryLength <= limit - shared)
                a->attend_gqa = p;
        }
        a->fuses_encoder = YES;
    }
    return YES;
}

BOOL q4_sparse_attn_fuses_encoder(Q4SparseAttention *a) {
    return a && a->fuses_encoder;
}

static id<MTLBuffer> allocate(id<MTLDevice> device, q4_u64 words) {
    if (words > device.maxBufferLength / 4) return nil;
    return [device newBufferWithLength:(NSUInteger)words * 4 options:MTLResourceStorageModePrivate];
}

/* A block that fits within the budget needs no score: all such blocks must
 * be retained. The return value is the first zero-based token with >budget. */
static q4_u64 sparse_start(q4_sparse_attn_config c) {
    return ((q4_u64)(c.token_budget / c.compress_ratio) + 1) * c.compress_ratio - 1;
}

Q4SparseAttentionCache *q4_sparse_attn_cache_create(Q4SparseAttention *a, q4_u32 capacity,
                                                    q4_u32 max_batch, NSError **error) {
    if (!a || capacity > INT32_MAX || !max_batch || max_batch > capacity) {
        qsa_error(error, @"Invalid sparse-attention capacity or chunk size");
        return nil;
    }
    const q4_sparse_attn_config c = a->config;
    const q4_u64 kv = (q4_u64)capacity * c.kv_heads * c.head_dim;
    const q4_u64 queries = (q4_u64)max_batch * c.query_heads * c.head_dim;
    const q4_u32 blocks = capacity / c.compress_ratio;
    const q4_u64 start = sparse_start(c);
    const q4_u32 sparse_rows = start < capacity ? MIN(max_batch, capacity - (q4_u32)start) : 0;
    Q4SparseAttentionCache *s = [Q4SparseAttentionCache new];
    s->owner = a;
    s->capacity = capacity;
    s->max_batch = max_batch;
    const id<MTLDevice> device = a->device;
    if (!(s->k = allocate(device, kv)) || !(s->v = allocate(device, kv)) ||
        !(s->q_gate = allocate(device, 2 * queries)) || !(s->gated = allocate(device, queries)) ||
        !(s->raw = allocate(device, (q4_u64)max_batch * c.index_dim)) ||
        !(s->tail = allocate(device, (q4_u64)MIN(capacity, c.compress_ratio - 1) * c.index_dim)) ||
        (blocks && !(s->pooled = allocate(device, (q4_u64)blocks * c.index_dim))) ||
        (sparse_rows && (!(s->index_q = allocate(device, (q4_u64)sparse_rows * c.index_heads * c.index_dim)) ||
                         !(s->scores = allocate(device, (q4_u64)sparse_rows * blocks)) ||
                         !(s->selected = allocate(device, (q4_u64)sparse_rows * (c.token_budget / c.compress_ratio)))))) {
        qsa_error(error, @"Could not allocate sparse-attention cache or scratch");
        return nil;
    }
    return s;
}

Q4SparseAttentionScratch *q4_sparse_attn_scratch_create(Q4SparseAttention *a, q4_u32 capacity,
                                                        q4_u32 max_batch, NSError **error) {
    if (!a || capacity > INT32_MAX || !max_batch || max_batch > capacity) {
        qsa_error(error, @"Invalid sparse-attention shared scratch capacity or chunk size");
        return nil;
    }
    const q4_sparse_attn_config c = a->config;
    const q4_u64 queries = (q4_u64)max_batch * c.query_heads * c.head_dim;
    const q4_u32 blocks = capacity / c.compress_ratio;
    const q4_u64 start = sparse_start(c);
    const q4_u32 sparse_rows = start < capacity ? MIN(max_batch, capacity - (q4_u32)start) : 0;
    Q4SparseAttentionScratch *sc = [Q4SparseAttentionScratch new];
    sc->device = a->device;
    sc->config = c;
    sc->capacity = capacity;
    sc->max_batch = max_batch;
    const id<MTLDevice> device = a->device;
    if (!(sc->q_gate = allocate(device, 2 * queries)) || !(sc->gated = allocate(device, queries)) ||
        !(sc->raw = allocate(device, (q4_u64)max_batch * c.index_dim)) ||
        (sparse_rows && (!(sc->index_q = allocate(device, (q4_u64)sparse_rows * c.index_heads * c.index_dim)) ||
                         !(sc->scores = allocate(device, (q4_u64)sparse_rows * blocks)) ||
                         !(sc->selected = allocate(device, (q4_u64)sparse_rows * (c.token_budget / c.compress_ratio)))))) {
        qsa_error(error, @"Could not allocate sparse-attention shared prefill scratch");
        return nil;
    }
    return sc;
}

static BOOL copy_tail(id<MTLCommandBuffer> command, id<MTLBuffer> from, id<MTLBuffer> to,
                      NSUInteger bytes, NSError **error) {
    id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
    if (!blit) return qsa_error(error, @"Could not encode speculative index-tail copy");
    blit.label = @"Sparse attention index-tail copy";
    [blit copyFromBuffer:from sourceOffset:0 toBuffer:to destinationOffset:0 size:bytes];
    [blit endEncoding];
    return YES;
}

BOOL q4_sparse_attn_speculation_begin(Q4SparseAttentionCache *s, id<MTLCommandBuffer> command,
                                      q4_u32 max_tokens, NSError **error) {
    if (!s || s->speculation_end || !command || command.device != s->owner->device ||
        !max_tokens || max_tokens > Q4_SPARSE_ATTN_SPECULATION_MAX || max_tokens > s->capacity - s->next_token)
        return qsa_error(error, @"Invalid sparse-attention speculation bounds or state");

    const q4_sparse_attn_config c = s->owner->config;
    const q4_u32 live = s->next_token % c.compress_ratio;
    const q4_u32 until_wrap = c.compress_ratio - live;
    /* The old partial rows are at the start of the rolling tail. They
     * can only be overwritten by a write strictly after crossing the
     * block boundary. An exact completion alone does not write the tail. */
    const q4_u32 overwritten = max_tokens > until_wrap ? MIN(live, max_tokens - until_wrap) : 0;
    const q4_u64 words = (q4_u64)overwritten * c.index_dim;
    const NSUInteger bytes = (NSUInteger)words * sizeof(q4_f32);
    if (bytes) {
        if (s->tail_snapshot.length < bytes) {
            s->tail_snapshot = allocate(s->owner->device, words);
            if (!s->tail_snapshot) return qsa_error(error, @"Could not allocate speculative index-tail snapshot");
        }
        if (!copy_tail(command, s->tail, s->tail_snapshot, bytes, error)) return NO;
    }
    s->snapshot_bytes = bytes;
    s->speculation_start = s->next_token;
    s->speculation_end = s->next_token + max_tokens;
    return YES;
}

static void end_speculation(Q4SparseAttentionCache *s) {
    s->speculation_end = 0;
    s->prefix_begin = nil;
    s->prefix_write = nil;
}

static BOOL retained_encoding(id<MTLCommandBuffer> command) {
    return command.retainedReferences && command.status == MTLCommandBufferStatusNotEnqueued;
}

BOOL q4_sparse_attn_speculation_begin_prefix(Q4SparseAttentionCache *s, id<MTLCommandBuffer> command,
                                             q4_u32 width, NSError **error) {
    if (!s || width < 2 || width > s->max_batch || !retained_encoding(command))
        return qsa_error(error, @"Sparse prefix checkpoints require a retained command and a whole tile");
    if (!q4_sparse_attn_speculation_begin(s, command, width, error)) return NO;
    s->prefix_begin = command;
    return YES;
}

BOOL q4_sparse_attn_speculation_restore_prefix(Q4SparseAttentionCache *s, id<MTLCommandBuffer> command,
                                               q4_u32 keep, NSError **error) {
    if (!s || !s->prefix_begin || !s->prefix_write || !keep ||
        keep >= s->speculation_end - s->speculation_start || s->next_token != s->speculation_end)
        return qsa_error(error, @"No complete sparse tile for this speculative prefix");
    if (!retained_encoding(command) || command.commandQueue != s->prefix_begin.commandQueue ||
        s->prefix_begin.status != MTLCommandBufferStatusCompleted ||
        s->prefix_write.status != MTLCommandBufferStatusCompleted)
        return qsa_error(error, @"Sparse prefix restore requires completed writes on the original Metal queue");

    const q4_sparse_attn_config c = s->owner->config;
    const q4_u32 end = s->speculation_start + keep;
    const q4_u32 tail_first = end - end % c.compress_ratio;
    if (end != tail_first) {
        const q4_u32 new_first = MAX(tail_first, s->speculation_start);
        const NSUInteger row_bytes = (NSUInteger)c.index_dim * sizeof(q4_f32);
        const NSUInteger old_bytes = new_first > tail_first ? s->snapshot_bytes : 0;
        // The old partial pool's surviving rows remain in place. Restore
        // only overwritten old rows and the raw accepted suffix of this tile.
        id<MTLBlitCommandEncoder> blit = command.blitCommandEncoder;
        if (!blit) return qsa_error(error, @"Could not encode sparse prefix tail restoration");
        blit.label = @"Restore sparse prefix index tail";
        if (old_bytes)
            [blit copyFromBuffer:s->tail_snapshot sourceOffset:0 toBuffer:s->tail destinationOffset:0 size:old_bytes];
        [blit copyFromBuffer:s->raw sourceOffset:(new_first - s->speculation_start) * row_bytes
                    toBuffer:s->tail destinationOffset:(new_first - tail_first) * row_bytes
                         size:(end - new_first) * row_bytes];
        [blit endEncoding];
    }
    // All complete pools and selected K/V rows for this prefix are already
    // valid; rejected append-only entries are unreachable at the new cursor.
    s->next_token = end;
    end_speculation(s);
    return YES;
}

BOOL q4_sparse_attn_speculation_rollback(Q4SparseAttentionCache *s, id<MTLCommandBuffer> command,
                                         NSError **error) {
    if (!s || !s->speculation_end || !command || command.device != s->owner->device)
        return qsa_error(error, @"No active sparse-attention speculation to roll back");
    if (s->snapshot_bytes && !copy_tail(command, s->tail_snapshot, s->tail, s->snapshot_bytes, error)) return NO;
    /* Earlier K/V and completed pools were never touched. The append-only
     * suffix is now invisible and is overwritten before replay can use it. */
    s->next_token = s->speculation_start;
    end_speculation(s);
    return YES;
}

BOOL q4_sparse_attn_speculation_commit(Q4SparseAttentionCache *s, NSError **error) {
    if (!s || !s->speculation_end) return qsa_error(error, @"No active sparse-attention speculation to commit");
    end_speculation(s);
    return YES;
}

void q4_sparse_attn_rewind_unexecuted(Q4SparseAttentionCache *s, q4_u32 first_token) {
    if (!s) return;
    s->next_token = first_token;
    /* The abandoned write never ran; drop its command so the re-encode in a later chunk is the only writer. */
    if (s->prefix_begin) s->prefix_write = nil;
}

NSUInteger q4_sparse_attn_session_bytes(Q4SparseAttention *a) {
    if (!a) return 0;
    const q4_sparse_attn_config c = a->config;
    return (NSUInteger)(c.compress_ratio - 1) * c.index_dim * sizeof(q4_f32);
}

/* The rolling tail holds the partial block's index rows at slot position % compress_ratio. */
static BOOL session_span(Q4SparseAttentionCache *s, id<MTLCommandBuffer> command, id<MTLBuffer> buffer,
                         NSUInteger offset, q4_u32 position, NSUInteger *bytes, NSError **error) {
    if (!s || !command || command.device != s->owner->device || command.status != MTLCommandBufferStatusNotEnqueued ||
        !buffer || buffer.device != s->owner->device)
        return qsa_error(error, @"Invalid sparse-attention session checkpoint command or buffer");
    if (s->speculation_end || s->prefix_begin)
        return qsa_error(error, @"Sparse-attention session checkpoint requires no active speculation");
    const q4_sparse_attn_config c = s->owner->config;
    *bytes = (NSUInteger)(position % c.compress_ratio) * c.index_dim * sizeof(q4_f32);
    if (offset > buffer.length || buffer.length - offset < q4_sparse_attn_session_bytes(s->owner))
        return qsa_error(error, @"Sparse-attention session checkpoint buffer is too small");
    return YES;
}

BOOL q4_sparse_attn_session_save(Q4SparseAttentionCache *s, id<MTLCommandBuffer> command,
                                 id<MTLBuffer> buffer, NSUInteger offset, q4_u32 *position, NSError **error) {
    NSUInteger bytes = 0;
    if (!position || !session_span(s, command, buffer, offset, s ? s->next_token : 0, &bytes, error)) return NO;
    if (bytes) {
        id<MTLBlitCommandEncoder> blit = command.blitCommandEncoder;
        if (!blit) return qsa_error(error, @"Could not encode sparse-attention session checkpoint");
        blit.label = @"Save sparse session index tail";
        [blit copyFromBuffer:s->tail sourceOffset:0 toBuffer:buffer destinationOffset:offset size:bytes];
        [blit endEncoding];
    }
    *position = s->next_token;
    return YES;
}

BOOL q4_sparse_attn_session_restore(Q4SparseAttentionCache *s, id<MTLCommandBuffer> command,
                                    id<MTLBuffer> buffer, NSUInteger offset, q4_u32 position, NSError **error) {
    NSUInteger bytes = 0;
    if (!session_span(s, command, buffer, offset, position, &bytes, error)) return NO;
    if (!position || position > s->next_token || position > s->capacity)
        return qsa_error(error, @"Sparse-attention session checkpoint is not a prefix of the cached sequence");
    if (bytes) {
        id<MTLBlitCommandEncoder> blit = command.blitCommandEncoder;
        if (!blit) return qsa_error(error, @"Could not encode sparse-attention session restore");
        blit.label = @"Restore sparse session index tail";
        [blit copyFromBuffer:buffer sourceOffset:offset toBuffer:s->tail destinationOffset:0 size:bytes];
        [blit endEncoding];
    }
    /* K/V rows and completed pools below the position are append-only; later entries become invisible
     * and are rewritten by the next append before any read reaches them. */
    s->next_token = position;
    return YES;
}

/* Armed by the caller around one encode on its own thread; unretained, so the caller keeps the buffer alive. */
static _Thread_local __unsafe_unretained id<MTLBuffer> capture_buffer;
static _Thread_local NSUInteger capture_offset;
static _Thread_local q4_u32 capture_keep;

void q4_sparse_attn_set_session_capture(id<MTLBuffer> buffer, NSUInteger offset, uint32_t keep) {
    capture_buffer = buffer;
    capture_offset = offset;
    capture_keep = keep;
}

static void simd_grid(id<MTLComputeCommandEncoder> e, NSUInteger x, NSUInteger y) {
    [e dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static void thread_grid(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p,
                        NSUInteger x, NSUInteger y) {
    [e dispatchThreads:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(p.threadExecutionWidth, 1, 1)];
}

static void encode_norm(id<MTLComputeCommandEncoder> e, Q4SparseAttention *a,
                        id<MTLBuffer> data, NSUInteger offset, q4_tensor_view w,
                        qsa_norm_layout layout, q4_u32 tokens) {
    [e setComputePipelineState:a->norm];
    [e setBuffer:data offset:offset atIndex:0];
    [e setBuffer:a->weights offset:(NSUInteger)w.range.offset atIndex:1];
    [e setBuffer:a->frequencies offset:0 atIndex:2];
    [e setBytes:&a->config length:sizeof a->config atIndex:3];
    [e setBytes:&layout length:sizeof layout atIndex:4];
    simd_grid(e, layout.heads, tokens);
}

/* The query norm of a wide tile, also storing the first pack.rows rows of finished heads in `packed`. */
static void encode_norm_pack(id<MTLComputeCommandEncoder> e, Q4SparseAttention *a, id<MTLBuffer> data,
                             q4_tensor_view w, qsa_norm_layout layout, q4_u32 tokens, id<MTLBuffer> packed,
                             qsa_dense_pack pack) {
    [e setComputePipelineState:a->norm_pack];
    [e setBuffer:data offset:0 atIndex:0];
    [e setBuffer:a->weights offset:(NSUInteger)w.range.offset atIndex:1];
    [e setBuffer:a->frequencies offset:0 atIndex:2];
    [e setBytes:&a->config length:sizeof a->config atIndex:3];
    [e setBytes:&layout length:sizeof layout atIndex:4];
    [e setBuffer:packed offset:0 atIndex:5];
    [e setBytes:&pack length:sizeof pack atIndex:6];
    simd_grid(e, layout.heads, tokens);
}

static BOOL encode_project(id<MTLComputeCommandEncoder> e, Q4SparseAttention *a,
                           id<MTLComputePipelineState> const __strong *dense, q4_affine_view w,
                           id<MTLBuffer> in, NSUInteger in_offset, id<MTLBuffer> out, NSUInteger out_offset,
                           q4_u32 tokens) {
    id<MTLComputePipelineState> mma = dense ? dense[w.bits == 8] : nil;
    if (mma && q4_affine_encode_dense_mma_f32(e, mma, a->weights, w, in, in_offset, out, out_offset, tokens))
        return YES;
    return q4_affine_encode_batched(e, a->project, a->batch_project, a->weights, w, in, in_offset, out, out_offset,
                                    tokens, Q4_DTYPE_F32, Q4_DTYPE_F32);
}

static BOOL region(id<MTLBuffer> b, id<MTLDevice> device, NSUInteger off, q4_u64 words) {
    return b && b.device == device && off % 4 == 0 && off <= b.length && words <= (b.length - off) / 4;
}

/* Rows of a wide tile attend through FP32 GEMMs. Per KV head and run of QSA_DENSE_SUB_ROWS rows, the QSA_GQA_HEADS
 * query heads of the head stack into one tall matrix (qsa_dense_pack), so S = Q K^T over every key up to the end of the
 * run, and later O = P V, are each one plain GEMM: MPS runs the batched form of the same products at half the rate.
 * Between them a masked row softmax; a last kernel gates O by the sigmoid half of q_gate into `gated`. A run never
 * multiplies the keys after its own last row, which no row of it attends. The rows are either only the dense rows of
 * the tile, or all of its rows with the sparse ones masked down to their selected blocks. */
enum { QSA_DENSE_GEMM_MIN_ROWS = 32, QSA_DENSE_SOFTMAX_MAX_STRIDE = 3072, QSA_DENSE_SUB_ROWS = 256 };

static q4_u32 dense_score_stride(q4_u64 keys) { return (q4_u32)((keys + 63) / 64 * 64); }

/* Longest score row of any tile of a cache this size; sizes the shared score scratch. */
static q4_u32 dense_score_capacity(q4_u32 capacity) {
    return dense_score_stride(MIN((q4_u64)capacity, (q4_u64)QSA_DENSE_SOFTMAX_MAX_STRIDE));
}

q4_u64 q4_sparse_attn_dense_score_words(q4_u32 capacity, q4_u32 max_batch) {
    return (q4_u64)QSA_GQA_HEADS * MIN(max_batch, QSA_DENSE_SUB_ROWS) * dense_score_capacity(capacity);
}

static BOOL dense_gemm_geometry(Q4SparseAttention *a) {
    const q4_sparse_attn_config c = a->config;
    return a->dense_softmax && c.head_dim == 256 && c.compress_ratio == 4 &&
           c.query_heads == QSA_GQA_HEADS * c.kv_heads;
}

/* `rows` split into the fewest runs of at most QSA_DENSE_SUB_ROWS, of equal length but for the last (MPS picks a
 * different, slower kernel for a short run). */
static qsa_dense_pack dense_pack(q4_u32 rows) {
    const q4_u32 runs = (rows + QSA_DENSE_SUB_ROWS - 1) / QSA_DENSE_SUB_ROWS;
    return (qsa_dense_pack){rows, (rows + runs - 1) / runs};
}

/* The caller has no encoder open on `command`; none is open on return. `q_pack` holds the normalised, rotated query
 * heads of the first `row_count` rows at their qsa_dense_pack positions; `o_pack` receives the products P V. */
static BOOL encode_dense_rows(Q4SparseAttention *a, Q4DenseAffine *gemm, id<MTLCommandBuffer> command, qsa_batch b,
                              q4_u32 row_count, id<MTLBuffer> q_gate, id<MTLBuffer> k, id<MTLBuffer> v,
                              id<MTLBuffer> selected, id<MTLBuffer> scores, id<MTLBuffer> gated,
                              id<MTLBuffer> q_pack, id<MTLBuffer> o_pack) {
    const q4_sparse_attn_config c = a->config;
    const qsa_dense_pack pack = dense_pack(row_count);
    const NSUInteger kv_row_bytes = c.kv_heads * c.head_dim * 4, row_bytes = c.head_dim * 4;
    for (q4_u32 g = 0; g < c.kv_heads; ++g) {
        const q4_dense_operand kv_k = {k, (NSUInteger)g * row_bytes, kv_row_bytes};
        const q4_dense_operand kv_v = {v, (NSUInteger)g * row_bytes, kv_row_bytes};
        for (q4_u32 begin = 0; begin < row_count; begin += pack.sub_rows) {
            const NSUInteger rows = MIN(pack.sub_rows, row_count - begin), keys = b.first + begin + rows;
            const q4_u32 stride = dense_score_stride(keys);
            const NSUInteger stacked = QSA_GQA_HEADS * rows, score_bytes = (NSUInteger)stride * 4;
            const NSUInteger first_row = ((NSUInteger)g * row_count + (NSUInteger)begin) * QSA_GQA_HEADS;
            const q4_dense_operand q = {q_pack, first_row * row_bytes, row_bytes};
            const q4_dense_operand s = {scores, 0, score_bytes};
            const q4_dense_operand o = {o_pack, first_row * row_bytes, row_bytes};
            const q4_u32 geometry[3] = {stride, (q4_u32)rows, begin};
            if (![gemm encodeProduct:command left:q right:kv_k result:s rows:stacked columns:keys interior:c.head_dim
                      transposeRight:YES]) return NO;
            id<MTLComputeCommandEncoder> e = [command computeCommandEncoder];
            if (!e) return NO;
            e.label = @"Qwen dense attention softmax";
            [e setComputePipelineState:a->dense_softmax];
            [e setBuffer:scores offset:0 atIndex:0];
            [e setBytes:&b length:sizeof b atIndex:1];
            [e setBytes:geometry length:sizeof geometry atIndex:2];
            [e setBuffer:selected offset:0 atIndex:3];
            [e setBytes:&c length:sizeof c atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(rows, QSA_GQA_HEADS, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e endEncoding];
            if (![gemm encodeProduct:command left:s right:kv_v result:o rows:stacked columns:c.head_dim interior:keys
                      transposeRight:NO]) return NO;
        }
    }
    id<MTLComputeCommandEncoder> e = [command computeCommandEncoder];
    if (!e) return NO;
    e.label = @"Qwen dense attention gate";
    [e setComputePipelineState:a->dense_gate];
    [e setBuffer:gated offset:0 atIndex:0];
    [e setBuffer:q_gate offset:0 atIndex:1];
    [e setBytes:&c length:sizeof c atIndex:2];
    [e setBuffer:o_pack offset:0 atIndex:3];
    [e setBytes:&pack length:sizeof pack atIndex:4];
    [e dispatchThreads:MTLSizeMake(c.head_dim / 4, c.query_heads, row_count) threadsPerThreadgroup:MTLSizeMake(64, 1, 4)];
    [e endEncoding];
    return YES;
}

/* gemm: q/gate and o run as GEMMs between encoders owned here (borrowed is nil). */
static BOOL encode_append(Q4SparseAttention *a, Q4SparseAttentionCache *s, Q4SparseAttentionScratch *sc,
                          Q4DenseAffine *gemm,
                          id<MTLCommandBuffer> command, id<MTLComputeCommandEncoder> borrowed,
                          q4_u32 first, q4_u32 tokens,
                          id<MTLBuffer> input, NSUInteger input_offset,
                          id<MTLBuffer> output, NSUInteger output_offset,
                          id<MTLBuffer> indices, NSUInteger indices_offset, NSError **error) {
    if (!a || !s || s->owner != a || !command || command.device != a->device)
        return qsa_error(error, @"Invalid sparse-attention cache or append range");
    const q4_u32 max_batch = sc ? sc->max_batch : s->max_batch;
    const q4_u32 capacity = sc ? MIN(s->capacity, sc->capacity) : s->capacity;
    const BOOL restart = first == 0 && s->next_token != 0;
    if (sc && (sc->device != a->device ||
               memcmp(&sc->config, &a->config, sizeof a->config) != 0 ||
               (!restart && s->speculation_end)))
        return qsa_error(error, @"Invalid sparse-attention shared scratch or active speculation");
    if (!tokens || first >= capacity || tokens > capacity - first || tokens > max_batch)
        return qsa_error(error, @"Invalid sparse-attention cache or append range");
    if (first && first != s->next_token)
        return qsa_error(error, @"Sparse-attention append does not follow the cached prefix");
    const q4_sparse_attn_config c = a->config;
    const q4_sparse_attn_weights w = a->views;
    const q4_u32 index_width = c.token_budget + c.compress_ratio - 1;
    const q4_u64 act = (q4_u64)tokens * c.hidden;
    if (!region(input, a->device, input_offset, act) || !region(output, a->device, output_offset, act) ||
        output == a->weights || (indices && (indices == output || indices == a->weights ||
        !region(indices, a->device, indices_offset, (q4_u64)tokens * index_width))))
        return qsa_error(error, @"Invalid sparse-attention input, output or indices buffer");

    const q4_u32 end = first + tokens;
    if (!restart && s->speculation_end && end > s->speculation_end)
        return qsa_error(error, @"Sparse-attention append exceeds the active speculation limit");
    if (!restart && s->prefix_begin &&
        (first != s->speculation_start || end != s->speculation_end || !retained_encoding(command) ||
         command.commandQueue != s->prefix_begin.commandQueue))
        return qsa_error(error, @"Sparse prefix checkpoints require one whole tile on the original retained queue");
    id<MTLBuffer> capture = capture_buffer;
    const q4_u32 capture_position = first + capture_keep;
    if (capture && (!capture_keep || capture_keep > tokens || capture == a->weights || capture == s->tail ||
                    (!restart && (s->speculation_end || s->prefix_begin)) ||
                    !region(capture, a->device, capture_offset,
                            (q4_u64)(c.compress_ratio - 1) * c.index_dim)))
        return qsa_error(error, @"Invalid sparse-attention session capture for this append");
    const q4_u32 blocks = end / c.compress_ratio;
    const q4_u32 start_blocks = first / c.compress_ratio;
    const q4_u32 tail_start = MAX(first, end - end % c.compress_ratio);
    const q4_u32 dense_rows = (q4_u32)(MAX((q4_u64)first, MIN((q4_u64)end, sparse_start(c))) - first);
    const q4_u32 sparse_rows = tokens - dense_rows;
    id<MTLComputePipelineState> const __strong *dense =
        tokens >= 4 && tokens <= 8 && q4_affine_dense_mma_enabled() ? a->dense_project : NULL;
    const qsa_batch b = {first, tokens, dense_rows, blocks, 0};
    /* A wide tile attends through GEMMs either all of its rows (the sparse ones masked down to their selected blocks)
     * or just its dense rows; the kernel below keeps whatever rows are left. */
    q4_u32 gemm_rows = 0;
    if (gemm && sc && a->attend_d256 && dense_gemm_geometry(a)) {
        if (sparse_rows && tokens >= QSA_DENSE_GEMM_MIN_ROWS &&
            dense_score_stride(end) <= QSA_DENSE_SOFTMAX_MAX_STRIDE)
            gemm_rows = tokens;
        else if (dense_rows >= QSA_DENSE_GEMM_MIN_ROWS &&
                 dense_score_stride((q4_u64)first + dense_rows) <= QSA_DENSE_SOFTMAX_MAX_STRIDE)
            gemm_rows = dense_rows;
    }
    if (gemm_rows && !sc->dense_o &&
        !((sc->dense_scores = allocate(a->device, q4_sparse_attn_dense_score_words(sc->capacity, max_batch))) &&
          (sc->dense_q = allocate(a->device, (q4_u64)c.query_heads * max_batch * c.head_dim)) &&
          (sc->dense_o = allocate(a->device, (q4_u64)c.query_heads * max_batch * c.head_dim))))
        return qsa_error(error, @"Could not allocate sparse-attention dense attention scratch");
    const NSUInteger kv_offset = (NSUInteger)first * c.kv_heads * c.head_dim * sizeof(float);
    id<MTLComputeCommandEncoder> owned = borrowed ? nil : [command computeCommandEncoder];
    id<MTLComputeCommandEncoder> e = borrowed ?: owned;
    if (!e) return qsa_error(error, @"Could not create sparse-attention compute encoder");
    owned.label = @"Qwen sparse attention";
    id<MTLBuffer> b_q_gate = sc ? sc->q_gate : s->q_gate;
    id<MTLBuffer> b_raw = sc ? sc->raw : s->raw;
    id<MTLBuffer> b_index_q = sc ? sc->index_q : s->index_q;
    id<MTLBuffer> b_scores = sc ? sc->scores : s->scores;
    id<MTLBuffer> b_selected = sc ? sc->selected : s->selected;
    id<MTLBuffer> b_gated = sc ? sc->gated : s->gated;
    const q4_dense_affine_source wide[] = {{a->weights, w.q_gate}, {a->weights, w.o}, {a->weights, w.k}, {a->weights, w.v}};
    // Query indexing is dispatched only for the sparse suffix of this tile.
    if ((gemm ? ![gemm encodeExpand:e sources:wide count:4]
              : !encode_project(e, a, dense, w.q_gate, input, input_offset, b_q_gate, 0, tokens)) ||
        (!gemm && (!encode_project(e, a, dense, w.k, input, input_offset, s->k, kv_offset, tokens) ||
                   !encode_project(e, a, dense, w.v, input, input_offset, s->v, kv_offset, tokens))) ||
        !encode_project(e, a, dense, a->index_k, input, input_offset, b_raw, 0, tokens) ||
        (sparse_rows && !encode_project(e, a, sparse_rows >= 4 ? dense : NULL, a->index_q, input,
                                      input_offset + (NSUInteger)dense_rows * c.hidden * sizeof(float),
                                      b_index_q, 0, sparse_rows))) {
        [owned endEncoding];
        return qsa_error(error, @"Could not encode sparse-attention input projections");
    }
    if (gemm) {
        [owned endEncoding];
        const BOOL multiplied =
            [gemm encodeMultiply:command slot:0 input:input inputOffset:input_offset
                          output:b_q_gate outputOffset:0 tokens:tokens] &&
            [gemm encodeMultiply:command slot:2 input:input inputOffset:input_offset
                          output:s->k outputOffset:kv_offset tokens:tokens] &&
            [gemm encodeMultiply:command slot:3 input:input inputOffset:input_offset
                          output:s->v outputOffset:kv_offset tokens:tokens];
        e = owned = multiplied ? [command computeCommandEncoder] : nil;
        if (!e) return qsa_error(error, @"Could not encode sparse-attention dense query projection");
    }
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    if (gemm_rows) encode_norm_pack(e, a, b_q_gate, w.q_norm, (qsa_norm_layout){c.head_dim, 2 * c.head_dim, c.query_heads, first},
                                    tokens, sc->dense_q, dense_pack(gemm_rows));
    else encode_norm(e, a, b_q_gate, 0, w.q_norm,
                     (qsa_norm_layout){c.head_dim, 2 * c.head_dim, c.query_heads, first}, tokens);
    encode_norm(e, a, s->k, kv_offset, w.k_norm,
                (qsa_norm_layout){c.head_dim, c.head_dim, c.kv_heads, first}, tokens);
    if (sparse_rows) encode_norm(e, a, b_index_q, 0, w.index_q_norm,
                                (qsa_norm_layout){c.index_dim, c.index_dim, c.index_heads, first + dense_rows}, sparse_rows);
    if (capture && capture_position % c.compress_ratio) {
        /* Reads the old tail rows before the barrier that orders qsa_save_tail's overwrite. */
        [e setComputePipelineState:a->capture_tail];
        [e setBuffer:b_raw offset:0 atIndex:0];
        [e setBuffer:s->tail offset:0 atIndex:1];
        [e setBuffer:capture offset:capture_offset atIndex:2];
        [e setBytes:&c length:sizeof c atIndex:3];
        [e setBytes:&b length:sizeof b atIndex:4];
        [e setBytes:&capture_position length:sizeof capture_position atIndex:5];
        thread_grid(e, a->capture_tail, c.index_dim, capture_position % c.compress_ratio);
    }
    if (blocks != start_blocks) {
        [e setComputePipelineState:a->pool];
        [e setBuffer:b_raw offset:0 atIndex:0];
        [e setBuffer:s->tail offset:0 atIndex:1];
        [e setBuffer:s->pooled offset:0 atIndex:2];
        [e setBuffer:a->weights offset:(NSUInteger)w.index_k_norm.range.offset atIndex:3];
        [e setBuffer:a->frequencies offset:0 atIndex:4];
        [e setBytes:&c length:sizeof c atIndex:5];
        [e setBytes:&b length:sizeof b atIndex:6];
        [e setThreadgroupMemoryLength:c.index_dim * sizeof(float) atIndex:0];
        simd_grid(e, blocks - start_blocks, 1);
    }
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    if (end != tail_start) {
        [e setComputePipelineState:a->save_tail];
        [e setBuffer:b_raw offset:0 atIndex:0];
        [e setBuffer:s->tail offset:0 atIndex:1];
        [e setBytes:&c length:sizeof c atIndex:2];
        [e setBytes:&b length:sizeof b atIndex:3];
        thread_grid(e, a->save_tail, c.index_dim, end - tail_start);
    }
    if (sparse_rows) {
        [e setComputePipelineState:a->score];
        [e setBuffer:b_index_q offset:0 atIndex:0];
        [e setBuffer:s->pooled offset:0 atIndex:1];
        [e setBuffer:b_scores offset:0 atIndex:2];
        [e setBytes:&c length:sizeof c atIndex:3];
        [e setBytes:&b length:sizeof b atIndex:4];
        simd_grid(e, blocks, sparse_rows);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:a->topk];
        [e setBuffer:b_scores offset:0 atIndex:0];
        [e setBuffer:b_selected offset:0 atIndex:1];
        [e setBytes:&c length:sizeof c atIndex:2];
        [e setBytes:&b length:sizeof b atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(sparse_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    id<MTLBuffer> selected = b_selected ?: s->k; // unread whenever this cache cannot reach the cutoff
    const BOOL d256 = a->attend_d256 != nil;
    const BOOL gqa = !d256 && a->attend_gqa && tokens <= QSA_GQA_MAX_ROWS;
    [e setComputePipelineState:d256 ? a->attend_d256 : (gqa ? a->attend_gqa : a->attend)];
    [e setBuffer:b_q_gate offset:0 atIndex:0];
    [e setBuffer:s->k offset:0 atIndex:1];
    [e setBuffer:s->v offset:0 atIndex:2];
    [e setBuffer:selected offset:0 atIndex:3];
    [e setBuffer:b_gated offset:0 atIndex:4];
    [e setBytes:&c length:sizeof c atIndex:5];
    qsa_batch attend_b = b;
    attend_b.row_begin = gemm_rows;
    [e setBytes:&attend_b length:sizeof attend_b atIndex:6];
    if (d256) {
        if (gemm_rows < tokens)
            [e dispatchThreadgroups:MTLSizeMake(c.query_heads, tokens - gemm_rows, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else if (gqa) {
        [e setThreadgroupMemoryLength:gqa_memory(c) atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake(c.kv_heads, tokens, 1)
           threadsPerThreadgroup:MTLSizeMake(QSA_GQA_THREADS, 1, 1)];
    } else {
        simd_grid(e, c.query_heads, tokens);
    }
    if (indices) {
        [e setComputePipelineState:a->indices];
        [e setBuffer:selected offset:0 atIndex:0];
        [e setBuffer:indices offset:indices_offset atIndex:1];
        [e setBytes:&c length:sizeof c atIndex:2];
        [e setBytes:&b length:sizeof b atIndex:3];
        thread_grid(e, a->indices, index_width, tokens);
    }
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    BOOL projected = gemm || encode_project(e, a, dense, w.o, b_gated, 0, output, output_offset, tokens);
    [owned endEncoding];
    if (gemm_rows && !encode_dense_rows(a, gemm, command, b, gemm_rows, b_q_gate, s->k, s->v, selected, sc->dense_scores,
                                        b_gated, sc->dense_q, sc->dense_o))
        return qsa_error(error, @"Could not encode sparse-attention dense attention GEMMs");
    if (gemm) projected = [gemm encodeMultiply:command slot:1 input:b_gated inputOffset:0
                                        output:output outputOffset:output_offset tokens:tokens];
    if (!projected) return qsa_error(error, @"Could not encode sparse-attention output projection");
    s->next_token = end;
    if (restart) end_speculation(s);
    else if (s->prefix_begin) s->prefix_write = command;
    return YES;
}

BOOL q4_sparse_attn_encode(Q4SparseAttention *a, Q4SparseAttentionCache *s, id<MTLCommandBuffer> command,
                          q4_u32 first, q4_u32 tokens, id<MTLBuffer> input, NSUInteger input_offset,
                          id<MTLBuffer> output, NSUInteger output_offset,
                          id<MTLBuffer> indices, NSUInteger indices_offset, NSError **error) {
    return encode_append(a, s, nil, nil, command, nil, first, tokens, input, input_offset,
                         output, output_offset, indices, indices_offset, error);
}

BOOL q4_sparse_attn_encode_in_encoder(Q4SparseAttention *a, Q4SparseAttentionCache *s,
                                     id<MTLCommandBuffer> command, id<MTLComputeCommandEncoder> encoder,
                                     q4_u32 first, q4_u32 tokens,
                                     id<MTLBuffer> input, NSUInteger input_offset,
                                     id<MTLBuffer> output, NSUInteger output_offset,
                                     id<MTLBuffer> indices, NSUInteger indices_offset, NSError **error) {
    if (!encoder || encoder.device != command.device)
        return qsa_error(error, @"Invalid borrowed sparse-attention compute encoder");
    return encode_append(a, s, nil, nil, command, encoder, first, tokens, input, input_offset,
                         output, output_offset, indices, indices_offset, error);
}

BOOL q4_sparse_attn_encode_with_scratch(Q4SparseAttention *a, Q4SparseAttentionCache *s,
                                        Q4SparseAttentionScratch *scratch,
                                        id<MTLCommandBuffer> command, id<MTLComputeCommandEncoder> encoder,
                                        q4_u32 first, q4_u32 tokens,
                                        id<MTLBuffer> input, NSUInteger input_offset,
                                        id<MTLBuffer> output, NSUInteger output_offset, NSError **error) {
    if (!scratch || !encoder || encoder.device != command.device)
        return qsa_error(error, @"Invalid sparse-attention shared scratch or compute encoder");
    return encode_append(a, s, scratch, nil, command, encoder, first, tokens, input, input_offset,
                         output, output_offset, nil, 0, error);
}

BOOL q4_sparse_attn_encode_wide(Q4SparseAttention *a, Q4SparseAttentionCache *s, Q4SparseAttentionScratch *scratch,
                                Q4DenseAffine *dense, id<MTLCommandBuffer> command, q4_u32 first, q4_u32 tokens,
                                id<MTLBuffer> input, NSUInteger input_offset,
                                id<MTLBuffer> output, NSUInteger output_offset, NSError **error) {
    if (!scratch || !dense)
        return qsa_error(error, @"Invalid sparse-attention shared scratch or dense projections");
    return encode_append(a, s, scratch, dense, command, nil, first, tokens, input, input_offset,
                         output, output_offset, nil, 0, error);
}
