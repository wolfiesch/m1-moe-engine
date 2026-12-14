#ifndef M1MOE_SPARSE_ATTN_H
#define M1MOE_SPARSE_ATTN_H

#include "../../include/q4_contract.h"

typedef struct {
    q4_u32 hidden, query_heads, kv_heads, head_dim;
    q4_u32 index_heads, index_dim, rope_dims, compress_ratio, token_budget;
    q4_f32 rms_epsilon, rope_theta;
} q4_sparse_attn_config;

/* Private host/Metal dispatch records. All fields are 32-bit words. */
typedef struct {
    q4_u32 first, tokens, dense_rows, score_stride;
    q4_u32 row_begin; /* qsa_attend_d256 skips the rows before this one (the GEMM-attended dense rows) */
} qsa_batch;

typedef struct {
    q4_u32 dim, stride, heads, first;
} qsa_norm_layout;

/* Layout of the GEMM-attended rows of a wide tile for the stacked dense products: `rows` rows, split into runs of
 * `sub_rows`; per KV group and run, the 8 query heads of the group stack as [head][row] matrices of 256-float rows. */
typedef struct {
    q4_u32 rows, sub_rows;
} qsa_dense_pack;

enum { QSA_GQA_HEADS = 8, QSA_GQA_TILE_TOKENS = QSA_GQA_HEADS, QSA_GQA_MAX_ROWS = 8 };

#ifndef __METAL_VERSION__
#import <Metal/Metal.h>

@class Q4SparseAttention;
@class Q4SparseAttentionCache;
@class Q4SparseAttentionScratch;

typedef struct {
    q4_affine_view q_gate, k, v, o, index_qk;
    q4_tensor_view q_norm, k_norm, index_q_norm, index_k_norm;
} q4_sparse_attn_weights;

#ifdef __cplusplus
extern "C" {
#endif

/* Bias-free Qwen text attention. All views are relative to one immutable buffer.
 * Q/gate rows alternate by head (each head_dim rows); index_qk is all query
 * heads followed by one raw key head. Norm vectors are dense raw BF16 with
 * four-byte-aligned offsets (effective scale = 1 + weight). Projection
 * views are native Q4/Q8 group-64. */
Q4SparseAttention *q4_sparse_attn_create(id<MTLDevice> device, id<MTLLibrary> library,
                                         id<MTLBuffer> weights, q4_sparse_attn_config config,
                                         q4_sparse_attn_weights views, NSError **error);

/* Opt in before encoding. The alternate attend pipeline is prepared only
 * for supported 8:1 GQA geometry and used only for batches of 1–8 rows.
 * Other geometry, device resource limits and larger batches use scalar
 * attention; encoder reuse is independent of that dispatch choice. */
BOOL q4_sparse_attn_prepare_verify_fusions(Q4SparseAttention *attn, id<MTLLibrary> library, NSError **error);
BOOL q4_sparse_attn_fuses_encoder(Q4SparseAttention *attn);

/* Allocate state for one sequence and reusable scratch for up to max_batch
 * appended tokens per encode. KV and compressed keys remain GPU-resident. */
Q4SparseAttentionCache *q4_sparse_attn_cache_create(Q4SparseAttention *attn, q4_u32 capacity,
                                                    q4_u32 max_batch, NSError **error);
/* Shared transient per-tile scratch (e.g., B=32 streaming prefill) usable across
 * all sparse attention layers with matching config without growing per-layer caches. */
Q4SparseAttentionScratch *q4_sparse_attn_scratch_create(Q4SparseAttention *attn, q4_u32 capacity,
                                                        q4_u32 max_batch, NSError **error);
/* Floats of the score scratch that the wide tiles of a scratch of this capacity and batch allocate on first use: one
 * stacked score matrix of the longest run, a row per query head and tile row and a column per key. */
q4_u64 q4_sparse_attn_dense_score_words(q4_u32 capacity, q4_u32 max_batch);

/* Encode a nonempty contiguous append; finite FP32 input/output are
 * [tokens, hidden] at byte offsets. first_token=0 restarts the sequence;
 * otherwise it must equal the end of the previous successful encode.
 * Serialize host calls and submit in order on one queue per cache. No
 * interleaved sequences. Restart at zero after discarding a command
 * buffer or a GPU failure. No commit, wait, or readback here.
 * Positions are the unpadded, zero-based text ranks (same T/H/W coordinate).
 * Optional indices are [tokens, token_budget + compress_ratio - 1] int32;
 * selected blocks are score-descending with lower block ID winning ties,
 * padded with -1, then the causal unfinished tail (or -1). When every complete
 * block fits, selection order is chronological; membership is unchanged. */
BOOL q4_sparse_attn_encode(Q4SparseAttention *attn, Q4SparseAttentionCache *cache,
                           id<MTLCommandBuffer> command, q4_u32 first_token, q4_u32 tokens,
                           id<MTLBuffer> input, NSUInteger input_offset,
                           id<MTLBuffer> output, NSUInteger output_offset,
                           id<MTLBuffer> indices, NSUInteger indices_offset, NSError **error);

/* Same append and transaction rules as above. The encoder must belong to
 * command; the caller owns its lifetime and any input/output barriers
 * with neighboring work. This function never ends the encoder. */
BOOL q4_sparse_attn_encode_in_encoder(Q4SparseAttention *attn, Q4SparseAttentionCache *cache,
                                      id<MTLCommandBuffer> command, id<MTLComputeCommandEncoder> encoder,
                                      q4_u32 first_token, q4_u32 tokens,
                                      id<MTLBuffer> input, NSUInteger input_offset,
                                      id<MTLBuffer> output, NSUInteger output_offset,
                                      id<MTLBuffer> indices, NSUInteger indices_offset, NSError **error);
/* Same as encode_in_encoder, substituting a shared transient scratch buffer sized
 * for larger canonical prefill sub-tiles (not permitted during active speculation). */
BOOL q4_sparse_attn_encode_with_scratch(Q4SparseAttention *attn, Q4SparseAttentionCache *cache,
                                        Q4SparseAttentionScratch *scratch,
                                        id<MTLCommandBuffer> command, id<MTLComputeCommandEncoder> encoder,
                                        q4_u32 first_token, q4_u32 tokens,
                                        id<MTLBuffer> input, NSUInteger input_offset,
                                        id<MTLBuffer> output, NSUInteger output_offset, NSError **error);
@class Q4DenseAffine;
/* Same as encode_with_scratch for wide prefill tiles: the q/gate and output projections run as GEMMs
 * through dense, so their sums are reassociated. Opens and closes its own encoders; the caller has none
 * open on command. */
BOOL q4_sparse_attn_encode_wide(Q4SparseAttention *attn, Q4SparseAttentionCache *cache,
                                Q4SparseAttentionScratch *scratch, Q4DenseAffine *dense,
                                id<MTLCommandBuffer> command, q4_u32 first_token, q4_u32 tokens,
                                id<MTLBuffer> input, NSUInteger input_offset,
                                id<MTLBuffer> output, NSUInteger output_offset, NSError **error);

enum { Q4_SPARSE_ATTN_SPECULATION_MAX = 8 };

/* Begin one speculative branch at the current prefix, reserving max_tokens
 * appends (possibly across several encode calls). Encode the snapshot before
 * the appends, on the same ordered queue. The caller drains the speculative
 * GPU work before resolving the branch:
 *   - commit accepts every appended token and enqueues no work;
 *   - rollback enqueues restoration and rewinds the cursor. Replay any
 *     accepted prefix after that encoder, at the original cursor.
 * Neither operation synchronizes. A new sequence (first_token=0 after a
 * nonempty append) abandons pending speculation. As with ordinary appends,
 * a failed/discarded command requires restarting rather than replay. */
BOOL q4_sparse_attn_speculation_begin(Q4SparseAttentionCache *cache, id<MTLCommandBuffer> command,
                                      q4_u32 max_tokens, NSError **error);
BOOL q4_sparse_attn_speculation_rollback(Q4SparseAttentionCache *cache, id<MTLCommandBuffer> command,
                                         NSError **error);
void q4_sparse_attn_rewind_unexecuted(Q4SparseAttentionCache *cache, q4_u32 first_token);
BOOL q4_sparse_attn_speculation_commit(Q4SparseAttentionCache *cache, NSError **error);

/* Prefix selection requires one append of exactly width on the begin
 * command's ordered queue. Both commands must retain references and complete
 * before restore. Restore keeps 0 < keep < width appends without replay:
 * only rolling index-tail rows are copied, and KV/pool suffixes become
 * invisible until overwritten. Zero/full acceptance use rollback/commit. */
BOOL q4_sparse_attn_speculation_begin_prefix(Q4SparseAttentionCache *cache, id<MTLCommandBuffer> command,
                                             q4_u32 width, NSError **error);
BOOL q4_sparse_attn_speculation_restore_prefix(Q4SparseAttentionCache *cache, id<MTLCommandBuffer> command,
                                               q4_u32 keep, NSError **error);

/* Session prefix checkpoint (no active speculation). K/V rows and completed index pools below the
 * cache position are append-only, so a prefix needs only the rolling index-tail rows of its partial
 * block: at most q4_sparse_attn_session_bytes, written at the buffer offset by save, which reports the
 * position. Restore needs a position in (0, current position]; it encodes the tail copy and makes the
 * cache continue from that position. Both encode blits on an unenqueued command and never wait. */
NSUInteger q4_sparse_attn_session_bytes(Q4SparseAttention *attn);
BOOL q4_sparse_attn_session_save(Q4SparseAttentionCache *cache, id<MTLCommandBuffer> command,
                                 id<MTLBuffer> buffer, NSUInteger offset, q4_u32 *position, NSError **error);
BOOL q4_sparse_attn_session_restore(Q4SparseAttentionCache *cache, id<MTLCommandBuffer> command,
                                    id<MTLBuffer> buffer, NSUInteger offset, q4_u32 position, NSError **error);
/* Session checkpoint at an interior position of one append. While armed on the calling thread, each sparse encode
 * also writes the rolling index tail of position first_token + keep (1 <= keep <= tokens of that encode) to buffer at
 * offset, in the q4_sparse_attn_session_save layout, so q4_sparse_attn_session_restore can return to that position.
 * The append's math, dispatch geometry and cursor are unchanged: K/V rows and completed pools below the position are
 * written in place as usual. Arm immediately before the matching encode and disarm with (nil, 0, 0) immediately
 * after it; the scope is not retained, so the buffer must outlive the arming. The buffer needs offset % 4 == 0 and
 * q4_sparse_attn_session_bytes past offset; an encode rejects an armed capture that does not fit it, the append,
 * or an active speculation. */
void q4_sparse_attn_set_session_capture(id<MTLBuffer> buffer, NSUInteger offset, uint32_t keep);

#ifdef __cplusplus
}
#endif

#endif /* !__METAL_VERSION__ */
#endif
