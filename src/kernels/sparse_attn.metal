#include <metal_stdlib>
using namespace metal;
#include "sparse_attn.h"

static inline float qsa_scale(device const q4_bf16_bits *w, uint j) {
    return 1.0f + as_type<float>(uint(w[j]) << 16);
}

static inline float2 qsa_rope(float x, float y, uint position, float inv_freq) {
    const float theta = float(position) * inv_freq;
    const float c = cos(theta), s = sin(theta);
    return float2(x * c - y * s, y * c + x * s);
}

// Position of (head, row t) among the stacked rows of a dense-attention pack (see qsa_dense_pack).
static inline uint qsa_pack_row(constant qsa_dense_pack &p, uint head, uint t) {
    const uint s = t / p.sub_rows, r = t - s * p.sub_rows;
    const uint rows_s = min(p.sub_rows, p.rows - s * p.sub_rows);
    return (head / QSA_GQA_HEADS) * QSA_GQA_HEADS * p.rows + s * p.sub_rows * QSA_GQA_HEADS +
           (head % QSA_GQA_HEADS) * rows_s + r;
}

// HF RMSNorm (76–96) and partial rotary (1219–1265). Q head stride skips its gate. `copy`, when set, receives the
// finished head as well.
static inline void qsa_norm_rope_head(device float *x, device float *copy, device const q4_bf16_bits *w,
                                      device const float *freq, constant q4_sparse_attn_config &c, uint dim,
                                      uint position, uint lane) {
    float ss = 0.0f;
    for (uint j = lane; j < dim; j += 32) ss = fma(x[j], x[j], ss);
    const float inv = rsqrt(simd_sum(ss) / float(dim) + c.rms_epsilon);
    const uint half_dims = c.rope_dims / 2;
    for (uint j = lane; j < half_dims; j += 32) {
        const uint other = j + half_dims;
        const float2 r = qsa_rope(x[j] * inv * qsa_scale(w, j),
                                  x[other] * inv * qsa_scale(w, other), position, freq[j]);
        x[j] = r.x;
        x[other] = r.y;
        if (copy) {
            copy[j] = r.x;
            copy[other] = r.y;
        }
    }
    for (uint j = c.rope_dims + lane; j < dim; j += 32) {
        const float v = x[j] * inv * qsa_scale(w, j);
        x[j] = v;
        if (copy) copy[j] = v;
    }
}

kernel void qsa_norm_rope(device float *data [[buffer(0)]],
                          device const q4_bf16_bits *w [[buffer(1)]],
                          device const float *freq [[buffer(2)]],
                          constant q4_sparse_attn_config &c [[buffer(3)]],
                          constant qsa_norm_layout &l [[buffer(4)]],
                          uint2 cell [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    qsa_norm_rope_head(data + (size_t(cell.y) * l.heads + cell.x) * l.stride, nullptr, w, freq, c, l.dim,
                       l.first + cell.y, lane);
}

// qsa_norm_rope on the query heads of a wide tile that also stores each finished head, for rows below pack.rows, in
// `packed` at its qsa_dense_pack position (dim == head_dim).
kernel void qsa_norm_rope_pack(device float *data [[buffer(0)]],
                               device const q4_bf16_bits *w [[buffer(1)]],
                               device const float *freq [[buffer(2)]],
                               constant q4_sparse_attn_config &c [[buffer(3)]],
                               constant qsa_norm_layout &l [[buffer(4)]],
                               device float *packed [[buffer(5)]],
                               constant qsa_dense_pack &pack [[buffer(6)]],
                               uint2 cell [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    device float *copy = cell.y < pack.rows ? packed + size_t(qsa_pack_row(pack, cell.x, cell.y)) * l.dim : nullptr;
    qsa_norm_rope_head(data + (size_t(cell.y) * l.heads + cell.x) * l.stride, copy, w, freq, c, l.dim,
                       l.first + cell.y, lane);
}

// Raw K -> block mean -> RMSNorm -> RoPE at the first token; only newly
// completed blocks are written (HF 1321–1337; qwen4exp.cpp 839–871).
kernel void qsa_pool(device const float *raw [[buffer(0)]],
                     device const float *tail [[buffer(1)]],
                     device float *pooled [[buffer(2)]],
                     device const q4_bf16_bits *w [[buffer(3)]],
                     device const float *freq [[buffer(4)]],
                     constant q4_sparse_attn_config &c [[buffer(5)]],
                     constant qsa_batch &b [[buffer(6)]],
                     threadgroup float *row [[threadgroup(0)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint block = b.first / c.compress_ratio + group;
    const uint start = block * c.compress_ratio;
    float ss = 0.0f;
    for (uint j = lane; j < c.index_dim; j += 32) {
        float sum = 0.0f;
        for (uint m = 0; m < c.compress_ratio; ++m) {
            const uint t = start + m;
            sum += t < b.first ? tail[size_t(m) * c.index_dim + j] : raw[size_t(t - b.first) * c.index_dim + j];
        }
        const float mean = sum / float(c.compress_ratio);
        row[j] = mean;
        ss = fma(mean, mean, ss);
    }
    const float inv = rsqrt(simd_sum(ss) / float(c.index_dim) + c.rms_epsilon);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device float *out = pooled + size_t(block) * c.index_dim;
    const uint half_dims = c.rope_dims / 2;
    for (uint j = lane; j < half_dims; j += 32) {
        const uint other = j + half_dims;
        const float2 r = qsa_rope(row[j] * inv * qsa_scale(w, j),
                                  row[other] * inv * qsa_scale(w, other), start, freq[j]);
        out[j] = r.x;
        out[other] = r.y;
    }
    for (uint j = c.rope_dims + lane; j < c.index_dim; j += 32) out[j] = row[j] * inv * qsa_scale(w, j);
}

kernel void qsa_save_tail(device const float *raw [[buffer(0)]],
                          device float *tail [[buffer(1)]],
                          constant q4_sparse_attn_config &c [[buffer(2)]],
                          constant qsa_batch &b [[buffer(3)]],
                          uint2 cell [[thread_position_in_grid]]) {
    const uint end = b.first + b.tokens;
    const uint block_start = end - end % c.compress_ratio;
    const uint t = max(block_start, b.first) + cell.y;
    const uint j = cell.x;
    if (j >= c.index_dim) return;
    tail[size_t(t - block_start) * c.index_dim + j] = raw[size_t(t - b.first) * c.index_dim + j];
}

// The rolling tail of position first + keep inside this append: rows of its partial block from before the append come
// from the old tail (read before qsa_save_tail overwrites it), the rest from this append's raw index keys.
kernel void qsa_capture_tail(device const float *raw [[buffer(0)]],
                             device const float *tail [[buffer(1)]],
                             device float *saved [[buffer(2)]],
                             constant q4_sparse_attn_config &c [[buffer(3)]],
                             constant qsa_batch &b [[buffer(4)]],
                             constant uint &position [[buffer(5)]],
                             uint2 cell [[thread_position_in_grid]]) {
    const uint j = cell.x, m = cell.y;
    if (j >= c.index_dim) return;
    const uint t = position - position % c.compress_ratio + m;
    saved[size_t(m) * c.index_dim + j] =
        t < b.first ? tail[size_t(m) * c.index_dim + j] : raw[size_t(t - b.first) * c.index_dim + j];
}

// Rectify each head's dot product before summing, with a single shared index K.
kernel void qsa_score(device const float *q [[buffer(0)]],
                      device const float *pooled [[buffer(1)]],
                      device float *scores [[buffer(2)]],
                      constant q4_sparse_attn_config &c [[buffer(3)]],
                      constant qsa_batch &b [[buffer(4)]],
                      uint2 cell [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint prefix = b.first + b.dense_rows + cell.y + 1;
    if (cell.x >= prefix / c.compress_ratio) return; // future/partial blocks never enter top-k
    device const float *query = q + size_t(cell.y) * c.index_heads * c.index_dim;
    device const float *key = pooled + size_t(cell.x) * c.index_dim;
    float score = 0.0f;
    for (uint h = 0; h < c.index_heads; ++h) {
        float dot = 0.0f;
        for (uint j = lane; j < c.index_dim; j += 32)
            dot = fma(query[size_t(h) * c.index_dim + j], key[j], dot);
        score += max(simd_sum(dot), 0.0f);
    }
    if (lane == 0) scores[size_t(cell.y) * b.score_stride + cell.x] = score * rsqrt(float(c.index_dim));
}

static inline bool qsa_better(device const float *scores, uint a, uint b) {
    return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
}

// The heap root is the weakest selected block, so one scan suffices. Sort
// just the retained IDs at the end, not the full candidate set.
static inline void qsa_sift(device uint *heap, device const float *scores, uint root, uint n) {
    const uint id = heap[root];
    for (uint child = 2 * root + 1; child < n; child = 2 * root + 1) {
        if (child + 1 < n && qsa_better(scores, heap[child], heap[child + 1])) ++child;
        if (!qsa_better(scores, id, heap[child])) break;
        heap[root] = heap[child];
        root = child;
    }
    heap[root] = id;
}

static inline bool qsa_better_val(float sa, uint a, float sb, uint b) {
    return sa > sb || (sa == sb && a < b);
}

static inline void qsa_sift_tg(threadgroup uint *heap_id, threadgroup float *heap_sc, uint root, uint n) {
    const uint id = heap_id[root];
    const float sc = heap_sc[root];
    for (uint child = 2 * root + 1; child < n; child = 2 * root + 1) {
        if (child + 1 < n && qsa_better_val(heap_sc[child], heap_id[child], heap_sc[child + 1], heap_id[child + 1]))
            ++child;
        if (!qsa_better_val(sc, id, heap_sc[child], heap_id[child])) break;
        heap_id[root] = heap_id[child];
        heap_sc[root] = heap_sc[child];
        root = child;
    }
    heap_id[root] = id;
    heap_sc[root] = sc;
}

kernel void qsa_topk(device const float *scores [[buffer(0)]],
                     device uint *selected [[buffer(1)]],
                     constant q4_sparse_attn_config &c [[buffer(2)]],
                     constant qsa_batch &b [[buffer(3)]],
                     uint t [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint kBitonicMax = 1024u;
    constexpr uint kThreads = 256u;
    threadgroup uint tg_id[kBitonicMax];
    threadgroup float tg_sc[kBitonicMax];
    const uint n = c.token_budget / c.compress_ratio;
    const uint complete = (b.first + b.dense_rows + t + 1) / c.compress_ratio;
    device const float *row = scores + size_t(t) * b.score_stride;
    device uint *out = selected + size_t(t) * n;
    if (complete <= kBitonicMax) {
        uint p = 1u;
        while (p < complete) p <<= 1;
        for (uint i = tid; i < p; i += kThreads) {
            tg_id[i] = i < complete ? i : 0xffffffffu;
            tg_sc[i] = i < complete ? row[i] : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 2u; k <= p; k <<= 1) {
            for (uint j = k >> 1; j > 0u; j >>= 1) {
                for (uint pair = tid; pair < (p >> 1); pair += kThreads) {
                    const uint low = pair & (j - 1u);
                    const uint i = ((pair - low) << 1) | low;
                    const uint ixj = i | j;
                    const bool desc = (i & k) == 0u;
                    const bool a_better = qsa_better_val(tg_sc[i], tg_id[i], tg_sc[ixj], tg_id[ixj]);
                    if (desc ? !a_better : a_better) {
                        const uint ti = tg_id[i]; const float ts = tg_sc[i];
                        tg_id[i] = tg_id[ixj]; tg_sc[i] = tg_sc[ixj];
                        tg_id[ixj] = ti; tg_sc[ixj] = ts;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint i = tid; i < n; i += kThreads) out[i] = tg_id[i];
        return;
    }
    if (n <= kBitonicMax) {
        for (uint i = tid; i < n; i += kThreads) {
            tg_id[i] = i;
            tg_sc[i] = row[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            for (uint i = n / 2; i > 0; --i) qsa_sift_tg(tg_id, tg_sc, i - 1, n);
            for (uint i = n; i < complete; ++i) {
                const float sc = row[i];
                if (qsa_better_val(sc, i, tg_sc[0], tg_id[0])) {
                    tg_id[0] = i;
                    tg_sc[0] = sc;
                    qsa_sift_tg(tg_id, tg_sc, 0, n);
                }
            }
            for (uint i = n - 1; i > 0; --i) {
                const uint wid = tg_id[0];
                const float wsc = tg_sc[0];
                tg_id[0] = tg_id[i];
                tg_sc[0] = tg_sc[i];
                tg_id[i] = wid;
                tg_sc[i] = wsc;
                qsa_sift_tg(tg_id, tg_sc, 0, i);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n; i += kThreads) out[i] = tg_id[i];
        return;
    }
    if (tid != 0) return;
    for (uint i = 0; i < n; ++i) out[i] = i;
    for (uint i = n / 2; i > 0; --i) qsa_sift(out, row, i - 1, n);
    for (uint i = n; i < complete; ++i) {
        if (qsa_better(row, i, out[0])) {
            out[0] = i;
            qsa_sift(out, row, 0, n);
        }
    }
    for (uint i = n - 1; i > 0; --i) {
        const uint worst = out[0];
        out[0] = out[i];
        out[i] = worst;
        qsa_sift(out, row, 0, i);
    }
}

struct qsa_attention_span {
    device const uint *selected;
    uint first_tail, keep, count;
};

static inline qsa_attention_span qsa_span(device const uint *selected, constant q4_sparse_attn_config &c,
                                          constant qsa_batch &b, uint t) {
    const uint prefix = b.first + t + 1;
    if (t < b.dense_rows) return {nullptr, 0, 0, prefix};
    const uint tail = prefix % c.compress_ratio;
    const uint block_budget = c.token_budget / c.compress_ratio;
    const uint keep = block_budget * c.compress_ratio;
    return {selected + size_t(t - b.dense_rows) * block_budget, prefix - tail, keep, keep + tail};
}

static inline uint qsa_token(qsa_attention_span span, uint i, uint ratio) {
    if (!span.selected) return i;
    return i < span.keep ? span.selected[i / ratio] * ratio + i % ratio : span.first_tail + i - span.keep;
}

// Both paths use the same lane reduction and sequential FP32 online softmax.
template <typename K, typename V>
static inline void qsa_accumulate(device const float *q, K k, V v, uint dim, uint lane, float scale,
                                  thread float &peak, thread float &denom, thread float *acc) {
    float dot = 0.0f;
    for (uint j = lane; j < dim; j += 32) dot = fma(q[j], k[j], dot);
    const float logit = simd_sum(dot) * scale;
    const float next_peak = max(peak, logit);
    const float keep_scale = exp(peak - next_peak), prob = exp(logit - next_peak);
    denom = fma(keep_scale, denom, prob);
    for (uint j = lane; j < dim; j += 32)
        acc[j / 32] = fma(prob, v[j], keep_scale * acc[j / 32]);
    peak = next_peak;
}

static inline void qsa_gate_store(device const float *q, device float *out, uint dim, uint lane,
                                  float denom, thread const float *acc) {
    for (uint j = lane; j < dim; j += 32) {
        const float gate = 1.0f / (1.0f + exp(-q[dim + j]));
        out[j] = (acc[j / 32] / denom) * gate;
    }
}

// Gather only selected KV rows. Dense-prefix rows are exactly the case in
// which every completed block and the unfinished tail fit the causal budget.
kernel void qsa_attend(device const float *q_gate [[buffer(0)]],
                       device const float *k [[buffer(1)]],
                       device const float *v [[buffer(2)]],
                       device const uint *selected [[buffer(3)]],
                       device float *gated [[buffer(4)]],
                       constant q4_sparse_attn_config &c [[buffer(5)]],
                       constant qsa_batch &b [[buffer(6)]],
                       uint2 cell [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint t = cell.y, h = cell.x;
    const uint kv_head = h / (c.query_heads / c.kv_heads);
    const qsa_attention_span span = qsa_span(selected, c, b, t);
    const size_t q_row = (size_t(t) * c.query_heads + h) * c.head_dim;
    device const float *q = q_gate + q_row * 2;
    const float scale = rsqrt(float(c.head_dim));
    float peak = -INFINITY, denom = 0.0f;
    float acc[8] = {}; // one lane owns every 32nd element, head_dim <= 256
    for (uint i = 0; i < span.count; ++i) {
        const uint token = qsa_token(span, i, c.compress_ratio);
        const size_t kv_row = (size_t(token) * c.kv_heads + kv_head) * c.head_dim;
        qsa_accumulate(q, k + kv_row, v + kv_row, c.head_dim, lane, scale, peak, denom, acc);
    }
    qsa_gate_store(q, gated + q_row, c.head_dim, lane, denom, acc);
}

// One threadgroup per (real KV head, query row), one SIMD group per Q head.
// Each SIMD group loads a different token into shared memory. All eight heads
// then consume the tile in the original chronological or selected-block order.
kernel void qsa_attend_gqa(device const float *q_gate [[buffer(0)]],
                           device const float *k [[buffer(1)]],
                           device const float *v [[buffer(2)]],
                           device const uint *selected [[buffer(3)]],
                           device float *gated [[buffer(4)]],
                           constant q4_sparse_attn_config &c [[buffer(5)]],
                           constant qsa_batch &b [[buffer(6)]],
                           threadgroup float *tile_k [[threadgroup(0)]],
                           uint2 cell [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint t = cell.y, kv_head = cell.x;
    const uint h = kv_head * QSA_GQA_HEADS + simd;
    const uint dim = c.head_dim;
    const qsa_attention_span span = qsa_span(selected, c, b, t);
    const size_t q_row = (size_t(t) * c.query_heads + h) * dim;
    device const float *q = q_gate + q_row * 2;
    threadgroup float *tile_v = tile_k + QSA_GQA_TILE_TOKENS * dim;
    const float scale = rsqrt(float(dim));
    float peak = -INFINITY, denom = 0.0f;
    float acc[8] = {};
    for (uint first = 0; first < span.count; first += QSA_GQA_TILE_TOKENS) {
        const uint live = min(uint(QSA_GQA_TILE_TOKENS), span.count - first);
        if (simd < live) {
            const uint token = qsa_token(span, first + simd, c.compress_ratio);
            const size_t kv_row = (size_t(token) * c.kv_heads + kv_head) * dim;
            for (uint j = lane; j < dim; j += 32) {
                tile_k[simd * dim + j] = k[kv_row + j];
                tile_v[simd * dim + j] = v[kv_row + j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < live; ++i)
            qsa_accumulate(q, tile_k + i * dim, tile_v + i * dim, dim, lane, scale, peak, denom, acc);
        if (first + live < span.count)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    qsa_gate_store(q, gated + q_row, dim, lane, denom, acc);
}

// Fast Split-KV FlashDecoding for Qwen4 head_dim == 256: 8 SIMD-groups (256 threads)
// per (query_head, token) split KV positions strided by 8. Q and online-softmax
// accumulators stay in float4 registers (zero stack spill), with coalesced 128-bit
// K/V loads and exact FP32 cross-SIMD merge + sigmoid output gate. Batch-size
// independent so any token produces bitwise-identical output at B=1..512.
kernel void qsa_attend_d256(device const float *q_gate [[buffer(0)]],
                            device const float *k [[buffer(1)]],
                            device const float *v [[buffer(2)]],
                            device const uint *selected [[buffer(3)]],
                            device float *gated [[buffer(4)]],
                            constant q4_sparse_attn_config &c [[buffer(5)]],
                            constant qsa_batch &b [[buffer(6)]],
                            uint2 cell [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kSimds = 8u;
    constexpr uint kDim = 256u;
    threadgroup float tm[kSimds], tl[kSimds], tacc[kSimds][kDim];
    const uint t = b.row_begin + cell.y, h = cell.x;
    const uint kv_head = h / (c.query_heads / c.kv_heads);
    const qsa_attention_span span = qsa_span(selected, c, b, t);
    const size_t q_row = (size_t(t) * c.query_heads + h) * kDim;
    device const float *q = q_gate + q_row * 2;
    const uint d0 = lane * 4u, d1 = 128u + lane * 4u;
    const float4 q0 = *reinterpret_cast<device const float4 *>(q + d0);
    const float4 q1 = *reinterpret_cast<device const float4 *>(q + d1);
    const float scale = 0.0625f; // rsqrt(256.0f) exact
    float peak = -INFINITY, denom = 0.0f;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    for (uint i = sg; i < span.count; i += kSimds) {
        const uint token = qsa_token(span, i, c.compress_ratio);
        const size_t kv_row = (size_t(token) * c.kv_heads + kv_head) * kDim;
        const float4 k0 = *reinterpret_cast<device const float4 *>(k + kv_row + d0);
        const float4 k1 = *reinterpret_cast<device const float4 *>(k + kv_row + d1);
        const float4 v0 = *reinterpret_cast<device const float4 *>(v + kv_row + d0);
        const float4 v1 = *reinterpret_cast<device const float4 *>(v + kv_row + d1);
        const float logit = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
        const float next_peak = max(peak, logit);
        const float keep_scale = exp(peak - next_peak), prob = exp(logit - next_peak);
        denom = fma(keep_scale, denom, prob);
        acc0 = fma(prob, v0, keep_scale * acc0);
        acc1 = fma(prob, v1, keep_scale * acc1);
        peak = next_peak;
    }
    if (lane == 0) {
        tm[sg] = peak;
        tl[sg] = denom;
    }
    *reinterpret_cast<threadgroup float4 *>(tacc[sg] + d0) = acc0;
    *reinterpret_cast<threadgroup float4 *>(tacc[sg] + d1) = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = -INFINITY;
    #pragma unroll
    for (uint s = 0; s < kSimds; ++s) gm = max(gm, tm[s]);
    float num = 0.0f, den = 0.0f;
    #pragma unroll
    for (uint s = 0; s < kSimds; ++s) {
        if (tl[s] <= 0.0f) continue;
        const float wgt = exp(tm[s] - gm);
        num = fma(wgt, tacc[s][tid], num);
        den = fma(wgt, tl[s], den);
    }
    const float gate = 1.0f / (1.0f + exp(-q[kDim + tid]));
    gated[q_row + tid] = (num / den) * gate;
}

// Rows of wide prefill tiles attend through stacked GEMMs per KV head and run of rows. S = Q K^T is written to
// `scores` as [head][row][stride] over every key up to the end of the run; this kernel turns each row into the
// softmax of S / sqrt(head_dim) in place, one threadgroup per (row, head); geometry.z is the tile row of the run's
// first row. A dense row (t < b.dense_rows) sees every earlier key; a sparse row sees only the keys of its selected
// blocks plus the unfinished tail, and every other key gets probability zero. Needs
// stride <= 3072, head_dim == 256 and compress_ratio == 4 (one float4 of keys per block).
kernel void qsa_dense_softmax(device float *scores [[buffer(0)]],
                              constant qsa_batch &b [[buffer(1)]],
                              constant uint3 &geometry [[buffer(2)]],
                              device const uint *selected [[buffer(3)]],
                              constant q4_sparse_attn_config &c [[buffer(4)]],
                              uint2 cell [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kThreads = 256u, kSimds = 8u, kVec = 3u, kSetWords = 24u;
    threadgroup float red[kSimds];
    threadgroup atomic_uint chosen[kSetWords];
    const uint h = cell.y, stride = geometry.x, rows = geometry.y, t = cell.x + geometry.z;
    device float4 *row = reinterpret_cast<device float4 *>(scores + (size_t(h) * rows + cell.x) * stride);
    const uint visible = b.first + t + 1u, vec = stride / 4u, complete = visible / 4u;
    const bool sparse = t >= b.dense_rows;
    if (sparse) {
        const uint budget = c.token_budget / c.compress_ratio;
        device const uint *blocks = selected + size_t(t - b.dense_rows) * budget;
        if (tid < kSetWords) atomic_store_explicit(&chosen[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < budget; i += kThreads) {
            const uint block = blocks[i];
            atomic_fetch_or_explicit(&chosen[block >> 5], 1u << (block & 31u), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float4 x[kVec];
    float peak = -INFINITY;
    #pragma unroll
    for (uint i = 0; i < kVec; ++i) {
        const uint idx = i * kThreads + tid;
        float4 s = float4(-INFINITY);
        if (idx < vec) {
            const float4 raw = row[idx];
            const uint key = idx * 4u;
            const bool skip = sparse && idx < complete &&
                              !((atomic_load_explicit(&chosen[idx >> 5], memory_order_relaxed) >> (idx & 31u)) & 1u);
            if (!skip)
                s = float4(key + 0u < visible ? raw.x * 0.0625f : -INFINITY, key + 1u < visible ? raw.y * 0.0625f : -INFINITY,
                           key + 2u < visible ? raw.z * 0.0625f : -INFINITY, key + 3u < visible ? raw.w * 0.0625f : -INFINITY);
        }
        x[i] = s;
        peak = max(peak, max(max(s.x, s.y), max(s.z, s.w)));
    }
    peak = simd_max(peak);
    if (lane == 0) red[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = red[0];
    #pragma unroll
    for (uint s = 1; s < kSimds; ++s) peak = max(peak, red[s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    #pragma unroll
    for (uint i = 0; i < kVec; ++i) {
        x[i] = exp(x[i] - peak);
        sum += (x[i].x + x[i].y) + (x[i].z + x[i].w);
    }
    sum = simd_sum(sum);
    if (lane == 0) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = red[0];
    #pragma unroll
    for (uint s = 1; s < kSimds; ++s) sum += red[s];
    const float inv = 1.0f / sum;
    #pragma unroll
    for (uint i = 0; i < kVec; ++i) {
        const uint idx = i * kThreads + tid;
        if (idx < vec) row[idx] = x[i] * inv;
    }
}

// gated[t][h][:] = packed[t][h][:] * sigmoid(q_gate[t][h][head_dim:]) for the GEMM-attended rows; `packed` holds the
// products P V at their qsa_dense_pack positions.
kernel void qsa_dense_gate(device float *gated [[buffer(0)]],
                           device const float *q_gate [[buffer(1)]],
                           constant q4_sparse_attn_config &c [[buffer(2)]],
                           device const float *packed [[buffer(3)]],
                           constant qsa_dense_pack &pack [[buffer(4)]],
                           uint3 gid [[thread_position_in_grid]]) {
    const uint e = gid.x * 4u, h = gid.y, t = gid.z;
    if (e >= c.head_dim) return;
    const size_t row = size_t(t) * c.query_heads + h;
    const float4 g = *reinterpret_cast<device const float4 *>(q_gate + row * 2u * c.head_dim + c.head_dim + e);
    const float4 o = *reinterpret_cast<device const float4 *>(packed + size_t(qsa_pack_row(pack, h, t)) * c.head_dim + e);
    *reinterpret_cast<device float4 *>(gated + row * c.head_dim + e) = o * (1.0f / (1.0f + exp(-g)));
}

kernel void qsa_indices(device const uint *selected [[buffer(0)]],
                        device int *indices [[buffer(1)]],
                        constant q4_sparse_attn_config &c [[buffer(2)]],
                        constant qsa_batch &b [[buffer(3)]],
                        uint2 cell [[thread_position_in_grid]]) {
    const uint slot = cell.x, t = cell.y;
    if (slot >= c.token_budget + c.compress_ratio - 1) return;
    const uint prefix = b.first + t + 1;
    const uint complete = prefix / c.compress_ratio;
    const uint block_budget = c.token_budget / c.compress_ratio;
    int token = -1;
    if (slot < min(complete, block_budget) * c.compress_ratio) {
        const uint group_slot = slot / c.compress_ratio;
        const uint group = t < b.dense_rows ? group_slot : selected[size_t(t - b.dense_rows) * block_budget + group_slot];
        token = int(group * c.compress_ratio + slot % c.compress_ratio);
    } else if (slot >= c.token_budget && slot - c.token_budget < prefix % c.compress_ratio) {
        token = int(complete * c.compress_ratio + slot - c.token_budget);
    }
    indices[size_t(t) * (c.token_budget + c.compress_ratio - 1) + slot] = token;
}
