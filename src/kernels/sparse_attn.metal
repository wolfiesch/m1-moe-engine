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

// HF RMSNorm (76–96) and partial rotary (1219–1265). Q head stride skips its gate.
kernel void qsa_norm_rope(device float *data [[buffer(0)]],
                          device const q4_bf16_bits *w [[buffer(1)]],
                          device const float *freq [[buffer(2)]],
                          constant q4_sparse_attn_config &c [[buffer(3)]],
                          constant qsa_norm_layout &l [[buffer(4)]],
                          uint2 cell [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    device float *x = data + (size_t(cell.y) * l.heads + cell.x) * l.stride;
    float ss = 0.0f;
    for (uint j = lane; j < l.dim; j += 32) ss = fma(x[j], x[j], ss);
    const float inv = rsqrt(simd_sum(ss) / float(l.dim) + c.rms_epsilon);
    const uint half_dims = c.rope_dims / 2;
    for (uint j = lane; j < half_dims; j += 32) {
        const uint other = j + half_dims;
        const float2 r = qsa_rope(x[j] * inv * qsa_scale(w, j),
                                  x[other] * inv * qsa_scale(w, other), l.first + cell.y, freq[j]);
        x[j] = r.x;
        x[other] = r.y;
    }
    for (uint j = c.rope_dims + lane; j < l.dim; j += 32) x[j] = x[j] * inv * qsa_scale(w, j);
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
    tail[size_t(t - block_start) * c.index_dim + j] = raw[size_t(t - b.first) * c.index_dim + j];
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

kernel void qsa_topk(device const float *scores [[buffer(0)]],
                     device uint *selected [[buffer(1)]],
                     constant q4_sparse_attn_config &c [[buffer(2)]],
                     constant qsa_batch &b [[buffer(3)]],
                     uint t [[thread_position_in_grid]]) {
    const uint n = c.token_budget / c.compress_ratio;
    const uint complete = (b.first + b.dense_rows + t + 1) / c.compress_ratio;
    device const float *row = scores + size_t(t) * b.score_stride;
    device uint *heap = selected + size_t(t) * n;
    for (uint i = 0; i < n; ++i) heap[i] = i;
    for (uint i = n / 2; i > 0; --i) qsa_sift(heap, row, i - 1, n);
    for (uint i = n; i < complete; ++i) {
        if (qsa_better(row, i, heap[0])) {
            heap[0] = i;
            qsa_sift(heap, row, 0, n);
        }
    }
    for (uint i = n - 1; i > 0; --i) {
        const uint worst = heap[0];
        heap[0] = heap[i];
        heap[i] = worst;
        qsa_sift(heap, row, 0, i);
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
    const uint prefix = b.first + t + 1;
    const uint tail = prefix % c.compress_ratio;
    const uint block_budget = c.token_budget / c.compress_ratio;
    const uint keep = block_budget * c.compress_ratio;
    const bool sparse = t >= b.dense_rows;
    const uint count = sparse ? keep + tail : prefix;
    const size_t q_row = (size_t(t) * c.query_heads + h) * c.head_dim;
    device const float *q = q_gate + q_row * 2;
    const float scale = rsqrt(float(c.head_dim));
    float peak = -INFINITY, denom = 0.0f;
    float acc[8] = {}; // one lane owns every 32nd element, head_dim <= 256
    for (uint i = 0; i < count; ++i) {
        uint token = i;
        if (sparse) {
            token = i < keep
                ? selected[size_t(t - b.dense_rows) * block_budget + i / c.compress_ratio] * c.compress_ratio + i % c.compress_ratio
                : prefix - tail + i - keep;
        }
        const size_t kv_row = (size_t(token) * c.kv_heads + kv_head) * c.head_dim;
        float dot = 0.0f;
        for (uint j = lane; j < c.head_dim; j += 32) dot = fma(q[j], k[kv_row + j], dot);
        const float logit = simd_sum(dot) * scale;
        const float next_peak = max(peak, logit);
        const float keep_scale = exp(peak - next_peak), prob = exp(logit - next_peak);
        denom = fma(keep_scale, denom, prob);
        for (uint j = lane; j < c.head_dim; j += 32)
            acc[j / 32] = fma(prob, v[kv_row + j], keep_scale * acc[j / 32]);
        peak = next_peak;
    }
    for (uint j = lane; j < c.head_dim; j += 32) {
        const float gate = 1.0f / (1.0f + exp(-q[c.head_dim + j]));
        gated[q_row + j] = (acc[j / 32] / denom) * gate;
    }
}

kernel void qsa_indices(device const uint *selected [[buffer(0)]],
                        device int *indices [[buffer(1)]],
                        constant q4_sparse_attn_config &c [[buffer(2)]],
                        constant qsa_batch &b [[buffer(3)]],
                        uint2 cell [[thread_position_in_grid]]) {
    const uint slot = cell.x, t = cell.y;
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
