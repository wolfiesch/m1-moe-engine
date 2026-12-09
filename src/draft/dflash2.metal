#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#include "../../include/q4_contract.h"

/* DFlash2 drafter kernels. FP32 activations and K/V rings; precise math (compile with
 * -fno-fast-math). Raw BF16 tensors use byte offsets into the draft buffer, also in packed
 * mode. Packed dense projections and the target lm_head run in affine.metal. */

constant constexpr uint kGroup = 256;
constant constexpr uint kSimds = kGroup / 32;
constant constexpr uint kHeadDim = 128;
constant constexpr uint kHalfDim = 64;
constant constexpr uint kConvGroup = 16;
constant constexpr uint kConvGroups = 128;
constant constexpr uint kTopK = 16;
constant constexpr uint kChunk = 2048; /* logits per top-k stage-1 group */
constant constexpr uint kPerThread = kChunk / kGroup;
constant constexpr uint kNone = 0xFFFFFFFFu;

static inline float bf16f(device const uchar *base, ulong offset, uint i) {
    const ushort bits = *reinterpret_cast<device const ushort *>(base + offset + 2ul * i);
    return as_type<float>(uint(bits) << 16);
}

static inline float group_sum(float v, threadgroup float *scratch, uint tid) {
    v = simd_sum(v);
    if ((tid & 31) == 0) scratch[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint s = 0; s < kSimds; ++s) total += scratch[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

/* ---------------------------------------------------------------- BF16 GEMV: y[m,n] = sum_k W[n,k] x[m,k] */

struct df2_gemv_args {
    ulong w_off;     /* byte offset of W [N,K] row-major BF16 */
    uint K, N, M;    /* K % 256 == 0, N % 16 == 0, M <= 8 */
    uint x_stride, y_stride;
    uint pad0, pad1;
};

static inline void unpack8(uint4 u, thread float *f) {
    f[0] = as_type<float>(u.x << 16); f[1] = as_type<float>(u.x & 0xffff0000u);
    f[2] = as_type<float>(u.y << 16); f[3] = as_type<float>(u.y & 0xffff0000u);
    f[4] = as_type<float>(u.z << 16); f[5] = as_type<float>(u.z & 0xffff0000u);
    f[6] = as_type<float>(u.w << 16); f[7] = as_type<float>(u.w & 0xffff0000u);
}

/* Four simdgroups per group, four output rows per simdgroup. */
kernel void df2_gemv(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                     device float *y [[buffer(2)]], constant df2_gemv_args &a [[buffer(3)]],
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint n0 = (tg * 4 + sg) * 4;
    if (n0 >= a.N) return;
    const uint kv = a.K / 8;
    device const uint4 *w0 = reinterpret_cast<device const uint4 *>(w + a.w_off + ulong(n0) * a.K * 2ul);
    float acc[4][8];
    for (uint r = 0; r < 4; ++r)
        for (uint m = 0; m < 8; ++m) acc[r][m] = 0.0f;
    for (uint k = lane; k < kv; k += 32) {
        float wv[4][8];
        for (uint r = 0; r < 4; ++r) unpack8(w0[ulong(r) * kv + k], wv[r]);
#pragma unroll
        for (uint m = 0; m < 8; ++m) {
            if (m >= a.M) continue;
            device const float4 *xp = reinterpret_cast<device const float4 *>(x + ulong(m) * a.x_stride + ulong(k) * 8);
            const float4 x0 = xp[0], x1 = xp[1];
            for (uint r = 0; r < 4; ++r) {
                float s = acc[r][m];
                s = fma(wv[r][0], x0.x, s); s = fma(wv[r][1], x0.y, s);
                s = fma(wv[r][2], x0.z, s); s = fma(wv[r][3], x0.w, s);
                s = fma(wv[r][4], x1.x, s); s = fma(wv[r][5], x1.y, s);
                s = fma(wv[r][6], x1.z, s); s = fma(wv[r][7], x1.w, s);
                acc[r][m] = s;
            }
        }
    }
    for (uint r = 0; r < 4; ++r)
        for (uint m = 0; m < 8; ++m) {
            const float total = simd_sum(acc[r][m]);
            if (lane == 0 && m < a.M) y[ulong(m) * a.y_stride + n0 + r] = total;
        }
}

/* ---------------------------------------------------------------- embedding gather (no norm, no scale) */

struct df2_embed_args {
    uint width, vocab, pad0, pad1;
};

/* out[t, :] = dequant(embedding[ids[t], :]). An id outside the table yields NaN. */
kernel void df2_embed(device const uchar *table [[buffer(0)]], constant q4_affine_view &v [[buffer(1)]],
                      device const uint *ids [[buffer(2)]], constant df2_embed_args &a [[buffer(3)]],
                      device float *out [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    const uint width = a.width, id = ids[t];
    device float *dst = out + ulong(t) * width;
    if (id >= a.vocab) {
        for (uint c = tid; c < width; c += kGroup) dst[c] = NAN;
        return;
    }
    const ulong groups = width / Q4_GROUP_SIZE;
    device const uchar *q = table + v.q.offset + ulong(id) * (width / 8) * v.bits;
    device const half *scale = reinterpret_cast<device const half *>(table + v.scale.offset) + ulong(id) * groups;
    device const half *bias = reinterpret_cast<device const half *>(table + v.bias.offset) + ulong(id) * groups;
    for (uint c = tid; c < width; c += kGroup) {
        const uint code = v.bits == 4 ? q4_nibble(q[c >> 1], c) : q[c];
        dst[c] = fma(float(code), float(scale[c / Q4_GROUP_SIZE]), float(bias[c / Q4_GROUP_SIZE]));
    }
}

/* ---------------------------------------------------------------- RMS norms: x * rsqrt(mean(x^2) + eps) * w */

struct df2_rms_args {
    ulong w_off;
    uint width, in_stride, out_stride;
    float eps;
    uint pad0, pad1, pad2;
};

/* One group per row. in == out is allowed (each thread rewrites only what it read). */
kernel void df2_rms_rows(device const float *in [[buffer(0)]], device const uchar *w [[buffer(1)]],
                         device float *out [[buffer(2)]], constant df2_rms_args &a [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[kSimds];
    device const float *src = in + ulong(row) * a.in_stride;
    float ss = 0;
    for (uint c = tid; c < a.width; c += kGroup) ss = fma(src[c], src[c], ss);
    const float r = 1.0f / sqrt(group_sum(ss, scratch, tid) / float(a.width) + a.eps);
    device float *dst = out + ulong(row) * a.out_stride;
    for (uint c = tid; c < a.width; c += kGroup) dst[c] = src[c] * r * bf16f(w, a.w_off, c);
}

struct df2_head_args {
    ulong w_off;     /* [128] BF16 per-head norm weight */
    uint rows, heads, in_stride, out_stride;
    uint ring_mod;   /* 0: out row = row; else out row = (ring_pos0 + row) % ring_mod */
    uint ring_pos0, tab_row0;
    float eps;
    uint pad0, pad1, pad2;
};

/* Per-head RMS * weight, then neox RoPE over (i, i + 64). One simdgroup per (row, head); in == out is
 * allowed when ring_mod == 0 and the strides agree. tab[(tab_row0 + row) * 64 + i] = (cos, sin). */
kernel void df2_head_norm_rope(device const float *in [[buffer(0)]], device const uchar *w [[buffer(1)]],
                               device const float2 *tab [[buffer(2)]], device float *out [[buffer(3)]],
                               constant df2_head_args &a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint idx = tg * 4 + sg;
    if (idx >= a.rows * a.heads) return;
    const uint row = idx / a.heads, head = idx % a.heads;
    device const float *src = in + ulong(row) * a.in_stride + head * kHeadDim;
    float x[4];
    float ss = 0;
    for (uint k = 0; k < 4; ++k) {
        x[k] = src[lane + 32 * k];
        ss = fma(x[k], x[k], ss);
    }
    const float r = 1.0f / sqrt(simd_sum(ss) / float(kHeadDim) + a.eps);
    for (uint k = 0; k < 4; ++k) x[k] = x[k] * r * bf16f(w, a.w_off, lane + 32 * k);
    const float2 c0 = tab[ulong(a.tab_row0 + row) * kHalfDim + lane];
    const float2 c1 = tab[ulong(a.tab_row0 + row) * kHalfDim + lane + 32];
    const float y0 = x[0] * c0.x - x[2] * c0.y, y2 = x[2] * c0.x + x[0] * c0.y;
    const float y1 = x[1] * c1.x - x[3] * c1.y, y3 = x[3] * c1.x + x[1] * c1.y;
    const uint orow = a.ring_mod ? (a.ring_pos0 + row) % a.ring_mod : row;
    device float *dst = out + ulong(orow) * a.out_stride + head * kHeadDim;
    dst[lane] = y0; dst[lane + 32] = y1; dst[lane + 64] = y2; dst[lane + 96] = y3;
}

struct df2_ring_args {
    uint rows, width, in_stride, out_stride, ring_mod, ring_pos0, pad0, pad1;
};

/* ring[(pos0 + r) % mod, :] = in[r, :] */
kernel void df2_ring_copy(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
                          constant df2_ring_args &a [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint r = gid / a.width, c = gid % a.width;
    if (r >= a.rows) return;
    out[ulong((a.ring_pos0 + r) % a.ring_mod) * a.out_stride + c] = in[ulong(r) * a.in_stride + c];
}

struct df2_gather_args {
    uint rows, width, row0, out_stride;
};

/* feats[r, slot * width + c] = tap[slot][row0 + r, c]; five tap buffers bound with their slice offsets. */
kernel void df2_gather_feats(device const float *t0 [[buffer(0)]], device const float *t1 [[buffer(1)]],
                             device const float *t2 [[buffer(2)]], device const float *t3 [[buffer(3)]],
                             device const float *t4 [[buffer(4)]], device float *out [[buffer(5)]],
                             constant df2_gather_args &a [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    const uint per = 5 * a.width;
    const uint r = gid / per, rem = gid % per;
    if (r >= a.rows) return;
    const uint slot = rem / a.width, c = rem % a.width;
    device const float *srcs[5] = {t0, t1, t2, t3, t4};
    out[ulong(r) * a.out_stride + rem] = srcs[slot][ulong(a.row0 + r) * a.width + c];
}

/* ---------------------------------------------------------------- dynamic grouped causal conv */

struct df2_conv_args {
    ulong base_off;     /* base_kernel [2 side][2 tap][width] BF16 */
    uint side, rows, width, x_stride, coef_stride, out_stride, pad0, pad1;
};

/* out[t, ch] = (base[s][0][ch] + coef[t, s, 0, g]) x[t, ch] + (t > 0) (base[s][1][ch] + coef[t, s, 1, g]) x[t-1, ch],
 * g = ch / 16, coef row layout [side][tap][group(128)]. out and x must differ. */
kernel void df2_conv_mix(device const float *x [[buffer(0)]], device const float *coef [[buffer(1)]],
                         device const uchar *w [[buffer(2)]], device float *out [[buffer(3)]],
                         constant df2_conv_args &a [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const uint t = gid / a.width, ch = gid % a.width;
    if (t >= a.rows) return;
    const uint g = ch / kConvGroup;
    const ulong b0 = a.base_off + ulong(a.side * 2 + 0) * a.width * 2ul;
    const ulong b1 = a.base_off + ulong(a.side * 2 + 1) * a.width * 2ul;
    device const float *c = coef + ulong(t) * a.coef_stride + a.side * 2 * kConvGroups;
    float y = (bf16f(w, b0, ch) + c[g]) * x[ulong(t) * a.x_stride + ch];
    if (t > 0) y += (bf16f(w, b1, ch) + c[kConvGroups + g]) * x[ulong(t - 1) * a.x_stride + ch];
    out[ulong(t) * a.out_stride + ch] = y;
}

/* ---------------------------------------------------------------- attention */

struct df2_attn_args {
    uint pos0;       /* position of block row 0 (= number of context positions before it) */
    uint ctx_start;  /* first position held */
    uint ring_mod;
    uint window;     /* key visible iff query_pos - key_pos < window */
    float scale;
    uint pad0, pad1, pad2;
};

/* One group per (query head, block row). Keys: context positions [max(ctx_start, qpos - window + 1), pos0)
 * from the ring, then block rows 0...r. GQA 16 q heads over 2 kv heads. Online softmax per simdgroup,
 * merged across the eight simdgroups. */
kernel void df2_attention(device const float *q [[buffer(0)]], device const float *kb [[buffer(1)]],
                          device const float *vb [[buffer(2)]], device const float *ring_k [[buffer(3)]],
                          device const float *ring_v [[buffer(4)]], device float *out [[buffer(5)]],
                          constant df2_attn_args &a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[kSimds], tl[kSimds], tacc[kSimds][kHeadDim];
    const uint h = tg.x, r = tg.y, kvh = h / 8;
    const uint qpos = a.pos0 + r;
    uint lo = qpos >= a.window - 1 ? qpos - (a.window - 1) : 0;
    lo = max(lo, a.ctx_start);
    const uint nctx = a.pos0 > lo ? a.pos0 - lo : 0;
    const uint total = nctx + r + 1;
    const float4 qv = *reinterpret_cast<device const float4 *>(q + ulong(r) * 2048 + h * kHeadDim + lane * 4);
    float m = -INFINITY, l = 0;
    float4 acc = float4(0.0f);
    for (uint i = sg; i < total; i += kSimds) {
        float4 kv, vv;
        if (i < nctx) {
            const ulong at = ulong((lo + i) % a.ring_mod) * 256 + kvh * kHeadDim + lane * 4;
            kv = *reinterpret_cast<device const float4 *>(ring_k + at);
            vv = *reinterpret_cast<device const float4 *>(ring_v + at);
        } else {
            const ulong at = ulong(i - nctx) * 256 + kvh * kHeadDim + lane * 4;
            kv = *reinterpret_cast<device const float4 *>(kb + at);
            vv = *reinterpret_cast<device const float4 *>(vb + at);
        }
        const float s = simd_sum(dot(qv, kv)) * a.scale;
        const float mn = max(m, s);
        const float alpha = precise::exp(m - mn);
        const float p = precise::exp(s - mn);
        l = l * alpha + p;
        acc = acc * alpha + p * vv;
        m = mn;
    }
    if (lane == 0) {
        tm[sg] = m;
        tl[sg] = l;
    }
    tacc[sg][lane * 4 + 0] = acc.x; tacc[sg][lane * 4 + 1] = acc.y;
    tacc[sg][lane * 4 + 2] = acc.z; tacc[sg][lane * 4 + 3] = acc.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < kHeadDim) {
        float gm = -INFINITY;
        for (uint s = 0; s < kSimds; ++s) gm = max(gm, tm[s]);
        float num = 0, den = 0;
        for (uint s = 0; s < kSimds; ++s) {
            if (tl[s] <= 0.0f) continue;
            const float wgt = precise::exp(tm[s] - gm);
            num = fma(wgt, tacc[s][tid], num);
            den = fma(wgt, tl[s], den);
        }
        out[ulong(r) * 2048 + h * kHeadDim + tid] = num / den;
    }
}

/* ---------------------------------------------------------------- elementwise */

/* act[i] = silu(gate[i]) * up[i] */
kernel void df2_silu_mul(device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
                         device float *act [[buffer(2)]], constant uint &count [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    const float g = gate[gid];
    act[gid] = g / (1.0f + precise::exp(-g)) * up[gid];
}

/* out[i] = a[i] + b[i] */
kernel void df2_add(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                    device float *out [[buffer(2)]], constant uint &count [[buffer(3)]],
                    uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    out[gid] = a[gid] + b[gid];
}

/* ---------------------------------------------------------------- top-16 over the vocabulary */

static inline bool better(float av, uint aid, float bv, uint bid) { return av > bv || (av == bv && aid < bid); }

/* Sixteen tournament rounds over kPerThread values per thread. Removed or invalid entries are
 * (-INF, kNone). Thread 0 writes the winners in order (descending value, ties lower id). */
static inline void topk16_rounds(thread float *v, thread uint *id, threadgroup float *sv, threadgroup uint *sid,
                                 device float *out_v, device uint *out_id, uint tid, uint sg, uint lane) {
    for (uint round = 0; round < kTopK; ++round) {
        float bv = -INFINITY;
        uint bid = kNone, bk = kPerThread;
        for (uint k = 0; k < kPerThread; ++k)
            if (better(v[k], id[k], bv, bid)) {
                bv = v[k]; bid = id[k]; bk = k;
            }
        const uint own = bid;
        for (uint off = 16; off >= 1; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint oid = simd_shuffle_xor(bid, off);
            if (better(ov, oid, bv, bid)) { bv = ov; bid = oid; }
        }
        if (lane == 0) { sv[sg] = bv; sid[sg] = bid; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float wv = sv[0];
        uint wid = sid[0];
        for (uint s = 1; s < kSimds; ++s)
            if (better(sv[s], sid[s], wv, wid)) { wv = sv[s]; wid = sid[s]; }
        if (tid == 0) { out_v[round] = wv; out_id[round] = wid; }
        if (own == wid && bk < kPerThread) { v[bk] = -INFINITY; id[bk] = kNone; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct df2_topk_args {
    uint vocab, rows, chunks, pad;
};

/* Stage 1: group (chunk, row) writes the top 16 of its 2048 logits to part[(row * chunks + chunk) * 16 + j].
 * A non-finite logit is counted in status[0] and ranked last. */
kernel void df2_topk_chunk(device const float *logits [[buffer(0)]], device float *part_v [[buffer(1)]],
                           device uint *part_id [[buffer(2)]], device atomic_uint *status [[buffer(3)]],
                           constant df2_topk_args &a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[kSimds];
    threadgroup uint sid[kSimds];
    const uint chunk = tg.x, row = tg.y;
    float v[kPerThread];
    uint id[kPerThread];
    uint bad = 0;
    for (uint k = 0; k < kPerThread; ++k) {
        const uint at = chunk * kChunk + tid + kGroup * k;
        if (at < a.vocab) {
            float x = logits[ulong(row) * a.vocab + at];
            if (!isfinite(x)) { x = -FLT_MAX; ++bad; }
            v[k] = x;
            id[k] = at;
        } else {
            v[k] = -INFINITY;
            id[k] = kNone;
        }
    }
    if (bad) atomic_fetch_add_explicit(status, bad, memory_order_relaxed);
    const ulong at = (ulong(row) * a.chunks + chunk) * kTopK;
    topk16_rounds(v, id, sv, sid, part_v + at, part_id + at, tid, sg, lane);
}

/* Stage 2: group per row merges chunks * 16 partial winners into cand[row * 16 + j]. */
kernel void df2_topk_merge(device const float *part_v [[buffer(0)]], device const uint *part_id [[buffer(1)]],
                           device float *cand_v [[buffer(2)]], device uint *cand_id [[buffer(3)]],
                           constant df2_topk_args &a [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[kSimds];
    threadgroup uint sid[kSimds];
    const uint items = a.chunks * kTopK;
    float v[kPerThread];
    uint id[kPerThread];
    for (uint k = 0; k < kPerThread; ++k) {
        const uint at = tid + kGroup * k;
        if (at < items) {
            v[k] = part_v[ulong(row) * items + at];
            id[k] = part_id[ulong(row) * items + at];
        } else {
            v[k] = -INFINITY;
            id[k] = kNone;
        }
    }
    topk16_rounds(v, id, sv, sid, cand_v + row * kTopK, cand_id + row * kTopK, tid, sg, lane);
}

/* ---------------------------------------------------------------- candidate selector */

struct df2_score_args {
    ulong pred_off, succ_off;   /* gathered codebook rows [vocab, 256], always raw BF16 */
    uint rows;                  /* proposals (hidden rows 1...rows) */
    uint rank;
    uint pad0, pad1;
};

/* score[i][p][c] = cand_v[i][c] + sum_r pred[pid(i,p)][r] * gate[i][r] * succ[cand_id[i][c]][r]
 * pid(0, 0) = anchor (ids[0]); pid(i >= 1, p) = cand_id[i-1][p]. Row 0 has only p = 0 (others 0).
 * One simdgroup per (i, p, c); four per group. */
kernel void df2_scores(device const uchar *w [[buffer(0)]], device const float *cand_v [[buffer(1)]],
                       device const uint *cand_id [[buffer(2)]], device const float *gate [[buffer(3)]],
                       device const uint *ids [[buffer(4)]], device float *score [[buffer(5)]],
                       constant df2_score_args &a [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint gid = tg * 4 + sg;
    const uint c = gid % kTopK, p = (gid / kTopK) % kTopK, i = gid / (kTopK * kTopK);
    if (i >= a.rows) return;
    if (i == 0 && p != 0) {
        if (lane == 0) score[gid] = 0.0f;
        return;
    }
    const uint pid = i == 0 ? ids[0] : cand_id[(i - 1) * kTopK + p];
    const uint sid = cand_id[i * kTopK + c];
    float s = 0;
    for (uint r = lane; r < a.rank; r += 32)
        s = fma(bf16f(w, a.pred_off, pid * a.rank + r) * gate[i * a.rank + r],
                bf16f(w, a.succ_off, sid * a.rank + r), s);
    s = simd_sum(s);
    if (lane == 0) score[gid] = cand_v[i * kTopK + c] + s;
}

/* Greedy walk: idx_0 = argmax_c score[0][0][c]; idx_i = argmax_c score[i][idx_{i-1}][c] (first max).
 * walk[i] = idx_i, walk[8 + i] = cand_id[i][idx_i]. */
kernel void df2_walk(device const float *score [[buffer(0)]], device const uint *cand_id [[buffer(1)]],
                     device uint *walk [[buffer(2)]], constant uint &rows [[buffer(3)]],
                     uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    uint prev = 0;
    for (uint i = 0; i < rows; ++i) {
        const uint p = i == 0 ? 0 : prev;
        device const float *s = score + (i * kTopK + p) * kTopK;
        uint best = 0;
        for (uint c = 1; c < kTopK; ++c)
            if (s[c] > s[best]) best = c;
        walk[i] = best;
        walk[8 + i] = cand_id[i * kTopK + best];
        prev = best;
    }
}

/* Draft lm_head over 4...8 rows (Q4 group 64): simdgroup_float8x8 multiply-accumulate with FP32 activations, FP32
 * reconstructed weights fma(code, scale, bias) (the baseline kernel's decode) and FP32 accumulation. Each 128-thread group
 * covers 64 rows (four SIMD32 groups, two 8-row fragments each); fragment lanes follow the shared 8x8 layout probe.
 * Buffers and byte offsets match affine.h: out[t * rows + r] = sum(in[t * cols + c] * decoded[r, c]). */
constant constexpr uint kHeadMMARows = 64;

static inline uint df2_frag_row(uint lane) { return ((lane >> 2) & 4u) | ((lane >> 1) & 3u); }
static inline uint df2_frag_col(uint lane) { return ((lane >> 1) & 4u) | ((lane & 1u) << 1); }

kernel void df2_head_mma_q4(device const uchar *w [[buffer(0)]], device const uchar *x [[buffer(1)]],
                            device uchar *y [[buffer(2)]], constant q4_affine_view &v [[buffer(3)]],
                            constant ulong2 &offsets [[buffer(4)]], constant uint &tokens [[buffer(5)]],
                            uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint m = df2_frag_row(lane), t = df2_frag_col(lane);
    const ulong firstRow = ulong(group) * kHeadMMARows + sg * 16;
    const ulong groups = v.cols / Q4_GROUP_SIZE;
    const ulong qstride = ulong(v.cols / 8) * 4;
    device const float *in = reinterpret_cast<device const float *>(x + offsets.x);
    device float *out = reinterpret_cast<device float *>(y + offsets.y);
    device const uchar *q[2];
    device const half *s[2], *b[2];
    simdgroup_float8x8 totals[2];
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        const ulong row = firstRow + m + j * 8;
        q[j] = w + v.q.offset + row * qstride;
        s[j] = reinterpret_cast<device const half *>(w + v.scale.offset) + row * groups;
        b[j] = reinterpret_cast<device const half *>(w + v.bias.offset) + row * groups;
        totals[j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    for (ulong g = 0; g < groups; ++g) {
        float scale[2], bias[2];
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            scale[j] = float(s[j][g]);
            bias[j] = float(b[j][g]);
        }
        const ulong base = g * Q4_GROUP_SIZE;
        #pragma unroll
        for (uint kk = 0; kk < Q4_GROUP_SIZE; kk += 8) {
            simdgroup_float8x8 act;
            act.thread_elements()[0] = t < tokens ? in[t * v.cols + base + kk + m] : 0.0f;
            act.thread_elements()[1] = t + 1 < tokens ? in[(t + 1) * v.cols + base + kk + m] : 0.0f;
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                const ulong k = base + kk + t;
                const uint p = q[j][k >> 1];
                simdgroup_float8x8 weights;
                weights.thread_elements()[0] = fma(float(p & 15u), scale[j], bias[j]);
                weights.thread_elements()[1] = fma(float(p >> 4), scale[j], bias[j]);
                simdgroup_multiply_accumulate(totals[j], weights, act, totals[j]);
            }
        }
    }
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        const ulong row = firstRow + m + j * 8;
        if (t < tokens) out[t * v.rows + row] = totals[j].thread_elements()[0];
        if (t + 1 < tokens) out[(t + 1) * v.rows + row] = totals[j].thread_elements()[1];
    }
}
