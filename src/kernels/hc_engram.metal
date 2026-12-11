#include <metal_stdlib>
using namespace metal;
#include "hc_engram.h"
#include "affine.h"
#include "affine_q8_fast.inc"

static float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static float silu(float x) { return x * sigmoid(x); }

static float raw_value(device const uchar *buffer, constant q4_tensor_view &v, ulong i) {
    device const uchar *data = buffer + v.range.offset;
    if (v.dtype == Q4_DTYPE_BF16) return as_type<float>(uint(((device const ushort *)data)[i]) << 16);
    if (v.dtype == Q4_DTYPE_F16) return float(((device const half *)data)[i]);
    return ((device const float *)data)[i];
}

/* FORMAT.md §3 (little-endian codes) and §7 (selected rows). */
static float weight(device const uchar *buffer, constant hc_weight_layout &w, uint row, uint col) {
    constant q4_affine_view &v = w.affine;
    if (!v.bits) return raw_value(buffer, w.raw, ulong(row)*w.raw.shape[1]+col);
    const ulong pos = ulong(row)*v.cols*v.bits/8 + ulong(col)*v.bits/8;
    const uint shift = (col*v.bits) & 7u;
    device const uchar *q = buffer + v.q.offset;
    uint code;
    if (v.bits == 4) code = q4_nibble(q[pos], col);
    else if (v.bits == 8) code = q[pos];
    else {
        code = q[pos];
        if (shift + v.bits > 8) code |= uint(q[pos+1]) << 8;
        code = (code >> shift) & ((1u << v.bits)-1);
    }
    const ulong group = (ulong(row)*v.cols + col) / Q4_GROUP_SIZE;
    const float s = float(((device const half *)(buffer+v.scale.offset))[group]);
    const float b = float(((device const half *)(buffer+v.bias.offset))[group]);
    return fma(float(code), s, b);
}

/* Native Q4/Q8 projection uses the shared affine pipeline; raw/5/6-bit
 * resident plans use the same compact ABI via this projection. */
kernel void hc_other_projection(device const uchar *w [[buffer(0)]],
                                constant hc_weight_layout &layout [[buffer(1)]],
                                device const float *x [[buffer(2)]],
                                device float *y [[buffer(3)]],
                                uint2 g [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint lanes [[threads_per_simdgroup]]) {
    const uint cols = layout.affine.bits ? layout.affine.cols : uint(layout.raw.shape[1]);
    const uint rows = layout.affine.bits ? layout.affine.rows : uint(layout.raw.shape[0]);
    float acc = 0.0f;
    for (uint i = lane; i < cols; i += lanes) acc = fma(weight(w, layout, g.x, i), x[ulong(g.y)*cols+i], acc);
    acc = simd_sum(acc);
    if (!lane) y[ulong(g.y)*rows+g.x] = acc;
}

/* qwen4exp.cpp:358–459; release modeling_qwen4_moe.py:1494–1559.
 * Native checkpoint gamma is stored unfolded, unlike converted GGUF gamma.
 * 4 SIMDs (128 threads) per (stream, token); single-pass float4 register path at H=2048. */
kernel void hc_norm(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                    constant q4_tensor_view &view [[buffer(2)]], device float *out [[buffer(3)]],
                    constant hc_tile &tile [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint2 tg_dims [[threads_per_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_ss[4];
    const uint tg_size = tg_dims.x;
    const uint c = g.x * tile.hidden;
    const ulong off = ulong(g.y) * Q4_HC_STREAMS * tile.hidden + c;
    const uint n_sg = tg_size >> 5;
    if (tile.hidden == 2048u && tg_size == 128u) {
        device const float4 *x4 = reinterpret_cast<device const float4 *>(x + off);
        device float4 *o4 = reinterpret_cast<device float4 *>(out + off);
        float4 v[4];
        float ss = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            v[j] = x4[tid + j * 128u];
            ss = fma(v[j].x, v[j].x, fma(v[j].y, v[j].y, fma(v[j].z, v[j].z, fma(v[j].w, v[j].w, ss))));
        }
        ss = simd_sum(ss);
        if (lane == 0) tg_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total = tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3];
        const float inv = rsqrt(total * (1.0f / 2048.0f) + tile.epsilon);
        const bool is_bf16 = view.dtype == Q4_DTYPE_BF16;
        device const ushort4 *wbf = is_bf16
            ? reinterpret_cast<device const ushort4 *>(w + view.range.offset + ulong(c) * 2u) : nullptr;
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            const uint idx = tid + j * 128u;
            float4 gw;
            if (is_bf16) {
                const ushort4 b = wbf[idx];
                gw = float4(as_type<float>(uint(b.x) << 16), as_type<float>(uint(b.y) << 16),
                            as_type<float>(uint(b.z) << 16), as_type<float>(uint(b.w) << 16));
            } else {
                const uint base = c + idx * 4u;
                gw = float4(raw_value(w, view, base), raw_value(w, view, base + 1u),
                            raw_value(w, view, base + 2u), raw_value(w, view, base + 3u));
            }
            o4[idx] = v[j] * inv * (1.0f + gw);
        }
        return;
    }
    float ss = 0.0f;
    for (uint i = tid; i < tile.hidden; i += tg_size) ss = fma(x[off + i], x[off + i], ss);
    ss = simd_sum(ss);
    if (lane == 0) tg_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < n_sg; ++s) total += tg_ss[s];
    const float inv = rsqrt(total / float(tile.hidden) + tile.epsilon);
    for (uint i = tid; i < tile.hidden; i += tg_size)
        out[off + i] = x[off + i] * inv * (1.0f + raw_value(w, view, c + i));
}

kernel void hc_rank_silu(device float *x [[buffer(0)]], constant uint &count [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    x[i] = silu(x[i]/float(Q4_HC_STREAMS));
}

/* Dense prefill: proj is [tokens, rank + 4] from one GEMM over [down; inject] rows. Columns below rank take
 * the same silu(x/4) as hc_rank_silu in place; the last four become the compact injection 2*sigmoid(x/4). */
kernel void hc_rank_silu_inject(device float *proj [[buffer(0)]], device float *inject [[buffer(1)]],
                                constant uint &rank [[buffer(2)]], constant uint &tokens [[buffer(3)]],
                                uint2 p [[thread_position_in_grid]]) {
    const uint stride = rank + Q4_HC_STREAMS;
    if (p.x >= stride || p.y >= tokens) return;
    const ulong i = ulong(p.y)*stride + p.x;
    const float v = proj[i]/float(Q4_HC_STREAMS);
    if (p.x < rank) proj[i] = silu(v);
    else inject[ulong(p.y)*Q4_HC_STREAMS + (p.x - rank)] = 2.0f*sigmoid(v);
}

kernel void hc_mix_out(device const float *x [[buffer(0)]], device const float *gate [[buffer(1)]],
                       device float *mixed [[buffer(2)]], device float *inject [[buffer(3)]],
                       constant hc_tile &tile [[buffer(4)]], constant uint &has_inject [[buffer(5)]],
                       uint2 p [[thread_position_in_grid]]) {
    if (p.x < tile.hidden) {
        const ulong start = ulong(p.y)*Q4_HC_STREAMS*tile.hidden+p.x;
        float acc = 0.0f;
        for (uint c = 0; c < Q4_HC_STREAMS; ++c) {
            const ulong i = start+c*tile.hidden;
            acc += x[i]*sigmoid(gate[i]);
        }
        mixed[ulong(p.y)*tile.hidden+p.x] = acc/float(Q4_HC_STREAMS);
    }
    if (has_inject && p.x < Q4_HC_STREAMS) {
        const ulong i = ulong(p.y)*Q4_HC_STREAMS+p.x;
        inject[i] = 2.0f*sigmoid(inject[i]/float(Q4_HC_STREAMS));
    }
}

kernel void hc_combine(device const float *x [[buffer(0)]], device const float *block [[buffer(1)]],
                       device const float *inject [[buffer(2)]], device float *out [[buffer(3)]],
                       constant uint &hidden [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= hidden * Q4_HC_STREAMS) return;
    const ulong stream = ulong(p.y)*Q4_HC_STREAMS + p.x/hidden;
    const ulong i = ulong(p.y)*Q4_HC_STREAMS*hidden+p.x;
    out[i] = x[i] + block[ulong(p.y)*hidden+p.x%hidden]*inject[stream];
}

/* hc_combine with a second block term: out = x + (block + extra) * inject. */
kernel void hc_combine_add(device const float *x [[buffer(0)]], device const float *block [[buffer(1)]],
                           device const float *extra [[buffer(2)]], device const float *inject [[buffer(3)]],
                           device float *out [[buffer(4)]], constant uint &hidden [[buffer(5)]],
                           uint2 p [[thread_position_in_grid]]) {
    if (p.x >= hidden * Q4_HC_STREAMS) return;
    const ulong stream = ulong(p.y)*Q4_HC_STREAMS + p.x/hidden;
    const ulong i = ulong(p.y)*Q4_HC_STREAMS*hidden+p.x;
    const ulong j = ulong(p.y)*hidden+p.x%hidden;
    out[i] = x[i] + (block[j] + extra[j])*inject[stream];
}

/* Match affine.metal's exact-order FP32 tile: one SIMD32 per output row,
 * the same ascending columns per lane, and the same SIMD reduction. */
static void hc_verify_stage_input(device const float *x, threadgroup float *input,
                                  uint base, uint cols, uint tokens, uint tid) {
    constexpr uint k_tile = HC_VERIFY_RANK;
    for (uint i = tid; i < HC_VERIFY_MAX_TOKENS * k_tile; i += 32 * Q4_AFFINE_BATCH_ROWS) {
        const uint t = i / k_tile, c = i % k_tile;
        input[i] = t < tokens ? x[ulong(t)*cols + base + c] : 0.0f;
    }
}

template <uint K>
static void hc_verify_accumulate_q8(device const uchar *w, constant q4_affine_view &v,
                                    uint row, uint base, threadgroup const float *input,
                                    uint lane, thread float *acc) {
    constexpr uint k_tile = HC_VERIFY_RANK;
    const ulong group = ulong(row) * (K / Q4_GROUP_SIZE);
    device const uchar *q = w + v.q.offset + ulong(row)*K + base;
    device const half *scale = (device const half *)(w + v.scale.offset) + group;
    device const half *bias = (device const half *)(w + v.bias.offset) + group;
    for (uint c = lane; c < k_tile; c += 32) {
        const uint g = (base + c) / Q4_GROUP_SIZE;
        const float decoded = fma(float(q[c]), float(scale[g]), float(bias[g]));
        #pragma unroll
        for (uint t = 0; t < HC_VERIFY_MAX_TOKENS; ++t)
            acc[t] = fma(input[t*k_tile+c], decoded, acc[t]);
    }
}

kernel void hc_verify_down_inject_rank(device const uchar *down [[buffer(0)]],
                                       constant q4_affine_view &dv [[buffer(1)]],
                                       device const uchar *inject [[buffer(2)]],
                                       constant q4_affine_view &iv [[buffer(3)]],
                                       device const float *norm [[buffer(4)]],
                                       device float *lo [[buffer(5)]],
                                       device float *injection [[buffer(6)]],
                                       constant uint &tokens [[buffer(7)]],
                                       uint group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint simd [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint width = HC_VERIFY_HIDDEN * Q4_HC_STREAMS;
    threadgroup float input[HC_VERIFY_MAX_TOKENS * HC_VERIFY_RANK];
    const uint row = group * Q4_AFFINE_BATCH_ROWS + simd;
    const bool inject_row = row >= HC_VERIFY_RANK;
    float acc[HC_VERIFY_MAX_TOKENS] = {};
    for (uint base = 0; base < width; base += HC_VERIFY_RANK) {
        hc_verify_stage_input(norm,input,base,width,tokens,tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (inject_row)
            hc_verify_accumulate_q8<width>(inject,iv,row-HC_VERIFY_RANK,base,input,lane,acc);
        else
            hc_verify_accumulate_q8<width>(down,dv,row,base,input,lane,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint t = 0; t < HC_VERIFY_MAX_TOKENS; ++t) {
        if (t >= tokens) break;
        const float total = simd_sum(acc[t]);
        if (!lane) {
            if (inject_row)
                injection[t*Q4_HC_STREAMS+row-HC_VERIFY_RANK] = 2.0f*sigmoid(total/float(Q4_HC_STREAMS));
            else
                lo[t*HC_VERIFY_RANK+row] = silu(total/float(Q4_HC_STREAMS));
        }
    }
}

kernel void hc_verify_up_mix(device const uchar *up [[buffer(0)]],
                             constant q4_affine_view &v [[buffer(1)]],
                             device const float *lo [[buffer(2)]],
                             device const float *norm [[buffer(3)]],
                             device float *mixed [[buffer(4)]],
                             constant uint &tokens [[buffer(5)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint width = HC_VERIFY_HIDDEN * Q4_HC_STREAMS;
    threadgroup float input[HC_VERIFY_MAX_TOKENS * HC_VERIFY_RANK];
    hc_verify_stage_input(lo,input,0,HC_VERIFY_RANK,tokens,tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint h = group * Q4_AFFINE_BATCH_ROWS + simd;
    float sum[HC_VERIFY_MAX_TOKENS] = {};
    for (uint stream = 0; stream < Q4_HC_STREAMS; ++stream) {
        const uint row = stream*HC_VERIFY_HIDDEN+h;
        float acc[HC_VERIFY_MAX_TOKENS] = {};
        hc_verify_accumulate_q8<HC_VERIFY_RANK>(up,v,row,0,input,lane,acc);
        #pragma unroll
        for (uint t = 0; t < HC_VERIFY_MAX_TOKENS; ++t) {
            if (t >= tokens) break;
            const float gate = simd_sum(acc[t]);
            if (!lane) sum[t] += norm[t*width+row]*sigmoid(gate);
        }
    }
    if (!lane) {
        #pragma unroll
        for (uint t = 0; t < HC_VERIFY_MAX_TOKENS; ++t) {
            if (t >= tokens) break;
            mixed[t*HC_VERIFY_HIDDEN+h] = sum[t]/float(Q4_HC_STREAMS);
        }
    }
}

kernel void hc_verify_combine_norm(device const float *hidden [[buffer(0)]],
                                   device const float *block [[buffer(1)]],
                                   device const float *inject [[buffer(2)]],
                                   device const uchar *weight [[buffer(3)]],
                                   constant q4_tensor_view &view [[buffer(4)]],
                                   constant hc_tile &tile [[buffer(5)]],
                                   device float *out [[buffer(6)]],
                                   device float *norm [[buffer(7)]],
                                   uint2 g [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint h = HC_VERIFY_HIDDEN;
    threadgroup float tg_ss[4];
    const uint c = g.x * h, off = g.y * Q4_HC_STREAMS * h + c;
    const float scale = inject[g.y * Q4_HC_STREAMS + g.x];
    device const float4 *h4 = reinterpret_cast<device const float4 *>(hidden + off);
    device const float4 *b4 = reinterpret_cast<device const float4 *>(block + g.y * h);
    device float4 *o4 = reinterpret_cast<device float4 *>(out + off);
    device float4 *n4 = reinterpret_cast<device float4 *>(norm + off);
    float4 values[4];
    float ss = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        const uint idx = tid + j * 128u;
        const float4 x = h4[idx] + b4[idx] * scale;
        values[j] = x;
        o4[idx] = x;
        ss = fma(x.x, x.x, fma(x.y, x.y, fma(x.z, x.z, fma(x.w, x.w, ss))));
    }
    ss = simd_sum(ss);
    if (lane == 0) tg_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]) * (1.0f / float(h)) + tile.epsilon);
    const bool is_bf16 = view.dtype == Q4_DTYPE_BF16;
    device const ushort4 *wbf = is_bf16
        ? reinterpret_cast<device const ushort4 *>(weight + view.range.offset + ulong(c) * 2u) : nullptr;
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        const uint idx = tid + j * 128u;
        float4 gw;
        if (is_bf16) {
            const ushort4 b = wbf[idx];
            gw = float4(as_type<float>(uint(b.x) << 16), as_type<float>(uint(b.y) << 16),
                        as_type<float>(uint(b.z) << 16), as_type<float>(uint(b.w) << 16));
        } else {
            const uint base = c + idx * 4u;
            gw = float4(raw_value(weight, view, base), raw_value(weight, view, base + 1u),
                        raw_value(weight, view, base + 2u), raw_value(weight, view, base + 3u));
        }
        n4[idx] = values[j] * inv * (1.0f + gw);
    }
}

// Pure-FP32 Q8 Split-K MMA fused HC down [rank, width] + inject [4, width] with
// silu(v/4) and 2*sigmoid(v/4) epilogues. 256 threads (8 SIMDs) per TG.
kernel void hc_q8_down_inject_silu(device const uchar *down [[buffer(0)]],
                                   constant q4_affine_view &dv [[buffer(1)]],
                                   device const uchar *inject [[buffer(2)]],
                                   constant q4_affine_view &iv [[buffer(3)]],
                                   device const uchar *norm_buf [[buffer(4)]],
                                   device uchar *lo_buf [[buffer(5)]],
                                   device uchar *inj_buf [[buffer(6)]],
                                   constant ulong4 &offsets [[buffer(7)]],
                                   constant uint &tokens [[buffer(8)]],
                                   uint2 pos [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kSimds = 8u;
    const uint downGroups = (dv.rows + 7u) / 8u;
    const uint tokenBase = pos.y * 8u;
    const uint tileTokens = min(8u, tokens - tokenBase);
    if (pos.x < downGroups) {
        threadgroup float scratch[kSimds * 64u];
        const uint m = q8_frag_row(lane), t = q8_frag_col(lane);
        const ulong row = ulong(pos.x) * 8u + m;
        const bool valid = row < dv.rows;
        const ulong safeRow = valid ? row : 0;
        const ulong groups = dv.cols / Q4_GROUP_SIZE;
        const bool aligned2 = (dv.q.offset & 1u) == 0;
        device const uchar *q = down + dv.q.offset + safeRow * ulong(dv.cols);
        device const half *s = reinterpret_cast<device const half *>(down + dv.scale.offset) + safeRow * groups;
        device const half *b = reinterpret_cast<device const half *>(down + dv.bias.offset) + safeRow * groups;
        device const float *in = reinterpret_cast<device const float *>(norm_buf + offsets.x) + ulong(tokenBase) * dv.cols;
        device float *out = reinterpret_cast<device float *>(lo_buf + offsets.y) + ulong(tokenBase) * dv.rows;
        const bool t0Valid = t < tileTokens, t1Valid = (t + 1u) < tileTokens;
        device const float *in0 = t0Valid ? in + ulong(t) * dv.cols + m : in;
        device const float *in1 = t1Valid ? in + ulong(t + 1u) * dv.cols + m : in;
        simdgroup_float8x8 total = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (ulong g = sg; g < groups; g += kSimds) {
            const float sc = float(s[g]), bi = float(b[g]);
            const ulong base = g * Q4_GROUP_SIZE;
            #pragma unroll
            for (uint kk = 0; kk < Q4_GROUP_SIZE; kk += 8) {
                simdgroup_float8x8 act;
                act.thread_elements()[0] = t0Valid ? in0[base + kk] : 0.0f;
                act.thread_elements()[1] = t1Valid ? in1[base + kk] : 0.0f;
                const ulong k = base + kk + t;
                uint lo, hi;
                if (aligned2) {
                    const ushort p = *reinterpret_cast<device const ushort *>(q + k);
                    lo = p & 255u; hi = p >> 8;
                } else {
                    lo = q[k]; hi = q[k + 1u];
                }
                simdgroup_float8x8 weights;
                weights.thread_elements()[0] = fma(float(lo), sc, bi);
                weights.thread_elements()[1] = fma(float(hi), sc, bi);
                simdgroup_multiply_accumulate(total, weights, act, total);
            }
        }
        scratch[sg * 64u + lane * 2u + 0u] = total.thread_elements()[0];
        scratch[sg * 64u + lane * 2u + 1u] = total.thread_elements()[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && valid) {
            float sum0 = 0.0f, sum1 = 0.0f;
            #pragma unroll
            for (uint k = 0; k < kSimds; ++k) {
                sum0 += scratch[k * 64u + lane * 2u + 0u];
                sum1 += scratch[k * 64u + lane * 2u + 1u];
            }
            if (t0Valid) out[ulong(t) * dv.rows + row] = silu(sum0 * (1.0f / float(Q4_HC_STREAMS)));
            if (t1Valid) out[ulong(t + 1u) * dv.rows + row] = silu(sum1 * (1.0f / float(Q4_HC_STREAMS)));
        }
        return;
    }
    // Inject rows (Direct-L1 Split-K across 8 SIMDs)
    threadgroup float partials[kSimds * 8u];
    const ulong row = ulong(pos.x - downGroups);
    const uint groups = iv.cols / Q4_GROUP_SIZE;
    device const uchar *q = inject + iv.q.offset + row * ulong(iv.cols);
    device const half *scale = reinterpret_cast<device const half *>(inject + iv.scale.offset) + row * groups;
    device const half *bias = reinterpret_cast<device const half *>(inject + iv.bias.offset) + row * groups;
    device const float *in = reinterpret_cast<device const float *>(norm_buf + offsets.x) + ulong(tokenBase) * iv.cols;
    device float *out = reinterpret_cast<device float *>(inj_buf + offsets.z) + ulong(tokenBase) * iv.rows;
    const bool qa = (iv.q.offset & 7u) == 0, xa = (offsets.x & 15u) == 0;
    float acc[8] = {};
    const uint tid = sg * 32u + lane;
    constexpr uint stride = kSimds * 4u;
    for (uint g = tid >> 3; g < groups; g += stride) {
        const uint word = g * 8u + (tid & 7u);
        const uint2 words = q8_load_u2_safe(q + ulong(word) * 8u, qa);
        const float4 c0 = float4(as_type<uchar4>(words.x));
        const float4 c1 = float4(as_type<uchar4>(words.y));
        const float s = float(scale[g]), b = float(bias[g]);
        const ulong col = ulong(word) * 8u;
        for (uint t = 0; t < tileTokens; ++t) {
            device const float *xp = in + ulong(t) * iv.cols + col;
            const float4 x0 = xa ? *reinterpret_cast<device const float4 *>(xp) : float4(xp[0], xp[1], xp[2], xp[3]);
            const float4 x1 = xa ? *reinterpret_cast<device const float4 *>(xp + 4) : float4(xp[4], xp[5], xp[6], xp[7]);
            acc[t] = fma(s, dot(c0, x0) + dot(c1, x1), fma(b, dot(x0 + x1, float4(1.0f)), acc[t]));
        }
    }
    for (uint t = 0; t < tileTokens; ++t) {
        const float s_sum = simd_sum(acc[t]);
        if (lane == 0) partials[sg * 8u + t] = s_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < tileTokens) {
        float total = 0.0f;
        #pragma unroll
        for (uint k = 0; k < kSimds; ++k) total += partials[k * 8u + lane];
        out[ulong(lane) * iv.rows + row] = 2.0f * sigmoid(total * (1.0f / float(Q4_HC_STREAMS)));
    }
}

// Pure-FP32 Q8 MMA fused HC up [4*H, R] + sigmoid-gated stream average -> mixed [tokens, H].
// 4 SIMDs (128 threads) map 1-to-1 to the 4 HC streams c = sg (0..3), 16 hidden indices/TG.
// Eliminates the gate DRAM buffer and the separate hc_mix_out dispatch.
kernel void hc_q8_up_mix(device const uchar *up [[buffer(0)]],
                         constant q4_affine_view &v [[buffer(1)]],
                         device const uchar *lo_buf [[buffer(2)]],
                         device const uchar *norm_buf [[buffer(3)]],
                         device uchar *mixed_buf [[buffer(4)]],
                         constant ulong4 &offsets [[buffer(5)]],
                         constant uint &tokens [[buffer(6)]],
                         uint2 pos [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kFrags = 2u;
    threadgroup float scratch[Q4_HC_STREAMS * kFrags * 64u];
    const uint hidden = uint(offsets.w);
    const uint width = hidden * Q4_HC_STREAMS;
    const uint tokenBase = pos.y * 8u;
    const uint tileTokens = min(8u, tokens - tokenBase);
    const uint m = q8_frag_row(lane), t = q8_frag_col(lane);
    const ulong firstH = ulong(pos.x) * (kFrags * 8u);
    const ulong groups = v.cols / Q4_GROUP_SIZE;
    const bool aligned2 = (v.q.offset & 1u) == 0;
    device const float *in = reinterpret_cast<device const float *>(lo_buf + offsets.x) + ulong(tokenBase) * v.cols;
    device const float *norm = reinterpret_cast<device const float *>(norm_buf + offsets.y) + ulong(tokenBase) * width;
    device float *out = reinterpret_cast<device float *>(mixed_buf + offsets.z) + ulong(tokenBase) * hidden;

    device const uchar *q[kFrags];
    device const half *s[kFrags], *b[kFrags];
    bool valid[kFrags];
    simdgroup_float8x8 totals[kFrags];
    #pragma unroll
    for (uint j = 0; j < kFrags; ++j) {
        const ulong h = firstH + m + j * 8u;
        valid[j] = h < hidden;
        const ulong safeRow = valid[j] ? (ulong(sg) * hidden + h) : 0;
        q[j] = up + v.q.offset + safeRow * ulong(v.cols);
        s[j] = reinterpret_cast<device const half *>(up + v.scale.offset) + safeRow * groups;
        b[j] = reinterpret_cast<device const half *>(up + v.bias.offset) + safeRow * groups;
        totals[j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    const bool t0Valid = t < tileTokens, t1Valid = (t + 1u) < tileTokens;
    device const float *in0 = t0Valid ? in + ulong(t) * v.cols + m : in;
    device const float *in1 = t1Valid ? in + ulong(t + 1u) * v.cols + m : in;

    for (ulong g = 0; g < groups; ++g) {
        float sc[kFrags], bi[kFrags];
        #pragma unroll
        for (uint j = 0; j < kFrags; ++j) { sc[j] = float(s[j][g]); bi[j] = float(b[j][g]); }
        const ulong base = g * Q4_GROUP_SIZE;
        #pragma unroll
        for (uint kk = 0; kk < Q4_GROUP_SIZE; kk += 8) {
            simdgroup_float8x8 act;
            act.thread_elements()[0] = t0Valid ? in0[base + kk] : 0.0f;
            act.thread_elements()[1] = t1Valid ? in1[base + kk] : 0.0f;
            const ulong k = base + kk + t;
            #pragma unroll
            for (uint j = 0; j < kFrags; ++j) {
                uint lo, hi;
                if (aligned2) {
                    const ushort p = *reinterpret_cast<device const ushort *>(q[j] + k);
                    lo = p & 255u; hi = p >> 8;
                } else {
                    lo = q[j][k]; hi = q[j][k + 1u];
                }
                simdgroup_float8x8 weights;
                weights.thread_elements()[0] = fma(float(lo), sc[j], bi[j]);
                weights.thread_elements()[1] = fma(float(hi), sc[j], bi[j]);
                simdgroup_multiply_accumulate(totals[j], weights, act, totals[j]);
            }
        }
    }

    const uint baseIdx = (sg * kFrags) * 64u + lane * 2u;
    #pragma unroll
    for (uint j = 0; j < kFrags; ++j) {
        const ulong h = firstH + m + j * 8u;
        const ulong row = ulong(sg) * hidden + h;
        const float v0 = (valid[j] && t0Valid) ? norm[ulong(t) * width + row] * sigmoid(totals[j].thread_elements()[0]) : 0.0f;
        const float v1 = (valid[j] && t1Valid) ? norm[ulong(t + 1u) * width + row] * sigmoid(totals[j].thread_elements()[1]) : 0.0f;
        scratch[baseIdx + j * 64u + 0u] = v0;
        scratch[baseIdx + j * 64u + 1u] = v1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        #pragma unroll
        for (uint j = 0; j < kFrags; ++j) {
            const ulong h = firstH + m + j * 8u;
            if (!valid[j]) continue;
            float sum0 = 0.0f, sum1 = 0.0f;
            #pragma unroll
            for (uint c = 0; c < Q4_HC_STREAMS; ++c) {
                sum0 += scratch[(c * kFrags + j) * 64u + lane * 2u + 0u];
                sum1 += scratch[(c * kFrags + j) * 64u + lane * 2u + 1u];
            }
            if (t0Valid) out[ulong(t) * hidden + h] = sum0 * (1.0f / float(Q4_HC_STREAMS));
            if (t1Valid) out[ulong(t + 1u) * hidden + h] = sum1 * (1.0f / float(Q4_HC_STREAMS));
        }
    }
}

/* qwen4exp.cpp:1287–1518 and release modeling_qwen4_moe.py:757–991. */
kernel void hc_ple_gather(device const uchar *rows [[buffer(0)]], constant hc_weight_layout &w [[buffer(1)]],
                          device const uint *indices [[buffer(2)]], device float *out [[buffer(3)]],
                          constant hc_ple_params &p [[buffer(4)]], uint2 i [[thread_position_in_grid]]) {
    if (i.x >= p.heads * p.row_width) return;
    const ulong head = ulong(i.y)*p.heads+i.x/p.row_width;
    const uint row = p.has_indices ? indices[head] : uint(head);
    out[ulong(i.y)*p.heads*p.row_width+i.x] = weight(rows, w, row, i.x%p.row_width);
}

kernel void hc_ple_gate(device const float *key [[buffer(0)]], device const float *query [[buffer(1)]],
                        device const uchar *wk [[buffer(2)]], constant q4_tensor_view &vk [[buffer(3)]],
                        device const uchar *wq [[buffer(4)]], constant q4_tensor_view &vq [[buffer(5)]],
                        device float *gate [[buffer(6)]], constant hc_tile &tile [[buffer(7)]],
                        uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint lanes [[threads_per_simdgroup]]) {
    const uint channel = g.x * tile.hidden;
    const ulong stream = ulong(g.y)*Q4_HC_STREAMS+g.x;
    const ulong off = stream * tile.hidden;
    float kk = 0.0f, qq = 0.0f, dot = 0.0f;
    for (uint i = lane; i < tile.hidden; i += lanes) {
        const float k = key[off+i], q = query[off+i];
        kk = fma(k,k,kk);
        qq = fma(q,q,qq);
        const float kw = k * (1.0f + raw_value(wk, vk, channel+i));
        const float qw = q * (1.0f + raw_value(wq, vq, channel+i));
        dot = fma(kw,qw,dot);
    }
    const float ik = rsqrt(simd_sum(kk)/float(tile.hidden)+tile.epsilon);
    const float iq = rsqrt(simd_sum(qq)/float(tile.hidden)+tile.epsilon);
    dot = simd_sum(dot)*ik*iq*rsqrt(float(tile.hidden));
    if (!lane) gate[stream] = sigmoid(sign(dot)*sqrt(max(abs(dot),1e-6f)));
}

kernel void hc_ple_norm_value(device const float *value [[buffer(0)]], device const float *gate [[buffer(1)]],
                              device const uchar *w [[buffer(2)]], constant q4_tensor_view &view [[buffer(3)]],
                              device const uchar *valid [[buffer(4)]], device float *out [[buffer(5)]],
                              constant hc_tile &tile [[buffer(6)]], constant hc_ple_params &p [[buffer(7)]],
                              uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                              uint lanes [[threads_per_simdgroup]]) {
    const ulong stream = ulong(g.y)*Q4_HC_STREAMS+g.x;
    const ulong off = stream*tile.hidden;
    if (p.has_mask && !valid[g.y]) {
        for (uint i = lane; i < tile.hidden; i += lanes) out[off+i] = 0.0f;
        return;
    }
    const ulong base = ulong(g.y)*tile.hidden;
    const float a = gate[stream];
    float ss = 0.0f;
    for (uint i = lane; i < tile.hidden; i += lanes) {
        const float e = value[base+i]*a;
        ss = fma(e,e,ss);
    }
    const float inv = rsqrt(simd_sum(ss)/float(tile.hidden)+tile.epsilon);
    for (uint i = lane; i < tile.hidden; i += lanes)
        out[off+i] = value[base+i]*a*inv*(1.0f + raw_value(w, view, g.x*tile.hidden+i));
}

kernel void hc_ple_fuse(device const float *hidden [[buffer(0)]], device const float *value [[buffer(1)]],
                        device const float *gate [[buffer(2)]], device const float *normalized [[buffer(3)]],
                        device const float *history [[buffer(4)]], device const uchar *conv [[buffer(5)]],
                        constant q4_tensor_view &view [[buffer(6)]], device const uchar *valid [[buffer(7)]],
                        device float *out [[buffer(8)]], device float *delta [[buffer(9)]],
                        constant hc_ple_params &p [[buffer(10)]], uint2 i [[thread_position_in_grid]]) {
    if (i.x >= p.width) return;
    const uint h = p.width/Q4_HC_STREAMS;
    const ulong t = ulong(i.y) + p.previous;
    const ulong pos = ulong(i.y)*p.width+i.x;
    const float gated = p.has_mask && !valid[i.y] ? 0.0f :
        value[ulong(i.y)*h+i.x%h]*gate[ulong(i.y)*Q4_HC_STREAMS+i.x/h];
    float conv_out = 0.0f;
    for (uint k = 0; k < p.taps; ++k) {
        const uint lag = (p.taps-1-k)*p.dilation;
        if (lag > t) continue;  // zero left padding
        const ulong s = t-lag;
        const float v = s < p.previous ? history[s*p.width+i.x] : normalized[(s-p.previous)*p.width+i.x];
        conv_out = fma(v, raw_value(conv, view, ulong(i.x)*p.taps+k), conv_out);
    }
    const float d = gated+silu(conv_out);
    if (p.has_delta) delta[pos] = d;
    out[pos] = hidden[pos]+d;
}

kernel void hc_ple_state(device const float *normalized [[buffer(0)]], device const float *history [[buffer(1)]],
                         device float *next [[buffer(2)]], constant uint4 &p [[buffer(3)]],
                         uint2 i [[thread_position_in_grid]]) {
    const uint width = p.x, previous = p.y, tokens = p.z, count = p.w;
    if (i.x >= width || i.y >= count) return;
    const ulong end = ulong(previous)+tokens+i.y;
    float v = 0.0f;
    if (end >= count) {
        const ulong source = end-count;
        v = source < previous ? history[source*width+i.x] : normalized[(source-previous)*width+i.x];
    }
    next[ulong(i.y)*width+i.x] = v;
}
