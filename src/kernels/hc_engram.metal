#include <metal_stdlib>
using namespace metal;
#include "hc_engram.h"
#include "affine.h"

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
 * Native checkpoint gamma is stored unfolded, unlike converted GGUF gamma. */
kernel void hc_norm(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                    constant q4_tensor_view &view [[buffer(2)]], device float *out [[buffer(3)]],
                    constant hc_tile &tile [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
    const uint c = g.x*tile.hidden;
    const ulong off = ulong(g.y)*Q4_HC_STREAMS*tile.hidden+c;
    float ss = 0.0f;
    for (uint i = lane; i < tile.hidden; i += lanes) ss = fma(x[off+i], x[off+i], ss);
    const float inv = rsqrt(simd_sum(ss)/float(tile.hidden)+tile.epsilon);
    for (uint i = lane; i < tile.hidden; i += lanes)
        out[off+i] = x[off+i] * inv * (1.0f + raw_value(w, view, c+i));
}

kernel void hc_rank_silu(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    x[i] = silu(x[i]/float(Q4_HC_STREAMS));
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
    const ulong stream = ulong(p.y)*Q4_HC_STREAMS + p.x/hidden;
    const ulong i = ulong(p.y)*Q4_HC_STREAMS*hidden+p.x;
    out[i] = x[i] + block[ulong(p.y)*hidden+p.x%hidden]*inject[stream];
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
                                   uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint h = HC_VERIFY_HIDDEN;
    const uint c = g.x*h, off = g.y*Q4_HC_STREAMS*h+c;
    const float scale = inject[g.y*Q4_HC_STREAMS+g.x];
    float values[h/32];
    float ss = 0.0f;
    #pragma unroll
    for (uint j = 0; j < h/32; ++j) {
        const uint i = lane + 32*j;
        const float x = hidden[off+i] + block[g.y*h+i]*scale;
        values[j] = x;
        out[off+i] = x;
        ss = fma(x, x, ss);
    }
    const float inv = rsqrt(simd_sum(ss)/float(h)+tile.epsilon);
    #pragma unroll
    for (uint j = 0; j < h/32; ++j) {
        const uint i = lane + 32*j;
        norm[off+i] = values[j] * inv * (1.0f + raw_value(weight, view, c+i));
    }
}

/* qwen4exp.cpp:1287–1518 and release modeling_qwen4_moe.py:757–991. */
kernel void hc_ple_gather(device const uchar *rows [[buffer(0)]], constant hc_weight_layout &w [[buffer(1)]],
                          device const uint *indices [[buffer(2)]], device float *out [[buffer(3)]],
                          constant hc_ple_params &p [[buffer(4)]], uint2 i [[thread_position_in_grid]]) {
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
    const ulong end = ulong(previous)+tokens+i.y;
    float v = 0.0f;
    if (end >= count) {
        const ulong source = end-count;
        v = source < previous ? history[source*width+i.x] : normalized[(source-previous)*width+i.x];
    }
    next[ulong(i.y)*width+i.x] = v;
}
