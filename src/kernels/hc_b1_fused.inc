// Included by affine.metal to share the build's exact/packed B1 dot order.
#include "hc_engram.h"

enum : uint { HC_H = 2048, HC_R = 256, HC_W = HC_H * Q4_HC_STREAMS };

template <uint K>
static inline float hc_dot8(device const uchar *w, constant q4_affine_view &v,
                            device const float *x, uint row, uint lane) {
    constexpr uint groups = K / Q4_GROUP_SIZE;
    device const uchar *q = w + v.q.offset + ulong(row) * K;
    device const half *s = reinterpret_cast<device const half *>(w + v.scale.offset) + row * groups;
    device const half *b = reinterpret_cast<device const half *>(w + v.bias.offset) + row * groups;
#ifdef M1MOE_PACKED_AFFINE
    const float acc = q4_affine_b1_row<8>(q, s, b, x, groups, lane, (v.q.offset & 7u) == 0, true);
#else
    const float acc = q4_affine_b1_row<8>(q, s, b, x, groups, lane);
#endif
    return simd_sum(acc);
}

static inline float hc_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

kernel void b1_hc_down_inject(device const uchar *down [[buffer(0)]],
                              constant q4_affine_view &dv [[buffer(1)]],
                              device const uchar *inject [[buffer(2)]],
                              constant q4_affine_view &iv [[buffer(3)]],
                              device const float *norm [[buffer(4)]],
                              device float *lo [[buffer(5)]], device float *injection [[buffer(6)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * Q4_AFFINE_B1_ROWS + simd;
    if (row < HC_R) {
        const float x = hc_dot8<HC_W>(down, dv, norm, row, lane) / float(Q4_HC_STREAMS);
        if (lane == 0) lo[row] = x * hc_sigmoid(x);
    } else if (row < HC_R + iv.rows) {
        const float x = hc_dot8<HC_W>(inject, iv, norm, row - HC_R, lane) / float(Q4_HC_STREAMS);
        if (lane == 0) injection[row - HC_R] = 2.0f * hc_sigmoid(x);
    }
}

kernel void b1_hc_up_mix(device const uchar *up [[buffer(0)]],
                         constant q4_affine_view &v [[buffer(1)]],
                         device const float *lo [[buffer(2)]], device const float *norm [[buffer(3)]],
                         device float *mixed [[buffer(4)]], device float *inject [[buffer(5)]],
                         constant uint &activate_inject [[buffer(6)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint h = group * Q4_AFFINE_B1_ROWS + simd;
    float acc = 0.0f;
    #pragma unroll
    for (uint c = 0; c < Q4_HC_STREAMS; ++c) {
        const uint row = c * HC_H + h;
        const float gate = hc_dot8<HC_R>(up, v, lo, row, lane);
        if (lane == 0) acc += norm[row] * hc_sigmoid(gate);
    }
    if (lane == 0) {
        mixed[h] = acc / float(Q4_HC_STREAMS);
        if (activate_inject && h < Q4_HC_STREAMS)
            inject[h] = 2.0f * hc_sigmoid(inject[h] / float(Q4_HC_STREAMS));
    }
}

static inline float hc_gamma(device const uchar *w, constant q4_tensor_view &v, uint i) {
    device const uchar *p = w + v.range.offset;
    if (v.dtype == Q4_DTYPE_BF16)
        return as_type<float>(uint(reinterpret_cast<device const ushort *>(p)[i]) << 16);
    if (v.dtype == Q4_DTYPE_F16) return float(reinterpret_cast<device const half *>(p)[i]);
    return reinterpret_cast<device const float *>(p)[i];
}

kernel void b1_hc_combine_norm(device const float *hidden [[buffer(0)]], device const float *block [[buffer(1)]],
                              device const float *inject [[buffer(2)]], device const uchar *weight [[buffer(3)]],
                              constant q4_tensor_view &view [[buffer(4)]], constant hc_tile &tile [[buffer(5)]],
                              device float *out [[buffer(6)]], device float *norm [[buffer(7)]],
                              uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint c = group.x, token = group.y;
    const uint off = token * HC_W + c * HC_H;
    const float scale = inject[token * Q4_HC_STREAMS + c];
    float values[HC_H / 32];
    float ss = 0.0f;
    #pragma unroll
    for (uint j = 0; j < HC_H / 32; ++j) {
        const uint i = lane + 32 * j;
        const float x = hidden[off + i] + block[token * HC_H + i] * scale;
        values[j] = x;
        out[off + i] = x;
        ss = fma(x, x, ss);
    }
    const float inv = rsqrt(simd_sum(ss) / float(HC_H) + tile.epsilon);
    #pragma unroll
    for (uint j = 0; j < HC_H / 32; ++j) {
        const uint i = lane + 32 * j;
        norm[off + i] = values[j] * inv * (1.0f + hc_gamma(weight, view, c * HC_H + i));
    }
}
