#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#include "affine.h"

// SIMD32 8x8 fragment layout from the target-a-mma-m5-v1 fragment probe.
static inline uint fragment_row(uint lane) {
    return ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
}
static inline uint fragment_col(uint lane) {
    return ((lane >> 1) & 4u) | ((lane & 1u) << 1);
}

template <uint Bits>
static inline void project_tail_mma(device const uchar *w, device const uchar *x, device uchar *y,
                                    constant q4_affine_view &v, ulong2 offsets, uint tokens,
                                    uint group, uint sg, uint lane) {
    const uint m = fragment_row(lane), t = fragment_col(lane);
    const ulong firstRow = ulong(group) * Q4_AFFINE_MMA_ROWS + sg * 16;
    const ulong groups = v.cols / Q4_GROUP_SIZE;
    const ulong qstride = ulong(v.cols / 8) * Bits;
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
            simdgroup_half8x8 act;
            act.thread_elements()[0] = t < tokens ? half(in[t * v.cols + base + kk + m]) : 0.0h;
            act.thread_elements()[1] = t + 1 < tokens ? half(in[(t + 1) * v.cols + base + kk + m]) : 0.0h;
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                const ulong k = base + kk + t;
                const uint p = q[j][Bits == 4 ? k >> 1 : k];
                const uint lo = Bits == 4 ? p & 15u : p;
                const uint hi = Bits == 4 ? p >> 4 : q[j][k + 1];
                simdgroup_half8x8 weights;
                weights.thread_elements()[0] = half(fma(float(lo), scale[j], bias[j]));
                weights.thread_elements()[1] = half(fma(float(hi), scale[j], bias[j]));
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

#define TAIL_MMA_KERNEL(Name, Bits) \
kernel void Name(device const uchar *w [[buffer(0)]], device const uchar *x [[buffer(1)]], \
                 device uchar *y [[buffer(2)]], constant q4_affine_view &v [[buffer(3)]], \
                 constant ulong2 &offsets [[buffer(4)]], constant uint &tokens [[buffer(5)]], \
                 uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    project_tail_mma<Bits>(w, x, y, v, offsets, tokens, group, sg, lane); \
}
TAIL_MMA_KERNEL(affine_mma_q4, 4)
TAIL_MMA_KERNEL(affine_mma_q8, 8)

// Pad each cached token row so consecutive pairs of tokens do not share banks.
enum { DenseMMATokens = 8, DenseMMAActStride = Q4_GROUP_SIZE + 8 };

template <uint Bits>
static inline void project_dense_mma(device const uchar *w, device const uchar *x, device uchar *y,
                                     constant q4_affine_view &v, ulong2 offsets, uint tokens,
                                     threadgroup half *acts, uint group, uint tid, uint sg, uint lane) {
    const uint m = fragment_row(lane), t = fragment_col(lane);
    const ulong firstRow = ulong(group) * Q4_AFFINE_MMA_ROWS + sg * 16;
    const ulong groups = v.cols / Q4_GROUP_SIZE;
    const ulong qstride = ulong(v.cols / 8) * Bits;
    device const float *in = reinterpret_cast<device const float *>(x + offsets.x);
    device float *out = reinterpret_cast<device float *>(y + offsets.y);
    device const uchar *q[2];
    device const half *s[2], *b[2];
    bool valid[2];
    simdgroup_float8x8 totals[2];
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        const ulong row = firstRow + m + j * 8;
        valid[j] = row < v.rows;
        const ulong safeRow = valid[j] ? row : 0;
        q[j] = w + v.q.offset + safeRow * qstride;
        s[j] = reinterpret_cast<device const half *>(w + v.scale.offset) + safeRow * groups;
        b[j] = reinterpret_cast<device const half *>(w + v.bias.offset) + safeRow * groups;
        totals[j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    const uint c = tid % Q4_GROUP_SIZE;
    for (ulong g = 0; g < groups; ++g) {
        const ulong base = g * Q4_GROUP_SIZE;
        // Every SIMD-group cooperates, even when all its output rows are masked.
        if (g != 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint pair = 0; pair < DenseMMATokens; pair += Q4_AFFINE_MMA_THREADS / Q4_GROUP_SIZE) {
            const uint token = pair + tid / Q4_GROUP_SIZE;
            acts[token * DenseMMAActStride + c] = token < tokens
                ? half(in[ulong(token) * v.cols + base + c]) : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale[2], bias[2];
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            scale[j] = valid[j] ? float(s[j][g]) : 0.0f;
            bias[j] = valid[j] ? float(b[j][g]) : 0.0f;
        }
        #pragma unroll
        for (uint kk = 0; kk < Q4_GROUP_SIZE; kk += 8) {
            simdgroup_half8x8 act;
            act.thread_elements()[0] = acts[t * DenseMMAActStride + kk + m];
            act.thread_elements()[1] = acts[(t + 1) * DenseMMAActStride + kk + m];
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                simdgroup_half8x8 weights;
                if (valid[j]) {
                    const ulong k = base + kk + t;
                    const uint p = q[j][Bits == 4 ? k >> 1 : k];
                    const uint lo = Bits == 4 ? p & 15u : p;
                    const uint hi = Bits == 4 ? p >> 4 : q[j][k + 1];
                    weights.thread_elements()[0] = half(fma(float(lo), scale[j], bias[j]));
                    weights.thread_elements()[1] = half(fma(float(hi), scale[j], bias[j]));
                } else {
                    weights.thread_elements()[0] = 0.0h;
                    weights.thread_elements()[1] = 0.0h;
                }
                simdgroup_multiply_accumulate(totals[j], weights, act, totals[j]);
            }
        }
    }
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        const ulong row = firstRow + m + j * 8;
        if (valid[j] && t < tokens) out[ulong(t) * v.rows + row] = totals[j].thread_elements()[0];
        if (valid[j] && t + 1 < tokens) out[ulong(t + 1) * v.rows + row] = totals[j].thread_elements()[1];
    }
}

#define DENSE_MMA_KERNEL(Name, Bits) \
kernel void Name(device const uchar *w [[buffer(0)]], device const uchar *x [[buffer(1)]], \
                 device uchar *y [[buffer(2)]], constant q4_affine_view &v [[buffer(3)]], \
                 constant ulong2 &offsets [[buffer(4)]], constant uint &tokens [[buffer(5)]], \
                 uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup half acts[DenseMMATokens * DenseMMAActStride]; \
    project_dense_mma<Bits>(w, x, y, v, offsets, tokens, acts, group, tid, sg, lane); \
}
DENSE_MMA_KERNEL(affine_dense_mma_q4, 4)
DENSE_MMA_KERNEL(affine_dense_mma_q8, 8)

#include "affine_q8_fast.inc"

kernel void affine_mma_q8_fp32_head(device const uchar *w [[buffer(0)]], device const uchar *x [[buffer(1)]],
                                    device uchar *y [[buffer(2)]], constant q4_affine_view &v [[buffer(3)]],
                                    constant ulong2 &offsets [[buffer(4)]], constant uint &tokens [[buffer(5)]],
                                    uint2 pos [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[4u * 4u * 64u];
    q8_mma_f32_splitk<4u, 4u>(w, x, y, v, offsets, tokens, scratch, pos, sg, lane);
}

kernel void affine_mma_q8_fp32_up(device const uchar *w [[buffer(0)]], device const uchar *x [[buffer(1)]],
                                  device uchar *y [[buffer(2)]], constant q4_affine_view &v [[buffer(3)]],
                                  constant ulong2 &offsets [[buffer(4)]], constant uint &tokens [[buffer(5)]],
                                  uint2 pos [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[2u * 4u * 64u];
    q8_mma_f32_splitk<2u, 4u>(w, x, y, v, offsets, tokens, scratch, pos, sg, lane);
}
