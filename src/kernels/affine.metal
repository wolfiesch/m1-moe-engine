#include <metal_stdlib>
using namespace metal;
#include "affine.h"

kernel void q4_affine_project(device const uchar *w [[buffer(0)]], device const uchar *x [[buffer(1)]],
                              device uchar *y [[buffer(2)]], constant q4_affine_view &v [[buffer(3)]],
                              constant ulong2 &offsets [[buffer(4)]], constant uint2 &types [[buffer(5)]],
                              uint3 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                              uint width [[threads_per_simdgroup]]) {
    const ulong row = pos.x, t = pos.y, groups = v.cols / Q4_GROUP_SIZE;
    device const uchar *q = w + v.q.offset + row * (v.cols / 8) * v.bits;
    device const half *scale = reinterpret_cast<device const half *>(w + v.scale.offset) + row * groups;
    device const half *bias = reinterpret_cast<device const half *>(w + v.bias.offset) + row * groups;
    device const uchar *in = x + offsets.x;
    float acc = 0;
    for (uint c = lane; c < v.cols; c += width) {
        const uint code = v.bits == 4 ? q4_nibble(q[c >> 1], c) : q[c];
        const ulong ix = t * v.cols + c;
        const float a = types.x == Q4_DTYPE_F32 ? reinterpret_cast<device const float *>(in)[ix]
                                                : float(reinterpret_cast<device const half *>(in)[ix]);
        acc = fma(a, fma(float(code), float(scale[c / Q4_GROUP_SIZE]), float(bias[c / Q4_GROUP_SIZE])), acc);
    }
    const float total = simd_sum(acc);
    if (lane == 0) {
        device uchar *out = y + offsets.y;
        const ulong ix = t * v.rows + row;
        if (types.y == Q4_DTYPE_F32) reinterpret_cast<device float *>(out)[ix] = total;
        else reinterpret_cast<device half *>(out)[ix] = half(total);
    }
}

// Each group computes a [token tile, row tile] of the output. It loads each
// input tile once for four output rows; each SIMD-group owns one output row
// and decodes each of its weights once for all eight token accumulators.
// Keep the GEMV lane-to-column assignment and ascending K order so that
// each output row, not just its final cast, uses identical FP32 arithmetic.
enum { AFFINE_K_TILE = 256 };
kernel void q4_affine_project_tile(device const uchar *w [[buffer(0)]], device const uchar *x [[buffer(1)]],
                                   device uchar *y [[buffer(2)]], constant q4_affine_view &v [[buffer(3)]],
                                   constant ulong2 &offsets [[buffer(4)]], constant uint2 &types [[buffer(5)]],
                                   constant uint &tokens [[buffer(6)]],
                                   uint2 pos [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
    threadgroup float input_tile[Q4_AFFINE_BATCH_TOKENS][AFFINE_K_TILE];
    const ulong row = ulong(pos.x) * Q4_AFFINE_BATCH_ROWS + simd;
    const ulong token = ulong(pos.y) * Q4_AFFINE_BATCH_TOKENS;
    const uint count = uint(min(ulong(Q4_AFFINE_BATCH_TOKENS), ulong(tokens) - token));
    const bool live_row = row < v.rows;
    const ulong physical_row = live_row ? row : 0;
    const ulong groups = v.cols / Q4_GROUP_SIZE;
    const device uchar *q = w + v.q.offset + physical_row * (v.cols / 8) * v.bits;
    const device half *scale = reinterpret_cast<device const half *>(w + v.scale.offset) + physical_row * groups;
    const device half *bias = reinterpret_cast<device const half *>(w + v.bias.offset) + physical_row * groups;
    const device uchar *in = x + offsets.x;
    float acc[Q4_AFFINE_BATCH_TOKENS] = {};
    for (ulong base = 0; base < v.cols; base += AFFINE_K_TILE) {
        const uint k = uint(min(ulong(AFFINE_K_TILE), v.cols - base));
        for (uint i = tid; i < Q4_AFFINE_BATCH_TOKENS * AFFINE_K_TILE; i += lanes * Q4_AFFINE_BATCH_ROWS) {
            const uint t = i / AFFINE_K_TILE, c = i % AFFINE_K_TILE;
            float input = 0;
            if (t < count && c < k) {
                const ulong idx = (token + t) * v.cols + base + c;
                input = types.x == Q4_DTYPE_F32 ? reinterpret_cast<device const float *>(in)[idx]
                                                : float(reinterpret_cast<device const half *>(in)[idx]);
            }
            input_tile[t][c] = input;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live_row) {
            for (uint c = lane; c < k; c += lanes) {
                const uint at = uint(base) + c;
                const uint code = v.bits == 4 ? q4_nibble(q[at >> 1], at) : q[at];
                const float decoded = fma(float(code), float(scale[at / Q4_GROUP_SIZE]), float(bias[at / Q4_GROUP_SIZE]));
                #pragma unroll
                for (uint t = 0; t < Q4_AFFINE_BATCH_TOKENS; ++t)
                    acc[t] = fma(input_tile[t][c], decoded, acc[t]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live_row) {
        device uchar *out = y + offsets.y;
        #pragma unroll
        for (uint t = 0; t < Q4_AFFINE_BATCH_TOKENS; ++t) {
            if (t >= count) break;
            const float total = simd_sum(acc[t]);
            if (lane == 0) {
                const ulong idx = (token + t) * v.rows + row;
                if (types.y == Q4_DTYPE_F32) reinterpret_cast<device float *>(out)[idx] = total;
                else reinterpret_cast<device half *>(out)[idx] = half(total);
            }
        }
    }
}
