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

// Expands a native affine matrix to dense FP32 [rows, cols] with the baseline decode fma(code, scale, bias).
// One thread per eight columns of a row; eight columns never straddle a group.
kernel void q4_affine_decode_f32(device const uchar *w [[buffer(0)]], device float *y [[buffer(1)]],
                                 constant q4_affine_view &v [[buffer(2)]], uint2 pos [[thread_position_in_grid]]) {
    const ulong row = pos.y, base = ulong(pos.x) * 8;
    if (row >= v.rows || base >= v.cols) return;
    const ulong groups = v.cols / Q4_GROUP_SIZE, group = row * groups + base / Q4_GROUP_SIZE;
    device const uchar *q = w + v.q.offset + row * (v.cols / 8) * v.bits;
    const float s = float(reinterpret_cast<device const half *>(w + v.scale.offset)[group]);
    const float b = float(reinterpret_cast<device const half *>(w + v.bias.offset)[group]);
    device float *out = y + row * v.cols + base;
    for (uint i = 0; i < 8; ++i) {
        const uint c = uint(base) + i;
        out[i] = fma(float(v.bits == 4 ? q4_nibble(q[c >> 1], c) : q[c]), s, b);
    }
}

#ifdef M1MOE_PACKED_AFFINE
#include "affine_packed.inc"
#else
// Group-64 layout gives each SIMD32 lane two consecutive baseline steps,
// separated by 32 columns. Hoist scale/bias across those steps and keep the
// lane's FMA chain and SIMD reduction in the original order.
template <uint Bits>
static float q4_affine_b1_row(device const uchar *q, device const half *scale, device const half *bias,
                              device const float *input, uint groups, uint lane) {
    float acc = 0;
    for (uint g = 0; g < groups; ++g) {
        const float s = float(scale[g]), b = float(bias[g]);
        uint a, z;
        if (Bits == 4) {
            const uint shift = (lane & 1u) * 4;
            // One coalesced 16-byte slab per half-group. Adjacent lanes read
            // the same byte and select opposite nibbles.
            a = (q[lane >> 1] >> shift) & 15u;
            z = (q[(lane >> 1) + 16] >> shift) & 15u;
        } else {
            a = q[lane];
            z = q[lane + 32];
        }
        const float x0 = input[lane], x1 = input[lane + 32];
        acc = fma(x0, fma(float(a), s, b), acc);
        acc = fma(x1, fma(float(z), s, b), acc);
        input += Q4_GROUP_SIZE;
        q += Q4_GROUP_SIZE * Bits / 8;
    }
    return acc;
}

kernel void q4_affine_project_b1(device const uchar *w [[buffer(0)]], device const uchar *x [[buffer(1)]],
                                 device uchar *y [[buffer(2)]], constant q4_affine_view &v [[buffer(3)]],
                                 constant ulong2 &offsets [[buffer(4)]],
                                 uint pos [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const ulong row = ulong(pos) * Q4_AFFINE_B1_ROWS + simd;
    if (row >= v.rows) return; // Entire SIMD-group agrees; other rows proceed independently.
    const uint groups = v.cols / Q4_GROUP_SIZE;
    const device uchar *q = w + v.q.offset + row * (v.cols / 8) * v.bits;
    const device half *scale = reinterpret_cast<device const half *>(w + v.scale.offset) + row * groups;
    const device half *bias = reinterpret_cast<device const half *>(w + v.bias.offset) + row * groups;
    const device float *input = reinterpret_cast<device const float *>(x + offsets.x);
    const float acc = v.bits == 4 ? q4_affine_b1_row<4>(q, scale, bias, input, groups, lane)
                                  : q4_affine_b1_row<8>(q, scale, bias, input, groups, lane);
    const float total = simd_sum(acc);
    if (lane == 0) reinterpret_cast<device float *>(y + offsets.y)[row] = total;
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

// Gate and up projections of one SwiGLU MLP in a single dispatch: act = silu(gate) * up. Each
// SIMD-group owns one output row of BOTH matrices and runs the tile kernel's lane-to-column
// assignment and ascending K order for each, so gate[t, r] and up[t, r] are bit-identical to two
// separate q4_affine_project_tile dispatches. The epilogue is df2_silu_mul's expression on those
// values, so act is bit-identical to the unfused three-dispatch sequence. F32 in, F32 out, the two
// views share one weights buffer and one input; both gate and up have the same rows and cols.
kernel void q4_affine_project_gate_up_silu_tile(device const uchar *w [[buffer(0)]], device const uchar *x [[buffer(1)]],
                                                device uchar *y [[buffer(2)]], constant q4_affine_view &vg [[buffer(3)]],
                                                constant ulong2 &offsets [[buffer(4)]], constant uint &tokens [[buffer(5)]],
                                                constant q4_affine_view &vu [[buffer(6)]],
                                                uint2 pos [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
    threadgroup float input_tile[Q4_AFFINE_BATCH_TOKENS][AFFINE_K_TILE];
    const ulong row = ulong(pos.x) * Q4_AFFINE_BATCH_ROWS + simd;
    const ulong token = ulong(pos.y) * Q4_AFFINE_BATCH_TOKENS;
    const uint count = uint(min(ulong(Q4_AFFINE_BATCH_TOKENS), ulong(tokens) - token));
    const bool live_row = row < vg.rows;
    const ulong physical_row = live_row ? row : 0;
    const ulong groups = vg.cols / Q4_GROUP_SIZE;
    const device uchar *qg = w + vg.q.offset + physical_row * (vg.cols / 8) * vg.bits;
    const device half *scale_g = reinterpret_cast<device const half *>(w + vg.scale.offset) + physical_row * groups;
    const device half *bias_g = reinterpret_cast<device const half *>(w + vg.bias.offset) + physical_row * groups;
    const device uchar *qu = w + vu.q.offset + physical_row * (vu.cols / 8) * vu.bits;
    const device half *scale_u = reinterpret_cast<device const half *>(w + vu.scale.offset) + physical_row * groups;
    const device half *bias_u = reinterpret_cast<device const half *>(w + vu.bias.offset) + physical_row * groups;
    const device float *in = reinterpret_cast<device const float *>(x + offsets.x);
    float acc_g[Q4_AFFINE_BATCH_TOKENS] = {};
    float acc_u[Q4_AFFINE_BATCH_TOKENS] = {};
    for (ulong base = 0; base < vg.cols; base += AFFINE_K_TILE) {
        const uint k = uint(min(ulong(AFFINE_K_TILE), vg.cols - base));
        for (uint i = tid; i < Q4_AFFINE_BATCH_TOKENS * AFFINE_K_TILE; i += lanes * Q4_AFFINE_BATCH_ROWS) {
            const uint t = i / AFFINE_K_TILE, c = i % AFFINE_K_TILE;
            float input = 0;
            if (t < count && c < k) input = in[(token + t) * vg.cols + base + c];
            input_tile[t][c] = input;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live_row) {
            for (uint c = lane; c < k; c += lanes) {
                const uint at = uint(base) + c;
                const uint code_g = vg.bits == 4 ? q4_nibble(qg[at >> 1], at) : qg[at];
                const uint code_u = vu.bits == 4 ? q4_nibble(qu[at >> 1], at) : qu[at];
                const float decoded_g = fma(float(code_g), float(scale_g[at / Q4_GROUP_SIZE]), float(bias_g[at / Q4_GROUP_SIZE]));
                const float decoded_u = fma(float(code_u), float(scale_u[at / Q4_GROUP_SIZE]), float(bias_u[at / Q4_GROUP_SIZE]));
                #pragma unroll
                for (uint t = 0; t < Q4_AFFINE_BATCH_TOKENS; ++t) {
                    acc_g[t] = fma(input_tile[t][c], decoded_g, acc_g[t]);
                    acc_u[t] = fma(input_tile[t][c], decoded_u, acc_u[t]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live_row) {
        device float *out = reinterpret_cast<device float *>(y + offsets.y);
        #pragma unroll
        for (uint t = 0; t < Q4_AFFINE_BATCH_TOKENS; ++t) {
            if (t >= count) break;
            const float g = simd_sum(acc_g[t]);
            const float u = simd_sum(acc_u[t]);
            if (lane == 0) out[(token + t) * vg.rows + row] = g / (1.0f + precise::exp(-g)) * u;
        }
    }
}
#endif

#include "hc_b1_fused.inc"
