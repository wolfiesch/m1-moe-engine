#include <metal_stdlib>
using namespace metal;
#include "../../include/q4_contract.h"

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
