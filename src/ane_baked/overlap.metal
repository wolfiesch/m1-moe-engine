#include <metal_stdlib>
using namespace metal;
#include "overlap.h"

// fp32 token-major act[t][c] -> fp16 channel-major x[c][pitch] (ANE input surface). Only the `tokens`
// logical scalars of each row are written; the row padding is never touched.
kernel void overlap_produce(device const float *act [[buffer(0)]],
                            device half *x [[buffer(1)]],
                            constant overlap_params &p [[buffer(2)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint2 l [[thread_position_in_threadgroup]]) {
    threadgroup half tile[32][33];
    uint c0 = tg.x * 32u, t0 = tg.y * 32u;
    for (uint j = l.y; j < 32u; j += 8u) {
        uint t = t0 + j, c = c0 + l.x;
        if (t < p.tokens && c < p.hidden) tile[j][l.x] = half(act[ulong(t) * p.hidden + c]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = l.y; j < 32u; j += 8u) {
        uint c = c0 + j, t = t0 + l.x;
        if (c < p.hidden && t < p.tokens) x[ulong(c) * p.pitch + t] = tile[l.x][j];
    }
}

// routed = sum_k w_k * down[t][k]  (same fma order as moe_combine), out = routed + ANE shared contribution
// (already gated on the ANE).  A token whose top-8 names an expert absent from the table is NaN in both,
// exactly like moe_combine, because moe_down only produces the miss mask in its shared (depth 8) branch.
kernel void overlap_combine(device const q4_router_topk *topk [[buffer(0)]],
                            device const float *down [[buffer(1)]],
                            device const half *y [[buffer(2)]],
                            device float *routed [[buffer(3)]],
                            device float *out [[buffer(4)]],
                            constant moe_expert_view *experts [[buffer(5)]],
                            constant overlap_params &p [[buffer(6)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint2 l [[thread_position_in_threadgroup]]) {
    threadgroup half tile[32][33];
    uint c0 = tg.x * 32u, t0 = tg.y * 32u;
    for (uint j = l.y; j < 32u; j += 8u) {
        uint c = c0 + j, t = t0 + l.x;
        if (c < p.hidden && t < p.tokens) tile[j][l.x] = y[ulong(c) * p.pitch + t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = l.y; j < 32u; j += 8u) {
        uint t = t0 + j, c = c0 + l.x;
        if (t >= p.tokens || c >= p.hidden) continue;
        ulong i = ulong(t) * p.hidden + c;
        bool missing = false;
        #pragma unroll
        for (uint k = 0; k < Q4_ROUTER_K; ++k) {
            constant moe_expert_view &e = experts[topk[t].ids[k]];
            missing |= e.gate_up.rows == 0 || e.down.rows == 0;
        }
        if (missing) {
            routed[i] = NAN;
            out[i] = NAN;
            continue;
        }
        float sum = 0.0f;
        #pragma unroll
        for (uint k = 0; k < Q4_ROUTER_K; ++k)
            sum = fma(topk[t].weights[k], down[(ulong(t) * Q4_ROUTER_K + k) * p.hidden + c], sum);
        routed[i] = sum;
        out[i] = sum + float(tile[l.x][j]);
    }
}
