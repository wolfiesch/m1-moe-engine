#ifndef M1MOE_AFFINE_Q4_FAST_INC
#define M1MOE_AFFINE_Q4_FAST_INC

#include <metal_simdgroup_matrix>

static inline uint q4_frag_row(uint lane) {
    return ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
}

static inline uint q4_frag_col(uint lane) {
    return ((lane >> 1) & 4u) | ((lane & 1u) << 1);
}

// Each threadgroup covers FragsPerSG * 8 output rows and up to 8 tokens. Split
// interleaved K groups across SIMD-groups and reduce once after the MMA loop.
// A single activation fragment serves every weight fragment, including both
// projections in fused SwiGLU. Only the stored scale and bias are half.
template <uint SimdsPerTG, uint FragsPerSG, bool Fused>
static inline void q4_mma_f32_splitk_impl(device const uchar *w, device const uchar *x, device uchar *y,
                                          constant q4_affine_view &vg, constant q4_affine_view &vu,
                                          ulong2 offsets, uint tokens, threadgroup float *scratch,
                                          uint2 pos, uint sg, uint lane) {
    constexpr uint Planes = Fused ? 2u : 1u;
    constexpr uint Frags = Planes * FragsPerSG;
    const uint tokenBase = pos.y * 8u;
    const uint tileTokens = min(8u, tokens - tokenBase);
    const uint m = q4_frag_row(lane), t = q4_frag_col(lane);
    const ulong firstRow = ulong(pos.x) * (FragsPerSG * 8u);
    const ulong groups = vg.cols / Q4_GROUP_SIZE;
    const ulong qstride = ulong(vg.cols / 8) * 4u;
    device const float *in = reinterpret_cast<device const float *>(x + offsets.x) + ulong(tokenBase) * vg.cols;
    device float *out = reinterpret_cast<device float *>(y + offsets.y) + ulong(tokenBase) * vg.rows;

    device const uchar *q[Frags];
    device const half *s[Frags], *b[Frags];
    simdgroup_float8x8 totals[Frags];
    #pragma unroll
    for (uint j = 0; j < Frags; ++j) {
        constant q4_affine_view &v = j % Planes == 0 ? vg : vu;
        const ulong row = firstRow + m + (j / Planes) * 8u;
        const ulong safeRow = row < vg.rows ? row : 0;
        q[j] = w + v.q.offset + safeRow * qstride;
        s[j] = reinterpret_cast<device const half *>(w + v.scale.offset) + safeRow * groups;
        b[j] = reinterpret_cast<device const half *>(w + v.bias.offset) + safeRow * groups;
        totals[j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    const bool t0Valid = t < tileTokens, t1Valid = t + 1u < tileTokens;
    device const float *in0 = t0Valid ? in + ulong(t) * vg.cols + m : in;
    device const float *in1 = t1Valid ? in + ulong(t + 1u) * vg.cols + m : in;
    for (ulong g = sg; g < groups; g += SimdsPerTG) {
        float scale[Frags], bias[Frags];
        #pragma unroll
        for (uint j = 0; j < Frags; ++j) {
            scale[j] = float(s[j][g]);
            bias[j] = float(b[j][g]);
        }
        const ulong base = g * Q4_GROUP_SIZE;
        #pragma unroll
        for (uint kk = 0; kk < Q4_GROUP_SIZE; kk += 8) {
            simdgroup_float8x8 act;
            act.thread_elements()[0] = t0Valid ? in0[base + kk] : 0.0f;
            act.thread_elements()[1] = t1Valid ? in1[base + kk] : 0.0f;
            const ulong k = base + kk + t; // Even K: one byte is exactly this lane's two codes.
            #pragma unroll
            for (uint j = 0; j < Frags; ++j) {
                const uint p = q[j][k >> 1];
                simdgroup_float8x8 weights;
                weights.thread_elements()[0] = fma(float(p & 15u), scale[j], bias[j]);
                weights.thread_elements()[1] = fma(float(p >> 4), scale[j], bias[j]);
                simdgroup_multiply_accumulate(totals[j], weights, act, totals[j]);
            }
        }
    }

    const uint laneIdx = lane * 2u;
    #pragma unroll
    for (uint j = 0; j < Frags; ++j) {
        const uint idx = (sg * Frags + j) * 64u + laneIdx;
        scratch[idx] = totals[j].thread_elements()[0];
        scratch[idx + 1u] = totals[j].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        #pragma unroll
        for (uint j = 0; j < FragsPerSG; ++j) {
            const ulong row = firstRow + m + j * 8u;
            if (row >= vg.rows) continue;
            float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
            #pragma unroll
            for (uint k = 0; k < SimdsPerTG; ++k) {
                const uint idx = (k * Frags + j * Planes) * 64u + laneIdx;
                g0 += scratch[idx];
                g1 += scratch[idx + 1u];
                if (Fused) {
                    u0 += scratch[idx + 64u];
                    u1 += scratch[idx + 65u];
                }
            }
            if (t0Valid) out[ulong(t) * vg.rows + row] = Fused ? g0 / (1.0f + precise::exp(-g0)) * u0 : g0;
            if (t1Valid) out[ulong(t + 1u) * vg.rows + row] = Fused ? g1 / (1.0f + precise::exp(-g1)) * u1 : g1;
        }
    }
}

template <uint SimdsPerTG, uint FragsPerSG>
static inline void q4_mma_f32_splitk(device const uchar *w, device const uchar *x, device uchar *y,
                                     constant q4_affine_view &v, ulong2 offsets, uint tokens,
                                     threadgroup float *scratch, uint2 pos, uint sg, uint lane) {
    q4_mma_f32_splitk_impl<SimdsPerTG, FragsPerSG, false>(w, x, y, v, v, offsets, tokens, scratch, pos, sg, lane);
}

template <uint SimdsPerTG, uint FragsPerSG>
static inline void q4_gate_up_silu_mma_f32_splitk(device const uchar *w, device const uchar *x, device uchar *y,
                                                  constant q4_affine_view &vg, constant q4_affine_view &vu,
                                                  ulong2 offsets, uint tokens, threadgroup float *scratch,
                                                  uint2 pos, uint sg, uint lane) {
    q4_mma_f32_splitk_impl<SimdsPerTG, FragsPerSG, true>(w, x, y, vg, vu, offsets, tokens, scratch, pos, sg, lane);
}

// A single output row per threadgroup exposes more parallelism for tiny M.
// Each lane decodes eight adjacent weights once for all tokens in the tile.
template <uint SimdsPerTG>
static inline void q4_direct_splitk_1row(device const uchar *w, device const uchar *x, device uchar *y,
                                         constant q4_affine_view &v, ulong2 offsets, uint tokens,
                                         threadgroup float *partials, uint2 pos, uint sg, uint lane) {
    const ulong row = ulong(pos.x);
    const uint tokenBase = pos.y * 8u;
    const uint tileTokens = min(8u, tokens - tokenBase);
    const uint groups = v.cols / Q4_GROUP_SIZE;
    device const uchar *q = w + v.q.offset + row * (ulong(v.cols) / 2u);
    device const half *scale = reinterpret_cast<device const half *>(w + v.scale.offset) + row * groups;
    device const half *bias = reinterpret_cast<device const half *>(w + v.bias.offset) + row * groups;
    device const float *in = reinterpret_cast<device const float *>(x + offsets.x) + ulong(tokenBase) * v.cols;
    device float *out = reinterpret_cast<device float *>(y + offsets.y) + ulong(tokenBase) * v.rows;
    const bool qa = (v.q.offset & 3u) == 0, xa = (offsets.x & 15u) == 0;
    float acc[8] = {};
    const uint tid = sg * 32u + lane;
    constexpr uint stride = SimdsPerTG * 4u;
    for (uint g = tid >> 3; g < groups; g += stride) {
        const uint word = g * 8u + (tid & 7u);
        device const uchar *p = q + ulong(word) * 4u;
        const uchar4 packed = qa ? *reinterpret_cast<device const uchar4 *>(p) : uchar4(p[0], p[1], p[2], p[3]);
        const uint4 lo = uint4(packed) & 15u, hi = uint4(packed) >> 4;
        const float4 s = float4(float(scale[g])), b = float4(float(bias[g]));
        const float4 w0 = fma(float4(lo.x, hi.x, lo.y, hi.y), s, b);
        const float4 w1 = fma(float4(lo.z, hi.z, lo.w, hi.w), s, b);
        const ulong col = ulong(word) * 8u;
        for (uint t = 0; t < tileTokens; ++t) {
            device const float *xp = in + ulong(t) * v.cols + col;
            const float4 x0 = xa ? *reinterpret_cast<device const float4 *>(xp)
                                 : float4(xp[0], xp[1], xp[2], xp[3]);
            const float4 x1 = xa ? *reinterpret_cast<device const float4 *>(xp + 4)
                                 : float4(xp[4], xp[5], xp[6], xp[7]);
            acc[t] += dot(w0, x0) + dot(w1, x1);
        }
    }
    for (uint t = 0; t < tileTokens; ++t) {
        const float sum = simd_sum(acc[t]);
        if (lane == 0) partials[sg * 8u + t] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < tileTokens) {
        float total = 0.0f;
        #pragma unroll
        for (uint k = 0; k < SimdsPerTG; ++k) total += partials[k * 8u + lane];
        out[ulong(lane) * v.rows + row] = total;
    }
}

#endif
