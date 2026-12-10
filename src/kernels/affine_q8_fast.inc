#ifndef M1MOE_AFFINE_Q8_FAST_INC
#define M1MOE_AFFINE_Q8_FAST_INC

#include <metal_simdgroup_matrix>

// Pure-FP32 multi-row Q8 group-64 projections for Apple Silicon SIMD32 GPUs.
// Weights are decoded in exact FP32: fma(float(code), float(scale), float(bias))
// and multiplied against FP32 activations with FP32 accumulation (no half rounding).
// Split-K across SIMD-groups inside each threadgroup eliminates inner-loop barriers,
// saturates GPU cores on small/medium M shapes, and reduces FP32 summation depth.

static inline uint q8_frag_row(uint lane) {
    return ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
}

static inline uint q8_frag_col(uint lane) {
    return ((lane >> 1) & 4u) | ((lane & 1u) << 1);
}

static inline uint2 q8_load_u2_safe(device const uchar *p, bool aligned8) {
    if (aligned8) return *reinterpret_cast<device const uint2 *>(p);
    const uint w0 = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
    const uint w1 = uint(p[4]) | (uint(p[5]) << 8) | (uint(p[6]) << 16) | (uint(p[7]) << 24);
    return uint2(w0, w1);
}

// Each threadgroup computes (FragsPerSG * 8) output rows x up to 8 tokens (grid.y tiles tokens).
// SimdsPerTG SIMD-groups split the K groups interleaved (g = sg; g += SimdsPerTG), reading each
// Q8 weight block once across all tokens in the tile, then reduce once in threadgroup memory.
template <uint SimdsPerTG, uint FragsPerSG>
static inline void q8_mma_f32_splitk(device const uchar *w, device const uchar *x, device uchar *y,
                                     constant q4_affine_view &v, ulong2 offsets, uint tokens,
                                     threadgroup float *scratch, uint2 pos, uint sg, uint lane) {
    const uint tokenBase = pos.y * 8u;
    const uint tileTokens = min(8u, tokens - tokenBase);
    const uint m = q8_frag_row(lane), t = q8_frag_col(lane);
    const ulong firstRow = ulong(pos.x) * (FragsPerSG * 8u);
    const ulong groups = v.cols / Q4_GROUP_SIZE;
    const ulong qstride = ulong(v.cols);
    const bool aligned2 = (v.q.offset & 1u) == 0;
    device const float *in = reinterpret_cast<device const float *>(x + offsets.x) + ulong(tokenBase) * v.cols;
    device float *out = reinterpret_cast<device float *>(y + offsets.y) + ulong(tokenBase) * v.rows;

    device const uchar *q[FragsPerSG];
    device const half *s[FragsPerSG], *b[FragsPerSG];
    bool valid[FragsPerSG];
    simdgroup_float8x8 totals[FragsPerSG];
    #pragma unroll
    for (uint j = 0; j < FragsPerSG; ++j) {
        const ulong row = firstRow + m + j * 8u;
        valid[j] = row < v.rows;
        const ulong safeRow = valid[j] ? row : 0;
        q[j] = w + v.q.offset + safeRow * qstride;
        s[j] = reinterpret_cast<device const half *>(w + v.scale.offset) + safeRow * groups;
        b[j] = reinterpret_cast<device const half *>(w + v.bias.offset) + safeRow * groups;
        totals[j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    const bool t0Valid = t < tileTokens;
    const bool t1Valid = (t + 1u) < tileTokens;
    device const float *in0 = t0Valid ? in + ulong(t) * v.cols + m : in;
    device const float *in1 = t1Valid ? in + ulong(t + 1u) * v.cols + m : in;

    for (ulong g = sg; g < groups; g += SimdsPerTG) {
        float scale[FragsPerSG], bias[FragsPerSG];
        #pragma unroll
        for (uint j = 0; j < FragsPerSG; ++j) {
            scale[j] = float(s[j][g]);
            bias[j] = float(b[j][g]);
        }
        const ulong base = g * Q4_GROUP_SIZE;
        #pragma unroll
        for (uint kk = 0; kk < Q4_GROUP_SIZE; kk += 8) {
            simdgroup_float8x8 act;
            act.thread_elements()[0] = t0Valid ? in0[base + kk] : 0.0f;
            act.thread_elements()[1] = t1Valid ? in1[base + kk] : 0.0f;
            const ulong k = base + kk + t;
            #pragma unroll
            for (uint j = 0; j < FragsPerSG; ++j) {
                uint lo, hi;
                if (aligned2) {
                    const ushort p = *reinterpret_cast<device const ushort *>(q[j] + k);
                    lo = p & 255u;
                    hi = p >> 8;
                } else {
                    lo = q[j][k];
                    hi = q[j][k + 1u];
                }
                simdgroup_float8x8 weights;
                weights.thread_elements()[0] = fma(float(lo), scale[j], bias[j]);
                weights.thread_elements()[1] = fma(float(hi), scale[j], bias[j]);
                simdgroup_multiply_accumulate(totals[j], weights, act, totals[j]);
            }
        }
    }

    const uint baseIdx = (sg * FragsPerSG) * 64u + lane * 2u;
    #pragma unroll
    for (uint j = 0; j < FragsPerSG; ++j) {
        scratch[baseIdx + j * 64u + 0u] = totals[j].thread_elements()[0];
        scratch[baseIdx + j * 64u + 1u] = totals[j].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        #pragma unroll
        for (uint j = 0; j < FragsPerSG; ++j) {
            const ulong row = firstRow + m + j * 8u;
            if (!valid[j]) continue;
            float sum0 = 0.0f, sum1 = 0.0f;
            #pragma unroll
            for (uint k = 0; k < SimdsPerTG; ++k) {
                sum0 += scratch[(k * FragsPerSG + j) * 64u + lane * 2u + 0u];
                sum1 += scratch[(k * FragsPerSG + j) * 64u + lane * 2u + 1u];
            }
            if (t0Valid) out[ulong(t) * v.rows + row] = sum0;
            if (t1Valid) out[ulong(t + 1u) * v.rows + row] = sum1;
        }
    }
}

// Direct-L1 packed Q8 Split-K for small-row / large-K projections (e.g., 4x8192, 32x2048).
// SimdsPerTG SIMD-groups cooperate on a single output row across up to 8 tokens (grid.y tiles tokens),
// reading each 8-byte Q8 code word once for all tileTokens rows, with 1 barrier at the end.
template <uint SimdsPerTG>
static inline void q8_direct_splitk_1row(device const uchar *w, device const uchar *x, device uchar *y,
                                         constant q4_affine_view &v, ulong2 offsets, uint tokens,
                                         threadgroup float *partials, uint2 pos, uint sg, uint lane) {
    const ulong row = ulong(pos.x);
    const uint tokenBase = pos.y * 8u;
    const uint tileTokens = min(8u, tokens - tokenBase);
    const uint groups = v.cols / Q4_GROUP_SIZE;
    device const uchar *q = w + v.q.offset + row * ulong(v.cols);
    device const half *scale = reinterpret_cast<device const half *>(w + v.scale.offset) + row * groups;
    device const half *bias = reinterpret_cast<device const half *>(w + v.bias.offset) + row * groups;
    device const float *in = reinterpret_cast<device const float *>(x + offsets.x) + ulong(tokenBase) * v.cols;
    device float *out = reinterpret_cast<device float *>(y + offsets.y) + ulong(tokenBase) * v.rows;
    const bool qa = (v.q.offset & 7u) == 0;
    const bool xa = (offsets.x & 15u) == 0;
    float acc[8] = {};
    const uint tid = sg * 32u + lane;
    constexpr uint stride = SimdsPerTG * 4u;
    for (uint g = tid >> 3; g < groups; g += stride) {
        const uint word = g * 8u + (tid & 7u);
        const uint2 words = q8_load_u2_safe(q + ulong(word) * 8u, qa);
        const float4 c0 = float4(as_type<uchar4>(words.x));
        const float4 c1 = float4(as_type<uchar4>(words.y));
        const float s = float(scale[g]), b = float(bias[g]);
        const ulong col = ulong(word) * 8u;
        for (uint t = 0; t < tileTokens; ++t) {
            device const float *xp = in + ulong(t) * v.cols + col;
            const float4 x0 = xa ? *reinterpret_cast<device const float4 *>(xp)
                                 : float4(xp[0], xp[1], xp[2], xp[3]);
            const float4 x1 = xa ? *reinterpret_cast<device const float4 *>(xp + 4)
                                 : float4(xp[4], xp[5], xp[6], xp[7]);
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
        for (uint k = 0; k < SimdsPerTG; ++k) total += partials[k * 8u + lane];
        out[ulong(lane) * v.rows + row] = total;
    }
}

// Pure-FP32 Q8 Split-K MMA fused SwiGLU (gate + up + silu * mul) sharing activation loads.
// Matches q8_mma_f32_splitk<SimdsPerTG, FragsPerSG> per-row reduction order bitwise.
template <uint SimdsPerTG, uint FragsPerSG>
static inline void q8_gate_up_silu_mma_f32_splitk(device const uchar *w, device const uchar *x, device uchar *y,
                                                  constant q4_affine_view &vg, constant q4_affine_view &vu,
                                                  ulong2 offsets, uint tokens, threadgroup float *scratch,
                                                  uint2 pos, uint sg, uint lane) {
    const uint tokenBase = pos.y * 8u;
    const uint tileTokens = min(8u, tokens - tokenBase);
    const uint m = q8_frag_row(lane), t = q8_frag_col(lane);
    const ulong firstRow = ulong(pos.x) * (FragsPerSG * 8u);
    const ulong groups = vg.cols / Q4_GROUP_SIZE;
    const ulong qstride = ulong(vg.cols);
    const bool alignedG = (vg.q.offset & 1u) == 0;
    const bool alignedU = (vu.q.offset & 1u) == 0;
    device const float *in = reinterpret_cast<device const float *>(x + offsets.x) + ulong(tokenBase) * vg.cols;
    device float *out = reinterpret_cast<device float *>(y + offsets.y) + ulong(tokenBase) * vg.rows;

    device const uchar *qg[FragsPerSG], *qu[FragsPerSG];
    device const half *sgp[FragsPerSG], *bgp[FragsPerSG], *sup[FragsPerSG], *bup[FragsPerSG];
    bool valid[FragsPerSG];
    simdgroup_float8x8 totG[FragsPerSG], totU[FragsPerSG];
    #pragma unroll
    for (uint j = 0; j < FragsPerSG; ++j) {
        const ulong row = firstRow + m + j * 8u;
        valid[j] = row < vg.rows;
        const ulong safeRow = valid[j] ? row : 0;
        qg[j]  = w + vg.q.offset + safeRow * qstride;
        sgp[j] = reinterpret_cast<device const half *>(w + vg.scale.offset) + safeRow * groups;
        bgp[j] = reinterpret_cast<device const half *>(w + vg.bias.offset)  + safeRow * groups;
        qu[j]  = w + vu.q.offset + safeRow * qstride;
        sup[j] = reinterpret_cast<device const half *>(w + vu.scale.offset) + safeRow * groups;
        bup[j] = reinterpret_cast<device const half *>(w + vu.bias.offset)  + safeRow * groups;
        totG[j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        totU[j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    const bool t0Valid = t < tileTokens;
    const bool t1Valid = (t + 1u) < tileTokens;
    device const float *in0 = t0Valid ? in + ulong(t) * vg.cols + m : in;
    device const float *in1 = t1Valid ? in + ulong(t + 1u) * vg.cols + m : in;

    for (ulong g = sg; g < groups; g += SimdsPerTG) {
        float scG[FragsPerSG], biG[FragsPerSG], scU[FragsPerSG], biU[FragsPerSG];
        #pragma unroll
        for (uint j = 0; j < FragsPerSG; ++j) {
            scG[j] = float(sgp[j][g]); biG[j] = float(bgp[j][g]);
            scU[j] = float(sup[j][g]); biU[j] = float(bup[j][g]);
        }
        const ulong base = g * Q4_GROUP_SIZE;
        #pragma unroll
        for (uint kk = 0; kk < Q4_GROUP_SIZE; kk += 8) {
            simdgroup_float8x8 act;
            act.thread_elements()[0] = t0Valid ? in0[base + kk] : 0.0f;
            act.thread_elements()[1] = t1Valid ? in1[base + kk] : 0.0f;
            const ulong k = base + kk + t;
            #pragma unroll
            for (uint j = 0; j < FragsPerSG; ++j) {
                uint loG, hiG, loU, hiU;
                if (alignedG) {
                    const ushort p = *reinterpret_cast<device const ushort *>(qg[j] + k);
                    loG = p & 255u; hiG = p >> 8;
                } else {
                    loG = qg[j][k]; hiG = qg[j][k + 1u];
                }
                if (alignedU) {
                    const ushort p = *reinterpret_cast<device const ushort *>(qu[j] + k);
                    loU = p & 255u; hiU = p >> 8;
                } else {
                    loU = qu[j][k]; hiU = qu[j][k + 1u];
                }
                simdgroup_float8x8 wG, wU;
                wG.thread_elements()[0] = fma(float(loG), scG[j], biG[j]);
                wG.thread_elements()[1] = fma(float(hiG), scG[j], biG[j]);
                wU.thread_elements()[0] = fma(float(loU), scU[j], biU[j]);
                wU.thread_elements()[1] = fma(float(hiU), scU[j], biU[j]);
                simdgroup_multiply_accumulate(totG[j], wG, act, totG[j]);
                simdgroup_multiply_accumulate(totU[j], wU, act, totU[j]);
            }
        }
    }

    const uint baseIdx = (sg * (2u * FragsPerSG)) * 64u + lane * 2u;
    #pragma unroll
    for (uint j = 0; j < FragsPerSG; ++j) {
        scratch[baseIdx + (2u * j + 0u) * 64u + 0u] = totG[j].thread_elements()[0];
        scratch[baseIdx + (2u * j + 0u) * 64u + 1u] = totG[j].thread_elements()[1];
        scratch[baseIdx + (2u * j + 1u) * 64u + 0u] = totU[j].thread_elements()[0];
        scratch[baseIdx + (2u * j + 1u) * 64u + 1u] = totU[j].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        #pragma unroll
        for (uint j = 0; j < FragsPerSG; ++j) {
            const ulong row = firstRow + m + j * 8u;
            if (!valid[j]) continue;
            float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
            #pragma unroll
            for (uint k = 0; k < SimdsPerTG; ++k) {
                const uint kBase = (k * (2u * FragsPerSG)) * 64u + lane * 2u;
                g0 += scratch[kBase + (2u * j + 0u) * 64u + 0u];
                g1 += scratch[kBase + (2u * j + 0u) * 64u + 1u];
                u0 += scratch[kBase + (2u * j + 1u) * 64u + 0u];
                u1 += scratch[kBase + (2u * j + 1u) * 64u + 1u];
            }
            if (t0Valid) out[ulong(t) * vg.rows + row] = g0 / (1.0f + precise::exp(-g0)) * u0;
            if (t1Valid) out[ulong(t + 1u) * vg.rows + row] = g1 / (1.0f + precise::exp(-g1)) * u1;
        }
    }
}

#endif
