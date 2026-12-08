#include <metal_stdlib>
using namespace metal;
#include "moe.h"

// Apple GPU SIMD32: four affine groups per SIMD, eight lanes per group,
// eight adjacent activations per lane. Q4 loads one aligned word per lane.
// Splitting the affine dot into scale*dot(q,x) + bias*sum(x) avoids lifting
// each code to an individual weight, and gate/up shares both activation loads.
struct AffineRow {
    device const uchar *codes;
    device const half *scale, *bias;
    uint bits, groups;
};

static inline AffineRow affine_row(device const uchar *base, q4_affine_view v, uint row) {
    uint groups = v.cols / Q4_GROUP_SIZE;
    ulong meta = ulong(row) * groups;
    return {base + v.q.offset + meta * (8 * v.bits),
            reinterpret_cast<device const half *>(base + v.scale.offset) + meta,
            reinterpret_cast<device const half *>(base + v.bias.offset) + meta,
            v.bits, groups};
}

#ifdef M1MOE_MOE_CHAIN_SCALAR_CONTROL
template <bool Midpoint = false>
static inline float code_dot_4_word(uint q, float4 x, float4 y) {
    float4 a(q & 15u, (q >> 4) & 15u, (q >> 8) & 15u, (q >> 12) & 15u);
    float4 b((q >> 16) & 15u, (q >> 20) & 15u, (q >> 24) & 15u, q >> 28);
    if (Midpoint) {
        a += 1.5f;
        b += 1.5f;
    }
    return dot(a, x) + dot(b, y);
}
#else
// The binary16 ULP at 1024 is 1 and at 64 it is 1/16. Inserting a
// nibble into the mantissa at bit 0 or 4 respectively yields base + code
// exactly. The subtraction and FP32 widening are exact; the dot stays FP32.
template <bool Midpoint = false>
static inline float code_dot_4_word(uint q, float4 x, float4 y) {
    uint q8 = q >> 8;
    half2 n04 = as_type<half2>((q  & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    half2 n15 = as_type<half2>((q  & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    half2 n26 = as_type<half2>((q8 & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    half2 n37 = as_type<half2>((q8 & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    float4 a(n04.x, n15.x, n26.x, n37.x), b(n04.y, n15.y, n26.y, n37.y);
    if (Midpoint) {
        a += 1.5f;
        b += 1.5f;
    }
    return dot(a, x) + dot(b, y);
}
#endif

static inline float code_dot_4(device const uchar *codes, uint word, float4 x, float4 y) {
    return code_dot_4_word(reinterpret_cast<device const uint *>(codes)[word], x, y);
}

static inline float code_dot_8(device const uchar *codes, uint word, float4 x, float4 y) {
    uint2 q = reinterpret_cast<device const uint2 *>(codes)[word];
    return dot(float4(q.x & 255u, (q.x >> 8) & 255u, (q.x >> 16) & 255u, q.x >> 24), x)
         + dot(float4(q.y & 255u, (q.y >> 8) & 255u, (q.y >> 16) & 255u, q.y >> 24), y);
}

template <bool Pair, bool Q4Only = false>
static inline float2 affine_dot(AffineRow a, AffineRow b, device const float *input, uint lane) {
    device const float4 *vectors = reinterpret_cast<device const float4 *>(input);
    uint subgroup = lane >> 3;
    uint g = subgroup;
    float2 sum = 0.0f;
    for (uint base = 0; base < a.groups; base += 4, g += 4) {
        if (g < a.groups) {
            uint word = g * 8 + (lane & 7);
            float4 x = vectors[2 * word], y = vectors[2 * word + 1];
            float xs = dot(x + y, float4(1.0f));
            float qa = (Q4Only || a.bits == 4) ? code_dot_4(a.codes, word, x, y)
                                               : code_dot_8(a.codes, word, x, y);
            sum.x = fma(float(a.scale[g]), qa, fma(float(a.bias[g]), xs, sum.x));
            if (Pair) {
                float qb = (Q4Only || b.bits == 4) ? code_dot_4(b.codes, word, x, y)
                                                   : code_dot_8(b.codes, word, x, y);
                sum.y = fma(float(b.scale[g]), qb, fma(float(b.bias[g]), xs, sum.y));
            }
        }
    }
    float first = simd_sum(sum.x);
    return float2(first, Pair ? simd_sum(sum.y) : 0.0f);
}

static inline uint output_row(uint group, uint simd, uint threads) {
    return group * (threads / 32) + simd;
}

static inline float sigmoid(float x) {
    return precise::divide(1.0f, 1.0f + precise::exp(-x));
}

kernel void moe_router_project(device const uchar *resident [[buffer(0)]],
                               device const float *input [[buffer(1)]],
                               device float *logits [[buffer(2)]],
                               device float *shared_logit [[buffer(3)]],
                               constant moe_resident_views &views [[buffer(4)]],
                               device float *shared_gate [[buffer(5)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint3 threads [[threads_per_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint row = output_row(group.x, simd, threads.x);
    uint experts = views.router.rows;
    if (row > experts) return;
    AffineRow a = row == experts ? affine_row(resident, views.shared_router, 0)
                                 : affine_row(resident, views.router, row);
    float out = affine_dot<false>(a, a, input + ulong(group.y) * views.router.cols, lane).x;
    if (lane == 0) {
        if (row == experts) {
            shared_logit[group.y] = out;
            shared_gate[group.y] = sigmoid(out);
        } else {
            logits[ulong(group.y) * experts + row] = out;
        }
    }
}

// One SIMD32 per token. The whole router distribution is normalized in FP32
// before selecting, then selected probabilities are normalized a second time.
// Break ties by increasing original expert ID.
kernel void moe_router_topk(device const float *logits [[buffer(0)]],
                            device q4_router_topk *topk [[buffer(1)]],
                            constant uint &experts [[buffer(2)]],
                            uint token [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint per_lane = MOE_MAX_EXPERTS / 32;
    device const float *x = logits + ulong(token) * experts;
    float p[per_lane];
    float maximum = -INFINITY;
    #pragma unroll
    for (uint i = 0; i < per_lane; ++i) {
        uint id = i * 32 + lane;
        p[i] = id < experts ? x[id] : -INFINITY;
        maximum = max(maximum, p[i]);
    }
    maximum = simd_max(maximum);
    float total = 0.0f;
    #pragma unroll
    for (uint i = 0; i < per_lane; ++i) {
        p[i] = precise::exp(p[i] - maximum);
        total += p[i];
    }
    total = simd_sum(total);
    #pragma unroll
    for (uint i = 0; i < per_lane; ++i) {
        p[i] = i * 32 + lane < experts ? precise::divide(p[i], total) : -INFINITY;
    }
    float picked[Q4_ROUTER_K], selected_sum = 0.0f;
    for (uint k = 0; k < Q4_ROUTER_K; ++k) {
        float local = -INFINITY;
        uint id = 0xffffffffu;
        #pragma unroll
        for (uint i = 0; i < per_lane; ++i) {
            if (p[i] > local) {
                local = p[i];
                id = i * 32 + lane;
            }
        }
        float winner_score = simd_max(local);
        uint winner = simd_min(local == winner_score ? id : 0xffffffffu);
        if (lane == 0) topk[token].ids[k] = winner;
        #pragma unroll
        for (uint i = 0; i < per_lane; ++i) {
            if (i * 32 + lane == winner) p[i] = -INFINITY;
        }
        picked[k] = winner_score;
        selected_sum += winner_score;
    }
    if (lane == 0) {
        #pragma unroll
        for (uint k = 0; k < Q4_ROUTER_K; ++k)
            topk[token].weights[k] = precise::divide(picked[k], selected_sum);
    }
}

static inline ulong activated_offset(moe_shape shape, uint token, uint slot) {
    return ulong(token) * (Q4_ROUTER_K * ulong(shape.intermediate) + shape.shared_intermediate)
         + slot * ulong(shape.intermediate);
}

static inline bool present(constant moe_expert_view &expert) {
    return expert.gate_up.rows != 0 && expert.down.rows != 0;
}

kernel void moe_gate_up(device const uchar *resident [[buffer(0)]],
                        device const uchar *slab [[buffer(1)]],
                        constant moe_expert_view *experts [[buffer(2)]],
                        device const q4_router_topk *topk [[buffer(3)]],
                        device const float *input [[buffer(4)]],
                        device float *activated [[buffer(5)]],
                        constant moe_resident_views &views [[buffer(6)]],
                        constant moe_shape &shape [[buffer(7)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        uint3 threads [[threads_per_threadgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint row = output_row(group.x, simd, threads.x);
    device const float *x = input + ulong(group.y) * shape.hidden;
    float2 gu;
    if (group.z == Q4_ROUTER_K) {
        if (row >= shape.shared_intermediate) return;
        AffineRow gate = affine_row(resident, views.shared_gate, row);
        AffineRow up = affine_row(resident, views.shared_up, row);
        gu = affine_dot<true>(gate, up, x, lane);
    } else {
        if (row >= shape.intermediate) return;
        constant moe_expert_view &e = experts[topk[group.y].ids[group.z]];
        if (!present(e)) return;
        AffineRow gate = affine_row(slab, e.gate_up, 2 * row);
        AffineRow up = affine_row(slab, e.gate_up, 2 * row + 1);
        gu = affine_dot<true, true>(gate, up, x, lane);
    }
    if (lane == 0) {
        ulong offset = activated_offset(shape, group.y, group.z) + row;
        activated[offset] = (gu.x * sigmoid(gu.x)) * gu.y;
    }
}

kernel void moe_down(device const uchar *resident [[buffer(0)]],
                     device const uchar *slab [[buffer(1)]],
                     constant moe_expert_view *experts [[buffer(2)]],
                     device const q4_router_topk *topk [[buffer(3)]],
                     device const float *activated [[buffer(4)]],
                     device float *down [[buffer(5)]],
                     device float *shared [[buffer(6)]],
                     constant q4_affine_view &shared_view [[buffer(7)]],
                     constant moe_shape &shape [[buffer(8)]],
                     device uint *missing [[buffer(9)]],
                     uint3 group [[threadgroup_position_in_grid]],
                     uint3 threads [[threads_per_threadgroup]],
                     uint simd [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    // Two output rows reuse the activation loads and groupwise bias sums
    // without changing the FP32 reduction order for either row.
    uint row = output_row(group.x, simd, threads.x) * MOE_DOWN_ROWS_PER_SIMD;
    if (row >= shape.hidden) return;
    device const float *x = activated + activated_offset(shape, group.y, group.z);
    if (group.z == Q4_ROUTER_K) {
        AffineRow a = affine_row(resident, shared_view, row);
        AffineRow b = affine_row(resident, shared_view, row + 1);
        float2 result = affine_dot<true>(a, b, x, lane);
        if (lane == 0) {
            ulong y = ulong(group.y) * shape.hidden + row;
            shared[y] = result.x;
            shared[y + 1] = result.y;
            if (row == 0) {
                uint mask = 0;
                #pragma unroll
                for (uint k = 0; k < Q4_ROUTER_K; ++k)
                    if (!present(experts[topk[group.y].ids[k]])) mask |= 1u << k;
                missing[group.y] = mask;
            }
        }
    } else {
        constant moe_expert_view &e = experts[topk[group.y].ids[group.z]];
        if (!present(e)) return;
        AffineRow a = affine_row(slab, e.down, row);
        AffineRow b = affine_row(slab, e.down, row + 1);
        float2 result = affine_dot<true, true>(a, b, x, lane);
        if (lane == 0) {
            ulong y = (ulong(group.y) * Q4_ROUTER_K + group.z) * shape.hidden + row;
            down[y] = result.x;
            down[y + 1] = result.y;
        }
    }
}

kernel void moe_combine(device const q4_router_topk *topk [[buffer(0)]],
                        device const float *shared_gate [[buffer(1)]],
                        device const float *down [[buffer(2)]],
                        device const float *shared [[buffer(3)]],
                        device float *routed [[buffer(4)]],
                        device float *out [[buffer(5)]],
                        device const uint *missing [[buffer(6)]],
                        constant uint &hidden [[buffer(7)]],
                        uint2 pos [[thread_position_in_grid]]) {
    uint row = pos.x, token = pos.y;
    ulong i = ulong(token) * hidden + row;
    if (missing[token]) {
        routed[i] = NAN;
        out[i] = NAN;
        return;
    }
    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < Q4_ROUTER_K; ++k)
        sum = fma(topk[token].weights[k], down[(ulong(token) * Q4_ROUTER_K + k) * hidden + row], sum);
    routed[i] = sum;
    out[i] = fma(shared_gate[token], shared[i], sum);
}

kernel void moe_split_classify(device const q4_router_topk *topk [[buffer(0)]],
                               device const uint *ready [[buffer(1)]],
                               device const uint *eligible [[buffer(2)]],
                               device moe_split_verdict *verdicts [[buffer(3)]],
                               device uint *replay [[buffer(4)]],
                               constant uint &experts [[buffer(5)]],
                               constant uint &low_slots [[buffer(6)]],
                               constant uint &layer [[buffer(7)]],
                               constant uint &has_eligibility [[buffer(8)]],
                               uint token [[thread_position_in_grid]]) {
    device moe_split_verdict &v = verdicts[token];
    uint missing = 0;
    bool malformed = false;
    #pragma unroll
    for (uint rank = 0; rank < Q4_ROUTER_K; ++rank) {
        uint id = topk[token].ids[rank];
        v.ids[rank] = id;
        if (id >= experts) {
            missing |= 1u << rank;
            malformed = true;
            continue;
        }
        uint slot = ready[id];
        if (slot == 0xffffffffu) {
            missing |= 1u << rank;
        } else if (slot >= low_slots) {
            missing |= 1u << rank;
            malformed = true;
        }
    }
    constexpr uint bottom = 1u << (Q4_ROUTER_K - 1);
    uint midpoint = !malformed && missing == bottom && has_eligibility && eligible[token] == 1u ? bottom : 0u;
    v.layer = layer;
    v.token = token;
    v.missing_mask = missing;
    v.midpoint_mask = midpoint;
    v.replay_mask = missing & ~midpoint;
    replay[token] = v.replay_mask;
}

kernel void moe_split_combine(device const q4_router_topk *topk [[buffer(0)]],
                              device const float *shared_gate [[buffer(1)]],
                              device const float *down [[buffer(2)]],
                              device const float *shared [[buffer(3)]],
                              device float *routed [[buffer(4)]],
                              device float *out [[buffer(5)]],
                              device const uint *replay [[buffer(6)]],
                              constant uint &hidden [[buffer(7)]],
                              uint2 pos [[thread_position_in_grid]]) {
    uint row = pos.x, token = pos.y;
    ulong i = ulong(token) * hidden + row;
    if (replay[token]) {
        routed[i] = 0.0f;
        out[i] = 0.0f;
        return;
    }
    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < Q4_ROUTER_K; ++k)
        sum = fma(topk[token].weights[k], down[(ulong(token) * Q4_ROUTER_K + k) * hidden + row], sum);
    routed[i] = sum;
    out[i] = fma(shared_gate[token], shared[i], sum);
}

struct SplitAffineRow {
    device const ushort *hi, *lo;
    device const half *scale, *bias;
};

static inline SplitAffineRow split_affine_row(device const uchar *hi, device const uchar *lo,
                                               constant q4bp_matrix &m, uint row) {
    ulong codes = ulong(row) * (m.cols / 4);
    ulong meta = ulong(row) * (m.cols / Q4BP_GROUP_SIZE);
    return {reinterpret_cast<device const ushort *>(hi + m.hi.offset + codes),
            lo ? reinterpret_cast<device const ushort *>(lo + m.lo.offset + codes) : nullptr,
            reinterpret_cast<device const half *>(hi + m.scale.offset) + meta,
            reinterpret_cast<device const half *>(hi + m.bias.offset) + meta};
}

template <bool Midpoint>
static inline float split_code_dot(SplitAffineRow r, uint word, float4 x, float4 y) {
    uint hi = r.hi[word], lo = Midpoint ? 0u : r.lo[word];
    uint q = q4bp_merge4(uchar(hi), uchar(lo)) | (q4bp_merge4(uchar(hi >> 8), uchar(lo >> 8)) << 16);
    return code_dot_4_word<Midpoint>(q, x, y);
}

template <bool Midpoint>
static inline float2 split_affine_dot(SplitAffineRow a, SplitAffineRow b, uint groups,
                                      device const float *input, uint lane) {
    device const float4 *vectors = reinterpret_cast<device const float4 *>(input);
    uint g = lane >> 3;
    float2 sum = 0.0f;
    for (uint base = 0; base < groups; base += 4, g += 4) {
        if (g < groups) {
            uint word = g * 8 + (lane & 7);
            float4 x = vectors[2 * word], y = vectors[2 * word + 1];
            float xs = dot(x + y, float4(1.0f));
            float qa = split_code_dot<Midpoint>(a, word, x, y);
            sum.x = fma(float(a.scale[g]), qa, fma(float(a.bias[g]), xs, sum.x));
            float qb = split_code_dot<Midpoint>(b, word, x, y);
            sum.y = fma(float(b.scale[g]), qb, fma(float(b.bias[g]), xs, sum.y));
        }
    }
    float first = simd_sum(sum.x);
    return float2(first, simd_sum(sum.y));
}

static inline float2 split_rows(device const uchar *high, device const uchar *low,
                                device const uint *ready, device const moe_split_verdict &v, uint rank,
                                constant q4bp_geometry &layout, constant q4bp_matrix &m, uint row,
                                device const float *input, uint lane) {
    uint id = v.ids[rank];
    bool midpoint = (v.midpoint_mask & (1u << rank)) != 0;
    device const uchar *hi = high + ulong(id) * layout.hi_stride;
    device const uchar *lo = midpoint ? nullptr : low + ulong(ready[id]) * layout.lo_stride;
    SplitAffineRow a = split_affine_row(hi, lo, m, row);
    SplitAffineRow b = split_affine_row(hi, lo, m, row + 1);
    uint groups = m.cols / Q4BP_GROUP_SIZE;
    return midpoint ? split_affine_dot<true>(a, b, groups, input, lane)
                    : split_affine_dot<false>(a, b, groups, input, lane);
}

kernel void moe_split_gate_up(device const uchar *resident [[buffer(0)]],
                               device const uchar *high [[buffer(1)]],
                               device const uchar *low [[buffer(2)]],
                               device const uint *ready [[buffer(3)]],
                               device const moe_split_verdict *verdicts [[buffer(4)]],
                               constant q4bp_geometry &layout [[buffer(5)]],
                               device const float *input [[buffer(6)]],
                               device float *activated [[buffer(7)]],
                               constant moe_resident_views &views [[buffer(8)]],
                               constant moe_shape &shape [[buffer(9)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint3 threads [[threads_per_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    device const moe_split_verdict &v = verdicts[group.y];
    if (v.replay_mask) return;
    uint row = output_row(group.x, simd, threads.x);
    device const float *x = input + ulong(group.y) * shape.hidden;
    float2 gu;
    if (group.z == Q4_ROUTER_K) {
        if (row >= shape.shared_intermediate) return;
        AffineRow gate = affine_row(resident, views.shared_gate, row);
        AffineRow up = affine_row(resident, views.shared_up, row);
        gu = affine_dot<true>(gate, up, x, lane);
    } else {
        if (row >= shape.intermediate) return;
        gu = split_rows(high, low, ready, v, group.z, layout, layout.gate_up, 2 * row, x, lane);
    }
    if (lane == 0) {
        ulong offset = activated_offset(shape, group.y, group.z) + row;
        activated[offset] = (gu.x * sigmoid(gu.x)) * gu.y;
    }
}

kernel void moe_split_down(device const uchar *resident [[buffer(0)]],
                            device const uchar *high [[buffer(1)]],
                            device const uchar *low [[buffer(2)]],
                            device const uint *ready [[buffer(3)]],
                            device const moe_split_verdict *verdicts [[buffer(4)]],
                            constant q4bp_geometry &layout [[buffer(5)]],
                            device const float *activated [[buffer(6)]],
                            device float *down [[buffer(7)]],
                            device float *shared [[buffer(8)]],
                            constant q4_affine_view &shared_view [[buffer(9)]],
                            constant moe_shape &shape [[buffer(10)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint3 threads [[threads_per_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    device const moe_split_verdict &v = verdicts[group.y];
    if (v.replay_mask) return;
    uint row = output_row(group.x, simd, threads.x) * MOE_DOWN_ROWS_PER_SIMD;
    if (row >= shape.hidden) return;
    device const float *x = activated + activated_offset(shape, group.y, group.z);
    if (group.z == Q4_ROUTER_K) {
        AffineRow a = affine_row(resident, shared_view, row);
        AffineRow b = affine_row(resident, shared_view, row + 1);
        float2 result = affine_dot<true>(a, b, x, lane);
        if (lane == 0) {
            ulong y = ulong(group.y) * shape.hidden + row;
            shared[y] = result.x;
            shared[y + 1] = result.y;
        }
    } else {
        float2 result = split_rows(high, low, ready, v, group.z, layout, layout.down, row, x, lane);
        if (lane == 0) {
            ulong y = (ulong(group.y) * Q4_ROUTER_K + group.z) * shape.hidden + row;
            down[y] = result.x;
            down[y + 1] = result.y;
        }
    }
}
