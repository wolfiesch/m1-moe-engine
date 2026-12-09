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

enum DecodeMode { Exact, Mid3, Mid2 };

template <DecodeMode Mode>
static inline float code_midpoint() {
    return Mode == Mid2 ? 1.5f : Mode == Mid3 ? 0.5f : 0.0f;
}

#ifdef M1MOE_MOE_CHAIN_SCALAR_CONTROL
template <DecodeMode Mode = Exact>
static inline float code_dot_4_word(uint q, float4 x, float4 y) {
    float4 a(q & 15u, (q >> 4) & 15u, (q >> 8) & 15u, (q >> 12) & 15u);
    float4 b((q >> 16) & 15u, (q >> 20) & 15u, (q >> 24) & 15u, q >> 28);
    if (Mode != Exact) {
        a += code_midpoint<Mode>();
        b += code_midpoint<Mode>();
    }
    return dot(a, x) + dot(b, y);
}
#else
// The binary16 ULP at 1024 is 1 and at 64 it is 1/16. Inserting a
// nibble into the mantissa at bit 0 or 4 respectively yields base + code
// exactly. The subtraction and FP32 widening are exact; the dot stays FP32.
template <DecodeMode Mode = Exact>
static inline float code_dot_4_word(uint q, float4 x, float4 y) {
    uint q8 = q >> 8;
    half2 n04 = as_type<half2>((q  & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    half2 n15 = as_type<half2>((q  & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    half2 n26 = as_type<half2>((q8 & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    half2 n37 = as_type<half2>((q8 & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    float4 a(n04.x, n15.x, n26.x, n37.x), b(n04.y, n15.y, n26.y, n37.y);
    if (Mode != Exact) {
        a += code_midpoint<Mode>();
        b += code_midpoint<Mode>();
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

static inline uint native_missing(constant moe_expert_view *experts, device const q4_router_topk &routes) {
    uint mask = 0;
    #pragma unroll
    for (uint k = 0; k < Q4_ROUTER_K; ++k)
        if (!present(experts[routes.ids[k]])) mask |= 1u << k;
    return mask;
}

#ifdef M1MOE_MOE_BENCH_STAGES
constant bool scalar_shared_only [[function_constant(0)]];
#endif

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
    #ifdef M1MOE_MOE_BENCH_STAGES
    if (is_function_constant_defined(scalar_shared_only) && scalar_shared_only) group.z = Q4_ROUTER_K;
    #endif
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
    #ifdef M1MOE_MOE_BENCH_STAGES
    if (is_function_constant_defined(scalar_shared_only) && scalar_shared_only) group.z = Q4_ROUTER_K;
    #endif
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
            if (row == 0) missing[group.y] = native_missing(experts, topk[group.y]);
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
                               device const uint *high_present [[buffer(9)]],
                               constant uint &has_presence [[buffer(10)]],
                               constant uint &policy [[buffer(11)]],
                               uint token [[thread_position_in_grid]]) {
    device moe_split_verdict &v = verdicts[token];
    uint missing = 0;
    bool malformed = false;
    #pragma unroll
    for (uint rank = 0; rank < Q4_ROUTER_K; ++rank) {
        uint id = topk[token].ids[rank];
        v.ids[rank] = id;
        if (id >= experts || (has_presence && high_present[id] != 1u)) {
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
    uint midpoint = 0;
    if (!malformed) {
        if (policy == MOE_SPLIT_RESEARCH_ACTUAL_MISSES) midpoint = missing;
        else if (missing == bottom && has_eligibility && eligible[token] == 1u) midpoint = bottom;
    }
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
                              device const moe_split_verdict *verdicts [[buffer(6)]],
                              constant uint &hidden [[buffer(7)]],
                              constant float &midpoint_gain [[buffer(8)]],
                              uint2 pos [[thread_position_in_grid]]) {
    uint row = pos.x, token = pos.y;
    ulong i = ulong(token) * hidden + row;
    if (verdicts[token].replay_mask) {
        routed[i] = 0.0f;
        out[i] = 0.0f;
        return;
    }
    float sum = 0.0f;
    const uint mid_mask = verdicts[token].midpoint_mask;
    #pragma unroll
    for (uint k = 0; k < Q4_ROUTER_K; ++k) {
        float w = topk[token].weights[k];
        if (mid_mask & (1u << k)) w *= midpoint_gain;
        sum = fma(w, down[(ulong(token) * Q4_ROUTER_K + k) * hidden + row], sum);
    }
    routed[i] = sum;
    out[i] = fma(shared_gate[token], shared[i], sum);
}

struct RowMeta {
    device const uchar *scale, *bias;
    float scale_step, bias_step;
};

template <bool Superscale>
static inline RowMeta split_meta(device const uchar *hi, constant q4bp_matrix &m, uint row) {
    ulong meta = ulong(row) * (m.cols / Q4BP_GROUP_SIZE);
    if (Superscale) {
        float sa = reinterpret_cast<device const half *>(hi + m.scale_max.offset)[row];
        float ba = reinterpret_cast<device const half *>(hi + m.bias_max.offset)[row];
        return {hi + m.scale.offset + meta, hi + m.bias.offset + meta, sa * (1.0f / 255.0f), ba * (1.0f / 127.0f)};
    }
    return {hi + m.scale.offset + 2 * meta, hi + m.bias.offset + 2 * meta, 0.0f, 0.0f};
}

template <bool Superscale>
static inline float2 group_meta(RowMeta m, uint group) {
    if (Superscale)
        return {float(m.scale[group]) * m.scale_step, float(as_type<char>(m.bias[group])) * m.bias_step};
    return {reinterpret_cast<device const half *>(m.scale)[group],
            reinterpret_cast<device const half *>(m.bias)[group]};
}

struct SplitAffineRow {
    device const uchar *hi, *lo;
    RowMeta meta;
};

template <bool Superscale>
static inline SplitAffineRow split_affine_row(device const uchar *hi, device const uchar *lo,
                                               constant q4bp_matrix &m, uint row) {
    ulong codes = ulong(row) * (m.cols / 4);
    return {hi + m.hi.offset + codes, lo ? lo + m.lo.offset + (Superscale ? codes / 2 : codes) : nullptr,
            split_meta<Superscale>(hi, m, row)};
}

template <DecodeMode Mode>
static inline uint split_code_word(device const uchar *high, device const uchar *low, uint word) {
    uint hi = reinterpret_cast<device const ushort *>(high)[word];
    if (Mode == Mid3) {
        uint lo = low[word];
        return q4bp_merge3(uchar(hi), uchar(lo & 15u)) | (q4bp_merge3(uchar(hi >> 8), uchar(lo >> 4)) << 16);
    }
    uint lo = Mode == Mid2 ? 0u : reinterpret_cast<device const ushort *>(low)[word];
    return q4bp_merge4(uchar(hi), uchar(lo)) | (q4bp_merge4(uchar(hi >> 8), uchar(lo >> 8)) << 16);
}

template <bool Superscale, DecodeMode Mode>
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
            float2 ma = group_meta<Superscale>(a.meta, g), mb = group_meta<Superscale>(b.meta, g);
            float qa = code_dot_4_word<Mode>(split_code_word<Mode>(a.hi, a.lo, word), x, y);
            sum.x = fma(ma.x, qa, fma(ma.y, xs, sum.x));
            float qb = code_dot_4_word<Mode>(split_code_word<Mode>(b.hi, b.lo, word), x, y);
            sum.y = fma(mb.x, qb, fma(mb.y, xs, sum.y));
        }
    }
    float first = simd_sum(sum.x);
    return float2(first, simd_sum(sum.y));
}

template <bool Superscale>
static inline float2 split_project_rows(device const uchar *hi, device const uchar *lo,
                                        constant q4bp_matrix &m, uint row, device const float *input, uint lane) {
    SplitAffineRow a = split_affine_row<Superscale>(hi, lo, m, row);
    SplitAffineRow b = split_affine_row<Superscale>(hi, lo, m, row + 1);
    uint groups = m.cols / Q4BP_GROUP_SIZE;
    return lo ? split_affine_dot<Superscale, Superscale ? Mid3 : Exact>(a, b, groups, input, lane)
              : split_affine_dot<Superscale, Mid2>(a, b, groups, input, lane);
}

static inline float2 split_rows(device const uchar *high, device const uchar *low,
                                device const uint *ready, device const moe_split_verdict &v, uint rank,
                                constant q4bp_geometry &layout, constant q4bp_matrix &m, uint row,
                                device const float *input, uint lane) {
    uint id = v.ids[rank];
    bool midpoint = (v.midpoint_mask & (1u << rank)) != 0;
    device const uchar *hi = high + ulong(id) * layout.hi_stride;
    device const uchar *lo = midpoint ? nullptr : low + ulong(ready[id]) * layout.lo_stride;
    return layout.scale_format == Q4BP_SCALE_U8_SUPERSCALE
        ? split_project_rows<true>(hi, lo, m, row, input, lane)
        : split_project_rows<false>(hi, lo, m, row, input, lane);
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

kernel void moe_batch_native_misses(device const q4_router_topk *topk [[buffer(0)]],
                                    constant moe_expert_view *experts [[buffer(1)]],
                                    device uint *missing [[buffer(2)]],
                                    uint token [[thread_position_in_grid]]) {
    uint mask = 0;
    #pragma unroll
    for (uint k = 0; k < Q4_ROUTER_K; ++k)
        if (!present(experts[topk[token].ids[k]])) mask |= 1u << k;
    missing[token] = mask;
}

// One SIMD per expert. Lanes inspect adjacent tokens; prefix positions
// preserve token order and each natural top-k rank is kept in the list.
kernel void moe_batch_lists(device const q4_router_topk *topk [[buffer(0)]],
                            device const uint *missing [[buffer(1)]],
                            device uint *lists [[buffer(2)]],
                            device uint *counts [[buffer(3)]],
                            constant uint &tokens [[buffer(4)]],
                            uint expert [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint count = 0;
    for (uint base = 0; base < tokens; base += 32) {
        uint token = base + lane, rank = Q4_ROUTER_K;
        if (token < tokens && !missing[token]) {
            #pragma unroll
            for (uint k = 0; k < Q4_ROUTER_K; ++k)
                if (topk[token].ids[k] == expert) rank = k;
        }
        uint matched = rank != Q4_ROUTER_K;
        uint index = simd_prefix_exclusive_sum(matched);
        if (matched) lists[expert * tokens + count + index] = token * Q4_ROUTER_K + rank;
        count += simd_sum(matched);
    }
    if (!lane) counts[expert] = count;
}

static inline uint batch_tiles(uint n) {
    return (n + MOE_BATCH_TILE_TOKENS - 1) / MOE_BATCH_TILE_TOKENS;
}

// Stable compact plan. It contains one tile per contiguous group of four
// routed rows in each expert list, and shared tiles over all token positions.
// Total routed tiles <= floor((K * tokens + (T-1)*experts) / T).
kernel void moe_batch_plan(device const uint *counts [[buffer(0)]],
                           device moe_batch_tile *tiles [[buffer(1)]],
                           device moe_batch_grid *grids [[buffer(2)]],
                           constant uint &tokens [[buffer(3)]],
                           constant uint &experts [[buffer(4)]],
                           constant uint2 &row_groups [[buffer(5)]],
                           uint expert [[thread_position_in_grid]]) {
    uint offset = 0;
    for (uint i = 0; i < expert; ++i) offset += batch_tiles(counts[i]);
    uint rows = expert == experts ? tokens : counts[expert];
    for (uint first = 0; first < rows; first += MOE_BATCH_TILE_TOKENS)
        tiles[offset++] = {expert, first, min(uint(MOE_BATCH_TILE_TOKENS), rows - first)};
    if (expert == experts) {
        grids[0] = {row_groups.x, offset, 1};
        grids[1] = {row_groups.y, offset, 1};
    }
}

struct BatchRow {
    device const uchar *q, *lo;
    RowMeta meta;
    uint bits;
};

static inline BatchRow batch_row(device const uchar *base, q4_affine_view m, uint row) {
    AffineRow a = affine_row(base, m, row);
    return {a.codes, nullptr, {reinterpret_cast<device const uchar *>(a.scale),
                              reinterpret_cast<device const uchar *>(a.bias), 0.0f, 0.0f}, a.bits};
}

template <bool Superscale>
static inline BatchRow batch_row(device const uchar *hi, device const uchar *lo,
                                 constant q4bp_matrix &m, uint row) {
    SplitAffineRow a = split_affine_row<Superscale>(hi, lo, m, row);
    return {a.hi, a.lo, a.meta, Q4BP_PLANE_BITS};
}

struct Code8 { float4 x, y; };

template <bool Superscale>
static inline Code8 batch_codes(BatchRow r, uint word) {
    if (!Superscale && r.bits == 8) {
        uint2 q = reinterpret_cast<device const uint2 *>(r.q)[word];
        return {float4(q.x & 255u, (q.x >> 8) & 255u, (q.x >> 16) & 255u, q.x >> 24),
                float4(q.y & 255u, (q.y >> 8) & 255u, (q.y >> 16) & 255u, q.y >> 24)};
    }
    uint q;
    float midpoint = 0.0f;
    if (!Superscale && r.bits == 4) {
        q = reinterpret_cast<device const uint *>(r.q)[word];
    } else if (r.lo) {
        constexpr DecodeMode mode = Superscale ? Mid3 : Exact;
        q = split_code_word<mode>(r.q, r.lo, word);
        midpoint = code_midpoint<mode>();
    } else {
        q = split_code_word<Mid2>(r.q, nullptr, word);
        midpoint = code_midpoint<Mid2>();
    }
    return {float4(q & 15u, (q >> 4) & 15u, (q >> 8) & 15u, (q >> 12) & 15u) + midpoint,
            float4((q >> 16) & 15u, (q >> 20) & 15u, (q >> 24) & 15u, q >> 28) + midpoint};
}

#ifdef M1MOE_MOE_TEST_SPLIT
// Basis vectors expose the exact code used by the scalar dot, including
// mantissa insertion and the half-integer midpoint, without a reduction.
template <bool Superscale, DecodeMode Mode>
static inline void probe_split_codes(device const uchar *hi, device const uchar *lo, uint word, device float *out) {
    uint q = split_code_word<Mode>(hi, lo, word);
    Code8 batch = batch_codes<Superscale>({hi, lo, {}, Q4BP_PLANE_BITS}, word);
    for (uint i = 0; i < 4; ++i) {
        float4 basis = 0.0f;
        basis[i] = 1.0f;
        out[i] = code_dot_4_word<Mode>(q, basis, float4(0.0f));
        out[i + 4] = code_dot_4_word<Mode>(q, float4(0.0f), basis);
        out[i + 8] = batch.x[i];
        out[i + 12] = batch.y[i];
    }
}

kernel void moe_test_split_codes(device const uchar *hi [[buffer(0)]],
                                 device const uchar *lo2 [[buffer(1)]],
                                 device const uchar *lo1 [[buffer(2)]],
                                 device float *out [[buffer(3)]],
                                 uint word [[thread_position_in_grid]]) {
    out += word * 64;
    probe_split_codes<false, Exact>(hi, lo2, word, out);
    probe_split_codes<true, Mid3>(hi, lo1, word, out + 16);
    probe_split_codes<false, Mid2>(hi, nullptr, word, out + 32);
    probe_split_codes<true, Mid2>(hi, nullptr, word, out + 48);
}
#endif

// A SIMD owns two output rows and a tile of up to four input rows. Decode
// each packed weight word and load its scale/bias once, then reuse across
// the tile; each token retains the scalar kernel's per-lane FP32 reduction.
template <bool Superscale = false>
static inline void batch_affine_dot(BatchRow a, BatchRow b, uint cols, device const float *input,
                                    thread const ulong4 &offsets, uint valid, uint lane,
                                    thread float4 &sum_a, thread float4 &sum_b) {
    device const float4 *vectors = reinterpret_cast<device const float4 *>(input);
    uint groups = cols / Q4_GROUP_SIZE, g = lane >> 3;
    sum_a = 0.0f;
    sum_b = 0.0f;
    for (uint base = 0; base < groups; base += 4, g += 4) {
        if (g >= groups) continue;
        uint word = g * 8 + (lane & 7);
        Code8 qa = batch_codes<Superscale>(a, word), qb = batch_codes<Superscale>(b, word);
        float2 ma = group_meta<Superscale>(a.meta, g), mb = group_meta<Superscale>(b.meta, g);
        #pragma unroll
        for (uint t = 0; t < MOE_BATCH_TILE_TOKENS; ++t) {
            if (!(valid & (1u << t))) continue;
            ulong start = offsets[t] / 4 + 2 * word;
            float4 x = vectors[start], y = vectors[start + 1];
            float xs = dot(x + y, float4(1.0f));
            sum_a[t] = fma(ma.x, dot(qa.x, x) + dot(qa.y, y), fma(ma.y, xs, sum_a[t]));
            sum_b[t] = fma(mb.x, dot(qb.x, x) + dot(qb.y, y), fma(mb.y, xs, sum_b[t]));
        }
    }
    #pragma unroll
    for (uint t = 0; t < MOE_BATCH_TILE_TOKENS; ++t) {
        if (valid & (1u << t)) {
            sum_a[t] = simd_sum(sum_a[t]);
            sum_b[t] = simd_sum(sum_b[t]);
        }
    }
}

template <bool Down>
static inline void batch_project(device const uchar *resident, device const uchar *high,
                                 device const uchar *low, constant uchar *lookup,
                                 device const uint *lists, device const moe_batch_tile *tiles,
                                 device const uint *missing, device const float *input,
                                 device float *out, device float *shared_out,
                                 constant moe_resident_views &views, constant moe_shape &shape,
                                 constant uint &tokens, constant q4bp_geometry &layout,
                                 uint2 group, uint threads, uint simd, uint lane) {
    moe_batch_tile tile = tiles[group.y];
    bool shared = tile.expert == shape.experts;
    uint row = output_row(group.x, simd, threads) * (Down ? MOE_DOWN_ROWS_PER_SIMD : 1);
    if (row >= (Down ? shape.hidden : shared ? shape.shared_intermediate : shape.intermediate)) return;
    uint4 token = 0, rank = 0;
    ulong4 offsets = 0;
    uint valid = 0;
    #pragma unroll
    for (uint t = 0; t < MOE_BATCH_TILE_TOKENS; ++t) {
        if (t >= tile.count) continue;
        if (shared) {
            token[t] = tile.first + t;
            rank[t] = Q4_ROUTER_K;
            if (missing[token[t]]) continue;
        } else {
            uint route = lists[tile.expert * tokens + tile.first + t];
            token[t] = route / Q4_ROUTER_K;
            rank[t] = route % Q4_ROUTER_K;
        }
        valid |= 1u << t;
        offsets[t] = Down ? activated_offset(shape, token[t], rank[t]) : ulong(token[t]) * shape.hidden;
    }
    if (!valid) return;
    uint cols = Down ? (shared ? shape.shared_intermediate : shape.intermediate) : shape.hidden;
    float4 result_a, result_b;
    if (shared) {
        BatchRow a = batch_row(resident, Down ? views.shared_down : views.shared_gate, row);
        BatchRow b = batch_row(resident, Down ? views.shared_down : views.shared_up, row + (Down ? 1 : 0));
        batch_affine_dot(a, b, cols, input, offsets, valid, lane, result_a, result_b);
    } else {
        uint slot = reinterpret_cast<constant uint *>(lookup)[tile.expert];
        // The classifier excluded replay tokens. Any remaining sentinel was
        // admitted by the explicit policy for the corresponding routed rows.
        device const uchar *hi = high + ulong(tile.expert) * layout.hi_stride;
        device const uchar *lo = slot == 0xffffffffu ? nullptr : low + ulong(slot) * layout.lo_stride;
        constant q4bp_matrix &m = Down ? layout.down : layout.gate_up;
        uint first = Down ? row : 2 * row;
        if (layout.scale_format == Q4BP_SCALE_U8_SUPERSCALE) {
            BatchRow a = batch_row<true>(hi, lo, m, first);
            BatchRow b = batch_row<true>(hi, lo, m, first + 1);
            batch_affine_dot<true>(a, b, cols, input, offsets, valid, lane, result_a, result_b);
        } else {
            BatchRow a = batch_row<false>(hi, lo, m, first);
            BatchRow b = batch_row<false>(hi, lo, m, first + 1);
            batch_affine_dot(a, b, cols, input, offsets, valid, lane, result_a, result_b);
        }
    }
    if (lane != 0) return;
    #pragma unroll
    for (uint t = 0; t < MOE_BATCH_TILE_TOKENS; ++t) {
        if (!(valid & (1u << t))) continue;
        if (Down) {
            device float *dst = shared ? shared_out + ulong(token[t]) * shape.hidden
                                : out + (ulong(token[t]) * Q4_ROUTER_K + rank[t]) * shape.hidden;
            dst[row] = result_a[t];
            dst[row + 1] = result_b[t];
        } else {
            out[activated_offset(shape, token[t], rank[t]) + row] =
                (result_a[t] * sigmoid(result_a[t])) * result_b[t];
        }
    }
}

#define BATCH_PROJECT_KERNEL(name, DOWN) \
kernel void name(device const uchar *resident [[buffer(0)]], \
                 device const uchar *high [[buffer(1)]], \
                 device const uchar *low [[buffer(2)]], \
                 constant uchar *lookup [[buffer(3)]], \
                 device const uint *lists [[buffer(4)]], \
                 device const moe_batch_tile *tiles [[buffer(5)]], \
                 device const uint *missing [[buffer(6)]], \
                 device const float *input [[buffer(7)]], \
                 device float *out [[buffer(8)]], \
                 device float *shared_out [[buffer(9)]], \
                 constant moe_resident_views &views [[buffer(10)]], \
                 constant moe_shape &shape [[buffer(11)]], \
                 constant uint &tokens [[buffer(12)]], \
                 constant q4bp_geometry &layout [[buffer(13)]], \
                 uint3 group [[threadgroup_position_in_grid]], \
                 uint3 threads [[threads_per_threadgroup]], \
                 uint simd [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    batch_project<DOWN>(resident, high, low, lookup, lists, tiles, missing, input, out, shared_out, \
                               views, shape, tokens, layout, group.xy, threads.x, simd, lane); \
}
BATCH_PROJECT_KERNEL(moe_batch_split_gate_up, false)
BATCH_PROJECT_KERNEL(moe_batch_split_down, true)
#undef BATCH_PROJECT_KERNEL

template <bool Down>
static inline void shared_tiled(device const uchar *resident, device const float *input,
                                device float *out, constant moe_resident_views &views,
                                constant moe_shape &shape, uint tokens, uint2 group,
                                uint threads, uint simd, uint lane) {
    uint row = output_row(group.x, simd, threads) * (Down ? MOE_DOWN_ROWS_PER_SIMD : 1);
    if (row >= (Down ? shape.hidden : shape.shared_intermediate)) return;
    uint first = group.y * MOE_BATCH_TILE_TOKENS;
    uint count = min(uint(MOE_BATCH_TILE_TOKENS), tokens - first);
    ulong4 offsets;
    #pragma unroll
    for (uint t = 0; t < MOE_BATCH_TILE_TOKENS; ++t)
        offsets[t] = Down ? activated_offset(shape, first + t, Q4_ROUTER_K) : ulong(first + t) * shape.hidden;
    BatchRow a = batch_row(resident, Down ? views.shared_down : views.shared_gate, row);
    BatchRow b = batch_row(resident, Down ? views.shared_down : views.shared_up, row + (Down ? 1 : 0));
    float4 ra, rb;
    batch_affine_dot(a, b, Down ? shape.shared_intermediate : shape.hidden, input, offsets,
                     (1u << count) - 1u, lane, ra, rb);
    if (lane != 0) return;
    #pragma unroll
    for (uint t = 0; t < MOE_BATCH_TILE_TOKENS; ++t) {
        if (t >= count) break;
        if (Down) {
            ulong i = ulong(first + t) * shape.hidden + row;
            out[i] = ra[t];
            out[i + 1] = rb[t];
        } else {
            out[activated_offset(shape, first + t, Q4_ROUTER_K) + row] = (ra[t] * sigmoid(ra[t])) * rb[t];
        }
    }
}

kernel void moe_hybrid_gate_up(device const uchar *resident [[buffer(0)]],
                               device const float *input [[buffer(1)]],
                               device float *activated [[buffer(2)]],
                               constant moe_resident_views &views [[buffer(3)]],
                               constant moe_shape &shape [[buffer(4)]],
                               constant uint &tokens [[buffer(5)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint3 threads [[threads_per_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    shared_tiled<false>(resident, input, activated, views, shape, tokens, group.xy, threads.x, simd, lane);
}

kernel void moe_hybrid_down(device const uchar *resident [[buffer(0)]],
                            device const float *activated [[buffer(1)]],
                            device float *shared [[buffer(2)]],
                            constant moe_resident_views &views [[buffer(3)]],
                            constant moe_shape &shape [[buffer(4)]],
                            constant uint &tokens [[buffer(5)]],
                            constant moe_expert_view *experts [[buffer(6)]],
                            device const q4_router_topk *topk [[buffer(7)]],
                            device uint *missing [[buffer(8)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint3 threads [[threads_per_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    shared_tiled<true>(resident, activated, shared, views, shape, tokens, group.xy, threads.x, simd, lane);
    if (group.x == 0 && simd == 0 && lane == 0) {
        uint first = group.y * MOE_BATCH_TILE_TOKENS;
        #pragma unroll
        for (uint t = 0; t < MOE_BATCH_TILE_TOKENS; ++t) {
            if (first + t >= tokens) break;
            missing[first + t] = native_missing(experts, topk[first + t]);
        }
    }
}

// Grouped verify. Routed experts that at least MOE_MMA_MIN_ROWS tokens
// select, and the shared expert, run as tiles of up to eight tokens on 8x8
// FP32 simdgroup MMA; every other routed slot keeps the scalar per-token
// kernel. Each weight is decoded once per tile instead of once per token.
static inline uint mma_tiles(uint rows) {
    return (rows + MOE_MMA_TILE_TOKENS - 1) / MOE_MMA_TILE_TOKENS;
}

static inline bool mma_owned(uint count) {
    return count >= MOE_MMA_MIN_ROWS;
}

// Same buffer contract as moe_batch_plan; shared tiles follow routed tiles.
kernel void moe_mma_plan(device const uint *counts [[buffer(0)]],
                         device moe_batch_tile *tiles [[buffer(1)]],
                         device moe_batch_grid *grids [[buffer(2)]],
                         constant uint &tokens [[buffer(3)]],
                         constant uint &experts [[buffer(4)]],
                         constant uint2 &row_groups [[buffer(5)]],
                         uint expert [[thread_position_in_grid]]) {
    uint offset = 0;
    for (uint i = 0; i < expert; ++i) offset += mma_owned(counts[i]) ? mma_tiles(counts[i]) : 0;
    uint rows = expert == experts ? tokens : mma_owned(counts[expert]) ? counts[expert] : 0;
    for (uint first = 0; first < rows; first += MOE_MMA_TILE_TOKENS)
        tiles[offset++] = {expert, first, min(uint(MOE_MMA_TILE_TOKENS), rows - first)};
    if (expert == experts) {
        grids[0] = {row_groups.x, offset, 1};
        grids[1] = {row_groups.y, offset, 1};
    }
}

// A = activations [8 tokens x 8 k], B = codes^T [8 k x 8 rows]. Lane (m, n)
// holds elements (m, n) and (m, n + 1) of each fragment, so it owns token m
// and the output rows n and n + 1 of every block. Within a group, k index c
// of MMA step j is column 8c + j: a lane loads one code word per row (word m)
// and the sixteen activations of words n and n + 1 once per group.
struct MMALane { uint m, n; };

static inline MMALane mma_lane(uint lane) {
    uint quad = lane / 4;
    return {(quad & 4) + (lane / 2) % 4, (quad & 2) * 2 + (lane % 2) * 2};
}

// The eight codes of one column word: nibbles of .x for Q4, bytes for Q8.
template <uint Bits>
static inline uint2 mma_word(device const uchar *codes, uint word) {
    if (Bits == 4) return uint2(reinterpret_cast<device const uint *>(codes)[word], 0u);
    return reinterpret_cast<device const uint2 *>(codes)[word];
}

template <uint Bits>
static inline float mma_code(uint2 w, uint j) {
    if (Bits == 4) return float((w.x >> (4 * j)) & 15u);
    return float(((j < 4 ? w.x : w.y) >> (8 * (j & 3))) & 255u);
}

// Rows a and b start block 0; block r adds r * step rows to both. SIMD slice
// of MOE_MMA_SLICES projects only its share of the quantization groups.
// Integer codes enter the MMA exactly. Each group then folds in as the scalar
// dot does: sum = scale * dot(q, x) + (bias * sum(x) + sum).
template <uint BitsA, uint BitsB>
static inline void mma_project(AffineRow a, AffineRow b, uint step, uint blocks, uint slice,
                               device const float *x, bool live, MMALane p,
                               thread float2 (&sum)[MOE_MMA_ROW_BLOCKS]) {
    device const float4 *xv = reinterpret_cast<device const float4 *>(x);
    ulong a_stride = ulong(step) * a.groups * 8 * BitsA, b_stride = ulong(step) * b.groups * 8 * BitsB;
    ulong meta_stride = ulong(step) * a.groups;
    uint per = (a.groups + MOE_MMA_SLICES - 1) / MOE_MMA_SLICES;
    uint begin = min(slice * per, a.groups), end = min(begin + per, a.groups);
    #pragma unroll
    for (uint r = 0; r < MOE_MMA_ROW_BLOCKS; ++r) sum[r] = 0.0f;
    for (uint g = begin; g < end; ++g) {
        uint first = (g * Q4_GROUP_SIZE + 8 * p.n) / 4;
        float4 x0 = live ? xv[first] : 0.0f, x1 = live ? xv[first + 1] : 0.0f;
        float4 x2 = live ? xv[first + 2] : 0.0f, x3 = live ? xv[first + 3] : 0.0f;
        uint2 wa[MOE_MMA_ROW_BLOCKS], wb[MOE_MMA_ROW_BLOCKS];
        simdgroup_float8x8 part[MOE_MMA_ROW_BLOCKS];
        #pragma unroll
        for (uint r = 0; r < MOE_MMA_ROW_BLOCKS; ++r) {
            if (r >= blocks) break;
            wa[r] = mma_word<BitsA>(a.codes + r * a_stride, g * 8 + p.m);
            wb[r] = mma_word<BitsB>(b.codes + r * b_stride, g * 8 + p.m);
            part[r] = simdgroup_float8x8(0.0f);
        }
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            simdgroup_float8x8 act;
            act.thread_elements()[0] = j < 4 ? x0[j] : x1[j - 4];
            act.thread_elements()[1] = j < 4 ? x2[j] : x3[j - 4];
            #pragma unroll
            for (uint r = 0; r < MOE_MMA_ROW_BLOCKS; ++r) {
                if (r >= blocks) break;
                simdgroup_float8x8 w;
                w.thread_elements()[0] = mma_code<BitsA>(wa[r], j);
                w.thread_elements()[1] = mma_code<BitsB>(wb[r], j);
                simdgroup_multiply_accumulate(part[r], act, w, part[r]);
            }
        }
        // Lanes 1 and 8 apart hold the other columns of the same token.
        float xs = dot(x0 + x1 + x2 + x3, float4(1.0f));
        xs += simd_shuffle_xor(xs, 1);
        xs += simd_shuffle_xor(xs, 8);
        #pragma unroll
        for (uint r = 0; r < MOE_MMA_ROW_BLOCKS; ++r) {
            if (r >= blocks) break;
            ulong meta = r * meta_stride + g;
            sum[r].x = fma(float(a.scale[meta]), part[r].thread_elements()[0], fma(float(a.bias[meta]), xs, sum[r].x));
            sum[r].y = fma(float(b.scale[meta]), part[r].thread_elements()[1], fma(float(b.bias[meta]), xs, sum[r].y));
        }
    }
}

struct MMATile {
    uint token, slot;
    bool live, shared;
};

static inline MMATile mma_tile(device const uint *lists, moe_batch_tile tile, uint experts,
                               uint tokens, uint m) {
    uint t = min(m, tile.count - 1);
    if (tile.expert == experts) return {tile.first + t, Q4_ROUTER_K, m < tile.count, true};
    uint route = lists[tile.expert * tokens + tile.first + t];
    return {route / Q4_ROUTER_K, route % Q4_ROUTER_K, m < tile.count, false};
}

// Every SIMD stores its slice; SIMD r then sums block r for its own lane in
// slice order, so the reduction is deterministic.
static_assert(MOE_MMA_SLICES >= MOE_MMA_ROW_BLOCKS, "one reducing SIMD per row block");
typedef float2 MMAPartial[MOE_MMA_SLICES][MOE_MMA_ROW_BLOCKS][32];

static inline float2 mma_reduce(threadgroup MMAPartial &partial, thread float2 (&sum)[MOE_MMA_ROW_BLOCKS],
                                uint simd, uint lane) {
    #pragma unroll
    for (uint r = 0; r < MOE_MMA_ROW_BLOCKS; ++r) partial[simd][r][lane] = sum[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 total = 0.0f;
    if (simd < MOE_MMA_ROW_BLOCKS)
        for (uint s = 0; s < MOE_MMA_SLICES; ++s) total += partial[s][simd][lane];
    return total;
}

// Threadgroup x owns blocks first .. first + MOE_MMA_ROW_BLOCKS - 1; block r
// covers intermediate rows 4 * (first + r) .. +3, and lane rows n and n + 1
// are the gate and up halves of one intermediate row.
kernel void moe_mma_gate_up(device const uchar *resident [[buffer(0)]],
                            device const uchar *slab [[buffer(1)]],
                            constant moe_expert_view *experts [[buffer(2)]],
                            device const uint *lists [[buffer(3)]],
                            device const float *input [[buffer(4)]],
                            device float *activated [[buffer(5)]],
                            constant moe_resident_views &views [[buffer(6)]],
                            constant moe_shape &shape [[buffer(7)]],
                            device const moe_batch_tile *tiles [[buffer(8)]],
                            constant uint &tokens [[buffer(9)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup MMAPartial partial;
    moe_batch_tile tile = tiles[group.y];
    MMALane p = mma_lane(lane);
    MMATile t = mma_tile(lists, tile, shape.experts, tokens, p.m);
    uint total = (t.shared ? shape.shared_intermediate : shape.intermediate) / 4;
    uint first = group.x * MOE_MMA_ROW_BLOCKS;
    if (first >= total) return;
    uint blocks = min(uint(MOE_MMA_ROW_BLOCKS), total - first), row = 4 * first + p.n / 2;
    device const float *x = input + ulong(t.token) * shape.hidden;
    float2 gu[MOE_MMA_ROW_BLOCKS];
    if (t.shared) {
        AffineRow g = affine_row(resident, views.shared_gate, row), u = affine_row(resident, views.shared_up, row);
        if (g.bits == 4 && u.bits == 4) mma_project<4, 4>(g, u, 4, blocks, simd, x, t.live, p, gu);
        else if (g.bits == 4) mma_project<4, 8>(g, u, 4, blocks, simd, x, t.live, p, gu);
        else if (u.bits == 4) mma_project<8, 4>(g, u, 4, blocks, simd, x, t.live, p, gu);
        else mma_project<8, 8>(g, u, 4, blocks, simd, x, t.live, p, gu);
    } else {
        constant moe_expert_view &e = experts[tile.expert];
        mma_project<4, 4>(affine_row(slab, e.gate_up, 2 * row), affine_row(slab, e.gate_up, 2 * row + 1),
                          8, blocks, simd, x, t.live, p, gu);
    }
    float2 v = mma_reduce(partial, gu, simd, lane);
    if (simd >= blocks || !t.live) return;
    activated[activated_offset(shape, t.token, t.slot) + row + 4 * simd] = (v.x * sigmoid(v.x)) * v.y;
}

kernel void moe_mma_down(device const uchar *resident [[buffer(0)]],
                         device const uchar *slab [[buffer(1)]],
                         constant moe_expert_view *experts [[buffer(2)]],
                         device const uint *lists [[buffer(3)]],
                         device const float *activated [[buffer(4)]],
                         device float *down [[buffer(5)]],
                         device float *shared [[buffer(6)]],
                         constant moe_shape &shape [[buffer(7)]],
                         device const moe_batch_tile *tiles [[buffer(8)]],
                         constant uint &tokens [[buffer(9)]],
                         constant q4_affine_view &shared_view [[buffer(10)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup MMAPartial partial;
    moe_batch_tile tile = tiles[group.y];
    MMALane p = mma_lane(lane);
    MMATile t = mma_tile(lists, tile, shape.experts, tokens, p.m);
    uint total = shape.hidden / 8, first = group.x * MOE_MMA_ROW_BLOCKS;
    if (first >= total) return;
    uint blocks = min(uint(MOE_MMA_ROW_BLOCKS), total - first), row = 8 * first + p.n;
    device const float *x = activated + activated_offset(shape, t.token, t.slot);
    float2 y[MOE_MMA_ROW_BLOCKS];
    if (t.shared) {
        AffineRow a = affine_row(resident, shared_view, row), b = affine_row(resident, shared_view, row + 1);
        if (a.bits == 4) mma_project<4, 4>(a, b, 8, blocks, simd, x, t.live, p, y);
        else mma_project<8, 8>(a, b, 8, blocks, simd, x, t.live, p, y);
    } else {
        constant moe_expert_view &e = experts[tile.expert];
        mma_project<4, 4>(affine_row(slab, e.down, row), affine_row(slab, e.down, row + 1), 8, blocks, simd,
                          x, t.live, p, y);
    }
    float2 v = mma_reduce(partial, y, simd, lane);
    if (simd >= blocks || !t.live) return;
    device float *out = t.shared ? shared + ulong(t.token) * shape.hidden
                                 : down + (ulong(t.token) * Q4_ROUTER_K + t.slot) * shape.hidden;
    reinterpret_cast<device float2 *>(out + row + 8 * simd)[0] = v;
}

// Routed slots whose expert has no MMA tile, with moe_gate_up/moe_down's
// per-token reduction and bindings plus the per-expert list counts.
kernel void moe_rest_gate_up(device const uchar *slab [[buffer(1)]],
                             constant moe_expert_view *experts [[buffer(2)]],
                             device const q4_router_topk *topk [[buffer(3)]],
                             device const float *input [[buffer(4)]],
                             device float *activated [[buffer(5)]],
                             constant moe_shape &shape [[buffer(7)]],
                             device const uint *counts [[buffer(10)]],
                             uint3 group [[threadgroup_position_in_grid]],
                             uint3 threads [[threads_per_threadgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint row = output_row(group.x, simd, threads.x), id = topk[group.y].ids[group.z];
    constant moe_expert_view &e = experts[id];
    if (row >= shape.intermediate || mma_owned(counts[id]) || !present(e)) return;
    float2 gu = affine_dot<true, true>(affine_row(slab, e.gate_up, 2 * row), affine_row(slab, e.gate_up, 2 * row + 1),
                                       input + ulong(group.y) * shape.hidden, lane);
    if (lane == 0) activated[activated_offset(shape, group.y, group.z) + row] = (gu.x * sigmoid(gu.x)) * gu.y;
}

kernel void moe_rest_down(device const uchar *slab [[buffer(1)]],
                          constant moe_expert_view *experts [[buffer(2)]],
                          device const q4_router_topk *topk [[buffer(3)]],
                          device const float *activated [[buffer(4)]],
                          device float *down [[buffer(5)]],
                          constant moe_shape &shape [[buffer(8)]],
                          device const uint *counts [[buffer(10)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint3 threads [[threads_per_threadgroup]],
                          uint simd [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint row = output_row(group.x, simd, threads.x) * MOE_DOWN_ROWS_PER_SIMD, id = topk[group.y].ids[group.z];
    constant moe_expert_view &e = experts[id];
    if (row >= shape.hidden || mma_owned(counts[id]) || !present(e)) return;
    float2 y = affine_dot<true, true>(affine_row(slab, e.down, row), affine_row(slab, e.down, row + 1),
                                      activated + activated_offset(shape, group.y, group.z), lane);
    if (lane == 0) reinterpret_cast<device float2 *>(down + (ulong(group.y) * Q4_ROUTER_K + group.z) * shape.hidden + row)[0] = y;
}
