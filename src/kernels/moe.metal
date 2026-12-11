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
// The eight codes of one Q4 word as FP32, in activation order: a holds codes 0-3, b codes 4-7.
template <DecodeMode Mode = Exact>
static inline void code_unpack_4_word(uint q, thread float4 &a, thread float4 &b) {
    a = float4(q & 15u, (q >> 4) & 15u, (q >> 8) & 15u, (q >> 12) & 15u);
    b = float4((q >> 16) & 15u, (q >> 20) & 15u, (q >> 24) & 15u, q >> 28);
    if (Mode != Exact) {
        a += code_midpoint<Mode>();
        b += code_midpoint<Mode>();
    }
}
#else
// The binary16 ULP at 1024 is 1 and at 64 it is 1/16. Inserting a
// nibble into the mantissa at bit 0 or 4 respectively yields base + code
// exactly. The subtraction and FP32 widening are exact; the dot stays FP32.
template <DecodeMode Mode = Exact>
static inline void code_unpack_4_word(uint q, thread float4 &a, thread float4 &b) {
    uint q8 = q >> 8;
    half2 n04 = as_type<half2>((q  & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    half2 n15 = as_type<half2>((q  & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    half2 n26 = as_type<half2>((q8 & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    half2 n37 = as_type<half2>((q8 & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    a = float4(n04.x, n15.x, n26.x, n37.x);
    b = float4(n04.y, n15.y, n26.y, n37.y);
    if (Mode != Exact) {
        a += code_midpoint<Mode>();
        b += code_midpoint<Mode>();
    }
}
#endif

template <DecodeMode Mode = Exact>
static inline float code_dot_4_word(uint q, float4 x, float4 y) {
    float4 a, b;
    code_unpack_4_word<Mode>(q, a, b);
    return dot(a, x) + dot(b, y);
}

static inline float code_dot_4(device const uchar *codes, uint word, float4 x, float4 y) {
    return code_dot_4_word(reinterpret_cast<device const uint *>(codes)[word], x, y);
}

static inline float code_dot_8(device const uchar *codes, uint word, float4 x, float4 y) {
    uint2 q = reinterpret_cast<device const uint2 *>(codes)[word];
    return dot(float4(q.x & 255u, (q.x >> 8) & 255u, (q.x >> 16) & 255u, q.x >> 24), x)
         + dot(float4(q.y & 255u, (q.y >> 8) & 255u, (q.y >> 16) & 255u, q.y >> 24), y);
}

// Lane-local part of affine_dot: each lane's FP32 partial, before the SIMD reduction.
template <bool Pair, bool Q4Only = false>
static inline float2 affine_partial(AffineRow a, AffineRow b, device const float *input, uint lane) {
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
    return sum;
}

// R consecutive Q4 rows of one matrix sharing each lane's activation loads; every row's
// lane partial follows affine_partial's order exactly.
template <uint R>
static inline void q4_rows_partial(device const uchar *codes, device const half *scale, device const half *bias,
                                   uint groups, device const float *input, uint lane, thread float *sum) {
    device const float4 *vectors = reinterpret_cast<device const float4 *>(input);
    device const uint *words = reinterpret_cast<device const uint *>(codes);
    uint g = lane >> 3;
    #pragma unroll
    for (uint r = 0; r < R; ++r) sum[r] = 0.0f;
    for (uint base = 0; base < groups; base += 4, g += 4) {
        if (g < groups) {
            uint word = g * 8 + (lane & 7);
            float4 x = vectors[2 * word], y = vectors[2 * word + 1];
            float xs = dot(x + y, float4(1.0f));
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                float q = code_dot_4_word(words[r * groups * 8 + word], x, y);
                sum[r] = fma(float(scale[r * groups + g]), q, fma(float(bias[r * groups + g]), xs, sum[r]));
            }
        }
    }
}

template <bool Pair, bool Q4Only = false>
static inline float2 affine_dot(AffineRow a, AffineRow b, device const float *input, uint lane) {
    float2 sum = affine_partial<Pair, Q4Only>(a, b, input, lane);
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

// affine_partial's lane partials for up to MOE_ROUTER_TOKENS tokens of one row:
// the row streams from memory once per block instead of once per token.
template <uint Bits>
static inline void router_partials(AffineRow a, device const float *input, uint cols, uint n, uint lane,
                                   thread float (&sum)[MOE_ROUTER_TOKENS]) {
    uint g = lane >> 3;
    #pragma unroll
    for (uint t = 0; t < MOE_ROUTER_TOKENS; ++t) sum[t] = 0.0f;
    for (uint base = 0; base < a.groups; base += 4, g += 4) {
        if (g < a.groups) {
            uint word = g * 8 + (lane & 7);
            float scale = float(a.scale[g]), bias = float(a.bias[g]);
            #pragma unroll
            for (uint t = 0; t < MOE_ROUTER_TOKENS; ++t) {
                if (t < n) {
                    device const float4 *vectors = reinterpret_cast<device const float4 *>(input + ulong(t) * cols);
                    float4 x = vectors[2 * word], y = vectors[2 * word + 1];
                    float xs = dot(x + y, float4(1.0f));
                    float q = Bits == 4 ? code_dot_4(a.codes, word, x, y) : code_dot_8(a.codes, word, x, y);
                    sum[t] = fma(scale, q, fma(bias, xs, sum[t]));
                }
            }
        }
    }
}

// Logits of router row `row` (experts: the shared router) for tokens
// first .. first + n - 1, n <= MOE_ROUTER_TOKENS; bitwise moe_router_project's.
static inline void router_rows(device const uchar *resident, device const float *input, device float *logits,
                               device float *shared_logit, constant moe_resident_views &views,
                               device float *shared_gate, uint row, uint first, uint n, uint lane) {
    uint experts = views.router.rows, cols = views.router.cols;
    AffineRow a = row == experts ? affine_row(resident, views.shared_router, 0)
                                 : affine_row(resident, views.router, row);
    device const float *x = input + ulong(first) * cols;
    float sum[MOE_ROUTER_TOKENS];
    if (a.bits == 4) router_partials<4>(a, x, cols, n, lane, sum);
    else router_partials<8>(a, x, cols, n, lane, sum);
    #pragma unroll
    for (uint t = 0; t < MOE_ROUTER_TOKENS; ++t) {
        float out = simd_sum(sum[t]);
        if (lane != 0 || t >= n) continue;
        uint token = first + t;
        if (row == experts) {
            shared_logit[token] = out;
            shared_gate[token] = sigmoid(out);
        } else {
            logits[ulong(token) * experts + row] = out;
        }
    }
}

// moe_router_project for MOE_ROUTER_TOKENS tokens per SIMD (grid y covers token blocks).
kernel void moe_router_project_tokens(device const uchar *resident [[buffer(0)]],
                                      device const float *input [[buffer(1)]],
                                      device float *logits [[buffer(2)]],
                                      device float *shared_logit [[buffer(3)]],
                                      constant moe_resident_views &views [[buffer(4)]],
                                      device float *shared_gate [[buffer(5)]],
                                      constant uint &tokens [[buffer(6)]],
                                      uint3 group [[threadgroup_position_in_grid]],
                                      uint3 threads [[threads_per_threadgroup]],
                                      uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    uint row = output_row(group.x, simd, threads.x), first = group.y * MOE_ROUTER_TOKENS;
    if (row > views.router.rows) return;
    router_rows(resident, input, logits, shared_logit, views, shared_gate, row, first,
                min(uint(MOE_ROUTER_TOKENS), tokens - first), lane);
}

// The eight codes of one Q8 word pair as FP32, in activation order: a holds codes 0-3, b codes 4-7.
static inline void router_unpack(device const uint2 *codes, uint word, thread float4 &a, thread float4 &b) {
    const uint2 q = codes[word];
    a = float4(q.x & 255u, (q.x >> 8) & 255u, (q.x >> 16) & 255u, q.x >> 24);
    b = float4(q.y & 255u, (q.y >> 8) & 255u, (q.y >> 16) & 255u, q.y >> 24);
}

static inline void router_unpack(device const uint *codes, uint word, thread float4 &a, thread float4 &b) {
    code_unpack_4_word(codes[word], a, b);
}

// MOE_ROUTER_BLOCK_ROWS consecutive full router rows x up to MOE_ROUTER_BLOCK_TOKENS tokens for one SIMD.
// Word is uint for Q4 rows and uint2 for Q8 rows. The rows of a block are consecutive in the code, scale and
// bias planes, so one base pointer per plane serves all of them. Each row's codes are unpacked once per group
// and every token's activations are loaded once per block; per (row, token) the lane partial follows
// affine_partial's order exactly.
template <typename Word>
static inline void router_block(device const uchar *resident, device const float *input, device float *logits,
                                constant moe_resident_views &views, uint row0, uint first, uint n, uint lane) {
    constexpr uint R = MOE_ROUTER_BLOCK_ROWS, T = MOE_ROUTER_BLOCK_TOKENS;
    const uint experts = views.router.rows, cols = views.router.cols;
    const uint groups = cols / Q4_GROUP_SIZE, row_words = groups * 8;
    const AffineRow rows0 = affine_row(resident, views.router, row0);
    device const Word *words = reinterpret_cast<device const Word *>(rows0.codes);
    device const half *scales = rows0.scale, *biases = rows0.bias;
    device const float4 *vectors[T];
    #pragma unroll
    for (uint t = 0; t < T; ++t) {
        vectors[t] = reinterpret_cast<device const float4 *>(input + ulong(first + min(t, n - 1)) * cols);
    }
    float sum[R][T];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        #pragma unroll
        for (uint t = 0; t < T; ++t) sum[r][t] = 0.0f;
    }
    uint g = lane >> 3;
    for (uint base = 0; base < groups; base += 4, g += 4) {
        if (g < groups) {
            const uint word = g * 8 + (lane & 7);
            float4 x[T], y[T];
            float xs[T];
            #pragma unroll
            for (uint t = 0; t < T; ++t) {
                x[t] = vectors[t][2 * word];
                y[t] = vectors[t][2 * word + 1];
                xs[t] = dot(x[t] + y[t], float4(1.0f));
            }
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                float4 a, b;
                router_unpack(words + r * row_words, word, a, b);
                const float scale = float(scales[r * groups + g]), bias = float(biases[r * groups + g]);
                #pragma unroll
                for (uint t = 0; t < T; ++t) {
                    const float q = dot(a, x[t]) + dot(b, y[t]);
                    sum[r][t] = fma(scale, q, fma(bias, xs[t], sum[r][t]));
                }
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            const float out = simd_sum(sum[r][t]);
            if (lane == 0 && t < n) logits[ulong(first + t) * experts + row0 + r] = out;
        }
    }
}

// Dense prefill router: MOE_ROUTER_BLOCK_ROWS router rows x MOE_ROUTER_BLOCK_TOKENS tokens per SIMD, bitwise
// moe_router_project's. Grid x covers row blocks, grid y token blocks. The block holding row `experts` (the
// shared router) takes the per-row path.
kernel void moe_router_project_block(device const uchar *resident [[buffer(0)]],
                                     device const float *input [[buffer(1)]],
                                     device float *logits [[buffer(2)]],
                                     device float *shared_logit [[buffer(3)]],
                                     constant moe_resident_views &views [[buffer(4)]],
                                     device float *shared_gate [[buffer(5)]],
                                     constant uint &tokens [[buffer(6)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint3 threads [[threads_per_threadgroup]],
                                     uint simd [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint R = MOE_ROUTER_BLOCK_ROWS, T = MOE_ROUTER_BLOCK_TOKENS;
    const uint experts = views.router.rows;
    const uint row0 = output_row(group.x, simd, threads.x) * R, first = group.y * T;
    if (row0 > experts) return;
    const uint n = min(T, tokens - first);
    if (row0 + R > experts) {
        for (uint r = 0; r < R && row0 + r <= experts; ++r) {
            for (uint t = 0; t < n; t += MOE_ROUTER_TOKENS) {
                router_rows(resident, input, logits, shared_logit, views, shared_gate, row0 + r, first + t,
                            min(uint(MOE_ROUTER_TOKENS), n - t), lane);
            }
        }
    } else if (views.router.bits == 4) {
        router_block<uint>(resident, input, logits, views, row0, first, n, lane);
    } else {
        router_block<uint2>(resident, input, logits, views, row0, first, n, lane);
    }
}

// One SIMD32 per token. The whole router distribution is normalized in FP32
// before selecting, then selected probabilities are normalized a second time.
// Break ties by increasing original expert ID.
// Softmax top-k over one token's router logits, kept in registers: every lane ends with the
// same ids and normalized weights.
template <typename Logits>
static inline void router_select(Logits logits, uint experts, uint token, uint lane,
                                 thread uint *ids, thread float *weights) {
    constexpr uint per_lane = MOE_MAX_EXPERTS / 32;
    Logits x = logits + ulong(token) * experts;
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
        ids[k] = winner;
        #pragma unroll
        for (uint i = 0; i < per_lane; ++i) {
            if (i * 32 + lane == winner) p[i] = -INFINITY;
        }
        picked[k] = winner_score;
        selected_sum += winner_score;
    }
    #pragma unroll
    for (uint k = 0; k < Q4_ROUTER_K; ++k) weights[k] = precise::divide(picked[k], selected_sum);
}

static inline void router_topk(device const float *logits, device q4_router_topk *topk,
                               uint experts, uint token, uint lane) {
    uint ids[Q4_ROUTER_K];
    float weights[Q4_ROUTER_K];
    router_select(logits, experts, token, lane, ids, weights);
    if (lane == 0) {
        #pragma unroll
        for (uint k = 0; k < Q4_ROUTER_K; ++k) {
            topk[token].ids[k] = ids[k];
            topk[token].weights[k] = weights[k];
        }
    }
}

kernel void moe_router_topk(device const float *logits [[buffer(0)]],
                            device q4_router_topk *topk [[buffer(1)]],
                            constant uint &experts [[buffer(2)]],
                            uint token [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    router_topk(logits, topk, experts, token, lane);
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
    if (row >= hidden) return;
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

// Dense (moe_encode) schedule: three dispatches instead of five, with the shared expert's
// projections overlapping the latency-bound router stages. Every output value keeps the
// scalar kernels' per-row FP32 reduction order, so results are bitwise unchanged.
//   1. router rows (moe_router_project) + shared gate/up rows (moe_gate_up slot K); the SIMD
//      that finishes a token's last router row selects its top-k (moe_router_topk's selection)
//   2. shared down rows (the first also records native misses), then routed gate/up
//      (moe_gate_up slots 0..K-1)
//   3. routed down for all K slots of a row pair, folded straight into moe_combine's sum
// Router rows publish their logits, then count themselves on a per-token device counter; the
// SIMD that counts the token's final row has every logit visible and runs router_select once,
// so moe_topk_gate_up_shared_down reads finished topk instead of re-deriving it per threadgroup.
// That SIMD resets the counter. `router_done` is owned by the M1MoE (see ensure_router_done),
// never by caller workspace, and needs MSL 3.2 for device-scope fences and coherent(device).
kernel void moe_router_shared_gate_up(device const uchar *resident [[buffer(0)]],
                                      device const float *input [[buffer(1)]],
                                      coherent(device) device float *logits [[buffer(2)]],
                                      device float *shared_logit [[buffer(3)]],
                                      constant moe_resident_views &views [[buffer(4)]],
                                      device float *shared_gate [[buffer(5)]],
                                      device float *activated [[buffer(6)]],
                                      constant moe_shape &shape [[buffer(7)]],
                                      device q4_router_topk *topk [[buffer(8)]],
                                      device atomic_uint *router_done [[buffer(9)]],
                                      uint3 group [[threadgroup_position_in_grid]],
                                      uint3 threads [[threads_per_threadgroup]],
                                      uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    uint simds = threads.x / 32, rows = views.router.rows, token = group.y;
    uint router_groups = (rows + simds) / simds;
    device const float *x = input + ulong(token) * shape.hidden;
    threadgroup uint elected[1];
    if (group.x < router_groups) {
        uint row = group.x * simds + simd;
        if (row <= rows) {
            AffineRow a = row == rows ? affine_row(resident, views.shared_router, 0)
                                      : affine_row(resident, views.router, row);
            float out = affine_dot<false>(a, a, x, lane).x;
            if (lane == 0) {
                if (row == rows) {
                    shared_logit[token] = out;
                    shared_gate[token] = sigmoid(out);
                } else {
                    logits[ulong(token) * rows + row] = out;
                }
            }
        }
        // One count per threadgroup: the barrier gathers its rows' logits behind thread 0's release.
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (simd == 0 && lane == 0) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            elected[0] = atomic_fetch_add_explicit(&router_done[token], 1u, memory_order_relaxed) == router_groups - 1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!elected[0] || simd != 0) return;
        // Each lane acquires through its own read of the finished count (thread 0's RMW alone
        // orders only thread 0's logit reads after the other threadgroups' release fences).
        if (atomic_load_explicit(&router_done[token], memory_order_relaxed) != router_groups) return;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        uint ids[Q4_ROUTER_K];
        float weights[Q4_ROUTER_K];
        router_select(logits, rows, token, lane, ids, weights);
        if (lane == 0) {
            #pragma unroll
            for (uint k = 0; k < Q4_ROUTER_K; ++k) {
                topk[token].ids[k] = ids[k];
                topk[token].weights[k] = weights[k];
            }
            atomic_store_explicit(&router_done[token], 0u, memory_order_relaxed);
        }
        return;
    }
    uint row = (group.x - router_groups) * simds + simd;
    if (row >= shape.shared_intermediate) return;
    AffineRow gate = affine_row(resident, views.shared_gate, row);
    AffineRow up = affine_row(resident, views.shared_up, row);
    float2 gu = affine_dot<true>(gate, up, x, lane);
    if (lane == 0) activated[activated_offset(shape, group.y, Q4_ROUTER_K) + row] = (gu.x * sigmoid(gu.x)) * gu.y;
}

// Shared down rows first (they need no top-k), then routed gate/up for every top-k slot from
// the topk moe_router_shared_gate_up published.
kernel void moe_topk_gate_up_shared_down(device const uchar *resident [[buffer(0)]],
                                         device const uchar *slab [[buffer(1)]],
                                         constant moe_expert_view *experts [[buffer(2)]],
                                         device const q4_router_topk *topk [[buffer(3)]],
                                         device const float *input [[buffer(4)]],
                                         device float *activated [[buffer(5)]],
                                         constant moe_resident_views &views [[buffer(6)]],
                                         constant moe_shape &shape [[buffer(7)]],
                                         device float *shared [[buffer(8)]],
                                         device uint *missing [[buffer(9)]],
                                         uint3 group [[threadgroup_position_in_grid]],
                                         uint3 threads [[threads_per_threadgroup]],
                                         uint simd [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    uint simds = threads.x / 32, token = group.y;
    uint slot_groups = (shape.intermediate + simds - 1) / simds;
    // Shared down first: its rows need no top-k.
    uint down_groups = (shape.hidden / MOE_DOWN_ROWS_PER_SIMD + simds - 1) / simds;
    if (group.x < down_groups) {
        // Native misses for the workspace contract (moe_down_combine checks presence itself).
        if (group.x == 0 && simd == 0) {
            uint id = lane < Q4_ROUTER_K ? topk[token].ids[lane] : 0;
            uint mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(lane < Q4_ROUTER_K && !present(experts[id]))));
            if (lane == 0) missing[token] = mask;
        }
        uint row = output_row(group.x, simd, threads.x) * MOE_DOWN_ROWS_PER_SIMD;
        if (row >= shape.hidden) return;
        device const float *x = activated + activated_offset(shape, token, Q4_ROUTER_K);
        AffineRow a = affine_row(resident, views.shared_down, row);
        AffineRow b = affine_row(resident, views.shared_down, row + 1);
        float2 result = affine_dot<true>(a, b, x, lane);
        if (lane == 0) {
            ulong y = ulong(token) * shape.hidden + row;
            shared[y] = result.x;
            shared[y + 1] = result.y;
        }
        return;
    }
    uint routed = group.x - down_groups, slot = routed / slot_groups;
    uint row = (routed - slot * slot_groups) * simds + simd;
    if (row >= shape.intermediate) return;
    constant moe_expert_view &e = experts[topk[token].ids[slot]];
    if (!present(e)) return;
    AffineRow gate = affine_row(slab, e.gate_up, 2 * row);
    AffineRow up = affine_row(slab, e.gate_up, 2 * row + 1);
    float2 gu = affine_dot<true, true>(gate, up, input + ulong(token) * shape.hidden, lane);
    if (lane == 0) activated[activated_offset(shape, token, slot) + row] = (gu.x * sigmoid(gu.x)) * gu.y;
}

// One threadgroup per MOE_DOWN_COMBINE_ROWS rows and token, one SIMD per routed slot (as many SIMDs in
// flight as moe_down); slot results meet in threadgroup memory for moe_combine's
// slot-ordered FMA chain. Present slots also store the per-slot `down` scratch, as moe_down does.
kernel void moe_down_combine(device const uchar *slab [[buffer(0)]],
                             constant moe_expert_view *experts [[buffer(1)]],
                             device const q4_router_topk *topk [[buffer(2)]],
                             device const float *activated [[buffer(3)]],
                             device const float *shared [[buffer(4)]],
                             device const float *shared_gate [[buffer(5)]],
                             device float *routed [[buffer(6)]],
                             device float *out [[buffer(7)]],
                             constant moe_shape &shape [[buffer(8)]],
                             device float *down [[buffer(9)]],
                             uint3 group [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float slots[Q4_ROUTER_K][MOE_DOWN_COMBINE_ROWS];
    uint row = group.x * MOE_DOWN_COMBINE_ROWS, token = group.y;
    device const q4_router_topk &route = topk[token];
    ulong i = ulong(token) * shape.hidden + row;
    constant moe_expert_view &e = experts[route.ids[simd]];
    if (present(e)) {
        AffineRow a = affine_row(slab, e.down, row);
        float part[MOE_DOWN_COMBINE_ROWS];
        q4_rows_partial<MOE_DOWN_COMBINE_ROWS>(a.codes, a.scale, a.bias, a.groups,
                                               activated + activated_offset(shape, token, simd), lane, part);
        device float *d = down + (ulong(token) * Q4_ROUTER_K + simd) * shape.hidden + row;
        #pragma unroll
        for (uint r = 0; r < MOE_DOWN_COMBINE_ROWS; ++r) {
            float v = simd_sum(part[r]);
            if (lane == 0) slots[simd][r] = d[r] = v;
        }
    }
    // Uniform per threadgroup, so the early return cannot strand the barrier below.
    if (native_missing(experts, route)) {
        if (simd == 0 && lane < MOE_DOWN_COMBINE_ROWS) routed[i + lane] = out[i + lane] = NAN;
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0 || lane >= MOE_DOWN_COMBINE_ROWS) return;
    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < Q4_ROUTER_K; ++k) sum = fma(route.weights[k], slots[k][lane], sum);
    routed[i + lane] = sum;
    out[i + lane] = fma(shared_gate[token], shared[i + lane], sum);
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
                              constant uint &active_k [[buffer(9)]],
                              uint2 pos [[thread_position_in_grid]]) {
    uint row = pos.x, token = pos.y;
    if (row >= hidden) return;
    ulong i = ulong(token) * hidden + row;
    if (verdicts[token].replay_mask) {
        routed[i] = 0.0f;
        out[i] = 0.0f;
        return;
    }
    float sum = 0.0f;
    const uint mid_mask = verdicts[token].midpoint_mask;
    const uint ak = (active_k > 0 && active_k < Q4_ROUTER_K) ? active_k : Q4_ROUTER_K;
    if (ak == Q4_ROUTER_K) {
        #pragma unroll
        for (uint k = 0; k < Q4_ROUTER_K; ++k) {
            float w = topk[token].weights[k];
            if (mid_mask & (1u << k)) w *= midpoint_gain;
            sum = fma(w, down[(ulong(token) * Q4_ROUTER_K + k) * hidden + row], sum);
        }
    } else {
        float total_w = 0.0f, sub_w = 0.0f;
        #pragma unroll
        for (uint k = 0; k < Q4_ROUTER_K; ++k) {
            float wk = topk[token].weights[k];
            total_w += wk;
            if (k < ak) sub_w += wk;
        }
        const float renorm = sub_w > 0.0f ? (total_w / sub_w) : 1.0f;
        for (uint k = 0; k < ak; ++k) {
            float w = topk[token].weights[k] * renorm;
            if (mid_mask & (1u << k)) w *= midpoint_gain;
            sum = fma(w, down[(ulong(token) * Q4_ROUTER_K + k) * hidden + row], sum);
        }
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

template <bool Superscale, bool Lo1>
static inline SplitAffineRow split_affine_row(device const uchar *hi, device const uchar *lo,
                                               constant q4bp_matrix &m, uint row) {
    ulong codes = ulong(row) * (m.cols / 4);
    return {hi + m.hi.offset + codes, lo ? lo + m.lo.offset + (Lo1 ? codes / 2 : codes) : nullptr,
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

template <bool Superscale, bool Lo1>
static inline float2 split_project_rows(device const uchar *hi, device const uchar *lo,
                                        constant q4bp_matrix &m, uint row, device const float *input, uint lane) {
    SplitAffineRow a = split_affine_row<Superscale, Lo1>(hi, lo, m, row);
    SplitAffineRow b = split_affine_row<Superscale, Lo1>(hi, lo, m, row + 1);
    uint groups = m.cols / Q4BP_GROUP_SIZE;
    return lo ? split_affine_dot<Superscale, Lo1 ? Mid3 : Exact>(a, b, groups, input, lane)
              : split_affine_dot<Superscale, Mid2>(a, b, groups, input, lane);
}

static inline bool split_lo1(constant q4bp_geometry &layout, bool down) {
    return q4bp_matrix_lo_bits(layout.lo_bits, layout.down_lo_bits, down) == 1;
}

static inline float2 split_rows(device const uchar *high, device const uchar *low,
                                device const uint *ready, device const moe_split_verdict &v, uint rank,
                                constant q4bp_geometry &layout, bool down, uint row,
                                device const float *input, uint lane, uint whole_expert_lru) {
    constant q4bp_matrix *m = down ? &layout.down : &layout.gate_up;
    uint id = v.ids[rank];
    bool midpoint = (v.midpoint_mask & (1u << rank)) != 0;
    uint slot = midpoint ? 0xffffffffu : ready[id];
    uint hi_index = whole_expert_lru ? slot : id;
    device const uchar *hi = high + ulong(hi_index) * layout.hi_stride;
    device const uchar *lo = midpoint ? nullptr : low + ulong(slot) * layout.lo_stride;
    if (layout.scale_format == Q4BP_SCALE_U8_SUPERSCALE)
        return split_project_rows<true, true>(hi, lo, *m, row, input, lane);
    return split_lo1(layout, down) ? split_project_rows<false, true>(hi, lo, *m, row, input, lane)
                                   : split_project_rows<false, false>(hi, lo, *m, row, input, lane);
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
                               constant uint &active_k [[buffer(10)]],
                               constant uint &whole_expert_lru [[buffer(11)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint3 threads [[threads_per_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    device const moe_split_verdict &v = verdicts[group.y];
    if (v.replay_mask) return;
    const uint ak = (active_k > 0 && active_k < Q4_ROUTER_K) ? active_k : Q4_ROUTER_K;
    const uint rank = (group.z == ak) ? Q4_ROUTER_K : group.z;
    uint row = output_row(group.x, simd, threads.x);
    device const float *x = input + ulong(group.y) * shape.hidden;
    float2 gu;
    if (rank == Q4_ROUTER_K) {
        if (row >= shape.shared_intermediate) return;
        AffineRow gate = affine_row(resident, views.shared_gate, row);
        AffineRow up = affine_row(resident, views.shared_up, row);
        gu = affine_dot<true>(gate, up, x, lane);
    } else {
        if (row >= shape.intermediate) return;
        gu = split_rows(high, low, ready, v, rank, layout, false, 2 * row, x, lane, whole_expert_lru);
    }
    if (lane == 0) {
        ulong offset = activated_offset(shape, group.y, rank) + row;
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
                            constant uint &active_k [[buffer(11)]],
                            constant uint &whole_expert_lru [[buffer(12)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint3 threads [[threads_per_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    device const moe_split_verdict &v = verdicts[group.y];
    if (v.replay_mask) return;
    const uint ak = (active_k > 0 && active_k < Q4_ROUTER_K) ? active_k : Q4_ROUTER_K;
    const uint rank = (group.z == ak) ? Q4_ROUTER_K : group.z;
    uint row = output_row(group.x, simd, threads.x) * MOE_DOWN_ROWS_PER_SIMD;
    if (row >= shape.hidden) return;
    device const float *x = activated + activated_offset(shape, group.y, rank);
    if (rank == Q4_ROUTER_K) {
        AffineRow a = affine_row(resident, shared_view, row);
        AffineRow b = affine_row(resident, shared_view, row + 1);
        float2 result = affine_dot<true>(a, b, x, lane);
        if (lane == 0) {
            ulong y = ulong(group.y) * shape.hidden + row;
            shared[y] = result.x;
            shared[y + 1] = result.y;
        }
    } else {
        float2 result = split_rows(high, low, ready, v, rank, layout, true, row, x, lane, whole_expert_lru);
        if (lane == 0) {
            ulong y = (ulong(group.y) * Q4_ROUTER_K + rank) * shape.hidden + row;
            down[y] = result.x;
            down[y + 1] = result.y;
        }
    }
}

struct BatchRow {
    device const uchar *q;
    RowMeta meta;
    uint bits;
};

static inline BatchRow batch_row(device const uchar *base, q4_affine_view m, uint row) {
    AffineRow a = affine_row(base, m, row);
    return {a.codes, {reinterpret_cast<device const uchar *>(a.scale),
                      reinterpret_cast<device const uchar *>(a.bias), 0.0f, 0.0f}, a.bits};
}

struct Code8 { float4 x, y; };

static inline Code8 batch_codes(BatchRow r, uint word) {
    if (r.bits == 8) {
        uint2 q = reinterpret_cast<device const uint2 *>(r.q)[word];
        return {float4(q.x & 255u, (q.x >> 8) & 255u, (q.x >> 16) & 255u, q.x >> 24),
                float4(q.y & 255u, (q.y >> 8) & 255u, (q.y >> 16) & 255u, q.y >> 24)};
    }
    uint q = reinterpret_cast<device const uint *>(r.q)[word];
    return {float4(q & 15u, (q >> 4) & 15u, (q >> 8) & 15u, (q >> 12) & 15u),
            float4((q >> 16) & 15u, (q >> 20) & 15u, (q >> 24) & 15u, q >> 28)};
}

// A SIMD owns two output rows and a tile of up to four input rows. Decode
// each packed weight word and load its scale/bias once, then reuse across
// the tile; each token retains the scalar kernel's per-lane FP32 reduction.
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
        Code8 qa = batch_codes(a, word), qb = batch_codes(b, word);
        float2 ma = group_meta<false>(a.meta, g), mb = group_meta<false>(b.meta, g);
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

// Grouped verify, weights read once per tile of up to MOE_GROUP_TILE_TOKENS
// rows of one expert. A SIMD owns row pairs (the gate and up rows of an
// intermediate row, or two adjacent down rows). A lane owns code words of
// eight columns, consecutive lanes on consecutive words so code and input
// loads stay contiguous: it decodes each word once for every tile row and
// folds its group's scale and bias in as scale * dot(q, x) + bias * sum(x).
// A pair spans min(words, 32) lanes; a SIMD owns 32 / min(words, 32) pairs.
static inline uint group_lanes(uint cols) {
    return min(cols / 8, 32u);
}

// Code word w: Q4 in .x, Q8 in .xy. Plane offsets are only 4-byte aligned,
// so Q8 words load as packed vectors.
template <uint Bits>
static inline uint2 group_load(device const uchar *codes, uint w) {
    if (Bits == 4) return uint2(reinterpret_cast<device const uint *>(codes)[w], 0u);
    return uint2(reinterpret_cast<device const packed_uint2 *>(codes)[w]);
}

// Columns 8w .. 8w + 7, exact in FP32 (see code_dot_4_word).
template <uint Bits>
static inline void group_decode(uint2 c, thread float4 &lo, thread float4 &hi) {
    if (Bits == 4) {
        uint q = c.x, q8 = q >> 8;
        half2 n04 = as_type<half2>((q  & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
        half2 n15 = as_type<half2>((q  & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
        half2 n26 = as_type<half2>((q8 & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
        half2 n37 = as_type<half2>((q8 & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
        lo = float4(n04.x, n15.x, n26.x, n37.x);
        hi = float4(n04.y, n15.y, n26.y, n37.y);
    } else {
        lo = float4(as_type<uchar4>(c.x));
        hi = float4(as_type<uchar4>(c.y));
    }
}

// Tile rows computed per pass for routed tiles (small register footprint for
// the common 1-token and 2-token routed tiles).
constant constexpr uint GROUP_CHUNK = 2;

// Tile row i: (token, slot). Rows past the count repeat the last row.
static inline uint2 group_route(device const uint *lists, moe_batch_tile tile, uint experts, uint tokens, uint i) {
    i = min(i, tile.count - 1);
    if (tile.expert == experts) return uint2(tile.first + i, Q4_ROUTER_K);
    uint route = lists[tile.expert * tokens + tile.first + i];
    return uint2(route / Q4_ROUTER_K, route % Q4_ROUTER_K);
}

// One SIMD per expert, then one for the shared expert. Each counts the
// routes of lower experts to place its first tile, so lists and the plan take
// one dispatch; routed tiles hold up to MOE_GROUP_TILE_TOKENS rows of an
// expert list in list order.
// Resident experts (Split false): a token with a non-resident expert takes no
// routed row, and the shared SIMD records every token's miss mask for combine
// and the grids. The shared expert runs beside the router instead (see
// moe_group_router_shared_gate_up), so the plan holds no shared tile.
// Split planes (Split true): missing already holds the classifier's replay
// masks, and the shared SIMD appends shared tiles over every token (combine
// zeroes replayed tokens).
template <bool Split>
static inline void group_plan(device const q4_router_topk *topk, constant moe_expert_view *experts,
                              device uint *missing, device uint *lists, device moe_batch_tile *tiles,
                              device moe_batch_grid *grids, uint tokens, uint expert_count, uint2 row_groups,
                              uint active_k, threadgroup atomic_uint *counts, uint expert, uint lane) {
    constexpr uint size = MOE_GROUP_TILE_TOKENS;
    const uint ak = (Split && active_k > 0 && active_k < Q4_ROUTER_K) ? active_k : Q4_ROUTER_K;
    for (uint i = lane; i < expert; i += 32) atomic_store_explicit(&counts[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint count = 0;
    for (uint base = 0; base < tokens; base += 32) {
        uint token = base + lane, rank = Q4_ROUTER_K;
        if (token < tokens) {
            uint mask = Split ? missing[token] : native_missing(experts, topk[token]);
            if (!Split && expert == expert_count) missing[token] = mask;
            if (!mask) {
                for (uint k = 0; k < ak; ++k) {
                    uint id = topk[token].ids[k];
                    if (id < expert) atomic_fetch_add_explicit(&counts[id], 1u, memory_order_relaxed);
                    if (id == expert) rank = k;
                }
            }
        }
        uint matched = rank != Q4_ROUTER_K;
        uint index = simd_prefix_exclusive_sum(matched);
        if (matched) lists[expert * tokens + count + index] = token * Q4_ROUTER_K + rank;
        count += simd_sum(matched);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint offset = 0;
    for (uint i = lane; i < expert; i += 32)
        offset += (atomic_load_explicit(&counts[i], memory_order_relaxed) + size - 1) / size;
    offset = simd_sum(offset);
    for (uint j = lane; j * size < count; j += 32) tiles[offset + j] = {expert, j * size, min(size, count - j * size)};
    if (expert != expert_count) return;
    if (Split)
        for (uint j = lane; j * size < tokens; j += 32) tiles[offset + j] = {expert, j * size, min(size, tokens - j * size)};
    if (lane == 0) {
        uint total = offset + (Split ? (tokens + size - 1) / size : 0u);
        grids[0] = {row_groups.x, total, 1};
        grids[1] = {row_groups.y, total, 1};
    }
}

kernel void moe_group_route(device const q4_router_topk *topk [[buffer(0)]],
                            constant moe_expert_view *experts [[buffer(1)]],
                            device uint *missing [[buffer(2)]],
                            device uint *lists [[buffer(3)]],
                            device moe_batch_tile *tiles [[buffer(4)]],
                            device moe_batch_grid *grids [[buffer(5)]],
                            constant uint &tokens [[buffer(6)]],
                            constant uint &expert_count [[buffer(7)]],
                            constant uint2 &row_groups [[buffer(8)]],
                            uint expert [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint counts[MOE_MAX_EXPERTS];
    group_plan<false>(topk, experts, missing, lists, tiles, grids, tokens, expert_count, row_groups,
                      Q4_ROUTER_K, counts, expert, lane);
}

kernel void moe_group_split_route(device const q4_router_topk *topk [[buffer(0)]],
                                  device uint *missing [[buffer(2)]],
                                  device uint *lists [[buffer(3)]],
                                  device moe_batch_tile *tiles [[buffer(4)]],
                                  device moe_batch_grid *grids [[buffer(5)]],
                                  constant uint &tokens [[buffer(6)]],
                                  constant uint &expert_count [[buffer(7)]],
                                  constant uint2 &row_groups [[buffer(8)]],
                                  constant uint &active_k [[buffer(9)]],
                                  uint expert [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint counts[MOE_MAX_EXPERTS];
    group_plan<true>(topk, nullptr, missing, lists, tiles, grids, tokens, expert_count, row_groups,
                     active_k, counts, expert, lane);
}

// Single-threadgroup fused classify + grouped split route planner for tokens <= 32.
// Eliminates 256 redundant threadgroups, 10k+ threadgroup atomics, and the barrier
// between classify and route while writing bitwise-identical verdicts, lists, tiles, and grids.
kernel void moe_group_split_classify_route(device const q4_router_topk *topk [[buffer(0)]],
                                           device const uint *ready [[buffer(1)]],
                                           device const uint *eligible [[buffer(2)]],
                                           device moe_split_verdict *verdicts [[buffer(3)]],
                                           device uint *replay [[buffer(4)]],
                                           device uint *lists [[buffer(5)]],
                                           device moe_batch_tile *tiles [[buffer(6)]],
                                           device moe_batch_grid *grids [[buffer(7)]],
                                           device const uint *high_present [[buffer(8)]],
                                           constant moe_split_classify_route_args &a [[buffer(9)]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kMaxTok = 32u;
    constexpr uint size = MOE_GROUP_TILE_TOKENS;
    threadgroup uint tg_ids[kMaxTok * Q4_ROUTER_K];
    threadgroup uint tg_replay[kMaxTok];
    threadgroup uint tg_sg_sums[8];
    const uint tokens = a.tokens, experts = a.expert_count;
    if (tid < tokens) {
        device moe_split_verdict &v = verdicts[tid];
        uint missing_mask = 0;
        bool malformed = false;
        #pragma unroll
        for (uint rank = 0; rank < Q4_ROUTER_K; ++rank) {
            uint id = topk[tid].ids[rank];
            v.ids[rank] = id;
            tg_ids[tid * Q4_ROUTER_K + rank] = id;
            if (id >= experts || (a.has_presence && high_present[id] != 1u)) {
                missing_mask |= 1u << rank;
                malformed = true;
                continue;
            }
            uint slot = ready[id];
            if (slot == 0xffffffffu) {
                missing_mask |= 1u << rank;
            } else if (slot >= a.low_slots) {
                missing_mask |= 1u << rank;
                malformed = true;
            }
        }
        constexpr uint bottom = 1u << (Q4_ROUTER_K - 1);
        uint midpoint = 0;
        if (!malformed) {
            if (a.policy == MOE_SPLIT_RESEARCH_ACTUAL_MISSES) midpoint = missing_mask;
            else if (missing_mask == bottom && a.has_eligibility && eligible[tid] == 1u) midpoint = bottom;
        }
        const uint rep = missing_mask & ~midpoint;
        v.layer = a.layer;
        v.token = tid;
        v.missing_mask = missing_mask;
        v.midpoint_mask = midpoint;
        v.replay_mask = rep;
        replay[tid] = rep;
        tg_replay[tid] = rep;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ak = (a.active_k > 0 && a.active_k < Q4_ROUTER_K) ? a.active_k : Q4_ROUTER_K;
    uint count = 0;
    if (tid < experts) {
        for (uint t = 0; t < tokens; ++t) {
            if (tg_replay[t]) continue;
            uint rank = Q4_ROUTER_K;
            for (uint k = 0; k < ak; ++k) {
                if (tg_ids[t * Q4_ROUTER_K + k] == tid) rank = k;
            }
            if (rank != Q4_ROUTER_K) {
                lists[tid * tokens + count] = t * Q4_ROUTER_K + rank;
                ++count;
            }
        }
    }
    const uint my_tiles = tid < experts ? (count + size - 1) / size : 0u;
    const uint in_sg = simd_prefix_exclusive_sum(my_tiles);
    const uint sg_tot = simd_sum(my_tiles);
    if (lane == 0) tg_sg_sums[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint offset = in_sg;
    for (uint s = 0; s < sg; ++s) offset += tg_sg_sums[s];
    uint routed_total = 0;
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) routed_total += tg_sg_sums[s];

    if (tid < experts) {
        for (uint j = 0; j < my_tiles; ++j) {
            tiles[offset + j] = {tid, j * size, min(size, count - j * size)};
        }
    }
    const uint shared_tiles = (tokens + size - 1) / size;
    if (tid < shared_tiles) {
        tiles[routed_total + tid] = {experts, tid * size, min(size, tokens - tid * size)};
    }
    if (tid == 0) {
        const uint total = routed_total + shared_tiles;
        grids[0] = {a.row_groups_x, total, 1};
        grids[1] = {a.row_groups_y, total, 1};
    }
}

// Rows per lane group in the grouped projections: MOE_GROUP_GATE_UP_ROWS
// intermediate rows (gate and up each) and MOE_GROUP_DOWN_PAIRS hidden row
// pairs. Each input load feeds every row of the block, so cached input
// traffic falls by the block size; a row's lane partials and reduction do
// not depend on the block, so its sums are exact either way.
constant constexpr uint GROUP_GATE_UP_ROWS = MOE_GROUP_GATE_UP_ROWS;
constant constexpr uint GROUP_DOWN_ROWS = 2 * MOE_GROUP_DOWN_PAIRS;

// Row sources of group_rows. GroupAffine reads resident Q4 or Q8 planes.
// GroupSplit merges split high/low planes into Q4 nibbles that decode exactly
// like resident codes, plus the midpoint of any missing low bits (as
// code_dot_4_word does), so its sums match the scalar split path bit for bit.
template <uint Bits>
struct GroupAffine {
    AffineRow m;
    struct Row { device const uchar *codes; uint meta; };
    uint words() { return m.groups * (Q4_GROUP_SIZE / 8); }
    uint group(uint w) { return w / (Q4_GROUP_SIZE / 8); }
    Row row(uint r) {
        uint meta = r * m.groups;
        return {m.codes + ulong(meta) * (8 * Bits), meta};
    }
    void decode(Row r, uint w, thread float4 &lo, thread float4 &hi) {
        group_decode<Bits>(group_load<Bits>(r.codes, w), lo, hi);
    }
    float2 meta(Row r, uint g) { return float2(float(m.scale[r.meta + g]), float(m.bias[r.meta + g])); }
};

template <uint Bits>
struct GroupAffinePair {
    AffineRow g, u;
    struct Row { device const uchar *codes; device const half *scale, *bias; uint meta; };
    uint words() { return g.groups * (Q4_GROUP_SIZE / 8); }
    uint group(uint w) { return w / (Q4_GROUP_SIZE / 8); }
    Row row(uint r) {
        const bool is_up = (r & 1u) != 0;
        const AffineRow m = is_up ? u : g;
        uint meta = (r >> 1) * m.groups;
        return {m.codes + ulong(meta) * (8 * Bits), m.scale, m.bias, meta};
    }
    void decode(Row r, uint w, thread float4 &lo, thread float4 &hi) {
        group_decode<Bits>(group_load<Bits>(r.codes, w), lo, hi);
    }
    float2 meta(Row r, uint grp) { return float2(float(r.scale[r.meta + grp]), float(r.bias[r.meta + grp])); }
};

template <bool Superscale, DecodeMode Mode>
struct GroupSplit {
    device const uchar *hi_base, *lo_base, *scale_base, *bias_base;
    device const half *scale_max_base, *bias_max_base;
    uint cols_u16, groups;
    typedef uint Row;
    uint words() { return cols_u16; }
    uint group(uint w) { return w >> 3; }
    Row row(uint r) { return r; }
    void decode(Row r, uint w, thread float4 &lo4, thread float4 &hi4) {
        const ulong idx = ulong(r) * cols_u16 + w;
        const uint h = reinterpret_cast<device const ushort *>(hi_base)[idx];
        if (Mode == Exact) {
            const uint l = reinterpret_cast<device const ushort *>(lo_base)[idx];
            // Each half of the register holds four 2-bit fields. Merge
            // alternating fields together before extracting their nibbles.
            const uint hp = (h | (h << 8)) & 0x00ff00ffu;
            const uint lp = (l | (l << 8)) & 0x00ff00ffu;
            const uint even = ((hp & 0x00330033u) << 2) | (lp & 0x00330033u);
            const uint odd = (hp & 0x00cc00ccu) | ((lp & 0x00cc00ccu) >> 2);
            const half2 n04 = as_type<half2>((even & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
            const half2 n15 = as_type<half2>((odd & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
            const half2 n26 = as_type<half2>((even & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
            const half2 n37 = as_type<half2>((odd & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
            lo4 = float4(n04.x, n15.x, n26.x, n37.x);
            hi4 = float4(n04.y, n15.y, n26.y, n37.y);
        } else if (Mode == Mid3) {
            const uint l = lo_base[idx];
            lo4 = float4((((h & 0x0003u) << 2) | ((l & 0x01u) << 1)),
                         (( h & 0x000Cu)       | ( l & 0x02u)),
                         (((h >> 2) & 0xCu)    | ((l >> 1) & 0x2u)),
                         (((h >> 4) & 0xCu)    | ((l >> 2) & 0x2u))) + 0.5f;
            hi4 = float4((((h >> 6) & 0xCu)    | ((l >> 3) & 0x2u)),
                         (((h >> 8) & 0xCu)    | ((l >> 4) & 0x2u)),
                         (((h >> 10) & 0xCu)   | ((l >> 5) & 0x2u)),
                         (((h >> 12) & 0xCu)   | ((l >> 6) & 0x2u))) + 0.5f;
        } else {
            lo4 = float4((h & 0x0003u) << 2,
                          h & 0x000Cu,
                         (h >> 2) & 0xCu,
                         (h >> 4) & 0xCu) + 1.5f;
            hi4 = float4((h >> 6) & 0xCu,
                         (h >> 8) & 0xCu,
                         (h >> 10) & 0xCu,
                         (h >> 12) & 0xCu) + 1.5f;
        }
    }
    float2 meta(Row r, uint g) {
        const ulong m = ulong(r) * groups + g;
        if (Superscale) {
            const float sa = float(scale_max_base[r]) * (1.0f / 255.0f);
            const float ba = float(bias_max_base[r]) * (1.0f / 127.0f);
            return float2(float(scale_base[m]) * sa, float(as_type<char>(bias_base[m])) * ba);
        }
        return float2(float(reinterpret_cast<device const half *>(scale_base)[m]),
                      float(reinterpret_cast<device const half *>(bias_base)[m]));
    }
};

template <bool Superscale, DecodeMode Mode>
static inline GroupSplit<Superscale, Mode> make_group_split(device const uchar *hi, device const uchar *lo,
                                                            constant q4bp_matrix *m) {
    return {hi + m->hi.offset, lo ? lo + m->lo.offset : nullptr,
            hi + m->scale.offset, hi + m->bias.offset,
            Superscale ? reinterpret_cast<device const half *>(hi + m->scale_max.offset) : nullptr,
            Superscale ? reinterpret_cast<device const half *>(hi + m->bias_max.offset) : nullptr,
            m->cols / 8, m->cols / Q4BP_GROUP_SIZE};
}

// Full sums of rows first .. first + R - 1 (clamped to last) of src, for C
// tile rows, in every lane of the lane group; offset[t] is row t's input
// start in float4 units. Entries past C are zero.
template <uint C, uint R, typename Src>
static inline void group_rows(Src src, uint first, uint last, uint lanes, uint lane, device const float4 *x,
                              thread const uint (&offset)[GROUP_CHUNK], thread float (&acc)[R][GROUP_CHUNK]) {
    const uint words = src.words();
    typename Src::Row rows[R];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        rows[r] = src.row(min(first + r, last));
        #pragma unroll
        for (uint t = 0; t < GROUP_CHUNK; ++t) acc[r][t] = 0.0f;
    }
    for (uint w = lane % lanes; w < words; w += lanes) {
        uint g = src.group(w);
        float4 x0[C], x1[C];
        float xs[C];
        #pragma unroll
        for (uint t = 0; t < C; ++t) {
            uint i = offset[t] + 2 * w;
            x0[t] = x[i];
            x1[t] = x[i + 1];
            xs[t] = dot(x0[t] + x1[t], float4(1.0f));
        }
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            float4 c0, c1;
            src.decode(rows[r], w, c0, c1);
            float2 sb = src.meta(rows[r], g);
            #pragma unroll
            for (uint t = 0; t < C; ++t)
                acc[r][t] = fma(sb.x, dot(c0, x0[t]) + dot(c1, x1[t]), fma(sb.y, xs[t], acc[r][t]));
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; ++r)
        #pragma unroll
        for (uint t = 0; t < C; ++t) {
            if (lanes == 32) {
                acc[r][t] = simd_sum(acc[r][t]);
            } else {
                for (uint o = lanes / 2; o; o /= 2) acc[r][t] += simd_shuffle_xor(acc[r][t], o);
            }
        }
}

template <uint R, typename Src>
static inline void group_block(Src src, uint count, uint first, uint last, uint lanes, uint lane,
                               device const float4 *x, thread const uint (&offset)[GROUP_CHUNK],
                               thread float (&acc)[R][GROUP_CHUNK]) {
    if (count == 1) group_rows<1, R>(src, first, last, lanes, lane, x, offset, acc);
    else group_rows<GROUP_CHUNK, R>(src, first, last, lanes, lane, x, offset, acc);
}

template <uint R>
static inline void group_block_any(AffineRow m, uint count, uint first, uint last, uint lanes, uint lane,
                               device const float4 *x, thread const uint (&offset)[GROUP_CHUNK],
                               thread float (&acc)[R][GROUP_CHUNK]) {
    if (m.bits == 4) group_block(GroupAffine<4>{m}, count, first, last, lanes, lane, x, offset, acc);
    else group_block(GroupAffine<8>{m}, count, first, last, lanes, lane, x, offset, acc);
}

template <uint R>
static inline void group_block_pair_any(AffineRow g, AffineRow u, uint count, uint first, uint last, uint lanes, uint lane,
                                        device const float4 *x, thread const uint (&offset)[GROUP_CHUNK],
                                        thread float (&acc)[R][GROUP_CHUNK]) {
    if (g.bits == 4 && u.bits == 4)
        group_block(GroupAffinePair<4>{g, u}, count, first, last, lanes, lane, x, offset, acc);
    else if (g.bits == 8 && u.bits == 8)
        group_block(GroupAffinePair<8>{g, u}, count, first, last, lanes, lane, x, offset, acc);
    else {
        float ga[R / 2][GROUP_CHUNK], ua[R / 2][GROUP_CHUNK];
        group_block_any(g, count, first / 2, last / 2, lanes, lane, x, offset, ga);
        group_block_any(u, count, first / 2, last / 2, lanes, lane, x, offset, ua);
        #pragma unroll
        for (uint p = 0; p < R / 2; ++p)
            #pragma unroll
            for (uint t = 0; t < GROUP_CHUNK; ++t) {
                acc[2 * p][t] = ga[p][t];
                acc[2 * p + 1][t] = ua[p][t];
            }
    }
}

// Routed experts of the grouped projections: SlabExperts reads an expert's
// resident Q4 matrices, SplitExperts its split planes. All routed rows of a
// split expert share one decode: classify replays every token with a missing
// low plane it does not admit as a midpoint, so under the sentinel slot every
// remaining row is a midpoint row, and otherwise none is.
struct SlabExperts {
    device const uchar *slab;
    constant moe_expert_view *experts;
    template <uint R>
    void block(bool down, uint expert, uint count, uint first, uint last, uint lanes, uint lane,
               device const float4 *x, thread const uint (&offset)[GROUP_CHUNK], thread float (&acc)[R][GROUP_CHUNK]) {
        constant moe_expert_view &e = experts[expert];
        group_block(GroupAffine<4>{affine_row(slab, down ? e.down : e.gate_up, 0)}, count, first, last, lanes, lane,
                    x, offset, acc);
    }
};

struct SplitExperts {
    device const uchar *high, *low;
    device const uint *ready;
    constant q4bp_geometry *layout;
    uint whole_expert_lru;
    template <uint R>
    void block(bool down, uint expert, uint count, uint first, uint last, uint lanes, uint lane,
               device const float4 *x, thread const uint (&offset)[GROUP_CHUNK], thread float (&acc)[R][GROUP_CHUNK]) {
        constant q4bp_matrix *m = down ? &layout->down : &layout->gate_up;
        bool superscale = layout->scale_format == Q4BP_SCALE_U8_SUPERSCALE;
        uint slot = ready[expert];
        uint hi_index = whole_expert_lru ? slot : expert;
        device const uchar *hi = high + ulong(hi_index) * layout->hi_stride;
        if (slot == 0xffffffffu) {
            if (superscale) group_block(make_group_split<true, Mid2>(hi, nullptr, m), count, first, last, lanes, lane, x, offset, acc);
            else group_block(make_group_split<false, Mid2>(hi, nullptr, m), count, first, last, lanes, lane, x, offset, acc);
            return;
        }
        device const uchar *lo = low + ulong(slot) * layout->lo_stride;
        if (superscale) group_block(make_group_split<true, Mid3>(hi, lo, m), count, first, last, lanes, lane, x, offset, acc);
        else if (split_lo1(*layout, down)) group_block(make_group_split<false, Mid3>(hi, lo, m), count, first, last, lanes, lane, x, offset, acc);
        else {
            auto src = make_group_split<false, Exact>(hi, lo, m);
            // Fixed word counts remove runtime strides and the partial-SIMD
            // reduction from the native model's two inner projection loops.
            const uint cols = down ? 512u : 2048u;
            if (m->cols == cols) {
                src.cols_u16 = cols / 8;
                src.groups = cols / Q4BP_GROUP_SIZE;
                group_block(src, count, first, last, 32u, lane, x, offset, acc);
            } else {
                group_block(src, count, first, last, lanes, lane, x, offset, acc);
            }
        }
    }
};

// Tile row t's sum of block row r without dynamic register indexing.
template <uint R>
static inline float group_pick(thread const float (&acc)[R][GROUP_CHUNK], uint r, uint t) {
    float v = 0.0f;
    #pragma unroll
    for (uint i = 0; i < GROUP_CHUNK; ++i)
        if (i == t) v = acc[r][i];
    return v;
}

// Gate/up rows of one tile for lane-group block s (MOE_GROUP_GATE_UP_ROWS
// intermediate rows per lane group). The shared tile reads the resident
// gate and up matrices, a routed tile its expert's interleaved gate_up.
template <typename Routed>
static inline void group_gate_up_tile(device const uchar *resident, Routed routed, device const uint *lists,
                                      device const float *input, device float *activated,
                                      constant moe_resident_views &views, constant moe_shape &shape,
                                      moe_batch_tile tile, uint tokens, uint s, uint lane) {
    constexpr uint P = GROUP_GATE_UP_ROWS;
    bool shared = tile.expert == shape.experts;
    uint lanes = group_lanes(shape.hidden), blocks = 32 / lanes;
    uint total = shared ? shape.shared_intermediate : shape.intermediate;
    uint row = (s * blocks + lane / lanes) * P;
    if (row - (lane / lanes) * P >= total) return;
    uint first = min(row, total - 1);
    device const float4 *x = reinterpret_cast<device const float4 *>(input);
    for (uint base = 0; base < tile.count; base += GROUP_CHUNK) {
        uint n = min(GROUP_CHUNK, tile.count - base), offset[GROUP_CHUNK];
        #pragma unroll
        for (uint t = 0; t < GROUP_CHUNK; ++t)
            offset[t] = group_route(lists, tile, shape.experts, tokens, base + t).x * shape.hidden / 4;
        // Block row 2p is gate row first + p, 2p + 1 its up row (the routed interleave).
        float acc[2 * P][GROUP_CHUNK];
        if (shared) {
            group_block_pair_any(affine_row(resident, views.shared_gate, 0), affine_row(resident, views.shared_up, 0),
                                 n, 2 * first, 2 * total - 1, lanes, lane, x, offset, acc);
        } else {
            routed.template block<2 * P>(false, tile.expert, n, 2 * first, 2 * total - 1, lanes, lane, x, offset, acc);
        }
        uint t = lane % lanes;
        if (t < n) {
            uint2 to = group_route(lists, tile, shape.experts, tokens, base + t);
            device float *out = activated + activated_offset(shape, to.x, to.y);
            #pragma unroll
            for (uint p = 0; p < P; ++p) {
                float vg = group_pick(acc, 2 * p, t), vu = group_pick(acc, 2 * p + 1, t);
                if (row + p < total) out[row + p] = (vg * sigmoid(vg)) * vu;
            }
        }
    }
}

// Down rows of one tile for lane-group block s (MOE_GROUP_DOWN_PAIRS hidden
// row pairs per lane group): routed tiles write per-slot `down`, the shared
// tile `shared_out`.
template <typename Routed>
static inline void group_down_tile(device const uchar *resident, Routed routed, device const uint *lists,
                                   device const float *activated, device float *down, device float *shared_out,
                                   constant moe_shape &shape, constant q4_affine_view &shared_view,
                                   moe_batch_tile tile, uint tokens, uint s, uint lane) {
    bool shared = tile.expert == shape.experts;
    uint lanes = group_lanes(shared ? shape.shared_intermediate : shape.intermediate), blocks = 32 / lanes;
    uint total = shape.hidden / 2;
    uint pair = (s * blocks + lane / lanes) * MOE_GROUP_DOWN_PAIRS;
    if (pair - (lane / lanes) * MOE_GROUP_DOWN_PAIRS >= total) return;
    uint first = min(pair, total - 1) * 2, last = shape.hidden - 1;
    device const float4 *x = reinterpret_cast<device const float4 *>(activated);
    for (uint base = 0; base < tile.count; base += GROUP_CHUNK) {
        uint n = min(GROUP_CHUNK, tile.count - base), offset[GROUP_CHUNK];
        #pragma unroll
        for (uint t = 0; t < GROUP_CHUNK; ++t) {
            uint2 to = group_route(lists, tile, shape.experts, tokens, base + t);
            offset[t] = uint(activated_offset(shape, to.x, to.y) / 4);
        }
        float acc[GROUP_DOWN_ROWS][GROUP_CHUNK];
        if (shared) group_block_any(affine_row(resident, shared_view, 0), n, first, last, lanes, lane, x, offset, acc);
        else routed.template block<GROUP_DOWN_ROWS>(true, tile.expert, n, first, last, lanes, lane, x, offset, acc);
        uint t = lane % lanes;
        if (t < n) {
            uint2 to = group_route(lists, tile, shape.experts, tokens, base + t);
            device float *out = shared ? shared_out + ulong(to.x) * shape.hidden
                                       : down + (ulong(to.x) * Q4_ROUTER_K + to.y) * shape.hidden;
            #pragma unroll
            for (uint p = 0; p < MOE_GROUP_DOWN_PAIRS; ++p) {
                float2 v = float2(group_pick(acc, 2 * p, t), group_pick(acc, 2 * p + 1, t));
                if (pair + p < total) reinterpret_cast<device float2 *>(out + 2 * (pair + p))[0] = v;
            }
        }
    }
}

// Routed tiles only (moe_group_route plans no shared tile).
kernel void moe_group_gate_up(device const uchar *resident [[buffer(0)]],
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
                              uint3 threads [[threads_per_threadgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    group_gate_up_tile(resident, SlabExperts{slab, experts}, lists, input, activated, views, shape, tiles[group.y], tokens,
                       output_row(group.x, simd, threads.x), lane);
}

kernel void moe_group_down(device const uchar *resident [[buffer(0)]],
                           device const uchar *slab [[buffer(1)]],
                           constant moe_expert_view *experts [[buffer(2)]],
                           device const uint *lists [[buffer(3)]],
                           device const float *activated [[buffer(4)]],
                           device float *down [[buffer(5)]],
                           device float *shared_out [[buffer(6)]],
                           constant moe_shape &shape [[buffer(7)]],
                           device const moe_batch_tile *tiles [[buffer(8)]],
                           constant uint &tokens [[buffer(9)]],
                           constant q4_affine_view &shared_view [[buffer(10)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint3 threads [[threads_per_threadgroup]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    group_down_tile(resident, SlabExperts{slab, experts}, lists, activated, down, shared_out, shape, shared_view, tiles[group.y],
                    tokens, output_row(group.x, simd, threads.x), lane);
}

// In a short whole-expert tile, the classifier removed all missing slots.
// For the native shape a SIMD can load each token's inputs once for four
// rows: two interleaved gate/up pairs, or four contiguous down outputs.
template <bool Down, uint C>
static inline void verify_split_rows(GroupSplit<false, Exact> src, device const uint *routes,
                                     device const float *input, device float *out, uint row, uint lane) {
    constexpr uint cols = Down ? 512u : 2048u;
    constexpr uint rows = Down ? 2048u : 1024u;
    uint offset[GROUP_CHUNK], dest[C];
    #pragma unroll
    for (uint t = 0; t < C; ++t) {
        const uint route = routes[t], token = route / Q4_ROUTER_K;
        // Activated scratch interleaves one shared slot after each token's routed slots.
        const uint act = (route + token) * 512u;
        offset[t] = (Down ? act : token * 2048u) / 4;
        dest[t] = Down ? route * 2048u + row : act + row / 2;
    }
    src.cols_u16 = cols / 8;
    src.groups = cols / Q4BP_GROUP_SIZE;
    float acc[4][GROUP_CHUNK];
    group_rows<C, 4>(src, row, rows - 1, 32u, lane, reinterpret_cast<device const float4 *>(input), offset, acc);
    if (lane == 0) {
        #pragma unroll
        for (uint t = 0; t < C; ++t) {
            if (Down) {
                reinterpret_cast<device float4 *>(out + dest[t])[0] = float4(acc[0][t], acc[1][t], acc[2][t], acc[3][t]);
            } else {
                reinterpret_cast<device float2 *>(out + dest[t])[0] = float2(
                    (acc[0][t] * sigmoid(acc[0][t])) * acc[1][t], (acc[2][t] * sigmoid(acc[2][t])) * acc[3][t]);
            }
        }
    }
}

template <bool Down>
static inline bool verify_split_tile(device const uchar *hi, device const uchar *lo, device const uint *ready,
                                     device const uint *lists, device const float *input, device float *out,
                                     constant q4bp_geometry &layout, constant moe_shape &s, moe_batch_tile tile,
                                     uint tokens, uint whole, uint simd_row, uint lane) {
    if (!whole || layout.scale_format == Q4BP_SCALE_U8_SUPERSCALE || split_lo1(layout, Down) || s.hidden != 2048 ||
        s.intermediate != 512 || s.shared_intermediate != 512 || tile.expert == s.experts || tokens > 8) return false;
    const uint row = simd_row * 4;
    if (row >= (Down ? 2048u : 1024u)) return true;
    const uint slot = ready[tile.expert];
    auto src = make_group_split<false, Exact>(hi + ulong(slot) * layout.hi_stride, lo + ulong(slot) * layout.lo_stride,
                                             Down ? &layout.down : &layout.gate_up);
    device const uint *routes = lists + tile.expert * tokens + tile.first;
    uint t = 0;
    for (; t + 1 < tile.count; t += 2) verify_split_rows<Down, 2>(src, routes + t, input, out, row, lane);
    if (t < tile.count) verify_split_rows<Down, 1>(src, routes + t, input, out, row, lane);
    return true;
}

// Split planes: moe_group_split_route plans routed tiles and the shared tiles.
kernel void moe_group_split_gate_up(device const uchar *resident [[buffer(0)]],
                                    device const uchar *high [[buffer(1)]],
                                    device const uchar *low [[buffer(2)]],
                                    device const uint *ready [[buffer(3)]],
                                    device const uint *lists [[buffer(4)]],
                                    device const float *input [[buffer(5)]],
                                    device float *activated [[buffer(6)]],
                                    constant moe_resident_views &views [[buffer(7)]],
                                    constant moe_shape &shape [[buffer(8)]],
                                    device const moe_batch_tile *tiles [[buffer(9)]],
                                    constant uint &tokens [[buffer(10)]],
                                    constant q4bp_geometry &layout [[buffer(11)]],
                                    constant uint &whole_expert_lru [[buffer(12)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint3 threads [[threads_per_threadgroup]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    if (verify_split_tile<false>(high, low, ready, lists, input, activated, layout, shape, tiles[group.y], tokens,
                                 whole_expert_lru, output_row(group.x, simd, threads.x), lane)) return;
    group_gate_up_tile(resident, SplitExperts{high, low, ready, &layout, whole_expert_lru}, lists, input, activated,
                       views, shape, tiles[group.y], tokens, output_row(group.x, simd, threads.x), lane);
}

kernel void moe_group_split_down(device const uchar *resident [[buffer(0)]],
                                 device const uchar *high [[buffer(1)]],
                                 device const uchar *low [[buffer(2)]],
                                 device const uint *ready [[buffer(3)]],
                                 device const uint *lists [[buffer(4)]],
                                 device const float *activated [[buffer(5)]],
                                 device float *down [[buffer(6)]],
                                 device float *shared_out [[buffer(7)]],
                                 constant moe_shape &shape [[buffer(8)]],
                                 device const moe_batch_tile *tiles [[buffer(9)]],
                                 constant uint &tokens [[buffer(10)]],
                                 constant q4bp_geometry &layout [[buffer(11)]],
                                 constant q4_affine_view &shared_view [[buffer(12)]],
                                 constant uint &whole_expert_lru [[buffer(13)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint3 threads [[threads_per_threadgroup]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (verify_split_tile<true>(high, low, ready, lists, activated, down, layout, shape, tiles[group.y], tokens,
                                whole_expert_lru, output_row(group.x, simd, threads.x), lane)) return;
    group_down_tile(resident, SplitExperts{high, low, ready, &layout, whole_expert_lru}, lists, activated, down,
                    shared_out, shape, shared_view, tiles[group.y], tokens, output_row(group.x, simd, threads.x), lane);
}

#ifdef M1MOE_MOE_TEST_SPLIT
// Basis vectors expose the exact code used by the scalar dot, including
// mantissa insertion and the half-integer midpoint, without a reduction;
// slots 8..15 hold the grouped decode of the same word.
template <bool Superscale, DecodeMode Mode>
static inline void probe_split_codes(device const uchar *hi, device const uchar *lo, uint word, device float *out) {
    uint q = split_code_word<Mode>(hi, lo, word);
    float4 c0, c1;
    GroupSplit<Superscale, Mode>{hi, lo, nullptr, nullptr, nullptr, nullptr, 0, 0}.decode(0u, word, c0, c1);
    for (uint i = 0; i < 4; ++i) {
        float4 basis = 0.0f;
        basis[i] = 1.0f;
        out[i] = code_dot_4_word<Mode>(q, basis, float4(0.0f));
        out[i + 4] = code_dot_4_word<Mode>(q, float4(0.0f), basis);
        out[i + 8] = c0[i];
        out[i + 12] = c1[i];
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

// The shared expert of the grouped path runs beside the router: grid y is the
// MOE_GROUP_SHARED_TOKENS token tile. The first router_groups threadgroups
// project the router (one SIMD per router row and block of MOE_ROUTER_TOKENS
// tokens), the rest compute the shared gate/up rows; both match the scalar
// path bitwise.
static inline uint group_router_simds() {
    return (MOE_GROUP_SHARED_TOKENS + MOE_ROUTER_TOKENS - 1) / MOE_ROUTER_TOKENS;
}

kernel void moe_group_router_shared_gate_up(device const uchar *resident [[buffer(0)]],
                                            device const float *input [[buffer(1)]],
                                            device float *logits [[buffer(2)]],
                                            device float *shared_logit [[buffer(3)]],
                                            constant moe_resident_views &views [[buffer(4)]],
                                            device float *shared_gate [[buffer(5)]],
                                            device float *activated [[buffer(6)]],
                                            constant moe_shape &shape [[buffer(7)]],
                                            constant uint &tokens [[buffer(8)]],
                                            uint3 group [[threadgroup_position_in_grid]],
                                            uint3 threads [[threads_per_threadgroup]],
                                            uint simd [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    uint simds = threads.x / 32, s = output_row(group.x, simd, threads.x);
    uint rows = shape.experts + 1, router = rows * group_router_simds();
    uint router_groups = (router + simds - 1) / simds;
    moe_batch_tile tile = {shape.experts, group.y * MOE_GROUP_SHARED_TOKENS,
                           min(uint(MOE_GROUP_SHARED_TOKENS), tokens - group.y * MOE_GROUP_SHARED_TOKENS)};
    if (group.x >= router_groups) {
        group_gate_up_tile(resident, SlabExperts{resident, nullptr}, nullptr, input, activated, views, shape, tile, tokens,
                           s - router_groups * simds, lane);
        return;
    }
    if (s >= router) return;
    uint first = (s / rows) * MOE_ROUTER_TOKENS;
    if (first >= tile.count) return;
    router_rows(resident, input, logits, shared_logit, views, shared_gate, s % rows, tile.first + first,
                min(uint(MOE_ROUTER_TOKENS), tile.count - first), lane);
}

// Top-k (one SIMD per token of the tile) beside the shared expert's down rows.
kernel void moe_group_topk_shared_down(device const uchar *resident [[buffer(0)]],
                                       device const float *logits [[buffer(1)]],
                                       device q4_router_topk *topk [[buffer(2)]],
                                       device const float *activated [[buffer(3)]],
                                       device float *shared_out [[buffer(4)]],
                                       constant q4_affine_view &shared_view [[buffer(5)]],
                                       constant moe_shape &shape [[buffer(6)]],
                                       constant uint &tokens [[buffer(7)]],
                                       uint3 group [[threadgroup_position_in_grid]],
                                       uint3 threads [[threads_per_threadgroup]],
                                       uint simd [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    uint simds = threads.x / 32, s = output_row(group.x, simd, threads.x);
    uint topk_groups = (MOE_GROUP_SHARED_TOKENS + simds - 1) / simds;
    moe_batch_tile tile = {shape.experts, group.y * MOE_GROUP_SHARED_TOKENS,
                           min(uint(MOE_GROUP_SHARED_TOKENS), tokens - group.y * MOE_GROUP_SHARED_TOKENS)};
    if (group.x >= topk_groups) {
        group_down_tile(resident, SlabExperts{resident, nullptr}, nullptr, activated, nullptr, shared_out, shape, shared_view, tile,
                        tokens, s - topk_groups * simds, lane);
        return;
    }
    if (s < tile.count) router_topk(logits, topk, shape.experts, tile.first + s, lane);
}

// ---------------------------------------------------------------------------
// Layer-Major Streaming Prefill kernels (shared prefill + compact split MoE)
// ---------------------------------------------------------------------------

kernel void moe_stream_shared_gate_up(device const uchar *resident [[buffer(0)]],
                                      device const float *input [[buffer(1)]],
                                      device float *shared_act [[buffer(2)]],
                                      constant moe_resident_views &views [[buffer(3)]],
                                      constant moe_shape &shape [[buffer(4)]],
                                      constant uint &tokens [[buffer(5)]],
                                      uint3 group [[threadgroup_position_in_grid]],
                                      uint3 threads [[threads_per_threadgroup]],
                                      uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint P = GROUP_GATE_UP_ROWS;
    const uint s = output_row(group.x, simd, threads.x);
    const uint lanes = group_lanes(shape.hidden), blocks = 32 / lanes;
    const uint total = shape.shared_intermediate;
    const uint row = (s * blocks + lane / lanes) * P;
    if (row - (lane / lanes) * P >= total) return;
    const uint first_row = min(row, total - 1);
    const uint tok_first = group.y * MOE_GROUP_TILE_TOKENS;
    if (tok_first >= tokens) return;
    const uint tok_count = min(uint(MOE_GROUP_TILE_TOKENS), tokens - tok_first);
    device const float4 *x = reinterpret_cast<device const float4 *>(input);
    for (uint base = 0; base < tok_count; base += GROUP_CHUNK) {
        const uint n = min(GROUP_CHUNK, tok_count - base);
        uint offset[GROUP_CHUNK];
        #pragma unroll
        for (uint t = 0; t < GROUP_CHUNK; ++t)
            offset[t] = (tok_first + base + min(t, n - 1)) * (shape.hidden / 4);
        float acc[2 * P][GROUP_CHUNK];
        group_block_pair_any(affine_row(resident, views.shared_gate, 0),
                             affine_row(resident, views.shared_up, 0),
                             n, 2 * first_row, 2 * total - 1, lanes, lane, x, offset, acc);
        const uint t = lane % lanes;
        if (t < n) {
            device float *out = shared_act + ulong(tok_first + base + t) * shape.shared_intermediate;
            #pragma unroll
            for (uint p = 0; p < P; ++p) {
                const float vg = group_pick(acc, 2 * p, t), vu = group_pick(acc, 2 * p + 1, t);
                if (row + p < total) out[row + p] = (vg * sigmoid(vg)) * vu;
            }
        }
    }
}

kernel void moe_stream_shared_down(device const uchar *resident [[buffer(0)]],
                                   device const float *shared_act [[buffer(1)]],
                                   device const float *shared_gate [[buffer(2)]],
                                   device float *moe_out [[buffer(3)]],
                                   constant q4_affine_view &shared_view [[buffer(4)]],
                                   constant moe_shape &shape [[buffer(5)]],
                                   constant uint &tokens [[buffer(6)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint3 threads [[threads_per_threadgroup]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint s = output_row(group.x, simd, threads.x);
    const uint lanes = group_lanes(shape.shared_intermediate), blocks = 32 / lanes;
    const uint total = shape.hidden / 2;
    const uint pair = (s * blocks + lane / lanes) * MOE_GROUP_DOWN_PAIRS;
    if (pair - (lane / lanes) * MOE_GROUP_DOWN_PAIRS >= total) return;
    const uint first_row = min(pair, total - 1) * 2, last_row = shape.hidden - 1;
    const uint tok_first = group.y * MOE_GROUP_TILE_TOKENS;
    if (tok_first >= tokens) return;
    const uint tok_count = min(uint(MOE_GROUP_TILE_TOKENS), tokens - tok_first);
    device const float4 *x = reinterpret_cast<device const float4 *>(shared_act);
    for (uint base = 0; base < tok_count; base += GROUP_CHUNK) {
        const uint n = min(GROUP_CHUNK, tok_count - base);
        uint offset[GROUP_CHUNK];
        #pragma unroll
        for (uint t = 0; t < GROUP_CHUNK; ++t)
            offset[t] = (tok_first + base + min(t, n - 1)) * (shape.shared_intermediate / 4);
        float acc[GROUP_DOWN_ROWS][GROUP_CHUNK];
        group_block_any(affine_row(resident, shared_view, 0), n, first_row, last_row, lanes, lane, x, offset, acc);
        const uint t = lane % lanes;
        if (t < n) {
            const uint tok = tok_first + base + t;
            const float g = shared_gate[tok];
            device float *out = moe_out + ulong(tok) * shape.hidden;
            #pragma unroll
            for (uint p = 0; p < MOE_GROUP_DOWN_PAIRS; ++p) {
                const float2 v = float2(group_pick(acc, 2 * p, t), group_pick(acc, 2 * p + 1, t)) * g;
                if (pair + p < total) reinterpret_cast<device float2 *>(out + 2 * (pair + p))[0] = v;
            }
        }
    }
}

// Epilogue of the dense shared-expert gate/up GEMM. `projected` rows hold [shared gate (S), shared up (S)] ld floats
// apart; one SIMD per token computes act = silu(gate) * up * sigmoid(shared router logit).
kernel void moe_stream_dense_shared_act(device const float *projected [[buffer(0)]],
                                        device const float *shared_gate [[buffer(1)]],
                                        device float *shared_act [[buffer(2)]],
                                        constant moe_shape &shape [[buffer(3)]],
                                        constant uint &ld [[buffer(4)]],
                                        constant uint &tokens [[buffer(5)]],
                                        uint group [[threadgroup_position_in_grid]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint simds [[simdgroups_per_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint token = group * simds + simd;
    if (token >= tokens) return;
    const float gate = shared_gate[token];
    device const float *gate_rows = projected + ulong(token) * ld;
    device const float *up_rows = gate_rows + shape.shared_intermediate;
    device float *act = shared_act + ulong(token) * shape.shared_intermediate;
    for (uint j = lane; j < shape.shared_intermediate; j += 32) {
        const float vg = gate_rows[j];
        act[j] = ((vg * sigmoid(vg)) * up_rows[j]) * gate;
    }
}

kernel void moe_stream_split_gate_up(device const uchar *high [[buffer(0)]],
                                     device const uchar *low [[buffer(1)]],
                                     device const uint *ready [[buffer(2)]],
                                     device const uint *assign_tok [[buffer(3)]],
                                     device const float *input [[buffer(4)]],
                                     device float *activated [[buffer(5)]],
                                     device const moe_batch_tile *tiles [[buffer(6)]],
                                     constant moe_shape &shape [[buffer(7)]],
                                     constant q4bp_geometry &layout [[buffer(8)]],
                                     constant uint &whole_expert_lru [[buffer(9)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint3 threads [[threads_per_threadgroup]],
                                     uint simd [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint P = GROUP_GATE_UP_ROWS;
    const moe_batch_tile tile = tiles[group.y];
    const uint s = output_row(group.x, simd, threads.x);
    const uint lanes = group_lanes(shape.hidden), blocks = 32 / lanes;
    const uint total = shape.intermediate;
    const uint row = (s * blocks + lane / lanes) * P;
    if (row - (lane / lanes) * P >= total) return;
    const uint first_row = min(row, total - 1);
    device const float4 *x = reinterpret_cast<device const float4 *>(input);
    SplitExperts routed{high, low, ready, &layout, whole_expert_lru};
    for (uint base = 0; base < tile.count; base += GROUP_CHUNK) {
        const uint n = min(GROUP_CHUNK, tile.count - base);
        uint offset[GROUP_CHUNK];
        #pragma unroll
        for (uint t = 0; t < GROUP_CHUNK; ++t) {
            const uint a = tile.first + base + min(t, n - 1);
            offset[t] = assign_tok[a] * (shape.hidden / 4);
        }
        float acc[2 * P][GROUP_CHUNK];
        routed.template block<2 * P>(false, tile.expert, n, 2 * first_row, 2 * total - 1, lanes, lane, x, offset, acc);
        const uint t = lane % lanes;
        if (t < n) {
            const uint a = tile.first + base + t;
            device float *out = activated + ulong(a) * shape.intermediate;
            #pragma unroll
            for (uint p = 0; p < P; ++p) {
                const float vg = group_pick(acc, 2 * p, t), vu = group_pick(acc, 2 * p + 1, t);
                if (row + p < total) out[row + p] = (vg * sigmoid(vg)) * vu;
            }
        }
    }
}

kernel void moe_stream_split_down(device const uchar *high [[buffer(0)]],
                                  device const uchar *low [[buffer(1)]],
                                  device const uint *ready [[buffer(2)]],
                                  device const float *activated [[buffer(3)]],
                                  device float *down [[buffer(4)]],
                                  device const moe_batch_tile *tiles [[buffer(5)]],
                                  constant moe_shape &shape [[buffer(6)]],
                                  constant q4bp_geometry &layout [[buffer(7)]],
                                  constant uint &whole_expert_lru [[buffer(8)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint3 threads [[threads_per_threadgroup]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const moe_batch_tile tile = tiles[group.y];
    const uint s = output_row(group.x, simd, threads.x);
    const uint lanes = group_lanes(shape.intermediate), blocks = 32 / lanes;
    const uint total = shape.hidden / 2;
    const uint pair = (s * blocks + lane / lanes) * MOE_GROUP_DOWN_PAIRS;
    if (pair - (lane / lanes) * MOE_GROUP_DOWN_PAIRS >= total) return;
    const uint first_row = min(pair, total - 1) * 2, last_row = shape.hidden - 1;
    device const float4 *x = reinterpret_cast<device const float4 *>(activated);
    SplitExperts routed{high, low, ready, &layout, whole_expert_lru};
    for (uint base = 0; base < tile.count; base += GROUP_CHUNK) {
        const uint n = min(GROUP_CHUNK, tile.count - base);
        uint offset[GROUP_CHUNK];
        #pragma unroll
        for (uint t = 0; t < GROUP_CHUNK; ++t)
            offset[t] = (tile.first + base + min(t, n - 1)) * (shape.intermediate / 4);
        float acc[GROUP_DOWN_ROWS][GROUP_CHUNK];
        routed.template block<GROUP_DOWN_ROWS>(true, tile.expert, n, first_row, last_row, lanes, lane, x, offset, acc);
        const uint t = lane % lanes;
        if (t < n) {
            const uint a = tile.first + base + t;
            device float *out = down + ulong(a) * shape.hidden;
            #pragma unroll
            for (uint p = 0; p < MOE_GROUP_DOWN_PAIRS; ++p) {
                const float2 v = float2(group_pick(acc, 2 * p, t), group_pick(acc, 2 * p + 1, t));
                if (pair + p < total) reinterpret_cast<device float2 *>(out + 2 * (pair + p))[0] = v;
            }
        }
    }
}

/* Zeroes count4 float4 values: the compute form of a blit fill, for use inside an open compute encoder. */
kernel void moe_zero_f32x4(device float4 *out [[buffer(0)]], constant uint &count4 [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
    if (i < count4) out[i] = float4(0.0f);
}

kernel void moe_stream_scatter_add(device const float *down [[buffer(0)]],
                                   device const float *assign_wt [[buffer(1)]],
                                   device const uint *touched_tok [[buffer(2)]],
                                   device const uint *tok_off [[buffer(3)]],
                                   device const uint *tok_assign [[buffer(4)]],
                                   device float *moe_out [[buffer(5)]],
                                   constant uint &hidden [[buffer(6)]],
                                   constant uint &touched_count [[buffer(7)]],
                                   uint2 pos [[thread_position_in_grid]]) {
    const uint h = pos.x, u = pos.y;
    if (h >= hidden || u >= touched_count) return;
    const uint tok = touched_tok[u];
    const uint begin = tok_off[u], end = tok_off[u + 1];
    const ulong out_idx = ulong(tok) * hidden + h;
    float sum = moe_out[out_idx];
    for (uint i = begin; i < end; ++i) {
        const uint a = tok_assign[i];
        sum = fma(assign_wt[a], down[ulong(a) * hidden + h], sum);
    }
    moe_out[out_idx] = sum;
}

// Dense FP16 copy of one routed expert's split matrix for GEMM prefill: out[row, col] = half(scale * code + bias)
// with the codes and group terms SplitExperts::block reads, computed in FP32. One thread per row and 8-column word.
template <typename Src>
static inline void split_expand(Src src, uint row, uint word, uint cols, device half4 *out) {
    float4 c0, c1;
    src.decode(src.row(row), word, c0, c1);
    const float2 sb = src.meta(src.row(row), src.group(word));
    device half4 *o = out + (ulong(row) * cols + 8 * word) / 4;
    o[0] = half4(fma(float4(sb.x), c0, float4(sb.y)));
    o[1] = half4(fma(float4(sb.x), c1, float4(sb.y)));
}

kernel void moe_stream_split_expand(device const uchar *high [[buffer(0)]],
                                    device const uchar *low [[buffer(1)]],
                                    device const uint *ready [[buffer(2)]],
                                    device half4 *out [[buffer(3)]],
                                    constant q4bp_geometry &layout [[buffer(4)]],
                                    constant uint &whole_expert_lru [[buffer(5)]],
                                    constant moe_stream_expand_args &args [[buffer(6)]],
                                    uint2 pos [[thread_position_in_grid]]) {
    constant q4bp_matrix *m = args.down ? &layout.down : &layout.gate_up;
    if (pos.x >= m->cols / 8 || pos.y >= m->rows) return;
    const uint slot = ready[args.expert];
    device const uchar *hi = high + ulong(whole_expert_lru ? slot : args.expert) * layout.hi_stride;
    if (slot == 0xffffffffu) {
        split_expand(make_group_split<false, Mid2>(hi, nullptr, m), pos.y, pos.x, m->cols, out);
        return;
    }
    device const uchar *lo = low + ulong(slot) * layout.lo_stride;
    if (split_lo1(layout, args.down != 0)) split_expand(make_group_split<false, Mid3>(hi, lo, m), pos.y, pos.x, m->cols, out);
    else split_expand(make_group_split<false, Exact>(hi, lo, m), pos.y, pos.x, m->cols, out);
}

// True when v does not round to a finite half under the 65504 limit: |v| > 65504, infinity or NaN. Compares the bits
// of |v|, which stay correct if the compiler assumes no NaN.
inline bool outside_half_range(float v) { return (as_type<uint>(v) & 0x7fffffffu) > as_type<uint>(65504.0f); }

// The dense expert path rounds runtime data to FP16 in the two kernels below and does not clamp. A value outside the
// FP16 range records its layer in *overflow, which starts at 0xffffffff; the lowest layer wins.
inline void record_half_overflow(device atomic_uint *overflow, uint layer) {
    atomic_fetch_min_explicit(overflow, layer, memory_order_relaxed);
}

// rows[i] = half(input[assign_tok[i]]), in float4 units of the input.
kernel void moe_stream_gather(device const uint *assign_tok [[buffer(0)]],
                              device const float4 *input [[buffer(1)]],
                              device half4 *rows [[buffer(2)]],
                              constant uint &quads [[buffer(3)]],
                              device atomic_uint *overflow [[buffer(4)]],
                              constant uint &layer [[buffer(5)]],
                              uint2 pos [[thread_position_in_grid]]) {
    if (pos.x >= quads) return;
    const float4 v = input[ulong(assign_tok[pos.y]) * quads + pos.x];
    if (outside_half_range(v.x) || outside_half_range(v.y) || outside_half_range(v.z) || outside_half_range(v.w))
        record_half_overflow(overflow, layer);
    rows[ulong(pos.y) * quads + pos.x] = half4(v);
}

// activated[i, p] = half(silu(gate) * up) from the interleaved FP32 (gate, up) pairs of a dense gate_up product.
kernel void moe_stream_activate(device const float2 *gate_up [[buffer(0)]],
                                device half *activated [[buffer(1)]],
                                constant uint &intermediate [[buffer(2)]],
                                device atomic_uint *overflow [[buffer(3)]],
                                constant uint &layer [[buffer(4)]],
                                uint2 pos [[thread_position_in_grid]]) {
    if (pos.x >= intermediate) return;
    const float2 v = gate_up[ulong(pos.y) * intermediate + pos.x];
    const float a = (v.x * sigmoid(v.x)) * v.y;
    if (outside_half_range(a)) record_half_overflow(overflow, layer);
    activated[ulong(pos.y) * intermediate + pos.x] = half(a);
}

struct moe_spec_gate_params {
    uint layer;
    uint tokens;
    uint experts;
    uint low_slots;
    uint zero_from_slot;
    uint route_stride;
    uint clear_batch_grids;
};

kernel void moe_spec_gate_check(device const q4_router_topk *topk [[buffer(0)]],
                                device const uint *ready [[buffer(1)]],
                                device uint *indirect_args [[buffer(2)]],
                                device uint *abort_state [[buffer(3)]],
                                device uint *route_log [[buffer(4)]],
                                device uint *batch_grids [[buffer(5)]],
                                constant moe_spec_gate_params &p [[buffer(6)]],
                                uint tid [[thread_index_in_threadgroup]]) {
    if (abort_state[0] != 0xffffffffu) return;
    const uint total_routes = p.tokens * Q4_ROUTER_K;
    bool miss = false;
    for (uint idx = tid; idx < total_routes; idx += 32u) {
        const uint t = idx / Q4_ROUTER_K;
        const uint k = idx % Q4_ROUTER_K;
        const uint id = topk[t].ids[k];
        route_log[p.layer * p.route_stride + idx] = id;
        if (id >= p.experts) {
            miss = true;
        } else {
            const uint slot = ready[id];
            if (slot == 0xffffffffu || slot >= p.low_slots) miss = true;
        }
    }
    if (simd_any(miss)) {
        if (tid == 0u) abort_state[0] = p.layer;
        const uint total_slots = abort_state[1];
        for (uint s = p.zero_from_slot + tid; s < total_slots; s += 32u) {
            const uint base = s * 3u;
            indirect_args[base] = 0u;
            indirect_args[base + 1u] = 0u;
            indirect_args[base + 2u] = 0u;
        }
        if (p.clear_batch_grids && tid < 6u) batch_grids[tid] = 0u;
    }
}
