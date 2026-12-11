// Opt-in reassociated projections. The scalar-order kernels remain the default.
struct AffineCodes8 { float4 lo, hi; };

static inline uint affine_word(device const uchar *p, bool aligned) {
    if (aligned) return *reinterpret_cast<device const uint *>(p);
    return uint(p[0]) | uint(p[1]) << 8 | uint(p[2]) << 16 | uint(p[3]) << 24;
}

template <uint Bits>
static inline AffineCodes8 affine_unpack(device const uchar *p, bool aligned) {
    if (Bits == 8) {
        const uint2 words = aligned ? *reinterpret_cast<device const uint2 *>(p)
                                    : uint2(affine_word(p,false), affine_word(p+4,false));
        return {float4(as_type<uchar4>(words.x)), float4(as_type<uchar4>(words.y))};
    }
    const uint a = affine_word(p, aligned);
    const uint b = a >> 8;
    const half2 n04 = as_type<half2>((a & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 n15 = as_type<half2>((a & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    const half2 n26 = as_type<half2>((b & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 n37 = as_type<half2>((b & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    return {float4(n04.x,n15.x,n26.x,n37.x), float4(n04.y,n15.y,n26.y,n37.y)};
}

template <typename T, typename V>
static inline float4 affine_input(device const T *p, bool aligned) {
    if (aligned) return float4(*reinterpret_cast<device const V *>(p));
    return float4(p[0],p[1],p[2],p[3]);
}

static inline float affine_acc(AffineCodes8 codes, float4 x, float4 y, float s, float b, float acc) {
    return fma(s, dot(codes.lo,x) + dot(codes.hi,y), fma(b, dot(x + y,float4(1)), acc));
}

template <uint Bits>
static float q4_affine_b1_row(device const uchar *q, device const half *scale, device const half *bias,
                              device const float *input, uint groups, uint lane, bool qa, bool xa) {
    float acc = 0;
    for (uint g = lane >> 3; g < groups; g += 4) {
        const uint word = g * 8 + (lane & 7u);
        const AffineCodes8 codes = affine_unpack<Bits>(q + ulong(word) * Bits, qa);
        const device float *p = input + ulong(word) * 8;
        acc = affine_acc(codes, affine_input<float,float4>(p,xa), affine_input<float,float4>(p+4,xa),
                         float(scale[g]), float(bias[g]), acc);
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
    const bool qa = (v.q.offset & (v.bits == 8 ? 7u : 3u)) == 0, xa = (offsets.x & 15u) == 0;
    const float acc = v.bits == 4 ? q4_affine_b1_row<4>(q, scale, bias, input, groups, lane, qa, xa)
                                  : q4_affine_b1_row<8>(q, scale, bias, input, groups, lane, qa, xa);
    const float total = simd_sum(acc);
    if (lane == 0) reinterpret_cast<device float *>(y + offsets.y)[row] = total;
}

// Each group computes a [token tile, row tile] of the output. It loads each
// input tile once for four output rows; each SIMD-group owns one output row
// and decodes each of its weights once for all eight token accumulators.
// Each lane owns eight consecutive columns and reuses their codes across tokens.
enum { AFFINE_K_TILE = 256 };
kernel void q4_affine_project_tile(device const uchar *w [[buffer(0)]], device const uchar *x [[buffer(1)]],
                                   device uchar *y [[buffer(2)]], constant q4_affine_view &v [[buffer(3)]],
                                   constant ulong2 &offsets [[buffer(4)]], constant uint2 &types [[buffer(5)]],
                                   constant uint &tokens [[buffer(6)]],
                                   uint2 pos [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
    threadgroup float4 input_tile[Q4_AFFINE_BATCH_TOKENS][AFFINE_K_TILE / 4];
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
    const bool f32 = types.x == Q4_DTYPE_F32;
    const bool xa = (offsets.x & (f32 ? 15u : 7u)) == 0, qa = (v.q.offset & (v.bits == 8 ? 7u : 3u)) == 0;
    float acc[Q4_AFFINE_BATCH_TOKENS] = {};
    for (ulong base = 0; base < v.cols; base += AFFINE_K_TILE) {
        const uint k = uint(min(ulong(AFFINE_K_TILE), v.cols - base));
        for (uint i = tid; i < count * (AFFINE_K_TILE / 4); i += lanes * Q4_AFFINE_BATCH_ROWS) {
            const uint t = i / (AFFINE_K_TILE / 4), c = i % (AFFINE_K_TILE / 4);
            if (4 * c < k) {
                const ulong idx = (token + t) * v.cols + base + 4 * c;
                input_tile[t][c] = f32 ? affine_input<float,float4>(reinterpret_cast<device const float *>(in) + idx, xa)
                                       : affine_input<half,half4>(reinterpret_cast<device const half *>(in) + idx, xa);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live_row) {
            for (uint c = 8 * lane; c < k; c += 8 * lanes) {
                const ulong at = base + c, group = at / Q4_GROUP_SIZE;
                const float s = float(scale[group]), b = float(bias[group]);
                const AffineCodes8 codes = v.bits == 4 ? affine_unpack<4>(q + at / 2, qa)
                                                       : affine_unpack<8>(q + at, qa);
                #pragma unroll
                for (uint t = 0; t < Q4_AFFINE_BATCH_TOKENS; ++t)
                    if (t < count) acc[t] = affine_acc(codes,input_tile[t][c / 4],input_tile[t][c / 4 + 1],s,b,acc[t]);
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
// SIMD-group owns one output row of both matrices and runs the tile kernel's lane-to-column
// assignment, ascending K order and affine_acc reduction for each, so gate[t, r] and up[t, r] are
// bit-identical to two separate q4_affine_project_tile dispatches. The epilogue is df2_silu_mul's
// expression on those values, so act is bit-identical to the unfused three-dispatch sequence. F32
// in, F32 out; the two views share one weights buffer and one input and have the same rows and cols.
kernel void q4_affine_project_gate_up_silu_tile(device const uchar *w [[buffer(0)]], device const uchar *x [[buffer(1)]],
                                                device uchar *y [[buffer(2)]], constant q4_affine_view &vg [[buffer(3)]],
                                                constant ulong2 &offsets [[buffer(4)]], constant uint &tokens [[buffer(5)]],
                                                constant q4_affine_view &vu [[buffer(6)]],
                                                uint2 pos [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
    threadgroup float4 input_tile[Q4_AFFINE_BATCH_TOKENS][AFFINE_K_TILE / 4];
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
    const bool xa = (offsets.x & 15u) == 0;
    const bool qa_g = (vg.q.offset & (vg.bits == 8 ? 7u : 3u)) == 0, qa_u = (vu.q.offset & (vu.bits == 8 ? 7u : 3u)) == 0;
    float acc_g[Q4_AFFINE_BATCH_TOKENS] = {};
    float acc_u[Q4_AFFINE_BATCH_TOKENS] = {};
    for (ulong base = 0; base < vg.cols; base += AFFINE_K_TILE) {
        const uint k = uint(min(ulong(AFFINE_K_TILE), vg.cols - base));
        for (uint i = tid; i < count * (AFFINE_K_TILE / 4); i += lanes * Q4_AFFINE_BATCH_ROWS) {
            const uint t = i / (AFFINE_K_TILE / 4), c = i % (AFFINE_K_TILE / 4);
            if (4 * c < k) input_tile[t][c] = affine_input<float,float4>(in + (token + t) * vg.cols + base + 4 * c, xa);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live_row) {
            for (uint c = 8 * lane; c < k; c += 8 * lanes) {
                const ulong at = base + c, group = at / Q4_GROUP_SIZE;
                const float s_g = float(scale_g[group]), b_g = float(bias_g[group]);
                const float s_u = float(scale_u[group]), b_u = float(bias_u[group]);
                const AffineCodes8 codes_g = vg.bits == 4 ? affine_unpack<4>(qg + at / 2, qa_g) : affine_unpack<8>(qg + at, qa_g);
                const AffineCodes8 codes_u = vu.bits == 4 ? affine_unpack<4>(qu + at / 2, qa_u) : affine_unpack<8>(qu + at, qa_u);
                #pragma unroll
                for (uint t = 0; t < Q4_AFFINE_BATCH_TOKENS; ++t)
                    if (t < count) {
                        acc_g[t] = affine_acc(codes_g, input_tile[t][c / 4], input_tile[t][c / 4 + 1], s_g, b_g, acc_g[t]);
                        acc_u[t] = affine_acc(codes_u, input_tile[t][c / 4], input_tile[t][c / 4 + 1], s_u, b_u, acc_u[t]);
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

#include "affine_q8_fast.inc"
#include "affine_q4_fast.inc"

#define AFFINE_MMA_SK_KERNEL(Name, Impl, SGs, Frags) \
kernel void Name(device const uchar *w [[buffer(0)]], device const uchar *x [[buffer(1)]], \
                 device uchar *y [[buffer(2)]], constant q4_affine_view &v [[buffer(3)]], \
                 constant ulong2 &offsets [[buffer(4)]], constant uint &tokens [[buffer(5)]], \
                 uint2 pos [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float scratch[(SGs) * (Frags) * 64u]; \
    Impl<(SGs), (Frags)>(w, x, y, v, offsets, tokens, scratch, pos, sg, lane); \
}

AFFINE_MMA_SK_KERNEL(q4_affine_q8_mma_sk4_r32, q8_mma_f32_splitk, 4, 4)
AFFINE_MMA_SK_KERNEL(q4_affine_q8_mma_sk2_r32, q8_mma_f32_splitk, 2, 4)
AFFINE_MMA_SK_KERNEL(q4_affine_q8_mma_sk4_r16, q8_mma_f32_splitk, 4, 2)
AFFINE_MMA_SK_KERNEL(q4_affine_q8_mma_sk8_r16, q8_mma_f32_splitk, 8, 2)
AFFINE_MMA_SK_KERNEL(q4_affine_q8_mma_sk8_r8,  q8_mma_f32_splitk, 8, 1)
AFFINE_MMA_SK_KERNEL(q4_affine_q4_mma_sk4_r32, q4_mma_f32_splitk, 4, 4)
AFFINE_MMA_SK_KERNEL(q4_affine_q4_mma_sk2_r32, q4_mma_f32_splitk, 2, 4)
AFFINE_MMA_SK_KERNEL(q4_affine_q4_mma_sk4_r16, q4_mma_f32_splitk, 4, 2)
AFFINE_MMA_SK_KERNEL(q4_affine_q4_mma_sk8_r16, q4_mma_f32_splitk, 8, 2)
AFFINE_MMA_SK_KERNEL(q4_affine_q4_mma_sk8_r8,  q4_mma_f32_splitk, 8, 1)
#undef AFFINE_MMA_SK_KERNEL

#define AFFINE_DIR_SK_KERNEL(Name, Impl, SGs) \
kernel void Name(device const uchar *w [[buffer(0)]], device const uchar *x [[buffer(1)]], \
                 device uchar *y [[buffer(2)]], constant q4_affine_view &v [[buffer(3)]], \
                 constant ulong2 &offsets [[buffer(4)]], constant uint &tokens [[buffer(5)]], \
                 uint2 pos [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float partials[(SGs) * 8u]; \
    Impl<(SGs)>(w, x, y, v, offsets, tokens, partials, pos, sg, lane); \
}

AFFINE_DIR_SK_KERNEL(q4_affine_q8_dir_8sg,  q8_direct_splitk_1row, 8)
AFFINE_DIR_SK_KERNEL(q4_affine_q8_dir_16sg, q8_direct_splitk_1row, 16)
AFFINE_DIR_SK_KERNEL(q4_affine_q4_dir_8sg,  q4_direct_splitk_1row, 8)
AFFINE_DIR_SK_KERNEL(q4_affine_q4_dir_16sg, q4_direct_splitk_1row, 16)
#undef AFFINE_DIR_SK_KERNEL

#define AFFINE_GATE_UP_SK_KERNEL(Name, Impl) \
kernel void Name(device const uchar *w [[buffer(0)]], device const uchar *x [[buffer(1)]], \
                 device uchar *y [[buffer(2)]], constant q4_affine_view &vg [[buffer(3)]], \
                 constant ulong2 &offsets [[buffer(4)]], constant uint &tokens [[buffer(5)]], \
                 constant q4_affine_view &vu [[buffer(6)]], \
                 uint2 pos [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float scratch[4u * 4u * 64u]; \
    Impl<4u, 2u>(w, x, y, vg, vu, offsets, tokens, scratch, pos, sg, lane); \
}

AFFINE_GATE_UP_SK_KERNEL(q4_affine_q8_gate_up_silu_sk4_r16, q8_gate_up_silu_mma_f32_splitk)
AFFINE_GATE_UP_SK_KERNEL(q4_affine_q4_gate_up_silu_sk4_r16, q4_gate_up_silu_mma_f32_splitk)
#undef AFFINE_GATE_UP_SK_KERNEL
