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
