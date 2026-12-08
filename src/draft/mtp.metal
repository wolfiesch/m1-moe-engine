#include <metal_stdlib>
using namespace metal;
#include "../../include/q4_contract.h"

/* MTP (blk.40) edge kernels: embedding gather + RMS, flat-hidden RMS, eh_proj fuse, greedy argmax.
 * Everything is FP32 with precise math (compile with -fno-fast-math). The trunk kernels do the
 * hyper-connections, attention and MoE; the eh_proj / lm_head matrix products use q4_affine_project. */

constant constexpr uint kGroup = 256;   /* threads per group for the row kernels */
constant constexpr uint kSimds = kGroup / 32;

static inline float bf16_at(device const uchar *base, ulong offset, uint i) {
    const ushort bits = *reinterpret_cast<device const ushort *>(base + offset + 2ul * i);
    return as_type<float>(uint(bits) << 16);
}

/* One group sums its threads' partial squares. */
static inline float group_sum(float v, threadgroup float *scratch, uint tid) {
    v = simd_sum(v);
    if ((tid & 31) == 0) scratch[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint s = 0; s < kSimds; ++s) total += scratch[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

struct mtp_row_args {
    ulong gamma_offset;  /* byte offset of the raw BF16 gamma inside `gamma` */
    uint width;          /* elements per row */
    float eps;
    uint vocab;          /* embedding rows */
    uint pad;
};

/* out[t, :] = RMS(embedding[ids[t], :]) * (1 + gamma). An id outside the table yields NaN. */
kernel void mtp_embed_norm(device const uchar *table [[buffer(0)]], constant q4_affine_view &v [[buffer(1)]],
                           device const uint *ids [[buffer(2)]], device const uchar *gamma [[buffer(3)]],
                           constant mtp_row_args &a [[buffer(4)]], device float *out [[buffer(5)]],
                           uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[kSimds];
    const uint width = a.width, id = ids[t];
    device float *dst = out + ulong(t) * width;
    if (id >= a.vocab) {
        for (uint c = tid; c < width; c += kGroup) dst[c] = NAN;
        return;
    }
    const ulong groups = width / Q4_GROUP_SIZE;
    device const uchar *q = table + v.q.offset + ulong(id) * (width / 8) * v.bits;
    device const half *scale = reinterpret_cast<device const half *>(table + v.scale.offset) + ulong(id) * groups;
    device const half *bias = reinterpret_cast<device const half *>(table + v.bias.offset) + ulong(id) * groups;
    float ss = 0;
    for (uint c = tid; c < width; c += kGroup) {
        const uint code = v.bits == 4 ? q4_nibble(q[c >> 1], c) : q[c];
        const float x = fma(float(code), float(scale[c / Q4_GROUP_SIZE]), float(bias[c / Q4_GROUP_SIZE]));
        dst[c] = x;
        ss = fma(x, x, ss);
    }
    const float r = 1.0f / sqrt(group_sum(ss, scratch, tid) / float(width) + a.eps);
    for (uint c = tid; c < width; c += kGroup) dst[c] = dst[c] * r * (1.0f + bf16_at(gamma, a.gamma_offset, c));
}

/* out[t, :] = RMS over the whole flat row (all four streams together) * (1 + gamma). */
kernel void mtp_hidden_norm(device const float *hidden [[buffer(0)]], device const uchar *gamma [[buffer(1)]],
                            constant mtp_row_args &a [[buffer(2)]], device float *out [[buffer(3)]],
                            uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[kSimds];
    const uint width = a.width;
    device const float *src = hidden + ulong(t) * width;
    device float *dst = out + ulong(t) * width;
    float ss = 0;
    for (uint c = tid; c < width; c += kGroup) ss = fma(src[c], src[c], ss);
    const float r = 1.0f / sqrt(group_sum(ss, scratch, tid) / float(width) + a.eps);
    for (uint c = tid; c < width; c += kGroup) dst[c] = src[c] * r * (1.0f + bf16_at(gamma, a.gamma_offset, c));
}

/* res[t, s, i] = fe[t, i] + fh[t * 4 + s, i]   (eh_proj on concat[e, hn_s]) */
kernel void mtp_fuse(device const float *fe [[buffer(0)]], device const float *fh [[buffer(1)]],
                     device float *res [[buffer(2)]], constant uint &hidden [[buffer(3)]],
                     uint2 pos [[thread_position_in_grid]]) {
    const uint streams = Q4_HC_STREAMS, i = pos.x, t = pos.y;
    if (i >= hidden * streams) return;
    const uint s = i / hidden, c = i - s * hidden;
    res[ulong(t) * hidden * streams + i] = fe[ulong(t) * hidden + c] + fh[(ulong(t) * streams + s) * hidden + c];
}

struct mtp_best {
    float value;
    uint index;
};

/* Is (a, i) preferred over (b, j)? Greater value wins, a NaN beats any number, ties go to the lower index. */
static inline bool better(float a, uint i, float b, uint j) {
    const bool an = isnan(a), bn = isnan(b);
    if (an != bn) return an;
    if (an) return i < j;
    return a > b || (a == b && i < j);
}

static inline mtp_best reduce_best(mtp_best mine, threadgroup mtp_best *scratch, uint tid) {
    for (uint d = 16; d > 0; d >>= 1) {
        const float ov = simd_shuffle_down(mine.value, d);
        const uint oi = simd_shuffle_down(mine.index, d);
        if (better(ov, oi, mine.value, mine.index)) mine = {ov, oi};
    }
    if ((tid & 31) == 0) scratch[tid >> 5] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mtp_best best = scratch[0];
    for (uint s = 1; s < kSimds; ++s)
        if (better(scratch[s].value, scratch[s].index, best.value, best.index)) best = scratch[s];
    return best;
}

struct mtp_argmax_args {
    uint count;
    uint chunk;
};

kernel void mtp_argmax_partial(device const float *logits [[buffer(0)]], device mtp_best *partial [[buffer(1)]],
                               constant mtp_argmax_args &a [[buffer(2)]],
                               uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup mtp_best scratch[kSimds];
    const uint begin = g * a.chunk, end = min(begin + a.chunk, a.count);
    mtp_best mine = {-INFINITY, 0xFFFFFFFFu};
    for (uint i = begin + tid; i < end; i += kGroup)
        if (better(logits[i], i, mine.value, mine.index)) mine = {logits[i], i};
    const mtp_best best = reduce_best(mine, scratch, tid);
    if (tid == 0) partial[g] = best;
}

/* out[0] = winning index, out[1] = bits of the winning logit. */
kernel void mtp_argmax_finish(device const mtp_best *partial [[buffer(0)]], device uint *out [[buffer(1)]],
                              constant uint &groups [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup mtp_best scratch[kSimds];
    mtp_best mine = {-INFINITY, 0xFFFFFFFFu};
    for (uint g = tid; g < groups; g += kGroup)
        if (better(partial[g].value, partial[g].index, mine.value, mine.index)) mine = partial[g];
    const mtp_best best = reduce_best(mine, scratch, tid);
    if (tid == 0) {
        out[0] = best.index;
        out[1] = as_type<uint>(best.value);
    }
}
