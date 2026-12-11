#include <metal_stdlib>
using namespace metal;
#include "edges.h"

/* FORMAT.md §§3,5 and phase1/reference/model.py:191–199,234–235. */
kernel void edges_embed_tile(device const uchar *weights [[buffer(0)]],
                             constant q4_affine_view &v [[buffer(1)]],
                             device const uint *ids [[buffer(2)]],
                             device float *out [[buffer(3)]],
                             uint2 p [[thread_position_in_grid]]) {
    const ulong row = ids[p.y], qbase = v.q.offset + row * (v.cols/8) * v.bits;
    const ulong group = (row*v.cols+p.x)/Q4_GROUP_SIZE;
    const uint code = v.bits == 4 ? q4_nibble(weights[qbase+p.x/2],p.x) : weights[qbase+p.x];
    const float scale = float(((device const half *)(weights+v.scale.offset))[group]);
    const float bias = float(((device const half *)(weights+v.bias.offset))[group]);
    const float x = fma(float(code),scale,bias);
    const ulong dst = ulong(p.y)*v.cols*Q4_HC_STREAMS+p.x;
    for (uint c = 0; c < Q4_HC_STREAMS; ++c) out[dst+ulong(c)*v.cols] = x;
}

kernel void edges_select(device const float *hidden [[buffer(0)]], device const uint *rows [[buffer(1)]],
                          device float *selected [[buffer(2)]], constant uint &stride [[buffer(3)]],
                          uint2 p [[thread_position_in_grid]]) {
    if (p.x >= stride) return;
    selected[ulong(p.y)*stride+p.x] = hidden[ulong(rows[p.y])*stride+p.x];
}

struct best_logit { uint score, index; };

/* Monotone IEEE-754 keys make selection exact under either Metal math mode.
 * +/-0 tie, and the first NaN wins, as in torch.argmax. */
static uint logit_key(float value) {
    const uint bits = as_type<uint>(value), magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) return 0xffffffffu;
    if (!magnitude) return 0x80000000u;
    return bits & 0x80000000u ? ~bits : bits | 0x80000000u;
}

static best_logit best(best_logit a, best_logit b) {
    return b.score > a.score || (b.score == a.score && b.index < a.index) ? b : a;
}

static best_logit simd_best(best_logit a, uint lanes) {
    for (uint offset = lanes/2; offset; offset /= 2) {
        const best_logit b = {simd_shuffle_xor(a.score,offset), simd_shuffle_xor(a.index,offset)};
        a = best(a,b);
    }
    return a;
}

kernel void edges_argmax_partial(device const float *logits [[buffer(0)]],
                                 device best_logit *partial [[buffer(1)]],
                                 constant uint &vocab [[buffer(2)]], constant uint &groups [[buffer(3)]],
                                 uint2 g [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint lanes [[threads_per_simdgroup]]) {
    const ulong logit_row = ulong(g.y)*vocab;
    best_logit a = {0, 0xffffffffu};
    for (ulong i = ulong(g.x)*lanes+lane; i < vocab; i += ulong(groups)*lanes)
        a = best(a,{logit_key(logits[logit_row+i]),uint(i)});
    a = simd_best(a,lanes);
    if (!lane) partial[ulong(g.y)*groups+g.x] = a;
}

kernel void edges_argmax_finish(device const best_logit *partial [[buffer(0)]], device uint *out [[buffer(1)]],
                                constant uint &groups [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
    best_logit a = {0, 0xffffffffu};
    const ulong partial_row = ulong(g.y)*groups;
    for (uint i = lane; i < groups; i += lanes) a = best(a,partial[partial_row+i]);
    a = simd_best(a,lanes);
    if (!lane) out[g.y] = a.index;
}

/* Arithmetic only, one output word per thread: keeps the GPU clocked up
 * across a host IO gate without adding memory traffic to the reads. */
kernel void q4_gate_warm(device float *out [[buffer(0)]], constant uint &iterations [[buffer(1)]],
                         uint g [[thread_position_in_grid]]) {
    float x = float(g)*1e-6f;
    for (uint i = 0; i < iterations; ++i) x = fma(x,0.999f,1e-3f);
    out[g] = x;
}
