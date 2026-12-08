#include <metal_stdlib>
#include "deltanet.h"
using namespace metal;

static float bf16(q4_bf16_bits x) { return as_type<float>(uint(x) << 16); }
static float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// modeling_qwen4_moe.py causal_conv1d_{fn,update}: BF16 taps in
// [channel, 1, width] order, raw projected QKV in the persistent history.
template <bool Capture>
static void conv_rows(device const float *qkv, device const q4_bf16_bits *weights,
                      device float *history, device float *convolved, constant q4_deltanet_shape &s,
                      uint tokens, uint c, device float *prefix_history) {
    const uint channels = 2 * s.key_heads * s.key_dim + s.value_heads * s.value_dim;
    const uint past = s.conv_width - 1;
    const ulong history_elems = ulong(past) * channels;
    const ulong state_elems = ulong(s.key_dim) * s.value_heads * s.value_dim + history_elems;
    const device q4_bf16_bits *w = weights + ulong(c) * s.conv_width;
    for (uint t = 0; t < tokens; ++t) {
        float acc = 0;
        for (uint i = 0; i < s.conv_width; ++i) {
            const ulong row = ulong(t) + i;
            const float x = row < past ? history[row * channels + c] : qkv[(row - past) * channels + c];
            acc = fma(x, bf16(w[i]), acc);
        }
        convolved[ulong(t) * channels + c] = acc * sigmoid(acc);
        if (Capture && t + 1 < tokens) {
            // Window immediately AFTER this row. Read from the original
            // history and QKV, before any in-place history overwrite.
            device float *window = prefix_history + ulong(t) * state_elems;
            for (uint i = 0; i < past; ++i) {
                const ulong row = ulong(t) + 1 + i;
                window[ulong(i) * channels + c] =
                    row < past ? history[row * channels + c] : qkv[(row - past) * channels + c];
            }
        }
    }
    // Advance oldest to newest. If this call had fewer than `past` tokens,
    // source slots still in history are strictly ahead of their destinations.
    for (uint i = 0; i < past; ++i) {
        const ulong row = ulong(tokens) + i;
        history[ulong(i) * channels + c] = row < past ? history[row * channels + c] : qkv[(row - past) * channels + c];
    }
}

kernel void deltanet_conv(device const float *qkv [[buffer(0)]],
                          device const q4_bf16_bits *weights [[buffer(1)]],
                          device float *history [[buffer(2)]],
                          device float *convolved [[buffer(3)]],
                          constant q4_deltanet_shape &s [[buffer(4)]],
                          constant uint &tokens [[buffer(5)]],
                          uint c [[thread_position_in_grid]]) {
    conv_rows<false>(qkv, weights, history, convolved, s, tokens, c, nullptr);
}

kernel void deltanet_conv_prefix(device const float *qkv [[buffer(0)]],
                                 device const q4_bf16_bits *weights [[buffer(1)]],
                                 device float *history [[buffer(2)]],
                                 device float *convolved [[buffer(3)]],
                                 constant q4_deltanet_shape &s [[buffer(4)]],
                                 constant uint &tokens [[buffer(5)]],
                                 device float *prefix_history [[buffer(6)]],
                                 uint c [[thread_position_in_grid]]) {
    conv_rows<true>(qkv, weights, history, convolved, s, tokens, c, prefix_history);
}

kernel void deltanet_gates(device const float *beta_logits [[buffer(0)]],
                            device const float *alpha_logits [[buffer(1)]],
                            device const q4_bf16_bits *a_log [[buffer(2)]],
                            device const q4_bf16_bits *dt_bias [[buffer(3)]],
                            device float *gates [[buffer(4)]],
                            constant q4_deltanet_shape &s [[buffer(5)]],
                            uint2 pos [[thread_position_in_grid]]) {
    const ulong i = ulong(pos.y) * s.value_heads + pos.x;
    const float alpha = alpha_logits[i] + bf16(dt_bias[pos.x]);
    const float x = exp(-abs(alpha));
    // MSL has no log1p. Near zero use its series to avoid rounding 1 + x.
    const float log1px = x < 0.015625f
        ? x * (1.0f + x * (-0.5f + x * (1.0f / 3.0f - 0.25f * x)))
        : log(1.0f + x);
    const float softplus = max(alpha, 0.0f) + log1px;
    gates[2 * i] = sigmoid(beta_logits[i]);
    gates[2 * i + 1] = exp(-exp(bf16(a_log[pos.x])) * softplus);
}

kernel void deltanet_qk_l2(device float *convolved [[buffer(0)]],
                           constant q4_deltanet_shape &s [[buffer(1)]],
                           uint2 vec [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint lanes [[threads_per_simdgroup]]) {
    // One SIMD-group per (token, Q or K head). Include Q's 1/sqrt(d_k)
    // attention scale after the L2 normalization, not in its epsilon.
    const uint channels = 2 * s.key_heads * s.key_dim + s.value_heads * s.value_dim;
    device float *x = convolved + ulong(vec.y) * channels + ulong(vec.x) * s.key_dim;
    float ss = 0;
    for (uint i = lane; i < s.key_dim; i += lanes) ss = fma(x[i], x[i], ss);
    float inv = rsqrt(simd_sum(ss) + 1e-6f);
    if (vec.x < s.key_heads) inv *= rsqrt(float(s.key_dim));
    for (uint i = lane; i < s.key_dim; i += lanes) x[i] *= inv;
}

// torch_recurrent_gated_delta_rule: one GPU thread owns a value column.
// Neighboring lanes touch neighboring state columns; the token scan is causal
// and runs entirely on the device for both prefill and single-token decode.
template <bool Capture>
static void update_rows(device const float *qkv, device const float *gates, device float *state,
                        device float *core, constant q4_deltanet_shape &s, uint tokens, uint2 pos,
                        device float *prefix) {
    const uint v = pos.x, head = pos.y;
    const uint key_head = head / (s.value_heads / s.key_heads);
    const uint key_width = s.key_heads * s.key_dim, value_width = s.value_heads * s.value_dim;
    const uint channels = 2 * key_width + value_width;
    const uint col = head * s.value_dim + v;
    const ulong base_column = ulong(head) * s.key_dim * s.value_dim + v;
    device float *column = state + base_column;
    const ulong state_elems = ulong(s.key_dim) * value_width + ulong(s.conv_width - 1) * channels;
    for (uint t = 0; t < tokens; ++t) {
        const device float *row = qkv + ulong(t) * channels;
        const device float *q = row + key_head * s.key_dim;
        const device float *k = q + key_width;
        const ulong g = 2 * (ulong(t) * s.value_heads + head);
        const float beta = gates[g], decay = gates[g + 1];
        float kv = 0;
        for (uint i = 0; i < s.key_dim; ++i) {
            const ulong at = ulong(i) * s.value_dim;
            kv = fma(column[at] * decay, k[i], kv);
        }
        const float delta = (row[2 * key_width + col] - kv) * beta;
        float y = 0;
        device float *snapshot = Capture && t + 1 < tokens ? prefix + ulong(t) * state_elems + base_column : nullptr;
        for (uint i = 0; i < s.key_dim; ++i) {
            const ulong at = ulong(i) * s.value_dim;
            const float next = fma(k[i], delta, column[at] * decay);
            y = fma(next, q[i], y);
            column[at] = next;
            if (snapshot) snapshot[at] = next;
        }
        core[ulong(t) * value_width + col] = y;
    }
}

// Eight lanes own consecutive 16-key slices of one column. Pass the running
// accumulator between slices rather than summing independently rounded dots.
template <bool Capture>
static void update_sharded(device const float *qkv, device const float *gates, device float *state,
                           device float *core, constant q4_deltanet_shape &s, uint tokens,
                           uint2 pos, device float *prefix) {
    const uint lane = pos.x % 32, shard = lane / 4, v = (pos.x / 32) * 4 + lane % 4;
    const uint h = pos.y, valueWidth = s.value_heads * s.value_dim, keyWidth = s.key_heads * 128;
    const uint channels = 2 * keyWidth + valueWidth, col = h * s.value_dim + v;
    const uint key = (h / (s.value_heads / s.key_heads)) * 128 + shard * 16;
    const ulong base = (ulong(h) * 128 + shard * 16) * s.value_dim + v;
    const ulong stride = ulong(128) * valueWidth + ulong(s.conv_width - 1) * channels;
    float local[16];
#define D2(F,I) F(I) F((I)+1)
#define D4(F,I) D2(F,I) D2(F,(I)+2)
#define D8(F,I) D4(F,I) D4(F,(I)+4)
#define D16(F) D8(F,0) D8(F,8)
#define LOAD(i) local[i] = state[base + ulong(i) * s.value_dim];
    D16(LOAD)
    for (uint t = 0; t < tokens; ++t) {
        const device float *row = qkv + ulong(t) * channels;
        const device float *q = row + key, *k = q + keyWidth;
        const ulong gate = 2 * (ulong(t) * s.value_heads + h);
        const float decay = gates[gate + 1];
        float kv = 0;
        for (uint part = 0; part < 8; ++part) {
#define DOT(i) kv = fma(local[i] * decay, k[i], kv);
            if (shard == part) { D16(DOT) }
            kv = simd_shuffle(kv, ushort(4 * part + lane % 4));
        }
        const float d = (row[2 * keyWidth + col] - kv) * gates[gate];
#define NEXT(i) local[i] = fma(k[i], d, local[i] * decay);
        D16(NEXT)
        if (Capture && t + 1 < tokens) {
            device float *dest = prefix + ulong(t) * stride + base;
#define SNAP(i) dest[ulong(i) * s.value_dim] = local[i];
            D16(SNAP)
        }
        float y = 0;
        for (uint part = 0; part < 8; ++part) {
#define OUT(i) y = fma(local[i], q[i], y);
            if (shard == part) { D16(OUT) }
            y = simd_shuffle(y, ushort(4 * part + lane % 4));
        }
        if (shard == 7) core[ulong(t) * valueWidth + col] = y;
    }
#define STORE(i) state[base + ulong(i) * s.value_dim] = local[i];
    D16(STORE)
#undef LOAD
#undef DOT
#undef NEXT
#undef SNAP
#undef OUT
#undef STORE
#undef D2
#undef D4
#undef D8
#undef D16
}

kernel void deltanet_update(device const float *qkv [[buffer(0)]],
                             device const float *gates [[buffer(1)]],
                             device float *state [[buffer(2)]],
                             device float *core [[buffer(3)]],
                             constant q4_deltanet_shape &s [[buffer(4)]],
                             constant uint &tokens [[buffer(5)]],
                             uint2 pos [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    if (size.x != s.value_dim) update_sharded<false>(qkv, gates, state, core, s, tokens, pos, nullptr);
    else update_rows<false>(qkv, gates, state, core, s, tokens, pos, nullptr);
}

kernel void deltanet_update_prefix(device const float *qkv [[buffer(0)]],
                                    device const float *gates [[buffer(1)]],
                                    device float *state [[buffer(2)]],
                                    device float *core [[buffer(3)]],
                                    constant q4_deltanet_shape &s [[buffer(4)]],
                                    constant uint &tokens [[buffer(5)]],
                                    device float *prefix [[buffer(6)]],
                                    uint2 pos [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    if (size.x != s.value_dim) update_sharded<true>(qkv, gates, state, core, s, tokens, pos, prefix);
    else update_rows<true>(qkv, gates, state, core, s, tokens, pos, prefix);
}

// Qwen4's RMSNormGated uses weight directly, then sigmoid(z), not SiLU(z)
// and not the (1 + weight) parameterization of the ordinary layer RMSNorm.
kernel void deltanet_norm(device const float *core [[buffer(0)]],
                           device const float *z [[buffer(1)]],
                           device const q4_bf16_bits *weights [[buffer(2)]],
                           device float *gated [[buffer(3)]],
                           constant q4_deltanet_shape &s [[buffer(4)]],
                           uint2 vec [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint lanes [[threads_per_simdgroup]]) {
    const ulong row = (ulong(vec.y) * s.value_heads + vec.x) * s.value_dim;
    float ss = 0;
    for (uint i = lane; i < s.value_dim; i += lanes) ss = fma(core[row + i], core[row + i], ss);
    const float inv = rsqrt(simd_sum(ss) / float(s.value_dim) + s.rms_epsilon);
    for (uint i = lane; i < s.value_dim; i += lanes)
        gated[row + i] = (core[row + i] * inv) * bf16(weights[i]) * sigmoid(z[row + i]);
}
