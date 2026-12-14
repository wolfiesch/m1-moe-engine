#include <metal_stdlib>
#include "deltanet.h"
using namespace metal;

static float bf16(q4_bf16_bits x) { return as_type<float>(uint(x) << 16); }
static float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// Session checkpoint capture (q4_deltanet_set_session_capture). The host specializes every kernel on this constant:
// false for the ordinary pipelines, which then have neither the capture bindings nor the capture code, and true for
// the capture variants of the convolution and update kernels, which also store the state as it stands after the
// first capture_keep tokens of the call (1 <= capture_keep <= tokens) into the stateBytes layout bound at the capture
// buffers. The stores sit beside the unchanged arithmetic.
constant bool deltanet_capture [[function_constant(1)]];

// modeling_qwen4_moe.py causal_conv1d_{fn,update}: BF16 taps in
// [channel, 1, width] order, raw projected QKV in the persistent history.
static inline ulong prefix_log_row_elems(constant q4_deltanet_shape &s, uint channels) {
    return ulong(s.conv_width > 1 ? 2 * channels : channels) + 2 * ulong(s.value_heads);
}

// One output of the causal depthwise convolution (then SiLU) of `channel` at token t, reading the persistent
// history for rows before this call's first token. Rows of qkv are qkv_stride floats apart.
static inline float conv_output(device const float *qkv, ulong qkv_stride, device const float *history,
                                device const q4_bf16_bits *w, uint channel, uint t, uint channels, uint width) {
    const uint past = width - 1;
    float acc = 0;
    for (uint i = 0; i < width; ++i) {
        const ulong row = ulong(t) + i;
        const float x = row < past ? history[row * channels + channel] : qkv[(row - past) * qkv_stride + channel];
        acc = fma(x, bf16(w[i]), acc);
    }
    return acc * sigmoid(acc);
}

// History after the first `rows` tokens of a call: rows rows + 0 .. rows + past - 1 of the persistent history
// followed by the call's raw QKV, oldest first. In place (src == dst) this advances oldest to newest: if the call
// had fewer than `past` tokens, source slots still in history are strictly ahead of their destinations.
static inline void conv_window(device const float *qkv, ulong qkv_stride, device const float *src, device float *dst,
                               uint channel, uint rows, uint channels, uint width) {
    const uint past = width - 1;
    for (uint i = 0; i < past; ++i) {
        const ulong row = ulong(rows) + i;
        dst[ulong(i) * channels + channel] =
            row < past ? src[row * channels + channel] : qkv[(row - past) * qkv_stride + channel];
    }
}

// beta and decay of one (token, value head) from its projection logits.
static inline float2 gate_pair(float beta_logit, float alpha_logit, q4_bf16_bits a_log, q4_bf16_bits dt_bias) {
    const float alpha = alpha_logit + bf16(dt_bias);
    const float x = exp(-abs(alpha));
    // MSL has no log1p. Near zero use its series to avoid rounding 1 + x.
    const float log1px = x < 0.015625f
        ? x * (1.0f + x * (-0.5f + x * (1.0f / 3.0f - 0.25f * x)))
        : log(1.0f + x);
    const float softplus = max(alpha, 0.0f) + log1px;
    return float2(sigmoid(beta_logit), exp(-exp(bf16(a_log)) * softplus));
}

// 1 / sqrt(sum of squares + eps) of one head vector; the sum is lane-strided so its order is fixed.
template <typename P>
static inline float l2_inverse(P x, uint width, uint lane, uint lanes) {
    float ss = 0;
    for (uint i = lane; i < width; i += lanes) ss = fma(x[i], x[i], ss);
    return rsqrt(simd_sum(ss) + 1e-6f);
}

kernel void deltanet_conv(device const float *qkv [[buffer(0)]],
                          device const q4_bf16_bits *weights [[buffer(1)]],
                          device float *history [[buffer(2)]],
                          device float *convolved [[buffer(3)]],
                          constant q4_deltanet_shape &s [[buffer(4)]],
                          constant uint &tokens [[buffer(5)]],
                          device float *capture_history [[buffer(6), function_constant(deltanet_capture)]],
                          constant uint &capture_keep [[buffer(7), function_constant(deltanet_capture)]],
                          uint c [[thread_position_in_grid]]) {
    const uint channels = 2 * s.key_heads * s.key_dim + s.value_heads * s.value_dim;
    if (c >= channels) return;
    const device q4_bf16_bits *w = weights + ulong(c) * s.conv_width;
    for (uint t = 0; t < tokens; ++t) convolved[ulong(t) * channels + c] = conv_output(qkv, channels, history, w, c, t, channels, s.conv_width);
    if (deltanet_capture) conv_window(qkv, channels, history, capture_history, c, capture_keep, channels, s.conv_width);
    conv_window(qkv, channels, history, history, c, tokens, channels, s.conv_width);
}

// Pack rows 0..rows-1 of (raw_qkv if conv_width > 1, post-L2 convolved, gates)
// into the compact prefix log for exact replay on partial speculative accept.
kernel void deltanet_capture_prefix_log(device const float *raw_qkv [[buffer(0)]],
                                        device const float *convolved [[buffer(1)]],
                                        device const float *gates [[buffer(2)]],
                                        device float *prefix_log [[buffer(3)]],
                                        constant q4_deltanet_shape &s [[buffer(4)]],
                                        constant uint &rows [[buffer(5)]],
                                        uint2 pos [[thread_position_in_grid]]) {
    const uint channels = 2 * s.key_heads * s.key_dim + s.value_heads * s.value_dim;
    const uint conv_off = s.conv_width > 1 ? channels : 0;
    const uint gates_off = conv_off + channels;
    const ulong row_elems = ulong(gates_off) + 2 * ulong(s.value_heads);
    const uint idx = pos.x, t = pos.y;
    if (t >= rows || ulong(idx) >= row_elems) return;
    float v;
    if (idx < conv_off) {
        v = raw_qkv[ulong(t) * channels + idx];
    } else if (idx < gates_off) {
        v = convolved[ulong(t) * channels + (idx - conv_off)];
    } else {
        v = gates[ulong(t) * (2 * s.value_heads) + (idx - gates_off)];
    }
    prefix_log[ulong(t) * row_elems + idx] = v;
}

kernel void deltanet_replay_history(device const float *src_history [[buffer(0)]],
                                    device const float *prefix_log [[buffer(1)]],
                                    device float *dst_history [[buffer(2)]],
                                    constant q4_deltanet_shape &s [[buffer(3)]],
                                    constant uint &keep [[buffer(4)]],
                                    uint c [[thread_position_in_grid]]) {
    const uint channels = 2 * s.key_heads * s.key_dim + s.value_heads * s.value_dim;
    if (c >= channels) return;
    const uint past = s.conv_width - 1;
    const ulong row_elems = prefix_log_row_elems(s, channels);
    for (uint i = 0; i < past; ++i) {
        const ulong row = ulong(keep) + i;
        dst_history[ulong(i) * channels + c] =
            row < past ? src_history[row * channels + c] : prefix_log[(row - past) * row_elems + c];
    }
}

kernel void deltanet_gates(device const float *beta_logits [[buffer(0)]],
                            device const float *alpha_logits [[buffer(1)]],
                            device const q4_bf16_bits *a_log [[buffer(2)]],
                            device const q4_bf16_bits *dt_bias [[buffer(3)]],
                            device float *gates [[buffer(4)]],
                            constant q4_deltanet_shape &s [[buffer(5)]],
                            uint2 pos [[thread_position_in_grid]]) {
    if (pos.x >= s.value_heads) return;
    const ulong i = ulong(pos.y) * s.value_heads + pos.x;
    const float2 g = gate_pair(beta_logits[i], alpha_logits[i], a_log[pos.x], dt_bias[pos.x]);
    gates[2 * i] = g.x;
    gates[2 * i + 1] = g.y;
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
    float inv = l2_inverse(x, s.key_dim, lane, lanes);
    if (vec.x < s.key_heads) inv *= rsqrt(float(s.key_dim));
    for (uint i = lane; i < s.key_dim; i += lanes) x[i] *= inv;
}

// Wide-prefill replacement for deltanet_conv, deltanet_gates and deltanet_qk_l2 when key_dim == value_dim == 128.
// A 128-thread threadgroup owns one 128-channel chunk (one Q, K or V head) of Q4_DELTANET_CONV_TOKENS tokens, so
// a Q or K head is L2-normalized from threadgroup memory and no intermediate round-trips through the device. Only
// the first token block reads the history (width - 1 <= Q4_DELTANET_CONV_TOKENS) and it advances the history
// itself after its own reads. For the same inputs the results are bit-identical to the three kernels it replaces.
// Each row of qkv is the stacked projection of one token: Q, K and V channels, then the beta and alpha logits.
kernel void deltanet_conv_wide(device const float *qkv [[buffer(0)]],
                               device const q4_bf16_bits *weights [[buffer(1)]],
                               device float *history [[buffer(2)]],
                               device float *convolved [[buffer(3)]],
                               device const q4_bf16_bits *a_log [[buffer(4)]],
                               device const q4_bf16_bits *dt_bias [[buffer(5)]],
                               device float *gates [[buffer(6)]],
                               constant q4_deltanet_shape &s [[buffer(7)]],
                               constant uint &tokens [[buffer(8)]],
                               device float *capture_history [[buffer(9), function_constant(deltanet_capture)]],
                               constant uint &capture_keep [[buffer(10), function_constant(deltanet_capture)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tile[Q4_DELTANET_CONV_TOKENS * 128];
    const uint channels = (2 * s.key_heads + s.value_heads) * 128;
    const ulong stride = channels + 2 * ulong(s.value_heads);
    const uint chunk = group.x, t0 = group.y * Q4_DELTANET_CONV_TOKENS;
    const uint nt = min(uint(Q4_DELTANET_CONV_TOKENS), tokens - t0);
    const uint c = chunk * 128 + tid;
    const bool qk = chunk < 2 * s.key_heads;
    const device q4_bf16_bits *w = weights + ulong(c) * s.conv_width;
    for (uint tt = 0; tt < nt; ++tt) {
        const float y = conv_output(qkv, stride, history, w, c, t0 + tt, channels, s.conv_width);
        if (qk) tile[tt * 128 + tid] = y;
        else convolved[ulong(t0 + tt) * channels + c] = y;
    }
    if (t0 == 0) {
        if (deltanet_capture) conv_window(qkv, stride, history, capture_history, c, capture_keep, channels, s.conv_width);
        conv_window(qkv, stride, history, history, c, tokens, channels, s.conv_width);
    }
    if (qk) {
        // Include Q's 1/sqrt(d_k) attention scale after the L2 normalization, not in its epsilon.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint tt = sg; tt < nt; tt += 4) {
            threadgroup float *x = tile + tt * 128;
            float inv = l2_inverse(x, 128, lane, 32);
            if (chunk < s.key_heads) inv *= rsqrt(128.0f);
            device float *out = convolved + ulong(t0 + tt) * channels + chunk * 128;
            for (uint i = lane; i < 128; i += 32) out[i] = x[i] * inv;
        }
    } else if (tid < nt) {
        const uint head = chunk - 2 * s.key_heads;
        const ulong i = ulong(t0 + tid) * s.value_heads + head;
        const device float *logits = qkv + ulong(t0 + tid) * stride + channels;
        const float2 g = gate_pair(logits[head], logits[s.value_heads + head], a_log[head], dt_bias[head]);
        gates[2 * i] = g.x;
        gates[2 * i + 1] = g.y;
    }
}

// torch_recurrent_gated_delta_rule: one GPU thread owns a value column.
// Neighboring lanes touch neighboring state columns; the token scan is causal
// and runs entirely on the device for both prefill and single-token decode.
// Capture: also store the state after token keep - 1 to the same place in `captured`.
template <bool WriteCore, bool Capture>
static void update_rows(device const float *qkv, ulong qkv_stride,
                        device const float *gates, ulong gates_stride,
                        device const float *src_state, device float *dst_state,
                        device float *core, constant q4_deltanet_shape &s, uint tokens, uint2 pos,
                        device float *captured, uint keep) {
    const uint v = pos.x, head = pos.y;
    const uint key_head = head / (s.value_heads / s.key_heads);
    const uint key_width = s.key_heads * s.key_dim, value_width = s.value_heads * s.value_dim;
    const uint col = head * s.value_dim + v;
    const ulong base_column = ulong(head) * s.key_dim * s.value_dim + v;
    device const float *src_column = src_state + base_column;
    device float *dst_column = dst_state + base_column;
    for (uint t = 0; t < tokens; ++t) {
        device const float *cur_column = (t == 0) ? src_column : dst_column;
        const device float *row = qkv + ulong(t) * qkv_stride;
        const device float *q = row + key_head * s.key_dim;
        const device float *k = q + key_width;
        const ulong g = ulong(t) * gates_stride + 2 * ulong(head);
        const float beta = gates[g], decay = gates[g + 1];
        float kv = 0;
        for (uint i = 0; i < s.key_dim; ++i) {
            const ulong at = ulong(i) * s.value_dim;
            kv = fma(cur_column[at] * decay, k[i], kv);
        }
        const float delta = (row[2 * key_width + col] - kv) * beta;
        float y = 0;
        for (uint i = 0; i < s.key_dim; ++i) {
            const ulong at = ulong(i) * s.value_dim;
            const float next = fma(k[i], delta, cur_column[at] * decay);
            if (WriteCore) y = fma(next, q[i], y);
            dst_column[at] = next;
            if (Capture && t + 1 == keep) captured[base_column + at] = next;
        }
        if (WriteCore) core[ulong(t) * value_width + col] = y;
    }
}

static inline float shard_sum(float x) {
    x += simd_shuffle_xor(x, ushort(4));
    x += simd_shuffle_xor(x, ushort(8));
    return x + simd_shuffle_xor(x, ushort(16));
}

// Eight lanes own consecutive 16-key slices of one column. Each slice forms
// its own dot; a butterfly over lanes 4, 8 and 16 apart sums the slices, so
// every shard holds the same bits for the update and the output.
template <bool WriteCore, bool Capture>
static void update_sharded(device const float *qkv, ulong qkv_stride,
                           device const float *gates, ulong gates_stride,
                           device const float *src_state, device float *dst_state,
                           device float *core, constant q4_deltanet_shape &s, uint tokens, uint2 pos,
                           device float *captured, uint keep) {
    const uint lane = pos.x % 32, shard = lane / 4, v = (pos.x / 32) * 4 + lane % 4;
    const uint h = pos.y, valueWidth = s.value_heads * s.value_dim, keyWidth = s.key_heads * 128;
    const uint col = h * s.value_dim + v;
    const uint key = (h / (s.value_heads / s.key_heads)) * 128 + shard * 16;
    const ulong base = (ulong(h) * 128 + shard * 16) * s.value_dim + v;
    float local[16];
#define D2(F,I) F(I) F((I)+1)
#define D4(F,I) D2(F,I) D2(F,(I)+2)
#define D8(F,I) D4(F,I) D4(F,(I)+4)
#define D16(F) D8(F,0) D8(F,8)
#define LOAD(i) local[i] = src_state[base + ulong(i) * s.value_dim];
    D16(LOAD)
    for (uint t = 0; t < tokens; ++t) {
        const device float *row = qkv + ulong(t) * qkv_stride;
        const device float *q = row + key, *k = q + keyWidth;
        const ulong gate = ulong(t) * gates_stride + 2 * ulong(h);
        const float decay = gates[gate + 1];
        float kv = 0;
#define DOT(i) kv = fma(local[i] * decay, k[i], kv);
        D16(DOT)
        kv = shard_sum(kv);
        const float d = (row[2 * keyWidth + col] - kv) * gates[gate];
#define NEXT(i) local[i] = fma(k[i], d, local[i] * decay);
        D16(NEXT)
        if (Capture && t + 1 == keep) {
#define CAPTURE(i) captured[base + ulong(i) * s.value_dim] = local[i];
            D16(CAPTURE)
        }
        if (WriteCore) {
            float y = 0;
#define OUT(i) y = fma(local[i], q[i], y);
            D16(OUT)
            y = shard_sum(y);
            if (shard == 0) core[ulong(t) * valueWidth + col] = y;
        }
    }
#define STORE(i) dst_state[base + ulong(i) * s.value_dim] = local[i];
    D16(STORE)
}

// Wide-prefill variant of the update: the simdgroups of a 128-thread threadgroup are the column groups of one head
// and all read the same 128-wide q and k rows, so a block of tokens of both is staged once in threadgroup memory.
// Each thread carries two columns, v and v + value_dim / 2, as independent chains that share the staged q and k
// registers and the gate reads, which halves the staging, shuffle and gate work per column. Every column's
// arithmetic and its order are those of update_sharded, so the results are bit-identical. Requires
// value_dim == 128 and is dispatched with value_dim * 4 threads per head in threadgroups of
// Q4_DELTANET_UPDATE_THREADS.
kernel void deltanet_update_staged(device const float *qkv [[buffer(0)]],
                                   device const float *gates [[buffer(1)]],
                                   device float *state [[buffer(2)]],
                                   device float *core [[buffer(3)]],
                                   constant q4_deltanet_shape &s [[buffer(4)]],
                                   constant uint &tokens [[buffer(5)]],
                                   device float *captured [[buffer(6), function_constant(deltanet_capture)]],
                                   constant uint &capture_keep [[buffer(7), function_constant(deltanet_capture)]],
                                   uint2 pos [[thread_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 stage_q[Q4_DELTANET_UPDATE_TOKENS][32], stage_k[Q4_DELTANET_UPDATE_TOKENS][32];
    const ulong qkv_stride = 2 * s.key_heads * 128 + s.value_heads * s.value_dim, gates_stride = 2 * ulong(s.value_heads);
    const uint lane = pos.x % 32, shard = lane / 4, v = (pos.x / 32) * 4 + lane % 4;
    const uint h = pos.y, valueWidth = s.value_heads * s.value_dim, keyWidth = s.key_heads * 128;
    const uint half_dim = s.value_dim / 2;
    const uint col = h * s.value_dim + v, colb = col + half_dim;
    const uint key = (h / (s.value_heads / s.key_heads)) * 128;
    const ulong base = (ulong(h) * 128 + shard * 16) * s.value_dim + v;
    float local[16], localb[16];
#define LOADB(i) local[i] = state[base + ulong(i) * s.value_dim]; localb[i] = state[base + half_dim + ulong(i) * s.value_dim];
#define DOTB(i) kv = fma(local[i] * decay, k[i], kv); kvb = fma(localb[i] * decay, k[i], kvb);
#define NEXTB(i) local[i] = fma(k[i], d, local[i] * decay); localb[i] = fma(k[i], db, localb[i] * decay);
#define OUTB(i) y = fma(local[i], q[i], y); yb = fma(localb[i], q[i], yb);
#define STOREB(i) state[base + ulong(i) * s.value_dim] = local[i]; state[base + half_dim + ulong(i) * s.value_dim] = localb[i];
    D16(LOADB)
    for (uint t0 = 0; t0 < tokens; t0 += Q4_DELTANET_UPDATE_TOKENS) {
        const uint nt = min(uint(Q4_DELTANET_UPDATE_TOKENS), tokens - t0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < nt * 32; i += Q4_DELTANET_UPDATE_THREADS) {
            const device float *row = qkv + ulong(t0 + i / 32) * qkv_stride + key;
            stage_q[i / 32][i % 32] = ((const device float4 *)row)[i % 32];
            stage_k[i / 32][i % 32] = ((const device float4 *)(row + keyWidth))[i % 32];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint tt = 0; tt < nt; ++tt) {
            const uint t = t0 + tt;
            float q[16], k[16];
            for (uint j = 0; j < 4; ++j) {
                const float4 a = stage_q[tt][shard * 4 + j], b = stage_k[tt][shard * 4 + j];
                q[4 * j] = a.x; q[4 * j + 1] = a.y; q[4 * j + 2] = a.z; q[4 * j + 3] = a.w;
                k[4 * j] = b.x; k[4 * j + 1] = b.y; k[4 * j + 2] = b.z; k[4 * j + 3] = b.w;
            }
            const ulong gate = t * gates_stride + 2 * ulong(h);
            const float decay = gates[gate + 1];
            float kv = 0, kvb = 0;
            D16(DOTB)
            kv = shard_sum(kv);
            kvb = shard_sum(kvb);
            const float beta = gates[gate];
            const float d = (qkv[t * qkv_stride + 2 * keyWidth + col] - kv) * beta;
            const float db = (qkv[t * qkv_stride + 2 * keyWidth + colb] - kvb) * beta;
            D16(NEXTB)
            if (deltanet_capture && t + 1 == capture_keep) {
#define CAPTUREB(i) captured[base + ulong(i) * s.value_dim] = local[i]; \
                    captured[base + half_dim + ulong(i) * s.value_dim] = localb[i];
                D16(CAPTUREB)
            }
            float y = 0, yb = 0;
            D16(OUTB)
            y = shard_sum(y);
            yb = shard_sum(yb);
            if (shard == 0) {
                core[t * valueWidth + col] = y;
                core[t * valueWidth + colb] = yb;
            }
        }
    }
    D16(STOREB)
#undef LOADB
#undef DOTB
#undef NEXTB
#undef OUTB
#undef STOREB
#undef CAPTUREB
#undef CAPTURE
#undef LOAD
#undef DOT
#undef NEXT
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
                            device float *captured [[buffer(6), function_constant(deltanet_capture)]],
                            constant uint &capture_keep [[buffer(7), function_constant(deltanet_capture)]],
                            uint2 pos [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    const uint channels = 2 * s.key_heads * s.key_dim + s.value_heads * s.value_dim;
    const ulong g_stride = 2 * ulong(s.value_heads);
    if (size.x != s.value_dim) {
        if (deltanet_capture)
            update_sharded<true, true>(qkv, channels, gates, g_stride, state, state, core, s, tokens, pos, captured, capture_keep);
        else update_sharded<true, false>(qkv, channels, gates, g_stride, state, state, core, s, tokens, pos, nullptr, 0);
    } else if (deltanet_capture) {
        update_rows<true, true>(qkv, channels, gates, g_stride, state, state, core, s, tokens, pos, captured, capture_keep);
    } else {
        update_rows<true, false>(qkv, channels, gates, g_stride, state, state, core, s, tokens, pos, nullptr, 0);
    }
}

kernel void deltanet_replay_state(device const float *src_state [[buffer(0)]],
                                  device const float *prefix_log [[buffer(1)]],
                                  device float *dst_state [[buffer(2)]],
                                  constant q4_deltanet_shape &s [[buffer(3)]],
                                  constant uint &keep [[buffer(4)]],
                                  uint2 pos [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    const uint channels = 2 * s.key_heads * s.key_dim + s.value_heads * s.value_dim;
    const uint conv_off = s.conv_width > 1 ? channels : 0;
    const uint gates_off = conv_off + channels;
    const ulong row_elems = ulong(gates_off) + 2 * ulong(s.value_heads);
    device const float *qkv = prefix_log + conv_off;
    device const float *gates = prefix_log + gates_off;
    if (size.x != s.value_dim) update_sharded<false, false>(qkv, row_elems, gates, row_elems, src_state, dst_state, nullptr, s, keep, pos, nullptr, 0);
    else update_rows<false, false>(qkv, row_elems, gates, row_elems, src_state, dst_state, nullptr, s, keep, pos, nullptr, 0);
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
