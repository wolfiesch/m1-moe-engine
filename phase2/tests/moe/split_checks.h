#ifndef M1MOE_TEST_SPLIT_CHECKS_H
#define M1MOE_TEST_SPLIT_CHECKS_H

// Endpoints from the frozen gain_only.json table (see q4_bitplanes.h).
static float checked_split_gain(q4_u32 layer) {
    float gain = q4bp_qwen4_hi2_miss_gain(layer);
    require(gain == (layer == 0 ? 0.993047953f : 0.74255383f), "wrong frozen gain for L%02u", layer);
    return gain;
}

// Recombine independently from the UNWEIGHTED projection outputs, using the
// scenario's expected mask, not the classifier's actual verdict. The 0 and 1
// reference deliberately uses the legacy undamped FMA sequence.
static void check_split_combine(const char *scenario, moe_shape s, const moe_workspace *w,
                                const uint8_t *work, const float *out, q4_u32 token,
                                q4_u32 midpoint_mask, float gain) {
    const q4_router_topk *top = (const void *)(work + w->topk);
    const float *gate = (const void *)(work + w->shared_gate);
    size_t token_row = (size_t)token * s.hidden;
    const float *down = (const float *)(work + w->down) + token_row * Q4_ROUTER_K;
    const float *shared = (const float *)(work + w->shared) + token_row;
    const float *routed = (const float *)(work + w->routed) + token_row;
    out += token_row;
    bool damped = midpoint_mask && gain != 0.0f && gain != 1.0f;
    float weights[Q4_ROUTER_K];
    for (unsigned k = 0; k < Q4_ROUTER_K; ++k) {
        weights[k] = top[token].weights[k];
        if (damped && (midpoint_mask & (1u << k))) weights[k] *= gain;
    }
    double routed_err = 0.0, out_err = 0.0, routed_norm = 0.0, out_norm = 0.0;
    for (unsigned row = 0; row < s.hidden; ++row) {
        float sum = 0.0f;
        for (unsigned k = 0; k < Q4_ROUTER_K; ++k)
            sum = fmaf(weights[k], down[(size_t)k * s.hidden + row], sum);
        float y = fmaf(gate[token], shared[row], sum);
        require(isfinite(routed[row]) && isfinite(out[row]) && isfinite(sum) && isfinite(y),
                "%s token %u nonfinite combine row %u", scenario, token, row);
        if (!damped) {
            require(!memcmp(&sum, routed + row, sizeof(sum)) && !memcmp(&y, out + row, sizeof(y)),
                    "%s token %u row %u differs from undamped CPU combine", scenario, token, row);
            continue;
        }
        double rd = (double)routed[row] - sum, yd = (double)out[row] - y;
        routed_err += rd * rd;
        routed_norm += (double)sum * sum;
        out_err += yd * yd;
        out_norm += (double)y * y;
    }
    if (damped) {
        double routed_rel = sqrt(routed_err / routed_norm), out_rel = sqrt(out_err / out_norm);
        require(routed_rel < 1e-6 && out_rel < 1e-6,
                "%s token %u CPU combine relL2 routed=%.8g output=%.8g", scenario, token, routed_rel, out_rel);
        printf("%s token=%u mask=0x%x gain=%.9g routed_rel_l2=%.8g output_rel_l2=%.8g\n",
               scenario, token, midpoint_mask, gain, routed_rel, out_rel);
    }
}

typedef BOOL (*split_test_encoder)(M1MoE *, id<MTLComputeCommandEncoder>, id<MTLBuffer>,
                                   const moe_split_buffers *, const moe_buffers *, q4_u32);

static void reject_split_gains(const char *name, split_test_encoder encode, M1MoE *moe, id<MTLBuffer> resident,
                               moe_split_buffers split, const moe_buffers *buffers, q4_u32 tokens) {
    const float invalid[] = {-0.1f, NAN, INFINITY};
    // Deliberately non-nil, but supports no encoder messages. Merely checking
    // a real encoder's return would miss accidental encoding before rejection.
    NSObject *probe = [NSObject new];
    for (size_t i = 0; i < sizeof invalid / sizeof invalid[0]; ++i) {
        split.midpoint_gain = invalid[i];
        @try {
            require(!encode(moe, (id<MTLComputeCommandEncoder>)probe, resident, &split, buffers, tokens),
                    "%s accepted invalid midpoint gain %g", name, invalid[i]);
        } @catch (NSException *exception) {
            require(false, "%s used the encoder for invalid midpoint gain %g: %s",
                    name, invalid[i], exception.reason.UTF8String);
        }
    }
    printf("%s rejected -0.1, NaN, and Inf before encoding\n", name);
}

#endif
