#ifndef M1MOE_SEEDED_CHECK_H
#define M1MOE_SEEDED_CHECK_H

// Independent scalar unpack/dequantize/dot, with a double accumulator for
// the oracle. Do not share Metal's algebraic affine-dot decomposition.
static float expected_row(id<MTLBuffer> packed, q4_affine_view v, q4_u32 row, const float *x) {
    size_t groups = v.cols / Q4_GROUP_SIZE, meta = row * groups;
    const uint8_t *q = contents_at(packed, v.q.offset + meta * v.bits * 8);
    const _Float16 *scale = contents_at(packed, v.scale.offset + meta * sizeof(*scale));
    const _Float16 *bias = contents_at(packed, v.bias.offset + meta * sizeof(*bias));
    double sum = 0;
    for (q4_u32 j = 0; j < v.cols; j += Q4_GROUP_SIZE) {
        double s = (float)scale[j / Q4_GROUP_SIZE], b = (float)bias[j / Q4_GROUP_SIZE];
        for (q4_u32 k = j; k < j + Q4_GROUP_SIZE; ++k) {
            q4_u32 code = v.bits == 4 ? (q[k / 2] >> ((k % 2) * 4)) & 15u : q[k];
            sum += (s * code + b) * x[k];
        }
    }
    return (float)sum;
}

static float expected_silu(float x) {
    return x / (1.0f + expf(-x));
}

typedef struct { double max_abs, error_sq, ref_sq; } seeded_error;

static void compare_value(seeded_error *e, float got, float want) {
    require(isfinite(got) && isfinite(want), "nonfinite seeded projection");
    double d = (double)got - want;
    e->max_abs = fmax(e->max_abs, fabs(d));
    e->error_sq += d * d;
    e->ref_sq += (double)want * want;
}

static void check_seeded(id<MTLBuffer> resident, id<MTLBuffer> slab, id<MTLBuffer> table,
                         const moe_resident_views *v, moe_shape s, const moe_buffers *b,
                         const moe_workspace *w, q4_u32 bank, const char *path) {
    const float *x = contents_at(b->input, b->input_offset);
    const uint8_t *space = contents_at(b->workspace, b->workspace_offset);
    const float *gpu_logits = (const void *)(space + w->logits);
    const q4_router_topk *gpu_top = (const void *)(space + w->topk);
    const float *gpu_shared_logit = (const void *)(space + w->shared_logit);
    const float *gpu_shared_gate = (const void *)(space + w->shared_gate);
    const float *gpu_active = (const void *)(space + w->activated);
    const float *gpu_down = (const void *)(space + w->down);
    const float *gpu_shared = (const void *)(space + w->shared);
    const float *gpu_routed = (const void *)(space + w->routed);
    const float *gpu_out = contents_at(b->output, b->output_offset);
    const moe_expert_view *entries = table.contents;
    enum { LOGITS, PROBS, SHARED_LOGIT, SHARED_GATE, ACTIVE, DOWN, SHARED, ROUTED, TOTAL, CHECKS };
    seeded_error errs[CHECKS] = {0};
    float logits[MOE_MAX_EXPERTS], prob[MOE_MAX_EXPERTS], maximum = -INFINITY, denom = 0;
    for (q4_u32 j = 0; j < s.experts; ++j) {
        logits[j] = expected_row(resident, v->router, j, x);
        maximum = fmaxf(maximum, logits[j]);
        compare_value(&errs[LOGITS], gpu_logits[j], logits[j]);
    }
    for (q4_u32 j = 0; j < s.experts; ++j) denom += (prob[j] = expf(logits[j] - maximum));
    for (q4_u32 j = 0; j < s.experts; ++j) prob[j] /= denom;
    q4_router_topk top;
    float selected_sum = 0;
    for (q4_u32 k = 0; k < Q4_ROUTER_K; ++k) {
        q4_u32 winner = 0;
        for (q4_u32 j = 1; j < s.experts; ++j) if (prob[j] > prob[winner]) winner = j;
        top.ids[k] = winner;
        require(gpu_top->ids[k] == winner && entries[winner].gate_up.rows,
                "bank %u slot %u: seeded router GPU id %u expected %u", bank, k, gpu_top->ids[k], winner);
        selected_sum += (top.weights[k] = prob[winner]);
        prob[winner] = -INFINITY;
    }
    for (q4_u32 k = 0; k < Q4_ROUTER_K; ++k) {
        top.weights[k] /= selected_sum;
        compare_value(&errs[PROBS], gpu_top->weights[k], top.weights[k]);
    }
    float gate_logit = expected_row(resident, v->shared_router, 0, x);
    float gate_probability = 1.0f / (1.0f + expf(-gate_logit));
    compare_value(&errs[SHARED_LOGIT], *gpu_shared_logit, gate_logit);
    compare_value(&errs[SHARED_GATE], *gpu_shared_gate, gate_probability);
    float active[MAX(s.intermediate, s.shared_intermediate)];
    double routed[s.hidden];
    memset(routed, 0, sizeof routed);
    for (q4_u32 k = 0; k < Q4_ROUTER_K; ++k) {
        const moe_expert_view *e = &entries[top.ids[k]];
        for (q4_u32 j = 0; j < s.intermediate; ++j) {
            float gate = expected_row(slab, e->gate_up, 2 * j, x);
            float up = expected_row(slab, e->gate_up, 2 * j + 1, x);
            active[j] = expected_silu(gate) * up;
            compare_value(&errs[ACTIVE], gpu_active[k * s.intermediate + j], active[j]);
        }
        for (q4_u32 h = 0; h < s.hidden; ++h) {
            float y = expected_row(slab, e->down, h, active);
            compare_value(&errs[DOWN], gpu_down[k * s.hidden + h], y);
            routed[h] += (double)y * top.weights[k];
        }
    }
    for (q4_u32 j = 0; j < s.shared_intermediate; ++j) {
        float gate = expected_row(resident, v->shared_gate, j, x);
        float up = expected_row(resident, v->shared_up, j, x);
        active[j] = expected_silu(gate) * up;
        compare_value(&errs[ACTIVE], gpu_active[Q4_ROUTER_K * s.intermediate + j], active[j]);
    }
    for (q4_u32 h = 0; h < s.hidden; ++h) {
        float shared = expected_row(resident, v->shared_down, h, active);
        compare_value(&errs[SHARED], gpu_shared[h], shared);
        compare_value(&errs[ROUTED], gpu_routed[h], (float)routed[h]);
        compare_value(&errs[TOTAL], gpu_out[h], (float)(gate_probability * (double)shared + routed[h]));
    }
    const char *names[] = {"logits", "weights", "shared_logit", "shared_gate", "activated", "down", "shared", "routed", "out"};
    for (size_t j = 0; j < CHECKS; ++j) {
        double rel = sqrt(errs[j].error_sq / fmax(errs[j].ref_sq, 1e-20));
        printf("seeded_check path=%s bank=%u stage=%s max_abs=%.8g rel_l2=%.8g\n", path, bank, names[j], errs[j].max_abs, rel);
        require(errs[j].max_abs <= (j == LOGITS ? 3e-5 : 5e-6) && rel <= 3e-5,
                "bank %u: seeded %s exceeded numerical tolerance", bank, names[j]);
    }
}
#endif
