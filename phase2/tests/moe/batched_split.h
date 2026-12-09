#ifndef M1MOE_TEST_BATCHED_SPLIT_H
#define M1MOE_TEST_BATCHED_SPLIT_H

#include "split_checks.h"

static q4bp_matrix make_planes(q4_affine_view m, NSUInteger *hi, NSUInteger *lo) {
    q4_range h = reserve(hi, m.q.bytes/2, 256), s = reserve(hi, m.scale.bytes, 256);
    q4_range b = reserve(hi, m.bias.bytes, 256), l = reserve(lo, m.q.bytes/2, 256);
    return (q4bp_matrix){.rows=m.rows, .cols=m.cols, .hi={h.offset,h.bytes},
                        .scale={s.offset,s.bytes}, .bias={b.offset,b.bytes}, .lo={l.offset,l.bytes}};
}

static void pack_planes(const uint8_t *src, q4_affine_view m, uint8_t *high, uint8_t *low, q4bp_matrix p) {
    const uint8_t *q = src + m.q.offset;
    for (size_t j = 0; j < p.hi.bytes; ++j) {
        unsigned h = 0, l = 0;
        for (unsigned k = 0; k < 4; ++k) {
            unsigned c = q4_nibble(q[2*j + k/2], k);
            h |= (c >> 2) << (2*k); l |= (c & 3u) << (2*k);
        }
        high[p.hi.offset+j] = h;
        low[p.lo.offset+j] = l;
    }
    memcpy(high+p.scale.offset, src+m.scale.offset, p.scale.bytes);
    memcpy(high+p.bias.offset, src+m.bias.offset, p.bias.bytes);
}

enum { SPLIT_READY_OFF = 16, SPLIT_ELIG_OFF = 20, SPLIT_PRESENT_OFF = 24, SPLIT_VERDICT_OFF = 32 };

// Split planes of every loaded expert in a case, all present and ready (low slots reversed).
// split.geometry points into the pack, so the pack must stay put while split is used.
typedef struct {
    q4bp_geometry g;
    id<MTLBuffer> high, low, ready, presence, eligibility;
    moe_split_buffers split;
} SplitPack;

static void split_pack_init(id<MTLDevice> device, BatchCase *c, unsigned rows, SplitPack *p) {
    const moe_shape s = c->shape;
    const moe_expert_view *table = c->table.contents, *first = table;
    while (first < table + s.experts && !first->gate_up.q.bytes) ++first;
    require(first < table + s.experts, "split pack has no loaded expert");
    NSUInteger hi = 0, lo = 0;
    p->g = (q4bp_geometry){.hidden=s.hidden, .inter=s.intermediate, .experts=s.experts,
        .group=Q4BP_GROUP_SIZE, .plane_bits=Q4BP_PLANE_BITS};
    p->g.gate_up = make_planes(first->gate_up, &hi, &lo);
    p->g.down = make_planes(first->down, &hi, &lo);
    p->g.hi_record_bytes = hi;
    p->g.lo_blob_bytes = lo;
    reserve(&hi, 0, Q4BP_PAGE_BYTES); reserve(&lo, 0, Q4BP_PAGE_BYTES);
    p->g.hi_stride = hi; p->g.lo_stride = lo;
    p->high = buffer(device, Q4BP_PAGE_BYTES + hi*s.experts);
    p->low = buffer(device, lo*s.experts);
    p->ready = buffer(device, SPLIT_READY_OFF + s.experts*sizeof(q4_u32));
    p->presence = buffer(device, SPLIT_PRESENT_OFF + s.experts*sizeof(q4_u32));
    p->eligibility = buffer(device, SPLIT_ELIG_OFF + rows*sizeof(q4_u32));
    q4_u32 *r = contents_at(p->ready, SPLIT_READY_OFF), *h = contents_at(p->presence, SPLIT_PRESENT_OFF),
           *elig = contents_at(p->eligibility, SPLIT_ELIG_OFF);
    memset(p->eligibility.contents, 0xff, SPLIT_ELIG_OFF);
    memset(elig, 0, rows*sizeof(q4_u32)); elig[0] = 1;
    for (unsigned id = 0; id < s.experts; ++id) {
        unsigned slot = s.experts-1-id;
        r[id] = slot; h[id] = 1;
        if (!table[id].gate_up.q.bytes) continue; // never routed in this case
        uint8_t *high_record = contents_at(p->high, Q4BP_PAGE_BYTES + id*hi), *low_record = contents_at(p->low, slot*lo);
        pack_planes(c->slab.contents, table[id].gate_up, high_record, low_record, p->g.gate_up);
        pack_planes(c->slab.contents, table[id].down, high_record, low_record, p->g.down);
    }
    p->split = (moe_split_buffers){.high=p->high, .low=p->low, .ready=p->ready, .eligible=p->eligibility,
        .high_offset=Q4BP_PAGE_BYTES, .ready_offset=SPLIT_READY_OFF, .eligible_offset=SPLIT_ELIG_OFF,
        .verdicts_offset=SPLIT_VERDICT_OFF, .low_slots=s.experts, .geometry=&p->g, .high_present=p->presence,
        .high_present_offset=SPLIT_PRESENT_OFF};
}

static float cpu_split_dot(const uint8_t *base, q4_affine_view m, unsigned row, const float *x, bool mid) {
    unsigned n = m.cols / Q4_GROUP_SIZE;
    const uint8_t *q = base + m.q.offset + row*(m.cols/2);
    const _Float16 *s = (const void *)(base + m.scale.offset + row*n*sizeof(*s));
    const _Float16 *b = (const void *)(base + m.bias.offset + row*n*sizeof(*b));
    double y = 0;
    for (unsigned k = 0; k < m.cols; ++k) {
        unsigned code = q4_nibble(q[k/2], k), g = k / Q4_GROUP_SIZE;
        float value = mid ? (code & 12) + 1.5f : code;
        y += ((float)s[g]*value + (float)b[g]) * x[k];
    }
    return (float)y;
}

static void cpu_split_row(BatchCase *c, const moe_buffers *b, const moe_workspace *w,
                          const uint8_t *workspace, const float *out, const q4_router_topk *top,
                          unsigned token, unsigned mask) {
    top += token;
    const moe_shape s = c->shape;
    const uint8_t *base = c->slab.contents;
    const moe_expert_view *table = c->table.contents;
    const float *x = (const float *)contents_at(b->input, b->input_offset) + token*s.hidden;
    const float *yd = (const float *)(workspace+w->down) + token*Q4_ROUTER_K*s.hidden;
    const float *shared = (const float *)(workspace+w->shared) + token*s.hidden;
    const float *gates = (const void *)(workspace+w->shared_gate);
    float expected[s.hidden];
    memset(expected, 0, sizeof expected);
    double err = 0.0, norm = 0.0;
    for (unsigned k = 0; k < Q4_ROUTER_K; ++k) {
        bool midpoint = (mask & (1u << k)) != 0;
        moe_expert_view e = table[top->ids[k]];
        float z[s.intermediate];
        for (unsigned j = 0; j < s.intermediate; ++j) {
            float gate = cpu_split_dot(base, e.gate_up, 2*j, x, midpoint), up = cpu_split_dot(base, e.gate_up, 2*j+1, x, midpoint);
            z[j] = (gate / (1.0f + expf(-gate))) * up;
        }
        for (unsigned j = 0; j < s.hidden; ++j) {
            float y = cpu_split_dot(base, e.down, j, z, midpoint);
            double d = (double)yd[k*s.hidden+j] - y;
            err += d*d; norm += (double)y*y;
            expected[j] = fmaf(top->weights[k], y, expected[j]);
        }
    }
    double expert_rel = sqrt(err/norm);
    err = 0; norm = 0;
    for (unsigned j = 0; j < s.hidden; ++j) {
        float y = fmaf(gates[token], shared[j], expected[j]);
        double d = (double)out[token*s.hidden+j] - y;
        err += d*d; norm += (double)y*y;
    }
    double out_rel = sqrt(err/norm);
    require(expert_rel < 4e-5 && out_rel < 4e-5,
            "token %u mixed-rank midpoint differs from CPU: %.8g/%.8g", token, expert_rel, out_rel);
    printf("mixed_rank_cpu token=%u mask=0x%x down_rel_l2=%.8g output_rel_l2=%.8g\n", token, mask, expert_rel, out_rel);
}

static void check_batched_split(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    // Rows of at least 256 columns fill all 32 lanes of a grouped lane group, as in
    // the model, so grouped sums keep the scalar simd_sum order bit for bit.
    const moe_shape s = {256, 256, 256, 16};
    enum { ROWS = 9, MULTI = (1u << 0) | (1u << 5), OTHER_GROUP = 1u << 2, BOTTOM = 1u << (Q4_ROUTER_K - 1) };
    BatchCase *c = make_case(device, s, NULL, NULL, ROWS, false, "split-seeded-two-expert-groups");
    NSError *error = nil;
    M1MoE *m = moe_create_batched(device, lib, &c->views, s.intermediate, YES, &error);
    require(m != nil, "split/grouped pipeline: %s", error.localizedDescription.UTF8String ?: "unknown error");
    moe_workspace w = layout(m, ROWS), grouped;
    require(moe_batched_workspace_layout(m, ROWS, &grouped) && grouped.bytes > w.bytes,
            "split grouped layout failed");
    size_t out_bytes = ROWS*s.hidden*sizeof(float);
    enum { INPUT_OFF = 16, WS_A_OFF = 256, WS_B_OFF = 512, OUT_A_OFF = 4, OUT_B_OFF = 12, VERDICT_OFF = SPLIT_VERDICT_OFF };
    size_t verdict_bytes = ROWS * sizeof(moe_split_verdict);
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> input = buffer(device, INPUT_OFF + out_bytes),
        ws_a = buffer(device, WS_A_OFF + w.bytes), ws_b = buffer(device, WS_B_OFF + grouped.bytes),
        out_a = buffer(device, OUT_A_OFF + out_bytes), out_b = buffer(device, OUT_B_OFF + out_bytes),
        verdict_a = buffer(device, VERDICT_OFF + verdict_bytes), verdict_b = buffer(device, VERDICT_OFF + verdict_bytes);
    moe_buffers a = {input, ws_a, out_a, INPUT_OFF, WS_A_OFF, OUT_A_OFF},
                b = {input, ws_b, out_b, INPUT_OFF, WS_B_OFF, OUT_B_OFF};
    memset(input.contents, 0xff, INPUT_OFF);
    memcpy(contents_at(input, INPUT_OFF), c->input.contents, out_bytes);
    uint8_t *work = contents_at(ws_b, WS_B_OFF);
    const float *out = contents_at(out_b, OUT_B_OFF);
    const float *routed = (const void *)(work + w.routed);
    const q4_u32 *replay = (const void *)(work + w.missing);
    const q4_router_topk *routes = (const void *)(work + w.topk);
    const moe_split_verdict *v = contents_at(verdict_b, VERDICT_OFF);
    SplitPack pack;
    split_pack_init(device, c, ROWS, &pack);
    q4_u32 *r = contents_at(pack.ready, SPLIT_READY_OFF), *h = contents_at(pack.presence, SPLIT_PRESENT_OFF);
    moe_split_buffers split = pack.split;
    enum { HIT, BOUNDED, RESEARCH, NO_HIGH, BAD_LOW };
    const char *names[] = {"all-hit", "bounded-bottom", "research-mixed", "missing-high", "malformed-low"};
    const float gain_l00 = checked_split_gain(0), gain_l36 = checked_split_gain(36);
    const struct { unsigned kind; q4_u32 layer; float gain; } scenarios[] = {
        {HIT, 0, 0.0f}, {HIT, 0, 1.0f}, {HIT, 0, gain_l00}, {HIT, 36, gain_l36},
        {BOUNDED, 36, gain_l36},
        {RESEARCH, 0, 0.0f}, {RESEARCH, 0, 1.0f}, {RESEARCH, 0, gain_l00}, {RESEARCH, 36, gain_l36},
        {NO_HIGH, 36, gain_l36}, {BAD_LOW, 36, gain_l36},
    };
    float legacy_output[ROWS * s.hidden];
    uint8_t *legacy_projections = malloc(w.routed);
    require(legacy_projections != NULL, "grouped legacy workspace snapshot allocation failed");
    for (size_t i = 0; i < sizeof scenarios / sizeof scenarios[0]; ++i) {
        unsigned mode = scenarios[i].kind;
        split.layer = scenarios[i].layer;
        split.midpoint_gain = scenarios[i].gain;
        split.policy = mode >= RESEARCH ? MOE_SPLIT_RESEARCH_ACTUAL_MISSES : MOE_SPLIT_BOUNDED_BOTTOM;
        for (unsigned id = 0; id < s.experts; ++id) { r[id] = s.experts-1-id; h[id] = 1; }
        if (mode == BOUNDED) r[0] = UINT32_MAX; // first expert group's natural rank K-1
        if (mode >= RESEARCH) { r[7] = UINT32_MAX; r[2] = UINT32_MAX; }
        if (mode == RESEARCH) r[13] = UINT32_MAX; // second expert group's rank 2, unlike the first group
        if (mode == NO_HIGH) h[6] = 0; // a missing high record even though low is ready
        if (mode == BAD_LOW) r[6] = s.experts;
        memset(ws_a.contents, 0xff, ws_a.length); memset(ws_b.contents, 0xff, ws_b.length);
        memset(out_a.contents, 0xff, out_a.length); memset(out_b.contents, 0xff, out_b.length);
        memset(verdict_a.contents, 0xff, verdict_a.length); memset(verdict_b.contents, 0xff, verdict_b.length);
        if (mode == HIT) {
            run_native(queue, c, m, &a, ROWS, SCALAR, now_ns()+5*(uint64_t)NSEC_PER_SEC);
        } else {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            split.verdicts = verdict_a;
            require(moe_encode_split(m, e, c->resident, &split, &a, ROWS), "scalar split scenario failed");
            finish(cmd, e);
        }
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
        split.verdicts = verdict_b;
        require(moe_encode_batched_split(m, e, c->resident, &split, &b, ROWS), "grouped split scenario failed");
        finish(cmd, e);
        require(!memcmp(contents_at(out_a, OUT_A_OFF), out, out_bytes),
                "grouped split vs exact/scalar output drift: %s", names[mode]);
        if (mode != HIT)
            require(!memcmp(contents_at(verdict_a, VERDICT_OFF), v, verdict_bytes), "split verdict drift: %s", names[mode]);
        // The grouped plan writes its appended scratch; scalar fallback leaves the poison intact.
        require(memchr(work + w.bytes, 0, grouped.bytes - w.bytes) != NULL, "grouped split did not run a batch plan");
        if (mode == RESEARCH && split.midpoint_gain != 0.0f)
            require(!memcmp(legacy_projections, work, w.routed), "midpoint gain changed grouped projections");
        for (unsigned t = 0; t < ROWS; ++t) {
            unsigned miss = 0;
            if (mode != HIT && !(t % 2)) miss = mode == BOUNDED ? BOTTOM : MULTI;
            if (mode == RESEARCH && t % 2) miss = OTHER_GROUP;
            if (miss && mode >= NO_HIGH) miss |= 1u<<1;
            unsigned mid = (mode == RESEARCH || (mode == BOUNDED && t == 0)) ? miss : 0;
            require(v[t].layer == split.layer && v[t].token == t && v[t].missing_mask == miss &&
                    v[t].midpoint_mask == mid && v[t].replay_mask == (miss & ~mid) && replay[t] == (miss & ~mid) &&
                    !memcmp(v[t].ids, routes[t].ids, sizeof v[t].ids), "wrong outcome %s token %u", names[mode], t);
            const float *y = out + t*s.hidden;
            if (replay[t]) {
                for (unsigned j = 0; j < s.hidden; ++j)
                    require(y[j] == 0.0f && routed[t*s.hidden+j] == 0.0f, "replay leaked partial output");
            } else {
                check_split_combine(names[mode], s, &w, work, out, t, mid, split.midpoint_gain);
                if (mode == RESEARCH && split.midpoint_gain != 0.0f) {
                    bool same = !memcmp(legacy_output + t*s.hidden, y, s.hidden*sizeof(*y));
                    require(same == (split.midpoint_gain == 1.0f), "wrong token %u output change at gain %.9g",
                            t, split.midpoint_gain);
                }
            }
        }
        if (mode == RESEARCH && split.midpoint_gain == 0.0f) {
            memcpy(legacy_projections, work, w.routed);
            memcpy(legacy_output, out, out_bytes);
            cpu_split_row(c, &b, &w, work, out, routes, 0, MULTI);
            cpu_split_row(c, &b, &w, work, out, routes, 1, OTHER_GROUP);
        }
        // Exact recovery shape: the router and the experts run in separate encoders.
        memset(ws_b.contents, 0xff, ws_b.length); memset(out_b.contents, 0xff, out_b.length);
        memset(verdict_b.contents, 0xff, verdict_b.length);
        cmd = [queue commandBuffer];
        e = [cmd computeCommandEncoder];
        require(moe_encode_router(m, e, c->resident, &b, ROWS), "split router scenario failed");
        [e endEncoding];
        e = [cmd computeCommandEncoder];
        require(moe_encode_batched_split_experts(m, e, c->resident, &split, &b, ROWS),
                "grouped split experts scenario failed");
        finish(cmd, e);
        require(memchr(work + w.bytes, 0, grouped.bytes - w.bytes) != NULL, "grouped split experts did not plan");
        require(!memcmp(contents_at(out_a, OUT_A_OFF), out, out_bytes),
                "grouped split experts vs exact/scalar output drift: %s", names[mode]);
        if (mode != HIT)
            require(!memcmp(contents_at(verdict_a, VERDICT_OFF), v, verdict_bytes),
                    "split experts verdict drift: %s", names[mode]);
        printf("split_grouped_case=%s rows=%d gain_layer=L%02u gain=%.9g parity=bitwise\n",
               names[mode], ROWS, split.layer, split.midpoint_gain);
    }
    free(legacy_projections);
    for (unsigned id = 0; id < s.experts; ++id) { r[id] = s.experts-1-id; h[id] = 1; }
    {
        /* Whole-expert LRU: high records live in ready[id] slots at high_offset == 0. */
        const size_t hi_stride = pack.split.geometry->hi_stride;
        id<MTLBuffer> whole_hi = buffer(device, s.experts * hi_stride);
        for (unsigned id = 0; id < s.experts; ++id) {
            memcpy((uint8_t *)whole_hi.contents + (size_t)r[id] * hi_stride,
                   (const uint8_t *)pack.high.contents + pack.split.high_offset + (size_t)id * hi_stride,
                   hi_stride);
        }
        moe_split_buffers wsplit = pack.split;
        wsplit.high = whole_hi;
        wsplit.high_offset = 0;
        wsplit.high_present = nil;
        wsplit.high_present_offset = 0;
        wsplit.eligible = nil;
        wsplit.eligible_offset = 0;
        wsplit.policy = MOE_SPLIT_BOUNDED_BOTTOM;
        wsplit.whole_expert_lru = true;
        wsplit.layer = 0;
        wsplit.midpoint_gain = 1.0f;
        memset(ws_a.contents, 0xff, ws_a.length); memset(ws_b.contents, 0xff, ws_b.length);
        memset(out_a.contents, 0xff, out_a.length); memset(out_b.contents, 0xff, out_b.length);
        memset(verdict_a.contents, 0xff, verdict_a.length); memset(verdict_b.contents, 0xff, verdict_b.length);
        id<MTLCommandBuffer> wcmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> we = [wcmd computeCommandEncoder];
        wsplit.verdicts = verdict_a;
        require(moe_encode_router(m, we, c->resident, &a, ROWS), "whole-lru scalar router failed");
        [we endEncoding];
        we = [wcmd computeCommandEncoder];
        require(moe_encode_split_experts(m, we, c->resident, &wsplit, &a, ROWS), "whole-lru scalar split failed");
        [we endEncoding];
        we = [wcmd computeCommandEncoder];
        wsplit.verdicts = verdict_b;
        require(moe_encode_router(m, we, c->resident, &b, ROWS), "whole-lru grouped router failed");
        [we endEncoding];
        we = [wcmd computeCommandEncoder];
        require(moe_encode_batched_split_experts(m, we, c->resident, &wsplit, &b, ROWS), "whole-lru grouped split failed");
        finish(wcmd, we);
        require(memchr(work + w.bytes, 0, grouped.bytes - w.bytes) != NULL, "whole-lru grouped split did not plan");
        require(!memcmp(contents_at(out_a, OUT_A_OFF), out, out_bytes), "whole-lru grouped vs scalar split drift");
        printf("split_grouped_case=whole-expert-lru rows=%d parity=bitwise\n", ROWS);
        /* active_k subset parity (top-4 of 8) on grouped split vs scalar split. */
        wsplit.active_k = 4;
        memset(ws_a.contents, 0xff, ws_a.length); memset(ws_b.contents, 0xff, ws_b.length);
        memset(out_a.contents, 0xff, out_a.length); memset(out_b.contents, 0xff, out_b.length);
        memset(verdict_a.contents, 0xff, verdict_a.length); memset(verdict_b.contents, 0xff, verdict_b.length);
        wcmd = [queue commandBuffer];
        we = [wcmd computeCommandEncoder];
        wsplit.verdicts = verdict_a;
        require(moe_encode_split(m, we, c->resident, &wsplit, &a, ROWS), "active_k scalar split failed");
        [we endEncoding];
        we = [wcmd computeCommandEncoder];
        wsplit.verdicts = verdict_b;
        require(moe_encode_batched_split(m, we, c->resident, &wsplit, &b, ROWS), "active_k grouped split failed");
        finish(wcmd, we);
        require(!memcmp(contents_at(out_a, OUT_A_OFF), out, out_bytes), "active_k grouped vs scalar split drift");
        printf("split_grouped_case=whole-expert-lru-active-k4 rows=%d parity=bitwise\n", ROWS);
    }
    reject_split_gains("moe_encode_batched_split (B9)", moe_encode_batched_split, m, c->resident, split, &b, ROWS);
    reject_split_gains("moe_encode_batched_split (B1)", moe_encode_batched_split, m, c->resident, split, &b, 1);
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    split.policy = (moe_split_policy)99;
    require(!moe_encode_batched_split(m, e, c->resident, &split, &b, ROWS), "unknown split policy was accepted");
    split.policy = MOE_SPLIT_RESEARCH_ACTUAL_MISSES;
    split.high_present = nil;
    require(!moe_encode_batched_split(m, e, c->resident, &split, &b, ROWS), "research accepted without checked high map");
    [e endEncoding];
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

// GPU time of one whole MoE call per path, all experts present: scalar split (the
// exact-recovery default), grouped split, and the resident grouped kernels as the
// floor for grouped kernels over split planes.
static void bench_batched_split(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> lib, BatchCase *c) {
    enum { MAX_ROWS = 8, VARIANTS = 3 };
    const moe_shape s = c->shape;
    NSError *error = nil;
    M1MoE *split_moe = moe_create_batched(device, lib, &c->views, s.intermediate, YES, &error);
    require(split_moe != nil, "split bench pipeline: %s", error.localizedDescription.UTF8String ?: "unknown error");
    M1MoE *grouped_moe = moe_create_batched(device, lib, &c->views, s.intermediate, NO, &error);
    require(grouped_moe != nil, "grouped bench pipeline: %s", error.localizedDescription.UTF8String ?: "unknown error");
    moe_workspace ws_split, ws_grouped;
    require(moe_batched_workspace_layout(split_moe, MAX_ROWS, &ws_split) &&
            moe_batched_workspace_layout(grouped_moe, MAX_ROWS, &ws_grouped), "split bench layout failed");
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> ws = buffer(device, MAX(ws_split.bytes, ws_grouped.bytes)),
        out = buffer(device, MAX_ROWS*s.hidden*sizeof(float)),
        verdicts = buffer(device, SPLIT_VERDICT_OFF + MAX_ROWS*sizeof(moe_split_verdict));
    moe_buffers b = {c->input, ws, out, 0, 0, 0};
    SplitPack pack;
    split_pack_init(device, c, MAX_ROWS, &pack);
    moe_split_buffers split = pack.split;
    split.verdicts = verdicts;
    split.policy = MOE_SPLIT_BOUNDED_BOTTOM;
    const char *names[VARIANTS] = {"scalar-split", "grouped-split", "resident-grouped"};
    const unsigned rows[] = {4, 5, 8};
    uint64_t deadline = now_ns() + 120 * (uint64_t)NSEC_PER_SEC;
    for (unsigned r = 0; r < sizeof rows / sizeof *rows; ++r) {
        const unsigned n = rows[r];
        double t[VARIANTS][MEASURED];
        for (unsigned i = 0; i < WARM + MEASURED; ++i) {
            for (unsigned slot = 0; slot < VARIANTS; ++slot) {
                const unsigned v = i % 2 ? VARIANTS-1-slot : slot;
                uint64_t begin = now_ns();
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                BOOL ok = v == 0 ? moe_encode_split(split_moe, e, c->resident, &split, &b, n)
                        : v == 1 ? moe_encode_batched_split(split_moe, e, c->resident, &split, &b, n)
                                 : moe_encode_batched(grouped_moe, e, c->resident, c->slab, c->table, &b, n);
                require(ok, "%s rows=%u %s failed to encode", c->name, n, names[v]);
                batch_time bt = finish_sample(cmd, e, c->name, begin, deadline);
                require(bt.gpu_ns > 0, "GPU timestamp unavailable");
                if (i < WARM) continue;
                t[v][i-WARM] = bt.gpu_ns;
                printf("split-bench,%s,%u,%u,%s,%u,%.0f,%llu\n", c->name, n, i-WARM, names[v], slot, bt.gpu_ns,
                       (unsigned long long)bt.host_ns);
            }
        }
        double med[VARIANTS];
        for (unsigned v = 0; v < VARIANTS; ++v) {
            qsort(t[v], MEASURED, sizeof(double), cmp_double);
            med[v] = (t[v][MEASURED/2-1] + t[v][MEASURED/2]) / 2;
        }
        printf("split_bench_median scenario=%s rows=%u scalar_split_ns=%.0f grouped_split_ns=%.0f "
               "resident_grouped_ns=%.0f grouped_over_scalar=%.3f\n",
               c->name, n, med[0], med[1], med[2], med[1] / med[0]);
    }
}

#endif
