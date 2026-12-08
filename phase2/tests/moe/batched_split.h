#ifndef M1MOE_TEST_BATCHED_SPLIT_H
#define M1MOE_TEST_BATCHED_SPLIT_H

static q4bp_matrix make_planes(q4_affine_view m, NSUInteger *hi, NSUInteger *lo) {
    q4_range h = reserve(hi, m.q.bytes/2, 256), s = reserve(hi, m.scale.bytes, 256);
    q4_range b = reserve(hi, m.bias.bytes, 256), l = reserve(lo, m.q.bytes/2, 256);
    return (q4bp_matrix){m.rows, m.cols, {h.offset,h.bytes}, {s.offset,s.bytes}, {b.offset,b.bytes}, {l.offset,l.bytes}};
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

static void cpu_split_row(BatchCase *c, const moe_workspace *w, const uint8_t *workspace, const float *out,
                           const q4_router_topk *top, unsigned token, unsigned mask) {
    const moe_shape s = c->shape;
    const uint8_t *base = c->slab.contents;
    const moe_expert_view *table = c->table.contents;
    const float *x = (const float *)c->input.contents + token*s.hidden;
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
    require(expert_rel < 4e-5 && out_rel < 4e-5, "mixed-rank midpoint differs from CPU: %.8g/%.8g", expert_rel, out_rel);
    printf("mixed_rank_cpu mask=0x%x down_rel_l2=%.8g output_rel_l2=%.8g\n", mask, expert_rel, out_rel);
}

static void check_batched_split(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    const moe_shape s = {128, 64, 64, 16};
    enum { ROWS = 9, MULTI = (1u << 0) | (1u << 5), BOTTOM = 1u << (Q4_ROUTER_K-1) };
    BatchCase *c = make_case(device, s, NULL, NULL, ROWS, false, "split-seeded-two-expert-groups");
    NSError *error = nil;
    M1MoE *m = moe_create_batched(device, lib, &c->views, s.intermediate, YES, &error);
    require(m != nil, "split/grouped pipeline: %s", error.localizedDescription.UTF8String ?: "unknown error");
    moe_workspace w = layout(m, ROWS), grouped;
    require(moe_batched_workspace_layout(m, ROWS, &grouped), "split grouped layout failed");
    size_t out_bytes = ROWS*s.hidden*sizeof(float), masks_bytes = ROWS*sizeof(q4_u32);
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> ws_a = buffer(device, w.bytes), ws_b = buffer(device, grouped.bytes),
        out_a = buffer(device, out_bytes), out_b = buffer(device, out_bytes),
        verdict_a = buffer(device, ROWS*sizeof(moe_split_verdict)), verdict_b = buffer(device, ROWS*sizeof(moe_split_verdict));
    moe_buffers a = {c->input, ws_a, out_a, 0, 0, 0}, b = {c->input, ws_b, out_b, 0, 0, 0};
    const moe_expert_view *table = c->table.contents;
    NSUInteger hi = 0, lo = 0;
    q4bp_geometry g = {.hidden=s.hidden, .inter=s.intermediate, .experts=s.experts,
        .group=Q4BP_GROUP_SIZE, .plane_bits=Q4BP_PLANE_BITS};
    g.gate_up = make_planes(table[0].gate_up, &hi, &lo);
    g.down = make_planes(table[0].down, &hi, &lo);
    g.hi_record_bytes = hi;
    g.lo_blob_bytes = lo;
    reserve(&hi, 0, Q4BP_PAGE_BYTES); reserve(&lo, 0, Q4BP_PAGE_BYTES);
    g.hi_stride = hi; g.lo_stride = lo;
    __attribute__((objc_precise_lifetime)) id<MTLBuffer>
        high = buffer(device, hi*s.experts), low = buffer(device, lo*s.experts),
        ready = buffer(device, s.experts*sizeof(q4_u32)), presence = buffer(device, s.experts*sizeof(q4_u32)),
        eligibility = buffer(device, masks_bytes);
    q4_u32 *r = ready.contents, *h = presence.contents, *elig = eligibility.contents;
    memset(elig, 0, masks_bytes); elig[0] = 1;
    for (unsigned id = 0; id < s.experts; ++id) {
        unsigned slot = s.experts-1-id;
        pack_planes(c->slab.contents, table[id].gate_up, contents_at(high, id*hi), contents_at(low, slot*lo), g.gate_up);
        pack_planes(c->slab.contents, table[id].down, contents_at(high, id*hi), contents_at(low, slot*lo), g.down);
    }
    moe_split_buffers split = {.high=high, .low=low, .ready=ready, .eligible=eligibility,
        .verdicts=verdict_a, .layer=61, .low_slots=s.experts, .geometry=&g, .high_present=presence};
    enum { HIT, BOUNDED, RESEARCH, NO_HIGH, BAD_LOW, POLICY_COUNT };
    const char *names[] = {"all-hit", "bounded-bottom", "research-mixed", "missing-high", "malformed-low"};
    for (unsigned mode = 0; mode < POLICY_COUNT; ++mode) {
        split.policy = mode >= RESEARCH ? MOE_SPLIT_RESEARCH_ACTUAL_MISSES : MOE_SPLIT_BOUNDED_BOTTOM;
        for (unsigned id = 0; id < s.experts; ++id) { r[id] = s.experts-1-id; h[id] = 1; }
        if (mode == BOUNDED) r[0] = UINT32_MAX; // first expert group's natural rank K-1
        if (mode >= RESEARCH) { r[7] = UINT32_MAX; r[2] = UINT32_MAX; }
        if (mode == NO_HIGH) h[6] = 0; // a missing high record even though low is ready
        if (mode == BAD_LOW) r[6] = s.experts;
        memset(ws_a.contents, 0xff, ws_a.length); memset(ws_b.contents, 0xff, ws_b.length);
        memset(out_a.contents, 0xff, out_a.length); memset(out_b.contents, 0xff, out_b.length);
        if (mode == HIT) {
            // Native Q4 control has no verdict buffer; the grouped split run below proves both.
            run_native(queue, c, m, &a, ROWS, false, now_ns()+5*(uint64_t)NSEC_PER_SEC);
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
        require(!memcmp(out_a.contents, out_b.contents, out_bytes), "grouped split vs exact/scalar split output drift: %s", names[mode]);
        if (mode != HIT)
            require(!memcmp(verdict_a.contents, verdict_b.contents, verdict_b.length), "split verdict drift: %s", names[mode]);
        const moe_split_verdict *v = verdict_b.contents;
        const q4_router_topk *routes = contents_at(ws_b, w.topk);
        const float *out = out_b.contents;
        for (unsigned t = 0; t < ROWS; ++t) {
            unsigned miss = t%2 || mode == HIT ? 0 : mode == BOUNDED ? BOTTOM : MULTI;
            if (miss && mode >= NO_HIGH) miss |= 1u<<1;
            unsigned mid = (mode == RESEARCH || (mode == BOUNDED && t == 0)) ? miss : 0;
            require(v[t].layer == 61 && v[t].token == t && v[t].missing_mask == miss &&
                    v[t].midpoint_mask == mid && v[t].replay_mask == (miss & ~mid) &&
                    !memcmp(v[t].ids, routes[t].ids, sizeof v[t].ids), "wrong outcome %s token %u", names[mode], t);
            if (v[t].replay_mask) for (unsigned j = 0; j < s.hidden; ++j)
                require(out[t*s.hidden+j] == 0.0f, "replay leaked partial output");
        }
        if (mode == RESEARCH) cpu_split_row(c, &w, ws_b.contents, out, routes, 0, MULTI);
        printf("split_grouped_case=%s rows=%d parity=bitwise\n", names[mode], ROWS);
    }
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    split.policy = (moe_split_policy)99;
    require(!moe_encode_batched_split(m, e, c->resident, &split, &b, ROWS), "unknown split policy was accepted");
    split.policy = MOE_SPLIT_RESEARCH_ACTUAL_MISSES;
    split.high_present = nil;
    require(!moe_encode_batched_split(m, e, c->resident, &split, &b, ROWS), "research accepted without checked high map");
    [e endEncoding];
}

#endif
