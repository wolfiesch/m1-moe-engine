// Dense FP16 routed experts of the streaming prefill against the grouped tile path, on L03 weights.
// usage: dense_experts_test METALLIB FIXTURE_DIR
// The same routed tokens go through Q4DenseExperts (expanded FP16 weights, FP16 rows and activations, MPS GEMMs) and
// through the grouped tile kernels that serve experts with fewer than DENSE_MIN_TOKENS tokens, on the real routed
// experts of the L03 fixture split into bit planes. Every expert's down rows are compared, as are the scatter-added
// outputs. Mixed batches also hold tile experts, which must come out bit for bit as in the all-tile batch.
//
// Tolerance. The two paths differ by FP16 rounding of the weights, input rows and activations plus summation order.
// Measured on this fixture over 40 seeds x 4 batch shapes (840 dense experts, 32..301 tokens, all 43 experts of L03):
//   relative L2 gap         median 4.8e-4, max 5.2e-4   limit REL_L2_LIMIT  = 1.5e-3, 2.9x above the max
//   max gap / max output    median 4.7e-4, max 1.1e-3   limit MAX_ABS_LIMIT = 3e-3,   2.8x above the max
//   max gap, absolute       median 1.8e-3, max 8.5e-3   (inputs have unit variance; reported, not limited)
// A 1% error in the activation gives 1.0e-2 on both metrics, 6.7x and 3.3x over the limits; a swapped gate and up,
// a wrong token row or a missing bias are far larger (0.5 to 300).

#import "support.h"
#include "../../diff/fixture.h"
#include "../../../src/kernels/dense_experts.h"

enum {
    HIDDEN = 2048, INTER = 512, EXPERTS = 256, TOKENS = 640, MAX_ROWS = 1024, MAX_PIECES = 12,
    // Mirrors StreamPrefillDenseExpertMinTokens in src/runtime/decoder.m: experts routed fewer tokens use tiles.
    DENSE_MIN_TOKENS = 32,
    VARIANTS = 7,
    SCENARIO_LAYER = 3, // the fixture's layer
};
static const double REL_L2_LIMIT = 1.5e-3, MAX_ABS_LIMIT = 3e-3;

// The v1 split geometry of the real model, as in bitplane_test.m (the fixture holds the base Q4 planes).
static const q4bp_geometry geometry = {
    .experts = EXPERTS, .hidden = HIDDEN, .inter = INTER, .group = 64, .plane_bits = 2,
    .hi_first = Q4BP_PAGE_BYTES, .hi_stride = 983040, .hi_record_bytes = 983040,
    .lo_first = Q4BP_PAGE_BYTES, .lo_stride = 786432, .lo_blob_bytes = 786432,
    .gate_up = {.rows=1024, .cols=2048, .hi={0, 524288}, .scale={524288, 65536},
                .bias={589824, 65536}, .lo={0, 524288}},
    .down = {.rows=2048, .cols=512, .hi={655360, 262144}, .scale={917504, 32768},
             .bias={950272, 32768}, .lo={524288, 262144}},
};

typedef struct {
    const char *label;
    unsigned count;
    q4_u32 tokens[MAX_PIECES]; // routed tokens per expert
} scenario;

// Every scenario's experts take consecutive ids of a rotating window of the fixture's experts. Counts of 32 and more
// take the dense path. Pieces under 128 rows that sit within a quarter of each other are padded to a common size and
// multiplied as one batched product, four at a time.
static const scenario scenarios[] = {
    {"padded group of four (32, 35, 38, 40) + ragged tile expert", 5, {32, 35, 38, 40, 5}},
    {"two padded groups (32..36, 50..57) over both weight sets", 8, {32, 33, 34, 36, 50, 52, 55, 57}},
    {"unpadded 128+ rows and a lone small piece (45, 150, 301, 128) + tile experts", 6, {45, 150, 301, 128, 8, 13}},
    {"mixed: padded pairs, one large, tile experts at 31 and 3", 7, {32, 39, 64, 70, 130, 31, 3}},
};

static fixture_tensor_view get(fixture *f, const char *name) {
    fixture_tensor_view t;
    require(fixture_tensor(f, name, &t) == FIXTURE_OK, "missing fixture tensor %s", name);
    return t;
}

// hi plane = high two bits of every code, lo plane = low two bits; scale and bias stay F16 in the hi record
// (the same independent scalar packer as bitplane_test.m).
static void split_matrix(fixture *f, const char *base, q4bp_matrix m, uint8_t *high, uint8_t *low) {
    char name[128];
    snprintf(name, sizeof name, "%s.q", base);
    fixture_tensor_view q = get(f, name);
    require(q.tensor.rank == 2 && q.tensor.shape[0] == m.rows && q.tensor.shape[1] == m.cols / 2 &&
            q.tensor.range.bytes == 2 * m.hi.bytes && m.hi.bytes == m.lo.bytes, "%s: wrong geometry", name);
    const uint8_t *src = q.data;
    for (size_t j = 0; j < m.lo.bytes; ++j) {
        unsigned h = 0, l = 0;
        for (unsigned k = 0; k < 4; ++k) {
            unsigned code = q4_nibble(src[2 * j + k / 2], k);
            h |= (code >> 2) << (2 * k);
            l |= (code & 3u) << (2 * k);
        }
        high[m.hi.offset + j] = h;
        low[m.lo.offset + j] = l;
        require(q4bp_merge4(high[m.hi.offset + j], low[m.lo.offset + j]) == (src[2 * j] | (unsigned)src[2 * j + 1] << 8),
                "%s: split/merge changed byte %zu", name, j);
    }
    const struct { const char *suffix; q4bp_range range; } meta[] = {{"scale", m.scale}, {"bias", m.bias}};
    for (int i = 0; i < 2; ++i) {
        snprintf(name, sizeof name, "%s.%s", base, meta[i].suffix);
        fixture_tensor_view t = get(f, name);
        require(t.tensor.dtype == Q4_DTYPE_F16 && t.tensor.range.bytes == meta[i].range.bytes, "%s: wrong tensor", name);
        memcpy(high + meta[i].range.offset, t.data, meta[i].range.bytes);
    }
}

// Same generator as wide_test.m: roughly unit-variance values.
static void fill_random(float *p, size_t n, uint64_t seed) {
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1;
    for (size_t i = 0; i < n; ++i) {
        double acc = 0;
        for (int k = 0; k < 4; ++k) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            acc += (double)(s >> 11) / 9007199254740992.0;
        }
        p[i] = (float)((acc - 2.0) * 1.7320508);
    }
}

static uint64_t rng_state;
static uint32_t rng_next(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 32);
}

// The buffers of one streaming batch, sized for MAX_ROWS assignments.
typedef struct {
    id<MTLBuffer> assign_tok, assign_wt, tiles, touched_tok, tok_off, tok_assign, activated, down, out;
    moe_stream_batch batch;
} batch_mem;

static batch_mem make_batch(id<MTLDevice> device) {
    batch_mem m;
    m.assign_tok = buffer(device, MAX_ROWS * sizeof(q4_u32));
    m.assign_wt = buffer(device, MAX_ROWS * sizeof(float));
    m.tiles = buffer(device, MAX_ROWS * sizeof(moe_batch_tile));
    m.touched_tok = buffer(device, TOKENS * sizeof(q4_u32));
    m.tok_off = buffer(device, (TOKENS + 1) * sizeof(q4_u32));
    m.tok_assign = buffer(device, MAX_ROWS * sizeof(q4_u32));
    m.activated = buffer(device, (size_t)MAX_ROWS * INTER * sizeof(float));
    m.down = buffer(device, (size_t)MAX_ROWS * HIDDEN * sizeof(float));
    m.out = buffer(device, (size_t)TOKENS * HIDDEN * sizeof(float));
    return m;
}

// Lists each token's assignments in expert order, the order the production path sums them in.
static void build_csr(batch_mem *m, unsigned experts, const unsigned *counts, const unsigned *row_of,
                      q4_u32 *const *tokens, unsigned rows, unsigned tiles) {
    q4_u32 *touched = m->touched_tok.contents, *off = m->tok_off.contents, *assign = m->tok_assign.contents;
    int32_t token_to_u[TOKENS];
    unsigned degree[TOKENS], cursor[TOKENS], touched_count = 0;
    for (unsigned t = 0; t < TOKENS; ++t) token_to_u[t] = -1;
    for (unsigned e = 0; e < experts; ++e)
        for (unsigned j = 0; j < counts[e]; ++j) {
            const q4_u32 t = tokens[e][j];
            if (token_to_u[t] < 0) {
                token_to_u[t] = (int32_t)touched_count;
                touched[touched_count] = t;
                degree[touched_count++] = 0;
            }
            ++degree[token_to_u[t]];
        }
    unsigned total = 0;
    for (unsigned u = 0; u < touched_count; ++u) {
        off[u] = cursor[u] = total;
        total += degree[u];
    }
    off[touched_count] = total;
    for (unsigned e = 0; e < experts; ++e)
        for (unsigned j = 0; j < counts[e]; ++j) assign[cursor[token_to_u[tokens[e][j]]]++] = row_of[e] + j;
    m->batch = (moe_stream_batch){
        .assign_tok = m->assign_tok, .assign_wt = m->assign_wt, .tiles = m->tiles, .touched_tok = m->touched_tok,
        .tok_off = m->tok_off, .tok_assign = m->tok_assign, .activated = m->activated, .down = m->down,
        .assignments = rows, .tile_count = tiles, .touched_count = touched_count, .macro_tokens = TOKENS,
    };
}

typedef struct { double rel_l2, max_abs_rel, max_abs; } sample;
static sample samples[VARIANTS * 4 * MAX_PIECES];
static unsigned sample_count;

static int compare_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void summarize(const char *what, double *v, unsigned n, double limit) {
    qsort(v, n, sizeof *v, compare_double);
    double sum = 0;
    for (unsigned i = 0; i < n; ++i) sum += v[i];
    printf("  %-22s min %.2e  median %.2e  mean %.2e  p99 %.2e  max %.2e", what, v[0], v[n / 2], sum / n,
           v[(unsigned)((n - 1) * 0.99)], v[n - 1]);
    if (limit > 0) printf("  (limit %.1e, %.1fx above max)", limit, limit / v[n - 1]);
    putchar('\n');
}

static void run_scenario(id<MTLCommandQueue> queue, M1MoE *moe, Q4DenseExperts *dense,
                         const moe_split_buffers *split, id<MTLBuffer> input, const q4_u32 *ids, unsigned id_count,
                         const scenario *sc, unsigned variant, batch_mem *ref, batch_mem *mix) {
    const unsigned n = sc->count;
    unsigned counts[MAX_PIECES], rows = 0;
    q4_u32 expert[MAX_PIECES], *tokens[MAX_PIECES];
    float *weights[MAX_PIECES];
    rng_state = 0x1234567ull * (variant + 1) + (uint64_t)(sc - scenarios) * 7919 + 1;
    for (unsigned e = 0; e < n; ++e) {
        counts[e] = sc->tokens[e];
        expert[e] = ids[((variant * 11 + (unsigned)(sc - scenarios) * 3 + e * 5) % id_count)];
        require(counts[e] <= TOKENS, "scenario routes more tokens than exist");
        // Distinct tokens per expert, drawn by a partial shuffle; experts overlap, so tokens carry several assignments.
        q4_u32 pool[TOKENS];
        for (unsigned t = 0; t < TOKENS; ++t) pool[t] = t;
        tokens[e] = malloc(counts[e] * sizeof(q4_u32));
        weights[e] = malloc(counts[e] * sizeof(float));
        require(tokens[e] && weights[e], "allocation failed");
        for (unsigned j = 0; j < counts[e]; ++j) {
            const unsigned k = j + rng_next() % (TOKENS - j);
            const q4_u32 t = pool[k];
            pool[k] = pool[j];
            pool[j] = t;
            tokens[e][j] = t;
            weights[e][j] = 0.05f + 0.35f * (float)(rng_next() % 1000) / 1000.0f;
        }
        rows += counts[e];
    }
    require(rows + rows / 4 <= MAX_ROWS, "scenario needs too many batch rows");

    // Reference: every expert as tiles of MOE_GROUP_TILE_TOKENS rows, packed back to back.
    unsigned ref_row[MAX_PIECES], tile_count = 0, at = 0;
    moe_batch_tile *tiles = ref->tiles.contents;
    q4_u32 *tok = ref->assign_tok.contents;
    float *wt = ref->assign_wt.contents;
    for (unsigned e = 0; e < n; ++e) {
        ref_row[e] = at;
        for (unsigned j = 0; j < counts[e]; ++j) {
            tok[at + j] = tokens[e][j];
            wt[at + j] = weights[e][j];
        }
        for (unsigned off = 0; off < counts[e]; off += MOE_GROUP_TILE_TOKENS)
            tiles[tile_count++] = (moe_batch_tile){expert[e], at + off, MIN((unsigned)MOE_GROUP_TILE_TOKENS, counts[e] - off)};
        at += counts[e];
    }
    build_csr(ref, n, counts, ref_row, tokens, at, tile_count);
    memset(ref->down.contents, 0xff, ref->down.length);
    memset(ref->out.contents, 0, ref->out.length);

    // Production layout: dense pieces first (small ones padded and placed side by side), tile experts after them.
    q4_dense_piece pieces[Q4_DENSE_BATCH_PIECES], encode[Q4_DENSE_BATCH_PIECES];
    int piece_of[MAX_PIECES];
    unsigned dense_count = 0, mix_row[MAX_PIECES];
    for (unsigned e = 0; e < n; ++e) {
        piece_of[e] = counts[e] >= DENSE_MIN_TOKENS ? (int)dense_count : -1;
        if (piece_of[e] >= 0) pieces[dense_count++] = (q4_dense_piece){expert[e], 0, counts[e], counts[e]};
    }
    require(dense_count && dense_count <= Q4_DENSE_BATCH_PIECES, "scenario needs 1..%d dense experts", Q4_DENSE_BATCH_PIECES);
    at = (unsigned)q4_dense_layout(pieces, dense_count, encode);
    tiles = mix->tiles.contents;
    tok = mix->assign_tok.contents;
    wt = mix->assign_wt.contents;
    for (unsigned p = 0; p < dense_count; ++p)
        for (unsigned r = pieces[p].count; r < pieces[p].rows; ++r) { // padding reads token 0 with weight 0
            tok[pieces[p].first + r] = 0;
            wt[pieces[p].first + r] = 0.0f;
        }
    tile_count = 0;
    for (unsigned e = 0; e < n; ++e) {
        mix_row[e] = piece_of[e] >= 0 ? pieces[piece_of[e]].first : at;
        for (unsigned j = 0; j < counts[e]; ++j) {
            tok[mix_row[e] + j] = tokens[e][j];
            wt[mix_row[e] + j] = weights[e][j];
        }
        if (piece_of[e] >= 0) continue;
        for (unsigned off = 0; off < counts[e]; off += MOE_GROUP_TILE_TOKENS)
            tiles[tile_count++] = (moe_batch_tile){expert[e], mix_row[e] + off, MIN((unsigned)MOE_GROUP_TILE_TOKENS, counts[e] - off)};
        at += counts[e];
    }
    build_csr(mix, n, counts, mix_row, tokens, at, tile_count);
    memset(mix->down.contents, 0xff, mix->down.length);
    memset(mix->activated.contents, 0xff, mix->activated.length);
    memset(mix->out.contents, 0, mix->out.length);

    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    require(moe_encode_stream_split_batch(moe, e, split, input, 0, ref->out, 0, &ref->batch), "tile batch encode failed");
    finish(cmd, e);

    cmd = [queue commandBuffer];
    require([dense encodeRanges:encode count:dense_count moe:moe split:split input:input inputOffset:0 batch:&mix->batch
                         layer:SCENARIO_LAYER commandBuffer:cmd], "dense encode failed");
    e = [cmd computeCommandEncoder];
    require(moe_encode_stream_split_batch(moe, e, split, input, 0, mix->out, 0, &mix->batch), "mixed batch encode failed");
    finish(cmd, e);
    q4_u32 flagged = 0;
    require(![dense overflowedAtLayer:&flagged], "scenario overflowed the FP16 range at layer %u", flagged);

    // Everything the dense batch computed is finite, padding rows included; unwritten rows still hold NaN.
    const float *got = mix->down.contents, *want = ref->down.contents;
    for (size_t i = 0; i < (size_t)at * HIDDEN; ++i) require(isfinite(got[i]), "non-finite dense batch output at %zu", i);
    for (size_t i = 0; i < (size_t)mix->batch.macro_tokens * HIDDEN; ++i)
        require(isfinite(((const float *)mix->out.contents)[i]), "non-finite scattered output at %zu", i);
    printf("%s, variant %u, %u rows (%u of them padding)\n", sc->label, variant, at, at - rows);
    for (unsigned x = 0; x < n; ++x) {
        const float *g = got + (size_t)mix_row[x] * HIDDEN, *w = want + (size_t)ref_row[x] * HIDDEN;
        const size_t count = (size_t)counts[x] * HIDDEN;
        if (piece_of[x] < 0) {
            require(!memcmp(g, w, count * sizeof(float)), "expert %u: tile expert changed by the dense path in the same batch",
                    expert[x]);
            continue;
        }
        double diff = 0, mag = 0, max_gap = 0, max_ref = 0;
        for (size_t i = 0; i < count; ++i) {
            const double d = (double)g[i] - w[i];
            diff += d * d;
            mag += (double)w[i] * w[i];
            max_gap = MAX(max_gap, fabs(d));
            max_ref = MAX(max_ref, fabs((double)w[i]));
        }
        require(mag > 0, "expert %u: reference output is all zero", expert[x]);
        const sample s = {sqrt(diff / mag), max_gap / max_ref, max_gap};
        samples[sample_count++] = s;
        printf("  expert %3u %3u rows (padded to %3u)  rel_l2 %.2e  max_gap/max_ref %.2e  max_gap %.2e\n", expert[x], counts[x],
               pieces[piece_of[x]].rows, s.rel_l2, s.max_abs_rel, s.max_abs);
        require(s.rel_l2 <= REL_L2_LIMIT && s.max_abs_rel <= MAX_ABS_LIMIT,
                "expert %u (%u rows): dense FP16 path differs from the tile path beyond the measured FP16 error",
                expert[x], counts[x]);
    }
    double diff = 0, mag = 0;
    const float *a = mix->out.contents, *b = ref->out.contents;
    for (size_t i = 0; i < (size_t)TOKENS * HIDDEN; ++i) {
        const double d = (double)a[i] - b[i];
        diff += d * d;
        mag += (double)b[i] * b[i];
    }
    require(mag > 0, "scattered reference output is all zero");
    printf("  scattered output over %u tokens: rel_l2 %.2e\n", mix->batch.touched_count, sqrt(diff / mag));
    require(sqrt(diff / mag) <= REL_L2_LIMIT, "scattered output differs from the tile path");
    for (unsigned x = 0; x < n; ++x) free(tokens[x]), free(weights[x]);
}

// The overflow flag of Q4DenseExperts. moe_stream_gather and moe_stream_activate record the layer of a batch that
// rounds a value outside the finite FP16 range (|v| > 65504, infinity, NaN) to half, and the lowest layer wins.
//
// The gather check is driven through the zero expert, whose weights are all zero, so that no product can overflow:
// a row holding one value in (65504, 65520) still rounds to the finite half 65504 and every dot product stays 0.
// Infinity, NaN and values from 65520 up round to infinity or NaN, and 0 * infinity is NaN in the product, so the
// activation check flags those too; only the finite values in (65504, 65520) isolate the gather check, and the
// boundary cases below use them. The activation check is driven by a real expert with inputs that are all within
// range (asserted on the CPU) and large enough that gate * up exceeds 65504.
//
// Padding rows of a batched product read token 0 and are checked like real rows (see padding_case).
enum { PROBE_TOKENS = 64, PROBE_LAYER = 17 };

typedef struct {
    id<MTLDevice> device;
    id<MTLLibrary> library;
    id<MTLCommandQueue> queue;
    M1MoE *moe;
    const moe_split_buffers *split;
    id<MTLBuffer> input; // PROBE_TOKENS rows of HIDDEN floats
    batch_mem *mem;
    q4_u32 real_expert, zero_expert;
} probe_env;

static unsigned flag_failures;

// Unit-variance rows times scale; returns the largest magnitude.
static float probe_fill(const probe_env *p, float scale) {
    float *x = p->input.contents, top = 0;
    fill_random(x, (size_t)PROBE_TOKENS * HIDDEN, 77);
    for (size_t i = 0; i < (size_t)PROBE_TOKENS * HIDDEN; ++i) {
        x[i] *= scale;
        top = MAX(top, fabsf(x[i]));
    }
    return top;
}

static float *probe_at(const probe_env *p, unsigned token, unsigned col) {
    return (float *)p->input.contents + (size_t)token * HIDDEN + col;
}

// One dense piece of one expert on its own command buffer, run to completion. Real rows r < count read token
// first_token + r; the padding rows [count, rows) read token 0, as in production.
static void probe(const probe_env *p, Q4DenseExperts *dense, q4_u32 expert, unsigned count, unsigned rows,
                  unsigned first_token, q4_u32 layer) {
    batch_mem *m = p->mem;
    q4_u32 *tok = m->assign_tok.contents;
    for (unsigned r = 0; r < rows; ++r) tok[r] = r < count ? first_token + r : 0;
    memset(m->down.contents, 0xff, m->down.length);
    m->batch = (moe_stream_batch){.assign_tok = m->assign_tok, .activated = m->activated, .down = m->down,
                                  .assignments = rows, .macro_tokens = PROBE_TOKENS};
    const q4_dense_piece piece = {expert, 0, count, rows};
    id<MTLCommandBuffer> cmd = [p->queue commandBuffer];
    require([dense encodeRanges:&piece count:1 moe:p->moe split:p->split input:p->input inputOffset:0 batch:&m->batch
                          layer:layer commandBuffer:cmd], "probe encode failed");
    [cmd commit];
    [cmd waitUntilCompleted];
    require(cmd.status == MTLCommandBufferStatusCompleted, "probe command: %s",
            cmd.error.localizedDescription.UTF8String ?: "failed");
}

static float probe_max_down(const probe_env *p, unsigned rows) {
    const float *d = p->mem->down.contents;
    float top = 0;
    for (size_t i = 0; i < (size_t)rows * HIDDEN; ++i) top = isnan(d[i]) ? INFINITY : MAX(top, fabsf(d[i]));
    return top;
}

// Records, without stopping, whether the flag reads as expected, so one run reports every failing case.
static void expect_flag(Q4DenseExperts *dense, bool want, q4_u32 want_layer, const char *format, ...) {
    char what[160];
    va_list args;
    va_start(args, format);
    vsnprintf(what, sizeof what, format, args);
    va_end(args);
    q4_u32 layer = UINT32_MAX;
    const bool got = [dense overflowedAtLayer:&layer];
    const bool ok = got == want && (!want || layer == want_layer);
    if (ok && want) printf("  %-64s flagged layer %u\n", what, layer);
    else if (ok) printf("  %-64s clean\n", what);
    else {
        ++flag_failures;
        printf("  %-64s FAIL: %s at layer %u, expected %s", what, got ? "flagged" : "clean", layer, want ? "flagged" : "clean");
        if (want) printf(" at layer %u", want_layer);
        putchar('\n');
    }
}

// Fresh flag, unit-variance rows, value written at (token 5, col), a batch of 8 rows on `expert`.
static void value_case(const probe_env *p, Q4DenseExperts *dense, q4_u32 expert, float value, unsigned col,
                       bool want, const char *name) {
    [dense releaseBuffers];
    probe_fill(p, 1.0f);
    *probe_at(p, 5, col) = value;
    probe(p, dense, expert, 8, 8, 0, PROBE_LAYER);
    expect_flag(dense, want, PROBE_LAYER, "%s (col %u)", name, col);
}

static void overflow_flag_tests(const probe_env *p, Q4DenseExperts *dense) {
    puts("overflow flag:");
    q4_u32 layer;

    // Controls: nothing flags on ordinary rows, the zero expert really decodes to zero and a real one does not.
    [dense releaseBuffers];
    probe_fill(p, 1.0f);
    probe(p, dense, p->zero_expert, 8, 8, 0, PROBE_LAYER);
    require(probe_max_down(p, 8) == 0.0f, "the zero expert does not decode to zero weights");
    expect_flag(dense, false, 0, "zero expert, ordinary rows");
    probe(p, dense, p->real_expert, 8, 8, 0, PROBE_LAYER);
    require(probe_max_down(p, 8) > 0.0f && isfinite(probe_max_down(p, 8)), "a real expert gave no finite output");
    expect_flag(dense, false, 0, "real expert, ordinary rows");

    // a. Activation overflow alone: every input is within the FP16 range, an activation is not.
    [dense releaseBuffers];
    const float top = probe_fill(p, 15000.0f);
    require(top <= 65504.0f, "activation case inputs reach %g, above the FP16 range", top);
    probe(p, dense, p->real_expert, 8, 8, 0, PROBE_LAYER);
    expect_flag(dense, true, PROBE_LAYER, "a. activation overflow, inputs up to %.0f", top);

    // b. Gather overflow alone, on the zero expert: finite values that round to 65504 as half, then the ones that do not.
    for (unsigned lane = 0; lane < 4; ++lane) {
        value_case(p, dense, p->zero_expert, 65510.0f, 100 + lane, true, "b. +65510 on the zero expert");
        value_case(p, dense, p->zero_expert, -65510.0f, 100 + lane, true, "b. -65510 on the zero expert");
    }
    value_case(p, dense, p->zero_expert, 65510.0f, HIDDEN - 1, true, "b. +65510 on the zero expert");
    value_case(p, dense, p->zero_expert, -65510.0f, HIDDEN - 1, true, "b. -65510 on the zero expert");
    value_case(p, dense, p->zero_expert, 1.0e30f, 7, true, "b. +1e30 on the zero expert");
    value_case(p, dense, p->zero_expert, INFINITY, 7, true, "b. +inf on the zero expert");
    value_case(p, dense, p->zero_expert, -INFINITY, 7, true, "b. -inf on the zero expert");
    value_case(p, dense, p->zero_expert, NAN, 7, true, "b. NaN on the zero expert");
    value_case(p, dense, p->zero_expert, -NAN, 7, true, "b. -NaN on the zero expert");

    // c. The limit itself is in range, one float step past it is not, on both signs.
    value_case(p, dense, p->zero_expert, 65504.0f, 7, false, "c. +65504 on the zero expert");
    value_case(p, dense, p->zero_expert, -65504.0f, 7, false, "c. -65504 on the zero expert");
    value_case(p, dense, p->zero_expert, 60000.0f, 7, false, "c. +60000 on the zero expert");
    value_case(p, dense, p->zero_expert, -60000.0f, 7, false, "c. -60000 on the zero expert");
    value_case(p, dense, p->zero_expert, nextafterf(65504.0f, INFINITY), 7, true, "c. 65504 + 1 ulp on the zero expert");
    value_case(p, dense, p->zero_expert, nextafterf(-65504.0f, -INFINITY), 7, true, "c. -65504 - 1 ulp on the zero expert");

    // d. The lowest layer wins, whichever order the batches come in, on one instance and on a fresh one.
    [dense releaseBuffers];
    probe_fill(p, 1.0f);
    *probe_at(p, 5, 7) = 65510.0f;
    probe(p, dense, p->zero_expert, 8, 8, 0, 9);
    expect_flag(dense, true, 9, "d. layer 9");
    probe(p, dense, p->zero_expert, 8, 8, 0, 4);
    expect_flag(dense, true, 4, "d. layer 9 then 4");
    probe(p, dense, p->zero_expert, 8, 8, 0, 9);
    expect_flag(dense, true, 4, "d. layer 9 then 4 then 9");
    [dense releaseBuffers];
    probe(p, dense, p->zero_expert, 8, 8, 0, 4);
    probe(p, dense, p->zero_expert, 8, 8, 0, 9);
    expect_flag(dense, true, 4, "d. reset, then layer 4 then 9");
    NSError *error = nil;
    Q4DenseExperts *other = [[Q4DenseExperts alloc] initWithDevice:p->device library:p->library error:&error];
    require(other != nil, "second dense experts: %s", error.localizedDescription.UTF8String ?: "unknown error");
    probe(p, other, p->zero_expert, 8, 8, 0, 4);
    probe(p, other, p->zero_expert, 8, 8, 0, 9);
    expect_flag(other, true, 4, "d. fresh instance, layer 4 then 9");
    probe(p, dense, p->zero_expert, 8, 8, 0, 0);
    expect_flag(dense, true, 0, "d. layer 0 is a layer, not 'none'");

    // e. releaseBuffers drops the flag: it reads clean at once, and a normal batch after it stays clean.
    [dense releaseBuffers];
    require(![dense overflowedAtLayer:&layer], "e. the flag survived releaseBuffers");
    expect_flag(dense, false, 0, "e. after releaseBuffers");
    probe_fill(p, 1.0f);
    probe(p, dense, p->real_expert, 8, 8, 0, PROBE_LAYER);
    expect_flag(dense, false, 0, "e. normal batch after releaseBuffers");

    // f. Padding rows read token 0, so an overflow in token 0's row flags even when no real row uses token 0.
    [dense releaseBuffers];
    probe_fill(p, 1.0f);
    probe(p, dense, p->zero_expert, 3, 4, 1, PROBE_LAYER);
    expect_flag(dense, false, 0, "f. 3 real rows + 1 padding row, token 0 ordinary");
    *probe_at(p, 0, 9) = 65510.0f;
    probe(p, dense, p->zero_expert, 3, 4, 1, PROBE_LAYER);
    expect_flag(dense, true, PROBE_LAYER, "f. the same, token 0 holds 65510 (read by the padding row only)");
    [dense releaseBuffers];
    probe(p, dense, p->zero_expert, 4, 4, 1, PROBE_LAYER);
    expect_flag(dense, false, 0, "f. 4 real rows (tokens 1..4), token 0 holds 65510, no padding");

    require(flag_failures == 0, "%u overflow flag checks failed", flag_failures);
    puts("overflow flag checks pass");
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    @autoreleasepool {
        require(argc == 3, "usage: dense_experts_test METALLIB FIXTURE_DIR");
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLLibrary> library = load_library(device, argv[1]);
        id<MTLCommandQueue> queue = [device newCommandQueue];
        require(queue != nil, "Metal command queue unavailable");
        char message[512];
        fixture *fx = NULL;
        require(fixture_open(argv[2], &fx, message, sizeof message) == FIXTURE_OK, "%s", message);

        // Every routed expert the fixture holds, split into bit planes and installed in cache slots that do not
        // follow the expert id (slot = count - 1 - position).
        q4_u32 ids[EXPERTS], id_count = 0;
        for (q4_u32 id = 0; id < EXPERTS; ++id) {
            char name[96];
            fixture_tensor_view t;
            snprintf(name, sizeof name, "layers.3.experts.%u.gate_up.q", id);
            if (fixture_tensor(fx, name, &t) == FIXTURE_OK) ids[id_count++] = id;
        }
        require(id_count >= 12, "fixture holds only %u routed experts", id_count);
        id<MTLBuffer> high = buffer(device, (size_t)(id_count + 1) * geometry.hi_stride);
        id<MTLBuffer> low = buffer(device, (size_t)(id_count + 1) * geometry.lo_stride);
        id<MTLBuffer> ready = buffer(device, 16 + EXPERTS * sizeof(q4_u32));
        q4_u32 *lookup = contents_at(ready, 16);
        for (q4_u32 id = 0; id < EXPERTS; ++id) lookup[id] = UINT32_MAX;
        for (q4_u32 i = 0; i < id_count; ++i) {
            const q4_u32 slot = id_count - 1 - i;
            char base[96];
            lookup[ids[i]] = slot;
            uint8_t *hi = contents_at(high, (size_t)slot * geometry.hi_stride), *lo = contents_at(low, (size_t)slot * geometry.lo_stride);
            snprintf(base, sizeof base, "layers.3.experts.%u.gate_up", ids[i]);
            split_matrix(fx, base, geometry.gate_up, hi, lo);
            snprintf(base, sizeof base, "layers.3.experts.%u.down", ids[i]);
            split_matrix(fx, base, geometry.down, hi, lo);
        }
        fixture_close(fx);

        // One more cache slot, past the real experts', holds an expert whose planes, scales and biases are all zero. It
        // decodes to all-zero weights (the overflow tests check this), so it turns any input row into zero products
        // and lets those tests drive the gather check without the activation check seeing an overflow of its own.
        memset((uint8_t *)high.contents + (size_t)id_count * geometry.hi_stride, 0, geometry.hi_stride);
        memset((uint8_t *)low.contents + (size_t)id_count * geometry.lo_stride, 0, geometry.lo_stride);
        q4_u32 zero_expert = 0;
        while (lookup[zero_expert] != UINT32_MAX) ++zero_expert;
        require(zero_expert < EXPERTS, "no free expert id for the zero expert");
        lookup[zero_expert] = id_count;

        const moe_shape s = {HIDDEN, INTER, INTER, EXPERTS};
        NSUInteger resident_bytes = 0;
        moe_resident_views views = resident_layout(&resident_bytes, s);
        NSError *error = nil;
        M1MoE *moe = moe_create_split(device, library, &views, INTER, &error);
        require(moe != nil, "split MoE pipelines: %s", error.localizedDescription.UTF8String ?: "unknown error");
        Q4DenseExperts *dense = [[Q4DenseExperts alloc] initWithDevice:device library:library error:&error];
        require(dense != nil, "dense experts: %s", error.localizedDescription.UTF8String ?: "unknown error");
        const moe_split_buffers split = {.high = high, .low = low, .ready = ready, .ready_offset = 16,
            .low_slots = id_count + 1, .geometry = &geometry, .policy = MOE_SPLIT_BOUNDED_BOTTOM, .whole_expert_lru = true};
        require(moe_stream_split_valid(moe, &split), "split buffers rejected");

        id<MTLBuffer> input = buffer(device, (size_t)TOKENS * HIDDEN * sizeof(float));
        fill_random(input.contents, (size_t)TOKENS * HIDDEN, 5);
        batch_mem ref = make_batch(device), mix = make_batch(device);
        for (unsigned v = 0; v < VARIANTS; ++v)
            for (unsigned i = 0; i < sizeof scenarios / sizeof scenarios[0]; ++i)
                run_scenario(queue, moe, dense, &split, input, ids, id_count, &scenarios[i], v, &ref, &mix);

        double rel[VARIANTS * 4 * MAX_PIECES], gap[VARIANTS * 4 * MAX_PIECES], abs_gap[VARIANTS * 4 * MAX_PIECES];
        for (unsigned i = 0; i < sample_count; ++i)
            rel[i] = samples[i].rel_l2, gap[i] = samples[i].max_abs_rel, abs_gap[i] = samples[i].max_abs;
        printf("dense experts, %u comparisons:\n", sample_count);
        summarize("relative L2 gap", rel, sample_count, REL_L2_LIMIT);
        summarize("max gap / max output", gap, sample_count, MAX_ABS_LIMIT);
        summarize("max gap (absolute)", abs_gap, sample_count, 0);

        // The FP16 range guard, separately from the tile comparison.
        const probe_env env = {.device = device, .library = library, .queue = queue, .moe = moe, .split = &split,
            .input = buffer(device, (size_t)PROBE_TOKENS * HIDDEN * sizeof(float)), .mem = &mix,
            .real_expert = ids[0], .zero_expert = zero_expert};
        overflow_flag_tests(&env, dense);
    }
    puts("dense FP16 experts match the tile path");
    return 0;
}
