#import "../../../src/kernels/sparse_attn.h"
#include "../../diff/diff.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void need(BOOL ok, NSString *message) {
    if (!ok) {
        fprintf(stderr, "%s\n", message.UTF8String);
        exit(1);
    }
}

static fixture *open_fixture(const char *path) {
    char error[512];
    fixture *f = NULL;
    const int rc = fixture_open(path, &f, error, sizeof error);
    need(rc == FIXTURE_OK, [NSString stringWithFormat:@"%s: %s", path, error]);
    return f;
}

static fixture_tensor_view get(const fixture *f, NSString *key) {
    fixture_tensor_view t;
    need(fixture_tensor(f, key.UTF8String, &t) == FIXTURE_OK,
         [@"Missing fixture tensor: " stringByAppendingString:key]);
    return t;
}

static BOOL shape3(fixture_tensor_view t, q4_u32 dtype, q4_u32 tokens, q4_u32 dim) {
    return t.tensor.dtype == dtype && t.tensor.rank == 3 && t.tensor.shape[0] == 1 &&
        t.tensor.shape[1] == tokens && t.tensor.shape[2] == dim;
}

typedef struct {
    fixture_tensor_view src[19];
    q4_range dst[19];
    size_t count, bytes;
} upload;

static q4_range stage(upload *u, fixture_tensor_view t) {
    need(u->count < sizeof u->src / sizeof u->src[0], @"Too many fixture planes");
    const q4_range r = {(u->bytes + 3) & ~(size_t)3, t.tensor.range.bytes};
    u->src[u->count] = t;
    u->dst[u->count++] = r;
    u->bytes = r.offset + r.bytes;
    return r;
}

static q4_affine_view fixture_matrix(const fixture *f, upload *u, NSString *name) {
    NSString *prefix = [@"layers.3.self_attn." stringByAppendingString:name];
    const fixture_tensor_view q = get(f, [prefix stringByAppendingString:@".q"]);
    const fixture_tensor_view s = get(f, [prefix stringByAppendingString:@".scale"]);
    const fixture_tensor_view b = get(f, [prefix stringByAppendingString:@".bias"]);
    const q4_u32 rows = (q4_u32)q.tensor.shape[0], cols = (q4_u32)s.tensor.shape[1] * Q4_GROUP_SIZE;
    need(q.tensor.dtype == Q4_DTYPE_U8 && q.tensor.rank == 2 && s.tensor.dtype == Q4_DTYPE_F16 &&
         s.tensor.rank == 2 && b.tensor.dtype == Q4_DTYPE_F16 && b.tensor.rank == 2 && rows && cols &&
         s.tensor.shape[0] == rows && b.tensor.shape[0] == rows && b.tensor.shape[1] == s.tensor.shape[1] &&
         (q.tensor.shape[1] == cols || q.tensor.shape[1] == cols / 2), @"Invalid L03 affine matrix planes");
    q4_affine_view v = {.rows = rows, .cols = cols, .bits = q.tensor.shape[1] == cols ? 8 : 4,
                        .group = Q4_GROUP_SIZE};
    v.q = stage(u, q);
    v.scale = stage(u, s);
    v.bias = stage(u, b);
    return v;
}

static q4_tensor_view fixture_norm(const fixture *f, upload *u, NSString *name) {
    const fixture_tensor_view w = get(f, [@"layers.3.self_attn." stringByAppendingString:name]);
    q4_tensor_view v = w.tensor;
    v.range = stage(u, w);
    return v;
}

static void compare(const float *actual, const float *expected, size_t n, const char *name,
                    diff_metrics budget) {
    double ss = 0, base = 0;
    diff_metrics m = {0};
    for (size_t i = 0; i < n; ++i) {
        const double diff = fabs((double)actual[i] - expected[i]);
        need(isfinite(diff), @"Non-finite attention output");
        const double ref = expected[i];
        ss += diff * diff;
        base += ref * ref;
        m.maxabs = fmax(m.maxabs, diff);
        m.max_point_rel = fmax(m.max_point_rel, diff / fmax(fabs(ref), 1e-3));
    }
    m.rel_l2 = ss == 0 ? 0 : sqrt(ss / base);
    printf("%s kernel_math: maxabs=%.9g rel_l2=%.9g max_point_rel=%.9g (floor=1e-3)\n",
           name, m.maxabs, m.rel_l2, m.max_point_rel);
    need(m.maxabs <= budget.maxabs && m.rel_l2 <= budget.rel_l2 && m.max_point_rel <= budget.max_point_rel,
         [NSString stringWithFormat:@"%s above GPU mismatch budget", name]);
}

static void append_chunk(id<MTLCommandBuffer> cmd, Q4SparseAttention *a, Q4SparseAttentionCache *cache,
                         q4_u32 hidden, q4_u32 index_width, id<MTLBuffer> input, id<MTLBuffer> output,
                         id<MTLBuffer> indices, q4_u32 first, q4_u32 tokens) {
    NSError *error = nil;
    const NSUInteger act_offset = (NSUInteger)first * hidden * sizeof(float);
    const NSUInteger index_offset = (NSUInteger)first * index_width * sizeof(q4_u32);
    const BOOL ok = q4_sparse_attn_encode(a, cache, cmd, first, tokens, input, 16 + act_offset,
                                         output, 32 + act_offset, indices, 64 + index_offset, &error);
    need(ok, error.localizedDescription ?: @"Could not encode GPU attention");
}

static void complete(id<MTLCommandBuffer> cmd) {
    [cmd commit];
    [cmd waitUntilCompleted];
    need(cmd.status == MTLCommandBufferStatusCompleted, cmd.error.localizedDescription ?: @"GPU command failed");
}

static void run_chunks(id<MTLCommandQueue> queue, Q4SparseAttention *a, Q4SparseAttentionCache *cache,
                       q4_u32 hidden, q4_u32 index_width, id<MTLBuffer> input, id<MTLBuffer> output,
                       id<MTLBuffer> indices, const q4_u32 *chunks, size_t nc, BOOL separate) {
    id<MTLCommandBuffer> cmd = nil;
    q4_u32 first = 0;
    for (size_t i = 0; i < nc; ++i) {
        if (!cmd) cmd = [queue commandBuffer];
        append_chunk(cmd, a, cache, hidden, index_width, input, output, indices, first, chunks[i]);
        if (separate || i + 1 == nc) {
            complete(cmd);
            cmd = nil;
        }
        first += chunks[i];
    }
}

static id<MTLBuffer> input_buffer(id<MTLDevice> device, const float *input, size_t n) {
    id<MTLBuffer> buf = [device newBufferWithLength:16 + n * sizeof(float) options:MTLResourceStorageModeShared];
    need(buf != nil, @"Could not allocate GPU inputs");
    memcpy((char *)buf.contents + 16, input, n * sizeof(float));
    return buf;
}

static void check_l03(id<MTLCommandQueue> queue, id<MTLLibrary> library, const char *source, const char *packed) {
    fixture *weights = open_fixture(source), *oracle = open_fixture(packed);
    const fixture_identity wi = fixture_get_identity(weights), oi = fixture_get_identity(oracle);
    need(wi.layer == 3 && oi.layer == 3 && memcmp(wi.pack_id, oi.pack_id, sizeof wi.pack_id) == 0,
         @"Expected matching L03 fixtures and packed oracle");
    const q4_sparse_attn_config c = {2048, 16, 2, 256, 4, 128, 64, 4, 2048, 1e-6f, 1e7f};
    const q4_u32 n = 8, index_width = c.token_budget + c.compress_ratio - 1;
    const fixture_tensor_view x = get(oracle, @"attn.in"), y = get(oracle, @"attn.out.0");
    const fixture_tensor_view selections = get(oracle, @"attn.indexer.out");
    need(shape3(x, Q4_DTYPE_F32, n, c.hidden) && shape3(y, Q4_DTYPE_F32, n, c.hidden) &&
         shape3(selections, Q4_DTYPE_I32, n, index_width), @"Unexpected L03 attention oracle shapes");
    upload u = {0};
    q4_sparse_attn_weights w;
    w.q_gate = fixture_matrix(weights, &u, @"q_proj.weight");
    w.k = fixture_matrix(weights, &u, @"k_proj.weight");
    w.v = fixture_matrix(weights, &u, @"v_proj.weight");
    w.o = fixture_matrix(weights, &u, @"o_proj.weight");
    w.index_qk = fixture_matrix(weights, &u, @"indexer.index_qk_proj.weight");
    w.q_norm = fixture_norm(weights, &u, @"q_norm.weight");
    w.k_norm = fixture_norm(weights, &u, @"k_norm.weight");
    w.index_q_norm = fixture_norm(weights, &u, @"indexer.q_layernorm.weight");
    w.index_k_norm = fixture_norm(weights, &u, @"indexer.k_layernorm.weight");
    const id<MTLDevice> device = queue.device;
    id<MTLBuffer> buf = [device newBufferWithLength:u.bytes options:MTLResourceStorageModeShared];
    need(buf != nil, @"Could not allocate L03 weight upload");
    for (size_t i = 0; i < u.count; ++i)
        memcpy((char *)buf.contents + u.dst[i].offset, u.src[i].data, u.dst[i].bytes);
    fixture_close(weights);

    NSError *error = nil;
    Q4SparseAttention *a = q4_sparse_attn_create(device, library, buf, c, w, &error);
    need(a != nil, error.localizedDescription ?: @"Could not create L03 attention");
    Q4SparseAttentionCache *cache = q4_sparse_attn_cache_create(a, n, n, &error);
    need(cache != nil, error.localizedDescription ?: @"Could not create L03 attention cache");
    id<MTLBuffer> in = input_buffer(device, x.data, n * c.hidden);
    id<MTLBuffer> out = [device newBufferWithLength:32 + n * c.hidden * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> ix = [device newBufferWithLength:64 + n * index_width * sizeof(q4_u32) options:MTLResourceStorageModeShared];
    need(out && ix, @"Could not allocate L03 outputs");
    const float *out_data = (const float *)((const char *)out.contents + 32);
    const int32_t *ix_data = (const int32_t *)((const char *)ix.contents + 64);
    const int32_t *want = selections.data;
    const diff_metrics budget = {3e-5, 1e-5, 3e-3};
    const q4_u32 prefill[] = {8}, decode[] = {3, 1, 2, 1, 1};
    for (unsigned pass = 0; pass < 2; ++pass) {
        memset(out.contents, 0xff, out.length);
        memset(ix.contents, 0xff, ix.length);
        run_chunks(queue, a, cache, c.hidden, index_width, in, out, ix,
                   pass ? decode : prefill, pass ? 5 : 1, YES);
        compare(out_data, y.data, n * c.hidden, pass ? "L03 chunked/decode" : "L03 prefill", budget);
        for (q4_u32 t = 0; t < n; ++t) {
            unsigned observed = 0, expected = 0;
            for (q4_u32 j = 0; j < index_width; ++j) {
                const int32_t got = ix_data[t * index_width + j], ref = want[t * index_width + j];
                need(got >= -1 && got <= (int32_t)t && ref >= -1 && ref <= (int32_t)t, @"Noncausal L03 selection");
                if (got >= 0) {
                    need((observed & (1u << got)) == 0, @"Duplicate L03 KV index");
                    observed |= 1u << got;
                }
                if (ref >= 0) expected |= 1u << ref;
            }
            need(observed == expected && observed == (1u << (t + 1)) - 1, @"Missing L03 causal KV index");
        }
    }
    puts("L03 source BF16 drift: unavailable at attn.out (source slice records only layer/route BF16 boundaries).");
    fixture_close(oracle);
}

enum { T = 31, H = 64, QH = 4, KV = 2, D = 16, IH = 4, ID = 16, R = 8, G = 4, B = 10, W = B + G - 1 };
enum { QUERY_GATE, KEY, VALUE, OUTPUT, INDEX };

/* Synthetic affine matrices have two nonzero coefficients in each row. The
 * scalar model uses the declared coefficients, not a GPU/packed decode. */
static unsigned col_a(unsigned kind, unsigned row) { return (row * 5 + kind * 7) % H; }
static unsigned col_b(unsigned kind, unsigned row) { return (row * 9 + kind * 11 + 1) % H; }
static unsigned code_a(unsigned kind, unsigned row) { return (kind == INDEX ? 17 : 2) + row % 3; }
static unsigned code_b(unsigned row) { return 1 + row % 4; }
static double coeff(unsigned norm, unsigned j) { return ((int)((j + 2 * norm) % 5) - 2) / 8.0; }

static q4_range take(size_t *off, size_t bytes) {
    const q4_range range = {(*off + 3) & ~(size_t)3, bytes};
    *off = range.offset + bytes;
    return range;
}

static q4_affine_view make_matrix(unsigned char *buf, size_t *off, unsigned rows, unsigned kind) {
    const unsigned bits = kind == INDEX ? 8 : 4, stride = H / 8 * bits;
    q4_affine_view v = {.rows = rows, .cols = H, .bits = bits, .group = Q4_GROUP_SIZE};
    v.q = take(off, rows * stride);
    v.scale = take(off, 2 * rows);
    v.bias = take(off, 2 * rows);
    q4_f16_bits *scale = (q4_f16_bits *)(buf + v.scale.offset);
    for (unsigned r = 0; r < rows; ++r) {
        unsigned char *q = buf + v.q.offset + r * stride;
        const unsigned a = col_a(kind, r), b = col_b(kind, r);
        if (bits == 4) {
            q[a / 2] |= (unsigned char)(code_a(kind, r) << ((a % 2) * 4));
            q[b / 2] |= (unsigned char)(code_b(r) << ((b % 2) * 4));
        } else {
            q[a] = (unsigned char)code_a(kind, r);
            q[b] = (unsigned char)code_b(r);
        }
        scale[r] = 0x3400; // F16 0.25; bias remains zero
    }
    return v;
}

static q4_tensor_view make_norm(unsigned char *buf, size_t *off, unsigned width, unsigned kind) {
    q4_tensor_view v = {.dtype = Q4_DTYPE_BF16, .rank = 1, .shape = {width}, .strides = {2}};
    v.range = take(off, 2 * width);
    q4_bf16_bits *w = (q4_bf16_bits *)(buf + v.range.offset);
    for (unsigned j = 0; j < width; ++j) {
        float value = (float)coeff(kind, j);
        uint32_t bits;
        memcpy(&bits, &value, sizeof bits);
        w[j] = (q4_bf16_bits)(bits >> 16);
    }
    return v;
}

static double project_ref(const float *x, unsigned kind, unsigned row) {
    return (code_a(kind, row) * (double)x[col_a(kind, row)] + code_b(row) * (double)x[col_b(kind, row)]) / 4;
}

static double dot(const double *x, const double *y, unsigned d) {
    double result = 0;
    for (unsigned j = 0; j < d; ++j) result += x[j] * y[j];
    return result;
}

static void norm_rope_ref(double *x, unsigned d, unsigned kind, unsigned pos) {
    const double inv = 1.0 / sqrt(dot(x, x, d) / d + 1e-6);
    for (unsigned j = 0; j < d; ++j) x[j] *= inv * (1 + coeff(kind, j));
    for (unsigned j = 0; j < R / 2; ++j) {
        const double angle = pos / pow(1e7, 2.0 * j / R);
        const double real = x[j], imag = x[j + R / 2];
        x[j] = real * cos(angle) - imag * sin(angle);
        x[j + R / 2] = real * sin(angle) + imag * cos(angle);
    }
}

/* Spec scalar reference: materialize all small tensors, insertion-sort the
 * complete causal blocks by their score, then two-pass softmax over the
 * resulting token indices. No reuse of kernels' heap or online softmax. */
static void synthetic_ref(const float x[T][H], float y[T][H], int32_t picks[T][W]) {
    double q[T][QH][D], k[T][KV][D], v[T][KV][D], gate[T][QH][D];
    double iq[T][IH][ID], raw[T][ID], pool[T / G][ID] = {0};
    for (unsigned t = 0; t < T; ++t) {
        for (unsigned h = 0; h < QH; ++h) {
            for (unsigned j = 0; j < D; ++j) {
                q[t][h][j] = project_ref(x[t], QUERY_GATE, 2 * h * D + j);
                gate[t][h][j] = project_ref(x[t], QUERY_GATE, (2 * h + 1) * D + j);
            }
            norm_rope_ref(q[t][h], D, 0, t);
        }
        for (unsigned h = 0; h < KV; ++h) {
            for (unsigned j = 0; j < D; ++j) {
                k[t][h][j] = project_ref(x[t], KEY, h * D + j);
                v[t][h][j] = project_ref(x[t], VALUE, h * D + j);
            }
            norm_rope_ref(k[t][h], D, 1, t);
        }
        for (unsigned h = 0; h < IH; ++h) {
            for (unsigned j = 0; j < ID; ++j) iq[t][h][j] = project_ref(x[t], INDEX, h * ID + j);
            norm_rope_ref(iq[t][h], ID, 2, t);
        }
        for (unsigned j = 0; j < ID; ++j) raw[t][j] = project_ref(x[t], INDEX, IH * ID + j);
    }
    for (unsigned g = 0; g < T / G; ++g) {
        for (unsigned j = 0; j < ID; ++j) {
            for (unsigned m = 0; m < G; ++m) pool[g][j] += raw[g * G + m][j];
            pool[g][j] /= G;
        }
        norm_rope_ref(pool[g], ID, 3, g * G);
    }
    BOOL drops_first = NO, drops_last = NO;
    for (unsigned t = 0; t < T; ++t) {
        const unsigned visible = (t + 1) / G, tail = (t + 1) % G;
        const unsigned retain = MIN(B / G, visible);
        unsigned order[T / G];
        double scores[T / G];
        for (unsigned g = 0; g < visible; ++g) {
            scores[g] = 0;
            for (unsigned h = 0; h < IH; ++h)
                scores[g] += fmax(0, dot(iq[t][h], pool[g], ID)) / sqrt(ID);
            unsigned i = g;
            if (visible > B / G) {
                for (; i > 0 && scores[order[i - 1]] < scores[g]; --i) order[i] = order[i - 1];
            }
            order[i] = g;
        }
        if (visible > B / G && t != 23) {
            drops_first |= order[0] != 0 && order[1] != 0;
            drops_last |= order[0] != visible - 1 && order[1] != visible - 1;
        }
        for (unsigned i = 0; i < W; ++i) picks[t][i] = -1;
        for (unsigned i = 0; i < retain * G; ++i) picks[t][i] = (int32_t)(order[i / G] * G + i % G);
        for (unsigned i = 0; i < tail; ++i) picks[t][B + i] = (int32_t)(visible * G + i);

        float combined[H];
        for (unsigned h = 0; h < QH; ++h) {
            const unsigned kv = h / (QH / KV);
            double logits[W], peak = -INFINITY;
            for (unsigned i = 0; i < W; ++i) {
                const int32_t key = picks[t][i];
                logits[i] = key < 0 ? -INFINITY : dot(q[t][h], k[key][kv], D) / sqrt(D);
                peak = fmax(peak, logits[i]);
            }
            double denom = 0;
            for (unsigned i = 0; i < W; ++i) denom += (logits[i] = exp(logits[i] - peak));
            for (unsigned j = 0; j < D; ++j) {
                double accum = 0;
                for (unsigned i = 0; i < W; ++i)
                    if (picks[t][i] >= 0) accum += logits[i] * v[picks[t][i]][kv][j];
                combined[h * D + j] = (float)(accum / denom / (1 + exp(-gate[t][h][j])));
            }
        }
        for (unsigned j = 0; j < H; ++j) y[t][j] = (float)project_ref(combined, OUTPUT, j);
    }
    need(drops_first && drops_last && picks[23][0] == 0 && picks[23][G] == G,
         @"Synthetic selection must differ from fixed prefix and recency and cover an exact tie");
}

static void check_speculation(id<MTLCommandQueue> queue, Q4SparseAttention *a, Q4SparseAttentionCache *cache,
                              id<MTLBuffer> input, id<MTLBuffer> output, id<MTLBuffer> indices,
                              const float x[T][H]) {
    const q4_u32 start = 19, width = 7, accepted = 1;
    const char *out_data = (const char *)output.contents + 32;
    const char *ix_data = (const char *)indices.contents + 64;
    float clean[T][H], draft[T][H];
    int32_t clean_picks[T][W];
    memcpy(clean, out_data, sizeof clean);
    memcpy(clean_picks, ix_data, sizeof clean_picks);
    memcpy(draft, x, sizeof draft);
    for (q4_u32 t = start + accepted; t < start + width; ++t)
        for (unsigned j = 0; j < H; ++j) draft[t][j] = -1.75f * x[t][j] + (float)(j % 3) - 1.0f;
    id<MTLBuffer> draft_input = input_buffer(queue.device, &draft[0][0], T * H);

    run_chunks(queue, a, cache, H, W, input, output, indices, &start, 1, YES);
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    NSError *error = nil;
    need(!q4_sparse_attn_speculation_begin(cache, cmd, Q4_SPARSE_ATTN_SPECULATION_MAX + 1, &error),
         @"Sparse attention must reject an unbounded speculative reservation");
    need(q4_sparse_attn_speculation_begin(cache, cmd, width, &error), @"Could not snapshot sparse attention");
    need(!q4_sparse_attn_speculation_begin(cache, cmd, 1, &error), @"Nested sparse attention speculation was accepted");
    // A three-token old tail is overwritten in several writes, including an
    // intermediate block that is later completed, not just in the final tail.
    append_chunk(cmd, a, cache, H, W, draft_input, output, indices, start, 2);
    append_chunk(cmd, a, cache, H, W, draft_input, output, indices, start + 2, 2);
    append_chunk(cmd, a, cache, H, W, draft_input, output, indices, start + 4, 3);
    need(!q4_sparse_attn_encode(a, cache, cmd, start + width, 1, input, 16, output, 32, nil, 0, &error),
         @"Sparse attention appended beyond the speculative reservation");
    complete(cmd);
    need(memcmp(out_data + (start + accepted) * sizeof clean[0], clean[start + accepted],
                (width - accepted) * sizeof clean[0]) != 0, @"Draft suffix must differ from the clean sequence");

    cmd = [queue commandBuffer];
    need(q4_sparse_attn_speculation_rollback(cache, cmd, &error), @"Could not rewind sparse attention");
    append_chunk(cmd, a, cache, H, W, input, output, indices, start, accepted);
    append_chunk(cmd, a, cache, H, W, input, output, indices, start + accepted, T - start - accepted);
    complete(cmd);
    need(memcmp(out_data, clean, sizeof clean) == 0 && memcmp(ix_data, clean_picks, sizeof clean_picks) == 0,
         @"Sparse rollback/replay changed clean GPU attention outputs or selected indices");

    run_chunks(queue, a, cache, H, W, input, output, indices, &start, 1, YES);
    cmd = [queue commandBuffer];
    need(q4_sparse_attn_speculation_begin(cache, cmd, width, &error), @"Could not reserve the all-accepted branch");
    append_chunk(cmd, a, cache, H, W, input, output, indices, start, 2);
    append_chunk(cmd, a, cache, H, W, input, output, indices, start + 2, 4);
    complete(cmd);
    need(q4_sparse_attn_speculation_commit(cache, &error), @"Could not commit sparse attention");
    cmd = [queue commandBuffer];
    append_chunk(cmd, a, cache, H, W, input, output, indices, start + 6, T - start - 6);
    complete(cmd);
    need(memcmp(out_data, clean, sizeof clean) == 0 && memcmp(ix_data, clean_picks, sizeof clean_picks) == 0,
         @"Sparse commit changed clean GPU attention outputs or selected indices");
    puts("Sparse speculation: rollback/replay and all-accepted commit match clean GPU outputs and indices bitwise.");
}

static void check_selected_prefixes(id<MTLCommandQueue> queue, Q4SparseAttention *a, Q4SparseAttentionCache *cache,
                                    id<MTLBuffer> input, id<MTLBuffer> output, id<MTLBuffer> indices,
                                    const float x[T][H]) {
    const q4_u32 width = Q4_SPARSE_ATTN_SPECULATION_MAX;
    const char *out_data = (const char *)output.contents + 32;
    const char *ix_data = (const char *)indices.contents + 64;
    float clean[T][H], draft[T][H];
    int32_t clean_picks[T][W];
    memcpy(clean, out_data, sizeof clean);
    memcpy(clean_picks, ix_data, sizeof clean_picks);
    id<MTLBuffer> draft_input = input_buffer(queue.device, &x[0][0], T * H);
    for (q4_u32 start = 16; start < 16 + G; ++start) for (q4_u32 keep = 1; keep < width; ++keep) {
        memcpy(draft, x, sizeof draft);
        for (q4_u32 t = start + keep; t < start + width; ++t)
            for (unsigned j = 0; j < H; ++j) draft[t][j] = -1.75f * x[t][j] + (float)(j % 3) - 1;
        memcpy((char *)draft_input.contents + 16, draft, sizeof draft);

        NSError *error = nil;
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        append_chunk(cmd, a, cache, H, W, input, output, indices, 0, start);
        need(q4_sparse_attn_speculation_begin_prefix(cache, cmd, width, &error), @"Could not start sparse prefix checkpoints");
        // Also exercise split-exact-style production on a later command.
        if (keep == 1) {
            complete(cmd);
            cmd = [queue commandBuffer];
            need(!q4_sparse_attn_encode(a, cache, cmd, start, keep, draft_input, 16, output, 32, nil, 0, &error),
                 @"Prefix checkpoint accepted a tile smaller than its reserved width");
        }
        append_chunk(cmd, a, cache, H, W, draft_input, output, indices, start, width);
        id<MTLCommandBuffer> restore = [queue commandBuffer];
        need(!q4_sparse_attn_speculation_restore_prefix(cache, restore, keep, &error),
             @"Sparse prefix selected unfinished GPU writes");
        complete(cmd);

        need(q4_sparse_attn_speculation_restore_prefix(cache, restore, keep, &error), @"Could not restore selected sparse prefix");
        // Do not replay the accepted rows. Future pools must use their cache.
        append_chunk(restore, a, cache, H, W, input, output, indices, start + keep, T - start - keep);
        complete(restore);
        need(memcmp(out_data, clean, sizeof clean) == 0 && memcmp(ix_data, clean_picks, sizeof clean_picks) == 0,
             [NSString stringWithFormat:@"Sparse prefix restore differs from clean GPU sequence at start %u keep %u", start, keep]);
    }
    puts("Sparse prefix selection: all four starting alignments and seven partial keeps match the clean GPU sequence bitwise.");
}

static void check_session(id<MTLCommandQueue> queue, Q4SparseAttention *a, Q4SparseAttentionCache *cache,
                          id<MTLBuffer> input, id<MTLBuffer> output, id<MTLBuffer> indices,
                          const float x[T][H]) {
    const char *out_data = (const char *)output.contents + 32;
    const char *ix_data = (const char *)indices.contents + 64;
    float clean[T][H], draft[T][H];
    int32_t clean_picks[T][W];
    memcpy(clean, out_data, sizeof clean);
    memcpy(clean_picks, ix_data, sizeof clean_picks);
    id<MTLBuffer> draft_input = input_buffer(queue.device, &x[0][0], T * H);
    const NSUInteger offset = 16, bytes = q4_sparse_attn_session_bytes(a);
    need(bytes == (G - 1) * ID * sizeof(float), @"Unexpected sparse session checkpoint size");
    id<MTLBuffer> saved = [queue.device newBufferWithLength:offset + bytes options:MTLResourceStorageModeShared];
    need(saved != nil, @"Could not allocate sparse session checkpoint");
    const q4_u32 starts[] = {3, 16, 17, 18, 19};
    for (size_t s = 0; s < sizeof starts / sizeof starts[0]; ++s) {
        const q4_u32 start = starts[s];
        memcpy(draft, x, sizeof draft);
        for (q4_u32 t = start; t < T; ++t)
            for (unsigned j = 0; j < H; ++j) draft[t][j] = -1.75f * x[t][j] + (float)(j % 3) - 1;
        memcpy((char *)draft_input.contents + 16, draft, sizeof draft);

        NSError *error = nil;
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        append_chunk(cmd, a, cache, H, W, input, output, indices, 0, start);
        q4_u32 position = 0;
        need(q4_sparse_attn_session_save(cache, cmd, saved, offset, &position, &error) && position == start,
             error.localizedDescription ?: @"Could not save sparse session prefix");
        complete(cmd);
        cmd = [queue commandBuffer];
        need(!q4_sparse_attn_session_restore(cache, cmd, saved, offset, start + 1, &error),
             @"Sparse session restore accepted a position past the cache");
        need(!q4_sparse_attn_session_save(cache, cmd, saved, offset + 4, &position, &error),
             @"Sparse session save accepted a buffer that is too small");
        need(q4_sparse_attn_speculation_begin(cache, cmd, 2, &error), @"Could not begin sparse speculation");
        need(!q4_sparse_attn_session_save(cache, cmd, saved, offset, &position, &error) &&
             !q4_sparse_attn_session_restore(cache, cmd, saved, offset, start, &error),
             @"Sparse session checkpoint accepted an active speculation");
        need(q4_sparse_attn_speculation_commit(cache, &error), @"Could not end sparse speculation");
        // A different suffix overwrites the rolling tail, later pools and K/V before the prefix is restored.
        append_chunk(cmd, a, cache, H, W, draft_input, output, indices, start, 5);
        append_chunk(cmd, a, cache, H, W, draft_input, output, indices, start + 5, T - start - 5);
        complete(cmd);
        need(memcmp(out_data + start * sizeof clean[0], clean[start], (T - start) * sizeof clean[0]) != 0,
             @"Draft session suffix must differ from the clean sequence");
        for (unsigned round = 0; round < 2; ++round) {
            cmd = [queue commandBuffer];
            need(q4_sparse_attn_session_restore(cache, cmd, saved, offset, start, &error),
                 error.localizedDescription ?: @"Could not restore sparse session prefix");
            if (round) {
                append_chunk(cmd, a, cache, H, W, input, output, indices, start, T - start);
            } else {
                append_chunk(cmd, a, cache, H, W, input, output, indices, start, 2);
                append_chunk(cmd, a, cache, H, W, input, output, indices, start + 2, T - start - 2);
            }
            complete(cmd);
            need(memcmp(out_data, clean, sizeof clean) == 0 && memcmp(ix_data, clean_picks, sizeof clean_picks) == 0,
                 [NSString stringWithFormat:@"Sparse session restore differs from clean GPU sequence at start %u round %u",
                                            start, round]);
        }
    }
    puts("Sparse session prefix: restores after an overwritten suffix match the clean GPU sequence bitwise, repeatably.");
}

/* A session checkpoint captured inside one unsplit append, at every interior position of tiles that start mid-block
 * and span partial compress groups, equals session_save at that position and rewinds an overwritten suffix to the
 * clean sequence; the armed append itself stays bitwise identical. */
static void check_session_capture(id<MTLCommandQueue> queue, Q4SparseAttention *a, Q4SparseAttentionCache *cache,
                                  id<MTLBuffer> input, id<MTLBuffer> output, id<MTLBuffer> indices,
                                  const float x[T][H]) {
    const char *out_data = (const char *)output.contents + 32;
    const char *ix_data = (const char *)indices.contents + 64;
    float clean[T][H], mixed[T][H];
    int32_t clean_picks[T][W];
    memcpy(clean, out_data, sizeof clean);
    memcpy(clean_picks, ix_data, sizeof clean_picks);
    id<MTLBuffer> mixed_input = input_buffer(queue.device, &x[0][0], T * H);
    const NSUInteger offset = 16, bytes = q4_sparse_attn_session_bytes(a);
    id<MTLBuffer> captured = [queue.device newBufferWithLength:offset + bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> reference = [queue.device newBufferWithLength:offset + bytes options:MTLResourceStorageModeShared];
    need(captured && reference, @"Could not allocate sparse session captures");
    const char *captured_tail = (const char *)captured.contents + offset;
    const char *reference_tail = (const char *)reference.contents + offset;
    NSError *error = nil;

    // Rejected captures leave the cursor and the append untouched.
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    append_chunk(cmd, a, cache, H, W, input, output, indices, 0, 17);
    const NSUInteger act = 17 * H * sizeof(float);
    const struct { NSUInteger offset; q4_u32 keep; } rejected[] = {{offset, 0}, {offset, 6}, {offset + 4, 2}, {offset + 2, 2}};
    for (size_t i = 0; i < sizeof rejected / sizeof rejected[0]; ++i) {
        q4_sparse_attn_set_session_capture(captured, rejected[i].offset, rejected[i].keep);
        need(!q4_sparse_attn_encode(a, cache, cmd, 17, 5, input, 16 + act, output, 32 + act, nil, 0, &error),
             @"Sparse session capture accepted an invalid keep or buffer");
        q4_sparse_attn_set_session_capture(nil, 0, 0);
    }
    need(q4_sparse_attn_speculation_begin(cache, cmd, 2, &error), @"Could not begin sparse speculation");
    q4_sparse_attn_set_session_capture(captured, offset, 1);
    need(!q4_sparse_attn_encode(a, cache, cmd, 17, 2, input, 16 + act, output, 32 + act, nil, 0, &error),
         @"Sparse session capture accepted an active speculation");
    q4_sparse_attn_set_session_capture(nil, 0, 0);
    need(q4_sparse_attn_speculation_rollback(cache, cmd, &error), @"Could not roll back sparse speculation");
    append_chunk(cmd, a, cache, H, W, input, output, indices, 17, T - 17);
    complete(cmd);
    need(memcmp(out_data, clean, sizeof clean) == 0, @"Rejected sparse session captures changed the sequence");

    const q4_u32 firsts[] = {0, 5, 17, 18}, tokens = 9;
    for (size_t f = 0; f < sizeof firsts / sizeof firsts[0]; ++f) for (q4_u32 keep = 1; keep <= tokens; ++keep) {
        const q4_u32 first = firsts[f], end = first + tokens, position = first + keep;
        const NSUInteger tail_bytes = (NSUInteger)(position % G) * ID * sizeof(float);
        memcpy(mixed, x, sizeof mixed);
        for (q4_u32 t = position; t < T; ++t)
            for (unsigned j = 0; j < H; ++j) mixed[t][j] = -1.75f * x[t][j] + (float)(j % 3) - 1;
        memcpy((char *)mixed_input.contents + 16, mixed, sizeof mixed);
        memset(captured.contents, 0x7f, captured.length);

        cmd = [queue commandBuffer];
        append_chunk(cmd, a, cache, H, W, input, output, indices, 0, position);
        q4_u32 saved_position = 0;
        need(q4_sparse_attn_session_save(cache, cmd, reference, offset, &saved_position, &error) &&
             saved_position == position, error.localizedDescription ?: @"Could not save the reference sparse tail");
        complete(cmd);

        // One unsplit sequence whose suffix after the captured position differs from the clean one.
        cmd = [queue commandBuffer];
        if (first) append_chunk(cmd, a, cache, H, W, mixed_input, output, indices, 0, first);
        q4_sparse_attn_set_session_capture(captured, offset, keep);
        append_chunk(cmd, a, cache, H, W, mixed_input, output, indices, first, tokens);
        q4_sparse_attn_set_session_capture(nil, 0, 0);
        append_chunk(cmd, a, cache, H, W, mixed_input, output, indices, end, T - end);
        complete(cmd);
        need(memcmp(captured_tail, reference_tail, tail_bytes) == 0,
             [NSString stringWithFormat:@"Sparse session capture differs from session_save at first %u keep %u", first, keep]);
        need(memcmp(out_data, clean, position * sizeof clean[0]) == 0 &&
             memcmp(ix_data, clean_picks, position * sizeof clean_picks[0]) == 0,
             [NSString stringWithFormat:@"Armed sparse append changed its prefix at first %u keep %u", first, keep]);
        need(memcmp(out_data + position * sizeof clean[0], clean[position], (T - position) * sizeof clean[0]) != 0,
             @"Captured session suffix must differ from the clean sequence");

        cmd = [queue commandBuffer];
        need(q4_sparse_attn_session_restore(cache, cmd, captured, offset, position, &error),
             error.localizedDescription ?: @"Could not restore a captured sparse session");
        append_chunk(cmd, a, cache, H, W, input, output, indices, position, T - position);
        complete(cmd);
        need(memcmp(out_data, clean, sizeof clean) == 0 && memcmp(ix_data, clean_picks, sizeof clean_picks) == 0,
             [NSString stringWithFormat:@"Captured sparse session rewind differs from clean at first %u keep %u",
                                        first, keep]);
    }
    puts("Sparse session capture: interior tails of unsplit appends match session_save and rewind to the clean sequence.");
}

static void check_sparse(id<MTLCommandQueue> queue, id<MTLLibrary> library) {
    const id<MTLDevice> device = queue.device;
    const q4_sparse_attn_config c = {H, QH, KV, D, IH, ID, R, G, B, 1e-6f, 1e7f};
    id<MTLBuffer> weights = [device newBufferWithLength:32768 options:MTLResourceStorageModeShared];
    need(weights != nil, @"Could not allocate synthetic weights");
    unsigned char *buf = weights.contents;
    memset(buf, 0, weights.length);
    size_t offset = 0;
    q4_sparse_attn_weights w;
    w.q_gate = make_matrix(buf, &offset, 2 * QH * D, QUERY_GATE);
    w.k = make_matrix(buf, &offset, KV * D, KEY);
    w.v = make_matrix(buf, &offset, KV * D, VALUE);
    w.o = make_matrix(buf, &offset, H, OUTPUT);
    w.index_qk = make_matrix(buf, &offset, (IH + 1) * ID, INDEX);
    w.q_norm = make_norm(buf, &offset, D, 0);
    w.k_norm = make_norm(buf, &offset, D, 1);
    w.index_q_norm = make_norm(buf, &offset, ID, 2);
    w.index_k_norm = make_norm(buf, &offset, ID, 3);
    float x[T][H], want[T][H];
    int32_t picks[T][W];
    uint32_t seed = 0x8e64c951;
    for (unsigned t = 0; t < T; ++t) for (unsigned j = 0; j < H; ++j) {
        seed = seed * 1664525u + 1013904223u;
        x[t][j] = t == 23 ? 0.0f : (float)((int)((seed >> 20) % 321) - 160) / 73;
    }
    synthetic_ref(x, want, picks);
    NSError *error = nil;
    Q4SparseAttention *a = q4_sparse_attn_create(device, library, weights, c, w, &error);
    need(a != nil, error.localizedDescription ?: @"Could not create synthetic attention");
    Q4SparseAttentionCache *cache = q4_sparse_attn_cache_create(a, T, T, &error);
    need(cache != nil, error.localizedDescription ?: @"Could not create synthetic attention cache");
    const id<MTLBuffer> in = input_buffer(device, &x[0][0], T * H);
    id<MTLBuffer> out = [device newBufferWithLength:32 + sizeof want options:MTLResourceStorageModeShared];
    id<MTLBuffer> ix = [device newBufferWithLength:64 + sizeof picks options:MTLResourceStorageModeShared];
    need(out && ix, @"Could not allocate synthetic outputs");
    id<MTLCommandBuffer> empty = [queue commandBuffer];
    need(empty != nil && !q4_sparse_attn_encode(a, cache, empty, 1, 1, in, 16, out, 32, nil, 0, &error) &&
         error != nil, @"A fresh sparse cache must reject appending after a missing prefix");
    const q4_u32 prefill[] = {T}, chunks[] = {3, 6, 4, 1, 1, 1, 5, 10};
    for (unsigned pass = 0; pass < 3; ++pass) {
        memset(out.contents, 0xff, out.length);
        memset(ix.contents, 0xff, ix.length);
        run_chunks(queue, a, cache, H, W, in, out, ix, pass ? chunks : prefill, pass ? 8 : 1, pass != 2);
        const float *observed = (const float *)((const char *)out.contents + 32);
        const int32_t *selected = (const int32_t *)((const char *)ix.contents + 64);
        for (unsigned t = 0; t < T; ++t) for (unsigned i = 0; i < W; ++i)
            need(selected[t * W + i] == picks[t][i], [NSString stringWithFormat:
                @"Synthetic pass %u token %u slot %u: GPU %d != scalar %d", pass, t, i, selected[t * W + i], picks[t][i]]);
        const char *labels[] = {"over-budget prefill", "over-budget chunked/decode", "over-budget queued chunks"};
        compare(observed, &want[0][0], T * H, labels[pass], (diff_metrics){2e-5, 1e-5, 2e-3});
    }
    puts("Over-budget sparse path: exact causal block picks, tie order, budget padding and tail.");
    check_speculation(queue, a, cache, in, out, ix, x);
    check_selected_prefixes(queue, a, cache, in, out, ix, x);
    check_session(queue, a, cache, in, out, ix, x);
    check_session_capture(queue, a, cache, in, out, ix, x);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        need(argc == 4, @"Usage: sparse_attn_test METALLIB SOURCE_L03 PACKED_L03");
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        need(device != nil, @"Metal device required");
        NSError *error = nil;
        NSURL *url = [NSURL fileURLWithPath:@(argv[1])];
        id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
        need(library != nil, error.localizedDescription ?: @"Could not load attention metallib");
        id<MTLCommandQueue> queue = [device newCommandQueue];
        need(queue != nil, @"Could not create GPU queue");
        check_l03(queue, library, argv[2], argv[3]);
        check_sparse(queue, library);
    }
    return 0;
}
