#define _DARWIN_C_SOURCE
#include "mtp_weights.h"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { GROUP = 64, ALIGN = 256 };

float mtp_bf16_to_f32(uint16_t b) {
    uint32_t w = (uint32_t)b << 16;
    float f;
    memcpy(&f, &w, 4);
    return f;
}

float mtp_f16_to_f32(uint16_t b) {
    _Float16 h;
    memcpy(&h, &b, 2);
    return (float)h;
}

static uint16_t f16_bits(float v) {
    _Float16 h = (_Float16)v;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}

int mtp_quantize_row_f32(const float *src, uint32_t len, uint32_t bits, uint8_t *q, uint16_t *scale,
                         uint16_t *bias) {
    if ((bits != 4 && bits != 8) || len % GROUP) return -1;
    const float levels = (float)((1u << bits) - 1u);
    for (uint32_t g = 0; g < len / GROUP; g++) {
        const float *x = src + (size_t)g * GROUP;
        float mn = x[0], mx = x[0];
        for (int i = 1; i < GROUP; i++) {
            if (x[i] < mn) mn = x[i];
            if (x[i] > mx) mx = x[i];
        }
        const _Float16 b16 = (_Float16)mn, s16 = (_Float16)((mx - mn) / levels);
        if (!isfinite(mn) || !isfinite(mx) || !isfinite((float)b16) || !isfinite((float)s16)) return -1;
        const float b = (float)b16;
        const float s = (float)s16 == 0.0f ? 1.0f : (float)s16;
        bias[g] = f16_bits(b);
        scale[g] = f16_bits(s);
        for (int i = 0; i < GROUP; i++) {
            float c = rintf((x[i] - b) / s);
            c = c < 0.0f ? 0.0f : (c > levels ? levels : c);
            const uint8_t code = (uint8_t)c;
            const size_t k = (size_t)g * GROUP + (size_t)i;
            if (bits == 8) q[k] = code;
            else if (k & 1) q[k / 2] = (uint8_t)(q[k / 2] | (code << 4));
            else q[k / 2] = code;
        }
    }
    return 0;
}

int mtp_quantize_row_bf16(const uint16_t *src, uint32_t len, uint32_t bits, uint8_t *q, uint16_t *scale,
                          uint16_t *bias) {
    float row[8192];
    if (len > 8192) return -1;
    for (uint32_t i = 0; i < len; i++) row[i] = mtp_bf16_to_f32(src[i]);
    return mtp_quantize_row_f32(row, len, bits, q, scale, bias);
}

void mtp_matrix_decode_row(const mtp_matrix *m, uint32_t row, float *out) {
    if (!m->bits) {
        for (uint32_t c = 0; c < m->cols; c++) out[c] = mtp_bf16_to_f32(m->bf16[(size_t)row * m->cols + c]);
        return;
    }
    const size_t gpr = m->cols / GROUP, qrow = (size_t)row * m->cols * m->bits / 8;
    for (uint32_t c = 0; c < m->cols; c++) {
        const size_t g = (size_t)row * gpr + c / GROUP;
        const uint32_t code = m->bits == 8 ? m->q[qrow + c] : ((m->q[qrow + c / 2] >> ((c & 1) * 4)) & 15u);
        out[c] = fmaf((float)code, mtp_f16_to_f32(m->scale[g]), mtp_f16_to_f32(m->bias[g]));
    }
}

/* ---- safetensors ------------------------------------------------------------------------ */

typedef struct {
    int fd;
    uint8_t *map;
    size_t file_bytes;
    uint64_t data_base;
    char *header;
    size_t header_len;
} st_file;

typedef struct {
    st_file st;
    int ok;
} impl_t;

static void fail(char *err, size_t n, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    if (err && n) vsnprintf(err, n, fmt, ap);
    va_end(ap);
}

static int st_open(const char *path, st_file *f, char *err, size_t en) {
    memset(f, 0, sizeof *f);
    f->fd = open(path, O_RDONLY);
    if (f->fd < 0) return fail(err, en, "open %s failed", path), -1;
    struct stat sb;
    if (fstat(f->fd, &sb) || sb.st_size < 16) return fail(err, en, "%s: bad size", path), -1;
    f->file_bytes = (size_t)sb.st_size;
    f->map = mmap(NULL, f->file_bytes, PROT_READ, MAP_PRIVATE, f->fd, 0);
    if (f->map == MAP_FAILED) return f->map = NULL, fail(err, en, "%s: mmap failed", path), -1;
    uint64_t hl;
    memcpy(&hl, f->map, 8);
    if (hl == 0 || hl > f->file_bytes - 8 || hl > (1u << 24)) return fail(err, en, "%s: bad header length", path), -1;
    f->header = malloc(hl + 1);
    if (!f->header) return fail(err, en, "out of memory"), -1;
    memcpy(f->header, f->map + 8, hl);
    f->header[hl] = 0;
    f->header_len = hl;
    f->data_base = 8 + hl;
    return 0;
}

static void st_close(st_file *f) {
    if (f->map) munmap(f->map, f->file_bytes);
    if (f->fd > 0) close(f->fd);
    free(f->header);
    memset(f, 0, sizeof *f);
}

/* Header objects hold no nested braces, so a flat scan after the quoted key suffices. */
static const uint16_t *st_tensor(const st_file *f, const char *name, int rank, uint64_t d0, uint64_t d1,
                                 uint64_t d2, char *err, size_t en) {
    char key[256];
    snprintf(key, sizeof key, "\"%s\"", name);
    const char *at = strstr(f->header, key);
    if (!at) return fail(err, en, "tensor %s missing", name), NULL;
    const char *end = strchr(at, '}');
    const char *dt = strstr(at, "\"dtype\"");
    const char *sh = strstr(at, "\"shape\"");
    const char *off = strstr(at, "\"data_offsets\"");
    if (!end || !dt || !sh || !off || dt > end || sh > end || off > end)
        return fail(err, en, "tensor %s: malformed header entry", name), NULL;
    if (!strstr(dt, "\"BF16\"") || strstr(dt, "\"BF16\"") > end)
        return fail(err, en, "tensor %s: dtype is not BF16", name), NULL;
    uint64_t dims[3] = {1, 1, 1}, want[3] = {d0, d1, d2};
    int n = 0;
    const char *p = strchr(sh, '[');
    while (p && *p && *p != ']' && n < 4) {
        p++;
        char *e;
        unsigned long long v = strtoull(p, &e, 10);
        if (e == p) break;
        if (n < 3) dims[n] = v;
        n++;
        p = e;
    }
    if (n != rank) return fail(err, en, "tensor %s: rank %d, want %d", name, n, rank), NULL;
    for (int i = 0; i < rank; i++)
        if (dims[i] != want[i])
            return fail(err, en, "tensor %s: dim %d is %llu, want %llu", name, i, (unsigned long long)dims[i],
                        (unsigned long long)want[i]), NULL;
    unsigned long long a = 0, b = 0;
    if (sscanf(strchr(off, '[') + 1, "%llu , %llu", &a, &b) != 2)
        return fail(err, en, "tensor %s: bad data_offsets", name), NULL;
    uint64_t count = d0 * (rank > 1 ? d1 : 1) * (rank > 2 ? d2 : 1);
    if (b - a != count * 2 || f->data_base + b > f->file_bytes || (a & 1))
        return fail(err, en, "tensor %s: byte range mismatch", name), NULL;
    return (const uint16_t *)(f->map + f->data_base + a);
}

/* ---- packing arena ------------------------------------------------------------------------ */

typedef struct {
    uint8_t *base; /* NULL: measure only */
    size_t off;
    int bad;
    char msg[160];
} arena;

static size_t place(arena *a, size_t bytes) {
    size_t o = (a->off + ALIGN - 1) & ~(size_t)(ALIGN - 1);
    a->off = o + bytes;
    return o;
}

static q4_affine_view pack_matrix(arena *a, const uint16_t *src, uint32_t rows, uint32_t cols, uint32_t bits,
                                  const char *what) {
    const size_t qb = (size_t)rows * cols * bits / 8, sb = (size_t)rows * (cols / GROUP) * 2;
    q4_affine_view v = {0};
    v.rows = rows;
    v.cols = cols;
    v.bits = bits;
    v.group = GROUP;
    v.q = (q4_range){place(a, qb), qb};
    v.scale = (q4_range){place(a, sb), sb};
    v.bias = (q4_range){place(a, sb), sb};
    if (!a->base) return v;
    uint8_t *q = a->base + v.q.offset;
    uint16_t *s = (uint16_t *)(a->base + v.scale.offset), *b = (uint16_t *)(a->base + v.bias.offset);
    const size_t chunk = 16, chunks = (rows + chunk - 1) / chunk;
    __block int bad = 0;
    dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        for (size_t r = c * chunk; r < (c + 1) * chunk && r < rows; r++)
            if (mtp_quantize_row_bf16(src + r * cols, cols, bits, q + r * cols * bits / 8, s + r * (cols / GROUP),
                                      b + r * (cols / GROUP)))
                bad = 1;
    });
    if (bad && !a->bad) {
        a->bad = 1;
        snprintf(a->msg, sizeof a->msg, "%s: non-finite group statistics", what);
    }
    return v;
}

static q4_tensor_view put_raw(arena *a, const uint16_t *src, uint32_t n) {
    q4_tensor_view v = {0};
    v.dtype = Q4_DTYPE_BF16;
    v.rank = 1;
    v.shape[0] = n;
    v.strides[0] = 2;
    v.range = (q4_range){place(a, (size_t)n * 2), (size_t)n * 2};
    if (a->base) memcpy(a->base + v.range.offset, src, (size_t)n * 2);
    return v;
}

typedef struct {
    const uint16_t *fc_e, *fc_h, *norm_e, *norm_h;
    const uint16_t *hc[3][5]; /* attn, mlp, head x {norm, down, up, inject, -} */
    const uint16_t *q, *k, *v, *o, *index_qk, *qn, *kn, *iqn, *ikn;
    const uint16_t *router, *sg, *su, *sd, *sr, *gate_up, *down;
} src_ptrs;

static int load_sources(const st_file *f, src_ptrs *s, char *err, size_t en) {
#define T1(dst, name, n) if (!((dst) = st_tensor(f, name, 1, n, 0, 0, err, en))) return -1
#define T2(dst, name, r, c) if (!((dst) = st_tensor(f, name, 2, r, c, 0, err, en))) return -1
#define T3(dst, name, a, b, c) if (!((dst) = st_tensor(f, name, 3, a, b, c, err, en))) return -1
    T2(s->fc_e, "mtp.fc_embedding.weight", 2048, 2048);
    T2(s->fc_h, "mtp.fc_hidden.weight", 2048, 2048);
    T1(s->norm_e, "mtp.pre_fc_norm_embedding.weight", 2048);
    T1(s->norm_h, "mtp.pre_fc_norm_hidden.weight", 8192);
    static const char *const hc_prefix[2] = {"mtp.layers.0.attn_hyper_connection", "mtp.layers.0.mlp_hyper_connection"};
    char name[256];
    for (int i = 0; i < 2; i++) {
        snprintf(name, sizeof name, "%s.hc_norm.weight", hc_prefix[i]);
        T1(s->hc[i][0], name, 8192);
        snprintf(name, sizeof name, "%s.input_mix_weight_down.weight", hc_prefix[i]);
        T2(s->hc[i][1], name, 256, 8192);
        snprintf(name, sizeof name, "%s.input_mix_weight_up.weight", hc_prefix[i]);
        T2(s->hc[i][2], name, 8192, 256);
        snprintf(name, sizeof name, "%s.block_inject_weight.weight", hc_prefix[i]);
        T2(s->hc[i][3], name, 4, 8192);
    }
    T1(s->hc[2][0], "mtp.hyper_connection_mixer.hc_norm.weight", 8192);
    T2(s->hc[2][1], "mtp.hyper_connection_mixer.input_mix_weight_down.weight", 256, 8192);
    T2(s->hc[2][2], "mtp.hyper_connection_mixer.input_mix_weight_up.weight", 8192, 256);
    s->hc[2][3] = NULL;
    T2(s->q, "mtp.layers.0.self_attn.q_proj.weight", 8192, 2048);
    T2(s->k, "mtp.layers.0.self_attn.k_proj.weight", 512, 2048);
    T2(s->v, "mtp.layers.0.self_attn.v_proj.weight", 512, 2048);
    T2(s->o, "mtp.layers.0.self_attn.o_proj.weight", 2048, 4096);
    T2(s->index_qk, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", 640, 2048);
    T1(s->qn, "mtp.layers.0.self_attn.q_norm.weight", 256);
    T1(s->kn, "mtp.layers.0.self_attn.k_norm.weight", 256);
    T1(s->iqn, "mtp.layers.0.self_attn.indexer.q_layernorm.weight", 128);
    T1(s->ikn, "mtp.layers.0.self_attn.indexer.k_layernorm.weight", 128);
    T2(s->router, "mtp.layers.0.mlp.gate.weight", 256, 2048);
    T2(s->sg, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", 512, 2048);
    T2(s->su, "mtp.layers.0.mlp.shared_expert.up_proj.weight", 512, 2048);
    T2(s->sd, "mtp.layers.0.mlp.shared_expert.down_proj.weight", 2048, 512);
    T2(s->sr, "mtp.layers.0.mlp.shared_expert_gate.weight", 1, 2048);
    T3(s->gate_up, "mtp.layers.0.mlp.experts.gate_up_proj", 256, 1024, 2048);
    T3(s->down, "mtp.layers.0.mlp.experts.down_proj", 256, 2048, 512);
#undef T1
#undef T2
#undef T3
    return 0;
}

static void fill_resident(arena *a, const src_ptrs *s, mtp_resident_views *v) {
    memset(v, 0, sizeof *v);
    v->fc_embedding = pack_matrix(a, s->fc_e, 2048, 2048, 8, "mtp.fc_embedding");
    v->fc_hidden = pack_matrix(a, s->fc_h, 2048, 2048, 8, "mtp.fc_hidden");
    v->norm_embedding = put_raw(a, s->norm_e, 2048);
    v->norm_hidden = put_raw(a, s->norm_h, 8192);
    mtp_hc_views *hc[3] = {&v->attn_hc, &v->mlp_hc, &v->head_hc};
    static const char *const label[3] = {"attn_hyper_connection", "mlp_hyper_connection", "hyper_connection_mixer"};
    for (int i = 0; i < 3; i++) {
        hc[i]->norm = put_raw(a, s->hc[i][0], 8192);
        hc[i]->down = pack_matrix(a, s->hc[i][1], 256, 8192, 8, label[i]);
        hc[i]->up = pack_matrix(a, s->hc[i][2], 8192, 256, 8, label[i]);
        if (s->hc[i][3]) hc[i]->inject = pack_matrix(a, s->hc[i][3], 4, 8192, 8, label[i]);
    }
    v->q = pack_matrix(a, s->q, 8192, 2048, 4, "q_proj");
    v->k = pack_matrix(a, s->k, 512, 2048, 4, "k_proj");
    v->v = pack_matrix(a, s->v, 512, 2048, 4, "v_proj");
    v->o = pack_matrix(a, s->o, 2048, 4096, 4, "o_proj");
    v->index_qk = pack_matrix(a, s->index_qk, 640, 2048, 8, "index_qk_proj");
    v->q_norm = put_raw(a, s->qn, 256);
    v->k_norm = put_raw(a, s->kn, 256);
    v->index_q_norm = put_raw(a, s->iqn, 128);
    v->index_k_norm = put_raw(a, s->ikn, 128);
    v->router = pack_matrix(a, s->router, 256, 2048, 8, "router");
    v->shared_gate = pack_matrix(a, s->sg, 512, 2048, 4, "shared gate");
    v->shared_up = pack_matrix(a, s->su, 512, 2048, 4, "shared up");
    v->shared_down = pack_matrix(a, s->sd, 2048, 512, 4, "shared down");
    v->shared_router = pack_matrix(a, s->sr, 1, 2048, 4, "shared router");
}

static mtp_matrix matrix_of(const uint8_t *base, q4_affine_view v) {
    return (mtp_matrix){v.rows, v.cols, v.bits, base + v.q.offset, (const uint16_t *)(base + v.scale.offset),
                        (const uint16_t *)(base + v.bias.offset), NULL};
}
static mtp_matrix bf16_matrix(const uint16_t *p, uint32_t rows, uint32_t cols) {
    return (mtp_matrix){rows, cols, 0, NULL, NULL, NULL, p};
}
static mtp_vec vec_of(const uint8_t *base, q4_tensor_view v) { return (mtp_vec){(const uint16_t *)(base + v.range.offset), (uint32_t)v.shape[0]}; }

static void bind_packed(mtp_weights *w) {
    const uint8_t *r = w->resident;
    const mtp_resident_views *v = &w->views;
    mtp_model *m = &w->packed;
    memset(m, 0, sizeof *m);
    m->fc_embedding = matrix_of(r, v->fc_embedding);
    m->fc_hidden = matrix_of(r, v->fc_hidden);
    m->norm_embedding = vec_of(r, v->norm_embedding);
    m->norm_hidden = vec_of(r, v->norm_hidden);
    const mtp_hc_views *hv[3] = {&v->attn_hc, &v->mlp_hc, &v->head_hc};
    mtp_hc_model *hm[3] = {&m->attn_hc, &m->mlp_hc, &m->head_hc};
    for (int i = 0; i < 3; i++) {
        hm[i]->norm = vec_of(r, hv[i]->norm);
        hm[i]->down = matrix_of(r, hv[i]->down);
        hm[i]->up = matrix_of(r, hv[i]->up);
        if (hv[i]->inject.rows) hm[i]->inject = matrix_of(r, hv[i]->inject);
    }
    m->q = matrix_of(r, v->q);
    m->k = matrix_of(r, v->k);
    m->v = matrix_of(r, v->v);
    m->o = matrix_of(r, v->o);
    m->index_qk = matrix_of(r, v->index_qk);
    m->q_norm = vec_of(r, v->q_norm);
    m->k_norm = vec_of(r, v->k_norm);
    m->index_q_norm = vec_of(r, v->index_q_norm);
    m->index_k_norm = vec_of(r, v->index_k_norm);
    m->router = matrix_of(r, v->router);
    m->shared_gate = matrix_of(r, v->shared_gate);
    m->shared_up = matrix_of(r, v->shared_up);
    m->shared_down = matrix_of(r, v->shared_down);
    m->shared_router = matrix_of(r, v->shared_router);
    for (int e = 0; e < MTP_EXPERTS; e++) {
        m->gate_up[e] = matrix_of(w->experts, w->expert_gate_up[e]);
        m->down[e] = matrix_of(w->experts, w->expert_down[e]);
    }
    m->gate_up_interleaved = 1;
}

static void bind_source(mtp_weights *w, const src_ptrs *s) {
    mtp_model *m = &w->source;
    memset(m, 0, sizeof *m);
    m->fc_embedding = bf16_matrix(s->fc_e, 2048, 2048);
    m->fc_hidden = bf16_matrix(s->fc_h, 2048, 2048);
    m->norm_embedding = (mtp_vec){s->norm_e, 2048};
    m->norm_hidden = (mtp_vec){s->norm_h, 8192};
    mtp_hc_model *hm[3] = {&m->attn_hc, &m->mlp_hc, &m->head_hc};
    for (int i = 0; i < 3; i++) {
        hm[i]->norm = (mtp_vec){s->hc[i][0], 8192};
        hm[i]->down = bf16_matrix(s->hc[i][1], 256, 8192);
        hm[i]->up = bf16_matrix(s->hc[i][2], 8192, 256);
        if (s->hc[i][3]) hm[i]->inject = bf16_matrix(s->hc[i][3], 4, 8192);
    }
    m->q = bf16_matrix(s->q, 8192, 2048);
    m->k = bf16_matrix(s->k, 512, 2048);
    m->v = bf16_matrix(s->v, 512, 2048);
    m->o = bf16_matrix(s->o, 2048, 4096);
    m->index_qk = bf16_matrix(s->index_qk, 640, 2048);
    m->q_norm = (mtp_vec){s->qn, 256};
    m->k_norm = (mtp_vec){s->kn, 256};
    m->index_q_norm = (mtp_vec){s->iqn, 128};
    m->index_k_norm = (mtp_vec){s->ikn, 128};
    m->router = bf16_matrix(s->router, 256, 2048);
    m->shared_gate = bf16_matrix(s->sg, 512, 2048);
    m->shared_up = bf16_matrix(s->su, 512, 2048);
    m->shared_down = bf16_matrix(s->sd, 2048, 512);
    m->shared_router = bf16_matrix(s->sr, 1, 2048);
    for (int e = 0; e < MTP_EXPERTS; e++) {
        m->gate_up[e] = bf16_matrix(s->gate_up + (size_t)e * 1024 * 2048, 1024, 2048);
        m->down[e] = bf16_matrix(s->down + (size_t)e * 2048 * 512, 2048, 512);
    }
    m->gate_up_interleaved = 0;
}

static size_t round_page(size_t n) {
    const size_t p = (size_t)getpagesize();
    return (n + p - 1) / p * p;
}

/* Blob geometry copied from phase1/pack/packfmt.py expert_geometry (hidden 2048, inter 512, 4 bit). */
static void expert_geometry(q4_affine_view *gate_up, q4_affine_view *down) {
    *gate_up = (q4_affine_view){1024, 2048, 4, GROUP, {0, 1048576}, {1048576, 65536}, {1114112, 65536}};
    *down = (q4_affine_view){2048, 512, 4, GROUP, {1179648, 524288}, {1703936, 32768}, {1736704, 32768}};
}

static int quantize_experts(const src_ptrs *sp, uint8_t *experts, const q4_affine_view *gu_in,
                            const q4_affine_view *dn_in) {
    const src_ptrs s = *sp;
    const q4_affine_view gu = *gu_in, dn = *dn_in;
    __block int bad = 0;
    dispatch_apply(MTP_EXPERTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t e) {
        uint8_t *blob = experts + e * MTP_EXPERT_STRIDE;
        const uint16_t *g = s.gate_up + e * 1024 * 2048, *d = s.down + e * 2048 * 512;
        float row[2048];
        for (uint32_t j = 0; j < 512; j++)
            for (uint32_t half = 0; half < 2; half++) {
                const uint32_t dst = 2 * j + half, srow = half ? 512 + j : j;
                for (uint32_t c = 0; c < 2048; c++) row[c] = mtp_bf16_to_f32(g[(size_t)srow * 2048 + c]);
                if (mtp_quantize_row_f32(row, 2048, 4, blob + gu.q.offset + (size_t)dst * 1024,
                                         (uint16_t *)(blob + gu.scale.offset) + (size_t)dst * 32,
                                         (uint16_t *)(blob + gu.bias.offset) + (size_t)dst * 32))
                    bad = 1;
            }
        for (uint32_t r = 0; r < 2048; r++)
            if (mtp_quantize_row_bf16(d + (size_t)r * 512, 512, 4, blob + dn.q.offset + (size_t)r * 256,
                                      (uint16_t *)(blob + dn.scale.offset) + (size_t)r * 8,
                                      (uint16_t *)(blob + dn.bias.offset) + (size_t)r * 8))
                bad = 1;
    });
    return bad;
}

int mtp_weights_load(const char *dir, mtp_weights *out, char *err, size_t en) {
    memset(out, 0, sizeof *out);
    char path[1024];
    snprintf(path, sizeof path, "%s/mtp.safetensors", dir);
    impl_t *im = calloc(1, sizeof *im);
    if (!im) return fail(err, en, "out of memory"), -1;
    out->impl = im;
    if (st_open(path, &im->st, err, en)) goto bad;
    src_ptrs s;
    memset(&s, 0, sizeof s);
    if (load_sources(&im->st, &s, err, en)) goto bad;
    out->source_bytes = im->st.file_bytes;
    arena measure = {0};
    mtp_resident_views scratch;
    fill_resident(&measure, &s, &scratch);
    out->resident_bytes = round_page(measure.off);
    out->expert_bytes = (size_t)MTP_EXPERTS * MTP_EXPERT_STRIDE;
    out->resident = mmap(NULL, out->resident_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    out->experts = mmap(NULL, out->expert_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out->resident == MAP_FAILED || out->experts == MAP_FAILED) {
        if (out->resident == MAP_FAILED) out->resident = NULL;
        if (out->experts == MAP_FAILED) out->experts = NULL;
        fail(err, en, "mmap of packed arenas failed");
        goto bad;
    }
    arena fill = {out->resident, 0, 0, {0}};
    fill_resident(&fill, &s, &out->views);
    if (fill.bad) {
        fail(err, en, "%s", fill.msg);
        goto bad;
    }
    q4_affine_view gu, dn;
    expert_geometry(&gu, &dn);
    if (quantize_experts(&s, out->experts, &gu, &dn)) {
        fail(err, en, "expert quantization: non-finite group statistics");
        goto bad;
    }
    for (int e = 0; e < MTP_EXPERTS; e++) {
        out->expert_gate_up[e] = gu;
        out->expert_down[e] = dn;
        const uint64_t base = (uint64_t)e * MTP_EXPERT_STRIDE;
        q4_range *rs[6] = {&out->expert_gate_up[e].q, &out->expert_gate_up[e].scale, &out->expert_gate_up[e].bias,
                           &out->expert_down[e].q, &out->expert_down[e].scale, &out->expert_down[e].bias};
        for (int i = 0; i < 6; i++) rs[i]->offset += base;
    }
    bind_packed(out);
    bind_source(out, &s);
    im->ok = 1;
    return 0;
bad:
    mtp_weights_free(out);
    return -1;
}

void mtp_weights_free(mtp_weights *w) {
    if (!w) return;
    impl_t *im = w->impl;
    if (w->resident) munmap(w->resident, w->resident_bytes);
    if (w->experts) munmap(w->experts, w->expert_bytes);
    if (im) {
        st_close(&im->st);
        free(im);
    }
    memset(w, 0, sizeof *w);
}
