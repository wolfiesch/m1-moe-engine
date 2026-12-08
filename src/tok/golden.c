#include "golden.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "json.h"
#include "sha256.h"

const size_t M1_TOPK[5] = {1, 5, 10, 20, 50};

const char *m1_dtype_name(m1_dtype d) { return d == M1_DT_F32 ? "F32" : d == M1_DT_BF16 ? "BF16" : "F16"; }
static size_t dtype_size(m1_dtype d) { return d == M1_DT_F32 ? 4 : 2; }

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff, bits;
    if (exp == 0) {
        if (!man) bits = sign;
        else {   /* subnormal: normalise */
            int e = -1;
            do { ++e; man <<= 1; } while (!(man & 0x400));
            bits = sign | (uint32_t)(127 - 15 - e) << 23 | (man & 0x3ff) << 13;
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | man << 13;
    else bits = sign | (exp + 112) << 23 | man << 13;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static const jv *need(const jv *obj, const char *key, jv_type t, const char *dir, char *err, size_t es, int *rc) {
    const jv *v = jv_get(obj, key);
    if (!v || v->type != t) { *rc = m1_err(err, es, M1_EDATA, "%s/index.json: '%s' missing or wrong type", dir, key); return NULL; }
    return v;
}

static int to_u64(const jv *v, uint64_t *out) {
    if (!v || v->type != JV_INT || !v->len || v->s[0] == '-') return 1;
    char *end;
    errno = 0;
    unsigned long long x = strtoull(v->s, &end, 10);
    if (errno || *end) return 1;
    *out = x;
    return 0;
}

int m1_logit_set_load(const char *dir, bool verify_sha, bool require_sha, m1_logit_set **out, char *err, size_t es) {
    m1_logit_set *s = calloc(1, sizeof *s);
    if (!s) return M1_ENOMEM;
    *out = NULL;
    int rc = 0;
    m1_arena *a = m1_arena_new();
    char *itext = NULL;
    size_t ilen;
    char path[4096];
    if (!a) { free(s); return M1_ENOMEM; }
    s->dir = strdup(dir);
    snprintf(path, sizeof path, "%s/index.json", dir);
    if ((rc = m1_read_file(path, &itext, &ilen, err, es))) goto fail;
    char msg[160];
    jv *doc = jv_parse(a, itext, ilen, msg, sizeof msg);
    if (!doc) { rc = m1_err(err, es, M1_EDATA, "%s: %s", path, msg); goto fail; }
    const jv *fmt = need(doc, "format", JV_STRING, dir, err, es, &rc);
    if (!fmt) goto fail;
    snprintf(s->format, sizeof s->format, "%s", fmt->s);
    if (strcmp(s->format, "q4-golden-logit-rows-v1")) { rc = m1_err(err, es, M1_EDATA, "%s: unsupported format '%s'", path, s->format); goto fail; }
    const jv *pid = jv_get(doc, "pack_id");
    if (pid && pid->type == JV_STRING) snprintf(s->pack_id, sizeof s->pack_id, "%s", pid->s);
    const jv *prov = jv_get(doc, "provenance"), *pl = prov ? jv_get(prov, "prompt_lock_sha256") : NULL;
    if (pl && pl->type == JV_STRING) snprintf(s->prompt_lock_sha256, sizeof s->prompt_lock_sha256, "%s", pl->s);
    const jv *cases = need(doc, "cases", JV_ARRAY, dir, err, es, &rc);
    if (!cases) goto fail;
    s->n = cases->n;
    s->cases = calloc(s->n ? s->n : 1, sizeof *s->cases);
    if (!s->cases) { rc = M1_ENOMEM; goto fail; }

    snprintf(path, sizeof path, "%s/payload.bin", dir);
    char *pay;
    if ((rc = m1_read_file(path, &pay, &s->payload_len, err, es))) goto fail;
    s->payload = (uint8_t *)pay;
    m1_sha256_hex(s->payload, s->payload_len, s->payload_sha256);

    for (size_t i = 0; i < s->n; ++i) {
        const jv *c = cases->items[i];
        m1_logit_case *lc = &s->cases[i];
        const jv *name = need(c, "name", JV_STRING, dir, err, es, &rc);
        if (!name) goto fail;
        lc->name = strdup(name->s);
        uint64_t pos, pfx, vocab;
        const jv *dt = need(c, "dtype", JV_STRING, dir, err, es, &rc);
        if (!dt) goto fail;
        if (to_u64(jv_get(c, "eval_position"), &pos) || to_u64(jv_get(c, "prefix_token_count"), &pfx) ||
            to_u64(jv_get(c, "vocab"), &vocab) || to_u64(jv_get(c, "offset"), &lc->offset) || to_u64(jv_get(c, "bytes"), &lc->bytes)) {
            rc = m1_err(err, es, M1_EDATA, "%s: case '%s' has a missing or non-integer field", path, lc->name);
            goto fail;
        }
        lc->eval_position = pos; lc->prefix_token_count = pfx; lc->vocab = vocab;
        if (pfx != pos + 1) { rc = m1_err(err, es, M1_EDATA, "%s: case '%s' prefix_token_count != eval_position + 1", dir, lc->name); goto fail; }
        if (!strcmp(dt->s, "F32")) lc->dtype = M1_DT_F32;
        else if (!strcmp(dt->s, "BF16")) lc->dtype = M1_DT_BF16;
        else if (!strcmp(dt->s, "F16")) lc->dtype = M1_DT_F16;
        else { rc = m1_err(err, es, M1_EDATA, "%s: case '%s' dtype '%s' unsupported", dir, lc->name, dt->s); goto fail; }
        if (!vocab || vocab > (1u << 24) || lc->bytes != vocab * dtype_size(lc->dtype)) {
            rc = m1_err(err, es, M1_EDATA, "%s: case '%s' bytes != vocab * element size", dir, lc->name);
            goto fail;
        }
        if (lc->offset > s->payload_len || lc->bytes > s->payload_len - lc->offset) {
            rc = m1_err(err, es, M1_EDATA, "%s: case '%s' lies outside payload.bin (%zu bytes)", dir, lc->name, s->payload_len);
            goto fail;
        }
        for (size_t j = 0; j < i; ++j) {
            const m1_logit_case *o = &s->cases[j];
            if (!strcmp(o->name, lc->name)) { rc = m1_err(err, es, M1_EDATA, "%s: duplicate case '%s'", dir, lc->name); goto fail; }
            if (lc->offset < o->offset + o->bytes && o->offset < lc->offset + lc->bytes) {
                rc = m1_err(err, es, M1_EDATA, "%s: cases '%s' and '%s' overlap in payload.bin", dir, o->name, lc->name);
                goto fail;
            }
        }
        const jv *sh = jv_get(c, "sha256");
        if (sh && sh->type == JV_STRING && sh->len == 64) memcpy(lc->sha256, sh->s, 65);
        else if (require_sha) { rc = m1_err(err, es, M1_EDATA, "%s: case '%s' has no sha256", dir, lc->name); goto fail; }
        if (verify_sha && lc->sha256[0]) {
            char hex[65];
            m1_sha256_hex(s->payload + lc->offset, lc->bytes, hex);
            if (strcmp(hex, lc->sha256)) { rc = m1_err(err, es, M1_EDATA, "%s: case '%s' sha256 mismatch (index %s, payload %s)", dir, lc->name, lc->sha256, hex); goto fail; }
        }
    }
    free(itext);
    m1_arena_free(a);
    *out = s;
    return 0;
fail:
    free(itext);
    m1_arena_free(a);
    m1_logit_set_free(s);
    return rc;
}

void m1_logit_set_free(m1_logit_set *s) {
    if (!s) return;
    for (size_t i = 0; i < s->n && s->cases; ++i) free(s->cases[i].name);
    free(s->cases);
    free(s->payload);
    free(s->dir);
    free(s);
}

const m1_logit_case *m1_logit_set_find(const m1_logit_set *s, const char *name) {
    for (size_t i = 0; i < s->n; ++i) if (!strcmp(s->cases[i].name, name)) return &s->cases[i];
    return NULL;
}

int m1_logit_row_f32(const m1_logit_set *s, const m1_logit_case *c, float *out) {
    const uint8_t *p = s->payload + c->offset;
    switch (c->dtype) {
    case M1_DT_F32: memcpy(out, p, c->vocab * 4); break;
    case M1_DT_BF16:
        for (size_t i = 0; i < c->vocab; ++i) {
            uint32_t bits = (uint32_t)(p[2 * i] | p[2 * i + 1] << 8) << 16;
            memcpy(&out[i], &bits, 4);
        }
        break;
    case M1_DT_F16:
        for (size_t i = 0; i < c->vocab; ++i) out[i] = f16_to_f32((uint16_t)(p[2 * i] | p[2 * i + 1] << 8));
        break;
    }
    return 0;
}

bool m1_logit_rows_identical(const float *a, const float *b, size_t n) { return !memcmp(a, b, n * sizeof(float)); }

/* ---- metrics ------------------------------------------------------------------------------------------------- */

typedef struct { float v; uint32_t i; } ent;
static bool better(float v, uint32_t i, const ent *e) { return v > e->v || (v == e->v && i < e->i); }

static void topk(const float *x, size_t n, ent *top /*[50]*/) {
    size_t have = 0;
    for (size_t i = 0; i < n; ++i) {
        if (have == 50 && !better(x[i], (uint32_t)i, &top[49])) continue;
        size_t at = have < 50 ? have++ : 49;
        while (at > 0 && better(x[i], (uint32_t)i, &top[at - 1])) { top[at] = top[at - 1]; --at; }
        top[at] = (ent){x[i], (uint32_t)i};
    }
}

static double lse(const float *x, size_t n) {
    double m = -INFINITY;
    for (size_t i = 0; i < n; ++i) if (x[i] > m) m = x[i];
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += exp((double)x[i] - m);
    return m + log(s);
}

int m1_logit_compare(const float *a, const float *b, size_t n, m1_logit_metrics *o) {
    memset(o, 0, sizeof *o);
    o->n = n;
    for (size_t i = 0; i < n; ++i) { o->nonfinite_a += !isfinite(a[i]); o->nonfinite_b += !isfinite(b[i]); }
    o->argmax_a = o->argmax_b = -1;
    o->logprob_ref_argmax_cand = o->logprob_ref_argmax_ref = NAN;
    if (!n || o->nonfinite_a || o->nonfinite_b) return 0;
    double sum_abs = 0, d2 = 0, b2 = 0, a2 = 0, ab = 0;
    size_t ia = 0, ib = 0;
    for (size_t i = 0; i < n; ++i) {
        double x = a[i], y = b[i], d = fabs(x - y);
        if (d > o->max_abs) o->max_abs = d;
        sum_abs += d; d2 += d * d; b2 += y * y; a2 += x * x; ab += x * y;
        if (a[i] > a[ia]) ia = i;
        if (b[i] > b[ib]) ib = i;
    }
    o->mean_abs = sum_abs / (double)n;
    o->rel_l2 = b2 > 0 ? sqrt(d2 / b2) : (d2 > 0 ? INFINITY : 0);
    o->cosine = a2 > 0 && b2 > 0 ? ab / (sqrt(a2) * sqrt(b2)) : 0;
    o->argmax_a = (int64_t)ia; o->argmax_b = (int64_t)ib;
    o->argmax_match = ia == ib;
    ent ta[50], tb[50];
    topk(a, n, ta);
    topk(b, n, tb);
    for (int t = 0; t < 5; ++t) {
        size_t k = M1_TOPK[t] < n ? M1_TOPK[t] : n, hit = 0;
        for (size_t i = 0; i < k; ++i) for (size_t j = 0; j < k; ++j) if (ta[i].i == tb[j].i) { ++hit; break; }
        o->top_overlap[t] = (double)hit / (double)k;
    }
    double la = lse(a, n), lb = lse(b, n), kl_rc = 0, kl_cr = 0;
    for (size_t i = 0; i < n; ++i) {
        double lpa = (double)a[i] - la, lpb = (double)b[i] - lb;
        kl_rc += exp(lpb) * (lpb - lpa);
        kl_cr += exp(lpa) * (lpa - lpb);
    }
    o->kl_ref_cand = kl_rc; o->kl_cand_ref = kl_cr;
    o->logprob_ref_argmax_cand = (double)a[ib] - la;
    o->logprob_ref_argmax_ref = (double)b[ib] - lb;
    size_t rank = 0;
    for (size_t j = 0; j < n; ++j) if (a[j] > a[ib] || (a[j] == a[ib] && j < ib)) ++rank;
    o->rank_of_ref_argmax_in_cand = rank;
    return 0;
}

/* ---- writer -------------------------------------------------------------------------------------------------- */

int m1_logit_write_f32(const char *dir, const m1_logit_case *cases, size_t n, const float *const *rows,
                       const char *producer, const char *prompt_lock_sha256, char *err, size_t es) {
    if (mkdir(dir, 0777) && errno != EEXIST) return m1_err(err, es, M1_EIO, "mkdir %s: %s", dir, strerror(errno));
    char path[4096];
    snprintf(path, sizeof path, "%s/payload.bin", dir);
    FILE *pf = fopen(path, "wb");
    if (!pf) return m1_err(err, es, M1_EIO, "open %s: %s", path, strerror(errno));
    m1_buf idx;
    m1_buf_init(&idx);
    m1_buf_puts(&idx, "{\n \"format\": \"q4-golden-logit-rows-v1\",\n \"producer\": ");
    jv_dump_string(&idx, producer, strlen(producer));
    m1_buf_puts(&idx, ",\n \"provenance\": {\"prompt_lock_sha256\": ");
    jv_dump_string(&idx, prompt_lock_sha256, strlen(prompt_lock_sha256));
    m1_buf_puts(&idx, "},\n \"cases\": [");
    uint64_t off = 0;
    int rc = 0;
    for (size_t i = 0; i < n && !rc; ++i) {
        const m1_logit_case *c = &cases[i];
        uint64_t bytes = (uint64_t)c->vocab * 4;
        char hex[65];
        m1_sha256_hex(rows[i], bytes, hex);
        if (fwrite(rows[i], 1, bytes, pf) != bytes) rc = m1_err(err, es, M1_EIO, "short write to %s", path);
        m1_buf_puts(&idx, i ? ",\n  {" : "\n  {");
        m1_buf_puts(&idx, "\"name\": ");
        jv_dump_string(&idx, c->name, strlen(c->name));
        m1_buf_printf(&idx, ", \"eval_position\": %zu, \"prefix_token_count\": %zu, \"vocab\": %zu, \"dtype\": \"F32\", "
                      "\"offset\": %llu, \"bytes\": %llu, \"sha256\": \"%s\"}",
                      c->eval_position, c->prefix_token_count, c->vocab, (unsigned long long)off,
                      (unsigned long long)bytes, hex);
        off += bytes;
    }
    m1_buf_puts(&idx, "\n ]\n}\n");
    if (fclose(pf) && !rc) rc = m1_err(err, es, M1_EIO, "close %s", path);
    if (!rc && idx.oom) rc = M1_ENOMEM;
    if (!rc) {
        snprintf(path, sizeof path, "%s/index.json", dir);
        FILE *f = fopen(path, "wb");
        if (!f) rc = m1_err(err, es, M1_EIO, "open %s: %s", path, strerror(errno));
        else {
            if (fwrite(idx.p, 1, idx.len, f) != idx.len) rc = m1_err(err, es, M1_EIO, "short write to %s", path);
            if (fclose(f) && !rc) rc = m1_err(err, es, M1_EIO, "close %s", path);
        }
    }
    m1_buf_free(&idx);
    return rc;
}
