#include "prompts.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sha256.h"

#define TRY(x) do { int rc__ = (x); if (rc__) return rc__; } while (0)

void m1_int_list_sha256(const int64_t *v, size_t n, char out[65]) {
    m1_buf b;
    m1_buf_init(&b);
    m1_buf_putc(&b, '[');
    for (size_t i = 0; i < n; ++i) {
        if (i) m1_buf_putc(&b, ',');
        m1_buf_printf(&b, "%lld", (long long)v[i]);
    }
    m1_buf_putc(&b, ']');
    m1_sha256_hex(b.p, b.len, out);
    m1_buf_free(&b);
}

static int load_json(m1_arena *a, const char *path, const jv **out, char *err, size_t err_size) {
    char *text;
    size_t len;
    int rc = m1_read_file(path, &text, &len, err, err_size);
    if (rc) return rc;
    char msg[160];
    jv *v = jv_parse(a, text, len, msg, sizeof msg);
    free(text);
    if (!v) return m1_err(err, err_size, M1_EDATA, "%s: %s", path, msg);
    *out = v;
    return 0;
}

static int ints_of(const jv *arr, m1_ids *ids, size_t **pos, size_t *npos, const char *what, char *err, size_t es) {
    if (!arr || arr->type != JV_ARRAY) return m1_err(err, es, M1_EDATA, "%s is not an array", what);
    for (size_t i = 0; i < arr->n; ++i) {
        const jv *x = arr->items[i];
        if (x->type != JV_INT) return m1_err(err, es, M1_EDATA, "%s[%zu] is not an integer", what, i);
        long long v = strtoll(x->s, NULL, 10);
        if (ids) { if (m1_ids_push(ids, (int32_t)v)) return M1_ENOMEM; }
        if (pos) {
            if (!*pos) *pos = calloc(arr->n ? arr->n : 1, sizeof **pos);
            if (!*pos) return M1_ENOMEM;
            (*pos)[i] = (size_t)v;
        }
    }
    if (npos) *npos = arr->n;
    return 0;
}

static const jv *obj_find(const jv *arr, const char *name) {
    for (size_t i = 0; i < arr->n; ++i) {
        const jv *n = jv_get(arr->items[i], "name");
        if (n && n->type == JV_STRING && !strcmp(n->s, name)) return arr->items[i];
    }
    return NULL;
}

static size_t to_size(const jv *v) { return v && v->type == JV_INT ? (size_t)strtoull(v->s, NULL, 10) : (size_t)-1; }

int m1_promptset_load(const char *inputs, const char *locked, const char *lock, const char *prompts_json,
                      m1_promptset **out, char *err, size_t err_size) {
    m1_promptset *ps = calloc(1, sizeof *ps);
    if (!ps) return M1_ENOMEM;
    ps->arena = m1_arena_new();
    if (!ps->arena) { free(ps); return M1_ENOMEM; }
    *out = ps;
    const jv *in_doc, *locked_doc = NULL, *lock_doc = NULL, *pj_doc = NULL;
    int rc = load_json(ps->arena, inputs, &in_doc, err, err_size);
    if (!rc && locked) rc = load_json(ps->arena, locked, &locked_doc, err, err_size);
    if (!rc && lock) rc = load_json(ps->arena, lock, &lock_doc, err, err_size);
    if (!rc && prompts_json) rc = load_json(ps->arena, prompts_json, &pj_doc, err, err_size);
    if (rc) goto fail;
    if (lock) {
        char *raw;
        size_t n;
        if ((rc = m1_read_file(lock, &raw, &n, err, err_size))) goto fail;
        m1_sha256_hex(raw, n, ps->lock_file_sha256);
        free(raw);
    }
    const jv *list = jv_get(in_doc, "prompts");
    if (!list || list->type != JV_ARRAY) { rc = m1_err(err, err_size, M1_EDATA, "%s: no prompts array", inputs); goto fail; }
    ps->n = list->n;
    ps->p = calloc(ps->n ? ps->n : 1, sizeof *ps->p);
    if (!ps->p) { rc = M1_ENOMEM; goto fail; }
    const jv *lock_list = lock_doc ? jv_get(lock_doc, "prompts") : NULL;
    const jv *pj_list = pj_doc ? jv_get(pj_doc, "prompts") : NULL;
    if (lock_doc) {
        const jv *t = jv_get(lock_doc, "tokenizer");
        const jv *sha = t ? jv_get(t, "vocab_sha256") : NULL;
        if (!sha || sha->type != JV_STRING || sha->len != 64) { rc = m1_err(err, err_size, M1_EDATA, "%s: no tokenizer.vocab_sha256", lock); goto fail; }
        memcpy(ps->lock_vocab_sha256, sha->s, 65);
        ps->lock_vocab_size = (uint32_t)to_size(jv_get(t, "vocab_size"));
        ps->lock_base_size = (uint32_t)to_size(jv_get(t, "num_base_tokens"));
        ps->max_eval = to_size(jv_get(lock_doc, "max_eval_positions"));
    }
    if (!ps->max_eval || ps->max_eval == (size_t)-1) ps->max_eval = 192;
    for (size_t i = 0; i < ps->n; ++i) {
        m1_prompt *p = &ps->p[i];
        const jv *e = list->items[i];
        const jv *name = jv_get(e, "name"), *domain = jv_get(e, "domain");
        if (!name || name->type != JV_STRING || !jv_get(e, "messages")) { rc = m1_err(err, err_size, M1_EDATA, "%s: prompt %zu lacks name/messages", inputs, i); goto fail; }
        p->name = name->s;
        p->domain = domain && domain->type == JV_STRING ? domain->s : "";
        p->messages = jv_get(e, "messages");
        const jv *tools = jv_get(e, "tools");
        p->tools = tools && tools->type != JV_NULL ? tools : NULL;
        p->pj_n_trainable = (size_t)-1;
        if (locked_doc) {
            const jv *l = jv_get(locked_doc, p->name);
            if (!l) { rc = m1_err(err, err_size, M1_EDATA, "%s: no entry for %s", locked, p->name); goto fail; }
            if ((rc = ints_of(jv_get(l, "input_ids"), &p->locked_ids, NULL, NULL, "input_ids", err, err_size))) goto fail;
            if ((rc = ints_of(jv_get(l, "eval_positions"), NULL, &p->locked_eval, &p->n_locked_eval, "eval_positions", err, err_size))) goto fail;
            p->lock_n_tokens = to_size(jv_get(l, "n_tokens"));
        }
        if (lock_list) {
            const jv *l = obj_find(lock_list, p->name);
            if (!l) { rc = m1_err(err, err_size, M1_EDATA, "%s: no entry for %s", lock, p->name); goto fail; }
            const jv *a = jv_get(l, "ids_sha256"), *b = jv_get(l, "eval_positions_sha256");
            if (!a || !b || a->type != JV_STRING || b->type != JV_STRING || a->len != 64 || b->len != 64) { rc = m1_err(err, err_size, M1_EDATA, "%s: bad digests for %s", lock, p->name); goto fail; }
            memcpy(p->lock_ids_sha256, a->s, 65);
            memcpy(p->lock_eval_sha256, b->s, 65);
            p->lock_n_tokens = to_size(jv_get(l, "n_tokens"));
            p->lock_n_eval = to_size(jv_get(l, "n_eval_positions"));
        }
        if (pj_list) {
            const jv *l = obj_find(pj_list, p->name);
            if (!l) { rc = m1_err(err, err_size, M1_EDATA, "prompts.json: no entry for %s", p->name); goto fail; }
            p->pj_n_trainable = to_size(jv_get(l, "n_trainable_positions"));
            m1_ids pj_ids = {0};
            rc = ints_of(jv_get(l, "ids"), &pj_ids, NULL, NULL, "prompts.json ids", err, err_size);
            bool same = !rc && pj_ids.n == p->locked_ids.n && !memcmp(pj_ids.v, p->locked_ids.v, pj_ids.n * sizeof(int32_t));
            m1_ids_free(&pj_ids);
            if (rc) goto fail;
            if (locked_doc && !same) { rc = m1_err(err, err_size, M1_EDATA, "prompts.json and prompt_tokens.json disagree for %s", p->name); goto fail; }
        }
    }
    return 0;
fail:
    m1_promptset_free(ps);
    *out = NULL;
    return rc;
}

int m1_promptset_tokenize(m1_promptset *ps, const m1_tok *tok, char *err, size_t err_size) {
    for (size_t i = 0; i < ps->n; ++i) {
        m1_prompt *p = &ps->p[i];
        m1_segs segs = {0};
        int rc = m1_chat_encode(ps->arena, p->messages, p->tools, &M1_CHAT_DEFAULTS, &segs, err, err_size);
        if (rc) return m1_err(err, err_size, rc, "%s: %s", p->name, err);
        rc = m1_chat_to_tokens(tok, &segs, &p->ids, &p->trainable, err, err_size);
        m1_segs_free(&segs);
        if (rc) return rc;
        TRY(m1_eval_positions(p->trainable, p->ids.n, &p->eval_pos, &p->n_full_eval));
        p->n_eval = m1_thin_positions(p->eval_pos, p->n_full_eval, ps->max_eval);
        int64_t *tmp = malloc((p->ids.n + p->n_eval + 1) * sizeof *tmp);
        if (!tmp) return M1_ENOMEM;
        for (size_t k = 0; k < p->ids.n; ++k) tmp[k] = p->ids.v[k];
        m1_int_list_sha256(tmp, p->ids.n, p->ids_sha256);
        for (size_t k = 0; k < p->n_eval; ++k) tmp[k] = (int64_t)p->eval_pos[k];
        m1_int_list_sha256(tmp, p->n_eval, p->eval_sha256);
        free(tmp);
        p->ids_match = p->locked_ids.n == p->ids.n && !memcmp(p->locked_ids.v, p->ids.v, p->ids.n * sizeof(int32_t));
        p->eval_match = p->n_locked_eval == p->n_eval && !memcmp(p->locked_eval, p->eval_pos, p->n_eval * sizeof(size_t));
        p->ids_sha_match = !strcmp(p->ids_sha256, p->lock_ids_sha256);
        p->eval_sha_match = !strcmp(p->eval_sha256, p->lock_eval_sha256);
        p->counts_match = p->lock_n_tokens == p->ids.n && p->lock_n_eval == p->n_eval &&
                          (p->pj_n_trainable == (size_t)-1 || p->pj_n_trainable == p->n_full_eval);
    }
    return 0;
}

bool m1_promptset_ok(const m1_promptset *ps, const m1_tok *tok) {
    if (strcmp(ps->lock_vocab_sha256, m1_tok_vocab_sha256(tok)) || ps->lock_vocab_size != m1_tok_vocab_size(tok) ||
        ps->lock_base_size != m1_tok_base_size(tok))
        return false;
    for (size_t i = 0; i < ps->n; ++i) {
        const m1_prompt *p = &ps->p[i];
        if (!p->ids_match || !p->eval_match || !p->ids_sha_match || !p->eval_sha_match || !p->counts_match) return false;
    }
    return ps->n != 0;
}

void m1_promptset_free(m1_promptset *ps) {
    if (!ps) return;
    for (size_t i = 0; i < ps->n && ps->p; ++i) {
        m1_ids_free(&ps->p[i].ids);
        m1_ids_free(&ps->p[i].locked_ids);
        free(ps->p[i].trainable);
        free(ps->p[i].eval_pos);
        free(ps->p[i].locked_eval);
    }
    free(ps->p);
    m1_arena_free(ps->arena);
    free(ps);
}
