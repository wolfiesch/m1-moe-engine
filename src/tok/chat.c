#include "chat.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "utf8.h"

const m1_chat_opts M1_CHAT_DEFAULTS = {-1, NULL, -1, false};

#define IM_START "<|im_start|>"
#define IM_END "<|im_end|>"
#define TOOL_CALL_O "<tool_call>"
#define TOOL_CALL_C "</tool_call>"
#define THINK_O "<think>"
#define THINK_C "</think>"

#define TRY(x) do { int rc__ = (x); if (rc__) return rc__; } while (0)

typedef struct { jv **v; size_t n, cap; } jvvec;

static int jvvec_push(jvvec *a, jv *x) {
    if (a->n == a->cap) {
        size_t cap = a->cap ? a->cap * 2 : 16;
        jv **p = realloc(a->v, cap * sizeof *p);
        if (!p) return M1_ENOMEM;
        a->v = p;
        a->cap = cap;
    }
    a->v[a->n++] = x;
    return 0;
}

/* ---- segments ------------------------------------------------------------------------------------------------ */
void m1_segs_free(m1_segs *s) { free(s->v); memset(s, 0, sizeof *s); }

typedef struct { m1_arena *a; char *err; size_t err_size; } ctx;

#define FAIL(c, ...) return m1_err((c)->err, (c)->err_size, M1_EDATA, __VA_ARGS__)

static int segs_push(m1_segs *s, m1_seg seg) {
    if (s->n == s->cap) {
        size_t cap = s->cap ? s->cap * 2 : 64;
        m1_seg *p = realloc(s->v, cap * sizeof *p);
        if (!p) return M1_ENOMEM;
        s->v = p;
        s->cap = cap;
    }
    s->v[s->n++] = seg;
    return 0;
}

static int emit(ctx *c, m1_segs *s, const char *text, size_t n, bool allow, bool trainable, const char *tag) {
    if (!n) return 0;
    char *copy = m1_arena_strndup(c->a, text, n);
    if (!copy) return M1_ENOMEM;
    return segs_push(s, (m1_seg){copy, n, allow, trainable, tag});
}
static int sp(ctx *c, m1_segs *s, const char *text, const char *tag, bool trainable) {
    return emit(c, s, text, strlen(text), true, trainable, tag);
}
static int dt(ctx *c, m1_segs *s, const char *text, size_t n, const char *tag, bool trainable) {
    return emit(c, s, text, n, false, trainable, tag);
}

/* ---- JSON helpers (Python dict/str semantics) ---------------------------------------------------------------- */
static bool is_obj(const jv *v) { return v && v->type == JV_OBJECT; }
static bool is_str(const jv *v) { return v && v->type == JV_STRING; }
static bool is_str_eq(const jv *v, const char *lit) { return is_str(v) && v->len == strlen(lit) && !memcmp(v->s, lit, v->len); }

/* Python truthiness of a JSON value. */
static bool truthy(const jv *v) {
    if (!v) return false;
    switch (v->type) {
    case JV_NULL: return false;
    case JV_BOOL: return v->b;
    case JV_INT: return !(v->len == 1 && v->s[0] == '0');
    case JV_FLOAT: return v->f != 0;
    case JV_STRING: return v->len != 0;
    default: return v->n != 0;
    }
}

/* _as_text(): strings verbatim, everything else json.dumps(ensure_ascii=False). Result in arena. */
static int as_text(ctx *c, const jv *v, const char **s, size_t *n) {
    if (is_str(v)) { *s = v->s; *n = v->len; return 0; }
    m1_buf b;
    m1_buf_init(&b);
    if (jv_dumps(v, &b)) { m1_buf_free(&b); return M1_ENOMEM; }
    char *p = m1_arena_strndup(c->a, b.p ? b.p : "", b.len);
    *n = b.len;
    m1_buf_free(&b);
    if (!p) return M1_ENOMEM;
    *s = p;
    return 0;
}

/* Python str(x) for the id types an OpenAI client produces. */
static int py_str(ctx *c, const jv *v, const char **s, size_t *n) {
    switch (v->type) {
    case JV_STRING: case JV_INT: *s = v->s; *n = v->len; return 0;
    case JV_BOOL: *s = v->b ? "True" : "False"; *n = strlen(*s); return 0;
    case JV_FLOAT: {
        char buf[40];
        jv_float_repr(v->f, buf);
        char *p = m1_arena_strndup(c->a, buf, strlen(buf));
        if (!p) return M1_ENOMEM;
        *s = p; *n = strlen(p);
        return 0;
    }
    default: FAIL(c, "tool call id of type array/object is not supported");
    }
}

static jv *obj_copy(m1_arena *a, const jv *o, const char *skip) {
    jv *r = jv_obj(a);
    if (!r) return NULL;
    for (size_t i = 0; i < o->n; ++i) {
        if (skip && strlen(skip) == o->key_lens[i] && !memcmp(skip, o->keys[i], o->key_lens[i])) continue;
        if (jv_obj_set(a, r, o->keys[i], o->key_lens[i], o->items[i])) return NULL;
    }
    return r;
}

static const jv *get(const jv *o, const char *k) { return jv_get(o, k); }

/* ---- thinking controls --------------------------------------------------------------------------------------- */
static int effective_effort(ctx *c, int enable, const char *effort, const char **out) {
    static const char *const SUPPORTED[] = {"xhigh", "high", "low", "off"};
    int e = -1;   /* index into SUPPORTED, -1 None */
    if (effort) {
        for (int i = 0; i < 4; ++i) if (!strcmp(effort, SUPPORTED[i])) e = i;
        if (e < 0) FAIL(c, "unsupported reasoning_effort value: '%s', expected one of ('xhigh', 'high', 'low', 'off')", effort);
    }
    const char *r = NULL;
    if (enable < 0) r = e < 0 ? "high" : SUPPORTED[e];
    else if (!enable) r = e < 0 || e == 3 ? "off" : NULL;
    else r = e < 0 ? "high" : e == 3 ? NULL : SUPPORTED[e];
    if (!r) FAIL(c, "conflict thinking settings: enable_thinking=%s reasoning_effort=%s", enable ? "True" : "False", effort ? effort : "None");
    *out = r;
    return 0;
}

/* ---- message normalisation ----------------------------------------------------------------------------------- */
static int tool_call_id_index(ctx *c, const jv *tool_calls, const char ***keys, size_t **klens, size_t *n_out) {
    /* parallel arrays: position is the 1-based list index; first occurrence of an id wins */
    *keys = NULL; *klens = NULL; *n_out = 0;
    if (!tool_calls || tool_calls->type != JV_ARRAY) return 0;
    size_t cap = tool_calls->n;
    if (!cap) return 0;
    const char **k = m1_arena_alloc(c->a, cap * sizeof *k);
    size_t *kl = m1_arena_alloc(c->a, cap * sizeof *kl * 2);   /* [lens | positions] */
    if (!k || !kl) return M1_ENOMEM;
    size_t n = 0;
    for (size_t i = 0; i < tool_calls->n; ++i) {
        const jv *tc = tool_calls->items[i];
        if (!is_obj(tc)) continue;
        const jv *id = get(tc, "id");
        if (!id || id->type == JV_NULL) continue;
        const char *s; size_t l;
        TRY(py_str(c, id, &s, &l));
        size_t j;
        for (j = 0; j < n; ++j) if (kl[j] == l && !memcmp(k[j], s, l)) break;
        if (j < n) continue;
        k[n] = s;
        kl[n] = l;
        kl[cap + n] = i + 1;
        ++n;
    }
    *keys = k; *klens = kl; *n_out = n;
    return 0;
}

static int cmp_run(const void *a, const void *b) {
    const size_t *x = a, *y = b;
    if (x[0] != y[0]) return x[0] < y[0] ? -1 : 1;
    return x[1] < y[1] ? -1 : x[1] > y[1];
}

static int reorder_tool_results(ctx *c, jvvec *msgs) {
    jvvec out = {0};
    const char **keys = NULL; size_t *klens = NULL, nkeys = 0;
    size_t cap_keys = 0;
    size_t i = 0, n = msgs->n;
    int rc = 0;
    while (i < n) {
        jv *m = msgs->v[i];
        const jv *role = get(m, "role");
        if (is_str_eq(role, "assistant")) {
            const jv *tcs = get(m, "tool_calls");
            cap_keys = tcs && tcs->type == JV_ARRAY ? tcs->n : 0;
            if ((rc = tool_call_id_index(c, tcs, &keys, &klens, &nkeys))) goto out;
            if ((rc = jvvec_push(&out, m))) goto out;
            ++i;
            continue;
        }
        if (!is_str_eq(role, "tool")) {
            if ((rc = jvvec_push(&out, m))) goto out;
            ++i;
            continue;
        }
        size_t start = i;
        while (i < n && is_str_eq(get(msgs->v[i], "role"), "tool")) ++i;
        size_t run_n = i - start;
        size_t *run = malloc(run_n * 2 * sizeof *run);   /* [position, offset] */
        if (!run) { rc = M1_ENOMEM; goto out; }
        bool unresolved = false;
        for (size_t k = 0; k < run_n; ++k) {
            const jv *tm = msgs->v[start + k];
            const jv *cid = jv_find(tm, "tool_call_id", 12) != (size_t)-1 ? get(tm, "tool_call_id") : get(tm, "id");
            size_t pos = 0;
            bool found = false;
            if (cid && cid->type != JV_NULL) {
                const char *s; size_t l;
                if ((rc = py_str(c, cid, &s, &l))) { free(run); goto out; }
                for (size_t j = 0; j < nkeys; ++j)
                    if (klens[j] == l && !memcmp(keys[j], s, l)) { pos = klens[cap_keys + j]; found = true; break; }
            }
            if (!found) unresolved = true;
            run[2 * k] = pos;
            run[2 * k + 1] = k;
        }
        if (!unresolved) qsort(run, run_n, 2 * sizeof *run, cmp_run);
        for (size_t k = 0; k < run_n; ++k) {
            size_t src = unresolved ? k : run[2 * k + 1];
            if ((rc = jvvec_push(&out, msgs->v[start + src]))) { free(run); goto out; }
        }
        free(run);
    }
    free(msgs->v);
    *msgs = out;
    return 0;
out:
    free(out.v);
    return rc;
}

static int normalize_messages(ctx *c, const jv *messages, int preserve_thinking, jvvec *out) {
    if (!messages || messages->type != JV_ARRAY) FAIL(c, "messages must be a JSON array");
    for (size_t i = 0; i < messages->n; ++i) {
        const jv *m = messages->items[i];
        if (!is_obj(m)) FAIL(c, "message %zu is not an object", i);
        const jv *role = get(m, "role");
        if (!role) FAIL(c, "message %zu has no role (KeyError: 'role')", i);
        bool developer = is_str_eq(role, "developer");
        if (!developer && !is_str_eq(role, "system") && !is_str_eq(role, "user") && !is_str_eq(role, "assistant") &&
            !is_str_eq(role, "tool"))
            FAIL(c, "unsupported message role at %zu, expected ('system', 'user', 'assistant', 'tool')", i);
        jv *copy = obj_copy(c->a, m, (!get(m, "reasoning_content") && get(m, "reasoning")) ? "reasoning" : NULL);
        if (!copy) return M1_ENOMEM;
        if (developer && jv_obj_set(c->a, copy, "role", 4, jv_str(c->a, "system", 6))) return M1_ENOMEM;
        if (!get(m, "reasoning_content") && get(m, "reasoning") &&
            jv_obj_set(c->a, copy, "reasoning_content", 17, (jv *)get(m, "reasoning")))
            return M1_ENOMEM;
        TRY(jvvec_push(out, copy));
    }
    if (preserve_thinking == 0) {
        ptrdiff_t last_user = -1;
        for (size_t i = out->n; i-- > 0;) if (is_str_eq(get(out->v[i], "role"), "user")) { last_user = (ptrdiff_t)i; break; }
        for (size_t i = 0; i < out->n; ++i) {
            if ((ptrdiff_t)i < last_user && is_str_eq(get(out->v[i], "role"), "assistant")) {
                jv *empty = jv_arr(c->a);
                if (!empty || jv_obj_set(c->a, out->v[i], "reasoning_content", 17, empty)) return M1_ENOMEM;
            }
        }
    }
    return reorder_tool_results(c, out);
}

/* ---- tools --------------------------------------------------------------------------------------------------- */
static int normalize_tools(ctx *c, const jv *tools, jvvec *out) {
    if (!truthy(tools)) return 0;
    if (tools->type != JV_ARRAY) FAIL(c, "tools must be a JSON array");
    for (size_t i = 0; i < tools->n; ++i) {
        jv *t = tools->items[i];
        if (!is_obj(t)) FAIL(c, "unsupported tool spec at index %zu", i);
        const jv *type = get(t, "type"), *fn = get(t, "function");
        if (is_str_eq(type, "function") && fn) { TRY(jvvec_push(out, t)); continue; }
        jv *w = jv_obj(c->a);
        if (!w) return M1_ENOMEM;
        if (jv_obj_set(c->a, w, "type", 4, jv_str(c->a, "function", 8)) || jv_obj_set(c->a, w, "function", 8, fn ? (jv *)fn : t))
            return M1_ENOMEM;
        TRY(jvvec_push(out, w));
    }
    return 0;
}

static int render_tools_block(ctx *c, m1_segs *segs, const jvvec *tools) {
    TRY(sp(c, segs,
           "# Tools\n\n"
           "You may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n"
           "<tools>\n",
           "tools/prose", false));
    for (size_t i = 0; i < tools->n; ++i) {
        m1_buf b;
        m1_buf_init(&b);
        if (jv_dumps(tools->v[i], &b)) { m1_buf_free(&b); return M1_ENOMEM; }
        int rc = dt(c, segs, b.p, b.len, "tools/schema", false);
        m1_buf_free(&b);
        TRY(rc);
        TRY(sp(c, segs, "\n", "tools/sep", false));
    }
    TRY(sp(c, segs, "</tools>\n\nIf you choose to call a function, use exactly this format:\n", "tools/prose2", false));
    TRY(sp(c, segs, TOOL_CALL_O "\n", "tools/ex", false));
    static const char EX[] = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";
    TRY(dt(c, segs, EX, sizeof EX - 1, "tools/ex", false));
    return sp(c, segs, TOOL_CALL_C, "tools/ex", false);
}

/* ---- content ------------------------------------------------------------------------------------------------- */
static int render_content(ctx *c, m1_segs *segs, const jv *content, const char *tag, bool trainable) {
    if (!content || content->type == JV_NULL) return 0;
    if (is_str(content)) return dt(c, segs, content->s, content->len, tag, trainable);
    if (content->type == JV_ARRAY) {
        for (size_t i = 0; i < content->n; ++i) {
            const jv *part = content->items[i];
            if (is_str(part)) { TRY(dt(c, segs, part->s, part->len, tag, trainable)); continue; }
            if (!is_obj(part)) FAIL(c, "content part %zu is not a string or object", i);
            const jv *type = get(part, "type");
            if (is_str_eq(type, "text")) {
                const jv *text = get(part, "text");
                if (!text) continue;
                if (is_str(text)) { TRY(dt(c, segs, text->s, text->len, tag, trainable)); continue; }
                if (!truthy(text)) continue;   /* _dt() drops falsy text */
                FAIL(c, "text content part %zu holds a non-string value", i);
            } else if (is_str_eq(type, "image") || is_str_eq(type, "image_url")) {
                TRY(sp(c, segs, "<|vision_start|><|image_pad|><|vision_end|>", "content/image", false));
            } else if (is_str_eq(type, "video") || is_str_eq(type, "video_url")) {
                TRY(sp(c, segs, "<|vision_start|><|video_pad|><|vision_end|>", "content/video", false));
            } else if (is_str_eq(type, "audio") || is_str_eq(type, "audio_url")) {
                TRY(sp(c, segs, "<|audio_start|><|audio_pad|><|audio_end|>", "content/audio", false));
            } else {
                FAIL(c, "unsupported content part type at %zu", i);
            }
        }
        return 0;
    }
    const char *s; size_t n;
    TRY(as_text(c, content, &s, &n));
    return dt(c, segs, s, n, tag, trainable);
}

/* ---- tool calls ---------------------------------------------------------------------------------------------- */
typedef struct { const char *k; size_t klen; const jv *v; } pair;
typedef struct { pair *v; size_t n, cap; } pairs;

static int pairs_push(pairs *p, pair x) {
    if (p->n == p->cap) {
        size_t cap = p->cap ? p->cap * 2 : 8;
        pair *q = realloc(p->v, cap * sizeof *q);
        if (!q) return M1_ENOMEM;
        p->v = q;
        p->cap = cap;
    }
    p->v[p->n++] = x;
    return 0;
}

static int normalize_arguments(ctx *c, const jv *arguments, pairs *out) {
    if (!arguments || arguments->type == JV_NULL) return 0;
    if (is_str(arguments)) {
        const char *s; size_t n;
        m1_py_strip(arguments->s, arguments->len, true, true, &s, &n);
        if (!n) return 0;
        jv *parsed = jv_parse(c->a, s, n, NULL, 0);
        if (!parsed) FAIL(c, "tool arguments not valid JSON: %.80s", arguments->s);
        arguments = parsed;
    }
    if (is_obj(arguments)) {
        for (size_t i = 0; i < arguments->n; ++i) TRY(pairs_push(out, (pair){arguments->keys[i], arguments->key_lens[i], arguments->items[i]}));
        return 0;
    }
    if (arguments->type == JV_ARRAY) {
        for (size_t i = 0; i < arguments->n; ++i) {
            const jv *item = arguments->items[i];
            if (!is_obj(item)) FAIL(c, "list argument element must be dict");
            for (size_t k = 0; k < item->n; ++k) TRY(pairs_push(out, (pair){item->keys[k], item->key_lens[k], item->items[k]}));
        }
        return 0;
    }
    FAIL(c, "unsupported arguments type");
}

static int tool_call_segments(ctx *c, m1_segs *segs, const jv *tc, bool trainable) {
    if (!is_obj(tc)) FAIL(c, "tool call is not an object");
    const jv *fn = get(tc, "function");
    const jv *name, *arguments;
    if (fn && is_obj(fn)) { name = get(fn, "name"); arguments = get(fn, "arguments"); }
    else { name = get(tc, "name"); arguments = get(tc, "arguments"); }
    if (name && !is_str(name)) FAIL(c, "tool call name must be a string");
    pairs ps = {0};
    int rc = normalize_arguments(c, arguments, &ps);
    if (rc) { free(ps.v); return rc; }
    m1_buf body;
    m1_buf_init(&body);
    m1_buf_puts(&body, "<function=");
    if (name) m1_buf_put(&body, name->s, name->len);
    m1_buf_puts(&body, ">\n");
    for (size_t i = 0; i < ps.n && !rc; ++i) {
        const char *vs; size_t vn;
        rc = as_text(c, ps.v[i].v, &vs, &vn);
        if (rc) break;
        m1_buf_puts(&body, "<parameter=");
        m1_buf_put(&body, ps.v[i].k, ps.v[i].klen);
        m1_buf_puts(&body, ">\n");
        m1_buf_put(&body, vs, vn);
        m1_buf_puts(&body, "\n</parameter>\n");
    }
    m1_buf_puts(&body, "</function>\n");
    if (body.oom) rc = M1_ENOMEM;
    if (!rc) rc = sp(c, segs, TOOL_CALL_O "\n", "tc/open", trainable);
    if (!rc) rc = emit(c, segs, body.p, body.len, false, trainable, "tc/body");
    if (!rc) rc = sp(c, segs, TOOL_CALL_C, "tc/close", trainable);
    m1_buf_free(&body);
    free(ps.v);
    return rc;
}

/* ---- roles --------------------------------------------------------------------------------------------------- */
static int reasoning_to_text(ctx *c, const jv *r, m1_buf *out) {
    if (!r || r->type == JV_NULL) return 0;
    if (is_str(r)) return m1_buf_put(out, r->s, r->len);
    if (r->type == JV_ARRAY) {
        for (size_t i = 0; i < r->n; ++i) {
            const jv *part = r->items[i];
            if (is_str(part)) { TRY(m1_buf_put(out, part->s, part->len)); continue; }
            if (is_obj(part)) {
                const jv *type = get(part, "type");
                if (!type || type->type == JV_NULL || is_str_eq(type, "text")) {
                    const jv *text = get(part, "text");
                    if (!text) continue;
                    if (!is_str(text)) FAIL(c, "reasoning text part is not a string");
                    TRY(m1_buf_put(out, text->s, text->len));
                    continue;
                }
            }
            const char *s; size_t n;
            TRY(as_text(c, part, &s, &n));
            TRY(m1_buf_put(out, s, n));
        }
        return 0;
    }
    const char *s; size_t n;
    TRY(as_text(c, r, &s, &n));
    return m1_buf_put(out, s, n);
}

static int render_system(ctx *c, m1_segs *segs, const jv *m, const jvvec *tools) {
    TRY(sp(c, segs, IM_START "system\n", "sys/role", false));
    size_t before = segs->n;
    TRY(render_content(c, segs, get(m, "content"), "sys/content", false));
    if (tools) {
        bool any = false;
        for (size_t i = before; i < segs->n; ++i) any |= segs->v[i].len > 0;
        if (any) TRY(sp(c, segs, "\n\n", "sys/sep", false));
        TRY(render_tools_block(c, segs, tools));
    }
    return sp(c, segs, IM_END "\n", "sys/role", false);
}

static int render_assistant(ctx *c, m1_segs *segs, const jv *m, bool thinking_off) {
    TRY(sp(c, segs, IM_START "assistant\n", "asst/role", false));
    const jv *content = get(m, "content"), *reasoning = get(m, "reasoning_content"), *tcs = get(m, "tool_calls");
    m1_segs blk = {0};
    int rc = render_content(c, &blk, content, "asst/content", true);
    if (rc) { m1_segs_free(&blk); return rc; }
    for (size_t i = 0; i < blk.n; ++i) {
        m1_seg *s = &blk.v[i];
        if (!s->len) continue;
        if (s->allow_special) break;
        m1_py_strip(s->text, s->len, true, false, &s->text, &s->len);
        if (s->len) break;
    }
    for (size_t i = blk.n; i-- > 0;) {
        m1_seg *s = &blk.v[i];
        if (!s->len) continue;
        if (s->allow_special) break;
        m1_py_strip(s->text, s->len, false, true, &s->text, &s->len);
        if (s->len) break;
    }
    m1_buf rb;
    m1_buf_init(&rb);
    rc = reasoning_to_text(c, reasoning, &rb);
    const char *rt = ""; size_t rn = 0;
    if (!rc) {
        if (rb.oom) rc = M1_ENOMEM;
        else m1_py_strip(rb.p ? rb.p : "", rb.len, true, true, &rt, &rn);
    }
    if (!rc) rc = sp(c, segs, THINK_O, "asst/think", false);
    if (!rc) rc = dt(c, segs, rt, rn, "asst/think", true);
    if (!rc) rc = sp(c, segs, THINK_C, "asst/think", !(thinking_off && !rn));
    m1_buf_free(&rb);
    for (size_t i = 0; i < blk.n && !rc; ++i) rc = segs_push(segs, blk.v[i]);
    m1_segs_free(&blk);
    if (rc) return rc;
    if (truthy(tcs)) {
        if (tcs->type != JV_ARRAY) FAIL(c, "tool_calls must be a JSON array");
        for (size_t i = 0; i < tcs->n; ++i) TRY(tool_call_segments(c, segs, tcs->items[i], true));
    }
    TRY(sp(c, segs, IM_END, "asst/role", true));
    return sp(c, segs, "\n", "asst/role", false);
}

int m1_chat_encode(m1_arena *arena, const jv *messages, const jv *tools, const m1_chat_opts *opts, m1_segs *out,
                   char *err, size_t err_size) {
    ctx cx = {arena, err, err_size};
    ctx *c = &cx;
    memset(out, 0, sizeof *out);
    jvvec msgs = {0}, tools_norm = {0};
    int rc = 0;
    const char *effort;
    if (opts->preserve_thinking > 1 || opts->preserve_thinking < -1 || opts->enable_thinking > 1 || opts->enable_thinking < -1) {
        return m1_err(err, err_size, M1_EINVAL, "invalid tri-state option");
    }
    if ((rc = effective_effort(c, opts->enable_thinking, opts->reasoning_effort, &effort))) return rc;
    if ((rc = normalize_messages(c, messages, opts->preserve_thinking, &msgs))) goto out;
    if ((rc = normalize_tools(c, tools, &tools_norm))) goto out;

    {   /* reasoning-effort system turn, always first: msgs[0] is therefore always the tools target */
        char text[64];
        int tl = snprintf(text, sizeof text, "Reasoning effort is set to %s.", effort);
        jv *m = jv_obj(arena);
        if (!m || jv_obj_set(arena, m, "role", 4, jv_str(arena, "system", 6)) ||
            jv_obj_set(arena, m, "content", 7, jv_str(arena, text, (size_t)tl))) { rc = M1_ENOMEM; goto out; }
        jv **v = realloc(msgs.v, (msgs.n + 1) * sizeof *v);
        if (!v) { rc = M1_ENOMEM; goto out; }
        msgs.v = v;
        memmove(v + 1, v, msgs.n * sizeof *v);
        v[0] = m;
        ++msgs.n;
        msgs.cap = msgs.n;
    }
    for (size_t i = 0; i < msgs.n && !rc; ++i) {
        const jv *m = msgs.v[i];
        const jv *role = get(m, "role");
        if (is_str_eq(role, "system")) {
            rc = render_system(c, out, m, i == 0 && tools_norm.n ? &tools_norm : NULL);
        } else if (is_str_eq(role, "user")) {
            if (!(rc = sp(c, out, IM_START "user\n", "user/role", false)) &&
                !(rc = render_content(c, out, get(m, "content"), "user/content", false)))
                rc = sp(c, out, IM_END "\n", "user/role", false);
        } else if (is_str_eq(role, "assistant")) {
            rc = render_assistant(c, out, m, !strcmp(effort, "off"));
        } else {
            if (!(rc = sp(c, out, IM_START "tool\n", "tool/role", false)) &&
                !(rc = render_content(c, out, get(m, "content"), "tool/content", false)))
                rc = sp(c, out, "\n" IM_END "\n", "tool/role", false);
        }
    }
    if (!rc && opts->add_generation_prompt) {
        rc = sp(c, out, IM_START "assistant\n", "gen", false);
        if (!rc) rc = sp(c, out, THINK_O, "gen", false);
        if (!rc && !strcmp(effort, "off")) rc = sp(c, out, THINK_C, "gen", false);
    }
out:
    free(msgs.v);
    free(tools_norm.v);
    if (rc == M1_ENOMEM) m1_err(err, err_size, rc, "out of memory");
    if (rc) m1_segs_free(out);
    return rc;
}

int m1_chat_render_string(const m1_segs *segs, m1_buf *out) {
    for (size_t i = 0; i < segs->n; ++i) if (m1_buf_put(out, segs->v[i].text, segs->v[i].len)) return M1_ENOMEM;
    return 0;
}

int m1_chat_to_tokens(const m1_tok *tok, const m1_segs *segs, m1_ids *ids, uint8_t **trainable, char *err, size_t err_size) {
    uint8_t *flags = NULL;
    size_t cap = 0;
    for (size_t i = 0; i < segs->n; ++i) {
        const m1_seg *s = &segs->v[i];
        size_t before = ids->n;
        int rc = m1_tok_encode(tok, s->text, s->len, s->allow_special, ids, err, err_size);
        if (rc) { free(flags); return rc; }
        if (ids->n > cap) {
            size_t ncap = cap ? cap : 1024;
            while (ncap < ids->n) ncap *= 2;
            uint8_t *p = realloc(flags, ncap);
            if (!p) { free(flags); return m1_err(err, err_size, M1_ENOMEM, "out of memory"); }
            flags = p;
            cap = ncap;
        }
        memset(flags + before, s->trainable, ids->n - before);
    }
    if (!flags) flags = malloc(1);
    *trainable = flags;
    return 0;
}

int m1_eval_positions(const uint8_t *trainable, size_t n_tokens, size_t **pos, size_t *n) {
    size_t *p = malloc((n_tokens ? n_tokens : 1) * sizeof *p), k = 0;
    if (!p) return M1_ENOMEM;
    for (size_t t = 0; t + 1 < n_tokens; ++t) if (trainable[t + 1]) p[k++] = t;
    *pos = p;
    *n = k;
    return 0;
}

size_t m1_thin_positions(size_t *pos, size_t n, size_t cap) {
    if (n <= cap) return n;
    double step = (double)(n - 1) / (double)(cap - 1);
    for (size_t i = 0; i < cap; ++i) pos[i] = pos[(size_t)nearbyint((double)i * step)];   /* i*step <= n-1: reads precede writes */
    return cap;
}

/* ---- assistant body parser ----------------------------------------------------------------------------------- */
static bool starts(const char *s, size_t n, size_t at, const char *lit) {
    size_t l = strlen(lit);
    return at <= n && n - at >= l && !memcmp(s + at, lit, l);
}

/* regex `\r?\n` at position at (greedy \r first; the two readings cannot both match): bytes consumed or 0. */
static size_t crlf_at(const char *s, size_t n, size_t at) {
    if (at < n && s[at] == '\n') return 1;
    if (at + 1 < n && s[at] == '\r' && s[at + 1] == '\n') return 2;
    return 0;
}

/* _TOOLCALL_RE.fullmatch(S): S = "<tool_call>" + body + "</tool_call>". The suffix pins the end of the lazy body
 * group; the lazy name group takes the earliest '>' + newline whose body start does not pass that end. */
static bool match_tool_call(const char *s, size_t n, size_t *name_a, size_t *name_b, size_t *body_a, size_t *body_b) {
    size_t at = sizeof TOOL_CALL_O - 1;
    if (!starts(s, n, 0, TOOL_CALL_O)) return false;
    size_t k = crlf_at(s, n, at);
    if (!k) return false;
    at += k;
    if (!starts(s, n, at, "<function=")) return false;
    at += 10;
    size_t e;
    static const char SUF_LF[] = "</function>\n" TOOL_CALL_C, SUF_CRLF[] = "</function>\r\n" TOOL_CALL_C;
    if (n >= sizeof SUF_CRLF - 1 && !memcmp(s + n - (sizeof SUF_CRLF - 1), SUF_CRLF, sizeof SUF_CRLF - 1)) e = n - (sizeof SUF_CRLF - 1);
    else if (n >= sizeof SUF_LF - 1 && !memcmp(s + n - (sizeof SUF_LF - 1), SUF_LF, sizeof SUF_LF - 1)) e = n - (sizeof SUF_LF - 1);
    else return false;
    for (size_t p = at; p < e; ++p) {
        if (s[p] != '>') continue;
        size_t nl = crlf_at(s, n, p + 1);
        if (!nl || p + 1 + nl > e) continue;
        *name_a = at; *name_b = p; *body_a = p + 1 + nl; *body_b = e;
        return true;
    }
    return false;
}

static int parse_parameters(m1_arena *a, const char *b, size_t n, jv **out) {
    jv *args = jv_obj(a);
    if (!args) return M1_ENOMEM;
    size_t pos = 0;
    while (pos < n) {
        bool found = false;
        size_t mend = 0, ka = 0, kb = 0, va = 0, vb = 0;
        for (size_t i = pos; i < n && !found; ++i) {
            size_t p = i;
            if (!(i == 0 && starts(b, n, 0, "<parameter="))) {
                size_t nl = crlf_at(b, n, i);
                if (!nl) continue;
                p = i + nl;
                if (!starts(b, n, p, "<parameter=")) continue;
            }
            p += 11;
            size_t kk;
            for (kk = p; kk < n; ++kk) {
                if (b[kk] != '>') continue;
                if (crlf_at(b, n, kk + 1)) break;
            }
            if (kk >= n) continue;
            size_t vs = kk + 1 + crlf_at(b, n, kk + 1);
            for (size_t v = vs; v < n; ++v) {
                size_t nl = crlf_at(b, n, v);
                if (nl && starts(b, n, v + nl, "</parameter>")) {
                    ka = p; kb = kk; va = vs; vb = v;
                    mend = v + nl + 12;
                    found = true;
                    break;
                }
            }
            /* a failed value search fails for every later key end too: no match starts at i */
        }
        if (!found) break;
        jv *val = jv_parse(a, b + va, vb - va, NULL, 0);
        if (!val) val = jv_str(a, b + va, vb - va);
        if (!val || jv_obj_set(a, args, b + ka, kb - ka, val)) return M1_ENOMEM;
        pos = mend;
    }
    *out = args;
    return 0;
}

static int decode_str(const m1_tok *tok, m1_arena *a, const int32_t *ids, size_t n, jv **out) {
    m1_buf b;
    m1_buf_init(&b);
    int rc = m1_tok_decode(tok, ids, n, &b);
    if (!rc) *out = jv_str(a, b.p ? b.p : "", b.len);
    m1_buf_free(&b);
    return rc ? rc : (*out ? 0 : M1_ENOMEM);
}

int m1_parse_assistant_ids(const m1_tok *tok, const int32_t *ids_in, size_t n, m1_buf *out, char *err, size_t err_size) {
    static const char *const NAMES[5] = {THINK_O, THINK_C, TOOL_CALL_O, TOOL_CALL_C, IM_END};
    int32_t ctl[5];
    for (int i = 0; i < 5; ++i) {
        m1_ids one = {0};
        int rc = m1_tok_encode(tok, NAMES[i], strlen(NAMES[i]), true, &one, err, err_size);
        if (rc) { m1_ids_free(&one); return rc; }
        if (one.n != 1) { m1_ids_free(&one); return m1_err(err, err_size, M1_EDATA, "'%s' must encode to one control token ID", NAMES[i]); }
        ctl[i] = one.v[0];
        m1_ids_free(&one);
    }
    for (int i = 0; i < 5; ++i) for (int j = i + 1; j < 5; ++j)
        if (ctl[i] == ctl[j]) return m1_err(err, err_size, M1_EDATA, "protocol control token IDs must be distinct");
    const int32_t THINK_O_ID = ctl[0], THINK_C_ID = ctl[1], TC_O = ctl[2], TC_C = ctl[3], END = ctl[4];
    for (size_t i = 0; i < n; ++i) if (ids_in[i] == END) { n = i; break; }
    m1_arena *a = m1_arena_new();
    if (!a) return m1_err(err, err_size, M1_ENOMEM, "out of memory");
    int rc = 0;
    jv *res = jv_obj(a), *reasoning = NULL, *content = NULL, *calls = jv_arr(a);
    if (!res || !calls) { rc = M1_ENOMEM; goto done; }
    size_t start = 0;
    if (n && ids_in[0] == THINK_O_ID) {
        size_t close = 1;
        while (close < n && ids_in[close] != THINK_C_ID) ++close;
        if (close == n) { rc = m1_err(err, err_size, M1_EDATA, "incomplete assistant block: missing '%s' control ID", THINK_C); goto done; }
        if ((rc = decode_str(tok, a, ids_in + 1, close - 1, &reasoning))) goto done;
        start = close + 1;
    }
    size_t first = start;
    while (first < n && ids_in[first] != TC_O) ++first;
    {
        jv *prefix;
        if ((rc = decode_str(tok, a, ids_in + start, first - start, &prefix))) goto done;
        content = prefix->len ? prefix : jv_null(a);
    }
    size_t pos = first;
    while (pos < n) {
        size_t close = pos + 1;
        while (close < n && ids_in[close] != TC_C) ++close;
        if (close == n) { rc = m1_err(err, err_size, M1_EDATA, "incomplete assistant block: missing '%s' control ID", TOOL_CALL_C); goto done; }
        jv *inner;
        if ((rc = decode_str(tok, a, ids_in + pos + 1, close - pos - 1, &inner))) goto done;
        m1_buf full;
        m1_buf_init(&full);
        m1_buf_puts(&full, TOOL_CALL_O);
        m1_buf_put(&full, inner->s, inner->len);
        m1_buf_puts(&full, TOOL_CALL_C);
        size_t na, nb, ba, bb;
        bool ok = !full.oom && match_tool_call(full.p, full.len, &na, &nb, &ba, &bb);
        if (full.oom) { m1_buf_free(&full); rc = M1_ENOMEM; goto done; }
        if (!ok) { m1_buf_free(&full); rc = m1_err(err, err_size, M1_EDATA, "invalid tool-call function/parameter markup"); goto done; }
        jv *call = jv_obj(a), *args = NULL;
        rc = parse_parameters(a, full.p + ba, bb - ba, &args);
        if (!rc && (!call || jv_obj_set(a, call, "name", 4, jv_str(a, full.p + na, nb - na)) ||
                    jv_obj_set(a, call, "arguments", 9, args) || jv_arr_push(a, calls, call)))
            rc = M1_ENOMEM;
        m1_buf_free(&full);
        if (rc) goto done;
        pos = close + 1;
        while (pos < n && ids_in[pos] != TC_O) ++pos;
    }
    if (jv_obj_set(a, res, "reasoning_content", 17, reasoning ? reasoning : jv_null(a)) ||
        jv_obj_set(a, res, "content", 7, content) || jv_obj_set(a, res, "tool_calls", 10, calls)) { rc = M1_ENOMEM; goto done; }
    rc = jv_dumps(res, out);
done:
    m1_arena_free(a);
    if (rc == M1_ENOMEM) m1_err(err, err_size, rc, "out of memory");
    return rc;
}
