#include "json.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "utf8.h"

enum { MAX_DEPTH = 900 };

typedef struct {
    m1_arena *a;
    const char *s;
    size_t n, i;
    char *err;
    size_t err_size;
    int rc;
} parser;

static int fail(parser *p, int code, const char *what, size_t at) {
    if (!p->rc) {
        p->rc = code;
        m1_err(p->err, p->err_size, code, "json: %s at byte %zu", what, at);
    }
    return p->rc;
}

static void skip_ws(parser *p) {
    while (p->i < p->n && (p->s[p->i] == ' ' || p->s[p->i] == '\t' || p->s[p->i] == '\n' || p->s[p->i] == '\r')) ++p->i;
}

static jv *new_val(parser *p, jv_type t) {
    jv *v = m1_arena_alloc(p->a, sizeof(jv));
    if (!v) { fail(p, M1_ENOMEM, "out of memory", p->i); return NULL; }
    v->type = t;
    return v;
}

static int hex4(const char *s, size_t avail, uint32_t *out) {
    if (avail < 4) return 0;
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
        char c = s[k];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        else return 0;
    }
    *out = v;
    return 1;
}

/* Parses a string whose opening quote is at p->i; returns arena bytes (NUL terminated). */
static char *parse_string(parser *p, size_t *out_len) {
    size_t start = p->i;
    ++p->i;
    m1_buf b;
    m1_buf_init(&b);
    for (;;) {
        if (p->i >= p->n) { fail(p, M1_EDATA, "unterminated string", start); goto bad; }
        unsigned char c = (unsigned char)p->s[p->i];
        if (c == '"') { ++p->i; break; }
        if (c < 0x20) { fail(p, M1_EDATA, "invalid control character in string", p->i); goto bad; }
        if (c != '\\') {
            size_t j = p->i + 1;
            while (j < p->n && (unsigned char)p->s[j] >= 0x20 && p->s[j] != '"' && p->s[j] != '\\') ++j;
            if (m1_buf_put(&b, p->s + p->i, j - p->i)) { fail(p, M1_ENOMEM, "out of memory", p->i); goto bad; }
            p->i = j;
            continue;
        }
        if (p->i + 1 >= p->n) { fail(p, M1_EDATA, "unterminated escape", p->i); goto bad; }
        char e = p->s[p->i + 1];
        char lit = 0;
        switch (e) {
        case '"': lit = '"'; break;
        case '\\': lit = '\\'; break;
        case '/': lit = '/'; break;
        case 'b': lit = '\b'; break;
        case 'f': lit = '\f'; break;
        case 'n': lit = '\n'; break;
        case 'r': lit = '\r'; break;
        case 't': lit = '\t'; break;
        case 'u': break;
        default: fail(p, M1_EDATA, "invalid escape", p->i); goto bad;
        }
        if (e != 'u') { m1_buf_putc(&b, lit); p->i += 2; continue; }
        uint32_t cp;
        if (!hex4(p->s + p->i + 2, p->n - p->i - 2, &cp)) { fail(p, M1_EDATA, "invalid \\uXXXX escape", p->i); goto bad; }
        p->i += 6;
        if (cp >= 0xD800 && cp <= 0xDBFF && p->i + 1 < p->n && p->s[p->i] == '\\' && p->s[p->i + 1] == 'u') {
            uint32_t lo;
            if (!hex4(p->s + p->i + 2, p->n - p->i - 2, &lo)) { fail(p, M1_EDATA, "invalid \\uXXXX escape", p->i); goto bad; }
            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                p->i += 6;
            }
        }
        char u8[4];
        size_t l = m1_utf8_put(cp, u8);
        m1_buf_put(&b, u8, l);
    }
    if (b.oom) { fail(p, M1_ENOMEM, "out of memory", p->i); goto bad; }
    char *r = m1_arena_strndup(p->a, b.p ? b.p : "", b.len);
    *out_len = b.len;
    m1_buf_free(&b);
    if (!r) fail(p, M1_ENOMEM, "out of memory", p->i);
    return r;
bad:
    m1_buf_free(&b);
    return NULL;
}

static int grow(m1_arena *a, jv *v, bool object) {
    if (v->n < v->cap) return 0;
    size_t cap = v->cap ? v->cap * 2 : 4;
    jv **items = m1_arena_alloc(a, cap * sizeof *items);
    if (!items) return M1_ENOMEM;
    if (v->n) memcpy(items, v->items, v->n * sizeof *items);
    v->items = items;
    if (object) {
        const char **keys = m1_arena_alloc(a, cap * sizeof *keys);
        size_t *lens = m1_arena_alloc(a, cap * sizeof *lens);
        if (!keys || !lens) return M1_ENOMEM;
        if (v->n) { memcpy(keys, v->keys, v->n * sizeof *keys); memcpy(lens, v->key_lens, v->n * sizeof *lens); }
        v->keys = keys;
        v->key_lens = lens;
    }
    v->cap = cap;
    return 0;
}

size_t jv_find(const jv *o, const char *key, size_t key_len) {
    if (!o || o->type != JV_OBJECT) return (size_t)-1;
    for (size_t i = 0; i < o->n; ++i)
        if (o->key_lens[i] == key_len && !memcmp(o->keys[i], key, key_len)) return i;
    return (size_t)-1;
}

const jv *jv_get(const jv *o, const char *key) {
    size_t i = jv_find(o, key, strlen(key));
    return i == (size_t)-1 ? NULL : o->items[i];
}

int jv_arr_push(m1_arena *a, jv *arr, jv *item) {
    if (grow(a, arr, false)) return M1_ENOMEM;
    arr->items[arr->n++] = item;
    return 0;
}

int jv_obj_set(m1_arena *a, jv *o, const char *key, size_t key_len, jv *value) {
    size_t at = jv_find(o, key, key_len);
    if (at != (size_t)-1) { o->items[at] = value; return 0; }
    if (grow(a, o, true)) return M1_ENOMEM;
    char *k = m1_arena_strndup(a, key, key_len);
    if (!k) return M1_ENOMEM;
    o->keys[o->n] = k;
    o->key_lens[o->n] = key_len;
    o->items[o->n++] = value;
    return 0;
}

static jv *make(m1_arena *a, jv_type t) {
    jv *v = m1_arena_alloc(a, sizeof(jv));
    if (v) v->type = t;
    return v;
}
jv *jv_null(m1_arena *a) { return make(a, JV_NULL); }
jv *jv_bool(m1_arena *a, bool b) { jv *v = make(a, JV_BOOL); if (v) v->b = b; return v; }
jv *jv_int(m1_arena *a, long long x) {
    char t[32];
    int n = snprintf(t, sizeof t, "%lld", x);
    jv *v = make(a, JV_INT);
    if (v) { v->s = m1_arena_strndup(a, t, (size_t)n); v->len = (size_t)n; if (!v->s) return NULL; }
    return v;
}
jv *jv_str(m1_arena *a, const char *s, size_t n) {
    jv *v = make(a, JV_STRING);
    if (!v) return NULL;
    v->s = m1_arena_strndup(a, s, n);
    v->len = n;
    return v->s ? v : NULL;
}
jv *jv_arr(m1_arena *a) { return make(a, JV_ARRAY); }
jv *jv_obj(m1_arena *a) { return make(a, JV_OBJECT); }

static jv *parse_value(parser *p, int depth);

static jv *parse_number(parser *p) {
    size_t s = p->i, i = s;
    const char *t = p->s;
    if (i < p->n && t[i] == '-') ++i;
    if (i >= p->n || t[i] < '0' || t[i] > '9') { fail(p, M1_EDATA, "expecting value", s); return NULL; }
    if (t[i] == '0') ++i;
    else while (i < p->n && t[i] >= '0' && t[i] <= '9') ++i;
    size_t int_end = i;
    bool is_float = false;
    if (i + 1 < p->n && t[i] == '.' && t[i + 1] >= '0' && t[i + 1] <= '9') {
        i += 2;
        while (i < p->n && t[i] >= '0' && t[i] <= '9') ++i;
        is_float = true;
    }
    if (i < p->n && (t[i] == 'e' || t[i] == 'E')) {
        size_t j = i + 1;
        if (j < p->n && (t[j] == '+' || t[j] == '-')) ++j;
        if (j < p->n && t[j] >= '0' && t[j] <= '9') {
            while (j < p->n && t[j] >= '0' && t[j] <= '9') ++j;
            i = j;
            is_float = true;
        }
    }
    p->i = i;
    if (!is_float) {
        jv *v = new_val(p, JV_INT);
        if (!v) return NULL;
        const char *digits = t + s;
        size_t len = int_end - s;
        if (len == 2 && digits[0] == '-' && digits[1] == '0') { digits = "0"; len = 1; }   /* int("-0") == 0 */
        v->s = m1_arena_strndup(p->a, digits, len);
        v->len = len;
        if (!v->s) { fail(p, M1_ENOMEM, "out of memory", s); return NULL; }
        return v;
    }
    char tmp[512];
    size_t len = i - s;
    char *buf = len < sizeof tmp ? tmp : malloc(len + 1);
    if (!buf) { fail(p, M1_ENOMEM, "out of memory", s); return NULL; }
    memcpy(buf, t + s, len);
    buf[len] = 0;
    jv *v = new_val(p, JV_FLOAT);
    if (v) v->f = strtod(buf, NULL);
    if (buf != tmp) free(buf);
    return v;
}

static bool lit(parser *p, const char *word) {
    size_t l = strlen(word);
    if (p->n - p->i >= l && !memcmp(p->s + p->i, word, l)) { p->i += l; return true; }
    return false;
}

static jv *parse_value(parser *p, int depth) {
    if (depth > MAX_DEPTH) { fail(p, M1_EDATA, "maximum nesting depth exceeded", p->i); return NULL; }
    if (p->i >= p->n) { fail(p, M1_EDATA, "expecting value", p->i); return NULL; }
    char c = p->s[p->i];
    if (c == '"') {
        size_t l;
        char *s = parse_string(p, &l);
        if (!s) return NULL;
        jv *v = new_val(p, JV_STRING);
        if (v) { v->s = s; v->len = l; }
        return v;
    }
    if (c == '{') {
        jv *o = new_val(p, JV_OBJECT);
        if (!o) return NULL;
        ++p->i;
        skip_ws(p);
        if (p->i < p->n && p->s[p->i] == '}') { ++p->i; return o; }
        for (;;) {
            skip_ws(p);
            if (p->i >= p->n || p->s[p->i] != '"') {
                fail(p, M1_EDATA, "expecting property name enclosed in double quotes", p->i);
                return NULL;
            }
            size_t kl;
            char *k = parse_string(p, &kl);
            if (!k) return NULL;
            skip_ws(p);
            if (p->i >= p->n || p->s[p->i] != ':') { fail(p, M1_EDATA, "expecting ':' delimiter", p->i); return NULL; }
            ++p->i;
            skip_ws(p);
            jv *val = parse_value(p, depth + 1);
            if (!val) return NULL;
            if (jv_obj_set(p->a, o, k, kl, val)) { fail(p, M1_ENOMEM, "out of memory", p->i); return NULL; }
            skip_ws(p);
            if (p->i < p->n && p->s[p->i] == ',') { ++p->i; continue; }
            if (p->i < p->n && p->s[p->i] == '}') { ++p->i; return o; }
            fail(p, M1_EDATA, "expecting ',' delimiter", p->i);
            return NULL;
        }
    }
    if (c == '[') {
        jv *arr = new_val(p, JV_ARRAY);
        if (!arr) return NULL;
        ++p->i;
        skip_ws(p);
        if (p->i < p->n && p->s[p->i] == ']') { ++p->i; return arr; }
        for (;;) {
            skip_ws(p);
            jv *item = parse_value(p, depth + 1);
            if (!item) return NULL;
            if (jv_arr_push(p->a, arr, item)) { fail(p, M1_ENOMEM, "out of memory", p->i); return NULL; }
            skip_ws(p);
            if (p->i < p->n && p->s[p->i] == ',') { ++p->i; continue; }
            if (p->i < p->n && p->s[p->i] == ']') { ++p->i; return arr; }
            fail(p, M1_EDATA, "expecting ',' delimiter", p->i);
            return NULL;
        }
    }
    if (lit(p, "null")) return new_val(p, JV_NULL);
    if (lit(p, "true")) { jv *v = new_val(p, JV_BOOL); if (v) v->b = true; return v; }
    if (lit(p, "false")) return new_val(p, JV_BOOL);
    if (lit(p, "NaN")) { jv *v = new_val(p, JV_FLOAT); if (v) v->f = NAN; return v; }
    if (lit(p, "Infinity")) { jv *v = new_val(p, JV_FLOAT); if (v) v->f = INFINITY; return v; }
    if (lit(p, "-Infinity")) { jv *v = new_val(p, JV_FLOAT); if (v) v->f = -INFINITY; return v; }
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number(p);
    fail(p, M1_EDATA, "expecting value", p->i);
    return NULL;
}

jv *jv_parse(m1_arena *a, const char *text, size_t len, char *err, size_t err_size) {
    if (!m1_utf8_valid(text, len, false)) {
        m1_err(err, err_size, M1_EDATA, "json: input is not valid UTF-8");
        return NULL;
    }
    parser p = {.a = a, .s = text, .n = len, .err = err, .err_size = err_size};
    skip_ws(&p);
    jv *v = parse_value(&p, 0);
    if (!v) return NULL;
    skip_ws(&p);
    if (p.i != p.n) { fail(&p, M1_EDATA, "extra data", p.i); return NULL; }
    return v;
}

/* ---- dumps ------------------------------------------------------------------------------------------------- */
int jv_dump_string(m1_buf *out, const char *s, size_t n) {
    int rc = m1_buf_putc(out, '"');
    size_t run = 0;
    for (size_t i = 0; i <= n && !rc; ++i) {
        unsigned char c = i < n ? (unsigned char)s[i] : 0;
        /* a lone surrogate travels through the encoder as its 3-byte (CESU-style) form, which is not valid UTF-8;
         * emit it as \udXXX so the output stays well-formed JSON and round-trips to the same code unit */
        bool sur = c == 0xED && i + 2 < n && ((unsigned char)s[i + 1] & 0xE0) == 0xA0 && ((unsigned char)s[i + 2] & 0xC0) == 0x80;
        bool esc = i < n && (c < 0x20 || c == '"' || c == '\\' || sur);
        if (i < n && !esc) continue;
        if (i > run) rc = m1_buf_put(out, s + run, i - run);
        run = i + 1;
        if (i == n) break;
        if (sur) {
            unsigned cu = 0xD000u | (((unsigned)s[i + 1] & 0x3Fu) << 6) | ((unsigned)s[i + 2] & 0x3Fu);
            rc |= m1_buf_printf(out, "\\u%04x", cu);
            i += 2;
            run = i + 1;
            continue;
        }
        switch (c) {
        case '"': rc |= m1_buf_puts(out, "\\\""); break;
        case '\\': rc |= m1_buf_puts(out, "\\\\"); break;
        case '\b': rc |= m1_buf_puts(out, "\\b"); break;
        case '\f': rc |= m1_buf_puts(out, "\\f"); break;
        case '\n': rc |= m1_buf_puts(out, "\\n"); break;
        case '\r': rc |= m1_buf_puts(out, "\\r"); break;
        case '\t': rc |= m1_buf_puts(out, "\\t"); break;
        default: rc |= m1_buf_printf(out, "\\u%04x", c); break;
        }
    }
    return rc | m1_buf_putc(out, '"');
}

int jv_float_repr(double v, char out[40]) {
    if (isnan(v)) { strcpy(out, "NaN"); return 0; }
    if (isinf(v)) { strcpy(out, v < 0 ? "-Infinity" : "Infinity"); return 0; }
    if (v == 0) { strcpy(out, signbit(v) ? "-0.0" : "0.0"); return 0; }
    char e[48];
    int prec;
    for (prec = 1; prec <= 17; ++prec) {
        snprintf(e, sizeof e, "%.*e", prec - 1, v);
        if (strtod(e, NULL) == v) break;
    }
    /* e = [-]d[.ddd]e[+-]XX */
    char digits[24];
    int nd = 0, neg = 0;
    const char *q = e;
    if (*q == '-') { neg = 1; ++q; }
    for (; *q && *q != 'e'; ++q) if (*q != '.') digits[nd++] = *q;
    int exp10 = atoi(q + 1);
    while (nd > 1 && digits[nd - 1] == '0') --nd;
    int decpt = exp10 + 1;
    char *o = out;
    if (neg) *o++ = '-';
    if (decpt <= -4 || decpt > 16) {
        *o++ = digits[0];
        if (nd > 1) { *o++ = '.'; memcpy(o, digits + 1, (size_t)nd - 1); o += nd - 1; }
        o += sprintf(o, "e%c%02d", exp10 < 0 ? '-' : '+', exp10 < 0 ? -exp10 : exp10);
    } else if (decpt <= 0) {
        *o++ = '0'; *o++ = '.';
        for (int k = 0; k < -decpt; ++k) *o++ = '0';
        memcpy(o, digits, (size_t)nd); o += nd;
    } else if (decpt >= nd) {
        memcpy(o, digits, (size_t)nd); o += nd;
        for (int k = nd; k < decpt; ++k) *o++ = '0';
        *o++ = '.'; *o++ = '0';
    } else {
        memcpy(o, digits, (size_t)decpt); o += decpt;
        *o++ = '.';
        memcpy(o, digits + decpt, (size_t)(nd - decpt)); o += nd - decpt;
    }
    *o = 0;
    return 0;
}

int jv_dumps(const jv *v, m1_buf *out) {
    int rc = 0;
    switch (v->type) {
    case JV_NULL: return m1_buf_puts(out, "null");
    case JV_BOOL: return m1_buf_puts(out, v->b ? "true" : "false");
    case JV_INT: return m1_buf_put(out, v->s, v->len);
    case JV_FLOAT: { char t[40]; jv_float_repr(v->f, t); return m1_buf_puts(out, t); }
    case JV_STRING: return jv_dump_string(out, v->s, v->len);
    case JV_ARRAY:
        rc = m1_buf_putc(out, '[');
        for (size_t i = 0; i < v->n && !rc; ++i) {
            if (i) rc = m1_buf_puts(out, ", ");
            rc |= jv_dumps(v->items[i], out);
        }
        return rc | m1_buf_putc(out, ']');
    case JV_OBJECT:
        rc = m1_buf_putc(out, '{');
        for (size_t i = 0; i < v->n && !rc; ++i) {
            if (i) rc = m1_buf_puts(out, ", ");
            rc |= jv_dump_string(out, v->keys[i], v->key_lens[i]);
            rc |= m1_buf_puts(out, ": ");
            rc |= jv_dumps(v->items[i], out);
        }
        return rc | m1_buf_putc(out, '}');
    }
    return M1_EINVAL;
}
