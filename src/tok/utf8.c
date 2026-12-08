#include "utf8.h"

#include <stdlib.h>
#include <string.h>

size_t m1_utf8_next(const unsigned char *s, size_t n, uint32_t *cp) {
    unsigned c = s[0];
    if (c < 0x80) { *cp = c; return 1; }
    if (c < 0xE0 && n >= 2) { *cp = (c & 0x1Fu) << 6 | (s[1] & 0x3Fu); return 2; }
    if (c < 0xF0 && n >= 3) { *cp = (c & 0x0Fu) << 12 | (s[1] & 0x3Fu) << 6 | (s[2] & 0x3Fu); return 3; }
    if (n >= 4) { *cp = (c & 0x07u) << 18 | (s[1] & 0x3Fu) << 12 | (s[2] & 0x3Fu) << 6 | (s[3] & 0x3Fu); return 4; }
    *cp = 0xFFFD;
    return 1;
}

size_t m1_utf8_put(uint32_t cp, char out[4]) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) { out[0] = (char)(0xC0 | cp >> 6); out[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | cp >> 12); out[1] = (char)(0x80 | (cp >> 6 & 0x3F)); out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | cp >> 18); out[1] = (char)(0x80 | (cp >> 12 & 0x3F));
    out[2] = (char)(0x80 | (cp >> 6 & 0x3F)); out[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

/* Length of the maximal well-formed prefix of the sequence starting at s (Unicode Table 3-7 ranges), or 0 when the
 * first byte cannot start a sequence. *complete says whether the whole sequence is valid. surrogates: accept ED A0..BF. */
static size_t scan(const unsigned char *s, size_t n, bool surrogates, bool *complete) {
    unsigned c = s[0];
    size_t need;
    unsigned lo = 0x80, hi = 0xBF;
    *complete = false;
    if (c < 0x80) { *complete = true; return 1; }
    if (c >= 0xC2 && c <= 0xDF) need = 2;
    else if (c >= 0xE0 && c <= 0xEF) {
        need = 3;
        if (c == 0xE0) lo = 0xA0;
        else if (c == 0xED && !surrogates) hi = 0x9F;
    } else if (c >= 0xF0 && c <= 0xF4) {
        need = 4;
        if (c == 0xF0) lo = 0x90;
        else if (c == 0xF4) hi = 0x8F;
    } else return 0;
    size_t i = 1;
    for (; i < need; ++i) {
        if (i >= n) return i;
        unsigned b = s[i];
        if (b < lo || b > hi) return i;
        lo = 0x80; hi = 0xBF;
    }
    *complete = true;
    return need;
}

bool m1_utf8_valid(const char *s, size_t n, bool allow_surrogates) {
    const unsigned char *p = (const unsigned char *)s;
    for (size_t i = 0; i < n;) {
        if (p[i] < 0x80) { ++i; continue; }
        bool ok;
        size_t len = scan(p + i, n - i, allow_surrogates, &ok);
        if (!ok) return false;
        i += len;
    }
    return true;
}

int m1_utf8_decode_replace(const void *bytes, size_t n, m1_buf *out) {
    const unsigned char *p = bytes;
    static const char repl[3] = {(char)0xEF, (char)0xBF, (char)0xBD};
    size_t i = 0;
    while (i < n) {
        if (p[i] < 0x80) {
            size_t j = i + 1;
            while (j < n && p[j] < 0x80) ++j;
            if (m1_buf_put(out, p + i, j - i)) return M1_ENOMEM;
            i = j;
            continue;
        }
        bool ok;
        size_t len = scan(p + i, n - i, false, &ok);
        if (ok) { if (m1_buf_put(out, p + i, len)) return M1_ENOMEM; i += len; }
        else { if (m1_buf_put(out, repl, 3)) return M1_ENOMEM; i += len ? len : 1; }
    }
    return 0;
}

char *m1_utf8_scrub_surrogates(const char *s, size_t n, size_t *out_len, bool *oom) {
    *oom = false;
    const unsigned char *p = (const unsigned char *)s;
    size_t first = n;
    for (size_t i = 0; i + 2 < n; ++i)
        if (p[i] == 0xED && p[i + 1] >= 0xA0) { first = i; break; }
    if (first == n) return NULL;
    /* A byte 0xED followed by >=0xA0 can only be a surrogate in valid WTF-8 (never a continuation byte). */
    char *copy = malloc(n + 1);
    if (!copy) { *oom = true; return NULL; }
    size_t o = 0;
    for (size_t i = 0; i < n;) {
        if (i + 2 < n + 0 && p[i] == 0xED && p[i + 1] >= 0xA0) {
            copy[o++] = (char)0xEF; copy[o++] = (char)0xBF; copy[o++] = (char)0xBD;
            i += 3;
        } else copy[o++] = s[i++];
    }
    copy[o] = 0;
    *out_len = o;
    return copy;
}

bool m1_py_isspace(uint32_t c) {
    return (c >= 9 && c <= 13) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

void m1_py_strip(const char *s, size_t n, bool left, bool right, const char **out, size_t *out_n) {
    const unsigned char *p = (const unsigned char *)s;
    size_t a = 0, b = n;
    if (left) {
        while (a < b) {
            uint32_t cp;
            size_t l = m1_utf8_next(p + a, b - a, &cp);
            if (!m1_py_isspace(cp)) break;
            a += l;
        }
    }
    if (right) {
        while (b > a) {
            size_t k = b - 1;
            while (k > a && (p[k] & 0xC0) == 0x80) --k;
            uint32_t cp;
            m1_utf8_next(p + k, b - k, &cp);
            if (!m1_py_isspace(cp)) break;
            b = k;
        }
    }
    *out = s + a;
    *out_n = b - a;
}
