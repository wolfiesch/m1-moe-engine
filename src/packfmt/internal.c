#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE
#include "internal.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { JSON_LIMIT = 16 * 1024 * 1024, JSON_TOKEN_LIMIT = 1 << 20, JSON_DEPTH_LIMIT = 64 };
typedef struct { mj_doc *doc; char *p, *end; int status; } parser;

static void whitespace(parser *p) {
    while (p->p < p->end && strchr(" \t\r\n", *p->p) && *p->p) ++p->p;
}

static bool take(parser *p, char ch) {
    if (p->p == p->end || *p->p != ch) return false;
    ++p->p;
    return true;
}

static int hex_digit(unsigned char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

static bool unicode(parser *p, uint32_t *cp) {
    if (p->end - p->p < 4) return false;
    *cp = 0;
    for (unsigned i = 0; i < 4; ++i) {
        int digit = hex_digit((unsigned char)*p->p++);
        if (digit < 0) return false;
        *cp = (*cp << 4) | (uint32_t)digit;
    }
    return true;
}

static bool string(parser *p, size_t i) {
    char *begin = p->p, *out = begin;
    while (p->p < p->end) {
        unsigned char ch = (unsigned char)*p->p++;
        switch (ch) {
        case '"':
            p->doc->tokens[i].text = begin;
            p->doc->tokens[i].length = (size_t)(out - begin);
            *out = 0;
            return true;
        case '\\': {
            if (p->p == p->end) return false;
            const char esc = *p->p++;
            switch (esc) {
            case '"': case '\\': case '/': *out++ = esc; break;
            case 'b': *out++ = '\b'; break;
            case 'f': *out++ = '\f'; break;
            case 'n': *out++ = '\n'; break;
            case 'r': *out++ = '\r'; break;
            case 't': *out++ = '\t'; break;
            case 'u': {
                uint32_t cp, low;
                if (!unicode(p, &cp) || (cp >= 0xdc00 && cp <= 0xdfff)) return false;
                if (cp >= 0xd800 && cp <= 0xdbff) {
                    if (!take(p, '\\') || !take(p, 'u') || !unicode(p, &low) || low < 0xdc00 || low > 0xdfff)
                        return false;
                    cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
                }
                if (cp <= 0x7f) {
                    *out++ = (char)cp;
                } else {
                    const unsigned n = cp <= 0x7ff ? 2 : cp <= 0xffff ? 3 : 4;
                    for (unsigned j = n - 1; j > 0; --j) {
                        out[j] = (char)(0x80 | (cp & 0x3f));
                        cp >>= 6;
                    }
                    out[0] = (char)((n == 2 ? 0xc0 : n == 3 ? 0xe0 : 0xf0) | cp);
                    out += n;
                }
                break;
            }
            default: return false;
            }
            break;
        }
        default:
            if (ch < 0x20) return false;
            if (ch >= 0x80) {
                const unsigned n = ch >= 0xc2 && ch <= 0xdf ? 1 : ch >= 0xe0 && ch <= 0xef ? 2 :
                                   ch >= 0xf0 && ch <= 0xf4 ? 3 : 0;
                if (!n || (size_t)(p->end - p->p) < n) return false;
                unsigned char first = (unsigned char)*p->p;
                if ((ch == 0xe0 && first < 0xa0) || (ch == 0xed && first >= 0xa0) ||
                    (ch == 0xf0 && first < 0x90) || (ch == 0xf4 && first >= 0x90)) return false;
                *out++ = (char)ch;
                for (unsigned j = 0; j < n; ++j) {
                    unsigned char byte = (unsigned char)*p->p++;
                    if ((byte & 0xc0) != 0x80) return false;
                    *out++ = (char)byte;
                }
            } else {
                *out++ = (char)ch;
            }
        }
    }
    return false;
}

static bool digits(parser *p) {
    const char *begin = p->p;
    while (p->p < p->end && *p->p >= '0' && *p->p <= '9') ++p->p;
    return p->p != begin;
}

static bool literal(parser *p, const char *word, size_t size) {
    if ((size_t)(p->end - p->p) < size || memcmp(p->p, word, size)) return false;
    p->p += size;
    return true;
}

static bool value(parser *p, unsigned depth) {
    mj_doc *d = p->doc;
    whitespace(p);
    if (p->p == p->end || depth > JSON_DEPTH_LIMIT || d->count == JSON_TOKEN_LIMIT) return false;
    if (d->count == d->capacity) {
        size_t cap = d->capacity ? 2 * d->capacity : 128;
        mj_token *tokens = realloc(d->tokens, cap * sizeof(*tokens));
        if (!tokens) { p->status = PACKFMT_NOMEM; return false; }
        d->tokens = tokens;
        d->capacity = cap;
    }
    size_t i = d->count++;
    d->tokens[i] = (mj_token){0};
    enum mj_kind kind;
    if (take(p, '"')) {
        kind = MJ_STRING;
        if (!string(p, i)) return false;
    } else if (*p->p == '{' || *p->p == '[') {
        const bool object = *p->p++ == '{';
        const char end = object ? '}' : ']';
        kind = object ? MJ_OBJECT : MJ_ARRAY;
        whitespace(p);
        if (!take(p, end)) {
            do {
                if (object) {
                    whitespace(p);
                    const size_t key = d->count;
                    if (p->p == p->end || *p->p != '"' || !value(p, depth + 1)) return false;
                    const mj_token *name = &d->tokens[key];
                    if (strlen(name->text) != name->length) return false;
                    for (size_t k = i + 1; k < key; k = d->tokens[k + 1].next) {
                        if (d->tokens[k].length == name->length && !memcmp(d->tokens[k].text, name->text, name->length))
                            return false;
                    }
                    whitespace(p);
                    if (!take(p, ':')) return false;
                }
                if (!value(p, depth + 1)) return false;
                ++d->tokens[i].size;
                whitespace(p);
            } while (take(p, ','));
            if (!take(p, end)) return false;
        }
    } else if (literal(p, "true", 4)) {
        kind = MJ_TRUE;
    } else if (literal(p, "false", 5)) {
        kind = MJ_FALSE;
    } else if (literal(p, "null", 4)) {
        kind = MJ_NULL;
    } else {
        kind = MJ_NUMBER;
        const char *start = p->p;
        take(p, '-');
        if (!take(p, '0') && !digits(p)) return false;
        if (take(p, '.') && !digits(p)) return false;
        if (take(p, 'e') || take(p, 'E')) {
            if (!take(p, '+')) take(p, '-');
            if (!digits(p)) return false;
        }
        d->tokens[i].text = start;
        d->tokens[i].length = (size_t)(p->p - start);
    }
    d->tokens[i].kind = kind;
    d->tokens[i].next = d->count;
    return true;
}

void mj_free(mj_doc *doc) {
    free(doc->tokens);
    free(doc->storage);
    *doc = (mj_doc){0};
}

static int parse_owned(mj_doc *doc, char *text, size_t size) {
    doc->storage = text;
    parser p = {doc, text, text + size, PACKFMT_INVALID};
    if (value(&p, 0)) {
        whitespace(&p);
        if (p.p == p.end) return PACKFMT_OK;
    }
    mj_free(doc);
    return p.status;
}

int mj_parse(mj_doc *doc, const char *text, size_t size) {
    if (size > JSON_LIMIT) return PACKFMT_INVALID;
    char *copy = malloc(size + 1);
    if (!copy) return PACKFMT_NOMEM;
    memcpy(copy, text, size);
    copy[size] = 0;
    return parse_owned(doc, copy, size);
}

int mj_read_at(int dirfd, const char *name, mj_doc *doc) {
    int fd;
    uint64_t size;
    int rc = pf_open_regular(dirfd, name, &fd, &size);
    if (rc) return rc;
    if (size > JSON_LIMIT) { close(fd); return PACKFMT_INVALID; }
    char *text = malloc((size_t)size + 1);
    if (!text) { close(fd); return PACKFMT_NOMEM; }
    rc = pf_pread(fd, text, (size_t)size, 0);
    close(fd);
    if (rc) { free(text); return rc; }
    text[size] = 0;
    return parse_owned(doc, text, (size_t)size);
}

bool mj_is(const mj_token *node, enum mj_kind kind) { return node && node->kind == kind; }

const mj_token *mj_key(const mj_doc *doc, const mj_token *obj, const char *key) {
    if (!mj_is(obj, MJ_OBJECT)) return NULL;
    for (const mj_token *t = obj + 1; t < doc->tokens + obj->next; t = doc->tokens + (t + 1)->next)
        if (!strcmp(t->text, key)) return t + 1;
    return NULL;
}

const mj_token *mj_first(const mj_doc *doc, const mj_token *node) {
    (void)doc;
    return node && node->size ? node + 1 : NULL;
}

const mj_token *mj_next(const mj_doc *doc, const mj_token *node) {
    return node && node->next < doc->count ? doc->tokens + node->next : NULL;
}

bool mj_eq(const mj_token *node, const char *str) {
    return mj_is(node, MJ_STRING) && node->length == strlen(str) && !memcmp(node->text, str, node->length);
}

bool mj_u64(const mj_token *node, uint64_t *out) {
    if (!mj_is(node, MJ_NUMBER)) return false;
    uint64_t v = 0;
    for (size_t i = 0; i < node->length; ++i) {
        unsigned char ch = (unsigned char)node->text[i];
        if (ch < '0' || ch > '9' || v > (UINT64_MAX - (ch - '0')) / 10) return false;
        v = v * 10 + (ch - '0');
    }
    *out = v;
    return true;
}

bool mj_hex(const mj_token *node, unsigned char *out, size_t size) {
    if (!mj_is(node, MJ_STRING) || node->length != 2 * size) return false;
    for (size_t i = 0; i < size; ++i) {
        int hi = hex_digit((unsigned char)node->text[2 * i]), lo = hex_digit((unsigned char)node->text[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = (unsigned char)(16 * hi + lo);
    }
    return true;
}

bool pf_add(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

bool pf_mul(uint64_t a, uint64_t b, uint64_t *out) {
    if (a && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

bool pf_align(uint64_t a, uint64_t alignment, uint64_t *out) {
    const uint64_t rem = a % alignment;
    return pf_add(a, rem ? alignment - rem : 0, out);
}

static const struct { const char *name; uint32_t bytes; } dtypes[] = {
    [Q4_DTYPE_BF16] = {"BF16", 2}, [Q4_DTYPE_F16] = {"F16", 2}, [Q4_DTYPE_F32] = {"F32", 4},
    [Q4_DTYPE_U8] = {"U8", 1}, [Q4_DTYPE_I64] = {"I64", 8}, [Q4_DTYPE_I32] = {"I32", 4},
    [Q4_DTYPE_U32] = {"U32", 4}, [Q4_DTYPE_I16] = {"I16", 2}, [Q4_DTYPE_I8] = {"I8", 1},
    [Q4_DTYPE_BOOL] = {"BOOL", 1}, [Q4_DTYPE_F64] = {"F64", 8},
};

uint32_t pf_dtype(const mj_token *node) {
    for (uint32_t i = 1; i < sizeof(dtypes) / sizeof(*dtypes); ++i)
        if (mj_eq(node, dtypes[i].name)) return i;
    return Q4_DTYPE_INVALID;
}

uint32_t pf_itemsize(uint32_t dtype) {
    return dtype < sizeof(dtypes) / sizeof(*dtypes) ? dtypes[dtype].bytes : 0;
}

bool pf_float_dtype(uint32_t dtype) {
    return dtype == Q4_DTYPE_BF16 || dtype == Q4_DTYPE_F16 || dtype == Q4_DTYPE_F32;
}

bool pf_dense(q4_tensor_view *view, uint32_t dtype, const mj_doc *doc, const mj_token *shape) {
    uint64_t bytes = pf_itemsize(dtype);
    if (!bytes || !mj_is(shape, MJ_ARRAY) || shape->size > Q4_MAX_RANK) return false;
    *view = (q4_tensor_view){.dtype = dtype, .rank = (uint32_t)shape->size};
    const mj_token *dim = mj_first(doc, shape);
    for (uint32_t i = 0; i < view->rank; ++i, dim = mj_next(doc, dim))
        if (!mj_u64(dim, &view->shape[i])) return false;
    for (uint32_t i = view->rank; i-- > 0;) {
        view->strides[i] = bytes;
        if (!pf_mul(bytes, view->shape[i], &bytes)) return false;
    }
    view->range.bytes = bytes;
    return true;
}

int pf_open_regular(int dirfd, const char *name, int *fd, uint64_t *size) {
    *fd = openat(dirfd, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (*fd < 0) return PACKFMT_IO;
    struct stat st;
    int rc = fstat(*fd, &st) ? PACKFMT_IO : !S_ISREG(st.st_mode) || st.st_size < 0 ? PACKFMT_INVALID : PACKFMT_OK;
    if (rc) { close(*fd); *fd = -1; return rc; }
    *size = (uint64_t)st.st_size;
    return PACKFMT_OK;
}

int pf_pread(int fd, void *buf, size_t bytes, uint64_t offset) {
    if (offset > INT64_MAX || bytes > INT64_MAX - offset) return PACKFMT_INVALID;
    char *write_at = buf;
    while (bytes) {
        ssize_t got = pread(fd, write_at, bytes, (off_t)offset);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return got == 0 ? PACKFMT_INVALID : PACKFMT_IO;
        write_at += got;
        bytes -= (size_t)got;
        offset += (uint64_t)got;
    }
    return PACKFMT_OK;
}

int pf_error(char *dst, size_t size, int code, const char *fmt, ...) {
    if (dst && size) {
        va_list args;
        va_start(args, fmt);
        vsnprintf(dst, size, fmt, args);
        va_end(args);
    }
    return code;
}
