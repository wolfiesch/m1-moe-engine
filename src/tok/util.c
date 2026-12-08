#include "util.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int m1_err(char *err, size_t err_size, int code, const char *fmt, ...) {
    if (err && err_size) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, err_size, fmt, ap);
        va_end(ap);
    }
    return code;
}

typedef struct arena_block { struct arena_block *next; size_t used, cap; } arena_block;
struct m1_arena { arena_block *head; };

m1_arena *m1_arena_new(void) { return calloc(1, sizeof(m1_arena)); }

void *m1_arena_alloc(m1_arena *a, size_t bytes) {
    bytes = (bytes + 15u) & ~(size_t)15u;
    if (!bytes) bytes = 16;
    arena_block *b = a->head;
    const size_t header = (sizeof(arena_block) + 15u) & ~(size_t)15u;
    if (!b || b->cap - b->used < bytes) {
        size_t cap = bytes > (64u << 10) ? bytes : (64u << 10);
        arena_block *n = calloc(1, header + cap);
        if (!n) return NULL;
        n->cap = cap;
        n->next = a->head;
        a->head = n;
        b = n;
    }
    void *p = (char *)b + header + b->used;
    b->used += bytes;
    return p;
}

char *m1_arena_strndup(m1_arena *a, const char *s, size_t n) {
    char *p = m1_arena_alloc(a, n + 1);
    if (!p) return NULL;
    memcpy(p, s, n);
    p[n] = 0;
    return p;
}

void m1_arena_free(m1_arena *a) {
    if (!a) return;
    for (arena_block *b = a->head, *next; b; b = next) { next = b->next; free(b); }
    free(a);
}

void m1_buf_init(m1_buf *b) { memset(b, 0, sizeof *b); }
void m1_buf_free(m1_buf *b) { free(b->p); memset(b, 0, sizeof *b); }

static int buf_reserve(m1_buf *b, size_t extra) {
    if (b->oom) return M1_ENOMEM;
    if (extra > SIZE_MAX - b->len - 1) { b->oom = 1; return M1_ENOMEM; }
    size_t need = b->len + extra + 1;
    if (need <= b->cap) return 0;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < need) {
        if (cap > SIZE_MAX / 2) { b->oom = 1; return M1_ENOMEM; }
        cap *= 2;
    }
    char *p = realloc(b->p, cap);
    if (!p) { b->oom = 1; return M1_ENOMEM; }
    b->p = p;
    b->cap = cap;
    return 0;
}

int m1_buf_put(m1_buf *b, const void *data, size_t n) {
    if (buf_reserve(b, n)) return M1_ENOMEM;
    if (n) memcpy(b->p + b->len, data, n);
    b->len += n;
    b->p[b->len] = 0;
    return 0;
}
int m1_buf_putc(m1_buf *b, char c) { return m1_buf_put(b, &c, 1); }
int m1_buf_puts(m1_buf *b, const char *s) { return m1_buf_put(b, s, strlen(s)); }

int m1_buf_printf(m1_buf *b, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) { va_end(ap2); return M1_EINVAL; }
    if (buf_reserve(b, (size_t)n)) { va_end(ap2); return M1_ENOMEM; }
    vsnprintf(b->p + b->len, (size_t)n + 1, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)n;
    return 0;
}

char *m1_buf_take(m1_buf *b) {
    if (b->oom) { m1_buf_free(b); return NULL; }
    if (!b->p && buf_reserve(b, 0)) { m1_buf_free(b); return NULL; }
    b->p[b->len] = 0;
    char *p = b->p;
    memset(b, 0, sizeof *b);
    return p;
}

int m1_read_file(const char *path, char **data, size_t *len, char *err, size_t err_size) {
    *data = NULL;
    *len = 0;
    FILE *f = fopen(path, "rb");
    if (!f) return m1_err(err, err_size, errno ? errno : M1_EIO, "%s: %s", path, strerror(errno));
    size_t cap = 1u << 16, n = 0;
    char *p = malloc(cap + 1);
    if (!p) { fclose(f); return m1_err(err, err_size, M1_ENOMEM, "%s: out of memory", path); }
    for (;;) {
        if (n == cap) {
            char *q = realloc(p, cap * 2 + 1);
            if (!q) { free(p); fclose(f); return m1_err(err, err_size, M1_ENOMEM, "%s: out of memory", path); }
            p = q;
            cap *= 2;
        }
        size_t got = fread(p + n, 1, cap - n, f);
        n += got;
        if (got == 0) break;
    }
    int bad = ferror(f);
    fclose(f);
    if (bad) { free(p); return m1_err(err, err_size, M1_EIO, "%s: read error", path); }
    p[n] = 0;
    *data = p;
    *len = n;
    return 0;
}
