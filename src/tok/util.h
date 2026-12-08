#ifndef M1MOE_TOK_UTIL_H
#define M1MOE_TOK_UTIL_H

/* Small shared helpers for the tokenizer/chat/golden modules: error text,
 * a bump arena and a growable byte buffer. Plain C11, no Metal. */
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Every fallible function returns 0 or a nonzero M1_E* / errno-style code and,
 * when err != NULL, writes a one-line message to err[0..err_size). */
enum { M1_OK = 0, M1_ENOMEM = 12, M1_EINVAL = 22, M1_EIO = 5, M1_EDATA = 1000, M1_EUNSUPPORTED = 1001 };

int m1_err(char *err, size_t err_size, int code, const char *fmt, ...) __attribute__((format(printf, 4, 5)));

typedef struct m1_arena m1_arena;
m1_arena *m1_arena_new(void);
void *m1_arena_alloc(m1_arena *a, size_t bytes);               /* 16-byte aligned, zeroed; NULL on OOM */
char *m1_arena_strndup(m1_arena *a, const char *s, size_t n);   /* NUL terminated */
void m1_arena_free(m1_arena *a);

typedef struct { char *p; size_t len, cap; int oom; } m1_buf;
void m1_buf_init(m1_buf *b);
void m1_buf_free(m1_buf *b);
int m1_buf_put(m1_buf *b, const void *data, size_t n);
int m1_buf_putc(m1_buf *b, char c);
int m1_buf_puts(m1_buf *b, const char *s);
int m1_buf_printf(m1_buf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
char *m1_buf_take(m1_buf *b);       /* NUL-terminated; caller frees; b reset */

/* Whole-file read into malloc'd memory (NUL appended, not counted in *len). */
int m1_read_file(const char *path, char **data, size_t *len, char *err, size_t err_size);

#ifdef __cplusplus
}
#endif
#endif
