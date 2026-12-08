#ifndef M1MOE_TOK_UTF8_H
#define M1MOE_TOK_UTF8_H

#include "util.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Strict UTF-8 (no overlongs, no >U+10FFFF). allow_surrogates additionally accepts encoded lone surrogates
 * (WTF-8), which JSON "\ud800" escapes produce, exactly as a Python str can hold them. */
bool m1_utf8_valid(const char *s, size_t n, bool allow_surrogates);
/* Decode the code point at s[0..n) (must be valid, n >= 1); returns its byte length. */
size_t m1_utf8_next(const unsigned char *s, size_t n, uint32_t *cp);
size_t m1_utf8_put(uint32_t cp, char out[4]);     /* surrogates encode as 3 bytes */
/* Python bytes.decode('utf-8', errors='replace'): one U+FFFD per maximal invalid subpart. */
int m1_utf8_decode_replace(const void *bytes, size_t n, m1_buf *out);
/* What tiktoken does with Python lone surrogates before encoding: each becomes U+FFFD. Returns NULL (no allocation)
 * when the text has none, otherwise a malloc'd copy (length in *out_len); *oom set on allocation failure. */
char *m1_utf8_scrub_surrogates(const char *s, size_t n, size_t *out_len, bool *oom);
/* str.isspace(): the set str.strip()/lstrip()/rstrip() trim. */
bool m1_py_isspace(uint32_t cp);
/* Python str.lstrip()/rstrip() over a WTF-8 buffer; returns the trimmed window. */
void m1_py_strip(const char *s, size_t n, bool left, bool right, const char **out, size_t *out_n);

#ifdef __cplusplus
}
#endif
#endif
