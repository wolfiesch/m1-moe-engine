#ifndef M1MOE_TOK_SHA256_H
#define M1MOE_TOK_SHA256_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { uint32_t h[8]; uint64_t bits; uint8_t buf[64]; size_t n; } m1_sha256;
void m1_sha256_init(m1_sha256 *c);
void m1_sha256_update(m1_sha256 *c, const void *data, size_t n);
void m1_sha256_final(m1_sha256 *c, uint8_t out[32]);
void m1_sha256_hex(const void *data, size_t n, char out[65]);   /* lowercase hex, NUL terminated */

#ifdef __cplusplus
}
#endif
#endif
