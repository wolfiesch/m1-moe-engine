#ifndef M1MOE_TOK_BPE_H
#define M1MOE_TOK_BPE_H

/* Exact C port of the Qwen4 tiktoken tokenizer: tiktoken.model ranks, the 276 special/reserved slots named from
 * tokenizer_config.json, the 7-alternative split regex and leftmost-lowest-rank BPE. */
#include "util.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct m1_tok m1_tok;

typedef struct { int32_t *v; size_t n, cap; } m1_ids;
void m1_ids_free(m1_ids *ids);
int m1_ids_push(m1_ids *ids, int32_t id);
int m1_ids_append(m1_ids *ids, const int32_t *v, size_t n);

/* Loads DIR/tiktoken.model and DIR/tokenizer_config.json. */
int m1_tok_load(const char *dir, m1_tok **out, char *err, size_t err_size);
void m1_tok_free(m1_tok *t);

uint32_t m1_tok_base_size(const m1_tok *t);      /* mergeable ranks (248044) */
uint32_t m1_tok_vocab_size(const m1_tok *t);     /* base + 276 special/reserved slots (248320) */
const char *m1_tok_vocab_sha256(const m1_tok *t);   /* lowercase hex of tiktoken.model */
int32_t m1_tok_special_id(const m1_tok *t, const char *name, size_t len);   /* -1 when not a special */
const char *m1_tok_token_text(const m1_tok *t, int32_t id, size_t *len);    /* raw bytes of id, NULL if out of range */

/* Qwen4Tokenizer.tokenize_segment(text, allow_special): with allow_special every special-token string becomes its
 * control ID (tiktoken allowed_special='all'); without it the text is ordinary bytes. Text is UTF-8; encoded lone
 * surrogates (WTF-8) become U+FFFD like tiktoken. Appends to out. */
int m1_tok_encode(const m1_tok *t, const char *text, size_t len, bool allow_special, m1_ids *out,
                  char *err, size_t err_size);

/* Pre-tokenizer only (the split regex over one special-free segment): returns the end offset of the piece that
 * starts at pos. Exposed so tests can diff piece boundaries against the regex oracle. */
size_t m1_pretok_next(const char *seg, size_t len, size_t pos);

/* tiktoken decode_bytes: concatenated token bytes, specials as their names. M1_EDATA for an id outside the vocab. */
int m1_tok_decode_bytes(const m1_tok *t, const int32_t *ids, size_t n, m1_buf *out);
/* decode(): decode_bytes then UTF-8 with errors='replace'. */
int m1_tok_decode(const m1_tok *t, const int32_t *ids, size_t n, m1_buf *out);

#ifdef __cplusplus
}
#endif
#endif
