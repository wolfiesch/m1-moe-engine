#ifndef M1MOE_TOK_PROMPTS_H
#define M1MOE_TOK_PROMPTS_H

/* The 20 locked golden prompts: raw chat inputs (messages + tools) are tokenized by the C encoder and every result is
 * checked against the locked token IDs, eval positions and the phase1 lock digests. Nothing is read from the locked
 * files to produce ids; they are only compared against. */
#include "bpe.h"
#include "chat.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *name, *domain;
    const jv *messages, *tools;       /* raw inputs */

    /* tokenized by the C encoder */
    m1_ids ids;
    uint8_t *trainable;               /* one flag per id */
    size_t *eval_pos, n_eval;         /* thinned (<= max_eval) */
    size_t n_full_eval;               /* before thinning */
    char ids_sha256[65], eval_sha256[65];

    /* locked expectations (compared only) */
    m1_ids locked_ids;
    size_t *locked_eval, n_locked_eval;
    char lock_ids_sha256[65], lock_eval_sha256[65];
    size_t lock_n_tokens, lock_n_eval;
    size_t pj_n_trainable;            /* prompts.json cross-check; SIZE_MAX when absent */

    bool ids_match, eval_match, ids_sha_match, eval_sha_match, counts_match;
} m1_prompt;

typedef struct {
    m1_arena *arena;
    m1_prompt *p;
    size_t n;
    size_t max_eval;                  /* lock max_eval_positions */
    char lock_vocab_sha256[65];
    uint32_t lock_vocab_size, lock_base_size;
    char lock_file_sha256[65];
} m1_promptset;

/* inputs: prompts_in.json (export_prompts.py); locked: prompt_tokens.json; lock: prompts_v1.lock.json;
 * prompts_json: optional prompts.json cross-check. Any of locked/lock may be NULL to skip comparison. */
int m1_promptset_load(const char *inputs, const char *locked, const char *lock, const char *prompts_json,
                      m1_promptset **out, char *err, size_t err_size);
/* Tokenize every prompt with the C encoder and fill the *_match flags. Returns 0 even on mismatches (inspect flags). */
int m1_promptset_tokenize(m1_promptset *ps, const m1_tok *tok, char *err, size_t err_size);
bool m1_promptset_ok(const m1_promptset *ps, const m1_tok *tok);   /* all flags + tokenizer digests */
void m1_promptset_free(m1_promptset *ps);

/* sha256 of json.dumps(list, separators=(',',':')) for int lists, as the lock files store it. */
void m1_int_list_sha256(const int64_t *v, size_t n, char out[65]);

#ifdef __cplusplus
}
#endif
#endif
