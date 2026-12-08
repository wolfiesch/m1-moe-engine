#ifndef M1MOE_SPEC_VERIFY_H
#define M1MOE_SPEC_VERIFY_H

/* Exact greedy speculative verification (host side, device independent).
 *
 * One round: the target consumes the batch [x0, d_0 .. d_{k-1}] in one pass,
 * where x0 is the pending token (already emitted, not yet in any cache) and
 * d_i are draft tokens. Batch row j holds the target logits after input j, so
 * target[j] = argmax(row j) is the target's greedy choice for the token that
 * follows input j. Draft d_i is accepted iff d_i == target[i] and every
 * earlier draft was accepted. Emitted tokens are the accepted drafts followed
 * by target[matched], which is the correction on a mismatch and the bonus
 * token when every draft matched, so a round always emits at least one token.
 * The result is by construction the sequence plain greedy decoding of the
 * same target pass would emit; the draft only decides how many target tokens
 * are obtained per pass. (Bitwise equality with single-token decoding also
 * needs batch-invariant target kernels: that is a property of the target, not
 * of this code.)
 *
 * Cache accounting: the pass consumed 1 + k inputs. Inputs [x0, e_0 .. e_{m-2}]
 * are valid for the m emitted tokens e_0 .. e_{m-1}; the last emitted token
 * becomes the next pending x0. `keep = m` inputs stay committed, the other
 * consumed inputs (rejected drafts) must be rolled back (spec_state.h).
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    SD_OK = 0,
    SD_ERR_ARG = -1,          /* null pointer, size overflow, inconsistent limits */
    SD_ERR_NAN = -2,          /* NaN logit: argmax is undefined, never guessed */
    SD_ERR_STATE = -3,        /* ledger protocol violation or component failure */
    SD_ERR_INCOMPATIBLE = -4, /* draft artifact not built for this target */
    SD_ERR_CALLBACK = -5,     /* target or draft executor failed */
    SD_ERR_CAPACITY = -6      /* caller buffer too small */
};

const char *sd_strerror(int status);

typedef enum { SD_DTYPE_F32 = 0, SD_DTYPE_F16 = 1, SD_DTYPE_BF16 = 2 } sd_dtype;

/* Index of the first maximum (lowest index wins ties, as torch.argmax on CPU).
 * +0 and -0 compare equal; any NaN fails with SD_ERR_NAN. n must be in
 * [1, INT32_MAX]. */
int sd_argmax_f32(const float *logits, size_t n, int32_t *out);
int sd_argmax_f16(const uint16_t *logits, size_t n, int32_t *out);
int sd_argmax_bf16(const uint16_t *logits, size_t n, int32_t *out);

/* Row-wise argmax over `rows` logit rows of `vocab` elements; row_stride is in
 * elements (>= vocab). Stops at the first failing row and returns its error. */
int sd_argmax_rows(sd_dtype dtype, const void *logits, size_t rows, size_t vocab,
                   size_t row_stride, int32_t *out);

typedef enum {
    SD_STOP_NONE = 0,
    SD_STOP_EOS = 1,     /* an emitted token is in the stop set (token included) */
    SD_STOP_LENGTH = 2,  /* max_new emitted tokens reached */
    SD_STOP_CONTEXT = 3  /* no cache position left to consume the pending token */
} sd_stop_reason;

typedef struct {
    const int32_t *eos;       /* stop token ids (generation_config eos_token_id list) */
    uint32_t n_eos;
    uint64_t max_new;         /* total tokens a generation may emit, pending included */
    uint64_t max_positions;   /* cache capacity in positions, prompt included */
} sd_limits;

typedef struct {
    uint64_t generated;       /* tokens emitted so far, pending token included */
    uint64_t committed;       /* cache positions committed so far */
} sd_progress;

int sd_is_eos(const sd_limits *lim, int32_t token);

/* Largest draft length for the next round: min(requested_k, remaining - 1,
 * room - 1) where remaining = max_new - generated and room = max_positions -
 * committed. Returns SD_OK with *stop == SD_STOP_NONE and *k set, or SD_OK
 * with *stop = SD_STOP_LENGTH / SD_STOP_CONTEXT when no round can run
 * (generated >= max_new, or no free position for the pending token). */
int sd_plan_round(const sd_limits *lim, const sd_progress *prog, uint32_t requested_k,
                  uint32_t *k, int *stop);

typedef struct {
    uint32_t drafted;         /* k: drafts verified */
    uint32_t matched;         /* longest prefix with d_i == target[i], before any stop truncation */
    uint32_t first_mismatch;  /* matched; == drafted when every draft matched */
    int      mismatch;        /* 1 iff matched < drafted */
    uint32_t emitted;         /* m >= 1 tokens written to the output */
    uint32_t keep;            /* inputs that stay committed (== emitted) */
    int32_t  pending;         /* last emitted token: next round's x0 */
    int      stop;            /* sd_stop_reason; SD_STOP_NONE keeps decoding */
} sd_verdict;

/* draft: k tokens; target: k + 1 argmax tokens; out: capacity >= k + 1 (may
 * alias target: out[m] is written only after target[m] was read).
 * remaining_new = lim->max_new - generated, must be >= 1. Emission stops at the
 * first token in the stop set (token included, SD_STOP_EOS) or when
 * remaining_new tokens were produced (SD_STOP_LENGTH); EOS wins when both hit
 * the same token. Context is a planning concern (sd_plan_round). */
int sd_verify(const int32_t *draft, uint32_t k, const int32_t *target,
              const sd_limits *lim, uint64_t remaining_new, int32_t *out, sd_verdict *verdict);

/* sd_argmax_rows over k + 1 logit rows followed by sd_verify. */
int sd_verify_logits(sd_dtype dtype, const void *logits, size_t vocab, size_t row_stride,
                     const int32_t *draft, uint32_t k, const sd_limits *lim,
                     uint64_t remaining_new, int32_t *out, sd_verdict *verdict);

#ifdef __cplusplus
}
#endif
#endif
