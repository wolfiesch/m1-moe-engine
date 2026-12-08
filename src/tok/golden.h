#ifndef M1MOE_TOK_GOLDEN_H
#define M1MOE_TOK_GOLDEN_H

/* Reader for q4-golden-logit-rows-v1 (index.json + payload.bin: one full-vocabulary row per prompt at its first
 * recorded eval position) and the numeric comparison between two logit rows. The same format carries the BF16
 * golden rows, candidate rows written by an engine and packed-CPU rows. */
#include "util.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { M1_DT_F32, M1_DT_BF16, M1_DT_F16 } m1_dtype;

typedef struct {
    char *name;
    size_t eval_position, prefix_token_count, vocab;
    m1_dtype dtype;
    uint64_t offset, bytes;
    char sha256[65];              /* "" when the index has none */
} m1_logit_case;

typedef struct {
    char *dir;
    char format[64];
    char pack_id[65];
    char prompt_lock_sha256[65];  /* provenance; "" when absent */
    m1_logit_case *cases;
    size_t n;
    uint8_t *payload;
    size_t payload_len;
    char payload_sha256[65];
} m1_logit_set;

/* Loads DIR/index.json + DIR/payload.bin, validates geometry (no overlap, in range, bytes == vocab * elem) and,
 * when verify_sha is set, every row digest recorded in the index. require_sha makes a missing digest an error. */
int m1_logit_set_load(const char *dir, bool verify_sha, bool require_sha, m1_logit_set **out, char *err, size_t es);
void m1_logit_set_free(m1_logit_set *s);
const m1_logit_case *m1_logit_set_find(const m1_logit_set *s, const char *name);
/* Row converted to float32 (vocab entries). */
int m1_logit_row_f32(const m1_logit_set *s, const m1_logit_case *c, float *out);
/* True when the raw row bytes equal in both sets after converting each to float32. */
bool m1_logit_rows_identical(const float *a, const float *b, size_t n);

typedef struct {
    size_t n;
    size_t nonfinite_a, nonfinite_b;
    double max_abs, mean_abs, rel_l2, cosine;
    int64_t argmax_a, argmax_b;
    bool argmax_match;
    double top_overlap[5];        /* k = 1, 5, 10, 20, 50: |topk(a) & topk(b)| / k, ties to the lower index */
    double kl_ref_cand, kl_cand_ref;   /* KL(softmax(b) || softmax(a)) and the reverse, nats, float64 */
    double logprob_ref_argmax_cand;    /* log softmax(a)[argmax_b] */
    double logprob_ref_argmax_ref;     /* log softmax(b)[argmax_b] */
    size_t rank_of_ref_argmax_in_cand; /* 0 = a also ranks argmax_b first (ties to the lower index) */
} m1_logit_metrics;
extern const size_t M1_TOPK[5];

/* a = candidate (or test row), b = reference. Non-finite values make the row invalid (metrics left zero). */
int m1_logit_compare(const float *a, const float *b, size_t n, m1_logit_metrics *out);

/* Write rows in q4-golden-logit-rows-v1 form (F32). cases supply names/positions; rows[i] is vocab floats. */
int m1_logit_write_f32(const char *dir, const m1_logit_case *cases, size_t n, const float *const *rows,
                       const char *producer, const char *prompt_lock_sha256, char *err, size_t es);

const char *m1_dtype_name(m1_dtype d);

#ifdef __cplusplus
}
#endif
#endif
