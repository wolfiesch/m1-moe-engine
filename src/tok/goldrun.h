#ifndef M1MOE_TOK_GOLDRUN_H
#define M1MOE_TOK_GOLDRUN_H

/* Golden-logit runner: tokenizes the 20 raw prompts with the C encoder, verifies them against the locks and the
 * golden rows' positions, obtains candidate logits from a live engine (m1_engine_*) or from a candidate logit
 * directory, and compares full-vocabulary rows. Reading the golden or locked files never counts as running a model:
 * the report states separately where the candidate came from and whether a forward ran in this process. */
#include "engine.h"
#include "golden.h"
#include "prompts.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const m1_tok *tok;
    const m1_promptset *ps;           /* already tokenized by m1_promptset_tokenize */
    const char *golden_dir;           /* BF16 source rows */
    const char *candidate_dir;        /* candidate rows written by an engine (q4-golden-logit-rows-v1) */
    const char *packed_dir;           /* independent packed-CPU rows, same format; optional */
    bool use_engine;                  /* run m1_engine_open/last_logits on the C-tokenized prefixes */
    const m1_engine_opts *engine_opts;
    const char *dump_dir;             /* engine only: write the produced candidate rows here (F32) */
    const char *only;                 /* comma-separated prompt names; NULL = all golden rows */
    const char *mem_budget_json;      /* verbatim JSON object to embed (resolved --mem-budget plan) or NULL */
    /* optional gates; NAN = not requested */
    double max_kl, max_rel_l2, max_abs, arith_max_kl, arith_max_rel_l2;
    bool require_argmax;
    bool allow_identical;             /* self-tests only: do not refuse a candidate equal to the golden rows */
} m1_golden_args;

enum { M1_GOLD_PASS = 0, M1_GOLD_GATE_FAIL = 1, M1_GOLD_NO_CANDIDATE = 3 };

/* Appends the JSON report to *report. Returns 0 when the run completed (see *status) or an error code with err
 * set. *status: 0 = ran (all requested gates passed, or none requested), 1 = a gate failed, 3 = no candidate
 * available (golden/prompt self-checks still reported). */
int m1_golden_run(const m1_golden_args *a, m1_buf *report, int *status, char *err, size_t es);

#ifdef __cplusplus
}
#endif
#endif
