#ifndef M1MOE_SPEC_LOOP_H
#define M1MOE_SPEC_LOOP_H

/* Device-independent speculative greedy decode driver.
 *
 * The driver owns the round protocol: plan -> (draft sync) -> ledger begin ->
 * draft proposes -> target verifies the batch [x0, d_0 .. d_{k-1}] -> exact
 * greedy verdict (spec_verify.h) -> ledger resolve(keep) -> emit. Executors
 * are callbacks so the same driver runs a host toy model in tests and Metal /
 * ANE executors in an engine. Rejected inputs are rolled back through the
 * ledger registered by the caller (spec_state.h); the emitted token stream is
 * the target's own greedy stream whatever the draft proposes.
 *
 * There is no fallback: a failed callback, an incompatible draft or a ledger
 * failure aborts the round (restoring committed state) and is returned. A NULL
 * draft is plain greedy decoding (k = 0 rounds, one target input per round),
 * a request the caller makes explicitly, never a substitute for a draft that
 * failed.
 */

#include <stddef.h>
#include <stdint.h>

#include "spec_state.h"
#include "spec_verify.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    /* Identity of the model whose weights this target runs (for example the
     * pack manifest digest). A draft artifact must name the same string. */
    const char *identity;
    /* Largest batch (1 + k) one verify call accepts; 0 means unlimited. */
    uint32_t max_batch;
    /* Apply inputs[0..n) to the target (positions follow the committed
     * length), writing argmax[j] = greedy token after input j. Must update the
     * target components registered in the ledger, report in *consumed how many
     * inputs it applied (also on failure) and return 0, or non-zero on failure. */
    int (*verify)(void *ctx, const int32_t *inputs, uint32_t n, int32_t *argmax, uint32_t *consumed);
    void *ctx;
} sd_target;

typedef struct {
    const char *name;
    /* Target identity this artifact was built / trained for; compared byte for
     * byte with sd_target.identity. */
    const char *target_identity;
    /* SHA-256 of the artifact, 64 hex characters (required: an unidentified
     * artifact is never accepted). */
    const char *artifact_sha256;
    uint32_t max_k;           /* longest chain one propose call produces */
    /* Optional. Before each round (no round open): bring the draft's committed
     * state up to the target's committed token sequence, prompt followed by
     * emitted tokens, excluding the pending token. Work done here is
     * committed state; the draft may lag the target by the inputs it did not
     * consume last round. */
    int (*sync)(void *ctx, const int32_t *prompt, size_t n_prompt,
                const int32_t *emitted, size_t n_emitted);
    /* Inside a round: chain of up to max_k tokens starting after the pending
     * token (the chain consumes pending, then its own tokens). Write *n tokens
     * to out and, in *consumed, how many inputs were applied to draft state
     * (normally n; also on failure). Return 0 or non-zero on failure. */
    int (*propose)(void *ctx, int32_t pending, uint32_t max_k, int32_t *out, uint32_t *n,
                   uint32_t *consumed);
    void *ctx;
} sd_draft;

typedef struct {
    uint64_t rounds;          /* target passes */
    uint64_t drafted;         /* draft tokens verified */
    uint64_t matched;         /* draft tokens that equalled the target */
    uint64_t emitted;         /* tokens emitted by rounds (first token excluded) */
    uint64_t verified_inputs; /* target inputs consumed, rejected ones included */
} sd_decode_stats;

typedef struct {
    int stop;                 /* sd_stop_reason */
    uint64_t n_tokens;        /* tokens written to out, first token included */
    uint64_t committed;       /* cache positions committed at stop */
    sd_decode_stats stats;
} sd_decode_result;

typedef struct {
    const sd_target *target;
    const sd_draft *draft;    /* NULL: plain greedy */
    sd_ledger *ledger;        /* holds every stateful component of both executors */
    sd_limits limits;
    uint32_t k;               /* requested draft length per round */
    const int32_t *prompt;    /* prompt tokens, only used to feed draft sync */
    size_t n_prompt;
    int32_t first_token;      /* token greedy-decoded from the prefill logits, already emitted */
    uint64_t committed;       /* positions committed by prefill */
    int32_t *out;             /* capacity >= limits.max_new; out[0] = first_token */
    size_t out_capacity;
} sd_decode_args;

/* Checks that the draft artifact names this target and carries a digest;
 * SD_ERR_INCOMPATIBLE otherwise. */
int sd_draft_check(const sd_target *target, const sd_draft *draft);

/* Runs rounds until a stop (EOS, max_new, context), an error, or the first
 * token already stops. On error committed state is restored to the start of the
 * failing round, `result` still reports what was emitted before it, and the
 * code is returned. */
int sd_decode(const sd_decode_args *args, sd_decode_result *result);

#ifdef __cplusplus
}
#endif
#endif
