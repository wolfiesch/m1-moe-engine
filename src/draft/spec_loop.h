#ifndef M1MOE_SPEC_LOOP_H
#define M1MOE_SPEC_LOOP_H

/* Device-independent speculative greedy decode driver.
 *
 * The driver owns the round protocol: plan -> (draft sync) -> ledger begin ->
 * draft proposes -> target verifies the batch [x0, d_0 .. d_{k-1}] -> exact
 * greedy verdict (spec_verify.h) -> ledger resolve(keep) -> emit. Executors
 * are callbacks so the same driver runs a host toy model in tests and Metal /
 * ANE executors in an engine. Rejected inputs are rolled back through the
 * ledger registered by the caller (spec_state.h).
 *
 * An optional causal mode advances only inputs already known to be greedy,
 * one at a time, for targets whose side effects cannot be rolled back.
 * Optional adaptive K can schedule no-draft rounds on low acceptance, but
 * errors never silently fall back to greedy. A NULL draft is plain greedy.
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
    uint64_t rounds;          /* completed draft/target cycles */
    uint64_t drafted;         /* proposed draft tokens after draft-EOS clipping */
    uint64_t matched;         /* draft tokens that equalled the target */
    uint64_t emitted;         /* tokens emitted by rounds (first token excluded) */
    uint64_t verified_inputs; /* physical target inputs (tentative rows included for batch verify) */
    uint64_t adaptive_fallbacks, adaptive_b1_rounds, adaptive_probe_rounds, adaptive_reenables, adaptive_half_rounds;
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
    /* An opt-in alternative to target.verify and the ledger (which must be
     * NULL). Append one already-canonical input and return its greedy next ID.
     * No rollback on callback failure; successful earlier appends are reported.
     * A draft used in this mode must consume zero proposal-state rows. */
    int (*advance_committed)(void *target_ctx, int32_t input, int32_t *next);
    /* Optional observer of successful cycles. In causal mode decisions[]
     * contains only B1 results; in batch mode it includes tentative rows. */
    void (*observe_round)(void *target_ctx, uint64_t committed, int32_t pending,
                          const int32_t *drafts, const int32_t *decisions, uint32_t n,
                          const sd_verdict *verdict);
    /* Under split-cache miss pressure (or without telemetry), two zero-match rounds
     * trigger three K=0 rounds and a K=1 probe. A cool cache permits full K again
     * even after a failed probe. High misses plus low acceptance can also halve K. */
    int adaptive_k;
    /* Optional (adaptive_k only): returns the completed round's expert cache miss ratio in [0, 1],
     * or a negative value when unavailable (resident mode). */
    double (*round_miss_ratio)(void *target_ctx);
    /* After successful resolution, deliver only the newly accepted output.
     * The caller already has first_token. Nonzero cancels between rounds. */
    int (*emit)(void *target_ctx, const int32_t *tokens, uint32_t count);
} sd_decode_args;

/* Checks that the draft artifact names this target and carries a digest;
 * SD_ERR_INCOMPATIBLE otherwise. */
int sd_draft_check(const sd_target *target, const sd_draft *draft);

/* Runs until a stop or an error. Batch failure aborts the open ledger round
 * when possible; causal failure reports every earlier successful append.
 * `result` always reports the prefix published before the error. */
int sd_decode(const sd_decode_args *args, sd_decode_result *result);

#ifdef __cplusplus
}
#endif
#endif
