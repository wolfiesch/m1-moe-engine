#ifndef M1MOE_SPEC_STATE_H
#define M1MOE_SPEC_STATE_H

/* Commit / rollback ledger for speculative rounds.
 *
 * A speculative round lets executors (target verification pass, draft chain)
 * write inputs that may later be rejected. The ledger drives every stateful
 * component of every executor through one protocol so a rejected input can
 * never be left in committed state:
 *
 *   sd_ledger_begin            every component prepares (snapshot / reserve)
 *   ... executors consume inputs; sd_ledger_consumed(role, n) reports counts
 *   sd_ledger_resolve(keep)    each component ends up exactly as if only its
 *                              first min(consumed, keep) inputs were applied
 *   sd_ledger_abort            same with keep = 0 (device error, cancel)
 *
 * Executors must have finished (fenced) all device work that touches a
 * component before resolve; the ledger does not synchronize devices. Draft and
 * target executors may run concurrently between begin and resolve as long as
 * they touch disjoint components; resolve is a single-threaded join point.
 *
 * Component kinds an engine needs (Qwen4-35B-A3B hybrid trunk):
 *   positional  attention KV rows, indexer keys, token history: rollback is a
 *               length reset (sd_pos_cache below). Derived per-block data (the
 *               compressed-key store, ratio 4) must be invalidated for blocks
 *               not complete at the new length.
 *   recurrent   DeltaNet S and conv history, PLE conv history: the pass
 *               overwrites the state in place, so rollback needs either a
 *               pre-round snapshot plus replay of the kept inputs, or per-
 *               input checkpoint slots (sd_rec_state below).
 * A device backend implements sd_component_ops over its own buffers; the host
 * components here are the executable reference of the required semantics.
 */

#include <stddef.h>
#include <stdint.h>

#include "spec_verify.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    /* May be NULL. Must not change committed state; may snapshot. */
    int (*begin)(void *ctx);
    /* consumed: inputs applied this round; keep <= consumed leading inputs stay.
     * keep == consumed commits, keep == 0 restores the pre-round state.
     * Return 0 on success. */
    int (*resolve)(void *ctx, uint32_t consumed, uint32_t keep);
} sd_component_ops;

typedef enum { SD_ROLE_TARGET = 0, SD_ROLE_DRAFT = 1 } sd_role;

typedef struct sd_ledger sd_ledger;

sd_ledger *sd_ledger_create(void);
void sd_ledger_destroy(sd_ledger *ledger);

/* Register before the first round. `name` must outlive the ledger. */
int sd_ledger_add(sd_ledger *ledger, const char *name, sd_role role,
                  const sd_component_ops *ops, void *ctx);

/* SD_ERR_STATE when a round is open or the ledger failed. If a component's
 * begin fails, components already begun are restored and the error returned. */
int sd_ledger_begin(sd_ledger *ledger);

/* Report how many inputs the executor of `role` applied this round. */
int sd_ledger_consumed(sd_ledger *ledger, sd_role role, uint32_t n);

/* validated = number of leading inputs of the round that are valid (the
 * verdict's keep). Fails with SD_ERR_STATE, changing nothing, when no round is
 * open or a role that has components never reported consumption. A component
 * failure resolves the remaining components, then leaves the ledger failed:
 * names the first failing component (sd_ledger_failed) and refuses new rounds. */
int sd_ledger_resolve(sd_ledger *ledger, uint32_t validated);

/* Roll every component back to the pre-round state. No-op when idle. */
int sd_ledger_abort(sd_ledger *ledger);

int sd_ledger_is_open(const sd_ledger *ledger);
const char *sd_ledger_failed(const sd_ledger *ledger); /* NULL unless failed */

/* ---- host reference: positional cache --------------------------------- */

typedef struct sd_pos_cache sd_pos_cache;

/* poison != 0 fills rejected rows with 0xDD so a read of dead data is loud. */
sd_pos_cache *sd_pos_cache_create(size_t row_bytes, size_t capacity_rows, int poison);
void sd_pos_cache_destroy(sd_pos_cache *cache);
/* Speculative until resolve (or sd_pos_cache_commit_all for prefill). */
int sd_pos_cache_append(sd_pos_cache *cache, const void *row);
const void *sd_pos_cache_row(const sd_pos_cache *cache, size_t index); /* index < visible */
size_t sd_pos_cache_committed(const sd_pos_cache *cache);
size_t sd_pos_cache_visible(const sd_pos_cache *cache); /* committed + speculative */
void sd_pos_cache_commit_all(sd_pos_cache *cache);
extern const sd_component_ops sd_pos_cache_ops; /* ctx = sd_pos_cache * */

/* ---- host reference: recurrent state ---------------------------------- */

typedef struct sd_rec_state sd_rec_state;

/* Re-apply the first `keep` inputs of the round to the restored pre-round
 * state held in `state` (snapshot mode only). */
typedef int (*sd_replay_fn)(void *user, uint8_t *state, uint32_t keep);

/* checkpoint_slots == 0: snapshot mode, copy at begin, restore + replay on a
 * partial keep (replay required). checkpoint_slots == N: executor stores the
 * state after input j in slot j (1..N) via sd_rec_state_checkpoint; a partial
 * keep restores slot `keep`, no replay; at most N inputs per round. */
sd_rec_state *sd_rec_state_create(size_t state_bytes, uint32_t checkpoint_slots,
                                  sd_replay_fn replay, void *user);
void sd_rec_state_destroy(sd_rec_state *state);
uint8_t *sd_rec_state_live(sd_rec_state *state); /* updated in place by the executor */
int sd_rec_state_checkpoint(sd_rec_state *state, uint32_t j); /* after applying input j */
extern const sd_component_ops sd_rec_state_ops; /* ctx = sd_rec_state * */

#ifdef __cplusplus
}
#endif
#endif
