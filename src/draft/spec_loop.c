#include "spec_loop.h"

#include <stdlib.h>
#include <string.h>

static int is_sha256_hex(const char *s) {
    if (!s || strlen(s) != 64) return 0;
    for (int i = 0; i < 64; i++) {
        char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
    }
    return 1;
}

int sd_draft_check(const sd_target *target, const sd_draft *draft) {
    if (!target || !draft || !target->identity || !draft->propose) return SD_ERR_ARG;
    if (!draft->target_identity || strcmp(draft->target_identity, target->identity) != 0)
        return SD_ERR_INCOMPATIBLE;
    if (!is_sha256_hex(draft->artifact_sha256)) return SD_ERR_INCOMPATIBLE;
    if (draft->max_k == 0) return SD_ERR_ARG;
    return SD_OK;
}

/* Restore committed state after a failure inside an open round. */
static int fail_round(sd_ledger *ledger, int code) {
    if (sd_ledger_abort(ledger) != SD_OK) return SD_ERR_STATE;
    return code;
}

int sd_decode(const sd_decode_args *a, sd_decode_result *res) {
    if (!res) return SD_ERR_ARG;
    memset(res, 0, sizeof *res);
    if (!a || !a->target || !a->target->verify || !a->ledger || !a->out || a->limits.max_new == 0 ||
        a->out_capacity < a->limits.max_new || (a->n_prompt && !a->prompt))
        return SD_ERR_ARG;
    if (a->draft) {
        int st = sd_draft_check(a->target, a->draft);
        if (st != SD_OK) return st;
    }

    uint32_t k_req = a->draft ? a->k : 0;
    if (a->draft && k_req > a->draft->max_k) k_req = a->draft->max_k;
    if (a->target->max_batch) {
        if (a->target->max_batch - 1 < k_req) k_req = a->target->max_batch - 1;
    }
    if (k_req == UINT32_MAX) return SD_ERR_ARG;

    size_t slots = (size_t)k_req + 1;
    int32_t *buf = malloc(slots * 4 * sizeof *buf);
    if (!buf) return SD_ERR_CAPACITY;
    int32_t *inputs = buf, *drafts = buf + slots, *targ = buf + 2 * slots, *round_out = buf + 3 * slots;

    sd_progress prog = {1, a->committed};
    int32_t pending = a->first_token;
    a->out[0] = pending;
    res->n_tokens = 1;
    res->committed = a->committed;
    int status = SD_OK;

    if (sd_is_eos(&a->limits, pending)) { res->stop = SD_STOP_EOS; goto done; }

    for (;;) {
        uint32_t k;
        int stop;
        status = sd_plan_round(&a->limits, &prog, k_req, &k, &stop);
        if (status != SD_OK) break;
        if (stop != SD_STOP_NONE) { res->stop = stop; break; }

        if (k > 0 && a->draft->sync) {
            /* Everything before the pending token is committed target state. */
            if (a->draft->sync(a->draft->ctx, a->prompt, a->n_prompt, a->out, (size_t)prog.generated - 1) != 0) {
                status = SD_ERR_CALLBACK;
                break;
            }
        }

        status = sd_ledger_begin(a->ledger);
        if (status != SD_OK) break;

        uint32_t draft_consumed = 0, nd = 0;
        if (k > 0) {
            if (a->draft->propose(a->draft->ctx, pending, k, drafts, &nd, &draft_consumed) != 0) {
                sd_ledger_consumed(a->ledger, SD_ROLE_DRAFT, draft_consumed);
                status = fail_round(a->ledger, SD_ERR_CALLBACK);
                break;
            }
            if (nd > k) {
                sd_ledger_consumed(a->ledger, SD_ROLE_DRAFT, draft_consumed);
                status = fail_round(a->ledger, SD_ERR_CALLBACK);
                break;
            }
            /* Nothing after a stop token can be emitted: do not verify it. */
            for (uint32_t i = 0; i < nd; i++)
                if (sd_is_eos(&a->limits, drafts[i])) { nd = i + 1; break; }
        }
        status = sd_ledger_consumed(a->ledger, SD_ROLE_DRAFT, draft_consumed);
        if (status != SD_OK) { status = fail_round(a->ledger, status); break; }

        inputs[0] = pending;
        if (nd) memcpy(inputs + 1, drafts, nd * sizeof *drafts);
        uint32_t target_consumed = 0;
        if (a->target->verify(a->target->ctx, inputs, nd + 1, targ, &target_consumed) != 0) {
            sd_ledger_consumed(a->ledger, SD_ROLE_TARGET, target_consumed);
            status = fail_round(a->ledger, SD_ERR_CALLBACK);
            break;
        }
        status = sd_ledger_consumed(a->ledger, SD_ROLE_TARGET, target_consumed);
        if (status != SD_OK) { status = fail_round(a->ledger, status); break; }
        if (target_consumed != nd + 1) { status = fail_round(a->ledger, SD_ERR_CALLBACK); break; }

        sd_verdict v;
        status = sd_verify(drafts, nd, targ, &a->limits, a->limits.max_new - prog.generated, round_out, &v);
        if (status != SD_OK) { status = fail_round(a->ledger, status); break; }

        status = sd_ledger_resolve(a->ledger, v.keep);
        if (status != SD_OK) break; /* ledger is failed; committed state is unknown */

        memcpy(a->out + prog.generated, round_out, v.emitted * sizeof *round_out);
        prog.generated += v.emitted;
        prog.committed += v.keep;
        pending = v.pending;
        res->n_tokens = prog.generated;
        res->committed = prog.committed;
        res->stats.rounds++;
        res->stats.drafted += v.drafted;
        res->stats.matched += v.matched;
        res->stats.emitted += v.emitted;
        res->stats.verified_inputs += nd + 1;
        if (v.stop != SD_STOP_NONE) { res->stop = v.stop; break; }
    }
done:
    free(buf);
    return status;
}
