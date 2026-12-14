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

/* The row after a matching draft is still processed with the exact same
 * append primitive as plain greedy. A rejected input cannot reach the target,
 * even as a demand read or a hit on an existing cache entry. */
static int advance_causal(const sd_decode_args *a, const sd_progress *prog, int32_t pending,
                          const int32_t *drafts, uint32_t nd, sd_verdict *v) {
    int32_t *out = a->out + prog->generated;
    *v = (sd_verdict){.drafted = nd};
    for (uint32_t i = 0; i <= nd; ++i) {
        int32_t next;
        if (a->advance_committed(a->target->ctx, pending, &next) != 0) return SD_ERR_CALLBACK;
        const int match = i < nd && drafts[i] == next;
        v->matched += match;
        v->pending = pending = next;
        ++v->keep;
        out[v->emitted++] = next;
        if (sd_is_eos(&a->limits, next)) v->stop = SD_STOP_EOS;
        else if (prog->generated + v->emitted == a->limits.max_new) v->stop = SD_STOP_LENGTH;
        if (v->stop || !match) break;
    }
    v->first_mismatch = v->matched;
    v->mismatch = v->matched < nd;
    return SD_OK;
}

int sd_decode(const sd_decode_args *a, sd_decode_result *res) {
    if (!res) return SD_ERR_ARG;
    memset(res, 0, sizeof *res);
    const int causal = a && a->advance_committed;
    if (!a || !a->target || (causal ? a->ledger != NULL : (!a->target->verify || !a->ledger)) ||
        !a->out || a->limits.max_new == 0 || a->out_capacity < a->limits.max_new || (a->n_prompt && !a->prompt))
        return SD_ERR_ARG;
    if (a->draft) {
        int st = sd_draft_check(a->target, a->draft);
        if (st != SD_OK) return st;
    }

    uint32_t k_req = a->draft ? a->k : 0;
    if (a->draft && k_req > a->draft->max_k) k_req = a->draft->max_k;
    if (!causal && a->target->max_batch) {
        if (a->target->max_batch - 1 < k_req) k_req = a->target->max_batch - 1;
    }
    if (k_req == UINT32_MAX) return SD_ERR_ARG;

    size_t slots = (size_t)k_req + 1;
    int32_t *buf = malloc(slots * (causal ? 1 : 4) * sizeof *buf);
    if (!buf) return SD_ERR_CAPACITY;
    int32_t *drafts = buf;
    int32_t *inputs = causal ? NULL : buf + slots;
    int32_t *targ = causal ? NULL : buf + 2 * slots;
    int32_t *round_out = causal ? NULL : buf + 3 * slots;

    sd_progress prog = {1, a->committed};
    int32_t pending = a->first_token;
    a->out[0] = pending;
    res->n_tokens = 1;
    res->committed = a->committed;
    int status = SD_OK;
    unsigned zeros = 0, cooldown = 0, half_good = 0;
    int probe = 0, half_k = 0;
    double ewma_miss = -1.0, ewma_acc = -1.0;

    if (sd_is_eos(&a->limits, pending)) { res->stop = SD_STOP_EOS; goto done; }

    for (;;) {
        uint32_t k;
        int stop;
        const uint32_t k_half = k_req > 1 ? k_req / 2 : 0;
        const int use_half = !cooldown && !probe && half_k && k_half > 0;
        uint32_t requested = cooldown ? 0 : probe ? 1 : use_half ? k_half : k_req;
        status = sd_plan_round(&a->limits, &prog, requested, &k, &stop);
        if (status != SD_OK) break;
        if (stop != SD_STOP_NONE) { res->stop = stop; break; }

        if ((k > 0 || (a->adaptive_k && !causal)) && a->draft && a->draft->sync) {
            /* Everything before the pending token is committed target state. */
            if (a->draft->sync(a->draft->ctx, a->prompt, a->n_prompt, a->out, (size_t)prog.generated - 1) != 0) {
                status = SD_ERR_CALLBACK;
                break;
            }
        }

        if (!causal) {
            status = sd_ledger_begin(a->ledger);
            if (status != SD_OK) break;
        }

        uint32_t draft_consumed = 0, nd = 0;
        if (k > 0) {
            if (a->draft->propose(a->draft->ctx, pending, k, drafts, &nd, &draft_consumed) != 0 ||
                nd > k || (causal && draft_consumed)) {
                if (!causal) sd_ledger_consumed(a->ledger, SD_ROLE_DRAFT, draft_consumed);
                status = causal ? SD_ERR_CALLBACK : fail_round(a->ledger, SD_ERR_CALLBACK);
                break;
            }
            /* Nothing after a stop token can be emitted: do not verify it. */
            for (uint32_t i = 0; i < nd; i++)
                if (sd_is_eos(&a->limits, drafts[i])) { nd = i + 1; break; }
        }
        sd_verdict v;
        uint32_t target_consumed = nd + 1;
        const int32_t *decisions = targ;
        if (causal) {
            decisions = a->out + prog.generated;
            status = advance_causal(a, &prog, pending, drafts, nd, &v);
            if (!v.keep) break;
            target_consumed = v.keep;
        } else {
            status = sd_ledger_consumed(a->ledger, SD_ROLE_DRAFT, draft_consumed);
            if (status != SD_OK) { status = fail_round(a->ledger, status); break; }
            inputs[0] = pending;
            if (nd) memcpy(inputs + 1, drafts, nd * sizeof *drafts);
            target_consumed = 0;
            const int failed = a->target->verify(a->target->ctx, inputs, nd + 1, targ, &target_consumed);
            status = sd_ledger_consumed(a->ledger, SD_ROLE_TARGET, target_consumed);
            if (status != SD_OK) { status = fail_round(a->ledger, status); break; }
            if (failed || target_consumed != nd + 1) { status = fail_round(a->ledger, SD_ERR_CALLBACK); break; }
            status = sd_verify(drafts, nd, targ, &a->limits, a->limits.max_new - prog.generated, round_out, &v);
            if (status != SD_OK) { status = fail_round(a->ledger, status); break; }
            status = sd_ledger_resolve(a->ledger, v.keep);
            if (status != SD_OK) break; /* ledger is failed; committed state is unknown */
            memcpy(a->out + prog.generated, round_out, v.emitted * sizeof *round_out);
        }

        if (status == SD_OK && a->observe_round)
            a->observe_round(a->target->ctx, prog.committed, pending, drafts, decisions, target_consumed, &v);
        prog.generated += v.emitted;
        prog.committed += v.keep;
        pending = v.pending;
        res->n_tokens = prog.generated;
        res->committed = prog.committed;
        res->stats.emitted += v.emitted;
        res->stats.verified_inputs += target_consumed;
        if (status != SD_OK) break; /* causal appends cannot be undone; report the committed prefix */
        res->stats.rounds++;
        res->stats.drafted += v.drafted;
        res->stats.matched += v.matched;
        if (a->emit && a->emit(a->target->ctx, a->out + prog.generated - v.emitted, v.emitted)) {
            status = SD_ERR_CALLBACK;
            break;
        }
        if (a->adaptive_k) {
            const double miss = a->round_miss_ratio ? a->round_miss_ratio(a->target->ctx) : -1.0;
            const int have_miss = miss >= 0.0 && miss <= 1.0;
            if (have_miss) ewma_miss = ewma_miss < 0.0 ? miss : (0.3 * miss + 0.7 * ewma_miss);
            const int miss_pressure = ewma_miss >= 0.35;
            /* A hot split cache can afford a wider verify after a rejected draft.
             * Without a current demand sample, retain the acceptance-only policy. */
            const int allow_b1 = !have_miss || miss_pressure;
            if (v.drafted) {
                const double acc = (double)v.matched / (double)v.drafted;
                ewma_acc = ewma_acc < 0.0 ? acc : (0.3 * acc + 0.7 * ewma_acc);
            }
            if (cooldown) {
                --cooldown;
                res->stats.adaptive_b1_rounds++;
            } else if (k && probe) {
                res->stats.adaptive_probe_rounds++;
                if (v.matched || !allow_b1) {
                    probe = 0; zeros = 0; res->stats.adaptive_reenables++;
                    if (have_miss && miss_pressure && k_half > 0) { half_k = 1; half_good = 0; }
                } else {
                    cooldown = 3; res->stats.adaptive_fallbacks++;
                }
            } else if (v.drafted) {
                if (use_half) res->stats.adaptive_half_rounds++;
                int fell_back = 0;
                if (v.matched || !allow_b1) zeros = 0;
                else if (++zeros == 2) {
                    cooldown = 3; probe = 1; half_k = 0; half_good = 0;
                    res->stats.adaptive_fallbacks++;
                    fell_back = 1;
                }
                if (!fell_back && have_miss && ewma_acc >= 0.0) {
                    if (miss_pressure && ewma_acc < 0.55) {
                        if (!half_k && k_half > 0) {
                            half_k = 1;
                            half_good = 0;
                        } else if (ewma_miss >= 0.50 && ewma_acc < 0.35) {
                            cooldown = 3; probe = 1; half_k = 0; half_good = 0;
                            res->stats.adaptive_fallbacks++;
                        } else {
                            half_good = 0;
                        }
                    } else if (half_k) {
                        if (ewma_miss < 0.30 || ewma_acc >= 0.65) {
                            if (++half_good >= 3) {
                                half_k = 0;
                                half_good = 0;
                                res->stats.adaptive_reenables++;
                            }
                        } else {
                            half_good = 0;
                        }
                    }
                }
            }
        }
        if (v.stop != SD_STOP_NONE) { res->stop = v.stop; break; }
    }
done:
    free(buf);
    return status;
}
