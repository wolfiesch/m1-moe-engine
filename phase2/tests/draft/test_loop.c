#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "check.h"
#include "toy_model.h"

#define IDENTITY "pack-8efc6d13"
#define SHA "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
#define MAX_TOK 512

typedef struct {
    uint32_t k;
    int ckpt, draft_variant, use_draft;
    uint64_t max_new;
    size_t extra, n_prompt;
    int eos_mode;
    uint32_t max_batch;
    uint64_t seed;
} cfg_t;

typedef struct {
    int32_t tokens[MAX_TOK];
    uint64_t n, committed;
    int stop;
} ref_t;

static const int32_t EOS_IDS[2] = {5, 17};

static sd_limits make_limits(const cfg_t *c) {
    sd_limits l = {c->eos_mode ? EOS_IDS : NULL, c->eos_mode ? 2u : 0u, c->max_new, c->n_prompt + c->extra};
    return l;
}

static void make_prompt(const cfg_t *c, int32_t *p) {
    for (size_t i = 0; i < c->n_prompt; i++) p[i] = (int32_t)(toy_hash(c->seed * 131 + i) % TOY_V);
}

/* Independent reference: plain greedy decoding recomputed from scratch each step. */
static void ref_generate(const int32_t *prompt, size_t np, const sd_limits *lim, ref_t *r) {
    int32_t hist[MAX_TOK];
    memcpy(hist, prompt, np * sizeof *hist);
    size_t len = np;
    int32_t t = toy_ref_next(hist, len, 0);
    r->tokens[0] = t;
    r->n = 1;
    for (;;) {
        if (sd_is_eos(lim, t)) { r->stop = SD_STOP_EOS; break; }
        if (r->n >= lim->max_new) { r->stop = SD_STOP_LENGTH; break; }
        if (len >= lim->max_positions) { r->stop = SD_STOP_CONTEXT; break; }
        hist[len++] = t;
        t = toy_ref_next(hist, len, 0);
        r->tokens[r->n++] = t;
    }
    r->committed = len;
}

/* The model's committed state must equal what feeding exactly the committed
 * history from scratch produces, with no speculative leftovers. */
static void check_history(const toy_t *m, const int32_t *prompt, size_t np, const int32_t *out, uint64_t committed) {
    int32_t hist[MAX_TOK];
    for (uint64_t i = 0; i < committed; i++) hist[i] = i < np ? prompt[i] : out[i - np];
    CHECK_EQ(sd_pos_cache_committed(m->kv), committed);
    CHECK_EQ(sd_pos_cache_visible(m->kv), committed);
    uint64_t r = 0;
    for (uint64_t i = 0; i < committed; i++) {
        r = toy_mix(r, hist[i]);
        const toy_row *row = sd_pos_cache_row(m->kv, i);
        CHECK(row && row->token == hist[i] && row->pos == (int32_t)i);
    }
    CHECK(toy_rec_value(m) == r);
}

typedef struct {
    toy_t tgt, dft;
    sd_ledger *ledger;
    sd_target target;
    sd_draft draft;
    int32_t prompt[MAX_TOK];
    int32_t first;
} rig_t;

static int rig_init(rig_t *g, const cfg_t *c) {
    size_t max_pos = c->n_prompt + c->extra;
    memset(g, 0, sizeof *g);
    if (toy_init(&g->tgt, 0, c->ckpt, max_pos) || toy_init(&g->dft, c->draft_variant, c->ckpt, max_pos + 16)) return -1;
    g->ledger = sd_ledger_create();
    if (!g->ledger) return -1;
    if (sd_ledger_add(g->ledger, "target-rec", SD_ROLE_TARGET, &sd_rec_state_ops, g->tgt.rec) ||
        sd_ledger_add(g->ledger, "target-kv", SD_ROLE_TARGET, &sd_pos_cache_ops, g->tgt.kv) ||
        sd_ledger_add(g->ledger, "draft-rec", SD_ROLE_DRAFT, &sd_rec_state_ops, g->dft.rec) ||
        sd_ledger_add(g->ledger, "draft-kv", SD_ROLE_DRAFT, &sd_pos_cache_ops, g->dft.kv))
        return -1;
    make_prompt(c, g->prompt);
    for (size_t i = 0; i < c->n_prompt; i++) toy_step(&g->tgt, g->prompt[i]); /* prefill */
    sd_pos_cache_commit_all(g->tgt.kv);
    toy_argmax(&g->tgt, 0, &g->first);
    g->target = (sd_target){IDENTITY, c->max_batch, toy_verify, &g->tgt};
    g->draft = (sd_draft){"toy-draft", IDENTITY, SHA, 8, toy_sync, toy_propose, &g->dft};
    return 0;
}

static void rig_destroy(rig_t *g) {
    sd_ledger_destroy(g->ledger);
    toy_destroy(&g->tgt);
    toy_destroy(&g->dft);
}

static sd_decode_args rig_args(rig_t *g, const cfg_t *c, int32_t *out, size_t cap) {
    return (sd_decode_args){.target=&g->target, .draft=c->use_draft ? &g->draft : NULL,
        .ledger=g->ledger, .limits=make_limits(c), .k=c->k, .prompt=g->prompt, .n_prompt=c->n_prompt,
        .first_token=g->first, .committed=c->n_prompt, .out=out, .out_capacity=cap};
}

static struct {
    uint64_t cases, rounds, drafted, matched, full_accept_rounds, mismatch_rounds;
    uint64_t stops[4];
} agg;

static void check_against_ref(const rig_t *g, const cfg_t *c, const sd_decode_result *res, const int32_t *out,
                              const ref_t *ref) {
    CHECK_EQ(res->n_tokens, ref->n);
    CHECK_EQ(res->stop, ref->stop);
    CHECK_EQ(res->committed, ref->committed);
    CHECK(memcmp(out, ref->tokens, ref->n * sizeof *out) == 0);
    check_history(&g->tgt, g->prompt, c->n_prompt, out, res->committed);
    if (c->use_draft) {
        CHECK(sd_pos_cache_committed(g->dft.kv) <= res->committed);
        check_history(&g->dft, g->prompt, c->n_prompt, out, sd_pos_cache_committed(g->dft.kv));
    }
    CHECK(!sd_ledger_is_open(g->ledger));
    CHECK(sd_ledger_failed(g->ledger) == NULL);
}

static void run_case(const cfg_t *c) {
    sd_limits lim = make_limits(c);
    ref_t ref;
    int32_t prompt[MAX_TOK];
    make_prompt(c, prompt);
    ref_generate(prompt, c->n_prompt, &lim, &ref);

    rig_t g;
    CHECK_EQ(rig_init(&g, c), 0);
    int32_t out[MAX_TOK];
    sd_decode_args a = rig_args(&g, c, out, c->max_new);
    sd_decode_result res;
    CHECK_EQ(sd_decode(&a, &res), SD_OK);
    check_against_ref(&g, c, &res, out, &ref);

    agg.cases++;
    agg.rounds += res.stats.rounds;
    agg.drafted += res.stats.drafted;
    agg.matched += res.stats.matched;
    agg.stops[res.stop]++;
    CHECK_EQ(res.stats.emitted + 1, res.n_tokens);
    if (!c->use_draft || c->k == 0) CHECK_EQ(res.stats.verified_inputs, res.stats.rounds);
    if (c->max_batch) CHECK(g.tgt.max_n <= c->max_batch);
    rig_destroy(&g);
}

static void test_matrix(void) {
    static const uint32_t ks[] = {0, 1, 2, 3, 5, 8};
    static const uint64_t max_news[] = {1, 2, 3, 7, 40, 100};
    static const size_t extras[] = {0, 1, 2, 6, 200};
    for (size_t ik = 0; ik < 6; ik++)
        for (int ckpt = 0; ckpt < 2; ckpt++)
            for (int variant = 0; variant < 3; variant++)
                for (size_t im = 0; im < 6; im++)
                    for (size_t ie = 0; ie < 5; ie++)
                        for (int eos = 0; eos < 2; eos++)
                            for (uint64_t seed = 0; seed < 4; seed++) {
                                cfg_t c = {ks[ik], ckpt, variant, 1, max_news[im], extras[ie], 3 + seed % 5,
                                           eos, 0, seed};
                                run_case(&c);
                                if (g_failures) { fprintf(stderr, "first failing case: k=%u ckpt=%d v=%d new=%llu extra=%zu eos=%d seed=%llu\n", c.k, ckpt, variant, (unsigned long long)c.max_new, c.extra, eos, (unsigned long long)seed); return; }
                            }
    /* plain greedy (no draft) through the same driver */
    for (uint64_t seed = 0; seed < 8; seed++)
        for (int eos = 0; eos < 2; eos++) {
            cfg_t c = {8, 0, 0, 0, 60, 100, 4 + seed % 3, eos, 0, seed};
            run_case(&c);
        }
    /* the matrix must not be vacuous: drafts matched, were rejected, and every stop kind occurred */
    CHECK(agg.drafted > 1000);
    CHECK(agg.matched > agg.drafted / 4);
    CHECK(agg.matched < agg.drafted);
    CHECK(agg.stops[SD_STOP_EOS] > 100);
    CHECK(agg.stops[SD_STOP_LENGTH] > 100);
    CHECK(agg.stops[SD_STOP_CONTEXT] > 100);
    printf("matrix: %llu cases, %llu rounds, drafted %llu, matched %llu, stops eos/length/context %llu/%llu/%llu\n",
           (unsigned long long)agg.cases, (unsigned long long)agg.rounds, (unsigned long long)agg.drafted,
           (unsigned long long)agg.matched, (unsigned long long)agg.stops[SD_STOP_EOS],
           (unsigned long long)agg.stops[SD_STOP_LENGTH], (unsigned long long)agg.stops[SD_STOP_CONTEXT]);
}

static void test_perfect_and_hopeless_draft(void) {
    for (int variant = 0; variant < 3; variant += 2) {
        cfg_t c = {8, 0, variant, 1, 60, 200, 5, 0, 0, 3};
        rig_t g;
        CHECK_EQ(rig_init(&g, &c), 0);
        int32_t out[MAX_TOK];
        sd_decode_args a = rig_args(&g, &c, out, c.max_new);
        sd_decode_result res;
        CHECK_EQ(sd_decode(&a, &res), SD_OK);
        if (variant == 0) {
            /* identical function: every draft accepted, ceil((60-1)/9) rounds */
            CHECK_EQ(res.stats.matched, res.stats.drafted);
            CHECK(res.stats.rounds <= 8);
        } else {
            CHECK(res.stats.matched * 4 < res.stats.drafted);
            CHECK(res.stats.rounds > 20);
        }
        rig_destroy(&g);
    }
}

static void test_identity_gate(void) {
    cfg_t c = {4, 0, 1, 1, 30, 100, 5, 0, 0, 1};
    const char *bad_ids[] = {"other-pack", "", "pack-8efc6d1", "PACK-8EFC6D13", NULL};
    for (size_t i = 0; i < 5; i++) {
        rig_t g;
        CHECK_EQ(rig_init(&g, &c), 0);
        g.draft.target_identity = bad_ids[i];
        int32_t out[MAX_TOK] = {-1};
        sd_decode_args a = rig_args(&g, &c, out, c.max_new);
        sd_decode_result res;
        CHECK_EQ(sd_decode(&a, &res), SD_ERR_INCOMPATIBLE);
        CHECK_EQ(res.n_tokens, 0);
        CHECK_EQ(out[0], -1);            /* nothing emitted: no silent plain-greedy fallback */
        CHECK_EQ(g.tgt.calls, 0);
        CHECK_EQ(g.dft.calls, 0);
        CHECK_EQ(sd_pos_cache_committed(g.tgt.kv), c.n_prompt);
        rig_destroy(&g);
    }
    const char *bad_sha[] = {NULL, "", "abc", "0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef",
                             "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdeg",
                             "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0"};
    for (size_t i = 0; i < 6; i++) {
        rig_t g;
        CHECK_EQ(rig_init(&g, &c), 0);
        g.draft.artifact_sha256 = bad_sha[i];
        int32_t out[MAX_TOK] = {-1};
        sd_decode_args a = rig_args(&g, &c, out, c.max_new);
        sd_decode_result res;
        CHECK_EQ(sd_decode(&a, &res), SD_ERR_INCOMPATIBLE);
        CHECK_EQ(g.tgt.calls, 0);
        rig_destroy(&g);
    }
    rig_t g;
    CHECK_EQ(rig_init(&g, &c), 0);
    CHECK_EQ(sd_draft_check(&g.target, &g.draft), SD_OK);
    g.target.identity = NULL;
    CHECK_EQ(sd_draft_check(&g.target, &g.draft), SD_ERR_ARG);
    g.target.identity = IDENTITY;
    g.draft.max_k = 0;
    CHECK_EQ(sd_draft_check(&g.target, &g.draft), SD_ERR_ARG);
    rig_destroy(&g);
}

typedef struct {
    toy_t *m;
    int mode;
    int32_t eos_at; /* index at which an EOS token is injected */
} wrap_t;

/* Misbehaving draft proposals: they change what is proposed, never the output. */
static int wrap_propose(void *ctx, int32_t pending, uint32_t max_k, int32_t *out, uint32_t *n, uint32_t *consumed) {
    wrap_t *w = ctx;
    int rc = toy_propose(w->m, pending, max_k, out, n, consumed);
    if (rc) return rc;
    switch (w->mode) {
    case 0: for (uint32_t i = 0; i < *n; i++) out[i] = 9999 + (int32_t)i; break;      /* out-of-vocabulary junk */
    case 1: if (*n > (uint32_t)w->eos_at) out[w->eos_at] = EOS_IDS[0]; break;         /* proposes a stop token */
    case 2: *n = max_k + 1; break;                                                    /* overruns max_k */
    }
    return 0;
}

static void test_bad_drafts(void) {
    for (int mode = 0; mode < 3; mode++) {
        for (int ckpt = 0; ckpt < 2; ckpt++) {
            cfg_t c = {6, ckpt, 0, 1, 50, 200, 5, mode == 1, 0, 2};
            sd_limits lim = make_limits(&c);
            ref_t ref;
            int32_t prompt[MAX_TOK];
            make_prompt(&c, prompt);
            ref_generate(prompt, c.n_prompt, &lim, &ref);
            rig_t g;
            CHECK_EQ(rig_init(&g, &c), 0);
            wrap_t w = {&g.dft, mode, 2};
            g.draft.propose = wrap_propose;
            g.draft.ctx = &w;
            g.draft.sync = NULL;
            /* without sync the draft cannot learn the prompt: feed it directly (committed) */
            for (size_t i = 0; i < c.n_prompt; i++) toy_step(&g.dft, g.prompt[i]);
            sd_pos_cache_commit_all(g.dft.kv);
            int32_t out[MAX_TOK];
            sd_decode_args a = rig_args(&g, &c, out, c.max_new);
            sd_decode_result res;
            int rc = sd_decode(&a, &res);
            if (mode == 2) {
                CHECK_EQ(rc, SD_ERR_CALLBACK);
                CHECK(!sd_ledger_is_open(g.ledger));
                CHECK_EQ(res.n_tokens, 1);
                CHECK_EQ(sd_pos_cache_visible(g.tgt.kv), c.n_prompt);
                CHECK_EQ(sd_pos_cache_visible(g.dft.kv), c.n_prompt);
            } else {
                CHECK_EQ(rc, SD_OK);
                CHECK_EQ(res.n_tokens, ref.n);
                CHECK(memcmp(out, ref.tokens, ref.n * sizeof *out) == 0);
                CHECK_EQ(res.stop, ref.stop);
                check_history(&g.tgt, g.prompt, c.n_prompt, out, res.committed);
                if (mode == 0) CHECK_EQ(res.stats.matched, 0);
                if (mode == 1) CHECK(g.tgt.max_n <= 7);
            }
            rig_destroy(&g);
        }
    }
}

static void test_faults_and_resume(void) {
    uint64_t errors = 0;
    for (int who = 0; who < 4; who++)          /* 0 target fail, 1 draft fail, 2 target NaN, 3 target miscount */
        for (int ckpt = 0; ckpt < 2; ckpt++)
            for (int call = 0; call < 4; call++)
                for (uint32_t after = 0; after < 5; after++) {
                    cfg_t c = {4, ckpt, 1, 1, 80, 200, 5, 0, 0, (uint64_t)(call + after)};
                    sd_limits lim = make_limits(&c);
                    ref_t ref;
                    int32_t prompt[MAX_TOK];
                    make_prompt(&c, prompt);
                    ref_generate(prompt, c.n_prompt, &lim, &ref);

                    rig_t g;
                    CHECK_EQ(rig_init(&g, &c), 0);
                    if (who == 0) { g.tgt.fail_call = call; g.tgt.fail_after = after; }
                    if (who == 1) { g.dft.fail_call = call; g.dft.fail_after = after; }
                    if (who == 2) g.tgt.nan_call = call;
                    if (who == 3) g.tgt.lie_call = call;
                    if ((who == 2 || who == 3) && after) { rig_destroy(&g); continue; } /* `after` unused there */
                    int32_t out[MAX_TOK];
                    sd_decode_args a = rig_args(&g, &c, out, c.max_new);
                    sd_decode_result res;
                    int rc = sd_decode(&a, &res);
                    if (rc == SD_OK) { /* the fault was never reached */
                        check_against_ref(&g, &c, &res, out, &ref);
                        rig_destroy(&g);
                        continue;
                    }
                    errors++;
                    CHECK_EQ(rc, SD_ERR_CALLBACK);
                    CHECK(!sd_ledger_is_open(g.ledger));
                    CHECK(sd_ledger_failed(g.ledger) == NULL);
                    /* what was emitted is the reference prefix, and committed state is exactly the
                     * state before the failed round: no rejected or half-applied input remains. */
                    CHECK(res.n_tokens >= 1 && res.n_tokens <= ref.n);
                    CHECK(memcmp(out, ref.tokens, res.n_tokens * sizeof *out) == 0);
                    CHECK_EQ(res.committed, c.n_prompt + res.n_tokens - 1);
                    check_history(&g.tgt, g.prompt, c.n_prompt, out, res.committed);
                    check_history(&g.dft, g.prompt, c.n_prompt, out, sd_pos_cache_committed(g.dft.kv));

                    /* resume with the fault cleared: the continuation completes the reference stream */
                    g.tgt.fail_call = g.dft.fail_call = g.tgt.nan_call = g.tgt.lie_call = -1;
                    int32_t hist[MAX_TOK], out2[MAX_TOK];
                    size_t nh = c.n_prompt + res.n_tokens - 1;
                    for (size_t i = 0; i < nh; i++) hist[i] = i < c.n_prompt ? g.prompt[i] : out[i - c.n_prompt];
                    cfg_t c2 = c;
                    c2.max_new = c.max_new - res.n_tokens + 1;
                    sd_decode_args b = {.target=&g.target, .draft=&g.draft, .ledger=g.ledger,
                        .limits=make_limits(&c2), .k=c.k, .prompt=hist, .n_prompt=nh,
                        .first_token=out[res.n_tokens - 1], .committed=res.committed,
                        .out=out2, .out_capacity=c2.max_new};
                    b.limits.max_positions = c.n_prompt + c.extra;
                    sd_decode_result res2;
                    CHECK_EQ(sd_decode(&b, &res2), SD_OK);
                    CHECK_EQ(res.n_tokens + res2.n_tokens - 1, ref.n);
                    CHECK(memcmp(out2 + 1, ref.tokens + res.n_tokens, (res2.n_tokens - 1) * sizeof *out2) == 0);
                    CHECK_EQ(res2.stop, ref.stop);
                    CHECK_EQ(res2.committed, ref.committed);
                    rig_destroy(&g);
                    if (g_failures) return;
                }
    CHECK(errors > 40); /* the faults actually fired */
}

static int fail_resolve(void *ctx, uint32_t consumed, uint32_t keep) { (void)ctx; (void)consumed; (void)keep; return -1; }

static void test_ledger_component_failure(void) {
    cfg_t c = {4, 0, 1, 1, 30, 100, 5, 0, 0, 1};
    rig_t g;
    CHECK_EQ(rig_init(&g, &c), 0);
    sd_component_ops bad = {NULL, fail_resolve};
    CHECK_EQ(sd_ledger_add(g.ledger, "device-cache", SD_ROLE_TARGET, &bad, NULL), SD_OK);
    int32_t out[MAX_TOK];
    sd_decode_args a = rig_args(&g, &c, out, c.max_new);
    sd_decode_result res;
    CHECK_EQ(sd_decode(&a, &res), SD_ERR_STATE);
    CHECK(sd_ledger_failed(g.ledger) && strcmp(sd_ledger_failed(g.ledger), "device-cache") == 0);
    CHECK_EQ(res.stats.rounds, 0);
    /* a failed ledger never starts another decode: no continuing on unknown state */
    CHECK_EQ(sd_decode(&a, &res), SD_ERR_STATE);
    rig_destroy(&g);
}

static void test_edges(void) {
    cfg_t c = {4, 0, 1, 1, 30, 100, 5, 0, 0, 1};
    rig_t g;
    CHECK_EQ(rig_init(&g, &c), 0);
    int32_t out[MAX_TOK];
    sd_decode_result res;

    /* first token already a stop token: nothing is verified */
    int32_t eos1[] = {g.first};
    sd_decode_args a = rig_args(&g, &c, out, c.max_new);
    a.limits.eos = eos1;
    a.limits.n_eos = 1;
    CHECK_EQ(sd_decode(&a, &res), SD_OK);
    CHECK_EQ(res.stop, SD_STOP_EOS);
    CHECK_EQ(res.n_tokens, 1);
    CHECK_EQ(g.tgt.calls, 0);
    CHECK_EQ(res.committed, c.n_prompt);

    /* max_new == 1: the prefill token is the whole generation */
    a = rig_args(&g, &c, out, 1);
    a.limits.max_new = 1;
    CHECK_EQ(sd_decode(&a, &res), SD_OK);
    CHECK_EQ(res.stop, SD_STOP_LENGTH);
    CHECK_EQ(g.tgt.calls, 0);

    /* prefill already filled the context */
    a = rig_args(&g, &c, out, c.max_new);
    a.limits.max_positions = c.n_prompt;
    CHECK_EQ(sd_decode(&a, &res), SD_OK);
    CHECK_EQ(res.stop, SD_STOP_CONTEXT);
    CHECK_EQ(g.tgt.calls, 0);

    /* output buffer smaller than max_new, zero max_new, missing parts */
    a = rig_args(&g, &c, out, 3);
    CHECK_EQ(sd_decode(&a, &res), SD_ERR_ARG);
    a = rig_args(&g, &c, out, c.max_new);
    a.limits.max_new = 0;
    CHECK_EQ(sd_decode(&a, &res), SD_ERR_ARG);
    a = rig_args(&g, &c, out, c.max_new);
    a.ledger = NULL;
    CHECK_EQ(sd_decode(&a, &res), SD_ERR_ARG);
    a = rig_args(&g, &c, out, c.max_new);
    a.target = NULL;
    CHECK_EQ(sd_decode(&a, &res), SD_ERR_ARG);
    CHECK_EQ(g.tgt.calls, 0);
    rig_destroy(&g);
}

typedef struct {
    double miss_schedule[64];
    size_t count;
    size_t idx;
} miss_ctx_t;

static double scheduled_miss(void *ctx) {
    (void)ctx;
    return -1.0;
}

static miss_ctx_t g_miss;

static double global_miss_cb(void *ctx) {
    (void)ctx;
    if (g_miss.idx < g_miss.count) return g_miss.miss_schedule[g_miss.idx++];
    return g_miss.count ? g_miss.miss_schedule[g_miss.count - 1] : -1.0;
}

static int toy_propose_match1(void *ctx, int32_t pending, uint32_t max_k,
                              int32_t *out, uint32_t *out_n, uint32_t *consumed) {
    int rc = toy_propose(ctx, pending, max_k, out, out_n, consumed);
    if (rc == 0 && *out_n >= 2) out[1] = (out[1] + 1) % TOY_V;
    return rc;
}

static int toy_propose_reject_first(void *ctx, int32_t pending, uint32_t max_k,
                                                                        int32_t *out, uint32_t *out_n,
                                                                        uint32_t *consumed) {
    int rc = toy_propose(ctx, pending, max_k, out, out_n, consumed);
    if (rc == 0 && *out_n)
        out[0] = (out[0] + 1) % TOY_V;
    return rc;
}

static void test_adaptive_miss_ratio(void) {
    /* A rejected first draft makes the width policy observable without changing
      * the committed sequence. Two misses under pressure enter cooldown; if
      * the cache cools during it, a failed probe must not renew it. */
    static const struct {
        double first, rest;
        unsigned fallbacks, b1, probes;
    } streaks[] = {
            {0.05, 0.05, 0, 0, 0}, /* cheap verifies */
            {0.40, 0.40, 2, 5, 1}, /* expensive verifies, failed probe */
            {0.40, 0.00, 1, 3, 1}, /* expensive entry, cheap failed probe */
            {-1.0, -1.0, 2, 5, 1}, /* no telemetry: acceptance-only */
    };
    for (size_t i = 0; i < sizeof streaks / sizeof *streaks; i++) {
        cfg_t c = {4, 0, 0, 1, 9, 128, 4, 0, 0, 11};
        rig_t g;
        CHECK_EQ(rig_init(&g, &c), 0);
        g.draft.propose = toy_propose_reject_first;
        g_miss = (miss_ctx_t){
                .miss_schedule = {streaks[i].first, streaks[i].first, streaks[i].rest},
                .count = 3};
        sd_limits lim = make_limits(&c);
        ref_t ref;
        ref_generate(g.prompt, c.n_prompt, &lim, &ref);
        int32_t out[MAX_TOK];
        sd_decode_args a = rig_args(&g, &c, out, c.max_new);
        a.adaptive_k = 1;
        a.round_miss_ratio = global_miss_cb;
        sd_decode_result res;
        CHECK_EQ(sd_decode(&a, &res), SD_OK);
        CHECK_EQ(res.n_tokens, ref.n);
        CHECK(memcmp(out, ref.tokens, ref.n * sizeof *out) == 0);
        CHECK_EQ(res.stats.matched, 0);
        CHECK_EQ(res.stats.adaptive_fallbacks, streaks[i].fallbacks);
        CHECK_EQ(res.stats.adaptive_b1_rounds, streaks[i].b1);
        CHECK_EQ(res.stats.adaptive_probe_rounds, streaks[i].probes);
        rig_destroy(&g);
    }
    /* Scenario 1: high miss (>=0.35) + low acceptance (<0.55, non-zero so no 2-zero streak)
     * steps K=4 -> K/2=2, then recovers to K=4 once miss drops below 0.30. */
    {
        cfg_t c = {4, 0, 0, 1, 24, 128, 4, 0, 0, 11};
        sd_limits lim = make_limits(&c);
        ref_t ref;
        int32_t prompt[MAX_TOK];
        make_prompt(&c, prompt);
        ref_generate(prompt, c.n_prompt, &lim, &ref);

        rig_t g;
        CHECK_EQ(rig_init(&g, &c), 0);
        g.draft.propose = toy_propose_match1;
        memset(&g_miss, 0, sizeof g_miss);
        for (size_t i = 0; i < 4; ++i) g_miss.miss_schedule[i] = 0.45;
        for (size_t i = 4; i < 32; ++i) g_miss.miss_schedule[i] = 0.05;
        g_miss.count = 32;

        int32_t out[MAX_TOK];
        sd_decode_args a = rig_args(&g, &c, out, c.max_new);
        a.adaptive_k = 1;
        a.round_miss_ratio = global_miss_cb;
        sd_decode_result res;
        CHECK_EQ(sd_decode(&a, &res), SD_OK);
        CHECK_EQ(res.n_tokens, ref.n);
        CHECK(memcmp(out, ref.tokens, ref.n * sizeof *out) == 0);
        CHECK(res.stats.adaptive_half_rounds > 0);
        CHECK(res.stats.adaptive_reenables > 0);
        rig_destroy(&g);
    }
    /* Scenario 2: severe thrash (miss=0.65, low acc) steps K=4 -> K/2 -> K=0 cooldown + probe. */
    {
        cfg_t c = {4, 0, 0, 1, 24, 128, 4, 0, 0, 13};
        sd_limits lim = make_limits(&c);
        ref_t ref;
        int32_t prompt[MAX_TOK];
        make_prompt(&c, prompt);
        ref_generate(prompt, c.n_prompt, &lim, &ref);

        rig_t g;
        CHECK_EQ(rig_init(&g, &c), 0);
        g.draft.propose = toy_propose_match1;
        memset(&g_miss, 0, sizeof g_miss);
        for (size_t i = 0; i < 32; ++i) g_miss.miss_schedule[i] = 0.65;
        g_miss.count = 32;

        int32_t out[MAX_TOK];
        sd_decode_args a = rig_args(&g, &c, out, c.max_new);
        a.adaptive_k = 1;
        a.round_miss_ratio = global_miss_cb;
        sd_decode_result res;
        CHECK_EQ(sd_decode(&a, &res), SD_OK);
        CHECK_EQ(res.n_tokens, ref.n);
        CHECK(memcmp(out, ref.tokens, ref.n * sizeof *out) == 0);
        CHECK(res.stats.adaptive_half_rounds > 0);
        CHECK(res.stats.adaptive_fallbacks > 0);
        CHECK(res.stats.adaptive_b1_rounds > 0);
        rig_destroy(&g);
    }
    /* Scenario 3: high miss (0.65) + perfect acceptance (1.0) stays at full K. */
    {
        cfg_t c = {4, 0, 0, 1, 24, 128, 4, 0, 0, 17};
        sd_limits lim = make_limits(&c);
        ref_t ref;
        int32_t prompt[MAX_TOK];
        make_prompt(&c, prompt);
        ref_generate(prompt, c.n_prompt, &lim, &ref);

        rig_t g;
        CHECK_EQ(rig_init(&g, &c), 0);
        memset(&g_miss, 0, sizeof g_miss);
        for (size_t i = 0; i < 32; ++i) g_miss.miss_schedule[i] = 0.65;
        g_miss.count = 32;

        int32_t out[MAX_TOK];
        sd_decode_args a = rig_args(&g, &c, out, c.max_new);
        a.adaptive_k = 1;
        a.round_miss_ratio = global_miss_cb;
        sd_decode_result res;
        CHECK_EQ(sd_decode(&a, &res), SD_OK);
        CHECK_EQ(res.n_tokens, ref.n);
        CHECK(memcmp(out, ref.tokens, ref.n * sizeof *out) == 0);
        CHECK_EQ(res.stats.adaptive_half_rounds, 0);
        CHECK_EQ(res.stats.adaptive_fallbacks, 0);
        rig_destroy(&g);
    }
    /* Scenario 4: negative miss (resident mode) never enters half-K. */
    {
        cfg_t c = {4, 0, 0, 1, 20, 128, 4, 0, 0, 19};
        rig_t g;
        CHECK_EQ(rig_init(&g, &c), 0);
        g.draft.propose = toy_propose_match1;
        int32_t out[MAX_TOK];
        sd_decode_args a = rig_args(&g, &c, out, c.max_new);
        a.adaptive_k = 1;
        a.round_miss_ratio = scheduled_miss;
        sd_decode_result res;
        CHECK_EQ(sd_decode(&a, &res), SD_OK);
        CHECK_EQ(res.stats.adaptive_half_rounds, 0);
        rig_destroy(&g);
    }
}

int main(void) {
    test_matrix();
    test_perfect_and_hopeless_draft();
    test_identity_gate();
    test_bad_drafts();
    test_faults_and_resume();
    test_ledger_component_failure();
    test_edges();
    test_adaptive_miss_ratio();
    return check_report("test_loop");
}
