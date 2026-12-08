#include <pthread.h>
#include <stdint.h>
#include <string.h>

#include "check.h"
#include "spec_state.h"

static uint64_t mix(uint64_t s, uint32_t x) { return s * 6364136223846793005ull + x + 1; }

static uint64_t rec_value(sd_rec_state *r) {
    uint64_t v;
    memcpy(&v, sd_rec_state_live(r), sizeof v);
    return v;
}

static void rec_apply(sd_rec_state *r, uint32_t x) {
    uint64_t v = mix(rec_value(r), x);
    memcpy(sd_rec_state_live(r), &v, sizeof v);
}

typedef struct {
    uint32_t inputs[16];
    uint32_t n;
} replay_ctx;

static int replay(void *user, uint8_t *state, uint32_t keep) {
    replay_ctx *c = user;
    uint64_t v;
    memcpy(&v, state, sizeof v);
    for (uint32_t i = 0; i < keep; i++) v = mix(v, c->inputs[i]);
    memcpy(state, &v, sizeof v);
    return 0;
}

static uint64_t after(uint64_t v, const uint32_t *in, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) v = mix(v, in[i]);
    return v;
}

static void test_pos_cache(void) {
    for (int poison = 0; poison < 2; poison++) {
        sd_pos_cache *c = sd_pos_cache_create(4, 8, poison);
        sd_ledger *l = sd_ledger_create();
        CHECK(c && l);
        CHECK_EQ(sd_ledger_add(l, "kv", SD_ROLE_TARGET, &sd_pos_cache_ops, c), SD_OK);
        for (uint32_t i = 0; i < 3; i++) CHECK_EQ(sd_pos_cache_append(c, &i), SD_OK);
        sd_pos_cache_commit_all(c);
        CHECK_EQ(sd_pos_cache_committed(c), 3);

        CHECK_EQ(sd_ledger_begin(l), SD_OK);
        for (uint32_t i = 10; i < 14; i++) CHECK_EQ(sd_pos_cache_append(c, &i), SD_OK);
        CHECK_EQ(sd_pos_cache_visible(c), 7);
        CHECK_EQ(sd_pos_cache_committed(c), 3); /* speculative rows are not committed */
        const uint32_t *rejected = sd_pos_cache_row(c, 5);
        CHECK(rejected && *rejected == 12);
        CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_TARGET, 4), SD_OK);
        CHECK_EQ(sd_ledger_resolve(l, 2), SD_OK);
        CHECK_EQ(sd_pos_cache_visible(c), 5);
        CHECK_EQ(sd_pos_cache_committed(c), 5);
        CHECK(sd_pos_cache_row(c, 5) == NULL);
        const uint32_t want[] = {0, 1, 2, 10, 11};
        for (size_t i = 0; i < 5; i++) CHECK(memcmp(sd_pos_cache_row(c, i), &want[i], 4) == 0);
        uint32_t dead = poison ? 0xDDDDDDDDu : 12;
        CHECK(memcmp(rejected, &dead, 4) == 0); /* the rejected row is poisoned, never silently valid */

        /* next round overwrites the rejected slot */
        CHECK_EQ(sd_ledger_begin(l), SD_OK);
        uint32_t x = 77;
        CHECK_EQ(sd_pos_cache_append(c, &x), SD_OK);
        CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_TARGET, 1), SD_OK);
        CHECK_EQ(sd_ledger_resolve(l, 1), SD_OK);
        CHECK(memcmp(sd_pos_cache_row(c, 5), &x, 4) == 0);

        /* keep == 0 (abort) drops every speculative row */
        CHECK_EQ(sd_ledger_begin(l), SD_OK);
        CHECK_EQ(sd_pos_cache_append(c, &x), SD_OK);
        CHECK_EQ(sd_pos_cache_append(c, &x), SD_OK);
        CHECK_EQ(sd_ledger_abort(l), SD_OK);
        CHECK_EQ(sd_pos_cache_visible(c), 6);
        CHECK_EQ(sd_pos_cache_committed(c), 6);
        CHECK(!sd_ledger_is_open(l));

        /* capacity */
        CHECK_EQ(sd_ledger_begin(l), SD_OK);
        CHECK_EQ(sd_pos_cache_append(c, &x), SD_OK);
        CHECK_EQ(sd_pos_cache_append(c, &x), SD_OK);
        CHECK_EQ(sd_pos_cache_append(c, &x), SD_ERR_CAPACITY);
        CHECK_EQ(sd_pos_cache_visible(c), 8);
        CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_TARGET, 2), SD_OK);
        CHECK_EQ(sd_ledger_resolve(l, 2), SD_OK);
        CHECK_EQ(sd_pos_cache_committed(c), 8);
        sd_ledger_destroy(l);
        sd_pos_cache_destroy(c);
    }
    CHECK(sd_pos_cache_create(0, 4, 0) == NULL);
    CHECK(sd_pos_cache_create(4, 0, 0) == NULL);
    CHECK(sd_pos_cache_create(SIZE_MAX / 2, 4, 0) == NULL);
}

static void test_roles_and_keep(void) {
    /* target consumed 5 inputs, draft 3: keep clamps per role */
    for (uint32_t keep = 0; keep <= 5; keep++) {
        sd_pos_cache *t = sd_pos_cache_create(4, 16, 1), *d = sd_pos_cache_create(4, 16, 1);
        sd_ledger *l = sd_ledger_create();
        CHECK_EQ(sd_ledger_add(l, "target-kv", SD_ROLE_TARGET, &sd_pos_cache_ops, t), SD_OK);
        CHECK_EQ(sd_ledger_add(l, "draft-kv", SD_ROLE_DRAFT, &sd_pos_cache_ops, d), SD_OK);
        CHECK_EQ(sd_ledger_begin(l), SD_OK);
        for (uint32_t i = 0; i < 5; i++) sd_pos_cache_append(t, &i);
        for (uint32_t i = 0; i < 3; i++) sd_pos_cache_append(d, &i);
        CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_TARGET, 5), SD_OK);
        CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_DRAFT, 3), SD_OK);
        CHECK_EQ(sd_ledger_resolve(l, keep), SD_OK);
        CHECK_EQ(sd_pos_cache_committed(t), keep);
        CHECK_EQ(sd_pos_cache_committed(d), keep < 3 ? keep : 3);
        CHECK_EQ(sd_pos_cache_visible(t), sd_pos_cache_committed(t));
        CHECK_EQ(sd_pos_cache_visible(d), sd_pos_cache_committed(d));
        sd_ledger_destroy(l);
        sd_pos_cache_destroy(t);
        sd_pos_cache_destroy(d);
    }
}

static void test_protocol(void) {
    sd_pos_cache *t = sd_pos_cache_create(4, 16, 1), *d = sd_pos_cache_create(4, 16, 1);
    sd_ledger *l = sd_ledger_create();
    CHECK_EQ(sd_ledger_add(l, NULL, SD_ROLE_TARGET, &sd_pos_cache_ops, t), SD_ERR_ARG);
    CHECK_EQ(sd_ledger_add(l, "x", (sd_role)7, &sd_pos_cache_ops, t), SD_ERR_ARG);
    sd_component_ops no_resolve = {NULL, NULL};
    CHECK_EQ(sd_ledger_add(l, "x", SD_ROLE_TARGET, &no_resolve, t), SD_ERR_ARG);
    CHECK_EQ(sd_ledger_add(l, "target-kv", SD_ROLE_TARGET, &sd_pos_cache_ops, t), SD_OK);
    CHECK_EQ(sd_ledger_add(l, "draft-kv", SD_ROLE_DRAFT, &sd_pos_cache_ops, d), SD_OK);

    CHECK_EQ(sd_ledger_resolve(l, 0), SD_ERR_STATE); /* nothing open */
    CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_TARGET, 1), SD_ERR_STATE);
    CHECK_EQ(sd_ledger_abort(l), SD_OK);             /* idle abort is a no-op */

    CHECK_EQ(sd_ledger_begin(l), SD_OK);
    CHECK_EQ(sd_ledger_begin(l), SD_ERR_STATE);      /* double begin changes nothing */
    CHECK(sd_ledger_is_open(l));
    CHECK_EQ(sd_ledger_add(l, "late", SD_ROLE_TARGET, &sd_pos_cache_ops, t), SD_ERR_STATE);
    uint32_t x = 1;
    sd_pos_cache_append(t, &x);
    sd_pos_cache_append(t, &x);
    sd_pos_cache_append(d, &x);
    CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_TARGET, 2), SD_OK);
    /* draft never reported: resolve refuses and leaves the round open and intact */
    CHECK_EQ(sd_ledger_resolve(l, 1), SD_ERR_STATE);
    CHECK(sd_ledger_is_open(l));
    CHECK_EQ(sd_pos_cache_visible(t), 2);
    CHECK_EQ(sd_pos_cache_committed(t), 0);
    CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_DRAFT, 1), SD_OK);
    CHECK_EQ(sd_ledger_resolve(l, 1), SD_OK);
    CHECK_EQ(sd_pos_cache_committed(t), 1);
    CHECK_EQ(sd_pos_cache_committed(d), 1);

    /* an executor that mis-reports its count is caught, never trusted */
    CHECK_EQ(sd_ledger_begin(l), SD_OK);
    sd_pos_cache_append(t, &x);
    sd_pos_cache_append(t, &x);
    CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_TARGET, 3), SD_OK); /* really 2 */
    CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_DRAFT, 0), SD_OK);
    CHECK_EQ(sd_ledger_resolve(l, 3), SD_ERR_STATE);
    CHECK(sd_ledger_failed(l) != NULL);
    CHECK(strcmp(sd_ledger_failed(l), "target-kv") == 0);
    CHECK_EQ(sd_ledger_begin(l), SD_ERR_STATE);      /* failed ledger refuses rounds */
    CHECK_EQ(sd_ledger_abort(l), SD_ERR_STATE);

    sd_ledger_destroy(l);
    sd_pos_cache_destroy(t);
    sd_pos_cache_destroy(d);
}

typedef struct {
    int begin_rc;
    int begins, resolves;
    uint32_t last_consumed, last_keep;
    int resolve_rc;
} probe;

static int probe_begin(void *c) { probe *p = c; p->begins++; return p->begin_rc; }
static int probe_resolve(void *c, uint32_t consumed, uint32_t keep) {
    probe *p = c;
    p->resolves++;
    p->last_consumed = consumed;
    p->last_keep = keep;
    return p->resolve_rc;
}
static const sd_component_ops probe_ops = {probe_begin, probe_resolve};

static void test_failures(void) {
    /* begin failure restores components that already began */
    sd_ledger *l = sd_ledger_create();
    probe a = {0, 0, 0, 0, 0, 0}, b = {-1, 0, 0, 0, 0, 0}, c = {0, 0, 0, 0, 0, 0};
    CHECK_EQ(sd_ledger_add(l, "a", SD_ROLE_TARGET, &probe_ops, &a), SD_OK);
    CHECK_EQ(sd_ledger_add(l, "b", SD_ROLE_TARGET, &probe_ops, &b), SD_OK);
    CHECK_EQ(sd_ledger_add(l, "c", SD_ROLE_DRAFT, &probe_ops, &c), SD_OK);
    CHECK_EQ(sd_ledger_begin(l), SD_ERR_STATE);
    CHECK(!sd_ledger_is_open(l));
    CHECK(sd_ledger_failed(l) == NULL);
    CHECK_EQ(a.begins, 1);
    CHECK_EQ(a.resolves, 1);
    CHECK_EQ(a.last_consumed, 0);
    CHECK_EQ(a.last_keep, 0);
    CHECK_EQ(c.begins, 0); /* never reached */
    CHECK_EQ(c.resolves, 0);
    b.begin_rc = 0;
    CHECK_EQ(sd_ledger_begin(l), SD_OK); /* a transient begin failure is recoverable */
    CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_TARGET, 4), SD_OK);
    CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_DRAFT, 2), SD_OK);
    CHECK_EQ(sd_ledger_resolve(l, 3), SD_OK);
    CHECK_EQ(a.last_consumed, 4);
    CHECK_EQ(a.last_keep, 3);
    CHECK_EQ(c.last_consumed, 2);
    CHECK_EQ(c.last_keep, 2);
    sd_ledger_destroy(l);

    /* a failing resolve does not stop the others and poisons the ledger */
    l = sd_ledger_create();
    probe p1 = {0, 0, 0, 0, 0, 0}, p2 = {0, 0, 0, 0, 0, -1}, p3 = {0, 0, 0, 0, 0, 0};
    CHECK_EQ(sd_ledger_add(l, "p1", SD_ROLE_TARGET, &probe_ops, &p1), SD_OK);
    CHECK_EQ(sd_ledger_add(l, "p2", SD_ROLE_TARGET, &probe_ops, &p2), SD_OK);
    CHECK_EQ(sd_ledger_add(l, "p3", SD_ROLE_TARGET, &probe_ops, &p3), SD_OK);
    CHECK_EQ(sd_ledger_begin(l), SD_OK);
    CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_TARGET, 2), SD_OK);
    CHECK_EQ(sd_ledger_resolve(l, 1), SD_ERR_STATE);
    CHECK_EQ(p1.resolves, 1);
    CHECK_EQ(p2.resolves, 1);
    CHECK_EQ(p3.resolves, 1);
    CHECK(strcmp(sd_ledger_failed(l), "p2") == 0);
    CHECK_EQ(sd_ledger_begin(l), SD_ERR_STATE);
    sd_ledger_destroy(l);

    /* abort reaches every component with keep 0 even if the executor never reported */
    l = sd_ledger_create();
    probe q = {0, 0, 0, 0, 0, 0};
    CHECK_EQ(sd_ledger_add(l, "q", SD_ROLE_TARGET, &probe_ops, &q), SD_OK);
    CHECK_EQ(sd_ledger_begin(l), SD_OK);
    CHECK_EQ(sd_ledger_abort(l), SD_OK);
    CHECK_EQ(q.resolves, 1);
    CHECK_EQ(q.last_keep, 0);
    sd_ledger_destroy(l);
}

static void test_rec_state_modes(void) {
    uint32_t in[8] = {3, 1, 4, 1, 5, 9, 2, 6};
    for (int mode = 0; mode < 2; mode++) {
        for (uint32_t consumed = 0; consumed <= 8; consumed++) {
            for (uint32_t keep = 0; keep <= consumed; keep++) {
                replay_ctx rc = {{0}, 0};
                memcpy(rc.inputs, in, sizeof in);
                sd_rec_state *r = sd_rec_state_create(8, mode ? 8 : 0, mode ? NULL : replay, &rc);
                CHECK(r != NULL);
                /* committed history before the round */
                for (uint32_t i = 0; i < 5; i++) rec_apply(r, 100 + i);
                uint64_t pre = rec_value(r);
                sd_ledger *l = sd_ledger_create();
                CHECK_EQ(sd_ledger_add(l, "dn", SD_ROLE_TARGET, &sd_rec_state_ops, r), SD_OK);
                CHECK_EQ(sd_ledger_begin(l), SD_OK);
                for (uint32_t j = 0; j < consumed; j++) {
                    rec_apply(r, in[j]);
                    if (mode) CHECK_EQ(sd_rec_state_checkpoint(r, j + 1), SD_OK);
                }
                CHECK_EQ(rec_value(r), after(pre, in, consumed));
                CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_TARGET, consumed), SD_OK);
                CHECK_EQ(sd_ledger_resolve(l, keep), SD_OK);
                CHECK_EQ(rec_value(r), after(pre, in, keep)); /* exactly as if only `keep` inputs ran */
                sd_ledger_destroy(l);
                sd_rec_state_destroy(r);
            }
        }
    }
}

static void test_rec_state_errors(void) {
    replay_ctx rc = {{0}, 0};
    CHECK(sd_rec_state_create(8, 0, NULL, NULL) == NULL);      /* snapshot mode needs replay */
    CHECK(sd_rec_state_create(0, 4, NULL, NULL) == NULL);
    sd_rec_state *snap = sd_rec_state_create(8, 0, replay, &rc);
    CHECK_EQ(sd_rec_state_checkpoint(snap, 1), SD_ERR_ARG);   /* snapshot mode has no slots */
    sd_rec_state_destroy(snap);

    sd_rec_state *cp = sd_rec_state_create(8, 2, NULL, NULL);
    CHECK_EQ(sd_rec_state_checkpoint(cp, 0), SD_ERR_ARG);
    CHECK_EQ(sd_rec_state_checkpoint(cp, 3), SD_ERR_ARG);

    /* partial keep with a slot the executor never wrote fails loudly */
    sd_ledger *l = sd_ledger_create();
    CHECK_EQ(sd_ledger_add(l, "dn", SD_ROLE_TARGET, &sd_rec_state_ops, cp), SD_OK);
    CHECK_EQ(sd_ledger_begin(l), SD_OK);
    rec_apply(cp, 1);
    rec_apply(cp, 2);
    rec_apply(cp, 3);
    CHECK_EQ(sd_rec_state_checkpoint(cp, 1), SD_OK);
    CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_TARGET, 3), SD_OK);
    CHECK_EQ(sd_ledger_resolve(l, 2), SD_ERR_STATE);
    CHECK(sd_ledger_failed(l) != NULL);
    sd_ledger_destroy(l);
    sd_rec_state_destroy(cp);

    /* checkpoint slots never carry over between rounds */
    cp = sd_rec_state_create(8, 4, NULL, NULL);
    l = sd_ledger_create();
    CHECK_EQ(sd_ledger_add(l, "dn", SD_ROLE_TARGET, &sd_rec_state_ops, cp), SD_OK);
    CHECK_EQ(sd_ledger_begin(l), SD_OK);
    rec_apply(cp, 9);
    CHECK_EQ(sd_rec_state_checkpoint(cp, 1), SD_OK);
    CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_TARGET, 1), SD_OK);
    CHECK_EQ(sd_ledger_resolve(l, 1), SD_OK);
    CHECK_EQ(sd_ledger_begin(l), SD_OK);
    rec_apply(cp, 8);
    rec_apply(cp, 7);
    CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_TARGET, 2), SD_OK);
    CHECK_EQ(sd_ledger_resolve(l, 1), SD_ERR_STATE); /* slot 1 is stale from the last round */
    sd_ledger_destroy(l);
    sd_rec_state_destroy(cp);
}

typedef struct {
    sd_pos_cache *kv;
    sd_rec_state *rec;
    uint32_t base, n;
} executor;

static void *run_executor(void *arg) {
    executor *e = arg;
    for (uint32_t i = 0; i < e->n; i++) {
        uint32_t tok = e->base + i;
        rec_apply(e->rec, tok);
        sd_pos_cache_append(e->kv, &tok);
        sd_rec_state_checkpoint(e->rec, i + 1);
    }
    return NULL;
}

/* Draft and target executors run at the same time between begin and resolve on
 * disjoint components; resolve is the single join point. */
static void test_parallel_executors(void) {
    executor t = {sd_pos_cache_create(4, 4096, 1), sd_rec_state_create(8, 16, NULL, NULL), 0, 0};
    executor d = {sd_pos_cache_create(4, 4096, 1), sd_rec_state_create(8, 16, NULL, NULL), 0, 0};
    sd_ledger *l = sd_ledger_create();
    CHECK_EQ(sd_ledger_add(l, "t-kv", SD_ROLE_TARGET, &sd_pos_cache_ops, t.kv), SD_OK);
    CHECK_EQ(sd_ledger_add(l, "t-rec", SD_ROLE_TARGET, &sd_rec_state_ops, t.rec), SD_OK);
    CHECK_EQ(sd_ledger_add(l, "d-kv", SD_ROLE_DRAFT, &sd_pos_cache_ops, d.kv), SD_OK);
    CHECK_EQ(sd_ledger_add(l, "d-rec", SD_ROLE_DRAFT, &sd_rec_state_ops, d.rec), SD_OK);
    uint64_t tv = 0, dv = 0;
    uint64_t seed = 99;
    size_t committed_t = 0, committed_d = 0;
    for (int round = 0; round < 200; round++) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        uint32_t nt = 1 + (uint32_t)((seed >> 33) % 9), nd = (uint32_t)((seed >> 40) % 8);
        uint32_t keep = 1 + (uint32_t)((seed >> 50) % nt);
        t.base = 1000 * round;
        t.n = nt;
        d.base = 5000 * round;
        d.n = nd;
        CHECK_EQ(sd_ledger_begin(l), SD_OK);
        pthread_t th;
        CHECK_EQ(pthread_create(&th, NULL, run_executor, &d), 0);
        run_executor(&t);
        CHECK_EQ(pthread_join(th, NULL), 0);
        CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_TARGET, nt), SD_OK);
        CHECK_EQ(sd_ledger_consumed(l, SD_ROLE_DRAFT, nd), SD_OK);
        CHECK_EQ(sd_ledger_resolve(l, keep), SD_OK);
        uint32_t tin[16], din[16];
        for (uint32_t i = 0; i < 16; i++) tin[i] = t.base + i, din[i] = d.base + i;
        tv = after(tv, tin, keep);
        uint32_t dkeep = nd < keep ? nd : keep;
        dv = after(dv, din, dkeep);
        committed_t += keep;
        committed_d += dkeep;
        CHECK_EQ(rec_value(t.rec), tv);
        CHECK_EQ(rec_value(d.rec), dv);
        CHECK_EQ(sd_pos_cache_committed(t.kv), committed_t);
        CHECK_EQ(sd_pos_cache_committed(d.kv), committed_d);
        CHECK_EQ(sd_pos_cache_visible(t.kv), committed_t);
        CHECK_EQ(sd_pos_cache_visible(d.kv), committed_d);
        if (g_failures) break;
    }
    sd_ledger_destroy(l);
    sd_pos_cache_destroy(t.kv);
    sd_pos_cache_destroy(d.kv);
    sd_rec_state_destroy(t.rec);
    sd_rec_state_destroy(d.rec);
}

int main(void) {
    test_pos_cache();
    test_roles_and_keep();
    test_protocol();
    test_failures();
    test_rec_state_modes();
    test_rec_state_errors();
    test_parallel_executors();
    return check_report("test_state");
}
