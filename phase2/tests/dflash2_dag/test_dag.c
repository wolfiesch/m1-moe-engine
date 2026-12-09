/* df2_dag: levels against a brute-force oracle, barrier lists, capacity overflow. */
#include "df2_dag.h"

#include <stdio.h>
#include <stdlib.h>

static int failures;
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond);                         \
            ++failures;                                                                   \
        }                                                                                 \
    } while (0)

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(uint32_t n) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (uint32_t)((rng >> 11) % n);
}

static int conflict(const df2_dag *d, uint32_t a, uint32_t b) {
    for (uint32_t i = 0; i < d->n_acc[a]; ++i)
        for (uint32_t j = 0; j < d->n_acc[b]; ++j) {
            const df2_access *x = &d->acc[a][i], *y = &d->acc[b][j];
            if (x->res == y->res && (x->write || y->write) && x->lo < y->hi && y->lo < x->hi) return 1;
        }
    return 0;
}

/* Brute force: level(i) = 1 + max level(j < i, conflict). Compared to the incremental structure. */
static void check_against_oracle(const df2_dag *d) {
    uint16_t want[DF2_DAG_MAX_OPS];
    for (uint32_t i = 0; i < d->n_ops; ++i) {
        want[i] = 0;
        for (uint32_t j = 0; j < i; ++j)
            if (conflict(d, i, j) && want[j] + 1 > want[i]) want[i] = (uint16_t)(want[j] + 1);
        CHECK(want[i] == d->level[i]);
    }
    /* Executing level by level reproduces program order for every conflicting pair, and no level holds one. */
    uint32_t pos[DF2_DAG_MAX_OPS];
    for (uint32_t k = 0; k < d->n_ops; ++k) pos[d->order[k]] = k;
    for (uint32_t i = 0; i < d->n_ops; ++i)
        for (uint32_t j = 0; j < i; ++j) {
            if (conflict(d, i, j)) CHECK(pos[j] < pos[i] && d->level[j] < d->level[i]);
        }
    for (uint32_t l = 0; l < d->n_levels; ++l)
        for (uint32_t a = d->level_start[l]; a < d->level_start[l + 1]; ++a) {
            CHECK(d->level[d->order[a]] == l);
            for (uint32_t b = a + 1; b < d->level_start[l + 1]; ++b) {
                CHECK(!conflict(d, d->order[a], d->order[b]));
                CHECK(d->order[a] < d->order[b]); /* program order inside a level */
            }
        }
    CHECK(d->level_start[d->n_levels] == d->n_ops);
}

static void test_basic(void) {
    static df2_dag d;
    int A, B, C;
    df2_dag_reset(&d);
    const df2_access w0[] = {{&A, 0, 100, 1}};
    const df2_access r0[] = {{&A, 0, 50, 0}, {&B, 0, 10, 1}};
    const df2_access r1[] = {{&A, 50, 100, 0}, {&C, 0, 10, 1}};
    const df2_access w1[] = {{&A, 20, 30, 1}};
    const df2_access r2[] = {{&B, 0, 10, 0}, {&C, 0, 10, 0}};
    CHECK(df2_dag_add(&d, w0, 1) == 0);
    CHECK(df2_dag_add(&d, r0, 2) == 1);
    CHECK(df2_dag_add(&d, r1, 2) == 2);
    CHECK(df2_dag_add(&d, w1, 1) == 3); /* WAR against both readers? only r0 overlaps [20,30) */
    CHECK(df2_dag_add(&d, r2, 2) == 4);
    CHECK(d.level[0] == 0 && d.level[1] == 1 && d.level[2] == 1);
    CHECK(d.level[3] == 2); /* after r0 (level 1): WAR; r1 is disjoint */
    CHECK(d.level[4] == 2); /* after the writers of B and C, level 1 */
    df2_dag_finalize(&d);
    CHECK(d.n_levels == 3);
    check_against_oracle(&d);
    const void *res[8];
    uint32_t n = df2_dag_barrier(&d, 1, res, 8); /* writers at level 0 (A) and level 1 (B, C) */
    CHECK(n == 3 && res[0] == &A && res[1] == &B && res[2] == &C);
    n = df2_dag_barrier(&d, 2, res, 8); /* writers at level 1 (B, C) and level 2 (A) */
    CHECK(n == 3 && res[0] == &B && res[1] == &C && res[2] == &A);
    n = df2_dag_barrier(&d, 2, res, 1); /* does not fit */
    CHECK(n == 3 && res[0] == &B);
}

static void test_independent_ops_share_a_level(void) {
    static df2_dag d;
    static int buf[16];
    df2_dag_reset(&d);
    for (int i = 0; i < 10; ++i) {
        const df2_access a[] = {{&buf[i], 0, 64, 1}};
        CHECK(df2_dag_add(&d, a, 1) == i);
    }
    df2_dag_finalize(&d);
    CHECK(d.n_levels == 1 && d.level_start[1] == 10);
    /* Many readers of one producer, then a consumer of all their outputs. */
    df2_dag_reset(&d);
    const df2_access prod[] = {{&buf[0], 0, 64, 1}};
    df2_dag_add(&d, prod, 1);
    for (int i = 1; i <= 8; ++i) {
        const df2_access a[] = {{&buf[0], 0, 64, 0}, {&buf[i], 0, 64, 1}};
        df2_dag_add(&d, a, 2);
    }
    df2_access cons[8];
    for (int i = 0; i < 8; ++i) cons[i] = (df2_access){&buf[i + 1], 0, 64, 0};
    df2_dag_add(&d, cons, 8);
    df2_dag_finalize(&d);
    CHECK(d.n_levels == 3 && d.level[9] == 2);
    check_against_oracle(&d);
}

static void test_zero_length_and_self_overlap(void) {
    static df2_dag d;
    int A;
    df2_dag_reset(&d);
    const df2_access z[] = {{&A, 5, 5, 1}};
    CHECK(df2_dag_add(&d, z, 1) == 0 && d.n_acc[0] == 0 && d.level[0] == 0);
    /* An op reading and writing overlapping ranges of one resource does not depend on itself. */
    const df2_access rw[] = {{&A, 0, 64, 0}, {&A, 0, 64, 1}};
    CHECK(df2_dag_add(&d, rw, 2) == 1 && d.level[1] == 0);
    const df2_access rd[] = {{&A, 8, 9, 0}};
    CHECK(df2_dag_add(&d, rd, 1) == 2 && d.level[2] == 1);
}

static void test_random(void) {
    static df2_dag d;
    static int res[6];
    for (int round = 0; round < 3000; ++round) {
        df2_dag_reset(&d);
        const uint32_t ops = 1 + rnd(120);
        for (uint32_t i = 0; i < ops; ++i) {
            df2_access a[5];
            const uint32_t n = 1 + rnd(5);
            for (uint32_t k = 0; k < n; ++k) {
                const uint64_t lo = rnd(8) * 16;
                a[k] = (df2_access){&res[rnd(6)], lo, lo + 16 * (1 + rnd(4)), (uint8_t)(rnd(3) == 0)};
            }
            CHECK(df2_dag_add(&d, a, n) == (int)i);
        }
        df2_dag_finalize(&d);
        check_against_oracle(&d);
        /* Barrier lists contain exactly the resources written at the level before or at the level itself. */
        for (uint32_t l = 1; l < d.n_levels; ++l) {
            const void *got[DF2_DAG_MAX_RES];
            const uint32_t n = df2_dag_barrier(&d, l, got, DF2_DAG_MAX_RES);
            uint32_t want = 0;
            for (uint32_t r = 0; r < 6; ++r) {
                int written = 0;
                for (uint32_t i = 0; i < d.n_ops && !written; ++i) {
                    if (d.level[i] != l - 1 && d.level[i] != l) continue;
                    for (uint32_t k = 0; k < d.n_acc[i]; ++k)
                        if (d.acc[i][k].write && d.acc[i][k].res == &res[r]) written = 1;
                }
                want += written;
            }
            CHECK(n == want);
            for (uint32_t i = 0; i < n; ++i)
                for (uint32_t j = i + 1; j < n; ++j) CHECK(got[i] != got[j]);
        }
    }
}

static void test_overflow(void) {
    static df2_dag d;
    static int buf[DF2_DAG_MAX_RES + 2];
    df2_dag_reset(&d);
    for (int i = 0; i < DF2_DAG_MAX_RES; ++i) {
        const df2_access a[] = {{&buf[i], 0, 8, 1}};
        CHECK(df2_dag_add(&d, a, 1) == i);
    }
    const df2_access over[] = {{&buf[DF2_DAG_MAX_RES], 0, 8, 1}};
    CHECK(df2_dag_add(&d, over, 1) == -1 && d.overflow);
    const df2_access again[] = {{&buf[0], 0, 8, 0}};
    CHECK(df2_dag_add(&d, again, 1) == -1); /* sticky */
    df2_dag_reset(&d);
    CHECK(!d.overflow && df2_dag_add(&d, again, 1) == 0);
    /* Op capacity */
    df2_dag_reset(&d);
    for (int i = 0; i < DF2_DAG_MAX_OPS; ++i) CHECK(df2_dag_add(&d, again, 1) == i);
    CHECK(df2_dag_add(&d, again, 1) == -1 && d.overflow);
    /* Too many accesses on one op */
    df2_dag_reset(&d);
    df2_access many[DF2_DAG_MAX_ACCESS + 1];
    for (int i = 0; i <= DF2_DAG_MAX_ACCESS; ++i) many[i] = (df2_access){&buf[0], (uint64_t)i * 8, (uint64_t)i * 8 + 8, 0};
    CHECK(df2_dag_add(&d, many, DF2_DAG_MAX_ACCESS + 1) == -1 && d.overflow);
}

/* A long chain of overlapping writes must not exhaust the entry pool (superseded entries are recycled). */
static void test_entry_recycling(void) {
    static df2_dag d;
    int A;
    df2_dag_reset(&d);
    for (int i = 0; i < DF2_DAG_MAX_OPS; ++i) {
        const df2_access a[] = {{&A, 0, 4096, 1}, {&A, 0, 64, 0}};
        CHECK(df2_dag_add(&d, a, 2) == i);
    }
    CHECK(!d.overflow && d.n_pool < 16);
    df2_dag_finalize(&d);
    CHECK(d.n_levels == DF2_DAG_MAX_OPS);
}

int main(void) {
    test_basic();
    test_independent_ops_share_a_level();
    test_zero_length_and_self_overlap();
    test_random();
    test_overflow();
    test_entry_recycling();
    if (failures) {
        printf("test_dag: %d failures\n", failures);
        return 1;
    }
    printf("test_dag: ok\n");
    return 0;
}
