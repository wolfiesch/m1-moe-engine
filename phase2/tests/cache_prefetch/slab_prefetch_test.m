/* White-box policy test for the whole-expert prefetch support in the slab cache.
 * Runs locally against synthetic file-backed experts (no model pack, no engine):
 *   bash phase2/tests/cache_prefetch/run.sh
 * slab.m is included, not linked, so the test can drive the static IO queue helpers. */
#import "../../../src/cache/slab.m"

#include <stdio.h>

enum { STRIDE = 16384, RECORDS = 96, SLOTS = 16 };
static int failures;
#define CHECK(cond) do { if (!(cond)) { ++failures; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

static int data_fd;

static struct slab_source lo_source(uint32_t e) {
    return (struct slab_source){.fd = data_fd, .offset = (uint64_t)e * STRIDE};
}
static struct slab_source hi_source(uint32_t e) {
    return (struct slab_source){.fd = data_fd, .offset = (uint64_t)(RECORDS + e) * STRIDE};
}
static struct expert_key key(uint32_t e) { return (struct expert_key){.layer = 3, .expert = e}; }

static q4_slab *make_slab(unsigned workers) {
    q4_slab *s = NULL;
    q4_slab_options o = {.mem_budget_bytes = 64ull << 20, .io_workers = workers};
    int err = slab_create(NULL, MTLCreateSystemDefaultDevice(), &o, STRIDE, STRIDE, SLOTS, false, &s);
    if (err) { fprintf(stderr, "slab_create: %d\n", err); exit(2); }
    return s;
}

static void prefetch(q4_slab *s, uint32_t e) {
    const struct slab_source hi = hi_source(e);
    slab_prefetch_locked(s, key(e), lo_source(e), &hi);
}
static uint32_t demand(q4_slab *s, uint32_t e, enum slab_access *access) {
    const struct slab_source hi = hi_source(e);
    uint32_t slot = NONE;
    int err = slab_acquire_locked(s, key(e), lo_source(e), &hi, false, false, true, true, NULL, access, &slot, NULL);
    CHECK(!err);
    return slot;
}
/* An unpinned, non-urgent request: a prediction such as q4_bitcache_prefetch. */
static void predict(q4_slab *s, uint32_t e) {
    const struct slab_source hi = hi_source(e);
    enum slab_access access;
    uint32_t slot = NONE;
    CHECK(!slab_acquire_locked(s, key(e), lo_source(e), &hi, false, false, false, true, NULL, &access, &slot, NULL));
}
static void wait_idle(q4_slab *s) {
    pthread_mutex_lock(&s->lock);
    while (s->io_pending) pthread_cond_wait(&s->changed, &s->lock);
    pthread_mutex_unlock(&s->lock);
}
static bool present(q4_slab *s, uint32_t e) { return s->lookup[find_bucket(s, key(e))] != NONE; }

static void test_unconfigured_is_noop(void) {
    q4_slab *s = make_slab(4);
    pthread_mutex_lock(&s->lock);
    prefetch(s, 1);
    slab_prefetch_protect_locked(s, key(1));
    CHECK(!present(s, 1));
    CHECK(s->pf_stats.issued == 0 && s->io_pending == 0);
    pthread_mutex_unlock(&s->lock);
    CHECK(slab_prefetch_configure(s, 0, 2) == EINVAL);
    q4_slab_destroy(s);
}

static void test_caps_and_accounting(void) {
    q4_slab *s = make_slab(4);
    CHECK(slab_prefetch_configure(s, 8, 99) == 0);
    q4_slab_prefetch_stats st = slab_prefetch_get_stats(s);
    CHECK(st.pf_cap == SLOTS / 4);        /* clamped to a quarter of the slots */
    CHECK(st.bg_cap == 3);                /* one of four workers is always left for urgent reads */
    CHECK(st.unit_bytes == 2 * STRIDE);
    CHECK(slab_prefetch_configure(s, 8, 2) == 0);
    CHECK(slab_prefetch_get_stats(s).bg_cap == 2);

    slab_prefetch_begin_forward(s);
    pthread_mutex_lock(&s->lock);
    for (uint32_t e = 0; e < 6; ++e) prefetch(s, e);
    prefetch(s, 0);                       /* already loading: no second read */
    pthread_mutex_unlock(&s->lock);
    st = slab_prefetch_get_stats(s);
    CHECK(st.issued == 4 && st.skipped_cap == 2 && st.live == 4 && st.live_peak == 4);
    CHECK(st.inflight_hits == 1 || st.inflight_hits == 0); /* a worker may already have finished key 0 */
    wait_idle(s);
    st = slab_prefetch_get_stats(s);
    CHECK(st.completed == 4);

    /* Consumed by an exact request: useful_ready, bytes land in the slot, no new read. */
    pthread_mutex_lock(&s->lock);
    enum slab_access access;
    uint32_t slot = demand(s, 2, &access);
    CHECK(access == SLAB_READY);
    CHECK(s->data[(size_t)slot * STRIDE] == 3 && s->hi_data[(size_t)slot * STRIDE] == RECORDS + 2 + 1);
    CHECK(s->pf_stats.useful_ready == 1 && s->pf_stats.live == 3);
    pthread_mutex_unlock(&s->lock);

    /* Resident predictions are touched, not re-read. */
    slab_prefetch_begin_forward(s);       /* flushes the three unconsumed slots */
    st = slab_prefetch_get_stats(s);
    CHECK(st.wasted == 3 && st.live == 0);
    pthread_mutex_lock(&s->lock);
    CHECK(s->q_tail[SLAB_QUEUE_SMALL] != NONE && !s->slots[s->q_tail[SLAB_QUEUE_SMALL]].pf);
    prefetch(s, 2);
    CHECK(s->pf_stats.resident_hits == 1 && s->pf_stats.issued == 4);
    pthread_mutex_unlock(&s->lock);

    /* A request that finds the read still queued promotes it: useful_late. */
    slab_prefetch_begin_forward(s);
    pthread_mutex_lock(&s->lock);
    prefetch(s, 40);
    access = SLAB_READY;
    demand(s, 40, &access);
    CHECK(access == SLAB_PROMOTED || access == SLAB_PENDING || access == SLAB_READY);
    CHECK(s->pf_stats.useful_late + s->pf_stats.useful_ready == 2);
    CHECK(s->pf_stats.live == 0);
    pthread_mutex_unlock(&s->lock);
    wait_idle(s);

    /* clear_stats keeps the gauge. */
    slab_prefetch_clear_stats(s);
    st = slab_prefetch_get_stats(s);
    CHECK(st.issued == 0 && st.useful_ready == 0 && st.live == 0);
    q4_slab_destroy(s);
}

static void test_background_cap_and_urgent_priority(void) {
    q4_slab *s = make_slab(4);
    CHECK(slab_prefetch_configure(s, 8, 2) == 0);
    slab_prefetch_begin_forward(s);
    pthread_mutex_lock(&s->lock); /* workers cannot pop while the test holds the lock */
    for (uint32_t e = 20; e < 24; ++e) prefetch(s, e);
    CHECK(s->pf_stats.issued == 4);
    uint32_t a = io_pop(s), b = io_pop(s), c = io_pop(s);
    CHECK(a != NONE && b != NONE);
    CHECK(c == NONE && s->bg_active == 2);       /* cap reached: remaining background reads wait */
    enum slab_access access;
    uint32_t u = demand(s, 30, &access);
    CHECK(access == SLAB_QUEUED);
    uint32_t got = io_pop(s);                    /* urgent dispatches despite the cap and queued prefetches */
    CHECK(got == u);
    CHECK(s->pf_stats.urgent_over_bg == 1);
    /* A request for a prefetch nobody has started jumps the queue. */
    uint32_t queued = s->io_queue[LANE_BACKGROUND].head;
    CHECK(queued != NONE);
    enum slab_access promoted;
    demand(s, s->slots[queued].key.expert, &promoted);
    CHECK(promoted == SLAB_PROMOTED);
    CHECK(s->io_queue[LANE_URGENT].head == queued);
    CHECK(s->pf_stats.useful_late == 1);
    pthread_mutex_unlock(&s->lock);
    q4_slab_destroy(s);
}

static void test_never_evicts_current_forward(void) {
    q4_slab *s = make_slab(4);
    CHECK(slab_prefetch_configure(s, 4, 2) == 0);
    pthread_mutex_lock(&s->lock);
    for (uint32_t e = 50; e < 50 + SLOTS; ++e) { enum slab_access a; demand(s, e, &a); }
    CHECK(s->free_slot == NONE);
    pthread_mutex_unlock(&s->lock);
    wait_idle(s);

    pthread_mutex_lock(&s->lock);
    prefetch(s, 5);                              /* every slot was touched in this forward */
    CHECK(s->pf_stats.skipped_nospace == 1 && s->pf_stats.evictions == 0 && !present(s, 5));
    pthread_mutex_unlock(&s->lock);

    slab_prefetch_begin_forward(s);
    pthread_mutex_lock(&s->lock);
    prefetch(s, 5);                              /* previous forward's oldest expert is the victim */
    CHECK(s->pf_stats.evictions == 1 && present(s, 5) && !present(s, 50) && present(s, 51));
    for (uint32_t e = 52; e < 50 + SLOTS; ++e) slab_prefetch_protect_locked(s, key(e));
    pthread_mutex_unlock(&s->lock);
    wait_idle(s);

    slab_prefetch_begin_forward(s);              /* key 5 is unconsumed: wasted, demoted to the Small tail */
    pthread_mutex_lock(&s->lock);
    CHECK(s->pf_stats.wasted == 1 && s->slots[s->q_tail[SLAB_QUEUE_SMALL]].key.expert == 5);
    for (uint32_t e = 52; e < 50 + SLOTS; ++e) slab_prefetch_protect_locked(s, key(e));
    prefetch(s, 6);                              /* victim: key 5 (tail) */
    CHECK(!present(s, 5) && present(s, 6) && present(s, 51) && s->pf_stats.evictions == 2);
    CHECK(!ghost_peek(s, key(5)));               /* never demanded: not remembered */
    prefetch(s, 7);                              /* victims left: 51 (unprotected) */
    CHECK(!present(s, 51) && present(s, 7) && s->pf_stats.evictions == 3);
    prefetch(s, 8);                              /* the rest are protected or just touched */
    CHECK(!present(s, 8) && s->pf_stats.skipped_nospace == 2);
    for (uint32_t e = 52; e < 50 + SLOTS; ++e) CHECK(present(s, e));
    pthread_mutex_unlock(&s->lock);
    wait_idle(s);
    q4_slab_destroy(s);
}

static void test_admission_credit(void) {
    /* Repeated predictions earn no credit: the first demand miss evicts a cold Small key. */
    q4_slab *s = make_slab(4);
    enum slab_access a;
    pthread_mutex_lock(&s->lock);
    for (int pass = 0; pass < 2; ++pass)
        for (uint32_t e = 0; e < SLOTS; ++e) predict(s, e);
    pthread_mutex_unlock(&s->lock);
    wait_idle(s);
    pthread_mutex_lock(&s->lock);
    demand(s, 90, &a);
    CHECK(s->q_count[SLAB_QUEUE_MAIN] == 0 && !present(s, 0) && !ghost_peek(s, key(0)));
    pthread_mutex_unlock(&s->lock);
    wait_idle(s);
    q4_slab_destroy(s);

    /* A cache-sized set displaced by a scan comes back through the ghost ring
     * by reclaiming the oversized Small queue, not by churning one Main slot. */
    s = make_slab(4);
    pthread_mutex_lock(&s->lock);
    for (uint32_t e = 0; e < SLOTS; ++e) demand(s, e, &a);
    pthread_mutex_unlock(&s->lock);
    wait_idle(s);
    pthread_mutex_lock(&s->lock);
    for (uint32_t e = 32; e < 32 + SLOTS; ++e) demand(s, e, &a);
    pthread_mutex_unlock(&s->lock);
    wait_idle(s);
    for (uint32_t e = 0; e < SLOTS; ++e) { /* one fill at a time, so earlier ones are evictable */
        pthread_mutex_lock(&s->lock);
        demand(s, e, &a);
        pthread_mutex_unlock(&s->lock);
        wait_idle(s);
    }
    pthread_mutex_lock(&s->lock);
    for (uint32_t e = 0; e < SLOTS; ++e) CHECK(present(s, e));
    CHECK(s->q_count[SLAB_QUEUE_MAIN] == SLOTS);
    pthread_mutex_unlock(&s->lock);
    wait_idle(s);
    q4_slab_destroy(s);
}

int main(void) {
    @autoreleasepool {
        char path[] = "/tmp/slab_prefetch_test.XXXXXX";
        data_fd = mkstemp(path);
        if (data_fd < 0) { perror("mkstemp"); return 2; }
        unlink(path);
        unsigned char *rec = malloc(STRIDE);
        for (unsigned i = 0; i < 2 * RECORDS; ++i) {
            memset(rec, (int)(i + 1), STRIDE);
            if (pwrite(data_fd, rec, STRIDE, (off_t)i * STRIDE) != STRIDE) { perror("pwrite"); return 2; }
        }
        free(rec);
        test_unconfigured_is_noop();
        test_caps_and_accounting();
        test_background_cap_and_urgent_priority();
        test_never_evicts_current_forward();
        test_admission_credit();
        close(data_fd);
        printf(failures ? "slab_prefetch_test: %d FAILED\n" : "slab_prefetch_test: all passed\n", failures);
        return failures != 0;
    }
}
