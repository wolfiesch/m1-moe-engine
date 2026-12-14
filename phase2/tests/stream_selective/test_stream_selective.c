/* Window planning of the selective streaming-prefill read-ahead (src/runtime/stream_selective.h), against a fake
 * cache that admits a read-ahead while its keys fit a budget. Run: phase2/tests/stream_selective/run.sh */
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "../../../src/runtime/stream_selective.h"

enum { MaxBatches = 64, MaxBatchKeys = 32 };

typedef struct {
    uint32_t count[MaxBatches];
    q4_bitcache_key keys[MaxBatches][MaxBatchKeys];
} plan;

static uint32_t plan_keys(const void *p, uint32_t batch, const q4_bitcache_key **keys) {
    const plan *pl = p;
    *keys = pl->keys[batch];
    return pl->count[batch];
}

/* Admits a read-ahead while its keys plus the reserve fit the budget; records every admitted key in order. */
typedef struct {
    size_t budget, reserve_seen, attempts, refusals, admitted, named_n;
    q4_bitcache_key named[1024];
    q4_bitcache_command *commands[64];
    size_t released, release_order[64];
} fake_cache;

static q4_bitcache_command *fake_issue(void *ctx, const q4_bitcache_key *keys, size_t count, size_t reserve) {
    fake_cache *c = ctx;
    ++c->attempts;
    c->reserve_seen = reserve;
    if (count + reserve > c->budget) { ++c->refusals; return NULL; }
    c->budget -= count;
    assert(c->named_n + count <= 1024 && c->admitted < 64);
    memcpy(&c->named[c->named_n], keys, count * sizeof *keys);
    c->named_n += count;
    /* A distinct non-NULL handle per admission; never dereferenced. */
    q4_bitcache_command *cmd = (q4_bitcache_command *)(uintptr_t)(0x1000 + 0x10 * (c->admitted + 1));
    c->commands[c->admitted++] = cmd;
    return cmd;
}

static void fake_release(void *ctx, q4_bitcache_command *cmd) {
    fake_cache *c = ctx;
    size_t index = 0;
    while (index < c->admitted && c->commands[index] != cmd) ++index;
    assert(index < c->admitted);
    c->release_order[c->released++] = index;
}

static size_t named_count(const fake_cache *c) { return c->named_n; }

/* Layer 7: batch b holds experts [b*per + 1, (b+1)*per]. */
static void fill_plan(plan *p, uint32_t batches, uint32_t per) {
    memset(p, 0, sizeof *p);
    for (uint32_t b = 0; b < batches; ++b) {
        p->count[b] = per;
        for (uint32_t i = 0; i < per; ++i) p->keys[b][i] = (q4_bitcache_key){7, b * per + i + 1};
    }
}

static void test_single_batch_names_nothing(void) {
    plan p; fill_plan(&p, 1, 4);
    fake_cache c = {.budget = 1000};
    stream_selective s;
    stream_selective_begin(&s, 1, 1);
    assert(!stream_selective_fill(&s, &p, plan_keys, fake_issue, &c, 8) && !c.attempts && !s.windows);
    stream_selective_begin(&s, 3, 5); /* demanded beyond the layer clamps to its end */
    assert(s.next == 3 && !stream_selective_fill(&s, &p, plan_keys, fake_issue, &c, 8) && !c.attempts);
}

static void test_one_window_skips_demanded_batch(void) {
    plan p; fill_plan(&p, 5, 3);
    fake_cache c = {.budget = 1000};
    stream_selective s;
    stream_selective_begin(&s, 5, 1);
    assert(stream_selective_fill(&s, &p, plan_keys, fake_issue, &c, 6) == 1);
    assert(s.windows == 1 && s.next == 5 && c.reserve_seen == 6);
    /* Batches 1..4 in consumption order, never batch 0 (its demand request is already queued). */
    assert(named_count(&c) == 12);
    for (uint32_t i = 0; i < 12; ++i) assert(c.named[i].layer == 7 && c.named[i].expert == 3 + 1 + i);
    /* Everything is named: later fills and advances issue nothing. */
    stream_selective_advance(&s, 2);
    assert(s.next == 5 && !stream_selective_fill(&s, &p, plan_keys, fake_issue, &c, 6) && c.attempts == 1);
}

static void test_split_expert_named_once(void) {
    /* Expert 9 is split over batches 1 and 2 (one piece each), as an expert routed to more rows than a batch holds. */
    plan p; memset(&p, 0, sizeof p);
    p.count[0] = 1; p.keys[0][0] = (q4_bitcache_key){2, 5};
    p.count[1] = 2; p.keys[1][0] = (q4_bitcache_key){2, 8}; p.keys[1][1] = (q4_bitcache_key){2, 9};
    p.count[2] = 2; p.keys[2][0] = (q4_bitcache_key){2, 9}; p.keys[2][1] = (q4_bitcache_key){2, 10};
    p.count[3] = 1; p.keys[3][0] = (q4_bitcache_key){2, 10};
    fake_cache c = {.budget = 1000};
    stream_selective s;
    stream_selective_begin(&s, 4, 1);
    assert(stream_selective_fill(&s, &p, plan_keys, fake_issue, &c, 0) == 1);
    assert(named_count(&c) == 3);
    assert(c.named[0].expert == 8 && c.named[1].expert == 9 && c.named[2].expert == 10);
}

static void test_refusal_halves_then_resumes(void) {
    plan p; fill_plan(&p, 9, 4); /* batches 1..8 hold 32 keys */
    fake_cache c = {.budget = 10 + 4}; /* reserve 4: room for ten keys -> two batches */
    stream_selective s;
    stream_selective_begin(&s, 9, 1);
    /* 8 batches refused, 4 refused, 2 admitted (8 keys); then 6 left: 6, 3, 1 refused (one batch needs 4 + 4 > 6). */
    assert(stream_selective_fill(&s, &p, plan_keys, fake_issue, &c, 4) == 1);
    assert(s.windows == 1 && s.next == 3 && named_count(&c) == 8);
    assert(c.named[0].expert == 5 && c.named[7].expert == 12);
    assert(c.refusals == 5);
    /* Batches 1 and 2 retired and batch 3 has its demand request: the cache has room again. */
    c.budget += 100;
    stream_selective_advance(&s, 4);
    assert(s.next == 4);
    assert(stream_selective_fill(&s, &p, plan_keys, fake_issue, &c, 4) == 1);
    assert(s.windows == 2 && s.next == 9 && named_count(&c) == 8 + 20);
    /* Batch 3 was demanded before any read-ahead named it: never named twice. */
    for (size_t i = 0; i < named_count(&c); ++i) assert(c.named[i].expert < 13 || c.named[i].expert > 16);
    assert(c.named[8].expert == 17 && c.named[27].expert == 36);
}

static void test_window_limit(void) {
    plan p; fill_plan(&p, 20, 2);
    fake_cache c = {.budget = 3}; /* reserve 0: one batch (two keys) per window, one admission until refilled */
    stream_selective s;
    stream_selective_begin(&s, 20, 1);
    uint32_t windows = 0;
    for (int round = 0; round < 30; ++round) {
        windows += stream_selective_fill(&s, &p, plan_keys, fake_issue, &c, 0);
        c.budget = 3;
    }
    assert(windows == StreamSelectiveMaxWindows && s.windows == StreamSelectiveMaxWindows);
    assert(s.next == 1 + StreamSelectiveMaxWindows);
}

static void test_key_limit_ends_window_at_batch(void) {
    /* 1 + 9 batches of 30 distinct keys: 270 keys after batch 0 exceed one window's 256. */
    plan p; fill_plan(&p, 10, 30);
    fake_cache c = {.budget = 100000};
    stream_selective s;
    stream_selective_begin(&s, 10, 1);
    assert(stream_selective_fill(&s, &p, plan_keys, fake_issue, &c, 0) == 2);
    /* The first window stops before the batch that would overflow: 8 batches (240 keys), then 1 batch. */
    assert(s.next == 10 && s.windows == 2 && named_count(&c) == 270);
}

static void test_release_every_window_once(void) {
    plan p; fill_plan(&p, 6, 2);
    fake_cache c = {.budget = 3};
    stream_selective s;
    stream_selective_begin(&s, 6, 1);
    for (int round = 0; round < 3; ++round) { stream_selective_fill(&s, &p, plan_keys, fake_issue, &c, 0); c.budget = 3; }
    assert(s.windows == 3);
    stream_selective_release(&s, fake_release, &c);
    assert(!s.windows && c.released == 3);
    for (size_t i = 0; i < 3; ++i) assert(c.release_order[i] == i);
    stream_selective_release(&s, fake_release, &c); /* released windows are not released again */
    assert(c.released == 3);
}

int main(void) {
    test_single_batch_names_nothing();
    test_one_window_skips_demanded_batch();
    test_split_expert_named_once();
    test_refusal_halves_then_resumes();
    test_window_limit();
    test_key_limit_ends_window_at_batch();
    test_release_every_window_once();
    puts("stream_selective: ok");
    return 0;
}
