/* Host-only contract fixture for the production sd_decode causal driver.
 * The target callback models a fixed three-entry lo2 LRU, with canonical
 * per-input demand bytes and a distinguishable rejected-route key range. */
#include "../../../src/draft/spec_loop.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

#define MAX 64
#define SLOT_BYTES 16384u
#define SHA "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

typedef struct {
    int32_t lru[3];
    int32_t applied[MAX], evicted[MAX];
    unsigned n_applied, n_evicted;
    uint64_t demand_bytes;
} Cache;

typedef struct {
    Cache cache;
    int32_t expected, start, fail_at;
    unsigned proposed, cycles, syncs;
    int32_t anchors[MAX];
    unsigned widths[MAX], keeps[MAX], matches[MAX];
    int perfect;
    int stateful;
} Case;

static void access_key(Cache *c, int32_t key) {
    unsigned i = 0;
    while (i < 3 && c->lru[i] != key) ++i;
    if (i == 3) {
        c->demand_bytes += SLOT_BYTES;
        c->evicted[c->n_evicted++] = c->lru[--i];
    }
    for (; i; --i) c->lru[i] = c->lru[i-1];
    c->lru[0] = key;
}

static int advance(void *ctx, int32_t token, int32_t *next) {
    Case *c = ctx;
    if (token == c->fail_at) return 1;
    assert(c->cache.n_applied < MAX);
    /* Use the candidate ID as a distinct cache key, so rejected-only reads,
     * recency changes and evictions are observable, even without logits. */
    c->cache.applied[c->cache.n_applied++] = token;
    access_key(&c->cache, token);
    assert(token == c->expected);
    *next = ++c->expected;
    return 0;
}

static int sync_draft(void *ctx, const int32_t *prompt, size_t np,
                      const int32_t *emitted, size_t ne) {
    Case *c = ctx;
    assert(prompt && np == 1 && emitted && ne == (size_t)(c->expected - c->start));
    ++c->syncs;
    return 0;
}

static int propose(void *ctx, int32_t token, uint32_t k, int32_t *out,
                   uint32_t *count, uint32_t *consumed) {
    Case *c = ctx;
    assert(c->proposed < MAX && token == c->expected && k);
    c->anchors[c->proposed] = token;
    c->widths[c->proposed++] = k;
    if (c->stateful) { *consumed = 1; *count = 0; return 0; }
    *consumed = 0;
    *count = k;
    unsigned matches = k;
    const int32_t offset = token - c->start;
    if (!c->perfect && (offset == 0 || offset == 1 || offset == 5)) matches = 0;
    if (!c->perfect && offset == 11) matches = 1;
    for (unsigned i = 0; i < k; ++i)
        out[i] = i < matches ? token + (int32_t)i + 1 : 98 + (int32_t)i;
    return 0;
}

static void observe(void *ctx, uint64_t committed, int32_t pending, const int32_t *drafts,
                    const int32_t *decisions, uint32_t n, const sd_verdict *v) {
    Case *c = ctx;
    assert(committed == (uint64_t)(pending - c->start + 1));
    assert(n && n == v->emitted && v->keep == v->emitted && n <= v->drafted + 1);
    for (uint32_t i = 0; i < n; ++i) assert(decisions[i] == pending + (int32_t)i + 1);
    for (uint32_t i = 0; i < v->matched; ++i) assert(drafts[i] == decisions[i]);
    if (v->matched < v->drafted && v->stop != SD_STOP_EOS) assert(drafts[v->matched] != decisions[v->matched]);
    c->keeps[c->cycles] = v->keep;
    c->matches[c->cycles++] = v->matched;
}

static int run(Case *c, int use_draft, int adaptive, unsigned max_new, const int32_t *eos,
               int32_t *out, sd_decode_result *res) {
    const sd_target target = {.identity="fixture", .max_batch=1, .ctx=c};
    const sd_draft draft = {.name="fixture", .target_identity="fixture", .artifact_sha256=SHA,
        .max_k=4, .sync=sync_draft, .propose=propose, .ctx=c};
    const int32_t prompt = 0;
    const sd_decode_args args = {.target=&target, .draft=use_draft ? &draft : NULL,
        .limits={.eos=eos,.n_eos=eos != NULL,.max_new=max_new,.max_positions=max_new+1},
        .k=4, .prompt=&prompt, .n_prompt=1, .first_token=c->start, .committed=1,
        .out=out, .out_capacity=max_new, .advance_committed=advance,
        .observe_round=observe, .adaptive_k=adaptive};
    return sd_decode(&args,res);
}

static void compare_cache(const Cache *s, const Cache *p) {
    assert(s->n_applied == p->n_applied && s->n_evicted == p->n_evicted);
    assert(s->demand_bytes == p->demand_bytes && s->demand_bytes == (uint64_t)s->n_evicted*SLOT_BYTES);
    assert(!memcmp(s->lru,p->lru,sizeof s->lru));
    assert(!memcmp(s->applied,p->applied,s->n_applied*sizeof *s->applied));
    assert(!memcmp(s->evicted,p->evicted,s->n_evicted*sizeof *s->evicted));
}

static void five_turns(void) {
    const int32_t starts[] = {10, 30, 50, 70, 10};
    Cache plain = {.lru={12,98,13}}, spec = plain;
    for (unsigned turn = 0; turn < 5; ++turn) {
        const int32_t start = starts[turn];
        Case p = {.cache=plain,.start=start,.expected=start,.fail_at=-1};
        Case s = {.cache=spec,.start=start,.expected=start,.fail_at=-1};
        p.cache.n_applied = p.cache.n_evicted = s.cache.n_applied = s.cache.n_evicted = 0;
        p.cache.demand_bytes = s.cache.demand_bytes = 0;
        int32_t plain_ids[MAX], spec_ids[MAX];
        sd_decode_result rp, rs;
        assert(run(&p,0,0,22,NULL,plain_ids,&rp) == SD_OK);
        assert(run(&s,1,1,22,NULL,spec_ids,&rs) == SD_OK);
        assert(rp.n_tokens == 22 && rs.n_tokens == rp.n_tokens && rs.stop == SD_STOP_LENGTH);
        assert(!memcmp(plain_ids,spec_ids,rs.n_tokens*sizeof *plain_ids));
        compare_cache(&s.cache,&p.cache);
        assert(s.cache.n_evicted > 0 && s.cache.n_applied == 21 && rs.stats.verified_inputs == 21);
        assert(rs.stats.adaptive_fallbacks == 2 && rs.stats.adaptive_b1_rounds == 6);
        assert(rs.stats.adaptive_probe_rounds == 2 && rs.stats.adaptive_reenables == 1);
        assert(s.syncs == s.proposed && s.proposed >= 6);
        const int32_t offsets[] = {0,1,5,9,11,13};
        const unsigned widths[] = {4,4,1,1,4,4};
        for (unsigned i = 0; i < sizeof widths / sizeof *widths; ++i) {
            assert(s.anchors[i] == start+offsets[i] && s.widths[i] == widths[i]);
        }
        /* K=1 probe accepted 1 (2 inputs); resumed K=4 accepts only its
         * first proposed token, and the later suffix is never applied. */
        assert(s.keeps[9] == 2 && s.matches[9] == 1);
        assert(s.keeps[10] == 2 && s.matches[10] == 1);
        for (unsigned i = 0; i < s.cache.n_applied; ++i) assert(s.cache.applied[i] == start+(int32_t)i);
        if (!turn) {
            /* Rejected-only key 98 already existed. It remains the second
             * victim rather than being refreshed by any rejected proposal. */
            assert(s.cache.evicted[0] == 13 && s.cache.evicted[1] == 98);
        }
        plain = p.cache;
        spec = s.cache;
    }
}

static void stop_and_error(void) {
    int32_t ids[MAX]; sd_decode_result r;
    const int32_t bad_draft_eos = 98, target_eos = 15;
    Case first = {.cache.lru={1,2,3},.start=10,.expected=10,.fail_at=-1};
    assert(run(&first,1,0,8,&bad_draft_eos,ids,&r) == SD_OK && r.stop == SD_STOP_LENGTH);
    assert(r.n_tokens == 8 && ids[7] == 17);
    Case eos = {.cache.lru={1,2,3},.start=10,.expected=10,.fail_at=-1,.perfect=1};
    assert(run(&eos,1,0,20,&target_eos,ids,&r) == SD_OK && r.stop == SD_STOP_EOS);
    assert(r.n_tokens == 6 && ids[5] == 15 && eos.cache.n_applied == 5 && eos.cache.applied[4] == 14);
    Case fault = {.cache.lru={1,2,3},.start=10,.expected=10,.fail_at=12,.perfect=1};
    assert(run(&fault,1,0,10,NULL,ids,&r) == SD_ERR_CALLBACK);
    assert(r.n_tokens == 3 && ids[2] == 12 && r.committed == 3 && fault.cache.n_applied == 2);
    Case stateful = {.cache.lru={1,2,3},.start=10,.expected=10,.fail_at=-1,.stateful=1};
    assert(run(&stateful,1,0,10,NULL,ids,&r) == SD_ERR_CALLBACK && stateful.cache.n_applied == 0);
}

int main(void) {
    five_turns();
    stop_and_error();
    puts("causal cache fixture: five retained-cache turns, exact demand bytes and eviction order, rejection isolation, K=0/probe/re-enable, EOS and failures passed");
}
