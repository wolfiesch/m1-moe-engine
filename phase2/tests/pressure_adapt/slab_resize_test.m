/* Harness for slab_resize_locked: builds a q4_slab by hand (no pack, no I/O workers),
 * fills READY slots with key-derived patterns and fuzzes shrink/grow against a model. */
#import "slab.m"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

enum { COUNT = 96, GPU_PINS = 8 };
#define PAGE 16384u
static const size_t STRIDE = 3 * PAGE, HI = 2 * PAGE;

static uint8_t pat(struct expert_key k, size_t i, int plane) {
    return (uint8_t)(k.layer * 131u + k.expert * 31u + (unsigned)plane * 17u + i * 7u + (i >> 9));
}

static void fill(q4_slab *s, uint32_t slot, struct expert_key k) {
    for (size_t i = 0; i < STRIDE; ++i) s->data[slot * STRIDE + i] = pat(k, i, 0);
    for (size_t i = 0; i < HI; ++i) s->hi_data[slot * HI + i] = pat(k, i, 1);
    s->hi_sources[slot] = (struct slab_source){.fd = (int)(k.layer * 1000 + k.expert), .offset = k.expert * 3ull};
}

static void check_slot(q4_slab *s, uint32_t slot, struct expert_key k) {
    for (size_t i = 0; i < STRIDE; ++i) assert(s->data[slot * STRIDE + i] == pat(k, i, 0));
    for (size_t i = 0; i < HI; ++i) assert(s->hi_data[slot * HI + i] == pat(k, i, 1));
    assert(s->hi_sources[slot].fd == (int)(k.layer * 1000 + k.expert) && s->hi_sources[slot].offset == k.expert * 3ull);
}

/* Model of the live set. The admission policy picks victims; the model only
 * tracks which keys are resident. */
typedef struct { struct expert_key keys[COUNT]; size_t n; } model;

static size_t model_find(const model *m, struct expert_key k) {
    for (size_t i = 0; i < m->n; ++i) if (same_key(m->keys[i], k)) return i;
    return SIZE_MAX;
}

static void model_remove(model *m, struct expert_key k) {
    const size_t at = model_find(m, k);
    assert(at != SIZE_MAX);
    m->keys[at] = m->keys[--m->n];
}

/* After a shrink the survivors are the policy's choice: a subset of the old set, as many as fit. */
static void model_shrink(q4_slab *s, model *m, size_t target) {
    model next = {0};
    for (unsigned q = 0; q < 2; ++q) {
        for (uint32_t i = s->q_head[q]; i != NONE; i = s->slots[i].next) {
            assert(model_find(m, s->slots[i].key) != SIZE_MAX);
            next.keys[next.n++] = s->slots[i].key;
        }
    }
    assert(next.n == (m->n < target ? m->n : target));
    *m = next;
}

/* What acquire does for a miss (no I/O involved). */
static bool insert(q4_slab *s, model *m, struct expert_key k) {
    if (s->lookup[find_bucket(s, k)] != NONE) return false;
    const bool admit_main = ghost_peek(s, k);
    uint32_t index;
    if (s->free_slot != NONE) {
        index = s->free_slot;
        s->free_slot = s->slots[index].link;
    } else {
        index = evict_slot_locked(s, false);
        assert(index != NONE);
        model_remove(m, s->slots[index].key);
    }
    assert(index < s->active_slots);
    if (admit_main) ghost_take(s, k);
    s->slots[index] = (struct slot){.key = k, .state = SLOT_READY, .prev = NONE, .next = NONE, .link = NONE, .used = 1};
    s->lookup[find_bucket(s, k)] = index;
    queue_front(s, index, admit_main ? SLAB_QUEUE_MAIN : SLAB_QUEUE_SMALL);
    fill(s, index, k);
    m->keys[m->n++] = k;
    return true;
}

static void check(q4_slab *s, const model *m) {
    /* Both queues are well linked, the hash index agrees with the model, and every live slot is below active. */
    unsigned char seen[COUNT] = {0};
    size_t n = 0;
    for (unsigned q = 0; q < 2; ++q) {
        uint32_t prev = NONE, count = 0;
        for (uint32_t i = s->q_head[q]; i != NONE; prev = i, i = s->slots[i].next, ++count) {
            assert(n < m->n && i < s->active_slots && !seen[i]);
            assert(s->slots[i].prev == prev && s->slots[i].queue == q && s->slots[i].state == SLOT_READY);
            assert(model_find(m, s->slots[i].key) != SIZE_MAX);
            assert(s->lookup[find_bucket(s, s->slots[i].key)] == i);
            check_slot(s, i, s->slots[i].key);
            seen[i] = 1;
            ++n;
        }
        assert(s->q_tail[q] == prev && s->q_count[q] == count);
    }
    assert(n == m->n);
    /* Free list: distinct, in range, disjoint from live slots, and complete. */
    size_t free_n = 0;
    for (uint32_t i = s->free_slot; i != NONE; i = s->slots[i].link) {
        assert(i < s->active_slots && !seen[i]);
        seen[i] = 1;
        ++free_n;
    }
    assert(free_n + n == s->active_slots);
    /* Every lookup entry reaches a live slot. */
    size_t entries = 0;
    for (size_t b = 0; b < s->buckets; ++b) if (s->lookup[b] != NONE) ++entries;
    assert(entries == n);
    /* Wrappers cover exactly the active prefix. */
    id<MTLBuffer> lo = (__bridge id<MTLBuffer>)s->buffer, hi = (__bridge id<MTLBuffer>)s->hi_buffer;
    assert(lo.length == s->active_slots * STRIDE && hi.length == s->active_slots * HI);
    assert(lo.contents == s->data && hi.contents == s->hi_data);
}

static double now_s(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9; }

/* Read a slot through the GPU (blit from the active wrapper) and compare. */
static void gpu_read(q4_slab *s, id<MTLDevice> dev, id<MTLCommandQueue> q, uint32_t slot, struct expert_key k) {
    id<MTLBuffer> out = [dev newBufferWithLength:STRIDE + HI options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:(__bridge id<MTLBuffer>)s->buffer sourceOffset:slot * STRIDE toBuffer:out destinationOffset:0 size:STRIDE];
    [bl copyFromBuffer:(__bridge id<MTLBuffer>)s->hi_buffer sourceOffset:slot * HI toBuffer:out destinationOffset:STRIDE size:HI];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted);
    const uint8_t *p = out.contents;
    for (size_t i = 0; i < STRIDE; ++i) assert(p[i] == pat(k, i, 0));
    for (size_t i = 0; i < HI; ++i) assert(p[STRIDE + i] == pat(k, i, 1));
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        q4_slab *s = calloc(1, sizeof *s);
        s->hi_stride = HI;
        s->active_slots = COUNT;
        s->sizes = (q4_slab_sizes){.slots = COUNT, .slot_bytes = STRIDE, .slab_bytes = COUNT * STRIDE};
        s->q_head[0] = s->q_tail[0] = s->q_head[1] = s->q_tail[1] = NONE;
        s->small_limit = small_limit_for(COUNT);
        s->ghost_cap = COUNT;
        s->ghost_buckets = 2 * COUNT;
        s->ghost = calloc(COUNT, sizeof *s->ghost);
        s->ghost_lookup = malloc(s->ghost_buckets * sizeof *s->ghost_lookup);
        memset(s->ghost_lookup, 0xff, s->ghost_buckets * sizeof *s->ghost_lookup);
        s->buckets = 2 * COUNT;
        s->gpu_free_count = s->gpu_limit = GPU_PINS;
        s->slots = calloc(COUNT, sizeof *s->slots);
        s->lookup = malloc(s->buckets * sizeof *s->lookup);
        s->hi_sources = malloc(COUNT * sizeof *s->hi_sources);
        for (uint32_t i = 0; i < COUNT; ++i) s->slots[i].link = i + 1 == COUNT ? NONE : i + 1;
        memset(s->lookup, 0xff, s->buckets * sizeof *s->lookup);
        pthread_mutex_init(&s->lock, NULL);
        pthread_cond_init(&s->changed, NULL);
        pthread_cond_init(&s->io, NULL);
        assert(adapt_init(s, dev, COUNT, STRIDE, HI) == 0);
        pthread_mutex_lock(&s->lock);

        model m = {0};
        unsigned next_expert = 0;
        for (unsigned i = 0; i < COUNT; ++i) assert(insert(s, &m, (struct expert_key){i % 5, next_expert++, false}));
        check(s, &m);
        for (unsigned i = 0; i < 40; ++i) slab_touch_locked(s, m.keys[(size_t)rand() % m.n]);
        check(s, &m);
        gpu_read(s, dev, queue, s->lookup[find_bucket(s, m.keys[0])], m.keys[0]);

        /* 1) Deterministic shrink: the policy keeps 40 of the resident keys. */
        q4_slab_resize_report r;
        assert(slab_resize_locked(s, 40, NULL, NULL, &r) == 0);
        assert(r.from_slots == COUNT && r.to_slots == 40 && r.evicted == COUNT - 40);
        model_shrink(s, &m, 40);
        check(s, &m);
        printf("shrink 96->40: evicted %zu relocated %zu (%.2f MiB in %.3f ms)\n", r.evicted, r.relocated,
               (double)r.relocated_bytes / 1048576.0, (double)r.relocate_ns / 1e6);
        for (size_t i = 0; i < m.n; ++i) gpu_read(s, dev, queue, s->lookup[find_bucket(s, m.keys[i])], m.keys[i]);

        /* Reclaim: first pass is gated by the settle delay, then verified or retried. */
        const double t0 = now_s();
        assert(!slab_reclaim_locked(s, uptime_ns(), NULL)); /* not due yet */
        bool verified = false;
        unsigned passes = 0;
        q4_slab_reclaim_report rr = {0};
        while (!verified && passes < RECLAIM_MAX_PASSES) {
            uint64_t due = slab_reclaim_due_ns_locked(s);
            assert(due);
            pthread_mutex_unlock(&s->lock);
            while (uptime_ns() < due) usleep(10000);
            pthread_mutex_lock(&s->lock);
            assert(slab_reclaim_locked(s, uptime_ns(), &rr));
            verified = rr.verified;
            ++passes;
        }
        printf("reclaim: verified=%d passes=%u dirty=%llu of %llu bytes after %.2f s\n", verified, passes,
               (unsigned long long)rr.dirty_bytes, (unsigned long long)rr.bytes, now_s() - t0);
        assert(verified && s->adapt.dropped_from == 40);
        check(s, &m);

        /* 2) Grow back: the new slots are usable, survivors untouched, reclaimed pages restored. */
        int rc = slab_prepare_growth_locked(s, COUNT, false);
        assert(rc == EINPROGRESS || !rc);
        assert(!slab_reclaim_due_ns_locked(s));
        check(s, &m);
        assert(!slab_prepare_growth_locked(s, COUNT, true));
        id<MTLBuffer> prepared = (__bridge id<MTLBuffer>)s->adapt.next_lo;
        assert(slab_resize_locked(s, COUNT, NULL, NULL, &r) == 0);
        assert((__bridge id<MTLBuffer>)s->buffer == prepared);
        assert(r.evicted == 0 && r.relocated == 0 && s->adapt.madvised_from == COUNT);
        check(s, &m);
        for (unsigned i = 0; i < 30; ++i) assert(insert(s, &m, (struct expert_key){7, next_expert++, false}));
        check(s, &m);
        for (size_t i = 0; i < m.n; ++i) gpu_read(s, dev, queue, s->lookup[find_bucket(s, m.keys[i])], m.keys[i]);

        /* 3) Errors leave state untouched. */
        assert(slab_resize_locked(s, 0, NULL, NULL, &r) == EINVAL && slab_resize_locked(s, COUNT + 1, NULL, NULL, &r) == EINVAL);
        s->cpu_pins = 1;
        assert(slab_resize_locked(s, COUNT - 1, NULL, NULL, &r) == EBUSY);
        s->cpu_pins = 0;
        s->slots[s->lookup[find_bucket(s, m.keys[0])]].pins = 1;
        assert(slab_resize_locked(s, COUNT - 1, NULL, NULL, &r) == EBUSY && s->active_slots == COUNT);
        s->slots[s->lookup[find_bucket(s, m.keys[0])]].pins = 0;
        check(s, &m);

        /* 4) Fuzz: random shrink / grow / insert / touch against the model, with GPU reads. */
        srand(1234);
        unsigned shrinks = 0, grows = 0;
        uint64_t relocated = 0;
        for (unsigned step = 0; step < 4000; ++step) {
            switch (rand() % 8) {
                case 0: case 1: case 2: insert(s, &m, (struct expert_key){(unsigned)rand() % 40, (unsigned)rand() % 256, false}); break;
                case 3: case 4: if (m.n) slab_touch_locked(s, m.keys[(size_t)rand() % m.n]); break;
                case 5: case 6: {
                    size_t target = 1 + (size_t)rand() % COUNT;
                    if (target == s->active_slots) break;
                    const size_t cap_before = s->active_slots;
                    assert(slab_resize_locked(s, target, NULL, NULL, &r) == 0);
                    if (target < cap_before) {
                        model_shrink(s, &m, target);
                        ++shrinks; relocated += r.relocated;
                    } else {
                        ++grows;
                    }
                    break;
                }
                default:
                    if (m.n) gpu_read(s, dev, queue, s->lookup[find_bucket(s, m.keys[0])], m.keys[0]);
            }
            check(s, &m);
        }
        printf("fuzz ok: %u shrinks, %u grows, %llu relocated slots\n", shrinks, grows, (unsigned long long)relocated);
        q4_slab_capacity_stats st;
        slab_capacity_stats_locked(s, &st);
        assert(st.live_slots == m.n && st.active_slots == s->active_slots && st.capacity_slots == COUNT);
        printf("stats: resizes=%llu evicted=%llu relocated=%llu reclaim_passes=%llu\n", (unsigned long long)st.resizes,
               (unsigned long long)st.evicted_slots, (unsigned long long)st.relocated_slots,
               (unsigned long long)st.reclaim_passes);

        /* Shrink honours the target Small share: cold Small keys go before hot Main ones. */
        assert(slab_resize_locked(s, COUNT, NULL, NULL, &r) == 0);
        while (m.n < COUNT) assert(insert(s, &m, (struct expert_key){49, next_expert++, false}));
        for (size_t i = 0; i < m.n; ++i) {
            const uint32_t slot = s->lookup[find_bucket(s, m.keys[i])];
            queue_remove(s, slot);
            queue_front(s, slot, i >= 10 ? SLAB_QUEUE_MAIN : SLAB_QUEUE_SMALL);
            s->slots[slot].freq = i >= 10;
        }
        assert(slab_resize_locked(s, 10, NULL, NULL, &r) == 0);
        model_shrink(s, &m, 10);
        assert(s->q_count[SLAB_QUEUE_SMALL] == 0 && s->q_count[SLAB_QUEUE_MAIN] == 10);

        /* 5) Prefetch bookkeeping across a shrink: unconsumed prefetched slots dropped by the shrink count as wasted,
         * the live gauge follows the survivors, the per-slot "touched" stamps move with relocated slots, and the
         * live cap follows the usable slot count. */
        assert(slab_resize_locked(s, COUNT, NULL, NULL, &r) == 0);
        while (m.n < COUNT) assert(insert(s, &m, (struct expert_key){50, next_expert++, false}));
        s->touched = calloc(COUNT, sizeof *s->touched);
        assert(s->touched);
        s->pf_cap = 24; s->generation = 5;
        for (uint32_t i = 0; i < COUNT; ++i) { s->slots[i].pf = 1; s->touched[i] = 1000 + i; }
        s->pf_stats = (q4_slab_prefetch_stats){.live = COUNT};
        uint32_t stamp_of[COUNT];
        for (size_t i = 0; i < m.n; ++i) stamp_of[i] = (uint32_t)s->touched[s->lookup[find_bucket(s, m.keys[i])]];
        const model full = m;
        assert(slab_resize_locked(s, 40, NULL, NULL, &r) == 0 && r.relocated > 0);
        assert(s->pf_stats.live == 40 && s->pf_stats.wasted == COUNT - 40);
        model_shrink(s, &m, 40);
        for (size_t i = 0; i < m.n; ++i) {
            const uint32_t slot = s->lookup[find_bucket(s, m.keys[i])];
            assert(slot < 40 && s->slots[slot].pf && s->touched[slot] == stamp_of[model_find(&full, m.keys[i])]);
        }
        s->pf_stats.live = 15; /* below the opened-capacity cap (24), at or above the cap for 40 usable slots (10) */
        const uint64_t skipped = s->pf_stats.skipped_cap, issued = s->pf_stats.issued;
        slab_prefetch_locked(s, (struct expert_key){60, 1, false}, (struct slab_source){0}, NULL);
        assert(s->pf_stats.skipped_cap == skipped + 1 && s->pf_stats.issued == issued);
        free(s->touched); s->touched = NULL; s->pf_cap = 0;
        pthread_mutex_unlock(&s->lock);
        puts("slab resize ok");
    }
    return 0;
}
