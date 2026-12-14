#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif

#import "internal.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <zlib.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <time.h>

static int pack_error(int rc) {
    switch (rc) {
        case PACKFMT_OK: return 0;
        case PACKFMT_NOT_FOUND: return ENOENT;
        case PACKFMT_NOMEM: return ENOMEM;
        case PACKFMT_INVALID: return EINVAL;
        default: return EIO;
    }
}

static bool same_key(struct expert_key a, struct expert_key b) {
    return a.layer == b.layer && a.expert == b.expert && a.mtp == b.mtp;
}

static uint64_t key_hash(struct expert_key key) {
    uint64_t h = ((uint64_t)key.layer << 32) | key.expert;
    h += key.mtp ? 0x9e3779b97f4a7c15ULL : 0;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

static size_t bucket(const q4_slab *s, struct expert_key key) { return key_hash(key) % s->buckets; }

static size_t next_bucket(const q4_slab *s, size_t at) { return at + 1 == s->buckets ? 0 : at + 1; }

static size_t find_bucket(const q4_slab *s, struct expert_key key) {
    size_t at = bucket(s, key);
    while (s->lookup[at] != NONE && !same_key(s->slots[s->lookup[at]].key, key))
        at = next_bucket(s, at);
    return at;
}

static void remove_key(q4_slab *s, struct expert_key key) {
    size_t hole = find_bucket(s, key);
    for (size_t at = next_bucket(s, hole); s->lookup[at] != NONE; at = next_bucket(s, at)) {
        size_t home = bucket(s, s->slots[s->lookup[at]].key);
        /* Move a displaced entry only when its probe sequence crosses the hole. */
        if (hole <= at ? (home <= hole || home > at) : (home <= hole && home > at)) {
            s->lookup[hole] = s->lookup[at];
            hole = at;
        }
    }
    s->lookup[hole] = NONE;
}

static void queue_remove(q4_slab *s, uint32_t index) {
    struct slot *slot = &s->slots[index];
    const unsigned q = slot->queue;
    if (slot->prev != NONE) s->slots[slot->prev].next = slot->next;
    else s->q_head[q] = slot->next;
    if (slot->next != NONE) s->slots[slot->next].prev = slot->prev;
    else s->q_tail[q] = slot->prev;
    slot->prev = slot->next = NONE;
    --s->q_count[q];
}

static void queue_front(q4_slab *s, uint32_t index, enum slab_queue queue) {
    struct slot *slot = &s->slots[index];
    slot->queue = queue;
    slot->prev = NONE;
    slot->next = s->q_head[queue];
    if (s->q_head[queue] != NONE) s->slots[s->q_head[queue]].prev = index;
    else s->q_tail[queue] = index;
    s->q_head[queue] = index;
    ++s->q_count[queue];
}

static void queue_back(q4_slab *s, uint32_t index, enum slab_queue queue) {
    struct slot *slot = &s->slots[index];
    slot->queue = queue;
    slot->next = NONE;
    slot->prev = s->q_tail[queue];
    if (s->q_tail[queue] != NONE) s->slots[s->q_tail[queue]].next = index;
    else s->q_head[queue] = index;
    s->q_tail[queue] = index;
    ++s->q_count[queue];
}

/* The next victim of its queue, with no credit for earlier hits. */
static void demote_locked(q4_slab *s, uint32_t index) {
    struct slot *slot = &s->slots[index];
    const enum slab_queue queue = slot->queue;
    slot->demote = 0;
    slot->cold = 1;
    slot->freq = 0;
    queue_remove(s, index);
    queue_back(s, index, queue);
}

static uint32_t small_limit_for(size_t slots) {
    return slots / 10 ? (uint32_t)(slots / 10) : 1;
}

static size_t ghost_bucket(const q4_slab *s, struct expert_key key) { return key_hash(key) % s->ghost_buckets; }

static size_t ghost_next_bucket(const q4_slab *s, size_t at) { return at + 1 == s->ghost_buckets ? 0 : at + 1; }

static size_t ghost_find_bucket(const q4_slab *s, struct expert_key key) {
    size_t at = ghost_bucket(s, key);
    while (s->ghost_lookup[at] != NONE && !same_key(s->ghost[s->ghost_lookup[at]].key, key))
        at = ghost_next_bucket(s, at);
    return at;
}

static void ghost_remove_at(q4_slab *s, size_t hole) {
    const uint32_t pos = s->ghost_lookup[hole];
    for (size_t at = ghost_next_bucket(s, hole); s->ghost_lookup[at] != NONE; at = ghost_next_bucket(s, at)) {
        size_t home = ghost_bucket(s, s->ghost[s->ghost_lookup[at]].key);
        if (hole <= at ? (home <= hole || home > at) : (home <= hole && home > at)) {
            s->ghost_lookup[hole] = s->ghost_lookup[at];
            hole = at;
        }
    }
    s->ghost_lookup[hole] = NONE;
    s->ghost[pos].valid = false;
}

static bool ghost_peek(const q4_slab *s, struct expert_key key) {
    return s->ghost_lookup[ghost_find_bucket(s, key)] != NONE;
}

static void ghost_take(q4_slab *s, struct expert_key key) {
    size_t at = ghost_find_bucket(s, key);
    if (s->ghost_lookup[at] != NONE) ghost_remove_at(s, at);
}

static void ghost_push(q4_slab *s, struct expert_key key) {
    if (ghost_peek(s, key)) return;
    const uint32_t pos = s->ghost_head;
    if (s->ghost[pos].valid) ghost_take(s, s->ghost[pos].key);
    s->ghost[pos] = (struct ghost_entry){.key = key, .valid = true};
    s->ghost_lookup[ghost_find_bucket(s, key)] = pos;
    s->ghost_head = pos + 1 == s->ghost_cap ? 0 : pos + 1;
}

static void unindex(q4_slab *s, uint32_t index) {
    if (s->layer) --s->layer->slots[s->slots[index].key.layer];
    remove_key(s, s->slots[index].key);
    queue_remove(s, index);
}

/* Per-layer victim, least recent first: a layer at its quota evicts its own slot; a layer under quota reclaims
 * from layers above theirs. When that class has no idle slot (a request wider than the quota pins them all), it
 * borrows the globally least recent idle slot instead. Returns NONE when every slot is pinned or loading. */
static uint32_t layer_victim(q4_slab *s, uint32_t layer) {
    const uint32_t quota = slab_layer_quota(s);
    const bool own = s->layer->slots[layer] >= quota;
    uint32_t borrow = NONE;
    for (uint32_t index = s->q_tail[SLAB_QUEUE_MAIN]; index != NONE; index = s->slots[index].prev) {
        const struct slot *slot = &s->slots[index];
        if (slot->pins || slot->state != SLOT_READY) continue;
        if (own ? slot->key.layer == layer
                : slot->key.layer != layer && s->layer->slots[slot->key.layer] > quota) {
            ++s->layer->evictions[own ? 0 : 1];
            return index;
        }
        if (borrow == NONE) borrow = index;
    }
    if (borrow != NONE) ++s->layer->evictions[2];
    return borrow;
}

int slab_set_layer_lru(q4_slab *s, uint32_t layer_cap, uint32_t groups) {
    if (!s || !layer_cap || !groups || groups > layer_cap || s->no_app_lru || s->layer ||
        s->q_count[SLAB_QUEUE_SMALL] || s->q_count[SLAB_QUEUE_MAIN]) return EINVAL;
    uint64_t bytes = 0;
    if (!slab_layer_lru_bytes(layer_cap, &bytes) || bytes > SIZE_MAX) return EOVERFLOW;
    struct slab_layer_lru *layer = calloc(1, (size_t)bytes);
    if (!layer) return ENOMEM;
    layer->groups = groups;
    s->layer = layer;
    return 0;
}

bool slab_has_key_locked(const q4_slab *s, struct expert_key key) {
    return s->lookup[find_bucket(s, key)] != NONE;
}

static void free_slot_locked(q4_slab *s, uint32_t index) {
    unindex(s, index);
    s->slots[index].link = s->free_slot;
    s->free_slot = index;
}

void slab_unpin_locked(q4_slab *s, uint32_t index) {
    struct slot *slot = &s->slots[index];
    if (!--slot->pins && slot->state != SLOT_LOADING) {
        if (slot->state == SLOT_FAILED || s->no_app_lru) free_slot_locked(s, index);
        else if (slot->demote) demote_locked(s, index);
        pthread_cond_broadcast(&s->changed);
    }
}

int slab_pread(int fd, void *dst, size_t bytes, uint64_t offset, struct slab_io_account *account) {
    unsigned char *next = dst;
    while (bytes) {
        if (account) ++account->calls;
        ssize_t n = pread(fd, next, bytes, (off_t)offset);
        if (n < 0) { if (errno == EINTR) continue; return errno; }
        if (!n) return EIO;
        if (account) account->bytes += (size_t)n;
        next += n;
        offset += (size_t)n;
        bytes -= (size_t)n;
    }
    return 0;
}

static int read_record(const struct slab_source *source, void *dst, size_t bytes,
                       struct slab_io_account *account) {
    int err = slab_pread(source->fd, dst, bytes, source->offset, account);
    if (!err && source->verify_crc && crc32_z(0, dst, bytes) != source->crc) return EBADMSG;
    return err;
}

static void io_push(q4_slab *s, uint32_t index, enum slab_lane lane) {
    struct slot *slot = &s->slots[index];
    struct io_queue *q = &s->io_queue[lane];
    slot->lane = (uint8_t)lane;
    slot->link = NONE;
    slot->qprev = q->tail;
    if (q->tail != NONE) s->slots[q->tail].link = index;
    else q->head = index;
    q->tail = index;
}

static void io_unlink(q4_slab *s, uint32_t index) {
    struct slot *slot = &s->slots[index];
    struct io_queue *q = &s->io_queue[slot->lane];
    if (slot->qprev != NONE) s->slots[slot->qprev].link = slot->link;
    else q->head = slot->link;
    if (slot->link != NONE) s->slots[slot->link].qprev = slot->qprev;
    else q->tail = slot->qprev;
    slot->lane = LANE_NONE;
}

static uint32_t io_pop(q4_slab *s) {
    for (unsigned lane = 0; lane < LANE_COUNT; ++lane) {
        if (lane == LANE_BACKGROUND && s->bg_cap && s->bg_active >= s->bg_cap) continue;
        uint32_t index = s->io_queue[lane].head;
        if (index == NONE) continue;
        io_unlink(s, index);
        if (lane == LANE_BACKGROUND) {
            s->slots[index].bg_run = 1;
            ++s->bg_active;
        } else if (s->io_queue[LANE_BACKGROUND].head != NONE) {
            ++s->pf_stats.urgent_over_bg;
        }
        return index;
    }
    return NONE;
}

static int read_slot(const q4_slab *s, uint32_t index, struct slab_io_account *account) {
    int err = read_record(&s->slots[index].source, s->data + (size_t)index * s->sizes.slot_bytes,
                          s->sizes.slot_bytes, account);
    if (!err && s->hi_stride)
        err = read_record(&s->hi_sources[index], s->hi_data + (size_t)index * s->hi_stride,
                          s->hi_stride, account);
    return err;
}

static void *io_worker(void *arg) {
    q4_slab *s = arg;
    pthread_mutex_lock(&s->lock);
    for (;;) {
        uint32_t index;
        while ((index = io_pop(s)) == NONE && !s->stopping) pthread_cond_wait(&s->io, &s->lock);
        if (index == NONE) break;
        struct slot *slot = &s->slots[index];
        pthread_mutex_unlock(&s->lock);
        struct slab_io_account io = {0};
        struct slab_io_account *account = slot->io_account ? &io : NULL;
        int err = read_slot(s, index, account);
        @autoreleasepool {
            pthread_mutex_lock(&s->lock);
            /* A demand request attached to a speculative read that failed: that request reads it again, once,
             * and owns the outcome. The check and the publication below share one lock hold, so a request cannot
             * attach in between. */
            while (err && slot->reread) {
                slot->reread = 0;
                slot->spec = 0;
                pthread_mutex_unlock(&s->lock);
                err = read_slot(s, index, account);
                pthread_mutex_lock(&s->lock);
            }
            /* Only a failure some demand request depends on poisons the cache; a read-ahead nobody asked for
             * leaves a failed slot that its pin holder releases, and a later demand request reads it again. */
            if (err && !slot->spec && !atomic_load_explicit(&s->first_io_error, memory_order_relaxed))
                atomic_store_explicit(&s->first_io_error, err, memory_order_relaxed);
            if (!err && s->ready_value == UINT64_MAX) err = EOVERFLOW;
            if (slot->io_account) {
                struct slab_io_account *a = slot->io_account;
                a->calls += io.calls;
                a->bytes += io.bytes;
                a->failed += err != 0;
                a->completed += err == 0;
                --a->pending;
                if (err && !a->first_error) a->first_error = err;
                slot->io_account = NULL;
            }
            if (slot->bg_run) {
                slot->bg_run = 0;
                --s->bg_active;
            }
            if (slot->pf) {
                if (err) { slot->pf = 0; --s->pf_stats.live; }
                else ++s->pf_stats.completed;
            }
            if (err) {
                slot->error = err;
                slot->state = SLOT_FAILED;
                if (!slot->pins) free_slot_locked(s, index);
            } else if (s->no_app_lru && !slot->pins) {
                free_slot_locked(s, index);
            } else {
                /* Allocate values in completion order under the same lock used
                 * for publication. A higher value cannot expose unfinished IO. */
                slot->ready_value = ++s->ready_value;
                ((__bridge id<MTLSharedEvent>)s->ready_event).signaledValue = slot->ready_value;
                slot->state = SLOT_READY;
                if (slot->demote && !slot->pins) demote_locked(s, index);
            }
            --s->io_pending;
            pthread_cond_broadcast(&s->changed);
        }
    }
    pthread_mutex_unlock(&s->lock);
    return NULL;
}

static void rebase(q4_affine_view *v, uint64_t disk, uint64_t memory) {
    v->q.offset = memory + (v->q.offset - disk);
    v->scale.offset = memory + (v->scale.offset - disk);
    v->bias.offset = memory + (v->bias.offset - disk);
}

/* The first demand use of a fill is its admission; later ones are re-references. */
static void slot_demand_locked(q4_slab *s, uint32_t index) {
    struct slot *slot = &s->slots[index];
    if (s->layer) {
        slot->used = 1;
        queue_remove(s, index);
        queue_front(s, index, SLAB_QUEUE_MAIN);
        return;
    }
    if (!slot->used) {
        slot->used = 1;
        return;
    }
    if (slot->freq < SLAB_FREQ_MAX) ++slot->freq;
    if (slot->queue == SLAB_QUEUE_MAIN) {
        queue_remove(s, index);
        queue_front(s, index, SLAB_QUEUE_MAIN);
    }
}

/* A prediction refreshes recency in Main but earns no credit. */
static void slot_predict_locked(q4_slab *s, uint32_t index) {
    if (s->slots[index].queue == SLAB_QUEUE_MAIN) {
        queue_remove(s, index);
        queue_front(s, index, SLAB_QUEUE_MAIN);
    }
}

/* protect skips slots touched by the current forward (prefetch displacement). */
static bool evictable(const q4_slab *s, uint32_t index, bool protect) {
    const struct slot *slot = &s->slots[index];
    return !slot->pins && slot->state == SLOT_READY && !(protect && s->touched[index] == s->generation);
}

/* Small is a FIFO: a re-referenced key moves to Main, a cold one is evicted and
 * remembered in the ghost ring. A key no demand ever used is not remembered. */
static uint32_t evict_small_locked(q4_slab *s, bool protect) {
    uint32_t n = s->q_count[SLAB_QUEUE_SMALL], index = s->q_tail[SLAB_QUEUE_SMALL];
    while (n-- && index != NONE) {
        struct slot *slot = &s->slots[index];
        const uint32_t prev = slot->prev;
        if (evictable(s, index, protect)) {
            if (slot->freq) {
                slot->freq = 0;
                queue_remove(s, index);
                queue_front(s, index, SLAB_QUEUE_MAIN);
            } else {
                if (slot->used) ghost_push(s, slot->key);
                unindex(s, index);
                return index;
            }
        }
        index = prev;
    }
    return NONE;
}

/* Main is an LRU whose tail spends one hit of credit per pass before eviction. */
static uint32_t evict_main_locked(q4_slab *s, bool protect) {
    for (unsigned pass = 0; pass <= SLAB_FREQ_MAX; ++pass) {
        uint32_t n = s->q_count[SLAB_QUEUE_MAIN], index = s->q_tail[SLAB_QUEUE_MAIN];
        while (n-- && index != NONE) {
            struct slot *slot = &s->slots[index];
            const uint32_t prev = slot->prev;
            if (evictable(s, index, protect)) {
                if (!slot->freq) {
                    unindex(s, index);
                    return index;
                }
                --slot->freq;
                queue_remove(s, index);
                queue_front(s, index, SLAB_QUEUE_MAIN);
            }
            index = prev;
        }
    }
    return NONE;
}

/* Unindexes and returns a victim slot, or NONE when every slot is in use. Small
 * gives up a victim whenever it holds its share, whichever queue admits next. */
static uint32_t evict_slot_locked(q4_slab *s, bool protect) {
    uint32_t index = NONE;
    if (s->q_count[SLAB_QUEUE_SMALL] >= s->small_limit) index = evict_small_locked(s, protect);
    if (index == NONE) index = evict_main_locked(s, protect);
    if (index == NONE) index = evict_small_locked(s, protect);
    return index != NONE ? index : evict_main_locked(s, protect);
}

/* Idle cold slots, tail first, Small before Main. Passing a pinned or loading slot is free, but the first idle slot
 * that is not cold ends its queue's scan: everything behind it was used more recently. Counts up to limit; with
 * take, unindexes the first one found (remembered in the ghost ring like any Small eviction) and returns it. */
static size_t cold_idle_locked(q4_slab *s, size_t limit, uint32_t *take) {
    size_t n = 0;
    for (unsigned q = SLAB_QUEUE_SMALL; q <= SLAB_QUEUE_MAIN && n < limit; ++q) {
        for (uint32_t i = s->q_tail[q]; i != NONE && n < limit; i = s->slots[i].prev) {
            const struct slot *slot = &s->slots[i];
            if (slot->pins || slot->state != SLOT_READY) continue;
            if (!slot->cold) break;
            if (take) {
                if (q == SLAB_QUEUE_SMALL && slot->used) ghost_push(s, slot->key);
                unindex(s, i);
                *take = i;
                return 1;
            }
            ++n;
        }
    }
    return n;
}

bool slab_spec_fits_locked(q4_slab *s, size_t missing, size_t reserve) {
    const size_t want = missing + reserve;
    size_t pool = 0;
    for (uint32_t i = s->free_slot; i != NONE && pool < want; i = s->slots[i].link) ++pool;
    if (pool < missing && pool + cold_idle_locked(s, missing - pool, NULL) < missing) return false;
    for (unsigned q = SLAB_QUEUE_SMALL; q <= SLAB_QUEUE_MAIN && pool < want; ++q) {
        for (uint32_t i = s->q_tail[q]; i != NONE && pool < want; i = s->slots[i].prev)
            if (!s->slots[i].pins && s->slots[i].state == SLOT_READY) ++pool;
    }
    return pool >= want;
}

void slab_cool_idle_locked(q4_slab *s) {
    for (unsigned q = SLAB_QUEUE_SMALL; q <= SLAB_QUEUE_MAIN; ++q) {
        for (uint32_t i = s->q_tail[q]; i != NONE; i = s->slots[i].prev)
            if (!s->slots[i].pins && s->slots[i].state == SLOT_READY) s->slots[i].cold = 1;
    }
}

void slab_touch_locked(q4_slab *s, struct expert_key key) {
    if (s->no_app_lru) return;
    uint32_t index = s->lookup[find_bucket(s, key)];
    if (index != NONE && s->slots[index].state == SLOT_READY) {
        s->slots[index].demote = 0;
        s->slots[index].cold = 0;
        slot_demand_locked(s, index);
        if (s->touched) s->touched[index] = s->generation;
    }
}

int slab_acquire_locked(q4_slab *s, struct expert_key key, struct slab_source source,
                        const struct slab_source *hi_source,
                        bool pin, bool wait_for_slot, bool urgent, bool demand, struct slab_io_account *account,
                        enum slab_access *access, uint32_t *out, struct expert_key *evicted) {
    const bool spec = !demand;
    if (evicted) *evicted = (struct expert_key){.layer = UINT32_MAX};
    for (;;) {
        uint32_t index = s->lookup[find_bucket(s, key)];
        if (index != NONE) {
            struct slot *slot = &s->slots[index];
            if (slot->state == SLOT_FAILED) {
                /* A read-ahead's failed fill, still pinned by the command that issued it: a demand request reads
                 * it again, and owns the outcome. */
                if (!demand || !slot->spec) return slot->error;
                if (pin && slot->pins == UINT64_MAX) return EOVERFLOW;
                slot->state = SLOT_LOADING;
                slot->error = 0;
                slot->spec = 0;
                slot->source = source;
                if (s->hi_stride) s->hi_sources[index] = *hi_source;
                slot->io_account = account;
                if (account) ++account->pending;
                io_push(s, index, urgent ? LANE_URGENT : LANE_BACKGROUND);
                ++s->io_pending;
                *access = SLAB_QUEUED;
                pthread_cond_signal(&s->io);
            } else {
                if (pin && slot->pins == UINT64_MAX) return EOVERFLOW;
                *access = slot->state == SLOT_READY ? SLAB_READY : SLAB_PENDING;
                if (urgent && slot->state == SLOT_LOADING && slot->lane == LANE_BACKGROUND) {
                    io_unlink(s, index);
                    io_push(s, index, LANE_URGENT);
                    *access = SLAB_PROMOTED;
                    /* Idle workers may be parked on the background cap. */
                    pthread_cond_signal(&s->io);
                }
            }
            if (urgent && slot->pf) {
                slot->pf = 0;
                --s->pf_stats.live;
                if (slot->state == SLOT_READY) ++s->pf_stats.useful_ready;
                else ++s->pf_stats.useful_late;
            }
            /* A read-ahead that finds its key resident only pins it: recency, credit and cold marks stay as the
             * demand history left them. */
            if (!spec) {
                if (s->touched) s->touched[index] = s->generation;
                slot->demote = 0;
                slot->cold = 0;
                if (slot->spec) {
                    /* First demand reference to a read-ahead fill. If the read is still running and fails, this
                     * request reads it again rather than inherit the speculative failure. */
                    slot->spec = 0;
                    if (slot->state == SLOT_LOADING) slot->reread = 1;
                }
                /* Pinned or urgent requests are demand; the rest are predictions. */
                if (!s->no_app_lru) {
                    if (pin || urgent) slot_demand_locked(s, index);
                    else slot_predict_locked(s, index);
                }
            }
        } else {
            const bool admit_main = !s->no_app_lru && ghost_peek(s, key);
            if (s->free_slot != NONE) {
                index = s->free_slot;
                s->free_slot = s->slots[index].link;
            } else {
                if (s->no_app_lru) return EAGAIN;
                index = NONE;
                if (spec) {
                    /* Never a hot slot, and never wait for one: the caller proved capacity or does without. */
                    cold_idle_locked(s, 1, &index);
                } else if (s->layer) {
                    index = layer_victim(s, key.layer);
                    if (index != NONE) unindex(s, index);
                } else {
                    index = evict_slot_locked(s, false);
                }
                if (index == NONE) {
                    if (spec || !wait_for_slot) return EAGAIN;
                    pthread_cond_wait(&s->changed, &s->lock);
                    continue;
                }
                if (evicted) *evicted = s->slots[index].key;
                if (s->slots[index].pf) {
                    s->slots[index].pf = 0;
                    --s->pf_stats.live;
                    ++s->pf_stats.wasted;
                }
            }
            if (admit_main) ghost_take(s, key);
            s->slots[index] = (struct slot){.key = key, .state = SLOT_LOADING, .source = source,
                                           .io_account = account, .used = demand && (pin || urgent), .spec = spec};
            if (s->hi_stride) s->hi_sources[index] = *hi_source;
            if (account) ++account->pending;
            s->lookup[find_bucket(s, key)] = index;
            if (s->layer) ++s->layer->slots[key.layer];
            queue_front(s, index, (s->layer || admit_main) ? SLAB_QUEUE_MAIN : SLAB_QUEUE_SMALL);
            if (s->touched) s->touched[index] = s->generation;
            io_push(s, index, urgent ? LANE_URGENT : LANE_BACKGROUND);
            ++s->io_pending;
            *access = SLAB_QUEUED;
            pthread_cond_signal(&s->io);
            pthread_cond_broadcast(&s->changed);
        }
        if (pin) ++s->slots[index].pins;
        *out = index;
        return 0;
    }
}

void slab_prefetch_locked(q4_slab *s, struct expert_key key, struct slab_source source,
                          const struct slab_source *hi_source) {
    q4_slab_prefetch_stats *st = &s->pf_stats;
    if (!s->pf_cap) return;
    uint32_t index = s->lookup[find_bucket(s, key)];
    if (index != NONE) {
        struct slot *slot = &s->slots[index];
        if (slot->state == SLOT_READY) {
            ++st->resident_hits;
            slot_predict_locked(s, index);
            s->touched[index] = s->generation;
        } else if (slot->state == SLOT_LOADING) {
            ++st->inflight_hits;
        }
        return;
    }
    /* The live cap follows the usable slot count, not the opened capacity: after a pressure shrink the
     * same quarter-of-the-cache rule applies to what is actually resident. */
    uint64_t live_cap = (uint64_t)s->active_slots / 4;
    if (!live_cap) live_cap = 1;
    if (live_cap > s->pf_cap) live_cap = s->pf_cap;
    if (st->live >= live_cap) {
        ++st->skipped_cap;
        return;
    }
    const bool admit_main = ghost_peek(s, key);
    if (s->free_slot != NONE) {
        index = s->free_slot;
        s->free_slot = s->slots[index].link;
    } else {
        /* Only experts untouched by this forward may be displaced: a prediction
         * must never push out something the current token still needs. */
        index = evict_slot_locked(s, true);
        if (index == NONE) {
            ++st->skipped_nospace;
            return;
        }
        if (s->slots[index].pf) {
            s->slots[index].pf = 0;
            --st->live;
            ++st->wasted;
        }
        ++st->evictions;
    }
    if (admit_main) ghost_take(s, key);
    s->slots[index] = (struct slot){.key = key, .state = SLOT_LOADING, .source = source, .pf = 1};
    if (s->hi_stride) s->hi_sources[index] = *hi_source;
    s->lookup[find_bucket(s, key)] = index;
    if (s->layer) ++s->layer->slots[key.layer];
    queue_front(s, index, (s->layer || admit_main) ? SLAB_QUEUE_MAIN : SLAB_QUEUE_SMALL);
    s->touched[index] = s->generation;
    io_push(s, index, LANE_BACKGROUND);
    ++s->io_pending;
    ++st->issued;
    if (++st->live > st->live_peak) st->live_peak = st->live;
    pthread_cond_signal(&s->io);
}

void slab_prefetch_protect_locked(q4_slab *s, struct expert_key key) {
    if (!s->pf_cap) return;
    uint32_t index = s->lookup[find_bucket(s, key)];
    if (index != NONE) s->touched[index] = s->generation;
}

void slab_prefetch_flush_locked(q4_slab *s) {
    if (!s->pf_stats.live) return;
    for (size_t i = 0; i < s->sizes.slots; ++i) {
        if (!s->slots[i].pf) continue;
        s->slots[i].pf = 0;
        ++s->pf_stats.wasted;
        /* A prediction nobody asked for this forward is the first victim next time. */
        demote_locked(s, (uint32_t)i);
    }
    s->pf_stats.live = 0;
}

int slab_prefetch_configure(q4_slab *s, uint64_t max_live, unsigned bg_cap) {
    if (!s || s->no_app_lru || !s->hi_stride || !max_live) return EINVAL;
    pthread_mutex_lock(&s->lock);
    if (!s->touched) s->touched = calloc(s->sizes.slots, sizeof *s->touched);
    int err = s->touched ? 0 : ENOMEM;
    if (!err) {
        uint64_t limit = s->sizes.slots / 4;
        s->pf_cap = max_live < limit ? max_live : (limit ? limit : 1);
        /* Leave at least one worker for urgent reads. */
        unsigned most = s->worker_count > 1 ? s->worker_count - 1 : 1;
        s->bg_cap = bg_cap && bg_cap < most ? bg_cap : most;
        s->generation = 1;
    }
    pthread_mutex_unlock(&s->lock);
    return err;
}

void slab_prefetch_begin_forward(q4_slab *s) {
    pthread_mutex_lock(&s->lock);
    if (s->pf_cap) {
        ++s->generation;
        slab_prefetch_flush_locked(s);
    }
    pthread_mutex_unlock(&s->lock);
}

q4_slab_prefetch_stats slab_prefetch_get_stats(q4_slab *s) {
    pthread_mutex_lock(&s->lock);
    q4_slab_prefetch_stats out = s->pf_stats;
    out.unit_bytes = s->sizes.slot_bytes + s->hi_stride;
    out.pf_cap = s->pf_cap;
    out.bg_cap = s->bg_cap;
    pthread_mutex_unlock(&s->lock);
    return out;
}

void slab_prefetch_clear_stats(q4_slab *s) {
    pthread_mutex_lock(&s->lock);
    /* live is a gauge of slots still waiting for a demand request, not a counter. */
    s->pf_stats = (q4_slab_prefetch_stats){.live = s->pf_stats.live, .live_peak = s->pf_stats.live};
    pthread_mutex_unlock(&s->lock);
}

int q4_slab_acquire(q4_slab *s, uint32_t layer, bool mtp, uint32_t expert,
                    bool wait_for_slot, q4_slab_lease *out) {
    if (!s || !out) return EINVAL;
    *out = (q4_slab_lease){0};
    packfmt_expert_view view;
    int err = pack_error(packfmt_expert(s->pack, layer, mtp, expert, &view));
    if (err) return err;
    struct expert_key key = {.layer = layer, .expert = expert, .mtp = mtp};
    struct slab_source source = {.fd = view.fd, .offset = view.blob.offset};
    pthread_mutex_lock(&s->lock);
    if (s->cpu_pins == UINT64_MAX) {
        pthread_mutex_unlock(&s->lock);
        return EOVERFLOW;
    }
    ++s->cpu_pins;
    uint32_t index;
    enum slab_access access;
    err = slab_acquire_locked(s, key, source, NULL, true, wait_for_slot, false, true, NULL, &access, &index, NULL);
    if (err) --s->cpu_pins;
    pthread_mutex_unlock(&s->lock);
    if (err) return err;
    uint64_t memory = (uint64_t)index * s->sizes.slot_bytes;
    *out = (q4_slab_lease){.blob = {memory, view.blob.bytes}, .gate_up = view.gate_up,
                          .down = view.down, ._owner = s, ._slot = index};
    rebase(&out->gate_up, view.blob.offset, memory);
    rebase(&out->down, view.blob.offset, memory);
    return 0;
}

int slab_wait_locked(q4_slab *s, uint32_t index, bool wait_for_io) {
    const struct slot *slot = &s->slots[index];
    while (slot->state == SLOT_LOADING) {
        if (!wait_for_io) return EAGAIN;
        pthread_cond_wait(&s->changed, &s->lock);
    }
    return slot->error;
}

int q4_slab_wait(const q4_slab_lease *lease, bool wait_for_io) {
    if (!lease || !lease->_owner) return EINVAL;
    q4_slab *s = lease->_owner;
    pthread_mutex_lock(&s->lock);
    int err = slab_wait_locked(s, lease->_slot, wait_for_io);
    pthread_mutex_unlock(&s->lock);
    return err;
}

void q4_slab_release(q4_slab_lease *lease) {
    if (!lease || !lease->_owner) return;
    q4_slab *s = lease->_owner;
    pthread_mutex_lock(&s->lock);
    --s->cpu_pins;
    slab_unpin_locked(s, lease->_slot);
    *lease = (q4_slab_lease){0};
    pthread_mutex_unlock(&s->lock);
}

q4_slab_sizes q4_slab_get_sizes(const q4_slab *s) { return s ? s->sizes : (q4_slab_sizes){0}; }
id<MTLBuffer> q4_slab_buffer(q4_slab *s) { return s ? (__bridge id<MTLBuffer>)s->buffer : nil; }

static void dispose(q4_slab *s) {
    slab_cancel_growth_locked(s); /* drain the blit before unmapping either anchor */
    if (s->buffer) CFRelease(s->buffer);  /* buffer deallocator owns the aligned allocation */
    if (s->hi_buffer) CFRelease(s->hi_buffer);
    if (s->ready_event) CFRelease(s->ready_event);
    if (s->adapt.lo_anchor) CFRelease(s->adapt.lo_anchor);  /* anchor deallocators own the regions */
    if (s->adapt.hi_anchor) CFRelease(s->adapt.hi_anchor);
    if (s->adapt.device) CFRelease(s->adapt.device);
    free(s->slots);
    free(s->lookup);
    free(s->ghost);
    free(s->ghost_lookup);
    free(s->hi_sources);
    free(s->gpu_pins);
    free(s->touched);
    free(s->layer);
    free(s);
}

/* Pressure-adaptive capacity. The regions are anonymous mmaps at full capacity;
 * the Metal buffers bound to GPU work are prefix wrappers over them. Metal wires
 * the whole range of a NoCopy buffer on first GPU use, so the tail of the
 * regions can only be handed back (MADV_FREE_REUSABLE) once the larger wrapper
 * has been released and unwired; reclaim passes verify per-page dirtiness. */
enum { RECLAIM_SETTLE_NS = 700000000, RECLAIM_RETRY_NS = 400000000, RECLAIM_MAX_PASSES = 12,
       RECLAIM_DIRTY_DIVISOR = 64 };

static uint64_t uptime_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static int adapt_region(id<MTLDevice> device, size_t bytes, unsigned char **region, void **anchor) {
    void *base = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (base == MAP_FAILED) return errno;
    id<MTLBuffer> owner = [device newBufferWithBytesNoCopy:base length:bytes
                                                   options:MTLResourceStorageModeShared
                                               deallocator:^(void *p, NSUInteger length) { munmap(p, length); }];
    if (!owner) { munmap(base, bytes); return ENOMEM; }
    *region = base;
    *anchor = (__bridge_retained void *)owner;
    return 0;
}

static id<MTLBuffer> adapt_wrap(const q4_slab *s, unsigned char *region, size_t bytes) {
    return [(__bridge id<MTLDevice>)s->adapt.device newBufferWithBytesNoCopy:region length:bytes
                                                                     options:MTLResourceStorageModeShared
                                                                 deallocator:nil];
}

static int adapt_init(q4_slab *s, id<MTLDevice> device, size_t count, size_t stride, size_t hi_stride) {
    struct slab_adapt *a = &s->adapt;
    a->device = (__bridge_retained void *)device;
    int err = adapt_region(device, count * stride, &a->lo_region, &a->lo_anchor);
    if (!err) err = adapt_region(device, count * hi_stride, &a->hi_region, &a->hi_anchor);
    if (err) return err;
    id<MTLBuffer> lo = adapt_wrap(s, a->lo_region, s->active_slots * stride);
    id<MTLBuffer> hi = adapt_wrap(s, a->hi_region, s->active_slots * hi_stride);
    if (!lo || !hi) return ENOMEM;
    s->data = a->lo_region;
    s->hi_data = a->hi_region;
    s->buffer = (__bridge_retained void *)lo;
    s->hi_buffer = (__bridge_retained void *)hi;
    a->dropped_from = s->active_slots; /* The unused tail has never been wired or dirtied. */
    a->madvised_from = count;
    a->enabled = true;
    return 0;
}

/* A page wired by Metal can still have DIRTY set after the kernel has
 * explicitly marked it REUSABLE. Keep reporting the raw dirty byte count. */
static uint64_t dirty_bytes(const void *base, size_t bytes, bool *all_reusable) {
    const size_t page = (size_t)getpagesize();
    int info[4096];
    uint64_t dirty = 0;
    for (size_t off = 0; off < bytes;) {
        size_t chunk = bytes - off < sizeof info / sizeof *info * page ? bytes - off : sizeof info / sizeof *info * page;
        mach_vm_size_t n = chunk / page;
        if (mach_vm_page_range_query(mach_task_self(), (mach_vm_address_t)((uintptr_t)base + off), chunk,
                                     (mach_vm_address_t)(uintptr_t)info, &n) || n != chunk / page) {
            *all_reusable = false;
            return bytes;
        }
        for (mach_vm_size_t i = 0; i < n; ++i) {
            if (info[i] & VM_PAGE_QUERY_PAGE_DIRTY) dirty += page;
            if (info[i] && !(info[i] & VM_PAGE_QUERY_PAGE_REUSABLE)) *all_reusable = false;
        }
        off += chunk;
    }
    return dirty;
}

static void relocate_slot(q4_slab *s, uint32_t src, uint32_t dst) {
    memcpy(s->data + (size_t)dst * s->sizes.slot_bytes, s->data + (size_t)src * s->sizes.slot_bytes,
           s->sizes.slot_bytes);
    memcpy(s->hi_data + (size_t)dst * s->hi_stride, s->hi_data + (size_t)src * s->hi_stride, s->hi_stride);
    s->hi_sources[dst] = s->hi_sources[src];
    if (s->touched) { s->touched[dst] = s->touched[src]; s->touched[src] = 0; }
    const struct slot moved = s->slots[src];
    s->lookup[find_bucket(s, moved.key)] = dst; /* still reached through src's slot record */
    s->slots[dst] = moved;
    if (moved.prev != NONE) s->slots[moved.prev].next = dst;
    else s->q_head[moved.queue] = dst;
    if (moved.next != NONE) s->slots[moved.next].prev = dst;
    else s->q_tail[moved.queue] = dst;
}

static void restore_tail(q4_slab *s, size_t target) {
    struct slab_adapt *a = &s->adapt;
    const size_t first = a->madvised_from;
    if (first < target) {
        const size_t stride = s->sizes.slot_bytes, hi_stride = s->hi_stride;
        madvise(a->lo_region + first * stride, (target - first) * stride, MADV_FREE_REUSE);
        madvise(a->hi_region + first * hi_stride, (target - first) * hi_stride, MADV_FREE_REUSE);
        a->stats.restored_bytes += (target - first) * (stride + hi_stride);
        a->madvised_from = target;
    }
    if (a->dropped_from < target) a->dropped_from = target;
}

void slab_cancel_growth_locked(q4_slab *s) {
    struct slab_adapt *a = &s->adapt;
    if (!a->wire) return;
    [(__bridge id<MTLCommandBuffer>)a->wire waitUntilCompleted];
    CFRelease(a->wire);
    CFRelease(a->next_lo);
    CFRelease(a->next_hi);
    a->wire = a->next_lo = a->next_hi = NULL;
    /* Even a cancelled blit can have wired the whole new tail. */
    a->attempts = 0;
    a->next_attempt_ns = uptime_ns() + RECLAIM_SETTLE_NS;
}

int slab_prepare_growth_locked(q4_slab *s, size_t target, bool wait) {
    struct slab_adapt *a = &s->adapt;
    if (!a->enabled) return ENOTSUP;
    if (target < s->active_slots || target > s->sizes.slots) return EINVAL;
    if (target == s->active_slots) return 0; /* unchanged half of a mixed pool */
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)a->wire;
    if (!cb) {
        id<MTLBuffer> lo = adapt_wrap(s, a->lo_region, target * s->sizes.slot_bytes);
        id<MTLBuffer> hi = adapt_wrap(s, a->hi_region, target * s->hi_stride);
        id<MTLBuffer> sink = [lo.device newBufferWithLength:8 options:MTLResourceStorageModeShared];
        if (!lo || !hi || !sink) return ENOMEM;
        cb = [[lo.device newCommandQueue] commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) return ENOMEM;
        /* First binding wires the entire prefix. Touch only unallocated tail
         * words so CPU fills and GPU reads can continue on the old prefix. */
        restore_tail(s, target);
        [blit copyFromBuffer:lo sourceOffset:lo.length - 4 toBuffer:sink destinationOffset:0 size:4];
        [blit copyFromBuffer:hi sourceOffset:hi.length - 4 toBuffer:sink destinationOffset:4 size:4];
        [blit endEncoding];
        a->next_lo = (__bridge_retained void *)lo;
        a->next_hi = (__bridge_retained void *)hi;
        a->wire = (__bridge_retained void *)cb;
        [cb commit];
    } else if (((__bridge id<MTLBuffer>)a->next_lo).length != target * s->sizes.slot_bytes) {
        return EBUSY;
    }
    if (wait) [cb waitUntilCompleted];
    const MTLCommandBufferStatus status = cb.status;
    if (status == MTLCommandBufferStatusError) return EIO;
    return status == MTLCommandBufferStatusCompleted ? 0 : EINPROGRESS;
}

int slab_resize_locked(q4_slab *s, size_t target, int (*quiesce)(void *), void *ctx,
                       q4_slab_resize_report *report) {
    struct slab_adapt *a = &s->adapt;
    if (!a->enabled) return ENOTSUP;
    const size_t capacity = s->sizes.slots, from = s->active_slots;
    const size_t stride = s->sizes.slot_bytes, hi_stride = s->hi_stride;
    if (report) *report = (q4_slab_resize_report){.from_slots = from, .to_slots = from};
    if (!target || target > capacity) return EINVAL;
    /* Safe point: no queued/active read, no submitted GPU use, nothing the owner
     * still has running. The lock is released while waiting, so only a thread
     * that submits work could invalidate this; the decode thread is the caller. */
    for (;;) {
        int rc = quiesce ? quiesce(ctx) : 0;
        if (rc && rc != EAGAIN) return rc;
        if (!rc && !s->io_pending && s->gpu_free_count == s->gpu_limit) break;
        pthread_cond_wait(&s->changed, &s->lock);
    }
    if (target == from) return 0;
    if (s->cpu_pins) return EBUSY;
    size_t live = 0;
    for (unsigned q = 0; q < 2; ++q) {
        for (uint32_t i = s->q_head[q]; i != NONE; i = s->slots[i].next) {
            if (s->slots[i].pins || s->slots[i].state != SLOT_READY) return EBUSY;
            ++live;
        }
    }
    id<MTLBuffer> lo, hi;
    if (a->wire && target > from) {
        int rc = slab_prepare_growth_locked(s, target, true);
        if (rc) return rc;
        lo = (__bridge_transfer id<MTLBuffer>)a->next_lo;
        hi = (__bridge_transfer id<MTLBuffer>)a->next_hi;
        CFRelease(a->wire);
        a->wire = a->next_lo = a->next_hi = NULL;
    } else {
        slab_cancel_growth_locked(s);
        lo = adapt_wrap(s, a->lo_region, target * stride);
        hi = adapt_wrap(s, a->hi_region, target * hi_stride);
    }
    if (!lo || !hi) return ENOMEM;
    unsigned char *used = target < from ? calloc(from, 1) : NULL;
    if (target < from && !used) return ENOMEM;

    /* Shrink eviction must already honour the target's Small share. */
    s->small_limit = small_limit_for(target);
    size_t evicted = 0, relocated = 0;
    uint64_t relocate_ns = 0;
    if (target < from) {
        const uint64_t begin = uptime_ns();
        /* Evict by the admission policy down to the new capacity, then compact
         * the survivors that sit above it into free slots below it. */
        while (live > target) {
            const uint32_t victim = evict_slot_locked(s, false);
            if (s->slots[victim].pf) { /* an unconsumed prefetch dropped by a shrink */
                s->slots[victim].pf = 0;
                --s->pf_stats.live;
                ++s->pf_stats.wasted;
            }
            --live; ++evicted;
        }
        for (unsigned q = 0; q < 2; ++q)
            for (uint32_t i = s->q_head[q]; i != NONE; i = s->slots[i].next) used[i] = 1;
        uint32_t dst = 0;
        for (uint32_t src = (uint32_t)target; src < from; ++src) {
            if (!used[src]) continue;
            while (used[dst]) ++dst;
            relocate_slot(s, src, dst);
            used[src] = 0;
            used[dst] = 1;
            ++relocated;
        }
        s->free_slot = NONE;
        for (uint32_t i = (uint32_t)target; i-- > 0;)
            if (!used[i]) { s->slots[i] = (struct slot){.link = s->free_slot}; s->free_slot = i; }
        for (size_t i = target; i < from; ++i) s->slots[i] = (struct slot){.prev = NONE, .next = NONE, .link = NONE};
        free(used);
        relocate_ns = uptime_ns() - begin;
    } else {
        restore_tail(s, target);
        for (size_t i = target; i-- > from;) {
            s->slots[i] = (struct slot){.link = s->free_slot};
            s->free_slot = (uint32_t)i;
        }
    }
    void *old_lo = s->buffer, *old_hi = s->hi_buffer;
    s->buffer = (__bridge_retained void *)lo;
    s->hi_buffer = (__bridge_retained void *)hi;
    CFRelease(old_lo);
    CFRelease(old_hi);
    s->active_slots = target;
    if (target < from) {
        a->attempts = 0;
        a->next_attempt_ns = uptime_ns() + RECLAIM_SETTLE_NS;
    }
    ++a->stats.resizes;
    a->stats.evicted_slots += evicted;
    a->stats.relocated_slots += relocated;
    a->stats.relocated_bytes += relocated * (stride + hi_stride);
    if (report) *report = (q4_slab_resize_report){.from_slots = from, .to_slots = target, .evicted = evicted,
        .relocated = relocated, .relocated_bytes = relocated * (stride + hi_stride), .relocate_ns = relocate_ns};
    return 0;
}

uint64_t slab_reclaim_due_ns_locked(const q4_slab *s) {
    const struct slab_adapt *a = &s->adapt;
    return a->enabled && !a->wire && a->dropped_from > s->active_slots && a->attempts < RECLAIM_MAX_PASSES
               ? a->next_attempt_ns : 0;
}

bool slab_reclaim_locked(q4_slab *s, uint64_t now_ns, q4_slab_reclaim_report *report) {
    struct slab_adapt *a = &s->adapt;
    const uint64_t due = slab_reclaim_due_ns_locked(s);
    if (!due || now_ns < due) return false;
    const size_t first = s->active_slots, count = a->dropped_from - first;
    const size_t lo_bytes = count * s->sizes.slot_bytes, hi_bytes = count * s->hi_stride;
    unsigned char *lo = a->lo_region + first * s->sizes.slot_bytes, *hi = a->hi_region + first * s->hi_stride;
    const int lo_rc = madvise(lo, lo_bytes, MADV_FREE_REUSABLE);
    const int hi_rc = madvise(hi, hi_bytes, MADV_FREE_REUSABLE);
    if (first < a->madvised_from) a->madvised_from = first;
    bool all_reusable = true;
    uint64_t dirty = dirty_bytes(lo, lo_bytes, &all_reusable);
    dirty += dirty_bytes(hi, hi_bytes, &all_reusable);
    const bool verified = !lo_rc && !hi_rc && (all_reusable || dirty <= (lo_bytes + hi_bytes) / RECLAIM_DIRTY_DIVISOR);
    ++a->attempts;
    ++a->stats.reclaim_passes;
    if (a->attempts > 1) ++a->stats.reclaim_retries;
    a->stats.tail_dirty_bytes = dirty;
    if (report) *report = (q4_slab_reclaim_report){.bytes = lo_bytes + hi_bytes, .dirty_bytes = dirty,
                                                  .attempts = a->attempts, .verified = verified};
    if (verified) {
        a->stats.reclaimed_bytes += lo_bytes + hi_bytes;
        a->dropped_from = first;
        a->attempts = 0;
    } else {
        a->next_attempt_ns = now_ns + RECLAIM_RETRY_NS;
    }
    return true;
}

void slab_capacity_stats_locked(const q4_slab *s, q4_slab_capacity_stats *out) {
    const struct slab_adapt *a = &s->adapt;
    *out = a->stats;
    out->capacity_slots = s->sizes.slots;
    out->active_slots = s->active_slots;
    out->min_pool_capacity = s->sizes.slots;
    out->max_slot_bytes = s->sizes.slot_bytes + s->hi_stride;
    out->active_low_bytes = s->active_slots * s->sizes.slot_bytes;
    out->active_high_bytes = s->active_slots * s->hi_stride;
    out->live_slots = s->q_count[SLAB_QUEUE_SMALL] + s->q_count[SLAB_QUEUE_MAIN];
    out->pending_bytes = a->enabled && a->dropped_from > s->active_slots
                             ? (a->dropped_from - s->active_slots) * (s->sizes.slot_bytes + s->hi_stride) : 0;
}

int q4_slab_destroy(q4_slab *s) {
    if (!s) return 0;
    pthread_mutex_lock(&s->lock);
    if (s->cpu_pins) { pthread_mutex_unlock(&s->lock); return EBUSY; }
    s->stopping = true;
    pthread_cond_broadcast(&s->io);
    while (s->gpu_free_count != s->gpu_limit) pthread_cond_wait(&s->changed, &s->lock);
    pthread_mutex_unlock(&s->lock);
    for (unsigned i = 0; i < s->worker_count; ++i) pthread_join(s->workers[i], NULL);
    pthread_cond_destroy(&s->changed);
    pthread_cond_destroy(&s->io);
    pthread_mutex_destroy(&s->lock);
    dispose(s);
    return 0;
}

int slab_nocache(int fd) {
    int result;
    do { result = fcntl(fd, F_NOCACHE, 1); } while (result < 0 && errno == EINTR);
    return result < 0 ? errno : 0;
}

static int configure_expert_files(const packfmt *pack, uint64_t *total) {
    /* FORMAT.md §6: a native pack shares one geometry across every expert file.
     * Configure just those borrowed FDs once; neither resident nor Engram FDs
     * have their cache policy changed here. */
    uint64_t files = 0;
    for (unsigned mtp = 0; mtp <= 1; ++mtp) {
        for (uint32_t layer = 0;; ++layer) {
            packfmt_expert_view view;
            int rc = packfmt_expert(pack, layer, mtp, 0, &view);
            if (rc == PACKFMT_NOT_FOUND) break;
            if (rc != PACKFMT_OK) return pack_error(rc);
            int err = slab_nocache(view.fd);
            if (err) return err;
            ++files;
        }
    }
    uint32_t lo = 0, hi = UINT32_MAX; /* first index outside the common expert range */
    while (hi - lo > 1) {
        uint32_t mid = lo + (hi - lo) / 2;
        packfmt_expert_view view;
        int rc = packfmt_expert(pack, 0, false, mid, &view);
        if (rc == PACKFMT_OK) lo = mid;
        else if (rc == PACKFMT_NOT_FOUND) hi = mid;
        else return pack_error(rc);
    }
    *total = files > UINT64_MAX / hi ? UINT64_MAX : files * hi;
    return 0;
}

int q4_slab_create(const packfmt *pack, id<MTLDevice> device,
                   const q4_slab_options *o, q4_slab **out) {
    if (!out) return EINVAL;
    *out = NULL;
    if (!pack || !device || !o) return EINVAL;

    packfmt_expert_view probe;
    int err = pack_error(packfmt_expert(pack, 0, false, 0, &probe));
    if (err) return err;
    uint64_t expert_count;
    err = configure_expert_files(pack, &expert_count);
    if (err) return err;
    return slab_create(pack, device, o, probe.blob.bytes, 0, expert_count, false, out);
}

id<MTLBuffer> slab_alloc_buffer(id<MTLDevice> device, size_t length, int *error) {
    size_t page = (size_t)getpagesize();
    void *base;
    bool mapped = page >= Q4_FILE_PAGE_BYTES;
    if (mapped) {
        base = mmap(NULL, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (base == MAP_FAILED) { *error = errno; return nil; }
    } else {
        *error = posix_memalign(&base, Q4_FILE_PAGE_BYTES, length);
        if (*error) return nil;
    }
    *error = 0;
    id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:base length:length
                                                   options:MTLResourceStorageModeShared
                                               deallocator:^(void *p, NSUInteger length) {
        if (mapped) munmap(p, length);
        else free(p);
    }];
    if (!buffer) {
        if (mapped) munmap(base, length);
        else free(base);
        *error = ENOMEM;
    }
    return buffer;
}

int slab_create(const packfmt *pack, id<MTLDevice> device, const q4_slab_options *o,
                uint64_t stride, uint64_t hi_stride, uint64_t slot_limit, bool no_app_lru,
                q4_slab **out) {
    size_t page = (size_t)getpagesize();
    q4_slab_plan_info plan;
    int err = slab_plan(o, stride, hi_stride, &plan);
    if (err) return err;
    unsigned workers = slab_workers(o);
    uint32_t gpu_pins = slab_gpu_pins(o);
    size_t stack_bytes = slab_stack_size(page);
    uint64_t count = plan.slots;
    uint64_t device_slots = device.maxBufferLength / stride;
    if (count > device_slots) count = device_slots;
    if (hi_stride) {
        device_slots = device.maxBufferLength / hi_stride;
        if (count > device_slots) count = device_slots;
    }
    if (count > slot_limit) count = slot_limit;
    if (!count) return ENOSPC;
    if (o->pressure_adapt && (!hi_stride || no_app_lru || page < Q4_FILE_PAGE_BYTES || stride % page ||
                              hi_stride % page))
        return ENOTSUP;

    const uint64_t metadata = plan.metadata_bytes - (plan.slots - count) * slab_slot_metadata(hi_stride != 0);
    size_t active = count;
    if (o->initial_budget_bytes) {
        if (!o->pressure_adapt || o->initial_budget_bytes > o->mem_budget_bytes) return EINVAL;
        const uint64_t overhead = plan.reserved_total + metadata;
        if (o->initial_budget_bytes < overhead + stride + hi_stride) return ENOSPC;
        const uint64_t initial = (o->initial_budget_bytes - overhead) / (stride + hi_stride);
        if (initial < active) active = initial;
    }
    q4_slab *s = calloc(1, sizeof *s);
    if (!s) return ENOMEM;
    s->pack = pack;
    s->hi_stride = hi_stride;
    s->no_app_lru = no_app_lru;
    s->active_slots = active;
    atomic_init(&s->first_io_error, 0);
    s->sizes = (q4_slab_sizes){.slots = count, .slot_bytes = stride, .slab_bytes = count * stride,
                             .reserved_bytes = plan.reserved_total + count * hi_stride,
                             .metadata_bytes = metadata};
    s->q_head[0] = s->q_tail[0] = s->q_head[1] = s->q_tail[1] = NONE;
    s->small_limit = small_limit_for(active);
    for (unsigned lane = 0; lane < LANE_COUNT; ++lane) s->io_queue[lane] = (struct io_queue){NONE, NONE};
    s->buckets = 2 * (size_t)count;
    s->ghost_cap = (uint32_t)count;
    s->ghost_buckets = 2 * (size_t)count;
    s->gpu_free_count = s->gpu_limit = gpu_pins;
    s->slots = calloc(count, sizeof *s->slots);
    s->lookup = malloc(s->buckets * sizeof *s->lookup);
    s->ghost = calloc(count, sizeof *s->ghost);
    s->ghost_lookup = malloc(s->ghost_buckets * sizeof *s->ghost_lookup);
    s->gpu_pins = calloc(gpu_pins, sizeof *s->gpu_pins);
    if (!s->slots || !s->lookup || !s->ghost || !s->ghost_lookup || !s->gpu_pins) { dispose(s); return ENOMEM; }
    if (hi_stride) {
        s->hi_sources = malloc(count * sizeof *s->hi_sources);
        if (!s->hi_sources) { dispose(s); return ENOMEM; }
    }
    for (uint32_t i = 0; i < active; ++i) s->slots[i].link = i + 1 == active ? NONE : i + 1;
    for (uint32_t i = 0; i < gpu_pins; ++i) s->gpu_pins[i].next = i + 1 == gpu_pins ? NONE : i + 1;
    memset(s->lookup, 0xff, s->buckets * sizeof *s->lookup);
    memset(s->ghost_lookup, 0xff, s->ghost_buckets * sizeof *s->ghost_lookup);

    if (o->pressure_adapt) {
        err = adapt_init(s, device, count, stride, hi_stride);
        if (err) { dispose(s); return err; }
    } else {
        id<MTLBuffer> buffer = slab_alloc_buffer(device, s->sizes.slab_bytes, &err);
        if (!buffer) { dispose(s); return err; }
        s->data = buffer.contents;
        s->buffer = (__bridge_retained void *)buffer;
        if (hi_stride) {
            id<MTLBuffer> high = slab_alloc_buffer(device, count * hi_stride, &err);
            if (!high) { dispose(s); return err; }
            s->hi_data = high.contents;
            s->hi_buffer = (__bridge_retained void *)high;
        }
    }
    id<MTLSharedEvent> ready = [device newSharedEvent];
    if (!ready) { dispose(s); return ENOTSUP; }
    s->ready_event = (__bridge_retained void *)ready;
    err = pthread_mutex_init(&s->lock, NULL);
    if (err) { dispose(s); return err; }
    err = pthread_cond_init(&s->io, NULL);
    if (err) { pthread_mutex_destroy(&s->lock); dispose(s); return err; }
    err = pthread_cond_init(&s->changed, NULL);
    if (err) { pthread_cond_destroy(&s->io); pthread_mutex_destroy(&s->lock); dispose(s); return err; }
    pthread_attr_t attr;
    err = pthread_attr_init(&attr);
    if (err) { q4_slab_destroy(s); return err; }
    err = pthread_attr_setstacksize(&attr, stack_bytes);
    if (!err) err = pthread_attr_setguardsize(&attr, page);
    while (!err && s->worker_count < workers) {
        err = pthread_create(&s->workers[s->worker_count], &attr, io_worker, s);
        if (!err) ++s->worker_count;
    }
    pthread_attr_destroy(&attr);
    if (err) { q4_slab_destroy(s); return err; }
    *out = s;
    return 0;
}

static q4_slab *batch_slab(id<MTLCommandBuffer> cb, const q4_slab_lease *leases, size_t count) {
    if (!cb || !leases || !count || cb.status != MTLCommandBufferStatusNotEnqueued) return NULL;
    q4_slab *s = leases[0]._owner;
    if (!s || cb.device != q4_slab_buffer(s).device) return NULL;
    for (size_t i = 1; i < count; ++i) if (leases[i]._owner != s) return NULL;
    return s;
}

int q4_slab_encode_wait(id<MTLCommandBuffer> cb, q4_slab_lease *leases,
                        size_t count, bool wait_for_io) {
    q4_slab *s = batch_slab(cb, leases, count);
    if (!s) return EINVAL;
    const void *command = (__bridge const void *)cb;
    pthread_mutex_lock(&s->lock);
    uint64_t value = 0;
    int err = 0;
    for (size_t i = 0; i < count; ++i) {
        if (leases[i]._command && leases[i]._command != command) { err = EINVAL; break; }
        int status = slab_wait_locked(s, leases[i]._slot, wait_for_io);
        if (status == EAGAIN && s->slots[leases[i]._slot].state == SLOT_LOADING) { err = EAGAIN; continue; }
        if (status) { err = status; break; }
        uint64_t required = s->slots[leases[i]._slot].ready_value;
        if (required > value) value = required;
    }
    pthread_mutex_unlock(&s->lock);
    if (err) return err;
    [cb encodeWaitForEvent:(__bridge id<MTLSharedEvent>)s->ready_event value:value];
    for (size_t i = 0; i < count; ++i) leases[i]._command = command;
    return 0;
}

int q4_slab_submit(id<MTLCommandBuffer> cb, q4_slab_lease *leases, size_t count,
                   id<MTLSharedEvent> __autoreleasing *retired) {
    if (retired) *retired = nil;
    q4_slab *s = batch_slab(cb, leases, count);
    if (!s) return EINVAL;
    if (count > s->gpu_limit) return E2BIG;
    for (size_t i = 0; i < count; ++i)
        if (leases[i]._command != (__bridge const void *)cb) return EINVAL;

    pthread_mutex_lock(&s->lock);
    if (count > s->gpu_free_count) { pthread_mutex_unlock(&s->lock); return EAGAIN; }
    id<MTLSharedEvent> done = [cb.device newSharedEvent];
    if (!done) { pthread_mutex_unlock(&s->lock); return ENOMEM; }
    uint32_t head = NONE;
    for (size_t i = 0; i < count; ++i) {
        uint32_t at = s->gpu_free;
        s->gpu_free = s->gpu_pins[at].next;
        s->gpu_pins[at] = (struct gpu_pin){.slot = leases[i]._slot, .next = head};
        head = at;
        leases[i] = (q4_slab_lease){0};
    }
    s->gpu_free_count -= (uint32_t)count;
    s->cpu_pins -= count;
    pthread_mutex_unlock(&s->lock);

    /* Per-command events cannot leapfrog across independent queues. Reclaim
     * only at terminal status, including failures that never signal done. */
    [cb encodeSignalEvent:done value:1];
    /* A command buffer with unretained references must also keep this event
     * alive through terminal status, even when the caller did not request it. */
    void *event_ref = (__bridge_retained void *)done;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        (void)completed;
        CFRelease(event_ref);
        pthread_mutex_lock(&s->lock);
        for (uint32_t at = head; at != NONE;) {
            struct gpu_pin *pin = &s->gpu_pins[at];
            uint32_t next = pin->next;
            slab_unpin_locked(s, pin->slot);
            pin->next = s->gpu_free;
            s->gpu_free = at;
            at = next;
        }
        s->gpu_free_count += (uint32_t)count;
        pthread_cond_broadcast(&s->changed);
        pthread_mutex_unlock(&s->lock);
    }];
    [cb commit];
    if (retired) *retired = done;
    return 0;
}
