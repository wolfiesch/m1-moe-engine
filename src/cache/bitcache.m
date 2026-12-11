#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif

#import "bitcache.h"
#import "internal.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <time.h>

struct q4_bitcache_command {
    q4_bitcache *owner;
    void *buffer;
    uint32_t *table;
    struct slab_io_account io;
    q4_bitcache_stats stats;
    const void *prepared;
    uint64_t ready_value;
    uint32_t touched_keys[64];
    uint16_t touched_count;
    bool touched_overflow;
    bool held, enqueued, frozen, submitted, running;
};

struct q4_bitcache {
    q4_slab *slab;
    q4bp *split;
    void **hi_layers;         /* split mode: one mapped high-plane buffer per sidecar layer; NULL in whole-expert mode */
    size_t keys;
    unsigned commands;
    q4_bitcache_sizes sizes;
    q4_bitcache_command records[];
};

static int split_error(int rc) {
    switch (rc) {
        case Q4BP_OK: return 0;
        case Q4BP_NOT_FOUND: return ENOENT;
        case Q4BP_INVALID: return EINVAL;
        case Q4BP_CHECKSUM: return EBADMSG;
        case Q4BP_NOMEM: return ENOMEM;
        case Q4BP_BASE_MISMATCH: return ESTALE;
        default: return EIO;
    }
}

static size_t key_at(const q4_bitcache *cache, q4_bitcache_key key) {
    return (size_t)key.layer * cache->sizes.experts_per_layer + key.expert;
}

static struct expert_key slab_key(q4_bitcache_key key) {
    return (struct expert_key){.layer = key.layer, .expert = key.expert};
}

static bool valid_key(const q4_bitcache *cache, q4_bitcache_key key) {
    return key.layer < cache->sizes.layers && key.expert < cache->sizes.experts_per_layer;
}

q4_bitcache_sizes q4_bitcache_get_sizes(const q4_bitcache *cache) {
    return cache ? cache->sizes : (q4_bitcache_sizes){0};
}

q4_bitcache_layer_lru q4_bitcache_get_layer_lru(q4_bitcache *cache) {
    q4_bitcache_layer_lru out = {0};
    if (!cache || !cache->slab->layer) return out;
    q4_slab *s = cache->slab;
    pthread_mutex_lock(&s->lock);
    out = (q4_bitcache_layer_lru){.quota = slab_layer_quota(s), .own = s->layer->evictions[0],
                                  .reclaimed = s->layer->evictions[1], .borrowed = s->layer->evictions[2]};
    pthread_mutex_unlock(&s->lock);
    return out;
}

const q4bp_info *q4_bitcache_get_format(const q4_bitcache *cache) {
    return cache ? q4bp_get_info(cache->split) : NULL;
}

int q4_bitcache_layer_slot(const q4_bitcache *cache, uint32_t layer, bool mtp, uint32_t *out) {
    return cache && out ? split_error(q4bp_layer_slot(cache->split, layer, mtp, out)) : EINVAL;
}

bool q4_bitcache_has_expert(const q4_bitcache *cache, q4_bitcache_key key) {
    return cache && q4bp_has_expert(cache->split, key.layer, key.expert);
}

static void dispose_cache(q4_bitcache *cache) {
    for (unsigned i = 0; i < cache->commands; ++i)
        if (cache->records[i].buffer) CFRelease(cache->records[i].buffer);
    if (cache->hi_layers) {
        for (uint32_t slot = 0; slot < cache->sizes.layers; ++slot)
            if (cache->hi_layers[slot]) CFRelease(cache->hi_layers[slot]);
        free(cache->hi_layers);
    }
    q4bp_close(cache->split);
    free(cache);
}

static void prefetch_high_layers(const q4_bitcache *cache) {
    /* Queue in layer order. After close, only the in-flight advice needs
     * to retain its mapping; queued layers can already be reclaimed. */
    dispatch_queue_t queue = dispatch_queue_create("q4.bitcache.hi-prefetch",
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
    for (uint32_t slot = 0; slot < cache->sizes.layers; ++slot) {
        __weak id<MTLBuffer> pending = (__bridge id<MTLBuffer>)cache->hi_layers[slot];
        dispatch_async(queue, ^{
            __attribute__((objc_precise_lifetime)) id<MTLBuffer> layer = pending;
            if (layer) (void)madvise(layer.contents, layer.length, MADV_WILLNEED);
        });
    }
}

int q4_bitcache_open(const char *base_directory, const char *sidecar_directory, id<MTLDevice> device,
                     const q4_bitcache_options *options, q4_bitcache **out) {
    if (!out) return EINVAL;
    *out = NULL;
    if (!base_directory || !sidecar_directory || !device || !options || options->commands > 64) return EINVAL;
    if (options->no_app_lru && (options->whole_expert_lru || !options->inflight_slots)) return EINVAL;
    if ((options->slab.pressure_adapt || options->per_layer_lru) && !options->whole_expert_lru) return EINVAL;
    unsigned commands = options->commands ? options->commands : 4;
    q4bp *split;
    int err = split_error(q4bp_open(sidecar_directory, base_directory, &split, NULL, 0));
    if (err) return err;
    const q4bp_info *info = q4bp_get_info(split);
    const q4bp_geometry *g = &info->geometry;
    if (!info->base_verified || !info->layer_count || !g->experts || g->lo_stride != g->lo_blob_bytes ||
        !g->hi_stride || g->hi_stride != g->hi_record_bytes ||
        info->key_count != (uint64_t)info->layer_count * g->experts) {
        q4bp_close(split);
        return EINVAL;
    }
    uint64_t hi_layer = 0, hi_bytes = 0, layer_lru_bytes = 0, table, lookup_bytes, overhead;
    uint64_t hi_stride = options->whole_expert_lru ? g->hi_stride : 0;
    uint64_t page = (uint64_t)getpagesize();
    size_t control = sizeof(q4_bitcache) + commands * sizeof(q4_bitcache_command), hi_handles = 0;
    q4_slab_options slab_options = options->slab;
    if ((!hi_stride && (__builtin_mul_overflow(g->hi_stride, g->experts, &hi_layer) ||
                        __builtin_mul_overflow(hi_layer, info->layer_count, &hi_bytes) ||
                        __builtin_mul_overflow(info->layer_count, sizeof(void *), &hi_handles))) ||
        __builtin_mul_overflow(info->key_count, sizeof(uint32_t), &table) ||
        __builtin_add_overflow(table, page - 1, &lookup_bytes) ||
        __builtin_mul_overflow(lookup_bytes / page * page, commands, &overhead) ||
        __builtin_add_overflow(overhead, control, &overhead) ||
        __builtin_add_overflow(overhead, hi_handles, &overhead) ||
        __builtin_add_overflow(overhead, q4bp_metadata_bytes(split), &overhead) ||
        (options->per_layer_lru && (!slab_layer_lru_bytes(info->layer_count, &layer_lru_bytes) ||
                                    __builtin_add_overflow(overhead, layer_lru_bytes, &overhead))) ||
        __builtin_add_overflow(slab_options.resident_bytes, hi_bytes, &slab_options.resident_bytes) ||
        __builtin_add_overflow(slab_options.resident_bytes, overhead, &slab_options.resident_bytes)) {
        q4bp_close(split);
        return EOVERFLOW;
    }
    lookup_bytes = lookup_bytes / page * page;
    if ((!hi_stride && (!hi_layer || hi_layer > device.maxBufferLength)) || lookup_bytes > device.maxBufferLength) {
        q4bp_close(split);
        return ENOSPC;
    }
    if (!hi_stride && (g->hi_first % page || hi_layer % page)) {
        q4bp_close(split);
        return EINVAL;
    }
    q4_slab_plan_info plan;
    err = slab_plan(&slab_options, g->lo_stride, hi_stride, &plan);
    if (err) { q4bp_close(split); return err; }
    q4_bitcache *cache = calloc(1, control);
    if (!cache) { q4bp_close(split); return ENOMEM; }
    cache->split = split;
    cache->keys = (size_t)info->key_count;
    cache->commands = commands;
    cache->sizes = (q4_bitcache_sizes){.layers = info->layer_count, .experts_per_layer = g->experts,
        .hi_bytes = hi_bytes, .hi_layer_bytes = hi_layer, .command_metadata_bytes = overhead};
    uint64_t present = 0;
    if (!hi_stride) {
        cache->hi_layers = calloc(1, hi_handles);
        if (!cache->hi_layers) { err = ENOMEM; goto fail; }
    }
    for (uint32_t slot = 0; slot < info->layer_count; ++slot) {
        q4bp_layer_view view;
        if ((err = split_error(q4bp_layer(split, slot, &view)))) goto fail;
        if (!options->allow_os_cache && (err = slab_nocache(view.lo_fd))) goto fail;
        present += view.experts_present;
        if (hi_stride) {
            /* Whole-expert hi records are read into slab slots, bypassing the page cache like the lo blobs. */
            if (!options->allow_os_cache && (err = slab_nocache(view.hi_fd))) goto fail;
            continue;
        }

        /* The reader validated the extent. Map only expert data, preserving
         * sparse holes and allowing the OS to page high weights on demand. */
        size_t length = (size_t)view.hi_experts.bytes;
        void *base = mmap(NULL, length, PROT_READ, MAP_SHARED, view.hi_fd, (off_t)view.hi_experts.offset);
        if (base == MAP_FAILED) { err = errno; goto fail; }
        id<MTLBuffer> hi = [device newBufferWithBytesNoCopy:base length:length
                                                   options:MTLResourceStorageModeShared
                                               deallocator:^(void *p, NSUInteger len) { munmap(p, len); }];
        if (!hi) { munmap(base, length); err = ENOMEM; goto fail; }
        cache->hi_layers[slot] = (__bridge_retained void *)hi;
    }
    uint64_t slot_limit = present;
    if (options->no_app_lru && slot_limit > options->inflight_slots) slot_limit = options->inflight_slots;
    err = slab_create(NULL, device, &slab_options, g->lo_stride, hi_stride, slot_limit,
                      options->no_app_lru, &cache->slab);
    if (err) goto fail;
    cache->sizes.low = q4_slab_get_sizes(cache->slab);
    if (options->per_layer_lru && (err = slab_set_layer_lru(cache->slab, cache->sizes.layers))) goto fail;
    if (hi_stride) cache->sizes.hi_bytes = hi_stride * cache->sizes.low.slots;
    for (unsigned i = 0; i < commands; ++i) {
        id<MTLBuffer> buffer = slab_alloc_buffer(device, (size_t)lookup_bytes, &err);
        if (!buffer) goto fail;
        cache->records[i].owner = cache;
        cache->records[i].buffer = (__bridge_retained void *)buffer;
        cache->records[i].table = buffer.contents;
        memset(buffer.contents, 0xff, (size_t)lookup_bytes);
    }
    if (cache->hi_layers) prefetch_high_layers(cache);
    *out = cache;
    return 0;
fail:
    q4_slab_destroy(cache->slab);
    dispose_cache(cache);
    return err;
}

id<MTLBuffer> q4_bitcache_hi_buffer(q4_bitcache *cache) {
    return cache && cache->slab ? (__bridge id<MTLBuffer>)cache->slab->hi_buffer : nil;
}

id<MTLBuffer> q4_bitcache_hi_layer_buffer(q4_bitcache *cache, uint32_t slot) {
    return cache && cache->hi_layers && slot < cache->sizes.layers ? (__bridge id<MTLBuffer>)cache->hi_layers[slot] : nil;
}

id<MTLBuffer> q4_bitcache_lo_buffer(q4_bitcache *cache) { return cache ? q4_slab_buffer(cache->slab) : nil; }

id<MTLBuffer> q4_bitcache_ready_buffer(q4_bitcache_command *cmd) {
    return cmd && cmd->held && cmd->frozen ? (__bridge id<MTLBuffer>)cmd->buffer : nil;
}

int q4_bitcache_begin(q4_bitcache *cache, q4_bitcache_command **out) {
    if (!cache || !out) return EINVAL;
    *out = NULL;
    q4_slab *s = cache->slab;
    pthread_mutex_lock(&s->lock);
    for (unsigned i = 0; i < cache->commands; ++i) {
        q4_bitcache_command *cmd = &cache->records[i];
        if (cmd->held || cmd->running || cmd->io.pending) continue;
        cmd->io = (struct slab_io_account){0};
        cmd->stats = (q4_bitcache_stats){0};
        cmd->prepared = NULL;
        cmd->ready_value = 0;
        cmd->held = true;
        cmd->enqueued = cmd->frozen = cmd->submitted = false;
        if (cmd->touched_overflow) {
            memset(cmd->table, 0xff, cache->keys * sizeof *cmd->table);
        } else {
            for (uint16_t k = 0; k < cmd->touched_count; ++k) cmd->table[cmd->touched_keys[k]] = NONE;
        }
        cmd->touched_count = 0;
        cmd->touched_overflow = false;
        *out = cmd;
        break;
    }
    pthread_mutex_unlock(&s->lock);
    return *out ? 0 : EAGAIN;
}

/* Resolve the lo/hi sources for a key; EINVAL if the sidecar geometry does not
 * match the slab. Needs no slab lock beyond the callers' existing use. */
static int resolve_sources(const q4_bitcache *cache, q4_bitcache_key key,
                           struct slab_source *source, struct slab_source *hi_source) {
    q4_slab *s = cache->slab;
    q4bp_expert_view view;
    int err = split_error(q4bp_expert(cache->split, key.layer, key.expert, &view));
    if (err) return err;
    if (view.lo_blob.bytes != s->sizes.slot_bytes || (s->hi_stride && view.hi_record.bytes != s->hi_stride))
        return EINVAL;
    *source = (struct slab_source){.fd = view.lo_fd, .offset = view.lo_blob.offset,
                                   .verify_crc = true, .crc = view.lo_crc32};
    if (s->hi_stride)
        *hi_source = (struct slab_source){.fd = view.hi_fd, .offset = view.hi_record.offset,
                                          .verify_crc = true, .crc = view.hi_crc32};
    return 0;
}

static int request_locked(q4_bitcache_command *cmd, q4_bitcache_key key, bool pin, bool urgent, bool demand,
                          uint32_t *out, q4_cache_trace_note *note) {
    q4_bitcache *cache = cmd->owner;
    q4_slab *s = cache->slab;
    struct slab_source source, hi_source;
    int err = resolve_sources(cache, key, &source, &hi_source);
    if (!err) {
        enum slab_access access;
        struct expert_key victim;
        err = slab_acquire_locked(s, slab_key(key), source, s->hi_stride ? &hi_source : NULL,
                                  pin, false, urgent, demand, &cmd->io, &access, out, note ? &victim : NULL);
        if (!err) {
            if (access == SLAB_READY) ++cmd->stats.ready_hits;
            if (access == SLAB_PENDING || access == SLAB_PROMOTED) ++cmd->stats.dedup_pending;
            if (access == SLAB_PROMOTED) ++cmd->stats.promoted;
            if (access == SLAB_QUEUED) ++cmd->stats.queued;
            if (note) {
                *note = (q4_cache_trace_note){.access = access == SLAB_READY ? Q4_XTRACE_HIT :
                                                        access == SLAB_PENDING ? Q4_XTRACE_PENDING :
                                                        access == SLAB_PROMOTED ? Q4_XTRACE_PROMOTED : Q4_XTRACE_MISS};
                if (access == SLAB_QUEUED && victim.layer != UINT32_MAX)
                    *note = (q4_cache_trace_note){.access = Q4_XTRACE_MISS, .evicted = 1,
                                                  .victim_layer = (uint16_t)victim.layer,
                                                  .victim_expert = (uint16_t)victim.expert};
            }
            return 0;
        }
    }
    if (err == EAGAIN) ++cmd->stats.backpressure;
    else ++cmd->stats.rejected;
    return err;
}

int q4_bitcache_prefetch_configure(q4_bitcache *cache, uint64_t max_live, unsigned bg_cap) {
    return cache ? slab_prefetch_configure(cache->slab, max_live, bg_cap) : EINVAL;
}

void q4_bitcache_prefetch_begin_forward(q4_bitcache *cache) {
    if (cache) slab_prefetch_begin_forward(cache->slab);
}

int q4_bitcache_prefetch_whole(q4_bitcache *cache, const q4_bitcache_key *keys, size_t count,
                               const q4_bitcache_key *protect, size_t protect_count) {
    if (!cache || (!keys && count) || (!protect && protect_count)) return EINVAL;
    q4_slab *s = cache->slab;
    for (size_t i = 0; i < count; ++i) if (!valid_key(cache, keys[i])) return ENOENT;
    for (size_t i = 0; i < protect_count; ++i) if (!valid_key(cache, protect[i])) return ENOENT;
    int result = 0;
    pthread_mutex_lock(&s->lock);
    for (size_t i = 0; i < protect_count; ++i) slab_prefetch_protect_locked(s, slab_key(protect[i]));
    for (size_t i = 0; i < count; ++i) {
        struct slab_source source, hi_source;
        int err = resolve_sources(cache, keys[i], &source, &hi_source);
        if (err) {
            ++s->pf_stats.rejected;
            if (!result) result = err;
            continue;
        }
        slab_prefetch_locked(s, slab_key(keys[i]), source, &hi_source);
    }
    pthread_mutex_unlock(&s->lock);
    return result;
}

void q4_bitcache_prefetch_clear_stats(q4_bitcache *cache) {
    if (cache) slab_prefetch_clear_stats(cache->slab);
}

q4_slab_prefetch_stats q4_bitcache_get_prefetch_stats(const q4_bitcache *cache) {
    return cache ? slab_prefetch_get_stats(cache->slab) : (q4_slab_prefetch_stats){0};
}

int q4_bitcache_prefetch(q4_bitcache_command *cmd, const q4_bitcache_key *keys, size_t count) {
    if (!cmd || !cmd->held || (!keys && count)) return EINVAL;
    q4_slab *s = cmd->owner->slab;
    int result = 0;
    pthread_mutex_lock(&s->lock);
    for (size_t i = 0; i < count; ++i) {
        uint32_t index;
        int rc = request_locked(cmd, keys[i], false, false, true, &index, NULL);
        if (rc && (!result || result == EAGAIN)) result = rc;
    }
    pthread_mutex_unlock(&s->lock);
    return result;
}

q4_bitcache_stats q4_bitcache_get_stats(q4_bitcache_command *cmd) {
    if (!cmd || !cmd->held) return (q4_bitcache_stats){0};
    q4_slab *s = cmd->owner->slab;
    pthread_mutex_lock(&s->lock);
    q4_bitcache_stats stats = cmd->stats;
    stats.reads_pending = cmd->io.pending;
    stats.reads_completed = cmd->io.completed;
    stats.read_failures = cmd->io.failed;
    stats.pread_calls = cmd->io.calls;
    stats.pread_bytes = cmd->io.bytes;
    pthread_mutex_unlock(&s->lock);
    return stats;
}

int q4_bitcache_io_error(const q4_bitcache *cache) {
    return cache ? atomic_load_explicit(&cache->slab->first_io_error, memory_order_relaxed) : EINVAL;
}

int q4_bitcache_wait_io_idle(q4_bitcache *cache) {
    if (!cache) return EINVAL;
    q4_slab *s = cache->slab;
    pthread_mutex_lock(&s->lock);
    while (s->io_pending) pthread_cond_wait(&s->changed, &s->lock);
    int err = q4_bitcache_io_error(cache);
    pthread_mutex_unlock(&s->lock);
    return err;
}

int q4_bitcache_copy_ready_lru(q4_bitcache *cache, uint32_t *keys, size_t capacity, size_t *count) {
    if (!cache || !keys || !count) return EINVAL;
    *count = 0;
    if (capacity < cache->sizes.low.slots) return ENOSPC;
    if (cache->keys - 1 > UINT32_MAX) return EOVERFLOW;
    q4_slab *s = cache->slab;
    pthread_mutex_lock(&s->lock);
    while (s->io_pending) pthread_cond_wait(&s->changed, &s->lock);
    const int err = q4_bitcache_io_error(cache);
    if (!err) {
        for (unsigned q = SLAB_QUEUE_MAIN + 1; q-- > 0;) {
            for (uint32_t i = s->q_head[q]; i != NONE; i = s->slots[i].next) {
                const struct slot *slot = &s->slots[i];
                if (slot->state == SLOT_READY)
                    keys[(*count)++] = (uint32_t)key_at(cache, (q4_bitcache_key){slot->key.layer, slot->key.expert});
            }
        }
    }
    pthread_mutex_unlock(&s->lock);
    return err;
}

int q4_bitcache_wait_reads(q4_bitcache_command *cmd) {
    if (!cmd || !cmd->held) return EINVAL;
    q4_slab *s = cmd->owner->slab;
    pthread_mutex_lock(&s->lock);
    while (cmd->io.pending) pthread_cond_wait(&s->changed, &s->lock);
    int err = cmd->io.first_error;
    pthread_mutex_unlock(&s->lock);
    return err;
}

static void mark_ready(q4_bitcache_command *cmd, const struct slot *slot) {
    if (slot->ready_value > cmd->ready_value) cmd->ready_value = slot->ready_value;
    ++cmd->stats.snapshot_ready;
}

int q4_bitcache_freeze(q4_bitcache_command *cmd, uint32_t first, uint32_t count) {
    if (!cmd || !cmd->held || cmd->frozen) return EINVAL;
    q4_bitcache *cache = cmd->owner;
    if (first > cache->sizes.layers || count > cache->sizes.layers - first) return EINVAL;
    if (!count) {
        cmd->frozen = true;
        return 0;
    }
    q4_slab *s = cache->slab;
    pthread_mutex_lock(&s->lock);
    for (unsigned q = 0; q < 2; ++q) {
        for (uint32_t i = s->q_head[q]; i != NONE; i = s->slots[i].next) {
            struct slot *slot = &s->slots[i];
            if (slot->key.layer < first || slot->key.layer - first >= count || slot->state != SLOT_READY) continue;
            cmd->table[key_at(cache, (q4_bitcache_key){slot->key.layer, slot->key.expert})] = i;
            ++slot->pins;
            mark_ready(cmd, slot);
        }
    }
    cmd->touched_overflow = true;
    cmd->frozen = true;
    pthread_mutex_unlock(&s->lock);
    return 0;
}

int q4_bitcache_freeze_additional(q4_bitcache_command *cmd, uint32_t first, uint32_t count) {
    if (!cmd || !cmd->held || !cmd->frozen || cmd->submitted) return EINVAL;
    q4_bitcache *cache = cmd->owner;
    if (first > cache->sizes.layers || count > cache->sizes.layers - first) return EINVAL;
    if (!count) return 0;
    q4_slab *s = cache->slab;
    pthread_mutex_lock(&s->lock);
    for (unsigned q = 0; q < 2; ++q) {
        for (uint32_t i = s->q_head[q]; i != NONE; i = s->slots[i].next) {
            struct slot *slot = &s->slots[i];
            if (slot->key.layer < first || slot->key.layer - first >= count || slot->state != SLOT_READY) continue;
            const size_t at = key_at(cache, (q4_bitcache_key){slot->key.layer, slot->key.expert});
            if (cmd->table[at] != NONE) continue;
            cmd->table[at] = i;
            ++slot->pins;
            mark_ready(cmd, slot);
        }
    }
    cmd->touched_overflow = true;
    pthread_mutex_unlock(&s->lock);
    return 0;
}

static void unpin_locked(q4_bitcache_command *cmd) {
    q4_bitcache *cache = cmd->owner;
    if (!cmd->touched_overflow) {
        for (uint16_t i = 0; i < cmd->touched_count; ++i) {
            uint32_t slot = cmd->table[cmd->touched_keys[i]];
            if (slot != NONE) slab_unpin_locked(cache->slab, slot);
        }
        return;
    }
    for (size_t i = 0; i < cache->keys; ++i)
        if (cmd->table[i] != NONE) slab_unpin_locked(cache->slab, cmd->table[i]);
}

int q4_bitcache_freeze_exact_traced(q4_bitcache_command *cmd, const q4_bitcache_key *keys, size_t count,
                                    q4_cache_trace_note *notes) {
    if (!cmd || !cmd->held || cmd->frozen || !keys || !count) return EINVAL;
    /* Unseen until its key is requested, so the per-layer second pass can tell a repeat from an earlier take. */
    enum { UNSEEN = UINT8_MAX };
    if (notes) for (size_t i = 0; i < count; ++i) notes[i] = (q4_cache_trace_note){.access = UNSEEN};
    q4_bitcache *cache = cmd->owner;
    for (size_t i = 0; i < count; ++i) if (!valid_key(cache, keys[i])) return ENOENT;
    if (count > cache->slab->active_slots) {
        size_t unique = 0;
        for (size_t i = 0; i < count; ++i) {
            uint32_t *entry = &cmd->table[key_at(cache, keys[i])];
            if (*entry == NONE) { *entry = 0; ++unique; }
        }
        for (size_t i = 0; i < count; ++i) cmd->table[key_at(cache, keys[i])] = NONE;
        if (unique > cache->slab->active_slots) return E2BIG;
    }
    q4_slab *s = cache->slab;
    pthread_mutex_lock(&s->lock);
    int err = 0;
    uint32_t acquired[64];
    size_t acquired_n = 0;
    bool overflow = false;
    /* Per-layer LRU takes this request's resident experts first: a layer at quota evicts its own least recent
     * idle slot, which must not be an expert the same request is about to use. The global policy keeps one pass. */
    for (unsigned pass = s->layer ? 0 : 1; pass < 2 && !err; ++pass) {
        for (size_t i = 0; i < count; ++i) {
            size_t at = key_at(cache, keys[i]);
            if (!pass && !slab_has_key_locked(s, slab_key(keys[i]))) continue;
            if (cmd->table[at] != NONE) {
                if (notes && notes[i].access == UNSEEN) notes[i] = (q4_cache_trace_note){.access = Q4_XTRACE_DUP};
                continue;
            }
            err = request_locked(cmd, keys[i], true, true, true, &cmd->table[at], notes ? &notes[i] : NULL);
            if (err) break;
            if (cmd->touched_count < sizeof(cmd->touched_keys) / sizeof(cmd->touched_keys[0]) && at <= UINT32_MAX)
                cmd->touched_keys[cmd->touched_count++] = (uint32_t)at;
            else
                cmd->touched_overflow = true;
            if (acquired_n < sizeof(acquired) / sizeof(acquired[0])) acquired[acquired_n++] = cmd->table[at];
            else overflow = true;
        }
    }
    if (!overflow) {
        for (size_t i = 0; !err && i < acquired_n; ++i) {
            uint32_t index = acquired[i];
            err = slab_wait_locked(s, index, true);
            if (!err) mark_ready(cmd, &s->slots[index]);
        }
    } else {
        for (size_t i = 0; !err && i < cache->keys; ++i) {
            uint32_t index = cmd->table[i];
            if (index == NONE) continue;
            err = slab_wait_locked(s, index, true);
            if (!err) mark_ready(cmd, &s->slots[index]);
        }
    }
    if (!err) cmd->frozen = true;
    else {
        unpin_locked(cmd);
        if (cmd->touched_overflow) {
            memset(cmd->table, 0xff, cache->keys * sizeof *cmd->table);
        } else {
            for (uint16_t k = 0; k < cmd->touched_count; ++k) cmd->table[cmd->touched_keys[k]] = NONE;
        }
        cmd->touched_count = 0;
        cmd->touched_overflow = false;
        cmd->stats.snapshot_ready = 0;
        cmd->ready_value = 0;
    }
    pthread_mutex_unlock(&s->lock);
    return err;
}

int q4_bitcache_freeze_exact(q4_bitcache_command *cmd, const q4_bitcache_key *keys, size_t count) {
    return q4_bitcache_freeze_exact_traced(cmd, keys, count, NULL);
}

static void clear_table_locked(q4_bitcache_command *cmd) {
    q4_bitcache *cache = cmd->owner;
    if (cmd->touched_overflow) {
        memset(cmd->table, 0xff, cache->keys * sizeof *cmd->table);
    } else {
        for (uint16_t k = 0; k < cmd->touched_count; ++k) cmd->table[cmd->touched_keys[k]] = NONE;
    }
    cmd->touched_count = 0;
    cmd->touched_overflow = false;
    cmd->stats.snapshot_ready = 0;
    cmd->ready_value = 0;
}

/* Demand requests (exact) take whatever slot they need, evicting by the cache's own policy. A read-ahead must
 * never cost a demand request a slot: it pins what is resident, then starts only if its misses fit in free or
 * cold idle slots with `reserve` more slots still left for demand, and otherwise starts nothing (EAGAIN, no pins
 * left behind). Its reads queue behind demand reads. */
static int enqueue_common(q4_bitcache_command *cmd, const q4_bitcache_key *keys,
                          const bool *promote, size_t count, bool demand, size_t reserve) {
    if (!cmd || !cmd->held || cmd->frozen || cmd->enqueued || !keys || !count) return EINVAL;
    q4_bitcache *cache = cmd->owner;
    for (size_t i = 0; i < count; ++i) if (!valid_key(cache, keys[i])) return ENOENT;
    if (count > cache->slab->active_slots) {
        size_t unique = 0;
        for (size_t i = 0; i < count; ++i) {
            uint32_t *entry = &cmd->table[key_at(cache, keys[i])];
            if (*entry == NONE) { *entry = 0; ++unique; }
        }
        for (size_t i = 0; i < count; ++i) cmd->table[key_at(cache, keys[i])] = NONE;
        if (unique > cache->slab->active_slots) return E2BIG;
    }
    q4_slab *s = cache->slab;
    pthread_mutex_lock(&s->lock);
    int err = 0;
    /* Resident experts first under per-layer LRU, as in freeze_exact; a revisited key repeats its own promote
     * decision, so the demote outcome matches the single pass. */
    for (unsigned pass = (s->layer || !demand) ? 0 : 1; pass < 2 && !err; ++pass) {
        if (pass == 1 && !demand) {
            const uint32_t counted = NONE - 1;
            size_t missing = 0;
            for (size_t i = 0; i < count; ++i) {
                uint32_t *entry = &cmd->table[key_at(cache, keys[i])];
                if (*entry == NONE) { *entry = counted; ++missing; }
            }
            for (size_t i = 0; i < count; ++i) {
                uint32_t *entry = &cmd->table[key_at(cache, keys[i])];
                if (*entry == counted) *entry = NONE;
            }
            if (!slab_spec_fits_locked(s, missing, reserve)) {
                ++cmd->stats.backpressure;
                err = EAGAIN;
                break;
            }
        }
        for (size_t i = 0; i < count; ++i) {
            size_t at = key_at(cache, keys[i]);
            if (!pass && !slab_has_key_locked(s, slab_key(keys[i]))) continue;
            if (cmd->table[at] != NONE) {
                if (!promote || promote[i]) s->slots[cmd->table[at]].demote = 0;
                continue;
            }
            err = request_locked(cmd, keys[i], true, demand, demand, &cmd->table[at], NULL);
            if (err) break;
            if (promote && !promote[i] && s->slots[cmd->table[at]].pins == 1)
                s->slots[cmd->table[at]].demote = 1;
            if (cmd->touched_count < sizeof(cmd->touched_keys) / sizeof(cmd->touched_keys[0]) && at <= UINT32_MAX)
                cmd->touched_keys[cmd->touched_count++] = (uint32_t)at;
            else
                cmd->touched_overflow = true;
        }
    }
    if (!err) {
        cmd->enqueued = true;
    } else {
        unpin_locked(cmd);
        clear_table_locked(cmd);
    }
    pthread_mutex_unlock(&s->lock);
    return err;
}

int q4_bitcache_enqueue_exact(q4_bitcache_command *cmd, const q4_bitcache_key *keys,
                              const bool *promote, size_t count) {
    return enqueue_common(cmd, keys, promote, count, true, 0);
}

int q4_bitcache_enqueue_ahead(q4_bitcache_command *cmd, const q4_bitcache_key *keys, size_t count,
                              size_t reserve) {
    return enqueue_common(cmd, keys, NULL, count, false, reserve);
}

void q4_bitcache_release_ahead(q4_bitcache_command *cmd, const q4_bitcache_key *keys, const bool *promote,
                               size_t count) {
    if (cmd && cmd->held && cmd->enqueued && !cmd->frozen && !cmd->submitted && keys && promote) {
        q4_bitcache *cache = cmd->owner;
        q4_slab *s = cache->slab;
        pthread_mutex_lock(&s->lock);
        for (size_t i = 0; i < count; ++i) {
            if (!valid_key(cache, keys[i])) continue;
            const uint32_t index = cmd->table[key_at(cache, keys[i])];
            if (index != NONE && !promote[i] && s->slots[index].pins == 1) s->slots[index].demote = 1;
        }
        pthread_mutex_unlock(&s->lock);
    }
    q4_bitcache_release(cmd);
}

int q4_bitcache_seal_enqueued(q4_bitcache_command *cmd) {
    if (!cmd || !cmd->held || !cmd->enqueued || cmd->frozen) return EINVAL;
    q4_bitcache *cache = cmd->owner;
    q4_slab *s = cache->slab;
    pthread_mutex_lock(&s->lock);
    int err = 0;
    if (!cmd->touched_overflow) {
        for (uint16_t i = 0; !err && i < cmd->touched_count; ++i) {
            uint32_t index = cmd->table[cmd->touched_keys[i]];
            err = slab_wait_locked(s, index, true);
            if (!err) mark_ready(cmd, &s->slots[index]);
        }
    } else {
        for (size_t i = 0; !err && i < cache->keys; ++i) {
            uint32_t index = cmd->table[i];
            if (index == NONE) continue;
            err = slab_wait_locked(s, index, true);
            if (!err) mark_ready(cmd, &s->slots[index]);
        }
    }
    cmd->enqueued = false;
    if (!err) {
        cmd->frozen = true;
    } else {
        unpin_locked(cmd);
        clear_table_locked(cmd);
    }
    pthread_mutex_unlock(&s->lock);
    return err;
}

int q4_bitcache_count_matches(q4_bitcache_command *cmd, const q4_bitcache_key *keys,
                              size_t count, q4_bitcache_matches *out) {
    if (!cmd || !cmd->held || !cmd->frozen || (!keys && count) || !out) return EINVAL;
    q4_bitcache *cache = cmd->owner;
    for (size_t i = 0; i < count; ++i) if (!valid_key(cache, keys[i])) return ENOENT;
    *out = (q4_bitcache_matches){0};
    pthread_mutex_lock(&cache->slab->lock);
    for (size_t i = 0; i < count; ++i) {
        if (cmd->table[key_at(cache, keys[i])] == NONE) ++out->misses;
        else { ++out->matches; slab_touch_locked(cache->slab, slab_key(keys[i])); }
    }
    cmd->stats.matches += out->matches;
    cmd->stats.misses += out->misses;
    pthread_mutex_unlock(&cache->slab->lock);
    return 0;
}

void q4_bitcache_release(q4_bitcache_command *cmd) {
    if (!cmd || !cmd->held) return;
    q4_slab *s = cmd->owner->slab;
    pthread_mutex_lock(&s->lock);
    if ((cmd->frozen || cmd->enqueued) && !cmd->submitted) {
        unpin_locked(cmd);
        cmd->enqueued = false;
    }
    cmd->held = false;
    pthread_mutex_unlock(&s->lock);
}

void q4_bitcache_wait_retired(q4_bitcache_command *cmd) {
    if (!cmd || !cmd->held) return;
    q4_slab *s = cmd->owner->slab;
    pthread_mutex_lock(&s->lock);
    while (cmd->running) pthread_cond_wait(&s->changed, &s->lock);
    pthread_mutex_unlock(&s->lock);
}

int q4_bitcache_destroy(q4_bitcache *cache) {
    if (!cache) return 0;
    q4_slab *s = cache->slab;
    pthread_mutex_lock(&s->lock);
    for (unsigned i = 0; i < cache->commands; ++i)
        if (cache->records[i].held) { pthread_mutex_unlock(&s->lock); return EBUSY; }
    for (unsigned i = 0; i < cache->commands; ++i)
        while (cache->records[i].running) pthread_cond_wait(&s->changed, &s->lock);
    pthread_mutex_unlock(&s->lock);
    q4_slab_destroy(s); /* drains pending prefetch before sidecar/account storage is released */
    dispose_cache(cache);
    return 0;
}

static int bitcache_quiesce(void *ctx) {
    const q4_bitcache *cache = ctx;
    for (unsigned i = 0; i < cache->commands; ++i) {
        if (cache->records[i].running) return EAGAIN; /* completion handler broadcasts */
        if (cache->records[i].held && (cache->records[i].frozen || cache->records[i].enqueued) &&
            !cache->records[i].submitted) return EBUSY;
    }
    return 0;
}

int q4_bitcache_resize(q4_bitcache *cache, size_t target_slots, q4_slab_resize_report *report) {
    if (!cache) return EINVAL;
    q4_slab *s = cache->slab;
    pthread_mutex_lock(&s->lock);
    int err = slab_resize_locked(s, target_slots, bitcache_quiesce, cache, report);
    pthread_mutex_unlock(&s->lock);
    return err;
}

bool q4_bitcache_reclaim(q4_bitcache *cache, bool wait, q4_slab_reclaim_report *report) {
    if (!cache) return false;
    q4_slab *s = cache->slab;
    bool ran = false;
    for (;;) {
        pthread_mutex_lock(&s->lock);
        const uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        ran |= slab_reclaim_locked(s, now, report);
        const uint64_t due = slab_reclaim_due_ns_locked(s);
        pthread_mutex_unlock(&s->lock);
        if (!wait || !due) return ran;
        const uint64_t later = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (due > later) {
            struct timespec nap = {.tv_sec = (time_t)((due - later) / 1000000000ULL),
                                   .tv_nsec = (long)((due - later) % 1000000000ULL)};
            nanosleep(&nap, NULL);
        }
    }
}

void q4_bitcache_capacity_stats(q4_bitcache *cache, q4_slab_capacity_stats *out) {
    *out = (q4_slab_capacity_stats){0};
    if (!cache) return;
    pthread_mutex_lock(&cache->slab->lock);
    slab_capacity_stats_locked(cache->slab, out);
    pthread_mutex_unlock(&cache->slab->lock);
}

static bool valid_cb(id<MTLCommandBuffer> cb, const q4_bitcache_command *cmd) {
    return cmd && cmd->held && cmd->frozen && !cmd->submitted && cb &&
           cb.status == MTLCommandBufferStatusNotEnqueued && cb.device == q4_slab_buffer(cmd->owner->slab).device;
}

int q4_bitcache_encode_wait(id<MTLCommandBuffer> cb, q4_bitcache_command *cmd) {
    if (!valid_cb(cb, cmd) || (cmd->prepared && cmd->prepared != (__bridge const void *)cb)) return EINVAL;
    if (cmd->ready_value) {
        id<MTLSharedEvent> ready = (__bridge id<MTLSharedEvent>)cmd->owner->slab->ready_event;
        if (ready.signaledValue < cmd->ready_value)
            [cb encodeWaitForEvent:ready value:cmd->ready_value];
    }
    cmd->prepared = (__bridge const void *)cb;
    return 0;
}

int q4_bitcache_submit(id<MTLCommandBuffer> cb, q4_bitcache_command *cmd,
                        id<MTLSharedEvent> __autoreleasing *retired) {
    return q4_bitcache_submit_notifying(cb,cmd,retired,nil);
}

int q4_bitcache_submit_notifying(id<MTLCommandBuffer> cb, q4_bitcache_command *cmd,
                                 id<MTLSharedEvent> __autoreleasing *retired, void (^done)(void)) {
    if (retired) *retired = nil;
    if (!valid_cb(cb, cmd) || cmd->prepared != (__bridge const void *)cb) return EINVAL;
    id<MTLSharedEvent> event = nil;
    void *event_ref = NULL;
    if (retired) {
        event = [cb.device newSharedEvent];
        if (!event) return ENOMEM;
        [cb encodeSignalEvent:event value:1];
        event_ref = (__bridge_retained void *)event;
    }
    q4_slab *s = cmd->owner->slab;
    pthread_mutex_lock(&s->lock);
    cmd->submitted = cmd->running = true;
    pthread_mutex_unlock(&s->lock);
    [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        (void)completed;
        if (event_ref) CFRelease(event_ref);
        pthread_mutex_lock(&s->lock);
        unpin_locked(cmd);
        cmd->running = false;
        pthread_cond_broadcast(&s->changed);
        pthread_mutex_unlock(&s->lock);
        if (done) done();
    }];
    [cb commit];
    if (retired) *retired = event;
    return 0;
}
