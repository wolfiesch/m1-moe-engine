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

struct q4_bitcache_command {
    q4_bitcache *owner;
    void *buffer;
    uint32_t *table;
    struct slab_io_account io;
    q4_bitcache_stats stats;
    const void *prepared;
    uint64_t ready_value;
    bool held, frozen, submitted, running;
};

struct q4_bitcache {
    q4_slab *slab;
    q4bp *split;
    void **hi_layers;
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
    unsigned commands = options->commands ? options->commands : 4;
    q4bp *split;
    int err = split_error(q4bp_open(sidecar_directory, base_directory, &split, NULL, 0));
    if (err) return err;
    const q4bp_info *info = q4bp_get_info(split);
    const q4bp_geometry *g = &info->geometry;
    if (!info->base_verified || !info->layer_count || !g->experts || g->lo_stride != g->lo_blob_bytes ||
        info->key_count != (uint64_t)info->layer_count * g->experts) {
        q4bp_close(split);
        return EINVAL;
    }
    uint64_t hi_layer, hi_bytes, table, lookup_bytes, overhead;
    uint64_t page = (uint64_t)getpagesize();
    size_t control = sizeof(q4_bitcache) + commands * sizeof(q4_bitcache_command), hi_handles;
    q4_slab_options slab_options = options->slab;
    if (__builtin_mul_overflow(g->hi_stride, g->experts, &hi_layer) ||
        __builtin_mul_overflow(hi_layer, info->layer_count, &hi_bytes) ||
        __builtin_mul_overflow(info->layer_count, sizeof(void *), &hi_handles) ||
        __builtin_mul_overflow(info->key_count, sizeof(uint32_t), &table) ||
        __builtin_add_overflow(table, page - 1, &lookup_bytes) ||
        __builtin_mul_overflow(lookup_bytes / page * page, commands, &overhead) ||
        __builtin_add_overflow(overhead, control, &overhead) ||
        __builtin_add_overflow(overhead, hi_handles, &overhead) ||
        __builtin_add_overflow(overhead, q4bp_metadata_bytes(split), &overhead) ||
        __builtin_add_overflow(slab_options.resident_bytes, hi_bytes, &slab_options.resident_bytes) ||
        __builtin_add_overflow(slab_options.resident_bytes, overhead, &slab_options.resident_bytes)) {
        q4bp_close(split);
        return EOVERFLOW;
    }
    lookup_bytes = lookup_bytes / page * page;
    if (!hi_layer || hi_layer > device.maxBufferLength || lookup_bytes > device.maxBufferLength) {
        q4bp_close(split);
        return ENOSPC;
    }
    if (g->hi_first % page || hi_layer % page) {
        q4bp_close(split);
        return EINVAL;
    }
    q4_slab_plan_info plan;
    err = q4_slab_plan(&slab_options, g->lo_stride, &plan);
    if (err) { q4bp_close(split); return err; }

    q4_bitcache *cache = calloc(1, control);
    if (!cache) { q4bp_close(split); return ENOMEM; }
    cache->split = split;
    cache->keys = (size_t)info->key_count;
    cache->commands = commands;
    cache->sizes = (q4_bitcache_sizes){.layers = info->layer_count, .experts_per_layer = g->experts,
        .hi_bytes = hi_bytes, .hi_layer_bytes = hi_layer, .command_metadata_bytes = overhead};
    cache->hi_layers = calloc(1, hi_handles);
    if (!cache->hi_layers) { err = ENOMEM; goto fail; }

    uint64_t present = 0;
    for (uint32_t slot = 0; slot < info->layer_count; ++slot) {
        q4bp_layer_view view;
        if ((err = split_error(q4bp_layer(split, slot, &view)))) goto fail;
        if ((err = slab_nocache(view.lo_fd))) goto fail;
        present += view.experts_present;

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
    err = slab_create(NULL, device, &slab_options, g->lo_stride, present, &cache->slab);
    if (err) goto fail;
    cache->sizes.low = q4_slab_get_sizes(cache->slab);
    for (unsigned i = 0; i < commands; ++i) {
        id<MTLBuffer> buffer = slab_alloc_buffer(device, (size_t)lookup_bytes, &err);
        if (!buffer) goto fail;
        cache->records[i].owner = cache;
        cache->records[i].buffer = (__bridge_retained void *)buffer;
        cache->records[i].table = buffer.contents;
    }
    prefetch_high_layers(cache);
    *out = cache;
    return 0;
fail:
    q4_slab_destroy(cache->slab);
    dispose_cache(cache);
    return err;
}

id<MTLBuffer> q4_bitcache_hi_layer_buffer(q4_bitcache *cache, uint32_t slot) {
    return cache && slot < cache->sizes.layers ? (__bridge id<MTLBuffer>)cache->hi_layers[slot] : nil;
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
        cmd->frozen = cmd->submitted = false;
        memset(cmd->table, 0xff, cache->keys * sizeof *cmd->table);
        *out = cmd;
        break;
    }
    pthread_mutex_unlock(&s->lock);
    return *out ? 0 : EAGAIN;
}

static int request_locked(q4_bitcache_command *cmd, q4_bitcache_key key, bool pin, uint32_t *out) {
    q4_bitcache *cache = cmd->owner;
    q4bp_expert_view view;
    int err = split_error(q4bp_expert(cache->split, key.layer, key.expert, &view));
    if (!err) {
        if (view.lo_blob.bytes != cache->sizes.low.slot_bytes) {
            ++cmd->stats.rejected;
            return EINVAL;
        }
        struct slab_source source = {.fd = view.lo_fd, .offset = view.lo_blob.offset,
                                     .verify_crc = true, .crc = view.lo_crc32};
        enum slab_access access;
        err = slab_acquire_locked(cache->slab, slab_key(key), source, pin, false, &cmd->io, &access, out);
        if (!err) {
            if (access == SLAB_READY) ++cmd->stats.ready_hits;
            if (access == SLAB_PENDING) ++cmd->stats.dedup_pending;
            if (access == SLAB_QUEUED) ++cmd->stats.queued;
            return 0;
        }
    }
    if (err == EAGAIN) ++cmd->stats.backpressure;
    else ++cmd->stats.rejected;
    return err;
}

int q4_bitcache_prefetch(q4_bitcache_command *cmd, const q4_bitcache_key *keys, size_t count) {
    if (!cmd || !cmd->held || (!keys && count)) return EINVAL;
    q4_slab *s = cmd->owner->slab;
    int result = 0;
    pthread_mutex_lock(&s->lock);
    for (size_t i = 0; i < count; ++i) {
        uint32_t index;
        int rc = request_locked(cmd, keys[i], false, &index);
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
        for (uint32_t i = s->lru_head; i != NONE; i = s->slots[i].next) {
            const struct slot *slot = &s->slots[i];
            if (slot->state == SLOT_READY)
                keys[(*count)++] = (uint32_t)key_at(cache, (q4_bitcache_key){slot->key.layer, slot->key.expert});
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
    if (!cmd || !cmd->held || cmd->frozen || !count) return EINVAL;
    q4_bitcache *cache = cmd->owner;
    if (first >= cache->sizes.layers || count > cache->sizes.layers - first) return EINVAL;
    q4_slab *s = cache->slab;
    pthread_mutex_lock(&s->lock);
    for (uint32_t i = s->lru_head; i != NONE; i = s->slots[i].next) {
        struct slot *slot = &s->slots[i];
        if (slot->key.layer < first || slot->key.layer - first >= count || slot->state != SLOT_READY) continue;
        cmd->table[key_at(cache, (q4_bitcache_key){slot->key.layer, slot->key.expert})] = i;
        ++slot->pins;
        mark_ready(cmd, slot);
    }
    cmd->frozen = true;
    pthread_mutex_unlock(&s->lock);
    return 0;
}

static void unpin_locked(q4_bitcache_command *cmd) {
    q4_bitcache *cache = cmd->owner;
    for (size_t i = 0; i < cache->keys; ++i)
        if (cmd->table[i] != NONE) slab_unpin_locked(cache->slab, cmd->table[i]);
}

int q4_bitcache_freeze_exact(q4_bitcache_command *cmd, const q4_bitcache_key *keys, size_t count) {
    if (!cmd || !cmd->held || cmd->frozen || !keys || !count) return EINVAL;
    q4_bitcache *cache = cmd->owner;
    for (size_t i = 0; i < count; ++i) if (!valid_key(cache, keys[i])) return ENOENT;
    if (count > cache->sizes.low.slots) {
        size_t unique = 0;
        for (size_t i = 0; i < count; ++i) {
            uint32_t *entry = &cmd->table[key_at(cache, keys[i])];
            if (*entry == NONE) { *entry = 0; ++unique; }
        }
        for (size_t i = 0; i < count; ++i) cmd->table[key_at(cache, keys[i])] = NONE;
        if (unique > cache->sizes.low.slots) return E2BIG;
    }
    q4_slab *s = cache->slab;
    pthread_mutex_lock(&s->lock);
    int err = 0;
    for (size_t i = 0; i < count; ++i) {
        size_t at = key_at(cache, keys[i]);
        if (cmd->table[at] != NONE) continue;
        err = request_locked(cmd, keys[i], true, &cmd->table[at]);
        if (err) break;
    }
    for (size_t i = 0; !err && i < cache->keys; ++i) {
        uint32_t index = cmd->table[i];
        if (index == NONE) continue;
        err = slab_wait_locked(s, index, true);
        if (!err) mark_ready(cmd, &s->slots[index]);
    }
    if (!err) cmd->frozen = true;
    else {
        unpin_locked(cmd);
        memset(cmd->table, 0xff, cache->keys * sizeof *cmd->table);
        cmd->stats.snapshot_ready = 0;
        cmd->ready_value = 0;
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
    if (cmd->frozen && !cmd->submitted) unpin_locked(cmd);
    cmd->held = false;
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

static bool valid_cb(id<MTLCommandBuffer> cb, const q4_bitcache_command *cmd) {
    return cmd && cmd->held && cmd->frozen && !cmd->submitted && cb &&
           cb.status == MTLCommandBufferStatusNotEnqueued && cb.device == q4_slab_buffer(cmd->owner->slab).device;
}

int q4_bitcache_encode_wait(id<MTLCommandBuffer> cb, q4_bitcache_command *cmd) {
    if (!valid_cb(cb, cmd) || (cmd->prepared && cmd->prepared != (__bridge const void *)cb)) return EINVAL;
    if (cmd->ready_value)
        [cb encodeWaitForEvent:(__bridge id<MTLSharedEvent>)cmd->owner->slab->ready_event value:cmd->ready_value];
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
    id<MTLSharedEvent> event = [cb.device newSharedEvent];
    if (!event) return ENOMEM;
    q4_slab *s = cmd->owner->slab;
    pthread_mutex_lock(&s->lock);
    cmd->submitted = cmd->running = true;
    pthread_mutex_unlock(&s->lock);
    [cb encodeSignalEvent:event value:1];
    void *event_ref = (__bridge_retained void *)event;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        (void)completed;
        CFRelease(event_ref);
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
