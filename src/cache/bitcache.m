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

enum { BITCACHE_MAX_POOLS = 2 };

struct q4_bitcache_command {
    q4_bitcache *owner;
    void *buffer;
    uint32_t *table;
    struct slab_io_account io[BITCACHE_MAX_POOLS];
    q4_bitcache_stats stats;
    const void *prepared;
    uint64_t ready_value[BITCACHE_MAX_POOLS];
    uint32_t touched_keys[64];
    uint16_t touched_count;
    bool touched_overflow;
    bool held, enqueued, frozen, submitted, running;
};

struct q4_bitcache {
    unsigned pool_count;
    q4_slab *slabs[BITCACHE_MAX_POOLS];
    uint32_t pool_layers[BITCACHE_MAX_POOLS];
    uint8_t *layer_pool;      /* length sizes.layers when pool_count > 1, else NULL */
    q4bp *split;
    void **hi_layers;         /* split mode: one mapped high-plane buffer per sidecar layer; NULL in whole-expert mode */
    size_t keys;
    unsigned commands;
    q4_bitcache_sizes sizes;
    q4_bitcache_command records[];
};

static inline unsigned layer_pool_idx(const q4_bitcache *cache, uint32_t layer) {
    return cache->layer_pool ? cache->layer_pool[layer] : 0u;
}

static inline q4_slab *slab_for(const q4_bitcache *cache, uint32_t layer) {
    return cache->slabs[layer_pool_idx(cache, layer)];
}

static inline unsigned key_pool_idx(const q4_bitcache *cache, size_t at) {
    return cache->layer_pool ? cache->layer_pool[at / cache->sizes.experts_per_layer] : 0u;
}

static inline void lock_all_pools(q4_bitcache *cache) {
    for (unsigned p = 0; p < cache->pool_count; ++p) pthread_mutex_lock(&cache->slabs[p]->lock);
}

static inline void unlock_all_pools(q4_bitcache *cache) {
    for (unsigned p = cache->pool_count; p-- > 0;) pthread_mutex_unlock(&cache->slabs[p]->lock);
}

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
    if (!cache || !cache->slabs[0] || !cache->slabs[0]->layer) return out;
    lock_all_pools(cache);
    out.quota = slab_layer_quota(cache->slabs[0]);
    for (unsigned p = 0; p < cache->pool_count; ++p) {
        q4_slab *s = cache->slabs[p];
        if (!s || !s->layer) continue;
        out.own += s->layer->evictions[0];
        out.reclaimed += s->layer->evictions[1];
        out.borrowed += s->layer->evictions[2];
    }
    unlock_all_pools(cache);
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

const q4bp_geometry *q4_bitcache_layer_geometry(const q4_bitcache *cache, uint32_t slot) {
    return cache ? q4bp_layer_geometry(cache->split, slot) : NULL;
}

size_t q4_bitcache_active_slots_for_layer(const q4_bitcache *cache, uint32_t slot) {
    if (!cache || slot >= cache->sizes.layers) return 0;
    q4_slab *s = slab_for(cache, slot);
    pthread_mutex_lock(&s->lock);
    const size_t active = s->active_slots;
    pthread_mutex_unlock(&s->lock);
    return active;
}

uint32_t q4_bitcache_layer_pool(const q4_bitcache *cache, uint32_t slot) {
    return cache && slot < cache->sizes.layers ? (uint32_t)layer_pool_idx(cache, slot) : UINT32_MAX;
}

uint32_t q4_bitcache_pool_layers_for_layer(const q4_bitcache *cache, uint32_t slot) {
    return cache && slot < cache->sizes.layers ? cache->pool_layers[layer_pool_idx(cache, slot)] : 0;
}

static void dispose_cache(q4_bitcache *cache) {
    for (unsigned i = 0; i < cache->commands; ++i)
        if (cache->records[i].buffer) CFRelease(cache->records[i].buffer);
    if (cache->hi_layers) {
        for (uint32_t slot = 0; slot < cache->sizes.layers; ++slot)
            if (cache->hi_layers[slot]) CFRelease(cache->hi_layers[slot]);
        free(cache->hi_layers);
    }
    free(cache->layer_pool);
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

/* The same proportional split at startup and on resize keeps both prefixes
 * monotone, even when one pool reaches its expert or Metal limit first. */
static size_t first_pool_slots(size_t total, size_t cap0, size_t cap1) {
    const size_t cap = cap0 + cap1;
    size_t n = (size_t)(((__uint128_t)total * cap0 + cap / 2) / cap);
    if (!n) return 1;
    if (n == total) return total - 1;
    return n;
}

static int plan_two_pools(const q4_slab_options *o, uint64_t hi_stride, const uint64_t stride[BITCACHE_MAX_POOLS],
                          const uint32_t layers[BITCACHE_MAX_POOLS], const uint64_t limit[BITCACHE_MAX_POOLS],
                          q4_slab_options out_opt[BITCACHE_MAX_POOLS]) {
    if (!o || !o->mem_budget_bytes || o->io_workers > MAX_WORKERS || !stride[0] || !stride[1]) return EINVAL;
    if (!layers[0] || !layers[1] || !limit[0] || !limit[1]) return EINVAL;
    uint64_t reserved;
    if (__builtin_add_overflow(o->resident_bytes, o->state_bytes, &reserved) ||
        __builtin_add_overflow(reserved, o->scratch_bytes, &reserved)) return EOVERFLOW;
    if (reserved >= o->mem_budget_bytes) return ENOSPC;
    const size_t page = (size_t)getpagesize();
    if (hi_stride > SSIZE_MAX || hi_stride % page || hi_stride % Q4_FILE_PAGE_BYTES) return EINVAL;
    const uint64_t fixed = sizeof(q4_slab) + (uint64_t)slab_gpu_pins(o) * sizeof(struct gpu_pin) +
                           slab_workers(o) * (slab_stack_size(page) + page);
    const uint64_t slot_meta = slab_slot_metadata(hi_stride != 0);
    uint64_t per_slot[BITCACHE_MAX_POOLS];
    for (unsigned p = 0; p < BITCACHE_MAX_POOLS; ++p) {
        if (stride[p] > SSIZE_MAX) return EOVERFLOW;
        if (stride[p] % page || stride[p] % Q4_FILE_PAGE_BYTES) return EINVAL;
        if (__builtin_add_overflow(stride[p], hi_stride, &per_slot[p]) ||
            __builtin_add_overflow(per_slot[p], slot_meta, &per_slot[p])) return EOVERFLOW;
    }
    uint64_t fixed_both, min_slots;
    if (__builtin_add_overflow(fixed, fixed, &fixed_both) ||
        __builtin_add_overflow(per_slot[0], per_slot[1], &min_slots)) return EOVERFLOW;
    const uint64_t available = o->mem_budget_bytes - reserved;
    if (available <= fixed_both || available - fixed_both < min_slots) return ENOSPC;
    const uint64_t net = available - fixed_both;
    const __uint128_t w0 = (__uint128_t)layers[0] * per_slot[0];
    const __uint128_t w1 = (__uint128_t)layers[1] * per_slot[1];
    uint64_t net0 = (uint64_t)((__uint128_t)net * w0 / (w0 + w1));
    if (net0 < per_slot[0]) net0 = per_slot[0];
    if (net - net0 < per_slot[1]) net0 = net - per_slot[1];
    uint64_t slots0 = net0 / per_slot[0];
    if (slots0 > limit[0]) slots0 = limit[0];
    uint64_t slots1 = (net - slots0 * per_slot[0]) / per_slot[1];
    if (slots1 > limit[1]) {
        slots1 = limit[1];
        uint64_t extra0 = (net - slots1 * per_slot[1]) / per_slot[0];
        slots0 = extra0 < limit[0] ? extra0 : limit[0];
    }
    if (slots0 >= NONE) slots0 = NONE - 1;
    if (slots1 >= NONE) slots1 = NONE - 1;
    if (!slots0 || !slots1) return ENOSPC;
    out_opt[0] = *o;
    out_opt[0].mem_budget_bytes = reserved + fixed + slots0 * per_slot[0];
    out_opt[1] = *o;
    out_opt[1].resident_bytes = 0;
    out_opt[1].state_bytes = 0;
    out_opt[1].scratch_bytes = 0;
    out_opt[1].mem_budget_bytes = fixed + slots1 * per_slot[1];
    if (o->initial_budget_bytes) {
        /* Metadata covers both full capacities. Find the largest paired
         * prefix whose actual (potentially unequal) strides fit at startup. */
        const uint64_t overhead = reserved + fixed_both + (slots0 + slots1) * slot_meta;
        const uint64_t pair0 = per_slot[0] - slot_meta, pair1 = per_slot[1] - slot_meta;
        if (o->initial_budget_bytes < overhead + pair0 + pair1) return ENOSPC;
        size_t lo = 2, hi = slots0 + slots1;
        while (lo < hi) {
            const size_t mid = lo + (hi - lo + 1) / 2;
            const size_t n = first_pool_slots(mid, slots0, slots1);
            if (overhead + n * pair0 + (mid - n) * pair1 <= o->initial_budget_bytes) lo = mid;
            else hi = mid - 1;
        }
        const size_t n = first_pool_slots(lo, slots0, slots1);
        out_opt[0].initial_budget_bytes = out_opt[0].mem_budget_bytes - (slots0 - n) * pair0;
        out_opt[1].initial_budget_bytes = out_opt[1].mem_budget_bytes - (slots1 - (lo - n)) * pair1;
    }
    return 0;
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
    if (!info->base_verified || !info->layer_count || !g->experts ||
        !g->hi_stride || g->hi_stride != g->hi_record_bytes ||
        info->key_count != (uint64_t)info->layer_count * g->experts) {
        q4bp_close(split);
        return EINVAL;
    }
    uint8_t *slot_pools = calloc(info->layer_count, sizeof *slot_pools);
    if (!slot_pools) { q4bp_close(split); return ENOMEM; }
    unsigned pool_count = 0;
    uint64_t pool_stride[BITCACHE_MAX_POOLS] = {0};
    uint32_t pool_layers[BITCACHE_MAX_POOLS] = {0};
    for (uint32_t slot = 0; slot < info->layer_count; ++slot) {
        const q4bp_geometry *lg = q4bp_layer_geometry(split, slot);
        if (!lg || lg->experts != g->experts || !lg->lo_stride || lg->lo_stride != lg->lo_blob_bytes ||
            lg->hi_stride != g->hi_stride || lg->hi_stride != lg->hi_record_bytes) {
            free(slot_pools);
            q4bp_close(split);
            return EINVAL;
        }
        unsigned p = 0;
        for (; p < pool_count; ++p) if (pool_stride[p] == lg->lo_stride) break;
        if (p == pool_count) {
            if (pool_count == BITCACHE_MAX_POOLS) {
                free(slot_pools);
                q4bp_close(split);
                return EINVAL;
            }
            pool_stride[pool_count++] = lg->lo_stride;
        }
        slot_pools[slot] = (uint8_t)p;
        ++pool_layers[p];
    }
    if (pool_count == 1) { free(slot_pools); slot_pools = NULL; }

    uint64_t hi_layer = 0, hi_bytes = 0, layer_lru_bytes = 0, table, lookup_bytes, overhead;
    uint64_t hi_stride = options->whole_expert_lru ? g->hi_stride : 0;
    uint64_t page = (uint64_t)getpagesize();
    size_t control = sizeof(q4_bitcache) + commands * sizeof(q4_bitcache_command), hi_handles = 0;
    size_t pool_map_bytes = slot_pools ? (size_t)info->layer_count : 0;
    q4_slab_options slab_options = options->slab;
    if ((!hi_stride && (__builtin_mul_overflow(g->hi_stride, g->experts, &hi_layer) ||
                        __builtin_mul_overflow(hi_layer, info->layer_count, &hi_bytes) ||
                        __builtin_mul_overflow(info->layer_count, sizeof(void *), &hi_handles))) ||
        __builtin_mul_overflow(info->key_count, sizeof(uint32_t), &table) ||
        __builtin_add_overflow(table, page - 1, &lookup_bytes) ||
        __builtin_mul_overflow(lookup_bytes / page * page, commands, &overhead) ||
        __builtin_add_overflow(overhead, control, &overhead) ||
        __builtin_add_overflow(overhead, pool_map_bytes, &overhead) ||
        __builtin_add_overflow(overhead, hi_handles, &overhead) ||
        __builtin_add_overflow(overhead, q4bp_metadata_bytes(split), &overhead) ||
        (options->per_layer_lru && (!slab_layer_lru_bytes(info->layer_count, &layer_lru_bytes) ||
                                    __builtin_mul_overflow(layer_lru_bytes, pool_count, &layer_lru_bytes) ||
                                    __builtin_add_overflow(overhead, layer_lru_bytes, &overhead))) ||
        __builtin_add_overflow(slab_options.resident_bytes, hi_bytes, &slab_options.resident_bytes) ||
        __builtin_add_overflow(slab_options.resident_bytes, overhead, &slab_options.resident_bytes)) {
        free(slot_pools);
        q4bp_close(split);
        return EOVERFLOW;
    }
    lookup_bytes = lookup_bytes / page * page;
    if ((!hi_stride && (!hi_layer || hi_layer > device.maxBufferLength)) || lookup_bytes > device.maxBufferLength) {
        free(slot_pools);
        q4bp_close(split);
        return ENOSPC;
    }
    if (!hi_stride && (g->hi_first % page || hi_layer % page)) {
        free(slot_pools);
        q4bp_close(split);
        return EINVAL;
    }
    if (pool_count == 1) {
        q4_slab_plan_info plan;
        err = slab_plan(&slab_options, pool_stride[0], hi_stride, &plan);
        if (err) { q4bp_close(split); return err; }
    }
    q4_bitcache *cache = calloc(1, control);
    if (!cache) { free(slot_pools); q4bp_close(split); return ENOMEM; }
    cache->pool_count = pool_count;
    for (unsigned p = 0; p < pool_count; ++p) cache->pool_layers[p] = pool_layers[p];
    cache->layer_pool = slot_pools;
    cache->split = split;
    cache->keys = (size_t)info->key_count;
    cache->commands = commands;
    cache->sizes = (q4_bitcache_sizes){.layers = info->layer_count, .experts_per_layer = g->experts,
        .hi_bytes = hi_bytes, .hi_layer_bytes = hi_layer, .command_metadata_bytes = overhead};
    uint64_t pool_present[BITCACHE_MAX_POOLS] = {0};
    if (!hi_stride) {
        cache->hi_layers = calloc(1, hi_handles);
        if (!cache->hi_layers) { err = ENOMEM; goto fail; }
    }
    for (uint32_t slot = 0; slot < info->layer_count; ++slot) {
        q4bp_layer_view view;
        if ((err = split_error(q4bp_layer(split, slot, &view)))) goto fail;
        if (!options->allow_os_cache && (err = slab_nocache(view.lo_fd))) goto fail;
        pool_present[layer_pool_idx(cache, slot)] += view.experts_present;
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
    uint64_t slot_limits[BITCACHE_MAX_POOLS] = {pool_present[0], pool_present[1]};
    if (slab_options.initial_budget_bytes) {
        if (!slab_options.pressure_adapt || slab_options.initial_budget_bytes > slab_options.mem_budget_bytes) {
            err = EINVAL; goto fail;
        }
        for (unsigned p = 0; p < pool_count; ++p) {
            const uint64_t limit = device.maxBufferLength / MAX(pool_stride[p], hi_stride);
            if (slot_limits[p] > limit) slot_limits[p] = limit;
        }
    }
    if (options->no_app_lru) {
        for (unsigned p = 0; p < pool_count; ++p)
            if (slot_limits[p] > options->inflight_slots) slot_limits[p] = options->inflight_slots;
    }
    if (pool_count == 1) {
        err = slab_create(NULL, device, &slab_options, pool_stride[0], hi_stride, slot_limits[0],
                          options->no_app_lru, &cache->slabs[0]);
        if (err) goto fail;
        cache->sizes.low = q4_slab_get_sizes(cache->slabs[0]);
        if (options->per_layer_lru &&
            (err = slab_set_layer_lru(cache->slabs[0], cache->sizes.layers, cache->sizes.layers))) goto fail;
    } else {
        q4_slab_options opt[BITCACHE_MAX_POOLS];
        err = plan_two_pools(&slab_options, hi_stride, pool_stride, pool_layers, slot_limits, opt);
        if (err) goto fail;
        for (unsigned p = 0; p < pool_count; ++p) {
            err = slab_create(NULL, device, &opt[p], pool_stride[p], hi_stride, slot_limits[p],
                              options->no_app_lru, &cache->slabs[p]);
            if (err) goto fail;
            if (options->per_layer_lru &&
                (err = slab_set_layer_lru(cache->slabs[p], cache->sizes.layers, pool_layers[p]))) goto fail;
        }
        const q4_slab_sizes s0 = q4_slab_get_sizes(cache->slabs[0]);
        const q4_slab_sizes s1 = q4_slab_get_sizes(cache->slabs[1]);
        cache->sizes.low = (q4_slab_sizes){
            .slots = s0.slots + s1.slots,
            .slot_bytes = s0.slot_bytes,
            .slab_bytes = s0.slab_bytes + s1.slab_bytes,
            .reserved_bytes = s0.reserved_bytes + s1.reserved_bytes,
            .metadata_bytes = s0.metadata_bytes + s1.metadata_bytes,
        };
    }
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
    for (unsigned p = 0; p < BITCACHE_MAX_POOLS; ++p)
        if (cache->slabs[p]) { q4_slab_destroy(cache->slabs[p]); cache->slabs[p] = NULL; }
    dispose_cache(cache);
    return err;
}

id<MTLBuffer> q4_bitcache_hi_buffer(q4_bitcache *cache) {
    return cache && cache->pool_count == 1 && cache->slabs[0]
               ? (__bridge id<MTLBuffer>)cache->slabs[0]->hi_buffer
               : nil;
}

id<MTLBuffer> q4_bitcache_hi_layer_buffer(q4_bitcache *cache, uint32_t slot) {
    return cache && cache->hi_layers && slot < cache->sizes.layers ? (__bridge id<MTLBuffer>)cache->hi_layers[slot] : nil;
}

id<MTLBuffer> q4_bitcache_lo_buffer(q4_bitcache *cache) {
    return cache && cache->pool_count == 1 && cache->slabs[0] ? q4_slab_buffer(cache->slabs[0]) : nil;
}

id<MTLBuffer> q4_bitcache_hi_buffer_for_layer(q4_bitcache *cache, uint32_t slot) {
    if (!cache || slot >= cache->sizes.layers) return nil;
    q4_slab *s = slab_for(cache, slot);
    return s ? (__bridge id<MTLBuffer>)s->hi_buffer : nil;
}

id<MTLBuffer> q4_bitcache_lo_buffer_for_layer(q4_bitcache *cache, uint32_t slot) {
    if (!cache || slot >= cache->sizes.layers) return nil;
    q4_slab *s = slab_for(cache, slot);
    return s ? q4_slab_buffer(s) : nil;
}

id<MTLBuffer> q4_bitcache_ready_buffer(q4_bitcache_command *cmd) {
    return cmd && cmd->held && cmd->frozen ? (__bridge id<MTLBuffer>)cmd->buffer : nil;
}

/* A released command keeps its record until the reads it queued have finished. Pool locks held. */
static bool record_idle_locked(const q4_bitcache *cache, const q4_bitcache_command *cmd) {
    if (cmd->held || cmd->running) return false;
    for (unsigned p = 0; p < cache->pool_count; ++p) if (cmd->io[p].pending) return false;
    return true;
}

int q4_bitcache_begin(q4_bitcache *cache, q4_bitcache_command **out) {
    if (!cache || !out) return EINVAL;
    *out = NULL;
    lock_all_pools(cache);
    for (unsigned i = 0; i < cache->commands; ++i) {
        q4_bitcache_command *cmd = &cache->records[i];
        if (!record_idle_locked(cache, cmd)) continue;
        memset(cmd->io, 0, sizeof cmd->io);
        cmd->stats = (q4_bitcache_stats){0};
        cmd->prepared = NULL;
        memset(cmd->ready_value, 0, sizeof cmd->ready_value);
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
    unlock_all_pools(cache);
    return *out ? 0 : EAGAIN;
}

/* Resolve the lo/hi sources for a key; EINVAL if the sidecar geometry does not
 * match the slab. Needs no slab lock beyond the callers' existing use. */
static int resolve_sources(const q4_bitcache *cache, q4_bitcache_key key,
                           struct slab_source *source, struct slab_source *hi_source) {
    q4_slab *s = slab_for(cache, key.layer);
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
    if (!valid_key(cache, key)) {
        ++cmd->stats.rejected;
        return ENOENT;
    }
    const unsigned p = layer_pool_idx(cache, key.layer);
    q4_slab *s = cache->slabs[p];
    struct slab_source source, hi_source;
    int err = resolve_sources(cache, key, &source, &hi_source);
    if (!err) {
        enum slab_access access;
        struct expert_key victim;
        err = slab_acquire_locked(s, slab_key(key), source, s->hi_stride ? &hi_source : NULL,
                                  pin, false, urgent, demand, &cmd->io[p], &access, out, note ? &victim : NULL);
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
    if (!cache) return EINVAL;
    if (cache->pool_count == 1) return slab_prefetch_configure(cache->slabs[0], max_live, bg_cap);
    uint64_t live[BITCACHE_MAX_POOLS] = {0, 0};
    if (max_live) {
        const uint64_t total = cache->sizes.layers;
        live[0] = (max_live * cache->pool_layers[0] + total / 2) / total;
        if (live[0] < 1) live[0] = 1;
        if (max_live > 1 && live[0] >= max_live) live[0] = max_live - 1;
        live[1] = max_live > live[0] ? max_live - live[0] : 1;
    }
    for (unsigned p = 0; p < cache->pool_count; ++p) {
        int err = slab_prefetch_configure(cache->slabs[p], live[p], bg_cap);
        if (err) return err;
    }
    return 0;
}

void q4_bitcache_prefetch_begin_forward(q4_bitcache *cache) {
    if (!cache) return;
    for (unsigned p = 0; p < cache->pool_count; ++p) slab_prefetch_begin_forward(cache->slabs[p]);
}

int q4_bitcache_prefetch_whole(q4_bitcache *cache, const q4_bitcache_key *keys, size_t count,
                               const q4_bitcache_key *protect, size_t protect_count) {
    if (!cache || (!keys && count) || (!protect && protect_count)) return EINVAL;
    for (size_t i = 0; i < count; ++i) if (!valid_key(cache, keys[i])) return ENOENT;
    for (size_t i = 0; i < protect_count; ++i) if (!valid_key(cache, protect[i])) return ENOENT;
    int result = 0;
    lock_all_pools(cache);
    for (size_t i = 0; i < protect_count; ++i) {
        if (!valid_key(cache, protect[i])) continue;
        slab_prefetch_protect_locked(slab_for(cache, protect[i].layer), slab_key(protect[i]));
    }
    for (size_t i = 0; i < count; ++i) {
        if (!valid_key(cache, keys[i])) {
            ++cache->slabs[0]->pf_stats.rejected;
            if (!result) result = ENOENT;
            continue;
        }
        q4_slab *s = slab_for(cache, keys[i].layer);
        struct slab_source source, hi_source;
        int err = resolve_sources(cache, keys[i], &source, &hi_source);
        if (err) {
            ++s->pf_stats.rejected;
            if (!result) result = err;
            continue;
        }
        slab_prefetch_locked(s, slab_key(keys[i]), source, &hi_source);
    }
    unlock_all_pools(cache);
    return result;
}

void q4_bitcache_prefetch_clear_stats(q4_bitcache *cache) {
    if (!cache) return;
    for (unsigned p = 0; p < cache->pool_count; ++p) slab_prefetch_clear_stats(cache->slabs[p]);
}

q4_slab_prefetch_stats q4_bitcache_get_prefetch_stats(const q4_bitcache *cache) {
    if (!cache) return (q4_slab_prefetch_stats){0};
    q4_slab_prefetch_stats out = slab_prefetch_get_stats(cache->slabs[0]);
    for (unsigned p = 1; p < cache->pool_count; ++p) {
        const q4_slab_prefetch_stats s = slab_prefetch_get_stats(cache->slabs[p]);
        out.issued += s.issued;
        out.resident_hits += s.resident_hits;
        out.inflight_hits += s.inflight_hits;
        out.skipped_cap += s.skipped_cap;
        out.skipped_nospace += s.skipped_nospace;
        out.rejected += s.rejected;
        out.completed += s.completed;
        out.useful_ready += s.useful_ready;
        out.useful_late += s.useful_late;
        out.wasted += s.wasted;
        out.evictions += s.evictions;
        out.urgent_over_bg += s.urgent_over_bg;
        out.live += s.live;
        out.live_peak += s.live_peak;
        out.pf_cap += s.pf_cap;
        if (s.bg_cap > out.bg_cap) out.bg_cap = s.bg_cap;
    }
    return out;
}

int q4_bitcache_prefetch(q4_bitcache_command *cmd, const q4_bitcache_key *keys, size_t count) {
    if (!cmd || !cmd->held || (!keys && count)) return EINVAL;
    q4_bitcache *cache = cmd->owner;
    int result = 0;
    lock_all_pools(cache);
    for (size_t i = 0; i < count; ++i) {
        uint32_t index;
        int rc = request_locked(cmd, keys[i], false, false, true, &index, NULL);
        if (rc && (!result || result == EAGAIN)) result = rc;
    }
    unlock_all_pools(cache);
    return result;
}

q4_bitcache_stats q4_bitcache_get_stats(q4_bitcache_command *cmd) {
    if (!cmd || !cmd->held) return (q4_bitcache_stats){0};
    q4_bitcache *cache = cmd->owner;
    lock_all_pools(cache);
    q4_bitcache_stats stats = cmd->stats;
    for (unsigned p = 0; p < cache->pool_count; ++p) {
        stats.reads_pending += cmd->io[p].pending;
        stats.reads_completed += cmd->io[p].completed;
        stats.read_failures += cmd->io[p].failed;
        stats.pread_calls += cmd->io[p].calls;
        stats.pread_bytes += cmd->io[p].bytes;
    }
    unlock_all_pools(cache);
    return stats;
}

int q4_bitcache_io_error(const q4_bitcache *cache) {
    if (!cache) return EINVAL;
    for (unsigned p = 0; p < cache->pool_count; ++p) {
        int err = atomic_load_explicit(&cache->slabs[p]->first_io_error, memory_order_relaxed);
        if (err) return err;
    }
    return 0;
}

int q4_bitcache_wait_io_idle(q4_bitcache *cache) {
    if (!cache) return EINVAL;
    for (unsigned p = 0; p < cache->pool_count; ++p) {
        q4_slab *s = cache->slabs[p];
        pthread_mutex_lock(&s->lock);
        while (s->io_pending) pthread_cond_wait(&s->changed, &s->lock);
        pthread_mutex_unlock(&s->lock);
    }
    return q4_bitcache_io_error(cache);
}

int q4_bitcache_copy_ready_lru(q4_bitcache *cache, uint32_t *keys, size_t capacity, size_t *count) {
    if (!cache || !keys || !count) return EINVAL;
    *count = 0;
    if (capacity < cache->sizes.low.slots) return ENOSPC;
    if (cache->keys - 1 > UINT32_MAX) return EOVERFLOW;
    int err = q4_bitcache_wait_io_idle(cache);
    if (err) return err;
    lock_all_pools(cache);
    err = q4_bitcache_io_error(cache);
    if (!err) {
        for (unsigned q = SLAB_QUEUE_MAIN + 1; q-- > 0;) {
            for (unsigned p = 0; p < cache->pool_count; ++p) {
                q4_slab *s = cache->slabs[p];
                for (uint32_t i = s->q_head[q]; i != NONE; i = s->slots[i].next) {
                    const struct slot *slot = &s->slots[i];
                    if (slot->state == SLOT_READY)
                        keys[(*count)++] = (uint32_t)key_at(cache, (q4_bitcache_key){slot->key.layer, slot->key.expert});
                }
            }
        }
    }
    unlock_all_pools(cache);
    return err;
}

int q4_bitcache_wait_reads(q4_bitcache_command *cmd) {
    if (!cmd || !cmd->held) return EINVAL;
    q4_bitcache *cache = cmd->owner;
    int err = 0;
    for (unsigned p = 0; p < cache->pool_count; ++p) {
        q4_slab *s = cache->slabs[p];
        pthread_mutex_lock(&s->lock);
        while (cmd->io[p].pending) pthread_cond_wait(&s->changed, &s->lock);
        if (!err) err = cmd->io[p].first_error;
        pthread_mutex_unlock(&s->lock);
    }
    return err;
}

static void mark_ready(q4_bitcache_command *cmd, unsigned pool, const struct slot *slot) {
    if (slot->ready_value > cmd->ready_value[pool]) cmd->ready_value[pool] = slot->ready_value;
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
    lock_all_pools(cache);
    for (unsigned p = 0; p < cache->pool_count; ++p) {
        q4_slab *s = cache->slabs[p];
        for (unsigned q = 0; q < 2; ++q) {
            for (uint32_t i = s->q_head[q]; i != NONE; i = s->slots[i].next) {
                struct slot *slot = &s->slots[i];
                if (slot->key.layer < first || slot->key.layer - first >= count || slot->state != SLOT_READY) continue;
                cmd->table[key_at(cache, (q4_bitcache_key){slot->key.layer, slot->key.expert})] = i;
                ++slot->pins;
                mark_ready(cmd, p, slot);
            }
        }
    }
    cmd->touched_overflow = true;
    cmd->frozen = true;
    unlock_all_pools(cache);
    return 0;
}

int q4_bitcache_freeze_additional(q4_bitcache_command *cmd, uint32_t first, uint32_t count) {
    if (!cmd || !cmd->held || !cmd->frozen || cmd->submitted) return EINVAL;
    q4_bitcache *cache = cmd->owner;
    if (first > cache->sizes.layers || count > cache->sizes.layers - first) return EINVAL;
    if (!count) return 0;
    lock_all_pools(cache);
    for (unsigned p = 0; p < cache->pool_count; ++p) {
        q4_slab *s = cache->slabs[p];
        for (unsigned q = 0; q < 2; ++q) {
            for (uint32_t i = s->q_head[q]; i != NONE; i = s->slots[i].next) {
                struct slot *slot = &s->slots[i];
                if (slot->key.layer < first || slot->key.layer - first >= count || slot->state != SLOT_READY) continue;
                const size_t at = key_at(cache, (q4_bitcache_key){slot->key.layer, slot->key.expert});
                if (cmd->table[at] != NONE) continue;
                cmd->table[at] = i;
                ++slot->pins;
                mark_ready(cmd, p, slot);
            }
        }
    }
    cmd->touched_overflow = true;
    unlock_all_pools(cache);
    return 0;
}

static void unpin_locked(q4_bitcache_command *cmd) {
    q4_bitcache *cache = cmd->owner;
    if (!cmd->touched_overflow) {
        for (uint16_t i = 0; i < cmd->touched_count; ++i) {
            const uint32_t at = cmd->touched_keys[i];
            const uint32_t slot = cmd->table[at];
            if (slot != NONE) slab_unpin_locked(cache->slabs[key_pool_idx(cache, at)], slot);
        }
        return;
    }
    for (size_t i = 0; i < cache->keys; ++i)
        if (cmd->table[i] != NONE) slab_unpin_locked(cache->slabs[key_pool_idx(cache, i)], cmd->table[i]);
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
    memset(cmd->ready_value, 0, sizeof cmd->ready_value);
}

static bool exceeds_pool_capacity(q4_bitcache *cache, q4_bitcache_command *cmd,
                                  const q4_bitcache_key *keys, size_t count) {
    size_t min_active = cache->slabs[0]->active_slots;
    for (unsigned p = 1; p < cache->pool_count; ++p)
        if (cache->slabs[p]->active_slots < min_active) min_active = cache->slabs[p]->active_slots;
    if (count <= min_active) return false;
    size_t unique[BITCACHE_MAX_POOLS] = {0};
    for (size_t i = 0; i < count; ++i) {
        uint32_t *entry = &cmd->table[key_at(cache, keys[i])];
        if (*entry == NONE) {
            *entry = 0;
            ++unique[layer_pool_idx(cache, keys[i].layer)];
        }
    }
    for (size_t i = 0; i < count; ++i) cmd->table[key_at(cache, keys[i])] = NONE;
    for (unsigned p = 0; p < cache->pool_count; ++p)
        if (unique[p] > cache->slabs[p]->active_slots) return true;
    return false;
}

int q4_bitcache_freeze_exact_traced(q4_bitcache_command *cmd, const q4_bitcache_key *keys, size_t count,
                                    q4_cache_trace_note *notes) {
    if (!cmd || !cmd->held || cmd->frozen || !keys || !count) return EINVAL;
    /* Unseen until its key is requested, so the per-layer second pass can tell a repeat from an earlier take. */
    enum { UNSEEN = UINT8_MAX };
    if (notes) for (size_t i = 0; i < count; ++i) notes[i] = (q4_cache_trace_note){.access = UNSEEN};
    q4_bitcache *cache = cmd->owner;
    for (size_t i = 0; i < count; ++i) if (!valid_key(cache, keys[i])) return ENOENT;
    if (exceeds_pool_capacity(cache, cmd, keys, count)) return E2BIG;
    lock_all_pools(cache);
    int err = 0;
    struct { uint32_t index; uint8_t pool; } acquired[64];
    size_t acquired_n = 0;
    bool overflow = false;
    /* Per-layer LRU takes this request's resident experts first: a layer at quota evicts its own least recent
     * idle slot, which must not be an expert the same request is about to use. The global policy keeps one pass. */
    for (unsigned pass = cache->slabs[0]->layer ? 0 : 1; pass < 2 && !err; ++pass) {
        for (size_t i = 0; i < count; ++i) {
            const size_t at = key_at(cache, keys[i]);
            q4_slab *s = slab_for(cache, keys[i].layer);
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
            if (acquired_n < sizeof(acquired) / sizeof(acquired[0])) {
                acquired[acquired_n].index = cmd->table[at];
                acquired[acquired_n].pool = (uint8_t)layer_pool_idx(cache, keys[i].layer);
                ++acquired_n;
            } else {
                overflow = true;
            }
        }
    }
    if (err) {
        unpin_locked(cmd);
        clear_table_locked(cmd);
        unlock_all_pools(cache);
        return err;
    }
    unlock_all_pools(cache);

    uint64_t max_ready[BITCACHE_MAX_POOLS] = {0};
    size_t ready_count = 0;
    for (unsigned p = 0; !err && p < cache->pool_count; ++p) {
        q4_slab *s = cache->slabs[p];
        pthread_mutex_lock(&s->lock);
        if (!overflow) {
            for (size_t i = 0; !err && i < acquired_n; ++i) {
                if (acquired[i].pool != p) continue;
                const uint32_t index = acquired[i].index;
                err = slab_wait_locked(s, index, true);
                if (!err) {
                    if (s->slots[index].ready_value > max_ready[p]) max_ready[p] = s->slots[index].ready_value;
                    ++ready_count;
                }
            }
        } else {
            for (size_t i = 0; !err && i < cache->keys; ++i) {
                const uint32_t index = cmd->table[i];
                if (index == NONE || key_pool_idx(cache, i) != p) continue;
                err = slab_wait_locked(s, index, true);
                if (!err) {
                    if (s->slots[index].ready_value > max_ready[p]) max_ready[p] = s->slots[index].ready_value;
                    ++ready_count;
                }
            }
        }
        pthread_mutex_unlock(&s->lock);
    }

    lock_all_pools(cache);
    if (!err) {
        for (unsigned p = 0; p < cache->pool_count; ++p)
            if (max_ready[p] > cmd->ready_value[p]) cmd->ready_value[p] = max_ready[p];
        cmd->stats.snapshot_ready += ready_count;
        cmd->frozen = true;
    } else {
        unpin_locked(cmd);
        clear_table_locked(cmd);
    }
    unlock_all_pools(cache);
    return err;
}

int q4_bitcache_freeze_exact(q4_bitcache_command *cmd, const q4_bitcache_key *keys, size_t count) {
    return q4_bitcache_freeze_exact_traced(cmd, keys, count, NULL);
}

/* Demand requests (exact) take whatever slot they need, evicting by the cache's own policy. A read-ahead must
 * never cost a demand request a slot or a command record: it pins what is resident, then starts only if, in
 * every pool it asks, its misses fit in free or cold idle slots with `reserve` more slots still left for demand,
 * and a quarter of the records are idle (a released read-ahead holds its record until its reads finish, so
 * slow background reads could otherwise use them all). Otherwise it starts nothing (EAGAIN, no pins left
 * behind). Its reads queue behind demand reads. */
static int enqueue_common(q4_bitcache_command *cmd, const q4_bitcache_key *keys,
                          const bool *promote, size_t count, bool demand, size_t reserve) {
    if (!cmd || !cmd->held || cmd->frozen || cmd->enqueued || !keys || !count) return EINVAL;
    q4_bitcache *cache = cmd->owner;
    for (size_t i = 0; i < count; ++i) if (!valid_key(cache, keys[i])) return ENOENT;
    if (exceeds_pool_capacity(cache, cmd, keys, count)) return E2BIG;
    lock_all_pools(cache);
    int err = 0;
    /* Resident experts first under per-layer LRU, as in freeze_exact; a revisited key repeats its own promote
     * decision, so the demote outcome matches the single pass. */
    for (unsigned pass = (cache->slabs[0]->layer || !demand) ? 0 : 1; pass < 2 && !err; ++pass) {
        if (pass == 1 && !demand) {
            const uint32_t counted = NONE - 1;
            size_t missing[BITCACHE_MAX_POOLS] = {0};
            bool asked[BITCACHE_MAX_POOLS] = {false};
            /* Every miss must resolve before any read is queued: a refused read-ahead starts nothing. */
            for (size_t i = 0; i < count && !err; ++i) {
                const unsigned p = layer_pool_idx(cache, keys[i].layer);
                uint32_t *entry = &cmd->table[key_at(cache, keys[i])];
                asked[p] = true;
                if (*entry != NONE) continue;
                struct slab_source source, hi_source;
                err = resolve_sources(cache, keys[i], &source, &hi_source);
                if (!err) { *entry = counted; ++missing[p]; }
            }
            for (size_t i = 0; i < count; ++i) {
                uint32_t *entry = &cmd->table[key_at(cache, keys[i])];
                if (*entry == counted) *entry = NONE;
            }
            if (err) break;
            unsigned idle = 0;
            for (unsigned i = 0; i < cache->commands; ++i) idle += record_idle_locked(cache, &cache->records[i]);
            bool fits = (size_t)idle * 4 >= cache->commands;
            for (unsigned p = 0; fits && p < cache->pool_count; ++p)
                fits = !asked[p] || slab_spec_fits_locked(cache->slabs[p], missing[p], reserve);
            if (!fits) {
                ++cmd->stats.backpressure;
                err = EAGAIN;
                break;
            }
        }
        for (size_t i = 0; i < count; ++i) {
            const size_t at = key_at(cache, keys[i]);
            q4_slab *s = slab_for(cache, keys[i].layer);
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
    unlock_all_pools(cache);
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
        lock_all_pools(cache);
        for (size_t i = 0; i < count; ++i) {
            if (!valid_key(cache, keys[i])) continue;
            q4_slab *s = slab_for(cache, keys[i].layer);
            const uint32_t index = cmd->table[key_at(cache, keys[i])];
            if (index != NONE && !promote[i] && s->slots[index].pins == 1) s->slots[index].demote = 1;
        }
        unlock_all_pools(cache);
    }
    q4_bitcache_release(cmd);
}

void q4_bitcache_cool_idle(q4_bitcache *cache) {
    if (!cache) return;
    lock_all_pools(cache);
    for (unsigned p = 0; p < cache->pool_count; ++p) slab_cool_idle_locked(cache->slabs[p]);
    unlock_all_pools(cache);
}

int q4_bitcache_seal_enqueued(q4_bitcache_command *cmd) {
    if (!cmd || !cmd->held || !cmd->enqueued || cmd->frozen) return EINVAL;
    q4_bitcache *cache = cmd->owner;
    int err = 0;
    uint64_t max_ready[BITCACHE_MAX_POOLS] = {0};
    size_t ready_count = 0;
    for (unsigned p = 0; !err && p < cache->pool_count; ++p) {
        q4_slab *s = cache->slabs[p];
        pthread_mutex_lock(&s->lock);
        if (!cmd->touched_overflow) {
            for (uint16_t i = 0; !err && i < cmd->touched_count; ++i) {
                const uint32_t at = cmd->touched_keys[i];
                if (key_pool_idx(cache, at) != p) continue;
                const uint32_t index = cmd->table[at];
                err = slab_wait_locked(s, index, true);
                if (!err) {
                    if (s->slots[index].ready_value > max_ready[p]) max_ready[p] = s->slots[index].ready_value;
                    ++ready_count;
                }
            }
        } else {
            for (size_t i = 0; !err && i < cache->keys; ++i) {
                const uint32_t index = cmd->table[i];
                if (index == NONE || key_pool_idx(cache, i) != p) continue;
                err = slab_wait_locked(s, index, true);
                if (!err) {
                    if (s->slots[index].ready_value > max_ready[p]) max_ready[p] = s->slots[index].ready_value;
                    ++ready_count;
                }
            }
        }
        pthread_mutex_unlock(&s->lock);
    }
    lock_all_pools(cache);
    cmd->enqueued = false;
    if (!err) {
        for (unsigned p = 0; p < cache->pool_count; ++p)
            if (max_ready[p] > cmd->ready_value[p]) cmd->ready_value[p] = max_ready[p];
        cmd->stats.snapshot_ready += ready_count;
        cmd->frozen = true;
    } else {
        unpin_locked(cmd);
        clear_table_locked(cmd);
    }
    unlock_all_pools(cache);
    return err;
}

int q4_bitcache_count_matches(q4_bitcache_command *cmd, const q4_bitcache_key *keys,
                              size_t count, q4_bitcache_matches *out) {
    if (!cmd || !cmd->held || !cmd->frozen || (!keys && count) || !out) return EINVAL;
    q4_bitcache *cache = cmd->owner;
    for (size_t i = 0; i < count; ++i) if (!valid_key(cache, keys[i])) return ENOENT;
    *out = (q4_bitcache_matches){0};
    lock_all_pools(cache);
    for (size_t i = 0; i < count; ++i) {
        if (cmd->table[key_at(cache, keys[i])] == NONE) ++out->misses;
        else { ++out->matches; slab_touch_locked(slab_for(cache, keys[i].layer), slab_key(keys[i])); }
    }
    cmd->stats.matches += out->matches;
    cmd->stats.misses += out->misses;
    unlock_all_pools(cache);
    return 0;
}

void q4_bitcache_release(q4_bitcache_command *cmd) {
    if (!cmd || !cmd->held) return;
    q4_bitcache *cache = cmd->owner;
    lock_all_pools(cache);
    if ((cmd->frozen || cmd->enqueued) && !cmd->submitted) {
        unpin_locked(cmd);
        cmd->enqueued = false;
    }
    cmd->held = false;
    unlock_all_pools(cache);
}

void q4_bitcache_wait_retired(q4_bitcache_command *cmd) {
    if (!cmd || !cmd->held) return;
    q4_slab *s = cmd->owner->slabs[0];
    pthread_mutex_lock(&s->lock);
    while (cmd->running) pthread_cond_wait(&s->changed, &s->lock);
    pthread_mutex_unlock(&s->lock);
}

int q4_bitcache_destroy(q4_bitcache *cache) {
    if (!cache) return 0;
    q4_slab *s0 = cache->slabs[0];
    pthread_mutex_lock(&s0->lock);
    for (unsigned i = 0; i < cache->commands; ++i)
        if (cache->records[i].held) { pthread_mutex_unlock(&s0->lock); return EBUSY; }
    for (unsigned i = 0; i < cache->commands; ++i)
        while (cache->records[i].running) pthread_cond_wait(&s0->changed, &s0->lock);
    pthread_mutex_unlock(&s0->lock);
    for (unsigned p = 0; p < cache->pool_count; ++p)
        q4_slab_destroy(cache->slabs[p]); /* drains pending prefetch before sidecar/account storage is released */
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

void q4_bitcache_cancel_growth(q4_bitcache *cache) {
    for (unsigned p = 0; p < cache->pool_count; ++p) {
        q4_slab *s = cache->slabs[p];
        pthread_mutex_lock(&s->lock);
        slab_cancel_growth_locked(s);
        pthread_mutex_unlock(&s->lock);
    }
}

int q4_bitcache_prepare_growth(q4_bitcache *cache, size_t target, bool wait) {
    if (!cache || target < cache->pool_count || target > cache->sizes.low.slots) return EINVAL;
    const size_t first = cache->pool_count == 1 ? target :
        first_pool_slots(target, cache->slabs[0]->sizes.slots, cache->slabs[1]->sizes.slots);
    int result = 0;
    for (unsigned p = 0; p < cache->pool_count; ++p) {
        q4_slab *s = cache->slabs[p];
        pthread_mutex_lock(&s->lock);
        int rc = slab_prepare_growth_locked(s, p ? target - first : first, wait);
        pthread_mutex_unlock(&s->lock);
        if (rc && rc != EINPROGRESS) {
            q4_bitcache_cancel_growth(cache);
            return rc;
        }
        if (rc) result = rc;
    }
    return result;
}

int q4_bitcache_resize(q4_bitcache *cache, size_t target_slots, q4_slab_resize_report *report) {
    if (!cache) return EINVAL;
    if (cache->pool_count == 1) {
        q4_slab *s = cache->slabs[0];
        pthread_mutex_lock(&s->lock);
        int err = slab_resize_locked(s, target_slots, bitcache_quiesce, cache, report);
        pthread_mutex_unlock(&s->lock);
        return err;
    }
    const size_t cap0 = cache->slabs[0]->sizes.slots;
    const size_t cap1 = cache->slabs[1]->sizes.slots;
    const size_t cap = cap0 + cap1;
    if (target_slots < 2 || target_slots > cap) return EINVAL;
    const size_t t0 = first_pool_slots(target_slots, cap0, cap1);
    const size_t t1 = target_slots - t0;

    q4_slab_resize_report r0 = {0}, r1 = {0};
    pthread_mutex_lock(&cache->slabs[0]->lock);
    int err = slab_resize_locked(cache->slabs[0], t0, bitcache_quiesce, cache, &r0);
    pthread_mutex_unlock(&cache->slabs[0]->lock);
    if (err) return err;

    pthread_mutex_lock(&cache->slabs[1]->lock);
    err = slab_resize_locked(cache->slabs[1], t1, NULL, NULL, &r1);
    pthread_mutex_unlock(&cache->slabs[1]->lock);
    if (err) {
        pthread_mutex_lock(&cache->slabs[0]->lock);
        (void)slab_resize_locked(cache->slabs[0], r0.from_slots, NULL, NULL, NULL);
        pthread_mutex_unlock(&cache->slabs[0]->lock);
        return err;
    }
    if (report) {
        *report = (q4_slab_resize_report){
            .from_slots = r0.from_slots + r1.from_slots,
            .to_slots = r0.to_slots + r1.to_slots,
            .evicted = r0.evicted + r1.evicted,
            .relocated = r0.relocated + r1.relocated,
            .relocated_bytes = r0.relocated_bytes + r1.relocated_bytes,
            .relocate_ns = r0.relocate_ns + r1.relocate_ns,
        };
    }
    return 0;
}

bool q4_bitcache_reclaim(q4_bitcache *cache, bool wait, q4_slab_reclaim_report *report) {
    if (!cache) return false;
    bool ran = false;
    for (;;) {
        const uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        uint64_t earliest_due = 0;
        q4_slab_reclaim_report combined = {.verified = true};
        bool pass_ran = false;
        for (unsigned p = 0; p < cache->pool_count; ++p) {
            q4_slab *s = cache->slabs[p];
            q4_slab_reclaim_report rp = {0};
            pthread_mutex_lock(&s->lock);
            const bool r = slab_reclaim_locked(s, now, &rp);
            const uint64_t due = slab_reclaim_due_ns_locked(s);
            pthread_mutex_unlock(&s->lock);
            if (r) {
                pass_ran = true;
                combined.bytes += rp.bytes;
                combined.dirty_bytes += rp.dirty_bytes;
                if (rp.attempts > combined.attempts) combined.attempts = rp.attempts;
                combined.verified = combined.verified && rp.verified;
            }
            if (due && (!earliest_due || due < earliest_due)) earliest_due = due;
        }
        if (pass_ran) {
            ran = true;
            if (report) *report = combined;
        }
        if (!wait || !earliest_due) return ran;
        const uint64_t later = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (earliest_due > later) {
            struct timespec nap = {.tv_sec = (time_t)((earliest_due - later) / 1000000000ULL),
                                   .tv_nsec = (long)((earliest_due - later) % 1000000000ULL)};
            nanosleep(&nap, NULL);
        }
    }
}

void q4_bitcache_capacity_stats(q4_bitcache *cache, q4_slab_capacity_stats *out) {
    *out = (q4_slab_capacity_stats){0};
    if (!cache) return;
    for (unsigned p = 0; p < cache->pool_count; ++p) {
        q4_slab *s = cache->slabs[p];
        q4_slab_capacity_stats st = {0};
        pthread_mutex_lock(&s->lock);
        slab_capacity_stats_locked(s, &st);
        pthread_mutex_unlock(&s->lock);
        out->capacity_slots += st.capacity_slots;
        out->active_slots += st.active_slots;
        if (!p || st.min_pool_capacity < out->min_pool_capacity) out->min_pool_capacity = st.min_pool_capacity;
        if (st.max_slot_bytes > out->max_slot_bytes) out->max_slot_bytes = st.max_slot_bytes;
        out->active_low_bytes += st.active_low_bytes;
        out->active_high_bytes += st.active_high_bytes;
        out->live_slots += st.live_slots;
        out->resizes += st.resizes;
        out->evicted_slots += st.evicted_slots;
        out->relocated_slots += st.relocated_slots;
        out->relocated_bytes += st.relocated_bytes;
        out->reclaim_passes += st.reclaim_passes;
        out->reclaim_retries += st.reclaim_retries;
        out->reclaimed_bytes += st.reclaimed_bytes;
        out->restored_bytes += st.restored_bytes;
        out->pending_bytes += st.pending_bytes;
        out->tail_dirty_bytes += st.tail_dirty_bytes;
    }
}

static bool valid_cb(id<MTLCommandBuffer> cb, const q4_bitcache_command *cmd) {
    return cmd && cmd->held && cmd->frozen && !cmd->submitted && cb &&
           cb.status == MTLCommandBufferStatusNotEnqueued && cb.device == q4_slab_buffer(cmd->owner->slabs[0]).device;
}

int q4_bitcache_encode_wait(id<MTLCommandBuffer> cb, q4_bitcache_command *cmd) {
    if (!valid_cb(cb, cmd) || (cmd->prepared && cmd->prepared != (__bridge const void *)cb)) return EINVAL;
    q4_bitcache *cache = cmd->owner;
    for (unsigned p = 0; p < cache->pool_count; ++p) {
        if (cmd->ready_value[p]) {
            id<MTLSharedEvent> ready = (__bridge id<MTLSharedEvent>)cache->slabs[p]->ready_event;
            if (ready.signaledValue < cmd->ready_value[p])
                [cb encodeWaitForEvent:ready value:cmd->ready_value[p]];
        }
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
    q4_bitcache *cache = cmd->owner;
    pthread_mutex_lock(&cache->slabs[0]->lock);
    cmd->submitted = cmd->running = true;
    pthread_mutex_unlock(&cache->slabs[0]->lock);
    [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        (void)completed;
        if (event_ref) CFRelease(event_ref);
        lock_all_pools(cache);
        unpin_locked(cmd);
        cmd->running = false;
        for (unsigned p = cache->pool_count; p-- > 1;) pthread_mutex_unlock(&cache->slabs[p]->lock);
        pthread_cond_broadcast(&cache->slabs[0]->changed);
        pthread_mutex_unlock(&cache->slabs[0]->lock);
        if (done) done();
    }];
    [cb commit];
    if (retired) *retired = event;
    return 0;
}
