#ifndef M1MOE_Q4_SLAB_INTERNAL_H
#define M1MOE_Q4_SLAB_INTERNAL_H

#include "slab.h"
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>

#define NONE UINT32_MAX

enum { MAX_WORKERS = 32, DEFAULT_WORKERS = 4, DEFAULT_GPU_PINS = 128 };
enum slot_state { SLOT_LOADING, SLOT_READY, SLOT_FAILED };
/* S3-FIFO admission: new keys enter the probationary Small FIFO; keys hit
 * there, or recently evicted from it (ghost), live in the Main LRU. */
enum slab_queue { SLAB_QUEUE_SMALL = 0, SLAB_QUEUE_MAIN = 1 };
enum { SLAB_FREQ_MAX = 3 };

enum slab_access { SLAB_READY, SLAB_PENDING, SLAB_QUEUED, SLAB_PROMOTED };
/* Workers drain URGENT before BACKGROUND. URGENT reads have a caller blocked
 * on them (exact recovery); BACKGROUND reads are predictions. */
enum slab_lane { LANE_URGENT, LANE_BACKGROUND, LANE_COUNT, LANE_NONE = LANE_COUNT };
struct io_queue { uint32_t head, tail; };
struct slab_io_account {
    uint64_t bytes, calls, completed, failed;
    size_t pending;
    int first_error;
};
struct slab_source { int fd; uint64_t offset; bool verify_crc; uint32_t crc; };
struct expert_key { uint32_t layer, expert; bool mtp; };
struct ghost_entry { struct expert_key key; bool valid; };
struct slot {
    struct expert_key key;
    enum slot_state state;
    struct slab_source source;
    int error;
    uint8_t lane;               /* queue of a LOADING slot; LANE_NONE once a worker owns it */
    uint8_t bg_run : 1;         /* a worker is reading this slot from the background lane */
    uint8_t pf : 1;             /* queued by the prefetcher and not yet consumed by a demand request */
    uint8_t demote : 1;         /* move to its queue's tail on unpin (streaming prefill thrash guard) */
    uint8_t queue : 1;          /* enum slab_queue holding this slot */
    uint8_t used : 1;           /* demanded since fill; predictions alone never earn credit or a ghost */
    uint8_t spec : 1;           /* filled for a read-ahead; no demand request has referenced it since */
    uint8_t cold : 1;           /* demoted to its queue's tail and untouched since: a read-ahead may take it */
    uint8_t reread : 1;         /* a demand request waits on a speculative read: if that read fails, read once more */
    uint8_t freq;               /* saturating hit counter, 0..SLAB_FREQ_MAX */
    uint64_t ready_value, pins;
    struct slab_io_account *io_account;
    uint32_t prev, next, link, qprev;  /* queue links; link is free-list or IO-queue next, qprev IO-queue prev */
};
/* The slab plan charges sizeof(struct slot) per slot; prefetch bookkeeping must
 * not change the default slot count at any budget. */
_Static_assert(sizeof(struct slot) == 88, "struct slot size feeds the slab plan");
struct gpu_pin { uint32_t slot, next; };

/* Pressure-adaptive capacity (q4_slab_options.pressure_adapt). The slab's lo/hi
 * regions stay mapped at full capacity; the Metal buffers bound to GPU work are
 * prefix wrappers over them sized to the active slot count. The anchors are
 * never bound to work: they exist so the final release unmaps the region. */
struct slab_adapt {
    bool enabled;
    void *device;                       /* retained id<MTLDevice> */
    void *lo_anchor, *hi_anchor;        /* retained, own the munmap */
    void *next_lo, *next_hi, *wire;      /* retained until publication or cancellation */
    unsigned char *lo_region, *hi_region;
    size_t dropped_from;                /* slots >= this were handed back and verified; [active, this) is pending */
    size_t madvised_from;               /* slots >= this may be marked reusable; grow must MADV_FREE_REUSE them */
    uint64_t next_attempt_ns;           /* earliest next madvise attempt, uptime ns */
    unsigned attempts;                  /* madvise passes since the last shrink */
    q4_slab_capacity_stats stats;
};
/* Opt-in per-layer LRU (slab_set_layer_lru): allocated only when enabled so the default slab keeps its exact
 * fixed budget charge. The slot array stays the one hard cap. A layer exceeds its quota only by taking a free
 * slot, by borrowing when all of its own slots are pinned or loading, or through a prefetch (global victim). */
struct slab_layer_lru {
    uint32_t groups;
    uint64_t evictions[3]; /* own layer; reclaimed from an over-quota layer; borrowed (global LRU) */
    uint32_t slots[];      /* indexed slot count per key.layer */
};


struct q4_slab {
    const packfmt *pack;
    void *buffer, *ready_event; /* retained Metal objects */
    unsigned char *data;
    void *hi_buffer;           /* retained Metal buffer for paired slots, otherwise NULL */
    unsigned char *hi_data;
    size_t hi_stride;
    struct slab_source *hi_sources; /* allocated only for paired slots */
    q4_slab_sizes sizes;
    struct slot *slots;
    uint32_t *lookup;           /* slot indices; NONE is empty */
    struct ghost_entry *ghost;  /* FIFO ring of keys evicted from Small */
    uint32_t *ghost_lookup;     /* ghost ring indices; NONE is empty */
    struct gpu_pin *gpu_pins;
    uint32_t free_slot, q_head[2], q_tail[2], q_count[2], small_limit;
    uint32_t ghost_cap, ghost_head;
    /* Prefetch policy; zero caps leave the baseline behavior unchanged. */
    uint64_t generation;          /* bumped once per forward; prefetch never evicts slots touched in it */
    uint64_t *touched;            /* per-slot generation of the last touch; allocated by prefetch configure */
    unsigned bg_cap, bg_active;   /* max concurrent background reads (0 is unlimited) and current count */
    uint64_t pf_cap;              /* max live prefetched slots */
    q4_slab_prefetch_stats pf_stats;
    struct io_queue io_queue[LANE_COUNT];
    uint32_t gpu_free, gpu_free_count, gpu_limit;
    unsigned worker_count;
    size_t buckets, ghost_buckets, io_pending;  /* io_pending includes queued and active reads */
    uint64_t ready_value, cpu_pins;
    atomic_int first_io_error; /* published by workers, independent of command records */
    bool stopping, no_app_lru;
    struct slab_layer_lru *layer; /* NULL when per-layer LRU is off */
    size_t active_slots;       /* == sizes.slots unless pressure-adaptive; slots >= this are unused */
    struct slab_adapt adapt;
    pthread_mutex_t lock;
    pthread_cond_t io, changed;
    pthread_t workers[MAX_WORKERS];
};

/* Requires slab->lock when the slab is pressure-adaptive (active_slots moves). */
static inline uint32_t slab_layer_quota(const q4_slab *s) {
    const size_t quota = s->active_slots / s->layer->groups;
    return quota ? (uint32_t)quota : 1;
}
static inline bool slab_layer_lru_bytes(uint32_t groups, uint64_t *out) {
    uint64_t array;
    return !__builtin_mul_overflow((uint64_t)groups, (uint64_t)sizeof(uint32_t), &array) &&
           !__builtin_add_overflow((uint64_t)sizeof(struct slab_layer_lru), array, out);
}
static inline unsigned slab_workers(const q4_slab_options *o) {
    return o->io_workers ? o->io_workers : DEFAULT_WORKERS;
}
static inline uint32_t slab_gpu_pins(const q4_slab_options *o) {
    return o->gpu_pins ? o->gpu_pins : DEFAULT_GPU_PINS;
}
static inline size_t slab_slot_metadata(bool paired) {
    return sizeof(struct slot) + 2 * sizeof(uint32_t) + (paired ? sizeof(struct slab_source) : 0) +
           sizeof(struct ghost_entry) + 2 * sizeof(uint32_t);
}
static inline size_t slab_stack_size(size_t page) {
    size_t bytes = 64 * 1024;
    if (bytes < (size_t)PTHREAD_STACK_MIN) bytes = (size_t)PTHREAD_STACK_MIN;
    return (bytes + page - 1) / page * page;
}

int slab_plan(const q4_slab_options *options, uint64_t stride, uint64_t hi_stride,
              q4_slab_plan_info *out);

#ifdef __OBJC__
int slab_create(const packfmt *pack, id<MTLDevice> device, const q4_slab_options *options,
                uint64_t stride, uint64_t hi_stride, uint64_t slot_limit, bool no_app_lru,
                q4_slab **out);
/* Before the first acquire: equal slot quota across `groups` active layers; every key.layer must be below layer_cap. */
int slab_set_layer_lru(q4_slab *s, uint32_t layer_cap, uint32_t groups);
/* Requires slab->lock: whether the key holds a slot in any state. */
bool slab_has_key_locked(const q4_slab *s, struct expert_key key);
id<MTLBuffer> slab_alloc_buffer(id<MTLDevice> device, size_t length, int *error);
int slab_pread(int fd, void *dst, size_t bytes, uint64_t offset, struct slab_io_account *account);
int slab_nocache(int fd);
/* These three operations require slab->lock; wait may release it. An urgent
 * acquire queues a miss ahead of background reads and promotes a matching
 * background read that no worker has started. A non-NULL evicted receives the key a miss
 * displaced, or layer UINT32_MAX when it took a free slot or the key was already resident.
 * demand false is a speculative read-ahead: it earns no use credit (the key's first demand request is
 * still its admission), leaves a resident slot's recency alone, never waits, and a miss takes only a free
 * slot or an idle cold one, so it can never evict a slot that was hot. Its failed fill does not poison the
 * cache (see slab_spec_fits_locked for the capacity rule); a demand request that finds the failed fill
 * pinned reads it again. */
int slab_acquire_locked(q4_slab *s, struct expert_key key, struct slab_source source,
                        const struct slab_source *hi_source,
                        bool pin, bool wait_for_slot, bool urgent, bool demand, struct slab_io_account *account,
                        enum slab_access *access, uint32_t *out, struct expert_key *evicted);
/* Requires slab->lock. Whether `missing` speculative fills fit: that many free or idle cold slots exist, and
 * after taking them demand still has `reserve` free or idle slots to evict, whatever their temperature. */
bool slab_spec_fits_locked(q4_slab *s, size_t missing, size_t reserve);
/* Requires slab->lock. Marks every idle resident slot cold, in place: a read-ahead may then take it, oldest
 * first, until a demand request uses it again. Eviction order for demand requests does not change. */
void slab_cool_idle_locked(q4_slab *s);
int slab_wait_locked(q4_slab *s, uint32_t slot, bool wait_for_io);
void slab_touch_locked(q4_slab *s, struct expert_key key);
/* Queue a background fill for a predicted key unless it is already present,
 * the live-prefetch cap is reached, or only slots touched by the current
 * generation could be evicted. Never blocks and never pins. */
void slab_prefetch_locked(q4_slab *s, struct expert_key key, struct slab_source source,
                          const struct slab_source *hi_source);
/* Mark a present key as needed by the current forward so no prefetch evicts it. */
void slab_prefetch_protect_locked(q4_slab *s, struct expert_key key);
void slab_prefetch_flush_locked(q4_slab *s);
/* Locking wrappers used by the bitcache; configure enables the policy. */
int slab_prefetch_configure(q4_slab *s, uint64_t max_live, unsigned bg_cap);
void slab_prefetch_begin_forward(q4_slab *s);
void slab_prefetch_clear_stats(q4_slab *s);
q4_slab_prefetch_stats slab_prefetch_get_stats(q4_slab *s);
void slab_unpin_locked(q4_slab *s, uint32_t slot);
/* Pressure-adaptive capacity; all require slab->lock and slab_create(pressure_adapt).
 * resize changes the active slot count at a safe point: it waits (releasing the
 * lock) until reads and submitted GPU uses have drained and quiesce() returns 0,
 * and fails with EBUSY, changing nothing, if any slot is pinned or loading.
 * quiesce returns 0 when the owner holds no GPU work, EAGAIN to keep waiting,
 * or an errno to give up. reclaim runs one madvise pass when one is due. */
int slab_prepare_growth_locked(q4_slab *s, size_t target, bool wait);
void slab_cancel_growth_locked(q4_slab *s);
int slab_resize_locked(q4_slab *s, size_t target_slots, int (*quiesce)(void *), void *ctx,
                       q4_slab_resize_report *report);
bool slab_reclaim_locked(q4_slab *s, uint64_t now_ns, q4_slab_reclaim_report *report);
uint64_t slab_reclaim_due_ns_locked(const q4_slab *s); /* 0 when nothing is pending */
void slab_capacity_stats_locked(const q4_slab *s, q4_slab_capacity_stats *out);
#endif

#endif
