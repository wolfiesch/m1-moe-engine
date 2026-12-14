#ifndef M1MOE_Q4_SLAB_H
#define M1MOE_Q4_SLAB_H

#include "../../include/q4_contract.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_slab q4_slab;

typedef struct {
    uint64_t mem_budget_bytes;
    uint64_t resident_bytes, state_bytes, scratch_bytes;
    unsigned io_workers;   /* 0 selects 4; maximum 32 */
    uint32_t gpu_pins;      /* total outstanding submitted leases; 0 selects 128 */
    bool pressure_adapt;    /* paired whole-expert slots only: active slot count may be changed at safe points */
    uint64_t initial_budget_bytes; /* pressure only: charge metadata now, bind just this prefix of mem_budget_bytes */
} q4_slab_options;

typedef struct {
    size_t slots, slot_bytes, slab_bytes;
    uint64_t reserved_bytes; /* resident + state + scratch */
    uint64_t metadata_bytes; /* cache control, slot/lookup/pin tables, worker stacks+guards */
} q4_slab_sizes;

/* Whole-expert prefetch accounting; all zero unless a prefetcher queued reads.
 * A prefetched slot is "live" until a demand request consumes it, it is
 * evicted, or the forward that issued it ends. */
typedef struct {
    uint64_t issued;           /* background fills queued by the prefetcher */
    uint64_t resident_hits;    /* predicted key already READY: touched, no IO */
    uint64_t inflight_hits;    /* predicted key already loading: nothing queued */
    uint64_t skipped_cap;      /* refused: maximum live prefetched slots reached */
    uint64_t skipped_nospace;  /* refused: no evictable slot outside the current forward */
    uint64_t rejected;         /* refused: key absent from the sidecar or geometry mismatch */
    uint64_t completed;        /* background reads that finished */
    uint64_t useful_ready;     /* a demand request found the prefetched slot READY */
    uint64_t useful_late;      /* a demand request found it loading and promoted it */
    uint64_t wasted;           /* evicted or expired before any demand request */
    uint64_t evictions;        /* resident experts evicted to make room for a prefetch */
    uint64_t urgent_over_bg;   /* a worker took an urgent read while a background read waited */
    uint64_t live, live_peak;
    uint64_t unit_bytes;       /* bytes read per fill (low plus high plane) */
    uint64_t pf_cap, bg_cap;   /* configured live-prefetch cap and concurrent background reads */
} q4_slab_prefetch_stats;

typedef struct {
    uint64_t slots, reserved_total, free_for_cache, metadata_bytes, slab_bytes;
} q4_slab_plan_info;

/* Pressure-adaptive capacity accounting (all zero unless pressure_adapt).
 * Bytes count lo and hi regions together. */
typedef struct {
    size_t capacity_slots, active_slots, live_slots;
    size_t min_pool_capacity, max_slot_bytes;
    uint64_t active_low_bytes, active_high_bytes;
    uint64_t resizes, evicted_slots, relocated_slots, relocated_bytes;
    uint64_t reclaim_passes, reclaim_retries;
    uint64_t reclaimed_bytes;   /* handed to MADV_FREE_REUSABLE and verified returned (cumulative) */
    uint64_t restored_bytes;    /* returned to service with MADV_FREE_REUSE (cumulative) */
    uint64_t pending_bytes;     /* shrunk away, not yet verified returned to the OS */
    uint64_t tail_dirty_bytes;  /* dirty bytes still in the unused tail at the last pass */
} q4_slab_capacity_stats;

typedef struct {
    size_t from_slots, to_slots, evicted, relocated;
    uint64_t relocated_bytes, relocate_ns;
} q4_slab_resize_report;

typedef struct {
    uint64_t bytes;       /* range handed to madvise by this pass */
    uint64_t dirty_bytes; /* dirty bytes left in that range afterwards */
    unsigned attempts;    /* passes since the last shrink, including this one */
    bool verified;        /* dirty within tolerance or every page absent/marked reusable by the OS */
} q4_slab_reclaim_report;

/* Offsets are relative to q4_slab_buffer(), not the on-disk expert blob.
 * A successful acquire owns one CPU pin. Do not copy a live lease or refer
 * to its slot after release/submit. Different leases can pin the same slot. */
typedef struct {
    q4_range blob;
    q4_affine_view gate_up, down;
    q4_slab *_owner;
    const void *_command;
    uint32_t _slot;
} q4_slab_lease;

/* Functions return 0 or a POSIX errno. Budget accepts bytes, or a decimal
 * quantity with B/KB/MB/GB/TB or KiB/MiB/GiB/TiB (floored to whole bytes). */
int q4_slab_parse_budget(const char *text, uint64_t *out, char *error, size_t error_size);
/* Host-only capacity before device and pack-count limits. ENOSPC means no
 * full expert fits after subtracting all reservations and cache overhead. */
int q4_slab_plan(const q4_slab_options *options, uint64_t expert_stride_bytes, q4_slab_plan_info *out);
q4_slab_sizes q4_slab_get_sizes(const q4_slab *slab);

/* A miss starts one asynchronous pread; simultaneous requests for the same
 * (layer, mtp, expert) share it. EAGAIN if every slot is busy and wait_for_slot
 * is false. Do not block for another slot while retaining enough CPU leases
 * to prevent eviction. Use wait() before any CPU access. On read error,
 * wait() returns the read errno (EOF before a full stride is EIO); release
 * the failed lease. A failed slot is reusable once its last pin is released. */
int q4_slab_acquire(q4_slab *slab, uint32_t layer, bool mtp, uint32_t expert,
                    bool wait_for_slot, q4_slab_lease *out);
int q4_slab_wait(const q4_slab_lease *lease, bool wait_for_io);
void q4_slab_release(q4_slab_lease *lease);

/* Quiesce callers first. EBUSY for CPU leases; otherwise drains workers and
 * all submitted GPU uses. The borrowed pack must stay open and immutable
 * until this returns successfully. */
int q4_slab_destroy(q4_slab *slab);

#ifdef __OBJC__
/* Compile slab.m with ARC. Budget covers explicit reservations and cache
 * allocations, not opaque OS/Metal bookkeeping. One shared Metal buffer
 * bounds the capacity by device.maxBufferLength; inspect the actual sizes. */
int q4_slab_create(const packfmt *pack, id<MTLDevice> device,
                   const q4_slab_options *options, q4_slab **out);
id<MTLBuffer> q4_slab_buffer(q4_slab *slab);

/* Use with a fresh, not-yet-enqueued CB on the slab's device and no active
 * encoder. Encode this before consumers of these leases. In nonblocking mode
 * returns EAGAIN while any read is pending. A failed read never publishes
 * readiness; no dependent CB is submitted by the cache on failure. */
int q4_slab_encode_wait(id<MTLCommandBuffer> cb, q4_slab_lease *leases,
                        size_t count, bool wait_for_io);

/* After ending all encoders, append a GPU retirement signal and COMMIT cb.
 * Use only leases prepared for cb and include every slab lease cb reads.
 * Success consumes all leases. EAGAIN if the bounded pool of in-flight pins
 * is full; E2BIG if this submission can never fit. On failure cb is not
 * committed and every lease remains owned by the caller. Prepared leases
 * may be released only if the unsubmitted cb is discarded. The optional
 * event reaches value 1 if GPU execution reaches the retirement marker.
 * The completion handler retires pins even if GPU execution fails before
 * signaling. Use the CB status/error to distinguish failure from success. */
int q4_slab_submit(id<MTLCommandBuffer> cb, q4_slab_lease *leases, size_t count,
                   id<MTLSharedEvent> __autoreleasing *retired);
#endif

#ifdef __cplusplus
}
#endif
#endif
