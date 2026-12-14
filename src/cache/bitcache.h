#ifndef M1MOE_Q4_BITCACHE_H
#define M1MOE_Q4_BITCACHE_H

#include "slab.h"
#include "xtrace.h"
#include "../../include/q4_bitplanes.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_bitcache q4_bitcache;
typedef struct q4_bitcache_command q4_bitcache_command;

typedef struct {
    q4_slab_options slab;      /* resident_bytes excludes sidecar payload and metadata */
    unsigned commands;        /* simultaneous prediction/snapshot records: 0 selects 4; max 64 */
    bool allow_os_cache;      /* if true, skip F_NOCACHE(1) on lo/hi FDs */
    bool whole_expert_lru;    /* cache one hi record and one lo blob per slot */
    bool per_layer_lru;       /* whole_expert_lru only: equal slot quota per layer instead of one global LRU */
    bool no_app_lru;          /* split only: keep lo ownership only during IO or while pinned */
    size_t inflight_slots;    /* nonzero for no_app_lru; caps slots at tile limit * router K */
} q4_bitcache_options;

typedef struct { uint32_t layer, expert; } q4_bitcache_key;  /* layer is dense sidecar slot */

typedef struct {
    uint32_t layers, experts_per_layer;
    uint64_t hi_bytes, hi_layer_bytes; /* split: full mapped expert spans, including sparse holes; whole-expert: slot-indexed hi bytes, hi_layer_bytes is zero */
    uint64_t command_metadata_bytes;  /* includes layer handles and retained sidecar metadata */
    q4_slab_sizes low;         /* lo-only slot/slab bytes; reserved_bytes includes hi and command metadata */
} q4_bitcache_sizes;

typedef struct {
    uint64_t ready_hits, dedup_pending, queued, backpressure, rejected;
    uint64_t promoted; /* exact requests that moved an unstarted prefetch read ahead; also in dedup_pending */
    uint64_t matches, misses; /* realized routes reported explicitly via count_matches */
    uint64_t reads_completed, read_failures; /* logical expert fills, not individual file reads */
    uint64_t pread_calls, pread_bytes;       /* actual calls/bytes across both planes */
    size_t reads_pending;
    size_t snapshot_ready;
} q4_bitcache_stats;

typedef struct { uint64_t matches, misses; } q4_bitcache_matches;
/* per_layer_lru: the quota is usable slots / layers (at least 1) and follows a pressure resize. A layer at its
 * quota evicts its own least recent idle expert (own); a layer below it takes from layers above theirs
 * (reclaimed); a request that pins every candidate takes the globally least recent idle expert (borrowed).
 * All zero when the policy is off. */
typedef struct { uint64_t quota, own, reclaimed, borrowed; } q4_bitcache_layer_lru;

q4_bitcache_sizes q4_bitcache_get_sizes(const q4_bitcache *cache);
q4_bitcache_layer_lru q4_bitcache_get_layer_lru(q4_bitcache *cache);
const q4bp_info *q4_bitcache_get_format(const q4_bitcache *cache);
int q4_bitcache_layer_slot(const q4_bitcache *cache, uint32_t layer, bool mtp, uint32_t *out);
bool q4_bitcache_has_expert(const q4_bitcache *cache, q4_bitcache_key key);
const q4bp_geometry *q4_bitcache_layer_geometry(const q4_bitcache *cache, uint32_t slot);
size_t q4_bitcache_active_slots_for_layer(const q4_bitcache *cache, uint32_t slot);
uint32_t q4_bitcache_layer_pool(const q4_bitcache *cache, uint32_t slot);
uint32_t q4_bitcache_pool_layers_for_layer(const q4_bitcache *cache, uint32_t slot);

/* EAGAIN when every command record is held, executing, or has attributed IO
 * pending. Each command is single-producer, independent of other commands. */
int q4_bitcache_begin(q4_bitcache *cache, q4_bitcache_command **out);

/* Queue predicted IDs, without waiting on IO or Metal. EAGAIN means at least
 * one request hit backpressure; successful requests and read counters remain
 * visible. Repeated READY/loading keys never enqueue another read. Prediction
 * reads queue behind every exact-recovery read. In no_app_lru, unpinned
 * predictions are dropped as soon as their reads finish. */
int q4_bitcache_prefetch(q4_bitcache_command *command, const q4_bitcache_key *keys, size_t count);
q4_bitcache_stats q4_bitcache_get_stats(q4_bitcache_command *command);
/* Wait for only the IO this record enqueued, and report its first failure.
 * A dedup request owned by another record is not charged or waited here;
 * freeze_exact can wait for a specific key regardless of read ownership. */
int q4_bitcache_wait_reads(q4_bitcache_command *command);

/* Nonblocking sample of the first terminal worker read/integrity errno; 0
 * until published, EINVAL for NULL. Persists for the cache lifetime, even
 * after command release or reuse. Request backpressure and lookup failures
 * are not latched. This does not wait for or fence pending reads. */
int q4_bitcache_io_error(const q4_bitcache *cache);

/* Whole-expert (whole_expert_lru) lookahead prefetch. Reads go to the background
 * lane, are never pinned or attributed to a command record, and cannot delay
 * exact requests: at most bg_cap workers (clamped below the worker count) take
 * background reads and urgent reads always dispatch first. Residency changes only;
 * a prefetched expert is used only when an exact request names it. A prefetch
 * may evict only experts not touched since begin_forward, and at most max_live
 * prefetched slots stay unconsumed. configure enables the policy (EINVAL unless
 * whole_expert_lru); until then prefetch_whole is a no-op. */
int q4_bitcache_prefetch_configure(q4_bitcache *cache, uint64_t max_live, unsigned bg_cap);
/* Start a new forward: still-unconsumed prefetched experts are counted wasted
 * and stop being eligible for consumption accounting. */
void q4_bitcache_prefetch_begin_forward(q4_bitcache *cache);
/* Never blocks on IO. Counts are in the cache-wide prefetch stats. `protect`
 * names the experts the current forward is about to request: when present they
 * are exempt from eviction by this prefetch (they are not pinned yet). */
int q4_bitcache_prefetch_whole(q4_bitcache *cache, const q4_bitcache_key *keys, size_t count,
                               const q4_bitcache_key *protect, size_t protect_count);
q4_slab_prefetch_stats q4_bitcache_get_prefetch_stats(const q4_bitcache *cache);
/* Zero the counters (not the live gauge) so a run can report its own totals. */
void q4_bitcache_prefetch_clear_stats(q4_bitcache *cache);
/* Pressure-adaptive capacity (q4_bitcache_options.pressure_adapt, whole-expert
 * slots only). resize sets the number of usable slots between 1 and the
 * opened capacity. It must be called from the thread that issues requests and
 * submits commands, with no held command that is frozen but not yet submitted
 * (EBUSY, nothing changed). It waits for all reads and submitted GPU work to
 * finish, then evicts least recently used slots above the target, compacts
 * survivors below it, and rebinds the Metal buffers: re-fetch lo/hi buffers
 * afterwards. EBUSY if a slot is pinned or loading. reclaim hands unused
 * pages back to the OS when a pass is due (wait: until verified or abandoned)
 * and returns whether a pass ran. Neither changes what any lookup returns for
 * resident slots, only which experts stay resident. */
int q4_bitcache_resize(q4_bitcache *cache, size_t target_slots, q4_slab_resize_report *report);
/* Optional first phase for growth. Keep using the old capacity while this
 * returns EINPROGRESS; poll with the same target, then resize to publish.
 * Cancel before changing targets or abandoning a refused publication. */
int q4_bitcache_prepare_growth(q4_bitcache *cache, size_t target_slots, bool wait);
void q4_bitcache_cancel_growth(q4_bitcache *cache);
bool q4_bitcache_reclaim(q4_bitcache *cache, bool wait, q4_slab_reclaim_report *report);
void q4_bitcache_capacity_stats(q4_bitcache *cache, q4_slab_capacity_stats *out);

/* Recovery only: wait for all expert reads to become terminal, including reads
 * whose originating records were released. Quiesce request producers first
 * so the drain is bounded by the slab capacity. Does not wait on GPU or
 * release pins. Returns the latched IO errno, or EINVAL for NULL. */
int q4_bitcache_wait_io_idle(q4_bitcache *cache);

/* Diagnostic only: drain committed reads and copy every READY key in
 * retention order (Main queue MRU-first, then Small queue newest-first) as
 * dense layer*experts_per_layer+expert keys.
 * Allocate capacity >= low.slots; issue no concurrent requests. No touches. */
int q4_bitcache_copy_ready_lru(q4_bitcache *cache, uint32_t *keys, size_t capacity, size_t *count);

/* Freeze one immutable global [layer][expert] uint32_t table; UINT32_MAX
 * means not READY (or outside this interval). Pins every published slot.
 * No subsequent reads can change the table until the command is released
 * and GPU work is terminal. Does not wait for a GPU or for prefetch IO. */
int q4_bitcache_freeze(q4_bitcache_command *command, uint32_t first_layer, uint32_t layer_count);
/* Extend an already-frozen command with all READY slots in [first_layer, first_layer+layer_count)
 * that are not yet published in this command's table. Used by speculative indirect-gated recovery
 * after sealing a miss layer so the resume CB can immediately run downstream layers speculatively. */
int q4_bitcache_freeze_additional(q4_bitcache_command *command, uint32_t first_layer, uint32_t layer_count);

/* Exact recovery: resolve and pin just these IDs, waiting for successful IO.
 * Misses queue ahead of prediction reads, and a prediction read of one of
 * these IDs that no worker has started moves ahead with them; its IO stays
 * charged to the record that queued it. No eviction waits while holding
 * pins: EAGAIN if the exact set does not fit currently, or E2BIG if its
 * distinct IDs exceed the slab's capacity. Any pins added by an
 * unsuccessful call are released. */
int q4_bitcache_freeze_exact(q4_bitcache_command *command, const q4_bitcache_key *keys, size_t count);

/* As freeze_exact, and fills notes[count] (one per key, request order) with what the cache did for each key. The
 * notes only describe decisions already taken; the cache state and timing are those of freeze_exact. */
int q4_bitcache_freeze_exact_traced(q4_bitcache_command *command, const q4_bitcache_key *keys, size_t count,
                                    q4_cache_trace_note *notes);

/* Split two-phase exact fetch for double-buffered streaming prefill:
 * enqueue_exact pins and enqueues urgent reads for keys[0..count-1] without
 * waiting on IO or freezing the command. When promote is non-NULL, entries
 * with promote[i] == false mark their slot to demote to its queue's tail when
 * unpinned so low-frequency prefill experts do not evict earlier layers' hot
 * experts. seal_enqueued waits for all pinned slots to reach READY and freezes
 * the command for encode_wait/submit. On failure either call releases pins. */
int q4_bitcache_enqueue_exact(q4_bitcache_command *command, const q4_bitcache_key *keys,
                              const bool *promote, size_t count);
int q4_bitcache_seal_enqueued(q4_bitcache_command *command);

/* Read-ahead for the next streaming-prefill layer. enqueue_ahead pins what is resident and starts background
 * reads for the rest of keys[0..count-1], without waiting on IO, and without ever costing a demand request a
 * slot: it takes only free slots and idle slots already marked cold (demoted after use), never evicts a hot slot,
 * never waits, and starts nothing unless all its misses fit with `reserve` free or evictable slots still left
 * over for demand requests and a quarter of the command records are idle (a released read-ahead keeps its
 * record until its reads finish). Otherwise it returns EAGAIN with no pins left behind. A read-ahead earns no use
 * credit and does not refresh the recency of resident keys: a key's first demand request after the fill is still
 * its admission, and a demand request that arrives while a fill is queued moves it to the urgent lane. A
 * read-ahead fill that fails is not a cache error: it is dropped when released, and a demand request for the
 * same key reads it again and reports the outcome. The command is never sealed. release_ahead unpins; keys with
 * promote[i] false whose only pin is this command demote to their queue's tail (cold) when unpinned. Both
 * release pins on failure (enqueue_ahead) or on return (release_ahead), as release does. */
int q4_bitcache_enqueue_ahead(q4_bitcache_command *command, const q4_bitcache_key *keys, size_t count,
                              size_t reserve);
void q4_bitcache_release_ahead(q4_bitcache_command *command, const q4_bitcache_key *keys, const bool *promote,
                               size_t count);
/* Call before the read-aheads of a prefill that will read every expert of every layer: the experts left idle by
 * earlier requests become cold, so read-aheads may replace them, oldest first. An expert a demand request uses
 * afterwards is hot again. Without it a cache filled by earlier requests has no cold slot and every read-ahead
 * returns EAGAIN. Demand eviction order is unchanged. */
void q4_bitcache_cool_idle(q4_bitcache *cache);

/* Record externally known/returned routed IDs against this frozen command.
 * Repeat IDs count as individual routes; a match touches a still-resident
 * key's cache position. Report each realized route once. */
int q4_bitcache_count_matches(q4_bitcache_command *command, const q4_bitcache_key *keys,
                              size_t count, q4_bitcache_matches *out);

/* Release the CPU command handle. An encoded but unsubmitted CB must be
 * discarded first. In-flight Metal/IO may continue to hold the record. */
void q4_bitcache_release(q4_bitcache_command *command);
void q4_bitcache_wait_retired(q4_bitcache_command *command);
int q4_bitcache_destroy(q4_bitcache *cache); /* quiesce callers; EBUSY if CPU holds a record */

#ifdef __OBJC__
/* Split mode (default): high planes are mapped read-only, one Metal buffer per
 * sidecar layer. Open validates the manifest and headers but does not scan high
 * payloads; use q4bp_verify_expert for explicit payload verification. The
 * sidecar files must remain unmodified while in use. The low slab still reads
 * and verifies one contiguous expert stride asynchronously. Missing low planes
 * require guarded exact recovery by default.
 * Whole-expert mode (options->whole_expert_lru): each slab slot holds the
 * expert's hi record and lo blob; both are read and CRC-verified before
 * publication, and the hi plane is addressed by slot via q4_bitcache_hi_buffer.
 * There is no approximation policy here.
 * base_directory is required for the sidecar reader's exact base binding. */
int q4_bitcache_open(const char *base_directory, const char *sidecar_directory, id<MTLDevice> device,
                     const q4_bitcache_options *options, q4_bitcache **out);
/* Dense sidecar slot, not model layer ID. Byte 0 is expert 0; absent
 * experts in sparse layers are holes, not usable weights. Returns nil for
 * a null cache, whole-expert mode, or an out-of-range slot. Do not write to this buffer. */
id<MTLBuffer> q4_bitcache_hi_layer_buffer(q4_bitcache *cache, uint32_t slot);
/* Whole-expert mode only: the slab's slot-indexed hi buffer (slot s at s * hi_stride). nil in split mode
 * or when a multi-pool hybrid split requires per-layer buffer selection. */
id<MTLBuffer> q4_bitcache_hi_buffer(q4_bitcache *cache);
id<MTLBuffer> q4_bitcache_lo_buffer(q4_bitcache *cache);
/* Per-layer slot-indexed buffers (work for both uniform splits and multi-pool wire v4 hybrid splits). */
id<MTLBuffer> q4_bitcache_hi_buffer_for_layer(q4_bitcache *cache, uint32_t slot);
id<MTLBuffer> q4_bitcache_lo_buffer_for_layer(q4_bitcache *cache, uint32_t slot);
id<MTLBuffer> q4_bitcache_ready_buffer(q4_bitcache_command *command);

/* The first function encodes the CPU readiness fence before any consumer.
 * Submit appends a GPU retirement signal and commits after all consumers.
 * Pins release at terminal status even if the retirement marker is not hit.
 * The caller must release its CPU handle independently of commit success. */
int q4_bitcache_encode_wait(id<MTLCommandBuffer> cb, q4_bitcache_command *command);
int q4_bitcache_submit(id<MTLCommandBuffer> cb, q4_bitcache_command *command,
                        id<MTLSharedEvent> __autoreleasing *retired);
/* Optional completion runs after GPU retirement and pin cleanup. No callback
 * on submit failure. The CPU handle is still owned by the caller. */
int q4_bitcache_submit_notifying(id<MTLCommandBuffer> cb, q4_bitcache_command *command,
                                 id<MTLSharedEvent> __autoreleasing *retired, void (^done)(void));
#endif

#ifdef __cplusplus
}
#endif
#endif
