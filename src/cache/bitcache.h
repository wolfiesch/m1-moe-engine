#ifndef M1MOE_Q4_BITCACHE_H
#define M1MOE_Q4_BITCACHE_H

#include "slab.h"
#include "../../include/q4_bitplanes.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_bitcache q4_bitcache;
typedef struct q4_bitcache_command q4_bitcache_command;

typedef struct {
    q4_slab_options slab;      /* resident_bytes excludes the separately charged hi sidecar */
    unsigned commands;        /* simultaneous prediction/snapshot records: 0 selects 4; max 64 */
} q4_bitcache_options;

typedef struct { uint32_t layer, expert; } q4_bitcache_key;  /* layer is dense sidecar slot */

typedef struct {
    uint32_t layers, experts_per_layer;
    uint64_t hi_bytes, hi_layer_bytes; /* full mapped expert spans, including sparse holes */
    uint64_t command_metadata_bytes;  /* also includes layer handles and retained sidecar metadata */
    q4_slab_sizes low;         /* reserved_bytes includes hi and command_metadata_bytes */
} q4_bitcache_sizes;

typedef struct {
    uint64_t ready_hits, dedup_pending, queued, backpressure, rejected;
    uint64_t matches, misses; /* realized routes reported explicitly via count_matches */
    uint64_t reads_completed, read_failures, pread_calls, pread_bytes;
    size_t reads_pending;
    size_t snapshot_ready;
} q4_bitcache_stats;

typedef struct { uint64_t matches, misses; } q4_bitcache_matches;

q4_bitcache_sizes q4_bitcache_get_sizes(const q4_bitcache *cache);
const q4bp_info *q4_bitcache_get_format(const q4_bitcache *cache);
int q4_bitcache_layer_slot(const q4_bitcache *cache, uint32_t layer, bool mtp, uint32_t *out);
bool q4_bitcache_has_expert(const q4_bitcache *cache, q4_bitcache_key key);

/* EAGAIN when every command record is held, executing, or has attributed IO
 * pending. Each command is single-producer, independent of other commands. */
int q4_bitcache_begin(q4_bitcache *cache, q4_bitcache_command **out);

/* Queue predicted IDs, without waiting on IO or Metal. EAGAIN means at least
 * one request hit backpressure; successful requests and read counters remain
 * visible. Repeated READY/loading keys never enqueue another read. */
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

/* Recovery only: wait for all low reads to become terminal, including reads
 * whose originating records were released. Quiesce request producers first
 * so the drain is bounded by the slab capacity. Does not wait on GPU or
 * release pins. Returns the latched IO errno, or EINVAL for NULL. */
int q4_bitcache_wait_io_idle(q4_bitcache *cache);

/* Diagnostic only: drain committed reads and copy the complete READY LRU
 * in MRU-first order as dense layer*experts_per_layer+expert keys.
 * Allocate capacity >= low.slots; issue no concurrent requests. No touches. */
int q4_bitcache_copy_ready_lru(q4_bitcache *cache, uint32_t *keys, size_t capacity, size_t *count);

/* Freeze one immutable global [layer][expert] uint32_t table; UINT32_MAX
 * means not READY (or outside this interval). Pins every published slot.
 * No subsequent reads can change the table until the command is released
 * and GPU work is terminal. Does not wait for a GPU or for prefetch IO. */
int q4_bitcache_freeze(q4_bitcache_command *command, uint32_t first_layer, uint32_t layer_count);

/* Exact recovery: resolve and pin just these IDs, waiting for successful IO.
 * No eviction waits while holding pins: EAGAIN if the exact set does not fit
 * currently, or E2BIG if its distinct IDs exceed the slab's capacity. Any
 * pins added by an unsuccessful call are released. */
int q4_bitcache_freeze_exact(q4_bitcache_command *command, const q4_bitcache_key *keys, size_t count);

/* Record externally known/returned routed IDs against this frozen command.
 * Repeat IDs count as individual routes; a match touches a still-resident
 * key's LRU position. Report each realized route once. */
int q4_bitcache_count_matches(q4_bitcache_command *command, const q4_bitcache_key *keys,
                              size_t count, q4_bitcache_matches *out);

/* Release the CPU command handle. An encoded but unsubmitted CB must be
 * discarded first. In-flight Metal/IO may continue to hold the record. */
void q4_bitcache_release(q4_bitcache_command *command);
int q4_bitcache_destroy(q4_bitcache *cache); /* quiesce callers; EBUSY if CPU holds a record */

#ifdef __OBJC__
/* High planes are mapped read-only, one Metal buffer per sidecar layer.
 * Open validates the manifest and headers but does not scan high payloads;
 * use q4bp_verify_expert for explicit payload verification. The sidecar files
 * must remain unmodified while in use. The low slab still reads and verifies
 * one contiguous expert stride asynchronously. Missing low planes require
 * guarded exact recovery by default. Base directory is required for binding. */
int q4_bitcache_open(const char *base_directory, const char *sidecar_directory, id<MTLDevice> device,
                     const q4_bitcache_options *options, q4_bitcache **out);
/* Dense sidecar slot, not model layer ID. Byte 0 is expert 0; absent
 * experts in sparse layers are holes, not usable weights. Returns nil for
 * a null cache or an out-of-range slot. Do not write to this buffer. */
id<MTLBuffer> q4_bitcache_hi_layer_buffer(q4_bitcache *cache, uint32_t slot);
id<MTLBuffer> q4_bitcache_lo_buffer(q4_bitcache *cache);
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
