#ifndef M1MOE_XTRACE_H
#define M1MOE_XTRACE_H

/* Expert-access trace for cache-policy studies (opt-in, default off).
 *
 * One gzip stream per process. Everything is little-endian:
 *   magic "M1XTRC01" | u32 header_len | header JSON | records...
 *   0x01 TURN    u32 turn, u32 prompt_tokens
 *   0x02 TILE    u8 kind (0 append, 1 verify), u16 n, u32 cursor, u32 seq
 *   0x03 LAYER   u8 layer, u16 n, u16 ids[n*K], u8 flags[n*K], u16 nvict, {u16 layer, u16 expert}[nvict]
 *   0x04 RESOLVE u16 pending, u16 keep
 * LAYER ids are the routed experts in request order (token-major, then rank): the exact key order the cache saw.
 * flags = access | evicted << 3; access is a Q4_XTRACE_* value. Victims list the key each evicting miss displaced, in
 * request order. TILE precedes the 40 LAYER records of that tile; cursor is the committed sequence length at the tile.
 * The writer is single-threaded and runs on the decoder thread. It never reads cache state; it only formats the
 * notes the cache filled in. */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    Q4_XTRACE_HIT = 0,      /* resident and ready */
    Q4_XTRACE_PENDING,      /* resident, read still in flight */
    Q4_XTRACE_MISS,         /* queued a read (fill) */
    Q4_XTRACE_PROMOTED,     /* in-flight background read overtaken by an urgent request */
    Q4_XTRACE_DUP           /* repeated key inside one request, skipped by the cache */
};

/* Filled by q4_bitcache_freeze_exact_traced, one per requested key. */
typedef struct {
    uint8_t access;         /* Q4_XTRACE_* */
    uint8_t evicted;        /* the miss displaced a resident key (otherwise it took a free slot) */
    uint16_t victim_layer, victim_expert;
} q4_cache_trace_note;

typedef struct {
    uint64_t raw_bytes;     /* uncompressed bytes handed to the gzip stream, including the header */
    uint64_t turns, tiles, layer_records, resolves;
    uint64_t keys, hits, pending, misses, promoted, dups, evictions;
    int error;              /* first write error as errno, else 0 */
} q4_xtrace_stats;

typedef struct q4_xtrace q4_xtrace;

/* header_json is stored verbatim. NULL with *error set on failure. */
q4_xtrace *q4_xtrace_open(const char *path, const char *header_json, int *error);
void q4_xtrace_turn(q4_xtrace *t, uint32_t turn, uint32_t prompt_tokens);
void q4_xtrace_tile(q4_xtrace *t, uint32_t verify, uint32_t cursor, uint32_t n);
void q4_xtrace_layer(q4_xtrace *t, uint32_t layer, uint32_t n, uint32_t router_k, const uint16_t *ids,
                     const q4_cache_trace_note *notes);
void q4_xtrace_resolve(q4_xtrace *t, uint32_t pending, uint32_t keep);
q4_xtrace_stats q4_xtrace_get_stats(const q4_xtrace *t);
/* Flushes and frees; returns the first error (errno) or 0. */
int q4_xtrace_close(q4_xtrace *t);

#ifdef __cplusplus
}
#endif
#endif
