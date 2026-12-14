#ifndef Q4_RUNTIME_STREAM_SELECTIVE_H
#define Q4_RUNTIME_STREAM_SELECTIVE_H

/* Selective read-ahead for a streaming prefill layer. Once a layer's routes are planned into batches, the experts
 * its later batches name are read ahead, in consumption order, while its earlier batches are read and run. A window
 * is a run of whole batches; one read-ahead command covers one window. Windows start at the first batch no request
 * has named yet, so a demand batch already queued is never read ahead again. A refused window is halved until it
 * fits or is a single refused batch; the rest waits for the next fill, after another batch has retired.
 *
 * Read-aheads change only when reads start: every batch still pins, seals and reads its experts through its own
 * demand request. The caller releases the windows only after every batch that names their keys has retired. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "../cache/bitcache.h"

enum {
    /* Read-ahead commands one layer holds. The cache admits a read-ahead only while a quarter of its records are
     * idle, and a released read-ahead keeps its record until its reads finish. */
    StreamSelectiveMaxWindows = 8,
    /* Distinct experts one window may name: one layer's experts. */
    StreamSelectiveMaxKeys = 256,
};

typedef struct {
    q4_bitcache_command *window[StreamSelectiveMaxWindows];
    uint32_t windows; /* commands held */
    uint32_t next;    /* first batch no request names yet */
    uint32_t batches; /* batches in the layer */
} stream_selective;

/* The keys of one batch, in consumption order. */
typedef uint32_t (*stream_selective_batch_fn)(const void *plan, uint32_t batch, const q4_bitcache_key **keys);
/* Starts one read-ahead of keys[0..count-1] that leaves `reserve` slots for demand requests; NULL when refused. */
typedef q4_bitcache_command *(*stream_selective_issue_fn)(void *ctx, const q4_bitcache_key *keys, size_t count,
                                                          size_t reserve);
typedef void (*stream_selective_release_fn)(void *ctx, q4_bitcache_command *command);

/* A new layer of `batches` batches whose first `demanded` batches have demand requests. Call with no window held. */
static inline void stream_selective_begin(stream_selective *s, uint32_t batches, uint32_t demanded) {
    s->windows = 0;
    s->batches = batches;
    s->next = demanded < batches ? demanded : batches;
}

/* The first `demanded` batches now have demand requests. */
static inline void stream_selective_advance(stream_selective *s, uint32_t demanded) {
    if (demanded > s->next) s->next = demanded < s->batches ? demanded : s->batches;
}

/* Distinct keys of batches [first, *end) into out, in order; an expert split over neighbouring pieces is named
 * once. *end shrinks to the batches that fit StreamSelectiveMaxKeys. */
static inline size_t stream_selective_gather(const void *plan, stream_selective_batch_fn batchKeys, uint32_t first,
                                             uint32_t *end, q4_bitcache_key *out) {
    size_t n = 0;
    for (uint32_t b = first; b < *end; ++b) {
        const q4_bitcache_key *keys = NULL;
        const uint32_t count = batchKeys(plan, b, &keys);
        size_t added = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const q4_bitcache_key k = keys[i];
            const q4_bitcache_key *last = n + added ? &out[n + added - 1] : NULL;
            if (last && last->layer == k.layer && last->expert == k.expert) continue;
            if (n + added == StreamSelectiveMaxKeys) { *end = b; return n; }
            out[n + added++] = k;
        }
        n += added;
    }
    return n;
}

/* Issues windows from the first unnamed batch until every batch is named, the window limit is reached, or a single
 * batch is refused. Returns the windows issued. */
static inline uint32_t stream_selective_fill(stream_selective *s, const void *plan, stream_selective_batch_fn batchKeys,
                                             stream_selective_issue_fn issue, void *ctx, size_t reserve) {
    uint32_t issued = 0;
    q4_bitcache_key keys[StreamSelectiveMaxKeys];
    while (s->next < s->batches && s->windows < StreamSelectiveMaxWindows) {
        uint32_t end = s->batches;
        size_t count = stream_selective_gather(plan, batchKeys, s->next, &end, keys);
        q4_bitcache_command *command = NULL;
        while (end > s->next && count) {
            command = issue(ctx, keys, count, reserve);
            if (command) break;
            end = s->next + (end - s->next) / 2;
            count = stream_selective_gather(plan, batchKeys, s->next, &end, keys);
        }
        if (!command) break;
        s->window[s->windows++] = command;
        s->next = end;
        ++issued;
    }
    return issued;
}

/* Releases every window held. */
static inline void stream_selective_release(stream_selective *s, stream_selective_release_fn release, void *ctx) {
    for (uint32_t w = 0; w < s->windows; ++w) release(ctx, s->window[w]);
    s->windows = 0;
}

#endif
