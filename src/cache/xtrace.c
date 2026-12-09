#include "xtrace.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

enum { BUFFER_BYTES = 1 << 17, REC_TURN = 1, REC_TILE = 2, REC_LAYER = 3, REC_RESOLVE = 4 };

struct q4_xtrace {
    gzFile gz;
    size_t len;
    q4_xtrace_stats stats;
    uint32_t seq;
    uint8_t buffer[BUFFER_BYTES];
};

static void flush(q4_xtrace *t) {
    if (t->len && !t->stats.error && gzwrite(t->gz, t->buffer, (unsigned)t->len) != (int)t->len) t->stats.error = EIO;
    t->len = 0;
}

/* Space for one record; NULL after an error or when the record cannot fit the staging buffer. */
static uint8_t *reserve(q4_xtrace *t, size_t bytes) {
    if (!t || t->stats.error) return NULL;
    if (bytes > BUFFER_BYTES) { t->stats.error = EOVERFLOW; return NULL; }
    if (t->len + bytes > BUFFER_BYTES) flush(t);
    return t->buffer + t->len;
}

static uint8_t *put16(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); return p + 2; }
static uint8_t *put32(uint8_t *p, uint32_t v) { return put16(put16(p, v), v >> 16); }

static void commit(q4_xtrace *t, uint8_t *end) {
    const size_t bytes = (size_t)(end - (t->buffer + t->len));
    t->len += bytes;
    t->stats.raw_bytes += bytes;
}

q4_xtrace *q4_xtrace_open(const char *path, const char *header_json, int *error) {
    int ignored;
    if (!error) error = &ignored;
    *error = 0;
    const size_t hlen = header_json ? strlen(header_json) : 0;
    if (!path || 12 + hlen > BUFFER_BYTES) { *error = EINVAL; return NULL; }
    q4_xtrace *t = calloc(1, sizeof *t);
    if (!t) { *error = ENOMEM; return NULL; }
    t->gz = gzopen(path, "wb1");
    if (!t->gz) { *error = errno ? errno : EIO; free(t); return NULL; }
    gzbuffer(t->gz, 1 << 18);
    uint8_t *p = t->buffer;
    memcpy(p, "M1XTRC01", 8);
    p = put32(p + 8, (uint32_t)hlen);
    if (hlen) { memcpy(p, header_json, hlen); p += hlen; }
    t->len = (size_t)(p - t->buffer);
    t->stats.raw_bytes = t->len;
    return t;
}

void q4_xtrace_turn(q4_xtrace *t, uint32_t turn, uint32_t prompt_tokens) {
    uint8_t *p = reserve(t, 9);
    if (!p) return;
    uint8_t *q = p;
    *q++ = REC_TURN;
    q = put32(q, turn);
    q = put32(q, prompt_tokens);
    commit(t, q);
    ++t->stats.turns;
    /* A killed run still leaves every finished turn readable. */
    flush(t);
    if (!t->stats.error && gzflush(t->gz, Z_SYNC_FLUSH) != Z_OK) t->stats.error = EIO;
}

void q4_xtrace_tile(q4_xtrace *t, uint32_t verify, uint32_t cursor, uint32_t n) {
    uint8_t *p = reserve(t, 12);
    if (!p) return;
    uint8_t *q = p;
    *q++ = REC_TILE;
    *q++ = verify ? 1 : 0;
    q = put16(q, n);
    q = put32(q, cursor);
    q = put32(q, t->seq++);
    commit(t, q);
    ++t->stats.tiles;
}

void q4_xtrace_layer(q4_xtrace *t, uint32_t layer, uint32_t n, uint32_t router_k, const uint16_t *ids,
                     const q4_cache_trace_note *notes) {
    const size_t keys = (size_t)n * router_k;
    uint32_t victims = 0;
    for (size_t i = 0; t && i < keys; ++i) victims += notes[i].evicted;
    uint8_t *p = reserve(t, 4 + keys * 3 + 2 + (size_t)victims * 4);
    if (!p) return;
    uint8_t *q = p;
    *q++ = REC_LAYER;
    *q++ = (uint8_t)layer;
    q = put16(q, n);
    for (size_t i = 0; i < keys; ++i) q = put16(q, ids[i]);
    for (size_t i = 0; i < keys; ++i) {
        const q4_cache_trace_note *note = &notes[i];
        *q++ = (uint8_t)(note->access | (note->evicted ? 8 : 0));
        switch (note->access) {
            case Q4_XTRACE_HIT: ++t->stats.hits; break;
            case Q4_XTRACE_PENDING: ++t->stats.pending; break;
            case Q4_XTRACE_MISS: ++t->stats.misses; break;
            case Q4_XTRACE_PROMOTED: ++t->stats.promoted; break;
            default: ++t->stats.dups; break;
        }
    }
    q = put16(q, victims);
    for (size_t i = 0; i < keys; ++i)
        if (notes[i].evicted) { q = put16(q, notes[i].victim_layer); q = put16(q, notes[i].victim_expert); }
    commit(t, q);
    ++t->stats.layer_records;
    t->stats.keys += keys;
    t->stats.evictions += victims;
}

void q4_xtrace_resolve(q4_xtrace *t, uint32_t pending, uint32_t keep) {
    uint8_t *p = reserve(t, 5);
    if (!p) return;
    uint8_t *q = p;
    *q++ = REC_RESOLVE;
    q = put16(q, pending);
    q = put16(q, keep);
    commit(t, q);
    ++t->stats.resolves;
}

q4_xtrace_stats q4_xtrace_get_stats(const q4_xtrace *t) {
    return t ? t->stats : (q4_xtrace_stats){0};
}

int q4_xtrace_close(q4_xtrace *t) {
    if (!t) return 0;
    flush(t);
    int error = t->stats.error;
    if (gzclose(t->gz) != Z_OK && !error) error = EIO;
    free(t);
    return error;
}
