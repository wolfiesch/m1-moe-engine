/* Writes a small deterministic trace through the engine's writer (src/cache/xtrace.c) and prints its counters as JSON.
 * test_policy_sim.py regenerates the same records in Python, reads the file back, and compares both. */
#include "xtrace.h"
#include <stdio.h>
#include <stdlib.h>

enum { K = 8 };

static void layer_record(q4_xtrace *t, unsigned layer, unsigned n, unsigned turn) {
    uint16_t ids[16 * K];
    q4_cache_trace_note notes[16 * K];
    for (unsigned i = 0; i < n * K; ++i) {
        ids[i] = (uint16_t)((layer * 37 + i * 13 + turn * 5) % 256);
        const unsigned access = (i * 3 + layer) % 5;
        notes[i] = (q4_cache_trace_note){.access = (uint8_t)access};
        if (access == Q4_XTRACE_MISS && i % 2 == 0) {
            notes[i].evicted = 1;
            notes[i].victim_layer = (uint16_t)((layer + i) % 40);
            notes[i].victim_expert = (uint16_t)((i * 7) % 256);
        }
    }
    q4_xtrace_layer(t, layer, n, K, ids, notes);
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    int error = 0;
    q4_xtrace *t = q4_xtrace_open(argv[1],
        "{\"arm\":\"spec\",\"experts_per_layer\":256,\"layers\":40,\"router_k\":8,\"slots\":100}", &error);
    if (!t) { fprintf(stderr, "open failed: %d\n", error); return 1; }
    q4_xtrace_turn(t, 0, 12);
    q4_xtrace_tile(t, 0, 0, 3);
    for (unsigned l = 0; l < 4; ++l) layer_record(t, l, 3, 0);
    q4_xtrace_tile(t, 1, 12, 5);
    for (unsigned l = 0; l < 4; ++l) layer_record(t, l, 5, 0);
    q4_xtrace_resolve(t, 5, 3);
    q4_xtrace_turn(t, 1, 7);
    q4_xtrace_tile(t, 0, 0, 2);
    layer_record(t, 39, 2, 1);
    const q4_xtrace_stats s = q4_xtrace_get_stats(t);
    const int closed = q4_xtrace_close(t);
    printf("{\"raw_bytes\":%llu,\"turns\":%llu,\"tiles\":%llu,\"layer_records\":%llu,\"resolves\":%llu,\"keys\":%llu,"
           "\"hits\":%llu,\"pending\":%llu,\"misses\":%llu,\"promoted\":%llu,\"dups\":%llu,\"evictions\":%llu,"
           "\"error\":%d,\"close\":%d}\n",
           (unsigned long long)s.raw_bytes, (unsigned long long)s.turns, (unsigned long long)s.tiles,
           (unsigned long long)s.layer_records, (unsigned long long)s.resolves, (unsigned long long)s.keys,
           (unsigned long long)s.hits, (unsigned long long)s.pending, (unsigned long long)s.misses,
           (unsigned long long)s.promoted, (unsigned long long)s.dups, (unsigned long long)s.evictions, s.error, closed);
    return closed ? 1 : 0;
}
