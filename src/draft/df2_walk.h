#ifndef M1MOE_DRAFT_DF2_WALK_H
#define M1MOE_DRAFT_DF2_WALK_H
/* Greedy predecessor walk of the DFlash2 selector. Plain C so a host test needs no Metal device.
 *
 * scores [rows][16][16] (proposal, predecessor, candidate), candIds [rows][16]. Row 0 takes the first
 * maximum of scores[0][0][:], row i the first maximum of scores[i][walk[i-1]][:]. Writes walk[i] = chosen
 * candidate index and walk[8 + i] = its token id for i < rows (rows <= 7); entries between are untouched.
 * A comparison with NaN is false, so a NaN never beats the current best and an all-NaN row picks 0. */
#include <stddef.h>
#include <stdint.h>

enum { DF2_WALK_TOP = 16 };

static inline void q4_dflash2_greedy_walk(const float *scores, const uint32_t *candIds, uint32_t rows, uint32_t *walk) {
    uint32_t prev = 0;
    for (uint32_t i = 0; i < rows; ++i) {
        const float *s = scores + ((size_t)i * DF2_WALK_TOP + (i ? prev : 0)) * DF2_WALK_TOP;
        uint32_t best = 0;
        for (uint32_t c = 1; c < DF2_WALK_TOP; ++c)
            if (s[c] > s[best]) best = c;
        walk[i] = best;
        walk[8 + i] = candIds[(size_t)i * DF2_WALK_TOP + best];
        prev = best;
    }
}

#endif
