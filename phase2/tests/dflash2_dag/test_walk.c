/* q4_dflash2_greedy_walk against the definition: first maximum, NaN never wins, predecessor chaining. */
#include "df2_walk.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int failures;
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            ++failures;                                                                   \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
        }                                                                                 \
    } while (0)

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(uint32_t n) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint32_t)((rng >> 11) % n);
}

/* Independent restatement: a leading NaN pins candidate 0 (nothing compares greater than it); otherwise the
 * first candidate holding the largest non-NaN value. */
static uint32_t first_max(const float *s) {
    if (isnan(s[0])) return 0;
    float m = s[0];
    for (uint32_t c = 1; c < DF2_WALK_TOP; ++c)
        if (!isnan(s[c]) && s[c] > m) m = s[c];
    for (uint32_t c = 0; c < DF2_WALK_TOP; ++c)
        if (!isnan(s[c]) && s[c] == m) return c;
    return 0;
}

int main(void) {
    enum { R = 7 };
    float scores[R * DF2_WALK_TOP * DF2_WALK_TOP];
    uint32_t ids[R * DF2_WALK_TOP], walk[16], marker[16];

    /* All-equal scores: ties resolve to the lowest candidate, at every row. */
    for (size_t i = 0; i < sizeof scores / sizeof *scores; ++i) scores[i] = 1.5f;
    for (uint32_t i = 0; i < R * DF2_WALK_TOP; ++i) ids[i] = 1000 + i;
    memset(walk, 0xAB, sizeof walk); memcpy(marker, walk, sizeof marker);
    q4_dflash2_greedy_walk(scores, ids, R, walk);
    for (uint32_t i = 0; i < R; ++i) {
        CHECK(walk[i] == 0);
        CHECK(walk[8 + i] == 1000 + i * DF2_WALK_TOP);
    }
    CHECK(walk[7] == marker[7] && walk[15] == marker[15]); /* entries past rows are untouched */

    /* Predecessor chaining: row i reads the row of the previous pick, and only row 0 ignores it. */
    for (size_t i = 0; i < sizeof scores / sizeof *scores; ++i) scores[i] = -1.0f;
    scores[(0 * DF2_WALK_TOP + 0) * DF2_WALK_TOP + 5] = 2.0f;   /* row 0 pred 0 -> 5 */
    scores[(0 * DF2_WALK_TOP + 3) * DF2_WALK_TOP + 9] = 99.0f;  /* row 0 pred 3 is never read */
    scores[(1 * DF2_WALK_TOP + 5) * DF2_WALK_TOP + 12] = 2.0f;  /* row 1 pred 5 -> 12 */
    scores[(1 * DF2_WALK_TOP + 0) * DF2_WALK_TOP + 1] = 99.0f;
    scores[(2 * DF2_WALK_TOP + 12) * DF2_WALK_TOP + 15] = 0.0f; /* row 2 pred 12 -> 15 */
    q4_dflash2_greedy_walk(scores, ids, 3, walk);
    CHECK(walk[0] == 5 && walk[1] == 12 && walk[2] == 15);
    CHECK(walk[8] == ids[5] && walk[9] == ids[DF2_WALK_TOP + 12] && walk[10] == ids[2 * DF2_WALK_TOP + 15]);

    /* NaN: a NaN after candidate 0 never wins and never blocks; a NaN at candidate 0 keeps it (nothing compares greater). */
    for (size_t i = 0; i < sizeof scores / sizeof *scores; ++i) scores[i] = 0.0f;
    scores[0] = 1.0f; scores[1] = NAN; scores[2] = 5.0f; scores[3] = NAN; scores[4] = 7.0f;
    q4_dflash2_greedy_walk(scores, ids, 1, walk);
    CHECK(walk[0] == 4);
    scores[0] = NAN;
    q4_dflash2_greedy_walk(scores, ids, 1, walk);
    CHECK(walk[0] == 0 && walk[8] == ids[0]);
    for (uint32_t c = 0; c < DF2_WALK_TOP; ++c) scores[c] = NAN;
    q4_dflash2_greedy_walk(scores, ids, 1, walk);
    CHECK(walk[0] == 0 && walk[8] == ids[0]);
    for (uint32_t c = 0; c < DF2_WALK_TOP; ++c) scores[c] = c == 4 ? INFINITY : (c == 6 ? INFINITY : -INFINITY);
    q4_dflash2_greedy_walk(scores, ids, 1, walk);
    CHECK(walk[0] == 4); /* tie at +inf: first wins */

    /* Random rows with deliberate ties and NaNs against the independent restatement. */
    for (int iter = 0; iter < 20000; ++iter) {
        for (size_t i = 0; i < sizeof scores / sizeof *scores; ++i) {
            const uint32_t k = rnd(10);
            scores[i] = k == 0 ? NAN : (k == 1 ? -INFINITY : (float)(int)rnd(5));
        }
        for (uint32_t i = 0; i < R * DF2_WALK_TOP; ++i) ids[i] = rnd(248320);
        const uint32_t rows = 1 + rnd(R);
        q4_dflash2_greedy_walk(scores, ids, rows, walk);
        uint32_t prev = 0;
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t b = first_max(scores + ((size_t)i * DF2_WALK_TOP + (i ? prev : 0)) * DF2_WALK_TOP);
            CHECK(walk[i] == b && walk[8 + i] == ids[i * DF2_WALK_TOP + b]);
            prev = b;
        }
    }
    if (failures) return 1;
    printf("test_walk: ok\n");
    return 0;
}
