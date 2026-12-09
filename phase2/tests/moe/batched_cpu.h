#ifndef M1MOE_TEST_BATCHED_CPU_H
#define M1MOE_TEST_BATCHED_CPU_H

// CPU proof of the planner envelope and rank encoding, independent of Metal.
static void check_batch_cpu(void) {
    uint32_t state = 0x73b8f649u;
    unsigned cases = 0;
    for (unsigned n = 1; n <= MOE_BATCH_MAX_TOKENS; ++n) {
        for (unsigned pattern = 0; pattern < 4; ++pattern) {
            uint32_t count[MOE_MAX_EXPERTS] = {0};
            uint32_t last[MOE_MAX_EXPERTS] = {0};
            unsigned expected_routes = 0;
            for (unsigned t = 0; t < n; ++t) {
                if (pattern == 3 && t % 5 == 0) continue; // guarded tokens contribute no tile entries
                state ^= state << 13; state ^= state >> 17; state ^= state << 5;
                unsigned start = pattern == 0 ? 0 : pattern == 1 ? 8 * t : state;
                for (unsigned k = 0; k < Q4_ROUTER_K; ++k) {
                    unsigned expert = (start + k) % MOE_MAX_EXPERTS;
                    unsigned route = t * Q4_ROUTER_K + k;
                    require(route / Q4_ROUTER_K == t && route % Q4_ROUTER_K == k &&
                            (!count[expert] || last[expert] / Q4_ROUTER_K < t), "CPU route collision");
                    last[expert] = route;
                    ++count[expert];
                    ++expected_routes;
                }
            }
            unsigned tiles = 0, visited = 0;
            for (unsigned e = 0; e < MOE_MAX_EXPERTS; ++e) {
                require(count[e] <= n, "per-expert list overflow");
                for (unsigned row = 0; row < count[e]; row += MOE_GROUP_TILE_TOKENS) {
                    unsigned tail = MIN(count[e]-row, MOE_GROUP_TILE_TOKENS);
                    require(tail && row + tail <= count[e], "CPU tile tail overflow");
                    visited += tail;
                    ++tiles;
                }
            }
            unsigned routed = MIN(MOE_MAX_EXPERTS, n * Q4_ROUTER_K);
            unsigned bound = (n * Q4_ROUTER_K + (MOE_GROUP_TILE_TOKENS - 1) * routed) / MOE_GROUP_TILE_TOKENS;
            require(visited == expected_routes && tiles <= bound, "CPU dispatch plan exceeds the workspace bound");
            ++cases;
        }
    }
    for (unsigned hi = 0; hi < 256; ++hi)
        for (unsigned lo = 0; lo < 256; ++lo) {
            unsigned q = q4bp_merge4(hi, lo);
            for (unsigned k = 0; k < 4; ++k)
                require(((q >> (4*k)) & 15) == ((((hi >> (2*k)) & 3) << 2) | ((lo >> (2*k)) & 3)),
                        "CPU split nibble order differs from the packed ABI");
        }
    printf("CPU grouped geometry proved cases=%u max_rows=%d tile_rows=%d split_byte_pairs=65536\n",
           cases, MOE_BATCH_MAX_TOKENS, MOE_GROUP_TILE_TOKENS);
}

#endif
