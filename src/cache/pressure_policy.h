#ifndef M1MOE_Q4_PRESSURE_POLICY_H
#define M1MOE_Q4_PRESSURE_POLICY_H

/* Pure capacity policy for the pressure-adaptive whole-expert cache. No I/O,
 * no clocks, no OS calls: the caller supplies the observed level and the time.
 * A level only chooses how many slots the cache may hold; it never changes
 * which experts a forward pass computes. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { Q4_PRESSURE_NORMAL = 0, Q4_PRESSURE_WARN = 1, Q4_PRESSURE_CRITICAL = 2 } q4_pressure_level;

const char *q4_pressure_level_name(q4_pressure_level level);

/* Startup ceiling for the entire split target, before state, resident and draft
 * charges. available_bytes is free + inactive; wired memory is not available. */
uint64_t q4_auto_budget_bytes(uint64_t available_bytes, uint64_t metal_limit_bytes);

typedef struct {
    size_t capacity_slots;     /* hard backing limit */
    size_t startup_slots;      /* initial working set; zero means full capacity */
    size_t floor_slots;        /* never shrink below this: one full forward at the tile limit */
    double warn_fraction;      /* WARN releases any extra slots and this fraction of the initial set */
    double regrow_step;        /* fraction of the initial set per interval, in (0, 1] */
    double regrow_interval_s;  /* seconds between regrow steps; > 0 */
    bool background_growth;
    uint32_t growth_tile, growth_slots; /* single controlled approval; zero uses live sampling */
} q4_pressure_config;

/* 0, or a message in error when the configuration cannot be honoured. */
int q4_pressure_config_check(const q4_pressure_config *cfg, char *error, size_t error_size);

typedef struct {
    q4_pressure_config cfg;
    q4_pressure_level level;   /* last level seen */
    double level_since_s;      /* when the policy entered it */
    double last_regrow_s;      /* last regrow, or entry into NORMAL */
    double next_sample_s;
    size_t previous_spare, growth_slots;
} q4_pressure_policy;

void q4_pressure_policy_init(q4_pressure_policy *policy, const q4_pressure_config *cfg, double now_s);

/* At a normal-pressure safe point above or at startup size, offer a sample
 * before computing the target. Zero available bytes inhibits expansion. */
#define Q4_GROWTH_RESERVE_BYTES (2ull << 30)
void q4_pressure_sample(q4_pressure_policy *policy, double now_s, uint64_t available_bytes, size_t slot_bytes);

/* WARN and CRITICAL targets are idempotent. NORMAL restores the initial
 * working set in steps. Only sustained headroom permits a step beyond it. */
size_t q4_pressure_policy_target(q4_pressure_policy *policy, q4_pressure_level observed, double now_s,
                                 size_t active, bool *transition);

/* Deterministic trigger: "30:warn,70:normal,#200:critical". An entry is
 * SECONDS:LEVEL (seconds since the pressure clock was reset) or #TILE:LEVEL
 * (tile calls since then); LEVEL is normal, warn or critical. Entries fire in
 * the listed order, at most one per poll, each once it is due. */
#define Q4_PRESSURE_SCRIPT_MAX 32
typedef struct {
    double at;                 /* seconds, or tile index when by_tile */
    bool by_tile;
    q4_pressure_level level;
} q4_pressure_step;

typedef struct {
    q4_pressure_step steps[Q4_PRESSURE_SCRIPT_MAX];
    unsigned count, next;
} q4_pressure_script;

int q4_pressure_script_parse(const char *text, q4_pressure_script *out, char *error, size_t error_size);
/* The next entry if it is due, advancing past it; false if none is. */
bool q4_pressure_script_poll(q4_pressure_script *script, double elapsed_s, unsigned long long tile,
                             q4_pressure_level *level);

#ifdef __cplusplus
}
#endif
#endif
