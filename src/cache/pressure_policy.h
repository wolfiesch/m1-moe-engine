#ifndef M1MOE_Q4_PRESSURE_POLICY_H
#define M1MOE_Q4_PRESSURE_POLICY_H

/* Pure capacity policy for the pressure-adaptive whole-expert cache. No I/O,
 * no clocks, no OS calls: the caller supplies the observed level and the time.
 * A level only chooses how many slots the cache may hold; it never changes
 * which experts a forward pass computes. */

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { Q4_PRESSURE_NORMAL = 0, Q4_PRESSURE_WARN = 1, Q4_PRESSURE_CRITICAL = 2 } q4_pressure_level;

const char *q4_pressure_level_name(q4_pressure_level level);

typedef struct {
    size_t capacity_slots;     /* configured whole-expert slots (the regrow ceiling) */
    size_t floor_slots;        /* never shrink below this: one full forward at the tile limit */
    double warn_fraction;      /* WARN gives up this fraction of capacity, in (0, 1) */
    double regrow_step;        /* NORMAL regrows by this fraction of capacity per interval, in (0, 1] */
    double regrow_interval_s;  /* seconds between regrow steps; > 0 */
} q4_pressure_config;

/* 0, or a message in error when the configuration cannot be honoured. */
int q4_pressure_config_check(const q4_pressure_config *cfg, char *error, size_t error_size);

typedef struct {
    q4_pressure_config cfg;
    q4_pressure_level level;   /* last level seen */
    double level_since_s;      /* when the policy entered it */
    double last_regrow_s;      /* last regrow, or entry into NORMAL */
} q4_pressure_policy;

void q4_pressure_policy_init(q4_pressure_policy *policy, const q4_pressure_config *cfg, double now_s);

/* Slot count the cache should have at now_s. *transition reports a change of
 * level since the previous call. WARN = min(active, capacity*(1-warn_fraction)),
 * CRITICAL = floor, both clamped to [floor, capacity]; they are idempotent, so a
 * resize that had to be deferred is simply asked for again. NORMAL holds the
 * current size, then grows one regrow_step per regrow_interval_s up to capacity.
 * The caller reports a regrow it applied by leaving active at the returned value. */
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
