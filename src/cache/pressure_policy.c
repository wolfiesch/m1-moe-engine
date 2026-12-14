#include "pressure_policy.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

uint64_t q4_auto_budget_bytes(uint64_t available_bytes, uint64_t metal_limit_bytes) {
    /* Keep a third of reclaimable memory for macOS and allocations outside
     * the split budget, up to 4 GiB. Never round up into that reserve. */
    const uint64_t max_reserve = 4ull << 30;
    const uint64_t reserve = available_bytes / 3 < max_reserve ? available_bytes / 3 : max_reserve;
    const uint64_t budget = available_bytes - reserve;
    return (budget < metal_limit_bytes ? budget : metal_limit_bytes) & ~((1ull << 20) - 1);
}

const char *q4_pressure_level_name(q4_pressure_level level) {
    switch (level) {
    case Q4_PRESSURE_NORMAL: return "normal";
    case Q4_PRESSURE_WARN: return "warn";
    case Q4_PRESSURE_CRITICAL: return "critical";
    }
    return "unknown";
}

static int fail(char *error, size_t size, const char *message) {
    if (error && size) snprintf(error, size, "%s", message);
    return EINVAL;
}

int q4_pressure_config_check(const q4_pressure_config *c, char *error, size_t error_size) {
    if (!c || !c->capacity_slots) return fail(error, error_size, "pressure: no cache capacity");
    const size_t startup = c->startup_slots ? c->startup_slots : c->capacity_slots;
    if (startup > c->capacity_slots || !c->floor_slots || c->floor_slots > startup)
        return fail(error, error_size, "pressure: require 1 <= floor <= startup <= capacity");
    if ((c->growth_tile != 0) != (c->growth_slots != 0) ||
        (c->growth_slots && (c->growth_slots <= startup || c->growth_slots > c->capacity_slots)))
        return fail(error, error_size, "pressure: require a positive tile and startup < growth slots <= capacity");
    if (!(c->warn_fraction > 0.0 && c->warn_fraction < 1.0))
        return fail(error, error_size, "pressure: warn fraction must be in (0, 1)");
    if (!(c->regrow_step > 0.0 && c->regrow_step <= 1.0))
        return fail(error, error_size, "pressure: regrow step must be in (0, 1]");
    if (!(c->regrow_interval_s > 0.0 && isfinite(c->regrow_interval_s)))
        return fail(error, error_size, "pressure: regrow interval must be a positive number of seconds");
    return 0;
}

void q4_pressure_policy_init(q4_pressure_policy *p, const q4_pressure_config *cfg, double now_s) {
    *p = (q4_pressure_policy){.cfg = *cfg, .level = Q4_PRESSURE_NORMAL,
                              .level_since_s = now_s, .last_regrow_s = now_s};
    if (!p->cfg.startup_slots) p->cfg.startup_slots = cfg->capacity_slots;
}

static size_t smaller(size_t a, size_t b) { return a < b ? a : b; }

void q4_pressure_sample(q4_pressure_policy *p, double now_s, uint64_t available_bytes, size_t slot_bytes) {
    /* Use the smaller of two spaced observations. Never spend the same
     * headroom twice: discard both readings after a growth attempt. */
    const size_t spare = available_bytes > Q4_GROWTH_RESERVE_BYTES && slot_bytes
        ? (available_bytes - Q4_GROWTH_RESERVE_BYTES) / slot_bytes : 0;
    p->growth_slots = now_s - p->last_regrow_s >= p->cfg.regrow_interval_s
        ? smaller(p->previous_spare, spare) : 0;
    p->previous_spare = spare;
    p->next_sample_s = now_s + 0.5;
}

size_t q4_pressure_policy_target(q4_pressure_policy *p, q4_pressure_level observed, double now_s,
                                 size_t active, bool *transition) {
    const q4_pressure_config *c = &p->cfg;
    const bool changed = observed != p->level;
    if (changed) {
        p->level = observed;
        p->previous_spare = p->growth_slots = 0;
        p->level_since_s = now_s;
        if (observed == Q4_PRESSURE_NORMAL) p->last_regrow_s = now_s; /* first regrow one interval later */
    }
    if (transition) *transition = changed;
    switch (observed) {
    case Q4_PRESSURE_CRITICAL:
        return smaller(active, c->floor_slots);
    case Q4_PRESSURE_WARN: {
        const size_t give = (size_t)ceil(c->warn_fraction * (double)c->startup_slots);
        size_t keep = give >= c->startup_slots ? 1 : c->startup_slots - give;
        if (keep < c->floor_slots) keep = c->floor_slots;
        return smaller(active, keep);
    }
    case Q4_PRESSURE_NORMAL:
        break;
    }
    if (active >= c->capacity_slots) return c->capacity_slots;
    if (now_s - p->last_regrow_s < c->regrow_interval_s) return active;
    size_t room = active < c->startup_slots ? c->startup_slots - active : p->growth_slots;
    if (!room) return active;
    p->last_regrow_s = now_s;
    p->previous_spare = p->growth_slots = 0;
    const size_t step = (size_t)ceil(c->regrow_step * (double)c->startup_slots);
    return active + smaller(c->capacity_slots - active, smaller(room, step));
}

int q4_pressure_script_parse(const char *text, q4_pressure_script *out, char *error, size_t error_size) {
    *out = (q4_pressure_script){0};
    if (!text || !*text) return fail(error, error_size, "pressure script is empty");
    const char *p = text;
    for (;;) {
        if (out->count == Q4_PRESSURE_SCRIPT_MAX) return fail(error, error_size, "pressure script has too many entries");
        q4_pressure_step step = {0};
        if (*p == '#') { step.by_tile = true; ++p; }
        char *end;
        errno = 0;
        const double at = strtod(p, &end);
        if (end == p || errno || !isfinite(at) || at < 0.0 || *end != ':')
            return fail(error, error_size, "pressure script entry must be SECONDS:LEVEL or #TILE:LEVEL");
        if (step.by_tile && at != floor(at)) return fail(error, error_size, "pressure script tile index must be an integer");
        step.at = at;
        p = end + 1;
        const char *stop = strchr(p, ',');
        const size_t len = stop ? (size_t)(stop - p) : strlen(p);
        if (len == 6 && !strncasecmp(p, "normal", 6)) step.level = Q4_PRESSURE_NORMAL;
        else if (len == 4 && !strncasecmp(p, "warn", 4)) step.level = Q4_PRESSURE_WARN;
        else if (len == 8 && !strncasecmp(p, "critical", 8)) step.level = Q4_PRESSURE_CRITICAL;
        else return fail(error, error_size, "pressure script level must be normal, warn or critical");
        out->steps[out->count++] = step;
        if (!stop) return 0;
        p = stop + 1;
    }
}

bool q4_pressure_script_poll(q4_pressure_script *s, double elapsed_s, unsigned long long tile,
                             q4_pressure_level *level) {
    if (s->next >= s->count) return false;
    const q4_pressure_step *step = &s->steps[s->next];
    if (step->by_tile ? (double)tile < step->at : elapsed_s < step->at) return false;
    *level = step->level;
    ++s->next;
    return true;
}
