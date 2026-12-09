#include "pressure_policy.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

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
    if (!c->floor_slots || c->floor_slots > c->capacity_slots)
        return fail(error, error_size, "pressure: floor slots must be in 1...capacity");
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
}

static size_t smaller(size_t a, size_t b) { return a < b ? a : b; }

size_t q4_pressure_policy_target(q4_pressure_policy *p, q4_pressure_level observed, double now_s,
                                 size_t active, bool *transition) {
    const q4_pressure_config *c = &p->cfg;
    const bool changed = observed != p->level;
    if (changed) {
        p->level = observed;
        p->level_since_s = now_s;
        if (observed == Q4_PRESSURE_NORMAL) p->last_regrow_s = now_s; /* first regrow one interval later */
    }
    if (transition) *transition = changed;
    switch (observed) {
    case Q4_PRESSURE_CRITICAL:
        return smaller(active, c->floor_slots);
    case Q4_PRESSURE_WARN: {
        const size_t give = (size_t)ceil(c->warn_fraction * (double)c->capacity_slots);
        size_t keep = give >= c->capacity_slots ? 1 : c->capacity_slots - give;
        if (keep < c->floor_slots) keep = c->floor_slots;
        return smaller(active, keep);
    }
    case Q4_PRESSURE_NORMAL:
        break;
    }
    if (active >= c->capacity_slots) return c->capacity_slots;
    if (now_s - p->last_regrow_s < c->regrow_interval_s) return active;
    p->last_regrow_s = now_s;
    size_t step = (size_t)ceil(c->regrow_step * (double)c->capacity_slots);
    if (!step) step = 1;
    return smaller(c->capacity_slots, active + step);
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
