#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif

#include "internal.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static bool digit(char c) { return c >= '0' && c <= '9'; }

static int parse(const char *text, uint64_t *out) {
    if (!out || !text || !digit(*text)) return EINVAL;
    uint64_t whole = 0;
    for (; digit(*text); ++text) {
        unsigned d = (unsigned)(*text - '0');
        if (whole > (UINT64_MAX - d) / 10) return ERANGE;
        whole = whole * 10 + d;
    }
    const char *frac = text;
    if (*text == '.') {
        frac = ++text;
        if (!digit(*text)) return EINVAL;
        while (digit(*text)) ++text;
    }
    static const struct { const char *suffix; uint64_t multiplier; } units[] = {
        {"", 1}, {"B", 1}, {"KB", 1000}, {"MB", 1000000},
        {"GB", 1000000000}, {"TB", 1000000000000},
        {"KiB", 1ull << 10}, {"MiB", 1ull << 20}, {"GiB", 1ull << 30}, {"TiB", 1ull << 40},
    };
    uint64_t unit = 0;
    for (size_t i = 0; i < sizeof units / sizeof *units; ++i)
        if (!strcmp(text, units[i].suffix)) { unit = units[i].multiplier; break; }
    if (!unit) return EINVAL;
    uint64_t fraction = 0;
    /* Reverse decimal multiplication yields floor(frac*unit) without
     * floating-point rounding or an unbounded denominator. */
    while (text != frac) fraction = (fraction + (uint64_t)(*--text - '0') * unit) / 10;
    if (whole > (UINT64_MAX - fraction) / unit) return ERANGE;
    uint64_t bytes = whole * unit + fraction;
    if (!bytes) return EINVAL;
    *out = bytes;
    return 0;
}

int q4_slab_parse_budget(const char *text, uint64_t *out, char *error, size_t error_size) {
    int rc = parse(text, out);
    if (error && error_size) {
        if (!rc) error[0] = '\0';
        else snprintf(error, error_size, "%s", rc == ERANGE ? "memory budget exceeds UINT64_MAX bytes" :
                      "expected a positive size in bytes, GB, GiB, or another supported unit");
    }
    return rc;
}

int q4_slab_plan(const q4_slab_options *o, uint64_t stride, q4_slab_plan_info *out) {
    return slab_plan(o, stride, 0, out);
}

int slab_plan(const q4_slab_options *o, uint64_t stride, uint64_t hi_stride, q4_slab_plan_info *out) {
    if (!out) return EINVAL;
    *out = (q4_slab_plan_info){0};
    if (!o || !o->mem_budget_bytes || o->io_workers > MAX_WORKERS || !stride) return EINVAL;
    uint64_t reserved;
    if (__builtin_add_overflow(o->resident_bytes, o->state_bytes, &reserved) ||
        __builtin_add_overflow(reserved, o->scratch_bytes, &reserved)) return EOVERFLOW;
    if (reserved >= o->mem_budget_bytes) return ENOSPC;
    size_t page = (size_t)getpagesize();
    if (stride > SSIZE_MAX || hi_stride > SSIZE_MAX) return EOVERFLOW;
    if (stride % page || stride % Q4_FILE_PAGE_BYTES ||
        hi_stride % page || hi_stride % Q4_FILE_PAGE_BYTES) return EINVAL;
    uint64_t fixed = sizeof(q4_slab) + (uint64_t)slab_gpu_pins(o) * sizeof(struct gpu_pin) +
                     slab_workers(o) * (slab_stack_size(page) + page);
    uint64_t slot_metadata = slab_slot_metadata(hi_stride != 0);
    uint64_t per_slot;
    if (__builtin_add_overflow(stride, hi_stride, &per_slot) ||
        __builtin_add_overflow(per_slot, slot_metadata, &per_slot)) return EOVERFLOW;
    uint64_t available = o->mem_budget_bytes - reserved;
    if (available <= fixed || available - fixed < per_slot) return ENOSPC;
    uint64_t count = (available - fixed) / per_slot;
    if (count >= NONE) count = NONE - 1;
    *out = (q4_slab_plan_info){.slots = count, .reserved_total = reserved, .free_for_cache = available,
                              .metadata_bytes = fixed + count * slot_metadata,
                              .slab_bytes = count * stride};
    return 0;
}
