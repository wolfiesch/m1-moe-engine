#ifndef M1MOE_DRAFT_DF2_DAG_H
#define M1MOE_DRAFT_DF2_DAG_H
/* Dependency levels for the DFlash2 concurrent compute pass. Plain C, no Metal: the host test drives it
 * against a brute-force oracle.
 *
 * An op is one compute dispatch with the byte ranges it reads and writes. Ops are added in PROGRAM
 * order, the order whose serial execution defines the result. Two ops conflict when they touch
 * overlapping bytes of the same resource and at least one writes. level(op) = 1 + max level of the
 * earlier ops it conflicts with (0 when none). Executing the ops level by level, a barrier between
 * levels, is equivalent to program order: every conflicting pair keeps its order, and ops inside one
 * level never conflict, so they may overlap. Resources that no op in the pass writes (weights, tables,
 * borrowed taps) are not declared at all.
 *
 * The barrier in front of level L lists every resource written at level L-1 (RAW against the level just
 * finished) and every resource written at level L (WAR and WAW against anything earlier). Metal's
 * memoryBarrierWithResources: completes the earlier dispatches and makes their writes to the listed
 * resources visible to the later ones. A conflict with a write from level L-2 or earlier was already
 * covered by the barrier in front of level L-1 or an earlier one. Nothing here relies on a barrier
 * reaching dispatches that do not touch a listed resource. */
#include <stdint.h>
#include <string.h>

enum {
    DF2_DAG_MAX_OPS = 320,
    DF2_DAG_MAX_ACCESS = 8,    /* declared accesses per op */
    DF2_DAG_MAX_RES = 48,      /* distinct resources per pass */
    DF2_DAG_MAX_ENTRIES = 4096 /* live (resource, range) entries */
};

typedef struct {
    const void *res;
    uint64_t lo, hi; /* bytes [lo, hi) */
    uint8_t write;
} df2_access;

typedef struct {
    uint64_t lo, hi;
    uint32_t next;
    uint16_t level;
    uint8_t write;
} df2_dag_entry;

typedef struct {
    uint32_t n_ops;
    uint8_t n_acc[DF2_DAG_MAX_OPS];
    df2_access acc[DF2_DAG_MAX_OPS][DF2_DAG_MAX_ACCESS];
    uint16_t level[DF2_DAG_MAX_OPS];

    const void *res[DF2_DAG_MAX_RES];
    uint32_t head[DF2_DAG_MAX_RES];
    uint32_t n_res;
    df2_dag_entry pool[DF2_DAG_MAX_ENTRIES];
    uint32_t n_pool, free_head;
    uint8_t overflow; /* a capacity was exceeded: the schedule is unusable, run the pass in program order */

    /* finalize() */
    uint32_t n_levels;
    uint16_t order[DF2_DAG_MAX_OPS];             /* op indices, level ascending, program order within a level */
    uint16_t level_start[DF2_DAG_MAX_OPS + 1];   /* order[level_start[L] ... level_start[L + 1]) is level L */
} df2_dag;

#define DF2_DAG_NONE 0xFFFFFFFFu

static inline void df2_dag_reset(df2_dag *d) {
    d->n_ops = d->n_res = d->n_pool = d->n_levels = 0;
    d->overflow = 0;
    d->free_head = DF2_DAG_NONE;
}

static inline uint32_t df2_dag_alloc(df2_dag *d) {
    if (d->free_head != DF2_DAG_NONE) {
        const uint32_t i = d->free_head;
        d->free_head = d->pool[i].next;
        return i;
    }
    return d->n_pool < DF2_DAG_MAX_ENTRIES ? d->n_pool++ : DF2_DAG_NONE;
}

static inline int df2_dag_add_impl(df2_dag *d, const df2_access *a, uint32_t n);

/* Appends the next op. Returns its index, or -1 when a capacity is exceeded; the flag `overflow` then
 * stays set and the caller must run the whole pass in program order. Zero-length accesses are dropped. */
static inline int df2_dag_add(df2_dag *d, const df2_access *a, uint32_t n) {
    if (d->overflow) return -1;
    const int r = df2_dag_add_impl(d, a, n);
    if (r < 0) d->overflow = 1;
    return r;
}

static inline int df2_dag_add_impl(df2_dag *d, const df2_access *a, uint32_t n) {
    if (d->n_ops >= DF2_DAG_MAX_OPS || n > DF2_DAG_MAX_ACCESS) return -1;
    uint32_t slot[DF2_DAG_MAX_ACCESS], kept = 0;
    df2_access keep[DF2_DAG_MAX_ACCESS];
    for (uint32_t i = 0; i < n; ++i)
        if (a[i].hi > a[i].lo) keep[kept++] = a[i];
    for (uint32_t i = 0; i < kept; ++i) {
        uint32_t s = 0;
        while (s < d->n_res && d->res[s] != keep[i].res) ++s;
        if (s == d->n_res) {
            if (d->n_res >= DF2_DAG_MAX_RES) return -1;
            d->res[s] = keep[i].res;
            d->head[s] = DF2_DAG_NONE;
            ++d->n_res;
        }
        slot[i] = s;
    }
    uint16_t level = 0;
    for (uint32_t i = 0; i < kept; ++i)
        for (uint32_t e = d->head[slot[i]]; e != DF2_DAG_NONE; e = d->pool[e].next) {
            const df2_dag_entry *x = &d->pool[e];
            if ((x->write || keep[i].write) && x->lo < keep[i].hi && keep[i].lo < x->hi && x->level + 1 > level)
                level = (uint16_t)(x->level + 1);
        }
    /* Entries are added only after the level is known (an op never conflicts with itself). A write
     * makes every older entry inside its range redundant: anything that conflicts with such an entry
     * also conflicts with this write, which already sits above it. */
    for (uint32_t i = 0; i < kept; ++i) {
        uint32_t *link = &d->head[slot[i]];
        if (keep[i].write) {
            while (*link != DF2_DAG_NONE) {
                df2_dag_entry *x = &d->pool[*link];
                if (x->lo >= keep[i].lo && x->hi <= keep[i].hi) {
                    const uint32_t dead = *link;
                    *link = x->next;
                    d->pool[dead].next = d->free_head;
                    d->free_head = dead;
                } else {
                    link = &x->next;
                }
            }
        }
        const uint32_t e = df2_dag_alloc(d);
        if (e == DF2_DAG_NONE) return -1; /* pool exhausted: the pass runs in program order */
        d->pool[e] = (df2_dag_entry){.lo = keep[i].lo, .hi = keep[i].hi, .next = d->head[slot[i]], .level = level,
                                     .write = keep[i].write};
        d->head[slot[i]] = e;
    }
    const uint32_t op = d->n_ops++;
    d->n_acc[op] = (uint8_t)kept;
    memcpy(d->acc[op], keep, kept * sizeof keep[0]);
    d->level[op] = level;
    return (int)op;
}

/* Fills order[], level_start[], n_levels. */
static inline void df2_dag_finalize(df2_dag *d) {
    uint32_t levels = 0;
    for (uint32_t i = 0; i < d->n_ops; ++i)
        if (d->level[i] + 1u > levels) levels = d->level[i] + 1u;
    d->n_levels = levels;
    for (uint32_t l = 0; l <= levels; ++l) d->level_start[l] = 0;
    for (uint32_t i = 0; i < d->n_ops; ++i) ++d->level_start[d->level[i] + 1];
    for (uint32_t l = 0; l < levels; ++l) d->level_start[l + 1] = (uint16_t)(d->level_start[l + 1] + d->level_start[l]);
    uint16_t fill[DF2_DAG_MAX_OPS + 1];
    for (uint32_t l = 0; l < levels; ++l) fill[l] = d->level_start[l];
    for (uint32_t i = 0; i < d->n_ops; ++i) d->order[fill[d->level[i]]++] = (uint16_t)i;
}

/* The barrier list in front of `level` (1 <= level < n_levels): the distinct resources written by ops of
 * `level - 1` or of `level`. The first covers RAW against the level just finished; the second covers WAR and
 * WAW for the writes about to start, so correctness never depends on how an implementation scopes a barrier
 * (to every earlier dispatch or only to dispatches touching the listed resources). Returns the count; more than
 * `cap` means the list does not fit, and the caller must use a scope barrier instead (the first `cap` entries
 * are valid). */
static inline uint32_t df2_dag_barrier(const df2_dag *d, uint32_t level, const void **out, uint32_t cap) {
    uint32_t n = 0;
    for (uint32_t k = d->level_start[level - 1]; k < d->level_start[level + 1]; ++k) {
        const uint32_t op = d->order[k];
        for (uint32_t i = 0; i < d->n_acc[op]; ++i) {
            if (!d->acc[op][i].write) continue;
            const void *r = d->acc[op][i].res;
            uint32_t j = 0;
            while (j < n && j < cap && out[j] != r) ++j;
            if (j < n && j < cap) continue;
            if (n < cap) out[n] = r;
            ++n;
        }
    }
    return n;
}
#endif
