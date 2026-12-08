#include "spec_state.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- ledger */

typedef struct {
    const char *name;
    sd_role role;
    sd_component_ops ops;
    void *ctx;
} component;

enum { LEDGER_IDLE = 0, LEDGER_OPEN, LEDGER_FAILED };

struct sd_ledger {
    component *comps;
    size_t count, cap;
    int state;
    bool role_used[2];
    bool consumed_set[2];
    uint32_t consumed[2];
    const char *failed;
};

sd_ledger *sd_ledger_create(void) {
    return calloc(1, sizeof(sd_ledger));
}

void sd_ledger_destroy(sd_ledger *l) {
    if (!l) return;
    free(l->comps);
    free(l);
}

int sd_ledger_add(sd_ledger *l, const char *name, sd_role role, const sd_component_ops *ops, void *ctx) {
    if (!l || !name || !ops || !ops->resolve || (role != SD_ROLE_TARGET && role != SD_ROLE_DRAFT))
        return SD_ERR_ARG;
    if (l->state != LEDGER_IDLE) return SD_ERR_STATE;
    if (l->count == l->cap) {
        size_t cap = l->cap ? l->cap * 2 : 8;
        component *n = realloc(l->comps, cap * sizeof *n);
        if (!n) return SD_ERR_CAPACITY;
        l->comps = n;
        l->cap = cap;
    }
    l->comps[l->count++] = (component){name, role, *ops, ctx};
    l->role_used[role] = true;
    return SD_OK;
}

int sd_ledger_is_open(const sd_ledger *l) { return l && l->state == LEDGER_OPEN; }
const char *sd_ledger_failed(const sd_ledger *l) { return l && l->state == LEDGER_FAILED ? l->failed : NULL; }

static void fail(sd_ledger *l, const char *name) {
    if (l->state != LEDGER_FAILED) l->failed = name;
    l->state = LEDGER_FAILED;
}

int sd_ledger_begin(sd_ledger *l) {
    if (!l || l->state != LEDGER_IDLE) return SD_ERR_STATE;
    for (size_t i = 0; i < l->count; i++) {
        component *c = &l->comps[i];
        if (c->ops.begin && c->ops.begin(c->ctx) != 0) {
            /* Components that already began hold nothing consumed: restore them. */
            for (size_t j = 0; j < i; j++)
                if (l->comps[j].ops.resolve(l->comps[j].ctx, 0, 0) != 0) fail(l, l->comps[j].name);
            if (l->state != LEDGER_FAILED) l->failed = NULL;
            return SD_ERR_STATE;
        }
    }
    l->state = LEDGER_OPEN;
    l->consumed_set[0] = l->consumed_set[1] = false;
    l->consumed[0] = l->consumed[1] = 0;
    return SD_OK;
}

int sd_ledger_consumed(sd_ledger *l, sd_role role, uint32_t n) {
    if (!l || (role != SD_ROLE_TARGET && role != SD_ROLE_DRAFT)) return SD_ERR_ARG;
    if (l->state != LEDGER_OPEN) return SD_ERR_STATE;
    l->consumed[role] = n;
    l->consumed_set[role] = true;
    return SD_OK;
}

/* Abort passes keep = 0 with whatever count was reported (0 if none): a
 * component must restore its pre-round state for keep == 0 whatever the count. */
static int finish(sd_ledger *l, uint32_t validated, bool abort_round) {
    int status = SD_OK;
    for (size_t i = 0; i < l->count; i++) {
        component *c = &l->comps[i];
        uint32_t consumed = l->consumed_set[c->role] ? l->consumed[c->role] : 0;
        uint32_t keep = abort_round ? 0 : (consumed < validated ? consumed : validated);
        if (c->ops.resolve(c->ctx, consumed, keep) != 0) {
            fail(l, c->name);
            status = SD_ERR_STATE;
        }
    }
    if (l->state != LEDGER_FAILED) l->state = LEDGER_IDLE;
    return status;
}

int sd_ledger_resolve(sd_ledger *l, uint32_t validated) {
    if (!l || l->state != LEDGER_OPEN) return SD_ERR_STATE;
    for (int r = 0; r < 2; r++)
        if (l->role_used[r] && !l->consumed_set[r]) return SD_ERR_STATE;
    return finish(l, validated, false);
}

int sd_ledger_abort(sd_ledger *l) {
    if (!l) return SD_ERR_ARG;
    if (l->state == LEDGER_IDLE) return SD_OK;
    if (l->state != LEDGER_OPEN) return SD_ERR_STATE;
    return finish(l, 0, true);
}

/* ------------------------------------------------------- positional cache */

struct sd_pos_cache {
    uint8_t *rows;
    size_t row_bytes, capacity, committed, visible;
    bool poison;
};

sd_pos_cache *sd_pos_cache_create(size_t row_bytes, size_t capacity_rows, int poison) {
    if (row_bytes == 0 || capacity_rows == 0 || capacity_rows > SIZE_MAX / row_bytes) return NULL;
    sd_pos_cache *c = calloc(1, sizeof *c);
    if (!c) return NULL;
    c->rows = calloc(capacity_rows, row_bytes);
    if (!c->rows) { free(c); return NULL; }
    c->row_bytes = row_bytes;
    c->capacity = capacity_rows;
    c->poison = poison != 0;
    return c;
}

void sd_pos_cache_destroy(sd_pos_cache *c) {
    if (!c) return;
    free(c->rows);
    free(c);
}

int sd_pos_cache_append(sd_pos_cache *c, const void *row) {
    if (!c || !row) return SD_ERR_ARG;
    if (c->visible == c->capacity) return SD_ERR_CAPACITY;
    memcpy(c->rows + c->visible * c->row_bytes, row, c->row_bytes);
    c->visible++;
    return SD_OK;
}

const void *sd_pos_cache_row(const sd_pos_cache *c, size_t index) {
    return c && index < c->visible ? c->rows + index * c->row_bytes : NULL;
}

size_t sd_pos_cache_committed(const sd_pos_cache *c) { return c ? c->committed : 0; }
size_t sd_pos_cache_visible(const sd_pos_cache *c) { return c ? c->visible : 0; }
void sd_pos_cache_commit_all(sd_pos_cache *c) { if (c) c->committed = c->visible; }

static int pos_resolve(void *ctx, uint32_t consumed, uint32_t keep) {
    sd_pos_cache *c = ctx;
    /* keep == 0 is also the abort path, where the count may be unreported. */
    if (keep > consumed || (keep > 0 && c->visible - c->committed != consumed)) return -1;
    c->committed += keep;
    if (c->poison)
        memset(c->rows + c->committed * c->row_bytes, 0xDD, (c->visible - c->committed) * c->row_bytes);
    c->visible = c->committed;
    return 0;
}

const sd_component_ops sd_pos_cache_ops = {NULL, pos_resolve};

/* -------------------------------------------------------- recurrent state */

struct sd_rec_state {
    size_t bytes;
    uint32_t slots;           /* 0: snapshot mode */
    uint8_t *live, *saved;    /* saved: snapshot, or (slots + 1) checkpoint slots */
    bool *written;
    sd_replay_fn replay;
    void *user;
};

sd_rec_state *sd_rec_state_create(size_t state_bytes, uint32_t checkpoint_slots, sd_replay_fn replay, void *user) {
    if (state_bytes == 0 || (checkpoint_slots == 0 && !replay)) return NULL;
    size_t copies = (size_t)checkpoint_slots + 1;
    if (copies > SIZE_MAX / state_bytes) return NULL;
    sd_rec_state *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->bytes = state_bytes;
    s->slots = checkpoint_slots;
    s->replay = replay;
    s->user = user;
    s->live = calloc(1, state_bytes);
    s->saved = calloc(copies, state_bytes);
    s->written = calloc(copies, sizeof *s->written);
    if (!s->live || !s->saved || !s->written) { sd_rec_state_destroy(s); return NULL; }
    return s;
}

void sd_rec_state_destroy(sd_rec_state *s) {
    if (!s) return;
    free(s->live);
    free(s->saved);
    free(s->written);
    free(s);
}

uint8_t *sd_rec_state_live(sd_rec_state *s) { return s ? s->live : NULL; }

int sd_rec_state_checkpoint(sd_rec_state *s, uint32_t j) {
    if (!s || s->slots == 0 || j == 0 || j > s->slots) return SD_ERR_ARG;
    memcpy(s->saved + (size_t)j * s->bytes, s->live, s->bytes);
    s->written[j] = true;
    return SD_OK;
}

static int rec_begin(void *ctx) {
    sd_rec_state *s = ctx;
    memcpy(s->saved, s->live, s->bytes); /* slot 0 / snapshot: pre-round state */
    memset(s->written, 0, ((size_t)s->slots + 1) * sizeof *s->written);
    s->written[0] = true;
    return 0;
}

static int rec_resolve(void *ctx, uint32_t consumed, uint32_t keep) {
    sd_rec_state *s = ctx;
    if (keep > consumed) return -1;
    if (keep == consumed && consumed > 0) return 0; /* live already holds the state after every input */
    if (s->slots == 0) {
        memcpy(s->live, s->saved, s->bytes);
        return keep == 0 ? 0 : s->replay(s->user, s->live, keep);
    }
    if (keep > s->slots || !s->written[keep]) return -1;
    memcpy(s->live, s->saved + (size_t)keep * s->bytes, s->bytes);
    return 0;
}

const sd_component_ops sd_rec_state_ops = {rec_begin, rec_resolve};
