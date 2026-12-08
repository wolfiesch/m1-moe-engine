#ifndef M1MOE_DRAFT_TOY_MODEL_H
#define M1MOE_DRAFT_TOY_MODEL_H

/* Toy decoder used to exercise the speculative driver end to end.
 *
 * It has the two kinds of state a hybrid trunk carries: a recurrent state (a
 * 64-bit accumulator updated in place, like DeltaNet S) and a positional
 * cache (rows of {token, position}, like attention KV). The next-token logits
 * depend on both, over every row visible at that moment, so a rejected token
 * that leaks into either state changes later logits. Logits are quantized to
 * 8 levels over 24 tokens, which makes ties frequent and keeps the
 * first-maximum rule load bearing. Variant 0 is the exact function, variant 1
 * a draft that disagrees about a quarter of the time, variant 2 a draft that
 * is almost always wrong.
 */

#include <stdint.h>
#include <math.h>
#include <string.h>

#include "spec_loop.h"

#define TOY_V 24

typedef struct {
    int32_t token, pos;
} toy_row;

static uint64_t toy_hash(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static uint64_t toy_mix(uint64_t s, int32_t tok) { return s * 6364136223846793005ull + (uint64_t)tok + 1; }

static uint64_t toy_row_hash(int32_t tok, int32_t pos) { return toy_hash(((uint64_t)(uint32_t)tok << 32) | (uint32_t)pos); }

static void toy_logits_from_ctx(uint64_t ctx, int variant, float *out) {
    if (variant == 1 && (toy_hash(ctx) & 3) == 0) ctx ^= 0xABCDEFull;
    if (variant == 2) ctx ^= 0x77ull;
    for (int v = 0; v < TOY_V; v++) out[v] = (float)((toy_hash(ctx * 0x9E37ull + (uint64_t)v) >> 33) % 8);
}

/* From-scratch reference: logits after feeding `tokens` (positions = index). */
static uint64_t toy_ref_ctx(const int32_t *tokens, size_t n) {
    uint64_t r = 0, s = 0;
    for (size_t i = 0; i < n; i++) {
        r = toy_mix(r, tokens[i]);
        s += toy_row_hash(tokens[i], (int32_t)i);
    }
    return r ^ s;
}

static int32_t toy_ref_next(const int32_t *tokens, size_t n, int variant) {
    float l[TOY_V];
    int32_t best;
    toy_logits_from_ctx(toy_ref_ctx(tokens, n), variant, l);
    sd_argmax_f32(l, TOY_V, &best);
    return best;
}

typedef struct {
    sd_rec_state *rec;
    sd_pos_cache *kv;
    int variant;
    int ckpt;
    int32_t round_in[64];
    uint32_t round_n;
    /* fault injection: 0-based call index, -1 disables */
    int fail_call;        /* callback returns failure ... */
    uint32_t fail_after;  /* ... after applying this many inputs */
    int nan_call;         /* logits of the first input of this call are NaN */
    int lie_call;         /* callback reports one input too few as consumed */
    uint32_t calls, max_n;
    size_t sync_calls;
} toy_t;

static uint64_t toy_rec_value(const toy_t *m) {
    uint64_t v;
    memcpy(&v, sd_rec_state_live(m->rec), sizeof v);
    return v;
}

static int toy_replay(void *user, uint8_t *state, uint32_t keep) {
    const toy_t *m = user;
    uint64_t v;
    memcpy(&v, state, sizeof v);
    for (uint32_t i = 0; i < keep; i++) v = toy_mix(v, m->round_in[i]);
    memcpy(state, &v, sizeof v);
    return 0;
}

static int toy_init(toy_t *m, int variant, int ckpt, size_t kv_capacity) {
    memset(m, 0, sizeof *m);
    m->variant = variant;
    m->ckpt = ckpt;
    m->fail_call = m->nan_call = m->lie_call = -1;
    m->rec = sd_rec_state_create(8, ckpt ? 16 : 0, ckpt ? NULL : toy_replay, m);
    m->kv = sd_pos_cache_create(sizeof(toy_row), kv_capacity, 1);
    return m->rec && m->kv ? 0 : -1;
}

static void toy_destroy(toy_t *m) {
    sd_rec_state_destroy(m->rec);
    sd_pos_cache_destroy(m->kv);
}

static uint64_t toy_ctx(const toy_t *m) {
    uint64_t s = 0;
    for (size_t i = 0; i < sd_pos_cache_visible(m->kv); i++) {
        const toy_row *r = sd_pos_cache_row(m->kv, i);
        s += toy_row_hash(r->token, r->pos);
    }
    return toy_rec_value(m) ^ s;
}

/* Feed one input: recurrent update, cache append. */
static int toy_step(toy_t *m, int32_t tok) {
    uint64_t v = toy_mix(toy_rec_value(m), tok);
    memcpy(sd_rec_state_live(m->rec), &v, sizeof v);
    toy_row row = {tok, (int32_t)sd_pos_cache_visible(m->kv)};
    return sd_pos_cache_append(m->kv, &row);
}

static int toy_argmax(const toy_t *m, int nan, int32_t *out) {
    float l[TOY_V];
    toy_logits_from_ctx(toy_ctx(m), m->variant, l);
    if (nan) l[3] = (float)NAN;
    return sd_argmax_f32(l, TOY_V, out);
}

/* sd_target.verify */
static int toy_verify(void *ctx, const int32_t *in, uint32_t n, int32_t *argmax, uint32_t *consumed) {
    toy_t *m = ctx;
    int call = (int)m->calls++;
    *consumed = 0;
    m->round_n = 0;
    if (n > m->max_n) m->max_n = n;
    for (uint32_t j = 0; j < n; j++) {
        if (call == m->fail_call && j == m->fail_after) return -1;
        if (toy_step(m, in[j]) != SD_OK) return -1;
        m->round_in[j] = in[j];
        m->round_n = ++*consumed;
        if (m->ckpt && sd_rec_state_checkpoint(m->rec, j + 1) != SD_OK) return -1;
        if (toy_argmax(m, call == m->nan_call && j == 0, &argmax[j]) != SD_OK) return -1;
    }
    if (call == m->lie_call) --*consumed;
    return 0;
}

/* sd_draft.sync: committed work, outside any round. */
static int toy_sync(void *ctx, const int32_t *prompt, size_t np, const int32_t *emitted, size_t ne) {
    toy_t *m = ctx;
    m->sync_calls++;
    size_t have = sd_pos_cache_committed(m->kv);
    for (size_t i = have; i < np + ne; i++)
        if (toy_step(m, i < np ? prompt[i] : emitted[i - np]) != SD_OK) return -1;
    sd_pos_cache_commit_all(m->kv);
    return 0;
}

/* sd_draft.propose: chain of greedy tokens from the draft's own state. */
static int toy_propose(void *ctx, int32_t pending, uint32_t max_k, int32_t *out, uint32_t *n, uint32_t *consumed) {
    toy_t *m = ctx;
    int call = (int)m->calls++;
    *consumed = 0;
    *n = 0;
    m->round_n = 0;
    int32_t tok = pending;
    for (uint32_t i = 0; i < max_k; i++) {
        if (call == m->fail_call && i == m->fail_after) return -1;
        if (toy_step(m, tok) != SD_OK) return -1;
        m->round_in[i] = tok;
        m->round_n = ++*consumed;
        if (m->ckpt && sd_rec_state_checkpoint(m->rec, i + 1) != SD_OK) return -1;
        if (toy_argmax(m, 0, &out[i]) != SD_OK) return -1;
        tok = out[i];
        *n = i + 1;
    }
    return 0;
}

#endif
