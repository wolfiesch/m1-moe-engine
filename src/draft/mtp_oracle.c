/* CPU reference of one MTP (blk.40) step. See mtp_oracle.h.
 *
 * Written from the pinned HF modeling code (Qwen4MoeTextAttention, GatedResidual, SparseMoeBlock,
 * RMSNorm) and qwen4exp.cpp graph_mtp. Every reduction accumulates in double over the weight
 * values mtp_matrix_decode_row returns, so a mismatch with the Metal engine is fp32 arithmetic,
 * not a different decoding of the planes. */
#include "mtp_oracle.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

enum { H = MTP_HIDDEN, F = MTP_FLAT, S = MTP_HC, QH = MTP_HEADS, KVH = MTP_KV_HEADS, D = MTP_HEAD_DIM, ROPE = 64 };

struct mtp_oracle {
    const mtp_model *m;
    uint32_t cap, len;
    double eps, theta;
    double *k, *v; /* [cap][KVH][D] */
    double inv_freq[ROPE / 2];
};

static double sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }
static double silu(double x) { return x * sigmoid(x); }

/* y[r] = sum_c W[r,c] x[c] for r in [0, rows). */
static void mv(const mtp_matrix *w, const double *x, double *y, uint32_t rows) {
    float row[F];
    for (uint32_t r = 0; r < rows; r++) {
        mtp_matrix_decode_row(w, r, row);
        double acc = 0;
        for (uint32_t c = 0; c < w->cols; c++) acc += (double)row[c] * x[c];
        y[r] = acc;
    }
}

static void rms_scale(const double *x, uint32_t n, const mtp_vec *gamma, uint32_t gamma_base, double eps, double *out) {
    double ss = 0;
    for (uint32_t i = 0; i < n; i++) ss += x[i] * x[i];
    const double r = 1.0 / sqrt(ss / n + eps);
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * r * (1.0 + (double)mtp_bf16_to_f32(gamma->w[gamma_base + i]));
}

/* Qwen4MoeTextGatedResidual: grouped RMS (one group per stream), low-rank sigmoid mix of the
 * streams, optional injection weights 2*sigmoid(w.xn/4). */
static void hc_mix(const mtp_hc_model *h, const double *x, double eps, double *mixed, double *inject) {
    double xn[F];
    for (uint32_t s = 0; s < S; s++) rms_scale(x + s * H, H, &h->norm, s * H, eps, xn + s * H);
    double lo[MTP_LOWRANK], up[F];
    mv(&h->down, xn, lo, MTP_LOWRANK);
    for (uint32_t i = 0; i < MTP_LOWRANK; i++) lo[i] = silu(lo[i] / S);
    mv(&h->up, lo, up, F);
    for (uint32_t i = 0; i < H; i++) {
        double acc = 0;
        for (uint32_t s = 0; s < S; s++) acc += sigmoid(up[s * H + i]) * xn[s * H + i];
        mixed[i] = acc / S;
    }
    if (inject) {
        double g[S];
        mv(&h->inject, xn, g, S);
        for (uint32_t s = 0; s < S; s++) inject[s] = 2.0 * sigmoid(g[s] / S);
    }
}

static void combine(const double *res, const double *block, const double *inject, double *out) {
    for (uint32_t s = 0; s < S; s++)
        for (uint32_t i = 0; i < H; i++) out[s * H + i] = res[s * H + i] + block[i] * inject[s];
}

mtp_oracle *mtp_oracle_new(const mtp_model *model, uint32_t capacity, double eps, double rope_theta) {
    if (!model || !capacity) return NULL;
    mtp_oracle *o = calloc(1, sizeof *o);
    if (!o) return NULL;
    o->m = model;
    o->cap = capacity;
    o->eps = eps;
    o->theta = rope_theta;
    o->k = calloc((size_t)capacity * KVH * D, sizeof(double));
    o->v = calloc((size_t)capacity * KVH * D, sizeof(double));
    if (!o->k || !o->v) {
        mtp_oracle_free(o);
        return NULL;
    }
    for (uint32_t j = 0; j < ROPE / 2; j++) o->inv_freq[j] = pow(rope_theta, -(double)(2 * j) / ROPE);
    return o;
}

void mtp_oracle_free(mtp_oracle *o) {
    if (!o) return;
    free(o->k);
    free(o->v);
    free(o);
}

uint32_t mtp_oracle_len(const mtp_oracle *o) { return o->len; }

void mtp_oracle_rollback(mtp_oracle *o, uint32_t len) {
    if (len < o->len) o->len = len;
}

/* rotate_half over the first ROPE dims of one head: pairs (j, j + ROPE/2). */
static void rope(const mtp_oracle *o, double *head, uint32_t pos) {
    for (uint32_t j = 0; j < ROPE / 2; j++) {
        const double a = (double)pos * o->inv_freq[j], c = cos(a), s = sin(a);
        const double x1 = head[j], x2 = head[j + ROPE / 2];
        head[j] = x1 * c - x2 * s;
        head[j + ROPE / 2] = x2 * c + x1 * s;
    }
}

static void attention(mtp_oracle *o, const double *x, double *block) {
    const mtp_model *m = o->m;
    const uint32_t pos = o->len;
    double qg[QH * 2 * D], kk[KVH * D], vv[KVH * D], flat[QH * D];
    mv(&m->q, x, qg, QH * 2 * D);
    mv(&m->k, x, kk, KVH * D);
    mv(&m->v, x, vv, KVH * D);
    double q[QH][D], gate[QH][D];
    for (uint32_t h = 0; h < QH; h++) {
        rms_scale(qg + h * 2 * D, D, &m->q_norm, 0, o->eps, q[h]);
        memcpy(gate[h], qg + h * 2 * D + D, sizeof gate[h]);
        rope(o, q[h], pos);
    }
    for (uint32_t g = 0; g < KVH; g++) {
        double *kd = o->k + ((size_t)pos * KVH + g) * D, *vd = o->v + ((size_t)pos * KVH + g) * D;
        rms_scale(kk + g * D, D, &m->k_norm, 0, o->eps, kd);
        rope(o, kd, pos);
        memcpy(vd, vv + g * D, D * sizeof(double));
    }
    const uint32_t n = pos + 1;
    double *score = malloc(n * sizeof(double));
    for (uint32_t h = 0; h < QH; h++) {
        const uint32_t g = h / (QH / KVH);
        double top = -INFINITY;
        for (uint32_t j = 0; j < n; j++) {
            const double *kj = o->k + ((size_t)j * KVH + g) * D;
            double dot = 0;
            for (uint32_t d = 0; d < D; d++) dot += q[h][d] * kj[d];
            score[j] = dot / sqrt((double)D);
            if (score[j] > top) top = score[j];
        }
        double sum = 0;
        for (uint32_t j = 0; j < n; j++) sum += (score[j] = exp(score[j] - top));
        for (uint32_t d = 0; d < D; d++) {
            double acc = 0;
            for (uint32_t j = 0; j < n; j++) acc += score[j] * o->v[((size_t)j * KVH + g) * D + d];
            flat[h * D + d] = acc / sum * sigmoid(gate[h][d]);
        }
    }
    free(score);
    mv(&m->o, flat, block, H);
}

static void moe(const mtp_model *m, const double *x, double *out, uint32_t *top_ids, double *top_w) {
    double logit[MTP_EXPERTS], prob[MTP_EXPERTS];
    mv(&m->router, x, logit, MTP_EXPERTS);
    double top = -INFINITY, sum = 0;
    for (uint32_t e = 0; e < MTP_EXPERTS; e++) top = fmax(top, logit[e]);
    for (uint32_t e = 0; e < MTP_EXPERTS; e++) sum += (prob[e] = exp(logit[e] - top));
    for (uint32_t e = 0; e < MTP_EXPERTS; e++) prob[e] /= sum;
    uint32_t pick[8];
    double wsum = 0;
    for (uint32_t k = 0; k < 8; k++) {
        uint32_t best = MTP_EXPERTS;
        for (uint32_t e = 0; e < MTP_EXPERTS; e++) {
            int taken = 0;
            for (uint32_t j = 0; j < k; j++) taken |= pick[j] == e;
            if (!taken && (best == MTP_EXPERTS || prob[e] > prob[best])) best = e;
        }
        pick[k] = best;
        wsum += prob[best];
    }
    memset(out, 0, H * sizeof(double));
    double gu[2 * MTP_INTER], act[MTP_INTER], dn[H];
    for (uint32_t k = 0; k < 8; k++) {
        const uint32_t e = pick[k];
        top_ids[k] = e;
        top_w[k] = prob[e] / wsum;
        mv(&m->gate_up[e], x, gu, 2 * MTP_INTER);
        for (uint32_t j = 0; j < MTP_INTER; j++) {
            const double g = m->gate_up_interleaved ? gu[2 * j] : gu[j];
            const double u = m->gate_up_interleaved ? gu[2 * j + 1] : gu[MTP_INTER + j];
            act[j] = silu(g) * u;
        }
        mv(&m->down[e], act, dn, H);
        for (uint32_t i = 0; i < H; i++) out[i] += top_w[k] * dn[i];
    }
    double sg[MTP_INTER], su[MTP_INTER], gate, shared[H];
    mv(&m->shared_gate, x, sg, MTP_INTER);
    mv(&m->shared_up, x, su, MTP_INTER);
    for (uint32_t j = 0; j < MTP_INTER; j++) act[j] = silu(sg[j]) * su[j];
    mv(&m->shared_down, act, shared, H);
    mv(&m->shared_router, x, &gate, 1);
    const double sw = sigmoid(gate);
    for (uint32_t i = 0; i < H; i++) out[i] += sw * shared[i];
}

int mtp_oracle_step(mtp_oracle *o, const float *emb, const float *h, mtp_taps *t) {
    const mtp_model *m = o->m;
    /* the indexer keeps every key until the budget (2048 tokens, groups of 4) is exceeded */
    if (o->len >= o->cap || o->len + 1 > 2048) return -1;

    double e[H], en[H], hh[F], hn[F];
    for (uint32_t i = 0; i < H; i++) e[i] = emb[i];
    for (uint32_t i = 0; i < F; i++) hh[i] = h[i];
    rms_scale(e, H, &m->norm_embedding, 0, o->eps, en);
    rms_scale(hh, F, &m->norm_hidden, 0, o->eps, hn); /* one RMS over all four streams */
    double fe[H], fh[H];
    mv(&m->fc_embedding, en, fe, H);
    for (uint32_t s = 0; s < S; s++) {
        mv(&m->fc_hidden, hn + s * H, fh, H);
        for (uint32_t i = 0; i < H; i++) t->fused[s * H + i] = fe[i] + fh[i];
    }

    hc_mix(&m->attn_hc, t->fused, o->eps, t->attn_mixed, t->attn_inject);
    attention(o, t->attn_mixed, t->attn_block);
    combine(t->fused, t->attn_block, t->attn_inject, t->mid);

    hc_mix(&m->mlp_hc, t->mid, o->eps, t->mlp_mixed, t->mlp_inject);
    moe(m, t->mlp_mixed, t->block, t->top_ids, t->top_weights);
    combine(t->mid, t->block, t->mlp_inject, t->next);

    hc_mix(&m->head_hc, t->next, o->eps, t->head, NULL);
    o->len++;
    return 0;
}

typedef struct {
    const mtp_matrix *lm;
    const double *x;
    double *out;
    uint32_t first, last;
} lm_job;

static void *lm_run(void *p) {
    const lm_job *j = p;
    float row[H];
    for (uint32_t r = j->first; r < j->last; r++) {
        mtp_matrix_decode_row(j->lm, r, row);
        double acc = 0;
        for (uint32_t c = 0; c < H; c++) acc += (double)row[c] * j->x[c];
        j->out[r] = acc;
    }
    return NULL;
}

void mtp_oracle_logits(const mtp_matrix *lm, const double *head, double *logits) {
    enum { MaxThreads = 32 };
    uint32_t threads = 16;
    lm_job jobs[MaxThreads];
    pthread_t id[MaxThreads];
    const uint32_t per = (lm->rows + threads - 1) / threads;
    for (uint32_t i = 0; i < threads; i++) {
        const uint32_t a = i * per, b = a + per < lm->rows ? a + per : lm->rows;
        jobs[i] = (lm_job){lm, head, logits, a < lm->rows ? a : lm->rows, b};
        pthread_create(&id[i], NULL, lm_run, &jobs[i]);
    }
    for (uint32_t i = 0; i < threads; i++) pthread_join(id[i], NULL);
}

uint32_t mtp_argmax_f64(const double *logits, uint32_t n) {
    uint32_t best = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (isnan(logits[i])) return i;
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}
