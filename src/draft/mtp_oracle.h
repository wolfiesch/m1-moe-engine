#ifndef M1MOE_DRAFT_MTP_ORACLE_H
#define M1MOE_DRAFT_MTP_ORACLE_H
/* CPU reference of one MTP step (blk.40), written from the pinned HF modeling code and
 * qwen4exp.cpp graph_mtp, not from the Metal kernels: double accumulation over the weight values
 * the model decodes to (fp32 q*scale+bias for packed planes, BF16 for the source). The same mtp_model
 * therefore feeds both the CPU oracle and the Metal engine bit-identically at the weight level;
 * run it with &w.source to measure BF16-versus-packed quality separately.
 *
 * Attention is dense causal over every cached position (the indexer keeps every block while
 * the context is below its token budget, so this is exact for the witness lengths used here). */
#include "mtp_weights.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double fused[MTP_FLAT];     /* res_hc after eh_proj, [stream][hidden] */
    double attn_mixed[MTP_HIDDEN], attn_inject[MTP_HC], attn_block[MTP_HIDDEN];
    double mid[MTP_FLAT];       /* residual after the attention combine */
    double mlp_mixed[MTP_HIDDEN], mlp_inject[MTP_HC], block[MTP_HIDDEN];
    uint32_t top_ids[8];
    double top_weights[8];
    double next[MTP_FLAT];      /* h_next: residual after the MoE combine, [stream][hidden] */
    double head[MTP_HIDDEN];    /* head mixer output, input of lm_head */
} mtp_taps;

typedef struct mtp_oracle mtp_oracle;

/* capacity cached positions; eps and theta from the text config (1e-6, 1e7). */
mtp_oracle *mtp_oracle_new(const mtp_model *model, uint32_t capacity, double eps, double rope_theta);
void mtp_oracle_free(mtp_oracle *o);
uint32_t mtp_oracle_len(const mtp_oracle *o);
/* Discard cached positions >= len (speculative rollback). */
void mtp_oracle_rollback(mtp_oracle *o, uint32_t len);

/* One position at index len(): emb is the embedding row (2048), h the previous residual flat
 * [4*2048]. Appends its K/V, fills taps (required). Returns -1 when capacity is exhausted. */
int mtp_oracle_step(mtp_oracle *o, const float *emb, const float *h, mtp_taps *taps);

/* logits[r] = lm[r,:] . head for every row of lm (double accumulation; parallel over rows). */
void mtp_oracle_logits(const mtp_matrix *lm, const double *head, double *logits);
/* First index of the maximum; the first NaN wins (torch.argmax / the Metal kernel). */
uint32_t mtp_argmax_f64(const double *logits, uint32_t n);

#ifdef __cplusplus
}
#endif
#endif
