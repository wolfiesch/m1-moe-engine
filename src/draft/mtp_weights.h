#ifndef M1MOE_DRAFT_MTP_WEIGHTS_H
#define M1MOE_DRAFT_MTP_WEIGHTS_H
/* Real BF16 MTP block (blk.40) weights: safetensors reader plus the pack quantizer.
 *
 * Source: the 31 `mtp.*` tensors of Qwen/Qwen4-35B-A3B (HF names and shapes, BF16).
 * Packed form: phase1/pack/FORMAT.md rules, i.e. affine-u-g64-f16sb-rne-v1 with the
 * class bits of phase1/pack/quant.py DEFAULT_CLASS_BITS (mtp_fc 8, attention 4,
 * indexer 8, router 8, shared expert 4, hyper-connections 8, experts 4); norms stay
 * raw BF16 (effective RMS scale is 1 + weight everywhere, including enorm/hnorm).
 * Experts use the pack's 1,769,472 byte blob (planes 256-aligned, gate/up rows
 * interleaved gate_j, up_j) so the K8 kernels read them unchanged.
 *
 * Plain C: no Metal types. mtp.m wraps `resident` and `experts` in no-copy buffers.
 * Nothing here reads or writes any file except <dir>/mtp.safetensors. */
#include <stddef.h>
#include <stdint.h>

#include "../../include/q4_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    MTP_HIDDEN = 2048, MTP_HC = 4, MTP_FLAT = 8192, MTP_LOWRANK = 256,
    MTP_EXPERTS = 256, MTP_INTER = 512, MTP_HEADS = 16, MTP_KV_HEADS = 2, MTP_HEAD_DIM = 256,
    MTP_INDEX_HEADS = 4, MTP_INDEX_DIM = 128, MTP_EXPERT_STRIDE = 1769472,
    MTP_TENSOR_COUNT = 31
};

/* Logical matrix for the CPU oracle. bits == 0: raw BF16 [rows, cols], row-major.
 * Otherwise packed affine group-64 planes with decode fma(q, scale, bias) in fp32. */
typedef struct {
    uint32_t rows, cols, bits;
    const uint8_t *q;
    const uint16_t *scale, *bias; /* f16 bits [rows, cols/64] */
    const uint16_t *bf16;
} mtp_matrix;

typedef struct {
    const uint16_t *w; /* raw BF16 gamma; effective scale is 1 + w */
    uint32_t n;
} mtp_vec;

typedef struct {
    mtp_vec norm;
    mtp_matrix down, up, inject; /* inject.rows == 0 for the head mixer */
} mtp_hc_model;

typedef struct {
    mtp_matrix fc_embedding, fc_hidden;
    mtp_vec norm_embedding, norm_hidden;
    mtp_hc_model attn_hc, mlp_hc, head_hc;
    mtp_matrix q, k, v, o, index_qk;
    mtp_vec q_norm, k_norm, index_q_norm, index_k_norm;
    mtp_matrix router, shared_gate, shared_up, shared_down, shared_router;
    mtp_matrix gate_up[MTP_EXPERTS], down[MTP_EXPERTS];
    /* packed: gate_j = row 2j, up_j = row 2j+1; source BF16: gate_j = row j, up_j = row 512+j */
    int gate_up_interleaved;
} mtp_model;

/* Pointer-free views for the Metal binding; offsets are relative to `resident`. */
typedef struct {
    q4_tensor_view norm;
    q4_affine_view down, up, inject; /* inject.rows == 0 for the head mixer */
} mtp_hc_views;

typedef struct {
    q4_affine_view fc_embedding, fc_hidden;
    q4_tensor_view norm_embedding, norm_hidden;
    mtp_hc_views attn_hc, mlp_hc, head_hc;
    q4_affine_view q, k, v, o, index_qk;
    q4_tensor_view q_norm, k_norm, index_q_norm, index_k_norm;
    q4_affine_view router, shared_gate, shared_up, shared_down, shared_router;
} mtp_resident_views;

typedef struct {
    void *resident;        /* page-aligned anonymous mapping; planes 256-aligned */
    size_t resident_bytes; /* multiple of the page size */
    void *experts;         /* 256 pack expert blobs back to back */
    size_t expert_bytes;
    mtp_resident_views views;
    q4_affine_view expert_gate_up[MTP_EXPERTS], expert_down[MTP_EXPERTS]; /* relative to `experts` */
    mtp_model packed;      /* decodes the planes above */
    mtp_model source;      /* the BF16 tensors in place in the mapped safetensors file */
    uint64_t source_bytes;
    void *impl;
} mtp_weights;

/* dir/mtp.safetensors. Returns 0 on success, else -1 with a message in err. Quantizes on
 * the host over all cores. Free with mtp_weights_free. */
int mtp_weights_load(const char *dir, mtp_weights *out, char *err, size_t err_len);
void mtp_weights_free(mtp_weights *w);

/* The pack rule for one row (FORMAT.md section 6): len % 64 == 0, bits 4 or 8, BF16 or fp32
 * source. q gets len*bits/8 bytes, scale/bias len/64 f16 values each. Returns -1 when a group
 * statistic is not finite in fp16. */
int mtp_quantize_row_bf16(const uint16_t *src, uint32_t len, uint32_t bits, uint8_t *q, uint16_t *scale,
                          uint16_t *bias);
int mtp_quantize_row_f32(const float *src, uint32_t len, uint32_t bits, uint8_t *q, uint16_t *scale,
                         uint16_t *bias);

/* Decode helpers shared with the oracle. */
float mtp_bf16_to_f32(uint16_t bits);
float mtp_f16_to_f32(uint16_t bits);
void mtp_matrix_decode_row(const mtp_matrix *m, uint32_t row, float *out);

#ifdef __cplusplus
}
#endif
#endif
