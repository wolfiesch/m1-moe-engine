#ifndef M1MOE_ENGRAM_H
#define M1MOE_ENGRAM_H

#include "../include/q4_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Checkpoint I64 buffers, not regenerated constants. All three arrays are
 * borrowed; multipliers has ngram_size entries and the other two have
 * (ngram_size - 1) * heads_per_ngram entries in n-gram-major order. */
typedef struct {
    q4_u32 ngram_size, heads_per_ngram;
    int64_t eos_token;
    const int64_t *multipliers, *vocab_sizes, *offsets;
} engram_hash_spec;

/* One contiguous sequence per call. Previous tokens are oldest first, with
 * missing positions represented by a negative ID. A missing predecessor,
 * EOS, or start of sequence substitutes EOS for that predecessor and every
 * older one. EOS as the current token still sees its own predecessors.
 * A zero in the optional valid mask substitutes EOS for that current token
 * (store the substituted ID in the next call's history). IDs are emitted
 * [tokens, heads]. All host functions return PACKFMT_* status codes. */
int engram_hash_rows(const engram_hash_spec *spec, const int64_t *tokens, size_t count,
                     const int64_t *history, size_t history_count, const q4_u8 *valid,
                     int64_t *rows);

/* Resolve hashed row IDs against a sorted unique sparse ID table. No row
 * can silently fall back to an unrelated entry. */
int engram_sparse_indices(const int64_t *ids, size_t count, const int64_t *available,
                          q4_u32 available_count, q4_u32 *indices);

/* Compact layout for rows in request order, with no file padding (bits=16:
 * BF16 tensor; bits=4/5/6/8: affine planes). Offsets are relative to dst.
 * Supply bytes using engram_row_batch_bytes; bytes==0 means invalid layout.
 * This calls the native pack row locator and reads only the selected rows. */
size_t engram_row_batch_bytes(q4_u32 count, q4_u32 width, q4_u32 bits);
/* Describe the destination before issuing any file reads. */
int engram_row_batch_layout(q4_u32 count, q4_u32 width, q4_u32 bits,
                            q4_affine_view *affine, q4_tensor_view *raw);
int engram_read_pack_rows(const packfmt *pack, q4_u32 layer, const int64_t *ids, q4_u32 count,
                          q4_u32 width, q4_u32 bits, void *dst, size_t bytes,
                          q4_affine_view *affine, q4_tensor_view *raw);

#ifdef __cplusplus
}
#endif
#endif
