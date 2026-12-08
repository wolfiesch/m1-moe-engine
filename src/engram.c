#include "engram.h"

#include <errno.h>
#include <string.h>
#include <unistd.h>

int engram_hash_rows(const engram_hash_spec *s, const int64_t *tokens, size_t count,
                     const int64_t *history, size_t history_count, const q4_u8 *valid,
                     int64_t *rows) {
    if (!s || !s->multipliers || !s->vocab_sizes || !s->offsets || s->eos_token < 0 ||
        s->ngram_size < 2 || !s->heads_per_ngram || (count && (!tokens || !rows)) ||
        (history_count && !history)) return PACKFMT_INVALID;
    const size_t heads = (size_t)(s->ngram_size - 1) * s->heads_per_ngram;
    if (count > SIZE_MAX / sizeof(*rows) / heads) return PACKFMT_INVALID;
    for (size_t h = 0; h < heads; ++h) {
        if (s->vocab_sizes[h] <= 0 || s->offsets[h] < 0 ||
            s->offsets[h] > INT64_MAX - (s->vocab_sizes[h] - 1)) return PACKFMT_INVALID;
    }
    for (size_t t = 0; t < count; ++t) {
        const int64_t current = valid && !valid[t] ? s->eos_token : tokens[t];
        if (current < 0) return PACKFMT_INVALID;
        /* Products of real token IDs and checkpoint multipliers fit signed I64.
         * Unsigned multiplication also gives defined wraparound like Torch. */
        uint64_t mixed = (uint64_t)current * (uint64_t)s->multipliers[0];
        bool cut = false;
        size_t h = 0;
        for (size_t j = 1; j < s->ngram_size; ++j) {
            int64_t prev = -1;
            if (!cut) {
                if (j <= t) prev = valid && !valid[t-j] ? s->eos_token : tokens[t-j];
                else if (j-t <= history_count) prev = history[history_count-(j-t)];
                cut = prev < 0 || prev == s->eos_token;
            }
            mixed ^= (uint64_t)(cut ? s->eos_token : prev) * (uint64_t)s->multipliers[j];
            for (q4_u32 g = 0; g < s->heads_per_ngram; ++g, ++h) {
                const uint64_t vocab = (uint64_t)s->vocab_sizes[h];
                /* torch.remainder is nonnegative, even if a wrapped product is negative. */
                const bool negative = mixed >> 63;
                uint64_t mod = (negative ? 0-mixed : mixed) % vocab;
                if (negative && mod) mod = vocab-mod;
                rows[t*heads+h] = (int64_t)mod + s->offsets[h];
            }
        }
    }
    return PACKFMT_OK;
}

int engram_sparse_indices(const int64_t *ids, size_t count, const int64_t *available,
                          q4_u32 available_count, q4_u32 *indices) {
    if ((count && (!ids || !indices)) || (available_count && !available)) return PACKFMT_INVALID;
    for (size_t i = 0; i < count; ++i) {
        q4_u32 lo = 0, hi = available_count;
        while (lo < hi) {
            const q4_u32 mid = lo + (hi-lo)/2;
            if (available[mid] < ids[i]) lo = mid+1; else hi = mid;
        }
        if (lo == available_count || available[lo] != ids[i]) return PACKFMT_NOT_FOUND;
        indices[i] = lo;
    }
    return PACKFMT_OK;
}

static size_t row_bytes(q4_u32 width, q4_u32 bits) {
    if (!width) return 0;
    if (bits == 16) return (size_t)width * sizeof(q4_bf16_bits);
    if (width % Q4_GROUP_SIZE || (bits != 4 && bits != 5 && bits != 6 && bits != 8)) return 0;
    return (size_t)width*bits/8 + 2*(width/Q4_GROUP_SIZE)*sizeof(q4_f16_bits);
}

size_t engram_row_batch_bytes(q4_u32 count, q4_u32 width, q4_u32 bits) {
    const size_t stride = row_bytes(width, bits);
    return stride && stride <= Q4_ENGRAM_PAGE_BYTES && count <= SIZE_MAX/stride ? count*stride : 0;
}

static int read_row(const packfmt_engram_view *v, q4_u8 *dst) {
    size_t n = 0;
    while (n < v->row.bytes) {
        const ssize_t got = pread(v->fd, dst+n, v->row.bytes-n, (off_t)(v->row.offset+n));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return PACKFMT_IO;
        n += (size_t)got;
    }
    return PACKFMT_OK;
}

int engram_row_batch_layout(q4_u32 count, q4_u32 width, q4_u32 bits,
                            q4_affine_view *affine, q4_tensor_view *raw) {
    const size_t need = engram_row_batch_bytes(count,width,bits);
    if (!need || !affine || !raw) return PACKFMT_INVALID;
    const size_t q = (size_t)width*bits/8, q_total = q*count;
    const size_t sb_total = (size_t)(width/Q4_GROUP_SIZE)*sizeof(q4_f16_bits)*count;
    *affine = (q4_affine_view){0};
    *raw = (q4_tensor_view){0};
    if (bits != 16) {
        *affine = (q4_affine_view){.rows=count, .cols=width, .bits=bits, .group=Q4_GROUP_SIZE,
                                  .q={0,q_total}, .scale={q_total,sb_total},
                                  .bias={q_total+sb_total,sb_total}};
    } else {
        *raw = (q4_tensor_view){.dtype=Q4_DTYPE_BF16, .rank=2, .shape={count,width},
                               .strides={q,sizeof(q4_bf16_bits)}, .range={0,need}};
    }
    return PACKFMT_OK;
}

int engram_read_pack_rows(const packfmt *pack, q4_u32 layer, const int64_t *ids, q4_u32 count,
                          q4_u32 width, q4_u32 bits, void *dst, size_t bytes,
                          q4_affine_view *affine, q4_tensor_view *raw) {
    const size_t need = engram_row_batch_bytes(count, width, bits);
    if (!pack || !ids || !dst || !affine || !raw || !need || bytes < need) return PACKFMT_INVALID;
    const bool packed = bits != 16;
    const size_t q = (size_t)width*bits/8;
    const size_t sb = (width/Q4_GROUP_SIZE)*sizeof(q4_f16_bits);
    const size_t q_total = q*count, sb_total = sb*count;
    q4_u8 record[Q4_ENGRAM_PAGE_BYTES];
    q4_u8 *base = dst;
    for (q4_u32 i = 0; i < count; ++i) {
        if (ids[i] < 0) return PACKFMT_INVALID;
        packfmt_engram_view view;
        int rc = packfmt_engram_row(pack, layer, (uint64_t)ids[i], &view);
        if (rc) return rc;
        if (view.is_affine != packed || view.tensor.shape[0] != width ||
            (packed && view.affine.bits != bits)) return PACKFMT_INVALID;
        rc = read_row(&view, packed ? record : base+i*q);
        if (rc) return rc;
        if (packed) {
            memcpy(base+i*q, record+(view.affine.q.offset-view.row.offset), q);
            memcpy(base+q_total+i*sb, record+(view.affine.scale.offset-view.row.offset), sb);
            memcpy(base+q_total+sb_total+i*sb, record+(view.affine.bias.offset-view.row.offset), sb);
        }
    }
    return engram_row_batch_layout(count,width,bits,affine,raw);
}
