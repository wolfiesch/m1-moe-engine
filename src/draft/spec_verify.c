#include "spec_verify.h"

#include <limits.h>

const char *sd_strerror(int status) {
    switch (status) {
    case SD_OK: return "ok";
    case SD_ERR_ARG: return "invalid argument";
    case SD_ERR_NAN: return "NaN logit";
    case SD_ERR_STATE: return "state ledger protocol or component failure";
    case SD_ERR_INCOMPATIBLE: return "draft not built for this target";
    case SD_ERR_CALLBACK: return "executor failed";
    case SD_ERR_CAPACITY: return "buffer too small";
    default: return "unknown status";
    }
}

/* Order-preserving integer key of a 16-bit float: sign-magnitude to a biased
 * scale, so -0 and +0 share a key and ties behave like float comparison. */
static inline uint32_t key16(uint16_t bits) {
    uint32_t mag = bits & 0x7FFFu;
    return (bits & 0x8000u) ? 0x8000u - mag : 0x8000u + mag;
}

static int argmax16(const uint16_t *v, size_t n, uint16_t nan_above, int32_t *out) {
    if (!v || !out || n == 0 || n > (size_t)INT32_MAX) return SD_ERR_ARG;
    uint32_t best_key = 0;
    size_t best = 0;
    for (size_t i = 0; i < n; i++) {
        if ((v[i] & 0x7FFFu) > nan_above) return SD_ERR_NAN;
        uint32_t k = key16(v[i]);
        if (i == 0 || k > best_key) { best_key = k; best = i; }
    }
    *out = (int32_t)best;
    return SD_OK;
}

int sd_argmax_f16(const uint16_t *logits, size_t n, int32_t *out) {
    return argmax16(logits, n, 0x7C00u, out);
}

int sd_argmax_bf16(const uint16_t *logits, size_t n, int32_t *out) {
    return argmax16(logits, n, 0x7F80u, out);
}

int sd_argmax_f32(const float *logits, size_t n, int32_t *out) {
    if (!logits || !out || n == 0 || n > (size_t)INT32_MAX) return SD_ERR_ARG;
    float best_v = 0;
    size_t best = 0;
    for (size_t i = 0; i < n; i++) {
        float x = logits[i];
        if (x != x) return SD_ERR_NAN;
        if (i == 0 || x > best_v) { best_v = x; best = i; }
    }
    *out = (int32_t)best;
    return SD_OK;
}

int sd_argmax_rows(sd_dtype dtype, const void *logits, size_t rows, size_t vocab,
                   size_t row_stride, int32_t *out) {
    if (!logits || !out || vocab == 0 || row_stride < vocab) return SD_ERR_ARG;
    if (rows && row_stride > SIZE_MAX / rows) return SD_ERR_ARG;
    for (size_t r = 0; r < rows; r++) {
        int st;
        switch (dtype) {
        case SD_DTYPE_F32: st = sd_argmax_f32((const float *)logits + r * row_stride, vocab, out + r); break;
        case SD_DTYPE_F16: st = sd_argmax_f16((const uint16_t *)logits + r * row_stride, vocab, out + r); break;
        case SD_DTYPE_BF16: st = sd_argmax_bf16((const uint16_t *)logits + r * row_stride, vocab, out + r); break;
        default: return SD_ERR_ARG;
        }
        if (st != SD_OK) return st;
    }
    return SD_OK;
}

int sd_is_eos(const sd_limits *lim, int32_t token) {
    if (!lim) return 0;
    for (uint32_t i = 0; i < lim->n_eos; i++)
        if (lim->eos[i] == token) return 1;
    return 0;
}

static int limits_ok(const sd_limits *lim) {
    return lim && (lim->n_eos == 0 || lim->eos);
}

int sd_plan_round(const sd_limits *lim, const sd_progress *prog, uint32_t requested_k,
                  uint32_t *k, int *stop) {
    if (!limits_ok(lim) || !prog || !k || !stop) return SD_ERR_ARG;
    *k = 0;
    if (prog->generated >= lim->max_new) { *stop = SD_STOP_LENGTH; return SD_OK; }
    if (prog->committed >= lim->max_positions) { *stop = SD_STOP_CONTEXT; return SD_OK; }
    uint64_t room = lim->max_positions - prog->committed;   /* >= 1 */
    uint64_t remaining = lim->max_new - prog->generated;    /* >= 1 */
    uint64_t cap = (room < remaining ? room : remaining) - 1;
    *k = (uint32_t)(cap < requested_k ? cap : requested_k);
    *stop = SD_STOP_NONE;
    return SD_OK;
}

int sd_verify(const int32_t *draft, uint32_t k, const int32_t *target, const sd_limits *lim,
              uint64_t remaining_new, int32_t *out, sd_verdict *v) {
    if (!limits_ok(lim) || !target || !out || !v || (k && !draft) || remaining_new == 0 || k == UINT32_MAX)
        return SD_ERR_ARG;
    uint32_t matched = 0;
    while (matched < k && draft[matched] == target[matched]) matched++;
    /* Emitted tokens are target[0 .. m-1]: accepted drafts equal the target by
     * definition and the last one is the target's own correction or bonus. */
    uint64_t m_max = (uint64_t)matched + 1;
    if (m_max > remaining_new) m_max = remaining_new;
    uint32_t m = 0;
    int stop = SD_STOP_NONE;
    while (m < m_max) {
        int32_t t = target[m];
        out[m] = t;
        m++;
        if (sd_is_eos(lim, t)) { stop = SD_STOP_EOS; break; }
    }
    if (stop == SD_STOP_NONE && (uint64_t)m == remaining_new) stop = SD_STOP_LENGTH;
    v->drafted = k;
    v->matched = matched;
    v->first_mismatch = matched;
    v->mismatch = matched < k;
    v->emitted = m;
    v->keep = m;
    v->pending = out[m - 1];
    v->stop = stop;
    return SD_OK;
}

int sd_verify_logits(sd_dtype dtype, const void *logits, size_t vocab, size_t row_stride,
                     const int32_t *draft, uint32_t k, const sd_limits *lim,
                     uint64_t remaining_new, int32_t *out, sd_verdict *verdict) {
    if (!out || k == UINT32_MAX) return SD_ERR_ARG;
    int st = sd_argmax_rows(dtype, logits, (size_t)k + 1, vocab, row_stride, out);
    if (st != SD_OK) return st;
    return sd_verify(draft, k, out, lim, remaining_new, out, verdict); /* out aliases target */
}
