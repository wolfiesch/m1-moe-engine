#include "diff.h"
#include "../../src/packfmt/internal.h"

#include <math.h>
#include <string.h>

static uint16_t le16(const unsigned char *p) { return (uint16_t)(p[0] | ((uint16_t)p[1] << 8)); }

static double decode(const unsigned char *p, uint32_t dtype) {
    if (dtype == Q4_DTYPE_F16) {
        const uint16_t bits = le16(p);
        const unsigned exp = (bits >> 10) & 31, frac = bits & 1023;
        const double magnitude = exp == 31 ? (frac ? NAN : INFINITY) :
                                 exp == 0 ? ldexp((double)frac, -24) : ldexp((double)(1024 + frac), (int)exp - 25);
        return bits & 0x8000 ? -magnitude : magnitude;
    }
    const uint32_t bits = dtype == Q4_DTYPE_BF16 ? (uint32_t)le16(p) << 16 :
                          le16(p) | ((uint32_t)le16(p + 2) << 16);
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static bool dense_float(const fixture_tensor_view *v, uint64_t *elements) {
    if (!v || !v->data || !pf_float_dtype(v->tensor.dtype) || v->tensor.rank > Q4_MAX_RANK) return false;
    const uint32_t itemsize = pf_itemsize(v->tensor.dtype);
    uint64_t expected = itemsize;
    for (uint32_t i = v->tensor.rank; i-- > 0;) {
        if (v->tensor.strides[i] != expected || !pf_mul(expected, v->tensor.shape[i], &expected)) return false;
    }
    if (!expected || v->tensor.range.bytes != expected || expected > SIZE_MAX) return false;
    *elements = expected / itemsize;
    return true;
}

static bool same_shape(const q4_tensor_view *a, const q4_tensor_view *b) {
    return a->rank == b->rank && !memcmp(a->shape, b->shape, a->rank * sizeof a->shape[0]);
}

static double ratio(double n, double d) { return d == 0 ? (n == 0 ? 0 : INFINITY) : n / d; }

static void measure(diff_metrics *m, double candidate, double ref, double point_floor) {
    const double d = candidate - ref, a = fabs(d);
    m->maxabs = fmax(m->maxabs, a);
    m->max_point_rel = fmax(m->max_point_rel, ratio(a, fmax(fabs(ref), point_floor)));
    m->rel_l2 += d * d;
}

static bool nonnegative_finite(double d) { return isfinite(d) && d >= 0; }

int diff_layer(const fixture_tensor_view *candidate, const fixture_tensor_view *packed,
               const fixture_tensor_view *bf16, double point_floor, const diff_metrics *budget,
               diff_report *out, char *error, size_t error_size) {
    if (error && error_size) *error = 0;
    if (!out || !budget || !nonnegative_finite(point_floor) || !nonnegative_finite(budget->maxabs) ||
        !nonnegative_finite(budget->rel_l2) || !nonnegative_finite(budget->max_point_rel))
        return pf_error(error, error_size, DIFF_INPUT, "missing output or invalid numerical budget / relative floor");
    uint64_t count, packed_count, bf16_count;
    if (!dense_float(candidate, &count) || !dense_float(packed, &packed_count) || !dense_float(bf16, &bf16_count) ||
        candidate->tensor.dtype != packed->tensor.dtype || bf16->tensor.dtype != Q4_DTYPE_BF16 ||
        !same_shape(&candidate->tensor, &packed->tensor) || !same_shape(&candidate->tensor, &bf16->tensor))
        return pf_error(error, error_size, DIFF_INPUT, "expected nonempty dense tensors with exact shape and candidate/packed dtype; golden must be BF16");
    *out = (diff_report){0};
    const uint32_t dtype = candidate->tensor.dtype, n = pf_itemsize(dtype);
    const unsigned char *c = candidate->data, *p = packed->data, *b = bf16->data;
    double packed_norm2 = 0, bf16_norm2 = 0;
    for (uint64_t i = 0; i < count; ++i, c += n, p += n, b += 2) {
        const double cv = decode(c, dtype), pv = decode(p, dtype), bv = decode(b, Q4_DTYPE_BF16);
        if (!isfinite(cv) || !isfinite(pv) || !isfinite(bv))
            return pf_error(error, error_size, DIFF_INPUT, "%s has NaN/Inf at flat element %llu",
                            !isfinite(cv) ? "candidate" : !isfinite(pv) ? "packed oracle" : "BF16 oracle",
                            (unsigned long long)i);
        measure(&out->kernel_math, cv, pv, point_floor);
        measure(&out->quant_drift, pv, bv, point_floor);
        measure(&out->total, cv, bv, point_floor);
        packed_norm2 += pv * pv;
        bf16_norm2 += bv * bv;
    }
    out->kernel_math.rel_l2 = ratio(sqrt(out->kernel_math.rel_l2), sqrt(packed_norm2));
    const double bf16_norm = sqrt(bf16_norm2);
    out->quant_drift.rel_l2 = ratio(sqrt(out->quant_drift.rel_l2), bf16_norm);
    out->total.rel_l2 = ratio(sqrt(out->total.rel_l2), bf16_norm);
    const diff_metrics math = out->kernel_math;
    if (math.maxabs > budget->maxabs || math.rel_l2 > budget->rel_l2 || math.max_point_rel > budget->max_point_rel)
        return pf_error(error, error_size, DIFF_BUDGET, "kernel math exceeds budget");
    return DIFF_OK;
}
