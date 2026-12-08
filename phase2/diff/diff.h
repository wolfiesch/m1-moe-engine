#ifndef M1MOE_LAYER_DIFF_H
#define M1MOE_LAYER_DIFF_H

#include "fixture.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double maxabs;
    double rel_l2;
    double max_point_rel;
} diff_metrics;
typedef struct {
    diff_metrics kernel_math;   /* candidate minus packed oracle */
    diff_metrics quant_drift;    /* packed oracle minus BF16 oracle */
    diff_metrics total;          /* candidate minus BF16 oracle */
} diff_report;

enum { DIFF_OK = 0, DIFF_BUDGET = 1, DIFF_INPUT = 2 };

/* All tensors must have exactly the same shape. Candidate and packed oracle
 * must have the same storage dtype (BF16, F16 or F32); BF16 goldens must be
 * BF16. All values must be finite. Measure every element as double.
 * Pointwise relative error divides by max(abs(reference), point_floor).
 * Relative L2 divides by norm(reference). For either ratio 0/0 is 0,
 * nonzero/0 is infinite. Only kernel_math gates the supplied budget. */
int diff_layer(const fixture_tensor_view *candidate, const fixture_tensor_view *packed,
               const fixture_tensor_view *bf16, double point_floor, const diff_metrics *budget,
               diff_report *out, char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif
