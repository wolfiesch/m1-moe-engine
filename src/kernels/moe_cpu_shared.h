#ifndef M1MOE_KERNEL_MOE_CPU_SHARED_H
#define M1MOE_KERNEL_MOE_CPU_SHARED_H

#include <stddef.h>
#include "../../include/q4_contract.h"
#include "../../include/q4_bitplanes.h"

/* The shared expert of a prefill chunk on the CPU, for the dense form that moe_encode_shared_decode prepares:
 *   proj = input * gate_up^T                      (FP32 GEMM, [tokens, 2 * shared])
 *   act[t][j] = silu(proj[t][j]) * proj[t][shared + j] * gate[t]
 *   output = act * down^T                         (FP32 GEMM, [tokens, hidden])
 * It is the arithmetic of moe_stream_dense_shared_act and the two GEMMs, with Accelerate's SGEMM and vForce's exp
 * in place of the GPU's, so its results differ from the GPU's by FP32 rounding only. Rows are processed in blocks
 * of MOE_CPU_SHARED_BLOCK_ROWS to keep the projection resident in cache, and the blocks are split over up to
 * MOE_CPU_SHARED_THREADS threads, because an SGEMM of this size runs on one core. */
enum { MOE_CPU_SHARED_BLOCK_ROWS = 256, MOE_CPU_SHARED_THREADS = 3 };

typedef struct {
    const float *input;   /* [tokens][hidden] */
    const float *gate_up; /* [2 * shared][hidden]: shared gate rows, then shared up rows */
    const float *down;    /* [hidden][shared] */
    const float *gate;    /* [tokens]: sigmoid of the shared router logit */
    float *output;        /* [tokens][hidden], overwritten */
    float *scratch;       /* moe_cpu_shared_scratch_floats(shared) floats, private to the call */
    q4_u32 tokens, hidden, shared;
} moe_cpu_shared_job;

size_t moe_cpu_shared_scratch_floats(q4_u32 shared);
void moe_cpu_shared_expert(const moe_cpu_shared_job *job);

/* One exact split expert at a time: decoded weights, gathered rows (overwritten by
 * the down product) and unit gates. Reuse the shared expert's per-thread scratch. */
static inline size_t moe_cpu_routed_floats(size_t rows, size_t hidden, size_t inter) {
    return 3 * hidden * inter + rows * (hidden + 1);
}

#if defined(__aarch64__)
/* Returns false if a gathered input would overflow FP16. The caller holds the
 * exact high/low slot until the weighted output has been added to shared_out. */
bool moe_cpu_routed_add(const q4bp_geometry *geometry, const uint8_t *hi, const uint8_t *lo,
                        const float *input, float *shared_out, const uint32_t *tokens, const float *weights,
                        uint32_t count, float *work, float *scratch);
#endif

#endif
