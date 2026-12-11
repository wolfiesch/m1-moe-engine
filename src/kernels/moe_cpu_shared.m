#import "moe_cpu_shared.h"

#define ACCELERATE_NEW_LAPACK 1 /* the current CBLAS headers: the legacy ones are deprecated */
#import <Accelerate/Accelerate.h>

static const size_t BlockRows = MOE_CPU_SHARED_BLOCK_ROWS;

size_t moe_cpu_shared_scratch_floats(q4_u32 shared) {
    /* The gate/up projection of a block, then its activation, then one row of exp() input. */
    return BlockRows * 3 * (size_t)shared + shared;
}

/* act = ((g * sigmoid(g)) * up) * gate with sigmoid(g) = 1 / (1 + exp(-g)), the GPU kernel's expression. */
static void swiglu_row(const float *g, const float *up, float gate, float *act, float *tmp, int n) {
    vDSP_vneg(g, 1, tmp, 1, (vDSP_Length)n);
    vvexpf(tmp, tmp, &n);
    const float one = 1.0f;
    vDSP_vsadd(tmp, 1, &one, tmp, 1, (vDSP_Length)n);
    vDSP_vdiv(tmp, 1, g, 1, act, 1, (vDSP_Length)n); /* act = g / (1 + exp(-g)) */
    vDSP_vmul(act, 1, up, 1, act, 1, (vDSP_Length)n);
    vDSP_vsmul(act, 1, &gate, act, 1, (vDSP_Length)n);
}

void moe_cpu_shared_expert(const moe_cpu_shared_job *job) {
    const size_t hidden = job->hidden, shared = job->shared, ld = 2 * shared;
    float *proj = job->scratch;
    float *act = proj + BlockRows * ld;
    float *tmp = act + BlockRows * shared;
    for (size_t first = 0; first < job->tokens; first += BlockRows) {
        const size_t rows = MIN(BlockRows, (size_t)job->tokens - first);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)rows, (int)ld, (int)hidden, 1.0f,
                    job->input + first * hidden, (int)hidden, job->gate_up, (int)hidden, 0.0f, proj, (int)ld);
        for (size_t r = 0; r < rows; ++r) {
            const float *p = proj + r * ld;
            swiglu_row(p, p + shared, job->gate[first + r], act + r * shared, tmp, (int)shared);
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)rows, (int)hidden, (int)shared, 1.0f,
                    act, (int)shared, job->down, (int)shared, 0.0f, job->output + first * hidden, (int)hidden);
    }
}
