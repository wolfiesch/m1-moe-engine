#import "moe_cpu_shared.h"

#include <dispatch/dispatch.h>

#define ACCELERATE_NEW_LAPACK 1 /* the current CBLAS headers: the legacy ones are deprecated */
#import <Accelerate/Accelerate.h>

static const size_t BlockRows = MOE_CPU_SHARED_BLOCK_ROWS;

static size_t thread_scratch_floats(q4_u32 shared) {
    /* The gate/up projection of a block, then its activation, then one row of exp() input. */
    return BlockRows * 3 * (size_t)shared + shared;
}

size_t moe_cpu_shared_scratch_floats(q4_u32 shared) {
    return MOE_CPU_SHARED_THREADS * thread_scratch_floats(shared);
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

/* Rows [first, last) of the job, using the given private scratch. */
static void shared_expert_rows(const moe_cpu_shared_job *job, size_t first, size_t last, float *scratch) {
    const size_t hidden = job->hidden, shared = job->shared, ld = 2 * shared;
    float *proj = scratch;
    float *act = proj + BlockRows * ld;
    float *tmp = act + BlockRows * shared;
    for (; first < last; first += BlockRows) {
        const size_t rows = MIN(BlockRows, last - first);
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

void moe_cpu_shared_expert(const moe_cpu_shared_job *job) {
    const size_t blocks = ((size_t)job->tokens + BlockRows - 1) / BlockRows;
    const size_t threads = MIN((size_t)MOE_CPU_SHARED_THREADS, blocks);
    if (threads <= 1) {
        shared_expert_rows(job, 0, job->tokens, job->scratch);
        return;
    }
    /* Row ranges of whole blocks, one per thread: each runs its own SGEMMs. */
    const size_t perThread = thread_scratch_floats(job->shared);
    dispatch_apply(threads, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k) {
        const size_t first = blocks * k / threads * BlockRows;
        const size_t last = MIN((size_t)job->tokens, blocks * (k + 1) / threads * BlockRows);
        shared_expert_rows(job, first, last, job->scratch + k * perThread);
    });
}
