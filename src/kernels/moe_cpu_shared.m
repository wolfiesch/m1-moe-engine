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

#if defined(__aarch64__)
#include <arm_neon.h>

/* Interleave the two 2-bit planes into 64 codes. Match split_expand's single
 * rounding to half after the FP32 affine transform, then widen for SGEMM. */
static void expand_group(const uint8_t *hi, const uint8_t *lo, float scale, float bias, float *dst) {
    const uint8x16_t h = vld1q_u8(hi), l = vld1q_u8(lo);
    const uint8x16_t mask = vdupq_n_u8(0x33), nibble = vdupq_n_u8(15);
    const uint8x16_t even = vorrq_u8(vshlq_n_u8(vandq_u8(h, mask), 2), vandq_u8(l, mask));
    const uint8x16_t odd = vorrq_u8(vbicq_u8(h, mask), vshrq_n_u8(vbicq_u8(l, mask), 2));
    const uint8x16x4_t fields = {{vandq_u8(even, nibble), vandq_u8(odd, nibble),
                                   vshrq_n_u8(even, 4), vshrq_n_u8(odd, 4)}};
    uint8_t codes[64];
    vst4q_u8(codes, fields);
    for (unsigned i = 0; i < 64; i += 8) {
        const float16x8_t v = vcvtq_f16_u16(vmovl_u8(vld1_u8(codes + i)));
        const float32x4_t a = vfmaq_n_f32(vdupq_n_f32(bias), vcvt_f32_f16(vget_low_f16(v)), scale);
        const float32x4_t b = vfmaq_n_f32(vdupq_n_f32(bias), vcvt_f32_f16(vget_high_f16(v)), scale);
        vst1q_f32(dst + i, vcvt_f32_f16(vcvt_f16_f32(a)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vcvt_f16_f32(b)));
    }
}

bool moe_cpu_routed_add(const q4bp_geometry *g, const uint8_t *hi, const uint8_t *lo,
                        const float *input, float *shared_out, const uint32_t *tokens, const float *weights,
                        uint32_t count, float *work, float *scratch) {
    const size_t h = g->hidden, s = g->inter;
    float *down = work + 2 * h * s, *rows = down + h * s, *ones = rows + count * h;
    /* Gate and up alternate on disk, but the CPU epilogue takes two contiguous halves.
     * The gate/up plane has twice the work of the down plane. */
    dispatch_apply(6, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t part) {
        const bool gu = part < 4;
        const q4bp_matrix m = gu ? g->gate_up : g->down;
        const size_t shard = gu ? part : part - 4, n = gu ? 4 : 2;
        const __fp16 *scale = (const __fp16 *)(hi + m.scale.offset);
        const __fp16 *bias = (const __fp16 *)(hi + m.bias.offset);
        for (size_t r = shard * m.rows / n; r < (shard + 1) * m.rows / n; ++r) {
            float *w = gu ? work + (r / 2 + (r & 1) * s) * h : down + r * s;
            for (size_t c = 0; c < m.cols; c += 64) {
                const size_t i = r * m.cols + c;
                expand_group(hi + m.hi.offset + i / 4, lo + m.lo.offset + i / 4, scale[i / 64], bias[i / 64], w + c);
            }
        }
    });
    uint32x4_t peak = vdupq_n_u32(0);
    for (uint32_t r = 0; r < count; ++r) {
        const float *src = input + h * tokens[r];
        ones[r] = 1;
        for (size_t i = 0; i < h; i += 4) {
            const float32x4_t v = vld1q_f32(src + i);
            peak = vmaxq_u32(peak, vreinterpretq_u32_f32(vabsq_f32(v)));
            vst1q_f32(rows + h * r + i, vcvt_f32_f16(vcvt_f16_f32(v)));
        }
    }
    if (vmaxvq_u32(peak) > 0x477fe000u) return false; /* abs > 65504, including NaN and infinity */
    /* Each block finishes reading its input before writing those same rows.
     * Keep the intermediate activation in FP32, as in the shared CPU expert. */
    const moe_cpu_shared_job job = {
        .input = rows, .gate_up = work, .down = down, .gate = ones, .output = rows,
        .scratch = scratch, .tokens = count, .hidden = g->hidden, .shared = g->inter,
    };
    moe_cpu_shared_expert(&job);
    for (uint32_t r = 0; r < count; ++r) {
        float *dst = shared_out + h * tokens[r];
        for (size_t i = 0; i < h; i += 4)
            vst1q_f32(dst + i, vfmaq_n_f32(vld1q_f32(dst + i), vld1q_f32(rows + h * r + i), weights[r]));
    }
    return true;
}
#endif
