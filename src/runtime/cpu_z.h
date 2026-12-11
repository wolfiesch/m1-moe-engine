#ifndef M1MOE_RUNTIME_CPU_Z_H
#define M1MOE_RUNTIME_CPU_Z_H

#import "cpu_assist.h"
#include <stdatomic.h>

NS_ASSUME_NONNULL_BEGIN

/* One CPU job of the streaming prefill: z[rows, n] = x[rows, k] . w[n, k]^T, FP32 row-major, with the Accelerate
 * GEMM. x, w and z are read and written in place; they must be in shared storage and are retained by the job until
 * it finishes, and nothing may touch z or write x or w until the job's ticket has been joined. `busyNs` (optional)
 * is increased by the time the GEMM ran. Pass `cb` to start the job when the GPU reaches the end of what is already
 * encoded in it (no encoder open), or nil to start it at once. Returns the ticket. */
uint64_t m1_cpu_z_submit(M1CpuAssist *assist, id<MTLCommandBuffer> _Nullable cb,
                         id<MTLBuffer> x, NSUInteger xOffset, id<MTLBuffer> w, NSUInteger wOffset,
                         id<MTLBuffer> z, NSUInteger zOffset, uint32_t rows, uint32_t n, uint32_t k,
                         _Atomic uint64_t *_Nullable busyNs);

NS_ASSUME_NONNULL_END
#endif
