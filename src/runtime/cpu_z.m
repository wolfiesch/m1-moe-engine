#define ACCELERATE_NEW_LAPACK 1
#import "cpu_z.h"
#import <Accelerate/Accelerate.h>
#include <time.h>

uint64_t m1_cpu_z_submit(M1CpuAssist *assist, id<MTLCommandBuffer> cb,
                         id<MTLBuffer> x, NSUInteger xOffset, id<MTLBuffer> w, NSUInteger wOffset,
                         id<MTLBuffer> z, NSUInteger zOffset, uint32_t rows, uint32_t n, uint32_t k,
                         _Atomic uint64_t *busyNs) {
    dispatch_block_t job = ^{
        const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)rows, (int)n, (int)k, 1.0f,
                    (const float *)((const char *)x.contents + xOffset), (int)k,
                    (const float *)((const char *)w.contents + wOffset), (int)k, 0.0f,
                    (float *)((char *)z.contents + zOffset), (int)n);
        if (busyNs) atomic_fetch_add_explicit(busyNs, clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0, memory_order_relaxed);
    };
    return cb ? [assist submit:job afterCommandBuffer:cb] : [assist submit:job];
}
