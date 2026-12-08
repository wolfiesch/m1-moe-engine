#ifndef M1MOE_PHASE2_TEST_SUPPORT_H
#define M1MOE_PHASE2_TEST_SUPPORT_H

#import "../../../src/kernels/moe.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

__attribute__((format(printf, 2, 3)))
static inline void require(bool ok, const char *format, ...) {
    if (ok) return;
    va_list args;
    va_start(args, format);
    fputs("FAIL: ", stderr);
    vfprintf(stderr, format, args);
    fputc('\n', stderr);
    va_end(args);
    exit(EXIT_FAILURE);
}

static inline void *contents_at(id<MTLBuffer> buffer, NSUInteger offset) {
    return (uint8_t *)buffer.contents + offset;
}

static inline id<MTLBuffer> buffer(id<MTLDevice> device, NSUInteger bytes) {
    id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    require(b != nil, "could not allocate %zu-byte Metal buffer", bytes);
    return b;
}

static inline id<MTLLibrary> load_library(id<MTLDevice> device, const char *path) {
    require(device != nil, "no Metal device");
    NSError *err = nil;
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    id<MTLLibrary> lib = [device newLibraryWithURL:url error:&err];
    require(lib != nil, "library: %s", err.localizedDescription.UTF8String ?: "unknown error");
    return lib;
}

static inline M1MoE *make_moe(id<MTLDevice> device, id<MTLLibrary> lib, const moe_resident_views *views,
                               q4_u32 intermediate) {
    NSError *error = nil;
    M1MoE *moe = moe_create(device, lib, views, intermediate, &error);
    require(moe != nil, "MoE pipeline: %s", error.localizedDescription.UTF8String ?: "unknown error");
    return moe;
}

static inline moe_workspace layout(M1MoE *moe, q4_u32 tokens) {
    moe_workspace w;
    require(moe_workspace_layout(moe, tokens, &w), "workspace layout failed");
    return w;
}

static inline q4_range reserve(NSUInteger *cursor, q4_u64 bytes, NSUInteger alignment) {
    *cursor = (*cursor + alignment - 1) & ~(alignment - 1);
    q4_range range = {*cursor, bytes};
    *cursor += bytes;
    return range;
}

static inline q4_affine_view affine_layout(NSUInteger *cursor, q4_u32 rows, q4_u32 cols, q4_u32 bits) {
    q4_u64 n = (q4_u64)rows * cols;
    q4_u64 meta = n / Q4_GROUP_SIZE * sizeof(q4_f16_bits);
    q4_u64 codes = n * bits / 8;
    q4_range q = reserve(cursor, codes, codes >= (1u << 20) ? Q4_FILE_PAGE_BYTES : 256);
    q4_range scale = reserve(cursor, meta, 256);
    q4_range bias = reserve(cursor, meta, 256);
    return (q4_affine_view){rows, cols, bits, Q4_GROUP_SIZE, q, scale, bias};
}

// phase1/pack/FORMAT.md §§4–6. Shapes and bit widths match the L00 fixture.
static inline moe_resident_views resident_layout(NSUInteger *cursor, moe_shape s) {
    moe_resident_views v;
    v.router = affine_layout(cursor, s.experts, s.hidden, 8);
    v.shared_gate = affine_layout(cursor, s.shared_intermediate, s.hidden, 4);
    v.shared_up = affine_layout(cursor, s.shared_intermediate, s.hidden, 4);
    v.shared_down = affine_layout(cursor, s.hidden, s.shared_intermediate, 4);
    v.shared_router = affine_layout(cursor, 1, s.hidden, 4);
    return v;
}

static inline moe_expert_view expert_layout(NSUInteger *cursor, moe_shape s) {
    reserve(cursor, 0, Q4_FILE_PAGE_BYTES);
    moe_expert_view v;
    v.gate_up = affine_layout(cursor, 2 * s.intermediate, s.hidden, 4);
    v.down = affine_layout(cursor, s.hidden, s.intermediate, 4);
    reserve(cursor, 0, Q4_FILE_PAGE_BYTES);
    return v;
}

static inline void finish_before(id<MTLCommandBuffer> cmd, id<MTLComputeCommandEncoder> e,
                                 uint64_t timeout_ns) {
    [e endEncoding];
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    [cmd addCompletedHandler:^(__unused id<MTLCommandBuffer> completed) { dispatch_semaphore_signal(done); }];
    [cmd commit];
    require(dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, timeout_ns)) == 0,
            "Metal command timed out");
    require(cmd.status == MTLCommandBufferStatusCompleted, "Metal command: %s",
            cmd.error.localizedDescription.UTF8String ?: "did not complete");
}

static inline void finish(id<MTLCommandBuffer> cmd, id<MTLComputeCommandEncoder> e) {
    finish_before(cmd, e, 5 * NSEC_PER_SEC);
}
#endif
