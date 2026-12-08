#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif

#import "../../../src/cache/slab.h"

#include <assert.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const uint64_t stride = 1769472;  /* FORMAT.md §6 */

static q4_slab_options options(unsigned slots) {
    return (q4_slab_options){.mem_budget_bytes = (uint64_t)slots * stride + 512 * 1024,
                             .resident_bytes = 64 * 1024, .state_bytes = 32 * 1024,
                             .scratch_bytes = 16 * 1024, .io_workers = 2, .gpu_pins = 1};
}

static void budget_test(void) {
    char why[100];
    uint64_t n = 0;
    assert(!q4_slab_parse_budget("4.5GB", &n, why, sizeof why) && n == 4500000000ULL && !why[0]);
    assert(!q4_slab_parse_budget("4.5GiB", &n, why, sizeof why) && n == 4831838208ULL);
    assert(!q4_slab_parse_budget("1.9999999999999999999999KiB", &n, why, sizeof why) && n == 2047);
    assert(!q4_slab_parse_budget("18446744073709551615B", &n, why, sizeof why) && n == UINT64_MAX);
    assert(q4_slab_parse_budget("18446744073709551616", &n, why, sizeof why) == ERANGE && why[0]);
    assert(q4_slab_parse_budget("17179869184GiB", &n, NULL, 0) == ERANGE);
    assert(q4_slab_parse_budget("0.0001KiB", &n, NULL, 0) == EINVAL);
    assert(q4_slab_parse_budget("-1GB", &n, NULL, 0) == EINVAL);
    assert(q4_slab_parse_budget("4GB extra", &n, NULL, 0) == EINVAL);
    q4_slab_options o = options(2);
    q4_slab_plan_info plan;
    assert(!q4_slab_plan(&o, stride, &plan));
    assert(plan.slots == 2 && plan.reserved_total == 112 * 1024 && plan.slab_bytes == 2 * stride);
    assert(plan.free_for_cache == o.mem_budget_bytes - plan.reserved_total);
    o.mem_budget_bytes = plan.reserved_total + plan.slab_bytes + plan.metadata_bytes;
    assert(!q4_slab_plan(&o, stride, &plan) && plan.slots == 2);
    --o.mem_budget_bytes;
    assert(!q4_slab_plan(&o, stride, &plan) && plan.slots == 1);
    o.mem_budget_bytes = o.resident_bytes + o.state_bytes + o.scratch_bytes + stride;
    assert(q4_slab_plan(&o, stride, &plan) == ENOSPC);
    assert(q4_slab_plan(&o, 0, &plan) == EINVAL);
    assert(q4_slab_plan(&o, UINT64_MAX, &plan) == EOVERFLOW);
    o.resident_bytes = UINT64_MAX;
    assert(q4_slab_plan(&o, stride, &plan) == EOVERFLOW);
}

static q4_slab *make_slab(packfmt *pack, id<MTLDevice> dev, unsigned slots) {
    q4_slab *s = NULL;
    q4_slab_options o = options(slots);
    int rc = q4_slab_create(pack, dev, &o, &s);
    if (rc != (slots ? 0 : ENOSPC)) fprintf(stderr, "create: %s\n", strerror(rc));
    assert(rc == (slots ? 0 : ENOSPC));
    if (slots) {
        q4_slab_sizes sizes = q4_slab_get_sizes(s);
        assert(sizes.slots == slots && sizes.slot_bytes == stride && sizes.slab_bytes == slots * stride);
        assert(sizes.reserved_bytes + sizes.metadata_bytes + sizes.slab_bytes <= o.mem_budget_bytes);
        id<MTLBuffer> b = q4_slab_buffer(s);
        assert(b.length == slots * stride && b.storageMode == MTLStorageModeShared);
        assert(((uintptr_t)b.contents % Q4_FILE_PAGE_BYTES) == 0);
    } else assert(!s);
    return s;
}

static id<MTLBuffer> expected_expert(packfmt *pack, id<MTLDevice> dev,
                                    uint32_t layer, uint32_t expert, const q4_slab_lease *lease) {
    packfmt_expert_view disk;
    assert(!packfmt_expert(pack, layer, false, expert, &disk));
    assert(disk.blob.offset == Q4_FILE_PAGE_BYTES + expert * stride);
    assert(disk.blob.bytes == stride && !packfmt_verify_expert(&disk));
    assert(lease->blob.bytes == stride);
    const q4_affine_view views[] = {lease->gate_up, lease->down};
    const q4_affine_view disks[] = {disk.gate_up, disk.down};
    for (unsigned i = 0; i < 2; ++i) {
        assert(views[i].rows == disks[i].rows && views[i].cols == disks[i].cols);
        const q4_range ranges[] = {views[i].q, views[i].scale, views[i].bias};
        const q4_range sources[] = {disks[i].q, disks[i].scale, disks[i].bias};
        for (unsigned j = 0; j < 3; ++j) {
            assert(ranges[j].offset - lease->blob.offset == sources[j].offset - disk.blob.offset);
            assert(ranges[j].bytes == sources[j].bytes);
        }
    }
    id<MTLBuffer> expected = [dev newBufferWithLength:stride options:MTLResourceStorageModeShared];
    assert(expected);
    assert(pread(disk.fd, expected.contents, stride, (off_t)disk.blob.offset) == (ssize_t)stride);
    return expected;
}

static void check_cpu(packfmt *pack, id<MTLDevice> dev, q4_slab *s,
                      uint32_t layer, uint32_t expert, const q4_slab_lease *lease) {
    assert(!q4_slab_wait(lease, true));
    id<MTLBuffer> expected = expected_expert(pack, dev, layer, expert, lease);
    const unsigned char *data = q4_slab_buffer(s).contents;
    assert(!memcmp(data + lease->blob.offset, expected.contents, stride));
}

static void lru_test(packfmt *pack, id<MTLDevice> dev) {
    q4_slab *s = make_slab(pack, dev, 2);
    q4_slab_lease a, b, c;
    assert(q4_slab_acquire(s, 0, true, 21, false, &a) == ENOENT);
    assert(!q4_slab_acquire(s, 0, false, 21, false, &a));
    assert(!q4_slab_acquire(s, 0, false, 2, false, &b));
    assert(a.blob.offset != b.blob.offset);
    assert(q4_slab_acquire(s, 0, false, 5, false, &c) == EAGAIN);
    assert(q4_slab_destroy(s) == EBUSY);
    check_cpu(pack, dev, s, 0, 21, &a);
    check_cpu(pack, dev, s, 0, 2, &b);
    uint64_t a_offset = a.blob.offset, b_offset = b.blob.offset;
    q4_slab_release(&a);
    q4_slab_release(&b);
    assert(!q4_slab_acquire(s, 0, false, 21, false, &a)); /* touch A */
    assert(a.blob.offset == a_offset);
    q4_slab_release(&a);
    assert(!q4_slab_acquire(s, 1, false, 21, false, &c)); /* same ID, different layer; evict global LRU B */
    assert(c.blob.offset == b_offset);
    check_cpu(pack, dev, s, 1, 21, &c);
    assert(!q4_slab_acquire(s, 0, false, 21, false, &a));
    assert(a.blob.offset == a_offset);
    assert(q4_slab_acquire(s, 0, false, 2, false, &b) == EAGAIN);
    q4_slab_release(&a);
    q4_slab_release(&c);
    assert(!q4_slab_destroy(s));
}

static id<MTLComputePipelineState> compare_pipeline(id<MTLDevice> dev) {
    NSString *source = @"#include <metal_stdlib>\n"
                        "using namespace metal;\n"
                        "kernel void compare(device const uint *cached [[buffer(0)]], "
                        "device const uint *expected [[buffer(1)]], "
                        "device atomic_uint *bad [[buffer(2)]], uint i [[thread_position_in_grid]]) { "
                        "if (cached[i] != expected[i]) atomic_fetch_add_explicit(bad, 1u, memory_order_relaxed); }";
    NSError *error = nil;
    id<MTLLibrary> library = [dev newLibraryWithSource:source options:nil error:&error];
    assert(library && !error);
    id<MTLComputePipelineState> pipe = [dev newComputePipelineStateWithFunction:[library newFunctionWithName:@"compare"]
                                                                           error:&error];
    assert(pipe && !error);
    return pipe;
}

static void gpu_test(packfmt *pack, id<MTLDevice> dev) {
    q4_slab *s = make_slab(pack, dev, 1);
    q4_slab_lease a, duplicate, miss;
    assert(!q4_slab_acquire(s, 0, false, 2, false, &a));
    assert(!q4_slab_acquire(s, 0, false, 2, false, &duplicate));
    assert(duplicate.blob.offset == a.blob.offset);
    q4_slab_release(&duplicate);
    assert(q4_slab_acquire(s, 0, false, 5, false, &miss) == EAGAIN);

    id<MTLCommandQueue> queue = [dev newCommandQueue];
    id<MTLSharedEvent> gate = [dev newSharedEvent], retired;
    id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
    assert(queue && gate && cb);
    [cb encodeWaitForEvent:gate value:1];
    assert(q4_slab_submit(cb, &a, 1, NULL) == EINVAL);
    assert(!q4_slab_encode_wait(cb, &a, 1, true));
    id<MTLBuffer> expected = expected_expert(pack, dev, 0, 2, &a);
    id<MTLBuffer> bad = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
    assert(bad);
    *(uint32_t *)bad.contents = 0;
    id<MTLComputePipelineState> pipe = compare_pipeline(dev);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    assert(enc);
    [enc setComputePipelineState:pipe];
    [enc setBuffer:q4_slab_buffer(s) offset:a.blob.offset atIndex:0];
    [enc setBuffer:expected offset:0 atIndex:1];
    [enc setBuffer:bad offset:0 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(stride / sizeof(uint32_t), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(pipe.threadExecutionWidth, 1, 1)];
    [enc endEncoding];
    assert(!q4_slab_submit(cb, &a, 1, &retired));
    assert(retired && retired.signaledValue == 0 && a._owner == NULL);
    assert(q4_slab_acquire(s, 0, false, 5, false, &miss) == EAGAIN); /* only GPU owns pin */
    assert(!q4_slab_acquire(s, 0, false, 2, false, &duplicate));
    @autoreleasepool {
        id<MTLCommandBuffer> queued = [queue commandBuffer];
        assert(!q4_slab_encode_wait(queued, &duplicate, 1, false));
        assert(q4_slab_submit(queued, &duplicate, 1, NULL) == EAGAIN); /* bounded GPU use records */
    }
    q4_slab_release(&duplicate);

    dispatch_semaphore_t started = dispatch_semaphore_create(0), finished = dispatch_semaphore_create(0);
    __block int status = -1;
    __block q4_slab_lease replacement;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        dispatch_semaphore_signal(started);
        status = q4_slab_acquire(s, 0, false, 5, true, &replacement);
        dispatch_semaphore_signal(finished);
    });
    dispatch_time_t timeout = dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC);
    assert(!dispatch_semaphore_wait(started, timeout));
    assert(dispatch_semaphore_wait(finished, DISPATCH_TIME_NOW) != 0);
    gate.signaledValue = 1;
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted && !cb.error && retired.signaledValue == 1);
    assert(*(const uint32_t *)bad.contents == 0);
    assert(!dispatch_semaphore_wait(finished, timeout) && !status);
    check_cpu(pack, dev, s, 0, 5, &replacement);
    q4_slab_release(&replacement);
    assert(!q4_slab_destroy(s));
}

static void cross_queue_test(packfmt *pack, id<MTLDevice> dev) {
    q4_slab *s = NULL;
    q4_slab_options o = options(2);
    o.gpu_pins = 2;
    assert(!q4_slab_create(pack, dev, &o, &s));
    id<MTLCommandQueue> queue_a = [dev newCommandQueue], queue_b = [dev newCommandQueue];
    id<MTLCommandBuffer> a = [queue_a commandBuffer], b = [queue_b commandBufferWithUnretainedReferences];
    id<MTLSharedEvent> gate = [dev newSharedEvent], retired_a;
    q4_slab_lease lease_a, lease_b, other;
    assert(!q4_slab_acquire(s, 0, false, 2, false, &lease_a));
    assert(!q4_slab_acquire(s, 0, false, 5, false, &lease_b));
    uint64_t offset_a = lease_a.blob.offset, offset_b = lease_b.blob.offset;
    [a encodeWaitForEvent:gate value:1];
    assert(!q4_slab_encode_wait(a, &lease_a, 1, true));
    assert(!q4_slab_encode_wait(b, &lease_b, 1, true));
    dispatch_semaphore_t finished = dispatch_semaphore_create(0);
    [b addCompletedHandler:^(id<MTLCommandBuffer> _) { dispatch_semaphore_signal(finished); }];
    assert(!q4_slab_submit(a, &lease_a, 1, &retired_a));
    assert(!q4_slab_submit(b, &lease_b, 1, NULL));
    assert(!dispatch_semaphore_wait(finished, dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC)));
    [b waitUntilCompleted];
    assert(b.status == MTLCommandBufferStatusCompleted && retired_a.signaledValue == 0);
    assert(!q4_slab_acquire(s, 0, false, 8, true, &other));
    assert(other.blob.offset == offset_b && other.blob.offset != offset_a);
    q4_slab_release(&other);
    gate.signaledValue = 1;
    [a waitUntilCompleted];
    assert(a.status == MTLCommandBufferStatusCompleted && retired_a.signaledValue == 1);
    assert(!q4_slab_destroy(s));
}

static void read_errno_test(packfmt *pack, id<MTLDevice> dev) {
    q4_slab *s = make_slab(pack, dev, 1);
    packfmt_expert_view disk;
    assert(!packfmt_expert(pack, 0, false, 8, &disk));
    int pipe_fds[2], original_fd = dup(disk.fd);
    assert(original_fd >= 0 && !pipe(pipe_fds));
    /* Replace the test-owned descriptor temporarily to make pread fail with
     * a distinct native errno; unlike a short file, no bytes are transferred. */
    assert(dup2(pipe_fds[0], disk.fd) == disk.fd);
    q4_slab_lease lease;
    assert(!q4_slab_acquire(s, 0, false, 8, false, &lease));
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    assert(q4_slab_encode_wait(cb, &lease, 1, true) == ESPIPE);
    assert(q4_slab_wait(&lease, false) == ESPIPE);
    assert(q4_slab_submit(cb, &lease, 1, NULL) == EINVAL);
    assert(dup2(original_fd, disk.fd) == disk.fd);
    close(original_fd);
    close(pipe_fds[0]);
    close(pipe_fds[1]);
    q4_slab_release(&lease);
    assert(!q4_slab_acquire(s, 0, false, 8, false, &lease));
    check_cpu(pack, dev, s, 0, 8, &lease);
    q4_slab_release(&lease);
    assert(!q4_slab_destroy(s));
}

static void short_read_test(packfmt *pack, const char *path, id<MTLDevice> dev) {
    q4_slab *s = make_slab(pack, dev, 1);
    packfmt_expert_view disk;
    assert(!packfmt_expert(pack, 0, false, 8, &disk) && !packfmt_verify_expert(&disk));
    char *file = NULL;
    assert(asprintf(&file, "%s/experts/layer_00.bin", path) > 0);
    /* Inject a real short pread after validation, not a parser-time error. */
    assert(!truncate(file, (off_t)disk.blob.offset + 64));
    free(file);
    q4_slab_lease failed, miss;
    assert(!q4_slab_acquire(s, 0, false, 8, false, &failed));
    assert(q4_slab_wait(&failed, true) == EIO);
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    assert(q4_slab_encode_wait(cb, &failed, 1, false) == EIO);
    assert(q4_slab_submit(cb, &failed, 1, NULL) == EINVAL);
    assert(q4_slab_acquire(s, 0, false, 2, false, &miss) == EAGAIN);
    q4_slab_release(&failed);
    assert(!q4_slab_acquire(s, 0, false, 2, false, &miss));
    check_cpu(pack, dev, s, 0, 2, &miss);
    q4_slab_release(&miss);
    assert(!q4_slab_destroy(s));
}

int main(int argc, char **argv) {
    assert(argc == 2);
    @autoreleasepool {
        budget_test();
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        assert(dev);
        packfmt *pack = NULL;
        char error[512];
        int rc = packfmt_open(argv[1], &pack, error, sizeof error);
        if (rc) fprintf(stderr, "%s\n", error);
        assert(!rc);
        assert(make_slab(pack, dev, 0) == NULL);
        lru_test(pack, dev);
        gpu_test(pack, dev);
        cross_queue_test(pack, dev);
        read_errno_test(pack, dev);
        short_read_test(pack, argv[1], dev);
        packfmt_close(pack);
        printf("slab: budget, global LRU, duplicate pins, IO failures, GPU retirement and GPU byte parity passed on %s\n",
               dev.name.UTF8String);
    }
    return 0;
}
