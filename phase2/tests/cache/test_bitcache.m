#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif

#import "../../../src/cache/bitcache.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <zlib.h>

static const uint64_t low_stride = 786432, high_stride = 983040;
static const q4_bitcache_key a = {0, 21}, b = {1, 21}, c = {0, 25}, d = {1, 25};

static q4_bitcache_options options(unsigned slots) {
    return (q4_bitcache_options){.slab = {.mem_budget_bytes = 2 * 256 * high_stride + slots * low_stride + 512 * 1024,
        .resident_bytes = 65536, .state_bytes = 32768, .scratch_bytes = 16384, .io_workers = 2, .gpu_pins = 1},
        .commands = 2};
}

static q4_bitcache *make_cache(const char *base, const char *split, id<MTLDevice> dev, unsigned slots) {
    q4_bitcache *cache = NULL;
    q4_bitcache_options o = options(slots);
    int rc = q4_bitcache_open(base, split, dev, &o, &cache);
    if (rc != (slots ? 0 : ENOSPC)) fprintf(stderr, "bitcache open: errno %d\n", rc);
    assert(rc == (slots ? 0 : ENOSPC));
    if (!slots) { assert(!cache); return NULL; }
    q4_bitcache_sizes s = q4_bitcache_get_sizes(cache);
    assert(s.low.slots == slots && s.low.slot_bytes == low_stride && s.low.slab_bytes == slots * low_stride);
    assert(s.hi_layer_bytes == 256 * high_stride && s.hi_bytes == 2 * s.hi_layer_bytes);
    assert(q4_bitcache_hi_layer_buffer(cache, 0).length == s.hi_layer_bytes);
    assert(q4_bitcache_hi_layer_buffer(cache, 1).length == s.hi_layer_bytes);
    assert(!q4_bitcache_hi_layer_buffer(cache, s.layers) && !q4_bitcache_hi_layer_buffer(NULL, 0));
    assert(s.low.reserved_bytes == s.hi_bytes + s.command_metadata_bytes +
                                  o.slab.resident_bytes + o.slab.state_bytes + o.slab.scratch_bytes);
    assert(s.low.reserved_bytes + s.low.metadata_bytes + s.low.slab_bytes <= o.slab.mem_budget_bytes);
    assert(q4_bitcache_get_format(cache)->base_verified);
    uint32_t layer;
    assert(!q4_bitcache_layer_slot(cache, 1, false, &layer) && layer == 1);
    assert(q4_bitcache_layer_slot(cache, 2, false, &layer) == ENOENT);
    assert(q4_bitcache_has_expert(cache, a) && q4_bitcache_has_expert(cache, b));
    assert(!q4_bitcache_has_expert(cache, (q4_bitcache_key){0, 0}));
    return cache;
}

static uint32_t slot_for(q4_bitcache_command *cmd, q4_bitcache_key key) {
    id<MTLBuffer> buffer = q4_bitcache_ready_buffer(cmd);
    assert(buffer);
    return ((const uint32_t *)buffer.contents)[256 * key.layer + key.expert];
}

static void assert_reads(q4_bitcache_command *cmd, uint64_t count) {
    q4_bitcache_stats io = q4_bitcache_get_stats(cmd);
    assert(io.queued == count && io.reads_completed == count && !io.read_failures && !io.reads_pending);
    assert(io.pread_calls == count && io.pread_bytes == count * low_stride);
}

static id<MTLBuffer> encode_compare(id<MTLCommandBuffer> cb, q4_bitcache_command *cmd, q4_bitcache *cache,
                                   packfmt *base, q4_bitcache_key key) {
    id<MTLDevice> dev = cb.device;
    NSString *source = @"#include <metal_stdlib>\n"
                        "using namespace metal;\n"
                        "uint spread(uint x) { return (x&3u)|((x&12u)<<2)|((x&48u)<<4)|((x&192u)<<6); }\n"
                        "kernel void cmp(device const uint *ready [[buffer(0)]], device const uchar *lo [[buffer(1)]], "
                        "device const uchar *hi [[buffer(2)]], device const ushort *base [[buffer(3)]], "
                        "device atomic_uint *bad [[buffer(4)]], uint i [[thread_position_in_grid]]) { "
                        "uint slot=ready[21]; if (slot==0xffffffffu || "
                        "((spread(hi[i])<<2)|spread(lo[slot*786432u+i]))!=base[i]) "
                        "atomic_fetch_add_explicit(bad,1u,memory_order_relaxed); }";
    NSError *error = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:source options:nil error:&error];
    assert(lib && !error);
    id<MTLComputePipelineState> pipe = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"cmp"] error:&error];
    assert(pipe && !error);
    packfmt_expert_view view;
    assert(packfmt_expert(base, key.layer, false, key.expert, &view) == PACKFMT_OK);
    assert(packfmt_verify_expert(&view) == PACKFMT_OK);
    id<MTLBuffer> expected = [dev newBufferWithLength:view.gate_up.q.bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bad = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
    assert(expected && bad);
    assert(pread(view.fd, expected.contents, expected.length, view.gate_up.q.offset) == (ssize_t)expected.length);
    *(uint32_t *)bad.contents = 0;
    const q4bp_geometry *g = &q4_bitcache_get_format(cache)->geometry;
    uint64_t hi = key.expert * g->hi_stride + g->gate_up.hi.offset;
    assert(g->gate_up.lo.offset == 0 && g->gate_up.lo.bytes * 2 == expected.length);
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    assert(e);
    [e setComputePipelineState:pipe];
    [e setBuffer:q4_bitcache_ready_buffer(cmd) offset:key.layer * g->experts * sizeof(uint32_t) atIndex:0];
    [e setBuffer:q4_bitcache_lo_buffer(cache) offset:0 atIndex:1];
    [e setBuffer:q4_bitcache_hi_layer_buffer(cache, key.layer) offset:hi atIndex:2];
    [e setBuffer:expected offset:0 atIndex:3];
    [e setBuffer:bad offset:0 atIndex:4];
    [e dispatchThreads:MTLSizeMake(expected.length / 2, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(pipe.threadExecutionWidth, 1, 1)];
    [e endEncoding];
    return bad;
}

static void snapshot_test(const char *base_dir, const char *split_dir, packfmt *base, id<MTLDevice> dev) {
    q4_bitcache *cache = make_cache(base_dir, split_dir, dev, 2);
    q4_bitcache_command *draw, *work, *extra;
    assert(!q4_bitcache_begin(cache, &draw));
    const q4_bitcache_key dup_a[] = {a, a, a};
    assert(!q4_bitcache_prefetch(draw, dup_a, 3));
    assert(!q4_bitcache_wait_reads(draw));
    assert_reads(draw, 1);
    assert(q4_bitcache_get_stats(draw).dedup_pending == 2);
    assert(!q4_bitcache_freeze(draw, 0, 2));
    uint32_t slot = slot_for(draw, a);
    assert(slot < 2 && slot_for(draw, b) == UINT32_MAX);
    assert(!q4_bitcache_begin(cache, &work));
    assert(q4_bitcache_begin(cache, &extra) == EAGAIN && !extra);
    const q4_bitcache_key pair[] = {a, b};
    assert(!q4_bitcache_prefetch(work, pair, 2));
    assert(!q4_bitcache_wait_reads(work));
    assert_reads(work, 1);
    assert(q4_bitcache_get_stats(work).ready_hits == 1);
    assert(slot_for(draw, b) == UINT32_MAX);
    assert(!q4_bitcache_freeze(work, 0, 2));   /* two READY pins despite ordinary gpu_pins = 1 */
    uint32_t other = slot_for(work, b);
    assert(slot_for(work, a) == slot && other < 2 && other != slot);
    assert(q4_bitcache_prefetch(work, &c, 1) == EAGAIN);
    assert(q4_bitcache_get_stats(work).backpressure == 1);
    q4_bitcache_release(work);

    id<MTLCommandQueue> queue = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLSharedEvent> gate = [dev newSharedEvent], retired;
    [cb encodeWaitForEvent:gate value:1];
    assert(q4_bitcache_submit(cb, draw, NULL) == EINVAL);
    assert(!q4_bitcache_encode_wait(cb, draw));
    id<MTLBuffer> bad = encode_compare(cb, draw, cache, base, a);
    assert(!q4_bitcache_submit(cb, draw, &retired));
    assert(retired.signaledValue == 0);
    assert(!q4_bitcache_begin(cache, &work));
    assert(!q4_bitcache_prefetch(work, &c, 1));  /* evict B, not GPU-pinned A */
    assert(!q4_bitcache_wait_reads(work));
    assert_reads(work, 1);
    const q4_bitcache_key too_many[] = {a, c, d};
    assert(q4_bitcache_freeze_exact(work, too_many, 3) == E2BIG);
    const q4_bitcache_key blocked[] = {c, d};
    assert(q4_bitcache_freeze_exact(work, blocked, 2) == EAGAIN);
    assert(!q4_bitcache_ready_buffer(work));
    assert(!q4_bitcache_freeze_exact(work, &c, 1));
    assert(slot_for(work, c) == other);
    assert(slot_for(draw, a) == slot && slot_for(draw, b) == UINT32_MAX && slot_for(draw, c) == UINT32_MAX);
    q4_bitcache_matches match;
    const q4_bitcache_key actual[] = {a, a, b, c};
    assert(!q4_bitcache_count_matches(draw, actual, 4, &match));
    assert(match.matches == 2 && match.misses == 2 && q4_bitcache_get_stats(draw).misses == 2);
    q4_bitcache_release(draw); /* GPU owns pins now even with no CPU handle */
    assert(q4_bitcache_begin(cache, &extra) == EAGAIN && !extra);
    assert(q4_bitcache_prefetch(work, &d, 1) == EAGAIN);
    assert(!q4_bitcache_wait_io_idle(cache)); /* the outstanding GPU gate must not block IO drain */
    assert(q4_bitcache_destroy(cache) == EBUSY);
    gate.signaledValue = 1;
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted && retired.signaledValue == 1);
    assert(*(uint32_t *)bad.contents == 0);
    assert(!q4_bitcache_begin(cache, &extra));
    assert(!q4_bitcache_freeze_exact(extra, &c, 1));  /* warm replay */
    assert(slot_for(extra, c) == other && q4_bitcache_get_stats(extra).ready_hits == 1);
    assert_reads(extra, 0);
    q4_bitcache_release(extra);
    q4_bitcache_release(work);

    assert(!q4_bitcache_begin(cache, &extra));
    assert(!q4_bitcache_prefetch(extra, &b, 1));
    assert(q4_bitcache_get_stats(extra).queued == 1);
    q4_bitcache_release(extra);
    assert(!q4_bitcache_wait_io_idle(cache));
    assert(!q4_bitcache_begin(cache, &extra));
    assert(!q4_bitcache_freeze(extra, 0, 2));
    assert(slot_for(extra, b) < 2); /* eviction and reload finished even after its command was released */
    assert_reads(extra, 0);
    cb = [queue commandBuffer];
    assert(!q4_bitcache_encode_wait(cb, extra));
    bad = encode_compare(cb, extra, cache, base, b);
    assert(!q4_bitcache_submit(cb, extra, NULL));
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted && *(uint32_t *)bad.contents == 0);
    q4_bitcache_release(extra);
    assert(!q4_bitcache_destroy(cache));
}

static int open_plane(const char *path, const char *plane, uint32_t layer) {
    char *file = NULL;
    assert(asprintf(&file, "%s/%s/layer_%02u.bin", path, plane, layer) > 0);
    int fd = open(file, O_RDWR);
    assert(fd >= 0);
    free(file);
    return fd;
}

static void flip_byte(int fd, off_t offset) {
    unsigned char byte;
    assert(pread(fd, &byte, 1, offset) == 1);
    byte ^= 0xff;
    assert(pwrite(fd, &byte, 1, offset) == 1);
}

static void deferred_high_crc_test(const char *base_dir, const char *split_dir, id<MTLDevice> dev) {
    q4bp *sidecar;
    assert(!q4bp_open(split_dir, base_dir, &sidecar, NULL, 0));
    q4bp_expert_view view;
    assert(!q4bp_expert(sidecar, b.layer, b.expert, &view));
    assert(!q4bp_verify_expert(&view));

    int fd = open_plane(split_dir, "hi", view.layer);
    off_t offset = (off_t)view.hi_record.offset;
    flip_byte(fd, offset);
    q4_bitcache *cache = make_cache(base_dir, split_dir, dev, 1);
    assert(q4bp_verify_expert(&view) == Q4BP_CHECKSUM);
    assert(!q4_bitcache_destroy(cache));
    flip_byte(fd, offset);
    close(fd);
    q4bp_close(sidecar);
}

static void failure_test(const char *base_dir, const char *split_dir, id<MTLDevice> dev) {
    q4_bitcache *cache = make_cache(base_dir, split_dir, dev, 1);
    assert(!q4_bitcache_io_error(cache));
    q4bp *sidecar;
    assert(!q4bp_open(split_dir, base_dir, &sidecar, NULL, 0));
    for (uint32_t layer = 0; layer < 2; ++layer) {
        q4_bitcache_key key = {layer, 48};
        q4bp_expert_view view;
        assert(!q4bp_expert(sidecar, layer, key.expert, &view));
        assert(view.lo_blob.bytes == low_stride && view.lo_blob.offset == 16384 + key.expert * low_stride);
        assert(!q4bp_verify_roundtrip(&view, &q4bp_get_info(sidecar)->geometry));
        uint64_t hi_offset = key.expert * high_stride;
        const unsigned char *hi = q4_bitcache_hi_layer_buffer(cache, layer).contents;
        assert(crc32_z(0, hi + hi_offset, high_stride) == view.hi_crc32);
        int fd = open_plane(split_dir, "lo", view.layer);
        off_t offset = (off_t)view.lo_blob.offset;
        if (layer) assert(!ftruncate(fd, offset + 4096));
        else flip_byte(fd, offset);
        close(fd);
        q4_bitcache_command *cmd;
        assert(!q4_bitcache_begin(cache, &cmd));
        assert(q4_bitcache_io_error(cache) == (layer ? EBADMSG : 0));
        int failure = layer ? EIO : EBADMSG;
        if (layer) assert(q4_bitcache_freeze_exact(cmd, &key, 1) == failure);
        else assert(!q4_bitcache_prefetch(cmd, &key, 1));
        assert(q4_bitcache_wait_reads(cmd) == failure && !q4_bitcache_ready_buffer(cmd));
        q4_bitcache_stats stats = q4_bitcache_get_stats(cmd);
        assert(stats.queued == 1 && stats.read_failures == 1 && !stats.reads_completed && !stats.reads_pending);
        assert(stats.pread_bytes == (layer ? 4096 : low_stride));
        assert(!q4_bitcache_freeze(cmd, 0, 2));
        assert(slot_for(cmd, key) == UINT32_MAX && !q4_bitcache_get_stats(cmd).snapshot_ready);
        q4_bitcache_release(cmd);
        assert(q4_bitcache_io_error(cache) == EBADMSG);
        assert(q4_bitcache_wait_io_idle(cache) == EBADMSG);
    }
    q4bp_close(sidecar);
    assert(!q4_bitcache_destroy(cache));
}

int main(int argc, char **argv) {
    assert(argc == 3);
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        assert(dev);
        packfmt *base;
        assert(!packfmt_open(argv[1], &base, NULL, 0));
        assert(!make_cache(argv[1], argv[2], dev, 0));
        snapshot_test(argv[1], argv[2], base, dev);
        deferred_high_crc_test(argv[1], argv[2], dev);
        failure_test(argv[1], argv[2], dev);
        packfmt_close(base);
        printf("bitcache: budget, exact split GPU parity, multi-layer snapshots, and payload integrity checks passed on %s\n",
               dev.name.UTF8String);
    }
    return 0;
}
