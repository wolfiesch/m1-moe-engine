#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif

#import "../../../src/cache/bitcache.h"
#import "../../../src/cache/pressure.h"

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
    const q4bp_geometry *g = q4_bitcache_layer_geometry(cache, key.layer);
    uint64_t hi = key.expert * g->hi_stride + g->gate_up.hi.offset;
    assert(g->gate_up.lo.offset == 0 && g->gate_up.lo.bytes * 2 == expected.length);
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    assert(e);
    [e setComputePipelineState:pipe];
    [e setBuffer:q4_bitcache_ready_buffer(cmd) offset:key.layer * g->experts * sizeof(uint32_t) atIndex:0];
    [e setBuffer:q4_bitcache_lo_buffer_for_layer(cache, key.layer) offset:0 atIndex:1];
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

static const q4_bitcache_key e = {0, 48}, f = {1, 48};

/* Whole-expert cache of exactly `slots` paired slots and `records` command records. */
static q4_bitcache *make_whole_records(const char *base, const char *split, id<MTLDevice> dev, unsigned slots,
                                       unsigned records, bool per_layer, bool adapt) {
    q4_bitcache_options o = options(0);
    o.commands = records;
    o.slab.mem_budget_bytes = slots * (low_stride + high_stride) + 512 * 1024;
    o.slab.pressure_adapt = adapt;
    o.whole_expert_lru = true;
    o.per_layer_lru = per_layer;
    q4_bitcache *cache = NULL;
    assert(!q4_bitcache_open(base, split, dev, &o, &cache));
    assert(q4_bitcache_get_sizes(cache).low.slots == slots);
    return cache;
}

/* Whole-expert cache of exactly `slots` paired slots. */
static q4_bitcache *make_whole(const char *base, const char *split, id<MTLDevice> dev, unsigned slots,
                               bool per_layer, bool adapt) {
    return make_whole_records(base, split, dev, slots, options(0).commands, per_layer, adapt);
}

/* One exact request; returns the reads it queued. */
static uint64_t step(q4_bitcache *cache, const q4_bitcache_key *keys, size_t count, q4_cache_trace_note *notes) {
    q4_bitcache_command *cmd;
    assert(!q4_bitcache_begin(cache, &cmd));
    assert(!q4_bitcache_freeze_exact_traced(cmd, keys, count, notes));
    const uint64_t queued = q4_bitcache_get_stats(cmd).queued;
    q4_bitcache_release(cmd);
    return queued;
}

/* Resident experts, most recent first. */
static void assert_lru(q4_bitcache *cache, const q4_bitcache_key *want, size_t count) {
    uint32_t got[8];
    size_t n;
    assert(!q4_bitcache_copy_ready_lru(cache, got, 8, &n) && n == count);
    for (size_t i = 0; i < count; ++i) assert(got[i] == 256 * want[i].layer + want[i].expert);
}

static bool noted(const q4_cache_trace_note *note, unsigned kind) { return note->access == kind; }

static void assert_layer_lru(q4_bitcache *cache, uint64_t quota, uint64_t own, uint64_t reclaimed, uint64_t borrowed) {
    const q4_bitcache_layer_lru s = q4_bitcache_get_layer_lru(cache);
    assert(s.quota == quota && s.own == own && s.reclaimed == reclaimed && s.borrowed == borrowed);
}

static void layer_lru_test(const char *base, const char *split, id<MTLDevice> dev) {
    q4_bitcache_options bad = options(2);
    bad.per_layer_lru = true;   /* needs whole-expert slots */
    q4_bitcache *cache = NULL;
    assert(q4_bitcache_open(base, split, dev, &bad, &cache) == EINVAL && !cache);

    const q4_bitcache_key ac[] = {a, c};
    /* Global LRU: the least recent expert goes, whichever layer holds it. */
    cache = make_whole(base, split, dev, 4, false, false);
    assert(step(cache, &b, 1, NULL) == 1 && step(cache, ac, 2, NULL) == 2 && step(cache, &e, 1, NULL) == 1);
    assert(step(cache, &d, 1, NULL) == 1);
    assert_lru(cache, (q4_bitcache_key[]){d, e, c, a}, 4);
    assert_layer_lru(cache, 0, 0, 0, 0);
    assert(!q4_bitcache_destroy(cache));

    /* Two layers share four slots: quota 2. Free slots let layer 0 reach three. */
    cache = make_whole(base, split, dev, 4, true, false);
    assert(step(cache, &b, 1, NULL) == 1 && step(cache, ac, 2, NULL) == 2 && step(cache, &e, 1, NULL) == 1);
    assert_layer_lru(cache, 2, 0, 0, 0);
    /* Layer 1 is under quota: it reclaims layer 0's least recent expert, not its own older one. */
    assert(step(cache, &d, 1, NULL) == 1);
    assert_lru(cache, (q4_bitcache_key[]){d, e, c, b}, 4);
    assert_layer_lru(cache, 2, 0, 1, 0);
    /* Layer 0 is at quota: it evicts its own least recent expert although layer 1 holds an older one. */
    assert(step(cache, &a, 1, NULL) == 1);
    assert_lru(cache, (q4_bitcache_key[]){a, d, e, b}, 4);
    assert_layer_lru(cache, 2, 1, 1, 0);
    /* A request wider than the quota keeps the experts it already holds (one read, not two) and borrows the
     * globally least recent idle slot. The repeated key is a duplicate, not a second take. */
    const q4_bitcache_key wide[] = {c, a, c, e};
    q4_cache_trace_note notes[4];
    assert(step(cache, wide, 4, notes) == 1);
    assert_lru(cache, (q4_bitcache_key[]){c, e, a, d}, 4);
    assert_layer_lru(cache, 2, 1, 1, 1);
    assert(noted(&notes[0], Q4_XTRACE_MISS) && notes[0].evicted && notes[0].victim_layer == b.layer &&
           notes[0].victim_expert == b.expert);
    assert(noted(&notes[1], Q4_XTRACE_HIT) && noted(&notes[2], Q4_XTRACE_DUP) && noted(&notes[3], Q4_XTRACE_HIT));
    assert(!q4_bitcache_destroy(cache));

    /* A pressure resize moves the quota with the usable slots and keeps the per-layer counts exact. */
    cache = make_whole(base, split, dev, 4, true, true);
    assert(step(cache, &b, 1, NULL) == 1 && step(cache, ac, 2, NULL) == 2 && step(cache, &e, 1, NULL) == 1);
    q4_slab_resize_report report;
    assert(!q4_bitcache_resize(cache, 2, &report) && report.evicted == 2);
    assert_lru(cache, (q4_bitcache_key[]){e, c}, 2);
    assert_layer_lru(cache, 1, 0, 0, 0);
    assert(step(cache, &b, 1, NULL) == 1);   /* layer 1 holds nothing after the shrink: reclaim from layer 0 */
    assert_lru(cache, (q4_bitcache_key[]){b, e}, 2);
    assert_layer_lru(cache, 1, 0, 1, 0);
    assert(step(cache, &d, 1, NULL) == 1);   /* layer 1 is at the smaller quota: its own expert goes */
    assert_lru(cache, (q4_bitcache_key[]){d, e}, 2);
    assert_layer_lru(cache, 1, 1, 1, 0);
    assert(!q4_bitcache_resize(cache, 4, &report));
    assert(step(cache, &b, 1, NULL) == 1);
    assert_lru(cache, (q4_bitcache_key[]){b, d, e}, 3);
    assert_layer_lru(cache, 2, 1, 1, 0);
    assert(!q4_bitcache_destroy(cache));

    /* A prefetched expert counts toward its layer, so the layer it pushed over quota is the one reclaimed from. */
    cache = make_whole(base, split, dev, 4, true, false);
    assert(!q4_bitcache_prefetch_configure(cache, 4, 1));
    assert(step(cache, &d, 1, NULL) == 1 && step(cache, &b, 1, NULL) == 1 && step(cache, &a, 1, NULL) == 1 &&
           step(cache, &c, 1, NULL) == 1);
    q4_bitcache_prefetch_begin_forward(cache);
    assert(!q4_bitcache_prefetch_whole(cache, &e, 1, NULL, 0));
    assert_lru(cache, (q4_bitcache_key[]){e, c, a, b}, 4);
    assert(step(cache, &f, 1, NULL) == 1);
    assert_lru(cache, (q4_bitcache_key[]){f, e, c, b}, 4);
    assert_layer_lru(cache, 2, 0, 1, 0);
    assert(!q4_bitcache_destroy(cache));
}

/* Streaming-prefill batch: exact request through enqueue/seal. Returns the reads it queued. */
static uint64_t demand(q4_bitcache *cache, const q4_bitcache_key *keys, size_t count, uint64_t *hits) {
    q4_bitcache_command *cmd;
    assert(!q4_bitcache_begin(cache, &cmd));
    assert(!q4_bitcache_enqueue_exact(cmd, keys, NULL, count));
    assert(!q4_bitcache_seal_enqueued(cmd));
    const q4_bitcache_stats st = q4_bitcache_get_stats(cmd);
    if (hits) *hits = st.ready_hits;
    q4_bitcache_release(cmd);
    return st.queued;
}

static q4_bitcache_command *ahead_reserving(q4_bitcache *cache, const q4_bitcache_key *keys, size_t count,
                                            uint64_t queued, size_t reserve) {
    q4_bitcache_command *cmd;
    assert(!q4_bitcache_begin(cache, &cmd));
    assert(!q4_bitcache_enqueue_ahead(cmd, keys, count, reserve));
    assert(q4_bitcache_get_stats(cmd).queued == queued);
    assert(!q4_bitcache_wait_io_idle(cache));
    return cmd;
}

static q4_bitcache_command *ahead(q4_bitcache *cache, const q4_bitcache_key *keys, size_t count, uint64_t queued) {
    return ahead_reserving(cache, keys, count, queued, 0);
}

/* Exercise the same capacity boundary in both modes, including a warning
 * between approval and publication. Never force growth past the OS guard. */
static void growth_test(const char *base, const char *split, id<MTLDevice> dev) {
    const q4_bitcache_key keys[] = {a, b, c, d, {0, 48}, {1, 48}};
    for (unsigned bg = 0; bg < 2; ++bg) {
        for (unsigned cancel = 0; cancel < 2; ++cancel) @autoreleasepool {
            q4_bitcache *cache = make_whole(base, split, dev, 6, false, true);
            q4_slab_resize_report rep;
            assert(!q4_bitcache_resize(cache, 4, &rep));
            const q4_pressure_config cfg = {.capacity_slots = 6, .startup_slots = 4, .floor_slots = 2,
                .growth_tile = 1, .growth_slots = 6, .background_growth = bg,
                .warn_fraction = 0.25, .regrow_step = 0.5, .regrow_interval_s = 60};
            Q4PressureController *ctl = [[Q4PressureController alloc] initWithCache:cache config:cfg
                script:cancel ? "#2:warn" : "#2:normal" error:NULL];
            assert(ctl && ![ctl poll] && ctl.activeSlots == 4);
            assert(demand(cache, keys, 4, NULL) == 4);
            const BOOL refused = [[ctl report][@"totals"][@"resizes_refused"] boolValue];
            if (cancel) assert(![ctl allowsReadAhead]);
            const BOOL changed = [ctl poll];
            NSArray *events = [ctl report][@"events"];
            if (refused) {
                assert([events[0][@"kind"] isEqual:@"growth_refused"]);
                fprintf(stderr, "growth fixture: host reserve refused, background=%u cancel=%u\n", bg, cancel);
            } else if (cancel) {
                assert([events[0][@"kind"] isEqual:@"growth_cancelled"]);
            } else {
                assert(changed && ctl.activeSlots == 6);
                assert([events[0][@"approval_tile"] unsignedIntValue] == 1 && [events[0][@"tile"] unsignedIntValue] == 2);
                assert([events[0][@"background"] boolValue] == bg);
                uint64_t hits;
                assert(demand(cache, keys, 6, &hits) == 2 && hits == 4);
            }
            if (cancel) assert(changed && ctl.activeSlots == 3);
            q4_slab_capacity_stats st;
            q4_bitcache_capacity_stats(cache, &st);
            assert(st.active_slots == ctl.activeSlots);
            assert(!q4_bitcache_resize(cache, 2, &rep));
            demand(cache, keys, 2, NULL);
            assert(demand(cache, keys, 2, NULL) == 0);
            assert(!q4_bitcache_destroy(cache));
        }
    }
}

static void read_ahead_test(const char *base, const char *split, id<MTLDevice> dev) {
    uint64_t hits;
    const q4_bitcache_key ab[] = {a, b};
    const bool keep_b[] = {false, true};

    /* A read-ahead fill is not a use: the first demand after it is still the admission, so a key read
     * ahead and then used once is evicted like one read on demand, not promoted to Main. */
    q4_bitcache *cache = make_whole(base, split, dev, 2, false, false);
    q4_bitcache_command *cmd = ahead(cache, &a, 1, 1);
    assert(demand(cache, &b, 1, &hits) == 1 && !hits);
    assert(demand(cache, &a, 1, &hits) == 0 && hits == 1);
    q4_bitcache_release_ahead(cmd, &a, (const bool[]){true}, 1);
    assert(demand(cache, &c, 1, NULL) == 1);        /* evicts a, the oldest, which earned no re-reference */
    assert(demand(cache, &b, 1, &hits) == 0 && hits == 1);
    assert(demand(cache, &a, 1, NULL) == 1);
    assert(!q4_bitcache_destroy(cache));

    /* Read-ahead pins: experts it holds survive demand for other experts, and are served without reads. */
    cache = make_whole(base, split, dev, 4, false, false);
    assert(demand(cache, &c, 1, NULL) == 1 && demand(cache, &d, 1, NULL) == 1);
    cmd = ahead(cache, ab, 2, 2);
    assert(demand(cache, &e, 1, NULL) == 1);        /* takes the slot of c or d, never a pinned one */
    assert(demand(cache, ab, 2, &hits) == 0 && hits == 2);
    /* Released with b promoted and a not: a is the next victim although c and d are older. */
    q4_bitcache_release_ahead(cmd, ab, keep_b, 2);
    assert(demand(cache, &f, 1, NULL) == 1);
    assert(demand(cache, &b, 1, &hits) == 0 && hits == 1);
    assert(demand(cache, &a, 1, NULL) == 1);
    assert(!q4_bitcache_destroy(cache));
}

/* Exact request with per-key promote marks (false: demote to cold when unpinned). */
static void demand_marked(q4_bitcache *cache, const q4_bitcache_key *keys, const bool *promote, size_t count) {
    q4_bitcache_command *cmd;
    assert(!q4_bitcache_begin(cache, &cmd));
    assert(!q4_bitcache_enqueue_exact(cmd, keys, promote, count));
    assert(!q4_bitcache_seal_enqueued(cmd));
    q4_bitcache_release(cmd);
}

/* A read-ahead never costs demand a slot: it takes only free and cold idle slots, and only when `reserve` more
 * stay available. When it cannot, it starts nothing and pins nothing. */
static void ahead_capacity_test(const char *base, const char *split, id<MTLDevice> dev) {
    uint64_t hits;
    q4_bitcache_command *cmd;
    const q4_bitcache_key ab[] = {a, b}, cd[] = {c, d}, ca[] = {c, a};
    const bool cold_hot[] = {false, true};

    /* No free or cold slot: hot residents are not displaced, and nothing is left pinned. */
    q4_bitcache *cache = make_whole(base, split, dev, 2, false, false);
    assert(demand(cache, cd, 2, NULL) == 2);
    assert(!q4_bitcache_begin(cache, &cmd));
    assert(q4_bitcache_enqueue_ahead(cmd, &a, 1, 0) == EAGAIN);
    assert(!q4_bitcache_get_stats(cmd).queued && q4_bitcache_get_stats(cmd).backpressure == 1);
    q4_bitcache_release(cmd);
    assert(demand(cache, cd, 2, &hits) == 0 && hits == 2);
    assert(!q4_bitcache_destroy(cache));

    /* One cold slot (c) and one hot (d): a read-ahead of one key takes the cold one and leaves d alone. */
    cache = make_whole(base, split, dev, 2, false, false);
    demand_marked(cache, cd, cold_hot, 2);
    cmd = ahead(cache, &a, 1, 1);
    assert(demand(cache, &d, 1, &hits) == 0 && hits == 1);
    q4_bitcache_release_ahead(cmd, &a, (const bool[]){true}, 1);
    assert(demand(cache, &c, 1, NULL) == 1);
    assert(!q4_bitcache_destroy(cache));

    /* Misses that do not all fit are refused as a whole, including pins taken on resident keys. */
    cache = make_whole(base, split, dev, 2, false, false);
    demand_marked(cache, cd, cold_hot, 2);
    assert(!q4_bitcache_begin(cache, &cmd));
    assert(q4_bitcache_enqueue_ahead(cmd, ab, 2, 0) == EAGAIN && !q4_bitcache_get_stats(cmd).queued);
    assert(q4_bitcache_enqueue_ahead(cmd, ca, 2, 0) == EAGAIN && !q4_bitcache_get_stats(cmd).queued);
    q4_bitcache_release(cmd);
    assert(demand(cache, ab, 2, NULL) == 2);        /* both slots are free to take: no pin was left behind */
    assert(!q4_bitcache_destroy(cache));

    /* The reserve is kept: a read-ahead that does not leave it free starts nothing, and one that does leaves
     * demand requests for that many new keys able to run while the read-ahead is still pinned. */
    cache = make_whole(base, split, dev, 4, false, false);
    assert(!q4_bitcache_begin(cache, &cmd));
    assert(q4_bitcache_enqueue_ahead(cmd, ab, 2, 3) == EAGAIN && !q4_bitcache_get_stats(cmd).queued);
    q4_bitcache_release(cmd);
    cmd = ahead_reserving(cache, ab, 2, 2, 2);
    assert(demand(cache, cd, 2, NULL) == 2);
    assert(demand(cache, ab, 2, &hits) == 0 && hits == 2);
    q4_bitcache_release_ahead(cmd, ab, (const bool[]){true, true}, 2);
    assert(!q4_bitcache_destroy(cache));

    /* Command records are kept for demand too: with the cache's other record in use, a read-ahead starts
     * nothing, however many slots are free. */
    cache = make_whole(base, split, dev, 4, false, false);
    q4_bitcache_command *other;
    assert(!q4_bitcache_begin(cache, &other) && !q4_bitcache_begin(cache, &cmd));
    assert(q4_bitcache_enqueue_ahead(cmd, &a, 1, 0) == EAGAIN && !q4_bitcache_get_stats(cmd).queued);
    q4_bitcache_release(other);
    assert(!q4_bitcache_enqueue_ahead(cmd, &a, 1, 0) && q4_bitcache_get_stats(cmd).queued == 1);
    q4_bitcache_release_ahead(cmd, &a, (const bool[]){true}, 1);
    assert(!q4_bitcache_destroy(cache));

    /* A key the sidecar does not hold fails the read-ahead before any read starts: no slot is left loading. */
    cache = make_whole(base, split, dev, 2, false, false);
    const q4_bitcache_key a_absent[] = {a, {0, 22}};
    assert(!q4_bitcache_begin(cache, &cmd));
    const int absent = q4_bitcache_enqueue_ahead(cmd, a_absent, 2, 0);
    assert(absent && absent != EAGAIN && !q4_bitcache_get_stats(cmd).queued);
    q4_bitcache_release(cmd);
    assert(demand(cache, cd, 2, NULL) == 2);
    assert(!q4_bitcache_destroy(cache));

    /* A cache filled by earlier requests has no cold slot. Cooling the idle residents lets a read-ahead replace
     * them oldest first, and one a demand request has used since stays hot. */
    cache = make_whole(base, split, dev, 2, false, false);
    assert(demand(cache, cd, 2, NULL) == 2);
    assert(!q4_bitcache_begin(cache, &cmd));
    assert(q4_bitcache_enqueue_ahead(cmd, &a, 1, 0) == EAGAIN);
    q4_bitcache_release(cmd);
    q4_bitcache_cool_idle(cache);
    assert(demand(cache, &d, 1, &hits) == 0 && hits == 1);
    cmd = ahead(cache, &a, 1, 1);                   /* replaces c */
    assert(demand(cache, &d, 1, &hits) == 0 && hits == 1);
    q4_bitcache_release_ahead(cmd, &a, (const bool[]){true}, 1);
    assert(!q4_bitcache_begin(cache, &cmd));
    assert(q4_bitcache_enqueue_ahead(cmd, &b, 1, 0) == EAGAIN);     /* a and d are not cold */
    q4_bitcache_release(cmd);
    assert(!q4_bitcache_destroy(cache));
}

static void assert_ahead_filled(q4_bitcache_command *cmd, uint64_t reads) {
    const q4_bitcache_stats st = q4_bitcache_get_stats(cmd);
    assert(st.queued == reads && st.reads_completed == reads && !st.read_failures && !st.reads_pending);
}

/* A read-ahead that is refused starts nothing; `backpressure` is the refusals this command has counted so far. */
static void assert_ahead_refused(q4_bitcache_command *cmd, const q4_bitcache_key *keys, size_t count, size_t reserve,
                                 uint64_t backpressure) {
    assert(q4_bitcache_enqueue_ahead(cmd, keys, count, reserve) == EAGAIN);
    const q4_bitcache_stats st = q4_bitcache_get_stats(cmd);
    assert(!st.queued && !st.reads_pending && st.backpressure == backpressure);
}

/* Streaming prefill with a window of three layers: two read-aheads overlap, the nearer one is consumed and
 * released, and a further read-ahead is refused or admitted against whatever is still pinned. Four slots (quota
 * two per layer) and four command records, so a refusal is always about slots and never about records. */
static void ahead_window_test(const char *base, const char *split, id<MTLDevice> dev) {
    uint64_t hits;
    q4_bitcache_command *cmd;
    const q4_bitcache_key ac[] = {a, c}, bd[] = {b, d}, df[] = {d, f}, ae[] = {a, e};
    q4_bitcache *cache = make_whole_records(base, split, dev, 4, 4, true, false);

    /* Two overlapping read-aheads fill every slot, each exactly as read. */
    q4_bitcache_command *nearer = ahead(cache, ac, 2, 2), *farther = ahead(cache, bd, 2, 2);
    assert_ahead_filled(nearer, 2);
    assert_ahead_filled(farther, 2);

    /* Nothing is free, cold or idle: a third read-ahead is refused and takes no slot from either window. */
    assert(!q4_bitcache_begin(cache, &cmd));
    assert_ahead_refused(cmd, &e, 1, 0, 1);
    q4_bitcache_release(cmd);

    /* The nearer window is consumed by exact demand, which finds both fills without a read. Both read-aheads
     * stay pinned across it. a is kept; c, whose only remaining pin is the read-ahead's, goes cold. */
    assert(demand(cache, ac, 2, &hits) == 0 && hits == 2);
    q4_bitcache_release_ahead(nearer, ac, (const bool[]){true, false}, 2);

    /* Two idle slots (a hot, c cold) are not enough for one new read plus a reserve of two, and a refusal is
     * all or nothing: the pin it took on resident a is given back, so the admitted retries below still count a
     * as evictable. */
    assert(!q4_bitcache_begin(cache, &cmd));
    assert_ahead_refused(cmd, &e, 1, 2, 1);
    assert_ahead_refused(cmd, ae, 2, 1, 2);
    q4_bitcache_release(cmd);

    /* With a reserve of one the same read-ahead fits, and takes the retired cold slot of c, not hot a. */
    q4_bitcache_command *third = ahead_reserving(cache, &e, 1, 1, 1);
    assert_ahead_filled(third, 1);

    /* Hot a is now the only idle slot and no slot is cold, so another read-ahead is refused; a survives it. */
    assert(!q4_bitcache_begin(cache, &cmd));
    assert_ahead_refused(cmd, &c, 1, 0, 1);
    q4_bitcache_release(cmd);
    assert(demand(cache, &a, 1, &hits) == 0 && hits == 1);

    /* An urgent demand batch takes a, the only slot not pinned. The read-aheads' earlier pins survive it, and
     * their fills are served without reads. */
    assert(demand(cache, &f, 1, NULL) == 1);
    assert(demand(cache, bd, 2, &hits) == 0 && hits == 2);
    assert(demand(cache, &e, 1, &hits) == 0 && hits == 1);

    /* f is hot, so queueing after the urgent batch is still refused. Releasing the farther window with b not
     * promoted retires b's slot: the same read-ahead is then admitted into it, and hot d and f stay. */
    assert(!q4_bitcache_begin(cache, &cmd));
    assert_ahead_refused(cmd, &c, 1, 0, 1);
    q4_bitcache_release(cmd);
    q4_bitcache_release_ahead(farther, bd, (const bool[]){false, true}, 2);
    q4_bitcache_command *fourth = ahead(cache, &c, 1, 1);
    assert_ahead_filled(fourth, 1);
    assert(demand(cache, df, 2, &hits) == 0 && hits == 2);

    q4_bitcache_release_ahead(third, &e, (const bool[]){true}, 1);
    q4_bitcache_release_ahead(fourth, &c, (const bool[]){true}, 1);
    assert(!q4_bitcache_destroy(cache));
}

/* A failed read-ahead is not a cache error: a demand request owns every failure it depends on, and reads again a
 * key whose read-ahead failed. */
static void ahead_failure_test(const char *base_dir, const char *split_dir, id<MTLDevice> dev) {
    uint64_t hits;
    q4bp *sidecar;
    assert(!q4bp_open(split_dir, base_dir, &sidecar, NULL, 0));
    q4bp_expert_view view;
    assert(!q4bp_expert(sidecar, a.layer, a.expert, &view));
    int fd = open_plane(split_dir, "lo", view.layer);
    const off_t offset = (off_t)view.lo_blob.offset;
    const bool keep[] = {true};
    q4_bitcache_command *cmd, *dem;

    /* The read-ahead fails alone, so nothing is poisoned; once the file is good again, demand reads it. */
    q4_bitcache *cache = make_whole(base_dir, split_dir, dev, 2, false, false);
    flip_byte(fd, offset);
    assert(!q4_bitcache_begin(cache, &cmd));
    assert(!q4_bitcache_enqueue_ahead(cmd, &a, 1, 0));
    assert(!q4_bitcache_wait_io_idle(cache) && !q4_bitcache_io_error(cache));
    flip_byte(fd, offset);
    assert(!q4_bitcache_begin(cache, &dem));
    assert(!q4_bitcache_enqueue_exact(dem, &a, NULL, 1));
    assert(!q4_bitcache_seal_enqueued(dem));
    assert(q4_bitcache_get_stats(dem).queued == 1 && !q4_bitcache_io_error(cache));
    q4_bitcache_release(dem);
    q4_bitcache_release_ahead(cmd, &a, keep, 1);
    assert(!q4_bitcache_wait_io_idle(cache));
    assert(demand(cache, &a, 1, &hits) == 0 && hits == 1);
    assert(!q4_bitcache_destroy(cache));

    /* A demand request that depends on a damaged read-ahead owns the failure, whether the read-ahead was still
     * running or had already failed when the request arrived. */
    cache = make_whole(base_dir, split_dir, dev, 2, false, false);
    flip_byte(fd, offset);
    assert(!q4_bitcache_begin(cache, &cmd));
    assert(!q4_bitcache_enqueue_ahead(cmd, &a, 1, 0));
    assert(!q4_bitcache_begin(cache, &dem));
    assert(!q4_bitcache_enqueue_exact(dem, &a, NULL, 1));
    assert(q4_bitcache_seal_enqueued(dem) == EBADMSG);
    assert(q4_bitcache_io_error(cache) == EBADMSG);
    q4_bitcache_release(dem);
    q4_bitcache_release_ahead(cmd, &a, keep, 1);
    flip_byte(fd, offset);
    close(fd);
    q4bp_close(sidecar);
    assert(!q4_bitcache_destroy(cache));
}

static void v4_hybrid_test(const char *base_dir, const char *v4_dir, packfmt *base, id<MTLDevice> dev) {
    const uint64_t v3_lo = 524288, v1_lo = 786432;
    /* 1. Split mode: two distinct lo pools (L0=v3 524288 B, L1=v1 786432 B). */
    {
        q4_bitcache_options o = {.slab = {
            .mem_budget_bytes = 2 * 256 * high_stride + 2 * v3_lo + 2 * v1_lo + 2 * 1024 * 1024,
            .resident_bytes = 65536, .state_bytes = 32768, .scratch_bytes = 16384,
            .io_workers = 2, .gpu_pins = 4}, .commands = 2};
        q4_bitcache *cache = NULL;
        assert(!q4_bitcache_open(base_dir, v4_dir, dev, &o, &cache));
        assert(q4_bitcache_get_format(cache)->fit_layers == 1);
        assert(q4_bitcache_layer_geometry(cache, 0)->lo_blob_bytes == v3_lo);
        assert(q4_bitcache_layer_geometry(cache, 1)->lo_blob_bytes == v1_lo);
        assert(q4_bitcache_layer_pool(cache, 0) != q4_bitcache_layer_pool(cache, 1));
        assert(q4_bitcache_pool_layers_for_layer(cache, 0) == 1);
        assert(q4_bitcache_pool_layers_for_layer(cache, 1) == 1);
        /* Single-buffer getters must refuse multi-pool caches. */
        assert(q4_bitcache_hi_buffer(cache) == nil && q4_bitcache_lo_buffer(cache) == nil);
        id<MTLBuffer> lo0 = q4_bitcache_lo_buffer_for_layer(cache, 0);
        id<MTLBuffer> lo1 = q4_bitcache_lo_buffer_for_layer(cache, 1);
        assert(lo0 != nil && lo1 != nil && lo0 != lo1);
        const q4_bitcache_sizes s = q4_bitcache_get_sizes(cache);
        assert(s.low.slots >= 4);
        assert(s.low.reserved_bytes + s.low.metadata_bytes + s.low.slab_bytes <= o.slab.mem_budget_bytes);

        q4_bitcache_command *cmd = NULL;
        assert(!q4_bitcache_begin(cache, &cmd));
        const q4_bitcache_key pair[] = {a, b}; /* a={0,21} v3, b={1,21} v1 */
        assert(!q4_bitcache_freeze_exact(cmd, pair, 2));
        const q4_bitcache_stats st = q4_bitcache_get_stats(cmd);
        assert(st.queued == 2 && st.reads_completed == 2 && !st.read_failures);
        assert(st.pread_bytes == v3_lo + v1_lo);
        const uint32_t s0 = slot_for(cmd, a), s1 = slot_for(cmd, b);
        assert(s0 < q4_bitcache_active_slots_for_layer(cache, 0));
        assert(s1 < q4_bitcache_active_slots_for_layer(cache, 1));

        /* Verify v3 head lo blob CRC directly from pool 0's buffer. */
        q4bp *sc = NULL;
        assert(q4bp_open(v4_dir, base_dir, &sc, NULL, 0) == Q4BP_OK);
        q4bp_expert_view v0;
        assert(q4bp_expert(sc, 0, 21, &v0) == Q4BP_OK);
        assert(v0.lo_blob.bytes == v3_lo);
        assert(crc32_z(0, (const unsigned char *)lo0.contents + (size_t)s0 * v3_lo, v3_lo) == v0.lo_crc32);
        q4bp_close(sc);

        /* Verify v1 tail GPU parity against base pack using pool 1's buffer. */
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        assert(!q4_bitcache_encode_wait(cb, cmd));
        id<MTLBuffer> bad = encode_compare(cb, cmd, cache, base, b);
        assert(!q4_bitcache_submit(cb, cmd, NULL));
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && *(const uint32_t *)bad.contents == 0);
        q4_bitcache_wait_retired(cmd);
        q4_bitcache_release(cmd);
        assert(!q4_bitcache_destroy(cache));
    }

    /* 2. Whole-expert LRU + pressure_adapt resize + reclaim + per-pool E2BIG. */
    {
        q4_bitcache_options o = {.slab = {
            .mem_budget_bytes = 2 * (v3_lo + high_stride) + 2 * (v1_lo + high_stride) + 2 * 1024 * 1024,
            .io_workers = 2, .gpu_pins = 4, .pressure_adapt = true},
            .commands = 2, .whole_expert_lru = true};
        q4_bitcache *cache = NULL;
        assert(!q4_bitcache_open(base_dir, v4_dir, dev, &o, &cache));
        assert(q4_bitcache_hi_buffer(cache) == nil && q4_bitcache_lo_buffer(cache) == nil);
        id<MTLBuffer> hi0 = q4_bitcache_hi_buffer_for_layer(cache, 0);
        id<MTLBuffer> hi1 = q4_bitcache_hi_buffer_for_layer(cache, 1);
        assert(hi0 != nil && hi1 != nil && hi0 != hi1);
        const q4_bitcache_sizes s = q4_bitcache_get_sizes(cache);
        assert(s.low.slots >= 4);
        assert(s.low.reserved_bytes + s.low.metadata_bytes + s.low.slab_bytes <= o.slab.mem_budget_bytes);

        q4_bitcache_command *cmd = NULL;
        assert(!q4_bitcache_begin(cache, &cmd));
        const q4_bitcache_key four[] = {a, c, b, d};
        assert(!q4_bitcache_freeze_exact(cmd, four, 4));
        const q4_bitcache_stats st = q4_bitcache_get_stats(cmd);
        assert(st.pread_bytes == 2 * (v3_lo + high_stride) + 2 * (v1_lo + high_stride));
        q4_bitcache_release(cmd);

        /* Shrink to 2 slots (1 per pool), check per-pool E2BIG, reclaim, then regrow. */
        q4_slab_resize_report rep = {0};
        assert(!q4_bitcache_resize(cache, 2, &rep));
        assert(rep.to_slots == 2);
        assert(q4_bitcache_active_slots_for_layer(cache, 0) == 1);
        assert(q4_bitcache_active_slots_for_layer(cache, 1) == 1);
        q4_slab_capacity_stats cs = {0};
        q4_bitcache_capacity_stats(cache, &cs);
        assert(cs.active_slots == 2 && cs.capacity_slots == s.low.slots);

        assert(!q4_bitcache_begin(cache, &cmd));
        const q4_bitcache_key two_head[] = {a, c};
        assert(q4_bitcache_freeze_exact(cmd, two_head, 2) == E2BIG);
        const q4_bitcache_key one_each[] = {a, b};
        assert(!q4_bitcache_freeze_exact(cmd, one_each, 2));
        q4_bitcache_release(cmd);
        /* Out-of-range layer keys must fail cleanly with ENOENT before touching the v4 pool map. */
        assert(!q4_bitcache_begin(cache, &cmd));
        const q4_bitcache_key oob = {99, 0};
        assert(q4_bitcache_prefetch(cmd, &oob, 1) == ENOENT);
        q4_bitcache_release(cmd);
        assert(q4_bitcache_prefetch_whole(cache, &oob, 1, &oob, 1) == ENOENT);

        (void)q4_bitcache_reclaim(cache, false, NULL);
        int preparing = q4_bitcache_prepare_growth(cache, s.low.slots, false);
        assert(!preparing || preparing == EINPROGRESS);
        q4_bitcache_cancel_growth(cache);
        assert(q4_bitcache_active_slots_for_layer(cache, 0) == 1);
        assert(q4_bitcache_active_slots_for_layer(cache, 1) == 1);
        assert(!q4_bitcache_resize(cache, s.low.slots, &rep));
        assert(rep.to_slots == s.low.slots);
        assert(!q4_bitcache_destroy(cache));

        /* Initially bind one slot per pool. Growing into the untouched tail
         * must expose the second slot without changing the first one's key. */
        o.slab.initial_budget_bytes = v3_lo + v1_lo + 2 * high_stride + 1024 * 1024;
        assert(!q4_bitcache_open(base_dir, v4_dir, dev, &o, &cache));
        q4_bitcache_capacity_stats(cache, &cs);
        assert(cs.active_slots == 2 && cs.capacity_slots >= 4 && cs.pending_bytes == 0);
        assert(cs.active_low_bytes == v3_lo + v1_lo && cs.active_high_bytes == 2 * high_stride);
        assert(q4_bitcache_lo_buffer_for_layer(cache, 0).length == v3_lo);
        assert(q4_bitcache_lo_buffer_for_layer(cache, 1).length == v1_lo);
        assert(!q4_bitcache_begin(cache, &cmd));
        assert(q4_bitcache_freeze_exact(cmd, two_head, 2) == E2BIG);
        assert(!q4_bitcache_freeze_exact(cmd, one_each, 2));
        q4_bitcache_release(cmd);
        preparing = q4_bitcache_prepare_growth(cache, 4, false);
        assert(!preparing || preparing == EINPROGRESS);
        assert(!q4_bitcache_prepare_growth(cache, 4, true));
        assert(!q4_bitcache_begin(cache, &cmd));
        assert(q4_bitcache_freeze_exact(cmd, two_head, 2) == E2BIG);
        assert(!q4_bitcache_freeze_exact(cmd, one_each, 2));
        assert(!q4_bitcache_get_stats(cmd).pread_bytes);
        assert(q4_bitcache_resize(cache, 4, &rep) == EBUSY);
        q4_bitcache_release(cmd);
        assert(!q4_bitcache_resize(cache, 4, &rep) && rep.from_slots == 2 && !rep.evicted);
        assert(!q4_bitcache_begin(cache, &cmd));
        assert(!q4_bitcache_freeze_exact(cmd, four, 4));
        assert(q4_bitcache_get_stats(cmd).pread_bytes == v3_lo + v1_lo + 2 * high_stride);
        q4_bitcache_release(cmd);
        assert(!q4_bitcache_destroy(cache));
    }
}

int main(int argc, char **argv) {
    assert(argc == 3 || argc == 4);
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        assert(dev);
        packfmt *base;
        assert(!packfmt_open(argv[1], &base, NULL, 0));
        assert(!make_cache(argv[1], argv[2], dev, 0));
        snapshot_test(argv[1], argv[2], base, dev);
        layer_lru_test(argv[1], argv[2], dev);   /* before the tests that damage the staged planes */
        read_ahead_test(argv[1], argv[2], dev);
        ahead_capacity_test(argv[1], argv[2], dev);
        ahead_window_test(argv[1], argv[2], dev);
        growth_test(argv[1], argv[2], dev);
        ahead_failure_test(argv[1], argv[2], dev);
        deferred_high_crc_test(argv[1], argv[2], dev);
        failure_test(argv[1], argv[2], dev);
        if (argc == 4) v4_hybrid_test(argv[1], argv[3], base, dev);
        packfmt_close(base);
        printf("bitcache: budget, exact split GPU parity, multi-layer snapshots, per-layer LRU, payload integrity, and v4 hybrid two-pool checks passed on %s\n",
               dev.name.UTF8String);
    }
    return 0;
}
