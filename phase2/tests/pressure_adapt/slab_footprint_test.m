/* Does shrinking + reclaim actually lower phys_footprint, after GPU use of the larger wrapper? */
#import "slab.m"
#include <assert.h>
#include <stdio.h>
#define PAGE 16384u
enum { COUNT = 1024, GPU_PINS = 8 };
static const size_t STRIDE = 64 * PAGE, HI = 32 * PAGE;
static double fp_mib(void) {
    task_vm_info_data_t info = {0};
    mach_msg_type_number_t c = TASK_VM_INFO_COUNT;
    task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &c);
    return (double)info.phys_footprint / 1048576.0;
}
int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        q4_slab *s = calloc(1, sizeof *s);
        s->hi_stride = HI; s->active_slots = COUNT;
        s->sizes = (q4_slab_sizes){.slots = COUNT, .slot_bytes = STRIDE, .slab_bytes = COUNT * STRIDE};
        s->q_head[0] = s->q_tail[0] = s->q_head[1] = s->q_tail[1] = NONE; s->buckets = 2 * COUNT;
        s->small_limit = small_limit_for(COUNT); s->ghost_cap = COUNT; s->ghost_buckets = 2 * COUNT;
        s->ghost = calloc(COUNT, sizeof *s->ghost);
        s->ghost_lookup = malloc(s->ghost_buckets * sizeof *s->ghost_lookup);
        memset(s->ghost_lookup, 0xff, s->ghost_buckets * sizeof *s->ghost_lookup);
        s->gpu_free_count = s->gpu_limit = GPU_PINS;
        s->slots = calloc(COUNT, sizeof *s->slots);
        s->lookup = malloc(s->buckets * sizeof *s->lookup);
        s->hi_sources = malloc(COUNT * sizeof *s->hi_sources);
        for (uint32_t i = 0; i < COUNT; ++i) s->slots[i].link = i + 1 == COUNT ? NONE : i + 1;
        memset(s->lookup, 0xff, s->buckets * sizeof *s->lookup);
        pthread_mutex_init(&s->lock, NULL); pthread_cond_init(&s->changed, NULL); pthread_cond_init(&s->io, NULL);
        assert(adapt_init(s, dev, COUNT, STRIDE, HI) == 0);
        double base = fp_mib();
        printf("baseline footprint %.0f MiB\n", base);
        /* populate every slot as the engine would (CPU writes via pread), then use the buffers on the GPU */
        for (uint32_t i = 0; i < COUNT; ++i) {
            struct expert_key k = {i % 40, i, false};
            memset(s->data + (size_t)i * STRIDE, (int)(i & 0xff), STRIDE);
            memset(s->hi_data + (size_t)i * HI, (int)(i & 0xff), HI);
            s->slots[i] = (struct slot){.key = k, .state = SLOT_READY, .prev = NONE, .next = NONE, .link = NONE};
            s->lookup[find_bucket(s, k)] = i; queue_front(s, i, SLAB_QUEUE_SMALL);
        }
        s->free_slot = NONE;
        id<MTLBuffer> sink = [dev newBufferWithLength:1 << 20 options:MTLResourceStorageModeShared];
        for (int rep = 0; rep < 2; ++rep) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            for (uint32_t i = 0; i < COUNT; i += 64) {
                [bl copyFromBuffer:(__bridge id<MTLBuffer>)s->buffer sourceOffset:(size_t)i * STRIDE toBuffer:sink destinationOffset:0 size:4096];
                [bl copyFromBuffer:(__bridge id<MTLBuffer>)s->hi_buffer sourceOffset:(size_t)i * HI toBuffer:sink destinationOffset:0 size:4096];
            }
            [bl endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        const double full_mib = fp_mib();
        printf("full: footprint %.0f MiB (+%.0f)\n", full_mib, full_mib - base);
        assert(full_mib - base > 0.9 * COUNT * (STRIDE + HI) / 1048576.0);
        pthread_mutex_lock(&s->lock);
        q4_slab_resize_report r;
        const double t0 = (double)uptime_ns() / 1e9;
        assert(slab_resize_locked(s, COUNT / 4, NULL, NULL, &r) == 0);
        printf("shrink to %d: evicted %zu relocated %zu (%.1f MiB, %.1f ms); footprint %.0f MiB\n", COUNT / 4, r.evicted,
               r.relocated, (double)r.relocated_bytes / 1048576.0, (double)r.relocate_ns / 1e6, fp_mib());
        q4_slab_reclaim_report rr = {0};
        for (unsigned p = 0; p < RECLAIM_MAX_PASSES;) {
            uint64_t due = slab_reclaim_due_ns_locked(s);
            if (!due) break;
            pthread_mutex_unlock(&s->lock);
            while (uptime_ns() < due) usleep(5000);
            pthread_mutex_lock(&s->lock);
            if (slab_reclaim_locked(s, uptime_ns(), &rr)) {
                ++p;
                printf("  pass %u at +%.2fs: bytes %llu MiB dirty %llu MiB verified=%d footprint %.0f MiB\n", rr.attempts,
                       (double)uptime_ns() / 1e9 - t0, (unsigned long long)(rr.bytes >> 20),
                       (unsigned long long)(rr.dirty_bytes >> 20), rr.verified, fp_mib());
                if (rr.verified) break;
            }
        }
        usleep(200000);
        const double full = fp_mib();
        printf("after reclaim: footprint %.0f MiB (expected ~%.0f)\n", full, base + (COUNT / 4) * (STRIDE + HI) / 1048576.0);
        assert(full < base + 0.5 * (full_mib - base)); /* the released three quarters really left phys_footprint */
        /* A pressure reversal during preparation must release the wired
         * tail without exposing it or dropping the surviving prefix. */
        assert(!slab_prepare_growth_locked(s, COUNT, true));
        assert(s->active_slots == COUNT / 4);
        assert(fp_mib() > base + 0.9 * (full_mib - base));
        slab_cancel_growth_locked(s);
        while (slab_reclaim_due_ns_locked(s)) {
            if (!slab_reclaim_locked(s, uptime_ns(), &rr)) usleep(5000);
        }
        assert(rr.verified && s->adapt.dropped_from == COUNT / 4);
        assert(fp_mib() < base + 0.5 * (full_mib - base));
        assert(slab_resize_locked(s, COUNT, NULL, NULL, &r) == 0);
        memset(s->data + (size_t)(COUNT / 4) * STRIDE, 1, (size_t)(COUNT * 3 / 4) * STRIDE);
        memset(s->hi_data + (size_t)(COUNT / 4) * HI, 1, (size_t)(COUNT * 3 / 4) * HI);
        printf("regrown and touched: footprint %.0f MiB\n", fp_mib());
        assert(fp_mib() > base + 0.9 * (full_mib - base));
        puts("slab footprint ok");
        pthread_mutex_unlock(&s->lock);
    }
    return 0;
}
