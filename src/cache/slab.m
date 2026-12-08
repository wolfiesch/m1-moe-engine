#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif

#import "internal.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <zlib.h>

static int pack_error(int rc) {
    switch (rc) {
        case PACKFMT_OK: return 0;
        case PACKFMT_NOT_FOUND: return ENOENT;
        case PACKFMT_NOMEM: return ENOMEM;
        case PACKFMT_INVALID: return EINVAL;
        default: return EIO;
    }
}

static bool same_key(struct expert_key a, struct expert_key b) {
    return a.layer == b.layer && a.expert == b.expert && a.mtp == b.mtp;
}

static size_t bucket(const q4_slab *s, struct expert_key key) {
    uint64_t h = ((uint64_t)key.layer << 32) | key.expert;
    h += key.mtp ? 0x9e3779b97f4a7c15ULL : 0;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    return (h ^ (h >> 31)) % s->buckets;
}

static size_t next_bucket(const q4_slab *s, size_t at) { return at + 1 == s->buckets ? 0 : at + 1; }

static size_t find_bucket(const q4_slab *s, struct expert_key key) {
    size_t at = bucket(s, key);
    while (s->lookup[at] != NONE && !same_key(s->slots[s->lookup[at]].key, key))
        at = next_bucket(s, at);
    return at;
}

static void remove_key(q4_slab *s, struct expert_key key) {
    size_t hole = find_bucket(s, key);
    for (size_t at = next_bucket(s, hole); s->lookup[at] != NONE; at = next_bucket(s, at)) {
        size_t home = bucket(s, s->slots[s->lookup[at]].key);
        /* Move a displaced entry only when its probe sequence crosses the hole. */
        if (hole <= at ? (home <= hole || home > at) : (home <= hole && home > at)) {
            s->lookup[hole] = s->lookup[at];
            hole = at;
        }
    }
    s->lookup[hole] = NONE;
}

static void lru_remove(q4_slab *s, uint32_t index) {
    struct slot *slot = &s->slots[index];
    if (slot->prev != NONE) s->slots[slot->prev].next = slot->next;
    else s->lru_head = slot->next;
    if (slot->next != NONE) s->slots[slot->next].prev = slot->prev;
    else s->lru_tail = slot->prev;
}

static void lru_front(q4_slab *s, uint32_t index) {
    s->slots[index].prev = NONE;
    s->slots[index].next = s->lru_head;
    if (s->lru_head != NONE) s->slots[s->lru_head].prev = index;
    else s->lru_tail = index;
    s->lru_head = index;
}

static void unindex(q4_slab *s, uint32_t index) {
    remove_key(s, s->slots[index].key);
    lru_remove(s, index);
}

static void free_failed(q4_slab *s, uint32_t index) {
    unindex(s, index);
    s->slots[index].link = s->free_slot;
    s->free_slot = index;
}

void slab_unpin_locked(q4_slab *s, uint32_t index) {
    struct slot *slot = &s->slots[index];
    if (!--slot->pins && slot->state != SLOT_LOADING) {
        if (slot->state == SLOT_FAILED) free_failed(s, index);
        pthread_cond_broadcast(&s->changed);
    }
}

int slab_pread(int fd, void *dst, size_t bytes, uint64_t offset, struct slab_io_account *account) {
    unsigned char *next = dst;
    while (bytes) {
        if (account) ++account->calls;
        ssize_t n = pread(fd, next, bytes, (off_t)offset);
        if (n < 0) { if (errno == EINTR) continue; return errno; }
        if (!n) return EIO;
        if (account) account->bytes += (size_t)n;
        next += n;
        offset += (size_t)n;
        bytes -= (size_t)n;
    }
    return 0;
}

static void *io_worker(void *arg) {
    q4_slab *s = arg;
    pthread_mutex_lock(&s->lock);
    for (;;) {
        while (s->io_head == NONE && !s->stopping) pthread_cond_wait(&s->io, &s->lock);
        if (s->io_head == NONE) break;
        uint32_t index = s->io_head;
        struct slot *slot = &s->slots[index];
        s->io_head = slot->link;
        if (s->io_head == NONE) s->io_tail = NONE;
        pthread_mutex_unlock(&s->lock);
        struct slab_io_account io = {0};
        void *dst = s->data + (size_t)index * s->sizes.slot_bytes;
        int err = slab_pread(slot->source.fd, dst, s->sizes.slot_bytes,
                             slot->source.offset, slot->io_account ? &io : NULL);
        if (!err && slot->source.verify_crc && crc32_z(0, dst, s->sizes.slot_bytes) != slot->source.crc)
            err = EBADMSG;
        @autoreleasepool {
            pthread_mutex_lock(&s->lock);
            if (err && !atomic_load_explicit(&s->first_io_error, memory_order_relaxed))
                atomic_store_explicit(&s->first_io_error, err, memory_order_relaxed);
            if (!err && s->ready_value == UINT64_MAX) err = EOVERFLOW;
            if (slot->io_account) {
                struct slab_io_account *a = slot->io_account;
                a->calls += io.calls;
                a->bytes += io.bytes;
                a->failed += err != 0;
                a->completed += err == 0;
                --a->pending;
                if (err && !a->first_error) a->first_error = err;
                slot->io_account = NULL;
            }
            if (err) {
                slot->error = err;
                slot->state = SLOT_FAILED;
                if (!slot->pins) free_failed(s, index);
            } else {
                /* Allocate values in completion order under the same lock used
                 * for publication. A higher value cannot expose unfinished IO. */
                slot->ready_value = ++s->ready_value;
                ((__bridge id<MTLSharedEvent>)s->ready_event).signaledValue = slot->ready_value;
                slot->state = SLOT_READY;
            }
            --s->io_pending;
            pthread_cond_broadcast(&s->changed);
        }
    }
    pthread_mutex_unlock(&s->lock);
    return NULL;
}

static void rebase(q4_affine_view *v, uint64_t disk, uint64_t memory) {
    v->q.offset = memory + (v->q.offset - disk);
    v->scale.offset = memory + (v->scale.offset - disk);
    v->bias.offset = memory + (v->bias.offset - disk);
}

void slab_touch_locked(q4_slab *s, struct expert_key key) {
    uint32_t index = s->lookup[find_bucket(s, key)];
    if (index != NONE && s->slots[index].state == SLOT_READY) {
        lru_remove(s, index);
        lru_front(s, index);
    }
}

int slab_acquire_locked(q4_slab *s, struct expert_key key, struct slab_source source,
                        bool pin, bool wait_for_slot, struct slab_io_account *account,
                        enum slab_access *access, uint32_t *out) {
    for (;;) {
        uint32_t index = s->lookup[find_bucket(s, key)];
        if (index != NONE) {
            struct slot *slot = &s->slots[index];
            if (slot->state == SLOT_FAILED) return slot->error;
            if (pin && slot->pins == UINT64_MAX) return EOVERFLOW;
            *access = slot->state == SLOT_READY ? SLAB_READY : SLAB_PENDING;
            lru_remove(s, index);
            lru_front(s, index);
        } else {
            if (s->free_slot != NONE) {
                index = s->free_slot;
                s->free_slot = s->slots[index].link;
            } else {
                for (index = s->lru_tail; index != NONE; index = s->slots[index].prev)
                    if (!s->slots[index].pins && s->slots[index].state == SLOT_READY) break;
                if (index == NONE) {
                    if (!wait_for_slot) return EAGAIN;
                    pthread_cond_wait(&s->changed, &s->lock);
                    continue;
                }
                unindex(s, index);
            }
            s->slots[index] = (struct slot){.key = key, .state = SLOT_LOADING, .source = source,
                                           .io_account = account, .link = NONE};
            if (account) ++account->pending;
            s->lookup[find_bucket(s, key)] = index;
            lru_front(s, index);
            if (s->io_tail != NONE) s->slots[s->io_tail].link = index;
            else s->io_head = index;
            s->io_tail = index;
            ++s->io_pending;
            *access = SLAB_QUEUED;
            pthread_cond_signal(&s->io);
            pthread_cond_broadcast(&s->changed);
        }
        if (pin) ++s->slots[index].pins;
        *out = index;
        return 0;
    }
}

int q4_slab_acquire(q4_slab *s, uint32_t layer, bool mtp, uint32_t expert,
                    bool wait_for_slot, q4_slab_lease *out) {
    if (!s || !out) return EINVAL;
    *out = (q4_slab_lease){0};
    packfmt_expert_view view;
    int err = pack_error(packfmt_expert(s->pack, layer, mtp, expert, &view));
    if (err) return err;
    struct expert_key key = {.layer = layer, .expert = expert, .mtp = mtp};
    struct slab_source source = {.fd = view.fd, .offset = view.blob.offset};
    pthread_mutex_lock(&s->lock);
    if (s->cpu_pins == UINT64_MAX) {
        pthread_mutex_unlock(&s->lock);
        return EOVERFLOW;
    }
    ++s->cpu_pins;
    uint32_t index;
    enum slab_access access;
    err = slab_acquire_locked(s, key, source, true, wait_for_slot, NULL, &access, &index);
    if (err) --s->cpu_pins;
    pthread_mutex_unlock(&s->lock);
    if (err) return err;
    uint64_t memory = (uint64_t)index * s->sizes.slot_bytes;
    *out = (q4_slab_lease){.blob = {memory, view.blob.bytes}, .gate_up = view.gate_up,
                          .down = view.down, ._owner = s, ._slot = index};
    rebase(&out->gate_up, view.blob.offset, memory);
    rebase(&out->down, view.blob.offset, memory);
    return 0;
}

int slab_wait_locked(q4_slab *s, uint32_t index, bool wait_for_io) {
    const struct slot *slot = &s->slots[index];
    while (slot->state == SLOT_LOADING) {
        if (!wait_for_io) return EAGAIN;
        pthread_cond_wait(&s->changed, &s->lock);
    }
    return slot->error;
}

int q4_slab_wait(const q4_slab_lease *lease, bool wait_for_io) {
    if (!lease || !lease->_owner) return EINVAL;
    q4_slab *s = lease->_owner;
    pthread_mutex_lock(&s->lock);
    int err = slab_wait_locked(s, lease->_slot, wait_for_io);
    pthread_mutex_unlock(&s->lock);
    return err;
}

void q4_slab_release(q4_slab_lease *lease) {
    if (!lease || !lease->_owner) return;
    q4_slab *s = lease->_owner;
    pthread_mutex_lock(&s->lock);
    --s->cpu_pins;
    slab_unpin_locked(s, lease->_slot);
    *lease = (q4_slab_lease){0};
    pthread_mutex_unlock(&s->lock);
}

q4_slab_sizes q4_slab_get_sizes(const q4_slab *s) { return s ? s->sizes : (q4_slab_sizes){0}; }
id<MTLBuffer> q4_slab_buffer(q4_slab *s) { return s ? (__bridge id<MTLBuffer>)s->buffer : nil; }

static void dispose(q4_slab *s) {
    if (s->buffer) CFRelease(s->buffer);  /* buffer deallocator owns the aligned allocation */
    if (s->ready_event) CFRelease(s->ready_event);
    free(s->slots);
    free(s->lookup);
    free(s->gpu_pins);
    free(s);
}

int q4_slab_destroy(q4_slab *s) {
    if (!s) return 0;
    pthread_mutex_lock(&s->lock);
    if (s->cpu_pins) { pthread_mutex_unlock(&s->lock); return EBUSY; }
    s->stopping = true;
    pthread_cond_broadcast(&s->io);
    while (s->gpu_free_count != s->gpu_limit) pthread_cond_wait(&s->changed, &s->lock);
    pthread_mutex_unlock(&s->lock);
    for (unsigned i = 0; i < s->worker_count; ++i) pthread_join(s->workers[i], NULL);
    pthread_cond_destroy(&s->changed);
    pthread_cond_destroy(&s->io);
    pthread_mutex_destroy(&s->lock);
    dispose(s);
    return 0;
}

int slab_nocache(int fd) {
    int result;
    do { result = fcntl(fd, F_NOCACHE, 1); } while (result < 0 && errno == EINTR);
    return result < 0 ? errno : 0;
}

static int configure_expert_files(const packfmt *pack, uint64_t *total) {
    /* FORMAT.md §6: a native pack shares one geometry across every expert file.
     * Configure just those borrowed FDs once; neither resident nor Engram FDs
     * have their cache policy changed here. */
    uint64_t files = 0;
    for (unsigned mtp = 0; mtp <= 1; ++mtp) {
        for (uint32_t layer = 0;; ++layer) {
            packfmt_expert_view view;
            int rc = packfmt_expert(pack, layer, mtp, 0, &view);
            if (rc == PACKFMT_NOT_FOUND) break;
            if (rc != PACKFMT_OK) return pack_error(rc);
            int err = slab_nocache(view.fd);
            if (err) return err;
            ++files;
        }
    }
    uint32_t lo = 0, hi = UINT32_MAX; /* first index outside the common expert range */
    while (hi - lo > 1) {
        uint32_t mid = lo + (hi - lo) / 2;
        packfmt_expert_view view;
        int rc = packfmt_expert(pack, 0, false, mid, &view);
        if (rc == PACKFMT_OK) lo = mid;
        else if (rc == PACKFMT_NOT_FOUND) hi = mid;
        else return pack_error(rc);
    }
    *total = files > UINT64_MAX / hi ? UINT64_MAX : files * hi;
    return 0;
}

int q4_slab_create(const packfmt *pack, id<MTLDevice> device,
                   const q4_slab_options *o, q4_slab **out) {
    if (!out) return EINVAL;
    *out = NULL;
    if (!pack || !device || !o) return EINVAL;

    packfmt_expert_view probe;
    int err = pack_error(packfmt_expert(pack, 0, false, 0, &probe));
    if (err) return err;
    uint64_t expert_count;
    err = configure_expert_files(pack, &expert_count);
    if (err) return err;
    return slab_create(pack, device, o, probe.blob.bytes, expert_count, out);
}

id<MTLBuffer> slab_alloc_buffer(id<MTLDevice> device, size_t length, int *error) {
    size_t page = (size_t)getpagesize();
    void *base;
    bool mapped = page >= Q4_FILE_PAGE_BYTES;
    if (mapped) {
        base = mmap(NULL, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (base == MAP_FAILED) { *error = errno; return nil; }
    } else {
        *error = posix_memalign(&base, Q4_FILE_PAGE_BYTES, length);
        if (*error) return nil;
    }
    *error = 0;
    id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:base length:length
                                                   options:MTLResourceStorageModeShared
                                               deallocator:^(void *p, NSUInteger length) {
        if (mapped) munmap(p, length);
        else free(p);
    }];
    if (!buffer) {
        if (mapped) munmap(base, length);
        else free(base);
        *error = ENOMEM;
    }
    return buffer;
}

int slab_create(const packfmt *pack, id<MTLDevice> device, const q4_slab_options *o,
                uint64_t stride, uint64_t expert_count, q4_slab **out) {
    size_t page = (size_t)getpagesize();
    q4_slab_plan_info plan;
    int err = q4_slab_plan(o, stride, &plan);
    if (err) return err;
    unsigned workers = slab_workers(o);
    uint32_t gpu_pins = slab_gpu_pins(o);
    size_t stack_bytes = slab_stack_size(page);
    uint64_t count = plan.slots;
    uint64_t device_slots = device.maxBufferLength / stride;
    if (!device_slots) return ENOSPC;
    if (count > device_slots) count = device_slots;
    if (count > expert_count) count = expert_count;
    if (!count) return ENOSPC;

    q4_slab *s = calloc(1, sizeof *s);
    if (!s) return ENOMEM;
    s->pack = pack;
    atomic_init(&s->first_io_error, 0);
    s->sizes = (q4_slab_sizes){.slots = count, .slot_bytes = stride, .slab_bytes = count * stride,
                             .reserved_bytes = plan.reserved_total,
                             .metadata_bytes = plan.metadata_bytes - (plan.slots - count) * slab_slot_metadata()};
    s->io_head = s->io_tail = s->lru_head = s->lru_tail = NONE;
    s->buckets = 2 * (size_t)count;
    s->gpu_free_count = s->gpu_limit = gpu_pins;
    s->slots = calloc(count, sizeof *s->slots);
    s->lookup = malloc(s->buckets * sizeof *s->lookup);
    s->gpu_pins = calloc(gpu_pins, sizeof *s->gpu_pins);
    if (!s->slots || !s->lookup || !s->gpu_pins) { dispose(s); return ENOMEM; }
    for (uint32_t i = 0; i < count; ++i) s->slots[i].link = i + 1 == count ? NONE : i + 1;
    for (uint32_t i = 0; i < gpu_pins; ++i) s->gpu_pins[i].next = i + 1 == gpu_pins ? NONE : i + 1;
    memset(s->lookup, 0xff, s->buckets * sizeof *s->lookup);

    id<MTLBuffer> buffer = slab_alloc_buffer(device, s->sizes.slab_bytes, &err);
    if (!buffer) { dispose(s); return err; }
    s->data = buffer.contents;
    s->buffer = (__bridge_retained void *)buffer;
    id<MTLSharedEvent> ready = [device newSharedEvent];
    if (!ready) { dispose(s); return ENOTSUP; }
    s->ready_event = (__bridge_retained void *)ready;
    err = pthread_mutex_init(&s->lock, NULL);
    if (err) { dispose(s); return err; }
    err = pthread_cond_init(&s->io, NULL);
    if (err) { pthread_mutex_destroy(&s->lock); dispose(s); return err; }
    err = pthread_cond_init(&s->changed, NULL);
    if (err) { pthread_cond_destroy(&s->io); pthread_mutex_destroy(&s->lock); dispose(s); return err; }
    pthread_attr_t attr;
    err = pthread_attr_init(&attr);
    if (err) { q4_slab_destroy(s); return err; }
    err = pthread_attr_setstacksize(&attr, stack_bytes);
    if (!err) err = pthread_attr_setguardsize(&attr, page);
    while (!err && s->worker_count < workers) {
        err = pthread_create(&s->workers[s->worker_count], &attr, io_worker, s);
        if (!err) ++s->worker_count;
    }
    pthread_attr_destroy(&attr);
    if (err) { q4_slab_destroy(s); return err; }
    *out = s;
    return 0;
}

static q4_slab *batch_slab(id<MTLCommandBuffer> cb, const q4_slab_lease *leases, size_t count) {
    if (!cb || !leases || !count || cb.status != MTLCommandBufferStatusNotEnqueued) return NULL;
    q4_slab *s = leases[0]._owner;
    if (!s || cb.device != q4_slab_buffer(s).device) return NULL;
    for (size_t i = 1; i < count; ++i) if (leases[i]._owner != s) return NULL;
    return s;
}

int q4_slab_encode_wait(id<MTLCommandBuffer> cb, q4_slab_lease *leases,
                        size_t count, bool wait_for_io) {
    q4_slab *s = batch_slab(cb, leases, count);
    if (!s) return EINVAL;
    const void *command = (__bridge const void *)cb;
    pthread_mutex_lock(&s->lock);
    uint64_t value = 0;
    int err = 0;
    for (size_t i = 0; i < count; ++i) {
        if (leases[i]._command && leases[i]._command != command) { err = EINVAL; break; }
        int status = slab_wait_locked(s, leases[i]._slot, wait_for_io);
        if (status == EAGAIN && s->slots[leases[i]._slot].state == SLOT_LOADING) { err = EAGAIN; continue; }
        if (status) { err = status; break; }
        uint64_t required = s->slots[leases[i]._slot].ready_value;
        if (required > value) value = required;
    }
    pthread_mutex_unlock(&s->lock);
    if (err) return err;
    [cb encodeWaitForEvent:(__bridge id<MTLSharedEvent>)s->ready_event value:value];
    for (size_t i = 0; i < count; ++i) leases[i]._command = command;
    return 0;
}

int q4_slab_submit(id<MTLCommandBuffer> cb, q4_slab_lease *leases, size_t count,
                   id<MTLSharedEvent> __autoreleasing *retired) {
    if (retired) *retired = nil;
    q4_slab *s = batch_slab(cb, leases, count);
    if (!s) return EINVAL;
    if (count > s->gpu_limit) return E2BIG;
    for (size_t i = 0; i < count; ++i)
        if (leases[i]._command != (__bridge const void *)cb) return EINVAL;

    pthread_mutex_lock(&s->lock);
    if (count > s->gpu_free_count) { pthread_mutex_unlock(&s->lock); return EAGAIN; }
    id<MTLSharedEvent> done = [cb.device newSharedEvent];
    if (!done) { pthread_mutex_unlock(&s->lock); return ENOMEM; }
    uint32_t head = NONE;
    for (size_t i = 0; i < count; ++i) {
        uint32_t at = s->gpu_free;
        s->gpu_free = s->gpu_pins[at].next;
        s->gpu_pins[at] = (struct gpu_pin){.slot = leases[i]._slot, .next = head};
        head = at;
        leases[i] = (q4_slab_lease){0};
    }
    s->gpu_free_count -= (uint32_t)count;
    s->cpu_pins -= count;
    pthread_mutex_unlock(&s->lock);

    /* Per-command events cannot leapfrog across independent queues. Reclaim
     * only at terminal status, including failures that never signal done. */
    [cb encodeSignalEvent:done value:1];
    /* A command buffer with unretained references must also keep this event
     * alive through terminal status, even when the caller did not request it. */
    void *event_ref = (__bridge_retained void *)done;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        (void)completed;
        CFRelease(event_ref);
        pthread_mutex_lock(&s->lock);
        for (uint32_t at = head; at != NONE;) {
            struct gpu_pin *pin = &s->gpu_pins[at];
            uint32_t next = pin->next;
            slab_unpin_locked(s, pin->slot);
            pin->next = s->gpu_free;
            s->gpu_free = at;
            at = next;
        }
        s->gpu_free_count += (uint32_t)count;
        pthread_cond_broadcast(&s->changed);
        pthread_mutex_unlock(&s->lock);
    }];
    [cb commit];
    if (retired) *retired = done;
    return 0;
}
