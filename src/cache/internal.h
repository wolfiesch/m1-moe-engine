#ifndef M1MOE_Q4_SLAB_INTERNAL_H
#define M1MOE_Q4_SLAB_INTERNAL_H

#include "slab.h"
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>

#define NONE UINT32_MAX

enum { MAX_WORKERS = 32, DEFAULT_WORKERS = 4, DEFAULT_GPU_PINS = 128 };
enum slot_state { SLOT_LOADING, SLOT_READY, SLOT_FAILED };

enum slab_access { SLAB_READY, SLAB_PENDING, SLAB_QUEUED };
struct slab_io_account {
    uint64_t bytes, calls, completed, failed;
    size_t pending;
    int first_error;
};
struct slab_source { int fd; uint64_t offset; bool verify_crc; uint32_t crc; };
struct expert_key { uint32_t layer, expert; bool mtp; };
struct slot {
    struct expert_key key;
    enum slot_state state;
    struct slab_source source;
    int error;
    uint64_t ready_value, pins;
    struct slab_io_account *io_account;
    uint32_t prev, next, link;  /* LRU links; link is free-list or IO queue */
};
struct gpu_pin { uint32_t slot, next; };

struct q4_slab {
    const packfmt *pack;
    void *buffer, *ready_event; /* retained Metal objects */
    unsigned char *data;
    q4_slab_sizes sizes;
    struct slot *slots;
    uint32_t *lookup;           /* slot indices; NONE is empty */
    struct gpu_pin *gpu_pins;
    uint32_t free_slot, lru_head, lru_tail, io_head, io_tail;
    uint32_t gpu_free, gpu_free_count, gpu_limit;
    size_t buckets, io_pending;  /* io_pending includes queued and active reads */
    uint64_t ready_value, cpu_pins;
    atomic_int first_io_error; /* published by workers, independent of command records */
    bool stopping;
    pthread_mutex_t lock;
    pthread_cond_t io, changed;
    unsigned worker_count;
    pthread_t workers[MAX_WORKERS];
};

static inline unsigned slab_workers(const q4_slab_options *o) {
    return o->io_workers ? o->io_workers : DEFAULT_WORKERS;
}
static inline uint32_t slab_gpu_pins(const q4_slab_options *o) {
    return o->gpu_pins ? o->gpu_pins : DEFAULT_GPU_PINS;
}
static inline size_t slab_slot_metadata(void) {
    return sizeof(struct slot) + 2 * sizeof(uint32_t);
}
static inline size_t slab_stack_size(size_t page) {
    size_t bytes = 64 * 1024;
    if (bytes < (size_t)PTHREAD_STACK_MIN) bytes = (size_t)PTHREAD_STACK_MIN;
    return (bytes + page - 1) / page * page;
}

#ifdef __OBJC__
int slab_create(const packfmt *pack, id<MTLDevice> device, const q4_slab_options *options,
                uint64_t stride, uint64_t expert_count, q4_slab **out);
id<MTLBuffer> slab_alloc_buffer(id<MTLDevice> device, size_t length, int *error);
int slab_pread(int fd, void *dst, size_t bytes, uint64_t offset, struct slab_io_account *account);
int slab_nocache(int fd);
/* These three operations require slab->lock; wait may release it. */
int slab_acquire_locked(q4_slab *s, struct expert_key key, struct slab_source source,
                        bool pin, bool wait_for_slot, struct slab_io_account *account,
                        enum slab_access *access, uint32_t *out);
int slab_wait_locked(q4_slab *s, uint32_t slot, bool wait_for_io);
void slab_touch_locked(q4_slab *s, struct expert_key key);
void slab_unpin_locked(q4_slab *s, uint32_t slot);
#endif

#endif
