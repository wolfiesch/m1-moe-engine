#ifndef M1MOE_Q4_SLAB_INTERNAL_H
#define M1MOE_Q4_SLAB_INTERNAL_H

#include "slab.h"
#include <limits.h>
#include <pthread.h>

#define NONE UINT32_MAX

enum { MAX_WORKERS = 32, DEFAULT_WORKERS = 4, DEFAULT_GPU_PINS = 128 };
enum slot_state { SLOT_LOADING, SLOT_READY, SLOT_FAILED };

struct expert_key { uint32_t layer, expert; bool mtp; };
struct slot {
    struct expert_key key;
    enum slot_state state;
    int fd, error;
    uint64_t disk_offset, ready_value, pins;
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
    size_t buckets;
    uint64_t ready_value, cpu_pins;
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

#endif
