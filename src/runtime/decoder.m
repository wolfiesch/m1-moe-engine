#import "decoder.h"
#import "bind.h"
#import "txn.h"
#import "cpu_assist.h"
#import "cpu_z.h"
#import "stream_selective.h"
#import "../cache/bitcache.h"
#import "../cache/pressure.h"
#import "../kernels/affine.h"
#import "../kernels/dense_affine.h"
#import "../kernels/dense_experts.h"
#import "../kernels/moe_cpu_shared.h"
#import "cpu_assist.h"
#include "p1_dense.inc"
#include <errno.h>
#include <stdatomic.h>
#include <mach/mach.h>
#include <os/lock.h>
#include <stdio.h>
#include <time.h>
#include <string.h>
#include <unistd.h>

static BOOL reject(NSError **err, NSString *why) {
    if (err) *err = [NSError errorWithDomain:@"m1moe.decoder" code:1
                                    userInfo:@{NSLocalizedDescriptionKey:why}];
    return NO;
}
static hc_slice whole(id<MTLBuffer> b) { return (hc_slice){b,0}; }

static BOOL cache_error(NSError **error, NSString *action, int status) {
    return reject(error,[NSString stringWithFormat:@"%@: %s (%d)",action,strerror(status),status]);
}
static BOOL validate_sidecar(NSString *base, NSString *split, BOOL requireExact, NSError **error) {
    q4bp *reader = NULL;
    char why[256] = {0};
    int status = q4bp_open(split.fileSystemRepresentation,base.fileSystemRepresentation,&reader,why,sizeof why);
    if (status != Q4BP_OK) return reject(error,[NSString stringWithFormat:@"Invalid split sidecar: %s",why]);
    const q4bp_info *f = q4bp_get_info(reader);
    const BOOL valid = f->base_verified && f->scope == Q4BP_SCOPE_ALL_LAYERS && f->base_main_layers == Q4_DECODER_LAYERS;
    const BOOL lossy = f->geometry.lo_bits == 1 && !f->geometry.down_lo_bits;
    q4bp_close(reader);
    if (requireExact && lossy) return reject(error,@"A lo1 sidecar cannot recover original Q4 weights; use research midpoint without heavy exact");
    return valid || reject(error,@"Target split mode requires an exact-bound ALL_LAYERS sidecar");
}

enum {
    ExpertCount = 256, SeedKeyCount = Q4_DECODER_LAYERS*ExpertCount,
    RouteKeysPerToken = Q4_DECODER_LAYERS*Q4_ROUTER_K, HeavyMisses = 3,
    StreamPrefillSubTile = 32, StreamPrefillMaxExperts = 32, StreamPrefillMaxAssign = 1536,
    /* Dense attention projections: a chunk shorter than MinTokens does not repay one expansion per layer;
     * the wider sub-tile spreads the per-sub-tile encoder and GEMM dispatches over more tokens. */
    StreamPrefillDenseMinTokens = 64, StreamPrefillDenseSubTile = 512,
    /* Dense Phase 1 HC mixes run over this many tokens at a time (a multiple of the sub-tile): each mix expands
     * its three weight matrices to FP32 once per group, so larger groups amortize that expansion. */
    StreamPrefillDenseMixGroup = 512,
    /* Dense routed experts: below this many routed tokens in a batch, an expert's FP16 expansion and GEMM
     * dispatches cost more than its grouped tiles. */
    StreamPrefillDenseExpertMinTokens = 32,
    /* Reserve half of the first dense tile for a continuation. */
    StreamPrefillPrefixDenseMinTokens = StreamPrefillDenseExpertMinTokens / 2,
    /* The shared expert of a streaming prefill chunk runs on the CPU, beside the GPU's routed experts, from this many
     * tokens. Shorter chunks wait on the SSD reads of the routed experts rather than on GPU time, so the GPU time the
     * move frees does not shorten them and the CPU job only adds contention. */
    StreamPrefillCpuSharedMinTokens = 1024,
    /* Streaming prefill reads layer L+1's experts from SSD while layer L's last batches and layer L+1's
     * attention run. A shorter chunk routes to too few experts for one layer's whole set to be worth reading. */
    StreamPrefillReadAheadMinTokens = 512,
    /* Most tiles one chunk can hold when its DeltaNet z products run on the CPU: each tile is one CPU job. */
    StreamPrefillCpuZMaxTiles = 8
};
_Static_assert(Q4_ROUTER_K == 8, "Heavy exact policy is defined on eight routes");

static BOOL heavy_token_layer(uint32_t missing) { return __builtin_popcount(missing) >= HeavyMisses; }

typedef struct {
    uint8_t selected[SeedKeyCount/8];
    size_t ranked, slots;
} lo2_seed;

static BOOL has_seed_key(const uint8_t *keys, unsigned key) {
    return keys[key/8] & (1u << (key%8));
}
static void add_seed_key(uint8_t *keys, unsigned key) {
    keys[key/8] |= 1u << (key%8);
}
static int seed_next(FILE *file) {
    int ch;
    do { ch = fgetc(file); } while (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r');
    return ch;
}

/* The wire contract is a plain JSON array of distinct decimal integer keys.
 * Parse the entire file even when the tail won't fit; rank controls selection,
 * not read order. Reject floats/exponents, bools, overflow and trailing data. */
static BOOL read_lo2_seed(FILE *file, const size_t poolCap[2], const uint32_t layerPool[Q4_DECODER_LAYERS],
                          lo2_seed *out) {
    *out = (lo2_seed){0};
    uint8_t seen[SeedKeyCount/8] = {0};
    size_t poolUsed[2] = {0, 0};
    if (seed_next(file) != '[') return NO;
    int ch = seed_next(file);
    if (ch != ']') for (;;) {
        unsigned key = 0;
        if (ch < '0' || ch > '9') return NO;
        if (ch == '0') ch = fgetc(file); /* leading zero cannot be followed by another digit */
        else do {
            key = key*10+(unsigned)(ch-'0');
            if (key >= SeedKeyCount) return NO;
            ch = fgetc(file);
        } while (ch >= '0' && ch <= '9');
        while (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') ch = fgetc(file);
        if (has_seed_key(seen,key)) return NO;
        add_seed_key(seen,key);
        ++out->ranked;
        const uint32_t pool = layerPool[key/ExpertCount];
        if (pool < 2 && poolUsed[pool] < poolCap[pool]) {
            add_seed_key(out->selected,key);
            ++poolUsed[pool];
            ++out->slots;
        }
        if (ch == ']') break;
        if (ch != ',') return NO;
        ch = seed_next(file);
    }
    return seed_next(file) == EOF && !ferror(file);
}

static BOOL prewarm_lo2(q4_bitcache *cache, const char *path, const uint32_t *layerSlots,
                        q4_decoder_seed_startup *out, NSError **error) {
    const uint64_t begin = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    FILE *file = fopen(path,"rb");
    if (!file) return cache_error(error,@"Opening low-plane seed",errno);
    const q4_bitcache_sizes sizes = q4_bitcache_get_sizes(cache);
    size_t poolCap[2] = {0, 0};
    uint32_t layerPool[Q4_DECODER_LAYERS] = {0};
    for (unsigned layer=0; layer<Q4_DECODER_LAYERS; ++layer) {
        const uint32_t p = q4_bitcache_layer_pool(cache,layerSlots[layer]);
        if (p >= 2) { fclose(file); return reject(error,@"Unexpected bitcache pool index"); }
        layerPool[layer] = p;
        poolCap[p] = q4_bitcache_active_slots_for_layer(cache,layerSlots[layer]);
    }
    lo2_seed seed;
    const BOOL valid = read_lo2_seed(file,poolCap,layerPool,&seed);
    fclose(file);
    if (!valid) return reject(error,@"Invalid low-plane seed: expected distinct integer keys 0...10239");
    q4_bitcache_stats stats = {0};
    if (seed.slots) {
        q4_bitcache_command *cmd = NULL;
        int status = q4_bitcache_begin(cache,&cmd);
        /* ALL_LAYERS is dense. The low files are separate per layer, with
         * ascending experts at ascending offsets. Enqueue one file at a
         * time, in offset order, then drain its FIFO reads before the next.
         * On this empty slab the distinct selected set fits without eviction. */
        uint64_t expectedBytes = 0;
        for (unsigned layer=0; !status && layer<Q4_DECODER_LAYERS; ++layer) {
            q4_bitcache_key keys[ExpertCount];
            size_t count = 0;
            for (unsigned e=0; e<ExpertCount; ++e)
                if (has_seed_key(seed.selected,layer*ExpertCount+e))
                    keys[count++] = (q4_bitcache_key){layerSlots[layer],e};
            if (!count) continue;
            const q4bp_geometry *lg = q4_bitcache_layer_geometry(cache,layerSlots[layer]);
            expectedBytes += (uint64_t)count * (lg ? lg->lo_blob_bytes : sizes.low.slot_bytes);
            status = q4_bitcache_prefetch(cmd,keys,count);
            if (!status) status = q4_bitcache_wait_reads(cmd);
        }
        if (cmd) stats = q4_bitcache_get_stats(cmd);
        q4_bitcache_release(cmd);
        if (status) return cache_error(error,@"Reading ranked low-plane seed",status);
        if (stats.queued != seed.slots || stats.reads_completed != seed.slots ||
            stats.pread_bytes != expectedBytes)
            return reject(error,@"Low-plane seed did not fill each selected slot exactly once");
    }
    *out = (q4_decoder_seed_startup){seed.ranked,seed.slots,stats.pread_calls,stats.pread_bytes,
                                    clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-begin};
    return YES;
}

/* Base pack ID of the frozen table in q4_bitplanes.h, not a geometry match. */
static const uint8_t calibrated_midpoint_pack_id[16] = {
    0x8e,0xfc,0x6d,0x13,0x3e,0xe4,0xaf,0xeb,0xcf,0xb5,0xb5,0x26,0xab,0x2c,0xf6,0xc7
};
typedef struct {
    uint64_t start, prior_ple_ns, ranges;
} step_encode_timing;
/* Miss-layer hysteresis of the speculative indirect gate. B=1 and wide (B>1) verifies route up to B times as
 * many experts per layer, so each width class keeps its own estimate and the B=1 policy is never perturbed. */
typedef struct {
    float ewma;
    BOOL initialized, eventFallback;
} spec_miss_state;
/* Counter sample slots: range pairs, then each event-gated layer's
 * router-pass end and expert-pass start, then its stage pairs. */
enum {
    GPUGateSample = 2*Q4_DECODE_RANGES,
    GPUStageSample = GPUGateSample+2*Q4_DECODER_LAYERS,
    GPUSampleCount = GPUStageSample+2*Q4_LAYER_STAGES*Q4_DECODER_LAYERS
};
typedef struct {
    Q4EdgeResult *__strong output;
    id<MTLBuffer> __strong decisions;
    id<MTLBuffer> __strong verificationLogits;
    unsigned residual;
} tile_result;

/* gufo 962cfde docs/internal/models/qwen4-35b-a3b/README.md, DFlash2:
 * config IDs plus one, then the mixed read actually consumed by attention. */
static const uint32_t tap_layers[Q4_DFLASH2_TAP_COUNT] = {20,24,28,32,36};
enum { TapCommitted, TapTentative };
typedef struct {
    __strong id<MTLBuffer> buffers[2];
    uint32_t first[2], count[2], stride[2];
    BOOL transient[2];
    BOOL enabled;
} tap_store;

static void tap_clear(tap_store *s) {
    s->count[TapCommitted] = s->count[TapTentative] = 0;
    for (unsigned b = 0; b < 2; ++b) {
        if (s->transient[b]) { s->buffers[b] = nil; s->stride[b] = 0; s->transient[b] = NO; }
    }
}

static void tap_enable(tap_store *s, BOOL enabled) {
    if (s->enabled == enabled) return;
    s->enabled = enabled;
    tap_clear(s);
    if (!enabled) {
        s->buffers[TapCommitted] = s->buffers[TapTentative] = nil;
        s->stride[TapCommitted] = s->stride[TapTentative] = 0;
    }
}

static NSUInteger tap_stride(uint32_t tileLimit, uint32_t hidden) {
    return (NSUInteger)tileLimit*hidden*sizeof(float);
}

static id<MTLBuffer> tap_prepare(tap_store *s, id<MTLDevice> device, BOOL verifying,
                                uint32_t tileLimit, uint32_t hidden) {
    if (!s->enabled) return nil;
    const unsigned bank = verifying ? TapTentative : TapCommitted;
    const NSUInteger bytes = Q4_DFLASH2_TAP_COUNT*tap_stride(tileLimit,hidden);
    if (s->transient[bank] || s->buffers[bank].length < bytes) {
        s->buffers[bank] = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        s->transient[bank] = NO;
    }
    s->stride[bank] = tileLimit;
    return s->buffers[bank];
}

static void tap_record(tap_store *s, BOOL verifying, uint32_t first, uint32_t count) {
    if (!s->enabled) return;
    const unsigned bank = verifying ? TapTentative : TapCommitted;
    s->first[bank] = first;
    s->count[bank] = count;
}

static void tap_record_stream(tap_store *s, id<MTLBuffer> buffer, uint32_t first, uint32_t count) {
    if (!s->enabled) return;
    s->buffers[TapCommitted] = buffer;
    s->first[TapCommitted] = first;
    s->count[TapCommitted] = count;
    s->stride[TapCommitted] = count;
    s->transient[TapCommitted] = YES;
    s->count[TapTentative] = 0;
}

static void tap_release_transient(tap_store *s) {
    for (unsigned b = 0; b < 2; ++b) {
        if (s->transient[b]) {
            s->buffers[b] = nil;
            s->count[b] = 0;
            s->stride[b] = 0;
            s->transient[b] = NO;
        }
    }
}

/* Publish only accepted rows. Rejected suffix bytes remain unobservable. */
static void tap_resolve(tap_store *s, uint32_t keep) {
    if (!s->count[TapTentative]) return;
    if (keep) {
        if (s->transient[TapCommitted]) {
            s->buffers[TapCommitted] = nil;
            s->stride[TapCommitted] = 0;
            s->transient[TapCommitted] = NO;
        }
        id<MTLBuffer> previous = s->buffers[TapCommitted];
        const uint32_t prevStride = s->stride[TapCommitted];
        s->buffers[TapCommitted] = s->buffers[TapTentative];
        s->buffers[TapTentative] = previous;
        s->first[TapCommitted] = s->first[TapTentative];
        s->count[TapCommitted] = keep;
        s->stride[TapCommitted] = s->stride[TapTentative];
        s->stride[TapTentative] = prevStride;
        s->transient[TapCommitted] = NO;
    }
    s->count[TapTentative] = 0;
}

static BOOL tap_snapshot(const tap_store *s, uint32_t tileLimit, uint32_t hidden, q4_dflash2_target_taps *out) {
    if (!out) return NO;
    const unsigned bank = s->count[TapTentative] ? TapTentative : TapCommitted;
    if (!s->enabled || !s->count[bank]) { *out = (q4_dflash2_target_taps){0}; return NO; }
    *out = (q4_dflash2_target_taps){.feature=Q4_DFLASH2_FEATURE_HC_MIXED_ATTN_READ,
        .firstToken=s->first[bank],.tokenCount=s->count[bank],.hiddenSize=hidden,.committed=bank==TapCommitted};
    const uint32_t rowStride = s->stride[bank] ?: tileLimit;
    const NSUInteger stride = tap_stride(rowStride,hidden);
    for (unsigned i = 0; i < Q4_DFLASH2_TAP_COUNT; ++i) {
        out->layers[i] = tap_layers[i];
        out->reads[i] = (hc_slice){s->buffers[bank],i*stride};
    }
    return YES;
}

static q4_decoder_profile profile_diff(const q4_decoder_profile *total, const q4_decoder_profile *base) {
    q4_decoder_profile d = {0};
#define SUB(f) d.f = total->f >= base->f ? total->f - base->f : 0
    SUB(host_wall_ns); SUB(cpu_encode_ns); SUB(ple_join_ns); SUB(gpu_host_wait_ns); SUB(cache_join_ns); SUB(gpu_elapsed_ns);
    SUB(command_buffers); SUB(gpu_host_waits); SUB(gpu_timestamped_buffers);
    SUB(deferred_buffers); SUB(deferred_submit_delay_ns);
    SUB(b1_affine_dispatches); SUB(b1_affine_head_range_dispatches);
    SUB(final_hc_up_mma_dispatches); SUB(lm_head_mma_dispatches);
    for (unsigned i = 0; i < HC_B1_FUSION_COUNT; ++i) {
        SUB(b1_hc_fusion_dispatches[i]);
        SUB(b1_hc_heavy_replay_dispatches[i]);
    }
    SUB(prefix_restore_buffers); SUB(prefix_replay_tiles);
    SUB(tiles); SUB(fast_split_tiles); SUB(split_replays); SUB(rollback_buffers);
    for (unsigned i = 0; i <= Q4_DECODER_MAX_TILE; ++i) SUB(tile_rows[i]);
    SUB(exact_recovery_buffers); SUB(exact_pread_calls); SUB(exact_pread_bytes);
    SUB(exact_ready_hits); SUB(exact_demand_fills); SUB(exact_promoted);
    SUB(exact_route_waits); SUB(exact_route_wait_ns); SUB(exact_low_publication_ns);
    SUB(gate_warm_buffers); SUB(gate_warm_gpu_ns); SUB(exact_route_poll_hits);
    SUB(gpu_gate_samples); SUB(gpu_gate_gap_ns);
    for (unsigned i = 0; i < Q4_DECODER_LAYERS; ++i) {
        SUB(gpu_gate_router_ns[i]); SUB(gpu_gate_idle_ns[i]); SUB(gpu_gate_routed_ns[i]);
    }
    for (unsigned k = 0; k < 2; ++k) {
        SUB(gpu_stage_samples[k]); SUB(gpu_stage_attention_ns[k]);
        for (unsigned i = 0; i < Q4_LAYER_STAGES; ++i) SUB(gpu_stage_ns[k][i]);
    }
    for (unsigned i = 0; i < Q4_DECODER_EXACT_EVENT_WIDTH_COUNT; ++i) SUB(exact_event_width_tiles[i]);
    SUB(split_layer_steps); SUB(split_token_layer_steps);
    SUB(heavy_layer_steps); SUB(heavy_token_layer_steps); SUB(heavy_candidate_tiles); SUB(heavy_replay_tiles);
    SUB(exact_recovery_tiles); SUB(exact_recovery_layer_steps); SUB(exact_prefix_replay_tiles);
    SUB(stream_prefill_chunks); SUB(stream_prefill_tokens); SUB(stream_prefill_batches);
    SUB(stream_ahead_layers); SUB(stream_ahead_reads); SUB(stream_early_layers); SUB(stream_early_refused); SUB(stream_join_ns);
    SUB(stream_early_reads);
    SUB(stream_phase1_gpu_ns); SUB(stream_phase1_host_ns); SUB(stream_route_host_ns); SUB(stream_batch_host_ns);
    SUB(stream_cpu_z_busy_ns); SUB(stream_cpu_z_layers);
    SUB(stream_phase3_gpu_ns);
    SUB(stream_cpu_shared_jobs); SUB(stream_cpu_shared_busy_ns); SUB(stream_cpu_shared_start_ns);
    SUB(stream_cpu_shared_slack_ns); SUB(stream_cpu_shared_critical);
    for (unsigned i = 0; i < Q4_ROUTER_K; ++i) {
        SUB(split_rank_routes[i]); SUB(split_rank_misses[i]); SUB(split_rank_midpoints[i]);
    }
    for (unsigned i = 0; i < Q4_DECODE_RANGES; ++i) {
        SUB(gpu_range_ticks[i]); SUB(gpu_range_samples[i]);
    }
#undef SUB
    d.gpu_ranges_available = total->gpu_ranges_available;
    return d;
}


enum { SpecIndirectMaxSlots = 4096 };

typedef struct {
    uint32_t layer;
    uint32_t tokens;
    uint32_t experts;
    uint32_t low_slots;
    uint32_t zero_from_slot;
    uint32_t route_stride;
    uint32_t clear_batch_grids;
} moe_spec_gate_params;

@interface Q4GatedEncoder : NSObject
- (instancetype)initWithEncoder:(id<MTLComputeCommandEncoder>)enc
                 indirectBuffer:(id<MTLBuffer>)buf
                           args:(MTLDispatchThreadgroupsIndirectArguments *)args
                      slotCount:(uint32_t *)slotCount
                       capacity:(uint32_t)capacity
                       overflow:(BOOL *)overflow;
@end

@implementation Q4GatedEncoder {
    id<MTLComputeCommandEncoder> _enc;
    id<MTLBuffer> _indirectBuf;
    MTLDispatchThreadgroupsIndirectArguments *_args;
    uint32_t *_slotCount;
    uint32_t _capacity;
    BOOL *_overflow;
}
- (instancetype)initWithEncoder:(id<MTLComputeCommandEncoder>)enc
                 indirectBuffer:(id<MTLBuffer>)buf
                           args:(MTLDispatchThreadgroupsIndirectArguments *)args
                      slotCount:(uint32_t *)slotCount
                       capacity:(uint32_t)capacity
                       overflow:(BOOL *)overflow {
    if (!(self = [super init])) return nil;
    _enc = enc;
    _indirectBuf = buf;
    _args = args;
    _slotCount = slotCount;
    _capacity = capacity;
    _overflow = overflow;
    return self;
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state { [_enc setComputePipelineState:state]; }
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [_enc setBuffer:buffer offset:offset atIndex:index];
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    [_enc setBytes:bytes length:length atIndex:index];
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope { [_enc memoryBarrierWithScope:scope]; }
- (void)endEncoding { [_enc endEncoding]; }
- (NSString *)label { return _enc.label; }
- (void)setLabel:(NSString *)label { _enc.label = label; }
- (void)dispatchThreadgroups:(MTLSize)tg threadsPerThreadgroup:(MTLSize)tptg {
    if (*_slotCount >= _capacity) { *_overflow = YES; return; }
    const uint32_t slot = (*_slotCount)++;
    _args[slot] = (MTLDispatchThreadgroupsIndirectArguments){
        (uint32_t)tg.width, (uint32_t)tg.height, (uint32_t)tg.depth
    };
    [_enc dispatchThreadgroupsWithIndirectBuffer:_indirectBuf
                            indirectBufferOffset:(NSUInteger)slot * sizeof(MTLDispatchThreadgroupsIndirectArguments)
                           threadsPerThreadgroup:tptg];
}
- (void)dispatchThreads:(MTLSize)threads threadsPerThreadgroup:(MTLSize)tptg {
    MTLSize tg = {0, 0, 0};
    NSUInteger t[3] = {threads.width, threads.height, threads.depth};
    NSUInteger g[3] = {tptg.width ?: 1, tptg.height ?: 1, tptg.depth ?: 1};
    NSUInteger n[3] = {0, 0, 0};
    for (unsigned i = 0; i < 3; ++i) {
        if (t[i] == 0) { n[i] = 0; }
        else if (t[i] % g[i] == 0) { n[i] = t[i] / g[i]; }
        else if (t[i] < g[i]) { g[i] = t[i]; n[i] = 1; }
        else { n[i] = (t[i] + g[i] - 1) / g[i]; }
    }
    tg = MTLSizeMake(n[0], n[1], n[2]);
    [self dispatchThreadgroups:tg threadsPerThreadgroup:MTLSizeMake(g[0], g[1], g[2])];
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf
                          indirectBufferOffset:(NSUInteger)offset
                         threadsPerThreadgroup:(MTLSize)tptg {
    [_enc dispatchThreadgroupsWithIndirectBuffer:buf indirectBufferOffset:offset threadsPerThreadgroup:tptg];
}
- (BOOL)respondsToSelector:(SEL)sel {
    return [super respondsToSelector:sel] || [_enc respondsToSelector:sel];
}
- (id)forwardingTargetForSelector:(SEL)sel { return _enc; }
@end

@interface Q4GatedCommandBuffer : NSObject
@property (nonatomic, readonly) uint32_t slotCount;
@property (nonatomic, readonly) BOOL overflow;
- (instancetype)initWithCommandBuffer:(id<MTLCommandBuffer>)cb
                       indirectBuffer:(id<MTLBuffer>)buf
                             capacity:(uint32_t)capacity;
- (id<MTLComputeCommandEncoder>)computeCommandEncoder;
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor *)desc;
@end

@implementation Q4GatedCommandBuffer {
    id<MTLCommandBuffer> _cb;
    id<MTLBuffer> _indirectBuf;
    MTLDispatchThreadgroupsIndirectArguments *_args;
    uint32_t _slotCount;
    uint32_t _capacity;
    BOOL _overflow;
}
- (instancetype)initWithCommandBuffer:(id<MTLCommandBuffer>)cb
                       indirectBuffer:(id<MTLBuffer>)buf
                             capacity:(uint32_t)capacity {
    if (!(self = [super init])) return nil;
    _cb = cb;
    _indirectBuf = buf;
    _args = (MTLDispatchThreadgroupsIndirectArguments *)buf.contents;
    _slotCount = 0;
    _capacity = capacity;
    _overflow = NO;
    return self;
}
- (uint32_t)slotCount { return _slotCount; }
- (BOOL)overflow { return _overflow; }
- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
    id<MTLComputeCommandEncoder> enc = [_cb computeCommandEncoder];
    if (!enc) return nil;
    return (id<MTLComputeCommandEncoder>)[[Q4GatedEncoder alloc] initWithEncoder:enc
                                                                  indirectBuffer:_indirectBuf
                                                                            args:_args
                                                                       slotCount:&_slotCount
                                                                        capacity:_capacity
                                                                        overflow:&_overflow];
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor *)desc {
    id<MTLComputeCommandEncoder> enc = [_cb computeCommandEncoderWithDescriptor:desc];
    if (!enc) return nil;
    return (id<MTLComputeCommandEncoder>)[[Q4GatedEncoder alloc] initWithEncoder:enc
                                                                  indirectBuffer:_indirectBuf
                                                                            args:_args
                                                                       slotCount:&_slotCount
                                                                        capacity:_capacity
                                                                        overflow:&_overflow];
}
- (BOOL)respondsToSelector:(SEL)sel {
    return [super respondsToSelector:sel] || [_cb respondsToSelector:sel];
}
- (id)forwardingTargetForSelector:(SEL)sel { return _cb; }
@end
@implementation Q4Decoder {
    packfmt *_pack;
    id<MTLDevice> _device;
    id<MTLCommandQueue> _queue;
    Q4NativeLayers *_layers;
    Q4NativeEdges *_edges;
    id<MTLBuffer> _residual[2], _pleWork;
    uint32_t _capacity, _cursor, _tileLimit, _maxPositions, _layerCount;
    Q4NativeTransaction *_txn;
    Q4EdgeChunk *_pending;
    uint32_t _ids[Q4_SPARSE_ATTN_SPECULATION_MAX];
    id<MTLBuffer> _lastBuffer, _priorRow;
    uint32_t _lastTileCount;
    BOOL _pendingHeavyReplay;
    tap_store _taps;
    q4_decoder_options _options;
    uint32_t _configuredTileLimit, _cacheSlots[Q4_DECODER_LAYERS];
    uint64_t _splitDemandHits, _splitDemandFills;
    q4_bitcache *_cache;
    q4_bitcache_sizes _cacheSize;
    size_t _activeSlots;            /* == _cacheSize.low.slots unless pressure adaptation resized the cache */
    Q4PressureController *_pressure;
    id<MTLCommandBuffer> _wireCommand; /* startup blit over the cache slabs; teardown waits for it */
    q4_bitcache_command *_prediction;
    q4_xtrace *_xtrace; /* borrowed; opt-in expert access trace for exact recovery */
    Q4DenseAffine *_prefillDense; /* nil unless the host opted in */
    Q4DenseExperts *_prefillDenseExperts;
    Q4P1Gemm *_p1Gemm; /* FP32 GEMMs for the dense Phase 1 mixes; nil with _prefillDense */
    M1CpuAssist *_cpuZ; /* CPU worker for the DeltaNet z product of the streaming prefill; nil when off */
    _Atomic uint64_t _cpuZBusyNs;
    M1CpuAssist *_cpuAssist; /* runs the streaming prefill's shared expert on the CPU beside the GPU's routed experts */
    q4_bitcache_key _causalKeys[RouteKeysPerToken];
    BOOL _causalValid;
    id<MTLBuffer> _verdictBuffer, _highPresent;
    id<MTLBuffer> _exactReady;
    id<MTLComputePipelineState> _specGatePipeline;
    id<MTLBuffer> _specIndirectArgs, _specAbortState, _specRouteLog;
    spec_miss_state _specMiss[2]; /* indexed by tile.tokens > 1 */
    /* A committed-prefix restore submitted without a host wait: the next consumer of the transaction,
     * the Engram chunk, profiling counters or the GPU drains it first (drainPendingRestore:). */
    id<MTLCommandBuffer> _pendingRestoreCB;
    Q4EdgeChunk *_pendingRestoreChunk;
    uint32_t _pendingRestoreKeep;
    NSError *_restoreFailure; /* sticky until reported by a drain that can return it */
    /* Streaming prefill writes the checkpoint as each layer crosses the
     * requested boundary. Publish only after the whole append succeeds. */
    id<MTLBuffer> _session;
    NSMutableData *_sessionRoutes; /* Per-layer prefix counts saturated at the dense threshold. */
    NSUInteger _sessionAt[Q4_DECODER_LAYERS + 1];
    uint32_t _sessionLength, _sessionCapacity;
    BOOL _sessionValid;
    BOOL _calibratedMidpoint;
    q4_decoder_route_trace _trace;
    BOOL _profileEnabled, _hasPrefillProfile;
    q4_decoder_profile _profile, _prefillProfile;
    id<MTLCounterSampleBuffer> _gpuSamples;
    BOOL _gpuStages;
    /* Gate warm (opt-in via options.gateWarm). _warmGate is the open gate's
     * serial, zero between gates; completion handlers read it off-thread.
     * _warmLock guards the counters: a completion counts only if its gate
     * opened after the last profile reset (_warmFloor). */
    id<MTLCommandQueue> _warmQueue;
    id<MTLComputePipelineState> _warmPipeline;
    id<MTLBuffer> _warmOut;
    dispatch_queue_t _warmStart;
    uint64_t _warmSerial;
    _Atomic uint64_t _warmGate;
    os_unfair_lock _warmLock;
    uint64_t _warmFloor, _warmBuffers, _warmGPUNs;
    q4_decoder_seed_startup _lo2SeedStartup;
    BOOL _lo2Seeded;
    uint64_t _heavyRollbackBytes;
    id<MTLComputePipelineState> _b1Affine;
    q4_bitcache_command *_pinCmd;
    q4_bitcache_command *_draftPrefCmds[Q4_SPARSE_ATTN_SPECULATION_MAX];
    uint32_t _pinFirstLayer, _pinLayerCount, _draftPrefCount;
    BOOL _inSelfSpecDraft, _draftBeginPending;
    uint32_t _draftSavedCursor, _draftMaxK, _draftStepsUsed, _draftSavedLastTileCount;
    id<MTLBuffer> _draftSavedLastRow;
    q4_bitcache_command *_draftSnapshot;
    /* Whole-expert prefetch (opt-in via options.wholePrefetch). */
    q4_decoder_whole_prefetch _wp;
    q4_layer_lookahead _lookahead[Q4_WHOLE_PREFETCH_MAX_DEPTH];
    id<MTLBuffer> _lookBuffers[1+3*Q4_WHOLE_PREFETCH_MAX_DEPTH];
    NSUInteger _lookStride;
    BOOL _wpLookahead; /* current tile encoded lookahead routers */
    uint64_t _wpPred[Q4_WHOLE_PREFETCH_MAX_DEPTH][Q4_DECODER_LAYERS][4];
    BOOL _wpPredValid[Q4_WHOLE_PREFETCH_MAX_DEPTH][Q4_DECODER_LAYERS];
    id<MTLComputePipelineState> _b1HC[HC_B1_FUSION_COUNT];
}
- (instancetype)initWithPackDirectory:(NSString *)path config:(NSDictionary *)cfg
                               device:(id<MTLDevice>)device library:(id<MTLLibrary>)lib error:(NSError **)error {
    return [self initWithPackDirectory:path config:cfg device:device library:lib
                       splitDirectory:nil options:(q4_decoder_options){0} error:error];
}
- (instancetype)initWithPackDirectory:(NSString *)path config:(NSDictionary *)cfg
                               device:(id<MTLDevice>)device library:(id<MTLLibrary>)lib
                       splitDirectory:(NSString *)splitPath options:(q4_decoder_options)options
                                error:(NSError **)error {
    if (!(self = [super init])) return nil;
    if ([cfg[@"num_hidden_layers"] integerValue] != Q4_DECODER_LAYERS || [cfg[@"hc_count"] integerValue] != 4 ||
        ![cfg[@"max_position_embeddings"] unsignedIntValue]) {
        reject(error,@"Expected a 40-layer, four-stream text configuration"); return nil;
    }
    if (options.legacyMidpointGain && options.expertMode != Q4DecoderExpertSplitResearchMidpoint) {
        reject(error,@"Legacy midpoint gain requires research split mode"); return nil;
    }
    if (options.denseMMA && (!options.batchedAffine || options.expertMode != Q4DecoderExpertResident)) {
        reject(error,@"Dense MMA requires resident batched affine"); return nil;
    }
    _maxPositions = [cfg[@"max_position_embeddings"] unsignedIntValue];
    _layerCount = [cfg[@"num_hidden_layers"] unsignedIntValue];
    _options = options;
    const BOOL split = options.expertMode != Q4DecoderExpertResident;
    const BOOL exact = options.expertMode == Q4DecoderExpertSplitExact;
    const char *seedFile = options.lo2SeedFile;
    _options.lo2SeedFile = NULL;
    const uint32_t maxTile = exact || options.heavyExact ? Q4_NATIVE_TRANSACTION_MAX : Q4_DECODER_MAX_TILE;
    _configuredTileLimit = options.tileLimit ?: (exact || options.heavyExact ? Q4_NATIVE_TRANSACTION_MAX : 32);
    if (options.expertMode > Q4DecoderExpertSplitResearchMidpoint || _configuredTileLimit > maxTile ||
        split != (splitPath.length != 0) || (split && !options.splitMemoryBudgetBytes)) {
        reject(error,@"Invalid expert mode, split directory/budget or physical tile limit"); return nil;
    }
    if (options.forceExactSplit && !exact) {
        reject(error,@"Lockstep exact fetch requires split-exact mode"); return nil;
    }
    if ((options.pressureGrow && (!options.pressureAdapt || !options.splitMemoryBudgetBytes)) ||
        (!options.pressureGrow && (options.growthTile || options.growthSlots || options.backgroundGrowth))) {
        reject(error,@"Growth requires pressure adaptation and a startup budget"); return nil;
    }
    if (options.pressureAdapt && !options.wholeExpertLRU) {
        reject(error,@"Pressure adaptation requires the whole-expert LRU cache"); return nil;
    }
    if ((options.noAppLRU || options.wholeExpertLRU) &&
        (!exact || !options.forceExactSplit || seedFile || options.enableSelfSpecDraft ||
         (options.noAppLRU && options.wholeExpertLRU))) {
        reject(error,@"Choose one demand cache control with an unseeded lockstep exact target and no self-draft"); return nil;
    }
    if (options.streamWindow && (options.streamWindow < 2 || options.streamWindow > 3 ||
        !options.wholeExpertLRU || options.noStreamPrefill)) {
        reject(error,@"A streaming window of 2 or 3 requires whole-expert streaming prefill");
        return nil;
    }
    if (options.perLayerLRU && !options.wholeExpertLRU) {
        reject(error,@"Per-layer LRU requires whole-expert LRU"); return nil;
    }
    if (options.wholePrefetch > Q4DecoderWholePrefetchLookaheadRemix ||
        (options.wholePrefetch && !options.wholeExpertLRU) ||
        options.wholePrefetchDepth > Q4_WHOLE_PREFETCH_MAX_DEPTH || options.wholePrefetchTopK > Q4_ROUTER_K ||
        options.wholePrefetchMaxRows > Q4_NATIVE_TRANSACTION_MAX) {
        reject(error,@"Whole-expert prefetch requires whole-expert LRU, depth 1..4, top-k 1..8 and rows within the transaction limit"); return nil;
    }
    if (options.wholePrefetch) {
        const uint32_t workers = options.splitIoWorkers ?: 4;
        _options.wholePrefetchDepth = options.wholePrefetchDepth ?: 1;
        _options.wholePrefetchTopK = options.wholePrefetchTopK ?: Q4_ROUTER_K;
        _options.wholePrefetchMaxRows = MIN(options.wholePrefetchMaxRows ?: 5,_configuredTileLimit);
        _options.wholePrefetchMaxLive = options.wholePrefetchMaxLive ?: 64;
        _options.wholePrefetchBgWorkers = options.wholePrefetchBgWorkers ?: (workers > 2 ? workers-2 : 1);
    }
    if (options.mmapExperts && split) {
        reject(error,@"Mmap experts mode requires resident (non-split) expert mode"); return nil;
    }
    if (options.commitOnlyLo2 && !split) {
        reject(error,@"Commit-only low-plane cache requires split mode"); return nil;
    }
    if (options.exactRecoveryCBLayers &&
        ((!exact && !options.heavyExact) || options.exactRecoveryCBLayers < 10 ||
         options.exactRecoveryCBLayers > Q4_DECODER_LAYERS)) {
        reject(error,@"Event-gated recovery requires exact recovery and 10–40 layers per command"); return nil;
    }
    if (options.exactRecoveryCBWidthMask &&
        (!options.exactRecoveryCBLayers || (options.exactRecoveryCBWidthMask & ~Q4_DECODER_EXACT_EVENT_WIDTH_MASK))) {
        reject(error,@"Exact event widths must be an admitted subset with event recovery enabled"); return nil;
    }
    if ((options.gateWarm || options.gatePoll) && !options.exactRecoveryCBLayers) {
        reject(error,@"Gate warm and gate poll require event recovery"); return nil;
    }
    if ((!options.gateWarm && (options.gateWarmThreads || options.gateWarmIterations || options.gateWarmDepth)) ||
        (options.gateWarmThreads && (options.gateWarmThreads < 32 || options.gateWarmThreads > 262144)) ||
        options.gateWarmIterations > 1000000 || options.gateWarmDepth > 8) {
        reject(error,@"Gate warm shape needs gate warm, 32..262144 threads, at most 1000000 iterations and depth 8"); return nil;
    }
    const BOOL specAuto = options.specIndirectChunkLayers == Q4_DECODER_SPEC_INDIRECT_AUTO;
    if (options.specIndirectChunkLayers &&
        ((!exact && !options.heavyExact) || (!specAuto && options.specIndirectChunkLayers > Q4_DECODER_LAYERS))) {
        reject(error,@"Speculative indirect recovery requires exact recovery and 1–40 layers per chunk (or auto)"); return nil;
    }
    if ((seedFile && (!split || !seedFile[0])) ||
        (options.heavyExact && options.expertMode != Q4DecoderExpertSplitResearchMidpoint) ||
        (options.enableSelfSpecDraft && (!exact || options.finalTailMMA))) {
        reject(error,@"Low-plane seed requires split mode; heavy exact requires research; self-spec draft requires split-exact without final-tail MMA"); return nil;
    }
    if (split && !validate_sidecar(path,splitPath,exact || options.heavyExact,error)) return nil;
    char why[512] = {0};
    if (packfmt_open(path.fileSystemRepresentation,&_pack,why,sizeof why)) {
        reject(error,[NSString stringWithFormat:@"Invalid pack: %s",why]); return nil;
    }
    _device = device; _queue = [_device newCommandQueue];
    if (!_queue) { reject(error,@"Could not create Metal command queue"); return nil; }
    if (options.b1Affine && !(_b1Affine = q4_affine_b1_pipeline(device,lib,error))) return nil;
    const uint32_t hcMask = (1u << HC_B1_FUSION_COUNT) - 1u;
    const uint32_t hcAffineMask = (1u << HC_B1_DOWN_INJECT_RANK) | (1u << HC_B1_UP_MIX);
    if ((options.b1HCFusions & ~hcMask) || ((options.b1HCFusions & hcAffineMask) && !options.b1Affine)) {
        reject(error,@"Invalid B1 HC fusion options; projection fusion requires B1 affine"); return nil;
    }
    for (unsigned i=0; i<HC_B1_FUSION_COUNT; ++i)
        if ((options.b1HCFusions & (1u << i)) &&
            !(_b1HC[i] = hc_b1_fusion_pipeline(device,lib,i,error))) return nil;
    _layers = [[Q4NativeLayers alloc] initWithPack:_pack config:cfg device:device library:lib
                                     splitExperts:split batchedMoE:options.batchedMoE mmapExperts:options.mmapExperts error:error];
    if (!_layers) return nil;
    if (options.fusedVerifyLayers || options.batchedAffine) {
        const BOOL hcVerify = options.fusedVerifyLayers || (!split && options.batchedAffine);
        for (unsigned layer = 0; layer < _layerCount; ++layer) {
            const q4_layer_model *model = [_layers modelAtLayer:layer];
            if ((hcVerify && ![model->hc prepareVerifyFusionsWithLibrary:lib error:error]) ||
                (model->sparse && !q4_sparse_attn_prepare_verify_fusions(model->sparse, lib, error)))
                return nil;
        }
    }
    _edges = [[Q4NativeEdges alloc] initWithPack:_pack device:device library:lib resident:_layers.residentBuffer textConfig:cfg error:error];
    if (!_edges) return nil;
    _finalTailMMAAvailable = options.finalTailMMA && [_edges prepareFinalTailMMAWithLibrary:lib];
    if (options.gateWarm) {
        if (!_options.gateWarmThreads) _options.gateWarmThreads = 4096;
        if (!_options.gateWarmIterations) _options.gateWarmIterations = 2000;
        if (!_options.gateWarmDepth) _options.gateWarmDepth = 2;
        id<MTLFunction> warm = [lib newFunctionWithName:@"q4_gate_warm"];
        _warmPipeline = warm ? [device newComputePipelineStateWithFunction:warm error:error] : nil;
        _warmQueue = [device newCommandQueue];
        _warmOut = [device newBufferWithLength:_options.gateWarmThreads*sizeof(float) options:MTLResourceStorageModePrivate];
        _warmStart = dispatch_queue_create("q4.gate-warm", DISPATCH_QUEUE_SERIAL);
        if (!_warmPipeline || !_warmQueue || !_warmOut) { reject(error,@"Could not prepare the gate warm pipeline"); return nil; }
    }
    if (split) {
        const uint32_t verifyWidth = MIN(_configuredTileLimit, Q4_NATIVE_TRANSACTION_MAX);
        const uint64_t prefixBytes = options.prefixCommit ?
            [Q4NativeTransaction prefixCapacityBytesForLayers:_layers tokens:verifyWidth] : 0;
        if ((options.prefixCommit && verifyWidth > 1 && !prefixBytes) ||
            prefixBytes > UINT64_MAX - options.splitStateReserveBytes) {
            reject(error,@"Invalid split prefix checkpoint memory requirement"); return nil;
        }
        /* Width two has one state per Delta layer, exactly the ordinary
         * rollback snapshot. Heavy append and verify reuse that same arena
         * and the existing sparse scratch; the base state reserve covers it. */
        if (options.heavyExact) {
            _heavyRollbackBytes = [Q4NativeTransaction rollbackSnapshotBytesForLayers:_layers];
            if (!_heavyRollbackBytes || _heavyRollbackBytes > options.splitStateReserveBytes) {
                reject(error,@"Split state reserve must cover the heavy-exact rollback snapshot"); return nil;
            }
        }
        const NSUInteger readyBytes = options.exactRecoveryCBLayers ? _layerCount*ExpertCount*sizeof(uint32_t) : 0;
        const NSUInteger pageBytes = (NSUInteger)getpagesize();
        const NSUInteger specArgsBytes = options.specIndirectChunkLayers ?
            (NSUInteger)SpecIndirectMaxSlots * sizeof(MTLDispatchThreadgroupsIndirectArguments) : 0;
        const NSUInteger specAbortBytes = options.specIndirectChunkLayers ? 4 * sizeof(uint32_t) : 0;
        const NSUInteger specRouteBytes = options.specIndirectChunkLayers ?
            (NSUInteger)_layerCount * _configuredTileLimit * Q4_ROUTER_K * sizeof(uint32_t) : 0;
        const NSUInteger scratchBytes =
            (readyBytes ? (readyBytes + pageBytes - 1) / pageBytes * pageBytes : 0) +
            (specArgsBytes ? (specArgsBytes + pageBytes - 1) / pageBytes * pageBytes : 0) +
            (specAbortBytes ? (specAbortBytes + pageBytes - 1) / pageBytes * pageBytes : 0) +
            (specRouteBytes ? (specRouteBytes + pageBytes - 1) / pageBytes * pageBytes : 0);
        const q4_bitcache_options cacheOptions = {.slab = {
            .mem_budget_bytes = options.pressureGrow ? device.recommendedMaxWorkingSetSize : options.splitMemoryBudgetBytes,
            .initial_budget_bytes = options.pressureGrow ? options.splitMemoryBudgetBytes : 0,
            .resident_bytes = _layers.residentBuffer.length,
            .state_bytes = options.splitStateReserveBytes + prefixBytes,
            .scratch_bytes = scratchBytes, .io_workers = options.splitIoWorkers,
            .pressure_adapt = (bool)options.pressureAdapt,
        }, .commands = 64, .allow_os_cache = (bool)options.allowOSCache,
            .no_app_lru = (bool)options.noAppLRU, .whole_expert_lru = (bool)options.wholeExpertLRU,
            .per_layer_lru = (bool)options.perLayerLRU,
            .inflight_slots = (size_t)_configuredTileLimit * Q4_ROUTER_K};
        int status = q4_bitcache_open(path.fileSystemRepresentation,splitPath.fileSystemRepresentation,device,&cacheOptions,&_cache);
        if (status) { cache_error(error,@"Opening complete split cache",status); return nil; }
        _cacheSize = q4_bitcache_get_sizes(_cache);
        if (readyBytes) {
            _exactReady = [device newBufferWithLength:readyBytes options:MTLResourceStorageModeShared];
            if (!_exactReady) { reject(error,@"Could not allocate event-gated exact readiness"); return nil; }
        }
        if (options.specIndirectChunkLayers) {
            id<MTLFunction> fn = [lib newFunctionWithName:@"moe_spec_gate_check"];
            if (!fn) { reject(error,@"Missing moe_spec_gate_check shader in decoder.metallib"); return nil; }
            _specGatePipeline = [device newComputePipelineStateWithFunction:fn error:error];
            if (!_specGatePipeline) return nil;
            _specIndirectArgs = [device newBufferWithLength:specArgsBytes
                                                    options:MTLResourceStorageModeShared];
            _specAbortState = [device newBufferWithLength:specAbortBytes
                                                  options:MTLResourceStorageModeShared];
            _specRouteLog = [device newBufferWithLength:specRouteBytes
                                                options:MTLResourceStorageModeShared];
            if (!_specIndirectArgs || !_specAbortState || !_specRouteLog) {
                reject(error,@"Could not allocate speculative indirect recovery buffers"); return nil;
            }
        }
        const q4bp_info *f = q4_bitcache_get_format(_cache);
        size_t minPoolSlots = _cacheSize.low.slots;
        for (uint32_t l=0; l<_cacheSize.layers; ++l) {
            const size_t ps = q4_bitcache_active_slots_for_layer(_cache,l);
            if (ps < minPoolSlots) minPoolSlots = ps;
        }
        if (!f->base_verified || f->scope != Q4BP_SCOPE_ALL_LAYERS || f->base_main_layers != _layerCount ||
            _cacheSize.experts_per_layer != ExpertCount || f->geometry.hidden != _edges.hiddenSize ||
            ((exact || options.heavyExact) && ((f->geometry.lo_bits == 1 && !f->geometry.down_lo_bits) ||
             minPoolSlots < (uint64_t)_configuredTileLimit*Q4_ROUTER_K))) {
            reject(error,@"Split target geometry or low budget cannot hold one exact layer tile"); return nil;
        }
        _activeSlots = (size_t)_cacheSize.low.slots;
        _options.pressureScript = NULL; /* borrowed for init only */
        if (options.pressureAdapt) {
            q4_slab_capacity_stats capacity;
            q4_bitcache_capacity_stats(_cache, &capacity);
            _activeSlots = capacity.active_slots;
            const uint32_t oneForward = _configuredTileLimit*Q4_ROUTER_K;
            /* Proportional resize must keep at least oneForward slots in the smallest pool. */
            const size_t minFloor = capacity.min_pool_capacity
                ? (size_t)(((uint64_t)oneForward*capacity.capacity_slots + capacity.min_pool_capacity - 1)/capacity.min_pool_capacity)
                : _activeSlots + 1;
            const size_t floorSlots = options.pressureFloorSlots ? (size_t)options.pressureFloorSlots : minFloor;
            if (floorSlots < minFloor || floorSlots > _activeSlots) {
                reject(error,@"Pressure floor is below the experts one tile needs per pool"); return nil;
            }
            const q4_pressure_config pressure = {
                .capacity_slots = capacity.capacity_slots, .startup_slots = _activeSlots, .floor_slots = floorSlots,
                .background_growth = options.backgroundGrowth,
                .growth_tile = options.growthTile, .growth_slots = options.growthSlots,
                .warn_fraction = options.pressureWarnFraction > 0 ? options.pressureWarnFraction : 0.25,
                .regrow_step = options.pressureRegrowStep > 0 ? options.pressureRegrowStep : 0.10,
                .regrow_interval_s = options.pressureRegrowIntervalS > 0 ? options.pressureRegrowIntervalS : 2.0,
            };
            _pressure = [[Q4PressureController alloc] initWithCache:_cache config:pressure
                                                             script:options.pressureScript error:error];
            if (!_pressure) return nil;
        }
        if (!exact || options.enableSelfSpecDraft) {
            const BOOL anyLo2 = f->geometry.lo_bits == Q4BP_PLANE_BITS || f->fit_layers > 0;
            _calibratedMidpoint = (!exact || options.enableSelfSpecDraft) && !options.legacyMidpointGain &&
                f->geometry.scale_format == Q4BP_SCALE_F16 &&
                anyLo2 &&
                !memcmp(f->base_pack_id,calibrated_midpoint_pack_id,sizeof calibrated_midpoint_pack_id);
            _highPresent = [device newBufferWithLength:_cacheSize.layers*ExpertCount*sizeof(uint32_t)
                                               options:MTLResourceStorageModeShared];
            if (!_highPresent) { reject(error,@"Could not allocate split high-presence table"); return nil; }
        }
        for (uint32_t layer=0; layer<_layerCount; ++layer) {
            if (q4_bitcache_layer_slot(_cache,layer,false,&_cacheSlots[layer]) || _cacheSlots[layer] != layer) {
                reject(error,@"Split target is missing a dense native text layer"); return nil;
            }
            if (_highPresent)
                for (uint32_t e=0; e<ExpertCount; ++e)
                    ((uint32_t *)_highPresent.contents)[_cacheSlots[layer]*ExpertCount+e] =
                        q4_bitcache_has_expert(_cache,(q4_bitcache_key){_cacheSlots[layer],e});
        }
        if (_options.wholePrefetch) {
            if (![self allocateWholePrefetch:error]) return nil;
            const int status = q4_bitcache_prefetch_configure(_cache,_options.wholePrefetchMaxLive,_options.wholePrefetchBgWorkers);
            if (status) { cache_error(error,@"Configuring whole-expert prefetch",status); return nil; }
        }
        if (seedFile) {
            if (!prewarm_lo2(_cache,seedFile,_cacheSlots,&_lo2SeedStartup,error)) return nil;
            _lo2Seeded = YES;
        }
        [self wireCacheBuffers];
    }
    return self;
}
/* Metal makes a buffer resident when the first command buffer that binds it is scheduled. For the multi-GiB cache
 * slabs that takes about 0.2 s, which would stall the first routed-expert batch of the first prefill. One blit that
 * reads a word of each buffer, committed without waiting on its own queue, takes that cost off the prefill. */
- (void)wireCacheBuffers {
    id<MTLCommandBuffer> cb = [[_device newCommandQueue] commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    id<MTLBuffer> sink = [_device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    NSMutableSet<id<MTLBuffer>> *seen = [NSMutableSet set];
    NSUInteger n = 0;
    for (uint32_t l = 0; l < _layerCount; ++l) {
        id<MTLBuffer> bufs[2] = {q4_bitcache_hi_buffer_for_layer(_cache, _cacheSlots[l]),
                                 q4_bitcache_lo_buffer_for_layer(_cache, _cacheSlots[l])};
        for (int i = 0; i < 2; ++i) {
            if (!bufs[i] || [seen containsObject:bufs[i]]) continue;
            [seen addObject:bufs[i]];
            [blit copyFromBuffer:bufs[i] sourceOffset:0 toBuffer:sink destinationOffset:(n++ % 1024) * 4 size:4];
        }
    }
    [blit endEncoding];
    [cb commit];
    _wireCommand = cb;
}
- (void)releaseDraftPrefetchCommands {
    for (uint32_t i = 0; i < Q4_SPARSE_ATTN_SPECULATION_MAX; ++i) {
        if (_draftPrefCmds[i]) {
            (void)q4_bitcache_wait_reads(_draftPrefCmds[i]);
            q4_bitcache_release(_draftPrefCmds[i]);
            _draftPrefCmds[i] = NULL;
        }
    }
    _draftPrefCount = 0;
}
- (void)dealloc {
    (void)[self drainPendingRestore:NULL];
    [self releaseDraftPrefetchCommands];
    [_wireCommand waitUntilCompleted]; /* its blit reads the cache mappings destroyed below */
    [_edges dropStagedTiles];          /* their queued reads use the pack closed below */
    q4_bitcache_release(_draftSnapshot); _draftSnapshot = NULL;
    _pressure = nil; /* cancels the memory-pressure source before the cache it resizes goes away */
    q4_bitcache_release(_pinCmd); _pinCmd = NULL;
    q4_bitcache_release(_prediction); _prediction = NULL;
    if (_cache) q4_bitcache_destroy(_cache);
    _edges = nil; _layers = nil;
    if (_pack) packfmt_close(_pack);
}
- (uint32_t)vocabSize { return _edges.vocabSize; }
- (hc_slice)lastTileHidden { return whole(_lastBuffer); }
- (uint32_t)lastTileCount { return _lastTileCount; }
- (id<MTLCommandQueue>)queue { return _queue; }
- (Q4NativeEdges *)edges { return _edges; }
- (BOOL)lmHeadBuffer:(id<MTLBuffer> *)buffer view:(q4_affine_view *)view {
    packfmt_resident_view v;
    if (!buffer || !view || packfmt_resident(_pack,"lm_head.weight",&v) || !v.is_affine) return NO;
    *buffer = _layers.residentBuffer; *view = v.affine; return YES;
}
- (BOOL)setDFlash2TapCaptureEnabled:(BOOL)enabled error:(NSError **)error {
    if (![self drainPendingRestore:error]) return NO;
    if (_pending) return reject(error,@"Cannot change DFlash2 tap capture during verification");
    tap_enable(&_taps,enabled);
    return YES;
}
- (BOOL)getDFlash2TargetTaps:(q4_dflash2_target_taps *)out {
    if (!_capacity) {
        if (out) *out = (q4_dflash2_target_taps){0};
        return NO;
    }
    return tap_snapshot(&_taps,_tileLimit,_edges.hiddenSize,out);
}
- (void)setStepProfilingEnabled:(BOOL)enabled gpuRanges:(BOOL)ranges {
    (void)[self drainPendingRestore:NULL];
    _profileEnabled = enabled;
    _gpuSamples = nil;
    if (enabled && ranges && [_device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
        for (id<MTLCounterSet> set in _device.counterSets) {
            if (![set.name isEqualToString:MTLCommonCounterSetTimestamp]) continue;
            MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
            d.label = @"Decoder stage timestamps";
            d.counterSet = set;
            d.storageMode = MTLStorageModeShared;
            d.sampleCount = GPUSampleCount;
            _gpuSamples = [_device newCounterSampleBufferWithDescriptor:d error:NULL];
            break;
        }
    }
    [self clearStepProfile];
}
- (void)setGPUStageProfilingEnabled:(BOOL)enabled {
    _gpuStages = enabled;
}
- (void)clearStepProfile {
    (void)[self drainPendingRestore:NULL];
    _profile = (q4_decoder_profile){.gpu_ranges_available = _gpuSamples != nil};
    os_unfair_lock_lock(&_warmLock);
    _warmFloor = _warmSerial+1; _warmBuffers = _warmGPUNs = 0;
    os_unfair_lock_unlock(&_warmLock);
    _prefillProfile = (q4_decoder_profile){0};
    _hasPrefillProfile = NO;
    if (_options.wholePrefetch) {
        _wp = (q4_decoder_whole_prefetch){0};
        q4_bitcache_prefetch_clear_stats(_cache);
    }
}
- (BOOL)getStepProfile:(q4_decoder_profile *)out {
    (void)[self drainPendingRestore:NULL];
    if (!out) return NO;
    *out = _profile;
    return _profileEnabled;
}
- (void)markPrefillProfileEnd {
    (void)[self drainPendingRestore:NULL];
    if (!_profileEnabled) return;
    _prefillProfile = _profile;
    _hasPrefillProfile = YES;
}
- (BOOL)getPrefillStepProfile:(q4_decoder_profile *)out {
    (void)[self drainPendingRestore:NULL];
    if (!out || !_profileEnabled || !_hasPrefillProfile) return NO;
    *out = _prefillProfile;
    return YES;
}
- (BOOL)getDecodeStepProfile:(q4_decoder_profile *)out {
    (void)[self drainPendingRestore:NULL];
    if (!out || !_profileEnabled || !_hasPrefillProfile) return NO;
    *out = profile_diff(&_profile, &_prefillProfile);
    return YES;
}
- (BOOL)getWholePrefetchStats:(q4_decoder_whole_prefetch *)out {
    if (!out || !_options.wholePrefetch) return NO;
    *out = _wp;
    out->mode = _options.wholePrefetch;
    out->depth = _options.wholePrefetchDepth;
    out->max_rows = _options.wholePrefetchMaxRows;
    out->top_k = _options.wholePrefetchTopK;
    out->slab = q4_bitcache_get_prefetch_stats(_cache);
    return YES;
}
- (BOOL)getMemoryFootprint:(q4_decoder_memory *)out {
    if (!out) return NO;
    task_vm_info_data_t info = {0};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    const BOOL valid = task_info(mach_task_self(),TASK_VM_INFO,(task_info_t)&info,&count) == KERN_SUCCESS &&
                       count >= TASK_VM_INFO_REV1_COUNT;
    *out = (q4_decoder_memory){
        .metal_allocated_bytes = _device.currentAllocatedSize,
        .process_phys_footprint_bytes = valid ? info.phys_footprint : 0,
        .prefix_checkpoint_bytes = _txn.prefixCheckpointBytes,
        .heavy_rollback_bytes = _heavyRollbackBytes,
        .process_phys_footprint_available = valid,
        .split_high_bytes = _cacheSize.hi_bytes,
        .split_low_bytes = _cacheSize.low.slab_bytes, .split_low_slots = _cacheSize.low.slots,
        .split_slot_capacity = _cacheSize.low.slots,
        .split_cache_charged_bytes = _cacheSize.low.reserved_bytes + _cacheSize.low.metadata_bytes + _cacheSize.low.slab_bytes,
    };
    if (_cache) {
        if (_options.pressureGrow) {
            q4_slab_capacity_stats st;
            q4_bitcache_capacity_stats(_cache, &st);
            out->split_low_slots = st.active_slots;
            out->split_high_bytes = st.active_high_bytes;
            out->split_low_bytes = st.active_low_bytes;
            out->split_cache_charged_bytes = _cacheSize.low.reserved_bytes - _cacheSize.hi_bytes +
                _cacheSize.low.metadata_bytes + st.active_high_bytes + st.active_low_bytes;
        }
        const q4_bitcache_layer_lru layers = q4_bitcache_get_layer_lru(_cache);
        out->split_layer_quota = layers.quota;
        out->split_layer_evictions[0] = layers.own;
        out->split_layer_evictions[1] = layers.reclaimed;
        out->split_layer_evictions[2] = layers.borrowed;
    }
    return YES;
}
- (BOOL)getSplitDemandCountsHits:(uint64_t *)hits fills:(uint64_t *)fills {
    if (!_cache) return NO;
    if (hits) *hits = _splitDemandHits;
    if (fills) *fills = _splitDemandFills;
    return YES;
}
- (void)resetPressureClock { [_pressure resetClock]; }
- (void)flushPressure {
    [_pressure flush];
    if (_pressure) _activeSlots = _pressure.activeSlots;
}
- (NSDictionary *)pressureReport { return [_pressure report]; }
- (BOOL)usesCalibratedMidpointGain { return _calibratedMidpoint; }
- (BOOL)selfSpecDraftEnabled {
    return _options.expertMode == Q4DecoderExpertSplitExact && _options.enableSelfSpecDraft;
}
- (BOOL)selfSpecInMemoryDraft { return _options.selfSpecInMemoryDraft; }
- (void)setSelfSpecInMemoryDraft:(BOOL)enabled {
    if (!_inSelfSpecDraft) _options.selfSpecInMemoryDraft = enabled;
}
- (uint32_t)prefillTileLimit { return _tileLimit ?: _configuredTileLimit; }
- (BOOL)streamPrefillEligible {
    return _options.expertMode == Q4DecoderExpertSplitExact && _options.forceExactSplit &&
           !_options.noStreamPrefill && !_xtrace;
}
- (uint32_t)streamPrefillLimit {
    return [self streamPrefillEligible] ? q4_stream_prefill_limit(NO, _prefillDense != nil) : 0;
}
- (uint32_t)streamPrefillTapLimit {
    return [self streamPrefillEligible] ? q4_stream_prefill_limit(YES, _options.streamBase && _prefillDense != nil) : 0;
}
- (void)releaseTransientPrefillTaps { tap_release_transient(&_taps); }
- (BOOL)getLo2SeedStartup:(q4_decoder_seed_startup *)out {
    if (!out) return NO;
    *out = _lo2SeedStartup;
    return _lo2Seeded;
}
- (BOOL)getSplitRouteTrace:(q4_decoder_route_trace *)out {
    if (!out) return NO;
    *out = _capacity && _trace.verdicts ? _trace : (q4_decoder_route_trace){0};
    return out->verdicts != NULL;
}
- (BOOL)copyCommittedLowLRU:(uint32_t *)keys capacity:(size_t)capacity count:(size_t *)count error:(NSError **)error {
    if (![self drainPendingRestore:error]) return NO;
    if (!_options.commitOnlyLo2 || !_cache || !_capacity || _pending)
        return reject(error,@"Committed low LRU readback requires commit-only split decoding");
    const int status = q4_bitcache_copy_ready_lru(_cache,keys,capacity,count);
    return !status || cache_error(error,@"Reading committed low LRU",status);
}
- (uint64_t)profileClock {
    return _profileEnabled ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
}
- (step_encode_timing)beginEncodeTiming {
    return (step_encode_timing){.start = [self profileClock], .prior_ple_ns = _profile.ple_join_ns};
}
- (q4_layer_gpu_range)range:(unsigned)range timing:(step_encode_timing *)timing {
    if (!_gpuSamples) return (q4_layer_gpu_range){0};
    timing->ranges |= UINT64_C(1) << range;
    return (q4_layer_gpu_range){_gpuSamples,range*2,range*2+1,0};
}
- (void)collectGPU:(id<MTLCommandBuffer>)cb ranges:(uint64_t)ranges {
    if (cb.GPUStartTime > 0 && cb.GPUEndTime >= cb.GPUStartTime) {
        _profile.gpu_elapsed_ns += (uint64_t)((cb.GPUEndTime-cb.GPUStartTime)*1e9);
        ++_profile.gpu_timestamped_buffers;
    }
    if (!ranges) return;
    NSData *data = [_gpuSamples resolveCounterRange:NSMakeRange(0,2*Q4_DECODE_RANGES)];
    if (data.length != 2*Q4_DECODE_RANGES*sizeof(MTLCounterResultTimestamp)) return;
    const MTLCounterResultTimestamp *samples = data.bytes;
    while (ranges) {
        const unsigned r = (unsigned)__builtin_ctzll(ranges);
        ranges &= ranges-1;
        const uint64_t a = samples[2*r].timestamp, b = samples[2*r+1].timestamp;
        if (a && b != MTLCounterErrorValue && b >= a) {
            _profile.gpu_range_ticks[r] += b-a;
            ++_profile.gpu_range_samples[r];
        }
    }
}
/* Slots past the range pairs hold each event-gated layer's router-pass end
 * and expert-pass start. Apple GPUs report these timestamps in nanoseconds:
 * a command buffer's passes, gates and gaps sum to its GPUEndTime-GPUStartTime. */
- (void)collectGates:(unsigned)first end:(unsigned)end {
    if (!_gpuSamples) return;
    NSData *data = [_gpuSamples resolveCounterRange:NSMakeRange(0,GPUSampleCount)];
    if (data.length != GPUSampleCount*sizeof(MTLCounterResultTimestamp)) return;
    const MTLCounterResultTimestamp *samples = data.bytes;
    const MTLCounterResultTimestamp *outer = samples+2*Q4_DECODE_RANGE_LAYER0, *gate = samples+GPUGateSample;
    uint64_t previousEnd = 0;
    for (unsigned layer=first; layer<end; ++layer) {
        /* Staged passes sample only their stage pairs. */
        const MTLCounterResultTimestamp *stage = samples+GPUStageSample+2*Q4_LAYER_STAGES*layer;
        const uint64_t t[4] = {
            _gpuStages ? stage[2*Q4_LAYER_STAGE_MIX].timestamp : outer[2*layer].timestamp,
            _gpuStages ? stage[2*Q4_LAYER_STAGE_ROUTER+1].timestamp : gate[2*layer].timestamp,
            _gpuStages ? stage[2*Q4_LAYER_STAGE_EXPERTS].timestamp : gate[2*layer+1].timestamp,
            _gpuStages ? stage[2*Q4_LAYER_STAGE_COMBINE+1].timestamp : outer[2*layer+1].timestamp};
        BOOL valid = t[0] != 0;
        for (unsigned i=0; i<4; ++i) valid = valid && t[i] != MTLCounterErrorValue && (!i || t[i] >= t[i-1]);
        if (!valid) { previousEnd = 0; continue; }
        ++_profile.gpu_gate_samples;
        _profile.gpu_gate_router_ns[layer] += t[1]-t[0];
        _profile.gpu_gate_idle_ns[layer] += t[2]-t[1];
        _profile.gpu_gate_routed_ns[layer] += t[3]-t[2];
        if (previousEnd && t[0] >= previousEnd) _profile.gpu_gate_gap_ns += t[0]-previousEnd;
        previousEnd = t[3];
        if (_gpuStages) { /* the layer's own pair is unwritten: see the staged encode */
            _profile.gpu_range_ticks[Q4_DECODE_RANGE_LAYER0+layer] += t[3]-t[0];
            ++_profile.gpu_range_samples[Q4_DECODE_RANGE_LAYER0+layer];
        }
        if (!_gpuStages) continue;
        /* One pass's end and the next pass's start can land a few
         * nanoseconds out of order, so order is required within a pair only. */
        for (unsigned i=0; valid && i<2*Q4_LAYER_STAGES; ++i)
            valid = stage[i].timestamp && stage[i].timestamp != MTLCounterErrorValue &&
                (!(i&1) || stage[i].timestamp >= stage[i-1].timestamp);
        if (!valid || stage[2*Q4_LAYER_STAGE_RESIDUAL].timestamp < stage[2*Q4_LAYER_STAGE_MIX+1].timestamp) continue;
        const unsigned kind = [_layers modelAtLayer:layer]->sparse != nil;
        ++_profile.gpu_stage_samples[kind];
        for (unsigned i=0; i<Q4_LAYER_STAGES; ++i)
            _profile.gpu_stage_ns[kind][i] += stage[2*i+1].timestamp-stage[2*i].timestamp;
        _profile.gpu_stage_attention_ns[kind] +=
            stage[2*Q4_LAYER_STAGE_RESIDUAL].timestamp-stage[2*Q4_LAYER_STAGE_MIX+1].timestamp;
    }
}
- (BOOL)finishCommand:(id<MTLCommandBuffer>)cb snapshot:(q4_bitcache_command *)snapshot
             deferred:(Q4EdgeChunk *)chunk timing:(step_encode_timing)timing error:(NSError **)error {
    if (!cb) return reject(error,@"Could not create decoder command buffer");
    if (timing.start) _profile.cpu_encode_ns += [self profileClock]-timing.start-(_profile.ple_join_ns-timing.prior_ple_ns);
    uint64_t waiting;
    if (chunk) {
        dispatch_semaphore_t finished = dispatch_semaphore_create(0);
        void (^signal)(void) = ^{ dispatch_semaphore_signal(finished); };
        __block NSError *submissionError = nil;
        __block uint64_t submitAt = 0;
        waiting = [self profileClock];
        if (![_edges whenRowsReady:chunk perform:^(NSError *rowError) {
            submissionError = rowError;
            if (!rowError) {
                if (waiting) submitAt = [self profileClock];
                if (snapshot) {
                    const int status = q4_bitcache_submit_notifying(cb,snapshot,NULL,signal);
                    if (!status) return;
                    cache_error(&submissionError,@"Submitting deferred split snapshot",status);
                } else {
                    [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) { (void)completed; signal(); }];
                    [cb commit];
                    return;
                }
            }
            signal();
        } error:error]) return NO;
        dispatch_semaphore_wait(finished,DISPATCH_TIME_FOREVER);
        if (submissionError) {
            if (error) *error = submissionError;
            return NO;
        }
        if (waiting) {
            ++_profile.deferred_buffers;
            _profile.deferred_submit_delay_ns += submitAt-waiting;
        }
    } else if (snapshot && _options.commitOnlyLo2) {
        /* Do not let later canonical prefetch observe a varying subset of
         * GPU pins. The notification runs after cleanup, including on error. */
        dispatch_semaphore_t retired = dispatch_semaphore_create(0);
        const int status = q4_bitcache_submit_notifying(cb,snapshot,NULL,^{ dispatch_semaphore_signal(retired); });
        if (status) return cache_error(error,@"Submitting commit-only split snapshot",status);
        waiting = [self profileClock];
        dispatch_semaphore_wait(retired,DISPATCH_TIME_FOREVER);
    } else {
        if (snapshot) {
            const int status = q4_bitcache_submit(cb,snapshot,NULL);
            if (status) return cache_error(error,@"Submitting split snapshot",status);
        } else if (cb.status < MTLCommandBufferStatusCommitted) [cb commit];
        waiting = [self profileClock];
        [cb waitUntilCompleted];
    }
    if (_profileEnabled) {
        ++_profile.command_buffers;
        ++_profile.gpu_host_waits;
        _profile.gpu_host_wait_ns += [self profileClock]-waiting;
        if (cb.status == MTLCommandBufferStatusCompleted) [self collectGPU:cb ranges:timing.ranges];
    }
    return cb.status == MTLCommandBufferStatusCompleted ||
        reject(error,cb.error.localizedDescription ?: @"Metal decoder did not complete");
}
/* Completes the restore that resolveTargetPrefix: submitted without waiting. Idempotent. A failure
 * invalidates the transaction and the sequence (as a synchronous failure would have) and is returned by
 * the first drain that has an error out-parameter. */
- (BOOL)drainPendingRestore:(NSError **)error {
    id<MTLCommandBuffer> cb = _pendingRestoreCB;
    if (cb) {
        Q4EdgeChunk *chunk = _pendingRestoreChunk;
        const uint32_t keep = _pendingRestoreKeep;
        _pendingRestoreCB = nil; _pendingRestoreChunk = nil;
        const uint64_t waiting = [self profileClock];
        [cb waitUntilCompleted];
        if (_profileEnabled) {
            ++_profile.command_buffers;
            ++_profile.prefix_restore_buffers;
            ++_profile.gpu_host_waits;
            _profile.gpu_host_wait_ns += [self profileClock]-waiting;
            if (cb.status == MTLCommandBufferStatusCompleted) [self collectGPU:cb ranges:0];
        }
        NSError *failure = nil;
        BOOL ok = cb.status == MTLCommandBufferStatusCompleted ||
            reject(&failure,cb.error.localizedDescription ?: @"Metal prefix restore did not complete");
        if (ok) ok = [_edges finishChunk:chunk keepingPrefix:keep error:&failure];
        if (!ok) {
            [_edges finishChunk:chunk success:NO error:NULL];
            [_txn invalidate]; _capacity = 0;
            _restoreFailure = failure;
        }
    }
    if (!_restoreFailure) return YES;
    if (error) { *error = _restoreFailure; _restoreFailure = nil; }
    return NO;
}
- (BOOL)waitForPLE:(Q4EdgeChunk *)chunk error:(NSError **)error {
    const uint64_t begin = [self profileClock];
    const BOOL ok = [_edges waitForPLE:chunk error:error];
    if (begin) _profile.ple_join_ns += [self profileClock]-begin;
    return ok;
}

- (BOOL)resetWithCapacity:(uint32_t)capacity error:(NSError **)error {
    (void)[self drainPendingRestore:NULL];
    _restoreFailure = nil;
    [self discardSessionPrefix]; /* the new sequence rewrites the KV the checkpoint depends on */
    _capacity = 0;
    _inSelfSpecDraft = NO;
    _draftBeginPending = NO;
    _draftStepsUsed = 0;
    q4_bitcache_release(_draftSnapshot); _draftSnapshot = NULL;
    [self releaseDraftPrefetchCommands];
    q4_bitcache_release(_prediction); _prediction = NULL;
    _trace = (q4_decoder_route_trace){0};
    _causalValid = NO;
    if (_pending) { [_edges finishChunk:_pending success:NO error:NULL]; _pending = nil; }
    if (_txn) {
        if (![_txn respondsToSelector:@selector(resetForNewSequence)] || ![_txn resetForNewSequence]) {
            [_txn invalidate];
            _txn = nil;
        }
    }
    _lastBuffer = nil; _lastTileCount = 0;
    tap_clear(&_taps);
    if (!capacity || capacity > _maxPositions) return reject(error,@"Sequence capacity outside model position limit");
    _pendingHeavyReplay = NO;
    _tileLimit = MIN(_configuredTileLimit,capacity);
    if (![_edges resetSequence]) return reject(error,@"Previous Engram tile still active");
    if (![_layers resetWithCapacity:capacity tileLimit:_tileLimit error:error]) return NO;
    NSUInteger bytes = (NSUInteger)_tileLimit * _edges.hiddenSize * 4 * sizeof(float);
    for (int i=0; i<2; ++i) {
        if (_residual[i].length < bytes) _residual[i] = [_device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!_residual[i]) return reject(error,@"Could not allocate decoder residuals");
    }
    if (_cache) {
        const NSUInteger bytes = (NSUInteger)_layerCount*_tileLimit*sizeof(moe_split_verdict);
        if (_verdictBuffer.length < bytes)
            _verdictBuffer = [_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!_verdictBuffer) return reject(error,@"Could not allocate split route verdicts");
        memcpy(_trace.split_id,q4_bitcache_get_format(_cache)->split_id,sizeof _trace.split_id);
        arc4random_buf(&_trace.nonce,sizeof _trace.nonce);
        _trace.layerStride = _tileLimit;
    }
    _capacity = capacity; _cursor = 0; return YES;
}
- (BOOL)cacheHealthy:(NSError **)error {
    const int status = _cache ? q4_bitcache_io_error(_cache) : 0;
    return !status || cache_error(error,@"Low-plane worker failed",status);
}
- (BOOL)beginTile:(Q4EdgeChunk *)chunk command:(id<MTLCommandBuffer>)cb transaction:(BOOL)transaction
       checkpoint:(BOOL)checkpoint deferred:(BOOL)deferred prefix:(BOOL)prefix timing:(step_encode_timing *)timing error:(NSError **)error {
    if (!cb) return reject(error,@"Could not create tile command buffer");
    if (prefix && ![_edges preparePrefixCommitForChunk:chunk error:error]) return NO;
    if (transaction) {
        if (!_txn) _txn = [[Q4NativeTransaction alloc] initWithLayers:_layers device:_device];
        if (!_txn) return reject(error,@"Could not allocate target transaction");
        if (![_txn begin:cb tokens:chunk.tokenCount capacity:_capacity prefixSnapshots:prefix error:error]) return NO;
    }
    if (checkpoint) {
        const NSUInteger rowBytes = (NSUInteger)_edges.hiddenSize*4*sizeof(float);
        if (!_priorRow) _priorRow = [_device newBufferWithLength:rowBytes options:MTLResourceStorageModePrivate];
        if (!_priorRow) return reject(error,@"Could not checkpoint target hidden row");
        if (_lastBuffer != _priorRow) {
            id<MTLBlitCommandEncoder> blit = cb.blitCommandEncoder;
            if (!blit) return reject(error,@"Could not encode hidden row checkpoint");
            [blit copyFromBuffer:_lastBuffer sourceOffset:(_lastTileCount-1)*rowBytes
                        toBuffer:_priorRow destinationOffset:0 size:rowBytes];
            [blit endEncoding];
        }
    }
    q4_layer_gpu_range range = [self range:Q4_DECODE_RANGE_INGRESS timing:timing];
    id<MTLComputeCommandEncoder> enc = q4_layer_compute_encoder(cb,range,YES,YES);
    if (!enc) return reject(error,@"Could not begin ingress encoder");
    const BOOL ok = [_edges encodeIngress:enc chunk:chunk output:whole(_residual[0]) error:error];
    [enc endEncoding];
    return ok && (deferred || [self waitForPLE:chunk error:error]);
}
- (BOOL)prepareLayer:(unsigned)layer chunk:(Q4EdgeChunk *)chunk command:(id<MTLCommandBuffer>)cb
               model:(q4_layer_model *)bound frame:(q4_layer_frame *)frame residual:(unsigned *)cur
          plePending:(BOOL *)plePending timing:(step_encode_timing *)timing error:(NSError **)error {
    const q4_layer_model *model = [_layers modelAtLayer:layer];
    if (!model) return reject(error,@"Decoder layer unavailable");
    *bound = *model;
    if (![_layers prepareFrame:frame layer:layer tokens:chunk.tokenCount capacity:_capacity error:error]) return NO;
    if (bound->ple) {
        if (plePending && *plePending) {
            if (![self waitForPLE:chunk error:error]) return NO;
            *plePending = NO;
        }
        const NSUInteger bytes = [_edges pleWorkspaceBytesForChunk:chunk layer:layer];
        if (bytes > _pleWork.length) _pleWork = [_device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!bytes || !_pleWork) return reject(error,@"Could not allocate PLE workspace");
        q4_layer_gpu_range range = [self range:Q4_DECODE_RANGE_PLE timing:timing];
        id<MTLComputeCommandEncoder> enc = q4_layer_compute_encoder(cb,range,YES,YES);
        if (!enc) return reject(error,@"Could not begin PLE encoder");
        const BOOL ok = [_edges encodePLE:enc chunk:chunk layer:layer hidden:whole(_residual[*cur])
                                  output:whole(_residual[*cur^1]) workspace:whole(_pleWork) error:error];
        [enc endEncoding];
        if (!ok) return NO;
        *cur ^= 1; bound->ple = NULL;
    }
    return YES;
}
- (BOOL)encodeHead:(id<MTLCommandBuffer>)cb tokens:(uint32_t)n logits:(BOOL)logits greedy:(BOOL)greedy
            verify:(BOOL)verify result:(tile_result *)result timing:(step_encode_timing *)timing error:(NSError **)error {
    if (!verify && !logits && !greedy) return YES;
    q4_layer_gpu_range range = [self range:Q4_DECODE_RANGE_HEAD timing:timing];
    id<MTLComputeCommandEncoder> enc = q4_layer_compute_encoder(cb,range,YES,YES);
    if (!enc) return reject(error,@"Could not begin output encoder");
    const hc_slice hidden = whole(_residual[result->residual]);
    if (verify) {
        id<MTLBuffer> __autoreleasing captured = nil;
        Q4EdgeTailDispatches dispatches = 0;
        result->decisions = [_edges encodeGreedyRows:enc hidden:hidden tokenCount:n logits:logits ? &captured : NULL
                                        dispatches:_profileEnabled ? &dispatches : NULL error:error];
        result->verificationLogits = captured;
        if (dispatches & Q4EdgeFinalHCUpMMA) ++_profile.final_hc_up_mma_dispatches;
        if (dispatches & Q4EdgeLMHeadMMA) ++_profile.lm_head_mma_dispatches;
    } else {
        uint32_t row = n-1;
        result->output = [_edges encodeOutput:enc hidden:hidden tokenCount:n logitsRows:logits ? &row : NULL
                                       count:logits ? 1 : 0 greedyLast:greedy error:error];
    }
    [enc endEncoding];
    return verify ? result->decisions != nil : result->output != nil;
}
- (moe_split_buffers)splitAtLayer:(unsigned)layer ready:(id<MTLBuffer>)ready draftMode:(BOOL)draftMode {
    const BOOL research = draftMode || (_options.expertMode != Q4DecoderExpertSplitExact);
    const uint32_t slot = _cacheSlots[layer];
    const NSUInteger offset = (NSUInteger)slot*_cacheSize.experts_per_layer*sizeof(uint32_t);
    /* Whole-expert mode addresses each pool's high buffer by slot; split mode maps one buffer per layer. */
    const q4bp_geometry *lg = q4_bitcache_layer_geometry(_cache, slot);
    const BOOL layerCalibrated = _calibratedMidpoint && lg && lg->lo_bits == Q4BP_PLANE_BITS;
    const float draftGain = _options.selfSpecDraftMidpointGain > 0.0f ? _options.selfSpecDraftMidpointGain
        : (layerCalibrated ? q4bp_qwen4_hi2_miss_gain(layer) : 1.0f);
    return (moe_split_buffers){
        .high = _options.wholeExpertLRU ? q4_bitcache_hi_buffer_for_layer(_cache, slot) : q4_bitcache_hi_layer_buffer(_cache, slot),
        .low = q4_bitcache_lo_buffer_for_layer(_cache, slot),
        .ready = ready, .verdicts = _verdictBuffer,
        .high_offset = 0, .ready_offset = offset,
        .whole_expert_lru = (bool)_options.wholeExpertLRU,
        .verdicts_offset = (NSUInteger)layer*_tileLimit*sizeof(moe_split_verdict),
        .layer = layer, .low_slots = (q4_u32)q4_bitcache_active_slots_for_layer(_cache, slot), .geometry = lg,
        .policy = research ? MOE_SPLIT_RESEARCH_ACTUAL_MISSES : MOE_SPLIT_BOUNDED_BOTTOM,
        .high_present = research ? _highPresent : nil, .high_present_offset = research ? offset : 0,
        .midpoint_gain = draftMode ? draftGain : (layerCalibrated ? q4bp_qwen4_hi2_miss_gain(layer) : 1.0f),
        .active_k = draftMode ? _options.selfSpecDraftTopK : Q4_ROUTER_K,
    };
}
- (moe_split_buffers)splitAtLayer:(unsigned)layer ready:(id<MTLBuffer>)ready {
    return [self splitAtLayer:layer ready:ready draftMode:NO];
}
- (BOOL)inspectSplit:(q4_bitcache_command *)snapshot tokens:(uint32_t)n recovery:(BOOL)recovery
              draftMode:(BOOL)draftMode guarded:(BOOL *)guarded error:(NSError **)error {
    if (![self cacheHealthy:error]) return NO;
    const BOOL research = draftMode || (_options.expertMode != Q4DecoderExpertSplitExact);
    const moe_split_verdict *verdicts = _verdictBuffer.contents;
    q4_bitcache_key keys[Q4_DECODER_MAX_TILE*Q4_ROUTER_K];
    BOOL heavyTile = NO;
    for (unsigned layer=0; layer<_layerCount; ++layer) {
        uint64_t misses = 0;
        BOOL replay = NO;
        uint64_t heavyRows = 0;
        for (unsigned t=0; t<n; ++t) {
            const moe_split_verdict *v = verdicts+layer*_tileLimit+t;
            const uint32_t missing = v->missing_mask, midpoint = v->midpoint_mask, retry = v->replay_mask;
            if (v->layer != layer || v->token != t || missing >= (1u << Q4_ROUTER_K) ||
                (midpoint | retry) != missing || (midpoint & retry) || (!research && midpoint) ||
                (retry && midpoint) || (recovery && missing))
                return reject(error,@"Invalid split policy verdict");
            replay |= retry != 0;
            if (research && !recovery && (_options.heavyExact || _profileEnabled))
                heavyRows += heavy_token_layer(missing);
            for (unsigned k=0; k<Q4_ROUTER_K; ++k) {
                if (v->ids[k] >= _cacheSize.experts_per_layer) return reject(error,@"Split route outside checked geometry");
                keys[t*Q4_ROUTER_K+k] = (q4_bitcache_key){_cacheSlots[layer],v->ids[k]};
                const BOOL miss = (missing & (1u<<k)) != 0;
                misses += miss;
                if (_profileEnabled && !recovery) {
                    ++_profile.split_rank_routes[k];
                    _profile.split_rank_misses[k] += miss;
                    _profile.split_rank_midpoints[k] += (midpoint & (1u<<k)) != 0;
                }
            }
        }
        if (snapshot) {
            q4_bitcache_matches result;
            const int status = q4_bitcache_count_matches(snapshot,keys,n*Q4_ROUTER_K,&result);
            if (status) return cache_error(error,@"Checking realized split routes",status);
            if (result.misses != misses) return reject(error,@"Metal verdict disagrees with immutable readiness snapshot");
        }
        if (replay) {
            if (research) return reject(error,@"Research split hit malformed metadata or absent high data");
            *guarded = YES;
            break; /* Downstream route IDs were computed from invalid output. */
        }
        if (_profileEnabled && research && !recovery) {
            ++_profile.split_layer_steps;
            _profile.split_token_layer_steps += n;
            _profile.heavy_layer_steps += heavyRows != 0;
            _profile.heavy_token_layer_steps += heavyRows;
        }
        heavyTile |= heavyRows != 0;
    }
    if (_profileEnabled && heavyTile) ++_profile.heavy_candidate_tiles;
    if (!draftMode && _options.heavyExact && heavyTile) *guarded = YES;
    return YES;
}
- (BOOL)inspectSplit:(q4_bitcache_command *)snapshot tokens:(uint32_t)n recovery:(BOOL)recovery
              guarded:(BOOL *)guarded error:(NSError **)error {
    return [self inspectSplit:snapshot tokens:n recovery:recovery draftMode:NO guarded:guarded error:error];
}
static uint64_t wp_now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
- (BOOL)allocateWholePrefetch:(NSError **)error {
    const q4_layer_model *m0 = [_layers modelAtLayer:0];
    const uint32_t rows = _options.wholePrefetchMaxRows, depth = _options.wholePrefetchDepth;
    const BOOL remix = _options.wholePrefetch == Q4DecoderWholePrefetchLookaheadRemix;
    const hc_tile tile = {rows,_edges.hiddenSize,_edges.rmsEpsilon};
    moe_workspace layout;
    if (!m0 || !rows || !moe_workspace_layout(m0->moe,rows,&layout))
        return reject(error,@"Could not size whole-expert prefetch router scratch");
    const NSUInteger hcBytes = remix ? hc_mix_workspace_bytes(tile,m0->mlp_mix.rank) : 0;
    if (remix && !hcBytes) return reject(error,@"Could not size whole-expert prefetch HC scratch");
    _lookStride = (layout.bytes+255) & ~(NSUInteger)255;
    _lookBuffers[0] = [_device newBufferWithLength:_lookStride*depth options:MTLResourceStorageModeShared];
    if (!_lookBuffers[0]) return reject(error,@"Could not allocate whole-expert prefetch router scratch");
    for (uint32_t i=0; i<depth; ++i) {
        _lookahead[i] = (q4_layer_lookahead){.moe_work = _lookBuffers[0], .moe_work_offset = i*_lookStride};
        if (!remix) continue;
        const NSUInteger bytes[3] = {(NSUInteger)rows*tile.hidden*sizeof(float),
                                     (NSUInteger)rows*Q4_HC_STREAMS*sizeof(float), hcBytes};
        for (unsigned b=0; b<3; ++b) {
            _lookBuffers[1+3*i+b] = [_device newBufferWithLength:bytes[b] options:MTLResourceStorageModePrivate];
            if (!_lookBuffers[1+3*i+b]) return reject(error,@"Could not allocate whole-expert prefetch remix scratch");
        }
        _lookahead[i].mixed = _lookBuffers[1+3*i];
        _lookahead[i].inject = _lookBuffers[2+3*i];
        _lookahead[i].hc_work = _lookBuffers[3+3*i];
    }
    return YES;
}
/* Prediction only: router(s) of the next layers on this layer's activations, queued behind the exact router. */
- (BOOL)encodeLookaheadAfterLayer:(unsigned)layer command:(id<MTLCommandBuffer>)cb frame:(const q4_layer_frame *)frame
                             tile:(hc_tile)tile error:(NSError **)error {
    const unsigned count = MIN(_options.wholePrefetchDepth,_layerCount-1-layer);
    if (!count) return YES;
    const q4_layer_model *targets[Q4_WHOLE_PREFETCH_MAX_DEPTH];
    for (unsigned i=0; i<count; ++i) targets[i] = [_layers modelAtLayer:layer+1+i];
    if (!q4_layer_encode_lookahead(cb,targets,_lookahead,count,frame,tile,
                                   _options.wholePrefetch == Q4DecoderWholePrefetchLookaheadRemix,error)) return NO;
    _wp.lookahead_encodes += count;
    return YES;
}
- (void)beginWholePrefetchTile:(BOOL)lookahead {
    q4_bitcache_prefetch_begin_forward(_cache);
    ++_wp.tiles;
    _wp.tiles_skipped_rows += !lookahead;
    _wpLookahead = lookahead;
    memset(_wpPredValid,0,sizeof _wpPredValid);
}
/* Called once the exact router of `layer` has finished and before its demand reads: score the earlier
 * predictions for this layer, then ask the cache to fill the experts predicted for the next layers. */
- (void)wholePrefetchAtLayer:(unsigned)layer routes:(const q4_router_topk *)routes tokens:(uint32_t)n {
    if (n > _options.wholePrefetchMaxRows) return;
    const uint64_t began = wp_now();
    uint64_t actual[4] = {0};
    for (unsigned t=0; t<n; ++t)
        for (unsigned k=0; k<Q4_ROUTER_K; ++k) {
            const uint32_t e = routes[t].ids[k];
            if (e < ExpertCount) actual[e>>6] |= UINT64_C(1) << (e&63);
        }
    uint64_t actualCount = 0;
    for (unsigned w=0; w<4; ++w) actualCount += (uint64_t)__builtin_popcountll(actual[w]);
    for (unsigned d=0; d<_options.wholePrefetchDepth; ++d) {
        if (!_wpPredValid[d][layer]) continue;
        _wpPredValid[d][layer] = NO;
        ++_wp.pred_layers[d];
        _wp.actual_keys[d] += actualCount;
        for (unsigned w=0; w<4; ++w) {
            _wp.pred_keys[d] += (uint64_t)__builtin_popcountll(_wpPred[d][layer][w]);
            _wp.pred_hits[d] += (uint64_t)__builtin_popcountll(_wpPred[d][layer][w] & actual[w]);
        }
    }
    q4_bitcache_key keys[Q4_WHOLE_PREFETCH_MAX_DEPTH*ExpertCount], protect[ExpertCount];
    size_t count = 0, protectCount = 0;
    const unsigned targets = MIN(_options.wholePrefetchDepth,_layerCount-1-layer);
    moe_workspace layout;
    for (unsigned i=0; i<targets && moe_workspace_layout([_layers modelAtLayer:layer]->moe,n,&layout); ++i) {
        const unsigned target = layer+1+i;
        const q4_router_topk *predicted = (const void *)((const uint8_t *)_lookBuffers[0].contents+i*_lookStride+layout.topk);
        uint64_t *mask = _wpPred[i][target];
        memset(mask,0,4*sizeof *mask);
        for (unsigned t=0; t<n; ++t)
            for (unsigned k=0; k<_options.wholePrefetchTopK; ++k) {
                const uint32_t e = predicted[t].ids[k];
                if (e >= ExpertCount || (mask[e>>6] & (UINT64_C(1) << (e&63)))) continue;
                mask[e>>6] |= UINT64_C(1) << (e&63);
                keys[count++] = (q4_bitcache_key){_cacheSlots[target],e};
            }
        _wpPredValid[i][target] = YES;
    }
    for (uint32_t e=0; e<ExpertCount; ++e)
        if (actual[e>>6] & (UINT64_C(1) << (e&63))) protect[protectCount++] = (q4_bitcache_key){_cacheSlots[layer],e};
    ++_wp.issue_calls;
    /* Best effort: a refused fill only costs residency, and the cache counts it as rejected. */
    if (count && q4_bitcache_prefetch_whole(_cache,keys,count,protect,protectCount)) ++_wp.issue_errors;
    _wp.issue_ns += wp_now()-began;
}
- (BOOL)sealRecoveryLayer:(unsigned)layer work:(id<MTLBuffer>)work tokens:(uint32_t)n
                   snapshot:(q4_bitcache_command **)snapshot error:(NSError **)error {
    moe_workspace layout;
    if (!moe_workspace_layout(([_layers modelAtLayer:layer])->moe,n,&layout))
        return reject(error,@"Could not locate recovery router output");
    const q4_router_topk *routes = (const void *)((const uint8_t *)work.contents+layout.topk);
    q4_bitcache_key keys[Q4_NATIVE_TRANSACTION_MAX*Q4_ROUTER_K];
    for (unsigned t=0; t<n; ++t)
        for (unsigned k=0; k<Q4_ROUTER_K; ++k) keys[t*Q4_ROUTER_K+k] = (q4_bitcache_key){_cacheSlots[layer],routes[t].ids[k]};
    int status = q4_bitcache_begin(_cache,snapshot);
    if (status) return cache_error(error,@"Beginning exact layer snapshot",status);
    const BOOL prefetching = _options.wholePrefetch != Q4DecoderWholePrefetchOff;
    if (prefetching && _wpLookahead) [self wholePrefetchAtLayer:layer routes:routes tokens:n];
    const uint64_t joining = [self profileClock];
    uint16_t traceIds[Q4_NATIVE_TRANSACTION_MAX*Q4_ROUTER_K];
    q4_cache_trace_note notes[Q4_NATIVE_TRANSACTION_MAX*Q4_ROUTER_K];
    const uint64_t waiting = prefetching ? wp_now() : 0;
    status = _xtrace ? q4_bitcache_freeze_exact_traced(*snapshot,keys,n*Q4_ROUTER_K,notes)
                     : q4_bitcache_freeze_exact(*snapshot,keys,n*Q4_ROUTER_K);
    if (waiting) _wp.demand_wait_ns += wp_now()-waiting;
    if (!status && _xtrace) {
        for (unsigned i=0; i<n*Q4_ROUTER_K; ++i) traceIds[i] = (uint16_t)keys[i].expert;
        q4_xtrace_layer(_xtrace,layer,n,Q4_ROUTER_K,traceIds,notes);
    }
    const q4_bitcache_stats stats = q4_bitcache_get_stats(*snapshot);
    if (!status) {
        _splitDemandHits += stats.ready_hits;
        _splitDemandFills += stats.reads_completed;
    }
    if (joining) {
        _profile.cache_join_ns += [self profileClock]-joining;
        _profile.exact_pread_calls += stats.pread_calls;
        _profile.exact_ready_hits += stats.ready_hits;
        _profile.exact_demand_fills += stats.reads_completed;
        _profile.exact_pread_bytes += stats.pread_bytes;
        _profile.exact_promoted += stats.promoted;
    }
    return !status || cache_error(error,@"Reading exact routed experts",status);
}
- (BOOL)finishRecoveryCommand:(id<MTLCommandBuffer>)cb snapshot:(q4_bitcache_command *)snapshot
                       timing:(step_encode_timing)timing error:(NSError **)error {
    const uint64_t before = _profile.command_buffers;
    const BOOL ok = [self finishCommand:cb snapshot:snapshot deferred:nil timing:timing error:error];
    _profile.exact_recovery_buffers += _profile.command_buffers-before;
    return ok;
}
/* One warm buffer; its completion commits the next while the same gate is
 * open, so `depth` chains keep the GPU busy with no host thread involved. */
- (void)commitGateWarm:(uint64_t)gate {
    id<MTLCommandBuffer> cb = [_warmQueue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!e) return;
    [e setComputePipelineState:_warmPipeline];
    [e setBuffer:_warmOut offset:0 atIndex:0];
    [e setBytes:&_options.gateWarmIterations length:sizeof(uint32_t) atIndex:1];
    [e dispatchThreads:MTLSizeMake(_options.gateWarmThreads,1,1)
        threadsPerThreadgroup:MTLSizeMake(_warmPipeline.threadExecutionWidth,1,1)];
    [e endEncoding];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        const uint64_t ns = done.GPUEndTime > done.GPUStartTime ? (uint64_t)((done.GPUEndTime-done.GPUStartTime)*1e9) : 0;
        os_unfair_lock_lock(&self->_warmLock);
        if (gate >= self->_warmFloor) { ++self->_warmBuffers; self->_warmGPUNs += ns; }
        os_unfair_lock_unlock(&self->_warmLock);
        if (done.status == MTLCommandBufferStatusCompleted && atomic_load(&self->_warmGate) == gate)
            [self commitGateWarm:gate];
    }];
    [cb commit];
}
/* Open and close the warm gate around one host expert read. Starting off
 * the decode thread keeps buffer encoding out of the read's critical path;
 * a gate that closes first starts nothing. */
- (void)openGateWarm {
    const uint64_t gate = ++_warmSerial;
    atomic_store(&_warmGate,gate);
    dispatch_async(_warmStart, ^{
        for (uint32_t i=0; i<self->_options.gateWarmDepth && atomic_load(&self->_warmGate) == gate; ++i)
            [self commitGateWarm:gate];
    });
}
- (void)closeGateWarm {
    atomic_store(&_warmGate,0);
    os_unfair_lock_lock(&_warmLock);
    _profile.gate_warm_buffers = _warmBuffers;
    _profile.gate_warm_gpu_ns = _warmGPUNs;
    os_unfair_lock_unlock(&_warmLock);
}
- (BOOL)finishEventRecovery:(id<MTLCommandBuffer>)cb routerEvent:(id<MTLSharedEvent>)routerEvent
                   lowEvent:(id<MTLSharedEvent>)lowEvent first:(unsigned)first end:(unsigned)end
                       work:(id<MTLBuffer> const *)work tokens:(uint32_t)n timing:(step_encode_timing)timing
                 missLayers:(unsigned *)missLayersOut error:(NSError **)error {
    if (timing.start) _profile.cpu_encode_ns += [self profileClock]-timing.start-(_profile.ple_join_ns-timing.prior_ple_ns);
    const NSUInteger rowBytes = _cacheSize.experts_per_layer*sizeof(uint32_t);
    q4_bitcache_command *pins = NULL;
    BOOL staged = YES;
    [cb commit];
    @try {
        for (unsigned layer=first; layer<end; ++layer) {
            const uint64_t begin = [self profileClock], value = layer+1;
            /* A failed GPU command may never signal, and a deferred event
             * may stall without reaching terminal status. Bound the stage
             * wait (2 s), checking the command error every 25 ms. */
            BOOL arrived = NO;
            if (_options.gatePoll) {
                /* A blocking wait pays a thread wake per layer. Poll for a
                 * decode-sized stage (5 ms), then block as below. */
                const uint64_t deadline = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)+5000000;
                while (!(arrived = routerEvent.signaledValue >= value) &&
                       clock_gettime_nsec_np(CLOCK_UPTIME_RAW) < deadline) {}
                _profile.exact_route_poll_hits += arrived;
            }
            for (unsigned attempt=0; !arrived && attempt<80 && cb.status < MTLCommandBufferStatusCompleted; ++attempt)
                arrived = [routerEvent waitUntilSignaledValue:value timeoutMS:25];
            const uint64_t publishedFrom = [self profileClock];
            if (begin) {
                ++_profile.exact_route_waits;
                _profile.exact_route_wait_ns += publishedFrom-begin;
            }
            if (!arrived) {
                staged = reject(error,cb.error.localizedDescription ?: @"Timed out waiting for the exact router event");
                break;
            }

            /* This milestone follows the previous expert encoder. The GPU
             * is now blocked on lowEvent, so the previous slots can be
             * recycled before pinning the current layer, even at minimum
             * capacity. Keep the current pins until the next milestone. */
            q4_bitcache_release(pins); pins = NULL;
            if (_options.gateWarm) [self openGateWarm];
            const uint64_t fillsBefore = _splitDemandFills;
            if (![self sealRecoveryLayer:layer work:work[layer] tokens:n snapshot:&pins error:error]) {
                staged = NO;
                break;
            }
            if (missLayersOut && _splitDemandFills != fillsBefore) ++(*missLayersOut);
            const NSUInteger offset = _cacheSlots[layer]*rowBytes;
            id<MTLBuffer> frozen = q4_bitcache_ready_buffer(pins);
            memcpy((uint8_t *)_exactReady.contents+offset,(const uint8_t *)frozen.contents+offset,rowBytes);
            if (_options.gateWarm) [self closeGateWarm];
            lowEvent.signaledValue = value;
            if (publishedFrom) {
                ++_profile.exact_recovery_layer_steps;
                _profile.exact_low_publication_ns += [self profileClock]-publishedFrom;
            }
        }
    } @finally {
        /* On an IO error, unpublished rows retain the invalid sentinel and
         * bounded-bottom expert dispatches cannot read any low slot there.
         * Drain the command before unpinning or returning the first error. */
        if (_options.gateWarm) [self closeGateWarm];
        if (lowEvent.signaledValue < end) lowEvent.signaledValue = end;
        const uint64_t waiting = [self profileClock];
        [cb waitUntilCompleted];
        q4_bitcache_release(pins);
        if (waiting) {
            ++_profile.exact_recovery_buffers;
            ++_profile.command_buffers;
            ++_profile.gpu_host_waits;
            _profile.gpu_host_wait_ns += [self profileClock]-waiting;
            if (cb.status == MTLCommandBufferStatusCompleted) {
                [self collectGPU:cb ranges:timing.ranges];
                [self collectGates:first end:end];
            }
        }
    }
    return staged && (cb.status == MTLCommandBufferStatusCompleted ||
        reject(error,cb.error.localizedDescription ?: @"Metal event-gated recovery did not complete"));
}
- (BOOL)runTile:(Q4EdgeChunk *)chunk taps:(id<MTLBuffer>)taps logits:(BOOL)logits greedy:(BOOL)greedy
         verify:(BOOL)verify transaction:(BOOL)transaction recovery:(BOOL)recovery result:(tile_result *)result
        guarded:(BOOL *)guarded error:(NSError **)error {
    const hc_tile tile = {chunk.tokenCount,_edges.hiddenSize,_edges.rmsEpsilon};
    const BOOL prefix = verify && _options.prefixCommit && chunk.tokenCount>1;
    const BOOL lookahead = recovery && _options.wholePrefetch && tile.tokens <= _options.wholePrefetchMaxRows;
    const BOOL specAuto = _options.specIndirectChunkLayers == Q4_DECODER_SPEC_INDIRECT_AUTO;
    spec_miss_state *const miss = &_specMiss[tile.tokens > 1];
    const uint32_t widths = _options.exactRecoveryCBWidthMask ?: Q4_DECODER_EXACT_EVENT_WIDTH_MASK;
    const unsigned eventSegment = recovery && (verify || tile.tokens == 1) &&
        tile.tokens < Q4_DECODER_EXACT_EVENT_WIDTH_COUNT && (widths & (1u << tile.tokens)) ?
        _options.exactRecoveryCBLayers : 0;
    const BOOL specEligible = recovery && _options.specIndirectChunkLayers && !lookahead && !_xtrace &&
        !_gpuStages && (verify || tile.tokens == 1);
    const BOOL specHighMissFallback = specAuto && eventSegment && miss->eventFallback;
    const BOOL specIndirect = specEligible && !specHighMissFallback;
    const unsigned segment = specIndirect ? 0 : eventSegment;
    id<MTLSharedEvent> routerEvent = nil, lowEvent = nil;
    id<MTLBuffer> routeWork[Q4_DECODER_LAYERS];
    unsigned segmentFirst = 0, eventMissLayers = 0;
    if (segment) {
        routerEvent = [_device newSharedEvent]; lowEvent = [_device newSharedEvent];
        if (!routerEvent || !lowEvent) return reject(error,@"Could not create exact recovery events");
        memset(_exactReady.contents,0xff,_exactReady.length);
    }
    q4_bitcache_command *snapshot = NULL;
    @try {
        if (_cache && !recovery) {
            if (_options.commitOnlyLo2) {
                /* Only committed predictions can be pending here. A draft
                 * taking longer must not expose a different READY subset. */
                const uint64_t joining = [self profileClock];
                const int status = q4_bitcache_wait_io_idle(_cache);
                if (joining) _profile.cache_join_ns += [self profileClock]-joining;
                if (status) return cache_error(error,@"Fencing committed low-plane reads",status);
            }
            snapshot = _prediction; _prediction = NULL;
            int status = snapshot ? 0 : q4_bitcache_begin(_cache,&snapshot);
            if (!status) status = q4_bitcache_freeze(snapshot,0,_layerCount);
            if (status) return cache_error(error,@"Freezing causal split readiness",status);
        }
        step_encode_timing timing = [self beginEncodeTiming];
        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        if (!cb) return reject(error,@"Could not create tile command buffer");
        if (snapshot) {
            const int status = q4_bitcache_encode_wait(cb,snapshot);
            if (status) return cache_error(error,@"Binding split readiness",status);
        }
        const BOOL checkpoint = verify && (!recovery || _options.forceExactSplit);
        if (![self beginTile:chunk command:cb transaction:transaction checkpoint:checkpoint
                    deferred:_options.deferredEngram prefix:prefix timing:&timing error:error]) return NO;
        if (_profileEnabled && recovery) ++_profile.exact_recovery_tiles;
        if (_xtrace && recovery) q4_xtrace_tile(_xtrace,verify,(uint32_t)_cursor,tile.tokens);
        /* Exact recovery joins the Engram rows before the first PLE layer is encoded:
         * no committed command buffer can read a row the CPU is still filling. */
        BOOL plePending = recovery && _options.deferredEngram;
        unsigned tapSlot = 0, cur = 0;
        if (recovery && _options.wholePrefetch) [self beginWholePrefetchTile:lookahead];
        if (specIndirect) {
            unsigned layer = 0;
            unsigned tokenAborts = 0;
            unsigned curChunk = _options.specIndirectChunkLayers;
            if (specAuto) {
                if (!miss->initialized || miss->ewma < 0.5f) {
                    curChunk = _layerCount;
                } else {
                    const unsigned opt = (unsigned)lround(sqrt(160.0 / (double)miss->ewma));
                    curChunk = opt < 3u ? 3u : (opt > _layerCount ? _layerCount : opt);
                }
            }
            BOOL resumedAtRouted = NO;
            BOOL firstCB = YES;
            q4_layer_model savedModel;
            q4_layer_frame savedFrame = {0};
            const uint32_t routeStride = _configuredTileLimit * Q4_ROUTER_K;
            const NSUInteger rowBytes = (NSUInteger)_cacheSize.experts_per_layer * sizeof(uint32_t);
            while (layer < _layerCount) {
                unsigned specFirst = resumedAtRouted ? layer + 1 : layer;
                const unsigned chunkEnd = MIN(_layerCount, specFirst + curChunk);
                if (firstCB) {
                    firstCB = NO;
                    int status = q4_bitcache_begin(_cache, &snapshot);
                    if (!status) status = q4_bitcache_freeze(snapshot, specFirst, chunkEnd - specFirst);
                    if (status) return cache_error(error, @"Freezing speculative indirect split snapshot", status);
                } else {
                    timing = [self beginEncodeTiming];
                    cb = [_queue commandBuffer];
                    if (!cb) return reject(error, @"Could not create speculative indirect command buffer");
                    if (!resumedAtRouted) {
                        int status = q4_bitcache_begin(_cache, &snapshot);
                        if (!status) status = q4_bitcache_freeze(snapshot, specFirst, chunkEnd - specFirst);
                        if (status) return cache_error(error, @"Freezing speculative indirect split snapshot", status);
                    }
                }
                const int waitStatus = q4_bitcache_encode_wait(cb, snapshot);
                if (waitStatus) return cache_error(error, @"Binding speculative indirect snapshot", waitStatus);
                id<MTLBuffer> readyBuf = q4_bitcache_ready_buffer(snapshot);
                if (resumedAtRouted) {
                    moe_split_buffers split = [self splitAtLayer:layer ready:readyBuf];
                    split.policy = MOE_SPLIT_BOUNDED_BOTTOM;
                    split.high_present = nil;
                    split.high_present_offset = 0;
                    q4_layer_gpu_range range = [self range:Q4_DECODE_RANGE_LAYER0 + layer timing:&timing];
                    range.start = MTLCounterDontSample;
                    if (!q4_layer_encode_routed(cb, &savedModel, &savedFrame, tile, whole(_residual[cur^1]),
                                                &split, _options.batchedMoE, range, error)) return NO;
                    cur ^= 1;
                    resumedAtRouted = NO;
                }
                Q4GatedCommandBuffer *gcb = [[Q4GatedCommandBuffer alloc] initWithCommandBuffer:cb
                                                                                 indirectBuffer:_specIndirectArgs
                                                                                       capacity:SpecIndirectMaxSlots];
                q4_layer_model models[Q4_DECODER_LAYERS];
                q4_layer_frame frames[Q4_DECODER_LAYERS];
                unsigned curAfterPLE[Q4_DECODER_LAYERS];
                unsigned tapSlotAfter[Q4_DECODER_LAYERS];
                for (unsigned L = specFirst; L < chunkEnd; ++L) {
                    q4_layer_model model;
                    q4_layer_frame frame = {0};
                    if (![self prepareLayer:L chunk:chunk command:(id<MTLCommandBuffer>)gcb model:&model frame:&frame
                                   residual:&cur plePending:&plePending timing:&timing error:error]) return NO;
                    if (prefix) [_txn bindPrefixFrame:&frame layer:L];
                    models[L] = model;
                    frames[L] = frame;
                    curAfterPLE[L] = cur;
                    hc_slice read = {0};
                    if (taps && tapSlot < Q4_DFLASH2_TAP_COUNT && L == tap_layers[tapSlot])
                        read = (hc_slice){taps, tapSlot++ * tap_stride(_tileLimit, tile.hidden)};
                    tapSlotAfter[L] = tapSlot;
                    const unsigned rangeID = Q4_DECODE_RANGE_LAYER0 + L;
                    q4_layer_gpu_range range = [self range:rangeID timing:&timing];
                    q4_layer_gpu_range routerRange = range;
                    routerRange.end = MTLCounterDontSample;
                    if (!q4_layer_encode_router((id<MTLCommandBuffer>)gcb, &model, &frame, tile, _cursor,
                                                whole(_residual[cur]), read, routerRange, error)) return NO;
                    moe_workspace mw;
                    if (!moe_workspace_layout(model.moe, tile.tokens, &mw))
                        return reject(error, @"Could not locate speculative router output");
                    NSUInteger batchGridsOff = 0;
                    const BOOL hasBatchGrids = _options.batchedMoE && tile.tokens >= 4 &&
                        moe_batch_grids_offset(model.moe, tile.tokens, &batchGridsOff);
                    id<MTLComputeCommandEncoder> ge = [gcb computeCommandEncoder];
                    if (!ge) return reject(error, @"Could not begin speculative gate encoder");
                    const uint32_t zeroFromSlot = gcb.slotCount + 1u;
                    const moe_spec_gate_params gp = {
                        .layer = L,
                        .tokens = tile.tokens,
                        .experts = _cacheSize.experts_per_layer,
                        .low_slots = (uint32_t)q4_bitcache_active_slots_for_layer(_cache, _cacheSlots[L]),
                        .zero_from_slot = zeroFromSlot,
                        .route_stride = routeStride,
                        .clear_batch_grids = hasBatchGrids ? 1u : 0u,
                    };
                    [ge setComputePipelineState:_specGatePipeline];
                    [ge setBuffer:frame.moe_work offset:mw.topk atIndex:0];
                    [ge setBuffer:readyBuf offset:(NSUInteger)_cacheSlots[L] * rowBytes atIndex:1];
                    [ge setBuffer:_specIndirectArgs offset:0 atIndex:2];
                    [ge setBuffer:_specAbortState offset:0 atIndex:3];
                    [ge setBuffer:_specRouteLog offset:0 atIndex:4];
                    [ge setBuffer:frame.moe_work offset:hasBatchGrids ? batchGridsOff : 0 atIndex:5];
                    [ge setBytes:&gp length:sizeof(gp) atIndex:6];
                    [ge dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [ge endEncoding];
                    moe_split_buffers split = [self splitAtLayer:L ready:readyBuf];
                    split.policy = MOE_SPLIT_BOUNDED_BOTTOM;
                    split.high_present = nil;
                    split.high_present_offset = 0;
                    range.start = MTLCounterDontSample;
                    if (!q4_layer_encode_routed((id<MTLCommandBuffer>)gcb, &model, &frame, tile, whole(_residual[cur^1]),
                                                &split, _options.batchedMoE, range, error)) return NO;
                    cur ^= 1;
                }
                uint64_t headAffineDelta = 0;
                if (chunkEnd == _layerCount) {
                    result->residual = cur;
                    if (plePending && ![self waitForPLE:chunk error:error]) return NO;
                    const uint64_t affineBeforeHead = _profile.b1_affine_dispatches;
                    if (![self encodeHead:(id<MTLCommandBuffer>)gcb tokens:tile.tokens logits:logits greedy:greedy
                                   verify:verify result:result timing:&timing error:error]) return NO;
                    headAffineDelta = _profile.b1_affine_dispatches - affineBeforeHead;
                }
                if (gcb.overflow) return reject(error, @"Speculative indirect dispatch table overflow");
                uint32_t *st = (uint32_t *)_specAbortState.contents;
                st[0] = 0xffffffffu;
                st[1] = gcb.slotCount;
                if (![self finishRecoveryCommand:cb snapshot:snapshot timing:timing error:error]) return NO;
                const uint32_t aborted = ((const uint32_t *)_specAbortState.contents)[0];
                const unsigned hitEnd = (aborted < chunkEnd) ? aborted : chunkEnd;
                if (hitEnd > specFirst) {
                    const uint32_t *routeLog = (const uint32_t *)_specRouteLog.contents;
                    const uint32_t perLayer = tile.tokens * Q4_ROUTER_K;
                    q4_bitcache_key hitKeys[Q4_NATIVE_TRANSACTION_MAX * Q4_ROUTER_K];
                    for (unsigned h = specFirst; h < hitEnd; ++h) {
                        const uint32_t *src = routeLog + (NSUInteger)h * routeStride;
                        for (uint32_t idx = 0; idx < perLayer; ++idx)
                            hitKeys[idx] = (q4_bitcache_key){_cacheSlots[h], src[idx]};
                        q4_bitcache_matches matches = {0};
                        const int mstat = q4_bitcache_count_matches(snapshot, hitKeys, perLayer, &matches);
                        if (mstat) return cache_error(error, @"Recording speculative hit routes", mstat);
                        _splitDemandHits += matches.matches;
                        if (_profileEnabled) {
                            _profile.exact_ready_hits += matches.matches;
                            ++_profile.exact_recovery_layer_steps;
                        }
                    }
                }
                q4_bitcache_wait_retired(snapshot);
                q4_bitcache_release(snapshot);
                snapshot = NULL;
                if (aborted == 0xffffffffu) {
                    if (chunkEnd == _layerCount) {
                        _profile.b1_affine_head_range_dispatches += headAffineDelta;
                        /* The last chunk's command (resumed after any aborts) is the transaction's terminal
                         * command: every earlier command, including the first, has already completed. */
                        if (prefix && ![_txn sealPrefixAfterCommand:cb error:error]) return NO;
                    }
                    layer = chunkEnd;
                } else {
                    if (aborted < specFirst || aborted >= chunkEnd)
                        return reject(error, @"Invalid speculative abort layer");
                    if (chunkEnd == _layerCount) _profile.b1_affine_dispatches -= headAffineDelta;
                    ++tokenAborts;
                    if (specAuto) {
                        if (tokenAborts == 1u && curChunk > 8u) curChunk = 8u;
                        else if (tokenAborts == 2u && curChunk > 4u) curChunk = 4u;
                        else if (tokenAborts >= 3u && curChunk > 3u) curChunk = 3u;
                    }
                    for (unsigned u = aborted + 1; u < chunkEnd; ++u)
                        if (models[u].sparse) q4_sparse_attn_rewind_unexecuted(frames[u].sparse_cache, _cursor);
                    [_edges resetUnencodedPLEForChunk:chunk fromLayer:aborted + 1];
                    cur = curAfterPLE[aborted];
                    tapSlot = tapSlotAfter[aborted];
                    savedModel = models[aborted];
                    savedFrame = frames[aborted];
                    if (![self sealRecoveryLayer:aborted work:savedFrame.moe_work tokens:tile.tokens
                                        snapshot:&snapshot error:error]) return NO;
                    if (_profileEnabled) ++_profile.exact_recovery_layer_steps;
                    if (aborted + 1 < _layerCount) {
                        const unsigned nextEnd = MIN(_layerCount, aborted + 1 + curChunk);
                        const int extStatus = q4_bitcache_freeze_additional(snapshot, aborted + 1, nextEnd - (aborted + 1));
                        if (extStatus) return cache_error(error, @"Extending speculative recovery snapshot", extStatus);
                    }
                    layer = aborted;
                    resumedAtRouted = YES;
                }
            }
            if (specAuto) {
                if (tokenAborts == 0u) miss->ewma = 0.0f;
                else miss->ewma = miss->initialized
                    ? 0.5f * miss->ewma + 0.5f * (float)tokenAborts
                    : (float)tokenAborts;
                miss->initialized = YES;
                if (miss->ewma >= 7.0f) miss->eventFallback = YES;
                else if (miss->ewma <= 4.0f) miss->eventFallback = NO;
            }
            return !_cache || [self inspectSplit:NULL tokens:tile.tokens recovery:YES guarded:guarded error:error];
        } else if (segment) {
            for (unsigned layer=0; layer<_layerCount; ++layer) {
                q4_layer_model model;
                q4_layer_frame frame = {0};
                if (![self prepareLayer:layer chunk:chunk command:cb model:&model frame:&frame residual:&cur
                             plePending:&plePending timing:&timing error:error]) return NO;
                if (prefix) [_txn bindPrefixFrame:&frame layer:layer];
                hc_slice read = {0};
                if (taps && tapSlot<Q4_DFLASH2_TAP_COUNT && layer==tap_layers[tapSlot])
                    read = (hc_slice){taps,tapSlot++*tap_stride(_tileLimit,tile.hidden)};
                const unsigned rangeID = Q4_DECODE_RANGE_LAYER0+layer;
                q4_layer_gpu_range range = [self range:rangeID timing:&timing];
                if (_gpuSamples && _gpuStages) {
                    /* Staged passes sample their stage pairs only, so the
                     * layer's own pair would be stale: collectGates fills
                     * this range from the outermost stages instead. */
                    range.stages = GPUStageSample+2*Q4_LAYER_STAGES*layer;
                    timing.ranges &= ~(UINT64_C(1) << rangeID);
                }
                q4_layer_gpu_range routerRange = range;
                routerRange.end = _gpuSamples ? GPUGateSample+2*layer : MTLCounterDontSample;
                if (!q4_layer_encode_router(cb,&model,&frame,tile,_cursor,whole(_residual[cur]),read,routerRange,error) ||
                    (lookahead && ![self encodeLookaheadAfterLayer:layer command:cb frame:&frame tile:tile error:error]))
                    return NO;
                routeWork[layer] = frame.moe_work;
                /* The router-to-low handshake owns the shared MoE scratch
                 * until the CPU has gathered routes for every tile row. */
                [cb encodeSignalEvent:routerEvent value:layer+1];
                [cb encodeWaitForEvent:lowEvent value:layer+1];
                moe_split_buffers split = [self splitAtLayer:layer ready:_exactReady];
                /* Failed publication drains with no routed low or midpoint
                 * reads, even in a heavy-exact research replay. */
                split.policy = MOE_SPLIT_BOUNDED_BOTTOM;
                split.high_present = nil;
                split.high_present_offset = 0;
                range.start = _gpuSamples ? GPUGateSample+2*layer+1 : MTLCounterDontSample;
                if (!q4_layer_encode_routed(cb,&model,&frame,tile,whole(_residual[cur^1]),&split,_options.batchedMoE,range,error)) return NO;
                if (layer+1 != _layerCount && layer+1-segmentFirst == segment) {
                    if (![self finishEventRecovery:cb routerEvent:routerEvent lowEvent:lowEvent first:segmentFirst
                                               end:layer+1 work:routeWork tokens:tile.tokens timing:timing
                                        missLayers:specAuto ? &eventMissLayers : NULL error:error]) return NO;
                    segmentFirst = layer+1;
                    timing = [self beginEncodeTiming];
                    cb = [_queue commandBuffer];
                    if (!cb) return reject(error,@"Could not create next event-gated command buffer");
                }
                cur ^= 1;
            }
        } else if (recovery) {
            q4_layer_model model;
            q4_layer_frame frame = {0};
            if (![self prepareLayer:0 chunk:chunk command:cb model:&model frame:&frame residual:&cur
                         plePending:&plePending timing:&timing error:error]) return NO;
            if (prefix) [_txn bindPrefixFrame:&frame layer:0];
            hc_slice read0 = {0};
            if (taps && tapSlot<Q4_DFLASH2_TAP_COUNT && 0==tap_layers[tapSlot])
                read0 = (hc_slice){taps,tapSlot++*tap_stride(_tileLimit,tile.hidden)};
            q4_layer_gpu_range range0 = [self range:Q4_DECODE_RANGE_LAYER0 timing:&timing];
            if (!q4_layer_encode_router(cb,&model,&frame,tile,_cursor,whole(_residual[cur]),read0,range0,error) ||
                (lookahead && ![self encodeLookaheadAfterLayer:0 command:cb frame:&frame tile:tile error:error]) ||
                ![self finishRecoveryCommand:cb snapshot:NULL timing:timing error:error]) return NO;
            for (unsigned layer=0; layer<_layerCount; ++layer) {
                if (![self sealRecoveryLayer:layer work:frame.moe_work tokens:tile.tokens snapshot:&snapshot error:error]) return NO;
                timing = [self beginEncodeTiming];
                if (_profileEnabled) ++_profile.exact_recovery_layer_steps;
                cb = [_queue commandBuffer];
                if (!cb) return reject(error,@"Could not create exact expert command buffer");
                const int status = q4_bitcache_encode_wait(cb,snapshot);
                if (status) return cache_error(error,@"Binding exact layer snapshot",status);
                const moe_split_buffers split = [self splitAtLayer:layer ready:q4_bitcache_ready_buffer(snapshot)];
                q4_layer_gpu_range range = [self range:Q4_DECODE_RANGE_LAYER0+layer timing:&timing];
                if (!q4_layer_encode_routed(cb,&model,&frame,tile,whole(_residual[cur^1]),&split,_options.batchedMoE,range,error)) return NO;
                cur ^= 1;
                if (layer+1 != _layerCount) {
                    q4_layer_model nextModel;
                    q4_layer_frame nextFrame = {0};
                    if (![self prepareLayer:layer+1 chunk:chunk command:cb model:&nextModel frame:&nextFrame residual:&cur
                                  plePending:&plePending timing:&timing error:error]) return NO;
                    if (prefix) [_txn bindPrefixFrame:&nextFrame layer:layer+1];
                    hc_slice nextRead = {0};
                    if (taps && tapSlot<Q4_DFLASH2_TAP_COUNT && (layer+1)==tap_layers[tapSlot])
                        nextRead = (hc_slice){taps,tapSlot++*tap_stride(_tileLimit,tile.hidden)};
                    q4_layer_gpu_range nextRange = [self range:Q4_DECODE_RANGE_LAYER0+layer+1 timing:&timing];
                    if (!q4_layer_encode_router(cb,&nextModel,&nextFrame,tile,_cursor,whole(_residual[cur]),nextRead,nextRange,error) ||
                        (lookahead && ![self encodeLookaheadAfterLayer:layer+1 command:cb frame:&nextFrame tile:tile error:error]) ||
                        ![self finishRecoveryCommand:cb snapshot:snapshot timing:timing error:error]) return NO;
                    q4_bitcache_wait_retired(snapshot);
                    q4_bitcache_release(snapshot); snapshot = NULL;
                    model = nextModel;
                    frame = nextFrame;
                }
            }
        } else {
            for (unsigned layer=0; layer<_layerCount; ++layer) {
                q4_layer_model model;
                q4_layer_frame frame = {0};
                if (![self prepareLayer:layer chunk:chunk command:cb model:&model frame:&frame residual:&cur
                             plePending:&plePending timing:&timing error:error]) return NO;
                if (prefix) [_txn bindPrefixFrame:&frame layer:layer];
                hc_slice read = {0};
                if (taps && tapSlot<Q4_DFLASH2_TAP_COUNT && layer==tap_layers[tapSlot])
                    read = (hc_slice){taps,tapSlot++*tap_stride(_tileLimit,tile.hidden)};
                const unsigned rangeID = Q4_DECODE_RANGE_LAYER0+layer;
                q4_layer_gpu_range range = [self range:rangeID timing:&timing];
                moe_split_buffers split;
                if (snapshot) split = [self splitAtLayer:layer ready:q4_bitcache_ready_buffer(snapshot)];
                if (!q4_layer_encode_mode(cb,&model,&frame,tile,_cursor,whole(_residual[cur]),whole(_residual[cur^1]),read,
                                          snapshot ? &split : NULL,_options.batchedMoE,range,error))
                    return NO;
                cur ^= 1;
            }
        }
        result->residual = cur;
        if (plePending && ![self waitForPLE:chunk error:error]) return NO;
        const uint64_t affineBeforeHead = _profile.b1_affine_dispatches;
        if (![self encodeHead:cb tokens:tile.tokens logits:logits greedy:greedy verify:verify
                       result:result timing:&timing error:error]) return NO;
        _profile.b1_affine_head_range_dispatches += _profile.b1_affine_dispatches-affineBeforeHead;
        const BOOL ok = segment ? [self finishEventRecovery:cb routerEvent:routerEvent lowEvent:lowEvent first:segmentFirst
                                                       end:_layerCount work:routeWork tokens:tile.tokens timing:timing
                                                missLayers:specAuto ? &eventMissLayers : NULL error:error] :
                         recovery ? [self finishRecoveryCommand:cb snapshot:snapshot timing:timing error:error] :
                                    [self finishCommand:cb snapshot:snapshot deferred:_options.deferredEngram ? chunk : nil
                                                 timing:timing error:error];
        if (ok && segment && specAuto) {
            if (eventMissLayers == 0u) miss->ewma = 0.0f;
            else miss->ewma = miss->initialized
                ? 0.5f * miss->ewma + 0.5f * (float)eventMissLayers
                : (float)eventMissLayers;
            miss->initialized = YES;
            if (miss->ewma >= 7.0f) miss->eventFallback = YES;
            else if (miss->ewma <= 4.0f) miss->eventFallback = NO;
        }
        if (ok && segment && _profileEnabled) ++_profile.exact_event_width_tiles[tile.tokens];
        if (ok && prefix && ![_txn sealPrefixAfterCommand:cb error:error]) return NO;
        return ok && (!_cache || [self inspectSplit:recovery ? NULL : snapshot tokens:tile.tokens
                                           recovery:recovery guarded:guarded error:error]);
    } @finally {
        q4_bitcache_release(snapshot);
    }
}
- (void)enqueueCausalPrediction {
    if (!_causalValid) return;
    q4_bitcache_release(_prediction); _prediction = NULL;
    if (!q4_bitcache_begin(_cache,&_prediction))
        (void)q4_bitcache_prefetch(_prediction,_causalKeys,RouteKeysPerToken); /* backpressure is not a wait */
}
- (void)setExpertTrace:(q4_xtrace *)trace { _xtrace = trace; }
BOOL q4_decoder_stream_cpu_z_enabled(void) {
    const char *v = getenv("M1MOE_STREAM_CPU_Z");
    return !(v && !strcmp(v, "0"));
}
/* Profiling only (M1MOE_STREAM_CPU_Z_CHECK=1): after a layer's phase 1, runs the same z product on the GPU into a scratch
 * buffer and prints how far the CPU result is from it. */
static BOOL cpu_z_check_enabled(void) {
    const char *v = getenv("M1MOE_STREAM_CPU_Z_CHECK");
    return v && *v && strcmp(v, "0");
}
static void cpu_z_check(id<MTLDevice> device, id<MTLCommandQueue> queue, Q4DenseAffine *dense, NSUInteger slot, unsigned layer,
                        hc_slice input, id<MTLBuffer> cpuZ, uint32_t tokens, uint32_t tile, NSUInteger hidden, NSUInteger zWidth) {
    id<MTLBuffer> ref = [device newBufferWithLength:(NSUInteger)tokens * zWidth * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = ref ? [queue commandBuffer] : nil;
    BOOL ok = cb != nil;
    for (uint32_t s = 0; ok && s < tokens; s += tile) {
        ok = [dense encodeMultiply:cb slot:slot input:input.buffer inputOffset:input.offset + (NSUInteger)s * hidden * sizeof(float)
                            output:ref outputOffset:(NSUInteger)s * zWidth * sizeof(float) tokens:MIN(tile, tokens - s)];
    }
    if (ok) { [cb commit]; [cb waitUntilCompleted]; }
    if (!ok || cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "cpu_z_check layer=%u failed\n", layer);
        return;
    }
    const float *a = cpuZ.contents, *b = ref.contents;
    const size_t n = (size_t)tokens * zWidth;
    double peak = 0, worst = 0, sumRef = 0, sumDiff = 0;
    size_t differ = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double)a[i] - b[i];
        peak = fmax(peak, fabs((double)b[i]));
        worst = fmax(worst, fabs(d));
        sumRef += (double)b[i] * b[i];
        sumDiff += d * d;
        differ += a[i] != b[i];
    }
    fprintf(stderr, "cpu_z_check layer=%u tokens=%u max_rel=%.3e rms_rel=%.3e differing=%zu of %zu\n", layer, tokens,
            peak > 0 ? worst / peak : 0.0, sumRef > 0 ? sqrt(sumDiff / sumRef) : 0.0, differ, n);
}
- (void)setPrefillDense:(Q4DenseAffine *)dense experts:(Q4DenseExperts *)experts {
    _prefillDense = dense;
    _prefillDenseExperts = dense ? experts : nil; /* experts run only on chunks that take the dense projections */
    _p1Gemm = dense ? [[Q4P1Gemm alloc] initWithDevice:_device] : nil;
    /* The DeltaNet z product of long chunks runs on the CPU unless M1MOE_STREAM_CPU_Z=0. The CPU reads the expanded
     * weights in place, so the dense scratch has to be shared storage. */
    _cpuZ = dense && q4_decoder_stream_cpu_z_enabled() ? [[M1CpuAssist alloc] initWithDevice:_device label:@"stream-z"] : nil;
    dense.hostReadable = _cpuZ != nil;
}
- (void)prefetchCommittedRoutes {
    if (!_cache || _options.forceExactSplit || !_trace.committed || !_trace.verdicts) return;
    for (unsigned l=0; l<_layerCount; ++l) {
        const moe_split_verdict *v = _trace.verdicts+l*_tileLimit+_trace.tokenCount-1;
        for (unsigned k=0; k<Q4_ROUTER_K; ++k)
            _causalKeys[l*Q4_ROUTER_K+k] = (q4_bitcache_key){_cacheSlots[l],v->ids[k]};
    }
    _causalValid = YES;
    [self enqueueCausalPrediction];
}
- (BOOL)rollbackTile:(NSError **)error {
    if (![self drainPendingRestore:error]) return NO;
    step_encode_timing timing = [self beginEncodeTiming];
    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    if (![_txn rollback:cb error:error]) return NO;
    const uint64_t before = _profile.command_buffers;
    const BOOL ok = [self finishCommand:cb snapshot:NULL deferred:nil timing:timing error:error];
    _profile.rollback_buffers += _profile.command_buffers-before;
    return ok;
}
- (BOOL)tile:(const uint32_t *)ids count:(uint32_t)n logits:(float *)logits greedy:(uint32_t *)greedy
    verifying:(uint32_t *)targets replay:(BOOL)replay forceExact:(BOOL)forceExact error:(NSError **)error {
    if (![self drainPendingRestore:error]) return NO;
    _trace.verdicts = NULL; _trace.committed = NO;
    if (![self cacheHealthy:error]) return NO;
    /* Safe point for pressure adaptation: every command buffer of the previous tile has completed and its
     * cache command is released, and nothing of this tile has touched the cache yet. */
    if (_pressure && [_pressure poll]) _activeSlots = _pressure.activeSlots;
    forceExact |= _options.forceExactSplit;
    Q4EdgeChunk *chunk = [_edges beginChunkWithTokenIDs:ids count:n validMask:NULL
                                           deferredRows:_options.deferredEngram error:error];
    if (!chunk) return NO; /* Engram I/O starts before any encoder. */
    const BOOL previousBatch = q4_affine_set_batch_enabled(_options.batchedAffine);
    /* Only the resident target owns this opt-in approximation. MTP and split
     * recovery use the same layer encoders but retain their existing projections. */
    const BOOL previousDense = q4_affine_set_dense_mma_enabled(_options.denseMMA && n >= 4 && n <= 8);
    // A verified row can become recurrent state even after a partial accept.
    // Use the same reduction order as the one-token target on both commit
    // paths. Ordinary prompt tiles still use the fast prefill kernels.
    const BOOL ordered = (targets || replay) && _options.expertMode == Q4DecoderExpertSplitExact &&
                         _options.batchedAffine && _b1Affine;
    const q4_affine_b1_scope b1 = {_b1Affine, _profileEnabled ? &_profile.b1_affine_dispatches : NULL};
    const q4_affine_b1_scope *previousB1 = q4_affine_set_b1_scope((n == 1 || ordered) && _b1Affine ? &b1 : NULL);
    const hc_b1_fusion_scope fusion = {
        .pipeline={_b1HC[HC_B1_DOWN_INJECT_RANK],_b1HC[HC_B1_UP_MIX],_b1HC[HC_B1_COMBINE_NORM]},
        .dispatches=_profileEnabled ? _profile.b1_hc_fusion_dispatches : NULL};
    const hc_b1_fusion_scope *previousHC = hc_set_b1_fusion_scope(
        (n == 1 && _options.b1HCFusions) || ordered ? &fusion : NULL);
    @try {
        const BOOL recoveringMode = _options.expertMode == Q4DecoderExpertSplitExact || _options.heavyExact;
        const BOOL transaction = targets || (recoveringMode && !forceExact && _cursor);
        id<MTLBuffer> taps = _taps.enabled ? tap_prepare(&_taps,_device,targets != NULL,_tileLimit,_edges.hiddenSize) : nil;
        if (_taps.enabled && !taps) return reject(error,@"Could not allocate DFlash2 attention reads");
        tile_result result = {0};
        BOOL guarded = NO;
        if (![self runTile:chunk taps:taps logits:logits != NULL greedy:greedy != NULL verify:targets != NULL
               transaction:transaction recovery:forceExact result:&result guarded:&guarded error:error]) return NO;
        const BOOL heavyReplay = guarded && _options.heavyExact;
        if (guarded) {
            if (_profileEnabled) ++_profile.split_replays;
            if (_profileEnabled && heavyReplay) ++_profile.heavy_replay_tiles;
            if (![_edges finishChunk:chunk success:NO error:error]) return NO;
            chunk = nil;
            if (transaction) {
                if (![self rollbackTile:error]) return NO;
            } else if (![_layers resetWithCapacity:_capacity tileLimit:_tileLimit error:error]) return NO;
            const uint64_t joining = [self profileClock];
            const int status = q4_bitcache_wait_io_idle(_cache);
            if (joining) _profile.cache_join_ns += [self profileClock]-joining;
            if (status) return cache_error(error,@"Draining low reads for exact recovery",status);
            chunk = [_edges beginChunkWithTokenIDs:ids count:n validMask:NULL
                                      deferredRows:_options.deferredEngram error:error];
            if (!chunk) return NO;
            result = (tile_result){0}; guarded = NO;
            /* runTile rebuilds the frame after rollback; keep the same HC
             * scope for the replay, but distinguish the second dispatch dose. */
            const BOOL countHCReplay = heavyReplay && n == 1 && _options.b1HCFusions && _profileEnabled;
            uint64_t hcBefore[HC_B1_FUSION_COUNT];
            if (countHCReplay) memcpy(hcBefore,_profile.b1_hc_fusion_dispatches,sizeof hcBefore);
            if (![self runTile:chunk taps:taps logits:logits != NULL greedy:greedy != NULL verify:targets != NULL
                   transaction:transaction recovery:YES result:&result guarded:&guarded error:error]) return NO;
            if (guarded) return reject(error,@"Exact split recovery still needs replay");
            if (countHCReplay)
                for (unsigned i=0; i<HC_B1_FUSION_COUNT; ++i)
                    _profile.b1_hc_heavy_replay_dispatches[i] += _profile.b1_hc_fusion_dispatches[i]-hcBefore[i];
        } else if (_cache && _profileEnabled && !forceExact) ++_profile.fast_split_tiles;
        if (targets) {
            memcpy(targets,result.decisions.contents,n*sizeof(*targets));
            if (!_options.prefixCommit) memcpy(_ids,ids,n*sizeof(*ids));
            _pendingHeavyReplay = heavyReplay;
            _pending = chunk;
        } else {
            if (transaction && ![_txn commit:error]) return NO;
            if (![_edges finishChunk:chunk success:YES error:error]) return NO;
        }
        chunk = nil;
        if (logits) {
            id<MTLBuffer> output = targets ? result.verificationLogits : result.output.logits;
            memcpy(logits,output.contents,(size_t)(targets ? n : 1)*_edges.vocabSize*sizeof(float));
        }
        if (greedy) memcpy(greedy,result.output.greedy.contents,sizeof *greedy);
        _lastBuffer = _residual[result.residual]; _lastTileCount = n;
        if (taps) tap_record(&_taps,targets != NULL,_cursor,n);
        if (_cache) {
            _trace.firstToken = _cursor; _trace.tokenCount = n; ++_trace.ordinal;
            _trace.verdicts = _verdictBuffer.contents; _trace.committed = targets == NULL;
            if (_trace.committed) [self prefetchCommittedRoutes];
        }
        if (_profileEnabled) { ++_profile.tiles; ++_profile.tile_rows[n]; }
        return YES;
    } @finally {
        q4_affine_set_batch_enabled(previousBatch);
        q4_affine_set_dense_mma_enabled(previousDense);
        q4_affine_set_b1_scope(previousB1);
        hc_set_b1_fusion_scope(previousHC);
        if (chunk) [_edges finishChunk:chunk success:NO error:NULL];
    }
}
typedef struct {
    uint32_t expertCount, pieceCount, totalAssignments, denseCount;
    uint8_t expert[StreamPrefillMaxExperts];
    bool dense[StreamPrefillMaxExperts];
    q4_bitcache_key keys[StreamPrefillMaxExperts];
    bool promote[StreamPrefillMaxExperts];
    uint32_t assignStart[StreamPrefillMaxExperts], assignCount[StreamPrefillMaxExperts];
} stream_batch_plan;

typedef struct {
    uint32_t expert, freq;
} stream_expert_freq;

static int compare_stream_freq(const void *a, const void *b) {
    const stream_expert_freq *x = a, *y = b;
    if (x->freq != y->freq) return x->freq < y->freq ? 1 : -1;
    return x->expert < y->expert ? -1 : (x->expert > y->expert ? 1 : 0);
}

enum { StreamCpuMaxExperts = 10 };
typedef struct {
    uint32_t count;
    struct { uint32_t expert, first, rows; } pieces[StreamCpuMaxExperts];
} stream_cpu_plan;

static NSUInteger align256(NSUInteger x) { return (x + 255u) & ~(NSUInteger)255u; }

/* Starts reading every expert of one layer into the cache, pinned, ahead of the layer's first batch. The reads
 * run behind every demand read, take only free or cold idle slots, and start only if `reserve` more slots remain
 * free or evictable for demand requests. NULL when the cache cannot take the layer on those terms right now; the
 * layer then loads through its batches as usual. */
static q4_bitcache_command *stream_issue_ahead(q4_bitcache *cache, uint32_t cacheLayer, size_t reserve,
                                               q4_decoder_profile *profile) {
    q4_bitcache_key keys[ExpertCount];
    for (uint32_t e = 0; e < ExpertCount; ++e) keys[e] = (q4_bitcache_key){cacheLayer, e};
    q4_bitcache_command *cmd = NULL;
    if (q4_bitcache_begin(cache, &cmd) || !cmd) return NULL;
    if (q4_bitcache_enqueue_ahead(cmd, keys, ExpertCount, reserve)) {
        q4_bitcache_release(cmd);
        return NULL;
    }
    if (profile) {
        ++profile->stream_ahead_layers;
        profile->stream_ahead_reads += q4_bitcache_get_stats(cmd).queued;
    }
    return cmd;
}

static void stream_release_ahead(q4_bitcache_command *cmd, uint32_t cacheLayer, const bool *keep) {
    if (!cmd) return;
    q4_bitcache_key keys[ExpertCount];
    for (uint32_t e = 0; e < ExpertCount; ++e) keys[e] = (q4_bitcache_key){cacheLayer, e};
    q4_bitcache_release_ahead(cmd, keys, keep, ExpertCount);
}

static uint32_t stream_plan_keys(const void *plan, uint32_t batch, const q4_bitcache_key **keys) {
    const stream_batch_plan *bp = (const stream_batch_plan *)plan + batch;
    *keys = bp->keys;
    return bp->expertCount;
}

/* Selective read-ahead windows: issued like a whole-layer read-ahead, and counted with its reads. */
typedef struct {
    q4_bitcache *cache;
    q4_decoder_profile *profile;
} stream_selective_issuer;

static q4_bitcache_command *stream_selective_issue(void *ctx, const q4_bitcache_key *keys, size_t count,
                                                   size_t reserve) {
    const stream_selective_issuer *issuer = ctx;
    q4_bitcache_command *cmd = NULL;
    if (q4_bitcache_begin(issuer->cache, &cmd) || !cmd) return NULL;
    if (q4_bitcache_enqueue_ahead(cmd, keys, count, reserve)) {
        q4_bitcache_release(cmd);
        return NULL;
    }
    if (issuer->profile) issuer->profile->stream_ahead_reads += q4_bitcache_get_stats(cmd).queued;
    return cmd;
}

/* Unpins one window once its layer's batches have retired, demoting what the layer does not keep; without
 * `keep` (an abandoned chunk), only releases it. */
typedef struct {
    uint32_t cacheLayer;
    const bool *keep;
} stream_selective_unpin;

static void stream_selective_drop(void *ctx, q4_bitcache_command *cmd) {
    const stream_selective_unpin *unpin = ctx;
    if (unpin && unpin->keep) stream_release_ahead(cmd, unpin->cacheLayer, unpin->keep);
    else q4_bitcache_release(cmd);
}

- (BOOL)appendStreaming:(const uint32_t *)ids count:(uint32_t)n logits:(float *)logits
                 greedy:(uint32_t *)greedy error:(NSError **)error {
    if (![self drainPendingRestore:error]) return NO;
    _trace.verdicts = NULL; _trace.committed = NO;
    if (![self cacheHealthy:error]) return NO;
    const uint32_t vocab = _edges.vocabSize;
    for (uint32_t i = 0; i < n; ++i) {
        if (ids[i] >= vocab)
            return reject(error, [NSString stringWithFormat:@"Token %u outside vocabulary", ids[i]]);
    }
    if (_options.wholePrefetch) {
        q4_bitcache_prefetch_begin_forward(_cache);
        const int st = q4_bitcache_wait_io_idle(_cache);
        if (st) return cache_error(error, @"Draining background prefetch before streaming prefill", st);
    }
    const uint32_t hidden = _edges.hiddenSize;
    const float eps = _edges.rmsEpsilon;
    const uint32_t macroMax = q4_stream_prefill_limit(_taps.enabled, _options.streamBase && _prefillDense != nil);
    const BOOL previousBatch = q4_affine_set_batch_enabled(_options.batchedAffine);
    const BOOL previousDense = q4_affine_set_dense_mma_enabled(NO);
    const q4_affine_b1_scope *previousB1 = q4_affine_set_b1_scope(NULL);
    const hc_b1_fusion_scope *previousHC = hc_set_b1_fusion_scope(NULL);
    __strong NSError *chunkError = nil;
    BOOL streamOK = YES;
    @try {
        for (uint32_t chunkStart = 0; chunkStart < n && streamOK;) {
            @autoreleasepool {
                if (_pressure && [_pressure poll]) _activeSlots = _pressure.activeSlots;
                const uint32_t M = MIN(macroMax, n - chunkStart);
                const BOOL lastChunk = (chunkStart + M == n);
                const uint32_t chunkCursor = _cursor;
                const uint32_t capture = _session && !_sessionValid ? _sessionLength - chunkCursor : 0;
                const uint32_t *chunkIDs = ids + chunkStart;
                /* The shape and arithmetic of the shared rows must not depend on
                 * the edited suffix. A restored suffix uses the same policy. */
                const uint32_t boundary = _taps.enabled ? self.streamPrefixBoundary : 0;
                const BOOL replay = boundary && chunkCursor == boundary && _sessionValid;
                const uint32_t head = boundary > chunkCursor && boundary - chunkCursor < M
                    ? boundary - chunkCursor : 0;
                const uint32_t width = head ? head : replay ? (boundary - 1) % macroMax + 1 : M;
                Q4DenseAffine *wide = width >= (uint32_t)StreamPrefillDenseMinTokens ? _prefillDense : nil;
                Q4DenseExperts *wideExperts = wide ? _prefillDenseExperts : nil;
                /* The shared expert on the CPU (M1MOE_STREAM_CPU_SHARED=0 keeps it on the GPU): its input, decoded
                 * weights and output are then host-visible. */
                const char *cpuSharedEnv = getenv("M1MOE_STREAM_CPU_SHARED");
                const BOOL cpuSharedWanted = wide && _p1Gemm && width >= (uint32_t)StreamPrefillCpuSharedMinTokens &&
                                             !(cpuSharedEnv && !strcmp(cpuSharedEnv, "0"));
                const MTLResourceOptions hostVisible = cpuSharedWanted ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
                [wide invalidate]; /* nothing from an earlier chunk, committed or dropped, is assumed present */
                const uint32_t B = MIN((uint32_t)(wide ? StreamPrefillDenseSubTile : StreamPrefillSubTile), M);
                const q4_layer_model *m0 = [_layers modelAtLayer:0];
                if (!m0) { streamOK = reject(&chunkError, @"Decoder layer 0 unavailable"); continue; }
                const moe_shape moeShape = moe_get_shape(m0->moe);
                const uint32_t Amax = MIN((uint32_t)StreamPrefillMaxAssign, M * Q4_ROUTER_K);
                /* Batch rows: padding dense pieces adds at most a quarter. */
                const uint32_t Astore = wideExperts ? (uint32_t)q4_dense_storage_rows(Amax) : Amax;
                const uint32_t maxTiles = (Amax + MOE_GROUP_TILE_TOKENS - 1) / MOE_GROUP_TILE_TOKENS +
                                          StreamPrefillMaxExperts + 1;

                /* Transient macro-chunk buffers (released immediately at end of autoreleasepool). */
                const NSUInteger hRowBytes = (NSUInteger)Q4_HC_STREAMS * hidden * sizeof(float);
                id<MTLBuffer> hStream = [_device newBufferWithLength:(NSUInteger)M * hRowBytes options:MTLResourceStorageModePrivate];
                id<MTLBuffer> mlpIn = [_device newBufferWithLength:(NSUInteger)M * hidden * sizeof(float) options:hostVisible];
                id<MTLBuffer> moeOut = [_device newBufferWithLength:(NSUInteger)M * hidden * sizeof(float) options:MTLResourceStorageModePrivate];
                id<MTLBuffer> mlpInject = [_device newBufferWithLength:(NSUInteger)M * Q4_HC_STREAMS * sizeof(float) options:MTLResourceStorageModePrivate];
                id<MTLBuffer> topkStream = [_device newBufferWithLength:(NSUInteger)M * sizeof(q4_router_topk) options:MTLResourceStorageModeShared];
                id<MTLBuffer> tokenIDsBuf = [_device newBufferWithBytes:chunkIDs length:(NSUInteger)M * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> actCompact = [_device newBufferWithLength:(NSUInteger)Astore * moeShape.intermediate * sizeof(float) options:MTLResourceStorageModePrivate];
                id<MTLBuffer> downCompact = [_device newBufferWithLength:(NSUInteger)Astore * hidden * sizeof(float) options:MTLResourceStorageModePrivate];
                if (!hStream || !mlpIn || !moeOut || !mlpInject || !topkStream || !tokenIDsBuf ||
                    !actCompact || !downCompact) {
                    streamOK = reject(&chunkError, @"Could not allocate streaming prefill macro buffers");
                    continue;
                }
                /* The dense experts' scratch is sized for the chunk's largest batch now. Growing it batch by batch keeps
                 * every superseded buffer alive until this pool drains. */
                if (wideExperts && ![wideExperts reserve:moeShape assignments:Astore]) {
                    streamOK = reject(&chunkError, @"Could not allocate dense expert scratch");
                    continue;
                }

                /* Sub-tile Phase 1 scratch (sized to B <= 32, shared across all layers). */
                const hc_tile maxSubTile = {B, hidden, eps};
                /* Dense Phase 1 mixes take G tokens at a time (every other stage stays sub-tiled at B). */
                uint32_t G = B;
                if (wide && _p1Gemm) {
                    G = (uint32_t)MIN((long)M, ((long)StreamPrefillDenseMixGroup + B - 1) / B * B);
                }
                const hc_tile groupTile = {G, hidden, eps};
                BOOL layerDense[Q4_DECODER_LAYERS] = {NO}, layerMoeDense[Q4_DECODER_LAYERS] = {NO};
                BOOL anyDense = NO;
                NSUInteger hcScratchBytes = 0, hcWeightBytes = 0, moeDenseWeightBytes = 0;
                NSUInteger moeScratchBytes = 0;
                NSUInteger deltaScratchBytes = 0;
                NSUInteger zWidth = 0; /* widest DeltaNet z projection that the CPU can compute for this chunk */
                BOOL anyMoeDense = NO;
                NSUInteger cpuScratchFloats = 0;
                Q4SparseAttention *firstSparse = nil;
                for (unsigned l = 0; l < _layerCount; ++l) {
                    const q4_layer_model *ml = [_layers modelAtLayer:l];
                    if (!ml) continue;
                    layerDense[l] = wide && _p1Gemm &&
                        hc_dense_mix_supported(ml->hc, groupTile, &ml->attn_mix) &&
                        hc_dense_mix_supported(ml->hc, groupTile, &ml->mlp_mix);
                    anyDense = anyDense || layerDense[l];
                    layerMoeDense[l] = layerDense[l] && moe_dense_shared_supported(ml->moe);
                    if (layerMoeDense[l]) {
                        anyMoeDense = YES;
                        const size_t sf = moe_cpu_shared_scratch_floats(moe_get_shape(ml->moe).shared_intermediate);
                        if (sf > cpuScratchFloats) cpuScratchFloats = sf;
                    }
                    const NSUInteger hcAttn = layerDense[l] ? hc_dense_mix_workspace_bytes(groupTile, ml->attn_mix.rank)
                                                            : hc_mix_workspace_bytes(maxSubTile, ml->attn_mix.rank);
                    const NSUInteger hcMlp = layerDense[l] ? hc_dense_mix_workspace_bytes(groupTile, ml->mlp_mix.rank)
                                                           : hc_mix_workspace_bytes(maxSubTile, ml->mlp_mix.rank);
                    if (hcAttn > hcScratchBytes) hcScratchBytes = hcAttn;
                    if (hcMlp > hcScratchBytes) hcScratchBytes = hcMlp;
                    if (layerDense[l]) {
                        const NSUInteger wa = hc_dense_mix_weight_bytes(hidden, ml->attn_mix.rank);
                        const NSUInteger wm = hc_dense_mix_weight_bytes(hidden, ml->mlp_mix.rank);
                        if (wa > hcWeightBytes) hcWeightBytes = wa;
                        if (wm > hcWeightBytes) hcWeightBytes = wm;
                    }
                    const NSUInteger ms = layerMoeDense[l] ? moe_dense_shared_workspace_bytes(ml->moe, G)
                                                           : moe_stream_router_shared_workspace_bytes(ml->moe, B);
                    if (ms > moeScratchBytes) moeScratchBytes = ms;
                    if (layerMoeDense[l]) {
                        const NSUInteger wb = moe_dense_shared_weight_bytes(ml->moe);
                        if (wb > moeDenseWeightBytes) moeDenseWeightBytes = wb;
                    }
                    if (ml->delta) {
                        const NSUInteger ds = [ml->delta workspaceBytesForTokens:B];
                        if (ds > deltaScratchBytes) deltaScratchBytes = ds;
                        if ([ml->delta wideProjectsZ] && ml->delta_weights->z.view.rows > zWidth)
                            zWidth = ml->delta_weights->z.view.rows;
                    }
                    if (ml->sparse && !firstSparse) firstSparse = ml->sparse;
                }
                const BOOL anyCpuShared = cpuSharedWanted && anyMoeDense;
                if (anyCpuShared && !_cpuAssist) _cpuAssist = [[M1CpuAssist alloc] initWithDevice:_device label:@"m1moe shared expert"];
                const uint32_t pre = anyDense ? G : B;
                id<MTLBuffer> preMixed = [_device newBufferWithLength:(NSUInteger)pre * hidden * sizeof(float) options:MTLResourceStorageModePrivate];
                id<MTLBuffer> preBlock = [_device newBufferWithLength:(NSUInteger)pre * hidden * sizeof(float) options:MTLResourceStorageModePrivate];
                id<MTLBuffer> preInject = [_device newBufferWithLength:(NSUInteger)pre * Q4_HC_STREAMS * sizeof(float) options:MTLResourceStorageModePrivate];
                id<MTLBuffer> preHCWork = hcScratchBytes ? [_device newBufferWithLength:hcScratchBytes options:MTLResourceStorageModePrivate] : nil;
                /* Decoded FP32 mix weights of one layer, attention mix then MLP mix, shared by every token group. */
                id<MTLBuffer> preHCWeights = hcWeightBytes
                    ? [_device newBufferWithLength:2 * hcWeightBytes options:MTLResourceStorageModePrivate] : nil;
                id<MTLBuffer> preMoEWork = moeScratchBytes ? [_device newBufferWithLength:moeScratchBytes options:MTLResourceStorageModePrivate] : nil;
                id<MTLBuffer> preDeltaWork = deltaScratchBytes ? [_device newBufferWithLength:deltaScratchBytes options:MTLResourceStorageModePrivate] : nil;
                Q4SparseAttentionScratch *preSparseScratch = firstSparse
                    ? q4_sparse_attn_scratch_create(firstSparse, chunkCursor + M, B, &chunkError) : nil;
                if (firstSparse && !preSparseScratch) { streamOK = NO; continue; }
                id<MTLBuffer> preMoEWeights = moeDenseWeightBytes
                    ? [_device newBufferWithLength:moeDenseWeightBytes options:anyCpuShared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate] : nil;
                id<MTLBuffer> sharedOut = anyCpuShared
                    ? [_device newBufferWithLength:(NSUInteger)M * hidden * sizeof(float) options:MTLResourceStorageModeShared] : nil;
                id<MTLBuffer> sharedGate = anyCpuShared
                    ? [_device newBufferWithLength:(NSUInteger)M * sizeof(float) options:MTLResourceStorageModeShared] : nil;
                /* DeltaNet z on the CPU (every wide DeltaNet layer of the chunk): a layer's attention mixes are written
                 * for all token groups first, into shared storage the CPU reads, then the layer's z products run there
                 * while the GPU goes on with the rest of the layer. The groups are single tiles, one CPU job each. */
                const BOOL cpuZChunk = _cpuZ && wide && zWidth && width >= (uint32_t)Q4_DECODER_STREAM_CPU_Z_MIN_TOKENS &&
                                       G == B && (head + B - 1) / B + (M - head + B - 1) / B <= StreamPrefillCpuZMaxTiles;
                /* Captured layers write the mix straight into the tap slice. Share that same slice with
                 * the z worker, which reads it after the group's command buffer completes. */
                id<MTLBuffer> streamTaps = _taps.enabled
                    ? [_device newBufferWithLength:Q4_DFLASH2_TAP_COUNT * tap_stride(M, hidden)
                                           options:cpuZChunk ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate]
                    : nil;
                id<MTLBuffer> attnAll = cpuZChunk ? [_device newBufferWithLength:(NSUInteger)M * hidden * sizeof(float)
                                                                         options:MTLResourceStorageModeShared] : nil;
                id<MTLBuffer> injAll = cpuZChunk ? [_device newBufferWithLength:(NSUInteger)M * Q4_HC_STREAMS * sizeof(float)
                                                                        options:MTLResourceStorageModePrivate] : nil;
                id<MTLBuffer> zAll = cpuZChunk ? [_device newBufferWithLength:(NSUInteger)M * zWidth * sizeof(float)
                                                                      options:MTLResourceStorageModeShared] : nil;
                if (!preMixed || !preBlock || !preInject || !preHCWork || !preMoEWork || (hcWeightBytes && !preHCWeights) ||
                    (moeDenseWeightBytes && !preMoEWeights) || (deltaScratchBytes && !preDeltaWork) ||
                    (_taps.enabled && !streamTaps) ||
                    (cpuZChunk && !(attnAll && injAll && zAll)) ||
                    (anyCpuShared && (!sharedOut || !sharedGate || !_cpuAssist))) {
                    streamOK = reject(&chunkError, @"Could not allocate streaming prefill Phase 1 scratch");
                    continue;
                }

                /* Double-buffered Phase 3 batch metadata buffers. */
                const NSUInteger offAssignTok = 0;
                const NSUInteger offAssignWt = align256(offAssignTok + (NSUInteger)Astore * sizeof(uint32_t));
                const NSUInteger offTiles = align256(offAssignWt + (NSUInteger)Astore * sizeof(float));
                const NSUInteger offTouchedTok = align256(offTiles + (NSUInteger)maxTiles * sizeof(moe_batch_tile));
                const NSUInteger offTokOff = align256(offTouchedTok + (NSUInteger)Amax * sizeof(uint32_t));
                const NSUInteger offTokAssign = align256(offTokOff + (NSUInteger)(Amax + 1) * sizeof(uint32_t));
                const NSUInteger metaBytes = align256(offTokAssign + (NSUInteger)Astore * sizeof(uint32_t));
                id<MTLBuffer> metaBuf[2] = {
                    [_device newBufferWithLength:metaBytes options:MTLResourceStorageModeShared],
                    [_device newBufferWithLength:metaBytes options:MTLResourceStorageModeShared],
                };
                if (!metaBuf[0] || !metaBuf[1]) {
                    streamOK = reject(&chunkError, @"Could not allocate streaming prefill batch metadata");
                    continue;
                }

                const size_t totalRoutes = (size_t)M * Q4_ROUTER_K;
                const size_t maxBatches = (size_t)ExpertCount * (head ? 2 : 1) + totalRoutes / Amax + 2;
                float *cpuScratch = anyCpuShared ? malloc(cpuScratchFloats * sizeof(float)) : NULL;
                const BOOL routeCPU = !head && !replay && _options.streamBase && anyCpuShared && wideExperts &&
                    q4_stream_cpu_routed(_device, M, _options.wholeExpertLRU);
                const size_t routeFloats = routeCPU ? moe_cpu_routed_floats(M, hidden, moeShape.intermediate) : 0;
                float *routeWork = routeFloats ? malloc(routeFloats * sizeof(float)) : NULL;
                __block _Atomic uint32_t cpuOverflow = UINT32_MAX;
                uint64_t cpuTicket = 0; /* the previous layer's shared-expert job: its inputs are overwritten by this layer */
                /* Profiling: per layer, the job's run time, its start delay and its end, and the last batch of the layer. */
                uint64_t cpuBusyNs[Q4_DECODER_LAYERS] = {0}, cpuStartNs[Q4_DECODER_LAYERS] = {0}, cpuEndNs[Q4_DECODER_LAYERS] = {0};
                __strong id<MTLCommandBuffer> combineCB[Q4_DECODER_LAYERS] = {nil};
                /* M1MOE_STREAM_CPU_SHARED_CHECK: compare each layer's CPU shared expert with the GPU's, on this data. */
                id<MTLBuffer> checkOut = nil, checkTopk = nil;
                if (anyCpuShared && getenv("M1MOE_STREAM_CPU_SHARED_CHECK")) {
                    checkOut = [_device newBufferWithLength:(NSUInteger)M * hidden * sizeof(float) options:MTLResourceStorageModeShared];
                    checkTopk = [_device newBufferWithLength:(NSUInteger)M * sizeof(q4_router_topk) options:MTLResourceStorageModeShared];
                }
                const BOOL cpuCheck = checkOut && checkTopk;
                double checkMaxRel = 0, checkSumRel = 0;
                unsigned checkLayers = 0;
                uint32_t *csrTok = malloc(totalRoutes * sizeof(uint32_t));
                float *csrWt = malloc(totalRoutes * sizeof(float));
                stream_batch_plan *batches = malloc(maxBatches * sizeof(stream_batch_plan));
                int32_t *tokToU = malloc((size_t)M * sizeof(int32_t));
                uint32_t *tokDeg = malloc((size_t)Amax * sizeof(uint32_t));
                uint32_t *tokWrite = malloc((size_t)Amax * sizeof(uint32_t));
                if (!csrTok || !csrWt || !batches || !tokToU || !tokDeg || !tokWrite || (anyCpuShared && !cpuScratch) ||
                    (routeFloats && !routeWork)) {
                    free(routeWork);
                    free(csrTok); free(csrWt); free(batches); free(tokToU); free(tokDeg); free(tokWrite); free(cpuScratch);
                    streamOK = reject(&chunkError, @"Could not allocate streaming prefill CPU route buffers");
                    continue;
                }
                for (uint32_t t = 0; t < M; ++t) tokToU[t] = -1;

                unsigned tapSlot = 0;
                BOOL chunkOK = YES;
                if (_profileEnabled) ++_profile.exact_recovery_tiles;
                /* A command belongs to one layer until its last batch hands it to drainTail. */
                q4_bitcache_command *aheadCmd[Q4_DECODER_LAYERS] = {0};
                q4_decoder_profile *const profile = _profileEnabled ? &_profile : NULL;
                const size_t aheadReserve = (size_t)2 * StreamPrefillMaxExperts;
                const size_t aheadPinned = (size_t)_pinLayerCount * ExpertCount;
                BOOL readAhead = wideExperts && _cache && M >= (uint32_t)StreamPrefillReadAheadMinTokens &&
                                 _activeSlots >= aheadPinned + (size_t)4 * ExpertCount &&
                                 (!_pressure || ((_options.streamBase || _options.streamWindow || _options.pressureGrow) &&
                                                 [_pressure allowsReadAhead]));
                /* A chunk too short for whole-layer read-ahead reads each layer's later batches ahead instead: exactly
                 * the experts they name, into free or cold slots only, so retained hot experts stay and a full cache
                 * leaves the batches to read on demand as before. Windows are released with the layer's tail. */
                const BOOL selective = _options.selectivePrefill && _options.wholeExpertLRU && _cache && !readAhead &&
                                       M < (uint32_t)StreamPrefillReadAheadMinTokens;
                stream_selective sel = {0};
                stream_selective_issuer selIssuer = {_cache, profile};
                /* Waits for a submitted batch, releases its pins and books its GPU time.
                 * Returns an error text, or nil when the batch completed. */
                NSString *(^retireBatch)(id<MTLCommandBuffer>, q4_bitcache_command *) =
                ^NSString *(id<MTLCommandBuffer> doneCB, q4_bitcache_command *doneCmd) {
                    const uint64_t w0 = [self profileClock];
                    [doneCB waitUntilCompleted];
                    if (doneCmd) {
                        q4_bitcache_wait_retired(doneCmd);
                        q4_bitcache_release(doneCmd);
                    }
                    if (_profileEnabled) {
                        ++_profile.command_buffers;
                        ++_profile.exact_recovery_buffers;
                        ++_profile.gpu_host_waits;
                        _profile.gpu_host_wait_ns += [self profileClock] - w0;
                        if (doneCB.status == MTLCommandBufferStatusCompleted) {
                            const uint64_t g0 = _profile.gpu_elapsed_ns;
                            [self collectGPU:doneCB ranges:0];
                            _profile.stream_phase3_gpu_ns += _profile.gpu_elapsed_ns - g0;
                        }
                    }
                    if (doneCB.status != MTLCommandBufferStatusCompleted)
                        return doneCB.error.localizedDescription ?: @"Streaming MoE batch failed";
                    /* Safe to read now: the batch has completed, so its dense kernels have written the flag. Every batch
                     * of a chunk is retired, the last through drainTail, before the head that produces its logits is
                     * encoded, so no token comes out of a chunk that rounded a value outside the FP16 range. */
                    uint32_t overflowLayer;
                    overflowLayer = atomic_load_explicit(&cpuOverflow, memory_order_relaxed);
                    if (overflowLayer != UINT32_MAX)
                        return [NSString stringWithFormat:@"CPU expert input outside the FP16 range of 65,504 at layer %u", overflowLayer];
                    if ([wideExperts overflowedAtLayer:&overflowLayer])
                        return [NSString stringWithFormat:@"Dense expert value outside the FP16 range of 65,504 at layer %u",
                                                          overflowLayer];
                    return nil;
                };
                /* The last batch of a layer retires only once the next layer's Phase 1 is encoded, so that encode overlaps the
                 * batch's GPU time. The tail holds the batch, the layer's read-ahead pin and the experts read-ahead keeps. */
                __block id<MTLCommandBuffer> tailCB = nil;
                __block q4_bitcache_command *tailCmd = NULL, *tailAhead = NULL;
                __block uint32_t tailLayer = 0;
                __block uint64_t tailHostNs = 0;
                /* Phase 1 command buffers of the current layer that were committed ahead of its last one. */
                id<MTLCommandBuffer> zPending[StreamPrefillCpuZMaxTiles];
                unsigned zPendingN = 0;
                bool tailKeepStorage[ExpertCount];
                bool *const tailKeep = tailKeepStorage;
                __block stream_selective tailSel = {0};
                NSString *(^drainTail)(void) = ^NSString *{
                    if (!tailCB && !tailAhead && !tailSel.windows) return nil;
                    const uint64_t t0 = [self profileClock];
                    NSString *err = tailCB ? retireBatch(tailCB, tailCmd) : nil;
                    tailCB = nil;
                    tailCmd = NULL;
                    if (tailAhead) {
                        stream_release_ahead(tailAhead, tailLayer, tailKeep);
                        tailAhead = NULL;
                    }
                    /* Every batch of the layer has retired: its windows' pins are the last on their keys. */
                    stream_selective_unpin unpin = {tailLayer, tailKeep};
                    stream_selective_release(&tailSel, stream_selective_drop, &unpin);
                    if (t0) {
                        const uint64_t spent = [self profileClock] - t0;
                        tailHostNs += spent;
                        _profile.stream_batch_host_ns += spent;
                    }
                    return err;
                };
                @try {
                    if (readAhead) {
                        q4_bitcache_cool_idle(_cache);
                        aheadCmd[0] = stream_issue_ahead(_cache, _cacheSlots[0], aheadReserve, profile);
                    }
                    /* Engram rows of every sub-tile are planned and read while the first layers run, not when the layer
                     * that needs them is encoded. */
                    [_edges stageTilesForTokenIDs:chunkIDs count:M tile:B];
                    for (unsigned layer = 0; layer < _layerCount; ++layer) {
                        const q4_layer_model *model = [_layers modelAtLayer:layer];
                        if (!model) { chunkOK = reject(&chunkError, @"Decoder layer unavailable"); break; }
                        q4_layer_frame frame = {0};
                        if (![_layers prepareFrame:&frame layer:layer tokens:1 capacity:_capacity error:&chunkError]) {
                            chunkOK = NO; break;
                        }
                        const BOOL captureTap = streamTaps != nil && tapSlot < Q4_DFLASH2_TAP_COUNT &&
                                                layer == tap_layers[tapSlot];
                        const NSUInteger tapLayerOffset = captureTap ? (NSUInteger)tapSlot * tap_stride(M, hidden) : 0;
                        if (captureTap) ++tapSlot;

                        /* ---------- Phase 1: Attention + HC Mix + Router + Shared Expert (sub-tiled at B) ---------- */
                        const uint64_t p1Start = [self profileClock];
                        uint64_t p1GPU = _profile.gpu_elapsed_ns;
                        step_encode_timing p1Timing = [self beginEncodeTiming];
                        const BOOL cpuShared = anyCpuShared && layerMoeDense[layer];
                        id<MTLCommandBuffer> cb1 = [_queue commandBuffer];
                        if (!cb1) { chunkOK = reject(&chunkError, @"Could not create Phase 1 command buffer"); break; }
                        if (cpuTicket) [_cpuAssist encodeJoin:cpuTicket inCommandBuffer:cb1];
                        id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
                        if (!enc1) { chunkOK = reject(&chunkError, @"Could not create Phase 1 compute encoder"); break; }
                        if (cpuShared) {
                            /* The routed experts accumulate onto moeOut; the CPU's shared expert is added at the combine. */
                            if (!moe_encode_zero_f32(model->moe, enc1, moeOut, 0, (NSUInteger)M * hidden)) {
                                [enc1 endEncoding]; chunkOK = reject(&chunkError, @"Streaming Phase 1 output clear"); break;
                            }
                        }


                        if (layer == 0) {
                            if (![_edges encodeEmbeddings:enc1 tokenIDs:tokenIDsBuf count:M output:whole(hStream) error:&chunkError]) {
                                [enc1 endEncoding]; chunkOK = NO; break;
                            }
                            [enc1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }

                        id<MTLBuffer> pleWork = nil;
                        const BOOL denseMix = layerDense[layer];
                        const BOOL moeDense = layerMoeDense[layer];
                        const uint32_t GG = denseMix ? G : B;
                        /* A layer whose z product runs on the CPU walks the token groups twice. The first pass writes the
                         * attention mixes (and expands the weights, in the first group) and starts one CPU job per group
                         * as soon as that group's mix has run; the second pass does the rest of the layer, and each
                         * group waits for its own job just before the first kernel that reads z. */
                        const BOOL cpuZ = cpuZChunk && model->delta && [model->delta wideProjectsZ] &&
                                          (_options.streamBase || !captureTap) && GG == B;
                        const hc_slice attnLayer = captureTap ? (hc_slice){streamTaps, tapLayerOffset}
                                                              : whole(cpuZ ? attnAll : preMixed);
                        const NSUInteger layerZ = cpuZ ? model->delta_weights->z.view.rows : 0;
                        M1CpuAssist *const zAssist = _cpuZ;
                        uint64_t zTickets[StreamPrefillCpuZMaxTiles] = {0};
                        /* Restart the projection grid at the system boundary. MPS
                         * can change its reduction order with the row count. */
                        const uint32_t prefixGroups = (head + GG - 1) / GG;
                        const uint32_t groups = prefixGroups + (M - head + GG - 1) / GG;
                        for (uint32_t step = 0; step < groups * (cpuZ ? 2u : 1u); ++step) {
                            const uint32_t pass = step / groups, group = step % groups;
                            const uint32_t g0 = group < prefixGroups ? group * GG : head + (group - prefixGroups) * GG;
                            const uint32_t g = MIN(GG, (group < prefixGroups ? head : M) - g0);
                            const hc_tile subGroup = {g, hidden, eps};
                            const hc_slice gSlice = {hStream, (NSUInteger)g0 * hRowBytes};
                            if (model->ple && pass == 0) {
                                for (uint32_t s = g0; s < g0 + g; s += B) {
                                    const uint32_t b = MIN(B, g0 + g - s);
                                    const hc_slice hSlice = {hStream, (NSUInteger)s * hRowBytes};
                                    Q4EdgeChunk *pleChunk = [_edges beginChunkWithTokenIDs:chunkIDs + s count:b validMask:NULL
                                                                              deferredRows:NO error:&chunkError];
                                    if (!pleChunk) { [enc1 endEncoding]; chunkOK = NO; break; }
                                    BOOL pleOK = [_edges markExternalIngressForChunk:pleChunk error:&chunkError] &&
                                                 [self waitForPLE:pleChunk error:&chunkError];
                                    if (pleOK) {
                                        const NSUInteger pleBytes = [_edges pleWorkspaceBytesForChunk:pleChunk layer:layer];
                                        if (!pleBytes || (pleWork.length < pleBytes &&
                                            !(pleWork = [_device newBufferWithLength:pleBytes options:MTLResourceStorageModePrivate]))) {
                                            pleOK = reject(&chunkError, @"Could not allocate streaming PLE workspace");
                                        }
                                    }
                                    if (pleOK) {
                                        pleOK = [_edges encodePLE:enc1 chunk:pleChunk layer:layer hidden:hSlice
                                                           output:hSlice workspace:whole(pleWork) error:&chunkError];
                                        if (pleOK && capture > s && capture <= s + b)
                                            pleOK = [_edges captureSessionCheckpointForChunk:pleChunk layer:layer
                                                keep:capture - s encoder:enc1 buffer:_session offset:_sessionAt[_layerCount]
                                                error:&chunkError];
                                    }
                                    if (pleOK) pleOK = [_edges finishChunk:pleChunk success:YES error:&chunkError];
                                    else [_edges finishChunk:pleChunk success:NO error:NULL];
                                    if (!pleOK) { [enc1 endEncoding]; chunkOK = NO; break; }
                                }
                                if (!chunkOK) break;
                            }

                            hc_slice attnGroup = attnLayer;
                            if (captureTap || cpuZ) attnGroup.offset += (NSUInteger)g0 * hidden * sizeof(float);
                            const hc_slice injGroup = cpuZ ? (hc_slice){injAll, (NSUInteger)g0 * Q4_HC_STREAMS * sizeof(float)}
                                                           : whole(preInject);
                            const hc_slice attnMixWeights = whole(preHCWeights);
                            const hc_slice mlpMixWeights = {preHCWeights, hcWeightBytes};
                            if (pass == 0) {
                                if (cpuZ && g0 == 0) {
                                    /* The CPU reads the z weights, so they are expanded first and alone. */
                                    [enc1 endEncoding];
                                    if (![model->delta encodeWideExpand:cb1 dense:wide weights:model->delta_weights zOnly:YES]) {
                                        chunkOK = reject(&chunkError, @"Streaming Phase 1 DeltaNet z weight expansion"); break;
                                    }
                                    enc1 = [cb1 computeCommandEncoder];
                                    if (!enc1) { chunkOK = reject(&chunkError, @"Could not create Phase 1 compute encoder"); break; }
                                }
                                if (denseMix && g0 == 0 &&
                                    !(hc_encode_mix_dense_decode(model->hc, enc1, subGroup, &model->attn_mix, attnMixWeights) &&
                                      hc_encode_mix_dense_decode(model->hc, enc1, subGroup, &model->mlp_mix, mlpMixWeights))) {
                                    [enc1 endEncoding]; chunkOK = reject(&chunkError, @"Streaming Phase 1 HC mix weight decode"); break;
                                }
                                const BOOL attnMixOK = denseMix
                                    ? hc_encode_mix_dense(model->hc, &enc1, subGroup, &model->attn_mix, gSlice, attnGroup,
                                                          injGroup, whole(preHCWork), attnMixWeights, NO,
                                                          [_p1Gemm blockForCommandBuffer:cb1])
                                    : hc_encode_mix(model->hc, enc1, subGroup, &model->attn_mix, gSlice, attnGroup,
                                                    injGroup, whole(preHCWork));
                                if (!attnMixOK) {
                                    [enc1 endEncoding]; chunkOK = reject(&chunkError, @"Streaming Phase 1 attention HC mix"); break;
                                }
                            }
                            if (cpuZ && pass == 0) {
                                [enc1 endEncoding];
                                id<MTLBuffer> zWeights = nil;
                                NSUInteger zWeightsOffset = 0;
                                uint32_t zRows = 0, zCols = 0;
                                if (![wide slot:model->delta.wideZSlot buffer:&zWeights offset:&zWeightsOffset
                                           rows:&zRows columns:&zCols] || zRows != layerZ || zCols != hidden) {
                                    chunkOK = reject(&chunkError, @"Streaming Phase 1 DeltaNet z weights are not readable by the CPU");
                                    break;
                                }
                                zTickets[group] = m1_cpu_z_submit(zAssist, cb1, attnGroup.buffer, attnGroup.offset,
                                                                   zWeights, zWeightsOffset, zAll,
                                                                   (NSUInteger)g0 * layerZ * sizeof(float), g, zRows, zCols,
                                                                   &_cpuZBusyNs);
                                /* The trigger is the last command of its buffer and the buffer is committed at once: a signal in
                                 * the middle of a buffer reaches the CPU late, one at the end of a buffer does not. */
                                [cb1 commit];
                                zPending[zPendingN++] = cb1;
                                cb1 = [_queue commandBuffer];
                                if (!cb1) { chunkOK = reject(&chunkError, @"Could not create Phase 1 command buffer"); break; }
                                /* The other weights expand after the last group's job is started, so the jobs do not wait for them. */
                                if (g0 + g == M && ![model->delta encodeWideExpand:cb1 dense:wide weights:model->delta_weights zOnly:NO]) {
                                    chunkOK = reject(&chunkError, @"Streaming Phase 1 DeltaNet weight expansion"); break;
                                }
                                enc1 = [cb1 computeCommandEncoder];
                                if (!enc1) { chunkOK = reject(&chunkError, @"Could not create Phase 1 compute encoder"); break; }
                                continue;
                            }
                            for (uint32_t s = g0; s < g0 + g; s += B) {
                                const uint32_t b = MIN(B, g0 + g - s);
                                const NSUInteger rel = (NSUInteger)(s - g0) * hidden * sizeof(float);
                                const hc_slice attnRead = {attnGroup.buffer, attnGroup.offset + rel};
                                const uint32_t keep = capture > s && capture <= s + b ? capture - s : 0;
                                if (model->delta) {
                                    BOOL deltaOK;
                                    if (keep) q4_deltanet_set_session_capture(_session, _sessionAt[layer], keep);
                                    if (wide) {
                                        [enc1 endEncoding];
                                        if (cpuZ) {
                                            const uint64_t ticket = zTickets[group];
                                            deltaOK = [model->delta encodeWide:cb1 dense:wide weights:model->delta_weights
                                                                         input:attnRead.buffer inputOffset:attnRead.offset
                                                                        output:preBlock outputOffset:rel
                                                                         state:frame.delta_state workspace:preDeltaWork tokens:b
                                                                     externalZ:zAll zOffset:(NSUInteger)s * layerZ * sizeof(float)
                                                                    beforeNorm:^(id<MTLCommandBuffer> c) {
                                                                        [zAssist encodeJoin:ticket inCommandBuffer:c];
                                                                    }];
                                        } else {
                                            deltaOK = [model->delta encodeWide:cb1 dense:wide weights:model->delta_weights
                                                                         input:attnRead.buffer inputOffset:attnRead.offset
                                                                        output:preBlock outputOffset:rel
                                                                         state:frame.delta_state workspace:preDeltaWork tokens:b];
                                        }
                                        enc1 = [cb1 computeCommandEncoder];
                                    } else {
                                        deltaOK = [model->delta encode:enc1 weights:model->delta_weights
                                                                 input:attnRead.buffer inputOffset:attnRead.offset
                                                                output:preBlock outputOffset:rel
                                                                 state:frame.delta_state workspace:preDeltaWork
                                                             prefixLog:nil prefixOffset:0 tokens:b];
                                    }
                                    if (keep) q4_deltanet_set_session_capture(nil, 0, 0);
                                    if (!deltaOK) {
                                        [enc1 endEncoding]; chunkOK = reject(&chunkError, @"Streaming Phase 1 DeltaNet"); break;
                                    }
                                } else {
                                    BOOL sparseOK;
                                    if (keep) q4_sparse_attn_set_session_capture(_session, _sessionAt[layer], keep);
                                    if (wide) {
                                        [enc1 endEncoding];
                                        sparseOK = q4_sparse_attn_encode_wide(model->sparse, frame.sparse_cache, preSparseScratch, wide,
                                                                              cb1, chunkCursor + s, b,
                                                                              attnRead.buffer, attnRead.offset,
                                                                              preBlock, rel, &chunkError);
                                        enc1 = [cb1 computeCommandEncoder];
                                    } else {
                                        [enc1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                        sparseOK = q4_sparse_attn_encode_with_scratch(model->sparse, frame.sparse_cache, preSparseScratch,
                                                                                      cb1, enc1, chunkCursor + s, b,
                                                                                      attnRead.buffer, attnRead.offset,
                                                                                      preBlock, rel, &chunkError);
                                    }
                                    if (keep) q4_sparse_attn_set_session_capture(nil, 0, 0);
                                    if (!sparseOK) {
                                        [enc1 endEncoding]; chunkOK = NO; break;
                                    }
                                    [enc1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                }
                            }
                            if (!chunkOK) break;

                            const hc_slice mlpInSlice = {mlpIn, (NSUInteger)g0 * hidden * sizeof(float)};
                            const hc_slice mlpInjSlice = {mlpInject, (NSUInteger)g0 * Q4_HC_STREAMS * sizeof(float)};
                            const BOOL normReady = hc_encode_combine_norm(model->hc, enc1, subGroup, gSlice, whole(preBlock),
                                injGroup, gSlice, &model->mlp_mix, whole(preHCWork));
                            if (!normReady && !hc_encode_combine(model->hc, enc1, subGroup, gSlice, whole(preBlock),
                                                                 injGroup, gSlice)) {
                                [enc1 endEncoding]; chunkOK = reject(&chunkError, @"Streaming Phase 1 attention combine"); break;
                            }
                            BOOL mlpMixOK;
                            if (denseMix) {
                                mlpMixOK = hc_encode_mix_dense(model->hc, &enc1, subGroup, &model->mlp_mix, gSlice,
                                                               mlpInSlice, mlpInjSlice, whole(preHCWork), mlpMixWeights, normReady,
                                                               [_p1Gemm blockForCommandBuffer:cb1]);
                            } else if (normReady) {
                                mlpMixOK = hc_encode_mix_from_norm(model->hc, enc1, subGroup, &model->mlp_mix, gSlice,
                                                                   mlpInSlice, mlpInjSlice, whole(preHCWork));
                            } else {
                                mlpMixOK = hc_encode_mix(model->hc, enc1, subGroup, &model->mlp_mix, gSlice,
                                                         mlpInSlice, mlpInjSlice, whole(preHCWork));
                            }
                            if (!mlpMixOK) {
                                [enc1 endEncoding]; chunkOK = reject(&chunkError, @"Streaming Phase 1 MLP HC mix"); break;
                            }
                            if (moeDense) {
                                if (g0 == 0) {
                                    Q4HCMetal *hcGPU = model->hc;
                                    moe_decode_block decode = ^BOOL(id<MTLComputeCommandEncoder> e, id<MTLBuffer> w,
                                                                    q4_affine_view v, id<MTLBuffer> out, NSUInteger off) {
                                        return hc_encode_decode_f32(hcGPU, e, w, v, out, off);
                                    };
                                    if (!moe_encode_shared_decode(model->moe, enc1, model->moe_resident,
                                                                         preMoEWeights, 0, decode)) {
                                        [enc1 endEncoding]; chunkOK = reject(&chunkError, @"Streaming Phase 1 router weight decode"); break;
                                    }
                                    [enc1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                }
                                if (cpuShared) {
                                    if (!moe_encode_router_prefill_dense(model->moe, enc1, model->moe_resident,
                                                                         mlpIn, (NSUInteger)g0 * hidden * sizeof(float),
                                                                         preMoEWork, 0,
                                                                         topkStream, (NSUInteger)g0 * sizeof(q4_router_topk),
                                                                         sharedGate, (NSUInteger)g0 * sizeof(float), g)) {
                                        [enc1 endEncoding]; chunkOK = reject(&chunkError, @"Streaming Phase 1 dense router MoE"); break;
                                    }
                                } else if (!moe_encode_router_and_shared_prefill_dense(model->moe, &enc1, model->moe_resident,
                                                                                mlpIn, (NSUInteger)g0 * hidden * sizeof(float),
                                                                                preMoEWeights, 0, preMoEWork, 0,
                                                                                topkStream, (NSUInteger)g0 * sizeof(q4_router_topk),
                                                                                moeOut, (NSUInteger)g0 * hidden * sizeof(float), g,
                                                                                [_p1Gemm moeBlockForCommandBuffer:cb1])) {
                                    [enc1 endEncoding]; chunkOK = reject(&chunkError, @"Streaming Phase 1 dense router/shared MoE"); break;
                                }
                            } else {
                                for (uint32_t s = g0; s < g0 + g; s += B) {
                                    const uint32_t b = MIN(B, g0 + g - s);
                                    if (!moe_encode_router_and_shared_prefill(model->moe, enc1, model->moe_resident,
                                                                              mlpIn, (NSUInteger)s * hidden * sizeof(float),
                                                                              preMoEWork, 0,
                                                                              topkStream, (NSUInteger)s * sizeof(q4_router_topk),
                                                                              moeOut, (NSUInteger)s * hidden * sizeof(float), b)) {
                                        [enc1 endEncoding]; chunkOK = reject(&chunkError, @"Streaming Phase 1 router/shared MoE"); break;
                                    }
                                }
                            }
                            if (!chunkOK) break;
                        }
                        pleWork = nil;
                        if (!chunkOK) break;
                        [enc1 endEncoding];
                        /* Phase 1 is committed before the tail batch is retired: the queue starts it the moment the batch
                         * ends, so the GPU does not wait for the host to wake, release the batch and commit. */
                        [cb1 commit];
                        {
                            NSString *tailErr = drainTail();
                            if (tailErr) {
                                [_cpuZ drain]; /* a job still waiting for a signal would keep this buffer waiting for its ticket */
                                [cb1 waitUntilCompleted]; chunkOK = reject(&chunkError, tailErr); break;
                            }
                            p1GPU = _profile.gpu_elapsed_ns;
                        }
                        /* If both layers did not fit while the tail was pinned, try again with its
                         * cold slots back. The current layer's projections are already on the GPU. */
                        if (readAhead && _pressure && ![_pressure allowsReadAhead]) readAhead = NO;
                        if (_options.streamBase && readAhead && layer && !aheadCmd[layer] && layer + 1 < _layerCount)
                            aheadCmd[layer] = stream_issue_ahead(_cache, _cacheSlots[layer], aheadReserve, profile);
                        /* Only run ahead of a fully pinned layer. Queue in consumption order,
                         * leaving two demand batches free. The last layer only needs the final
                         * token's routes, so never issue a whole-layer read for it. */
                        if (readAhead && aheadCmd[layer] && _options.streamWindow) {
                            const unsigned end = MIN(layer + _options.streamWindow, _layerCount - 1);
                            for (unsigned next = layer + 1; next < end; ++next) {
                                if (aheadCmd[next]) continue;
                                if (_pressure && ![_pressure allowsReadAhead]) { readAhead = NO; break; }
                                aheadCmd[next] = stream_issue_ahead(_cache, _cacheSlots[next], aheadReserve, profile);
                                if (!aheadCmd[next]) {
                                    if (profile) ++profile->stream_early_refused;
                                    break;
                                }
                                if (profile) {
                                    ++profile->stream_early_layers;
                                    profile->stream_early_reads += q4_bitcache_get_stats(aheadCmd[next]).queued;
                                }
                            }
                        }
                        if (![self finishRecoveryCommand:cb1 snapshot:NULL timing:p1Timing error:&chunkError]) {
                            chunkOK = NO; break;
                        }
                        /* The GPU tail has retired and Phase 1 joined its CPU worker. Release
                         * future reads before shrinking, never a pin still owned by the GPU. */
                        if (_pressure && (!readAhead || ![_pressure allowsReadAhead])) {
                            readAhead = NO;
                            for (unsigned next = layer; next < _layerCount; ++next) {
                                if (aheadCmd[next]) q4_bitcache_release(aheadCmd[next]);
                                aheadCmd[next] = NULL;
                            }
                            if (layer && [_pressure poll]) _activeSlots = _pressure.activeSlots;
                        }
                        /* The buffers ahead of the last one completed before it did. */
                        for (unsigned zi = 0; zi < zPendingN && chunkOK; ++zi) {
                            id<MTLCommandBuffer> zc = zPending[zi];
                            zPending[zi] = nil;
                            if (zc.status != MTLCommandBufferStatusCompleted) {
                                chunkOK = reject(&chunkError, zc.error.localizedDescription ?: @"Streaming Phase 1 command buffer failed");
                            } else if (_profileEnabled) {
                                ++_profile.command_buffers;
                                [self collectGPU:zc ranges:0];
                            }
                        }
                        zPendingN = 0;
                        if (!chunkOK) break;
                        if (cpuZ && cpu_z_check_enabled()) {
                            cpu_z_check(_device, _queue, wide, model->delta.wideZSlot, layer, attnLayer, zAll, M, B, hidden, layerZ);
                        }
                        if (cpuZ) {
                            const uint64_t busy = atomic_exchange_explicit(&_cpuZBusyNs, 0, memory_order_relaxed);
                            if (_profileEnabled) {
                                _profile.stream_cpu_z_busy_ns += busy;
                                ++_profile.stream_cpu_z_layers;
                            }
                        }
                        if (cpuShared) {
                            /* Weights and input are final: the shared expert runs while the routed experts do. */
                            const float *sharedWeights = preMoEWeights.contents;
                            const moe_cpu_shared_job job = {
                                .input = mlpIn.contents, .gate_up = sharedWeights,
                                .down = sharedWeights + moe_dense_shared_down_offset(model->moe) / sizeof(float),
                                .gate = sharedGate.contents, .output = sharedOut.contents, .scratch = cpuScratch,
                                .tokens = M, .hidden = hidden, .shared = moe_get_shape(model->moe).shared_intermediate,
                            };
                            const uint64_t submitNs = [self profileClock];
                            uint64_t *busyNs = &cpuBusyNs[layer], *startNs = &cpuStartNs[layer], *endNs = &cpuEndNs[layer];
                            cpuTicket = [_cpuAssist submit:^{
                                const uint64_t t0 = submitNs ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
                                /* Keep Accelerate's block grid identical to replay. A
                                 * one-row SGEMM tail uses a different reduction. */
                                moe_cpu_shared_job rows = job;
                                if (head) {
                                    rows.tokens = head;
                                    moe_cpu_shared_expert(&rows);
                                    rows.input += (size_t)head * rows.hidden;
                                    rows.gate += head;
                                    rows.output += (size_t)head * rows.hidden;
                                    rows.tokens = job.tokens - head;
                                }
                                moe_cpu_shared_expert(&rows);
                                if (submitNs) {
                                    const uint64_t t1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                                    *startNs = t0 - submitNs; *busyNs = t1 - t0; *endNs = t1;
                                }
                            }];
                            if (cpuCheck) {
                                id<MTLCommandBuffer> refCB = [_queue commandBuffer];
                                id<MTLComputeCommandEncoder> refEnc = [refCB computeCommandEncoder];
                                BOOL refOK = refCB && refEnc;
                                for (uint32_t g0 = 0; refOK && g0 < M; g0 += G) {
                                    const uint32_t g = MIN(G, M - g0);
                                    refOK = moe_encode_router_and_shared_prefill_dense(model->moe, &refEnc, model->moe_resident,
                                                mlpIn, (NSUInteger)g0 * hidden * sizeof(float), preMoEWeights, 0, preMoEWork, 0,
                                                checkTopk, (NSUInteger)g0 * sizeof(q4_router_topk),
                                                checkOut, (NSUInteger)g0 * hidden * sizeof(float), g,
                                                [_p1Gemm moeBlockForCommandBuffer:refCB]);
                                }
                                if (!refOK) { [refEnc endEncoding]; chunkOK = reject(&chunkError, @"CPU shared expert check encode"); break; }
                                [refEnc endEncoding];
                                [refCB commit];
                                [refCB waitUntilCompleted];
                                [_cpuAssist drain];
                                const float *cpuOut = sharedOut.contents, *gpuOut = checkOut.contents;
                                double maxDiff = 0, maxRef = 0, sumDiff = 0, sumRef = 0;
                                for (size_t i = 0; i < (size_t)M * hidden; ++i) {
                                    const double diff = (double)cpuOut[i] - gpuOut[i];
                                    maxDiff = fmax(maxDiff, fabs(diff)); maxRef = fmax(maxRef, fabs((double)gpuOut[i]));
                                    sumDiff += diff * diff; sumRef += (double)gpuOut[i] * gpuOut[i];
                                }
                                const double maxRel = maxRef > 0 ? maxDiff / maxRef : 0, rmsRel = sumRef > 0 ? sqrt(sumDiff / sumRef) : 0;
                                fprintf(stderr, "cpu shared expert vs gpu, layer %u, %u rows: max_rel=%.3e rms_rel=%.3e\n",
                                        (unsigned)layer, M, maxRel, rmsRel);
                                checkMaxRel = fmax(checkMaxRel, maxRel); checkSumRel += rmsRel; ++checkLayers;
                            }
                        }
                        const uint64_t p2Start = [self profileClock];
                        if (_profileEnabled) {
                            ++_profile.exact_recovery_layer_steps;
                            _profile.stream_phase1_gpu_ns += _profile.gpu_elapsed_ns - p1GPU;
                            _profile.stream_phase1_host_ns += p2Start - p1Start - tailHostNs;
                            tailHostNs = 0;
                        }

                        /* ---------- Phase 2: CPU Route Grouping + Hot-Expert Promotion ---------- */
                        const q4_router_topk *routes = topkStream.contents;
                        uint32_t freq[ExpertCount] = {0};
                        uint32_t prefixFreq[ExpertCount] = {0};
                        for (uint32_t t = 0; t < M; ++t) {
                            for (uint32_t k = 0; k < Q4_ROUTER_K; ++k) {
                                const uint32_t e = routes[t].ids[k];
                                if (e >= ExpertCount) {
                                    chunkOK = reject(&chunkError, @"Streaming router produced out-of-range expert ID");
                                    break;
                                }
                                ++freq[e];
                                if (t < head) ++prefixFreq[e];
                            }
                            if (!chunkOK) break;
                        }
                        if (!chunkOK) break;
                        uint8_t *prior = _sessionRoutes ? (uint8_t *)_sessionRoutes.mutableBytes + layer * ExpertCount : NULL;
                        if (capture && head && prior) {
                            for (uint32_t e = 0; e < ExpertCount; ++e)
                                prior[e] = (uint8_t)MIN(prefixFreq[e], (uint32_t)StreamPrefillPrefixDenseMinTokens);
                        }

                        uint32_t csrOff[ExpertCount + 1];
                        uint32_t csrPos[ExpertCount];
                        csrOff[0] = 0;
                        for (uint32_t e = 0; e < ExpertCount; ++e) {
                            csrPos[e] = csrOff[e];
                            csrOff[e + 1] = csrOff[e] + freq[e];
                        }
                        for (uint32_t t = 0; t < M; ++t) {
                            for (uint32_t k = 0; k < Q4_ROUTER_K; ++k) {
                                const uint32_t e = routes[t].ids[k];
                                const uint32_t dst = csrPos[e]++;
                                csrTok[dst] = t;
                                csrWt[dst] = routes[t].weights[k];
                            }
                        }

                        const uint32_t layerSlot = _cacheSlots[layer];
                        const uint32_t layerPool = q4_bitcache_layer_pool(_cache, layerSlot);
                        size_t pinnedLayersInPool = 0;
                        for (uint32_t pl = 0; pl < _pinLayerCount; ++pl)
                            if (q4_bitcache_layer_pool(_cache, _cacheSlots[_pinFirstLayer + pl]) == layerPool) ++pinnedLayersInPool;
                        const size_t pinnedByUser = pinnedLayersInPool * ExpertCount;
                        const size_t poolActive = q4_bitcache_active_slots_for_layer(_cache, layerSlot);
                        const size_t availSlots = poolActive > pinnedByUser ? poolActive - pinnedByUser : 0;
                        uint32_t maxG = (uint32_t)MIN((size_t)StreamPrefillMaxExperts, availSlots / 2);
                        const BOOL doubleBuffer = maxG >= 1;
                        if (!doubleBuffer) maxG = 1;

                        /* Mark top K_keep highest-frequency experts per layer to keep in LRU, reserving
                         * double-buffered working slots so earlier layers' promoted experts are never evicted. */
                        bool keepExpert[ExpertCount] = {0};
                        stream_expert_freq activeFreq[ExpertCount];
                        uint32_t activeCount = 0;
                        for (uint32_t e = 0; e < ExpertCount; ++e) {
                            if (freq[e]) activeFreq[activeCount++] = (stream_expert_freq){e, freq[e]};
                        }
                        const size_t workSlots = doubleBuffer ? (size_t)2 * maxG : (size_t)maxG;
                        /* Leave room for one full layer after the previous layer retires. Otherwise
                         * the last few layers lose read-ahead entirely as hot slots accumulate. */
                        const size_t reserve = _options.streamBase && readAhead && availSlots >= 4 * ExpertCount ? ExpertCount : workSlots;
                        const size_t keepBudget = availSlots > reserve ? availSlots - reserve : availSlots;
                        const uint32_t poolLayers = q4_bitcache_pool_layers_for_layer(_cache, layerSlot);
                        const size_t kKeep = poolLayers ? keepBudget / poolLayers : 0;
                        if (kKeep >= activeCount) {
                        } else if (kKeep > 0) {
                            qsort(activeFreq, activeCount, sizeof(stream_expert_freq), compare_stream_freq);
                            for (size_t i = 0; i < kKeep; ++i) keepExpert[activeFreq[i].expert] = true;
                        }

                        /* Only the last residual leaves a streaming chunk. Attention and the router
                         * still see every row. Keep the original piece size and row order for each
                         * contributing expert so its dense/tiled arithmetic stays the same. */
                        const BOOL finalLayer = _options.streamBase && wideExperts && layer + 1 == _layerCount;
                        bool contributes[ExpertCount] = {false};
                        if (finalLayer) {
                            for (uint32_t k = 0; k < Q4_ROUTER_K; ++k)
                                contributes[routes[M - 1].ids[k]] = true;
                        }
                        bool onCPU[ExpertCount] = {false};
#if defined(__aarch64__)
                        /* Select by frequency, never by which reads happened to finish first. The CPU
                         * takes up to a quarter of the eight routes per row, leaving at least one GPU
                         * batch to join it. Only ordinary FP16-metadata, exact 2+2 splits qualify. */
                        const q4bp_geometry *geom = q4_bitcache_layer_geometry(_cache, layerSlot);
                        if (routeWork && cpuShared && !finalLayer && availSlots >= 4 * ExpertCount &&
                            geom->lo_bits == 2 && geom->group == 64 && geom->inter == moeShape.shared_intermediate) {
                            if (!kKeep || kKeep >= activeCount)
                                qsort(activeFreq, activeCount, sizeof(stream_expert_freq), compare_stream_freq);
                            stream_cpu_plan plan = {0};
                            q4_bitcache_key keys[StreamCpuMaxExperts];
                            uint32_t rows = 0;
                            for (uint32_t i = 0; i + 1 < activeCount && i < StreamCpuMaxExperts; ++i) {
                                const uint32_t e = activeFreq[i].expert;
                                if (freq[e] < 384 || rows + freq[e] > 2 * M) break;
                                rows += freq[e];
                                keys[i] = (q4_bitcache_key){layerSlot, e};
                                plan.pieces[i].expert = e;
                                plan.pieces[i].first = csrOff[e];
                                plan.pieces[i].rows = freq[e];
                                ++plan.count;
                                onCPU[e] = true;
                            }
                            if (plan.count) {
                                q4_bitcache_command *pin = NULL;
                                int rc = q4_bitcache_begin(_cache, &pin);
                                if (!rc) rc = q4_bitcache_enqueue_exact(pin, keys, NULL, plan.count);
                                const uint64_t joining = [self profileClock];
                                if (!rc) rc = q4_bitcache_seal_enqueued(pin);
                                if (rc) {
                                    q4_bitcache_release(pin);
                                    chunkOK = cache_error(&chunkError, @"Pinning CPU routed experts", rc);
                                    break;
                                }
                                if (joining) {
                                    const uint64_t elapsed = [self profileClock] - joining;
                                    _profile.cache_join_ns += elapsed;
                                    _profile.stream_join_ns += elapsed;
                                    const q4_bitcache_stats st = q4_bitcache_get_stats(pin);
                                    _profile.exact_pread_calls += st.pread_calls;
                                    _profile.exact_ready_hits += st.ready_hits;
                                    _profile.exact_demand_fills += st.reads_completed;
                                    _profile.exact_pread_bytes += st.pread_bytes;
                                    _profile.exact_promoted += st.promoted;
                                }
                                const moe_split_buffers split = [self splitAtLayer:layer ready:q4_bitcache_ready_buffer(pin)];
                                const uint32_t *ready = (const uint32_t *)((const char *)split.ready.contents + split.ready_offset);
                                const uint8_t *hi = split.high.contents, *lo = split.low.contents;
                                /* The serial worker owns the shared output and scratch until this ticket.
                                 * The GPU join also precedes the next host rewrite of the route arrays. */
                                cpuTicket = [_cpuAssist submit:^{
                                    for (uint32_t i = 0; i < plan.count; ++i) {
                                        const uint32_t slot = ready[plan.pieces[i].expert], first = plan.pieces[i].first;
                                        if (!moe_cpu_routed_add(geom, hi + slot * geom->hi_stride, lo + slot * geom->lo_stride,
                                                               mlpIn.contents, sharedOut.contents, csrTok + first, csrWt + first,
                                                               plan.pieces[i].rows, routeWork, cpuScratch)) {
                                            atomic_store_explicit(&cpuOverflow, layer, memory_order_relaxed);
                                            break;
                                        }
                                    }
                                    q4_bitcache_release(pin);
                                }];
                            }
                        }
#endif
                        uint32_t numBatches = 0;
                        stream_batch_plan curBatch = {0};
                        for (uint32_t e = 0; e < ExpertCount; ++e) {
                            if (onCPU[e]) continue;
                            uint32_t rem = freq[e];
                            uint32_t off = csrOff[e];
                            if (finalLayer) {
                                if (!contributes[e]) continue;
                                const uint32_t skip = prefixFreq[e] + ((rem - prefixFreq[e] - 1) / Amax) * Amax;
                                off += skip;
                                rem -= skip;
                            }
                            while (rem > 0) {
                                /* Keep one precision for every expert already used by
                                 * the prefix. A suffix cannot retroactively promote it.
                                 * New experts use the ordinary whole-suffix threshold. */
                                const uint32_t count = replay && prior ? prior[e] : prefixFreq[e];
                                const uint32_t threshold = StreamPrefillDenseExpertMinTokens;
                                const BOOL densePiece = wideExperts && (count
                                    ? count >= StreamPrefillPrefixDenseMinTokens
                                    : (head || replay ? freq[e] : MIN(rem, Amax)) >= threshold);
                                uint32_t piece = rem;
                                const uint32_t end = csrOff[e] + prefixFreq[e];
                                if (rem > Amax && off < end && end - off < rem) piece = end - off;
                                /* Reserve a normal dense tile even for one restored
                                 * assignment. No padding row contributes to scatter. */
                                const uint32_t rows = densePiece ? MAX(piece, threshold) : piece;
                                if (curBatch.expertCount > 0 &&
                                    (curBatch.pieceCount >= maxG || curBatch.totalAssignments + rows > Amax ||
                                     (densePiece && curBatch.denseCount >= Q4_DENSE_BATCH_PIECES))) {
                                    batches[numBatches++] = curBatch;
                                    curBatch = (stream_batch_plan){0};
                                }
                                const uint32_t take = MIN(piece, Amax - curBatch.totalAssignments);
                                const uint32_t idx = curBatch.pieceCount++;
                                curBatch.expert[idx] = (uint8_t)e;
                                if (!idx || curBatch.expert[idx - 1] != e) {
                                    const uint32_t key = curBatch.expertCount++;
                                    curBatch.keys[key] = (q4_bitcache_key){_cacheSlots[layer], e};
                                    curBatch.promote[key] = keepExpert[e];
                                }
                                curBatch.assignStart[idx] = off;
                                curBatch.assignCount[idx] = take;
                                curBatch.dense[idx] = densePiece;
                                curBatch.totalAssignments += densePiece ? MAX(take, threshold) : take;
                                curBatch.denseCount += densePiece;
                                off += take;
                                rem -= take;
                                if (curBatch.totalAssignments == Amax || curBatch.pieceCount == maxG) {
                                    batches[numBatches++] = curBatch;
                                    curBatch = (stream_batch_plan){0};
                                }
                            }
                        }
                        if (curBatch.expertCount > 0) batches[numBatches++] = curBatch;

                        /* ---------- Phase 3: Double-Buffered Streaming MoE ---------- */
                        const uint64_t p3Start = [self profileClock];
                        _profile.stream_route_host_ns += p3Start - p2Start;
                        q4_bitcache_command *curCmd = NULL, *prevCmd = NULL, *olderCmd = NULL;
                        id<MTLCommandBuffer> prevCB = nil, olderCB = nil;
                        const BOOL aheadNext = readAhead && layer + 1 < _layerCount && !aheadCmd[layer + 1] &&
                            ((!_options.streamBase && !_options.streamWindow) || layer + 2 < _layerCount);
                        @try {
                            int status = q4_bitcache_begin(_cache, &curCmd);
                            if (!status) status = q4_bitcache_enqueue_exact(curCmd, batches[0].keys, batches[0].promote,
                                                                            batches[0].expertCount);
                            if (status) {
                                chunkOK = cache_error(&chunkError, @"Enqueuing streaming MoE batch 0", status);
                            }
                            /* When this layer is pinned, every batch already has a slot. Start
                             * the next layer's reads behind its reads, not behind its products. */
                            const BOOL covered = _options.streamBase && aheadCmd[layer] != NULL;
                            if (chunkOK && aheadNext && (covered || numBatches == 1) && (!_pressure || [_pressure allowsReadAhead]))
                                aheadCmd[layer + 1] = stream_issue_ahead(_cache, _cacheSlots[layer + 1], workSlots, profile);
                            /* Batch 0 is queued: read the later batches' experts behind it, while it reads and runs. */
                            const BOOL selLayer = selective && chunkOK && doubleBuffer && numBatches > 1;
                            if (selLayer) {
                                stream_selective_begin(&sel, numBatches, 1);
                                if (!_pressure || [_pressure allowsReadAhead])
                                    stream_selective_fill(&sel, batches, stream_plan_keys, stream_selective_issue,
                                                          &selIssuer, workSlots);
                            }
                            for (uint32_t bi = 0; chunkOK && bi < numBatches; ++bi) {
                                const stream_batch_plan *bp = &batches[bi];
                                const uint64_t joining = [self profileClock];
                                status = q4_bitcache_seal_enqueued(curCmd);
                                if (joining) {
                                    const uint64_t elapsed = [self profileClock] - joining;
                                    _profile.cache_join_ns += elapsed;
                                    _profile.stream_join_ns += elapsed;
                                    const q4_bitcache_stats st = q4_bitcache_get_stats(curCmd);
                                    _profile.exact_pread_calls += st.pread_calls;
                                    _profile.exact_ready_hits += st.ready_hits;
                                    _profile.exact_demand_fills += st.reads_completed;
                                    _profile.exact_pread_bytes += st.pread_bytes;
                                    _profile.exact_promoted += st.promoted;
                                }
                                if (status) {
                                    chunkOK = cache_error(&chunkError, @"Sealing streaming MoE batch", status);
                                    break;
                                }
                                /* Populate batch bi metadata in ping-pong shared buffer. */
                                const uint64_t encStart = [self profileClock];
                                id<MTLBuffer> mb = metaBuf[bi & 1];
                                uint8_t *mbase = mb.contents;
                                uint32_t *assignTok = (uint32_t *)(mbase + offAssignTok);
                                float *assignWt = (float *)(mbase + offAssignWt);
                                moe_batch_tile *tiles = (moe_batch_tile *)(mbase + offTiles);
                                uint32_t *touchedTok = (uint32_t *)(mbase + offTouchedTok);
                                uint32_t *tokOff = (uint32_t *)(mbase + offTokOff);
                                uint32_t *tokAssign = (uint32_t *)(mbase + offTokAssign);

                                uint32_t a = 0, tileCount = 0, touchedCount = 0, denseCount = 0;
                                /* Dense pieces take the first rows of the batch, small ones padded to a common size so they
                                 * run as batched products; the other experts follow as tiles. The padded rows read token 0
                                 * and carry weight 0; no token's assignment list names them. */
                                q4_dense_piece dense[Q4_DENSE_BATCH_PIECES], denseEncode[Q4_DENSE_BATCH_PIECES];
                                int32_t pieceOf[StreamPrefillMaxExperts];
                                uint32_t rowOf[StreamPrefillMaxExperts];
                                for (uint32_t ei = 0; ei < bp->pieceCount; ++ei) {
                                    const uint32_t cnt = bp->assignCount[ei];
                                    pieceOf[ei] = bp->dense[ei] ? (int32_t)denseCount : -1;
                                    if (bp->dense[ei]) {
                                        const uint32_t rows = MAX(cnt, (uint32_t)StreamPrefillDenseExpertMinTokens);
                                        dense[denseCount++] = (q4_dense_piece){bp->expert[ei], 0, rows, rows};
                                    }
                                }
                                a = (uint32_t)q4_dense_layout(dense, denseCount, denseEncode);
                                for (uint32_t ei = 0; ei < bp->pieceCount; ++ei) {
                                    const uint32_t e = bp->expert[ei];
                                    if (pieceOf[ei] >= 0) {
                                        const q4_dense_piece p = dense[pieceOf[ei]];
                                        for (uint32_t r = bp->assignCount[ei]; r < p.rows; ++r) {
                                            assignTok[p.first + r] = 0;
                                            assignWt[p.first + r] = 0.0f;
                                        }
                                    }
                                    const uint32_t start = bp->assignStart[ei];
                                    const uint32_t cnt = bp->assignCount[ei];
                                    const uint32_t firstA = pieceOf[ei] >= 0 ? dense[pieceOf[ei]].first : a;
                                    rowOf[ei] = firstA;
                                    for (uint32_t j = 0; j < cnt; ++j) {
                                        const uint32_t tok = csrTok[start + j];
                                        assignTok[firstA + j] = tok;
                                        assignWt[firstA + j] = csrWt[start + j];
                                        int32_t u = tokToU[tok];
                                        if (u < 0) {
                                            u = (int32_t)touchedCount++;
                                            tokToU[tok] = u;
                                            touchedTok[u] = tok;
                                            tokDeg[u] = 0;
                                        }
                                        ++tokDeg[u];
                                    }
                                    if (pieceOf[ei] >= 0) continue;
                                    for (uint32_t off = 0; off < cnt; off += MOE_GROUP_TILE_TOKENS) {
                                        const uint32_t tc = MIN((uint32_t)MOE_GROUP_TILE_TOKENS, cnt - off);
                                        tiles[tileCount++] = (moe_batch_tile){e, firstA + off, tc};
                                    }
                                    a += cnt;
                                }
                                uint32_t cursor = 0;
                                for (uint32_t u = 0; u < touchedCount; ++u) {
                                    tokOff[u] = cursor;
                                    tokWrite[u] = cursor;
                                    cursor += tokDeg[u];
                                }
                                tokOff[touchedCount] = cursor;
                                /* Each token's assignments in expert order, the order its results are summed in. */
                                for (uint32_t ei = 0; ei < bp->pieceCount; ++ei) {
                                    for (uint32_t j = 0; j < bp->assignCount[ei]; ++j) {
                                        const int32_t u = tokToU[csrTok[bp->assignStart[ei] + j]];
                                        tokAssign[tokWrite[u]++] = rowOf[ei] + j;
                                    }
                                }
                                for (uint32_t u = 0; u < touchedCount; ++u) tokToU[touchedTok[u]] = -1;

                                id<MTLCommandBuffer> cb = [_queue commandBuffer];
                                if (!cb) { chunkOK = reject(&chunkError, @"Could not create streaming MoE command buffer"); break; }
                                status = q4_bitcache_encode_wait(cb, curCmd);
                                if (status) { chunkOK = cache_error(&chunkError, @"Binding streaming MoE readiness", status); break; }
                                const moe_split_buffers split = [self splitAtLayer:layer ready:q4_bitcache_ready_buffer(curCmd)];
                                const moe_stream_batch sb = {
                                    .assign_tok = mb, .assign_wt = mb, .tiles = mb,
                                    .touched_tok = mb, .tok_off = mb, .tok_assign = mb,
                                    .assign_tok_offset = offAssignTok, .assign_wt_offset = offAssignWt,
                                    .tiles_offset = offTiles, .touched_tok_offset = offTouchedTok,
                                    .tok_off_offset = offTokOff, .tok_assign_offset = offTokAssign,
                                    .activated = actCompact, .down = downCompact,
                                    .assignments = a, .tile_count = tileCount,
                                    .touched_count = touchedCount, .macro_tokens = M,
                                };
                                if (denseCount &&
                                    ![wideExperts encodeRanges:denseEncode count:denseCount moe:model->moe split:&split
                                                         input:mlpIn inputOffset:0 batch:&sb layer:layer commandBuffer:cb]) {
                                    chunkOK = reject(&chunkError, @"Encoding streaming dense MoE experts");
                                    break;
                                }
                                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                if (!enc) { chunkOK = reject(&chunkError, @"Could not create streaming MoE compute encoder"); break; }
                                if (!moe_encode_stream_split_batch(model->moe, enc, &split, mlpIn, 0, moeOut, 0, &sb)) {
                                    [enc endEncoding];
                                    chunkOK = reject(&chunkError, @"Encoding streaming split MoE batch");
                                    break;
                                }
                                if (bi + 1 == numBatches) {
                                    if (cpuShared) combineCB[layer] = cb;
                                    if (cpuShared) {
                                        /* The combine adds the CPU's shared expert, so it waits for the job. */
                                        [enc endEncoding];
                                        [_cpuAssist encodeJoin:cpuTicket inCommandBuffer:cb];
                                        enc = [cb computeCommandEncoder];
                                        if (!enc) { chunkOK = reject(&chunkError, @"Could not create streaming combine encoder"); break; }
                                    } else {
                                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                    }
                                    const BOOL combined = cpuShared
                                        ? hc_encode_combine_add(model->hc, enc, (hc_tile){M, hidden, eps}, whole(hStream),
                                                                whole(moeOut), whole(sharedOut), whole(mlpInject), whole(hStream))
                                        : hc_encode_combine(model->hc, enc, (hc_tile){M, hidden, eps},
                                                            whole(hStream), whole(moeOut), whole(mlpInject), whole(hStream));
                                    if (!combined) {
                                        [enc endEncoding];
                                        chunkOK = reject(&chunkError, @"Encoding streaming MoE final HC combine");
                                        break;
                                    }
                                }
                                [enc endEncoding];
                                if (encStart) _profile.cpu_encode_ns += [self profileClock] - encStart;

                                status = q4_bitcache_submit(cb, curCmd, NULL);
                                if (status) { chunkOK = cache_error(&chunkError, @"Submitting streaming MoE batch", status); break; }
                                if (_profileEnabled) ++_profile.stream_prefill_batches;
                                /* The batch just queued runs behind its predecessor on the GPU. Only now wait for the
                                 * predecessor, so the GPU never idles while the CPU encodes the next batch. */
                                olderCB = prevCB;
                                olderCmd = prevCmd;
                                prevCB = cb;
                                prevCmd = curCmd;
                                curCmd = NULL;
                                if (olderCB) {
                                    NSString *err = retireBatch(olderCB, olderCmd);
                                    olderCB = nil;
                                    olderCmd = NULL;
                                    if (err) { chunkOK = reject(&chunkError, err); break; }
                                }
                                if (!doubleBuffer && bi + 1 < numBatches) {
                                    /* Single-buffered fallback when activeSlots < 2: retire before next enqueue. */
                                    NSString *err = retireBatch(prevCB, prevCmd);
                                    prevCB = nil;
                                    prevCmd = NULL;
                                    if (err) { chunkOK = reject(&chunkError, err); break; }
                                }
                                /* Overlap batch bi+1 SSD preads with batch bi GPU compute. */
                                if (bi + 1 < numBatches) {
                                    status = q4_bitcache_begin(_cache, &curCmd);
                                    if (!status) status = q4_bitcache_enqueue_exact(curCmd, batches[bi + 1].keys,
                                                                                    batches[bi + 1].promote,
                                                                                    batches[bi + 1].expertCount);
                                    if (status) {
                                        chunkOK = cache_error(&chunkError, @"Enqueuing next streaming MoE batch", status);
                                        break;
                                    }
                                    /* Every read of this layer is queued: the next layer's reads may follow them. */
                                    if (aheadNext && !covered && bi + 2 == numBatches && (!_pressure || [_pressure allowsReadAhead]))
                                        aheadCmd[layer + 1] = stream_issue_ahead(_cache, _cacheSlots[layer + 1], workSlots, profile);
                                    /* A retired batch may have freed slots: read further ahead from the first batch
                                     * not yet named, never one a demand request already holds. */
                                    if (selLayer) {
                                        stream_selective_advance(&sel, bi + 2);
                                        if (sel.next < sel.batches && (!_pressure || [_pressure allowsReadAhead]))
                                            stream_selective_fill(&sel, batches, stream_plan_keys, stream_selective_issue,
                                                                  &selIssuer, workSlots);
                                    }
                                }
                            }
                            /* The tail retires this batch after the next layer's Phase 1 is encoded. */
                            if (prevCB) {
                                tailCB = prevCB;
                                tailCmd = prevCmd;
                                prevCB = nil;
                                prevCmd = NULL;
                            }
                        } @finally {
                            if (olderCB) [olderCB waitUntilCompleted];
                            if (olderCmd) { q4_bitcache_wait_retired(olderCmd); q4_bitcache_release(olderCmd); }
                            if (prevCB) [prevCB waitUntilCompleted];
                            if (prevCmd) { q4_bitcache_wait_retired(prevCmd); q4_bitcache_release(prevCmd); }
                            q4_bitcache_release(curCmd);
                        }
                        if (aheadCmd[layer]) {
                            tailAhead = aheadCmd[layer];
                            tailLayer = _cacheSlots[layer];
                            memcpy(tailKeep, keepExpert, ExpertCount * sizeof(bool));
                            aheadCmd[layer] = NULL;
                        }
                        if (sel.windows) {
                            tailSel = sel;
                            sel.windows = 0;
                            tailLayer = _cacheSlots[layer];
                            memcpy(tailKeep, keepExpert, ExpertCount * sizeof(bool));
                        }
                        _profile.stream_batch_host_ns += [self profileClock] - p3Start;
                        if (!chunkOK) break;
                    }
                    {
                        NSString *tailErr = drainTail();
                        if (tailErr && chunkOK) chunkOK = reject(&chunkError, tailErr);
                    }

                    if (chunkOK) {
                        /* ---------- Final Row Blit + Optional Head ---------- */
                        step_encode_timing headTiming = [self beginEncodeTiming];
                        id<MTLCommandBuffer> headCB = [_queue commandBuffer];
                        if (!headCB) { chunkOK = reject(&chunkError, @"Could not create streaming head command buffer"); }
                        else {
                            id<MTLBlitCommandEncoder> blit = [headCB blitCommandEncoder];
                            if (!blit) { chunkOK = reject(&chunkError, @"Could not create streaming final-row blit"); }
                            else {
                                [blit copyFromBuffer:hStream sourceOffset:(NSUInteger)(M - 1) * hRowBytes
                                            toBuffer:_residual[0] destinationOffset:0 size:hRowBytes];
                                if (capture)
                                    [blit copyFromBuffer:hStream sourceOffset:(NSUInteger)(capture - 1) * hRowBytes
                                                toBuffer:_session destinationOffset:0 size:hRowBytes];
                                [blit endEncoding];
                            }
                            tile_result headResult = {.residual = 0};
                            if (chunkOK && lastChunk && (logits || greedy)) {
                                chunkOK = [self encodeHead:headCB tokens:1 logits:logits != NULL greedy:greedy != NULL
                                                    verify:NO result:&headResult timing:&headTiming error:&chunkError];
                            }
                            if (chunkOK) {
                                chunkOK = [self finishCommand:headCB snapshot:NULL deferred:nil timing:headTiming error:&chunkError];
                            }
                            if (chunkOK && lastChunk) {
                                if (logits) memcpy(logits, headResult.output.logits.contents, (size_t)_edges.vocabSize * sizeof(float));
                                if (greedy) memcpy(greedy, headResult.output.greedy.contents, sizeof *greedy);
                            }
                        }
                    }
                } @finally {
                    [_cpuAssist drain]; /* a job reads buffers released when this chunk's pool drains */
                    free(cpuScratch);
                    free(routeWork);
                    free(csrTok); free(csrWt); free(batches); free(tokToU); free(tokDeg); free(tokWrite);
                    [_cpuZ drain]; /* before anything a CPU job reads or writes is released */
                    for (unsigned zi = 0; zi < zPendingN; ++zi) [zPending[zi] waitUntilCompleted];
                    for (unsigned l = 0; l < _layerCount; ++l)
                        if (aheadCmd[l]) q4_bitcache_release(aheadCmd[l]);
                    stream_selective_release(&sel, stream_selective_drop, NULL); /* windows an exception kept from the tail */
                    drainTail();
                    if (_profileEnabled) {
                        for (unsigned l = 0; l < Q4_DECODER_LAYERS; ++l) {
                            if (!cpuEndNs[l]) continue;
                            ++_profile.stream_cpu_shared_jobs;
                            _profile.stream_cpu_shared_busy_ns += cpuBusyNs[l];
                            _profile.stream_cpu_shared_start_ns += cpuStartNs[l];
                            if (combineCB[l].status == MTLCommandBufferStatusCompleted) {
                                const int64_t slack = (int64_t)(combineCB[l].GPUEndTime * 1e9) - (int64_t)cpuEndNs[l];
                                if (slack > 0) _profile.stream_cpu_shared_slack_ns += (uint64_t)slack;
                                if (slack < 1000000) ++_profile.stream_cpu_shared_critical;
                            }
                        }
                    }
                    if (checkLayers) fprintf(stderr, "cpu shared expert vs gpu, %u layers: worst max_rel=%.3e mean rms_rel=%.3e\n",
                                             checkLayers, checkMaxRel, checkSumRel / checkLayers);
                }
                if (!chunkOK) {
                    streamOK = NO;
                    continue;
                }
                _lastBuffer = _residual[0];
                _lastTileCount = 1;
                if (streamTaps) tap_record_stream(&_taps, streamTaps, chunkCursor, M);
                _cursor += M;
                chunkStart += M;
                if (_profileEnabled) {
                    ++_profile.tiles;
                    if (M <= Q4_DECODER_MAX_TILE) ++_profile.tile_rows[M];
                    ++_profile.stream_prefill_chunks;
                    _profile.stream_prefill_tokens += M;
                }
            }
        }
        if (!streamOK) {
            [_txn invalidate];
            tap_clear(&_taps);
            _capacity = 0;
            if (error) *error = chunkError;
            return NO;
        }
        return YES;
    } @finally {
        [_prefillDense releaseBuffers];
        [_prefillDenseExperts releaseBuffers];
        q4_affine_set_batch_enabled(previousBatch);
        q4_affine_set_dense_mma_enabled(previousDense);
        q4_affine_set_b1_scope(previousB1);
        hc_set_b1_fusion_scope(previousHC);
    }
}

- (BOOL)appendTiles:(const uint32_t *)ids count:(uint32_t)n logits:(float *)logits greedy:(uint32_t *)greedy
              replay:(BOOL)replay forceExact:(BOOL)forceExact error:(NSError **)error {
    if (![self drainPendingRestore:error]) return NO;
    if (_pending || !ids || !n || !_capacity || n > _capacity-_cursor) return reject(error,@"Invalid append, pending verification or insufficient sequence capacity");
    if ([self streamPrefillEligible] && !_inSelfSpecDraft && n > _tileLimit) {
        return [self appendStreaming:ids count:n logits:logits greedy:greedy error:error];
    }
    __strong NSError *tileError = nil;
    BOOL tileOK = YES;
    for (uint32_t start=0; start<n && tileOK;) {
        @autoreleasepool {
            uint32_t count = MIN(_tileLimit,n-start); BOOL last = count==n-start;
            if (![self tile:ids+start count:count logits:last ? logits : NULL greedy:last ? greedy : NULL
                   verifying:NULL replay:replay forceExact:forceExact error:&tileError]) {
                tileOK = NO;
            } else {
                _cursor += count; start += count;
            }
        }
    }
    if (!tileOK) {
        [_txn invalidate];
        _capacity = 0; /* Some layer state may have advanced; force reset. */
        if (error) *error = tileError;
        return NO;
    }
    return YES;
}
- (BOOL)append:(const uint32_t *)ids count:(uint32_t)n logits:(float *)logits greedy:(uint32_t *)greedy error:(NSError **)error {
    const uint64_t begin = [self profileClock];
    @try { return [self appendTiles:ids count:n logits:logits greedy:greedy replay:NO forceExact:NO error:error]; }
    @finally { if (begin) _profile.host_wall_ns += [self profileClock]-begin; }
}
- (BOOL)verifyInputs:(const uint32_t *)ids count:(uint32_t)n argmax:(uint32_t *)rows error:(NSError **)error {
    return [self verifyInputs:ids count:n argmax:rows logits:NULL error:error];
}

- (BOOL)verifyInputs:(const uint32_t *)ids count:(uint32_t)n argmax:(uint32_t *)rows
               logits:(float *)logits error:(NSError **)error {
    if (![self drainPendingRestore:error]) return NO;
    if (_options.commitOnlyLo2)
        return reject(error,@"Commit-only low-plane cache requires canonical appends, not speculative verification");
    if (!_cursor || !_capacity || _pending || !rows || !ids || !n || n > Q4_SPARSE_ATTN_SPECULATION_MAX ||
        n > _tileLimit || n > _capacity-_cursor) return reject(error,@"Verify requires a committed prefix and room for 1–8 inputs");
    const uint64_t begin = [self profileClock];
    const BOOL ok = [self tile:ids count:n logits:logits greedy:NULL verifying:rows replay:NO forceExact:NO error:error];
    if (!ok) { [_txn invalidate]; _capacity = 0; }
    if (begin) _profile.host_wall_ns += [self profileClock]-begin;
    return ok;
}
- (BOOL)resolveTargetPrefix:(uint32_t)keep error:(NSError **)error {
    if (![self drainPendingRestore:error]) return NO;
    uint32_t n = _pending.tokenCount;
    if (!n || !_capacity || keep>n) return reject(error,@"No such pending target prefix");
    if (_xtrace) q4_xtrace_resolve(_xtrace,n,keep);
    Q4EdgeChunk *chunk = _pending; _pending = nil;
    _lastResolveReplayed = NO;
    const BOOL replayExactPrefix = _pendingHeavyReplay;
    _pendingHeavyReplay = NO;
    if (![self cacheHealthy:error]) {
        [_edges finishChunk:chunk success:NO error:NULL];
        [_txn invalidate]; _capacity = 0; return NO;
    }
    if (keep == n) {
        const BOOL ok = [_txn commit:error];
        if (![_edges finishChunk:chunk success:ok error:ok ? error : NULL] || !ok) { _capacity = 0; return NO; }
        tap_resolve(&_taps,keep);
        _cursor += n;
        _trace.committed = _trace.verdicts != NULL;
        [self prefetchCommittedRoutes];
        return YES;
    }
    if (_options.prefixCommit && keep) {
        /* Restore the DeltaNet, sparse-attention and Engram prefix state on the queue without a host wait:
         * the drafter that runs next reads only taps and the verify tile's hidden rows, which are already
         * complete, and queue order keeps its commands behind this restore. Whatever consumes the
         * transaction or the Engram chunk next drains the restore first. */
        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        const BOOL ok = [_txn restorePrefix:keep command:cb error:error] &&
            [_edges encodePrefixHistory:chunk keep:keep command:cb error:error];
        if (!ok) {
            [_edges finishChunk:chunk success:NO error:NULL];
            [_txn invalidate]; _capacity = 0; return NO;
        }
        [cb commit];
        _pendingRestoreCB = cb; _pendingRestoreChunk = chunk; _pendingRestoreKeep = keep;
        _lastTileCount = keep;
        tap_resolve(&_taps,keep);
        _cursor += keep;
        if (_trace.verdicts) {
            _trace.tokenCount = keep; _trace.committed = YES;
            [self prefetchCommittedRoutes];
        }
        return YES;
    }
    const BOOL ok = [self rollbackTile:error];
    if (![_edges finishChunk:chunk success:NO error:ok ? error : NULL] || !ok) { _capacity = 0; return NO; }
    _lastBuffer = _priorRow; _lastTileCount = 1;
    tap_resolve(&_taps,0);
    _trace.verdicts = NULL; _trace.committed = NO;
    if (!keep || !replayExactPrefix) [self enqueueCausalPrediction];
    if (!keep) return YES;
    /* The exact verify already drained all pending low IO. Do not prefetch
     * another approximate snapshot or replace the accepted exact prefix. */
    if (![self appendTiles:_ids count:keep logits:NULL greedy:NULL replay:YES forceExact:replayExactPrefix error:error]) return NO;
    _lastResolveReplayed = YES;
    if (_profileEnabled && replayExactPrefix) ++_profile.exact_prefix_replay_tiles;
    if (_profileEnabled) ++_profile.prefix_replay_tiles; /* keep < verified width <= physical tile limit */
    return YES;
}
- (BOOL)resolveKeeping:(uint32_t)keep error:(NSError **)error {
    if (_inSelfSpecDraft) return reject(error,@"Cannot resolve target prefix during active draft speculation");
    const uint64_t begin = [self profileClock];
    @try { return [self resolveTargetPrefix:keep error:error]; }
    @finally { if (begin) _profile.host_wall_ns += [self profileClock]-begin; }
}
- (BOOL)finishPendingWork:(NSError **)error { return [self drainPendingRestore:error]; }

/* Session prefix checkpoint. DeltaNet recurrent and convolution states, the sparse rolling index tails, the
 * PLE histories and the final hidden row are copied. Sparse K/V rows and completed index pools below the
 * prefix are append-only while the cursor stays at or past it, so they are reused in place; the arena size
 * does not depend on the prefix length. Layout: the row, then each layer in order, then the PLE histories. */
- (NSUInteger)sessionLayout:(NSUInteger *)offsets {
    NSUInteger bytes = (NSUInteger)_edges.hiddenSize*4*sizeof(float);
    for (uint32_t l = 0; l < _layerCount; ++l) {
        const q4_layer_model *m = [_layers modelAtLayer:l];
        if (!m) return 0;
        if (offsets) offsets[l] = bytes;
        bytes += m->delta ? m->delta.stateBytes : q4_sparse_attn_session_bytes(m->sparse);
    }
    if (offsets) offsets[_layerCount] = bytes;
    return bytes + _edges.sessionCheckpointBytes;
}
- (NSUInteger)sessionRouteBytes {
    return _layerCount * ExpertCount * sizeof(uint8_t);
}
- (NSUInteger)sessionPrefixBytes {
    const NSUInteger bytes = [self sessionLayout:NULL], page = (NSUInteger)getpagesize();
    return (bytes + page - 1) / page * page;
}
- (BOOL)encodeSessionRestore:(id<MTLCommandBuffer>)cb error:(NSError **)error {
    const NSUInteger rowBytes = (NSUInteger)_edges.hiddenSize*4*sizeof(float);
    Q4SparseAttentionCache *sparse[Q4_DECODER_LAYERS] = {nil};
    id<MTLBlitCommandEncoder> blit = cb.blitCommandEncoder;
    if (!blit) return reject(error,@"Could not encode session prefix copy");
    blit.label = @"Restore session prefix";
    [blit copyFromBuffer:_session sourceOffset:0 toBuffer:_priorRow destinationOffset:0 size:rowBytes];
    for (uint32_t l = 0; l < _layerCount; ++l) {
        q4_layer_frame frame = {0};
        if (![_layers prepareFrame:&frame layer:l tokens:1 capacity:_capacity error:error]) {
            [blit endEncoding];
            return NO;
        }
        if (frame.sparse_cache) sparse[l] = frame.sparse_cache;
        else {
            const NSUInteger bytes = _sessionAt[l+1] - _sessionAt[l];
            if (frame.delta_state.length < bytes) {
                [blit endEncoding];
                return reject(error,@"Session prefix DeltaNet state unavailable");
            }
            [blit copyFromBuffer:_session sourceOffset:_sessionAt[l] toBuffer:frame.delta_state destinationOffset:0 size:bytes];
        }
    }
    [blit endEncoding];
    for (uint32_t l = 0; l < _layerCount; ++l)
        if (sparse[l] && !q4_sparse_attn_session_restore(sparse[l], cb, _session, _sessionAt[l], _sessionLength, error)) return NO;
    return [_edges restoreSessionCheckpointOnCommand:cb buffer:_session offset:_sessionAt[_layerCount] error:error];
}
- (BOOL)append:(const uint32_t *)ids count:(uint32_t)n capturingPrefix:(uint32_t)length
        greedy:(uint32_t *)greedy error:(NSError **)error {
    if (![self drainPendingRestore:error]) return NO;
    if (!_capacity || length <= _cursor || length - _cursor > n || _pending || _inSelfSpecDraft ||
        _draftBeginPending || _pendingHeavyReplay || !_taps.enabled || n <= _tileLimit || n > self.streamPrefillTapLimit)
        return reject(error,@"Session prefix must lie inside a streaming prefill chunk");
    [self discardSessionPrefix];
    const NSUInteger bytes = [self sessionLayout:_sessionAt];
    if (!bytes) return reject(error,@"Session prefix layout unavailable");
    /* During capture use the rollback reservation. Verification allocates
     * the transaction again only after the streaming scratch has gone. */
    _txn = nil;
    _session = [_device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    if (!_session) return reject(error,@"Could not allocate the session prefix checkpoint");
    _session.label = @"Session prefix checkpoint";
    if (self.streamPrefixBoundary) {
        _sessionRoutes = [NSMutableData dataWithLength:self.sessionRouteBytes];
        if (!_sessionRoutes) {
            [self discardSessionPrefix];
            return reject(error,@"Could not allocate the session route counts");
        }
    }
    _sessionLength = length;
    _sessionCapacity = _capacity;
    if (![self append:ids count:n logits:NULL greedy:greedy error:error]) {
        [self discardSessionPrefix];
        return NO;
    }
    _sessionValid = YES;
    return YES;
}
- (BOOL)restoreSessionPrefix:(uint32_t)length error:(NSError **)error {
    if (![self drainPendingRestore:error]) return NO;
    if (!_sessionValid || length != _sessionLength) return reject(error,@"No session prefix checkpoint at this length");
    if (!_capacity || _capacity != _sessionCapacity || _cursor < length || _pending || _inSelfSpecDraft ||
        _draftBeginPending)
        return reject(error,@"Session prefix restore requires the idle committed sequence that saved it");
    const NSUInteger rowBytes = (NSUInteger)_edges.hiddenSize*4*sizeof(float);
    if (!_priorRow) _priorRow = [_device newBufferWithLength:rowBytes options:MTLResourceStorageModePrivate];
    if (!_priorRow) return reject(error,@"Could not allocate the restored hidden row");
    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    if (!cb) return reject(error,@"Could not create session prefix command buffer");
    /* The sparse caches and Engram tail move on the host as the copies are encoded: any failure from here on
     * leaves a sequence that must be reset. */
    uint64_t waiting = 0;
    BOOL ok = [self encodeSessionRestore:cb error:error];
    if (ok) {
        [cb commit];
        waiting = [self profileClock];
        [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted ||
            reject(error,cb.error.localizedDescription ?: @"Session prefix restore did not complete");
    }
    if (!ok) { [_txn invalidate]; _capacity = 0; return NO; }
    if (_profileEnabled) {
        ++_profile.command_buffers;
        ++_profile.gpu_host_waits;
        _profile.gpu_host_wait_ns += [self profileClock]-waiting;
        [self collectGPU:cb ranges:0];
    }
    _cursor = length;
    _lastBuffer = _priorRow; _lastTileCount = 1;
    tap_clear(&_taps);
    _trace.verdicts = NULL; _trace.committed = NO;
    _causalValid = NO;
    q4_bitcache_release(_prediction); _prediction = NULL;
    return YES;
}
- (void)discardSessionPrefix {
    if (!_session) return;
    _sessionValid = NO;
    _sessionLength = _sessionCapacity = 0;
    _session = nil;
    _sessionRoutes = nil;
    [_edges discardSessionCheckpoint];
}

- (BOOL)pinLayersExact:(uint32_t)firstLayer count:(uint32_t)count error:(NSError **)error {
    if (![self drainPendingRestore:error]) return NO;
    if (!_cache || _pending || _inSelfSpecDraft || _pressure)
        return reject(error,@"Pinning layers requires split cache with no pending verify/draft");
    q4_bitcache_release(_pinCmd); _pinCmd = NULL;
    _pinFirstLayer = 0; _pinLayerCount = 0;
    if (!count) return YES;
    if (firstLayer >= _layerCount || count > _layerCount - firstLayer)
        return reject(error,@"Pin layer range outside model depth");
    const size_t total = (size_t)count * ExpertCount;
    if (total >= _cacheSize.low.slots)
        return reject(error,@"Pinned layer experts exceed split low cache capacity");
    q4_bitcache_key *keys = malloc(total * sizeof *keys);
    if (!keys) return reject(error,@"Could not allocate pin key list");
    size_t idx = 0;
    for (uint32_t l = firstLayer; l < firstLayer + count; ++l)
        for (uint32_t e = 0; e < ExpertCount; ++e)
            keys[idx++] = (q4_bitcache_key){_cacheSlots[l], e};
    int status = q4_bitcache_begin(_cache, &_pinCmd);
    if (!status) status = q4_bitcache_freeze_exact(_pinCmd, keys, total);
    free(keys);
    if (status) {
        q4_bitcache_release(_pinCmd); _pinCmd = NULL;
        return cache_error(error,@"Pinning layer experts in split cache",status);
    }
    _pinFirstLayer = firstLayer;
    _pinLayerCount = count;
    return YES;
}

- (BOOL)selfSpecDraftBeginWithMaxK:(uint32_t)maxK error:(NSError **)error {
    if (![self drainPendingRestore:error]) return NO;
    if (_options.expertMode != Q4DecoderExpertSplitExact || !_options.enableSelfSpecDraft ||
        !_cursor || !_capacity || _pending || _inSelfSpecDraft ||
        !maxK || maxK > Q4_SPARSE_ATTN_SPECULATION_MAX || maxK > _capacity - _cursor)
        return reject(error,@"Cannot begin self-speculation draft");
    [self releaseDraftPrefetchCommands];
    q4_bitcache_release(_draftSnapshot); _draftSnapshot = NULL;
    q4_bitcache_release(_prediction); _prediction = NULL;
    if (!_txn) _txn = [[Q4NativeTransaction alloc] initWithLayers:_layers device:_device];
    if (!_txn) return reject(error,@"Could not allocate target transaction");
    const NSUInteger rowBytes = (NSUInteger)_edges.hiddenSize * 4 * sizeof(float);
    if (!_draftSavedLastRow) _draftSavedLastRow = [_device newBufferWithLength:rowBytes options:MTLResourceStorageModePrivate];
    if (!_draftSavedLastRow || !_lastBuffer || !_lastTileCount)
        return reject(error,@"Could not checkpoint last hidden row for draft");
    _inSelfSpecDraft = YES;
    _draftBeginPending = YES;
    _draftSavedCursor = _cursor;
    _draftMaxK = maxK;
    _draftStepsUsed = 0;
    _draftSavedLastTileCount = _lastTileCount;
    return YES;
}

- (BOOL)selfSpecDraftStep:(uint32_t)inputID greedy:(uint32_t *)outID
                   routes:(q4_bitcache_key *)outRoutes40x8 error:(NSError **)error {
    if (!_inSelfSpecDraft || _draftStepsUsed >= _draftMaxK || !outID || !_capacity || _cursor >= _capacity)
        return reject(error,@"Invalid self-speculation draft step state");
    if (![self cacheHealthy:error]) return NO;
    const BOOL previousBatch = q4_affine_set_batch_enabled(_options.batchedAffine);
    const q4_affine_b1_scope b1 = {_b1Affine, _profileEnabled ? &_profile.b1_affine_dispatches : NULL};
    const q4_affine_b1_scope *previousB1 = q4_affine_set_b1_scope(_b1Affine ? &b1 : NULL);
    const hc_b1_fusion_scope fusion = {
        .pipeline={_b1HC[HC_B1_DOWN_INJECT_RANK],_b1HC[HC_B1_UP_MIX],_b1HC[HC_B1_COMBINE_NORM]},
        .dispatches=_profileEnabled ? _profile.b1_hc_fusion_dispatches : NULL};
    const hc_b1_fusion_scope *previousHC = hc_set_b1_fusion_scope(_options.b1HCFusions ? &fusion : NULL);
    Q4EdgeChunk *chunk = nil;
    const BOOL reuseSnapshot = (_options.selfSpecDraftPrefetchLayers == 0);
    q4_bitcache_command *stepSnapshot = NULL;
    @try {
        q4_bitcache_command *activeSnapshot = NULL;
        BOOL needEncodeWait = YES;
        if (reuseSnapshot) {
            if (!_draftSnapshot) {
                int status = q4_bitcache_begin(_cache, &_draftSnapshot);
                if (!status) {
                    if (_options.selfSpecInMemoryDraft) status = q4_bitcache_freeze(_draftSnapshot, 0, _layerCount);
                    else status = q4_bitcache_freeze(_draftSnapshot, _pinFirstLayer, _pinLayerCount);
                }
                if (status) {
                    q4_bitcache_release(_draftSnapshot); _draftSnapshot = NULL;
                    return cache_error(error,@"Freezing draft pinned/in-memory layers",status);
                }
            } else {
                needEncodeWait = NO; /* Step 0 waited for ready_value and completed synchronously on the serial queue. */
            }
            activeSnapshot = _draftSnapshot;
        } else {
            int status = q4_bitcache_begin(_cache, &stepSnapshot);
            if (!status) {
                if (_options.selfSpecInMemoryDraft) status = q4_bitcache_freeze(stepSnapshot, 0, _layerCount);
                else status = q4_bitcache_freeze(stepSnapshot, _pinFirstLayer, _pinLayerCount);
            }
            if (status) return cache_error(error,@"Freezing draft pinned/in-memory layers",status);
            activeSnapshot = stepSnapshot;
        }
        step_encode_timing timing = [self beginEncodeTiming];
        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        if (!cb) return reject(error,@"Could not create draft step command buffer");
        if (_draftBeginPending) {
            const NSUInteger rowBytes = (NSUInteger)_edges.hiddenSize * 4 * sizeof(float);
            if (![_txn begin:cb tokens:_draftMaxK capacity:_capacity prefixSnapshots:NO error:error]) return NO;
            if (![_edges beginDraftSpeculationOnCommand:cb error:error]) { [_txn invalidate]; _capacity = 0; return NO; }
            id<MTLBlitCommandEncoder> blit = cb.blitCommandEncoder;
            if (!blit) { [_txn invalidate]; _capacity = 0; return reject(error,@"Could not save last hidden row for draft"); }
            [blit copyFromBuffer:_lastBuffer sourceOffset:(NSUInteger)(_draftSavedLastTileCount - 1) * rowBytes
                        toBuffer:_draftSavedLastRow destinationOffset:0 size:rowBytes];
            [blit endEncoding];
        }
        chunk = [_edges beginChunkWithTokenIDs:&inputID count:1 validMask:NULL
                                  deferredRows:_options.deferredEngram error:error];
        if (!chunk) {
            if (_draftBeginPending) { [_txn invalidate]; _capacity = 0; _inSelfSpecDraft = NO; _draftBeginPending = NO; }
            return NO;
        }
        if (needEncodeWait) {
            const int status = q4_bitcache_encode_wait(cb, activeSnapshot);
            if (status) return cache_error(error,@"Binding draft readiness",status);
        }
        if (![self beginTile:chunk command:cb transaction:NO checkpoint:NO
                    deferred:_options.deferredEngram prefix:NO timing:&timing error:error]) return NO;
        const hc_tile tile = {1, _edges.hiddenSize, _edges.rmsEpsilon};
        unsigned cur = 0;
        for (unsigned layer = 0; layer < _layerCount; ++layer) {
            q4_layer_model model;
            q4_layer_frame frame = {0};
            if (![self prepareLayer:layer chunk:chunk command:cb model:&model frame:&frame residual:&cur
                         plePending:NULL timing:&timing error:error]) return NO;
            q4_layer_gpu_range range = [self range:Q4_DECODE_RANGE_LAYER0 + layer timing:&timing];
            moe_split_buffers split = [self splitAtLayer:layer ready:q4_bitcache_ready_buffer(activeSnapshot) draftMode:YES];
            if (!q4_layer_encode_mode(cb, &model, &frame, tile, _cursor, whole(_residual[cur]), whole(_residual[cur ^ 1]),
                                      (hc_slice){0}, &split, NO, range, error))
                return NO;
            cur ^= 1;
        }
        tile_result result = {.residual = cur};
        if (![self encodeHead:cb tokens:1 logits:NO greedy:YES verify:NO result:&result timing:&timing error:error]) return NO;
        if (![self finishCommand:cb snapshot:reuseSnapshot ? NULL : stepSnapshot
                        deferred:_options.deferredEngram ? chunk : nil
                          timing:timing error:error]) {
            if (_draftBeginPending) { [_txn invalidate]; _capacity = 0; _inSelfSpecDraft = NO; _draftBeginPending = NO; }
            return NO;
        }
        _draftBeginPending = NO;
        BOOL guarded = NO;
        if (![self inspectSplit:activeSnapshot tokens:1 recovery:NO draftMode:YES guarded:&guarded error:error] || guarded)
            return reject(error,@"Draft forward triggered unexpected guard");
        if (stepSnapshot) {
            q4_bitcache_wait_retired(stepSnapshot);
            q4_bitcache_release(stepSnapshot);
            stepSnapshot = NULL;
        }
        if (![_edges finishChunk:chunk success:YES error:error]) return NO;
        chunk = nil;
        *outID = *(const uint32_t *)result.output.greedy.contents;
        _lastBuffer = _residual[result.residual];
        _lastTileCount = 1;
        _cursor += 1;
        _draftStepsUsed += 1;
        const moe_split_verdict *verdicts = _verdictBuffer.contents;
        if (outRoutes40x8) {
            for (unsigned l = 0; l < _layerCount; ++l) {
                const moe_split_verdict *v = verdicts + l * _tileLimit;
                for (unsigned k = 0; k < Q4_ROUTER_K; ++k)
                    outRoutes40x8[l * Q4_ROUTER_K + k] = (q4_bitcache_key){_cacheSlots[l], v->ids[k]};
            }
        }
        if (_options.selfSpecDraftPrefetchLayers > 0 && _draftPrefCount < Q4_SPARSE_ATTN_SPECULATION_MAX) {
            const uint32_t prefL = MIN(_options.selfSpecDraftPrefetchLayers, _layerCount);
            q4_bitcache_key prefKeys[Q4_DECODER_LAYERS * Q4_ROUTER_K];
            uint32_t pkCount = 0;
            for (unsigned l = 0; l < prefL; ++l) {
                if (_pinLayerCount && l >= _pinFirstLayer && l < _pinFirstLayer + _pinLayerCount) continue;
                const moe_split_verdict *v = verdicts + l * _tileLimit;
                for (unsigned k = 0; k < Q4_ROUTER_K; ++k)
                    prefKeys[pkCount++] = (q4_bitcache_key){_cacheSlots[l], v->ids[k]};
            }
            if (pkCount && q4_bitcache_begin(_cache, &_draftPrefCmds[_draftPrefCount]) == 0) {
                (void)q4_bitcache_prefetch(_draftPrefCmds[_draftPrefCount], prefKeys, pkCount);
                ++_draftPrefCount;
            }
        }
        return YES;
    } @finally {
        if (stepSnapshot) { q4_bitcache_wait_retired(stepSnapshot); q4_bitcache_release(stepSnapshot); }
        hc_set_b1_fusion_scope(previousHC);
        q4_affine_set_batch_enabled(previousBatch);
        q4_affine_set_b1_scope(previousB1);
        if (chunk) {
            [_edges finishChunk:chunk success:NO error:NULL];
            if (_draftBeginPending) {
                [_txn invalidate]; _capacity = 0; _inSelfSpecDraft = NO; _draftBeginPending = NO;
            }
        }
    }
}

- (BOOL)selfSpecDraftRollback:(NSError **)error {
    if (![self drainPendingRestore:error]) return NO;
    if (!_inSelfSpecDraft) return reject(error,@"No active self-speculation draft to roll back");
    q4_bitcache_release(_draftSnapshot); _draftSnapshot = NULL;
    if (_draftBeginPending) {
        _inSelfSpecDraft = NO;
        _draftBeginPending = NO;
        _draftStepsUsed = 0;
        return YES;
    }
    step_encode_timing timing = [self beginEncodeTiming];
    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    if (!cb) return reject(error,@"Could not create self-spec rollback command buffer");
    if (![_txn rollback:cb error:error] ||
        ![_edges rollbackDraftSpeculationOnCommand:cb error:error] ||
        ![self finishCommand:cb snapshot:NULL deferred:nil timing:timing error:error]) {
        [_txn invalidate]; _capacity = 0; _inSelfSpecDraft = NO;
        return NO;
    }
    _cursor = _draftSavedCursor;
    _lastBuffer = _draftSavedLastRow;
    _lastTileCount = 1;
    _inSelfSpecDraft = NO;
    _draftStepsUsed = 0;
    return YES;
}

- (BOOL)finishSelfSpecEventRecovery:(id<MTLCommandBuffer>)cb routerEvent:(id<MTLSharedEvent>)routerEvent
                           lowEvent:(id<MTLSharedEvent>)lowEvent first:(unsigned)first end:(unsigned)end
                               work:(id<MTLBuffer> const *)work tokens:(uint32_t)n
                          lookahead:(uint32_t)lookahead enqueue:(void (^)(unsigned))enqueueLayer
                              stats:(q4_selfspec_verify_stats *)vstats
                             timing:(step_encode_timing)timing error:(NSError **)error {
    if (timing.start) _profile.cpu_encode_ns += [self profileClock]-timing.start-(_profile.ple_join_ns-timing.prior_ple_ns);
    const NSUInteger rowBytes = _cacheSize.experts_per_layer * sizeof(uint32_t);
    q4_bitcache_command *pins = NULL;
    BOOL staged = YES;
    [cb commit];
    @try {
        for (unsigned layer = first; layer < end; ++layer) {
            const uint64_t begin = [self profileClock], value = layer + 1;
            BOOL arrived = NO;
            for (unsigned attempt = 0; attempt < 80 && cb.status < MTLCommandBufferStatusCompleted; ++attempt)
                if ((arrived = [routerEvent waitUntilSignaledValue:value timeoutMS:25])) break;
            const uint64_t publishedFrom = [self profileClock];
            if (begin) {
                ++_profile.exact_route_waits;
                _profile.exact_route_wait_ns += publishedFrom - begin;
            }
            if (!arrived) {
                staged = reject(error, cb.error.localizedDescription ?: @"Timed out waiting for the exact router event");
                break;
            }
            if (enqueueLayer && lookahead && layer + lookahead < _layerCount) enqueueLayer(layer + lookahead);
            q4_bitcache_release(pins); pins = NULL;
            const uint64_t syncT0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if (![self sealRecoveryLayer:layer work:work[layer] tokens:n snapshot:&pins error:error]) {
                staged = NO;
                break;
            }
            const uint64_t syncT1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if (vstats) {
                vstats->sync_miss_wait_ns += syncT1 - syncT0;
                const q4_bitcache_stats st = q4_bitcache_get_stats(pins);
                vstats->sync_miss_pread_calls += st.pread_calls;
                vstats->sync_miss_pread_bytes += st.pread_bytes;
                vstats->sync_miss_promoted += st.promoted;
            }
            const NSUInteger offset = _cacheSlots[layer] * rowBytes;
            id<MTLBuffer> frozen = q4_bitcache_ready_buffer(pins);
            memcpy((uint8_t *)_exactReady.contents + offset, (const uint8_t *)frozen.contents + offset, rowBytes);
            lowEvent.signaledValue = value;
            if (publishedFrom) {
                ++_profile.exact_recovery_layer_steps;
                _profile.exact_low_publication_ns += [self profileClock] - publishedFrom;
            }
        }
    } @finally {
        if (lowEvent.signaledValue < end) lowEvent.signaledValue = end;
        const uint64_t waiting = [self profileClock];
        [cb waitUntilCompleted];
        q4_bitcache_release(pins);
        if (waiting) {
            ++_profile.exact_recovery_buffers;
            ++_profile.command_buffers;
            ++_profile.gpu_host_waits;
            _profile.gpu_host_wait_ns += [self profileClock] - waiting;
            if (cb.status == MTLCommandBufferStatusCompleted) [self collectGPU:cb ranges:timing.ranges];
        }
    }
    return staged && (cb.status == MTLCommandBufferStatusCompleted ||
        reject(error, cb.error.localizedDescription ?: @"Metal event-gated self-spec verify did not complete"));
}

- (BOOL)selfSpecVerifyInputs:(const uint32_t *)ids count:(uint32_t)n argmax:(uint32_t *)rows
            draftKeysByLayer:(const q4_bitcache_key *)keys stride:(uint32_t)stride
                      counts:(const uint32_t *)counts lookahead:(uint32_t)lookahead
                       stats:(q4_selfspec_verify_stats *)vstats error:(NSError **)error {
    if (![self drainPendingRestore:error]) return NO;
    if (vstats) *vstats = (q4_selfspec_verify_stats){0};
    const BOOL fusedFromDraft = _inSelfSpecDraft && !_draftBeginPending;
    if (_inSelfSpecDraft && _draftBeginPending) {
        q4_bitcache_release(_draftSnapshot); _draftSnapshot = NULL;
        _inSelfSpecDraft = NO;
        _draftBeginPending = NO;
        _draftStepsUsed = 0;
    }
    const uint32_t effectiveCursor = fusedFromDraft ? _draftSavedCursor : _cursor;
    if (!effectiveCursor || !_capacity || _pending || !rows || !ids ||
        !n || n > Q4_SPARSE_ATTN_SPECULATION_MAX || n > _tileLimit || n > _capacity - effectiveCursor)
        return reject(error,@"Verify requires a committed prefix and room for 1-8 inputs");
    if (![self cacheHealthy:error]) return NO;
    q4_bitcache_release(_draftSnapshot); _draftSnapshot = NULL;
    q4_bitcache_release(_prediction); _prediction = NULL;
    _trace.verdicts = NULL; _trace.committed = NO;

    const BOOL previousBatch = q4_affine_set_batch_enabled(_options.batchedAffine);
    const q4_affine_b1_scope b1 = {_b1Affine, _profileEnabled ? &_profile.b1_affine_dispatches : NULL};
    const q4_affine_b1_scope *previousB1 = q4_affine_set_b1_scope(n == 1 && _b1Affine ? &b1 : NULL);
    const hc_b1_fusion_scope fusion = {
        .pipeline={_b1HC[HC_B1_DOWN_INJECT_RANK],_b1HC[HC_B1_UP_MIX],_b1HC[HC_B1_COMBINE_NORM]},
        .dispatches=_profileEnabled ? _profile.b1_hc_fusion_dispatches : NULL};
    const hc_b1_fusion_scope *previousHC = hc_set_b1_fusion_scope(n == 1 && _options.b1HCFusions ? &fusion : NULL);
    Q4EdgeChunk *chunk = nil;
    q4_bitcache_command *snapshot = NULL;
    q4_bitcache_command *prefCmd[Q4_DECODER_LAYERS] = {0};
    q4_bitcache_command **prefPtr = prefCmd;
    const BOOL doPrefetch = keys && counts && lookahead > 0;
    const uint32_t alreadyDraftPrefL = _draftPrefCount ? MIN(_options.selfSpecDraftPrefetchLayers, _layerCount) : 0;
    void (^enqueueLayer)(unsigned) = ^(unsigned targetLayer) {
        if (!doPrefetch || targetLayer >= _layerCount || targetLayer < alreadyDraftPrefL || prefPtr[targetLayer]) return;
        if (_pinLayerCount && targetLayer >= _pinFirstLayer && targetLayer < _pinFirstLayer + _pinLayerCount) return;
        const uint32_t cnt = counts[targetLayer];
        if (!cnt) return;
        if (q4_bitcache_begin(_cache, &prefPtr[targetLayer]) == 0) {
            (void)q4_bitcache_prefetch(prefPtr[targetLayer], keys + (size_t)targetLayer * stride, cnt);
            if (vstats) vstats->draft_routes_submitted += cnt;
        }
    };
    const uint32_t widths = _options.exactRecoveryCBWidthMask ?: Q4_DECODER_EXACT_EVENT_WIDTH_MASK;
    const unsigned segment = n < Q4_DECODER_EXACT_EVENT_WIDTH_COUNT && (widths & (1u << n)) ?
        _options.exactRecoveryCBLayers : 0;
    id<MTLSharedEvent> routerEvent = nil, lowEvent = nil;
    id<MTLBuffer> routeWork[Q4_DECODER_LAYERS];
    unsigned segmentFirst = 0;
    @try {
        if (segment) {
            routerEvent = [_device newSharedEvent];
            lowEvent = [_device newSharedEvent];
            if (!routerEvent || !lowEvent) return reject(error,@"Could not create exact recovery events");
            memset(_exactReady.contents, 0xff, _exactReady.length);
        }
        const uint32_t initLa = doPrefetch ? MIN(lookahead, _layerCount) : 0;
        for (unsigned l = 0; l < initLa; ++l) enqueueLayer(l);
        step_encode_timing timing = [self beginEncodeTiming];
        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        if (!cb) return reject(error,@"Could not create self-spec verify command buffer");
        const BOOL prefix = _options.prefixCommit && n > 1;
        const BOOL deferred = _options.deferredEngram;
        if (fusedFromDraft) {
            if (![_edges rollbackDraftSpeculationOnCommand:cb error:error]) {
                [_txn invalidate]; _capacity = 0; _inSelfSpecDraft = NO; _draftStepsUsed = 0;
                return NO;
            }
            _cursor = _draftSavedCursor;
            _lastBuffer = _draftSavedLastRow;
            _lastTileCount = 1;
            _inSelfSpecDraft = NO;
            _draftStepsUsed = 0;
        }
        chunk = [_edges beginChunkWithTokenIDs:ids count:n validMask:NULL deferredRows:deferred error:error];
        if (!chunk) {
            if (fusedFromDraft) { [_txn invalidate]; _capacity = 0; }
            return NO;
        }
        if (fusedFromDraft) {
            if (![_txn restartFromSnapshotOnCommand:cb tokens:n capacity:_capacity prefixSnapshots:prefix error:error]) {
                [_txn invalidate]; _capacity = 0;
                return NO;
            }
        }
        if (![self beginTile:chunk command:cb transaction:!fusedFromDraft checkpoint:YES
                    deferred:deferred prefix:prefix timing:&timing error:error]) return NO;
        if (_profileEnabled) ++_profile.exact_recovery_tiles;
        BOOL plePending = deferred;
        const hc_tile tile = {n, _edges.hiddenSize, _edges.rmsEpsilon};
        unsigned cur = 0;
        if (segment) {
            for (unsigned layer = 0; layer < _layerCount; ++layer) {
                q4_layer_model model;
                q4_layer_frame frame = {0};
                if (![self prepareLayer:layer chunk:chunk command:cb model:&model frame:&frame residual:&cur
                             plePending:&plePending timing:&timing error:error]) return NO;
                if (prefix) [_txn bindPrefixFrame:&frame layer:layer];
                const unsigned rangeID = Q4_DECODE_RANGE_LAYER0 + layer;
                q4_layer_gpu_range range = [self range:rangeID timing:&timing];
                q4_layer_gpu_range routerRange = range;
                routerRange.end = MTLCounterDontSample;
                if (!q4_layer_encode_router(cb, &model, &frame, tile, _cursor, whole(_residual[cur]),
                                            (hc_slice){0}, routerRange, error)) return NO;
                routeWork[layer] = frame.moe_work;
                [cb encodeSignalEvent:routerEvent value:layer + 1];
                [cb encodeWaitForEvent:lowEvent value:layer + 1];
                moe_split_buffers split = [self splitAtLayer:layer ready:_exactReady draftMode:NO];
                split.policy = MOE_SPLIT_BOUNDED_BOTTOM;
                split.high_present = nil;
                split.high_present_offset = 0;
                range.start = MTLCounterDontSample;
                if (!q4_layer_encode_routed(cb, &model, &frame, tile, whole(_residual[cur ^ 1]),
                                            &split, _options.batchedMoE, range, error)) return NO;
                if (layer + 1 != _layerCount && layer + 1 - segmentFirst == segment) {
                    if (![self finishSelfSpecEventRecovery:cb routerEvent:routerEvent lowEvent:lowEvent
                                                     first:segmentFirst end:layer + 1 work:routeWork tokens:n
                                                 lookahead:doPrefetch ? lookahead : 0
                                                   enqueue:doPrefetch ? enqueueLayer : nil
                                                     stats:vstats timing:timing error:error]) return NO;
                    segmentFirst = layer + 1;
                    timing = [self beginEncodeTiming];
                    cb = [_queue commandBuffer];
                    if (!cb) return reject(error,@"Could not create next event-gated self-spec command buffer");
                }
                cur ^= 1;
            }
            tile_result result = {.residual = cur};
            if (plePending && ![self waitForPLE:chunk error:error]) return NO;
            if (![self encodeHead:cb tokens:n logits:NO greedy:NO verify:YES result:&result timing:&timing error:error]) return NO;
            if (![self finishSelfSpecEventRecovery:cb routerEvent:routerEvent lowEvent:lowEvent
                                             first:segmentFirst end:_layerCount work:routeWork tokens:n
                                         lookahead:doPrefetch ? lookahead : 0
                                           enqueue:doPrefetch ? enqueueLayer : nil
                                             stats:vstats timing:timing error:error]) return NO;
            if (_profileEnabled) ++_profile.exact_event_width_tiles[n];
            if (prefix && ![_txn sealPrefixAfterCommand:cb error:error]) return NO;
            BOOL guarded = NO;
            if (![self inspectSplit:NULL tokens:n recovery:YES draftMode:NO guarded:&guarded error:error] || guarded)
                return reject(error,@"Exact self-spec verify triggered unexpected guard");
            memcpy(rows, result.decisions.contents, n * sizeof(*rows));
            if (!_options.prefixCommit) memcpy(_ids, ids, n * sizeof(*ids));
            _pendingHeavyReplay = NO;
            _pending = chunk;
            chunk = nil;
            _lastBuffer = _residual[result.residual];
            _lastTileCount = n;
            _trace.firstToken = _cursor; _trace.tokenCount = n; ++_trace.ordinal;
            _trace.verdicts = _verdictBuffer.contents; _trace.committed = NO;
            return YES;
        }
        q4_layer_model model;
        q4_layer_frame frame = {0};
        if (![self prepareLayer:0 chunk:chunk command:cb model:&model frame:&frame residual:&cur
                      plePending:&plePending timing:&timing error:error]) return NO;
        if (prefix) [_txn bindPrefixFrame:&frame layer:0];
        q4_layer_gpu_range range0 = [self range:Q4_DECODE_RANGE_LAYER0 timing:&timing];
        if (!q4_layer_encode_router(cb, &model, &frame, tile, _cursor, whole(_residual[cur]), (hc_slice){0}, range0, error) ||
            ![self finishRecoveryCommand:cb snapshot:NULL timing:timing error:error]) return NO;
        for (unsigned layer = 0; layer < _layerCount; ++layer) {
            if (doPrefetch && layer + lookahead < _layerCount) enqueueLayer(layer + lookahead);
            const uint64_t syncT0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if (![self sealRecoveryLayer:layer work:frame.moe_work tokens:n snapshot:&snapshot error:error]) return NO;
            const uint64_t syncT1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if (vstats) {
                vstats->sync_miss_wait_ns += syncT1 - syncT0;
                const q4_bitcache_stats st = q4_bitcache_get_stats(snapshot);
                vstats->sync_miss_pread_calls += st.pread_calls;
                vstats->sync_miss_pread_bytes += st.pread_bytes;
                vstats->sync_miss_promoted += st.promoted;
            }
            timing = [self beginEncodeTiming];
            cb = [_queue commandBuffer];
            if (!cb) return reject(error,@"Could not create exact routed command buffer");
            const int status = q4_bitcache_encode_wait(cb, snapshot);
            if (status) return cache_error(error,@"Binding exact layer snapshot",status);
            const moe_split_buffers split = [self splitAtLayer:layer ready:q4_bitcache_ready_buffer(snapshot) draftMode:NO];
            q4_layer_gpu_range range = [self range:Q4_DECODE_RANGE_LAYER0 + layer timing:&timing];
            if (!q4_layer_encode_routed(cb, &model, &frame, tile, whole(_residual[cur ^ 1]), &split, _options.batchedMoE, range, error)) return NO;
            cur ^= 1;
            if (layer + 1 < _layerCount) {
                q4_layer_model nextModel;
                q4_layer_frame nextFrame = {0};
                if (![self prepareLayer:layer + 1 chunk:chunk command:cb model:&nextModel frame:&nextFrame residual:&cur
                              plePending:&plePending timing:&timing error:error]) return NO;
                if (prefix) [_txn bindPrefixFrame:&nextFrame layer:layer + 1];
                q4_layer_gpu_range nextRange = [self range:Q4_DECODE_RANGE_LAYER0 + layer + 1 timing:&timing];
                if (!q4_layer_encode_router(cb, &nextModel, &nextFrame, tile, _cursor, whole(_residual[cur]),
                                            (hc_slice){0}, nextRange, error)) return NO;
                if (![self finishRecoveryCommand:cb snapshot:snapshot timing:timing error:error]) return NO;
                q4_bitcache_wait_retired(snapshot);
                q4_bitcache_release(snapshot);
                snapshot = NULL;
                model = nextModel;
                frame = nextFrame;
            }
        }
        tile_result result = {.residual = cur};
        if (plePending && ![self waitForPLE:chunk error:error]) return NO;
        if (![self encodeHead:cb tokens:n logits:NO greedy:NO verify:YES result:&result timing:&timing error:error]) return NO;
        if (![self finishRecoveryCommand:cb snapshot:snapshot timing:timing error:error]) return NO;
        q4_bitcache_wait_retired(snapshot);
        q4_bitcache_release(snapshot);
        snapshot = NULL;
        if (prefix && ![_txn sealPrefixAfterCommand:cb error:error]) return NO;
        BOOL guarded = NO;
        if (![self inspectSplit:NULL tokens:n recovery:YES draftMode:NO guarded:&guarded error:error] || guarded)
            return reject(error,@"Exact self-spec verify triggered unexpected guard");
        memcpy(rows, result.decisions.contents, n * sizeof(*rows));
        if (!_options.prefixCommit) memcpy(_ids, ids, n * sizeof(*ids));
        _pendingHeavyReplay = NO;
        _pending = chunk;
        chunk = nil;
        _lastBuffer = _residual[result.residual];
        _lastTileCount = n;
        _trace.firstToken = _cursor; _trace.tokenCount = n; ++_trace.ordinal;
        _trace.verdicts = _verdictBuffer.contents; _trace.committed = NO;
        return YES;
    } @finally {
        if (snapshot) { q4_bitcache_wait_retired(snapshot); q4_bitcache_release(snapshot); }
        const uint64_t drainT0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        for (uint32_t i = 0; i < _draftPrefCount; ++i) {
            if (!_draftPrefCmds[i]) continue;
            (void)q4_bitcache_wait_reads(_draftPrefCmds[i]);
            if (vstats) {
                const q4_bitcache_stats pst = q4_bitcache_get_stats(_draftPrefCmds[i]);
                vstats->bg_prefetch_pread_calls += pst.pread_calls;
                vstats->bg_prefetch_pread_bytes += pst.pread_bytes;
                vstats->draft_routes_ready_hits += pst.ready_hits;
            }
            q4_bitcache_release(_draftPrefCmds[i]);
            _draftPrefCmds[i] = NULL;
        }
        _draftPrefCount = 0;
        for (unsigned l = 0; l < _layerCount; ++l) {
            if (!prefCmd[l]) continue;
            (void)q4_bitcache_wait_reads(prefCmd[l]);
            if (vstats) {
                const q4_bitcache_stats pst = q4_bitcache_get_stats(prefCmd[l]);
                vstats->bg_prefetch_pread_calls += pst.pread_calls;
                vstats->bg_prefetch_pread_bytes += pst.pread_bytes;
                vstats->draft_routes_ready_hits += pst.ready_hits;
            }
            q4_bitcache_release(prefCmd[l]);
            prefCmd[l] = NULL;
        }
        if (vstats) vstats->bg_drain_wait_ns += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - drainT0;
        hc_set_b1_fusion_scope(previousHC);
        q4_affine_set_batch_enabled(previousBatch);
        q4_affine_set_b1_scope(previousB1);
        if (chunk) { [_edges finishChunk:chunk success:NO error:NULL]; [_txn invalidate]; _capacity = 0; }
    }
}
@end
