#import "edges.h"
#import "../kernels/moe.h"

enum {
    Q4_DFLASH2_TAP_COUNT = 5,
    Q4_DFLASH2_FEATURE_HC_MIXED_ATTN_READ = 1
};

/* Published target_layer_ids = [19,23,27,31,35]; gufo's Qwen4 checkpoint
 * convention uses config ID + 1 as the zero-based attention layer. Each
 * FP32 [tokenCount,hiddenSize] slice is its actual HC mixed read. */
typedef struct {
    uint32_t feature, firstToken, tokenCount, hiddenSize;
    BOOL committed;
    uint32_t layers[Q4_DFLASH2_TAP_COUNT];
    hc_slice reads[Q4_DFLASH2_TAP_COUNT];
} q4_dflash2_target_taps;

typedef NS_ENUM(uint32_t, Q4DecoderExpertMode) {
    Q4DecoderExpertResident = 0,
    Q4DecoderExpertSplitExact,
    Q4DecoderExpertSplitResearchMidpoint
};

enum {
    Q4_DECODER_LAYERS = 40,
    Q4_DECODER_MAX_TILE = 512,
    /* Exact event lane: bit N denotes a physical Bn tile (B1..B8 = 0x1FEu).
     * Multirow admission applies only to verify; prefill and partial-resolve
     * replay stay legacy. */
    Q4_DECODER_EXACT_EVENT_WIDTH_MASK = 0x1FEu,
    Q4_DECODER_EXACT_EVENT_WIDTH_COUNT = 9,
    Q4_DECODE_RANGE_INGRESS = 0,
    Q4_DECODE_RANGE_LAYER0 = 1,
    Q4_DECODE_RANGE_PLE = 41,
    Q4_DECODE_RANGE_HEAD = 42,
    Q4_DECODE_RANGES = 43
};

typedef struct {
    Q4DecoderExpertMode expertMode;
    BOOL batchedMoE;                 /* off by default; B1–3 still use control */
    BOOL batchedAffine;             /* independent multi-row candidate, applies at B>=4 */
    /* Opt-in, resident batchedAffine only: B4–8 trunk projections on MMA. Not
     * bitwise with B1, so verify can pick a different greedy token near ties. */
    BOOL denseMMA;
    BOOL deferredEngram;            /* overlap row I/O with encoding; exact recovery joins before PLE layer */
    BOOL b1Affine;                  /* independent, default off; one-row native FP32 affine only */
    uint32_t b1HCFusions;            /* optional 1u << HC_B1_*; down/up require b1Affine */
    /* Research split only: force 1.0 for A/B. Otherwise use per-layer gains
     * for the calibrated Qwen4 pack and 1.0 for other packs. */
    BOOL legacyMidpointGain;
    BOOL prefixCommit;              /* keep verified Delta/PLE prefix state instead of running the prefix again */
    BOOL heavyExact;                /* research only: replay a tile if any token-layer misses >=3/8 */
    const char *lo2SeedFile;          /* split only: ranked JSON file, borrowed during initialization */
    uint32_t tileLimit;              /* 0: resident/research 32, split exact 8 */
    uint64_t splitMemoryBudgetBytes; /* includes resident/high/low/cache metadata */
    uint64_t splitStateReserveBytes; /* base state/scratch charge; opt-in prefix arena is charged separately */
    BOOL finalTailMMA;              /* opt-in on M4/M5 Pro; full-row B4–8 verify, selected HC-up and head only */
    BOOL forceExactSplit;           /* split-exact only: lockstep per-layer exact fetch, no causal prefetch */
    BOOL commitOnlyLo2;             /* split only: append canonical tokens and fence prior low reads before snapshots */
    uint32_t exactRecoveryCBLayers;    /* 0 = legacy, 10–40 = layers per event-gated CB */
    uint32_t exactRecoveryCBWidthMask; /* 0 uses Q4_DECODER_EXACT_EVENT_WIDTH_MASK when enabled; otherwise subset */
    BOOL fusedVerifyLayers;         /* opt in outside the resident batched-affine route, which enables this automatically */
} q4_decoder_options;

typedef struct {
    uint64_t host_wall_ns, cpu_encode_ns, ple_join_ns, gpu_host_wait_ns, cache_join_ns, gpu_elapsed_ns;
    uint64_t command_buffers, gpu_host_waits, gpu_timestamped_buffers;
    uint64_t deferred_buffers, deferred_submit_delay_ns; /* after encode until rows ready for submit */
    uint64_t b1_affine_dispatches, b1_affine_head_range_dispatches;
    uint64_t final_hc_up_mma_dispatches, lm_head_mma_dispatches;
    uint64_t b1_hc_fusion_dispatches[HC_B1_FUSION_COUNT];        /* all attempts */
    uint64_t b1_hc_heavy_replay_dispatches[HC_B1_FUSION_COUNT];  /* subset in heavy reruns */
    uint64_t prefix_restore_buffers, prefix_replay_tiles;
    uint64_t tiles, tile_rows[Q4_DECODER_MAX_TILE+1], fast_split_tiles, split_replays, rollback_buffers;
    uint64_t exact_recovery_buffers, exact_pread_calls, exact_pread_bytes;
    uint64_t exact_route_waits, exact_route_wait_ns, exact_low_publication_ns;
    uint64_t exact_event_width_tiles[Q4_DECODER_EXACT_EVENT_WIDTH_COUNT]; /* completed event tiles by physical width */
    uint64_t split_layer_steps, split_token_layer_steps; /* initial research verdicts inspected, before replay */
    uint64_t heavy_layer_steps, heavy_token_layer_steps, heavy_candidate_tiles, heavy_replay_tiles;
    uint64_t exact_recovery_tiles, exact_recovery_layer_steps, exact_prefix_replay_tiles;
    uint64_t split_rank_routes[Q4_ROUTER_K], split_rank_misses[Q4_ROUTER_K], split_rank_midpoints[Q4_ROUTER_K];
    uint64_t gpu_range_ticks[Q4_DECODE_RANGES], gpu_range_samples[Q4_DECODE_RANGES];
    BOOL gpu_ranges_available;
} q4_decoder_profile;

typedef struct {
    uint64_t metal_allocated_bytes, process_phys_footprint_bytes;
    uint64_t split_high_bytes, split_low_bytes, split_cache_charged_bytes, split_low_slots;
    uint64_t prefix_checkpoint_bytes;
    uint64_t heavy_rollback_bytes;  /* Delta rollback arena covered by the base state reserve */
    BOOL process_phys_footprint_available;
} q4_decoder_memory;

typedef struct {
    uint64_t ranked_keys, slots_filled, pread_calls, pread_bytes, wall_ns;
} q4_decoder_seed_startup;

/* Borrowed after a successful split tile; verdicts shape is [40, layerStride]
 * and only the first tokenCount rows of each layer are valid. A reset uses
 * a fresh nonce; ordinal numbers completed tiles within that sequence. */
typedef struct {
    uint8_t split_id[16];
    uint64_t nonce, ordinal;
    uint32_t firstToken, tokenCount, layerStride;
    BOOL committed;
    const moe_split_verdict *verdicts;
} q4_decoder_route_trace;

/* Native 40-layer target. Resident exact weights are the default. One
 * active sequence, synchronous tile boundaries. Resident mode does not
 * transfer layer activations to the host. */
@interface Q4Decoder : NSObject
- (instancetype)init NS_UNAVAILABLE;
- (instancetype)initWithPackDirectory:(NSString *)path config:(NSDictionary *)textConfig
                               device:(id<MTLDevice>)device library:(id<MTLLibrary>)library
                                error:(NSError **)error;
- (instancetype)initWithPackDirectory:(NSString *)path config:(NSDictionary *)textConfig
                               device:(id<MTLDevice>)device library:(id<MTLLibrary>)library
                       splitDirectory:(NSString *)splitPath options:(q4_decoder_options)options
                                error:(NSError **)error NS_DESIGNATED_INITIALIZER;
/* Opt-in counters, cumulative until changed/cleared, no extra CBs or waits.
 * Range durations are native GPU counter ticks and are absent on devices
 * without stage sampling. Memory quantities cover different domains: do not
 * add device allocation bytes to task physical footprint. */
- (void)setStepProfilingEnabled:(BOOL)enabled gpuRanges:(BOOL)ranges;
- (void)clearStepProfile;
- (BOOL)getStepProfile:(q4_decoder_profile *)out;
- (BOOL)getMemoryFootprint:(q4_decoder_memory *)out;
/* Startup only, not cleared with the per-step profile. NO if no seed was supplied. */
- (BOOL)getLo2SeedStartup:(q4_decoder_seed_startup *)out;
@property(nonatomic, readonly) BOOL usesCalibratedMidpointGain;
/* Split modes only. Read before the next decode mutation. A verification
 * trace is tentative until keep-all; keep-zero invalidates a pending trace. */
- (BOOL)getSplitRouteTrace:(q4_decoder_route_trace *)out;
/* Proof-only committed-cache readback; waits for queued committed reads
 * and copies all READY keys in MRU-first order. Capacity >= split_low_slots. */
- (BOOL)copyCommittedLowLRU:(uint32_t *)keys capacity:(size_t)capacity count:(size_t *)count error:(NSError **)error;
@property(nonatomic, readonly) uint32_t vocabSize;
@property(nonatomic, readonly) BOOL finalTailMMAAvailable; /* requested and both selected PSOs available */
- (BOOL)resetWithCapacity:(uint32_t)capacity error:(NSError **)error;
/* Append real IDs to the current sequence. Return only the last position's
 * requested outputs. On error, reset before using the decoder again. */
- (BOOL)append:(const uint32_t *)ids count:(uint32_t)count logits:(float *)lastLogits
        greedy:(uint32_t *)lastID error:(NSError **)error;
/* Natural target argmax for [anchor, proposals...]. Up to eight inputs.
 * Resolve the batch before another append. `keep` counts consumed INPUTS,
 * not emitted tokens; zero restores the state before the anchor. */
- (BOOL)verifyInputs:(const uint32_t *)ids count:(uint32_t)count argmax:(uint32_t *)rows error:(NSError **)error;
/* Optional full FP32 [count,vocabSize] output from the same dispatch as argmax. */
- (BOOL)verifyInputs:(const uint32_t *)ids count:(uint32_t)count argmax:(uint32_t *)rows
               logits:(float *)logits error:(NSError **)error;
- (BOOL)resolveKeeping:(uint32_t)keep error:(NSError **)error;
@property(nonatomic, readonly) BOOL lastResolveReplayed; /* last successful resolve ran a nonempty prefix forward */
/* Last completed tile, before head mixing, [lastTileCount,4,H]. Borrowed
 * until the next append/verify/reset. After a zero-keep only the prior
 * final row is retained. Use the same queue for cooperating draft work. */
@property(nonatomic, readonly) hc_slice lastTileHidden;
@property(nonatomic, readonly) uint32_t lastTileCount;
/* Physical append tile width after a successful reset. Borrowed hidden/tap rows cover at most one tile. */
@property(nonatomic, readonly) uint32_t prefillTileLimit;
@property(nonatomic, readonly) id<MTLCommandQueue> queue;
@property(nonatomic, readonly) Q4NativeEdges *edges;
- (BOOL)lmHeadBuffer:(id<MTLBuffer> *)buffer view:(q4_affine_view *)view;
/* Off by default. Enable before append to observe that tile. Changing the
 * mode during pending verification is invalid. A reset clears old taps. */
- (BOOL)setDFlash2TapCaptureEnabled:(BOOL)enabled error:(NSError **)error;
/* Last captured tile, on this decoder's queue. Borrowed only until the next
 * append, verify, resolve, reset or capture toggle. Long appends expose only
 * their final internal tile. Pending verify is tentative (committed == NO).
 * Keep-all commits it, partial keep publishes exactly the retained rows, keep-zero
 * restores the previous committed tap tile (or no taps). */
- (BOOL)getDFlash2TargetTaps:(q4_dflash2_target_taps *)out;
@end
