#import "edges.h"
#import "../kernels/moe.h"
#import "../cache/bitcache.h"
#import "../layer.h"

enum {
    Q4_DFLASH2_TAP_COUNT = 5,
    Q4_DFLASH2_FEATURE_HC_MIXED_ATTN_READ = 1
};

/* Keep the low-memory tapped path small. Dense prefill budgets the five extra
 * tap planes so it can stream the same expert set once for plain and draft. */
static inline uint32_t q4_stream_prefill_limit(BOOL taps, BOOL dense) {
    return taps && !dense ? 1536u : 3072u;
}

/* Only enable routed CPU work where the shared expert leaves enough CPU time
 * beside the GPU. On Apple10, the FP16 GPU products are much faster. */
static inline BOOL q4_stream_cpu_routed(id<MTLDevice> device, NSUInteger rows, BOOL wholeExpertLRU) {
#if defined(__aarch64__)
    return wholeExpertLRU && rows >= 2048 && [device.name isEqualToString:@"Apple M4 Pro"];
#else
    return NO;
#endif
}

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

/* Whole-expert prefetch policy (lockstep exact + wholeExpertLRU only). It changes
 * which experts are resident and when, never which experts a layer computes. */
typedef NS_ENUM(uint32_t, Q4DecoderWholePrefetch) {
    Q4DecoderWholePrefetchOff = 0,
    Q4DecoderWholePrefetchLookahead,      /* router of layer L+d on layer L's MoE input */
    Q4DecoderWholePrefetchLookaheadRemix  /* router of layer L+d on layer L+d's own HC mix of layer L's residual */
};

enum {
    Q4_WHOLE_PREFETCH_MAX_DEPTH = 4,
    Q4_DECODER_LAYERS = 40,
    Q4_DECODER_MAX_TILE = 512,
    /* Exact event lane: bit N denotes a physical Bn tile; bits 1..8 cover every B1 decode and
     * verify width up to Q4_NATIVE_TRANSACTION_MAX. Multirow admission applies only to verify;
     * prefill and partial-resolve replay stay legacy. */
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
    uint32_t splitIoWorkers;         /* split only: low-plane read threads; 0 selects 4, maximum 32 */
    BOOL finalTailMMA;              /* opt-in on M4/M5 Pro; full-row B4–8 verify, selected HC-up and head only */
    BOOL forceExactSplit;           /* split-exact only: lockstep per-layer exact fetch, no causal prefetch */
    BOOL enableSelfSpecDraft;       /* split-exact only: allocate high_present so 1-tok drafts can fall back to hi2 */
    float selfSpecDraftMidpointGain; /* 0.0 -> 1.0f; nonzero overrides draft hi2 midpoint gain */
    BOOL selfSpecInMemoryDraft;     /* self-spec draft: freeze(0, 40) to reuse all cached lo2 hits + hi2 misses */
    uint32_t selfSpecDraftPrefetchLayers; /* 0=off, 1..40=async prefetch routed lo2 right after each draft step */
    uint32_t selfSpecDraftTopK;          /* 0 or 8=all top-8; 1..7=compute top-k experts in draft while still classifying 8 */
    BOOL mmapExperts;               /* resident mode only: mmap expert files instead of preading into shared buffers */
    BOOL allowOSCache;              /* split mode: omit F_NOCACHE(1) so OS unified buffer cache participates */
    BOOL noAppLRU;                  /* lockstep exact: retain low slots only while the routed tile uses them */
    BOOL wholeExpertLRU;            /* lockstep exact: cache paired high/low slots rather than resident high */
    BOOL perLayerLRU;               /* with wholeExpertLRU: equal slot quota per layer, same total slot count */
    /* Opt-in, requires wholeExpertLRU; zero fields select the default in parentheses. */
    Q4DecoderWholePrefetch wholePrefetch;
    uint32_t wholePrefetchDepth;      /* layers ahead, 1..4 (1) */
    uint32_t wholePrefetchMaxLive;    /* prefetched slots not yet consumed, per forward (64) */
    uint32_t wholePrefetchBgWorkers;  /* concurrent background reads (IO workers - 2, at least 1) */
    uint32_t wholePrefetchMaxRows;    /* tiles with more rows skip prefetch (5) */
    uint32_t wholePrefetchTopK;       /* predicted experts kept per row, 1..8 (8) */
    /* Whole-expert LRU only, default off: let macOS memory pressure (or a script) resize the cache between
     * tiles. Zero fields select: warn fraction 0.25, floor tileLimit*8 slots, regrow step 0.10 of capacity
     * per 2.0 s. pressureScript (borrowed during init) replaces the OS source; see pressure_policy.h. */
    BOOL pressureAdapt;
    BOOL pressureGrow;              /* opt in to growth beyond the startup budget */
    BOOL backgroundGrowth;
    uint32_t growthTile, growthSlots;
    float pressureWarnFraction;
    uint32_t pressureFloorSlots;
    float pressureRegrowStep;
    float pressureRegrowIntervalS;
    const char *pressureScript;
    BOOL commitOnlyLo2;             /* split only: append canonical tokens and fence prior low reads before snapshots */
    uint32_t exactRecoveryCBLayers;    /* 0 = legacy, 10–40 = layers per event-gated CB */
    uint32_t exactRecoveryCBWidthMask; /* 0 uses Q4_DECODER_EXACT_EVENT_WIDTH_MASK when enabled; otherwise subset */
    /* Event recovery only. An Apple GPU slows down within a millisecond of
     * going idle and needs several milliseconds of work to speed up again,
     * so every layer step after an expert read runs slow. gateWarm keeps a
     * few small arithmetic-only buffers in flight on a second queue while the
     * host reads; gatePoll busy-waits for the router event rather than
     * sleeping through it. Both leave model state untouched. They trade
     * GPU power during reads, and one spinning core during GPU work, for
     * decode time. Zero shape fields select the default in parentheses. */
    BOOL gateWarm, gatePoll;
    uint32_t gateWarmThreads;    /* GPU threads per warm buffer, 32..262144 (4096) */
    uint32_t gateWarmIterations; /* FMA steps per thread, 1..1000000 (2000) */
    uint32_t gateWarmDepth;      /* warm buffers in flight, 1..8 (2) */
    BOOL fusedVerifyLayers;         /* opt in outside the resident batched-affine route, which enables this automatically */
    BOOL noStreamPrefill;           /* disable layer-major streaming prefill on lockstep split-exact (enabled by default) */
    BOOL streamBase;                /* dense tapped chunks and routed CPU prefill */
    uint32_t streamWindow;           /* 2 or 3 layers including the current one; 0 keeps batch-time read-ahead */
    /* Streaming prefill chunks without whole-layer read-ahead (short chunks, pressure, few slots): read each layer's
     * later routed batches ahead, exactly the experts those batches name, into free or cold slots while earlier
     * batches run. Changes only when expert reads start, never which weights a batch reads or the demand slot budget. */
    BOOL selectivePrefill;
    uint32_t specIndirectChunkLayers; /* 0 = off, 1–40 = fixed layers/chunk, Q4_DECODER_SPEC_INDIRECT_AUTO = adaptive */
} q4_decoder_options;
enum { Q4_DECODER_SPEC_INDIRECT_AUTO = 0xffffffffu };
/* The streaming prefill runs the DeltaNet z product of a chunk of at least this many tokens on the CPU beside the GPU
 * (dense prefill only), unless M1MOE_STREAM_CPU_Z=0. */
enum { Q4_DECODER_STREAM_CPU_Z_MIN_TOKENS = 1024 };
BOOL q4_decoder_stream_cpu_z_enabled(void);

/* Prediction quality per lookahead distance d=1..depth (index d-1). pred_keys are
 * the unique experts a target layer's prediction asked the cache for; pred_hits
 * those the true router then selected; actual_keys the unique experts the true
 * router selected at layers that had a prediction of that distance. */
typedef struct {
    uint32_t mode, depth, max_rows, top_k;    /* effective policy after defaults */
    uint64_t tiles, tiles_skipped_rows;
    uint64_t lookahead_encodes, issue_calls, issue_errors, issue_ns, demand_wait_ns;
    uint64_t pred_layers[Q4_WHOLE_PREFETCH_MAX_DEPTH], pred_keys[Q4_WHOLE_PREFETCH_MAX_DEPTH];
    uint64_t pred_hits[Q4_WHOLE_PREFETCH_MAX_DEPTH], actual_keys[Q4_WHOLE_PREFETCH_MAX_DEPTH];
    q4_slab_prefetch_stats slab;
} q4_decoder_whole_prefetch;

typedef struct {
    uint64_t bg_prefetch_pread_calls, bg_prefetch_pread_bytes;
    uint64_t sync_miss_pread_calls, sync_miss_pread_bytes, sync_miss_promoted;
    uint64_t sync_miss_wait_ns, bg_drain_wait_ns;
    uint64_t draft_routes_submitted, draft_routes_ready_hits;
} q4_selfspec_verify_stats;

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
    uint64_t exact_ready_hits, exact_demand_fills; /* unique routed keys per layer tile */
    uint64_t exact_promoted; /* exact reads that overtook an unstarted prefetch of the same expert */
    uint64_t exact_route_waits, exact_route_wait_ns, exact_low_publication_ns;
    /* gateWarm and gatePoll: warm buffers completed and their GPU time
     * (buffers still in flight at the last gate are not yet counted), and
     * router events that arrived while polling. */
    uint64_t gate_warm_buffers, gate_warm_gpu_ns, exact_route_poll_hits;
    /* Event-gated layers with GPU ranges on, per layer: GPU time in the
     * attention+router pass, blocked at the router-to-low gate (host route
     * gather, low-plane IO and both event crossings), and in the routed
     * expert pass. The gap separates one layer's expert pass from the next
     * layer's router pass. */
    uint64_t gpu_gate_samples, gpu_gate_gap_ns;
    uint64_t gpu_gate_router_ns[Q4_DECODER_LAYERS], gpu_gate_idle_ns[Q4_DECODER_LAYERS], gpu_gate_routed_ns[Q4_DECODER_LAYERS];
    /* With stage timestamps on as well, by layer kind (0 DeltaNet, 1 sparse
     * attention): GPU time in each q4_layer_stage, and in attention between
     * the mix and residual stages. */
    uint64_t gpu_stage_samples[2], gpu_stage_ns[2][Q4_LAYER_STAGES], gpu_stage_attention_ns[2];
    uint64_t exact_event_width_tiles[Q4_DECODER_EXACT_EVENT_WIDTH_COUNT]; /* completed event tiles by physical width */
    uint64_t split_layer_steps, split_token_layer_steps; /* initial research verdicts inspected, before replay */
    uint64_t heavy_layer_steps, heavy_token_layer_steps, heavy_candidate_tiles, heavy_replay_tiles;
    uint64_t exact_recovery_tiles, exact_recovery_layer_steps, exact_prefix_replay_tiles;
    uint64_t stream_prefill_chunks, stream_prefill_tokens, stream_prefill_batches;
    uint64_t stream_ahead_layers, stream_ahead_reads; /* admitted whole layers and newly queued expert reads */
    uint64_t stream_early_layers, stream_early_refused; /* next-layer admissions and refusals during attention */
    uint64_t stream_early_reads;      /* newly queued reads from early admissions */
    uint64_t stream_join_ns;          /* streaming expert seal waits only, included in cache_join_ns */
    uint64_t stream_phase1_gpu_ns, stream_phase1_host_ns; /* attention + router + shared expert, one buffer per layer */
    uint64_t stream_route_host_ns, stream_batch_host_ns;  /* CPU route grouping; routed expert batches incl. their reads */
    uint64_t stream_phase3_gpu_ns;                        /* GPU time of the routed expert batches (command buffer wall) */
    uint64_t stream_cpu_z_busy_ns, stream_cpu_z_layers;   /* CPU time spent in the DeltaNet z products; layers that ran them */
    uint64_t stream_cpu_shared_jobs, stream_cpu_shared_busy_ns; /* shared expert jobs on the CPU; their run time */
    uint64_t stream_cpu_shared_start_ns;  /* host submit to job start, summed */
    uint64_t stream_cpu_shared_slack_ns, stream_cpu_shared_critical; /* job end to the last batch's GPU end, summed; layers where it is under 1 ms */
    uint64_t split_rank_routes[Q4_ROUTER_K], split_rank_misses[Q4_ROUTER_K], split_rank_midpoints[Q4_ROUTER_K];
    uint64_t gpu_range_ticks[Q4_DECODE_RANGES], gpu_range_samples[Q4_DECODE_RANGES];
    BOOL gpu_ranges_available;
} q4_decoder_profile;

typedef struct {
    uint64_t metal_allocated_bytes, process_phys_footprint_bytes;
    uint64_t split_high_bytes, split_low_bytes, split_cache_charged_bytes, split_low_slots;
    uint64_t split_slot_capacity; /* backing limit, including inactive slots */
    uint64_t split_layer_quota, split_layer_evictions[3]; /* perLayerLRU: quota; own, reclaimed, borrowed evictions */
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

@class Q4DenseAffine, Q4DenseExperts;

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
/* Give each stage of an event-gated layer its own encoder and timestamp
 * pair. Takes effect with GPU ranges on; the extra encoders perturb timing,
 * so compare the stage sum against a ranges-only run. */
- (void)setGPUStageProfilingEnabled:(BOOL)enabled;
- (void)clearStepProfile;
- (BOOL)getStepProfile:(q4_decoder_profile *)out;
/* Mark end of prompt prefill so prefill and decode profiles can be reported separately. */
- (void)markPrefillProfileEnd;
- (BOOL)getPrefillStepProfile:(q4_decoder_profile *)out;
- (BOOL)getDecodeStepProfile:(q4_decoder_profile *)out;
- (BOOL)getMemoryFootprint:(q4_decoder_memory *)out;
/* Cumulative split-exact expert cache demand hits and disk fills (always tracked,
 * independent of step profiling). Returns NO outside split modes. */
- (BOOL)getSplitDemandCountsHits:(uint64_t *)hits fills:(uint64_t *)fills;
/* NO unless wholePrefetch is on; counters are cleared with clearStepProfile. */
- (BOOL)getWholePrefetchStats:(q4_decoder_whole_prefetch *)out;
/* Startup only, not cleared with the per-step profile. NO if no seed was supplied. */
- (BOOL)getLo2SeedStartup:(q4_decoder_seed_startup *)out;
/* Opt-in expert access trace (borrowed, NULL clears). Exact-recovery tiles only; the default path is unchanged. */
- (void)setExpertTrace:(q4_xtrace *)trace;
/* Opt-in: on long streaming-prefill chunks, attention projections run as dense FP32 GEMMs through dense, and
 * routed experts serving enough tokens of a batch through experts. experts may be nil and is used only together
 * with dense; a nil dense clears both. Each object holds private GPU memory once used. Sums are reassociated
 * relative to the tile kernels. Set between turns only. */
- (void)setPrefillDense:(Q4DenseAffine *)dense experts:(Q4DenseExperts *)experts;
/* Pressure adaptation (options.pressureAdapt). The cache is resized only at the top of a tile, where no
 * command buffer is in flight and no slot is leased. nil / no-ops when adaptation is off. */
- (void)resetPressureClock;
- (void)flushPressure;
- (NSDictionary *)pressureReport;
@property(nonatomic, readonly) BOOL usesCalibratedMidpointGain;
/* Split modes only. Read before the next decode mutation. A verification
 * trace is tentative until keep-all; keep-zero invalidates a pending trace. */
- (BOOL)getSplitRouteTrace:(q4_decoder_route_trace *)out;
/* Proof-only committed-cache readback; waits for queued committed reads
 * and copies all READY keys in MRU-first order. Capacity >= split_slot_capacity. */
- (BOOL)copyCommittedLowLRU:(uint32_t *)keys capacity:(size_t)capacity count:(size_t *)count error:(NSError **)error;
@property(nonatomic, readonly) uint32_t vocabSize;
@property(nonatomic, readonly) BOOL finalTailMMAAvailable; /* requested and both selected PSOs available */
- (BOOL)resetWithCapacity:(uint32_t)capacity error:(NSError **)error;
/* Optional absolute chat boundary for tapped streaming prefill. Use the same
 * boundary on fresh and checkpointed turns, independently of cache policy. */
@property(nonatomic) uint32_t streamPrefixBoundary;
/* Extra host storage for stable-prefix expert dispatch, beyond sessionPrefixBytes. */
@property(nonatomic, readonly) NSUInteger sessionRouteBytes;
/* Capture a boundary inside a single streaming append (absolute position
 * after the last retained token). Reserve sessionPrefixBytes until discard
 * or reset; no target tile is split at the boundary. */
@property(nonatomic, readonly) NSUInteger sessionPrefixBytes;
- (BOOL)append:(const uint32_t *)ids count:(uint32_t)count capturingPrefix:(uint32_t)length
        greedy:(uint32_t *)lastID error:(NSError **)error;
- (BOOL)restoreSessionPrefix:(uint32_t)length error:(NSError **)error;
- (void)discardSessionPrefix;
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
/* Waits for work resolveKeeping: left on the queue (a partial-prefix restore) and reports its failure.
 * Call once a generation ends; later calls into the decoder also drain it first. */
- (BOOL)finishPendingWork:(NSError **)error;
/* Self-speculation support (SplitExact + enableSelfSpecDraft). */
@property(nonatomic, readonly) BOOL selfSpecDraftEnabled;
@property(nonatomic) BOOL selfSpecInMemoryDraft;
- (BOOL)pinLayersExact:(uint32_t)firstLayer count:(uint32_t)count error:(NSError **)error;
- (BOOL)selfSpecDraftBeginWithMaxK:(uint32_t)maxK error:(NSError **)error;
- (BOOL)selfSpecDraftStep:(uint32_t)inputID greedy:(uint32_t *)outID
                   routes:(q4_bitcache_key *)outRoutes40x8 error:(NSError **)error;
- (BOOL)selfSpecDraftRollback:(NSError **)error;
- (BOOL)selfSpecVerifyInputs:(const uint32_t *)ids count:(uint32_t)n argmax:(uint32_t *)rows
            draftKeysByLayer:(const q4_bitcache_key *)keys stride:(uint32_t)stride
                      counts:(const uint32_t *)counts lookahead:(uint32_t)lookahead
                       stats:(q4_selfspec_verify_stats *)vstats error:(NSError **)error;
@property(nonatomic, readonly) BOOL lastResolveReplayed; /* last successful resolve ran a nonempty prefix forward */
/* Last completed tile, before head mixing, [lastTileCount,4,H]. Borrowed
 * until the next append/verify/reset. After a zero-keep only the prior
 * final row is retained. Use the same queue for cooperating draft work. */
@property(nonatomic, readonly) hc_slice lastTileHidden;
@property(nonatomic, readonly) uint32_t lastTileCount;
/* Physical append tile width after a successful reset. Borrowed hidden/tap rows cover at most one tile. */
@property(nonatomic, readonly) uint32_t prefillTileLimit;
/* Nonzero when layer-major streaming prefill is active (macro-chunk limit plain / with taps). */
@property(nonatomic, readonly) uint32_t streamPrefillLimit;
@property(nonatomic, readonly) uint32_t streamPrefillTapLimit;
/* Immediately release any oversized transient tap buffer allocated by streaming prefill. */
- (void)releaseTransientPrefillTaps;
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
