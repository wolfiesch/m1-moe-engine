#ifndef M1MOE_RUNTIME_SELF_SPEC_DECODE_H
#define M1MOE_RUNTIME_SELF_SPEC_DECODE_H

/* 2-bit fast-tile self-speculative decoding runner and split-cache regime selector.
 *
 * Unlike external drafters (MTP / DFlash2), 2-bit self-speculation reuses the target's already-resident
 * hi2 bit-plane (plus cached lo2 hits in InMemory mode) with zero extra draft weight RAM, then verifies
 * [pending, d_0 .. d_{k-1}] with exact 4-bit weights and exact greedy verdict (sd_verify). Emitted
 * tokens are bitwise identical to single-token plain exact decoding.
 *
 * Regime selection from split-cache low-plane slot capacity:
 *   - slots < 350:       Pure2 (hi2-only draft avoids S3-FIFO eviction churn on tiny slabs; la=1)
 *   - 350 <= slots < 1600: InMemory (frozen slab hits + hi2 misses; la=1 fits S3-FIFO small queue)
 *   - 1600 <= slots <= 2800: InMemory (la=2)
 *   - slots > 2800 or non-split-exact: Plain (single-token exact decode; full-backbone draft cannot
 *     beat mostly-resident plain exact)
 */

#import "mtp_decode.h"
#include "../draft/spec_verify.h"

NS_ASSUME_NONNULL_BEGIN

enum {
    Q4_SELFSPEC_PURE2_MAX_SLOTS = 350,
    Q4_SELFSPEC_LA1_MAX_SLOTS = 1600,
    Q4_SELFSPEC_MAX_SLOTS = 2800,
    Q4_SELFSPEC_DEFAULT_MIN_K = 2,
    Q4_SELFSPEC_DEFAULT_INIT_K = 4,
    Q4_SELFSPEC_DEFAULT_MAX_K = Q4_SPEC_MAX_DRAFT,
    Q4_SELFSPEC_DEFAULT_DRAFT_TOP_K = Q4_ROUTER_K
};

typedef NS_ENUM(uint32_t, Q4SelfSpecRegime) {
    Q4SelfSpecRegimePlain = 0,
    Q4SelfSpecRegimePure2 = 1,
    Q4SelfSpecRegimeInMemory = 2
};

typedef NS_ENUM(uint32_t, Q4SelfSpecPolicy) {
    Q4SelfSpecPolicyAuto = 0,
    Q4SelfSpecPolicyPlain = 1,
    Q4SelfSpecPolicyPure2 = 2,
    Q4SelfSpecPolicyInMemory = 3
};

typedef struct {
    Q4SelfSpecRegime regime;
    BOOL in_memory_draft;
    BOOL adaptive_k;
    uint32_t min_k;
    uint32_t init_k;
    uint32_t max_k;
    uint32_t lookahead;
    uint32_t draft_top_k;
} q4_self_spec_plan;

#ifdef __cplusplus
extern "C" {
#endif

/* Deterministic regime selector. Returns Plain when !split_exact_capable or max_k_cap == 0. */
q4_self_spec_plan q4_self_spec_select_regime(Q4SelfSpecPolicy policy,
                                             BOOL split_exact_capable,
                                             uint32_t split_low_slots,
                                             uint32_t max_k_cap);
const char *q4_self_spec_regime_name(Q4SelfSpecRegime regime);
const char *q4_self_spec_policy_name(Q4SelfSpecPolicy policy);

#ifdef __cplusplus
}
#endif

/* The part of Q4Decoder used by Q4SelfSpecRunner; tests supply a host mock with the same contract. */
@protocol Q4SelfSpecTarget <Q4SpecTarget>
@property(nonatomic, readonly) BOOL selfSpecDraftEnabled;
@property(nonatomic) BOOL selfSpecInMemoryDraft;
- (void)getMemoryFootprint:(q4_decoder_memory *)out;
- (BOOL)selfSpecDraftBeginWithMaxK:(uint32_t)maxK error:(NSError *_Nullable *_Nullable)error;
- (BOOL)selfSpecDraftStep:(uint32_t)inputID greedy:(uint32_t *)outID
                   routes:(q4_bitcache_key *_Nullable)outRoutes40x8 error:(NSError *_Nullable *_Nullable)error;
- (BOOL)selfSpecVerifyInputs:(const uint32_t *)ids count:(uint32_t)n argmax:(uint32_t *)rows
            draftKeysByLayer:(const q4_bitcache_key *_Nullable)keys stride:(uint32_t)stride
                      counts:(const uint32_t *_Nullable)counts lookahead:(uint32_t)lookahead
                       stats:(q4_selfspec_verify_stats *_Nullable)vstats error:(NSError *_Nullable *_Nullable)error;
@end

@interface Q4Decoder (Q4SelfSpecTarget) <Q4SelfSpecTarget>
@end

typedef struct {
    Q4SelfSpecPolicy policy;       /* Auto (default), Plain, Pure2, or InMemory */
    uint32_t max_new;              /* tokens to generate including the first (>= 1) */
    const int32_t *_Nullable eos;  /* stop token IDs (included in output); NULL/0 for fixed count */
    uint32_t n_eos;
    uint32_t k_override;           /* 0 = plan default; 1..7 overrides max_k (and fixed k if non-adaptive) */
    uint32_t min_k_override;       /* 0 = plan default; 1..7 overrides adaptive min_k */
    int32_t adaptive_override;     /* <0 = plan default; 0 = fixed k; >0 = adaptive k */
    int32_t lookahead_override;    /* <0 = plan default; 0..40 overrides verify prefetch lookahead */
    BOOL trace;                    /* record one dictionary per round in -roundTrace */
} Q4SelfSpecOptions;

static inline Q4SelfSpecOptions Q4SelfSpecOptionsDefault(uint32_t max_new) {
    return (Q4SelfSpecOptions){
        .policy = Q4SelfSpecPolicyAuto,
        .max_new = max_new,
        .adaptive_override = -1,
        .lookahead_override = -1,
    };
}

typedef struct {
    q4_self_spec_plan plan;
    uint32_t split_low_slots;
    int stop;
    uint64_t n_tokens;
    uint64_t rounds;
    uint64_t drafted, matched, emitted, verified_inputs;
    uint64_t matched_hist[Q4_SPEC_MAX_DRAFT + 1];
    uint64_t no_draft_rounds;
    uint64_t target_prefill_passes;
    uint64_t target_decode_passes;
    uint64_t target_replay_rounds;
    uint64_t bg_prefetch_pread_calls, bg_prefetch_pread_bytes;
    uint64_t draft_routes_submitted, draft_routes_ready_hits;
    uint64_t sync_miss_pread_calls, sync_miss_pread_bytes, sync_miss_promoted;
    uint64_t bg_drain_wait_ns, sync_miss_wait_ns;
    double prefill_s, decode_s;
    double draft_s, verify_s, resolve_s;
} Q4SelfSpecStats;

@interface Q4SelfSpecRunner : NSObject
- (instancetype)init NS_UNAVAILABLE;
- (instancetype)initWithTarget:(id<Q4SelfSpecTarget>)target NS_DESIGNATED_INITIALIZER;

/* Select the effective plan for this target and options without running generation. */
- (BOOL)resolvePlanForOptions:(Q4SelfSpecOptions)options plan:(q4_self_spec_plan *)outPlan
                        slots:(uint32_t *_Nullable)outSlots error:(NSError *_Nullable *_Nullable)error;

/* Generate up to options.max_new tokens into out (capacity >= options.max_new). */
- (BOOL)generate:(const uint32_t *)prompt count:(uint32_t)count options:(Q4SelfSpecOptions)options
          output:(uint32_t *)out stats:(Q4SelfSpecStats *)stats error:(NSError *_Nullable *_Nullable)error;

@property(nonatomic, readonly) NSArray<NSDictionary *> *roundTrace;
@end

NS_ASSUME_NONNULL_END
#endif
