#ifndef M1MOE_RUNTIME_DFLASH2_DECODE_H
#define M1MOE_RUNTIME_DFLASH2_DECODE_H

/* Greedy speculative decoding runner: Q4Decoder advances the target, DFlash2 proposes.
 *
 * The round protocol is the host driver of src/draft/spec_loop.c (sd_decode), the same one Q4SpecRunner uses for the
 * bundled MTP head: plan, sync, begin, propose, one target pass over [pending, d_0 .. d_{k-1}], exact greedy verdict
 * (sd_verify), resolve(keep), emit. Emitted tokens are always the target's own argmax; the draft decides only how many
 * come out of a pass. Optional causal mode uses one append per already confirmed
 * greedy input instead of verifying a tentative batch. Optional adaptive K probes
 * after a cooldown of no-draft rounds; callback or ledger errors are still fatal.
 * Adaptive mode on a causal target uses plain K=0 without draft or tap work.
 *
 * Round fusion: when the draft implements the combined appendContext:...thenProposeAnchor: call (and
 * combinedRoundAppend is on) the sync callback only validates the retained taps and holds them; the propose
 * callback then appends and proposes in one drafter submission. Nothing touches the target between the two
 * callbacks, and any other target work (verify, causal advance) first flushes held taps through a standalone append,
 * so the drafter always sees the same committed rows in the same order as the unfused runner.
 *
 * DFlash2 state: the drafter attends to a K/V context built from the target's COMMITTED taps (HC mixed attention
 * reads at layers 20/24/28/32/36), one row per committed position. This runner enables tap capture on the target,
 * ingests the taps of each physical prefill tile (so the drafter sees the whole prompt from position 0) and, before
 * each round, the retained taps from the previous resolve. Tentative suffix rows never reach the drafter.
 * The anchor is the pending token at position
 * contextLength == committed positions; propose is stateless with respect to the drafter context, so a rejected
 * proposal needs no draft rollback and the draft is not a ledger component (only the target is).
 *
 * Nothing in this file measures a model: speed and acceptance claims need real runs. */

#import "mtp_decode.h"
#import "../draft/dflash2.h"

NS_ASSUME_NONNULL_BEGIN

/* The part of Q4Decoder the runner uses for taps; tests supply a host model with the same contract. */
@protocol Q4DFlash2Target <Q4SpecTarget>
- (BOOL)setDFlash2TapCaptureEnabled:(BOOL)enabled error:(NSError **)error;
- (BOOL)getDFlash2TargetTaps:(q4_dflash2_target_taps *)out;
@optional
@property(nonatomic, readonly) uint32_t streamPrefillTapLimit;
- (void)releaseTransientPrefillTaps;
- (BOOL)getSplitDemandCountsHits:(uint64_t *_Nullable)hits fills:(uint64_t *_Nullable)fills;
- (BOOL)append:(const uint32_t *)ids count:(uint32_t)count capturingPrefix:(uint32_t)length
        greedy:(uint32_t *_Nullable)lastID error:(NSError **)error;
- (BOOL)restoreSessionPrefix:(uint32_t)length error:(NSError **)error;
- (void)discardSessionPrefix;
@end

@interface Q4Decoder (Q4DFlash2Target) <Q4DFlash2Target>
@end

/* The part of Q4DFlash2 the runner uses. */
@protocol Q4DFlash2Draft <NSObject>
@property(nonatomic, readonly) uint32_t contextLength;
@property(nonatomic, readonly) uint32_t contextStart;
- (BOOL)resetWithError:(NSError *_Nullable *_Nullable)error;
- (BOOL)appendContext:(const q4_dflash2_target_taps *)taps appended:(uint32_t *_Nullable)appended
                error:(NSError *_Nullable *_Nullable)error;
- (BOOL)proposeAnchor:(uint32_t)anchor count:(uint32_t)count tokens:(uint32_t *)tokens
                error:(NSError *_Nullable *_Nullable)error;
@optional
@property(nonatomic, readonly) uint32_t ringCapacity;
- (BOOL)saveSessionPrefix:(uint32_t)length error:(NSError *_Nullable *_Nullable)error;
- (void)discardSessionPrefix;
- (BOOL)rewindSessionPrefix:(uint32_t)length error:(NSError *_Nullable *_Nullable)error;
/* Append the committed taps and propose in one drafter submission. Same contract as the two calls in order; the
 * runner uses it for the retained taps of the previous resolve when the draft implements it. */
- (BOOL)appendContext:(const q4_dflash2_target_taps *)taps appended:(uint32_t *_Nullable)appended
    thenProposeAnchor:(uint32_t)anchor count:(uint32_t)count tokens:(uint32_t *)tokens
                error:(NSError *_Nullable *_Nullable)error;
@end

@interface Q4DFlash2 (Q4DFlash2Draft) <Q4DFlash2Draft>
@end

typedef struct {
    int stop;                        /* sd_stop_reason */
    uint64_t n_tokens;               /* generated tokens, first included */
    uint64_t rounds;                 /* draft/target cycles, not physical passes in causal mode */
    uint64_t drafted, matched, emitted, verified_inputs; /* sd_decode_stats */
    uint64_t matched_hist[Q4_SPEC_MAX_DRAFT + 1];        /* draft-carrying rounds by number of matching drafts */
    uint64_t no_draft_rounds;        /* tail or adaptive K=0; rounds == sum(matched_hist) + no_draft_rounds */
    uint64_t target_prefill_passes;  /* decoder appends issued for the prompt */
    uint64_t target_decode_passes;   /* physical verifies or canonical B1 appends */
    uint64_t target_replay_rounds;   /* resolves which executed an accepted-prefix forward pass */
    uint64_t context_appends;        /* appendContext calls that had rows to add */
    uint64_t adaptive_fallbacks, adaptive_b1_rounds, adaptive_probe_rounds, adaptive_reenables, adaptive_half_rounds;
    uint64_t context_rows;           /* committed rows the drafter actually added (prefill + rounds) */
    uint64_t propose_calls;
    /* Indexed by actual width; EOS/remaining-budget tails must not enter full-width averages. */
    uint64_t propose_count[Q4_SPEC_MAX_DRAFT + 1], verify_count[Q4_SPEC_MAX_BATCH + 1];
    double propose_wall_s[Q4_SPEC_MAX_DRAFT + 1], verify_wall_s[Q4_SPEC_MAX_BATCH + 1];
    uint32_t context_start;          /* first position the drafter holds (0 = whole prompt) */
    uint32_t context_length;         /* drafter context end; may lag the final committed position */
    double prefill_s, decode_s;      /* wall clock of prompt prefill (target + context ingest) and of the generation loop */
    double target_verify_s, target_resolve_s, context_s, propose_s; /* inside decode_s (context_s also covers prefill ingest) */
    /* Round fusion: fused_calls rounds appended and proposed in one drafter call; their wall time is inside propose_s
     * (not context_s) and propose_wall_s[k]. prefill_context_s is the part of context_s spent on prompt chunks. */
    uint64_t fused_calls;
    double fused_s, prefill_context_s;
} Q4DFlash2Stats;

@interface Q4DFlash2Runner : NSObject
- (instancetype)init NS_UNAVAILABLE;
/* target/draft identities are compared byte for byte (sd_draft_check); sha256 is 64 lowercase hex digits of the
 * draft artifact. */
- (instancetype)initWithTarget:(id<Q4DFlash2Target>)target draft:(id<Q4DFlash2Draft>)draft
                targetIdentity:(NSString *)targetIdentity draftIdentity:(NSString *)draftIdentity
                     draftName:(NSString *)draftName artifactSHA256:(NSString *)artifactSHA256 NS_DESIGNATED_INITIALIZER;

/* Speculative generation. out holds options.max_new tokens (n_tokens valid). By default reset both models
 * on every call. Tap capture is scoped to this call. options.k = proposal ceiling, 1...7.
 * Causal mode's target.advance is the same one-token append used by plain greedy. */
- (BOOL)generate:(const uint32_t *)prompt count:(uint32_t)count options:(Q4SpecOptions)options
          output:(uint32_t *)out stats:(Q4DFlash2Stats *)stats error:(NSError *_Nullable *_Nullable)error;
/* One dictionary per speculative round of the last -generate when options.trace was set:
 * committed, pending, drafts[], target[], matched. */
@property(nonatomic, readonly) NSArray<NSDictionary *> *roundTrace;
@property(nonatomic, copy, nullable) NSString *trellisDumpPath;
@property(nonatomic, assign) uint32_t trellisPromptIndex;
/* Use the draft's combined append+propose for round syncs (default YES). NO keeps the two separate calls. */
@property(nonatomic) BOOL combinedRoundAppend;

/* Opt-in, serialized single-conversation use. The runner must exclusively own both models.
 * Prefer strict extensions of the full committed history. The last emitted token
 * is pending and must be prefilled again.
 * Changing capacity, cancelling or failing invalidates the history. Zero disables retention. */
@property(nonatomic) uint32_t sessionCapacity;
/* Optional absolute boundary inside the original prefill, e.g. the first user
 * message. Budget for capture and for the replacement suffix. Zero disables
 * checkpoints, preserving strict extensions. Only exact IDs authorize reuse. */
@property(nonatomic) uint32_t sessionPrefixTokens;
@property(nonatomic, readonly) uint32_t cachedPromptTokens;
- (void)invalidateSession;
/* Return NO to cancel. A NULL, zero-length call polls before a prefill chunk.
 * The burst pointer is borrowed until return. Do not re-enter the runner. */
@property(nonatomic, copy, nullable) BOOL (^tokenHandler)(const uint32_t *_Nullable tokens, uint32_t count);
@end

NS_ASSUME_NONNULL_END
#endif
