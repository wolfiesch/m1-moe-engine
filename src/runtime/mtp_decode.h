#ifndef M1MOE_RUNTIME_MTP_DECODE_H
#define M1MOE_RUNTIME_MTP_DECODE_H

/* Greedy speculative decoding runner: the resident target (Q4Decoder) verifies, a Q4MTPDraft proposes.
 *
 * The round protocol is the host driver of src/draft/spec_loop.c (sd_decode): plan, begin, propose, one
 * target pass over [pending, d_0 .. d_{k-1}], exact greedy verdict (sd_verify), resolve(keep), emit.
 * Emitted tokens are always the target's own argmax; a draft decides only how many come out of a pass.
 * There is no fallback path: any failed callback, state mismatch or ledger error is returned and the
 * decoder must be reset. Plain greedy (-generatePlain...) is a separate, explicit entry point.
 *
 * MTP state (llama graph_mtp): the row at position p consumes the target's final residual h_p (hc-wide,
 * before the head mixer) and the embedding of the token that FOLLOWS position p, and predicts the token
 * after that. Draft token d_0 of a round therefore needs the true target hidden of the last committed
 * position plus the pending token; chained tokens d_1.. use the MTP's own residual and are speculative.
 * After every round the speculative chain rows are discarded and ONE causal tile over the newly
 * committed rows is run with the target's actual hidden rows (Q4Decoder.lastTileHidden) and the actual
 * emitted tokens; its last row is the next round's anchor (pending token) and yields d_0 directly.
 *
 * Speed and equality claims need real measurements: nothing in this file measures a model. */

#import "decoder.h"
#import "../draft/mtp_draft.h"

NS_ASSUME_NONNULL_BEGIN

enum {
    Q4_SPEC_MAX_BATCH = 8,                    /* target inputs per verify pass: pending + up to 7 drafts */
    Q4_SPEC_MAX_DRAFT = Q4_SPEC_MAX_BATCH - 1,
    Q4_SPEC_PREFILL_TILE = 32                 /* maximum chunk requested by a speculative runner */
};

/* The part of Q4Decoder the runner uses; tests supply a host model with the same contract. */
@protocol Q4SpecTarget <NSObject>
- (BOOL)resetWithCapacity:(uint32_t)capacity error:(NSError **)error;
- (BOOL)append:(const uint32_t *)ids count:(uint32_t)count logits:(nullable float *)lastLogits
        greedy:(nullable uint32_t *)lastID error:(NSError **)error;
- (BOOL)verifyInputs:(const uint32_t *)ids count:(uint32_t)count argmax:(uint32_t *)rows error:(NSError **)error;
- (BOOL)resolveKeeping:(uint32_t)keep error:(NSError **)error;
@property(nonatomic, readonly) BOOL lastResolveReplayed;
@property(nonatomic, readonly) hc_slice lastTileHidden;
@property(nonatomic, readonly) uint32_t lastTileCount;
@property(nonatomic, readonly) uint32_t prefillTileLimit; /* nonzero after reset */
@optional
@property(nonatomic, readonly) uint32_t streamPrefillLimit;
- (void)markPrefillProfileEnd;
- (BOOL)finishPendingWork:(NSError **)error; /* the runners call it once a generation ends */
@end

@interface Q4Decoder (Q4SpecTarget) <Q4SpecTarget>
@end

typedef struct {
    uint32_t k;               /* draft tokens per round, 1...Q4_SPEC_MAX_DRAFT */
    uint32_t max_new;         /* tokens to generate including the first (>= 1) */
    const int32_t *eos;       /* stop set (token included); NULL / 0 for a fixed-count witness */
    uint32_t n_eos;
    BOOL trace;               /* record one entry per round in -roundTrace */
    BOOL adaptiveK;           /* DFlash2 only: fall back to K=0 on low acceptance and probe to resume */
    BOOL causalTarget;        /* DFlash2 only: advance only canonical inputs via single-token append */
} Q4SpecOptions;

typedef struct {
    int stop;                 /* sd_stop_reason */
    uint64_t n_tokens;        /* generated tokens, first included */
    uint64_t rounds;          /* verify passes (speculative decode) */
    uint64_t drafted, matched, emitted, verified_inputs; /* sd_decode_stats */
    uint64_t matched_hist[Q4_SPEC_MAX_DRAFT + 1];        /* draft-carrying rounds by number of matching drafts */
    uint64_t no_draft_rounds;        /* verify passes with no draft (final-token tail, or the draft proposed nothing): rounds == sum(matched_hist) + no_draft_rounds */
    uint64_t target_prefill_passes;  /* target tiles for the prompt */
    uint64_t target_decode_passes;   /* single-token appends (plain) or verify passes (speculative) */
    uint64_t target_replay_rounds;   /* resolves which executed an accepted-prefix forward pass */
    uint64_t draft_tiles, draft_tile_rows, draft_chain_steps, draft_truncations;
    double prefill_s, decode_s;      /* wall clock of prompt prefill and of the generation loop */
    double target_verify_s, target_resolve_s, draft_tile_s, draft_chain_s, draft_truncate_s; /* inside decode_s */
} Q4SpecStats;

@interface Q4SpecRunner : NSObject
- (instancetype)init NS_UNAVAILABLE;
/* target/draft identities are compared byte for byte (sd_draft_check); sha256 is 64 lowercase hex digits
 * of the draft artifact. draft may be nil only for -generatePlain... */
- (instancetype)initWithTarget:(id<Q4SpecTarget>)target draft:(nullable id<Q4MTPDraft>)draft
                targetIdentity:(NSString *)targetIdentity draftIdentity:(NSString *)draftIdentity
                  draftName:(NSString *)draftName artifactSHA256:(NSString *)artifactSHA256 NS_DESIGNATED_INITIALIZER;

/* Speculative generation. out holds options.max_new tokens (n_tokens valid). Resets target and draft. */
- (BOOL)generate:(const uint32_t *)prompt count:(uint32_t)count options:(Q4SpecOptions)options
          output:(uint32_t *)out stats:(Q4SpecStats *)stats error:(NSError **)error;
/* Plain greedy on the same target: one single-token append per generated token (the baseline). */
- (BOOL)generatePlain:(const uint32_t *)prompt count:(uint32_t)count options:(Q4SpecOptions)options
               output:(uint32_t *)out stats:(Q4SpecStats *)stats error:(NSError **)error;
/* One dictionary per speculative round of the last -generate when options.trace was set:
 * committed, pending, drafts[], target[], matched. */
@property(nonatomic, readonly) NSArray<NSDictionary *> *roundTrace;
@end

NS_ASSUME_NONNULL_END
#endif
