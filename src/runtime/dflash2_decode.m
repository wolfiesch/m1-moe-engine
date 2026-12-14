#import "dflash2_decode.h"
#import "txn.h"
#include "../draft/spec_loop.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

_Static_assert(Q4_SPEC_MAX_BATCH == Q4_NATIVE_TRANSACTION_MAX, "speculation width must match the decoder transaction width");
_Static_assert(Q4_SPEC_MAX_DRAFT == DFLASH2_PROPOSALS, "the drafter proposes anchor + 7 per block");

static double now_s(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }

static BOOL fail(NSError **err, NSString *why) {
    if (err) *err = [NSError errorWithDomain:@"m1moe.dflash2_decode" code:1 userInfo:@{NSLocalizedDescriptionKey:why}];
    return NO;
}

/* Engine errors name only the failed primitive; the runner adds where in the round it happened. */
static NSError *where(NSError *e, NSString *context) {
    NSString *msg = e.localizedDescription ?: @"unknown error";
    return [NSError errorWithDomain:e.domain ?: @"m1moe.dflash2_decode" code:e.code userInfo:@{NSLocalizedDescriptionKey:[NSString stringWithFormat:@"%@: %@", context, msg]}];
}

@implementation Q4DFlash2Runner {
    id<Q4DFlash2Target> _target;
    id<Q4DFlash2Draft> _draft;
    NSString *_targetIdentity, *_draftIdentity, *_draftName, *_sha;
    NSMutableArray<NSDictionary *> *_trace;
    BOOL _tracing;
    /* state of one generation */
    const int32_t *_prompt, *_emitted;
    size_t _nPrompt, _nEmitted;
    uint32_t _committed;   /* target positions committed by the last resolve or causal append */
    BOOL _captureOn;       /* this run turned the target's tap capture on */
    Q4DFlash2Stats *_stats;
    NSError *_cbError;
    FILE *_trellisFP;
    uint32_t _trellisRound;
    BOOL _combinedRoundAppend, _fuseRound;   /* property; this run fuses round syncs into propose */
    q4_dflash2_target_taps _held;
    BOOL _haveHeld;
    uint32_t _heldExpected;
    uint64_t _prevDemandHits, _prevDemandFills;
    NSMutableData *_history;   /* target and draft have both consumed these IDs */
    uint32_t _savedPrefix;    /* first rows of _history, never a separate copy of the IDs */
}

- (instancetype)initWithTarget:(id<Q4DFlash2Target>)target draft:(id<Q4DFlash2Draft>)draft
                targetIdentity:(NSString *)targetIdentity draftIdentity:(NSString *)draftIdentity
                     draftName:(NSString *)draftName artifactSHA256:(NSString *)artifactSHA256 {
    if (!(self = [super init])) return nil;
    _target = target; _draft = draft;
    _targetIdentity = [targetIdentity copy]; _draftIdentity = [draftIdentity copy];
    _draftName = [draftName copy]; _sha = [artifactSHA256 copy];
    _trace = [NSMutableArray array];
    _combinedRoundAppend = YES;
    return self;
}
- (NSArray<NSDictionary *> *)roundTrace { return [_trace copy]; }

- (void)discardPrefix {
    if (!_savedPrefix) return;
    [_target discardSessionPrefix];
    if (_sessionCapacity > _draft.ringCapacity) [_draft discardSessionPrefix];
    _savedPrefix = 0;
}

- (void)invalidateSession {
    [self discardPrefix];
    _history = nil;
    _cachedPromptTokens = 0;
}

- (void)setSessionCapacity:(uint32_t)capacity {
    if (capacity != _sessionCapacity) [self invalidateSession];
    _sessionCapacity = capacity;
}

- (BOOL)deliver:(const uint32_t *)tokens count:(uint32_t)n error:(NSError **)error {
    if (!_tokenHandler || _tokenHandler(tokens, n)) return YES;
    return fail(error, @"Generation cancelled");
}

static int cb_emit(void *ctx, const int32_t *tokens, uint32_t count) {
    Q4DFlash2Runner *runner = (__bridge Q4DFlash2Runner *)ctx;
    NSError *err = nil;
    if ([runner deliver:(const uint32_t *)tokens count:count error:&err]) return 0;
    runner->_cbError = err;
    return 1;
}

#pragma mark - committed taps -> drafter context

/* Hands the drafter the committed taps and checks they end exactly at `expected` committed positions (the position
 * of the pending token / next prefill chunk). Tentative taps, a gap, a tile that stops short or a drafter that did
 * not advance are errors: there is no recovery that would still be the trained condition. */
- (BOOL)checkedTaps:(uint32_t)expected stage:(NSString *)stage out:(q4_dflash2_target_taps *)taps error:(NSError **)error {
    if (![_target getDFlash2TargetTaps:taps]) return fail(error, [NSString stringWithFormat:@"%@: the target holds no DFlash2 taps (capture off or nothing appended)", stage]);
    if (!taps->committed) return fail(error, [NSString stringWithFormat:@"%@: the target's newest taps are tentative", stage]);
    if (taps->firstToken > _draft.contextLength)
        return fail(error, [NSString stringWithFormat:@"%@: missing taps at position %u", stage, _draft.contextLength]);
    if (taps->firstToken > expected || taps->tokenCount > expected - taps->firstToken || taps->firstToken + taps->tokenCount != expected)
        return fail(error, [NSString stringWithFormat:@"%@: taps cover positions %u..%u but %u are committed", stage, taps->firstToken,
                            taps->firstToken + taps->tokenCount, expected]);
    return YES;
}

- (BOOL)appendTaps:(const q4_dflash2_target_taps *)taps expected:(uint32_t)expected stage:(NSString *)stage error:(NSError **)error {
    uint32_t added = 0; NSError *err = nil; double t0 = now_s();
    BOOL ok = [_draft appendContext:taps appended:&added error:&err];
    _stats->context_s += now_s() - t0;
    if (!ok) { if (error) *error = where(err, [NSString stringWithFormat:@"%@: drafter context append of positions %u..%u", stage, taps->firstToken, expected]); return NO; }
    if (added) { _stats->context_appends++; _stats->context_rows += added; }
    if (_draft.contextLength != expected)
        return fail(error, [NSString stringWithFormat:@"%@: drafter context ends at %u, expected %u", stage, _draft.contextLength, expected]);
    return YES;
}

- (BOOL)ingestCommittedTaps:(uint32_t)expected stage:(NSString *)stage error:(NSError **)error {
    q4_dflash2_target_taps taps;
    if (![self checkedTaps:expected stage:stage out:&taps error:error]) return NO;
    return [self appendTaps:&taps expected:expected stage:stage error:error];
}

/* Taps held by the round sync for the propose callback's combined call. They alias the target's tap buffers, so any
 * target work first flushes them through a standalone append (nothing else may run in between). */
- (BOOL)flushHeldTapsWithError:(NSError **)error {
    if (!_haveHeld) return YES;
    _haveHeld = NO;
    return [self appendTaps:&_held expected:_heldExpected stage:@"round sync" error:error];
}

#pragma mark - sd_target / sd_draft callbacks

- (int)verifyInputs:(const int32_t *)inputs count:(uint32_t)n argmax:(int32_t *)argmax consumed:(uint32_t *)consumed {
    *consumed = 0;
    uint32_t ids[Q4_SPEC_MAX_BATCH], rows[Q4_SPEC_MAX_BATCH];
    if (!n || n > Q4_SPEC_MAX_BATCH) { _cbError = [NSError errorWithDomain:@"m1moe.dflash2_decode" code:2 userInfo:@{NSLocalizedDescriptionKey:@"verify batch outside 1...8"}]; return 1; }
    for (uint32_t i = 0; i < n; ++i) ids[i] = (uint32_t)inputs[i];
    NSError *err = nil;
    if (![self flushHeldTapsWithError:&err]) { _cbError = where(err, [NSString stringWithFormat:@"before target verify of %u rows", n]); return 1; }
    /* A K=0 tail skips draft sync. Preserve the previous committed taps before
     * the single-row verify overwrites them if another turn can follow. */
    if (_sessionCapacity && _draft.contextLength != _committed &&
        ![self ingestCommittedTaps:_committed stage:@"session tail" error:&err]) {
        _cbError = err;
        return 1;
    }
    double t0 = now_s();
    BOOL ok = [_target verifyInputs:ids count:n argmax:rows error:&err];
    double elapsed = now_s() - t0;
    _stats->target_verify_s += elapsed;
    if (!ok) { _cbError = where(err, [NSString stringWithFormat:@"target verify of %u rows at committed %u", n, _committed]); return 1; }
    _stats->target_decode_passes++;
    _stats->verify_count[n]++;
    _stats->verify_wall_s[n] += elapsed;
    for (uint32_t i = 0; i < n; ++i) argmax[i] = (int32_t)rows[i];
    *consumed = n;
    return 0;
}

- (double)roundMissRatio {
    if (![_target respondsToSelector:@selector(getSplitDemandCountsHits:fills:)]) return -1.0;
    uint64_t hits = 0, fills = 0;
    if (![_target getSplitDemandCountsHits:&hits fills:&fills]) return -1.0;
    const uint64_t dh = hits >= _prevDemandHits ? hits - _prevDemandHits : 0;
    const uint64_t df = fills >= _prevDemandFills ? fills - _prevDemandFills : 0;
    _prevDemandHits = hits;
    _prevDemandFills = fills;
    const uint64_t total = dh + df;
    return total ? (double)df / (double)total : -1.0;
}

- (int)advanceCausal:(int32_t)input next:(int32_t *)next {
    NSError *err = nil;
    if (![self flushHeldTapsWithError:&err]) { _cbError = err; return 1; }
    /* The target publishes at most one tile. Read the previous committed
     * tile before the next B1 append can overwrite it, even at K=0 or
     * between matching proposals within one causal cycle. */
    if (_draft.contextLength != _committed &&
        ![self ingestCommittedTaps:_committed stage:@"causal sync" error:&err]) {
        _cbError = err; return 1;
    }
    uint32_t token = (uint32_t)input, greedy;
    const double start = now_s();
    const BOOL ok = [_target append:&token count:1 logits:NULL greedy:&greedy error:&err];
    const double elapsed = now_s() - start;
    _stats->target_verify_s += elapsed;
    if (!ok) { _cbError = where(err, [NSString stringWithFormat:@"causal B1 append at committed %u", _committed]); return 1; }
    ++_committed;
    ++_stats->target_decode_passes;
    ++_stats->verify_count[1];
    _stats->verify_wall_s[1] += elapsed;
    *next = (int32_t)greedy;
    return 0;
}

- (void)recordRound:(uint64_t)committed pending:(int32_t)pending drafts:(const int32_t *)drafts
          decisions:(const int32_t *)decisions count:(uint32_t)n verdict:(const sd_verdict *)v {
    if (v->drafted) _stats->matched_hist[v->matched]++; else _stats->no_draft_rounds++;
    if (_tracing) {
        NSMutableArray *proposed = [NSMutableArray array], *target = [NSMutableArray array];
        for (uint32_t i = 0; i < v->drafted; ++i) [proposed addObject:@(drafts[i])];
        for (uint32_t i = 0; i < n; ++i) [target addObject:@(decisions[i])];
        [_trace addObject:@{@"committed": @(committed), @"pending": @(pending),
                            @"drafts": proposed, @"target": target, @"matched": @(v->matched)}];
    }
}

/* Before every drafting round: the committed sequence is prompt + emitted (the pending token excluded). The
 * previous round's resolve left the committed taps of its kept rows on the target; hand them to the drafter. A
 * drafter that already ends at the committed length (the first round, whose prefill chunks were ingested) is
 * current. */
- (int)syncPrompt:(const int32_t *)prompt count:(size_t)np emitted:(const int32_t *)emitted count:(size_t)ne {
    _prompt = prompt; _nPrompt = np; _emitted = emitted; _nEmitted = ne;
    const uint32_t c = (uint32_t)(np + ne);
    if (_draft.contextLength == c) return 0;
    if (_draft.contextLength > c) {
        _cbError = [NSError errorWithDomain:@"m1moe.dflash2_decode" code:3 userInfo:@{NSLocalizedDescriptionKey:
            [NSString stringWithFormat:@"drafter context (%u rows) is ahead of the committed sequence (%u)", _draft.contextLength, c]}];
        return 1;
    }
    NSError *err = nil;
    if (_fuseRound) {
        /* The propose callback appends these in the same drafter submission; the target is untouched until then. */
        q4_dflash2_target_taps taps;
        if (![self checkedTaps:c stage:@"round sync" out:&taps error:&err]) { _cbError = err; return 1; }
        _held = taps; _haveHeld = YES; _heldExpected = c;
        return 0;
    }
    if (![self ingestCommittedTaps:c stage:@"round sync" error:&err]) { _cbError = err; return 1; }
    return 0;
}

- (int)propose:(int32_t)pending maxK:(uint32_t)maxK out:(int32_t *)out count:(uint32_t *)count consumed:(uint32_t *)consumed {
    *count = 0; *consumed = 0;
    const uint32_t c = (uint32_t)(_nPrompt + _nEmitted);   /* committed target positions; the pending token sits at c */
    const BOOL fused = _haveHeld;
    if ((fused ? _heldExpected : _draft.contextLength) != c || !maxK || maxK > Q4_SPEC_MAX_DRAFT) {
        _cbError = [NSError errorWithDomain:@"m1moe.dflash2_decode" code:3 userInfo:@{NSLocalizedDescriptionKey:
            [NSString stringWithFormat:@"drafter context ends at %u, propose needs the committed %u (k=%u)", fused ? _heldExpected : _draft.contextLength, c, maxK]}];
        return 1;
    }
    uint32_t tokens[Q4_SPEC_MAX_DRAFT]; NSError *err = nil; uint32_t added = 0; double t0 = now_s();
    BOOL ok;
    if (fused) {
        _haveHeld = NO;
        ok = [_draft appendContext:&_held appended:&added thenProposeAnchor:(uint32_t)pending count:maxK tokens:tokens error:&err];
    } else {
        ok = [_draft proposeAnchor:(uint32_t)pending count:maxK tokens:tokens error:&err];
    }
    double elapsed = now_s() - t0;
    _stats->propose_s += elapsed;
    if (!ok) {
        _cbError = where(err, fused ? [NSString stringWithFormat:@"round sync: drafter context append of positions %u..%u and propose of %u tokens at committed %u", _held.firstToken, c, maxK, c]
                                    : [NSString stringWithFormat:@"drafter propose of %u tokens at committed %u", maxK, c]);
        return 1;
    }
    if (fused) {
        if (added) { _stats->context_appends++; _stats->context_rows += added; }
        _stats->fused_calls++; _stats->fused_s += elapsed;
        if (_draft.contextLength != c) {
            _cbError = [NSError errorWithDomain:@"m1moe.dflash2_decode" code:3 userInfo:@{NSLocalizedDescriptionKey:
                [NSString stringWithFormat:@"round sync: drafter context ends at %u, expected %u", _draft.contextLength, c]}];
            return 1;
        }
    }
    Class df2Class = NSClassFromString(@"Q4DFlash2");
    if (_trellisFP && df2Class && [_draft isKindOfClass:df2Class]) {
        NSDictionary<NSString *, id<MTLBuffer>> *dbg = [(id)_draft debugBuffers];
        id<MTLBuffer> bCandId = dbg[@"cand_ids"];
        id<MTLBuffer> bCandV  = dbg[@"cand_logits"];
        id<MTLBuffer> bScore  = dbg[@"scores"];
        id<MTLBuffer> bWalk   = dbg[@"walk"];
        if (bCandId && bCandV && bScore && bWalk &&
            bCandId.length >= 7 * 16 * sizeof(uint32_t) &&
            bCandV.length  >= 7 * 16 * sizeof(float) &&
            bScore.length  >= 7 * 16 * 16 * sizeof(float) &&
            bWalk.length   >= 16 * sizeof(uint32_t)) {
            uint32_t hdr[7] = {0x54524C31u, _trellisPromptIndex, _trellisRound++, (uint32_t)_nPrompt, (uint32_t)_nEmitted, (uint32_t)pending, maxK};
            fwrite(hdr, sizeof(uint32_t), 7, _trellisFP);
            fwrite(bCandId.contents, sizeof(uint32_t), 7 * 16, _trellisFP);
            fwrite(bCandV.contents, sizeof(float), 7 * 16, _trellisFP);
            fwrite(bScore.contents, sizeof(float), 7 * 16 * 16, _trellisFP);
            fwrite(bWalk.contents, sizeof(uint32_t), 16, _trellisFP);
        }
    }
    _stats->propose_calls++;
    _stats->propose_count[maxK]++;
    _stats->propose_wall_s[maxK] += elapsed;
    for (uint32_t i = 0; i < maxK; ++i) out[i] = (int32_t)tokens[i];
    *count = maxK;
    *consumed = 0;   /* propose leaves the drafter context untouched: nothing for the ledger to roll back */
    return 0;
}

static int cb_verify(void *ctx, const int32_t *in, uint32_t n, int32_t *argmax, uint32_t *consumed) {
    return [(__bridge Q4DFlash2Runner *)ctx verifyInputs:in count:n argmax:argmax consumed:consumed];
}
static int cb_sync(void *ctx, const int32_t *p, size_t np, const int32_t *e, size_t ne) {
    return [(__bridge Q4DFlash2Runner *)ctx syncPrompt:p count:np emitted:e count:ne];
}
static int cb_propose(void *ctx, int32_t pending, uint32_t maxK, int32_t *out, uint32_t *n, uint32_t *consumed) {
    return [(__bridge Q4DFlash2Runner *)ctx propose:pending maxK:maxK out:out count:n consumed:consumed];
}
static int cb_advance(void *ctx, int32_t input, int32_t *next) {
    return [(__bridge Q4DFlash2Runner *)ctx advanceCausal:input next:next];
}
static void cb_observe(void *ctx, uint64_t committed, int32_t pending, const int32_t *drafts,
                       const int32_t *decisions, uint32_t n, const sd_verdict *v) {
    [(__bridge Q4DFlash2Runner *)ctx recordRound:committed pending:pending drafts:drafts decisions:decisions count:n verdict:v];
}
static double cb_round_miss_ratio(void *ctx) {
    return [(__bridge Q4DFlash2Runner *)ctx roundMissRatio];
}

#pragma mark - ledger component

/* Publish exactly the retained taps before allowing the drafter to consume them. */
- (int)resolveTarget:(uint32_t)consumed keep:(uint32_t)keep {
    if (!consumed) return 0;
    NSError *err = nil; double t0 = now_s();
    BOOL ok = [_target resolveKeeping:MIN(keep, consumed) error:&err];
    _stats->target_resolve_s += now_s() - t0;
    if (!ok) { _cbError = where(err, [NSString stringWithFormat:@"target resolve keep %u of %u", keep, consumed]); return 1; }
    if (_target.lastResolveReplayed) _stats->target_replay_rounds++;
    _committed += MIN(keep, consumed);
    return 0;
}
static int ops_resolve_target(void *ctx, uint32_t consumed, uint32_t keep) {
    return [(__bridge Q4DFlash2Runner *)ctx resolveTarget:consumed keep:keep];
}

#pragma mark - generation

- (BOOL)checkRequest:(const uint32_t *)prompt count:(uint32_t)count options:(Q4SpecOptions)o
              output:(uint32_t *)out stats:(Q4DFlash2Stats *)stats error:(NSError **)error {
    if (!prompt || !count || !out || !stats || !o.max_new) return fail(error, @"Empty prompt, output or token budget");
    if (o.n_eos && !o.eos) return fail(error, @"Stop-token count without a stop set");
    if (_sessionCapacity && ((uint64_t)count + o.max_new > _sessionCapacity || _sessionCapacity > INT32_MAX))
        return fail(error, [NSString stringWithFormat:@"Prompt (%u) plus generation (%u) must fit session capacity (%u), at most INT32_MAX", count, o.max_new, _sessionCapacity]);
    if ((uint64_t)count + o.max_new > INT32_MAX) return fail(error, @"Sequence length outside int32");
    for (uint32_t i = 0; i < count; ++i) if (prompt[i] > INT32_MAX) return fail(error, @"Token id outside int32");
    for (uint32_t i = 0; i < o.n_eos; ++i) if (o.eos[i] < 0) return fail(error, @"Negative stop token");
    if (o.k < 1 || o.k > Q4_SPEC_MAX_DRAFT) return fail(error, @"Draft length must be 1...7");
    return YES;
}

- (BOOL)generate:(const uint32_t *)prompt count:(uint32_t)count options:(Q4SpecOptions)o
          output:(uint32_t *)out stats:(Q4DFlash2Stats *)stats error:(NSError **)error {
    if (![self checkRequest:prompt count:count options:o output:out stats:stats error:error]) {
        [self invalidateSession];
        return NO;
    }
    _cachedPromptTokens = 0;
    if (o.causalTarget && o.adaptiveK) {
        if (_sessionCapacity || _tokenHandler) {
            [self invalidateSession];
            return fail(error, @"Causal adaptive plain decoding does not support sessions or streaming");
        }
        /* A confirmed proposal still costs one canonical B1 append. There is
         * no target work to amortize, even at perfect acceptance. Use the
         * ordinary loop; do not enable taps, sync, or call the draft. */
        memset(stats, 0, sizeof *stats);
        [_trace removeAllObjects];
        Q4SpecRunner *plain = [[Q4SpecRunner alloc] initWithTarget:_target draft:nil
            targetIdentity:_targetIdentity draftIdentity:_draftIdentity draftName:_draftName artifactSHA256:_sha];
        Q4SpecStats s;
        if (![plain generatePlain:prompt count:count options:o output:out stats:&s error:error]) return NO;
        stats->stop = s.stop; stats->n_tokens = s.n_tokens;
        stats->rounds = stats->no_draft_rounds = stats->adaptive_b1_rounds = s.target_decode_passes;
        stats->target_prefill_passes = s.target_prefill_passes;
        stats->target_decode_passes = stats->verified_inputs = stats->verify_count[1] = s.target_decode_passes;
        stats->emitted = s.n_tokens - 1;
        stats->prefill_s = s.prefill_s; stats->decode_s = s.decode_s;
        return YES;
    }
    memset(stats, 0, sizeof *stats); [_trace removeAllObjects]; _tracing = o.trace;
    _stats = stats; _cbError = nil; _nPrompt = _nEmitted = 0; _prompt = _emitted = NULL; _committed = count;
    _trellisRound = 0; _trellisFP = NULL;
    if (_trellisDumpPath.length) {
        _trellisFP = fopen(_trellisDumpPath.UTF8String, "ab");
        if (!_trellisFP) { _stats = NULL; [self invalidateSession]; return fail(error, [NSString stringWithFormat:@"cannot open trellis dump %@", _trellisDumpPath]); }
    }
    BOOL ok = [self runSpeculative:prompt count:count options:o output:out error:error];
    /* The capture is a per-run cost on the decoder (the plain baseline must not pay it); a failed run has already
     * reported its error, so a failing toggle there (pending verify) adds nothing. */
    NSError *off = nil;
    if (_captureOn && ![_target setDFlash2TapCaptureEnabled:NO error:&off] && ok) { if (error) *error = where(off, @"tap capture off"); ok = NO; }
    _captureOn = NO;
    if (_trellisFP) { fclose(_trellisFP); _trellisFP = NULL; }
    _stats = NULL; _prompt = _emitted = NULL;
    if (!ok) [self invalidateSession];
    return ok;
}

- (BOOL)runSpeculative:(const uint32_t *)prompt count:(uint32_t)count options:(Q4SpecOptions)o
                output:(uint32_t *)out error:(NSError **)error {
    Q4DFlash2Stats *stats = _stats;
    const uint32_t capacity = count + o.max_new;
    sd_target target = {.identity = _targetIdentity.UTF8String, .max_batch = Q4_SPEC_MAX_BATCH, .verify = cb_verify, .ctx = (__bridge void *)self};
    sd_draft draft = {.name = _draftName.UTF8String, .target_identity = _draftIdentity.UTF8String, .artifact_sha256 = _sha.UTF8String,
                      .max_k = Q4_SPEC_MAX_DRAFT, .sync = cb_sync, .propose = cb_propose, .ctx = (__bridge void *)self};
    int status = sd_draft_check(&target, &draft);   /* refuse a foreign or unidentified draft before any device work */
    if (status != SD_OK) return fail(error, [NSString stringWithFormat:@"draft '%@' refused: %s", _draftName, sd_strerror(status)]);
    NSError *err = nil;

    double t0 = now_s();
    const uint32_t prefix = _sessionCapacity && _sessionPrefixTokens < count ? _sessionPrefixTokens : 0;
    if (_savedPrefix != prefix) [self discardPrefix];
    const uint32_t prior = (uint32_t)(_history.length / sizeof *prompt);
    if (prior && prior < count && _draft.contextLength == prior &&
        !memcmp(_history.bytes, prompt, _history.length)) {
        _cachedPromptTokens = prior;
    } else if (_savedPrefix && _draft.contextLength == prior && !_draft.contextStart &&
               !memcmp(_history.bytes, prompt, (size_t)prefix * sizeof *prompt)) {
        if (![_target restoreSessionPrefix:prefix error:&err] ||
            ![_draft rewindSessionPrefix:prefix error:&err]) {
            if (error) *error = where(err, @"restore session prefix");
            return NO;
        }
        _history.length = (size_t)prefix * sizeof *prompt;
        _cachedPromptTokens = prefix;
    } else {
        [self invalidateSession];
        if (![_target resetWithCapacity:_sessionCapacity ?: capacity error:&err]) { if (error) *error = where(err, @"target reset"); return NO; }
    }
    if (![_target setDFlash2TapCaptureEnabled:YES error:&err]) { if (error) *error = where(err, @"tap capture on"); return NO; }
    _captureOn = YES;
    _haveHeld = NO;
    _fuseRound = _combinedRoundAppend && [_draft respondsToSelector:@selector(appendContext:appended:thenProposeAnchor:count:tokens:error:)];
    if (!_cachedPromptTokens && ![_draft resetWithError:&err]) { if (error) *error = where(err, @"drafter reset"); return NO; }
    uint32_t first = 0;
    uint32_t streamTile = 0;
    if ([_target respondsToSelector:@selector(streamPrefillTapLimit)]) streamTile = _target.streamPrefillTapLimit;
    const uint32_t tile = streamTile ? streamTile :
        (o.causalTarget ? _target.prefillTileLimit :
         MIN((uint32_t)Q4_SPEC_PREFILL_TILE, _target.prefillTileLimit));
    const BOOL save = prefix && !_cachedPromptTokens &&
        [_target respondsToSelector:@selector(append:count:capturingPrefix:greedy:error:)] &&
        [_target respondsToSelector:@selector(restoreSessionPrefix:error:)] &&
        [_target respondsToSelector:@selector(discardSessionPrefix)] &&
        [_draft respondsToSelector:@selector(rewindSessionPrefix:error:)] &&
        [_draft respondsToSelector:@selector(ringCapacity)] &&
        (_sessionCapacity <= _draft.ringCapacity ||
         ([_draft respondsToSelector:@selector(saveSessionPrefix:error:)] &&
          [_draft respondsToSelector:@selector(discardSessionPrefix)]));
    for (uint32_t s = _cachedPromptTokens; s < count;) {
        if (_tokenHandler && ![self deliver:NULL count:0 error:error]) return NO;
        const uint32_t n = MIN(tile, count - s); const BOOL last = s + n == count;
        const BOOL capture = save && s < prefix && prefix <= s + n;
        if (capture) _savedPrefix = prefix;  /* invalidate both halves on any failure */
        const BOOL appended = capture
            ? [_target append:prompt + s count:n capturingPrefix:prefix greedy:last ? &first : NULL error:&err]
            : [_target append:prompt + s count:n logits:NULL greedy:last ? &first : NULL error:&err];
        if (!appended) { if (error) *error = where(err, [NSString stringWithFormat:@"target prefill chunk at %u", s]); return NO; }
        stats->target_prefill_passes++;
        /* Keep the original target tile: splitting it changes rounding and
         * traverses the expert weights twice. Split only draft ingestion if
         * the suffix would overwrite the prefix before we back it up. */
        const BOOL backup = capture && _sessionCapacity > _draft.ringCapacity;
        const BOOL wraps = backup && s + n > _draft.ringCapacity && prefix < s + n;
        NSString *stage = [NSString stringWithFormat:@"prefill chunk at %u", s];
        q4_dflash2_target_taps taps;
        if (![self checkedTaps:s + n stage:stage out:&taps error:error]) return NO;
        q4_dflash2_target_taps head = taps;
        if (wraps) head.tokenCount = prefix - taps.firstToken;
        if (![self appendTaps:&head expected:wraps ? prefix : s + n stage:stage error:error]) return NO;
        if (backup && ![_draft saveSessionPrefix:prefix error:&err]) {
            if (error) *error = where(err, @"save draft prefix");
            return NO;
        }
        /* The draft skips rows it already consumed from these taps. */
        if (wraps && ![self appendTaps:&taps expected:s + n stage:stage error:error]) return NO;
        if (streamTile && [_target respondsToSelector:@selector(releaseTransientPrefillTaps)])
            [_target releaseTransientPrefillTaps];
        s += n;
    }
    stats->context_start = _draft.contextStart;
    stats->prefill_context_s = stats->context_s;
    stats->prefill_s = now_s() - t0;
    if ([_target respondsToSelector:@selector(markPrefillProfileEnd)]) [_target markPrefillProfileEnd];
    if (_tokenHandler && ![self deliver:&first count:1 error:error]) return NO;

    int32_t *buf = malloc(((size_t)count + o.max_new) * 2 * sizeof *buf);
    if (!buf) return fail(error, @"Out of memory");
    int32_t *prompt32 = buf, *out32 = buf + count;
    for (uint32_t i = 0; i < count; ++i) prompt32[i] = (int32_t)prompt[i];

    static const sd_component_ops target_ops = {.begin = NULL, .resolve = ops_resolve_target};
    sd_ledger *ledger = o.causalTarget ? NULL : sd_ledger_create();
    status = o.causalTarget ? SD_OK :
        ledger ? sd_ledger_add(ledger, "target", SD_ROLE_TARGET, &target_ops, (__bridge void *)self) : SD_ERR_STATE;
    sd_decode_result res = {0};
    if (status == SD_OK) {
        _prevDemandHits = 0;
        _prevDemandFills = 0;
        if ([_target respondsToSelector:@selector(getSplitDemandCountsHits:fills:)])
            [_target getSplitDemandCountsHits:&_prevDemandHits fills:&_prevDemandFills];
        sd_decode_args args = {.target = &target, .draft = &draft, .ledger = ledger,
            .limits = {.eos = o.eos, .n_eos = o.n_eos, .max_new = o.max_new, .max_positions = capacity},
            .k = o.k, .prompt = prompt32, .n_prompt = count, .first_token = (int32_t)first, .committed = count,
            .out = out32, .out_capacity = o.max_new,
            .advance_committed = o.causalTarget ? cb_advance : NULL, .observe_round = cb_observe,
            .emit = _tokenHandler ? cb_emit : NULL,
            .adaptive_k = o.adaptiveK, .round_miss_ratio = o.adaptiveK ? cb_round_miss_ratio : NULL};
        t0 = now_s();
        status = sd_decode(&args, &res);
        stats->decode_s = now_s() - t0;
    }
    const char *failed = ledger ? sd_ledger_failed(ledger) : NULL;
    NSString *failedName = failed ? [NSString stringWithUTF8String:failed] : nil;
    if (ledger) sd_ledger_destroy(ledger);

    stats->stop = res.stop; stats->n_tokens = res.n_tokens;
    stats->rounds = res.stats.rounds; stats->drafted = res.stats.drafted; stats->matched = res.stats.matched;
    stats->emitted = res.stats.emitted; stats->verified_inputs = res.stats.verified_inputs;
    stats->adaptive_fallbacks = res.stats.adaptive_fallbacks;
    stats->adaptive_b1_rounds = res.stats.adaptive_b1_rounds;
    stats->adaptive_probe_rounds = res.stats.adaptive_probe_rounds;
    stats->adaptive_reenables = res.stats.adaptive_reenables;
    stats->adaptive_half_rounds = res.stats.adaptive_half_rounds;
    stats->context_length = _draft.contextLength;
    for (uint64_t i = 0; i < res.n_tokens; ++i) out[i] = (uint32_t)out32[i];
    free(buf);
    if (status != SD_OK) {
        if (_cbError) { if (error) *error = _cbError; return NO; }
        return fail(error, [NSString stringWithFormat:@"speculative decode failed: %s%@", sd_strerror(status),
                            failedName ? [NSString stringWithFormat:@" (component %@)", failedName] : @""]);
    }
    NSError *pending = nil;
    if ([_target respondsToSelector:@selector(finishPendingWork:)] && ![_target finishPendingWork:&pending]) {
        if (error) *error = where(pending, @"target pending work");
        return NO;
    }
    if (_sessionCapacity) {
        if (_committed != count + res.n_tokens - 1 || res.committed != _committed)
            return fail(error, @"Session target and token ledger disagree");
        if (_draft.contextLength != _committed &&
            ![self ingestCommittedTaps:_committed stage:@"session commit" error:error]) return NO;
        stats->context_length = _draft.contextLength;
        if (!_history) _history = [NSMutableData dataWithCapacity:_committed * sizeof *prompt];
        [_history appendBytes:prompt + _cachedPromptTokens length:(count - _cachedPromptTokens) * sizeof *prompt];
        [_history appendBytes:out length:(res.n_tokens - 1) * sizeof *out];
    }
    return YES;
}
@end
