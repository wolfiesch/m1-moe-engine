#import "mtp_decode.h"
#import "txn.h"
#include "../draft/spec_loop.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>

_Static_assert(Q4_SPEC_MAX_BATCH == Q4_NATIVE_TRANSACTION_MAX, "speculation width must match the decoder transaction width");

static double now_s(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }

static BOOL fail(NSError **err, NSString *why) {
    if (err) *err = [NSError errorWithDomain:@"m1moe.mtp_decode" code:1 userInfo:@{NSLocalizedDescriptionKey:why}];
    return NO;
}

/* Engine errors name only the failed primitive; the runner adds where in the round it happened. */
static NSError *where(NSError *e, NSString *context) {
    NSString *msg = e.localizedDescription ?: @"unknown error";
    return [NSError errorWithDomain:e.domain ?: @"m1moe.mtp_decode" code:e.code userInfo:@{NSLocalizedDescriptionKey:[NSString stringWithFormat:@"%@: %@", context, msg]}];
}

@implementation Q4SpecRunner {
    id<Q4SpecTarget> _target;
    id<Q4MTPDraft> _draft;
    NSString *_targetIdentity, *_draftIdentity, *_draftName, *_sha;
    NSMutableArray<NSDictionary *> *_trace;
    BOOL _tracing;
    /* state of one generation */
    const int32_t *_prompt, *_emitted;
    size_t _nPrompt, _nEmitted;
    uint32_t _anchorEnd;
    const int32_t *_eos;
    uint32_t _nEos;
    Q4SpecStats *_stats;
    NSError *_cbError;
}

- (instancetype)initWithTarget:(id<Q4SpecTarget>)target draft:(id<Q4MTPDraft>)draft
                targetIdentity:(NSString *)targetIdentity draftIdentity:(NSString *)draftIdentity
                     draftName:(NSString *)draftName artifactSHA256:(NSString *)artifactSHA256 {
    if (!(self = [super init])) return nil;
    _target = target; _draft = draft;
    _targetIdentity = [targetIdentity copy]; _draftIdentity = [draftIdentity copy];
    _draftName = [draftName copy]; _sha = [artifactSHA256 copy];
    _trace = [NSMutableArray array];
    return self;
}
- (NSArray<NSDictionary *> *)roundTrace { return [_trace copy]; }

- (BOOL)isEOS:(int32_t)token {
    for (uint32_t i = 0; i < _nEos; ++i) if (_eos[i] == token) return YES;
    return NO;
}

#pragma mark - sd_target / sd_draft callbacks

- (int)verifyInputs:(const int32_t *)inputs count:(uint32_t)n argmax:(int32_t *)argmax consumed:(uint32_t *)consumed {
    *consumed = 0;
    uint32_t ids[Q4_SPEC_MAX_BATCH], rows[Q4_SPEC_MAX_BATCH];
    if (!n || n > Q4_SPEC_MAX_BATCH) { _cbError = [NSError errorWithDomain:@"m1moe.mtp_decode" code:2 userInfo:@{NSLocalizedDescriptionKey:@"verify batch outside 1...8"}]; return 1; }
    for (uint32_t i = 0; i < n; ++i) ids[i] = (uint32_t)inputs[i];
    NSError *err = nil; double t0 = now_s();
    BOOL ok = [_target verifyInputs:ids count:n argmax:rows error:&err];
    _stats->target_verify_s += now_s() - t0;
    if (!ok) { _cbError = where(err, [NSString stringWithFormat:@"target verify of %u rows at committed %zu", n, _nPrompt + _nEmitted]); return 1; }
    _stats->target_decode_passes++;
    for (uint32_t i = 0; i < n; ++i) argmax[i] = (int32_t)rows[i];
    *consumed = n;
    uint32_t matched = 0;
    while (matched + 1 < n && inputs[matched + 1] == argmax[matched]) ++matched;
    if (n > 1) _stats->matched_hist[matched]++; else _stats->no_draft_rounds++;
    if (_tracing) {
        NSMutableArray *drafts = [NSMutableArray array], *tgt = [NSMutableArray array];
        for (uint32_t i = 1; i < n; ++i) [drafts addObject:@(inputs[i])];
        for (uint32_t i = 0; i < n; ++i) [tgt addObject:@(argmax[i])];
        [_trace addObject:@{@"committed": @(_nPrompt + _nEmitted), @"pending": @(inputs[0]),
                            @"drafts": drafts, @"target": tgt, @"matched": @(matched)}];
    }
    return 0;
}

/* The committed target sequence is only recorded here; the draft is brought up to date inside propose with ONE
 * tile that also carries the anchor row, because the target hidden rows live in the decoder's last tile. */
- (int)syncPrompt:(const int32_t *)prompt count:(size_t)np emitted:(const int32_t *)emitted count:(size_t)ne {
    _prompt = prompt; _nPrompt = np; _emitted = emitted; _nEmitted = ne;
    return 0;
}

- (int)propose:(int32_t)pending maxK:(uint32_t)maxK out:(int32_t *)out count:(uint32_t *)count consumed:(uint32_t *)consumed {
    *count = 0; *consumed = 0;
    NSError *err = nil;
    const uint32_t c = (uint32_t)(_nPrompt + _nEmitted);   /* committed target positions; the pending token sits at c */
    const uint32_t L = _draft.length;                      /* draft rows 0..L-1 are committed */
    const uint32_t rows = c - L;
    if (c < L || !rows || rows > Q4_SPEC_PREFILL_TILE || rows != _target.lastTileCount) {
        _cbError = [NSError errorWithDomain:@"m1moe.mtp_decode" code:3 userInfo:@{NSLocalizedDescriptionKey:
            [NSString stringWithFormat:@"draft rows %u..%u not covered by the target's last tile (%u rows)", L, c, _target.lastTileCount]}];
        return 1;
    }
    uint32_t next[Q4_SPEC_PREFILL_TILE];
    for (uint32_t i = 0; i < rows; ++i) {   /* row p consumes the token that follows position p: position p + 1 */
        size_t pos = (size_t)L + 1 + i;
        next[i] = pos < _nPrompt ? (uint32_t)_prompt[pos] : pos < c ? (uint32_t)_emitted[pos - _nPrompt] : (uint32_t)pending;
    }
    uint32_t d = 0; double t0 = now_s();
    BOOL ok = [_draft appendTile:next count:rows targetHidden:_target.lastTileHidden argmax:&d logits:NULL error:&err];
    _stats->draft_tile_s += now_s() - t0;
    if (!ok) { _cbError = where(err, [NSString stringWithFormat:@"draft tile of %u rows at draft length %u (committed %u)", rows, L, c]); return 1; }
    _stats->draft_tiles++; _stats->draft_tile_rows += rows;
    _anchorEnd = c;   /* rows 0..c-1 are built from true hidden rows and true tokens: they survive the round */
    out[0] = (int32_t)d; uint32_t n = 1;
    while (n < maxK && ![self isEOS:out[n - 1]]) {
        t0 = now_s();
        ok = [_draft chainToken:(uint32_t)out[n - 1] argmax:&d logits:NULL error:&err];
        _stats->draft_chain_s += now_s() - t0;
        if (!ok) { _cbError = where(err, [NSString stringWithFormat:@"draft chain step %u at draft length %u (committed %u)", n, _draft.length, c]); *count = 0; return 1; }
        _stats->draft_chain_steps++;
        out[n++] = (int32_t)d;
    }
    *count = n; *consumed = n;   /* inputs applied to draft state: pending, then n - 1 chained drafts */
    return 0;
}

static int cb_verify(void *ctx, const int32_t *in, uint32_t n, int32_t *argmax, uint32_t *consumed) {
    return [(__bridge Q4SpecRunner *)ctx verifyInputs:in count:n argmax:argmax consumed:consumed];
}
static int cb_sync(void *ctx, const int32_t *p, size_t np, const int32_t *e, size_t ne) {
    return [(__bridge Q4SpecRunner *)ctx syncPrompt:p count:np emitted:e count:ne];
}
static int cb_propose(void *ctx, int32_t pending, uint32_t maxK, int32_t *out, uint32_t *n, uint32_t *consumed) {
    return [(__bridge Q4SpecRunner *)ctx propose:pending maxK:maxK out:out count:n consumed:consumed];
}

#pragma mark - ledger components

- (int)resolveTarget:(uint32_t)consumed keep:(uint32_t)keep {
    if (!consumed) return 0;
    NSError *err = nil; double t0 = now_s();
    BOOL ok = [_target resolveKeeping:MIN(keep, consumed) error:&err];
    _stats->target_resolve_s += now_s() - t0;
    if (!ok) { _cbError = where(err, [NSString stringWithFormat:@"target resolve keep %u of %u", keep, consumed]); return 1; }
    if (_target.lastResolveReplayed) _stats->target_replay_rounds++;
    return 0;
}
- (int)beginDraft { _anchorEnd = _draft.length; return 0; }
/* Rows up to _anchorEnd are true-hidden rows and stay whatever the verdict; chain rows used the MTP's own
 * residual, so they are always dropped and rebuilt by the next round's tile from the target's real hidden. */
- (int)resolveDraft {
    if (_draft.length <= _anchorEnd) return 0;
    NSError *err = nil; double t0 = now_s();
    BOOL ok = [_draft truncateToLength:_anchorEnd error:&err];
    _stats->draft_truncate_s += now_s() - t0;
    if (!ok) { _cbError = where(err, [NSString stringWithFormat:@"draft truncate to %u from %u", _anchorEnd, _draft.length]); return 1; }
    _stats->draft_truncations++;
    return 0;
}
static int ops_resolve_target(void *ctx, uint32_t consumed, uint32_t keep) {
    return [(__bridge Q4SpecRunner *)ctx resolveTarget:consumed keep:keep];
}
static int ops_begin_draft(void *ctx) { return [(__bridge Q4SpecRunner *)ctx beginDraft]; }
static int ops_resolve_draft(void *ctx, uint32_t consumed, uint32_t keep) {
    (void)consumed; (void)keep;
    return [(__bridge Q4SpecRunner *)ctx resolveDraft];
}

#pragma mark - generation

- (BOOL)checkRequest:(const uint32_t *)prompt count:(uint32_t)count options:(Q4SpecOptions)o speculative:(BOOL)spec
              output:(uint32_t *)out stats:(Q4SpecStats *)stats error:(NSError **)error {
    if (!prompt || !count || !out || !stats || !o.max_new) return fail(error, @"Empty prompt, output or token budget");
    if (o.n_eos && !o.eos) return fail(error, @"Stop-token count without a stop set");
    if ((uint64_t)count + o.max_new > INT32_MAX) return fail(error, @"Sequence length outside int32");
    for (uint32_t i = 0; i < count; ++i) if (prompt[i] > INT32_MAX) return fail(error, @"Token id outside int32");
    for (uint32_t i = 0; i < o.n_eos; ++i) if (o.eos[i] < 0) return fail(error, @"Negative stop token");
    if (spec) {
        if (!_draft) return fail(error, @"Speculative decoding requires a draft");
        if (o.k < 1 || o.k > Q4_SPEC_MAX_DRAFT) return fail(error, @"Draft length must be 1...7");
    }
    return YES;
}

- (BOOL)generate:(const uint32_t *)prompt count:(uint32_t)count options:(Q4SpecOptions)o
          output:(uint32_t *)out stats:(Q4SpecStats *)stats error:(NSError **)error {
    if (![self checkRequest:prompt count:count options:o speculative:YES output:out stats:stats error:error]) return NO;
    memset(stats, 0, sizeof *stats); [_trace removeAllObjects]; _tracing = o.trace;
    _stats = stats; _cbError = nil; _eos = o.eos; _nEos = o.n_eos;
    BOOL ok = [self runSpeculative:prompt count:count options:o output:out error:error];
    _stats = NULL; _eos = NULL; _nEos = 0;
    return ok;
}

- (BOOL)runSpeculative:(const uint32_t *)prompt count:(uint32_t)count options:(Q4SpecOptions)o
                output:(uint32_t *)out error:(NSError **)error {
    Q4SpecStats *stats = _stats;
    const uint32_t capacity = count + o.max_new;
    sd_target target = {.identity = _targetIdentity.UTF8String, .max_batch = Q4_SPEC_MAX_BATCH, .verify = cb_verify, .ctx = (__bridge void *)self};
    sd_draft draft = {.name = _draftName.UTF8String, .target_identity = _draftIdentity.UTF8String, .artifact_sha256 = _sha.UTF8String,
                      .max_k = Q4_SPEC_MAX_DRAFT, .sync = cb_sync, .propose = cb_propose, .ctx = (__bridge void *)self};
    int status = sd_draft_check(&target, &draft);   /* refuse a foreign or unidentified draft before any device work */
    if (status != SD_OK) return fail(error, [NSString stringWithFormat:@"draft '%@' refused: %s", _draftName, sd_strerror(status)]);
    NSError *err = nil;

    double t0 = now_s();
    if (![_target resetWithCapacity:capacity error:&err]) { if (error) *error = where(err, @"target reset"); return NO; }
    if (![_draft resetWithCapacity:capacity error:&err]) { if (error) *error = where(err, @"draft reset"); return NO; }
    uint32_t first = 0, scratch = 0;
    const uint32_t tile = MIN((uint32_t)Q4_SPEC_PREFILL_TILE, _target.prefillTileLimit);
    for (uint32_t s = 0; s < count;) {
        const uint32_t n = MIN(tile, count - s); const BOOL last = s + n == count;
        if (![_target append:prompt + s count:n logits:NULL greedy:last ? &first : NULL error:&err]) { if (error) *error = where(err, [NSString stringWithFormat:@"target prefill chunk at %u", s]); return NO; }
        stats->target_prefill_passes++;
        if (!last) {   /* the last chunk's tile needs the first generated token: it is the first propose */
            if (![_draft appendTile:prompt + s + 1 count:n targetHidden:_target.lastTileHidden argmax:&scratch logits:NULL error:&err]) { if (error) *error = where(err, [NSString stringWithFormat:@"draft prefill tile at %u", s]); return NO; }
            stats->draft_tiles++; stats->draft_tile_rows += n;
        }
        s += n;
    }
    stats->prefill_s = now_s() - t0;

    int32_t *buf = malloc(((size_t)count + o.max_new) * 2 * sizeof *buf);
    if (!buf) return fail(error, @"Out of memory");
    int32_t *prompt32 = buf, *out32 = buf + count;
    for (uint32_t i = 0; i < count; ++i) prompt32[i] = (int32_t)prompt[i];

    static const sd_component_ops target_ops = {.begin = NULL, .resolve = ops_resolve_target};
    static const sd_component_ops draft_ops = {.begin = ops_begin_draft, .resolve = ops_resolve_draft};
    sd_ledger *ledger = sd_ledger_create();
    status = ledger ? sd_ledger_add(ledger, "target", SD_ROLE_TARGET, &target_ops, (__bridge void *)self) : SD_ERR_STATE;
    if (status == SD_OK) status = sd_ledger_add(ledger, "mtp_kv", SD_ROLE_DRAFT, &draft_ops, (__bridge void *)self);
    sd_decode_result res = {0};
    if (status == SD_OK) {
        sd_decode_args args = {.target = &target, .draft = &draft, .ledger = ledger,
            .limits = {.eos = o.eos, .n_eos = o.n_eos, .max_new = o.max_new, .max_positions = capacity},
            .k = o.k, .prompt = prompt32, .n_prompt = count, .first_token = (int32_t)first, .committed = count,
            .out = out32, .out_capacity = o.max_new};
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
    return YES;
}

- (BOOL)generatePlain:(const uint32_t *)prompt count:(uint32_t)count options:(Q4SpecOptions)o
               output:(uint32_t *)out stats:(Q4SpecStats *)stats error:(NSError **)error {
    if (![self checkRequest:prompt count:count options:o speculative:NO output:out stats:stats error:error]) return NO;
    memset(stats, 0, sizeof *stats);
    NSError *err = nil; uint32_t tok = 0;
    double t0 = now_s();
    if (![_target resetWithCapacity:count + o.max_new error:&err] ||
        ![_target append:prompt count:count logits:NULL greedy:&tok error:&err]) { if (error) *error = err; return NO; }
    uint32_t streamLimit = 0;
    if ([_target respondsToSelector:@selector(streamPrefillLimit)]) streamLimit = _target.streamPrefillLimit;
    const uint32_t passWidth = (streamLimit && count > _target.prefillTileLimit) ? streamLimit : _target.prefillTileLimit;
    stats->target_prefill_passes = 1 + (count - 1) / passWidth;
    stats->prefill_s = now_s() - t0;
    if ([_target respondsToSelector:@selector(markPrefillProfileEnd)]) [_target markPrefillProfileEnd];
    t0 = now_s();
    uint64_t n = 0; int stop = SD_STOP_NONE;
    for (;;) {
        out[n++] = tok;
        BOOL eos = NO;
        for (uint32_t i = 0; i < o.n_eos; ++i) if ((uint32_t)o.eos[i] == tok) eos = YES;
        if (eos) { stop = SD_STOP_EOS; break; }
        if (n == o.max_new) { stop = SD_STOP_LENGTH; break; }
        if (![_target append:&tok count:1 logits:NULL greedy:&tok error:&err]) { if (error) *error = err; return NO; }
        stats->target_decode_passes++;
    }
    stats->decode_s = now_s() - t0; stats->stop = stop; stats->n_tokens = n;
    return YES;
}
@end
