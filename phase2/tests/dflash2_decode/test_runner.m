/* Q4DFlash2Runner against a host hash-chain language model.
 *
 * The fake target is a deterministic hash-chain LM (hidden "state" = hash of every token so far) that publishes
 * DFlash2 taps with the same bank semantics as Q4Decoder: capture is off by default and cleared by reset or
 * toggle; an append exposes only its final tile as a COMMITTED tap; a verify exposes a TENTATIVE tap; keep-all
 * commits the verify tile, a partial keep publishes the replayed rows, keep-zero leaves the previous committed
 * tile; every mutating call poisons the borrowed buffer. The fake drafter validates exactly what the real
 * Q4DFlash2 validates (committed only, feature/layers/width, no gaps, rows already held skipped) and in addition
 * checks every row against the independently computed chain (right position, right hash, right slot) and that the
 * anchor handed to propose is the true pending token at position contextLength.
 *
 * Only runner logic is tested here: the sequence is the target's own greedy chain whatever the draft proposes, and
 * the drafter context is the committed prefix at every propose. Nothing here measures a model.
 * Run: bash phase2/tests/dflash2_decode/build.sh NEW_DIR && NEW_DIR/test_runner */
#import "../../../src/runtime/dflash2_decode.h"
#import "state_estimate.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { V = 61, TW = 8, TILE = 32 };
static const uint32_t kLayers[Q4_DFLASH2_TAP_COUNT] = {20, 24, 28, 32, 36};
static uint64_t sm(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull; return x ^ (x >> 31);
}
static uint64_t mix(uint64_t h, uint32_t x) { return sm(h ^ ((uint64_t)x + 1) * 0xFF51AFD7ED558CCDull) & 0xFFFFFFFFFFFFull; }
static const uint64_t H0 = 0x1234567890ABull;
static uint32_t F(uint64_t h) { return (uint32_t)((sm(h ^ 0xABCDEFull) >> 11) % V); }

static int g_fail, g_checks;
#define CHECK(cond, ...) do { g_checks++; if (!(cond)) { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

typedef struct { uint32_t *seq; uint64_t *hash; uint32_t n; } Truth;
static Truth make_truth(const uint32_t *prompt, uint32_t count, uint32_t extra) {
    Truth t = {malloc((count + extra) * sizeof(uint32_t)), malloc((count + extra) * sizeof(uint64_t)), count + extra};
    uint64_t h = H0;
    for (uint32_t p = 0; p < t.n; ++p) { t.seq[p] = p < count ? prompt[p] : F(t.hash[p - 1]); h = mix(h, t.seq[p]); t.hash[p] = h; }
    return t;
}
static NSError *err_of(NSString *m) { return [NSError errorWithDomain:@"fake" code:9 userInfo:@{NSLocalizedDescriptionKey:m}]; }

/* One tap row of slot k at position p: [hash lo, hash hi, position, slot + 1, 0...]. */
static void fill_tap(float *r, uint32_t slot, uint64_t pos, uint64_t hash) {
    memset(r, 0, TW * sizeof(float));
    r[0] = (float)(hash & 0xFFFFFF); r[1] = (float)((hash >> 24) & 0xFFFFFF); r[2] = (float)(pos & 0xFFFFFF); r[3] = (float)(slot + 1);
}

/* ---- target ---- */
/* The runner borrows addresses, not a Metal device. Provide the two buffer
 * getters used by this fixture so these checks need no GPU lane. */
@interface FixtureBuffer : NSObject
- (instancetype)initWithLength:(NSUInteger)length;
- (void *)contents;
- (NSUInteger)length;
@end
@implementation FixtureBuffer {
    NSMutableData *_data;
}
- (instancetype)initWithLength:(NSUInteger)length {
    if ((self = [super init])) _data = [[NSMutableData alloc] initWithLength:length];
    return self;
}
- (void *)contents { return _data.mutableBytes; }
- (NSUInteger)length { return _data.length; }
@end

typedef struct { uint32_t first, count; uint64_t hash[TILE]; } Bank;
@interface FakeTarget : NSObject <Q4DFlash2Target> {
    id<MTLBuffer> _hid, _tap; uint32_t _cap, _cursor, _tile, _pendN, _pendIds[8]; uint64_t _h, _pendHash[8];
    Bank _comm, _tent;
    uint64_t _demandHits, _demandFills;
    uint32_t _savedLength;
    uint64_t _savedHash;
    uint32_t _log[1024], _logN;   /* committed input tokens since the last reset (prefill + kept verify rows) */
}
@property int failVerifyAt, failResolveAt, failAppendAt;
@property(nonatomic) uint32_t prefillTileLimit;
/* 0 none; 1 committed flag drops after the first resolve; 2 keep-all never publishes the verify tile; 3 taps vanish after the first resolve */
@property int tapBug;
@property BOOL captureEnabled;
@property(nonatomic) BOOL lastResolveReplayed;
@property uint32_t verifyCalls, resolveCalls, replayCalls, appendCalls, toggleCalls, capturedTiles;
@property BOOL reportSplitDemand;
@property uint64_t demandHitsPerVerify, demandFillsPerVerify;
@property uint32_t resetCalls, lastResetCapacity;
@property uint64_t appendedTokens;   /* tokens accepted by append since creation (prefill work) */
- (BOOL)committedMatches:(const uint32_t *)seq count:(uint32_t)n;
@end
@implementation FakeTarget
- (instancetype)init {
    if (!(self = [super init])) return nil;
    _hid = (id)[[FixtureBuffer alloc] initWithLength:TILE * 4 * TW * sizeof(float)];
    _tap = (id)[[FixtureBuffer alloc] initWithLength:Q4_DFLASH2_TAP_COUNT * TILE * TW * sizeof(float)];
    _prefillTileLimit = TILE;
    _failVerifyAt = _failResolveAt = _failAppendAt = -1; return self;
}
- (void)poison { memset(_tap.contents, 0xFF, _tap.length); }   /* taps are borrowed until the next call */
- (void)logCommitted:(const uint32_t *)ids count:(uint32_t)n {
    for (uint32_t i = 0; i < n && _logN < 1024; ++i) _log[_logN++] = ids[i];
}
- (BOOL)committedMatches:(const uint32_t *)seq count:(uint32_t)n { return _logN == n && !memcmp(_log, seq, n * sizeof(uint32_t)); }
- (BOOL)resetWithCapacity:(uint32_t)c error:(NSError **)e { (void)e; [self poison]; _cap = c; _cursor = _tile = _pendN = 0; _h = H0; _comm.count = _tent.count = 0; _logN = 0; _resetCalls++; _lastResetCapacity = c; return YES; }
- (BOOL)append:(const uint32_t *)ids count:(uint32_t)n capturingPrefix:(uint32_t)length
        greedy:(uint32_t *)g error:(NSError **)e {
    if (length <= _cursor || length > _cursor + n || _pendN) { *e = err_of(@"bad capture cursor"); return NO; }
    _savedLength = length; _savedHash = _h;
    for (uint32_t i = 0; i < length - _cursor; ++i) _savedHash = mix(_savedHash, ids[i]);
    return [self append:ids count:n logits:NULL greedy:g error:e];
}
- (BOOL)restoreSessionPrefix:(uint32_t)n error:(NSError **)e {
    if (n != _savedLength || n > _cursor || _pendN) { *e = err_of(@"bad restore cursor"); return NO; }
    _logN = _cursor = n; _h = _savedHash;
    return YES;
}
- (void)discardSessionPrefix { _savedLength = 0; }
- (BOOL)setDFlash2TapCaptureEnabled:(BOOL)enabled error:(NSError **)e {
    _toggleCalls++;
    if (_pendN) { if (e) *e = err_of(@"Cannot change DFlash2 tap capture during verification"); return NO; }
    if (enabled != _captureEnabled) { _captureEnabled = enabled; _comm.count = _tent.count = 0; [self poison]; }
    return YES;
}
- (BOOL)append:(const uint32_t *)ids count:(uint32_t)n logits:(float *)l greedy:(uint32_t *)g error:(NSError **)e {
    (void)l;
    if (_pendN || !_cap || !ids || !n || n > _cap - _cursor) { if (e) *e = err_of(@"append rejected"); return NO; }
    if ((int)_appendCalls++ == _failAppendAt) { _cap = 0; if (e) *e = err_of(@"injected append failure"); return NO; }
    [self poison];
    for (uint32_t s = 0; s < n;) {
        uint32_t c = MIN(_prefillTileLimit, n - s);
        Bank b = {.first = _cursor, .count = c};
        for (uint32_t i = 0; i < c; ++i) { _h = mix(_h, ids[s + i]); b.hash[i] = _h; }
        if (_captureEnabled) { _comm = b; _capturedTiles++; }
        _cursor += c; _tile = c; s += c;
    }
    [self logCommitted:ids count:n]; _appendedTokens += n;
    if (g) *g = F(_h);
    return YES;
}
- (BOOL)verifyInputs:(const uint32_t *)ids count:(uint32_t)n argmax:(uint32_t *)rows error:(NSError **)e {
    if (!_cursor || !_cap || _pendN || !n || n > 8 || n > _cap - _cursor) { if (e) *e = err_of(@"verify rejected"); return NO; }
    [self poison]; uint64_t h = _h;
    for (uint32_t i = 0; i < n; ++i) { h = mix(h, ids[i]); _pendHash[i] = h; _pendIds[i] = ids[i]; rows[i] = F(h); }
    if (_reportSplitDemand) { _demandHits += _demandHitsPerVerify; _demandFills += _demandFillsPerVerify; }
    _pendN = n; _tile = n;   /* a failed verify leaves the decoder with an open verification, like a device fault mid-tile */
    if ((int)_verifyCalls++ == _failVerifyAt) { _cap = 0; if (e) *e = err_of(@"injected verify failure"); return NO; }
    if (_captureEnabled) {
        _tent = (Bank){.first = _cursor, .count = n};
        for (uint32_t i = 0; i < n; ++i) _tent.hash[i] = _pendHash[i];
        _capturedTiles++;
    }
    return YES;
}
- (BOOL)resolveKeeping:(uint32_t)keep error:(NSError **)e {
    uint32_t n = _pendN;
    if (!n || !_cap || keep > n) { if (e) *e = err_of(@"no pending prefix"); return NO; }
    _resolveCalls++; [self poison];
    if ((int)(_resolveCalls - 1) == _failResolveAt) { _cap = 0; _pendN = 0; if (e) *e = err_of(@"injected resolve failure"); return NO; }
    _pendN = 0;
    [self logCommitted:_pendIds count:keep];
    _lastResolveReplayed = keep && keep<n;
    if (keep == n) {
        _h = _pendHash[n - 1];
        if (_tent.count && _tapBug != 2) _comm = _tent;
        _tent.count = 0; _cursor += n; return YES;
    }
    if (_lastResolveReplayed) ++_replayCalls;
    _tent.count = 0;
    if (!keep) { _tile = 1; return YES; }   /* previous committed tile stays published */
    Bank b = {.first = _cursor, .count = keep};
    for (uint32_t i = 0; i < keep; ++i) { _h = mix(_h, _pendIds[i]); b.hash[i] = _h; }
    if (_captureEnabled) { _comm = b; _capturedTiles++; }
    _cursor += keep; _tile = keep; return YES;
}
- (BOOL)getDFlash2TargetTaps:(q4_dflash2_target_taps *)out {
    if (!out) return NO;
    *out = (q4_dflash2_target_taps){0};
    if (!_cap || !_captureEnabled) return NO;
    if (_tapBug == 3 && _resolveCalls > 0) return NO;
    const Bank *b = _tent.count ? &_tent : &_comm;
    if (!b->count) return NO;
    [self poison];
    float *base = _tap.contents;
    for (uint32_t k = 0; k < Q4_DFLASH2_TAP_COUNT; ++k)
        for (uint32_t i = 0; i < b->count; ++i) fill_tap(base + ((size_t)k * TILE + i) * TW, k, b->first + i, b->hash[i]);
    *out = (q4_dflash2_target_taps){.feature = Q4_DFLASH2_FEATURE_HC_MIXED_ATTN_READ, .firstToken = b->first, .tokenCount = b->count,
                                    .hiddenSize = TW, .committed = (b == &_comm) && !(_tapBug == 1 && _resolveCalls > 0)};
    for (uint32_t k = 0; k < Q4_DFLASH2_TAP_COUNT; ++k) { out->layers[k] = kLayers[k]; out->reads[k] = (hc_slice){_tap, k * TILE * TW * sizeof(float)}; }
    return YES;
}
- (hc_slice)lastTileHidden { return (hc_slice){_hid, 0}; }
- (uint32_t)lastTileCount { return _tile; }
- (BOOL)getSplitDemandCountsHits:(uint64_t *)hits fills:(uint64_t *)fills {
    if (!_reportSplitDemand) return NO;
    if (hits) *hits = _demandHits;
    if (fills) *fills = _demandFills;
    return YES;
}
@end

/* ---- draft ---- */
typedef enum { M_PERFECT, M_FLAKY, M_TAIL, M_NEVER, M_RECOVERING } Mode;
@interface FakeDraft : NSObject <Q4DFlash2Draft> {
    uint64_t *_held; uint32_t _cap, _len, _start; BOOL _have, _broken; Mode _mode; Truth _truth;
    NSData *_snapshot;
}
/* *At counts every call of that kind; silentAt returns success without storing the rows */
@property int failAppendAt, failProposeAt, silentAppendAt;
@property uint32_t appendCalls, rowAppends, rowsAdded, proposes, resets, fusedCalls;
- (instancetype)initWithMode:(Mode)m truth:(Truth)t;
- (void)setTruth:(Truth)t;   /* a session spans several prompts: the oracle chain is replaced between turns, held rows stay */
@end
@implementation FakeDraft
- (instancetype)initWithMode:(Mode)m truth:(Truth)t { if (!(self = [super init])) return nil; _mode = m; _truth = t; _failAppendAt = _failProposeAt = _silentAppendAt = -1; return self; }
- (void)setTruth:(Truth)t {
    _truth = t;
    if (_held && _cap < t.n + 16) { _held = realloc(_held, (t.n + 16) * sizeof *_held); memset(_held + _cap, 0, (t.n + 16 - _cap) * sizeof *_held); _cap = t.n + 16; }
}
- (void)dealloc { free(_held); }
- (uint32_t)contextLength { return _len; }
- (uint64_t)rowHash:(uint32_t)p { return p < _len ? _held[p] : 0; }
- (uint32_t)contextStart { return _start; }
- (uint32_t)ringCapacity { return 32; }
- (BOOL)saveSessionPrefix:(uint32_t)n error:(NSError **)e {
    if (!n || n > _len || (n < _len && _len > self.ringCapacity)) { *e = err_of(@"bad draft save"); return NO; }
    _snapshot = [NSData dataWithBytes:_held length:n * sizeof *_held];
    return YES;
}
- (void)discardSessionPrefix { _snapshot = nil; }
- (BOOL)rewindSessionPrefix:(uint32_t)n error:(NSError **)e {
    if (_broken || n > _len || _start) { *e = err_of(@"invalid draft rewind"); return NO; }
    if (_len > self.ringCapacity) {
        if (_snapshot.length != n * sizeof *_held) { *e = err_of(@"expired draft prefix"); return NO; }
        memcpy(_held, _snapshot.bytes, _snapshot.length);
    }
    _len = n;
    return YES;
}
- (BOOL)resetWithError:(NSError **)e { (void)e; free(_held); _cap = _truth.n + 16; _held = calloc(_cap, sizeof *_held); _len = _start = 0; _have = _broken = NO; _resets++; return YES; }
- (BOOL)appendContext:(const q4_dflash2_target_taps *)t appended:(uint32_t *)appended error:(NSError **)e {
    if (appended) *appended = 0;
    if (_broken || !_held) { if (e) *e = err_of(@"drafter unusable until reset"); return NO; }
    const int call = (int)_appendCalls++;
    if (call == _failAppendAt) { _broken = YES; if (e) *e = err_of(@"injected append failure"); return NO; }
    if (!t) { if (e) *e = err_of(@"append needs taps"); return NO; }
    if (t->feature != Q4_DFLASH2_FEATURE_HC_MIXED_ATTN_READ) { if (e) *e = err_of(@"tap feature is not the HC mixed attention read"); return NO; }
    if (!t->committed) { if (e) *e = err_of(@"tentative taps are not accepted as context"); return NO; }
    if (t->hiddenSize != TW || !t->tokenCount) { if (e) *e = err_of(@"tap hidden size or tile count wrong"); return NO; }
    for (uint32_t k = 0; k < Q4_DFLASH2_TAP_COUNT; ++k) {
        if (t->layers[k] != kLayers[k]) { if (e) *e = err_of(@"tap layer ids wrong"); return NO; }
        if (!t->reads[k].buffer || t->reads[k].buffer.length < t->reads[k].offset + (NSUInteger)t->tokenCount * TW * sizeof(float)) { if (e) *e = err_of(@"tap buffer missing or too small"); return NO; }
    }
    if (_have && t->firstToken > _len) { _broken = YES; if (e) *e = err_of([NSString stringWithFormat:@"tap starts at %u but context ends at %u (gap)", t->firstToken, _len]); return NO; }
    if (_have && t->firstToken < _start) { if (e) *e = err_of(@"tap starts before the context start"); return NO; }
    const uint32_t first = _have ? _len : t->firstToken;
    const uint32_t skip = _have && t->firstToken < _len ? MIN(_len - t->firstToken, t->tokenCount) : 0;
    const uint32_t rows = t->tokenCount - skip;
    if (!rows) return YES;
    if (call == _silentAppendAt) return YES;   /* claims success, holds nothing new */
    if (first + rows > _cap) { if (e) *e = err_of(@"context capacity"); return NO; }
    for (uint32_t i = skip; i < t->tokenCount; ++i) {
        const uint64_t p = (uint64_t)t->firstToken + i; uint64_t hash0 = 0;
        for (uint32_t k = 0; k < Q4_DFLASH2_TAP_COUNT; ++k) {
            const float *r = (const float *)((const char *)t->reads[k].buffer.contents + t->reads[k].offset) + (size_t)i * TW;
            if (isnan(r[0]) || r[3] != (float)(k + 1)) { _broken = YES; if (e) *e = err_of([NSString stringWithFormat:@"slot %u row %u reads a dead/poisoned tap or the wrong layer", k, i]); return NO; }
            if ((uint64_t)r[2] != p) { _broken = YES; if (e) *e = err_of([NSString stringWithFormat:@"slot %u row for position %llu holds position %llu", k, p, (uint64_t)r[2]]); return NO; }
            const uint64_t h = (uint64_t)r[0] | ((uint64_t)r[1] << 24);
            if (k && h != hash0) { _broken = YES; if (e) *e = err_of(@"slots of one row disagree"); return NO; }
            hash0 = h;
            if (p >= _truth.n || h != _truth.hash[p]) { _broken = YES; if (e) *e = err_of([NSString stringWithFormat:@"row %llu differs from the committed sequence", p]); return NO; }
        }
        _held[p] = hash0;
    }
    if (!_have) { _start = t->firstToken; _have = YES; }
    _len = first + rows; _rowAppends++; _rowsAdded += rows;
    if (appended) *appended = rows;
    return YES;
}
- (BOOL)proposeAnchor:(uint32_t)anchor count:(uint32_t)count tokens:(uint32_t *)tokens error:(NSError **)e {
    if (_broken || !_have || !_len || !count || count > 7 || !tokens) { if (e) *e = err_of(@"propose rejected (no context, bad count or broken)"); return NO; }
    if ((int)_proposes++ == _failProposeAt) { _broken = YES; if (e) *e = err_of(@"injected propose failure"); return NO; }
    if (_len >= _truth.n || anchor != _truth.seq[_len]) { if (e) *e = err_of([NSString stringWithFormat:@"anchor %u is not the pending token at position %u", anchor, _len]); return NO; }
    uint64_t h = mix(_held[_len - 1], anchor);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t t = F(h);
        if ((_mode == M_FLAKY && sm(h ^ 0x77) % 3 == 0) || (_mode == M_TAIL && i >= 2) ||
            ((_mode == M_NEVER || (_mode == M_RECOVERING && _proposes <= 3)) && i == 0)) t = (t + 1) % V;
        tokens[i] = t; h = mix(h, t);
    }
    return YES;
}
@end

/* The same drafter with the combined append+propose entry point (what Q4DFlash2 offers). */
@interface FakeFusedDraft : FakeDraft
@end
@implementation FakeFusedDraft
- (BOOL)appendContext:(const q4_dflash2_target_taps *)t appended:(uint32_t *)appended thenProposeAnchor:(uint32_t)anchor count:(uint32_t)count
               tokens:(uint32_t *)tokens error:(NSError **)e {
    self.fusedCalls++;
    if (![self appendContext:t appended:appended error:e]) return NO;
    return [self proposeAnchor:anchor count:count tokens:tokens error:e];
}
@end
static BOOL gFused;
static FakeDraft *new_draft(Mode m, Truth t) { return [[gFused ? [FakeFusedDraft class] : [FakeDraft class] alloc] initWithMode:m truth:t]; }

/* ---- cases ---- */
static NSString *kId = @"qwen4-test@rev", *kSha = @"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

typedef struct { uint32_t count, max_new, k; Mode mode; int eosKind; } Case;
static const char *mode_name(Mode m) { return m == M_PERFECT ? "perfect" : m == M_FLAKY ? "flaky" : m == M_TAIL ? "tail-wrong" : "never"; }

static void expected_of(const Truth *t, uint32_t count, uint32_t max_new, const int32_t *eos, uint32_t n_eos,
                        uint32_t *out, uint64_t *n, int *stop) {
    *n = 0; *stop = 0;
    for (uint32_t i = 0; i < max_new; ++i) {
        uint32_t tok = t->seq[count + i]; out[(*n)++] = tok;
        for (uint32_t j = 0; j < n_eos; ++j) if ((uint32_t)eos[j] == tok) { *stop = 1; return; }
        if (i + 1 == max_new) { *stop = 2; return; }
    }
}

static Q4DFlash2Runner *make_runner(FakeTarget *t, FakeDraft *d) {
    return [[Q4DFlash2Runner alloc] initWithTarget:t draft:d targetIdentity:kId draftIdentity:kId draftName:@"fake-dflash2" artifactSHA256:kSha];
}

static void run_case(Case c, int seed) {
    uint32_t prompt[128]; for (uint32_t i = 0; i < c.count; ++i) prompt[i] = (uint32_t)(sm((uint64_t)seed * 1000 + i) % V);
    Truth truth = make_truth(prompt, c.count, c.max_new + 16);
    int32_t eos[1]; uint32_t n_eos = 0;
    if (c.eosKind == 1) { eos[0] = (int32_t)truth.seq[c.count + MIN(3u, c.max_new - 1)]; n_eos = 1; }
    if (c.eosKind == 2) { eos[0] = (int32_t)truth.seq[c.count]; n_eos = 1; }
    if (c.eosKind == 3) { eos[0] = (int32_t)truth.seq[c.count + c.max_new - 1]; n_eos = 1; }
    uint32_t want[256]; uint64_t wantN; int wantStop;
    expected_of(&truth, c.count, c.max_new, eos, n_eos, want, &wantN, &wantStop);

    FakeTarget *t = [FakeTarget new]; FakeDraft *d = new_draft(c.mode, truth);
    t.prefillTileLimit = seed % 2 ? TILE : 8;
    Q4DFlash2Runner *r = make_runner(t, d);
    Q4SpecRunner *plainRunner = [[Q4SpecRunner alloc] initWithTarget:t draft:nil targetIdentity:kId draftIdentity:kId draftName:@"none" artifactSHA256:kSha];
    Q4SpecOptions o = {.k = c.k, .max_new = c.max_new, .eos = eos, .n_eos = n_eos, .trace = YES};
    uint32_t plain[256], spec[256]; Q4SpecStats ps; Q4DFlash2Stats ss; NSError *err = nil;
    char tag[160]; snprintf(tag, sizeof tag, "k=%u mode=%s count=%u max_new=%u eos=%d", c.k, mode_name(c.mode), c.count, c.max_new, c.eosKind);

    BOOL ok = [plainRunner generatePlain:prompt count:c.count options:o output:plain stats:&ps error:&err];
    CHECK(ok && ps.n_tokens == wantN && !memcmp(plain, want, wantN * sizeof(uint32_t)) && ps.stop == wantStop, "%s plain != independent chain", tag);
    CHECK(t.capturedTiles == 0 && !t.captureEnabled, "%s plain baseline captured %u tap tiles", tag, t.capturedTiles);

    t.verifyCalls = t.resolveCalls = t.replayCalls = 0;
    err = nil; ok = [r generate:prompt count:c.count options:o output:spec stats:&ss error:&err];
    CHECK(ok, "%s spec failed: %s", tag, err.localizedDescription.UTF8String);
    CHECK(!t.captureEnabled, "%s tap capture left on", tag);
    if (!ok) { free(truth.seq); free(truth.hash); return; }
    CHECK(ss.n_tokens == wantN && !memcmp(spec, want, wantN * sizeof(uint32_t)) && ss.stop == wantStop, "%s spec sequence/stop differ from plain greedy (stop %d vs %d)", tag, ss.stop, wantStop);
    CHECK(ss.rounds == t.verifyCalls && ss.target_decode_passes == t.verifyCalls && t.resolveCalls == t.verifyCalls, "%s pass accounting %llu/%u/%u", tag, ss.rounds, t.verifyCalls, t.resolveCalls);
    CHECK(ss.target_replay_rounds == t.replayCalls, "%s replay accounting %llu/%u", tag, ss.target_replay_rounds, t.replayCalls);
    CHECK(ss.target_prefill_passes == 1 + (c.count - 1) / t.prefillTileLimit, "%s prefill passes %llu", tag, ss.target_prefill_passes);
    uint64_t histMatched = 0, histRounds = 0;
    for (uint32_t m = 0; m <= Q4_SPEC_MAX_DRAFT; ++m) { histMatched += m * ss.matched_hist[m]; histRounds += ss.matched_hist[m]; }
    CHECK(histMatched == ss.matched && ss.matched <= ss.drafted, "%s matched histogram %llu vs %llu", tag, histMatched, ss.matched);
    CHECK(histRounds + ss.no_draft_rounds == ss.rounds, "%s rounds %llu = draft rounds %llu + no-draft rounds %llu", tag, ss.rounds, histRounds, ss.no_draft_rounds);
    CHECK(ss.emitted + 1 == ss.n_tokens, "%s emitted %llu tokens %llu", tag, ss.emitted, ss.n_tokens);
    CHECK(r.roundTrace.count == ss.rounds, "%s trace rows %lu rounds %llu", tag, (unsigned long)r.roundTrace.count, ss.rounds);
    /* drafter context: whole prompt from position 0, contiguous committed rows, one propose per drafting round */
    CHECK(ss.context_start == 0 && d.contextStart == 0, "%s drafter context starts at %u (prompt must be ingested from 0)", tag, d.contextStart);
    CHECK(d.rowsAdded == d.contextLength && ss.context_rows == d.rowsAdded && ss.context_length == d.contextLength, "%s context rows %u/%llu length %u/%u", tag, d.rowsAdded, ss.context_rows, d.contextLength, ss.context_length);
    CHECK(ss.context_appends == d.rowAppends, "%s context appends %llu/%u", tag, ss.context_appends, d.rowAppends);
    CHECK(ss.propose_calls == d.proposes && ss.propose_calls == histRounds, "%s propose calls %llu/%u draft rounds %llu", tag, ss.propose_calls, d.proposes, histRounds);
    if (gFused) CHECK(ss.fused_calls == d.fusedCalls && (ss.propose_calls ? ss.fused_calls + 1 == ss.propose_calls : !ss.fused_calls),
                      "%s fused rounds %llu (drafter saw %u) of %llu proposals", tag, ss.fused_calls, d.fusedCalls, ss.propose_calls);
    else CHECK(!ss.fused_calls && !d.fusedCalls, "%s unfused draft reported %llu fused rounds", tag, ss.fused_calls);
    CHECK(ss.fused_s <= ss.propose_s && ss.prefill_context_s <= ss.context_s, "%s fused/prefill timing is not a subset of propose/context", tag);
    CHECK(d.contextLength >= c.count && d.contextLength + 1 <= c.count + ss.n_tokens, "%s final context %u outside [%u, %llu]", tag, d.contextLength, c.count, c.count + ss.n_tokens - 1);
    if (c.mode == M_PERFECT) {
        CHECK(ss.matched == ss.drafted, "%s perfect draft rejected: %llu/%llu", tag, ss.matched, ss.drafted);
        CHECK(n_eos || t.replayCalls == 0, "%s perfect draft rolled back the target %u times", tag, t.replayCalls);
        if (!n_eos) CHECK(ss.rounds == (c.max_new - 1 + c.k) / (c.k + 1), "%s rounds %llu", tag, ss.rounds);
    }
    if (c.mode == M_NEVER && ss.drafted) CHECK(ss.matched == 0 && t.replayCalls == ss.target_replay_rounds, "%s never-draft matched %llu", tag, ss.matched);
    /* every round is the target's own argmax chain */
    uint64_t seenWidths[Q4_SPEC_MAX_BATCH + 1] = {0};
    uint64_t plannedWidths[Q4_SPEC_MAX_DRAFT + 1] = {0};
    for (NSDictionary *row in r.roundTrace) {
        const NSArray *tg = row[@"target"]; const uint32_t at = [row[@"committed"] unsignedIntValue];
        seenWidths[tg.count]++;
        /* One pending token already exists. Leave room for the verifier's bonus token.
         * Proposal precedes draft-EOS clipping, so it can be wider than the verified suffix. */
        plannedWidths[MIN(c.k, c.max_new - (at - c.count) - 2)]++;
        /* rows after the first rejected draft were computed from a wrong input: only 0...matched follow the chain */
        for (NSUInteger i = 0; i <= [row[@"matched"] unsignedIntegerValue] && i < tg.count; ++i)
            CHECK([tg[i] unsignedIntValue] == truth.seq[at + i + 1], "%s round at %u: target row %lu != chain", tag, at, (unsigned long)i);
    }
    for (unsigned w = 1; w <= Q4_SPEC_MAX_BATCH; ++w) {
        CHECK(ss.verify_count[w] == seenWidths[w], "%s verify width %u differs from trace", tag, w);
        if (w <= Q4_SPEC_MAX_DRAFT) CHECK(ss.propose_count[w] == plannedWidths[w], "%s propose width %u differs from remaining budget", tag, w);
    }
    free(truth.seq); free(truth.hash);
}

typedef struct { const char *name; int fv, fr, fa, da, dp, ds, bug; Mode mode; } Fault;

static void test_faults(void) {
    uint32_t prompt[40]; for (uint32_t i = 0; i < 40; ++i) prompt[i] = (uint32_t)(sm(555 + i) % V);
    Truth truth = make_truth(prompt, 40, 64);
    uint32_t want[30], got[30]; uint64_t wantN; int wantStop; expected_of(&truth, 40, 30, NULL, 0, want, &wantN, &wantStop);
    const Fault cases[] = {
        {"target verify#0", 0, -1, -1, -1, -1, -1, 0, M_FLAKY}, {"target verify#5", 5, -1, -1, -1, -1, -1, 0, M_FLAKY},
        {"target resolve#0", -1, 0, -1, -1, -1, -1, 0, M_FLAKY}, {"target resolve#2", -1, 2, -1, -1, -1, -1, 0, M_FLAKY},
        {"target prefill append#1", -1, -1, 1, -1, -1, -1, 0, M_FLAKY},
        {"draft context append#0 (first prefill chunk)", -1, -1, -1, 0, -1, -1, 0, M_FLAKY}, {"draft context append#1 (second prefill chunk)", -1, -1, -1, 1, -1, -1, 0, M_FLAKY},
        {"draft context append#3 (round)", -1, -1, -1, 3, -1, -1, 0, M_FLAKY},
        {"draft propose#0", -1, -1, -1, -1, 0, -1, 0, M_FLAKY}, {"draft propose#4", -1, -1, -1, -1, 4, -1, 0, M_FLAKY},
        {"draft claims success but holds nothing (prefill)", -1, -1, -1, -1, -1, 0, 0, M_FLAKY}, {"draft claims success but holds nothing (round)", -1, -1, -1, -1, -1, 2, 0, M_FLAKY},
        {"target publishes the verify tile as tentative", -1, -1, -1, -1, -1, -1, 1, M_PERFECT},
        {"target never publishes committed rows after keep-all", -1, -1, -1, -1, -1, -1, 2, M_PERFECT},
        {"target loses its taps after the first round", -1, -1, -1, -1, -1, -1, 3, M_PERFECT},
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; ++i) {
        const Fault f = cases[i];
        FakeTarget *t = [FakeTarget new]; FakeDraft *d = new_draft(f.mode, truth);
        t.failVerifyAt = f.fv; t.failResolveAt = f.fr; t.failAppendAt = f.fa; t.tapBug = f.bug;
        d.failAppendAt = f.da; d.failProposeAt = f.dp; d.silentAppendAt = f.ds;
        Q4DFlash2Runner *r = make_runner(t, d);
        Q4SpecOptions o = {.k = 3, .max_new = 30}; Q4DFlash2Stats s; NSError *err = nil;
        BOOL ok = [r generate:prompt count:40 options:o output:got stats:&s error:&err];
        CHECK(!ok && err.localizedDescription.length, "fault '%s' not surfaced (ok=%d)", f.name, ok);
        if (ok) continue;
        /* the runner never recovers silently, but reset + a clean rerun (the failed verify left the target
         * mid-verification) must reproduce plain greedy and leave capture off */
        t.failVerifyAt = t.failResolveAt = t.failAppendAt = -1; t.tapBug = 0; d.failAppendAt = d.failProposeAt = d.silentAppendAt = -1;
        t.verifyCalls = t.resolveCalls = t.appendCalls = 0; d.appendCalls = d.proposes = 0;
        err = nil; ok = [r generate:prompt count:40 options:o output:got stats:&s error:&err];
        CHECK(ok && s.n_tokens == wantN && !memcmp(got, want, sizeof want), "fault '%s': rerun after reset differs (%s)", f.name, err.localizedDescription.UTF8String);
        CHECK(!t.captureEnabled, "fault '%s': tap capture left on after the clean rerun", f.name);
    }
    free(truth.seq); free(truth.hash);
}

static void test_refusals(void) {
    uint32_t prompt[4] = {1, 2, 3, 4}, out[8]; Q4DFlash2Stats s; NSError *err = nil;
    Truth truth = make_truth(prompt, 4, 16);
    FakeTarget *t = [FakeTarget new]; FakeDraft *d = new_draft(M_PERFECT, truth);
    Q4SpecOptions ok4 = {.k = 2, .max_new = 8};
    NSString *shas[] = {@"", @"0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef", [kSha substringToIndex:63]};
    for (int i = 0; i < 3; ++i) {
        Q4DFlash2Runner *r = [[Q4DFlash2Runner alloc] initWithTarget:t draft:d targetIdentity:kId draftIdentity:kId draftName:@"fake" artifactSHA256:shas[i]];
        CHECK(![r generate:prompt count:4 options:ok4 output:out stats:&s error:&err], "bad digest %d accepted", i);
    }
    Q4DFlash2Runner *foreign = [[Q4DFlash2Runner alloc] initWithTarget:t draft:d targetIdentity:kId draftIdentity:@"other@rev" draftName:@"fake" artifactSHA256:kSha];
    t.appendCalls = 0;
    CHECK(![foreign generate:prompt count:4 options:ok4 output:out stats:&s error:&err] && err.localizedDescription.length, "foreign draft identity accepted");
    CHECK(t.appendCalls == 0 && d.resets == 0 && t.toggleCalls == 0, "refused draft ran device work (appends %u, drafter resets %u, capture toggles %u)", t.appendCalls, d.resets, t.toggleCalls);
    Q4DFlash2Runner *r = make_runner(t, d);
    Q4SpecOptions bad[] = {{.k = 0, .max_new = 8}, {.k = 8, .max_new = 8}, {.k = 2, .max_new = 0}};
    for (int i = 0; i < 3; ++i) CHECK(![r generate:prompt count:4 options:bad[i] output:out stats:&s error:&err], "bad options %d accepted", i);
    CHECK(![r generate:prompt count:0 options:ok4 output:out stats:&s error:&err], "empty prompt accepted");
    CHECK(t.toggleCalls == 0 && d.resets == 0, "rejected request touched the device (%u toggles, %u resets)", t.toggleCalls, d.resets);
    free(truth.seq); free(truth.hash);
}

static void test_adaptive_with_taps(void) {
    uint32_t prompt[20], got[40];
    for (unsigned i = 0; i < 20; ++i) prompt[i] = (uint32_t)(sm(731 + i) % V);
    Truth truth = make_truth(prompt, 20, 56);
    for (unsigned which = 0; which <= 2; ++which) {
        const BOOL causal = which != 0, adaptive = which != 1;
        FakeTarget *target = [FakeTarget new];
        target.prefillTileLimit = 8;
        FakeDraft *draft = new_draft(adaptive ? M_RECOVERING : M_TAIL, truth);
        Q4DFlash2Runner *runner = make_runner(target, draft);
        Q4SpecOptions o = {.k=4,.max_new=40,.causalTarget=causal,.adaptiveK=adaptive,.trace=YES};
        NSError *err = nil; Q4DFlash2Stats s;
        const BOOL ok = [runner generate:prompt count:20 options:o output:got stats:&s error:&err];
        CHECK(ok, "adaptive causal=%u lost its committed taps: %s", causal, err.localizedDescription.UTF8String);
        if (!ok) continue;
        CHECK(s.n_tokens == 40 && !memcmp(got,truth.seq + 20,sizeof got), "adaptive causal=%u differs from plain", causal);
        if (causal && adaptive) {
            CHECK(!target.toggleCalls && !target.capturedTiles && !target.verifyCalls && !target.resolveCalls &&
                  target.appendCalls == 40 && !draft.resets && !draft.proposes && !draft.appendCalls &&
                  s.target_decode_passes == 39 && s.adaptive_b1_rounds == 39 && !runner.roundTrace.count,
                  "adaptive canonical B1 did not use the unmodified no-draft/no-tap plain loop");
            continue;
        }
        if (adaptive) CHECK(s.adaptive_fallbacks == 2 && s.adaptive_b1_rounds == 6 &&
              s.adaptive_probe_rounds == 2 && s.adaptive_reenables == 1 && s.verify_count[1] >= 6,
              "adaptive causal=%u did not fall back, probe twice and resume", causal);
        if (adaptive) CHECK(s.propose_count[4] > 2 && draft.contextLength > 20 + 12,
              "adaptive causal=%u did not resume real K=4 drafting with fresh taps", causal);
        if (causal) {
            CHECK(target.verifyCalls == 0 && target.resolveCalls == 0 && s.target_decode_passes == 39 &&
                  s.verify_count[1] == 39 && target.appendCalls == 42 && s.context_length == 58,
                  "causal fallback entered a target transaction or failed to ingest each prior committed B1 tile");
        } else {
            CHECK(target.verifyCalls == s.rounds && target.resolveCalls == s.rounds && s.verify_count[5] > 2,
                  "batched adaptive target did not resume wide verification");
        }
    }
    free(truth.seq); free(truth.hash);
}
/* The round fusion switch: the same drafter with and without the combined call yields the same sequence and rows. */
static void test_fusion_switch(void) {
    uint32_t prompt[35]; for (uint32_t i = 0; i < 35; ++i) prompt[i] = (uint32_t)(sm(909 + i) % V);
    Truth truth = make_truth(prompt, 35, 48);
    gFused = YES;
    for (int on = 0; on < 2; ++on) {
        FakeTarget *t = [FakeTarget new]; FakeDraft *d = new_draft(M_FLAKY, truth);
        Q4DFlash2Runner *r = make_runner(t, d); r.combinedRoundAppend = on;
        Q4SpecOptions o = {.k = 4, .max_new = 40}; Q4DFlash2Stats s; NSError *err = nil; uint32_t got[40];
        const BOOL ok = [r generate:prompt count:35 options:o output:got stats:&s error:&err];
        CHECK(ok && s.n_tokens == 40 && !memcmp(got, truth.seq + 35, sizeof got), "fusion switch %d: %s", on, err.localizedDescription.UTF8String);
        CHECK(on ? s.fused_calls && s.fused_calls == d.fusedCalls : !s.fused_calls && !d.fusedCalls,
              "fusion switch %d: %llu fused rounds reported, drafter saw %u", on, s.fused_calls, d.fusedCalls);
        CHECK(d.rowsAdded == d.contextLength && s.context_rows == d.rowsAdded, "fusion switch %d: context rows %llu vs drafter %u", on, s.context_rows, d.rowsAdded);
    }
    free(truth.seq); free(truth.hash);
}

/* Adaptive K=0 rounds sync the drafter without proposing. The round fusion must still hand those taps to the drafter
 * before the target runs (they alias its buffers), so repeated zero-match -> cooldown -> probe cycles leave the fused
 * path with the very rows, tokens and accepted counts of the serial path. */
static void test_adaptive_fusion_equivalence(void) {
    enum { N = 20, NEW = 80 };
    uint32_t prompt[N]; for (uint32_t i = 0; i < N; ++i) prompt[i] = (uint32_t)(sm(1301 + i) % V);
    Truth truth = make_truth(prompt, N, NEW + 24);
    static const Mode modes[] = {M_NEVER, M_RECOVERING, M_FLAKY};
    static const uint32_t ks[] = {1, 3, 7};
    gFused = YES;
    for (size_t mi = 0; mi < sizeof modes / sizeof *modes; ++mi)
        for (size_t ki = 0; ki < sizeof ks / sizeof *ks; ++ki) {
            Q4DFlash2Stats st[2]; FakeDraft *d[2]; FakeTarget *tg[2]; NSArray *trace[2]; uint32_t got[2][NEW]; BOOL ok[2];
            for (int on = 0; on < 2; ++on) {
                tg[on] = [FakeTarget new]; tg[on].prefillTileLimit = 8; d[on] = new_draft(modes[mi], truth);
                Q4DFlash2Runner *r = make_runner(tg[on], d[on]); r.combinedRoundAppend = on;
                Q4SpecOptions o = {.k = ks[ki], .max_new = NEW, .adaptiveK = YES, .trace = YES}; NSError *err = nil;
                ok[on] = [r generate:prompt count:N options:o output:got[on] stats:&st[on] error:&err];
                CHECK(ok[on], "adaptive fusion mode %d k=%u fused=%d: %s", (int)modes[mi], ks[ki], on, err.localizedDescription.UTF8String);
                if (!ok[on]) continue;
                trace[on] = r.roundTrace;
                CHECK(st[on].n_tokens == NEW && !memcmp(got[on], truth.seq + N, sizeof got[on]),
                      "adaptive fusion mode %d k=%u fused=%d: tokens differ from the committed sequence", (int)modes[mi], ks[ki], on);
                /* The first proposal follows the prefill ingest and a probe right after K=0 rounds follows their standalone append:
                 * neither has rows to fuse. */
                CHECK(on ? st[on].fused_calls == d[on].fusedCalls && st[on].fused_calls < st[on].propose_calls : !st[on].fused_calls && !d[on].fusedCalls,
                      "adaptive fusion mode %d k=%u fused=%d: %llu fused rounds of %llu proposals, drafter saw %u", (int)modes[mi], ks[ki], on,
                      st[on].fused_calls, st[on].propose_calls, d[on].fusedCalls);
            }
            if (!ok[0] || !ok[1]) continue;
            const Q4DFlash2Stats *a = &st[0], *b = &st[1];
            if (modes[mi] == M_NEVER) CHECK(a->adaptive_fallbacks >= 3 && a->adaptive_b1_rounds >= 9 && a->adaptive_probe_rounds >= 3,
                  "adaptive fusion k=%u: repeated zero-match rounds did not cycle through cooldown and probe (%llu fallbacks, %llu K=0, %llu probes)",
                  ks[ki], a->adaptive_fallbacks, a->adaptive_b1_rounds, a->adaptive_probe_rounds);
            CHECK(a->rounds == b->rounds && a->drafted == b->drafted && a->matched == b->matched && a->no_draft_rounds == b->no_draft_rounds &&
                  !memcmp(a->matched_hist, b->matched_hist, sizeof a->matched_hist) &&
                  a->adaptive_fallbacks == b->adaptive_fallbacks && a->adaptive_b1_rounds == b->adaptive_b1_rounds &&
                  a->adaptive_probe_rounds == b->adaptive_probe_rounds && a->adaptive_reenables == b->adaptive_reenables &&
                  !memcmp(a->verify_count, b->verify_count, sizeof a->verify_count) && !memcmp(a->propose_count, b->propose_count, sizeof a->propose_count) &&
                  a->target_decode_passes == b->target_decode_passes && a->target_replay_rounds == b->target_replay_rounds &&
                  tg[0].verifyCalls == tg[1].verifyCalls && tg[0].resolveCalls == tg[1].resolveCalls && tg[0].appendCalls == tg[1].appendCalls,
                  "adaptive fusion mode %d k=%u: round accounting differs between serial and fused", (int)modes[mi], ks[ki]);
            CHECK([trace[0] isEqualToArray:trace[1]], "adaptive fusion mode %d k=%u: per-round drafts/decisions/matched differ", (int)modes[mi], ks[ki]);
            CHECK(a->context_rows == b->context_rows && a->context_appends == b->context_appends && a->context_length == b->context_length &&
                  a->context_start == b->context_start && d[0].contextLength == d[1].contextLength && d[0].rowsAdded == d[1].rowsAdded &&
                  d[0].rowAppends == d[1].rowAppends && d[0].appendCalls == d[1].appendCalls && d[0].proposes == d[1].proposes,
                  "adaptive fusion mode %d k=%u: drafter context length or append counts differ", (int)modes[mi], ks[ki]);
            BOOL same = YES;
            for (uint32_t p = d[0].contextStart; p < d[0].contextLength; ++p) same &= [d[0] rowHash:p] == [d[1] rowHash:p] && [d[0] rowHash:p] == truth.hash[p];
            CHECK(same, "adaptive fusion mode %d k=%u: drafter context rows differ from the committed sequence", (int)modes[mi], ks[ki]);
        }
    free(truth.seq); free(truth.hash);
}

static void test_adaptive_split_demand(void) {
    enum { N = 16, NEW = 32 };
    uint32_t prompt[N]; for (uint32_t i = 0; i < N; ++i) prompt[i] = 100 + i;
    Truth truth = make_truth(prompt, N, NEW);
    /* Mode M_TAIL matches 2 tokens out of k=4 (acc=0.50 < 0.55, no 2-zero streak).
     * With 50% demand miss ratio (>= 0.35), runner should step down to K/2 (adaptive_half_rounds > 0). */
    FakeTarget *tg = [FakeTarget new];
    tg.reportSplitDemand = YES;
    tg.demandHitsPerVerify = 100;
    tg.demandFillsPerVerify = 100;
    FakeDraft *d = new_draft(M_TAIL, truth);
    Q4DFlash2Runner *r = make_runner(tg, d);
    uint32_t got[NEW] = {0};
    Q4DFlash2Stats st = {0};
    Q4SpecOptions o = {.k = 4, .max_new = NEW, .adaptiveK = YES};
    NSError *err = nil;
    BOOL ok = [r generate:prompt count:N options:o output:got stats:&st error:&err];
    CHECK(ok, "adaptive split-demand failed: %s", err.localizedDescription.UTF8String);
    CHECK(st.n_tokens == NEW && !memcmp(got, truth.seq + N, sizeof got), "adaptive split-demand tokens differ");
    CHECK(st.adaptive_half_rounds > 0, "expected adaptive_half_rounds > 0 under 50%% miss + low acc");

    /* Without split-demand reporting (resident mode), adaptive_half_rounds stays 0. */
    FakeTarget *tgRes = [FakeTarget new];
    FakeDraft *dRes = new_draft(M_TAIL, truth);
    Q4DFlash2Runner *rRes = make_runner(tgRes, dRes);
    uint32_t gotRes[NEW] = {0};
    Q4DFlash2Stats stRes = {0};
    ok = [rRes generate:prompt count:N options:o output:gotRes stats:&stRes error:&err];
    CHECK(ok, "adaptive resident failed: %s", err.localizedDescription.UTF8String);
    CHECK(stRes.n_tokens == NEW && !memcmp(gotRes, truth.seq + N, sizeof gotRes), "adaptive resident tokens differ");
    CHECK(stRes.adaptive_half_rounds == 0, "resident mode unexpectedly triggered half-K");
    free(truth.seq); free(truth.hash);
}

/* ---- session reuse and streaming ----
 * Oracle: the host chain of the whole prompt (the fake target's state is the hash of every committed input, so a
 * wrongly reused state changes the first greedy token). Full reuse excludes the pending last output.
 * With a checkpoint, an edited suffix may instead reuse the exact saved prefix. */
@interface BurstLog : NSObject
@property(nonatomic) uint32_t tokenCalls, polls, maxBurst, cancelAtToken;
@property(nonatomic) BOOL cancelOnPoll, badArgs, badFirst;
@property(nonatomic, readonly) NSMutableData *ids;
- (BOOL)tokens:(const uint32_t *)t count:(uint32_t)n;
@end
@implementation BurstLog
- (instancetype)init { if ((self = [super init])) _ids = [NSMutableData data]; return self; }
/* count 0 is a cancellation poll (pointer NULL); otherwise the first call carries exactly the first token */
- (BOOL)tokens:(const uint32_t *)t count:(uint32_t)n {
    if (!n) { _polls++; if (t) _badArgs = YES; return !_cancelOnPoll; }
    if (!t) { _badArgs = YES; return YES; }
    if (!_tokenCalls && n != 1) _badFirst = YES;
    ++_tokenCalls; _maxBurst = MAX(_maxBurst, n); [_ids appendBytes:t length:n * sizeof *t];
    return !(_cancelAtToken && _tokenCalls == _cancelAtToken);
}
@end

/* eosIndex: -1 none, else the greedy token at that generated index is the stop token.
 * expectCached: exact cachedPromptTokens (0 = cold reset), -1 only checks the cold/warm bookkeeping is self-consistent. */
typedef struct { uint32_t k, max_new; int eosIndex, expectCached; } TurnSpec;
typedef struct { BOOL ok; uint64_t n; uint32_t cached, verifyDelta; uint64_t appendDelta; } Turn;

static void fill_prompt(uint32_t *p, uint32_t n, uint64_t seed) { for (uint32_t i = 0; i < n; ++i) p[i] = (uint32_t)(sm(seed * 1000 + i) % V); }
/* prompt += generated ids + suffix fresh tokens; returns the new count */
static uint32_t grow(uint32_t *p, uint32_t n, const uint32_t *gen, uint32_t genN, uint32_t suffix, uint64_t seed) {
    if (genN) memcpy(p + n, gen, genN * sizeof *p);
    n += genN;
    for (uint32_t i = 0; i < suffix; ++i) p[n++] = (uint32_t)(sm(seed * 977 + i) % V);
    return n;
}
static Q4DFlash2Runner *make_session(FakeTarget *t, FakeDraft *d, uint32_t capacity) {
    Q4DFlash2Runner *r = make_runner(t, d); r.sessionCapacity = capacity; return r;
}

static Turn run_turn(Q4DFlash2Runner *r, FakeTarget *t, FakeDraft *d, const uint32_t *prompt, uint32_t count, TurnSpec s,
                     BurstLog *log, uint32_t *out, const char *tag) {
    Turn turn = {0};
    if (!log) log = [BurstLog new];
    const BOOL cancelled = log.cancelAtToken || log.cancelOnPoll;
    Truth truth = make_truth(prompt, count, s.max_new + 16);
    int32_t eos[1]; uint32_t nEos = 0;
    if (s.eosIndex >= 0) { eos[0] = (int32_t)truth.seq[count + (uint32_t)s.eosIndex]; nEos = 1; }
    uint32_t want[64]; uint64_t wantN; int wantStop;
    expected_of(&truth, count, s.max_new, eos, nEos, want, &wantN, &wantStop);
    [d setTruth:truth];
    r.tokenHandler = ^BOOL(const uint32_t *toks, uint32_t n) { return [log tokens:toks count:n]; };
    const uint32_t resets0 = t.resetCalls, verify0 = t.verifyCalls; const uint64_t app0 = t.appendedTokens;
    Q4SpecOptions o = {.k = s.k, .max_new = s.max_new, .eos = nEos ? eos : NULL, .n_eos = nEos};
    Q4DFlash2Stats st; memset(&st, 0, sizeof st); NSError *err = nil;
    const BOOL ok = [r generate:prompt count:count options:o output:out stats:&st error:&err];
    r.tokenHandler = nil;
    turn.ok = ok; turn.n = st.n_tokens; turn.cached = r.cachedPromptTokens;
    turn.verifyDelta = t.verifyCalls - verify0; turn.appendDelta = t.appendedTokens - app0;
    const uint32_t resetDelta = t.resetCalls - resets0;
    const size_t seen = log.ids.length / sizeof(uint32_t);
    CHECK(!log.badArgs, "%s: handler got a NULL pointer with a count or a pointer with count 0", tag);
    CHECK(!t.captureEnabled, "%s: tap capture left on", tag);
    /* whatever the outcome, every token handed out is the greedy chain, in order */
    CHECK(seen <= wantN && !memcmp(log.ids.bytes, want, seen * sizeof(uint32_t)), "%s: handler tokens are not a prefix of the greedy chain", tag);
    if (cancelled || !ok) {
        CHECK(cancelled ? !ok : ok, "%s: generate %s: %s", tag, cancelled ? "reported success after cancellation" : "failed", err.localizedDescription.UTF8String);
        if (cancelled) CHECK(err.localizedDescription.length, "%s: cancellation carries no error", tag);
        free(truth.seq); free(truth.hash); return turn;
    }
    CHECK(st.n_tokens == wantN && !memcmp(out, want, wantN * sizeof(uint32_t)) && st.stop == wantStop,
          "%s: output/stop differ from the greedy chain (n %llu vs %llu, stop %d vs %d)", tag, st.n_tokens, wantN, st.stop, wantStop);
    CHECK(!log.badFirst && seen == wantN && !memcmp(log.ids.bytes, out, wantN * sizeof(uint32_t)) && log.tokenCalls >= 1 && log.tokenCalls <= 1 + st.rounds,
          "%s: handler bursts (%u calls, %zu tokens, first-call-bad %d) do not equal the %llu generated ids over %llu rounds", tag, log.tokenCalls, seen, log.badFirst, wantN, st.rounds);
    /* the target holds exactly the committed inputs: prompt + generated except the final pending token */
    CHECK([t committedMatches:truth.seq count:count + (uint32_t)wantN - 1], "%s: target committed inputs differ from prompt + output - pending", tag);
    if (s.expectCached >= 0) CHECK(turn.cached == (uint32_t)s.expectCached, "%s: cachedPromptTokens %u, expected %d", tag, turn.cached, s.expectCached);
    if (!turn.cached) CHECK(resetDelta == 1 && turn.appendDelta == count, "%s: cold start did %u resets and prefilled %llu of %u tokens", tag, resetDelta, turn.appendDelta, count);
    else CHECK(turn.cached < count && resetDelta == 0 && turn.appendDelta == count - turn.cached,
               "%s: warm start (cached %u of %u) did %u resets and prefilled %llu tokens", tag, turn.cached, count, resetDelta, turn.appendDelta);
    CHECK(d.contextLength >= count && d.contextLength + 1 <= count + st.n_tokens, "%s: drafter context length %u outside [%u, %llu]", tag, d.contextLength, count, count + st.n_tokens - 1);
    BOOL rows = YES;
    for (uint32_t p = d.contextStart; p < d.contextLength; ++p) rows &= [d rowHash:p] == truth.hash[p];
    CHECK(rows, "%s: drafter context rows differ from the committed sequence", tag);
    free(truth.seq); free(truth.hash);
    return turn;
}

/* generate without an oracle expectation (refusals and injected faults); the chain is only for the drafter */
static BOOL raw_generate(Q4DFlash2Runner *r, FakeDraft *d, const uint32_t *prompt, uint32_t count, uint32_t k, uint32_t max_new, NSError **err) {
    Truth truth = make_truth(prompt, count, max_new + 16); [d setTruth:truth];
    uint32_t scratch[64]; Q4SpecOptions o = {.k = k, .max_new = max_new}; Q4DFlash2Stats st;
    const BOOL ok = [r generate:prompt count:count options:o output:scratch stats:&st error:err];
    [d setTruth:(Truth){0}]; free(truth.seq); free(truth.hash);
    return ok;
}

static void test_session_checkpoint(void) {
    uint32_t prompt[256], out[64];
    fill_prompt(prompt, 49, 312);
    FakeTarget *t = [FakeTarget new]; t.prefillTileLimit = 7;
    FakeDraft *d = new_draft(M_FLAKY, (Truth){0});
    Q4DFlash2Runner *r = make_session(t, d, 256);
    r.sessionPrefixTokens = 23;  /* crosses a tile and ends inside the next */
    BurstLog *seed = [BurstLog new];
    run_turn(r, t, d, prompt, 49, (TurnSpec){4, 9, -1, 0}, seed, out, "seed shared prefix");
    CHECK(seed.polls == 7, "checkpoint changed the prefill tiling: %u chunks", seed.polls);
    uint32_t count = grow(prompt, 49, out, 9, 3, 101);
    run_turn(r, t, d, prompt, count, (TurnSpec){4, 6, -1, 57}, nil, out, "prefer full extension");
    ++prompt[23];
    run_turn(r, t, d, prompt, 39, (TurnSpec){4, 6, -1, 23}, nil, out, "branch after prefix");
    count = grow(prompt, 39, out, 6, 2, 102);
    run_turn(r, t, d, prompt, count, (TurnSpec){4, 3, -1, 44}, nil, out, "extend new branch");
    ++prompt[23];
    run_turn(r, t, d, prompt, 24, (TurnSpec){4, 1, -1, 23}, nil, out, "rewind to single input");
    ++prompt[22];
    run_turn(r, t, d, prompt, 39, (TurnSpec){4, 4, -1, 0}, nil, out, "edited system");
    BurstLog *cancel = [BurstLog new]; cancel.cancelAtToken = 1;
    run_turn(r, t, d, prompt, 35, (TurnSpec){4, 4, -1, 23}, cancel, out, "cancel restored branch");
    run_turn(r, t, d, prompt, 35, (TurnSpec){4, 4, -1, 0}, nil, out, "discard cancelled checkpoint");
    run_turn(r, t, d, prompt, 23, (TurnSpec){4, 4, -1, 0}, nil, out, "no suffix to prefill");
    r.sessionPrefixTokens = 15;
    run_turn(r, t, d, prompt, 30, (TurnSpec){4, 2, -1, 0}, nil, out, "new checkpoint boundary");
    r.sessionPrefixTokens = 0;
    run_turn(r, t, d, prompt, 28, (TurnSpec){4, 2, -1, 0}, nil, out, "disable checkpoint");

    /* The draft ring wraps inside the second tile. Saving the draft must
     * not split the target append or lose any of the suffix's taps. */
    [r invalidateSession];
    t.prefillTileLimit = 32;
    r.sessionPrefixTokens = 39;
    BurstLog *wrapped = [BurstLog new];
    run_turn(r, t, d, prompt, 49, (TurnSpec){4, 9, -1, 0}, wrapped, out, "capture after draft wrap");
    CHECK(wrapped.polls == 2, "split target at wrapped draft boundary");
    ++prompt[39];
    run_turn(r, t, d, prompt, 45, (TurnSpec){4, 9, -1, 39}, nil, out, "restore after draft wrap");
}

/* previous prompt + generated ids + suffix, with and without a suffix, over three turns, against a fresh runner */
static void test_session_multiturn(void) {
    static const Mode modes[] = {M_PERFECT, M_FLAKY, M_TAIL, M_NEVER};
    static const uint32_t ks[] = {1, 3, 7}, suffixes[] = {0, 1, 5, 33}, newTokens[3] = {9, 12, 7};
    int run = 0;
    for (size_t mi = 0; mi < sizeof modes / sizeof *modes; ++mi)
        for (size_t ki = 0; ki < sizeof ks / sizeof *ks; ++ki)
            for (size_t si = 0; si < sizeof suffixes / sizeof *suffixes; ++si, ++run) {
                uint32_t prompt[256], out[3][64], freshOut[64], count = 37; fill_prompt(prompt, count, 41);
                FakeTarget *t = [FakeTarget new]; t.prefillTileLimit = run % 2 ? TILE : 8;
                FakeDraft *d = new_draft(modes[mi], (Truth){0});
                Q4DFlash2Runner *r = make_session(t, d, 256);
                uint32_t expectCached = 0;
                for (int turn = 0; turn < 3; ++turn) {
                    char tag[128]; snprintf(tag, sizeof tag, "multiturn mode=%s k=%u suffix=%u turn=%d", mode_name(modes[mi]), ks[ki], suffixes[si], turn);
                    const TurnSpec spec = {.k = ks[ki], .max_new = newTokens[turn], .eosIndex = -1, .expectCached = (int)expectCached};
                    const Turn tr = run_turn(r, t, d, prompt, count, spec, nil, out[turn], tag);
                    if (!tr.ok) break;
                    if (turn) {   /* the same prompt on a never-used runner */
                        FakeTarget *ft = [FakeTarget new]; ft.prefillTileLimit = t.prefillTileLimit;
                        FakeDraft *fd = new_draft(modes[mi], (Truth){0});
                        Q4DFlash2Runner *fr = make_runner(ft, fd);
                        const TurnSpec fresh = {.k = ks[ki], .max_new = newTokens[turn], .eosIndex = -1, .expectCached = 0};
                        const Turn f = run_turn(fr, ft, fd, prompt, count, fresh, nil, freshOut, tag);
                        CHECK(f.ok && f.n == tr.n && !memcmp(freshOut, out[turn], tr.n * sizeof(uint32_t)), "%s: reused output differs from a fresh run", tag);
                        CHECK(tr.appendDelta + expectCached == count && f.appendDelta == count, "%s: reuse prefilled %llu, fresh %llu of %u", tag, tr.appendDelta, f.appendDelta, count);
                    }
                    expectCached = count + (uint32_t)tr.n - 1;
                    count = grow(prompt, count, out[turn], (uint32_t)tr.n, suffixes[si], 100 + (uint64_t)turn);
                }
            }
}

/* A reusable state is the previous committed inputs; any earlier divergence, a shorter prompt, or an unrelated prompt is cold */
typedef struct { int kind; uint32_t arg; } Variant;   /* 0: flip token arg, 1: truncate to arg tokens, 2: unrelated prompt */
static void test_session_prefix_mismatch(void) {
    enum { C1 = 37, N1 = 9, COMMITTED = C1 + N1 - 1 };
    static const Variant vs[] = {
        {0, 0}, {0, 1}, {0, 18}, {0, C1 - 1}, {0, C1}, {0, COMMITTED - 1},   /* inside the committed history: cold */
        {0, COMMITTED},       /* the pending token was never fed: a different one still reuses everything committed */
        {0, COMMITTED + 1},   /* first suffix token */
        {1, COMMITTED + 1},   /* previous prompt + output, nothing else: the pending token is the lone suffix */
        {1, COMMITTED},       /* equals the committed state: nothing left to prefill, so not a strict extension */
        {1, COMMITTED - 1}, {1, C1}, {1, 1},   /* shorter than the committed state */
        {2, 0},
    };
    static const Mode modes[] = {M_PERFECT, M_FLAKY};
    static const uint32_t ks[] = {3, 7};
    for (size_t mi = 0; mi < 2; ++mi)
        for (size_t ki = 0; ki < 2; ++ki)
            for (size_t vi = 0; vi < sizeof vs / sizeof *vs; ++vi) {
                const Variant v = vs[vi];
                char tag[128]; snprintf(tag, sizeof tag, "mismatch mode=%s k=%u kind=%d arg=%u", mode_name(modes[mi]), ks[ki], v.kind, v.arg);
                uint32_t p1[128], p2[128], out1[64], out2[64], out3[64];
                FakeTarget *t = [FakeTarget new]; t.prefillTileLimit = 8;
                FakeDraft *d = new_draft(modes[mi], (Truth){0});
                Q4DFlash2Runner *r = make_session(t, d, 256);
                fill_prompt(p1, C1, 44);
                const Turn t1 = run_turn(r, t, d, p1, C1, (TurnSpec){ks[ki], N1, -1, 0}, nil, out1, tag);
                if (!t1.ok) continue;
                CHECK(t1.n == N1, "%s: turn 1 produced %llu tokens", tag, t1.n);
                memcpy(p2, p1, C1 * sizeof *p1); memcpy(p2 + C1, out1, N1 * sizeof *out1);
                uint32_t c2 = C1 + N1; int expect = 0;
                if (v.kind == 0) {
                    c2 = grow(p2, c2, NULL, 0, 4, 91);
                    p2[v.arg] = (p2[v.arg] + 1) % V;
                    expect = v.arg >= COMMITTED ? COMMITTED : 0;
                } else if (v.kind == 1) {
                    c2 = v.arg; expect = v.arg > COMMITTED ? COMMITTED : 0;
                } else { c2 = 60; fill_prompt(p2, c2, 55); }
                const Turn t2 = run_turn(r, t, d, p2, c2, (TurnSpec){ks[ki], 8, -1, expect}, nil, out2, tag);
                if (!t2.ok) continue;
                /* the cold reset re-seeds the session: the next extension is warm again */
                const uint32_t committed2 = c2 + (uint32_t)t2.n - 1;
                c2 = grow(p2, c2, out2, (uint32_t)t2.n, 2, 93);
                run_turn(r, t, d, p2, c2, (TurnSpec){ks[ki], 6, -1, (int)committed2}, nil, out3, tag);
            }
}

/* EOS ends a turn with the stop token pending: reuse still covers exactly prompt + output - stop token */
static void test_session_eos(void) {
    static const Mode modes[] = {M_PERFECT, M_FLAKY, M_NEVER};
    static const uint32_t ks[] = {1, 4, 7};
    static const int eosIdx[] = {0, 1, 3, 7};
    for (size_t mi = 0; mi < 3; ++mi)
        for (size_t ki = 0; ki < 3; ++ki)
            for (size_t ei = 0; ei < 4; ++ei) {
                char tag[128]; snprintf(tag, sizeof tag, "eos mode=%s k=%u eosIndex=%d", mode_name(modes[mi]), ks[ki], eosIdx[ei]);
                uint32_t prompt[160], out1[64], out2[64], out3[64], count = 29; fill_prompt(prompt, count, 71 + (uint64_t)ei);
                FakeTarget *t = [FakeTarget new]; t.prefillTileLimit = ei % 2 ? 8 : TILE;
                FakeDraft *d = new_draft(modes[mi], (Truth){0});
                Q4DFlash2Runner *r = make_session(t, d, 256);
                const Turn t1 = run_turn(r, t, d, prompt, count, (TurnSpec){ks[ki], 9, eosIdx[ei], 0}, nil, out1, tag);
                if (!t1.ok) continue;
                int expect = (int)(count + t1.n - 1);
                count = grow(prompt, count, out1, (uint32_t)t1.n, 3, 72);   /* EOS stays in the history */
                const Turn t2 = run_turn(r, t, d, prompt, count, (TurnSpec){ks[ki], 10, 2, expect}, nil, out2, tag);
                if (!t2.ok) continue;
                expect = (int)(count + t2.n - 1);
                count = grow(prompt, count, out2, (uint32_t)t2.n, 0, 73);
                run_turn(r, t, d, prompt, count, (TurnSpec){ks[ki], 6, -1, expect}, nil, out3, tag);
            }
}

/* max_new=1: the lone token is pending, so only the prompt is committed */
static void test_session_max_new_one(void) {
    static const Mode modes[] = {M_PERFECT, M_NEVER, M_FLAKY};
    static const uint32_t ks[] = {1, 4}, suffixes[] = {0, 2}, newTokens[6] = {1, 1, 1, 9, 1, 1};
    for (size_t mi = 0; mi < 3; ++mi)
        for (size_t ki = 0; ki < 2; ++ki)
            for (size_t si = 0; si < 2; ++si) {
                uint32_t prompt[200], out[64], count = 31; fill_prompt(prompt, count, 61);
                FakeTarget *t = [FakeTarget new]; t.prefillTileLimit = 8;
                FakeDraft *d = new_draft(modes[mi], (Truth){0});
                Q4DFlash2Runner *r = make_session(t, d, 256);
                int expect = 0;
                for (int turn = 0; turn < 6; ++turn) {
                    char tag[128]; snprintf(tag, sizeof tag, "max_new=1 mode=%s k=%u suffix=%u turn=%d", mode_name(modes[mi]), ks[ki], suffixes[si], turn);
                    const Turn tr = run_turn(r, t, d, prompt, count, (TurnSpec){ks[ki], newTokens[turn], -1, expect}, nil, out, tag);
                    if (!tr.ok) break;
                    CHECK(tr.n == newTokens[turn], "%s: produced %llu tokens", tag, tr.n);
                    if (newTokens[turn] == 1) CHECK(!tr.verifyDelta, "%s: a one-token turn ran %u verify passes", tag, tr.verifyDelta);
                    expect = (int)(count + tr.n - 1);
                    count = grow(prompt, count, out, (uint32_t)tr.n, suffixes[si], 62 + (uint64_t)turn);
                }
            }
}

/* tokenHandler bursts concatenate to the generated ids: cold, warm, EOS, tiny and long turns */
static void test_burst_handler(void) {
    static const Mode modes[] = {M_PERFECT, M_FLAKY, M_TAIL, M_NEVER};
    static const uint32_t ks[] = {1, 2, 4, 7}, news[] = {1, 2, 3, 9, 40}, caps[] = {0, 256};
    static const int eosIdx[] = {-1, 0, 2};
    int run = 0;
    for (size_t mi = 0; mi < 4; ++mi)
        for (size_t ki = 0; ki < 4; ++ki)
            for (size_t ni = 0; ni < 5; ++ni)
                for (size_t ei = 0; ei < 3; ++ei)
                    for (size_t ci = 0; ci < 2; ++ci, ++run) {
                        char tag[128]; snprintf(tag, sizeof tag, "bursts mode=%s k=%u max_new=%u eosIndex=%d cap=%u", mode_name(modes[mi]), ks[ki], news[ni], eosIdx[ei], caps[ci]);
                        uint32_t prompt[160], out[64], out2[64], count = 41; fill_prompt(prompt, count, 81 + (uint64_t)run % 5);
                        FakeTarget *t = [FakeTarget new]; t.prefillTileLimit = run % 2 ? TILE : 8;
                        FakeDraft *d = new_draft(modes[mi], (Truth){0});
                        Q4DFlash2Runner *r = make_session(t, d, caps[ci]);
                        BurstLog *log = [BurstLog new];
                        const Turn t1 = run_turn(r, t, d, prompt, count, (TurnSpec){ks[ki], news[ni], eosIdx[ei], 0}, log, out, tag);
                        if (!t1.ok) continue;
                        if (news[ni] == 1) CHECK(log.tokenCalls == 1 && t1.n == 1, "%s: one token took %u handler calls", tag, log.tokenCalls);
                        if (modes[mi] == M_PERFECT && ks[ki] >= 3 && news[ni] >= 9 && eosIdx[ei] < 0)
                            CHECK(log.maxBurst > 1, "%s: a perfect draft still streamed single tokens", tag);
                        const int expect = caps[ci] ? (int)(count + t1.n - 1) : 0;
                        count = grow(prompt, count, out, (uint32_t)t1.n, 3, 82);
                        run_turn(r, t, d, prompt, count, (TurnSpec){ks[ki], news[ni], -1, expect}, nil, out2, tag);
                    }
}

/* A NO from the handler stops the turn; the retry must not trust whatever the cancelled turn left behind */
static void test_session_cancellation(void) {
    enum { N = 70 };
    static const Mode modes[] = {M_PERFECT, M_FLAKY};
    static const uint32_t ks[] = {1, 4};
    for (size_t mi = 0; mi < 2; ++mi)
        for (size_t ki = 0; ki < 2; ++ki)
            for (int scen = 0; scen < 3; ++scen)       /* cancel after the first token, after the second handler call, during prefill */
                for (int retry = 0; retry < 2; ++retry) {   /* the same prompt again, an extension by what the handler saw */
                    char tag[128]; snprintf(tag, sizeof tag, "cancel mode=%s k=%u scenario=%d retry=%d", mode_name(modes[mi]), ks[ki], scen, retry);
                    uint32_t prompt[160], out[64], out2[64]; fill_prompt(prompt, N, 91 + (uint64_t)scen);
                    FakeTarget *t = [FakeTarget new]; t.prefillTileLimit = 8;
                    FakeDraft *d = new_draft(modes[mi], (Truth){0});
                    Q4DFlash2Runner *r = make_session(t, d, 256);
                    BurstLog *log = [BurstLog new];
                    if (scen == 0) log.cancelAtToken = 1; else if (scen == 1) log.cancelAtToken = 2; else log.cancelOnPoll = YES;
                    const Turn c = run_turn(r, t, d, prompt, N, (TurnSpec){ks[ki], 20, -1, -1}, log, out, tag);
                    CHECK(log.tokenCalls == (scen == 0 ? 1u : scen == 1 ? 2u : 0u), "%s: handler got %u token calls after saying NO", tag, log.tokenCalls);
                    if (scen == 0) CHECK(!c.verifyDelta && log.ids.length == sizeof(uint32_t), "%s: ran %u verify passes after the first token was refused", tag, c.verifyDelta);
                    if (scen == 2) CHECK(log.polls >= 1 && c.appendDelta < N && !log.ids.length, "%s: prefill cancel polled %u times, prefilled %llu of %u", tag, log.polls, c.appendDelta, N);
                    uint32_t count = N; int expect = 0;
                    if (retry) {
                        const uint32_t seen = (uint32_t)(log.ids.length / sizeof(uint32_t));
                        memcpy(out2, log.ids.bytes, seen * sizeof(uint32_t));
                        count = grow(prompt, N, out2, seen, 3, 94);   /* cancelling invalidates: even an extension is cold */
                    }
                    const Turn again = run_turn(r, t, d, prompt, count, (TurnSpec){ks[ki], 12, -1, expect}, nil, out2, tag);
                    CHECK(again.ok, "%s: retry after cancellation failed", tag);
                }
}

/* invalidateSession forces the next turn cold, repeatedly and when there is nothing to drop */
static void test_session_invalidate(void) {
    static const Mode modes[] = {M_PERFECT, M_FLAKY};
    for (size_t mi = 0; mi < 2; ++mi) {
        char tag[96]; snprintf(tag, sizeof tag, "invalidate mode=%s", mode_name(modes[mi]));
        uint32_t prompt[200], out[64], count = 35; fill_prompt(prompt, count, 21);
        FakeTarget *t = [FakeTarget new]; t.prefillTileLimit = 8;
        FakeDraft *d = new_draft(modes[mi], (Truth){0});
        Q4DFlash2Runner *r = make_session(t, d, 256);
        [r invalidateSession];   /* nothing to drop yet */
        static const int invalidateBefore[] = {0, 0, 1, 0, 2, 0};   /* number of invalidateSession calls before each turn */
        int expect = 0; BOOL warmSeen = NO;
        for (size_t turn = 0; turn < sizeof invalidateBefore / sizeof *invalidateBefore; ++turn) {
            for (int i = 0; i < invalidateBefore[turn]; ++i) [r invalidateSession];
            if (invalidateBefore[turn]) expect = 0;
            const Turn tr = run_turn(r, t, d, prompt, count, (TurnSpec){3, 8, -1, expect}, nil, out, tag);
            if (!tr.ok) break;
            warmSeen |= tr.cached > 0;
            expect = (int)(count + tr.n - 1);
            count = grow(prompt, count, out, (uint32_t)tr.n, 2, 22 + turn);
        }
        CHECK(warmSeen, "%s: no turn ever reused the session", tag);
    }
}

/* count + max_new beyond sessionCapacity is refused; the reservation is the capacity itself */
static void test_session_capacity(void) {
    enum { CAP = 64 };
    static const Mode modes[] = {M_PERFECT, M_FLAKY};
    for (size_t mi = 0; mi < 2; ++mi) {
        char tag[96]; snprintf(tag, sizeof tag, "capacity mode=%s", mode_name(modes[mi]));
        uint32_t prompt[160], out[64], count = 40; fill_prompt(prompt, count, 31);
        NSError *err = nil;
        FakeTarget *t = [FakeTarget new]; t.prefillTileLimit = 8;
        FakeDraft *d = new_draft(modes[mi], (Truth){0});
        Q4DFlash2Runner *r = make_session(t, d, CAP);
        /* exactly count + max_new == capacity fits, and reset reserved the whole capacity */
        const Turn exact = run_turn(r, t, d, prompt, count, (TurnSpec){3, CAP - 40, -1, 0}, nil, out, tag);
        CHECK(exact.ok && t.lastResetCapacity == CAP, "%s: reset reserved %u positions instead of %u", tag, t.lastResetCapacity, (unsigned)CAP);
        CHECK(!raw_generate(r, d, prompt, count, 3, CAP - 40 + 1, &err) && err.localizedDescription.length, "%s: prompt 40 + 25 new beyond capacity accepted", tag);
        const Turn after = run_turn(r, t, d, prompt, count, (TurnSpec){3, CAP - 40, -1, -1}, nil, out, tag);
        CHECK(after.ok, "%s: a fitting request after a refusal failed", tag);
        /* growing history: the bound applies to the whole prompt, not to the suffix */
        count = 30; fill_prompt(prompt, count, 32);
        const Turn a = run_turn(r, t, d, prompt, count, (TurnSpec){3, 10, -1, -1}, nil, out, tag);
        if (!a.ok) continue;
        int expect = (int)(count + a.n - 1);
        count = grow(prompt, count, out, (uint32_t)a.n, 10, 33);   /* 50 */
        const Turn b = run_turn(r, t, d, prompt, count, (TurnSpec){3, CAP - count, -1, expect}, nil, out, tag);
        CHECK(b.ok && b.cached == (uint32_t)expect, "%s: second turn of the session reused %u, expected %d", tag, b.cached, expect);
        if (!b.ok) continue;
        err = nil;
        CHECK(!raw_generate(r, d, prompt, count, 3, CAP - count + 1, &err) && err.localizedDescription.length, "%s: warm turn exceeding capacity by one accepted", tag);
        const uint32_t c3 = grow(prompt, count, out, (uint32_t)b.n, 1, 34);
        err = nil;
        CHECK(!raw_generate(r, d, prompt, c3, 3, 1, &err) && err.localizedDescription.length, "%s: a prompt of %u + 1 new accepted under capacity %u", tag, c3, (unsigned)CAP);
        const Turn retry = run_turn(r, t, d, prompt, count, (TurnSpec){3, CAP - count, -1, 0}, nil, out, tag);   /* a refusal invalidates the session */
        CHECK(retry.ok, "%s: fitting retry after capacity refusals failed", tag);
    }
}

/* default sessionCapacity 0 never persists, and switching it never revives a non-persistent state */
static void test_session_defaults(void) {
    FakeTarget *t = [FakeTarget new]; t.prefillTileLimit = 8;
    FakeDraft *d = new_draft(M_FLAKY, (Truth){0});
    Q4DFlash2Runner *r = make_runner(t, d);
    CHECK(r.sessionCapacity == 0 && r.cachedPromptTokens == 0 && r.tokenHandler == nil, "fresh runner: capacity %u cached %u", r.sessionCapacity, r.cachedPromptTokens);
    uint32_t prompt[200], out[64], count = 33; fill_prompt(prompt, count, 11);
    static const uint32_t caps[] = {0, 0, 0, 128, 128, 0, 0};
    static const BOOL warm[] = {NO, NO, NO, NO, YES, NO, NO};   /* only the second turn under a nonzero capacity may reuse */
    uint32_t committed = 0;
    for (size_t turn = 0; turn < sizeof caps / sizeof *caps; ++turn) {
        char tag[96]; snprintf(tag, sizeof tag, "defaults turn=%zu cap=%u", turn, caps[turn]);
        r.sessionCapacity = caps[turn];
        const uint32_t resets0 = d.resets;
        const Turn tr = run_turn(r, t, d, prompt, count, (TurnSpec){3, 7, -1, warm[turn] ? (int)committed : 0}, nil, out, tag);
        if (!tr.ok) break;
        if (!warm[turn]) CHECK(d.resets == resets0 + 1, "%s: cold turn reset the drafter %u times", tag, d.resets - resets0);
        committed = count + (uint32_t)tr.n - 1;
        count = grow(prompt, count, out, (uint32_t)tr.n, 2, 12 + turn);
    }
}

/* a turn that failed inside the target or drafter leaves no reusable session */
static void test_session_after_fault(void) {
    static const struct { const char *name; int fv, fr, fa; } cases[] = {{"verify#0", 0, -1, -1}, {"resolve#0", -1, 0, -1}, {"prefill append#1", -1, -1, 1}};
    for (size_t ci = 0; ci < sizeof cases / sizeof *cases; ++ci) {
        char tag[96]; snprintf(tag, sizeof tag, "fault %s", cases[ci].name);
        uint32_t prompt[96], out[64], count = 40; fill_prompt(prompt, count, 51);
        FakeTarget *t = [FakeTarget new]; t.prefillTileLimit = 8;
        FakeDraft *d = new_draft(M_FLAKY, (Truth){0});
        Q4DFlash2Runner *r = make_session(t, d, 256);
        t.failVerifyAt = cases[ci].fv; t.failResolveAt = cases[ci].fr; t.failAppendAt = cases[ci].fa;
        NSError *err = nil;
        CHECK(!raw_generate(r, d, prompt, count, 3, 12, &err) && err.localizedDescription.length, "%s: fault not surfaced", tag);
        t.failVerifyAt = t.failResolveAt = t.failAppendAt = -1; t.verifyCalls = t.resolveCalls = t.appendCalls = 0; d.appendCalls = d.proposes = 0;
        count = grow(prompt, count, NULL, 0, 6, 52);   /* extends the failed turn's prompt: still must not be reused */
        const Turn tr = run_turn(r, t, d, prompt, count, (TurnSpec){3, 10, -1, 0}, nil, out, tag);
        CHECK(tr.ok, "%s: clean turn after the fault failed", tag);
        if (!tr.ok) continue;
        const int expect = (int)(count + tr.n - 1);
        count = grow(prompt, count, out, (uint32_t)tr.n, 2, 53);
        run_turn(r, t, d, prompt, count, (TurnSpec){3, 8, -1, expect}, nil, out, tag);
    }
}

static void test_rollback_reserve(void) {
    const state_model model = {.layers=40, .fullAttentionLayers=10, .linearKeyHeads=16,
        .linearValueHeads=32, .linearKeyDim=128, .linearValueDim=128, .convKernel=4};
    const uint64_t arena = 65863680; /* 30 FP32 recurrent matrices and convolution windows */
    q4_decoder_options options = {.expertMode=Q4DecoderExpertSplitExact, .forceExactSplit=YES};
    for (int heavy = 0; heavy <= 1; ++heavy) {
        options.heavyExact = heavy;
        for (int spec = 0; spec <= 1; ++spec) {
            state_estimate e = {0};
            state_add_deltanet(&e, model, state_needs_rollback(&options, spec));
            CHECK(e.bufferBytes == arena * (heavy || spec ? 2 : 1),
                  "incorrect DeltaNet reserve for heavy=%d spec=%d", heavy, spec);
        }
    }
    options.heavyExact = NO;
    options.commitOnlyLo2 = YES;
    CHECK(!state_needs_rollback(&options, YES), "causal append charged verification state");
    options.commitOnlyLo2 = NO;
    options.forceExactSplit = NO;
    CHECK(state_needs_rollback(&options, NO), "guarded append omitted recovery state");
}

int main(void) { @autoreleasepool {
    test_rollback_reserve();
    static const uint32_t counts[] = {1, 2, 31, 32, 33, 35, 46, 64, 70}, news[] = {1, 2, 3, 9, 40};
    int cases = 0;
    for (int pass = 0; pass < 2; ++pass) {
        gFused = pass;   /* every group runs against the plain drafter, then against the one with the combined call */
        for (uint32_t k = 1; k <= Q4_SPEC_MAX_DRAFT; ++k)
            for (int m = 0; m < 4; ++m)
                for (size_t ci = 0; ci < sizeof counts / sizeof *counts; ++ci)
                    for (size_t ni = 0; ni < sizeof news / sizeof *news; ++ni)
                        for (int e = 0; e < 4; ++e, ++cases) run_case((Case){counts[ci], news[ni], k, (Mode)m, e}, cases % 17 + 1);
        test_faults();
        test_refusals();
        test_adaptive_with_taps();
    }
    test_fusion_switch();
    test_adaptive_fusion_equivalence();
    test_adaptive_split_demand();
    for (int pass = 0; pass < 2; ++pass) {
        gFused = pass;
        test_session_multiturn();
        test_session_checkpoint();
        test_session_prefix_mismatch();
        test_session_eos();
        test_session_max_new_one();
        test_burst_handler();
        test_session_cancellation();
        test_session_invalidate();
        test_session_capacity();
        test_session_defaults();
        test_session_after_fault();
    }
    printf("dflash2_decode runner: %d cases, %d checks, %d failures\n", cases, g_checks, g_fail);
    return g_fail ? 1 : 0;
} }
