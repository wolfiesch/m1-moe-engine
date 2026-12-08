/* Q4SpecRunner against a host hash-chain language model.
 *
 * The model is a deterministic causal chain: the state after tokens x_0..x_p is h_p = mix(h_{p-1}, x_p) and the
 * target's next token is F(h_p). The fake target stores that state (and position) in the hidden rows it hands out;
 * the fake MTP draft reads it back and predicts F(mix(h_p, x_{p+1})). A draft is therefore exactly right only if
 * the runner fed it the TRUE hidden row of the TRUE position together with the TRUE following token, in causal
 * order, after every rollback; any stale, shifted, rejected or chain-derived row changes the hash and either trips
 * a truth check inside the draft or lowers acceptance, which the perfect-draft cases require to be 100%.
 * Nothing here runs a real model: it checks the runner's state machine, rollback and accounting only. */
#import "../../../src/runtime/mtp_decode.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { V = 61, HW = 8, ROW = 4 * HW, TILE = 32 };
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

static void fill_row(float *rows, uint32_t i, uint64_t pos, uint64_t hash) {
    float *r = rows + (size_t)i * ROW; memset(r, 0, ROW * sizeof(float));
    r[0] = (float)(hash & 0xFFFFFF); r[1] = (float)((hash >> 24) & 0xFFFFFF); r[2] = (float)(pos & 0xFFFFFF); r[3] = 1.0f;
}
static NSError *err_of(NSString *m) { return [NSError errorWithDomain:@"fake" code:9 userInfo:@{NSLocalizedDescriptionKey:m}]; }

/* ---- target ---- */
@interface FakeTarget : NSObject <Q4SpecTarget> {
    id<MTLBuffer> _buf; uint32_t _cap, _cursor, _tile, _pendN, _pendIds[8]; uint64_t _h, _pendHash[8];
}
@property int failVerifyAt, failResolveAt, failAppendAt;
@property(nonatomic) uint32_t prefillTileLimit;
@property(nonatomic) BOOL lastResolveReplayed;
@property uint32_t verifyCalls, resolveCalls, replayCalls, appendCalls;
- (instancetype)initWithDevice:(id<MTLDevice>)d;
@end
@implementation FakeTarget
- (instancetype)initWithDevice:(id<MTLDevice>)d {
    if (!(self = [super init])) return nil;
    _buf = [d newBufferWithLength:TILE * ROW * sizeof(float) options:MTLResourceStorageModeShared];
    _prefillTileLimit = TILE;
    _failVerifyAt = _failResolveAt = _failAppendAt = -1; return self;
}
- (float *)rows { return _buf.contents; }
- (void)poison { memset(_buf.contents, 0xFF, _buf.length); }   /* the borrowed tile is dead after the next call */
- (BOOL)resetWithCapacity:(uint32_t)c error:(NSError **)e { (void)e; [self poison]; _cap = c; _cursor = _tile = _pendN = 0; _h = H0; return YES; }
- (BOOL)append:(const uint32_t *)ids count:(uint32_t)n logits:(float *)l greedy:(uint32_t *)g error:(NSError **)e {
    (void)l;
    if (_pendN || !_cap || !ids || !n || n > _cap - _cursor) { if (e) *e = err_of(@"append rejected"); return NO; }
    if ((int)_appendCalls++ == _failAppendAt) { _cap = 0; if (e) *e = err_of(@"injected append failure"); return NO; }
    for (uint32_t s = 0; s < n;) {
        uint32_t c = MIN(_prefillTileLimit, n - s); [self poison];
        for (uint32_t i = 0; i < c; ++i) { _h = mix(_h, ids[s + i]); fill_row(self.rows, i, _cursor + i, _h); }
        _cursor += c; _tile = c; s += c;
    }
    if (g) *g = F(_h);
    return YES;
}
- (BOOL)verifyInputs:(const uint32_t *)ids count:(uint32_t)n argmax:(uint32_t *)rows error:(NSError **)e {
    if (!_cursor || !_cap || _pendN || !n || n > 8 || n > _cap - _cursor) { if (e) *e = err_of(@"verify rejected"); return NO; }
    if ((int)_verifyCalls++ == _failVerifyAt) { _cap = 0; if (e) *e = err_of(@"injected verify failure"); return NO; }
    [self poison]; uint64_t h = _h;
    for (uint32_t i = 0; i < n; ++i) { h = mix(h, ids[i]); _pendHash[i] = h; _pendIds[i] = ids[i]; rows[i] = F(h); fill_row(self.rows, i, _cursor + i, h); }
    _pendN = n; _tile = n; return YES;
}
- (BOOL)resolveKeeping:(uint32_t)keep error:(NSError **)e {
    uint32_t n = _pendN;
    if (!n || !_cap || keep > n) { if (e) *e = err_of(@"no pending prefix"); return NO; }
    _resolveCalls++;
    if ((int)(_resolveCalls - 1) == _failResolveAt) { _cap = 0; _pendN = 0; if (e) *e = err_of(@"injected resolve failure"); return NO; }
    _pendN = 0;
    _lastResolveReplayed = keep && keep<n;
    if (keep == n) { _h = _pendHash[n - 1]; _cursor += n; return YES; }   /* the verify tile stays the last tile */
    if (_lastResolveReplayed) ++_replayCalls;
    [self poison];
    if (!keep) { fill_row(self.rows, 0, _cursor - 1, _h); _tile = 1; return YES; }
    for (uint32_t i = 0; i < keep; ++i) { _h = mix(_h, _pendIds[i]); fill_row(self.rows, i, _cursor + i, _h); }
    _cursor += keep; _tile = keep; return YES;
}
- (hc_slice)lastTileHidden { return (hc_slice){_buf, 0}; }
- (uint32_t)lastTileCount { return _tile; }
@end

/* ---- draft ---- */
typedef enum { M_PERFECT, M_FLAKY, M_LOSSY_CHAIN } Mode;
@interface FakeDraft : NSObject <Q4MTPDraft> {
    uint64_t *_s; uint32_t _cap, _len, _base; Mode _mode; Truth _truth;
}
@property int failTileAt, failChainAt, failTruncAt;
@property uint32_t tiles, tileRows, chains, truncs, checkedRows;
- (instancetype)initWithMode:(Mode)m truth:(Truth)t;
- (void)setTruth:(Truth)t;
@end
@implementation FakeDraft
- (instancetype)initWithMode:(Mode)m truth:(Truth)t { if (!(self = [super init])) return nil; _mode = m; _truth = t; _failTileAt = _failChainAt = _failTruncAt = -1; return self; }
- (void)setTruth:(Truth)t { _truth = t; }
- (void)dealloc { free(_s); }
- (uint32_t)length { return _len; }
- (BOOL)resetWithCapacity:(uint32_t)c error:(NSError **)e { (void)e; free(_s); _s = calloc(c + 1, sizeof *_s); _cap = c; _len = _base = 0; return YES; }
- (uint32_t)predict:(uint64_t)s { uint32_t t = F(s); if (_mode == M_FLAKY && sm(s ^ 0x77) % 3 == 0) t = (t + 1) % V; return t; }
- (BOOL)appendTile:(const uint32_t *)next count:(uint32_t)n targetHidden:(hc_slice)hidden argmax:(uint32_t *)argmax logits:(float *)logits error:(NSError **)e {
    (void)logits;
    if (!argmax || !n || n > TILE || _len != _base || n > _cap - _len || !hidden.buffer) { if (e) *e = err_of(@"appendTile rejected (chain rows open, bad count or capacity)"); return NO; }
    if ((int)_tiles++ == _failTileAt) { if (e) *e = err_of(@"injected tile failure"); return NO; }
    const float *rows = (const float *)((const char *)hidden.buffer.contents + hidden.offset);
    for (uint32_t i = 0; i < n; ++i) {
        const float *r = rows + (size_t)i * ROW; uint64_t p = _len + i;
        if (isnan(r[0]) || r[3] != 1.0f) { if (e) *e = err_of([NSString stringWithFormat:@"row %u reads a dead/poisoned hidden tile", i]); return NO; }
        uint64_t h = (uint64_t)r[0] | ((uint64_t)r[1] << 24);
        if ((uint64_t)r[2] != p) { if (e) *e = err_of([NSString stringWithFormat:@"row at position %llu got the hidden of position %llu", p, (uint64_t)r[2]]); return NO; }
        if (_truth.seq && (p + 1 >= _truth.n || h != _truth.hash[p] || next[i] != _truth.seq[p + 1])) {
            if (e) *e = err_of([NSString stringWithFormat:@"row %llu: hidden/next token differ from the committed sequence", p]); return NO;
        }
        _s[p] = mix(h, next[i]); _checkedRows++;
    }
    _len += n; _base = _len; _tileRows += n;
    *argmax = [self predict:_s[_len - 1]]; return YES;
}
- (BOOL)chainToken:(uint32_t)token argmax:(uint32_t *)argmax logits:(float *)logits error:(NSError **)e {
    (void)logits;
    if (!argmax || !_len || _len - _base >= 8 || _len >= _cap) { if (e) *e = err_of(@"chainToken rejected (no tile, 8 chain rows or capacity)"); return NO; }
    if ((int)_chains++ == _failChainAt) { if (e) *e = err_of(@"injected chain failure"); return NO; }
    uint64_t prev = _s[_len - 1]; if (_mode == M_LOSSY_CHAIN) prev ^= 5;
    _s[_len++] = mix(prev, token);
    *argmax = [self predict:_s[_len - 1]]; return YES;
}
- (BOOL)truncateToLength:(uint32_t)len error:(NSError **)e {
    if (len < _base || len > _len) { if (e) *e = err_of(@"truncate outside [last tile end, length]"); return NO; }
    if ((int)_truncs++ == _failTruncAt) { if (e) *e = err_of(@"injected truncate failure"); return NO; }
    if (len == _len) _base = len;
    _len = len; return YES;
}
@end

/* ---- cases ---- */
static NSString *kId = @"qwen4-test@rev", *kSha = @"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

typedef struct { uint32_t count, max_new, k; Mode mode; int eosKind; } Case;
static const char *mode_name(Mode m) { return m == M_PERFECT ? "perfect" : m == M_FLAKY ? "flaky" : "lossy-chain"; }

static void expected_of(const Truth *t, uint32_t count, uint32_t max_new, const int32_t *eos, uint32_t n_eos,
                        uint32_t *out, uint64_t *n, int *stop) {
    *n = 0; *stop = 0;
    for (uint32_t i = 0; i < max_new; ++i) {
        uint32_t tok = t->seq[count + i]; out[(*n)++] = tok;
        for (uint32_t j = 0; j < n_eos; ++j) if ((uint32_t)eos[j] == tok) { *stop = 1; return; }
        if (i + 1 == max_new) { *stop = 2; return; }
    }
}

static void run_case(id<MTLDevice> dev, Case c, int seed) {
    uint32_t prompt[128]; for (uint32_t i = 0; i < c.count; ++i) prompt[i] = (uint32_t)(sm((uint64_t)seed * 1000 + i) % V);
    Truth truth = make_truth(prompt, c.count, c.max_new + 16);
    int32_t eos[1]; uint32_t n_eos = 0;
    if (c.eosKind == 1) { eos[0] = (int32_t)truth.seq[c.count + MIN(3u, c.max_new - 1)]; n_eos = 1; }
    if (c.eosKind == 2) { eos[0] = (int32_t)truth.seq[c.count]; n_eos = 1; }
    if (c.eosKind == 3) { eos[0] = (int32_t)truth.seq[c.count + c.max_new - 1]; n_eos = 1; }
    uint32_t want[256]; uint64_t wantN; int wantStop;
    expected_of(&truth, c.count, c.max_new, eos, n_eos, want, &wantN, &wantStop);

    FakeTarget *t = [[FakeTarget alloc] initWithDevice:dev]; FakeDraft *d = [[FakeDraft alloc] initWithMode:c.mode truth:truth];
    t.prefillTileLimit = seed % 2 ? TILE : 8;
    Q4SpecRunner *r = [[Q4SpecRunner alloc] initWithTarget:t draft:d targetIdentity:kId draftIdentity:kId draftName:@"fake-mtp" artifactSHA256:kSha];
    Q4SpecOptions o = {.k = c.k, .max_new = c.max_new, .eos = eos, .n_eos = n_eos, .trace = YES};
    uint32_t plain[256], spec[256]; Q4SpecStats ps, ss; NSError *err = nil;
    char tag[160]; snprintf(tag, sizeof tag, "k=%u mode=%s count=%u max_new=%u eos=%d", c.k, mode_name(c.mode), c.count, c.max_new, c.eosKind);

    BOOL ok = [r generatePlain:prompt count:c.count options:o output:plain stats:&ps error:&err];
    CHECK(ok, "%s plain failed: %s", tag, err.localizedDescription.UTF8String);
    CHECK(ok && ps.n_tokens == wantN && !memcmp(plain, want, wantN * sizeof(uint32_t)) && ps.stop == wantStop, "%s plain != independent chain (%llu vs %llu)", tag, ps.n_tokens, wantN);
    CHECK(ok && ps.target_decode_passes == wantN - 1, "%s plain passes %llu", tag, ps.target_decode_passes);

    [t setFailVerifyAt:-1]; t.verifyCalls = t.resolveCalls = t.replayCalls = 0;
    err = nil; ok = [r generate:prompt count:c.count options:o output:spec stats:&ss error:&err];
    CHECK(ok, "%s spec failed: %s", tag, err.localizedDescription.UTF8String);
    if (!ok) { free(truth.seq); free(truth.hash); return; }
    CHECK(ss.n_tokens == wantN && !memcmp(spec, want, wantN * sizeof(uint32_t)) && ss.stop == wantStop, "%s spec sequence/stop differ from plain greedy (stop %d vs %d)", tag, ss.stop, wantStop);
    /* accounting against the fakes' own counters */
    CHECK(ss.rounds == t.verifyCalls && ss.target_decode_passes == t.verifyCalls && t.resolveCalls == t.verifyCalls, "%s pass accounting %llu/%u/%u", tag, ss.rounds, t.verifyCalls, t.resolveCalls);
    CHECK(ss.target_replay_rounds == t.replayCalls, "%s replay accounting %llu/%u", tag, ss.target_replay_rounds, t.replayCalls);
    CHECK(ss.target_prefill_passes == 1 + (c.count - 1) / t.prefillTileLimit, "%s prefill passes %llu", tag, ss.target_prefill_passes);
    CHECK(ss.draft_tiles == d.tiles && ss.draft_tile_rows == d.tileRows && ss.draft_chain_steps == d.chains && ss.draft_truncations == d.truncs,
          "%s draft accounting tiles %llu/%u rows %llu/%u chain %llu/%u trunc %llu/%u", tag, ss.draft_tiles, d.tiles, ss.draft_tile_rows, d.tileRows, ss.draft_chain_steps, d.chains, ss.draft_truncations, d.truncs);
    uint64_t histMatched = 0;
    for (uint32_t m = 0; m <= Q4_SPEC_MAX_DRAFT; ++m) histMatched += m * ss.matched_hist[m];
    CHECK(histMatched == ss.matched && ss.matched <= ss.drafted, "%s matched histogram %llu vs %llu", tag, histMatched, ss.matched);
    uint64_t histRounds = ss.no_draft_rounds;
    for (uint32_t m = 0; m <= Q4_SPEC_MAX_DRAFT; ++m) histRounds += ss.matched_hist[m];
    CHECK(histRounds == ss.rounds, "%s rounds %llu = draft rounds + no-draft rounds %llu", tag, ss.rounds, histRounds);
    CHECK(ss.emitted + 1 == ss.n_tokens, "%s emitted %llu tokens %llu", tag, ss.emitted, ss.n_tokens);
    CHECK(r.roundTrace.count == ss.rounds, "%s trace rows %lu rounds %llu", tag, (unsigned long)r.roundTrace.count, ss.rounds);
    if (c.mode == M_PERFECT) {
        CHECK(ss.matched == ss.drafted, "%s perfect draft rejected: %llu/%llu", tag, ss.matched, ss.drafted);
        CHECK(n_eos || t.replayCalls == 0, "%s perfect draft rolled back the target %u times", tag, t.replayCalls);
        if (!n_eos) CHECK(ss.rounds == (c.max_new - 1 + c.k) / (c.k + 1), "%s rounds %llu", tag, ss.rounds);
    }
    if (ss.drafted) CHECK(d.checkedRows >= c.count, "%s draft rows checked %u", tag, d.checkedRows);
    free(truth.seq); free(truth.hash);
}

static void test_faults(id<MTLDevice> dev) {
    uint32_t prompt[40]; for (uint32_t i = 0; i < 40; ++i) prompt[i] = (uint32_t)(sm(555 + i) % V);
    Truth truth = make_truth(prompt, 40, 64);
    uint32_t want[30], got[30]; uint64_t wantN; int wantStop; expected_of(&truth, 40, 30, NULL, 0, want, &wantN, &wantStop);
    struct { const char *name; int target; int fv, fr, fa, dt, dc, dx; } cases[] = {
        {"verify#0", 0, 0, -1, -1, -1, -1, -1}, {"verify#5", 0, 5, -1, -1, -1, -1, -1}, {"resolve#0", 0, -1, 0, -1, -1, -1, -1}, {"resolve#2", 0, -1, 2, -1, -1, -1, -1},
        {"target prefill append", 0, -1, -1, 1, -1, -1, -1}, {"draft prefill tile", 0, -1, -1, -1, 0, -1, -1}, {"draft first propose tile", 0, -1, -1, -1, 1, -1, -1},
        {"draft tile#3", 0, -1, -1, -1, 3, -1, -1}, {"draft chain#0", 0, -1, -1, -1, -1, 0, -1}, {"draft chain#4", 0, -1, -1, -1, -1, 4, -1},
        {"draft truncate#0", 0, -1, -1, -1, -1, -1, 0}, {"draft truncate#2", 0, -1, -1, -1, -1, -1, 2},
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; ++i) {
        FakeTarget *t = [[FakeTarget alloc] initWithDevice:dev]; FakeDraft *d = [[FakeDraft alloc] initWithMode:M_LOSSY_CHAIN truth:truth];
        t.failVerifyAt = cases[i].fv; t.failResolveAt = cases[i].fr; t.failAppendAt = cases[i].fa; d.failTileAt = cases[i].dt; d.failChainAt = cases[i].dc; d.failTruncAt = cases[i].dx;
        Q4SpecRunner *r = [[Q4SpecRunner alloc] initWithTarget:t draft:d targetIdentity:kId draftIdentity:kId draftName:@"fake-mtp" artifactSHA256:kSha];
        Q4SpecOptions o = {.k = 3, .max_new = 30}; Q4SpecStats s; NSError *err = nil;
        BOOL ok = [r generate:prompt count:40 options:o output:got stats:&s error:&err];
        CHECK(!ok && err.localizedDescription.length, "fault '%s' not surfaced (ok=%d)", cases[i].name, ok);
        if (ok) continue;
        /* the runner never recovers silently, but reset + a clean rerun must reproduce plain greedy */
        t.failVerifyAt = t.failResolveAt = t.failAppendAt = -1; d.failTileAt = d.failChainAt = d.failTruncAt = -1;
        t.verifyCalls = t.resolveCalls = t.appendCalls = 0; d.tiles = d.chains = d.truncs = 0;
        err = nil; ok = [r generate:prompt count:40 options:o output:got stats:&s error:&err];
        CHECK(ok && s.n_tokens == wantN && !memcmp(got, want, sizeof want), "fault '%s': rerun after reset differs (%s)", cases[i].name, err.localizedDescription.UTF8String);
    }
    free(truth.seq); free(truth.hash);
}

static void test_refusals(id<MTLDevice> dev) {
    uint32_t prompt[4] = {1, 2, 3, 4}, out[8]; Q4SpecStats s; NSError *err = nil;
    Truth truth = make_truth(prompt, 4, 16);
    FakeTarget *t = [[FakeTarget alloc] initWithDevice:dev]; FakeDraft *d = [[FakeDraft alloc] initWithMode:M_PERFECT truth:truth];
    Q4SpecOptions ok4 = {.k = 2, .max_new = 8};
    NSString *shas[] = {@"", @"0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef", [kSha substringToIndex:63]};
    for (int i = 0; i < 3; ++i) {
        Q4SpecRunner *r = [[Q4SpecRunner alloc] initWithTarget:t draft:d targetIdentity:kId draftIdentity:kId draftName:@"fake" artifactSHA256:shas[i]];
        CHECK(![r generate:prompt count:4 options:ok4 output:out stats:&s error:&err], "bad digest %d accepted", i);
    }
    Q4SpecRunner *foreign = [[Q4SpecRunner alloc] initWithTarget:t draft:d targetIdentity:kId draftIdentity:@"other@rev" draftName:@"fake" artifactSHA256:kSha];
    t.appendCalls = 0;
    CHECK(![foreign generate:prompt count:4 options:ok4 output:out stats:&s error:&err] && err.localizedDescription.length, "foreign draft identity accepted");
    CHECK(t.appendCalls == 0 && d.tiles == 0, "foreign draft refused only after device work (%u appends)", t.appendCalls);
    Q4SpecRunner *none = [[Q4SpecRunner alloc] initWithTarget:t draft:nil targetIdentity:kId draftIdentity:kId draftName:@"fake" artifactSHA256:kSha];
    CHECK(![none generate:prompt count:4 options:ok4 output:out stats:&s error:&err], "speculative run without a draft accepted");
    CHECK([none generatePlain:prompt count:4 options:ok4 output:out stats:&s error:&err] && s.n_tokens == 8, "plain without draft failed");
    Q4SpecRunner *r = [[Q4SpecRunner alloc] initWithTarget:t draft:d targetIdentity:kId draftIdentity:kId draftName:@"fake" artifactSHA256:kSha];
    Q4SpecOptions bad[] = {{.k = 0, .max_new = 8}, {.k = 8, .max_new = 8}, {.k = 2, .max_new = 0}};
    for (int i = 0; i < 3; ++i) CHECK(![r generate:prompt count:4 options:bad[i] output:out stats:&s error:&err], "bad options %d accepted", i);
    CHECK(![r generate:prompt count:0 options:ok4 output:out stats:&s error:&err], "empty prompt accepted");
    free(truth.seq); free(truth.hash);
}

int main(void) { @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { printf("no Metal device (needed only for host-visible buffers)\n"); return 2; }
    static const uint32_t counts[] = {1, 2, 31, 32, 33, 64, 70}, news[] = {1, 2, 3, 9, 40};
    int cases = 0;
    for (uint32_t k = 1; k <= Q4_SPEC_MAX_DRAFT; ++k)
        for (int m = 0; m < 3; ++m)
            for (size_t ci = 0; ci < sizeof counts / sizeof *counts; ++ci)
                for (size_t ni = 0; ni < sizeof news / sizeof *news; ++ni)
                    for (int e = 0; e < 4; ++e, ++cases) run_case(dev, (Case){counts[ci], news[ni], k, (Mode)m, e}, cases % 17 + 1);
    test_faults(dev);
    test_refusals(dev);
    printf("mtp_decode runner: %d cases, %d checks, %d failures\n", cases, g_checks, g_fail);
    return g_fail ? 1 : 0;
} }
