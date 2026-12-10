/* Host-only unit tests for the 2-bit self-speculative regime selector and runner. */
#import <Foundation/Foundation.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>
#import "../../../src/runtime/self_spec_decode.h"

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        g_failures++; \
    } \
} while (0)

@interface MockSelfSpecTarget : NSObject <Q4SelfSpecTarget>
@property(nonatomic, readonly) hc_slice lastTileHidden;
@property(nonatomic, readonly) uint32_t lastTileCount;
@property(nonatomic) BOOL selfSpecDraftEnabled;
@property(nonatomic) BOOL selfSpecInMemoryDraft;
@property(nonatomic) uint32_t prefillTileLimit;
@property(nonatomic) uint32_t splitLowSlots;
@property(nonatomic) BOOL lastResolveReplayed;
@property(nonatomic) uint32_t targetSeed;
@property(nonatomic) uint32_t draftMismatchMask; /* bit s set => draft step s diverges from target */
@property(nonatomic) int32_t forceDraftEosAtStep; /* >=0 => emit eos token at that draft step */
@property(nonatomic) uint32_t eosToken;
@property(nonatomic) uint32_t cursor;
@property(nonatomic) uint32_t capacity;
@property(nonatomic) uint32_t lastLookahead;
@property(nonatomic) BOOL lastVerifySawNullRoutes;
@property(nonatomic) uint32_t lastVerifyLayer0Count;
@property(nonatomic) uint32_t lastVerifyMaxLayerCount;
@property(nonatomic) uint32_t appendCalls;
@property(nonatomic) uint32_t draftBeginCalls;
@property(nonatomic) uint32_t draftStepCalls;
@property(nonatomic) uint32_t verifyCalls;
@property(nonatomic) uint32_t resolveCalls;
@property(nonatomic) uint32_t pendingVerifyCount;
@property(nonatomic) uint32_t lastDraftMaxK;
@property(nonatomic) uint32_t roundIndex;
@end

@implementation MockSelfSpecTarget {
    uint32_t _draftStep;
    uint32_t _seq[1024];
}

- (instancetype)init {
    if (!(self = [super init])) return nil;
    _selfSpecDraftEnabled = YES;
    _prefillTileLimit = 64;
    _splitLowSlots = 800;
    _forceDraftEosAtStep = -1;
    _eosToken = 9999;
    return self;
}

- (uint32_t)exactNextForPosition:(uint32_t)pos input:(uint32_t)tok {
    if (_targetSeed == 1 && pos == 1) return _eosToken; /* prefill returns EOS */
    if (_targetSeed == 2 && pos == 10) return _eosToken; /* mid-decode EOS */
    return 100 + ((pos * 7 + tok * 3 + _targetSeed) % 50);
}

- (void)getMemoryFootprint:(q4_decoder_memory *)out {
    if (!out) return;
    memset(out, 0, sizeof *out);
    out->split_low_slots = _splitLowSlots;
}

- (BOOL)verifyInputs:(const uint32_t *)ids count:(uint32_t)n argmax:(uint32_t *)rows error:(NSError **)error {
    return [self selfSpecVerifyInputs:ids count:n argmax:rows draftKeysByLayer:NULL stride:0 counts:NULL lookahead:0 stats:NULL error:error];
}

- (BOOL)resetWithCapacity:(uint32_t)capacity error:(NSError **)error {
    if (capacity > 1024) {
        if (error) *error = [NSError errorWithDomain:@"mock" code:1 userInfo:@{NSLocalizedDescriptionKey: @"capacity too large"}];
        return NO;
    }
    _capacity = capacity;
    _cursor = 0;
    _pendingVerifyCount = 0;
    _roundIndex = 0;
    return YES;
}

- (BOOL)append:(const uint32_t *)ids count:(uint32_t)n logits:(float *)last greedy:(uint32_t *)argmax error:(NSError **)error {
    (void)last;
    if (_cursor + n > _capacity) {
        if (error) *error = [NSError errorWithDomain:@"mock" code:2 userInfo:@{NSLocalizedDescriptionKey: @"overflow"}];
        return NO;
    }
    _appendCalls++;
    for (uint32_t i = 0; i < n; ++i) _seq[_cursor++] = ids[i];
    if (argmax) *argmax = [self exactNextForPosition:_cursor input:ids[n - 1]];
    return YES;
}

- (BOOL)selfSpecDraftBeginWithMaxK:(uint32_t)maxK error:(NSError **)error {
    (void)error;
    _draftBeginCalls++;
    _draftStep = 0;
    _lastDraftMaxK = maxK;
    return YES;
}

- (BOOL)selfSpecDraftStep:(uint32_t)token greedy:(uint32_t *)argmax
                   routes:(q4_bitcache_key *)routes error:(NSError **)error {
    (void)error;
    _draftStepCalls++;
    const uint32_t pos = _cursor + _draftStep + 1;
    uint32_t next = [self exactNextForPosition:pos input:token];
    if (_forceDraftEosAtStep >= 0 && (int32_t)_draftStep == _forceDraftEosAtStep) {
        next = _eosToken;
    } else if (_draftMismatchMask & (1u << _draftStep)) {
        next = next + 1;
    }
    if (argmax) *argmax = next;
    if (routes) {
        /* Emit deliberate duplicate expert IDs across steps & slots to test route dedup. */
        for (uint32_t l = 0; l < Q4_DECODER_LAYERS; ++l) {
            for (uint32_t r = 0; r < Q4_ROUTER_K; ++r) {
                routes[l * Q4_ROUTER_K + r] = (q4_bitcache_key){
                    .layer = (uint16_t)l,
                    .expert = (uint16_t)((r % 3) + (_draftStep % 2))
                };
            }
        }
    }
    _draftStep++;
    return YES;
}

- (BOOL)selfSpecVerifyInputs:(const uint32_t *)ids count:(uint32_t)n argmax:(uint32_t *)rows
            draftKeysByLayer:(const q4_bitcache_key *)keys stride:(uint32_t)stride
                      counts:(const uint32_t *)counts lookahead:(uint32_t)lookahead
                       stats:(q4_selfspec_verify_stats *)vstats error:(NSError **)error {
    if (_cursor + n > _capacity) {
        if (error) *error = [NSError errorWithDomain:@"mock" code:3 userInfo:@{NSLocalizedDescriptionKey: @"verify overflow"}];
        return NO;
    }
    _verifyCalls++;
    _lastLookahead = lookahead;
    _lastVerifySawNullRoutes = (keys == NULL && counts == NULL);
    _lastVerifyLayer0Count = counts ? counts[0] : 0;
    _lastVerifyMaxLayerCount = 0;
    if (keys && counts) {
        for (uint32_t l = 0; l < Q4_DECODER_LAYERS; ++l) {
            if (counts[l] > _lastVerifyMaxLayerCount) _lastVerifyMaxLayerCount = counts[l];
            /* Verify uniqueness within each layer. */
            const q4_bitcache_key *row = keys + (size_t)l * stride;
            for (uint32_t a = 0; a < counts[l]; ++a) {
                CHECK(row[a].layer == l, "layer mismatch %u != %u", row[a].layer, l);
                for (uint32_t b = a + 1; b < counts[l]; ++b) {
                    CHECK(row[a].expert != row[b].expert, "duplicate expert %u in layer %u", row[a].expert, l);
                }
            }
        }
    }
    for (uint32_t i = 0; i < n; ++i) {
        _seq[_cursor + i] = ids[i];
        rows[i] = [self exactNextForPosition:_cursor + i + 1 input:ids[i]];
    }
    _pendingVerifyCount = n;
    if (vstats) {
        memset(vstats, 0, sizeof *vstats);
        vstats->draft_routes_submitted = counts ? counts[0] : 0;
        vstats->draft_routes_ready_hits = counts ? counts[0] : 0;
        vstats->sync_miss_pread_calls = 1;
        vstats->sync_miss_pread_bytes = 4096;
    }
    _roundIndex++;
    return YES;
}

- (BOOL)resolveKeeping:(uint32_t)keep error:(NSError **)error {
    if (keep < 1 || keep > _pendingVerifyCount) {
        if (error) *error = [NSError errorWithDomain:@"mock" code:4 userInfo:@{NSLocalizedDescriptionKey: @"bad keep"}];
        return NO;
    }
    _resolveCalls++;
    _cursor += keep;
    _pendingVerifyCount = 0;
    return YES;
}

@end

static void test_regime_boundaries(void) {
    /* Auto policy across slot boundaries. */
    q4_self_spec_plan p = q4_self_spec_select_regime(Q4SelfSpecPolicyAuto, YES, 0, 7);
    CHECK(p.regime == Q4SelfSpecRegimePure2 && !p.in_memory_draft && p.lookahead == 1 && p.adaptive_k && p.min_k == 2 && p.init_k == 4 && p.max_k == 7,
          "0 slots -> Pure2 la=1");

    p = q4_self_spec_select_regime(Q4SelfSpecPolicyAuto, YES, 349, 7);
    CHECK(p.regime == Q4SelfSpecRegimePure2 && !p.in_memory_draft && p.lookahead == 1, "349 slots -> Pure2");

    p = q4_self_spec_select_regime(Q4SelfSpecPolicyAuto, YES, 350, 7);
    CHECK(p.regime == Q4SelfSpecRegimeInMemory && p.in_memory_draft && p.lookahead == 1, "350 slots -> InMemory la=1");

    p = q4_self_spec_select_regime(Q4SelfSpecPolicyAuto, YES, 1599, 7);
    CHECK(p.regime == Q4SelfSpecRegimeInMemory && p.in_memory_draft && p.lookahead == 1, "1599 slots -> InMemory la=1");

    p = q4_self_spec_select_regime(Q4SelfSpecPolicyAuto, YES, 1600, 7);
    CHECK(p.regime == Q4SelfSpecRegimeInMemory && p.in_memory_draft && p.lookahead == 2, "1600 slots -> InMemory la=2");

    p = q4_self_spec_select_regime(Q4SelfSpecPolicyAuto, YES, 2800, 7);
    CHECK(p.regime == Q4SelfSpecRegimeInMemory && p.in_memory_draft && p.lookahead == 2, "2800 slots -> InMemory la=2");

    p = q4_self_spec_select_regime(Q4SelfSpecPolicyAuto, YES, 2801, 7);
    CHECK(p.regime == Q4SelfSpecRegimePlain && p.max_k == 0 && !p.adaptive_k, "2801 slots -> Plain");

    p = q4_self_spec_select_regime(Q4SelfSpecPolicyAuto, YES, 6245, 7);
    CHECK(p.regime == Q4SelfSpecRegimePlain && p.max_k == 0, "6245 slots -> Plain");

    /* Incapable or zero cap -> always Plain. */
    p = q4_self_spec_select_regime(Q4SelfSpecPolicyAuto, NO, 200, 7);
    CHECK(p.regime == Q4SelfSpecRegimePlain, "incapable Auto -> Plain");
    p = q4_self_spec_select_regime(Q4SelfSpecPolicyPure2, NO, 200, 7);
    CHECK(p.regime == Q4SelfSpecRegimePlain, "incapable Pure2 -> Plain");
    p = q4_self_spec_select_regime(Q4SelfSpecPolicyAuto, YES, 200, 0);
    CHECK(p.regime == Q4SelfSpecRegimePlain, "cap 0 -> Plain");

    /* Clamping small max_k_cap. */
    p = q4_self_spec_select_regime(Q4SelfSpecPolicyAuto, YES, 800, 3);
    CHECK(p.regime == Q4SelfSpecRegimeInMemory && p.max_k == 3 && p.init_k == 3 && p.min_k == 2 && p.adaptive_k,
          "cap 3 clamps max_k/init_k");
    p = q4_self_spec_select_regime(Q4SelfSpecPolicyAuto, YES, 800, 1);
    CHECK(p.regime == Q4SelfSpecRegimeInMemory && p.max_k == 1 && p.init_k == 1 && p.min_k == 1 && !p.adaptive_k,
          "cap 1 disables adaptive");

    /* Explicit policy overrides. */
    p = q4_self_spec_select_regime(Q4SelfSpecPolicyPlain, YES, 180, 7);
    CHECK(p.regime == Q4SelfSpecRegimePlain, "PolicyPlain forces Plain");
    p = q4_self_spec_select_regime(Q4SelfSpecPolicyPure2, YES, 6000, 7);
    CHECK(p.regime == Q4SelfSpecRegimePure2 && !p.in_memory_draft && p.lookahead == 1, "PolicyPure2 forces Pure2");
    p = q4_self_spec_select_regime(Q4SelfSpecPolicyInMemory, YES, 100, 7);
    CHECK(p.regime == Q4SelfSpecRegimeInMemory && p.in_memory_draft && p.lookahead == 1, "PolicyInMemory at 100 slots -> la=1");
    p = q4_self_spec_select_regime(Q4SelfSpecPolicyInMemory, YES, 2200, 7);
    CHECK(p.regime == Q4SelfSpecRegimeInMemory && p.in_memory_draft && p.lookahead == 2, "PolicyInMemory at 2200 slots -> la=2");
}

static void test_runner_regimes_and_overrides(void) {
    MockSelfSpecTarget *target = [[MockSelfSpecTarget alloc] init];
    Q4SelfSpecRunner *runner = [[Q4SelfSpecRunner alloc] initWithTarget:target];
    NSError *err = nil;
    q4_self_spec_plan plan = {0};
    uint32_t slots = 0;

    /* Pure2 auto switches in-memory draft off. */
    target.splitLowSlots = 180;
    target.selfSpecInMemoryDraft = YES;
    uint32_t prompt[3] = {1, 2, 3};
    uint32_t out[32] = {0};
    Q4SelfSpecStats st = {0};
    Q4SelfSpecOptions o = Q4SelfSpecOptionsDefault(12);
    CHECK([runner generate:prompt count:3 options:o output:out stats:&st error:&err], "pure2 generate: %s", err.localizedDescription.UTF8String);
    CHECK(st.plan.regime == Q4SelfSpecRegimePure2 && !target.selfSpecInMemoryDraft && target.lastLookahead == 1,
          "pure2 configured target inMemory=NO la=1");
    CHECK(target.lastVerifyLayer0Count == 4, "route dedup produced 4 unique experts (0..3), got %u", target.lastVerifyLayer0Count);

    /* InMemory auto at 2000 slots switches in-memory draft on with la=2. */
    target.splitLowSlots = 2000;
    CHECK([runner generate:prompt count:3 options:o output:out stats:&st error:&err], "inmem la2 generate: %s", err.localizedDescription.UTF8String);
    CHECK(st.plan.regime == Q4SelfSpecRegimeInMemory && target.selfSpecInMemoryDraft && target.lastLookahead == 2,
          "inmem configured target inMemory=YES la=2");

    /* Plain auto at 4000 slots uses single-token append path. */
    target.splitLowSlots = 4000;
    target.appendCalls = 0;
    target.verifyCalls = 0;
    CHECK([runner generate:prompt count:3 options:o output:out stats:&st error:&err], "plain auto generate: %s", err.localizedDescription.UTF8String);
    CHECK(st.plan.regime == Q4SelfSpecRegimePlain && target.verifyCalls == 0 && target.appendCalls == 12 && st.n_tokens == 12 && st.emitted == 11,
          "plain auto used append only: verify=%u append=%u n=%llu emitted=%llu",
          target.verifyCalls, target.appendCalls, st.n_tokens, st.emitted);

    /* tileLimit == 1 forces Plain even at 200 slots. */
    target.splitLowSlots = 200;
    target.prefillTileLimit = 1;
    CHECK([runner resolvePlanForOptions:o plan:&plan slots:&slots error:&err], "tileLimit=1 resolve");
    CHECK(plan.regime == Q4SelfSpecRegimePlain, "tileLimit=1 -> Plain");
    target.prefillTileLimit = 64;

    /* Explicit non-plain policy on incapable target must fail with error. */
    target.selfSpecDraftEnabled = NO;
    o.policy = Q4SelfSpecPolicyPure2;
    err = nil;
    CHECK(![runner resolvePlanForOptions:o plan:&plan slots:&slots error:&err] && err != nil,
          "explicit Pure2 on incapable target rejects");
    o.policy = Q4SelfSpecPolicyAuto;
    CHECK([runner resolvePlanForOptions:o plan:&plan slots:&slots error:&err] && plan.regime == Q4SelfSpecRegimePlain,
          "Auto on incapable target falls back to Plain");
    target.selfSpecDraftEnabled = YES;

    /* Option overrides: fixed k without k_override uses init_k (4); with k_override uses k_override. */
    target.splitLowSlots = 800;
    o = Q4SelfSpecOptionsDefault(16);
    o.adaptive_override = 0;
    CHECK([runner resolvePlanForOptions:o plan:&plan slots:&slots error:&err], "no-adaptive default resolve");
    CHECK(!plan.adaptive_k && plan.min_k == 4 && plan.init_k == 4 && plan.max_k == 4,
          "no-adaptive default fixes k=4 (got %u/%u/%u)", plan.min_k, plan.init_k, plan.max_k);

    o.k_override = 5;
    o.lookahead_override = 0;
    CHECK([runner resolvePlanForOptions:o plan:&plan slots:&slots error:&err], "fixed k=5 la=0 resolve");
    CHECK(!plan.adaptive_k && plan.min_k == 5 && plan.init_k == 5 && plan.max_k == 5 && plan.lookahead == 0,
          "fixed k=5 la=0");

    /* Invalid options rejected. */
    o = Q4SelfSpecOptionsDefault(0);
    err = nil;
    CHECK(![runner resolvePlanForOptions:o plan:&plan slots:&slots error:&err] && err != nil, "max_new=0 rejected");
    o = Q4SelfSpecOptionsDefault(8);
    o.lookahead_override = Q4_DECODER_LAYERS + 1;
    err = nil;
    CHECK(![runner resolvePlanForOptions:o plan:&plan slots:&slots error:&err] && err != nil, "lookahead > 40 rejected");
}

static void test_exact_parity_and_adaptive_k(void) {
    uint32_t prompt[4] = {10, 20, 30, 40};
    const uint32_t maxNew = 40;
    uint32_t plainOut[64] = {0}, specOut[64] = {0};
    Q4SelfSpecStats plainSt = {0}, specSt = {0};
    NSError *err = nil;

    /* Plain baseline. */
    MockSelfSpecTarget *tPlain = [[MockSelfSpecTarget alloc] init];
    tPlain.splitLowSlots = 5000;
    Q4SelfSpecRunner *rPlain = [[Q4SelfSpecRunner alloc] initWithTarget:tPlain];
    Q4SelfSpecOptions oPlain = Q4SelfSpecOptionsDefault(maxNew);
    CHECK([rPlain generate:prompt count:4 options:oPlain output:plainOut stats:&plainSt error:&err], "plain baseline: %s", err.localizedDescription.UTF8String);
    CHECK(plainSt.n_tokens == maxNew && plainSt.stop == SD_STOP_LENGTH, "plain length");

    /* Case 1: 100% match -> adaptive k ramps 4 -> 5 -> 6 -> 7, bitwise exact. */
    MockSelfSpecTarget *tMatch = [[MockSelfSpecTarget alloc] init];
    tMatch.splitLowSlots = 800;
    Q4SelfSpecRunner *rMatch = [[Q4SelfSpecRunner alloc] initWithTarget:tMatch];
    Q4SelfSpecOptions oSpec = Q4SelfSpecOptionsDefault(maxNew);
    oSpec.trace = YES;
    CHECK([rMatch generate:prompt count:4 options:oSpec output:specOut stats:&specSt error:&err], "all-match spec: %s", err.localizedDescription.UTF8String);
    CHECK(specSt.n_tokens == plainSt.n_tokens && memcmp(specOut, plainOut, maxNew * sizeof(uint32_t)) == 0,
          "all-match bitwise exact");
    CHECK(specSt.matched == specSt.drafted && specSt.rounds >= 4, "all-match counters");
    CHECK([rMatch.roundTrace[0][@"cur_k"] unsignedIntValue] == 4 &&
          [rMatch.roundTrace[1][@"cur_k"] unsignedIntValue] == 5 &&
          [rMatch.roundTrace[2][@"cur_k"] unsignedIntValue] == 6 &&
          [rMatch.roundTrace[3][@"cur_k"] unsignedIntValue] == 7,
          "adaptive k ramped 4->5->6->7");

    /* Case 2: Mismatch at step 1 -> adaptive k drops 4 -> 3 -> 2, bitwise exact. */
    MockSelfSpecTarget *tMis = [[MockSelfSpecTarget alloc] init];
    tMis.splitLowSlots = 180;
    tMis.draftMismatchMask = (1u << 0); /* step 0 always mismatches => 0 matched */
    Q4SelfSpecRunner *rMis = [[Q4SelfSpecRunner alloc] initWithTarget:tMis];
    CHECK([rMis generate:prompt count:4 options:oSpec output:specOut stats:&specSt error:&err], "mismatch spec: %s", err.localizedDescription.UTF8String);
    CHECK(specSt.n_tokens == plainSt.n_tokens && memcmp(specOut, plainOut, maxNew * sizeof(uint32_t)) == 0,
          "mismatch bitwise exact");
    CHECK(specSt.matched == 0 && specSt.emitted == maxNew - 1, "mismatch counters");
    CHECK([rMis.roundTrace[0][@"cur_k"] unsignedIntValue] == 4 &&
          [rMis.roundTrace[1][@"cur_k"] unsignedIntValue] == 3 &&
          [rMis.roundTrace[2][@"cur_k"] unsignedIntValue] == 2 &&
          [rMis.roundTrace[3][@"cur_k"] unsignedIntValue] == 2,
          "adaptive k dropped 4->3->2 and clamped at min_k=2");

    /* Case 3: Remaining == 1 triggers no-draft verify round (draftKeysByLayer == NULL). */
    MockSelfSpecTarget *tTail = [[MockSelfSpecTarget alloc] init];
    tTail.splitLowSlots = 800;
    Q4SelfSpecRunner *rTail = [[Q4SelfSpecRunner alloc] initWithTarget:tTail];
    Q4SelfSpecOptions oTail = Q4SelfSpecOptionsDefault(2);
    CHECK([rTail generate:prompt count:4 options:oTail output:specOut stats:&specSt error:&err], "tail no-draft: %s", err.localizedDescription.UTF8String);
    CHECK(specSt.n_tokens == 2 && memcmp(specOut, plainOut, 2 * sizeof(uint32_t)) == 0, "tail exact");
    CHECK(specSt.no_draft_rounds == 1 && tTail.lastVerifySawNullRoutes && tTail.draftBeginCalls == 0,
          "tail used no-draft verify");

    /* Case 4: max_new == 1 stops immediately after prefill. */
    MockSelfSpecTarget *tOne = [[MockSelfSpecTarget alloc] init];
    Q4SelfSpecRunner *rOne = [[Q4SelfSpecRunner alloc] initWithTarget:tOne];
    Q4SelfSpecOptions oOne = Q4SelfSpecOptionsDefault(1);
    CHECK([rOne generate:prompt count:4 options:oOne output:specOut stats:&specSt error:&err], "max_new=1: %s", err.localizedDescription.UTF8String);
    CHECK(specSt.n_tokens == 1 && specSt.stop == SD_STOP_LENGTH && specSt.rounds == 0 && specOut[0] == plainOut[0],
          "max_new=1 exact");

    /* Case 5: EOS at prefill anchor stops immediately. */
    MockSelfSpecTarget *tEos0 = [[MockSelfSpecTarget alloc] init];
    tEos0.targetSeed = 1;
    Q4SelfSpecRunner *rEos0 = [[Q4SelfSpecRunner alloc] initWithTarget:tEos0];
    int32_t eosIds[1] = {9999};
    Q4SelfSpecOptions oEos = Q4SelfSpecOptionsDefault(16);
    oEos.eos = eosIds;
    oEos.n_eos = 1;
    uint32_t oneTok[1] = {5};
    CHECK([rEos0 generate:oneTok count:1 options:oEos output:specOut stats:&specSt error:&err], "prefill EOS: %s", err.localizedDescription.UTF8String);
    CHECK(specSt.n_tokens == 1 && specSt.stop == SD_STOP_EOS && specSt.rounds == 0 && specOut[0] == 9999,
          "prefill EOS stopped with 0 rounds");

    /* Case 6: Mid-decode EOS matches plain exactly, and false draft EOS stops drafting early without corrupting target. */
    MockSelfSpecTarget *tPlainEos = [[MockSelfSpecTarget alloc] init];
    tPlainEos.splitLowSlots = 5000;
    tPlainEos.targetSeed = 2;
    Q4SelfSpecRunner *rPlainEos = [[Q4SelfSpecRunner alloc] initWithTarget:tPlainEos];
    CHECK([rPlainEos generate:prompt count:4 options:oEos output:plainOut stats:&plainSt error:&err], "plain EOS: %s", err.localizedDescription.UTF8String);
    CHECK(plainSt.stop == SD_STOP_EOS && plainOut[plainSt.n_tokens - 1] == 9999, "plain hit EOS");

    MockSelfSpecTarget *tSpecEos = [[MockSelfSpecTarget alloc] init];
    tSpecEos.splitLowSlots = 800;
    tSpecEos.targetSeed = 2;
    tSpecEos.forceDraftEosAtStep = 1; /* draft predicts EOS early; target rejects until pos==10 */
    Q4SelfSpecRunner *rSpecEos = [[Q4SelfSpecRunner alloc] initWithTarget:tSpecEos];
    CHECK([rSpecEos generate:prompt count:4 options:oEos output:specOut stats:&specSt error:&err], "spec false-EOS: %s", err.localizedDescription.UTF8String);
    CHECK(specSt.stop == SD_STOP_EOS && specSt.n_tokens == plainSt.n_tokens &&
          memcmp(specOut, plainOut, plainSt.n_tokens * sizeof(uint32_t)) == 0,
          "false draft EOS stayed bitwise exact with plain EOS");
}

int main(void) {
    @autoreleasepool {
        test_regime_boundaries();
        test_runner_regimes_and_overrides();
        test_exact_parity_and_adaptive_k();
    }
    if (g_failures) {
        fprintf(stderr, "test_self_spec: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_self_spec: all checks passed\n");
    return 0;
}
