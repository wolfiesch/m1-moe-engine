#import "self_spec_decode.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    Q4_SELFSPEC_ROUTE_STRIDE = Q4_SPEC_MAX_DRAFT * Q4_ROUTER_K
};

static double now_s(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }

static BOOL fail(NSError **err, NSString *why) {
    if (err) *err = [NSError errorWithDomain:@"m1moe.self_spec_decode" code:1 userInfo:@{NSLocalizedDescriptionKey: why}];
    return NO;
}

static NSError *where(NSError *e, NSString *context) {
    NSString *msg = e.localizedDescription ?: @"unknown error";
    return [NSError errorWithDomain:e.domain ?: @"m1moe.self_spec_decode"
                               code:e.code
                           userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"%@: %@", context, msg]}];
}

const char *q4_self_spec_regime_name(Q4SelfSpecRegime regime) {
    switch (regime) {
        case Q4SelfSpecRegimePlain: return "plain";
        case Q4SelfSpecRegimePure2: return "pure2";
        case Q4SelfSpecRegimeInMemory: return "inmem";
    }
    return "unknown";
}

const char *q4_self_spec_policy_name(Q4SelfSpecPolicy policy) {
    switch (policy) {
        case Q4SelfSpecPolicyAuto: return "auto";
        case Q4SelfSpecPolicyPlain: return "plain";
        case Q4SelfSpecPolicyPure2: return "pure2";
        case Q4SelfSpecPolicyInMemory: return "inmem";
    }
    return "unknown";
}

q4_self_spec_plan q4_self_spec_select_regime(Q4SelfSpecPolicy policy,
                                             BOOL split_exact_capable,
                                             uint32_t split_low_slots,
                                             uint32_t max_k_cap) {
    q4_self_spec_plan plan = { .regime = Q4SelfSpecRegimePlain };
    if (!split_exact_capable || max_k_cap == 0 || policy == Q4SelfSpecPolicyPlain) return plan;

    Q4SelfSpecRegime regime = Q4SelfSpecRegimePlain;
    switch (policy) {
        case Q4SelfSpecPolicyAuto:
            if (split_low_slots < Q4_SELFSPEC_PURE2_MAX_SLOTS) regime = Q4SelfSpecRegimePure2;
            else if (split_low_slots <= Q4_SELFSPEC_MAX_SLOTS) regime = Q4SelfSpecRegimeInMemory;
            else regime = Q4SelfSpecRegimePlain;
            break;
        case Q4SelfSpecPolicyPure2:
            regime = Q4SelfSpecRegimePure2;
            break;
        case Q4SelfSpecPolicyInMemory:
            regime = Q4SelfSpecRegimeInMemory;
            break;
        case Q4SelfSpecPolicyPlain:
            regime = Q4SelfSpecRegimePlain;
            break;
    }
    if (regime == Q4SelfSpecRegimePlain) return plan;

    const uint32_t max_k = max_k_cap < Q4_SELFSPEC_DEFAULT_MAX_K ? max_k_cap : Q4_SELFSPEC_DEFAULT_MAX_K;
    const uint32_t min_k = max_k < Q4_SELFSPEC_DEFAULT_MIN_K ? max_k : Q4_SELFSPEC_DEFAULT_MIN_K;
    const uint32_t init_k = max_k < Q4_SELFSPEC_DEFAULT_INIT_K ? max_k : Q4_SELFSPEC_DEFAULT_INIT_K;
    const uint32_t lookahead = (regime == Q4SelfSpecRegimePure2 || split_low_slots < Q4_SELFSPEC_LA1_MAX_SLOTS) ? 1u : 2u;

    plan.regime = regime;
    plan.in_memory_draft = (regime == Q4SelfSpecRegimeInMemory);
    plan.adaptive_k = (min_k < max_k);
    plan.min_k = min_k;
    plan.init_k = init_k;
    plan.max_k = max_k;
    plan.lookahead = lookahead;
    plan.draft_top_k = Q4_SELFSPEC_DEFAULT_DRAFT_TOP_K;
    return plan;
}

static uint32_t dedup_routes_for_layer(const q4_bitcache_key *draftRoutes,
                                       uint32_t steps,
                                       uint32_t layer,
                                       q4_bitcache_key *outUnique) {
    uint32_t count = 0;
    for (uint32_t s = 0; s < steps; ++s) {
        const q4_bitcache_key *src = draftRoutes + ((size_t)s * Q4_DECODER_LAYERS + layer) * Q4_ROUTER_K;
        for (uint32_t r = 0; r < Q4_ROUTER_K; ++r) {
            const q4_bitcache_key key = src[r];
            BOOL seen = NO;
            for (uint32_t i = 0; i < count; ++i) {
                if (outUnique[i].layer == key.layer && outUnique[i].expert == key.expert) { seen = YES; break; }
            }
            if (!seen && count < Q4_SELFSPEC_ROUTE_STRIDE) outUnique[count++] = key;
        }
    }
    return count;
}

@implementation Q4SelfSpecRunner {
    id<Q4SelfSpecTarget> _target;
    NSMutableArray<NSDictionary *> *_trace;
}

- (instancetype)initWithTarget:(id<Q4SelfSpecTarget>)target {
    if (!(self = [super init])) return nil;
    _target = target;
    _trace = [NSMutableArray array];
    return self;
}

- (NSArray<NSDictionary *> *)roundTrace { return _trace; }

- (BOOL)validateOptions:(Q4SelfSpecOptions)o error:(NSError **)error {
    if (!o.max_new) return fail(error, @"Token budget max_new must be >= 1");
    if (o.n_eos && !o.eos) return fail(error, @"n_eos > 0 requires a non-null eos array");
    if (o.k_override > Q4_SPEC_MAX_DRAFT) return fail(error, @"k_override must be 0..7");
    if (o.min_k_override > Q4_SPEC_MAX_DRAFT) return fail(error, @"min_k_override must be 0..7");
    if (o.lookahead_override > (int32_t)Q4_DECODER_LAYERS) return fail(error, @"lookahead_override must be <= 40");
    if (o.policy > Q4SelfSpecPolicyInMemory) return fail(error, @"Unknown self-spec policy");
    return YES;
}
static uint32_t max_k_cap_for_tile_limit(uint32_t tileLim) {
    return tileLim > 1 ? MIN((uint32_t)Q4_SPEC_MAX_DRAFT, tileLim - 1) : 0;
}

- (BOOL)resolvePlanForOptions:(Q4SelfSpecOptions)o maxKCap:(uint32_t)maxKCap
                         plan:(q4_self_spec_plan *)outPlan slots:(uint32_t *)outSlots
                        error:(NSError **)error {
    if (!outPlan) return fail(error, @"outPlan must be non-null");
    if (![self validateOptions:o error:error]) return NO;

    q4_decoder_memory mem = {0};
    [_target getMemoryFootprint:&mem];
    const BOOL capable = _target.selfSpecDraftEnabled;
    if (outSlots) *outSlots = mem.split_low_slots;

    if ((o.policy == Q4SelfSpecPolicyPure2 || o.policy == Q4SelfSpecPolicyInMemory) && !capable)
        return fail(error, @"Self-speculation policy pure2/inmem requires a SplitExact decoder with enableSelfSpecDraft");
    if ((o.policy == Q4SelfSpecPolicyPure2 || o.policy == Q4SelfSpecPolicyInMemory) && maxKCap == 0)
        return fail(error, @"Self-speculation policy pure2/inmem requires tileLimit >= 2");

    q4_self_spec_plan plan = q4_self_spec_select_regime(o.policy, capable, mem.split_low_slots, maxKCap);
    if (plan.regime != Q4SelfSpecRegimePlain) {
        if (o.k_override > 0) {
            plan.max_k = o.k_override < maxKCap ? o.k_override : maxKCap;
        }
        if (o.min_k_override > 0) {
            plan.min_k = o.min_k_override < plan.max_k ? o.min_k_override : plan.max_k;
        } else if (plan.min_k > plan.max_k) {
            plan.min_k = plan.max_k;
        }
        if (o.adaptive_override == 0) {
            const uint32_t fixedK = o.k_override > 0 ? plan.max_k : MIN(plan.init_k, plan.max_k);
            plan.adaptive_k = NO;
            plan.min_k = fixedK;
            plan.init_k = fixedK;
            plan.max_k = fixedK;
        } else {
            plan.adaptive_k = (plan.min_k < plan.max_k);
            if (plan.init_k > plan.max_k) plan.init_k = plan.max_k;
            if (plan.init_k < plan.min_k) plan.init_k = plan.min_k;
        }
        if (o.lookahead_override >= 0) {
            plan.lookahead = (uint32_t)o.lookahead_override;
        }
    }
    *outPlan = plan;
    return YES;
}

- (BOOL)resolvePlanForOptions:(Q4SelfSpecOptions)o plan:(q4_self_spec_plan *)outPlan
                        slots:(uint32_t *)outSlots error:(NSError **)error {
    const uint32_t cap = max_k_cap_for_tile_limit(_target.prefillTileLimit);
    return [self resolvePlanForOptions:o maxKCap:cap plan:outPlan slots:outSlots error:error];
}

- (BOOL)generate:(const uint32_t *)prompt count:(uint32_t)count options:(Q4SelfSpecOptions)o
          output:(uint32_t *)out stats:(Q4SelfSpecStats *)stats error:(NSError **)error {
    if (!prompt || !count || !out || !stats) return fail(error, @"Empty prompt, output, or stats pointer");
    if (![self validateOptions:o error:error]) return NO;
    if (count > UINT32_MAX - o.max_new) return fail(error, @"Prompt + max_new exceeds uint32 capacity");

    memset(stats, 0, sizeof *stats);
    [_trace removeAllObjects];

    const uint32_t capacity = count + o.max_new;
    NSError *err = nil;
    uint32_t anchor = 0;

    double t0 = now_s();
    if (![_target resetWithCapacity:capacity error:&err]) {
        if (error) *error = where(err, @"target reset");
        return NO;
    }

    const uint32_t tileLim = _target.prefillTileLimit;
    const uint32_t maxKCap = max_k_cap_for_tile_limit(tileLim);
    q4_self_spec_plan plan = {0};
    uint32_t slots = 0;
    if (![self resolvePlanForOptions:o maxKCap:maxKCap plan:&plan slots:&slots error:error]) return NO;
    stats->plan = plan;
    stats->split_low_slots = slots;

    if (plan.regime != Q4SelfSpecRegimePlain) {
        _target.selfSpecInMemoryDraft = plan.in_memory_draft;
    }

    if (![_target append:prompt count:count logits:NULL greedy:&anchor error:&err]) {
        if (error) *error = where(err, @"target prefill");
        return NO;
    }
    uint32_t streamLimit = 0;
    if ([_target respondsToSelector:@selector(streamPrefillLimit)]) streamLimit = _target.streamPrefillLimit;
    const uint32_t passWidth = (streamLimit && count > tileLim) ? streamLimit : (tileLim ?: 1);
    stats->target_prefill_passes = 1 + (count - 1) / passWidth;
    out[0] = anchor;
    stats->prefill_s = now_s() - t0;
    if ([_target respondsToSelector:@selector(markPrefillProfileEnd)]) [_target markPrefillProfileEnd];

    const sd_limits limits = {
        .eos = o.eos,
        .n_eos = o.n_eos,
        .max_new = o.max_new,
        .max_positions = capacity
    };

    uint64_t n = 1;
    int stop = SD_STOP_NONE;
    if (sd_is_eos(&limits, (int32_t)anchor)) stop = SD_STOP_EOS;
    else if (n == o.max_new) stop = SD_STOP_LENGTH;

    t0 = now_s();
    if (stop == SD_STOP_NONE && plan.regime == Q4SelfSpecRegimePlain) {
        uint32_t tok = anchor;
        for (;;) {
            if (![_target append:&tok count:1 logits:NULL greedy:&tok error:&err]) {
                if (error) *error = where(err, [NSString stringWithFormat:@"plain decode at token %llu", n]);
                return NO;
            }
            stats->target_decode_passes++;
            stats->emitted++;
            out[n++] = tok;
            if (sd_is_eos(&limits, (int32_t)tok)) { stop = SD_STOP_EOS; break; }
            if (n == o.max_new) { stop = SD_STOP_LENGTH; break; }
        }
    } else if (stop == SD_STOP_NONE) {
        q4_bitcache_key draftRoutes[Q4_SPEC_MAX_DRAFT * Q4_DECODER_LAYERS * Q4_ROUTER_K];
        q4_bitcache_key verifyKeys[Q4_DECODER_LAYERS * Q4_SELFSPEC_ROUTE_STRIDE];
        uint32_t verifyCounts[Q4_DECODER_LAYERS];

        sd_progress prog = { .generated = 1, .committed = count };
        int32_t pending = (int32_t)anchor;
        uint32_t curK = plan.adaptive_k ? plan.init_k : plan.max_k;

        for (;;) {
            uint32_t plannedK = 0;
            int planStop = SD_STOP_NONE;
            const int ps = sd_plan_round(&limits, &prog, curK, &plannedK, &planStop);
            if (ps != SD_OK) return fail(error, [NSString stringWithFormat:@"sd_plan_round failed: %s", sd_strerror(ps)]);
            if (planStop != SD_STOP_NONE) { stop = planStop; break; }

            int32_t draftIDs[Q4_SPEC_MAX_DRAFT] = {0};
            uint32_t draftCount = 0;
            memset(verifyCounts, 0, sizeof verifyCounts);

            if (plannedK > 0) {
                const double td0 = now_s();
                if (![_target selfSpecDraftBeginWithMaxK:plannedK error:&err]) {
                    if (error) *error = where(err, @"selfSpecDraftBegin");
                    return NO;
                }
                uint32_t din = (uint32_t)pending;
                for (uint32_t s = 0; s < plannedK; ++s) {
                    uint32_t dout = 0;
                    q4_bitcache_key *dstR = draftRoutes + (size_t)s * (Q4_DECODER_LAYERS * Q4_ROUTER_K);
                    if (![_target selfSpecDraftStep:din greedy:&dout routes:dstR error:&err]) {
                        if (error) *error = where(err, [NSString stringWithFormat:@"selfSpecDraftStep %u/%u", s, plannedK]);
                        return NO;
                    }
                    draftIDs[s] = (int32_t)dout;
                    draftCount = s + 1;
                    din = dout;
                    /* Nothing after a stop token can be emitted: stop drafting early. */
                    if (sd_is_eos(&limits, (int32_t)dout)) break;
                }
                stats->draft_s += now_s() - td0;

                for (uint32_t l = 0; l < Q4_DECODER_LAYERS; ++l) {
                    verifyCounts[l] = dedup_routes_for_layer(
                        draftRoutes, draftCount, l, verifyKeys + (size_t)l * Q4_SELFSPEC_ROUTE_STRIDE);
                }
            }

            uint32_t vIn[Q4_SPEC_MAX_BATCH] = {0};
            uint32_t vOutU32[Q4_SPEC_MAX_BATCH] = {0};
            int32_t vOut[Q4_SPEC_MAX_BATCH] = {0};
            int32_t roundOut[Q4_SPEC_MAX_BATCH] = {0};
            vIn[0] = (uint32_t)pending;
            for (uint32_t s = 0; s < draftCount; ++s) vIn[1 + s] = (uint32_t)draftIDs[s];
            const uint32_t nVerify = 1 + draftCount;

            q4_selfspec_verify_stats vstats = {0};
            const double tv0 = now_s();
            if (![_target selfSpecVerifyInputs:vIn count:nVerify argmax:vOutU32
                              draftKeysByLayer:draftCount > 0 ? verifyKeys : NULL
                                        stride:Q4_SELFSPEC_ROUTE_STRIDE
                                        counts:draftCount > 0 ? verifyCounts : NULL
                                     lookahead:plan.lookahead
                                         stats:&vstats error:&err]) {
                if (error) *error = where(err, [NSString stringWithFormat:@"selfSpecVerifyInputs n=%u", nVerify]);
                return NO;
            }
            stats->verify_s += now_s() - tv0;
            stats->target_decode_passes++;
            stats->verified_inputs += nVerify;

            for (uint32_t j = 0; j < nVerify; ++j) vOut[j] = (int32_t)vOutU32[j];
            sd_verdict v = {0};
            const int vs = sd_verify(draftIDs, draftCount, vOut, &limits, o.max_new - n, roundOut, &v);
            if (vs != SD_OK) return fail(error, [NSString stringWithFormat:@"sd_verify failed: %s", sd_strerror(vs)]);

            const double tr0 = now_s();
            if (![_target resolveKeeping:v.keep error:&err]) {
                if (error) *error = where(err, [NSString stringWithFormat:@"resolveKeeping %u", v.keep]);
                return NO;
            }
            stats->resolve_s += now_s() - tr0;
            if (_target.lastResolveReplayed) stats->target_replay_rounds++;

            for (uint32_t j = 0; j < v.emitted; ++j) out[n + j] = (uint32_t)roundOut[j];
            n += v.emitted;
            prog.generated = n;
            prog.committed += v.keep;
            pending = v.pending;

            stats->rounds++;
            stats->drafted += v.drafted;
            stats->matched += v.matched;
            stats->emitted += v.emitted;
            if (v.drafted == 0) stats->no_draft_rounds++;
            else if (v.matched <= Q4_SPEC_MAX_DRAFT) stats->matched_hist[v.matched]++;

            stats->bg_prefetch_pread_calls += vstats.bg_prefetch_pread_calls;
            stats->bg_prefetch_pread_bytes += vstats.bg_prefetch_pread_bytes;
            stats->draft_routes_submitted += vstats.draft_routes_submitted;
            stats->draft_routes_ready_hits += vstats.draft_routes_ready_hits;
            stats->sync_miss_pread_calls += vstats.sync_miss_pread_calls;
            stats->sync_miss_pread_bytes += vstats.sync_miss_pread_bytes;
            stats->sync_miss_promoted += vstats.sync_miss_promoted;
            stats->bg_drain_wait_ns += vstats.bg_drain_wait_ns;
            stats->sync_miss_wait_ns += vstats.sync_miss_wait_ns;

            if (o.trace) {
                NSMutableArray *da = [NSMutableArray arrayWithCapacity:draftCount];
                NSMutableArray *ta = [NSMutableArray arrayWithCapacity:nVerify];
                for (uint32_t j = 0; j < draftCount; ++j) [da addObject:@(draftIDs[j])];
                for (uint32_t j = 0; j < nVerify; ++j) [ta addObject:@(vOut[j])];
                [_trace addObject:@{
                    @"committed": @(prog.committed - v.keep),
                    @"pending": @(vIn[0]),
                    @"cur_k": @(curK),
                    @"drafts": da,
                    @"target": ta,
                    @"matched": @(v.matched),
                    @"emitted": @(v.emitted),
                }];
            }

            if (plan.adaptive_k && draftCount > 0 && draftCount == curK) {
                if (v.matched == draftCount && curK < plan.max_k) ++curK;
                else if (v.matched * 2 < draftCount && curK > plan.min_k) --curK;
            }

            if (v.stop != SD_STOP_NONE) { stop = v.stop; break; }
        }
    }

    stats->decode_s = now_s() - t0;
    stats->stop = stop;
    stats->n_tokens = n;
    NSError *pending = nil;
    if ([_target respondsToSelector:@selector(finishPendingWork:)] && ![_target finishPendingWork:&pending]) {
        if (error) *error = where(pending, @"target pending work");
        return NO;
    }
    return YES;
}

@end
