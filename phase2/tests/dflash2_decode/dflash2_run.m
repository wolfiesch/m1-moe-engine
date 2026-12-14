/* Full-model witness: DFlash2 speculative versus plain greedy on one target with the same expert mode.
 *
 *   dflash2_run PACK DFLASH2_DIR OUT.json [--prompts NAME,NAME|all] [--prompt-file FILE.json] [--k 1,2,..7] [--max-new N] [--repeats R] [--eos config|ID,ID] [--trace]
 * Research split uses the verified Qwen4 pack's per-layer midpoint gains by default; --target-legacy-midpoint-gain forces 1.0.
 *
 * One process holds exactly one trunk (Q4Decoder) and one DFlash2 drafter sharing its queue, embedding and lm_head.
 * For every prompt and repeat it runs plain greedy (single-token appends) and, for every k, the DFlash2 speculative
 * runner (target tap capture on, committed taps ingested by the drafter) and compares the generated ids. Counters
 * are exact; wall times are one clock per run and carry the load average seen when the run started. The JSON
 * artifact is rewritten after every prompt. No fallback: any engine error ends the run and is recorded.
 * --cold-first-turn plain|spec instead records exactly one generation on the fresh decoder without either warmup.
 * --arm plain|spec selects one isolated, no-warmup process, optionally with the pinned --ordered-turns fixture.
 * The ordered timing build records host-side ID availability, not HTTP or text emission.
 * Prompts are processed shortest first when `all`. Exit: 0 all sequences identical, 3 a spec run differed from plain
 * greedy (or plain was not repeatable), 1 an engine/setup error.
 *
 * Draft identity: the DFlash2 checkpoint names its base model only by repository (README front matter
 * `base_model`). It is accepted as drafting for this pack iff that repository equals the pack's source.repo; then the
 * draft identity is the pack's full target identity (repo@revision#config_sha256). Otherwise the runner's identity
 * check refuses the pair. The checkpoint hash must equal the pinned DFLASH2_SOURCE_SHA256. */
#import "../../../src/runtime/dflash2_decode.h"
#import "../../../src/runtime/self_spec_decode.h"
#import "../../../src/draft/dflash2.h"
#import "../../../src/draft/spec_verify.h"
#import "../../../src/kernels/dense_affine.h"
#import "../../../src/kernels/dense_experts.h"
#include <errno.h>
#import <CommonCrypto/CommonDigest.h>
#include <libproc.h>
#include <mach/mach.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <time.h>
#import "timing_receipt.h"
#import "checkpoint_proof.h"
#import "state_estimate.h"
#import "../../../src/cache/pressure.h"

static int die(NSString *m) { fprintf(stderr, "dflash2_run: %s\n", m.UTF8String); return 1; }
static double now_s(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }

/* max(0, KL(p||q), KL(q||p)) of the softmaxes of two FP32 logit rows, the compare_ordered.py max_directional_kl formula
 * (log-softmax normalised by the row maximum; sums in long double). */
static double max_directional_kl(const float *p, const float *q, size_t n) {
    if (!memcmp(p, q, n * sizeof *p)) return 0;
    float tp = p[0], tq = q[0];
    for (size_t i = 1; i < n; ++i) { tp = p[i] > tp ? p[i] : tp; tq = q[i] > tq ? q[i] : tq; }
    long double zp = 0, zq = 0;
    for (size_t i = 0; i < n; ++i) { zp += exp((double)p[i] - tp); zq += exp((double)q[i] - tq); }
    const double lzp = log((double)zp), lzq = log((double)zq);
    long double pq = 0, qp = 0;
    for (size_t i = 0; i < n; ++i) {
        const double lp = (double)p[i] - tp - lzp, lq = (double)q[i] - tq - lzq;
        pq += exp(lp) * (lp - lq); qp += exp(lq) * (lq - lp);
    }
    const double a = (double)pq, b = (double)qp;
    return a > b ? (a > 0 ? a : 0) : (b > 0 ? b : 0);
}

/* --draft-head-audit (diagnostic, never timing): every round of 4...7 proposals runs twice on the same stateless draft
 * context, the default FP32 MMA head first (its tokens are the ones the speculative round keeps), then the scalar head,
 * and the two full-vocabulary FP32 logit blocks are compared row by row. */
@interface Q4DFlash2HeadAudit : Q4DFlash2 {
  @public
    uint64_t rounds, rows, unmatchedRounds, tokenMismatchRounds, argmaxMismatchRows, nonFiniteRows;
    double maxKL, sumKL, maxAbsLogitDelta;
    double maxKLByWidth[DFLASH2_PROPOSALS + 1];
    uint64_t roundsByWidth[DFLASH2_PROPOSALS + 1];
}
@end
@implementation Q4DFlash2HeadAudit
/* The fused append+propose round bypasses proposeAnchor; the audit takes the equivalent split path so every round is audited. */
- (BOOL)appendContext:(const q4_dflash2_target_taps *)taps appended:(uint32_t *)appended thenProposeAnchor:(uint32_t)anchor count:(uint32_t)n
               tokens:(uint32_t *)tokens error:(NSError **)error {
    return [self appendContext:taps appended:appended error:error] && [self proposeAnchor:anchor count:n tokens:tokens error:error];
}
- (BOOL)proposeAnchor:(uint32_t)anchor count:(uint32_t)n tokens:(uint32_t *)tokens error:(NSError **)error {
    if (n < 4 || !(self.floatMMAHead && self.floatMMAHeadAvailable)) return [super proposeAnchor:anchor count:n tokens:tokens error:error];
    const uint64_t before = self.floatMMAHeadDispatches;
    if (![super proposeAnchor:anchor count:n tokens:tokens error:error]) return NO;
    if (self.floatMMAHeadDispatches != before + 1) { ++unmatchedRounds; return YES; }
    const size_t V = self.vocabSize;
    const float *live = self.debugBuffers[@"logits"].contents;
    float *mma = malloc((size_t)n * V * sizeof *mma);
    memcpy(mma, live, (size_t)n * V * sizeof *mma);
    uint32_t scalarTokens[DFLASH2_PROPOSALS] = {0};
    self.floatMMAHead = NO;
    const BOOL ok = [super proposeAnchor:anchor count:n tokens:scalarTokens error:error];
    self.floatMMAHead = YES;
    if (!ok) { free(mma); return NO; }
    ++rounds; ++roundsByWidth[n];
    BOOL tokensDiffer = NO;
    for (uint32_t i = 0; i < n; ++i) {
        const float *a = mma + (size_t)i * V, *b = live + (size_t)i * V;
        size_t am = 0, bm = 0; BOOL finite = YES;
        for (size_t j = 0; j < V; ++j) {
            if (!isfinite(a[j]) || !isfinite(b[j])) finite = NO;
            if (a[j] > a[am]) am = j;
            if (b[j] > b[bm]) bm = j;
            const double d = fabs((double)a[j] - b[j]);
            if (d > maxAbsLogitDelta) maxAbsLogitDelta = d;
        }
        ++rows;
        if (!finite) { ++nonFiniteRows; continue; }
        argmaxMismatchRows += am != bm;
        const double kl = max_directional_kl(a, b, V);
        sumKL += kl; maxKL = kl > maxKL ? kl : maxKL;
        maxKLByWidth[n] = kl > maxKLByWidth[n] ? kl : maxKLByWidth[n];
    }
    for (uint32_t i = 0; i < n; ++i) tokensDiffer |= tokens[i] != scalarTokens[i];
    tokenMismatchRounds += tokensDiffer;
    free(mma);
    return YES;
}
- (NSDictionary *)summary {
    NSMutableArray *byWidth = [NSMutableArray array];
    for (int w = 4; w <= DFLASH2_PROPOSALS; ++w)
        [byWidth addObject:@{@"width": @(w), @"rounds": @(roundsByWidth[w]), @"max_directional_kl": @(maxKLByWidth[w])}];
    return @{@"rounds": @(rounds), @"rows": @(rows), @"unmatched_rounds_without_mma_dispatch": @(unmatchedRounds),
             @"max_directional_kl": @(maxKL), @"mean_directional_kl": rows ? @(sumKL / (double)rows) : (id)NSNull.null,
             @"max_abs_logit_delta": @(maxAbsLogitDelta), @"argmax_mismatch_rows": @(argmaxMismatchRows),
             @"token_mismatch_rounds": @(tokenMismatchRounds), @"non_finite_rows": @(nonFiniteRows), @"by_width": byWidth,
             @"formula": @"compare_ordered.py max_directional_kl on the full FP32 vocabulary row, scalar head as reference"};
}
@end

static BOOL growth_event(const char *text, q4_decoder_options *options) {
    const size_t digits = strspn(text, "0123456789");
    if (!digits || text[digits] != ':') return NO;
    const char *slots = text + digits + 1;
    if (!*slots || slots[strspn(slots, "0123456789")]) return NO;
    const unsigned long tile = strtoul(text, NULL, 10), target = strtoul(slots, NULL, 10);
    if (!tile || tile > UINT32_MAX || !target || target > UINT32_MAX) return NO;
    options->growthTile = (uint32_t)tile;
    options->growthSlots = (uint32_t)target;
    return YES;
}

static BOOL parse_mib(const char *text, uint64_t *bytes) {
    uint64_t n = 0, limit = UINT64_MAX >> 20;
    if (!text[0]) return NO;
    for (; *text; ++text) {
        if (*text < '0' || *text > '9') return NO;
        unsigned digit = (unsigned)(*text - '0');
        if (n > (limit-digit)/10) return NO;
        n = 10*n + digit;
    }
    *bytes = n << 20;
    return YES;
}

static NSDictionary *automatic_budget(id<MTLDevice> device, uint64_t *budget) {
    const uint64_t available = q4_available_memory_bytes();
    const uint64_t limit = device.recommendedMaxWorkingSetSize;
    *budget = q4_auto_budget_bytes(available, limit);
    return @{@"available_bytes":@(available), @"metal_limit_bytes":@(limit),
             @"headroom_bytes":@(available - *budget), @"budget_bytes":@(*budget)};
}

static id json_file(NSString *path, NSError **err) {
    NSData *d = [NSData dataWithContentsOfFile:path options:0 error:err];
    return d ? [NSJSONSerialization JSONObjectWithData:d options:0 error:err] : nil;
}

static NSString *identity_of(NSDictionary *source) {
    NSString *repo = source[@"repo"], *rev = source[@"revision"], *cfg = source[@"config_sha256"];
    if (![repo isKindOfClass:NSString.class] || ![rev isKindOfClass:NSString.class] || ![cfg isKindOfClass:NSString.class] || !repo.length || !rev.length || !cfg.length) return nil;
    return [NSString stringWithFormat:@"%@@%@#%@", repo, rev, cfg];
}

/* `base_model: X` inside the leading --- front matter of README.md */
static NSString *readme_base_model(NSString *path) {
    NSString *t = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil]; if (!t) return nil;
    NSArray<NSString *> *lines = [t componentsSeparatedByString:@"\n"];
    if (!lines.count || ![[lines[0] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet] isEqualToString:@"---"]) return nil;
    for (NSUInteger i = 1; i < lines.count; ++i) {
        NSString *l = [lines[i] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
        if ([l isEqualToString:@"---"]) break;
        if ([l hasPrefix:@"base_model:"]) return [[l substringFromIndex:11] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
    }
    return nil;
}

static NSString *sha256_file(NSString *path) {
    FILE *f = fopen(path.fileSystemRepresentation, "rb"); if (!f) return nil;
    CC_SHA256_CTX c; CC_SHA256_Init(&c);
    size_t cap = 8u << 20; unsigned char *buf = malloc(cap); size_t n;
    while ((n = fread(buf, 1, cap, f)) > 0) CC_SHA256_Update(&c, buf, (CC_LONG)n);
    BOOL bad = ferror(f); fclose(f); free(buf); if (bad) return nil;
    unsigned char h[CC_SHA256_DIGEST_LENGTH]; CC_SHA256_Final(h, &c);
    NSMutableString *s = [NSMutableString string];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) [s appendFormat:@"%02x", h[i]];
    return s;
}

typedef struct {
    struct rusage_info_v4 ri;
    struct rusage ru;
    BOOL ok;
} KernelIOSnap;

static KernelIOSnap snap_kernel_io(void) {
    KernelIOSnap s;
    memset(&s, 0, sizeof s);
    s.ok = (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&s.ri) == 0);
    getrusage(RUSAGE_SELF, &s.ru);
    return s;
}

static NSDictionary *mem(id<MTLDevice> dev, NSString *label) {
    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    task_vm_info_data_t vm; mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &cnt);
    return @{@"at": label, @"rss_peak_bytes": @((uint64_t)ru.ru_maxrss), @"phys_footprint_bytes": @(vm.phys_footprint),
             @"resident_bytes": @(vm.resident_size), @"metal_allocated_bytes": @(dev.currentAllocatedSize)};
}

static NSString *sysctl_str(const char *name) {
    char buf[256]; size_t n = sizeof buf;
    return sysctlbyname(name, buf, &n, NULL, 0) == 0 ? [NSString stringWithUTF8String:buf] : @"";
}

static NSArray *u32_array(const uint32_t *v, uint64_t n) {
    NSMutableArray *a = [NSMutableArray arrayWithCapacity:n]; for (uint64_t i = 0; i < n; ++i) [a addObject:@(v[i])]; return a;
}

static NSDictionary *plain_stats_dict(const Q4SpecStats *s) {
    return @{@"stop": @(s->stop), @"n_tokens": @(s->n_tokens), @"target_prefill_passes": @(s->target_prefill_passes),
             @"target_decode_passes": @(s->target_decode_passes), @"prefill_s": @(s->prefill_s), @"decode_s": @(s->decode_s)};
}

static NSArray *hist_array(const uint64_t *h) {
    NSMutableArray *a = [NSMutableArray array]; for (int i = 0; i <= Q4_SPEC_MAX_DRAFT; ++i) [a addObject:@(h[i])]; return a;
}

static NSDictionary *width_stats(const uint64_t *count, const double *wall, unsigned maxWidth) {
    NSMutableDictionary *d = [NSMutableDictionary dictionary];
    for (unsigned i = 1; i <= maxWidth; ++i) {
        if (count[i]) d[[@(i) stringValue]] = @{@"calls":@(count[i]), @"wall_s":@(wall[i])};
    }
    return d;
}

static NSDictionary *stats_dict(const Q4DFlash2Stats *s) {
    return @{@"stop": @(s->stop), @"n_tokens": @(s->n_tokens), @"rounds": @(s->rounds), @"drafted": @(s->drafted), @"matched": @(s->matched),
             @"emitted": @(s->emitted), @"verified_inputs": @(s->verified_inputs), @"matched_hist": hist_array(s->matched_hist),
             @"no_draft_rounds": @(s->no_draft_rounds), @"target_prefill_passes": @(s->target_prefill_passes),
             @"target_decode_passes": @(s->target_decode_passes), @"target_replay_rounds": @(s->target_replay_rounds),
             @"adaptive_fallbacks":@(s->adaptive_fallbacks), @"adaptive_b1_rounds":@(s->adaptive_b1_rounds),
             @"adaptive_probe_rounds":@(s->adaptive_probe_rounds), @"adaptive_reenables":@(s->adaptive_reenables),
             @"adaptive_half_rounds":@(s->adaptive_half_rounds),
             @"context_appends": @(s->context_appends), @"context_rows": @(s->context_rows), @"propose_calls": @(s->propose_calls),
             @"propose_by_width": width_stats(s->propose_count, s->propose_wall_s, Q4_SPEC_MAX_DRAFT),
             @"verify_by_width": width_stats(s->verify_count, s->verify_wall_s, Q4_SPEC_MAX_BATCH),
             @"context_start": @(s->context_start), @"context_length": @(s->context_length),
             @"prefill_s": @(s->prefill_s), @"decode_s": @(s->decode_s), @"target_verify_s": @(s->target_verify_s),
             @"target_resolve_s": @(s->target_resolve_s), @"context_s": @(s->context_s), @"propose_s": @(s->propose_s),
             @"fused_calls": @(s->fused_calls), @"fused_s": @(s->fused_s), @"prefill_context_s": @(s->prefill_context_s)};
}

static NSDictionary *self_spec_plan_dict(const q4_self_spec_plan *p, Q4SelfSpecPolicy policy, uint32_t slots) {
    return @{@"policy": @(q4_self_spec_policy_name(policy)),
             @"regime": @(q4_self_spec_regime_name(p->regime)),
             @"split_low_slots": @(slots),
             @"in_memory_draft": @(p->in_memory_draft),
             @"adaptive_k": @(p->adaptive_k),
             @"min_k": @(p->min_k),
             @"init_k": @(p->init_k),
             @"max_k": @(p->max_k),
             @"lookahead": @(p->lookahead),
             @"draft_top_k": @(p->draft_top_k)};
}

static NSDictionary *self_spec_stats_dict(const Q4SelfSpecStats *s, Q4SelfSpecPolicy policy) {
    return @{@"stop": @(s->stop), @"n_tokens": @(s->n_tokens), @"rounds": @(s->rounds),
             @"drafted": @(s->drafted), @"matched": @(s->matched), @"emitted": @(s->emitted),
             @"verified_inputs": @(s->verified_inputs), @"matched_hist": hist_array(s->matched_hist),
             @"no_draft_rounds": @(s->no_draft_rounds),
             @"target_prefill_passes": @(s->target_prefill_passes),
             @"target_decode_passes": @(s->target_decode_passes),
             @"target_replay_rounds": @(s->target_replay_rounds),
             @"bg_prefetch_pread_calls": @(s->bg_prefetch_pread_calls),
             @"bg_prefetch_pread_bytes": @(s->bg_prefetch_pread_bytes),
             @"draft_routes_submitted": @(s->draft_routes_submitted),
             @"draft_routes_ready_hits": @(s->draft_routes_ready_hits),
             @"sync_miss_pread_calls": @(s->sync_miss_pread_calls),
             @"sync_miss_pread_bytes": @(s->sync_miss_pread_bytes),
             @"sync_miss_promoted": @(s->sync_miss_promoted),
             @"bg_drain_wait_ms": @(s->bg_drain_wait_ns * 1e-6),
             @"sync_miss_wait_ms": @(s->sync_miss_wait_ns * 1e-6),
             @"prefill_s": @(s->prefill_s), @"decode_s": @(s->decode_s),
             @"draft_s": @(s->draft_s), @"verify_s": @(s->verify_s), @"resolve_s": @(s->resolve_s),
             @"plan": self_spec_plan_dict(&s->plan, policy, s->split_low_slots)};
}

static int64_t first_divergence(const uint32_t *a, uint64_t na, const uint32_t *b, uint64_t nb) {
    uint64_t n = MIN(na, nb); for (uint64_t i = 0; i < n; ++i) if (a[i] != b[i]) return (int64_t)i;
    return na == nb ? -1 : (int64_t)n;
}

static double median(NSArray<NSNumber *> *v) {
    if (!v.count) return 0; NSArray *s = [v sortedArrayUsingSelector:@selector(compare:)];
    return s.count % 2 ? [s[s.count / 2] doubleValue] : ([s[s.count / 2 - 1] doubleValue] + [s[s.count / 2] doubleValue]) / 2;
}

/* Whole-expert prefetch counters. Bytes are counts times the per-fill unit; "demand_misses_avoided" are
 * demand requests that found a prefetched expert ready or already loading. demand_wait_ns is the host wait
 * inside the exact demand join while prefetch was on (same domain as target_profile.low_io_join_ns). */
static NSDictionary *whole_prefetch_json(const q4_decoder_whole_prefetch *w, uint64_t joinNs) {
    static const char *const modes[] = {"off","lookahead","lookahead-remix"};
    const q4_slab_prefetch_stats *s = &w->slab;
    NSMutableArray *dist = [NSMutableArray array];
    for (unsigned d=0; d<w->depth && d<Q4_WHOLE_PREFETCH_MAX_DEPTH; ++d)
        [dist addObject:@{@"distance":@(d+1), @"layers_scored":@(w->pred_layers[d]), @"predicted_keys":@(w->pred_keys[d]),
                          @"predicted_hits":@(w->pred_hits[d]), @"actual_keys":@(w->actual_keys[d]),
                          @"precision":@(w->pred_keys[d] ? (double)w->pred_hits[d]/w->pred_keys[d] : 0.0),
                          @"recall":@(w->actual_keys[d] ? (double)w->pred_hits[d]/w->actual_keys[d] : 0.0)}];
    const uint64_t avoided = s->useful_ready + s->useful_late;
    return @{@"mode":@(modes[MIN(w->mode,2u)]), @"depth":@(w->depth), @"max_rows":@(w->max_rows), @"top_k":@(w->top_k),
             @"max_live":@(s->pf_cap), @"bg_workers":@(s->bg_cap), @"unit_bytes":@(s->unit_bytes),
             @"tiles":@(w->tiles), @"tiles_skipped_rows":@(w->tiles_skipped_rows),
             @"lookahead_encodes":@(w->lookahead_encodes), @"issue_calls":@(w->issue_calls),
             @"issue_errors":@(w->issue_errors), @"issue_ns":@(w->issue_ns),
             @"prefetch_issued":@(s->issued), @"prefetch_issued_bytes":@(s->issued*s->unit_bytes),
             @"prefetch_completed":@(s->completed), @"prefetch_completed_bytes":@(s->completed*s->unit_bytes),
             @"prefetch_useful":@(avoided), @"prefetch_useful_bytes":@(avoided*s->unit_bytes),
             @"prefetch_useful_ready":@(s->useful_ready), @"prefetch_useful_late":@(s->useful_late),
             @"prefetch_wasted":@(s->wasted), @"prefetch_wasted_bytes":@(s->wasted*s->unit_bytes),
             @"demand_misses_avoided":@(avoided),
             @"resident_hits":@(s->resident_hits), @"inflight_hits":@(s->inflight_hits),
             @"skipped_cap":@(s->skipped_cap), @"skipped_nospace":@(s->skipped_nospace), @"rejected":@(s->rejected),
             @"evictions_for_prefetch":@(s->evictions), @"live_end":@(s->live), @"live_peak":@(s->live_peak),
             @"priority_preemptions":@(s->urgent_over_bg),
             @"demand_wait_ns":@(w->demand_wait_ns), @"low_io_join_ns":@(joinNs),
             @"prediction":dist};
}

/* Includes prefill, verify, and any rollback/replay. Drafter CBs are outside
 * this counter domain. Keep the physical histogram rather than assigning
 * a rejected proposal the latency of an emitted token. */
static NSDictionary *target_profile_dict(const q4_decoder_profile *p, const q4_decoder_memory *memory,
                                         Q4Decoder *decoder, BOOL includeWholePrefetch) {
    NSMutableDictionary *hist = [NSMutableDictionary dictionary];
    for (unsigned n=1;n<=Q4_DECODER_MAX_TILE;++n)
        if (p->tile_rows[n]) hist[@(n).stringValue] = @(p->tile_rows[n]);
    NSMutableArray *eventWidths = [NSMutableArray arrayWithCapacity:Q4_DECODER_EXACT_EVENT_WIDTH_COUNT];
    for (unsigned n=0; n<Q4_DECODER_EXACT_EVENT_WIDTH_COUNT; ++n)
        [eventWidths addObject:@(p->exact_event_width_tiles[n])];
    NSMutableArray *hcDispatches = [NSMutableArray arrayWithCapacity:HC_B1_FUSION_COUNT];
    NSMutableArray *hcReplayDispatches = [NSMutableArray arrayWithCapacity:HC_B1_FUSION_COUNT];
    for (unsigned i=0; i<HC_B1_FUSION_COUNT; ++i) {
        [hcDispatches addObject:@(p->b1_hc_fusion_dispatches[i])];
        [hcReplayDispatches addObject:@(p->b1_hc_heavy_replay_dispatches[i])];
    }
    NSMutableArray *gateRouter = [NSMutableArray arrayWithCapacity:Q4_DECODER_LAYERS];
    NSMutableArray *gateIdle = [NSMutableArray arrayWithCapacity:Q4_DECODER_LAYERS];
    NSMutableArray *gateRouted = [NSMutableArray arrayWithCapacity:Q4_DECODER_LAYERS];
    for (unsigned i=0; i<Q4_DECODER_LAYERS; ++i) {
        [gateRouter addObject:@(p->gpu_gate_router_ns[i])];
        [gateIdle addObject:@(p->gpu_gate_idle_ns[i])];
        [gateRouted addObject:@(p->gpu_gate_routed_ns[i])];
    }
    NSMutableDictionary *gateStages = [NSMutableDictionary dictionary];
    for (unsigned k=0; k<2; ++k)
        gateStages[k ? @"sparse" : @"deltanet"] = @{
            @"samples":@(p->gpu_stage_samples[k]), @"mix_ns":@(p->gpu_stage_ns[k][Q4_LAYER_STAGE_MIX]),
            @"attention_ns":@(p->gpu_stage_attention_ns[k]), @"residual_ns":@(p->gpu_stage_ns[k][Q4_LAYER_STAGE_RESIDUAL]),
            @"router_ns":@(p->gpu_stage_ns[k][Q4_LAYER_STAGE_ROUTER]), @"experts_ns":@(p->gpu_stage_ns[k][Q4_LAYER_STAGE_EXPERTS]),
            @"combine_ns":@(p->gpu_stage_ns[k][Q4_LAYER_STAGE_COMBINE])};
    NSMutableDictionary *root = [@{@"tile_rows":hist, @"command_buffers":@(p->command_buffers),
             @"final_hc_up_mma_dispatches":@(p->final_hc_up_mma_dispatches),
             @"lm_head_mma_dispatches":@(p->lm_head_mma_dispatches),
             @"b1_hc_fusion_dispatches":hcDispatches, @"b1_hc_heavy_replay_dispatches":hcReplayDispatches,
             @"tiles":@(p->tiles), @"fast_split_tiles":@(p->fast_split_tiles),
             @"gpu_completion_host_waits":@(p->gpu_host_waits), @"rollback_buffers":@(p->rollback_buffers),
             @"prefix_restore_buffers":@(p->prefix_restore_buffers), @"prefix_replay_tiles":@(p->prefix_replay_tiles),
             @"prefix_checkpoint_bytes":@(memory->prefix_checkpoint_bytes),
             @"exact_recovery_buffers":@(p->exact_recovery_buffers), @"split_replays":@(p->split_replays),
             @"exact_event_width_tiles":eventWidths,
             @"exact_route_stage_host_waits":@(p->exact_route_waits),
             @"exact_route_stage_host_wait_ns":@(p->exact_route_wait_ns),
             @"exact_low_publication_ns":@(p->exact_low_publication_ns),
             @"gate_warm_buffers":@(p->gate_warm_buffers), @"gate_warm_gpu_ns":@(p->gate_warm_gpu_ns),
             @"exact_route_poll_hits":@(p->exact_route_poll_hits),
             @"gpu_gate":@{@"samples":@(p->gpu_gate_samples), @"gap_ns":@(p->gpu_gate_gap_ns),
                           @"layer_router_ns":gateRouter, @"layer_idle_ns":gateIdle, @"layer_routed_ns":gateRouted,
                           @"stages":gateStages},
             @"exact_pread_calls":@(p->exact_pread_calls), @"exact_pread_bytes":@(p->exact_pread_bytes),
             @"exact_ready_hits":@(p->exact_ready_hits), @"exact_demand_fills":@(p->exact_demand_fills),
             @"exact_promoted":@(p->exact_promoted),
             @"exact_recovery_tiles":@(p->exact_recovery_tiles), @"exact_recovery_layer_steps":@(p->exact_recovery_layer_steps),
             @"exact_prefix_replay_tiles":@(p->exact_prefix_replay_tiles),
             @"stream_prefill_chunks":@(p->stream_prefill_chunks),
             @"stream_prefill_tokens":@(p->stream_prefill_tokens),
             @"stream_prefill_batches":@(p->stream_prefill_batches),
             @"stream_phase1_gpu_ns":@(p->stream_phase1_gpu_ns), @"stream_phase1_host_ns":@(p->stream_phase1_host_ns),
             @"stream_route_host_ns":@(p->stream_route_host_ns), @"stream_batch_host_ns":@(p->stream_batch_host_ns),
             @"stream_phase3_gpu_ns":@(p->stream_phase3_gpu_ns),
             @"stream_early_layers":@(p->stream_early_layers), @"stream_early_refused":@(p->stream_early_refused),
             @"stream_early_reads":@(p->stream_early_reads),
             @"stream_ahead_layers":@(p->stream_ahead_layers), @"stream_ahead_reads":@(p->stream_ahead_reads),
             @"stream_join_ns":@(p->stream_join_ns),
             @"stream_cpu_z_busy_ns":@(p->stream_cpu_z_busy_ns), @"stream_cpu_z_layers":@(p->stream_cpu_z_layers),
             @"stream_cpu_shared_jobs":@(p->stream_cpu_shared_jobs), @"stream_cpu_shared_busy_ns":@(p->stream_cpu_shared_busy_ns),
             @"stream_cpu_shared_start_ns":@(p->stream_cpu_shared_start_ns),
             @"stream_cpu_shared_slack_ns":@(p->stream_cpu_shared_slack_ns),
             @"stream_cpu_shared_critical":@(p->stream_cpu_shared_critical),
             @"split_layer_steps":@(p->split_layer_steps), @"split_token_layer_steps":@(p->split_token_layer_steps),
             @"heavy_candidate_tiles":@(p->heavy_candidate_tiles),
             @"heavy_layer_steps":@(p->heavy_layer_steps), @"heavy_token_layer_steps":@(p->heavy_token_layer_steps),
             @"heavy_replay_tiles":@(p->heavy_replay_tiles), @"heavy_rollback_bytes":@(memory->heavy_rollback_bytes),
             @"split_rank_routes":@[@(p->split_rank_routes[0]), @(p->split_rank_routes[1]), @(p->split_rank_routes[2]), @(p->split_rank_routes[3]),
                                     @(p->split_rank_routes[4]), @(p->split_rank_routes[5]), @(p->split_rank_routes[6]), @(p->split_rank_routes[7])],
             @"split_rank_misses":@[@(p->split_rank_misses[0]), @(p->split_rank_misses[1]), @(p->split_rank_misses[2]), @(p->split_rank_misses[3]),
                                     @(p->split_rank_misses[4]), @(p->split_rank_misses[5]), @(p->split_rank_misses[6]), @(p->split_rank_misses[7])],
             @"split_low_slots":@(memory->split_low_slots), @"split_charged_bytes":@(memory->split_cache_charged_bytes),
             @"split_layer_quota":@(memory->split_layer_quota),
             @"split_layer_evictions":@{@"own":@(memory->split_layer_evictions[0]), @"reclaimed":@(memory->split_layer_evictions[1]),
                                        @"borrowed":@(memory->split_layer_evictions[2])},
             @"low_io_join_ns":@(p->cache_join_ns),
             @"deferred_forward_buffers":@(p->deferred_buffers), @"cpu_ple_join_ns":@(p->ple_join_ns),
             @"gpu_elapsed_ns":@(p->gpu_elapsed_ns), @"gpu_host_wait_ns":@(p->gpu_host_wait_ns),
             @"cpu_encode_ns":@(p->cpu_encode_ns),
             @"encoded_to_rows_ready_ns":@(p->deferred_submit_delay_ns)} mutableCopy];
    if (includeWholePrefetch && decoder) {
        q4_decoder_whole_prefetch wp;
        if ([decoder getWholePrefetchStats:&wp]) root[@"whole_prefetch"] = whole_prefetch_json(&wp,p->cache_join_ns);
    }
    return root;
}

static id target_profile(Q4Decoder *decoder, BOOL enabled) {
    if (!enabled) return NSNull.null;
    q4_decoder_memory memory;
    if (![decoder getMemoryFootprint:&memory]) return NSNull.null;
    q4_decoder_profile p;
    if (![decoder getStepProfile:&p]) return NSNull.null;
    return target_profile_dict(&p, &memory, decoder, YES);
}

static id target_prefill_profile(Q4Decoder *decoder, BOOL enabled) {
    if (!enabled) return NSNull.null;
    q4_decoder_memory memory;
    if (![decoder getMemoryFootprint:&memory]) return NSNull.null;
    q4_decoder_profile p;
    if (![decoder getPrefillStepProfile:&p]) return NSNull.null;
    return target_profile_dict(&p, &memory, nil, NO);
}

static id target_decode_profile(Q4Decoder *decoder, BOOL enabled) {
    if (!enabled) return NSNull.null;
    q4_decoder_memory memory;
    if (![decoder getMemoryFootprint:&memory]) return NSNull.null;
    q4_decoder_profile p;
    if (![decoder getDecodeStepProfile:&p]) return NSNull.null;
    return target_profile_dict(&p, &memory, nil, NO);
}

static BOOL write_json(NSDictionary *root, NSString *path) {
    NSData *j = [NSJSONSerialization dataWithJSONObject:root options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:nil];
    return j && [j writeToFile:path atomically:YES];
}

/* Opt-in --expert-trace bookkeeping: counters are the writer's own, so JSON and trace always agree. */
static NSDictionary *trace_counts(q4_xtrace_stats now, q4_xtrace_stats before) {
    return @{@"raw_bytes":@(now.raw_bytes-before.raw_bytes), @"turns":@(now.turns-before.turns),
             @"tiles":@(now.tiles-before.tiles), @"layer_records":@(now.layer_records-before.layer_records),
             @"resolves":@(now.resolves-before.resolves), @"keys":@(now.keys-before.keys),
             @"hits":@(now.hits-before.hits), @"pending":@(now.pending-before.pending),
             @"misses":@(now.misses-before.misses), @"promoted":@(now.promoted-before.promoted),
             @"dups":@(now.dups-before.dups), @"evictions":@(now.evictions-before.evictions)};
}

static void trace_progress(NSMutableDictionary *root, q4_xtrace *trace, NSString *path) {
    if (!trace) return;
    NSMutableDictionary *d = [trace_counts(q4_xtrace_get_stats(trace), (q4_xtrace_stats){0}) mutableCopy];
    d[@"path"] = path; d[@"closed"] = @NO;
    root[@"expert_trace"] = d;
}

/* Detaches the trace from the decoder, closes it, and records totals, file size and the first write error (0 = none). */
static void trace_finish(NSMutableDictionary *root, Q4Decoder *decoder, q4_xtrace *trace, NSString *path) {
    if (!trace) return;
    [decoder setExpertTrace:NULL];
    const q4_xtrace_stats totals = q4_xtrace_get_stats(trace);
    const int closeError = q4_xtrace_close(trace);
    NSMutableDictionary *d = [trace_counts(totals, (q4_xtrace_stats){0}) mutableCopy];
    d[@"path"] = path; d[@"closed"] = @YES; d[@"format"] = @"M1XTRC01 gzip";
    d[@"file_bytes"] = @([NSFileManager.defaultManager attributesOfItemAtPath:path error:nil].fileSize);
    d[@"write_error"] = @(totals.error ?: closeError);
    root[@"expert_trace"] = d;
}

static NSDictionary *arm_turn(NSString *mode, NSString *name, NSArray *ids, Q4SpecOptions o,
                              Q4SelfSpecOptions sso, BOOL profile, BOOL timed, Q4Decoder *decoder,
                              Q4SpecRunner *plain, Q4DFlash2Runner *spec, Q4SelfSpecRunner *selfSpecRunner,
                              NSError **error) {
    const uint32_t count = (uint32_t)ids.count;
    uint32_t *prompt = malloc(count * sizeof *prompt);
    uint32_t *tokens = malloc(o.max_new * sizeof *tokens);
    if (!prompt || !tokens) {
        free(prompt); free(tokens);
        if (error) *error = [NSError errorWithDomain:NSPOSIXErrorDomain code:ENOMEM userInfo:nil];
        return nil;
    }
    for (uint32_t i=0; i<count; ++i) prompt[i] = [ids[i] unsignedIntValue];
    const BOOL isSelfSpec = [mode isEqualToString:@"self-spec"];
    const BOOL speculative = [mode isEqualToString:@"spec"] && !(o.causalTarget && o.adaptiveK);
    Q4SpecStats ps = {0};
    Q4DFlash2Stats ss = {0};
    Q4SelfSpecStats sss = {0};
    if (profile) [decoder clearStepProfile];
    double load = 0;
    getloadavg(&load,1);
#ifdef M1MOE_ORDERED_TIMING
    ReadyEvents ready;
    if (timed) {
        ready.n = 0; ready.max_new = o.max_new; ready.invalid = NO;
        timing_active = &ready;
    }
#endif
    KernelIOSnap k0 = snap_kernel_io();
    const uint64_t begin = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    const BOOL ok = isSelfSpec ? [selfSpecRunner generate:prompt count:count options:sso output:tokens stats:&sss error:error]
                  : speculative ? [spec generate:prompt count:count options:o output:tokens stats:&ss error:error]
                                : [plain generatePlain:prompt count:count options:o output:tokens stats:&ps error:error];
    const uint64_t end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    KernelIOSnap k1 = snap_kernel_io();
#ifdef M1MOE_ORDERED_TIMING
    if (timed) timing_active = NULL;
#endif
    const double wall = (end - begin) * 1e-9;
    free(prompt);
    if (!ok) { free(tokens); return nil; }
    const uint64_t n = isSelfSpec ? sss.n_tokens : (speculative ? ss.n_tokens : ps.n_tokens);
    const int stop = isSelfSpec ? sss.stop : (speculative ? ss.stop : ps.stop);
    NSMutableDictionary *record = [@{@"prompt":name, @"prompt_tokens":@(count), @"repeat":@0, @"mode":mode,
        @"k":@(isSelfSpec ? sss.plan.max_k : (speculative ? o.k : 0)), @"loadavg1":@(load), @"turn_wall_s":@(wall),
        @"first_token_ready_s":@(isSelfSpec ? sss.prefill_s : (speculative ? ss.prefill_s : ps.prefill_s)),
        @"target_profile":target_profile(decoder,profile),
        @"prefill_target_profile":target_prefill_profile(decoder,profile),
        @"decode_target_profile":target_decode_profile(decoder,profile),
        @"tokens":u32_array(tokens,n),
        @"stats":isSelfSpec ? self_spec_stats_dict(&sss, sso.policy) : (speculative ? stats_dict(&ss) : plain_stats_dict(&ps)),
        @"eos_token_id":stop == SD_STOP_EOS && n ? @(tokens[n-1]) : NSNull.null} mutableCopy];
    if (isSelfSpec) record[@"self_spec_plan"] = self_spec_plan_dict(&sss.plan, sso.policy, sss.split_low_slots);
    if (k0.ok && k1.ok) {
        record[@"kernel_io"] = @{
            @"diskio_bytesread_delta": @(k1.ri.ri_diskio_bytesread >= k0.ri.ri_diskio_bytesread ? k1.ri.ri_diskio_bytesread - k0.ri.ri_diskio_bytesread : 0),
            @"diskio_byteswritten_delta": @(k1.ri.ri_diskio_byteswritten >= k0.ri.ri_diskio_byteswritten ? k1.ri.ri_diskio_byteswritten - k0.ri.ri_diskio_byteswritten : 0),
            @"pageins_delta": @(k1.ri.ri_pageins >= k0.ri.ri_pageins ? k1.ri.ri_pageins - k0.ri.ri_pageins : 0),
            @"majflt_delta": @(k1.ru.ru_majflt >= k0.ru.ru_majflt ? (uint64_t)(k1.ru.ru_majflt - k0.ru.ru_majflt) : 0),
            @"minflt_delta": @(k1.ru.ru_minflt >= k0.ru.ru_minflt ? (uint64_t)(k1.ru.ru_minflt - k0.ru.ru_minflt) : 0),
            @"phys_footprint_mib": @((double)k1.ri.ri_phys_footprint / 1048576.0),
            @"max_phys_footprint_mib": @((double)k1.ri.ri_lifetime_max_phys_footprint / 1048576.0),
        };
    }
#ifdef M1MOE_ORDERED_TIMING
    if (timed) {
        const uint64_t cycles = isSelfSpec
            ? (sss.plan.regime == Q4SelfSpecRegimePlain ? sss.target_decode_passes : sss.rounds)
            : (speculative ? (o.causalTarget ? ss.target_decode_passes : ss.rounds) : ps.target_decode_passes);
        const uint32_t perBatch = isSelfSpec
            ? (sss.plan.regime == Q4SelfSpecRegimePlain ? 1 : (1 + sss.plan.max_k))
            : (speculative && !o.causalTarget ? 1 + o.k : 1);
        BOOL valid = n <= o.max_new && cycles < n &&
            ((stop == SD_STOP_LENGTH && n == o.max_new) ||
             (stop == SD_STOP_EOS && n && o.n_eos && sd_is_eos(&(sd_limits){.eos=o.eos,.n_eos=o.n_eos}, (int32_t)tokens[n-1])));
        for (uint32_t i = 1; i < ready.n; ++i)
            valid &= ready.end_count[i] - ready.end_count[i-1] <= perBatch;
        NSDictionary *timing = valid ? timing_metrics(&ready, (uint32_t)n, (uint32_t)cycles, begin, end) : nil;
        if (!timing) {
            free(tokens);
            if (error) *error = [NSError errorWithDomain:@"m1moe.timing" code:1 userInfo:
                @{NSLocalizedDescriptionKey:@"invalid stop, output count, or host ID availability timeline"}];
            return nil;
        }
        [record addEntriesFromDictionary:timing];
        record[@"observed_target_stop_ids"] = native_stop_id_positions(tokens,n);
        record[@"finish_reason"] = stop == SD_STOP_EOS ? @"stop" : @"length";
        record[@"first_token_ready_s"] = @([timing[@"ttft_ready_ms"] doubleValue] * 1e-3);
    }
#else
    (void)timed;
#endif
    free(tokens);
    if (isSelfSpec && sso.trace) record[@"rounds_trace"] = [selfSpecRunner.roundTrace copy];
    else if (speculative && o.trace) record[@"rounds_trace"] = [spec.roundTrace copy];
    return record;
}

int main(int argc, const char *argv[]) { @autoreleasepool {
    if (argc < 4)
        fprintf(stderr, "Streaming options: [--target-stream-base] [--target-stream-window 2|3] [--target-selective-prefill] "
                        "[--target-growth sync|background [--target-growth-event TILE:SLOTS]]\n");
    if (argc < 4) return die(@"usage: dflash2_run PACK DFLASH2_DIR OUT.json [--prompts NAME,..|all] [--prompt-file FILE.json] [--k 1,2,..] [--max-new N] [--repeats R] [--eos config|ID,..] [--trace] [--target-dense [--target-dense-mma | --target-trunk-mma (approximate)]] [--target-batched-moe] [--target-deferred] [--target-b1-affine] [--target-b1-hc MASK_0_TO_7] [--prefix-commit] [--profile-target] [--profile-gpu-ranges | --profile-gpu-stages] [--final-tail-mma] [--draft-batch-head | --draft-scalar-head] [--draft-head-audit (needs the default FP32 MMA head)] [--draft-serial] [--draft-no-fused-gate] [--draft-no-fused-round] [--draft-packed DIR --draft-bits 4|8] [--target-split exact DIR auto auto | --target-split exact|research DIR BUDGET_MIB STATE_MIB|auto] [--target-no-app-lru | --target-whole-expert-lru [--target-layer-lru] [--target-whole-prefetch off|lookahead|lookahead-remix [--target-whole-prefetch-depth 1..4] [--target-whole-prefetch-max-live N] [--target-whole-prefetch-bg-workers N] [--target-whole-prefetch-max-rows N] [--target-whole-prefetch-topk 1..8]]] [--target-allow-os-cache] [--target-legacy-midpoint-gain] [--target-lo2-seed FILE] [--target-heavy-exact] [--target-gate-warm | --target-gate-warm-shape THREADS,ITERATIONS,DEPTH] [--target-gate-poll] [--target-exact-event-cb [--target-exact-event-width-mask DECIMAL_MASK] | --target-no-exact-event-cb] [--target-spec-indirect | --target-no-spec-indirect | --target-spec-indirect-chunk 1..40] [--target-commit-only-lo2] [--target-pressure-adapt [--target-pressure-warn-fraction F] [--target-pressure-floor-slots N] [--target-pressure-regrow-step F] [--target-pressure-regrow-interval S] [--target-pressure-script SEC:LEVEL,#TILE:LEVEL,..]] [--adaptive-k] [--cold-first-turn plain|spec | --arm plain|spec [--ordered-turns native-turns.json] [--checkpoint-proof NEW_DIR]]");
    NSString *pack = [NSString stringWithUTF8String:argv[1]], *dfDir = [NSString stringWithUTF8String:argv[2]], *outPath = [NSString stringWithUTF8String:argv[3]];
    NSString *promptsArg = @"all", *promptFile = nil, *kArg = @"1", *eosArg = nil; long maxNew = 32, repeats = 1; BOOL trace = NO;
    q4_decoder_options targetOptions = {0};
    NSString *splitDir = nil, *expertMode = @"resident";
    NSString *coldMode = nil;
    BOOL pressureSub = NO;
    NSString *arm = nil, *turnFile = nil;
    BOOL maxNewSet = NO;
    BOOL profileTarget = NO, profileGPURanges = NO, profileGPUStages = NO;
    BOOL adaptiveK = NO;
    NSString *proofDir = nil;
    NSString *draftPacked = nil;
    unsigned draftBits = 0;
    BOOL draftBatchHead = NO;
    uint32_t explicitTileLimit = 0;
    NSString *dumpTrellis = nil;
    NSString *expertTracePath = nil;
    BOOL draftScalarHead = NO;
    BOOL draftHeadAudit = NO;
    BOOL draftSerial = NO, draftNoFusedGate = NO, draftNoFusedRound = NO;
    BOOL noExactEventCB = NO;
    BOOL noSpecIndirect = NO;
    /* Dense prefill GEMMs add ~530-640 MiB of peak prefill footprint (the 242 MiB GPU scratch is freed when
     * prefill finishes). Default ON only on >=16 GiB hosts when unbudgeted or split budget >= 8 GiB. */
    int densePrefillOpt = -1; /* -1 = auto, 0 = force off, 1 = force on */
    BOOL autoStateReserve = NO, autoBudget = NO;
    BOOL kSet = NO;
    BOOL selfSpecFlag = NO;
    Q4SelfSpecPolicy selfSpecPolicy = Q4SelfSpecPolicyAuto;
    uint32_t selfSpecMinK = 0;
    int32_t selfSpecAdaptive = -1;
    int32_t selfSpecLookahead = -1;
    BOOL selfSpecSub = NO;
    for (int i = 4; i < argc; ++i) {
        const char *a = argv[i]; BOOL more = i + 1 < argc;
        if (!strcmp(a, "--trace")) trace = YES;
        else if (!strcmp(a, "--expert-trace") && more && !expertTracePath) expertTracePath = [NSString stringWithUTF8String:argv[++i]];
        else if (!strcmp(a, "--dump-trellis") && more) dumpTrellis = [NSString stringWithUTF8String:argv[++i]];
        else if (!strcmp(a, "--target-dense")) targetOptions.batchedAffine = YES;
        else if (!strcmp(a, "--target-dense-mma") || !strcmp(a, "--target-trunk-mma")) targetOptions.denseMMA = YES;
        else if (!strcmp(a, "--target-batched-moe")) targetOptions.batchedMoE = YES;
        else if (!strcmp(a, "--target-split") && argc - i > 4) {
            if (splitDir) return die(@"Specify --target-split only once");
            NSString *mode = @(argv[++i]); splitDir = @(argv[++i]);
            if ([mode isEqualToString:@"exact"]) targetOptions.expertMode = Q4DecoderExpertSplitExact;
            else if ([mode isEqualToString:@"research"]) targetOptions.expertMode = Q4DecoderExpertSplitResearchMidpoint;
            else return die(@"--target-split mode must be exact or research");
            expertMode = [@"split-" stringByAppendingString:mode];
            const char *budgetArg = argv[++i], *stateArg = argv[++i];
            autoBudget = !strcmp(budgetArg, "auto");
            if (autoBudget && (targetOptions.expertMode != Q4DecoderExpertSplitExact || strcmp(stateArg, "auto")))
                return die(@"Automatic expert sizing requires --target-split exact DIR auto auto");
            if (!splitDir.length || (!autoBudget && (!parse_mib(budgetArg, &targetOptions.splitMemoryBudgetBytes) ||
                                                      !targetOptions.splitMemoryBudgetBytes)))
                return die(@"--target-split requires DIR and a positive MiB budget or auto auto");
            if (!strcmp(stateArg, "auto")) {
                autoStateReserve = YES;
                targetOptions.splitStateReserveBytes = 0;
            } else if (!parse_mib(stateArg, &targetOptions.splitStateReserveBytes) ||
                       targetOptions.splitStateReserveBytes >= targetOptions.splitMemoryBudgetBytes)
                return die(@"--target-split requires DIR and 0 <= STATE_MIB|auto < BUDGET_MIB");
            targetOptions.tileLimit = 8;
        }
        else if (!strcmp(a, "--target-lo2-seed") && more && !targetOptions.lo2SeedFile) targetOptions.lo2SeedFile = argv[++i];
        else if (!strcmp(a, "--target-heavy-exact")) targetOptions.heavyExact = YES;
        else if (!strcmp(a, "--final-tail-mma")) targetOptions.finalTailMMA = YES;
        else if (!strcmp(a, "--target-force-exact-split")) targetOptions.forceExactSplit = YES;
        else if (!strcmp(a, "--no-target-stream-prefill")) targetOptions.noStreamPrefill = YES;
        else if (!strcmp(a, "--target-stream-prefill")) targetOptions.noStreamPrefill = NO;
        else if (!strcmp(a, "--target-stream-base")) targetOptions.streamBase = YES;
        else if (!strcmp(a, "--target-selective-prefill")) targetOptions.selectivePrefill = YES;
        else if (!strcmp(a, "--target-growth")) {
            if (!more || targetOptions.pressureGrow) return die(@"Specify --target-growth sync|background once");
            const char *mode = argv[++i];
            if (!strcmp(mode, "background")) targetOptions.backgroundGrowth = YES;
            else if (strcmp(mode, "sync")) return die(@"--target-growth requires sync or background");
            targetOptions.pressureGrow = YES;
        }
        else if (!strcmp(a, "--target-growth-event")) {
            if (!more || targetOptions.growthTile || !growth_event(argv[++i], &targetOptions))
                return die(@"--target-growth-event requires one positive TILE:SLOTS pair");
        }
        else if (!strcmp(a, "--target-stream-window")) {
            if (!more || targetOptions.streamWindow) return die(@"--target-stream-window takes exactly one value, 2 or 3, and may be given once");
            const char *v = argv[++i];
            if (!strcmp(v, "2")) targetOptions.streamWindow = 2;
            else if (!strcmp(v, "3")) targetOptions.streamWindow = 3;
            else return die(@"--target-stream-window must be exactly 2 or 3");
        }
        else if (!strcmp(a, "--target-dense-prefill")) densePrefillOpt = 1;
        else if (!strcmp(a, "--no-target-dense-prefill")) densePrefillOpt = 0;
        else if (!strcmp(a, "--target-tile-limit") && more) {
            long tl = strtol(argv[++i], NULL, 10);
            if (tl < 1 || tl > Q4_DECODER_MAX_TILE) return die(@"--target-tile-limit must be 1..512");
            explicitTileLimit = (uint32_t)tl;
        }
        else if (!strcmp(a, "--target-io-workers") && more) {
            long workers = strtol(argv[++i], NULL, 10);
            if (workers < 1 || workers > 32) return die(@"--target-io-workers must be 1..32");
            targetOptions.splitIoWorkers = (uint32_t)workers;
        }
        else if (!strcmp(a, "--target-exact-event-cb")) targetOptions.exactRecoveryCBLayers = Q4_DECODER_LAYERS;
        else if (!strcmp(a, "--target-no-exact-event-cb")) noExactEventCB = YES;
        else if (!strcmp(a, "--target-gate-warm")) targetOptions.gateWarm = YES;
        else if (!strcmp(a, "--target-gate-poll")) targetOptions.gatePoll = YES;
        else if (!strcmp(a, "--target-gate-warm-shape") && more) {
            unsigned threads = 0, iterations = 0, depth = 0;
            if (sscanf(argv[++i], "%u,%u,%u", &threads, &iterations, &depth) != 3 || !threads || !iterations || !depth)
                return die(@"--target-gate-warm-shape must be THREADS,ITERATIONS,DEPTH");
            targetOptions.gateWarm = YES;
            targetOptions.gateWarmThreads = threads; targetOptions.gateWarmIterations = iterations;
            targetOptions.gateWarmDepth = depth;
        }
        else if (!strcmp(a, "--target-spec-indirect")) targetOptions.specIndirectChunkLayers = Q4_DECODER_SPEC_INDIRECT_AUTO;
        else if (!strcmp(a, "--target-spec-indirect-chunk") && more) {
            long chunk = strtol(argv[++i], NULL, 10);
            if (chunk < 1 || chunk > Q4_DECODER_LAYERS) return die(@"--target-spec-indirect-chunk must be 1..40");
            targetOptions.specIndirectChunkLayers = (uint32_t)chunk;
        }
        else if (!strcmp(a, "--target-no-spec-indirect")) noSpecIndirect = YES;
        else if (!strcmp(a, "--target-exact-event-width-mask") && more && !targetOptions.exactRecoveryCBWidthMask) {
            const char *arg = argv[++i];
            char *end = NULL;
            const unsigned long mask = strtoul(arg,&end,10);
            if (*arg < '0' || *arg > '9' || *end || !mask || (mask & ~(unsigned long)Q4_DECODER_EXACT_EVENT_WIDTH_MASK))
                return die(@"--target-exact-event-width-mask must select admitted widths using decimal bits (bit N = physical Bn)");
            targetOptions.exactRecoveryCBWidthMask = (uint32_t)mask;
        }
        else if (!strcmp(a, "--target-commit-only-lo2")) targetOptions.commitOnlyLo2 = YES;
        else if (!strcmp(a, "--checkpoint-proof") && more && !proofDir) proofDir = @(argv[++i]);
        else if (!strcmp(a, "--adaptive-k")) adaptiveK = YES;
        else if (!strcmp(a, "--arm") && more && !arm) {
            arm = @(argv[++i]);
            if (!([arm isEqualToString:@"plain"] || [arm isEqualToString:@"spec"] || [arm isEqualToString:@"self-spec"]))
                return die(@"--arm requires plain, spec, or self-spec");
        }
        else if (!strcmp(a, "--ordered-turns") && more && !turnFile) turnFile = @(argv[++i]);
        else if (!strcmp(a, "--cold-first-turn") && more && !coldMode) {
            coldMode = @(argv[++i]);
            if (!([coldMode isEqualToString:@"plain"] || [coldMode isEqualToString:@"spec"] || [coldMode isEqualToString:@"self-spec"]))
                return die(@"--cold-first-turn requires plain, spec, or self-spec");
            profileTarget = YES;
        }
        else if (!strcmp(a, "--self-spec")) selfSpecFlag = YES;
        else if (!strcmp(a, "--self-spec-policy") && more) {
            const char *pol = argv[++i];
            if (!strcmp(pol, "auto")) selfSpecPolicy = Q4SelfSpecPolicyAuto;
            else if (!strcmp(pol, "plain")) selfSpecPolicy = Q4SelfSpecPolicyPlain;
            else if (!strcmp(pol, "pure2")) selfSpecPolicy = Q4SelfSpecPolicyPure2;
            else if (!strcmp(pol, "inmem")) selfSpecPolicy = Q4SelfSpecPolicyInMemory;
            else return die(@"--self-spec-policy requires auto, plain, pure2, or inmem");
            selfSpecSub = YES;
        }
        else if (!strcmp(a, "--self-spec-lookahead") && more) {
            char *end = NULL; long la = strtol(argv[++i], &end, 10);
            if (!end || *end || la < 0 || la > (long)Q4_DECODER_LAYERS)
                return die(@"--self-spec-lookahead must be 0..40");
            selfSpecLookahead = (int32_t)la; selfSpecSub = YES;
        }
        else if (!strcmp(a, "--self-spec-min-k") && more) {
            char *end = NULL; long mk = strtol(argv[++i], &end, 10);
            if (!end || *end || mk < 1 || mk > Q4_SPEC_MAX_DRAFT)
                return die(@"--self-spec-min-k must be 1..7");
            selfSpecMinK = (uint32_t)mk; selfSpecSub = YES;
        }
        else if (!strcmp(a, "--self-spec-no-adaptive")) { selfSpecAdaptive = 0; selfSpecSub = YES; }
        else if (!strcmp(a, "--self-spec-draft-topk") && more) {
            char *end = NULL; long tk = strtol(argv[++i], &end, 10);
            if (!end || *end || tk < 1 || tk > Q4_ROUTER_K)
                return die(@"--self-spec-draft-topk must be 1..8");
            targetOptions.selfSpecDraftTopK = (uint32_t)tk; selfSpecSub = YES;
        }
        else if (!strcmp(a, "--self-spec-gain") && more) {
            char *end = NULL; double g = strtod(argv[++i], &end);
            if (!end || *end || !(g >= 0.0)) return die(@"--self-spec-gain must be >= 0");
            targetOptions.selfSpecDraftMidpointGain = (float)g; selfSpecSub = YES;
        }
        else if (!strcmp(a, "--target-legacy-midpoint-gain")) targetOptions.legacyMidpointGain = YES;
        else if (!strcmp(a, "--target-deferred")) targetOptions.deferredEngram = YES;
        else if (!strcmp(a, "--prefix-commit")) targetOptions.prefixCommit = YES;
        else if (!strcmp(a, "--target-b1-affine")) targetOptions.b1Affine = YES;
        else if (!strcmp(a, "--target-mmap-experts")) targetOptions.mmapExperts = YES;
        else if (!strcmp(a, "--target-allow-os-cache")) targetOptions.allowOSCache = YES;
        else if (!strcmp(a, "--target-no-app-lru")) targetOptions.noAppLRU = YES;
        else if (!strcmp(a, "--target-whole-expert-lru")) targetOptions.wholeExpertLRU = YES;
        else if (!strcmp(a, "--target-layer-lru")) targetOptions.perLayerLRU = YES;
        else if (!strcmp(a, "--target-whole-prefetch") && more) {
            const char *mode = argv[++i];
            if (!strcmp(mode, "off")) targetOptions.wholePrefetch = Q4DecoderWholePrefetchOff;
            else if (!strcmp(mode, "lookahead")) targetOptions.wholePrefetch = Q4DecoderWholePrefetchLookahead;
            else if (!strcmp(mode, "lookahead-remix")) targetOptions.wholePrefetch = Q4DecoderWholePrefetchLookaheadRemix;
            else return die(@"--target-whole-prefetch must be off, lookahead or lookahead-remix");
        }
        else if (!strcmp(a, "--target-whole-prefetch-depth") && more) {
            long v = strtol(argv[++i], NULL, 10);
            if (v < 1 || v > Q4_WHOLE_PREFETCH_MAX_DEPTH) return die(@"--target-whole-prefetch-depth must be 1..4");
            targetOptions.wholePrefetchDepth = (uint32_t)v;
        }
        else if (!strcmp(a, "--target-whole-prefetch-max-live") && more) {
            long v = strtol(argv[++i], NULL, 10);
            if (v < 1 || v > 4096) return die(@"--target-whole-prefetch-max-live must be 1..4096");
            targetOptions.wholePrefetchMaxLive = (uint32_t)v;
        }
        else if (!strcmp(a, "--target-whole-prefetch-bg-workers") && more) {
            long v = strtol(argv[++i], NULL, 10);
            if (v < 1 || v > 32) return die(@"--target-whole-prefetch-bg-workers must be 1..32");
            targetOptions.wholePrefetchBgWorkers = (uint32_t)v;
        }
        else if (!strcmp(a, "--target-whole-prefetch-max-rows") && more) {
            long v = strtol(argv[++i], NULL, 10);
            if (v < 1 || v > Q4_DECODER_MAX_TILE) return die(@"--target-whole-prefetch-max-rows must be 1..512 (the decoder bounds it by the transaction limit)");
            targetOptions.wholePrefetchMaxRows = (uint32_t)v;
        }
        else if (!strcmp(a, "--target-whole-prefetch-topk") && more) {
            long v = strtol(argv[++i], NULL, 10);
            if (v < 1 || v > Q4_ROUTER_K) return die(@"--target-whole-prefetch-topk must be 1..8");
            targetOptions.wholePrefetchTopK = (uint32_t)v;
        }
        else if (!strcmp(a, "--target-pressure-adapt")) targetOptions.pressureAdapt = YES;
        else if (!strcmp(a, "--target-pressure-warn-fraction") && more) {
            const double f = strtod(argv[++i], NULL);
            if (!(f > 0 && f < 1)) return die(@"--target-pressure-warn-fraction must be in (0,1)");
            targetOptions.pressureWarnFraction = (float)f; pressureSub = YES;
        }
        else if (!strcmp(a, "--target-pressure-floor-slots") && more) {
            const long n = strtol(argv[++i], NULL, 10);
            if (n < 1 || n > UINT32_MAX) return die(@"--target-pressure-floor-slots must be a positive slot count");
            targetOptions.pressureFloorSlots = (uint32_t)n; pressureSub = YES;
        }
        else if (!strcmp(a, "--target-pressure-regrow-step") && more) {
            const double f = strtod(argv[++i], NULL);
            if (!(f > 0 && f <= 1)) return die(@"--target-pressure-regrow-step must be in (0,1]");
            targetOptions.pressureRegrowStep = (float)f; pressureSub = YES;
        }
        else if (!strcmp(a, "--target-pressure-regrow-interval") && more) {
            const double s = strtod(argv[++i], NULL);
            if (!(s > 0)) return die(@"--target-pressure-regrow-interval must be positive seconds");
            targetOptions.pressureRegrowIntervalS = (float)s; pressureSub = YES;
        }
        else if (!strcmp(a, "--target-pressure-script") && more) { targetOptions.pressureScript = argv[++i]; pressureSub = YES; }
        else if (!strcmp(a, "--target-b1-hc") && more) {
            const char *mask = argv[++i];
            if (*mask < '0' || *mask > '7' || mask[1]) return die(@"--target-b1-hc requires mask 0–7");
            targetOptions.b1HCFusions = (uint32_t)(*mask-'0');
        }
        else if (!strcmp(a, "--profile-target")) profileTarget = YES;
        else if (!strcmp(a, "--profile-gpu-ranges")) profileTarget = profileGPURanges = YES;
        else if (!strcmp(a, "--profile-gpu-stages")) profileTarget = profileGPURanges = profileGPUStages = YES;
        else if (!strcmp(a, "--draft-batch-head")) draftBatchHead = YES;
        else if (!strcmp(a, "--draft-scalar-head")) draftScalarHead = YES;
        else if (!strcmp(a, "--draft-head-audit")) draftHeadAudit = YES;
        else if (!strcmp(a, "--draft-serial")) draftSerial = YES;
        else if (!strcmp(a, "--draft-no-fused-gate")) draftNoFusedGate = YES;
        else if (!strcmp(a, "--draft-no-fused-round")) draftNoFusedRound = YES;
        else if (!strcmp(a, "--draft-packed") && more) draftPacked = @(argv[++i]);
        else if (!strcmp(a, "--draft-bits") && more) {
            const char *bits = argv[++i];
            if (!strcmp(bits, "4")) draftBits = 4;
            else if (!strcmp(bits, "8")) draftBits = 8;
            else return die(@"--draft-bits must be exactly 4 or 8");
        }
        else if (!strcmp(a, "--prompts") && more) promptsArg = [NSString stringWithUTF8String:argv[++i]];
        else if (!strcmp(a, "--prompt-file") && more) promptFile = [NSString stringWithUTF8String:argv[++i]];
        else if (!strcmp(a, "--k") && more) { kArg = [NSString stringWithUTF8String:argv[++i]]; kSet = YES; }
        else if (!strcmp(a, "--eos") && more) eosArg = [NSString stringWithUTF8String:argv[++i]];
        else if (!strcmp(a, "--max-new") && more) { maxNew = strtol(argv[++i], NULL, 10); maxNewSet = YES; }
        else if (!strcmp(a, "--repeats") && more) repeats = strtol(argv[++i], NULL, 10);
        else return die([NSString stringWithFormat:@"unknown or incomplete argument %s", a]);
    }
#ifndef M1MOE_ORDERED_TIMING
    if (arm) return die(@"--arm requires a --timing build");
#endif
    if ((arm && (coldMode || trace || repeats != 1)) || (turnFile && !arm))
        return die(@"--arm uses one process, no warmup, no --trace or --cold-first-turn, and --repeats 1");
    if (explicitTileLimit) targetOptions.tileLimit = explicitTileLimit;
    if (autoBudget) {
        targetOptions.wholeExpertLRU = YES;
        targetOptions.pressureAdapt = YES;
    }
    if (targetOptions.growthTile && (!targetOptions.pressureGrow || autoBudget))
        return die(@"--target-growth-event requires --target-growth and an explicit startup budget");
    if (targetOptions.pressureGrow && !targetOptions.pressureAdapt)
        return die(@"--target-growth requires --target-pressure-adapt or auto auto");
    if (targetOptions.perLayerLRU && !targetOptions.wholeExpertLRU)
        return die(@"--target-layer-lru requires --target-whole-expert-lru");
    if (targetOptions.wholePrefetch && !targetOptions.wholeExpertLRU)
        return die(@"--target-whole-prefetch requires --target-whole-expert-lru");
    if (targetOptions.noAppLRU || targetOptions.wholeExpertLRU) {
        if (targetOptions.expertMode != Q4DecoderExpertSplitExact || targetOptions.lo2SeedFile ||
            targetOptions.mmapExperts || (targetOptions.noAppLRU && targetOptions.wholeExpertLRU))
            return die(@"Choose one of --target-no-app-lru and --target-whole-expert-lru with --target-split exact, no seed or mmap");
        targetOptions.forceExactSplit = YES; /* No causal nominations or midpoint execution in demand-only controls. */
    }
    if ((targetOptions.streamWindow || targetOptions.selectivePrefill) &&
        (targetOptions.noStreamPrefill || targetOptions.expertMode != Q4DecoderExpertSplitExact ||
         !targetOptions.wholeExpertLRU || expertTracePath))
        return die(targetOptions.selectivePrefill ?
            @"--target-selective-prefill requires exact whole-expert streaming prefill without --expert-trace" :
            @"--target-stream-window requires exact whole-expert streaming prefill without --expert-trace");
    if (expertTracePath && (!arm || !targetOptions.wholeExpertLRU || !expertTracePath.length))
        return die(@"--expert-trace PATH requires --arm and --target-whole-expert-lru");
    if (pressureSub && !targetOptions.pressureAdapt) return die(@"--target-pressure-* options need --target-pressure-adapt");
    if (targetOptions.pressureAdapt && !autoBudget && !(targetOptions.wholeExpertLRU && arm))
        return die(@"--target-pressure-adapt needs --target-whole-expert-lru and --arm");
    if (turnFile) {
        const BOOL allowedMode = (targetOptions.expertMode == Q4DecoderExpertResident ||
                                  targetOptions.expertMode == Q4DecoderExpertSplitResearchMidpoint ||
                                  targetOptions.expertMode == Q4DecoderExpertSplitExact);
        if (promptFile || ![promptsArg isEqualToString:@"all"] || (maxNewSet && maxNew != NativeReplayMaxNew) ||
            !allowedMode || targetOptions.lo2SeedFile || targetOptions.legacyMidpointGain)
            return die(@"--ordered-turns uses the pinned order, natural EOS, cap 160, and split-exact or unseeded calibrated split-research");
        if (targetOptions.heavyExact && !targetOptions.commitOnlyLo2)
            return die(@"--ordered-turns with heavy exact requires --target-commit-only-lo2 (canonical B1)");
        maxNew = NativeReplayMaxNew;
        eosArg = eosArg ?: @"248046,248044";
    } else if (arm && [promptsArg isEqualToString:@"all"]) {
        return die(@"--arm requires explicit --prompts in request order, or --ordered-turns");
    }
    if (targetOptions.legacyMidpointGain && targetOptions.expertMode != Q4DecoderExpertSplitResearchMidpoint)
        return die(@"--target-legacy-midpoint-gain requires --target-split research");
    if ((draftPacked != nil) != (draftBits != 0) || (draftPacked && !draftPacked.length))
        return die(@"--draft-packed DIR and --draft-bits 4|8 must be supplied together");
    if (maxNew < 1 || maxNew > 4096 || repeats < 1 || repeats > 100) return die(@"--max-new must be 1...4096 and --repeats 1...100");
    if ((targetOptions.lo2SeedFile && (!splitDir || !targetOptions.lo2SeedFile[0])) ||
        (targetOptions.heavyExact && targetOptions.expertMode != Q4DecoderExpertSplitResearchMidpoint))
        return die(@"--target-lo2-seed requires split mode; --target-heavy-exact requires research split");
    if (noExactEventCB && targetOptions.exactRecoveryCBLayers)
        return die(@"--target-exact-event-cb and --target-no-exact-event-cb are mutually exclusive");
    if (!noExactEventCB && !targetOptions.exactRecoveryCBLayers &&
        targetOptions.expertMode == Q4DecoderExpertSplitExact)
        targetOptions.exactRecoveryCBLayers = Q4_DECODER_LAYERS;
    if (noSpecIndirect && targetOptions.specIndirectChunkLayers)
        return die(@"--target-spec-indirect/--target-spec-indirect-chunk and --target-no-spec-indirect are mutually exclusive");
    if (!noSpecIndirect && !targetOptions.specIndirectChunkLayers &&
        !targetOptions.gateWarm && !targetOptions.gatePoll &&
        targetOptions.expertMode == Q4DecoderExpertSplitExact)
        targetOptions.specIndirectChunkLayers = Q4_DECODER_SPEC_INDIRECT_AUTO;
    if (targetOptions.specIndirectChunkLayers && targetOptions.expertMode != Q4DecoderExpertSplitExact &&
        !targetOptions.heavyExact)
        return die(@"--target-spec-indirect requires split-exact or --target-heavy-exact");
    if (targetOptions.exactRecoveryCBLayers && targetOptions.expertMode != Q4DecoderExpertSplitExact &&
        !targetOptions.heavyExact)
        return die(@"--target-exact-event-cb requires split-exact or --target-heavy-exact");
    if (targetOptions.exactRecoveryCBWidthMask && !targetOptions.exactRecoveryCBLayers)
        return die(@"--target-exact-event-width-mask requires --target-exact-event-cb");
    if (targetOptions.exactRecoveryCBLayers && !targetOptions.exactRecoveryCBWidthMask)
        targetOptions.exactRecoveryCBWidthMask = Q4_DECODER_EXACT_EVENT_WIDTH_MASK;
    if (targetOptions.commitOnlyLo2 && !splitDir)
        return die(@"--target-commit-only-lo2 requires --target-split");
    if (proofDir && (!proofDir.length || !arm || !targetOptions.commitOnlyLo2))
        return die(@"--checkpoint-proof NEW_DIR requires --arm and --target-commit-only-lo2");
    if (proofDir) profileTarget = YES;
    NSMutableArray<NSNumber *> *ks = [NSMutableArray array];
    for (NSString *p in [kArg componentsSeparatedByString:@","]) {
        long k = strtol(p.UTF8String, NULL, 10); if (k < 1 || k > Q4_SPEC_MAX_DRAFT) return die(@"--k values must be 1...7"); [ks addObject:@(k)];
    }
    NSError *err = nil;
    NSString *dir = NSBundle.mainBundle.executableURL.URLByDeletingLastPathComponent.path;
    if (arm && ks.count != 1) return die(@"--arm requires one k");
    const BOOL selfSpecMode = [arm isEqualToString:@"self-spec"] || [coldMode isEqualToString:@"self-spec"] || selfSpecFlag;
    if (selfSpecFlag && (arm || coldMode))
        return die(@"Use --arm self-spec or --cold-first-turn self-spec instead of combining --self-spec");
    if (autoBudget && selfSpecMode)
        return die(@"Self-speculation requires a fixed split budget for layer pinning");
    if (selfSpecSub && !selfSpecMode)
        return die(@"--self-spec-* options require --arm self-spec, --cold-first-turn self-spec, or --self-spec");
    if (selfSpecMode && (draftPacked || draftBatchHead || draftScalarHead || draftHeadAudit ||
                         targetOptions.commitOnlyLo2 || targetOptions.finalTailMMA ||
                         targetOptions.expertMode == Q4DecoderExpertSplitResearchMidpoint))
        return die(@"Self-speculation requires resident or split-exact mode and cannot be combined with DFlash2 draft options, --target-commit-only-lo2, or --final-tail-mma");
    const BOOL selfSpecNeedDraft = selfSpecMode && selfSpecPolicy != Q4SelfSpecPolicyPlain;
    if (selfSpecNeedDraft && targetOptions.expertMode == Q4DecoderExpertSplitExact &&
        !targetOptions.wholeExpertLRU && !targetOptions.noAppLRU) {
        targetOptions.enableSelfSpecDraft = YES;
        targetOptions.forceExactSplit = YES;
    }
    const BOOL adaptivePlain = targetOptions.commitOnlyLo2 && adaptiveK;
    const BOOL loadDraft = !selfSpecMode && ![arm isEqualToString:@"plain"] && !(adaptivePlain && (arm || coldMode));
    if (turnFile && loadDraft && (ks.firstObject.unsignedIntValue < 1 || ks.firstObject.unsignedIntValue > Q4_SPEC_MAX_DRAFT))
        return die(@"--ordered-turns spec requires --k 1..7");
    NSDictionary *cfgRoot = json_file([dir stringByAppendingPathComponent:@"config.json"], &err), *cfg = cfgRoot[@"text_config"];
    NSDictionary *prompts = turnFile ? native_replay_prompts(turnFile, &err) :
        json_file(promptFile ?: [dir stringByAppendingPathComponent:@"prompt_tokens.json"], &err);
    if (!cfg || !prompts) return die(err.localizedDescription ?: (turnFile ? @"pinned native-turns.json SHA256 mismatch" : @"missing config.json / prompt_tokens.json next to the executable"));
    NSString *promptFileSha = turnFile ? NativeTurnsSHA : promptFile ? sha256_file(promptFile) : nil;
    NSArray<NSString *> *names;
    if (turnFile) names = native_replay_names();
    else if ([promptsArg isEqualToString:@"all"]) names = [[prompts allKeys] sortedArrayUsingComparator:^NSComparisonResult(NSString *a, NSString *b) {
        NSComparisonResult c = [prompts[a][@"n_tokens"] compare:prompts[b][@"n_tokens"]]; return c ?: [a compare:b]; }];
    else {
        names = [promptsArg componentsSeparatedByString:@","];
        for (NSString *n in names) if (!prompts[n]) return die([@"unknown prompt " stringByAppendingString:n]);
    }
    if (arm) for (NSString *n in names)
        if (!timing_ids_valid(prompts[n][@"input_ids"], [cfg[@"vocab_size"] unsignedIntValue]))
            return die([@"invalid input IDs for " stringByAppendingString:n]);
    int32_t eosIds[8]; uint32_t nEos = 0;
    if (eosArg) {
        NSArray *list;
        if ([eosArg isEqualToString:@"config"]) { NSDictionary *g = json_file([dir stringByAppendingPathComponent:@"generation_config.json"], &err); list = g[@"eos_token_id"]; if (![list isKindOfClass:NSArray.class]) return die(@"generation_config.json has no eos_token_id list"); }
        else list = [eosArg componentsSeparatedByString:@","];
        for (id e in list) { if (nEos == 8) return die(@"too many stop tokens"); eosIds[nEos++] = (int32_t)[e intValue]; }
    }

    if (turnFile && (nEos != 2 || eosIds[0] != 248046 || eosIds[1] != 248044))
        return die(@"--ordered-turns requires natural stop IDs 248046,248044");
    /* identities: the draft must name the repository the pack was built from; the artifact must be the pinned file */
    NSDictionary *manifest = json_file([pack stringByAppendingPathComponent:@"manifest.json"], &err);
    NSString *tid = identity_of(manifest[@"source"]);
    if (!tid) return die(@"pack manifest.json carries no source{repo,revision,config_sha256}");
    NSString *base = loadDraft ? readme_base_model([dfDir stringByAppendingPathComponent:@"README.md"]) : manifest[@"source"][@"repo"];
    if (!base.length) return die(@"DFlash2 README.md has no front-matter base_model");
    BOOL baseMatches = [base isEqualToString:manifest[@"source"][@"repo"]];
    NSString *did = baseMatches ? tid : [NSString stringWithFormat:@"%@ (draft base_model; pack is %@)", base, tid];
    /* Native raw loading verifies the source SHA; packed loading verifies its pinned source
     * and payload digest. Do not require or fault the 790 MB BF16 file for packed runs. */
    double t0;

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    NSDictionary *budgetInfo = nil;
    if (autoBudget) {
        budgetInfo = automatic_budget(device, &targetOptions.splitMemoryBudgetBytes);
        if (!budgetInfo || !targetOptions.splitMemoryBudgetBytes)
            return die(@"Cannot determine a usable automatic memory budget; specify BUDGET_MIB explicitly");
        fprintf(stderr, "dflash2_run: automatic split budget %llu MiB from %llu MiB free + inactive, "
                        "Metal working set limit %llu MiB\n", targetOptions.splitMemoryBudgetBytes >> 20,
                [budgetInfo[@"available_bytes"] unsignedLongLongValue] >> 20,
                [budgetInfo[@"metal_limit_bytes"] unsignedLongLongValue] >> 20);
    }
    const BOOL hostDenseOK = NSProcessInfo.processInfo.physicalMemory >= 16ull << 30;
    const BOOL budgetDenseOK = !splitDir || targetOptions.splitMemoryBudgetBytes >= (8ull << 30);
    const BOOL densePrefill = densePrefillOpt >= 0 ? (densePrefillOpt != 0) : (hostDenseOK && budgetDenseOK);
    uint64_t estimatedStateBytes = 0; /* the reserve `auto` would pick for this run; 0 without a split budget */
    NSDictionary *estimatedStateTerms = @{}; /* bytes per term of that estimate */
    if (splitDir) {
        uint64_t maxPrompt = 0;
        for (NSString *n in names) {
            const uint64_t len = (uint64_t)[prompts[n][@"input_ids"] count];
            if (len > maxPrompt) maxPrompt = len;
        }
        const uint64_t cap = maxPrompt + (uint64_t)maxNew;
        const BOOL streamEligible = targetOptions.expertMode == Q4DecoderExpertSplitExact &&
                                    targetOptions.forceExactSplit && !targetOptions.noStreamPrefill && !expertTracePath;
        const BOOL runsUntapped = !loadDraft || !arm || [arm isEqualToString:@"plain"] || adaptivePlain;
        /* A cold plain run can load the draft without ever verifying. The mixed
         * harness also decodes eight warmup tokens even with --max-new 1. */
        const BOOL canDecode = maxNew > 1 || (!arm && !coldMode);
        const BOOL speculative = canDecode && (selfSpecNeedDraft ||
            (loadDraft && ![coldMode isEqualToString:@"plain"]));
        const BOOL rollback = state_needs_rollback(&targetOptions, speculative);
        state_model model;
        if (!state_model_from_config(cfg, &model)) return die(@"config.json text_config lacks a dimension the state estimate needs");
        /* A run can hold both plain and tapped chunks, one after the other: reserve the larger. */
        state_estimate estimate = {0};
        BOOL denseActive = NO;
        for (int tapped = 0; tapped < 2; ++tapped) {
            if (tapped ? !loadDraft : !runsUntapped) continue;
            const uint64_t streamM = (streamEligible && maxPrompt > targetOptions.tileLimit) ?
                MIN(maxPrompt, q4_stream_prefill_limit(tapped != 0, targetOptions.streamBase && densePrefill)) : 0;
            const BOOL dense = densePrefill && streamM >= 64;
            const state_estimate e = state_estimate_compute(model, (state_run){
                .cap = cap, .maxPrompt = maxPrompt, .streamM = streamM, .dense = dense,
                .tileLimit = targetOptions.tileLimit, .rollback = rollback, .taps = tapped != 0,
                .cpuZ = q4_decoder_stream_cpu_z_enabled(),
                .cpuRouted = targetOptions.streamBase && q4_stream_cpu_routed(device, streamM, targetOptions.wholeExpertLRU)});
            if (e.totalBytes > estimate.totalBytes) { estimate = e; denseActive = dense; }
        }
        const uint64_t autoMiB = estimate.totalBytes >> 20;
        estimatedStateBytes = estimate.totalBytes;
        NSMutableDictionary *terms = [NSMutableDictionary new];
        for (unsigned i = 0; i < estimate.count; ++i) terms[@(estimate.terms[i].name)] = @(estimate.terms[i].bytes);
        terms[@"host_allowance"] = @(estimate.hostBytes);
        terms[@"headroom"] = @(estimate.headroomBytes);
        estimatedStateTerms = terms;
        if (autoStateReserve) {
            targetOptions.splitStateReserveBytes = estimatedStateBytes;
            if (targetOptions.splitStateReserveBytes >= targetOptions.splitMemoryBudgetBytes)
                return die(@"Auto state reserve exhausts split budget");
        } else if (targetOptions.splitStateReserveBytes < estimatedStateBytes) {
            /* A fixed reserve is the caller's number: the cache keeps BUDGET - STATE, so anything the run needs
             * above STATE lands on top of the budget. Say so instead of exceeding the budget silently. */
            const uint64_t haveMiB = targetOptions.splitStateReserveBytes >> 20;
            fprintf(stderr, "dflash2_run: STATE_MIB %llu is below the %llu MiB this run is estimated to need "
                            "(%llu prompt tokens, dense prefill %s); peak footprint can exceed BUDGET_MIB by about "
                            "%llu MiB. Pass `auto` as STATE_MIB, or raise it to %llu.\n",
                    haveMiB, autoMiB, maxPrompt, denseActive ? "on" : "off", autoMiB - haveMiB, autoMiB);
        }
    }
    uint64_t baseReserve = targetOptions.splitStateReserveBytes;
    uint64_t draftReserve = 0;
    /* Prefix checkpoints are written only by speculative verify tiles; without a draft the arena is never
     * allocated, so charging it to the split budget would only shrink the expert slab. */
    if (!loadDraft && !selfSpecNeedDraft) targetOptions.prefixCommit = NO;
    if (splitDir && (loadDraft || targetOptions.commitOnlyLo2)) {
        NSString *payload = draftPacked ? [draftPacked stringByAppendingPathComponent:@"weights.bin"] :
                                          [dfDir stringByAppendingPathComponent:@"model.safetensors"];
        const uint64_t wiredWeights = dflash2_weights_metal_budget_bytes(payload.UTF8String, draftPacked ? draftBits : 0);
        const uint64_t bytes = wiredWeights ? wiredWeights + [Q4DFlash2 workingBufferBytes] : 0;
        if (!bytes || bytes >= targetOptions.splitMemoryBudgetBytes - baseReserve)
            return die(@"Draft Metal reserve plus state reserve exhausts split budget or payload is missing");
        targetOptions.splitStateReserveBytes += bytes;
        draftReserve = bytes;
    }
    id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:[dir stringByAppendingPathComponent:@"decoder.metallib"]] error:&err];
    if (!lib) return die(err.localizedDescription ?: @"Metal unavailable");
    NSMutableArray *memory = [NSMutableArray arrayWithObject:mem(device, @"start")];
    t0 = now_s();
    Class decoderClass = proofDir ? Q4CheckpointDecoder.class : Q4Decoder.class;
    Q4Decoder *dec = [[decoderClass alloc] initWithPackDirectory:pack config:cfg device:device library:lib
                                              splitDirectory:splitDir options:targetOptions error:&err];
    if (!dec) return die(err.localizedDescription);
    if (densePrefill) {
        Q4DenseAffine *dense = [[Q4DenseAffine alloc] initWithDevice:device library:lib error:&err];
        Q4DenseExperts *denseExperts = dense ? [[Q4DenseExperts alloc] initWithDevice:device library:lib error:&err] : nil;
        if (!denseExperts) return die(err.localizedDescription ?: @"dense prefill projections are unavailable");
        [dec setPrefillDense:dense experts:denseExperts];
    }
    Q4CheckpointDecoder *proof = proofDir ? (Q4CheckpointDecoder *)dec : nil;
    if (proofDir) {
        NSFileManager *fs = NSFileManager.defaultManager;
        if ([fs fileExistsAtPath:proofDir] ||
            ![fs createDirectoryAtPath:proofDir withIntermediateDirectories:NO attributes:nil error:&err])
            return die(err.localizedDescription ?: @"checkpoint proof requires a new output directory");
        proof.checkpointDirectory = proofDir;
    }
    if (targetOptions.finalTailMMA && !dec.finalTailMMAAvailable) return die(@"selected final-tail MMA is unavailable");
    if (turnFile && targetOptions.expertMode == Q4DecoderExpertSplitResearchMidpoint && !dec.usesCalibratedMidpointGain)
        return die(@"--ordered-turns research requires calibrated midpoint gains for this pack");
    q4_decoder_memory initialTargetMemory;
    [dec getMemoryFootprint:&initialTargetMemory];
    if (initialTargetMemory.heavy_rollback_bytes > baseReserve)
        return die(@"Heavy-exact rollback snapshot must fit in STATE_MIB, excluding the draft payload");
    double decS = now_s() - t0; [memory addObject:mem(device, @"after trunk load")];
    [dec setStepProfilingEnabled:profileTarget gpuRanges:profileGPURanges];
    [dec setGPUStageProfilingEnabled:profileGPUStages];
    q4_xtrace *xtrace = NULL;
    if (expertTracePath) {
        NSDictionary *traceHeader = @{@"format":@"M1XTRC01", @"arm":arm, @"k":@(loadDraft ? ks.firstObject.unsignedIntValue : 0),
            @"budget_bytes":@(targetOptions.splitMemoryBudgetBytes), @"slots":@(initialTargetMemory.split_low_slots),
            @"io_workers":@(targetOptions.splitIoWorkers), @"layers":@(Q4_DECODER_LAYERS), @"experts_per_layer":@256,
            @"router_k":@(Q4_ROUTER_K), @"whole_expert_lru":@YES, @"tile_limit":@(targetOptions.tileLimit),
            /* Prefetch inserts and promotes slots outside the demand stream, so a trace taken with it on is not a plain-LRU trace. */
            @"whole_prefetch":(@[@"off",@"lookahead",@"lookahead-remix"])[MIN(targetOptions.wholePrefetch,2u)],
            /* Pressure adaptation resizes the cache between tiles and its shrink evictions are not in the trace. */
            @"pressure_adapt":@(targetOptions.pressureAdapt)};
        NSData *headerJSON = [NSJSONSerialization dataWithJSONObject:traceHeader options:NSJSONWritingSortedKeys error:nil];
        int traceError = 0;
        xtrace = headerJSON ? q4_xtrace_open(expertTracePath.fileSystemRepresentation,
                                             [[NSString alloc] initWithData:headerJSON encoding:NSUTF8StringEncoding].UTF8String, &traceError) : NULL;
        if (!xtrace) return die([NSString stringWithFormat:@"cannot create expert trace %@ (errno %d)", expertTracePath, traceError]);
        [dec setExpertTrace:xtrace];
    }
    Q4DFlash2 *df = loadDraft ? [[(draftHeadAudit ? Q4DFlash2HeadAudit.class : Q4DFlash2.class) alloc] initWithDecoder:dec weightsDirectory:dfDir library:lib
                                      packedDirectory:draftPacked bits:draftBits batchedHead:draftBatchHead error:&err] : nil;
    if (loadDraft && !df) return die(err.localizedDescription ?: @"DFlash2 init failed");
    if (draftBatchHead + draftScalarHead > 1)
        return die(@"--draft-batch-head and --draft-scalar-head are mutually exclusive");
    if (df && draftScalarHead) df.floatMMAHead = NO; /* the pre-FP32-MMA default: one scalar head dispatch per proposal row */
    if (draftHeadAudit && (!df || arm || coldMode || draftBatchHead || draftScalarHead || !df.floatMMAHeadAvailable))
        return die(@"--draft-head-audit needs the available default FP32 MMA head in the multi-run flow, not --arm/--cold-first-turn");
    if (df) { df.concurrentDispatch = !draftSerial; df.fusedGateUp = !draftNoFusedGate; }
    double dfS = loadDraft ? now_s() - t0 : 0;
    if (loadDraft) [memory addObject:mem(device, @"after DFlash2 load")];
    Q4DFlash2Runner *runner = df ? [[Q4DFlash2Runner alloc] initWithTarget:dec draft:df targetIdentity:tid draftIdentity:did
        draftName:@"qwen4-dflash2-162f0a55" artifactSHA256:df.weightPayloadSHA256] : nil;
    if (dumpTrellis.length) {
        if (!runner) return die(@"--dump-trellis requires DFlash2 speculative run");
        FILE *fp = fopen(dumpTrellis.UTF8String, "wb");
        if (!fp) return die([NSString stringWithFormat:@"cannot create trellis dump %@", dumpTrellis]);
        fclose(fp);
        runner.trellisDumpPath = dumpTrellis;
    }
    runner.combinedRoundAppend = !draftNoFusedRound;
    Q4SelfSpecRunner *selfSpecRunner = selfSpecMode ? [[Q4SelfSpecRunner alloc] initWithTarget:dec] : nil;
    Q4SelfSpecOptions baseSelfSpecOpts = Q4SelfSpecOptionsDefault((uint32_t)maxNew);
    baseSelfSpecOpts.policy = selfSpecPolicy;
    baseSelfSpecOpts.eos = nEos ? eosIds : NULL;
    baseSelfSpecOpts.n_eos = nEos;
    baseSelfSpecOpts.k_override = kSet ? ks.firstObject.unsignedIntValue : 0;
    baseSelfSpecOpts.min_k_override = selfSpecMinK;
    baseSelfSpecOpts.adaptive_override = selfSpecAdaptive >= 0 ? selfSpecAdaptive : (adaptiveK ? 1 : -1);
    baseSelfSpecOpts.lookahead_override = selfSpecLookahead;
    baseSelfSpecOpts.trace = trace;
    q4_self_spec_plan selfSpecInitPlan = {0};
    uint32_t selfSpecInitSlots = 0;
    if (selfSpecRunner && ![selfSpecRunner resolvePlanForOptions:baseSelfSpecOpts plan:&selfSpecInitPlan slots:&selfSpecInitSlots error:&err])
        return die(err.localizedDescription ?: @"Self-spec plan resolution failed");
    Q4SpecRunner *plainRunner = (![arm isEqualToString:@"spec"] && ![arm isEqualToString:@"self-spec"]) || adaptivePlain ? [[Q4SpecRunner alloc] initWithTarget:dec draft:nil
        targetIdentity:tid draftIdentity:did draftName:@"none (plain greedy)" artifactSHA256:df.weightPayloadSHA256 ?: @DFLASH2_SOURCE_SHA256] : nil;

    NSMutableDictionary *root = [@{
        @"tool": @"phase2/tests/dflash2_decode/dflash2_run.m", @"pack": pack, @"dflash2_dir": dfDir, @"pack_id": manifest[@"pack_id"] ?: @"",
        @"target_identity":tid, @"draft_identity":df ? did : (id)NSNull.null, @"draft_base_model":df ? base : (id)NSNull.null,
        @"draft_base_matches_pack_repo":df ? @(baseMatches) : NSNull.null,
        @"dflash2_artifact_sha256":df.weightPayloadSHA256 ?: (id)NSNull.null, @"dflash2_source_sha256":@DFLASH2_SOURCE_SHA256,
        @"dflash2_pinned_revision": @DFLASH2_SOURCE_REVISION,
        @"hardware": @{@"model": sysctl_str("hw.model"), @"cpu": sysctl_str("machdep.cpu.brand_string"), @"os": NSProcessInfo.processInfo.operatingSystemVersionString,
                       @"physical_memory_bytes": @(NSProcessInfo.processInfo.physicalMemory), @"metal_device": device.name},
        @"draft_options":@{@"storage":df ? (draftPacked ? @"native-affine" : @"bf16") : @"none", @"bits":@(df ? (draftBits ?: 16) : 0),
                           @"batched_head":@(df && draftBatchHead), @"scalar_head":@(df && draftScalarHead), @"head_audit":@(df && draftHeadAudit),
                           @"float_mma_head_active":@(df && df.floatMMAHead && df.floatMMAHeadAvailable), @"float_mma_head_available":@(df && df.floatMMAHeadAvailable),
                           @"concurrent_dispatch":@(df.concurrentDispatch), @"fused_gate_up":@(df.fusedGateUp),
                           @"fused_round":@(df && runner.combinedRoundAppend), @"payload_bytes":@(df.weightPayloadBytes),
                           @"payload_sha256":df.weightPayloadSHA256 ?: (id)NSNull.null, @"budget_reserved_bytes":@(draftReserve),
                           @"wired_weight_bytes":@(df ? df.wiredWeightBytes : 0),
                           @"metal_allocated_bytes":@(df ? df.metalAllocatedBytes : 0)},
        @"options": @{@"prompts": names, @"prompt_file": turnFile ? @"pinned native-turns.json" :
                           (promptFile ? [NSString stringWithFormat:@"%@ (sha256 %@)", promptFile, promptFileSha] : @"prompt_tokens.json next to the executable"),
                      @"prompt_file_sha256":promptFileSha ?: (id)NSNull.null, @"k": arm && !loadDraft ? @[@0] : ks,
                      @"max_new": @(maxNew), @"repeats": @(repeats), @"eos": eosArg ?: @"none (fixed-count, no logits mask)",
                      @"stop_ids": u32_array((const uint32_t *)eosIds,nEos), @"trace": @(trace)},
        @"target_options":@{@"batched_affine":@(targetOptions.batchedAffine), @"dense_mma":@(targetOptions.denseMMA),
                            @"batched_moe":@(targetOptions.batchedMoE),
                            @"deferred_engram":@(targetOptions.deferredEngram),
                            @"prefix_commit":@(targetOptions.prefixCommit), @"b1_affine":@(targetOptions.b1Affine),
                            @"b1_hc_fusions":@(targetOptions.b1HCFusions),
                            @"final_tail_mma":@(targetOptions.finalTailMMA), @"final_tail_mma_available":@(dec.finalTailMMAAvailable),
                            @"legacy_midpoint_gain":@(targetOptions.legacyMidpointGain),
                            @"exact_recovery_cb_layers":@(targetOptions.exactRecoveryCBLayers),
                            @"exact_recovery_cb_width_mask":@(targetOptions.exactRecoveryCBWidthMask),
                            @"spec_indirect_chunk_layers":(targetOptions.specIndirectChunkLayers == Q4_DECODER_SPEC_INDIRECT_AUTO ? @"auto" : @(targetOptions.specIndirectChunkLayers)),
                            @"midpoint_gain_mode":dec.usesCalibratedMidpointGain ? @"calibrated" :
                                (targetOptions.expertMode == Q4DecoderExpertSplitResearchMidpoint ? @"unity" : @"not_applicable"),
                            @"step_profile":@(profileTarget), @"expert_mode":(targetOptions.mmapExperts ? @"resident-mmap" : expertMode), @"mmap_experts":@(targetOptions.mmapExperts), @"allow_os_cache":@(targetOptions.allowOSCache),
                            @"no_app_lru":@(targetOptions.noAppLRU), @"whole_expert_lru":@(targetOptions.wholeExpertLRU),
                            @"per_layer_lru":@(targetOptions.perLayerLRU),
                            @"whole_prefetch_mode":(@[@"off",@"lookahead",@"lookahead-remix"])[MIN(targetOptions.wholePrefetch,2u)],
                            @"pressure_adapt":@(targetOptions.pressureAdapt),
                            @"stream_base":@(targetOptions.streamBase),
                            @"selective_prefill":@(targetOptions.selectivePrefill),
                            @"growth":targetOptions.pressureGrow ? (targetOptions.backgroundGrowth ? @"background" : @"sync") : @"off",
                            @"growth_tile":@(targetOptions.growthTile), @"growth_slots":@(targetOptions.growthSlots),
                            @"pressure_warn_fraction":@(targetOptions.pressureWarnFraction),
                            @"pressure_floor_slots":@(targetOptions.pressureFloorSlots),
                            @"pressure_regrow_step":@(targetOptions.pressureRegrowStep),
                            @"pressure_regrow_interval_s":@(targetOptions.pressureRegrowIntervalS),
                            @"pressure_script":targetOptions.pressureScript ? @(targetOptions.pressureScript) : (id)NSNull.null,
                            @"force_exact_split":@(targetOptions.forceExactSplit),
                            @"stream_prefill":@(!targetOptions.noStreamPrefill), @"stream_window":@(targetOptions.streamWindow ?: 1u),
                            @"dense_prefill":@(densePrefill),
                            @"auto_state_reserve":@(autoStateReserve), @"estimated_state_bytes":@(estimatedStateBytes),
                            @"estimated_state_terms":estimatedStateTerms,
                            @"budget_bytes":@(targetOptions.splitMemoryBudgetBytes), @"base_state_bytes":@(baseReserve),
                            @"state_plus_draft_payload_bytes":@(targetOptions.splitStateReserveBytes)},
        @"load_s": @{@"trunk": @(decS), @"dflash2": @(dfS)}, @"memory": memory,
        @"clock": @"CLOCK_UPTIME_RAW wall per generation; plain = single-token appends on the same decoder (tap capture off); DFlash2 shares the decoder queue/embedding/lm_head and reads committed target taps",
        @"complete": @NO,
    } mutableCopy];
    NSMutableArray *runs = [NSMutableArray array], *warm = [NSMutableArray array];
    if (budgetInfo) root[@"automatic_budget"] = budgetInfo;
    root[@"runs"] = runs; root[@"warmup"] = warm;
    if (selfSpecMode) root[@"self_spec_plan"] = self_spec_plan_dict(&selfSpecInitPlan, baseSelfSpecOpts.policy, selfSpecInitSlots);
    if (adaptiveK || targetOptions.commitOnlyLo2) {
        const BOOL requestedSpec = ![arm isEqualToString:@"plain"] && ![coldMode isEqualToString:@"plain"];
        const BOOL runsSpec = requestedSpec && !adaptivePlain;
        root[@"sprint3d"] = @{@"adaptive_k":@(adaptiveK && requestedSpec),
            @"adaptive_plain":@(adaptivePlain && requestedSpec),
            @"commit_only_lo2":@(targetOptions.commitOnlyLo2),
            @"target_decode":runsSpec && !targetOptions.commitOnlyLo2 ? @"batched verify" : @"canonical B1 append"};
    }
    if (arm || coldMode || autoBudget || targetOptions.lo2SeedFile || targetOptions.heavyExact) {
        q4_decoder_seed_startup seed;
        const BOOL seeded = [dec getLo2SeedStartup:&seed];
        root[@"target_startup"] = @{@"low_slot_capacity":@(initialTargetMemory.split_low_slots),
            @"high_buffer_bytes":@(initialTargetMemory.split_high_bytes), @"low_buffer_bytes":@(initialTargetMemory.split_low_bytes),
            @"charged_bytes":@(initialTargetMemory.split_cache_charged_bytes),
            @"seeded":@(seeded), @"lo2_seed_ranked_keys":@(seed.ranked_keys), @"lo2_seed_slots_filled":@(seed.slots_filled),
            @"lo2_seed_pread_calls":@(seed.pread_calls), @"lo2_seed_pread_bytes":@(seed.pread_bytes),
            @"lo2_seed_wall_ns":@(seed.wall_ns), @"heavy_exact":@(targetOptions.heavyExact),
            @"heavy_exact_min_misses_per_token_layer":@3, @"heavy_rollback_bytes":@(initialTargetMemory.heavy_rollback_bytes)};
    }
    if (arm) {
        root[@"arm"] = @{@"mode":arm, @"pid":@(getpid()), @"processes":@1, @"warmup_runs":@0,
            @"ordered_replay":@(turnFile != nil),
            @"max_decode_batch":@(selfSpecMode ? (selfSpecInitPlan.regime == Q4SelfSpecRegimePlain ? 1 : 1 + selfSpecInitPlan.max_k)
                                               : (loadDraft && !targetOptions.commitOnlyLo2 ? 1 + ks.firstObject.unsignedIntValue : 1)),
            @"sequence":@"fresh target sequence each request; DFlash2 resets context; no cross-request prompt prefix or KV reuse",
            @"cache":targetOptions.noAppLRU ? @"resident hi2; lo2 retained only in flight; OS file cache not purged" :
                     targetOptions.wholeExpertLRU ? @"one process across requests; whole hi2+lo2 expert LRU retained; OS file cache not purged" :
                     @"one process across requests; exact slot budget shared by plain/spec; expert low-plane cache retained; OS file cache not purged"};
        root[@"clock"] = @"CLOCK_UPTIME_RAW: generation entry to first native ready ID and to return; plain/causal B1 after each output write, DFlash2 first ID after prefill/context ingest, batched verify cohorts after successful resolve and copy. No IPC, tokenization, SSE, metric reduction, or receipt I/O.";
        if (proof) {
            root[@"checkpoint_proof"] = @{@"diagnostic_only":@YES, @"format":@"FP32 little endian logits + complete MRU-first u32le keys",
                @"checkpoints":@"prompt end, next 16 appends, then every 32 appends"};
            root[@"clock"] = @"diagnostic only; logits capture and cache drains are not timing evidence";
        }
        const Q4SpecOptions o = {.k=ks.firstObject.unsignedIntValue, .max_new=(uint32_t)maxNew,
            .eos=nEos ? eosIds : NULL, .n_eos=nEos,
            .adaptiveK=adaptiveK, .causalTarget=targetOptions.commitOnlyLo2};
        [dec resetPressureClock];
        for (NSString *name in names) @autoreleasepool {
            NSDictionary *entry = prompts[name];
            NSArray *inputIDs = entry[@"input_ids"];
            runner.trellisPromptIndex = (uint32_t)runs.count;
            const q4_xtrace_stats traceBefore = q4_xtrace_get_stats(xtrace);
            if (xtrace) q4_xtrace_turn(xtrace, (uint32_t)runs.count, (uint32_t)inputIDs.count);
            proof.checkpointTurn = runs.count;
            NSDictionary *record = arm_turn(arm,name,inputIDs,o,baseSelfSpecOpts,profileTarget,proof == nil,dec,plainRunner,runner,selfSpecRunner,&err);
            if (!record) {
                root[@"error"] = [NSString stringWithFormat:@"%@: %@", name, err.localizedDescription ?: @"generation failed"];
                root[@"exit_code"] = @1;
                trace_finish(root, dec, xtrace, expertTracePath);
                if (!write_json(root,outPath)) return die(@"cannot write incomplete artifact");
                return die(root[@"error"]);
            }
            NSMutableDictionary *indexed = [record mutableCopy];
            if (proof) {
                indexed[@"checkpoint_rows"] = proof.checkpointRows;
                [indexed removeObjectForKey:@"turn_wall_s"];
                [indexed removeObjectForKey:@"first_token_ready_s"];
                indexed[@"finish_reason"] = [indexed[@"stats"][@"stop"] intValue] == SD_STOP_EOS ? @"stop" : @"length";
            }
            indexed[@"input_ids"] = inputIDs;
            indexed[@"turn"] = @(runs.count);
            indexed[@"prompt_cached_tokens"] = @0;
            indexed[@"expert_cache_state"] = targetOptions.noAppLRU ? @"no persistent low-plane reuse" :
                (runs.count ? @"same-process retained" : @"first request, no conditioning");
            if (entry[@"domain"]) indexed[@"domain"] = entry[@"domain"];
            if (xtrace) {
                indexed[@"expert_trace"] = trace_counts(q4_xtrace_get_stats(xtrace), traceBefore);
                trace_progress(root, xtrace, expertTracePath);
            }
            [runs addObject:indexed];
            [memory addObject:mem(device, [@"after turn " stringByAppendingString:name])];
            if (targetOptions.pressureAdapt) root[@"pressure"] = [dec pressureReport];
            if (!write_json(root,outPath)) return die(@"cannot write partial artifact");
        }
        if (targetOptions.pressureAdapt) { [dec flushPressure]; root[@"pressure"] = [dec pressureReport]; }
        KernelIOSnap kf = snap_kernel_io();
        if (kf.ok) {
            root[@"process_kernel_io"] = @{
                @"diskio_bytesread_total": @(kf.ri.ri_diskio_bytesread),
                @"diskio_byteswritten_total": @(kf.ri.ri_diskio_byteswritten),
                @"pageins_total": @(kf.ri.ri_pageins),
                @"majflt_total": @((uint64_t)kf.ru.ru_majflt),
                @"minflt_total": @((uint64_t)kf.ru.ru_minflt),
                @"phys_footprint_mib": @((double)kf.ri.ri_phys_footprint / 1048576.0),
                @"max_phys_footprint_mib": @((double)kf.ri.ri_lifetime_max_phys_footprint / 1048576.0),
            };
        }
        trace_finish(root, dec, xtrace, expertTracePath);
        root[@"complete"] = @YES; root[@"exit_code"] = @0;
        if (!write_json(root,outPath)) return die(@"cannot write artifact");
        fprintf(stderr,"dflash2_run: wrote %s (%lu %s turns, one process, no warmup)\n",
                outPath.UTF8String,(unsigned long)runs.count,arm.UTF8String);
        return 0;
    }
    if (coldMode) {
        root[@"cold_first_turn"] = @{@"mode":coldMode, @"prior_prompt_count":@0, @"warmup_runs":@0,
                                     @"cache_scope":@"fresh decoder/process; OS file cache not reset"};
        NSString *name = names.firstObject;
        NSArray *ids = prompts[name][@"input_ids"];
        if (![ids isKindOfClass:NSArray.class] || !ids.count || ids.count > 4096) return die(@"cold prompt must have 1...4096 input IDs");
        Q4SpecOptions o = {.k = ks.firstObject.unsignedIntValue, .max_new = (uint32_t)maxNew,
                          .eos = nEos ? eosIds : NULL, .n_eos = nEos, .trace = trace,
                          .adaptiveK=adaptiveK, .causalTarget=targetOptions.commitOnlyLo2};
        NSDictionary *record = arm_turn(coldMode,name,ids,o,baseSelfSpecOpts,YES,NO,dec,plainRunner,runner,selfSpecRunner,&err);
        [memory addObject:mem(device, @"after cold first turn")];
        if (record) [runs addObject:record];
        else root[@"error"] = err.localizedDescription ?: @"cold first turn failed";
        if (autoBudget) { [dec flushPressure]; root[@"pressure"] = [dec pressureReport]; }
        root[@"complete"] = @(record != nil);
        root[@"exit_code"] = @(record ? 0 : 1);
        if (!write_json(root,outPath)) return die(@"cannot write artifact");
        if (!record) return die(root[@"error"]);
        fprintf(stderr,"dflash2_run: wrote %s (one cold %s first turn; no warmup)\n",outPath.UTF8String,coldMode.UTF8String);
        return 0;
    }

    /* fresh-process warmup on the shortest selected prompt: compiles/caches pipelines for the plain and the speculative path; not measured */
    NSString *wname = names[0];
    for (NSString *n in names) if ([prompts[n][@"n_tokens"] intValue] < [prompts[wname][@"n_tokens"] intValue]) wname = n;
    NSArray *wids = prompts[wname][@"input_ids"];
    uint32_t wp[4096]; if (wids.count > 4096) return die(@"warmup prompt too long");
    for (NSUInteger i = 0; i < wids.count; ++i) wp[i] = [wids[i] unsignedIntValue];
    uint32_t wo[16]; Q4SpecStats ws; Q4DFlash2Stats wd; Q4SelfSpecStats wss;
    Q4SpecOptions wopt = {.k = (uint32_t)[ks.lastObject unsignedIntValue], .max_new = 8,
        .adaptiveK=adaptiveK, .causalTarget=targetOptions.commitOnlyLo2};
    Q4SelfSpecOptions wsopt = baseSelfSpecOpts; wsopt.max_new = 8; wsopt.eos = NULL; wsopt.n_eos = 0; wsopt.trace = NO;
    for (int pass = 0; pass < 2; ++pass) {
        BOOL ok = pass == 0 ? [plainRunner generatePlain:wp count:(uint32_t)wids.count options:wopt output:wo stats:&ws error:&err]
                : selfSpecMode ? [selfSpecRunner generate:wp count:(uint32_t)wids.count options:wsopt output:wo stats:&wss error:&err]
                               : [runner generate:wp count:(uint32_t)wids.count options:wopt output:wo stats:&wd error:&err];
        if (!ok) { root[@"error"] = [NSString stringWithFormat:@"warmup %s failed: %@", pass ? (selfSpecMode ? "self-spec" : "spec") : "plain", err.localizedDescription]; write_json(root, outPath); return die(root[@"error"]); }
        [warm addObject:@{@"mode": pass ? (selfSpecMode ? @"self-spec" : @"spec") : @"plain", @"prompt": wname,
                          @"stats": pass ? (selfSpecMode ? self_spec_stats_dict(&wss, wsopt.policy) : stats_dict(&wd)) : plain_stats_dict(&ws),
                          @"memory": mem(device, @"warmup")}];
    }

    int exitCode = 0;
    uint32_t *plain = calloc(maxNew + 8, sizeof *plain), *spec = calloc(maxNew + 8, sizeof *spec), *plain0 = calloc(maxNew + 8, sizeof *plain0);
    for (NSString *name in names) {
        NSArray *ids = prompts[name][@"input_ids"]; NSUInteger count = ids.count;
        uint32_t *p = malloc(count * sizeof *p); for (NSUInteger i = 0; i < count; ++i) p[i] = [ids[i] unsignedIntValue];
        uint64_t plain0N = 0; NSMutableDictionary<NSNumber *, NSMutableDictionary *> *firstSpec = [NSMutableDictionary dictionary];
        for (long r = 0; r < repeats; ++r) {
            Q4SpecOptions o = {.k = 1, .max_new = (uint32_t)maxNew, .eos = nEos ? eosIds : NULL, .n_eos = nEos, .trace = trace,
                .adaptiveK=adaptiveK, .causalTarget=targetOptions.commitOnlyLo2};
            Q4SpecStats ps; double load[1] = {0}; getloadavg(load, 1);
            if (profileTarget) [dec clearStepProfile];
            if (![plainRunner generatePlain:p count:(uint32_t)count options:o output:plain stats:&ps error:&err]) {
                root[@"error"] = [NSString stringWithFormat:@"%@ plain r%ld: %@", name, r, err.localizedDescription]; write_json(root, outPath); return die(root[@"error"]);
            }
            BOOL repeatable = YES;
            if (r == 0) { memcpy(plain0, plain, ps.n_tokens * sizeof *plain); plain0N = ps.n_tokens; }
            else repeatable = first_divergence(plain, ps.n_tokens, plain0, plain0N) < 0;
            if (!repeatable) { exitCode = 3; fprintf(stderr, "dflash2_run: %s plain greedy NOT repeatable on repeat %ld\n", name.UTF8String, r); }
            [runs addObject:@{@"prompt": name, @"prompt_tokens": @(count), @"repeat": @(r), @"mode": @"plain", @"k": @0, @"loadavg1": @(load[0]),
                              @"target_profile":target_profile(dec,profileTarget),
                              @"prefill_target_profile":target_prefill_profile(dec,profileTarget),
                              @"decode_target_profile":target_decode_profile(dec,profileTarget),
                              @"stats": plain_stats_dict(&ps), @"tokens": u32_array(plain, ps.n_tokens), @"plain_repeatable": @(repeatable)}];
            fprintf(stderr, "[%s r%ld] plain  n=%llu decode_s=%.3f prefill_s=%.3f load=%.2f\n", name.UTF8String, r, ps.n_tokens, ps.decode_s, ps.prefill_s, load[0]);
            if (selfSpecMode) {
                Q4SelfSpecOptions sso = baseSelfSpecOpts;
                Q4SelfSpecStats sss; getloadavg(load, 1);
                if (profileTarget) [dec clearStepProfile];
                if (![selfSpecRunner generate:p count:(uint32_t)count options:sso output:spec stats:&sss error:&err]) {
                    root[@"error"] = [NSString stringWithFormat:@"%@ self-spec r%ld: %@", name, r, err.localizedDescription]; write_json(root, outPath);
                    return die(root[@"error"]);
                }
                int64_t div = first_divergence(spec, sss.n_tokens, plain, ps.n_tokens);
                NSMutableDictionary *rec = [@{@"prompt": name, @"prompt_tokens": @(count), @"repeat": @(r), @"mode": @"self-spec",
                    @"k": @(sss.plan.max_k), @"loadavg1": @(load[0]),
                    @"self_spec_plan": self_spec_plan_dict(&sss.plan, sso.policy, sss.split_low_slots),
                    @"stats": self_spec_stats_dict(&sss, sso.policy), @"tokens": u32_array(spec, sss.n_tokens),
                    @"identical_to_plain": @(div < 0), @"first_divergence": @(div)} mutableCopy];
                if (profileTarget) {
                    rec[@"target_profile"] = target_profile(dec,YES);
                    rec[@"prefill_target_profile"] = target_prefill_profile(dec,YES);
                    rec[@"decode_target_profile"] = target_decode_profile(dec,YES);
                }
                if (div >= 0) {
                    exitCode = 3;
                    rec[@"divergence"] = @{@"index": @(div), @"spec": div < (int64_t)sss.n_tokens ? @(spec[div]) : [NSNull null], @"plain": div < (int64_t)ps.n_tokens ? @(plain[div]) : [NSNull null]};
                    fprintf(stderr, "[%s r%ld] self-spec SEQUENCE DIFFERS from plain greedy at token %lld (spec %llu tokens, plain %llu)\n", name.UTF8String, r, div, sss.n_tokens, ps.n_tokens);
                }
                if (trace) rec[@"rounds_trace"] = [selfSpecRunner.roundTrace copy];
                [runs addObject:rec];
                fprintf(stderr, "[%s r%ld] self-spec(%s) n=%llu rounds=%llu matched=%llu/%llu decode_s=%.3f identical=%s\n",
                        name.UTF8String, r, q4_self_spec_regime_name(sss.plan.regime), sss.n_tokens, sss.rounds, sss.matched, sss.drafted, sss.decode_s, div < 0 ? "YES" : "NO");
            } else for (NSNumber *kn in ks) {
                o.k = kn.unsignedIntValue; Q4DFlash2Stats ss; getloadavg(load, 1);
                const uint64_t headsBefore = df.batchedHeadDispatches, packedBefore = df.packedProjectionDispatches;
                const uint64_t floatBefore = df.floatMMAHeadDispatches;
                const uint64_t tiledBefore = df.batchedPackedProjectionDispatches, fusedBefore = df.fusedGateUpSiluDispatches;
                const double gpuBefore = df.totalProposeGPUSeconds;
                const uint64_t timedBefore = df.timedProposeCommandBuffers;
                if (profileTarget) [dec clearStepProfile];
                if (![runner generate:p count:(uint32_t)count options:o output:spec stats:&ss error:&err]) {
                    root[@"error"] = [NSString stringWithFormat:@"%@ spec k=%u r%ld: %@", name, o.k, r, err.localizedDescription]; write_json(root, outPath);
                    return die(root[@"error"]);
                }
                int64_t div = first_divergence(spec, ss.n_tokens, plain, ps.n_tokens);
                NSMutableDictionary *rec = [@{@"prompt": name, @"prompt_tokens": @(count), @"repeat": @(r), @"mode": @"spec", @"k": kn, @"loadavg1": @(load[0]),
                    @"stats": stats_dict(&ss), @"tokens": u32_array(spec, ss.n_tokens), @"identical_to_plain": @(div < 0), @"first_divergence": @(div)} mutableCopy];
                rec[@"draft_dispatches"] = @{@"batched_head":@(df.batchedHeadDispatches-headsBefore),
                                               @"float_mma_head":@(df.floatMMAHeadDispatches-floatBefore),
                                               @"packed_projections":@(df.packedProjectionDispatches-packedBefore),
                                               @"tiled_packed_projections":@(df.batchedPackedProjectionDispatches-tiledBefore),
                                               @"fused_gate_up_silu":@(df.fusedGateUpSiluDispatches-fusedBefore),
                                               @"last_pass_dispatches":@(df.lastPassDispatches), @"last_pass_levels":@(df.lastPassLevels)};
                const uint64_t timed = df.timedProposeCommandBuffers - timedBefore;
                rec[@"draft_gpu"] = @{@"sampled_s":@(df.totalProposeGPUSeconds - gpuBefore),
                                      @"sampled_calls":@(timed), @"all_calls_timed":@(ss.propose_calls && timed == ss.propose_calls)};
                if (profileTarget) {
                    rec[@"target_profile"] = target_profile(dec,YES);
                    rec[@"prefill_target_profile"] = target_prefill_profile(dec,YES);
                    rec[@"decode_target_profile"] = target_decode_profile(dec,YES);
                }
                if (div >= 0) {
                    exitCode = 3;
                    rec[@"divergence"] = @{@"index": @(div), @"spec": div < (int64_t)ss.n_tokens ? @(spec[div]) : [NSNull null], @"plain": div < (int64_t)ps.n_tokens ? @(plain[div]) : [NSNull null]};
                    fprintf(stderr, "[%s r%ld] k=%u SEQUENCE DIFFERS from plain greedy at token %lld (spec %lld tokens, plain %llu)\n", name.UTF8String, r, o.k, div, (long long)ss.n_tokens, ps.n_tokens);
                }
                if (trace) { NSMutableArray *tr = [NSMutableArray array]; for (NSDictionary *x in runner.roundTrace) [tr addObject:x]; rec[@"rounds_trace"] = tr; }
                /* counters are deterministic: a repeat that changes them is flagged */
                NSDictionary *sd = rec[@"stats"]; NSMutableDictionary *base0 = firstSpec[kn];
                if (!base0) firstSpec[kn] = [@{@"rounds": sd[@"rounds"], @"matched": sd[@"matched"], @"hist": sd[@"matched_hist"]} mutableCopy];
                else if (![base0[@"rounds"] isEqual:sd[@"rounds"]] || ![base0[@"matched"] isEqual:sd[@"matched"]] || ![base0[@"hist"] isEqual:sd[@"matched_hist"]]) {
                    rec[@"counters_changed_vs_repeat0"] = @YES; exitCode = 3; fprintf(stderr, "[%s r%ld] k=%u acceptance counters differ from repeat 0\n", name.UTF8String, r, o.k);
                }
                [runs addObject:rec];
                fprintf(stderr, "[%s r%ld] k=%u %s rounds=%llu drafted=%llu matched=%llu hist=%s replay=%llu ctx_start=%u decode_s=%.3f (plain %.3f)\n", name.UTF8String, r, o.k,
                        div < 0 ? "identical" : "DIFFERS", ss.rounds, ss.drafted, ss.matched, [[hist_array(ss.matched_hist) componentsJoinedByString:@","] UTF8String],
                        ss.target_replay_rounds, ss.context_start, ss.decode_s, ps.decode_s);
            }
        }
        free(p);
        [memory addObject:mem(device, [@"after prompt " stringByAppendingString:name])];
        if (draftHeadAudit && df) root[@"draft_head_audit"] = [(Q4DFlash2HeadAudit *)df summary];
        write_json(root, outPath);
    }
    if (autoBudget) { [dec flushPressure]; root[@"pressure"] = [dec pressureReport]; }

    /* per-k totals over every selected prompt (repeat 0 counters; wall = sum over prompts of the per-prompt median across repeats) */
    NSMutableDictionary *summary = [NSMutableDictionary dictionary];
    NSArray<NSNumber *> *summaryKs = selfSpecMode ? @[@(selfSpecInitPlan.max_k)] : ks;
    for (NSNumber *kn in summaryKs) {
        uint64_t rounds = 0, drafted = 0, matched = 0, emitted = 0, replay = 0, tokens = 0, ident = 0, runsN = 0; uint64_t hist[Q4_SPEC_MAX_DRAFT + 1] = {0};
        double specWall = 0, plainWall = 0;
        for (NSString *name in names) {
            NSMutableArray *sw = [NSMutableArray array], *pw = [NSMutableArray array];
            for (NSDictionary *x in runs) {
                if (![x[@"prompt"] isEqual:name]) continue;
                if ([x[@"mode"] isEqual:@"plain"]) [pw addObject:x[@"stats"][@"decode_s"]];
                else if ([x[@"k"] isEqual:kn]) {
                    [sw addObject:x[@"stats"][@"decode_s"]]; runsN++; ident += [x[@"identical_to_plain"] boolValue];
                    if ([x[@"repeat"] intValue] == 0) {
                        NSDictionary *s = x[@"stats"]; rounds += [s[@"rounds"] unsignedLongLongValue]; drafted += [s[@"drafted"] unsignedLongLongValue];
                        matched += [s[@"matched"] unsignedLongLongValue]; emitted += [s[@"emitted"] unsignedLongLongValue];
                        replay += [s[@"target_replay_rounds"] unsignedLongLongValue]; tokens += [s[@"n_tokens"] unsignedLongLongValue];
                        for (int h = 0; h <= Q4_SPEC_MAX_DRAFT; ++h) hist[h] += [s[@"matched_hist"][h] unsignedLongLongValue];
                    }
                }
            }
            specWall += median(sw); plainWall += median(pw);
        }
        BOOL eligible = repeats >= 3;
        summary[[kn stringValue]] = @{@"runs": @(runsN), @"identical_to_plain_runs": @(ident), @"rounds": @(rounds), @"drafted": @(drafted), @"matched": @(matched), @"emitted": @(emitted),
            @"accept_rate": drafted ? @((double)matched / (double)drafted) : [NSNull null], @"matched_hist": hist_array(hist), @"target_replay_rounds": @(replay), @"generated_tokens": @(tokens),
            @"tokens_per_verify_pass": rounds ? @((double)emitted / (double)rounds) : [NSNull null],
            @"spec_decode_s_sum_of_medians": @(specWall), @"plain_decode_s_sum_of_medians": @(plainWall),
            @"decode_wall_ratio_plain_over_spec": eligible && specWall > 0 ? @(plainWall / specWall) : [NSNull null],
            @"speed_claim_note": eligible ? @"median of >=3 repeats on a possibly shared machine: check loadavg1 per run before quoting" : @"fewer than 3 repeats: not a speed claim"};
    }
    if (draftHeadAudit && df) root[@"draft_head_audit"] = [(Q4DFlash2HeadAudit *)df summary];
    root[@"summary_by_k"] = summary; root[@"complete"] = @YES; root[@"exit_code"] = @(exitCode);
    [memory addObject:mem(device, @"end")];
    if (!write_json(root, outPath)) return die(@"cannot write artifact");
    fprintf(stderr, "dflash2_run: wrote %s (%lu runs), %s\n", outPath.UTF8String, (unsigned long)runs.count, exitCode ? "FAILURES RECORDED" : "all speculative sequences identical to plain greedy");
    free(plain); free(spec); free(plain0);
    return exitCode;
} }
