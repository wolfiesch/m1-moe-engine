#import "../../../src/runtime/decoder.h"
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void need(BOOL pass, NSString *reason) {
    if (pass) return;
    fprintf(stderr,"decode-step: %s\n",reason.UTF8String);
    exit(EXIT_FAILURE);
}
static uint64_t number(const char *s, uint64_t max) {
    char *end = NULL;
    errno = 0;
    uint64_t x = strtoull(s,&end,10);
    need(s[0]>='0' && s[0]<='9' && !errno && end && !*end && x<=max,@"Invalid unsigned number");
    return x;
}
static NSString *text(const char *s) { return [NSString stringWithUTF8String:s]; }
static id read_json(NSString *path) {
    NSError *err = nil;
    NSData *data = [NSData dataWithContentsOfFile:path options:0 error:&err];
    id doc = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:&err] : nil;
    need(doc!=nil,err.localizedDescription ?: @"Could not read JSON");
    return doc;
}
static void emit(NSDictionary *record) {
    NSError *err = nil;
    NSData *data = [NSJSONSerialization dataWithJSONObject:record options:NSJSONWritingSortedKeys error:&err];
    need(data!=nil,err.localizedDescription);
    need(fwrite(data.bytes,1,data.length,stdout)==data.length && fputc('\n',stdout)!=EOF && !fflush(stdout),@"Writing receipt");
}
static NSString *sha256(NSData *raw) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    need(raw.length<=UINT32_MAX,@"Oversize receipt payload");
    CC_SHA256(raw.bytes,(CC_LONG)raw.length,digest);
    NSMutableString *hex = [NSMutableString stringWithCapacity:2*sizeof digest];
    for (unsigned i=0; i<sizeof digest; ++i) [hex appendFormat:@"%02x",digest[i]];
    return hex;
}
static NSArray *u64s(const uint64_t *v, unsigned n) {
    NSMutableArray *a = [NSMutableArray arrayWithCapacity:n];
    for (unsigned i=0; i<n; ++i) [a addObject:@(v[i])];
    return a;
}
static NSDictionary *profile(const q4_decoder_profile *p) {
    NSMutableDictionary *hist = [NSMutableDictionary dictionary];
    for (unsigned i=1; i<=Q4_DECODER_MAX_TILE; ++i)
        if (p->tile_rows[i]) hist[[NSString stringWithFormat:@"%u",i]] = @(p->tile_rows[i]);
    return @{
        @"physical_tile_histogram":hist, @"tiles":@(p->tiles), @"host_wall_ns":@(p->host_wall_ns),
        @"cpu_encode_ns":@(p->cpu_encode_ns), @"cpu_ple_join_ns":@(p->ple_join_ns),
        @"cpu_low_io_join_ns":@(p->cache_join_ns), @"gpu_done_host_wait_ns":@(p->gpu_host_wait_ns),
        @"deferred_buffers":@(p->deferred_buffers), @"deferred_submit_delay_ns":@(p->deferred_submit_delay_ns),
        @"b1_affine_dispatches":@(p->b1_affine_dispatches),
        @"b1_hc_fusion_dispatches":u64s(p->b1_hc_fusion_dispatches, HC_B1_FUSION_COUNT),
        @"b1_hc_heavy_replay_dispatches":u64s(p->b1_hc_heavy_replay_dispatches, HC_B1_FUSION_COUNT),
        @"b1_affine_head_range_dispatches":@(p->b1_affine_head_range_dispatches),
        @"gpu_elapsed_ns":@(p->gpu_elapsed_ns), @"gpu_timestamped_buffers":@(p->gpu_timestamped_buffers),
        @"command_buffers":@(p->command_buffers), @"gpu_done_host_waits":@(p->gpu_host_waits),
        @"fast_split_tiles":@(p->fast_split_tiles), @"split_replays":@(p->split_replays),
        @"rollback_buffers":@(p->rollback_buffers), @"exact_recovery_buffers":@(p->exact_recovery_buffers),
        @"exact_refill_pread_calls":@(p->exact_pread_calls), @"exact_refill_pread_bytes":@(p->exact_pread_bytes),
        @"rank_routes":u64s(p->split_rank_routes,Q4_ROUTER_K), @"rank_misses":u64s(p->split_rank_misses,Q4_ROUTER_K),
        @"rank_midpoints":u64s(p->split_rank_midpoints,Q4_ROUTER_K), @"gpu_ranges_available":@(p->gpu_ranges_available),
        @"gpu_range_ticks_ingress_layer0_to39_ple_head":u64s(p->gpu_range_ticks,Q4_DECODE_RANGES),
        @"gpu_range_samples":u64s(p->gpu_range_samples,Q4_DECODE_RANGES),
    };
}
static NSDictionary *memory(Q4Decoder *d) {
    q4_decoder_memory m;
    need([d getMemoryFootprint:&m],@"Memory footprint sample");
    return @{@"metal_allocated_bytes":@(m.metal_allocated_bytes),
             @"process_phys_footprint_available":@(m.process_phys_footprint_available),
             @"process_phys_footprint_bytes":@(m.process_phys_footprint_bytes),
             @"split_high_bytes":@(m.split_high_bytes), @"split_low_bytes":@(m.split_low_bytes),
             @"split_low_slots":@(m.split_low_slots), @"split_cache_charged_bytes":@(m.split_cache_charged_bytes)};
}
static NSDictionary *trace(Q4Decoder *d) {
    q4_decoder_route_trace t;
    need([d getSplitRouteTrace:&t],@"Missing real routed verdicts");
    const NSUInteger step = t.tokenCount*sizeof(moe_split_verdict);
    NSMutableData *raw = [NSMutableData dataWithLength:Q4_DECODER_LAYERS*step];
    for (unsigned l=0; l<Q4_DECODER_LAYERS; ++l)
        memcpy((uint8_t *)raw.mutableBytes+l*step,t.verdicts+l*t.layerStride,step);
    return @{@"nonce":@(t.nonce), @"ordinal":@(t.ordinal), @"first_token":@(t.firstToken), @"tokens":@(t.tokenCount),
             @"committed":@(t.committed), @"split_id_base64":[[NSData dataWithBytes:t.split_id length:16] base64EncodedStringWithOptions:0],
             @"sha256":sha256(raw), @"verdicts_base64":[raw base64EncodedStringWithOptions:0]};
}
static void check_taps(Q4Decoder *d, uint32_t first, uint32_t n, BOOL committed) {
    q4_dflash2_target_taps t;
    static const uint32_t layers[] = {20,24,28,32,36};
    need([d getDFlash2TargetTaps:&t] && t.feature==Q4_DFLASH2_FEATURE_HC_MIXED_ATTN_READ &&
         t.firstToken==first && t.tokenCount==n && t.hiddenSize==2048 && t.committed==committed &&
         !memcmp(layers,t.layers,sizeof layers),@"Wrong DFlash2 tap publication");
    for (unsigned i=0; i<Q4_DFLASH2_TAP_COUNT; ++i)
        need(t.reads[i].buffer.length >= t.reads[i].offset+(NSUInteger)n*t.hiddenSize*sizeof(float),@"Short DFlash2 read");
}
static void check_cadence(const q4_decoder_profile *p, Q4DecoderExpertMode mode, uint32_t rows) {
    uint64_t covered=0;
    for (unsigned i=1; i<=Q4_DECODER_MAX_TILE; ++i) covered += i*p->tile_rows[i];
    need(covered==rows && p->tiles>0 && p->command_buffers==p->gpu_host_waits &&
         p->command_buffers==p->tiles+p->rollback_buffers+p->exact_recovery_buffers,@"Decode cadence mismatch");
    if (mode==Q4DecoderExpertSplitExact)
        need(p->fast_split_tiles+p->split_replays==p->tiles &&
             p->exact_recovery_buffers==2*Q4_DECODER_LAYERS*p->split_replays,@"Inconsistent exact replay accounting");
    if (mode==Q4DecoderExpertSplitResearchMidpoint) {
        need(!p->cache_join_ns && !p->split_replays && p->fast_split_tiles==p->tiles,@"Research mode waited for lows or replayed");
        for (unsigned k=0; k<Q4_ROUTER_K; ++k)
            need(p->split_rank_routes[k]==(uint64_t)rows*Q4_DECODER_LAYERS &&
                 p->split_rank_misses[k]==p->split_rank_midpoints[k],@"Incomplete actual research rank trace");
    }
}

int main(int argc, const char *argv[]) { @autoreleasepool {
    const BOOL legacyMidpointGain = argc > 1 && !strcmp(argv[argc-1],"--legacy-midpoint-gain");
    if (legacyMidpointGain) --argc;
    need(argc==10 || argc==13,@"usage: decode_step PACK MODE[+hc-down][+hc-up][+hc-combine-norm][+dense-mma] TILE SCENARIO PROMPTS_JSON KEY REPEATS WARMUPS RANGES [SPLIT BUDGET_MIB STATE_RESERVE_MIB] [--legacy-midpoint-gain]");
    NSString *mode = text(argv[2]), *scenario = text(argv[4]), *key = text(argv[6]);
    NSArray<NSString *> *modeParts = [mode componentsSeparatedByString:@"+"];
    uint32_t hcFusions = 0;
    NSArray<NSString *> *fusionNames = @[@"hc-down",@"hc-up",@"hc-combine-norm"];
    BOOL denseMMA = NO;
    for (NSUInteger i=1; i<modeParts.count; ++i) {
        if ([modeParts[i] isEqualToString:@"dense-mma"] && !denseMMA) { denseMMA = YES; continue; }
        NSUInteger f = [fusionNames indexOfObject:modeParts[i]];
        need(f != NSNotFound && !(hcFusions & (1u << f)),@"Bad or duplicate HC fusion");
        hcFusions |= 1u << f;
    }
    NSString *backendMode = modeParts[0];
    const BOOL deferred = [backendMode hasSuffix:@"-deferred"];
    NSString *schedulingMode = deferred ? [backendMode substringToIndex:backendMode.length-9] : backendMode;
    const BOOL b1Affine = [schedulingMode hasSuffix:@"-b1-affine"];
    if (b1Affine) schedulingMode = [schedulingMode substringToIndex:schedulingMode.length-10];
    const BOOL grouped = [schedulingMode hasSuffix:@"-grouped"];
    const BOOL dense = [schedulingMode hasSuffix:@"-dense"];
    NSString *backend = grouped || dense ? [schedulingMode substringToIndex:schedulingMode.length-(grouped ? 8 : 6)] : schedulingMode;
    const BOOL research = [backend isEqualToString:@"split-research"], exact = [backend isEqualToString:@"split-exact"];
    need((research || exact || [backend isEqualToString:@"resident"]) && ((research || exact) == (argc==13)),@"Bad mode or split arguments");
    need(!legacyMidpointGain || research,@"--legacy-midpoint-gain requires split-research");
    const uint32_t tile = (uint32_t)number(argv[3],Q4_DECODER_MAX_TILE);
    const BOOL verify4 = [scenario isEqualToString:@"b4-k3-target-verify"];
    const BOOL verify8 = [scenario isEqualToString:@"b8-k7-target-verify"];
    const BOOL verify = verify4 || verify8;
    const BOOL prefill = [scenario isEqualToString:@"s256"] || [scenario isEqualToString:@"s512"];
    const BOOL first = [scenario isEqualToString:@"b1-first-token"];
    const BOOL contextB1 = [scenario isEqualToString:@"b1-prefix24"];
    const uint32_t n = verify4 ? 4 : verify8 ? 8 : [scenario isEqualToString:@"b16-generic"] ? 16 :
                       (first || contextB1 || [scenario isEqualToString:@"b1"]) ? 1 : [scenario isEqualToString:@"s256"] ? 256 :
                       [scenario isEqualToString:@"s512"] ? 512 : 0;
    need(n && (prefill || !tile || tile>=n),@"Bad scenario or B-width physical tile limit");
    const uint32_t prefix = prefill || first ? 0u : contextB1 ? 24u : 4u;
    const unsigned repeats = (unsigned)number(argv[7],100), warmups = (unsigned)number(argv[8],100);
    const BOOL ranges = (BOOL)number(argv[9],1);
    need(repeats>0,@"At least one observed sample is required");
    const q4_decoder_options options = {.expertMode=research ? Q4DecoderExpertSplitResearchMidpoint :
                                                   exact ? Q4DecoderExpertSplitExact : Q4DecoderExpertResident,
        .batchedMoE=grouped, .batchedAffine=dense || grouped, .denseMMA=denseMMA, .deferredEngram=deferred,
        .b1Affine=b1Affine, .tileLimit=tile, .b1HCFusions=hcFusions,
        .legacyMidpointGain=legacyMidpointGain,
        .splitMemoryBudgetBytes=argc==13 ? number(argv[11],UINT64_MAX>>20)<<20 : 0,
        .splitStateReserveBytes=argc==13 ? number(argv[12],UINT64_MAX>>20)<<20 : 0};
    NSURL *dir = NSBundle.mainBundle.executableURL.URLByDeletingLastPathComponent;
    NSDictionary *cfg = read_json([dir.path stringByAppendingPathComponent:@"config.json"])[@"text_config"];
    NSArray *prompt = read_json(text(argv[5]))[key][@"input_ids"];
    need([prompt isKindOfClass:NSArray.class] && prompt.count>=prefix+n+verify,@"Prompt not long enough");
    uint32_t ids[Q4_DECODER_MAX_TILE+8];
    for (unsigned i=0; i<prefix+n+verify; ++i) {
        NSNumber *v = prompt[i];
        need([v isKindOfClass:NSNumber.class] && v.doubleValue==v.unsignedIntValue &&
             v.unsignedIntValue<[cfg[@"vocab_size"] unsignedIntValue],@"Malformed actual prompt ID");
        ids[i]=v.unsignedIntValue;
    }
    NSData *input = [NSData dataWithBytes:ids length:(prefix+n+verify)*sizeof(uint32_t)];
    NSError *err = nil;
    id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
    id<MTLLibrary> library = [gpu newLibraryWithURL:[dir URLByAppendingPathComponent:@"decoder.metallib"] error:&err];
    need(library!=nil,err.localizedDescription ?: @"Metal library unavailable");
    const uint64_t loading = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    Q4Decoder *d = [[Q4Decoder alloc] initWithPackDirectory:text(argv[1]) config:cfg device:gpu library:library
                                 splitDirectory:argc==13 ? text(argv[10]) : nil options:options error:&err];
    need(d!=nil,err.localizedDescription ?: @"Target unavailable");
    const uint64_t loadNS = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-loading;
    [d setStepProfilingEnabled:YES gpuRanges:ranges];
    need(!verify || [d setDFlash2TapCaptureEnabled:YES error:&err],err.localizedDescription);
    emit(@{@"kind":@"identity", @"build":read_json([dir.path stringByAppendingPathComponent:@"build.json"]),
            @"device":gpu.name, @"os":NSProcessInfo.processInfo.operatingSystemVersionString,
            @"mode":mode, @"scenario":scenario, @"prompt_key":key, @"prompt_ids_sha256_u32le":sha256(input),
            @"batched_affine":@(options.batchedAffine), @"batched_moe":@(options.batchedMoE), @"dense_mma":@(options.denseMMA),
            @"b1_affine":@(options.b1Affine),
            @"b1_hc_fusions":@(options.b1HCFusions),
            @"legacy_midpoint_gain":@(options.legacyMidpointGain),
            @"deferred_engram":@(deferred),
            @"prefix_tokens":@(prefix), @"measured_tokens":@(n), @"requested_tile_limit":@(tile), @"gpu_ranges":@(ranges),
            @"warmups":@(warmups), @"repeats":@(repeats), @"load_ns_cold_process":@(loadNS), @"memory_after_load":memory(d),
            @"split_budget_bytes":@(options.splitMemoryBudgetBytes), @"split_state_reserve_bytes":@(options.splitStateReserveBytes),
            @"verdict_schema":@"layer-major u32le slots: layer, token, missing, midpoint, replay, ids[8]"});
    uint32_t sequential[8] = {0};
    uint32_t b1Greedy = 0;
    NSData *cleanFollow = nil;
    if (verify && !research) {
        need([d resetWithCapacity:prefix+n+1 error:&err] && [d append:ids count:prefix logits:NULL greedy:NULL error:&err],err.localizedDescription);
        for (unsigned i=0; i<n; ++i)
            need([d append:ids+prefix+i count:1 logits:NULL greedy:sequential+i error:&err],err.localizedDescription);
        need([d resetWithCapacity:prefix+n+1 error:&err] && [d append:ids count:prefix logits:NULL greedy:NULL error:&err],err.localizedDescription);
        NSMutableData *expected = [NSMutableData dataWithLength:(NSUInteger)d.vocabSize*sizeof(float)];
        need([d append:ids+prefix+n count:1 logits:expected.mutableBytes greedy:NULL error:&err],err.localizedDescription);
        cleanFollow = expected;
    }
    for (unsigned i=0; i<warmups+repeats; ++i) @autoreleasepool {
        need([d resetWithCapacity:prefix+n+verify error:&err],err.localizedDescription);
        if (prefix) need([d append:ids count:prefix logits:NULL greedy:NULL error:&err],err.localizedDescription);
        if (verify) check_taps(d,0,prefix,YES);
        [d clearStepProfile];
        uint32_t out[8] = {0};
        NSMutableArray *traces = [NSMutableArray array];
        if (verify) {
            need([d verifyInputs:ids+prefix count:n argmax:out error:&err],err.localizedDescription);
            check_taps(d,prefix,n,NO);
            if (!research) need(!memcmp(out,sequential,n*sizeof(*out)),@"K7 verification differs from sequential target");
            if (research) [traces addObject:trace(d)];
        } else if (research) {
            const uint32_t limit = tile ?: 32;
            for (uint32_t at=0; at<n;) {
                const uint32_t count = MIN(limit,n-at);
                need([d append:ids+prefix+at count:count logits:NULL greedy:at+count==n ? out : NULL error:&err],err.localizedDescription);
                [traces addObject:trace(d)];
                at += count;
            }
        } else need([d append:ids+prefix count:n logits:NULL greedy:out error:&err],err.localizedDescription);
        q4_decoder_profile p;
        need([d getStepProfile:&p],@"Missing target profile");
        check_cadence(&p,options.expertMode,n);
        if (n==1 && options.expertMode==Q4DecoderExpertResident) {
            // Short native context: 30*5 DeltaNet, 10*5 dense attention,
            // 40*6 HC, 2 PLE, and 2 final HC + 1 full native LM head.
            const BOOL down = (hcFusions & (1u << HC_B1_DOWN_INJECT_RANK)) != 0;
            const BOOL up = (hcFusions & (1u << HC_B1_UP_MIX)) != 0;
            const BOOL combine = (hcFusions & (1u << HC_B1_COMBINE_NORM)) != 0;
            need(p.b1_affine_dispatches==(b1Affine ? 445u-161u*down-81u*up : 0) &&
                 p.b1_affine_head_range_dispatches==(b1Affine ? 3u-down-up : 0),@"Wrong native B1 affine dispatch counts");
            need(p.b1_hc_fusion_dispatches[HC_B1_DOWN_INJECT_RANK]==81u*down &&
                 p.b1_hc_fusion_dispatches[HC_B1_UP_MIX]==81u*up &&
                 p.b1_hc_fusion_dispatches[HC_B1_COMBINE_NORM]==40u*combine,@"Wrong native B1 HC fusion counts");
            if (i) need(out[0]==b1Greedy,@"Repeated native B1 step changed greedy ID");
            b1Greedy = out[0];
        }
        need(p.deferred_buffers==(deferred ? p.tiles : 0),@"Deferred Engram submit count differs from tile count");
        if (deferred && !p.split_replays) need(!p.ple_join_ns,@"Unexpected mid-tile Engram join");
        NSMutableArray *greedy = [NSMutableArray arrayWithCapacity:verify ? n : 1];
        for (unsigned j=0; j<(verify ? n : 1); ++j) [greedy addObject:@(out[j])];
        emit(@{@"kind":@"sample", @"iteration":@(i), @"phase":i<warmups ? @"warmup" : @"sample",
                @"profile":profile(&p), @"memory_after_tile":memory(d), @"greedy_ids":greedy, @"readiness_trace":traces});
        if (verify) {
            [d clearStepProfile];
            need([d resolveKeeping:0 error:&err],err.localizedDescription);
            check_taps(d,0,prefix,YES);
            need([d getStepProfile:&p] && p.command_buffers==1 && p.rollback_buffers==1 && p.gpu_host_waits==1,
                 @"Target reject omitted rollback accounting");
            if (cleanFollow) {
                NSMutableData *actual = [NSMutableData dataWithLength:cleanFollow.length];
                need([d append:ids+prefix+n count:1 logits:actual.mutableBytes greedy:NULL error:&err],err.localizedDescription);
                need([actual isEqualToData:cleanFollow],@"Rejected tokens changed the exact next logits");
            }
            emit(@{@"kind":@"reject-all", @"iteration":@(i), @"profile":profile(&p),
                    @"tap_tile_restored":@YES, @"exact_follow_logits_bitwise":@(cleanFollow!=nil)});
        }
    }
    if (n==1 && options.expertMode==Q4DecoderExpertResident) {
        // Check every native LM-head logit without charging the CPU copy/hash
        // to the matched greedy-only timings.
        need([d resetWithCapacity:prefix+1 error:&err],err.localizedDescription);
        if (prefix) need([d append:ids count:prefix logits:NULL greedy:NULL error:&err],err.localizedDescription);
        NSMutableData *logits = [NSMutableData dataWithLength:(NSUInteger)d.vocabSize*sizeof(float)];
        uint32_t greedy = UINT32_MAX;
        need([d append:ids+prefix count:1 logits:logits.mutableBytes greedy:&greedy error:&err],err.localizedDescription);
        const float *values = logits.bytes;
        for (uint32_t j=0; j<d.vocabSize; ++j) need(isfinite(values[j]),@"Native B1 produced nonfinite logits");
        need(greedy==b1Greedy,@"Greedy-only and greedy-with-logits disagree");
        emit(@{@"kind":@"b1-output", @"greedy_id":@(greedy), @"logit_count":@(d.vocabSize),
                @"logits_sha256_f32le":sha256(logits)});
    }
    return 0;
} }
