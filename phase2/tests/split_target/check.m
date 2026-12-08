#import "../../../src/runtime/decoder.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* phase2/fixtures/common/prompt_tokens.json → long_ledger.input_ids[:4]. */
static const uint32_t input[] = {248045, 8678, 198, 24342};
enum { Tokens = sizeof input / sizeof *input, Vocab = 248320, LowBytes = 786432 };
_Static_assert(sizeof(float) == 4 && sizeof(moe_split_verdict) == 52, "portable receipt layouts");

static void require(BOOL ok, NSString *message) {
    if (ok) return;
    fprintf(stderr,"split-target: %s\n",(message ?: @"operation failed").UTF8String);
    exit(EXIT_FAILURE);
}
static uint64_t mib(const char *arg) {
    char *end;
    errno = 0;
    uint64_t n = strtoull(arg,&end,10);
    require(*arg >= '0' && *arg <= '9' && !*end && !errno && n <= UINT64_MAX>>20,@"invalid MiB quantity");
    return n<<20;
}
static NSArray *list(const uint64_t v[Q4_ROUTER_K]) {
    NSMutableArray *out = [NSMutableArray arrayWithCapacity:Q4_ROUTER_K];
    for (unsigned k=0; k<Q4_ROUTER_K; ++k) [out addObject:@(v[k])];
    return out;
}
static NSString *text(const char *s) { return [NSString stringWithUTF8String:s]; }
static void create(NSData *data, NSString *path) {
    NSError *error = nil;
    const BOOL ok = [data writeToFile:path options:NSDataWritingWithoutOverwriting error:&error];
    require(ok,error.localizedDescription);
}

int main(int argc, const char *argv[]) { @autoreleasepool {
    require(argc == 7 || (argc == 8 && !strcmp(argv[7],"--legacy-midpoint-gain")),
            @"usage: decode_step MODE PACK OUTPUT_DIRECTORY SPLIT_OR_DASH BUDGET_MIB STATE_RESERVE_MIB [--legacy-midpoint-gain]");
    NSString *mode = text(argv[1]), *out = text(argv[3]);
    const BOOL exact = [mode isEqualToString:@"split-exact"], research = [mode isEqualToString:@"split-research"];
    const BOOL split = exact || research;
    require(split || [mode isEqualToString:@"resident"],@"unrecognized mode");
    require(argc != 8 || research,@"--legacy-midpoint-gain requires split-research");
    q4_decoder_options options = {.expertMode = exact ? Q4DecoderExpertSplitExact : research ?
        Q4DecoderExpertSplitResearchMidpoint : Q4DecoderExpertResident, .tileLimit = Tokens, .deferredEngram = YES,
        .legacyMidpointGain = argc == 8,
        .splitMemoryBudgetBytes = mib(argv[5]), .splitStateReserveBytes = mib(argv[6])};
    require(split ? strcmp(argv[4],"-") && options.splitMemoryBudgetBytes :
                    !strcmp(argv[4],"-") && !options.splitMemoryBudgetBytes && !options.splitStateReserveBytes,
            @"split path and memory budget required only for split modes");
    NSURL *bundle = NSBundle.mainBundle.executableURL.URLByDeletingLastPathComponent;
    NSError *err = nil;
    NSData *raw = [NSData dataWithContentsOfURL:[bundle URLByAppendingPathComponent:@"config.json"] options:0 error:&err];
    NSDictionary *cfg = raw ? [NSJSONSerialization JSONObjectWithData:raw options:0 error:&err][@"text_config"] : nil;
    require(cfg != nil,err.localizedDescription);
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLLibrary> lib = [device newLibraryWithURL:[bundle URLByAppendingPathComponent:@"decoder.metallib"] error:&err];
    require(lib != nil,err.localizedDescription);
    Q4Decoder *decoder = [[Q4Decoder alloc] initWithPackDirectory:text(argv[2]) config:cfg device:device library:lib
                                                 splitDirectory:split ? text(argv[4]) : nil options:options error:&err];
    require(decoder != nil && decoder.vocabSize == Vocab,err.localizedDescription ?: @"unexpected vocabulary");
    BOOL ok = [decoder resetWithCapacity:Tokens error:&err];
    require(ok,err.localizedDescription);
    [decoder setStepProfilingEnabled:YES gpuRanges:NO];
    NSMutableData *row = [NSMutableData dataWithLength:Vocab*sizeof(float)];
    uint32_t greedy;
    ok = [decoder append:input count:Tokens logits:row.mutableBytes greedy:&greedy error:&err];
    require(ok,err.localizedDescription);
    const float *logits = row.bytes;
    uint32_t top = 0;
    for (uint32_t i=0; i<Vocab; ++i) {
        require(isfinite(logits[i]),@"non-finite native logits");
        if (logits[i] > logits[top]) top = i;
    }
    require(greedy == top,@"GPU greedy differs from raw logits argmax");
    q4_decoder_profile p;
    require([decoder getStepProfile:&p] && p.tiles == 1 && p.tile_rows[Tokens] == 1 &&
            p.command_buffers == p.gpu_host_waits && !p.rollback_buffers && p.deferred_buffers == 1,
            @"unexpected first-tile command accounting");
    uint64_t hits[Q4_ROUTER_K], committedHits[Q4_ROUTER_K] = {0}, committedMisses[Q4_ROUTER_K] = {0};
    uint64_t distinct = 0;
    for (unsigned k=0; k<Q4_ROUTER_K; ++k) {
        const uint64_t expected = research ? Tokens*Q4_DECODER_LAYERS : exact ? Tokens : 0;
        require(p.split_rank_routes[k] == expected && p.split_rank_misses[k] == expected &&
                p.split_rank_midpoints[k] == (research ? expected : 0),@"expected genuinely cold low-plane rank masks");
        hits[k] = p.split_rank_routes[k] - p.split_rank_misses[k];
    }
    NSMutableDictionary *verdictMeta = [NSMutableDictionary dictionary];
    if (split) {
        q4_decoder_route_trace t;
        require([decoder getSplitRouteTrace:&t] && t.committed && t.firstToken == 0 && t.tokenCount == Tokens && t.ordinal == 1,
                @"missing committed cold split verdicts");
        NSMutableData *verdicts = [NSMutableData dataWithLength:Q4_DECODER_LAYERS*Tokens*sizeof(moe_split_verdict)];
        moe_split_verdict *dest = verdicts.mutableBytes;
        const uint32_t midpointMask = research ? (1u<<Q4_ROUTER_K)-1 : 0;
        for (unsigned l=0; l<Q4_DECODER_LAYERS; ++l) {
            BOOL seen[MOE_MAX_EXPERTS] = {0};
            for (unsigned r=0; r<Tokens; ++r) {
                const moe_split_verdict *v = t.verdicts+l*t.layerStride+r;
                require(v->layer == l && v->token == r && v->missing_mask == midpointMask &&
                        v->midpoint_mask == midpointMask && !v->replay_mask,@"unresolved or unexpected committed split verdict");
                dest[l*Tokens+r] = *v;
                for (unsigned k=0; k<Q4_ROUTER_K; ++k) {
                    if (v->missing_mask & (1u << k)) ++committedMisses[k];
                    else ++committedHits[k];
                    require(v->ids[k] < MOE_MAX_EXPERTS,@"invalid routed expert ID");
                    if (!seen[v->ids[k]]) { ++distinct; seen[v->ids[k]] = YES; }
                }
            }
        }
        create(verdicts,[out stringByAppendingPathComponent:@"routes.u32le"]);
        verdictMeta[@"schema"] = @"layer-major u32le: layer,token,missing_mask,midpoint_mask,replay_mask,expert_ids[8]";
        verdictMeta[@"nonce"] = @(t.nonce);
        verdictMeta[@"ordinal"] = @(t.ordinal);
        verdictMeta[@"split_id_base64"] = [[NSData dataWithBytes:t.split_id length:16] base64EncodedStringWithOptions:0];
    }
    if (exact) {
        require(p.split_replays == 1 && p.exact_recovery_buffers == 2*Q4_DECODER_LAYERS &&
                p.command_buffers == 1+p.exact_recovery_buffers && !p.fast_split_tiles && p.ple_join_ns &&
                p.exact_pread_bytes == distinct*LowBytes && p.exact_pread_calls >= distinct,
                @"cold exact recovery counters do not cover the actual routed experts");
    } else require(p.command_buffers == 1 && p.fast_split_tiles == (research ? 1u : 0u) &&
                   !p.split_replays && !p.exact_recovery_buffers && !p.ple_join_ns && !p.cache_join_ns &&
                   !p.exact_pread_calls && !p.exact_pread_bytes,@"resident/research forward unexpectedly waited or replayed");

    q4_decoder_memory memory;
    require([decoder getMemoryFootprint:&memory],@"no memory footprint");
    const NSDictionary *meta = @{
        @"mode":mode, @"input_ids":@[@(input[0]),@(input[1]),@(input[2]),@(input[3])], @"vocab":@(Vocab),
        @"deferred_engram":@(options.deferredEngram),
        @"legacy_midpoint_gain":@(options.legacyMidpointGain),
        @"logit_position":@(Tokens-1), @"top1":@(top), @"device":device.name,
        @"cold_scope":@"fresh process and cache; one physical first tile; no claims about OS page cache",
        @"rank_scope":exact ? @"causally valid fast prefix only (first failed layer); separate committed exact route table" :
                             research ? @"all layers of the committed midpoint trajectory" : @"resident has no host route readback",
        @"rollback_scope":@"first tile has no committed prefix; exact replay resets recurrent state instead of rolling back a prefix",
        @"route_metadata":verdictMeta, @"distinct_committed_route_keys":@(distinct),
        @"ple_join_scope":exact ? @"legacy join only on exact recovery" : @"no mid-tile legacy join",
        @"counts":@{@"command_buffers":@(p.command_buffers),@"gpu_done_host_waits":@(p.gpu_host_waits),
                    @"physical_tiles":@(p.tiles),@"fast_split_tiles":@(p.fast_split_tiles),@"split_replays":@(p.split_replays),
                    @"rollback_buffers":@(p.rollback_buffers),@"exact_recovery_buffers":@(p.exact_recovery_buffers),
                    @"deferred_fast_forwards":@(p.deferred_buffers),
                    @"exact_pread_calls":@(p.exact_pread_calls),@"exact_pread_bytes":@(p.exact_pread_bytes),
                    @"rank_routes":list(p.split_rank_routes),@"rank_hits":list(hits),
                    @"rank_misses":list(p.split_rank_misses),@"rank_midpoints":list(p.split_rank_midpoints),
                    @"committed_ready_by_rank":list(committedHits),@"committed_missing_by_rank":list(committedMisses)},
        @"host_joins_ns":@{@"ple_join":@(p.ple_join_ns),@"low_io_join":@(p.cache_join_ns),
                          @"gpu_done_wait":@(p.gpu_host_wait_ns),@"deferred_submit_delay":@(p.deferred_submit_delay_ns)},
        @"memory":@{@"process_phys_footprint_bytes":@(memory.process_phys_footprint_bytes),
                     @"process_phys_footprint_available":@(memory.process_phys_footprint_available),
                     @"metal_allocated_bytes":@(memory.metal_allocated_bytes),@"split_cache_charged_bytes":@(memory.split_cache_charged_bytes),
                     @"split_low_slots":@(memory.split_low_slots)}
    };
    raw = [NSJSONSerialization dataWithJSONObject:meta options:NSJSONWritingSortedKeys error:&err];
    require(raw != nil,err.localizedDescription);
    create(row,[out stringByAppendingPathComponent:@"logits.f32le"]);
    create(raw,[out stringByAppendingPathComponent:@"native.json"]);
    return 0;
} }
