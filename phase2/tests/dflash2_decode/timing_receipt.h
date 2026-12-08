/* Driver-only measurement contract, following archived M4 native_points.py. */
#include <unistd.h>

enum { TimingMaxTokens = 4096, NativeReplayMaxNew = 160 };
static NSString *const NativeTurnsSHA = @"81a41147b16aed55ba9ab8b10d010ceb304d8a33908810fddcea80d99aeb01fa";

static NSArray<NSString *> *native_replay_names(void) {
    return @[@"00_chat_tcp_udp", @"01_code_py_lru", @"02_math_combinatorics",
             @"03_sql_window", @"04_chat_tcp_udp_repeat"];
}

static NSDictionary *native_replay_prompts(NSString *file, NSError **error) {
    NSData *data = [NSData dataWithContentsOfFile:file options:0 error:error];
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    if (data.length != 4399) return nil;
    CC_SHA256(data.bytes, (CC_LONG)data.length, digest);
    NSMutableString *hex = [NSMutableString stringWithCapacity:2 * sizeof digest];
    for (size_t i = 0; i < sizeof digest; ++i) [hex appendFormat:@"%02x", digest[i]];
    if (![hex isEqualToString:NativeTurnsSHA]) return nil;
    NSDictionary *fixture = [NSJSONSerialization JSONObjectWithData:data options:0 error:error];
    NSMutableDictionary *prompts = [NSMutableDictionary dictionary];
    for (NSDictionary *turn in fixture[@"turns"])
        prompts[turn[@"name"]] = @{@"input_ids":turn[@"ids"], @"domain":turn[@"domain"]};
    return prompts;
}

static BOOL timing_ids_valid(id ids, uint32_t vocab) {
    if (![ids isKindOfClass:NSArray.class] || ![ids count] || [ids count] > TimingMaxTokens) return NO;
    for (id item in ids) {
        if (![item isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)item) == CFBooleanGetTypeID()) return NO;
        const double idValue = [item doubleValue];
        if (!(idValue >= 0 && idValue < vocab) || idValue != (uint32_t)idValue) return NO;
    }
    return YES;
}

#ifdef M1MOE_ORDERED_TIMING
/* Per turn the engine only writes into preallocated storage on this thread.
 * No printing, allocation, callback into Metal, or speculative tracing. */
typedef struct {
    uint64_t stamp[TimingMaxTokens];
    uint32_t end_count[TimingMaxTokens];
    uint32_t n, max_new;
    BOOL invalid;
} ReadyEvents;
static _Thread_local ReadyEvents *timing_active;

void dflash2_timing_ready(uint64_t end_count) {
    ReadyEvents *e = timing_active;
    if (!e) return;
    const uint32_t n = e->n;
    const uint64_t stamp = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (end_count > e->max_new || (!n && end_count != 1) ||
        (n && (end_count <= e->end_count[n-1] || stamp <= e->stamp[n-1]))) {
        e->invalid = YES;
        return;
    }
    e->stamp[n] = stamp;
    e->end_count[n] = (uint32_t)end_count;
    e->n = n + 1;
}

static int compare_gap(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

/* Integer ceil(0.99 * n), 1-indexed. A burst's other IDs are co-ready, not
 * separately timed. Include their zero gaps only in the ID-availability p99. */
static uint32_t p99_rank(uint32_t n) { return n - n / 100; }

static NSDictionary *timing_metrics(const ReadyEvents *e, uint32_t tokens, uint32_t decodeCycles,
                                    uint64_t start, uint64_t finished) {
    if (e->invalid || !e->n || e->n != decodeCycles + 1 || e->end_count[e->n-1] != tokens ||
        e->stamp[0] < start || e->stamp[e->n-1] > finished || finished <= start) return nil;
    NSMutableArray *events = [NSMutableArray arrayWithCapacity:e->n];
    uint64_t gaps[TimingMaxTokens - 1];
    for (uint32_t i = 0; i < e->n; ++i) {
        [events addObject:@{@"end_count":@(e->end_count[i]), @"elapsed_ns":@(e->stamp[i] - start)}];
        if (i) gaps[i-1] = e->stamp[i] - e->stamp[i-1];
    }
    const uint32_t cohortGaps = e->n - 1, coReady = tokens - e->n;
    const uint32_t idRank = p99_rank(tokens - 1);
    const uint64_t decodeNS = e->stamp[e->n-1] - e->stamp[0];
    const uint64_t decodeToReturnNS = finished - e->stamp[0];
    qsort(gaps, cohortGaps, sizeof *gaps, compare_gap);
    return @{@"ready_events":events,
             @"ttft_ready_ms":@((e->stamp[0] - start) * 1e-6),
             @"turn_ms":@((finished - start) * 1e-6),
             @"finished_elapsed_ns":@(finished - start),
             @"after_last_ready_to_return_ns":@(finished - e->stamp[e->n-1]),
             @"decode_ready_tok_s":decodeNS ? @((tokens - 1) * 1e9 / decodeNS) : NSNull.null,
             @"decode_to_return_tok_s":tokens > 1 && decodeToReturnNS ? @((tokens - 1) * 1e9 / decodeToReturnNS) : NSNull.null,
             @"effective_tok_s_at_n":@(tokens * 1e9 / (finished - start)),
             @"ready_batch_gap_samples":@(cohortGaps),
             @"p99_ready_batch_gap_ms":cohortGaps ? @(gaps[p99_rank(cohortGaps) - 1] * 1e-6) : NSNull.null,
             @"id_availability_gap_samples":@(tokens - 1), @"co_ready_pairs":@(coReady),
             @"p99_id_availability_gap_ms":!idRank ? NSNull.null : @(idRank <= coReady ? 0.0 : gaps[idRank - coReady - 1] * 1e-6),
             @"decode_cycles":@(decodeCycles),
             @"ready_batches":@(e->n), @"output_ids_per_ready_batch":@((double)tokens / e->n),
             @"output_ids_per_decode_cycle":decodeCycles ? @((double)(tokens - 1) / decodeCycles) : NSNull.null};
}

static NSArray *native_stop_id_positions(const uint32_t *tokens, uint64_t n) {
    NSMutableArray *found = [NSMutableArray array];
    for (uint64_t i = 0; i < n; ++i)
        if (tokens[i] == 248046 || tokens[i] == 248044)
            [found addObject:@{@"index":@(i), @"id":@(tokens[i])}];
    return found;
}
#endif
