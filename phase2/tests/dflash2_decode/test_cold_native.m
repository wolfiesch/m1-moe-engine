/* CPU-only test of the actual decoder's seed parser, verdict scan and
 * tile/resolve state machine. Doubles replace commands and numerical layers;
 * no model, device, library, fixtures, or driver warmup is used. */
#define q4_bitcache_wait_io_idle cold_wait_io_idle
#define q4_bitcache_get_sizes cold_cache_sizes
#define q4_bitcache_begin cold_cache_begin
#define q4_bitcache_prefetch cold_cache_prefetch
#define q4_bitcache_wait_reads cold_cache_wait_reads
#define q4_bitcache_get_stats cold_cache_stats
#define q4_bitcache_release cold_cache_release
#define q4_bitcache_layer_pool cold_cache_layer_pool
#define q4_bitcache_active_slots_for_layer cold_cache_active_slots
#define q4_bitcache_layer_geometry cold_cache_layer_geometry
#import "../../../src/runtime/decoder.m"
#undef q4_bitcache_wait_io_idle
#undef q4_bitcache_get_sizes
#undef q4_bitcache_begin
#undef q4_bitcache_prefetch
#undef q4_bitcache_wait_reads
#undef q4_bitcache_get_stats
#undef q4_bitcache_release
#undef q4_bitcache_layer_pool
#undef q4_bitcache_active_slots_for_layer
#undef q4_bitcache_layer_geometry
#include <unistd.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,#x); exit(1); } } while (0)

int cold_wait_io_idle(q4_bitcache *cache) { CHECK(!cache); return 0; }

enum { MockSlots = 3, MockSlotBytes = 16 };
struct q4_bitcache_command {
    q4_bitcache_key keys[MockSlots];
    unsigned used, pending;
    int readError;
    BOOL active;
};
struct q4_bitcache { q4_bitcache_command command; };

q4_bitcache_sizes cold_cache_sizes(const q4_bitcache *cache) {
    CHECK(cache);
    return (q4_bitcache_sizes){.low={.slots=MockSlots,.slot_bytes=MockSlotBytes}};
}
/* One low pool holding every layer, no per-layer geometry: the seed fills at most MockSlots slots. */
uint32_t cold_cache_layer_pool(const q4_bitcache *cache, uint32_t slot) { (void)slot; CHECK(cache); return 0; }
size_t cold_cache_active_slots(const q4_bitcache *cache, uint32_t slot) { (void)slot; CHECK(cache); return MockSlots; }
const q4bp_geometry *cold_cache_layer_geometry(const q4_bitcache *cache, uint32_t slot) {
    (void)slot; CHECK(cache); return NULL;
}
int cold_cache_begin(q4_bitcache *cache, q4_bitcache_command **out) {
    CHECK(!cache->command.active && !cache->command.used);
    *out = &cache->command;
    (*out)->active = YES;
    return 0;
}
int cold_cache_prefetch(q4_bitcache_command *command, const q4_bitcache_key *keys, size_t count) {
    CHECK(command->active && !command->pending && count && command->used+count <= MockSlots);
    for (size_t i=0; i<count; ++i) {
        CHECK(keys[i].layer == keys[0].layer);
        if (i) CHECK(keys[i-1].expert < keys[i].expert);
        command->keys[command->used++] = keys[i];
    }
    command->pending = (unsigned)count;
    return 0;
}
int cold_cache_wait_reads(q4_bitcache_command *command) {
    CHECK(command->active && command->pending);
    command->pending = 0;
    return command->readError;
}
q4_bitcache_stats cold_cache_stats(q4_bitcache_command *command) {
    CHECK(command->active);
    unsigned completed = command->readError ? 0 : command->used-command->pending;
    return (q4_bitcache_stats){.queued=command->used,.reads_completed=completed,.pread_calls=completed,
                               .pread_bytes=completed*MockSlotBytes};
}
void cold_cache_release(q4_bitcache_command *command) {
    if (!command) return;
    CHECK(command->active && !command->pending);
    command->active = NO;
}

static BOOL parse(const char *json, size_t slots, lo2_seed *seed) {
    FILE *f = tmpfile();
    CHECK(f && fputs(json,f) >= 0);
    rewind(f);
    const size_t caps[2] = {slots, 0};
    const uint32_t pools[Q4_DECODER_LAYERS] = {0};
    const BOOL valid = read_lo2_seed(f,caps,pools,seed);
    CHECK(!fclose(f));
    return valid;
}

static void test_seed(void) {
    lo2_seed seed;
    CHECK(parse(" \r[10239, 256,\n0, 255]\t",2,&seed));
    CHECK(seed.ranked == 4 && seed.slots == 2);
    CHECK(has_seed_key(seed.selected,10239) && has_seed_key(seed.selected,256));
    CHECK(!has_seed_key(seed.selected,0) && !has_seed_key(seed.selected,255));
    CHECK(parse("[]",99999,&seed) && seed.ranked == 0 && seed.slots == 0);
    CHECK(parse("[17]",0,&seed) && seed.ranked == 1 && seed.slots == 0);
    const char *bad[] = {"[1,2,2]", "[1,2,1]", "[1,2,-1]", "[1,2,-0]", "[true]", "[null]", "[\"1\"]",
        "[10240]", "[9999999999999999999999999]", "[1.0]", "[1e0]", "[01]", "[+1]", "[1,]", "[1 2]", "[1", "{}", "[] []"};
    for (size_t i=0; i<sizeof bad/sizeof *bad; ++i) CHECK(!parse(bad[i],1,&seed));
}

static void test_prewarm(void) {
    char path[] = "/tmp/m1moe-lo2-seed.XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0);
    const char json[] = "[10239,269,256,0]";
    CHECK(write(fd,json,sizeof json-1) == sizeof json-1 && !close(fd));
    uint32_t layers[Q4_DECODER_LAYERS];
    for (unsigned i=0; i<Q4_DECODER_LAYERS; ++i) layers[i] = i;
    q4_bitcache cache = {0};
    q4_decoder_seed_startup startup;
    CHECK(prewarm_lo2(&cache,path,layers,&startup,NULL));
    CHECK(startup.ranked_keys == 4 && startup.slots_filled == MockSlots &&
          startup.pread_calls == MockSlots && startup.pread_bytes == MockSlots*MockSlotBytes);
    const q4_bitcache_key *keys = cache.command.keys;
    CHECK(keys[0].layer == 1 && keys[0].expert == 0 && keys[1].layer == 1 && keys[1].expert == 13 &&
          keys[2].layer == Q4_DECODER_LAYERS-1 && keys[2].expert == 255);
    cache = (q4_bitcache){.command.readError=EBADMSG};
    NSError *error = nil;
    CHECK(!prewarm_lo2(&cache,path,layers,&startup,&error));
    CHECK(error && cache.command.used == 2 && !cache.command.active);
    CHECK(!unlink(path));
}

@interface ColdBuffer : NSObject
@property(nonatomic) NSMutableData *data;
- (NSUInteger)length;
- (void *)contents;
@end
@implementation ColdBuffer
- (NSUInteger)length { return _data.length; }
- (void *)contents { return _data.mutableBytes; }
@end
static id<MTLBuffer> buffer(NSUInteger length) {
    ColdBuffer *b = [ColdBuffer new]; b.data = [NSMutableData dataWithLength:length];
    return (id<MTLBuffer>)b;
}

@interface ColdChunk : NSObject {
@public uint32_t ids[8];
}
@property(nonatomic) uint32_t tokenCount;
@end
@implementation ColdChunk
@end

@interface ColdEdges : NSObject
@property(nonatomic) ColdChunk *active;
@property(nonatomic) unsigned position;
@end
@implementation ColdEdges
- (uint32_t)hiddenSize { return 2; }
- (BOOL)resetSequence { CHECK(!_active); _position = 0; return YES; }
- (ColdChunk *)beginChunkWithTokenIDs:(const uint32_t *)ids count:(uint32_t)count validMask:(const uint8_t *)mask
                               error:(NSError **)err { return [self beginChunkWithTokenIDs:ids count:count validMask:mask deferredRows:NO error:err]; }
- (ColdChunk *)beginChunkWithTokenIDs:(const uint32_t *)ids count:(uint32_t)count validMask:(const uint8_t *)mask
                        deferredRows:(BOOL)deferred error:(NSError **)err {
    (void)mask; (void)deferred; (void)err;
    CHECK(!_active && count <= 8);
    _active = [ColdChunk new]; _active.tokenCount = count;
    memcpy(_active->ids,ids,count*sizeof(*ids));
    return _active;
}
- (BOOL)finishChunk:(ColdChunk *)chunk keepingPrefix:(uint32_t)keep error:(NSError **)err {
    (void)err;
    CHECK(chunk == _active && keep <= chunk.tokenCount);
    _position += keep; _active = nil;
    return YES;
}
- (BOOL)finishChunk:(ColdChunk *)chunk success:(BOOL)success error:(NSError **)err {
    return [self finishChunk:chunk keepingPrefix:success ? chunk.tokenCount : 0 error:err];
}
- (BOOL)encodePrefixHistory:(ColdChunk *)chunk keep:(uint32_t)keep command:(id)cb error:(NSError **)err {
    (void)cb; (void)err; CHECK(chunk == _active && keep && keep < chunk.tokenCount); return YES;
}
- (void)dropStagedTiles {} /* the decoder's teardown drops staged tiles; the mock stages none */
@end

@interface ColdMachine : NSObject
@property(nonatomic) uint64_t value, base;
@property(nonatomic) BOOL active;
@property(nonatomic) unsigned resets, restores, commits, submits;
@property(nonatomic) BOOL failRestore; /* the submitted restore completes with a Metal error */
@end
@implementation ColdMachine {
@public uint64_t prefix[8];
}
- (BOOL)resetWithCapacity:(uint32_t)capacity tileLimit:(uint32_t)limit error:(NSError **)err {
    (void)err; CHECK(capacity >= limit && !_active); _value = 0; ++_resets; return YES;
}
- (BOOL)commit:(NSError **)err { (void)err; CHECK(_active); _active = NO; ++_commits; return YES; }
- (BOOL)restorePrefix:(uint32_t)keep command:(id)cb error:(NSError **)err {
    (void)cb; (void)err;
    CHECK(_active && keep > 0 && keep < 8); _value = prefix[keep-1]; _active = NO; ++_restores; return YES;
}
- (void)invalidate { _active = NO; }
/* Command-buffer role: resolveTargetPrefix: submits the restore and drainPendingRestore: completes it. */
- (id)commandBuffer { return self; }
- (void)commit { ++_submits; }
- (void)waitUntilCompleted {}
- (MTLCommandBufferStatus)status { return _failRestore ? MTLCommandBufferStatusError : MTLCommandBufferStatusCompleted; }
- (NSError *)error { return _failRestore ? [NSError errorWithDomain:@"cold" code:1 userInfo:nil] : nil; }
- (CFTimeInterval)GPUStartTime { return 0; } /* untimed: collectGPU records nothing */
- (CFTimeInterval)GPUEndTime { return 0; }
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options { (void)options; return buffer(length); }
@end

@interface Q4Decoder (ColdHostFixture)
- (void)attachMachine:(ColdMachine *)machine edges:(ColdEdges *)edges prefix:(BOOL)prefix;
- (BOOL)classify:(const uint32_t *)masks rows:(uint32_t)n malformed:(BOOL)malformed guarded:(BOOL *)guarded;
- (void)armTransaction:(ColdMachine *)machine;
@end
@implementation Q4Decoder (ColdHostFixture)
- (void)attachMachine:(ColdMachine *)machine edges:(ColdEdges *)edges prefix:(BOOL)prefix {
    _device = (id<MTLDevice>)machine; _layers = (Q4NativeLayers *)machine; _queue = (id<MTLCommandQueue>)machine;
    _edges = (Q4NativeEdges *)edges;
    _options.heavyExact = YES; _options.expertMode = Q4DecoderExpertSplitResearchMidpoint; _options.prefixCommit = prefix;
    _configuredTileLimit = 8; _maxPositions = 32; _layerCount = 2;
    _cacheSize.experts_per_layer = ExpertCount;
    _highPresent = buffer(1);
    _verdictBuffer = buffer(2*8*sizeof(moe_split_verdict));
    _lo2Seeded = YES;
    _lo2SeedStartup = (q4_decoder_seed_startup){.ranked_keys=5,.slots_filled=3,.pread_bytes=48};
}
- (BOOL)classify:(const uint32_t *)masks rows:(uint32_t)n malformed:(BOOL)malformed guarded:(BOOL *)guarded {
    moe_split_verdict *verdicts = _verdictBuffer.contents;
    for (unsigned l=0; l<_layerCount; ++l) for (unsigned t=0; t<n; ++t) {
        moe_split_verdict *v = verdicts+l*_tileLimit+t;
        *v = (moe_split_verdict){.layer=l,.token=t,.missing_mask=masks[t],.midpoint_mask=masks[t]};
        if (malformed && l == _layerCount-1 && t == n-1) { v->midpoint_mask = 0; v->replay_mask = masks[t]; }
    }
    return [self inspectSplit:NULL tokens:n recovery:NO guarded:guarded error:NULL];
}
- (void)armTransaction:(ColdMachine *)machine {
    CHECK(!machine.active);
    _txn = (Q4NativeTransaction *)machine;
    machine.base = machine.value; machine.active = YES;
}
@end

@interface ColdDecoder : Q4Decoder
@property(nonatomic) ColdMachine *machine;
@property(nonatomic) ColdEdges *fixtureEdges;
@property(nonatomic) unsigned exactForwards, rollbackCalls;
@end
@implementation ColdDecoder
- (BOOL)runTile:(Q4EdgeChunk *)chunk taps:(id<MTLBuffer>)taps logits:(BOOL)logits greedy:(BOOL)greedy
          verify:(BOOL)verify transaction:(BOOL)transaction recovery:(BOOL)recovery result:(tile_result *)result
        guarded:(BOOL *)guarded error:(NSError **)err {
    (void)taps; (void)logits; (void)greedy; (void)err;
    if (transaction) [self armTransaction:_machine];
    if (recovery) ++_exactForwards;
    ColdChunk *branch = (ColdChunk *)chunk;
    uint32_t masks[8] = {0};
    result->decisions = buffer(chunk.tokenCount*sizeof(uint32_t));
    for (uint32_t i=0; i<chunk.tokenCount; ++i) {
        masks[i] = branch->ids[i] >= 10 ? 7 : 0;
        _machine.value = _machine.value*31 + branch->ids[i] + (!recovery && masks[i] ? 1000 : 0);
        _machine->prefix[i] = _machine.value;
        if (verify) ((uint32_t *)result->decisions.contents)[i] = (uint32_t)_machine.value;
    }
    return recovery || [self classify:masks rows:chunk.tokenCount malformed:NO guarded:guarded];
}
- (BOOL)rollbackTile:(NSError **)err {
    (void)err; CHECK(_machine.active);
    _machine.value = _machine.base; _machine.active = NO; ++_rollbackCalls;
    return YES;
}
- (BOOL)finishCommand:(id<MTLCommandBuffer>)cb snapshot:(q4_bitcache_command *)snapshot deferred:(Q4EdgeChunk *)chunk
                timing:(step_encode_timing)timing error:(NSError **)err {
    (void)cb; (void)snapshot; (void)chunk; (void)timing; (void)err; return YES;
}
@end

static ColdDecoder *decoder(BOOL prefix) {
    ColdDecoder *d = [ColdDecoder alloc];
    d.machine = [ColdMachine new]; d.fixtureEdges = [ColdEdges new];
    [d attachMachine:d.machine edges:d.fixtureEdges prefix:prefix];
    [d setStepProfilingEnabled:YES gpuRanges:NO];
    CHECK([d resetWithCapacity:32 error:NULL]);
    return d;
}

static void test_threshold(void) {
    ColdDecoder *d = decoder(NO);
    const uint32_t masks[] = {0x00,0x40,0x12,0xA4,0xff};
    for (unsigned i=0; i<5; ++i) {
        BOOL guarded = NO;
        CHECK([d classify:masks+i rows:1 malformed:NO guarded:&guarded] && guarded == (i >= 3));
    }
    [d clearStepProfile];
    BOOL guarded = NO;
    const uint32_t multi[] = {0,3,3,3,3,3,3,3,0x83};
    CHECK([d classify:multi rows:8 malformed:NO guarded:&guarded] && !guarded);
    CHECK([d classify:multi+1 rows:8 malformed:NO guarded:&guarded] && guarded);
    q4_decoder_profile p;
    CHECK([d getStepProfile:&p] && p.split_layer_steps == 4 && p.split_token_layer_steps == 32 &&
          p.heavy_layer_steps == 2 && p.heavy_token_layer_steps == 2 && p.heavy_candidate_tiles == 1);
    CHECK(![d classify:masks+3 rows:1 malformed:YES guarded:&guarded]);
    q4_decoder_seed_startup startup;
    CHECK([d getLo2SeedStartup:&startup] && startup.ranked_keys == 5 && startup.slots_filled == 3 && startup.pread_bytes == 48);
}

static void test_resolve(BOOL prefix, uint32_t keep) {
    ColdDecoder *d = decoder(prefix);
    const uint32_t first = 14, branch[] = {11,12,13}, next = 15;
    uint32_t decisions[3];
    CHECK([d append:&first count:1 logits:NULL greedy:NULL error:NULL]);
    CHECK(d.machine.resets == 2 && d.machine.value == first && d.exactForwards == 1);
    CHECK([d verifyInputs:branch count:3 argmax:decisions error:NULL]);
    uint32_t want[3] = {first*31+11,(first*31+11)*31+12,((first*31+11)*31+12)*31+13};
    CHECK(!memcmp(decisions,want,sizeof want));
    uint64_t retained = keep ? want[keep-1] : first;
    CHECK([d resolveKeeping:keep error:NULL]);
    BOOL partial = keep == 2;
    /* A prefix restore stays on the queue; its Engram position commits when the generation drains it. */
    CHECK(d.machine.submits == (unsigned)(partial && prefix));
    CHECK(d.fixtureEdges.position == (partial && prefix ? 1 : 1+keep));
    CHECK([d finishPendingWork:NULL] && [d finishPendingWork:NULL]);
    CHECK(d.machine.value == retained && d.fixtureEdges.position == 1+keep);
    CHECK(d.lastResolveReplayed == (partial && !prefix));
    CHECK(d.machine.restores == (unsigned)(partial && prefix));
    CHECK(d.exactForwards == (unsigned)(2+(partial && !prefix)));
    CHECK([d append:&next count:1 logits:NULL greedy:NULL error:NULL]);
    CHECK(d.machine.value == retained*31+next && d.fixtureEdges.position == 2+keep);
    CHECK(d.machine.resets == 2); /* nonzero append must rollback, not reset */
    CHECK(d.rollbackCalls == (unsigned)(2+(keep == 0 || (partial && !prefix))));
    CHECK([d verifyInputs:branch count:3 argmax:decisions error:NULL]);
    CHECK([d resetWithCapacity:32 error:NULL]);
    CHECK(![d resolveKeeping:2 error:NULL] && d.machine.value == 0 && d.fixtureEdges.position == 0);
    if (partial && prefix) {
        /* A failed restore on the last round must fail the generation that drains it, once. */
        CHECK([d append:&first count:1 logits:NULL greedy:NULL error:NULL]);
        CHECK([d verifyInputs:branch count:3 argmax:decisions error:NULL]);
        d.machine.failRestore = YES;
        CHECK([d resolveKeeping:2 error:NULL]);
        NSError *err = nil;
        CHECK(![d finishPendingWork:&err] && err && [d finishPendingWork:NULL]);
        CHECK(![d resolveKeeping:2 error:NULL]);
    }
}

int main(void) { @autoreleasepool {
    test_seed(); test_prewarm(); test_threshold();
    for (unsigned p=0; p<2; ++p) { test_resolve(p,0); test_resolve(p,2); test_resolve(p,3); }
    puts("cold native: seed validation/truncation, row thresholds, heavy replay, prefix keep and reset passed");
    return 0;
} }
