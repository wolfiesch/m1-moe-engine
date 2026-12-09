#import "decoder.h"
#import "bind.h"
#import "txn.h"
#import "../cache/bitcache.h"
#import "../kernels/affine.h"
#include <errno.h>
#include <mach/mach.h>
#include <stdio.h>
#include <time.h>
#include <string.h>
#include <unistd.h>

static BOOL reject(NSError **err, NSString *why) {
    if (err) *err = [NSError errorWithDomain:@"m1moe.decoder" code:1
                                    userInfo:@{NSLocalizedDescriptionKey:why}];
    return NO;
}
static hc_slice whole(id<MTLBuffer> b) { return (hc_slice){b,0}; }

static BOOL cache_error(NSError **error, NSString *action, int status) {
    return reject(error,[NSString stringWithFormat:@"%@: %s (%d)",action,strerror(status),status]);
}
static BOOL validate_sidecar(NSString *base, NSString *split, BOOL requireExact, NSError **error) {
    q4bp *reader = NULL;
    char why[256] = {0};
    int status = q4bp_open(split.fileSystemRepresentation,base.fileSystemRepresentation,&reader,why,sizeof why);
    if (status != Q4BP_OK) return reject(error,[NSString stringWithFormat:@"Invalid split sidecar: %s",why]);
    const q4bp_info *f = q4bp_get_info(reader);
    const BOOL valid = f->base_verified && f->scope == Q4BP_SCOPE_ALL_LAYERS && f->base_main_layers == Q4_DECODER_LAYERS;
    const BOOL lossy = f->geometry.lo_bits == 1;
    q4bp_close(reader);
    if (requireExact && lossy) return reject(error,@"A lo1 sidecar cannot recover original Q4 weights; use research midpoint without heavy exact");
    return valid || reject(error,@"Target split mode requires an exact-bound ALL_LAYERS sidecar");
}

enum {
    ExpertCount = 256, SeedKeyCount = Q4_DECODER_LAYERS*ExpertCount,
    RouteKeysPerToken = Q4_DECODER_LAYERS*Q4_ROUTER_K, HeavyMisses = 3
};
_Static_assert(Q4_ROUTER_K == 8, "Heavy exact policy is defined on eight routes");

static BOOL heavy_token_layer(uint32_t missing) { return __builtin_popcount(missing) >= HeavyMisses; }

typedef struct {
    uint8_t selected[SeedKeyCount/8];
    size_t ranked, slots;
} lo2_seed;

static BOOL has_seed_key(const uint8_t *keys, unsigned key) {
    return keys[key/8] & (1u << (key%8));
}
static void add_seed_key(uint8_t *keys, unsigned key) {
    keys[key/8] |= 1u << (key%8);
}
static int seed_next(FILE *file) {
    int ch;
    do { ch = fgetc(file); } while (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r');
    return ch;
}

/* The wire contract is a plain JSON array of distinct decimal integer keys.
 * Parse the entire file even when the tail won't fit; rank controls selection,
 * not read order. Reject floats/exponents, bools, overflow and trailing data. */
static BOOL read_lo2_seed(FILE *file, size_t capacity, lo2_seed *out) {
    *out = (lo2_seed){0};
    uint8_t seen[SeedKeyCount/8] = {0};
    if (seed_next(file) != '[') return NO;
    int ch = seed_next(file);
    if (ch != ']') for (;;) {
        unsigned key = 0;
        if (ch < '0' || ch > '9') return NO;
        if (ch == '0') ch = fgetc(file); /* leading zero cannot be followed by another digit */
        else do {
            key = key*10+(unsigned)(ch-'0');
            if (key >= SeedKeyCount) return NO;
            ch = fgetc(file);
        } while (ch >= '0' && ch <= '9');
        while (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') ch = fgetc(file);
        if (has_seed_key(seen,key)) return NO;
        add_seed_key(seen,key);
        if (out->ranked++ < capacity) {
            add_seed_key(out->selected,key);
            ++out->slots;
        }
        if (ch == ']') break;
        if (ch != ',') return NO;
        ch = seed_next(file);
    }
    return seed_next(file) == EOF && !ferror(file);
}

static BOOL prewarm_lo2(q4_bitcache *cache, const char *path, const uint32_t *layerSlots,
                        q4_decoder_seed_startup *out, NSError **error) {
    const uint64_t begin = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    FILE *file = fopen(path,"rb");
    if (!file) return cache_error(error,@"Opening low-plane seed",errno);
    const q4_bitcache_sizes sizes = q4_bitcache_get_sizes(cache);
    lo2_seed seed;
    const BOOL valid = read_lo2_seed(file,sizes.low.slots,&seed);
    fclose(file);
    if (!valid) return reject(error,@"Invalid low-plane seed: expected distinct integer keys 0...10239");
    q4_bitcache_stats stats = {0};
    if (seed.slots) {
        q4_bitcache_command *cmd = NULL;
        int status = q4_bitcache_begin(cache,&cmd);
        /* ALL_LAYERS is dense. The low files are separate per layer, with
         * ascending experts at ascending offsets. Enqueue one file at a
         * time, in offset order, then drain its FIFO reads before the next.
         * On this empty slab the distinct selected set fits without eviction. */
        for (unsigned layer=0; !status && layer<Q4_DECODER_LAYERS; ++layer) {
            q4_bitcache_key keys[ExpertCount];
            size_t count = 0;
            for (unsigned e=0; e<ExpertCount; ++e)
                if (has_seed_key(seed.selected,layer*ExpertCount+e))
                    keys[count++] = (q4_bitcache_key){layerSlots[layer],e};
            if (!count) continue;
            status = q4_bitcache_prefetch(cmd,keys,count);
            if (!status) status = q4_bitcache_wait_reads(cmd);
        }
        if (cmd) stats = q4_bitcache_get_stats(cmd);
        q4_bitcache_release(cmd);
        if (status) return cache_error(error,@"Reading ranked low-plane seed",status);
        if (stats.queued != seed.slots || stats.reads_completed != seed.slots ||
            stats.pread_bytes != seed.slots*sizes.low.slot_bytes)
            return reject(error,@"Low-plane seed did not fill each selected slot exactly once");
    }
    *out = (q4_decoder_seed_startup){seed.ranked,seed.slots,stats.pread_calls,stats.pread_bytes,
                                    clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-begin};
    return YES;
}

/* Base pack ID of the frozen table in q4_bitplanes.h, not a geometry match. */
static const uint8_t calibrated_midpoint_pack_id[16] = {
    0x8e,0xfc,0x6d,0x13,0x3e,0xe4,0xaf,0xeb,0xcf,0xb5,0xb5,0x26,0xab,0x2c,0xf6,0xc7
};
typedef struct {
    uint64_t start, prior_ple_ns, ranges;
} step_encode_timing;
typedef struct {
    Q4EdgeResult *__strong output;
    id<MTLBuffer> __strong decisions;
    id<MTLBuffer> __strong verificationLogits;
    unsigned residual;
} tile_result;

/* gufo 962cfde docs/internal/models/qwen4-35b-a3b/README.md, DFlash2:
 * config IDs plus one, then the mixed read actually consumed by attention. */
static const uint32_t tap_layers[Q4_DFLASH2_TAP_COUNT] = {20,24,28,32,36};
enum { TapCommitted, TapTentative };
typedef struct {
    __strong id<MTLBuffer> buffers[2];
    uint32_t first[2], count[2];
    BOOL enabled;
} tap_store;

static void tap_clear(tap_store *s) { s->count[TapCommitted] = s->count[TapTentative] = 0; }

static void tap_enable(tap_store *s, BOOL enabled) {
    if (s->enabled == enabled) return;
    s->enabled = enabled;
    tap_clear(s);
    if (!enabled) s->buffers[TapCommitted] = s->buffers[TapTentative] = nil;
}

static NSUInteger tap_stride(uint32_t tileLimit, uint32_t hidden) {
    return (NSUInteger)tileLimit*hidden*sizeof(float);
}

static id<MTLBuffer> tap_prepare(tap_store *s, id<MTLDevice> device, BOOL verifying,
                                uint32_t tileLimit, uint32_t hidden) {
    if (!s->enabled) return nil;
    const unsigned bank = verifying ? TapTentative : TapCommitted;
    const NSUInteger bytes = Q4_DFLASH2_TAP_COUNT*tap_stride(tileLimit,hidden);
    if (s->buffers[bank].length < bytes)
        s->buffers[bank] = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    return s->buffers[bank];
}

static void tap_record(tap_store *s, BOOL verifying, uint32_t first, uint32_t count) {
    if (!s->enabled) return;
    const unsigned bank = verifying ? TapTentative : TapCommitted;
    s->first[bank] = first;
    s->count[bank] = count;
}

/* Publish only accepted rows. Rejected suffix bytes remain unobservable. */
static void tap_resolve(tap_store *s, uint32_t keep) {
    if (!s->count[TapTentative]) return;
    if (keep) {
        id<MTLBuffer> previous = s->buffers[TapCommitted];
        s->buffers[TapCommitted] = s->buffers[TapTentative];
        s->buffers[TapTentative] = previous;
        s->first[TapCommitted] = s->first[TapTentative];
        s->count[TapCommitted] = keep;
    }
    s->count[TapTentative] = 0;
}

static BOOL tap_snapshot(const tap_store *s, uint32_t tileLimit, uint32_t hidden, q4_dflash2_target_taps *out) {
    if (!out) return NO;
    const unsigned bank = s->count[TapTentative] ? TapTentative : TapCommitted;
    if (!s->enabled || !s->count[bank]) { *out = (q4_dflash2_target_taps){0}; return NO; }
    *out = (q4_dflash2_target_taps){.feature=Q4_DFLASH2_FEATURE_HC_MIXED_ATTN_READ,
        .firstToken=s->first[bank],.tokenCount=s->count[bank],.hiddenSize=hidden,.committed=bank==TapCommitted};
    const NSUInteger stride = tap_stride(tileLimit,hidden);
    for (unsigned i = 0; i < Q4_DFLASH2_TAP_COUNT; ++i) {
        out->layers[i] = tap_layers[i];
        out->reads[i] = (hc_slice){s->buffers[bank],i*stride};
    }
    return YES;
}

@implementation Q4Decoder {
    packfmt *_pack;
    id<MTLDevice> _device;
    id<MTLCommandQueue> _queue;
    Q4NativeLayers *_layers;
    Q4NativeEdges *_edges;
    id<MTLBuffer> _residual[2], _pleWork;
    uint32_t _capacity, _cursor, _tileLimit, _maxPositions, _layerCount;
    Q4NativeTransaction *_txn;
    Q4EdgeChunk *_pending;
    uint32_t _ids[Q4_SPARSE_ATTN_SPECULATION_MAX];
    id<MTLBuffer> _lastBuffer, _priorRow;
    uint32_t _lastTileCount;
    BOOL _pendingHeavyReplay;
    tap_store _taps;
    q4_decoder_options _options;
    uint32_t _configuredTileLimit, _cacheSlots[Q4_DECODER_LAYERS];
    q4_bitcache *_cache;
    q4_bitcache_sizes _cacheSize;
    q4_bitcache_command *_prediction;
    q4_bitcache_key _causalKeys[RouteKeysPerToken];
    BOOL _causalValid;
    id<MTLBuffer> _verdictBuffer, _highPresent;
    id<MTLBuffer> _exactReady;
    BOOL _calibratedMidpoint;
    q4_decoder_route_trace _trace;
    BOOL _profileEnabled;
    q4_decoder_profile _profile;
    id<MTLCounterSampleBuffer> _gpuSamples;
    q4_decoder_seed_startup _lo2SeedStartup;
    BOOL _lo2Seeded;
    uint64_t _heavyRollbackBytes;
    id<MTLComputePipelineState> _b1Affine;
    id<MTLComputePipelineState> _b1HC[HC_B1_FUSION_COUNT];
}
- (instancetype)initWithPackDirectory:(NSString *)path config:(NSDictionary *)cfg
                               device:(id<MTLDevice>)device library:(id<MTLLibrary>)lib error:(NSError **)error {
    return [self initWithPackDirectory:path config:cfg device:device library:lib
                       splitDirectory:nil options:(q4_decoder_options){0} error:error];
}
- (instancetype)initWithPackDirectory:(NSString *)path config:(NSDictionary *)cfg
                               device:(id<MTLDevice>)device library:(id<MTLLibrary>)lib
                       splitDirectory:(NSString *)splitPath options:(q4_decoder_options)options
                                error:(NSError **)error {
    if (!(self = [super init])) return nil;
    if ([cfg[@"num_hidden_layers"] integerValue] != Q4_DECODER_LAYERS || [cfg[@"hc_count"] integerValue] != 4 ||
        ![cfg[@"max_position_embeddings"] unsignedIntValue]) {
        reject(error,@"Expected a 40-layer, four-stream text configuration"); return nil;
    }
    if (options.legacyMidpointGain && options.expertMode != Q4DecoderExpertSplitResearchMidpoint) {
        reject(error,@"Legacy midpoint gain requires research split mode"); return nil;
    }
    if (options.denseMMA && (!options.batchedAffine || options.expertMode != Q4DecoderExpertResident)) {
        reject(error,@"Dense MMA requires resident batched affine"); return nil;
    }
    _maxPositions = [cfg[@"max_position_embeddings"] unsignedIntValue];
    _layerCount = [cfg[@"num_hidden_layers"] unsignedIntValue];
    _options = options;
    const BOOL split = options.expertMode != Q4DecoderExpertResident;
    const BOOL exact = options.expertMode == Q4DecoderExpertSplitExact;
    const char *seedFile = options.lo2SeedFile;
    _options.lo2SeedFile = NULL;
    const uint32_t maxTile = exact || options.heavyExact ? Q4_NATIVE_TRANSACTION_MAX : Q4_DECODER_MAX_TILE;
    _configuredTileLimit = options.tileLimit ?: (exact || options.heavyExact ? Q4_NATIVE_TRANSACTION_MAX : 32);
    if (options.expertMode > Q4DecoderExpertSplitResearchMidpoint || _configuredTileLimit > maxTile ||
        split != (splitPath.length != 0) || (split && !options.splitMemoryBudgetBytes)) {
        reject(error,@"Invalid expert mode, split directory/budget or physical tile limit"); return nil;
    }
    if (options.forceExactSplit && !exact) {
        reject(error,@"Lockstep exact fetch requires split-exact mode"); return nil;
    }
    if (options.commitOnlyLo2 && !split) {
        reject(error,@"Commit-only low-plane cache requires split mode"); return nil;
    }
    if (options.exactRecoveryCBLayers &&
        ((!exact && !options.heavyExact) || options.exactRecoveryCBLayers < 10 ||
         options.exactRecoveryCBLayers > Q4_DECODER_LAYERS)) {
        reject(error,@"Event-gated recovery requires exact recovery and 10–40 layers per command"); return nil;
    }
    if (options.exactRecoveryCBWidthMask &&
        (!options.exactRecoveryCBLayers || (options.exactRecoveryCBWidthMask & ~Q4_DECODER_EXACT_EVENT_WIDTH_MASK))) {
        reject(error,@"Exact event widths must be an admitted subset with event recovery enabled"); return nil;
    }
    if ((seedFile && (!split || !seedFile[0])) ||
        (options.heavyExact && options.expertMode != Q4DecoderExpertSplitResearchMidpoint)) {
        reject(error,@"Low-plane seed requires split mode; heavy exact requires research split"); return nil;
    }
    if (split && !validate_sidecar(path,splitPath,exact || options.heavyExact,error)) return nil;
    char why[512] = {0};
    if (packfmt_open(path.fileSystemRepresentation,&_pack,why,sizeof why)) {
        reject(error,[NSString stringWithFormat:@"Invalid pack: %s",why]); return nil;
    }
    _device = device; _queue = [_device newCommandQueue];
    if (!_queue) { reject(error,@"Could not create Metal command queue"); return nil; }
    if (options.b1Affine && !(_b1Affine = q4_affine_b1_pipeline(device,lib,error))) return nil;
    const uint32_t hcMask = (1u << HC_B1_FUSION_COUNT) - 1u;
    const uint32_t hcAffineMask = (1u << HC_B1_DOWN_INJECT_RANK) | (1u << HC_B1_UP_MIX);
    if ((options.b1HCFusions & ~hcMask) || ((options.b1HCFusions & hcAffineMask) && !options.b1Affine)) {
        reject(error,@"Invalid B1 HC fusion options; projection fusion requires B1 affine"); return nil;
    }
    for (unsigned i=0; i<HC_B1_FUSION_COUNT; ++i)
        if ((options.b1HCFusions & (1u << i)) &&
            !(_b1HC[i] = hc_b1_fusion_pipeline(device,lib,i,error))) return nil;
    _layers = [[Q4NativeLayers alloc] initWithPack:_pack config:cfg device:device library:lib
                                     splitExperts:split batchedMoE:options.batchedMoE error:error];
    if (!_layers) return nil;
    if (options.fusedVerifyLayers || (!split && options.batchedAffine)) {
        for (unsigned layer = 0; layer < _layerCount; ++layer) {
            const q4_layer_model *model = [_layers modelAtLayer:layer];
            if (![model->hc prepareVerifyFusionsWithLibrary:lib error:error] ||
                (model->sparse && !q4_sparse_attn_prepare_verify_fusions(model->sparse, lib, error)))
                return nil;
        }
    }
    _edges = [[Q4NativeEdges alloc] initWithPack:_pack device:device library:lib resident:_layers.residentBuffer textConfig:cfg error:error];
    if (!_edges) return nil;
    _finalTailMMAAvailable = options.finalTailMMA && [_edges prepareFinalTailMMAWithLibrary:lib];
    if (split) {
        const uint32_t verifyWidth = MIN(_configuredTileLimit, Q4_NATIVE_TRANSACTION_MAX);
        const uint64_t prefixBytes = options.prefixCommit ?
            [Q4NativeTransaction prefixCapacityBytesForLayers:_layers tokens:verifyWidth] : 0;
        if ((options.prefixCommit && verifyWidth > 1 && !prefixBytes) ||
            prefixBytes > UINT64_MAX - options.splitStateReserveBytes) {
            reject(error,@"Invalid split prefix checkpoint memory requirement"); return nil;
        }
        /* Width two has one state per Delta layer, exactly the ordinary
         * rollback snapshot. Heavy append and verify reuse that same arena
         * and the existing sparse scratch; the base state reserve covers it. */
        if (options.heavyExact) {
            _heavyRollbackBytes = [Q4NativeTransaction prefixCapacityBytesForLayers:_layers tokens:2];
            if (!_heavyRollbackBytes || _heavyRollbackBytes > options.splitStateReserveBytes) {
                reject(error,@"Split state reserve must cover the heavy-exact rollback snapshot"); return nil;
            }
        }
        const NSUInteger readyBytes = options.exactRecoveryCBLayers ? _layerCount*ExpertCount*sizeof(uint32_t) : 0;
        const NSUInteger pageBytes = (NSUInteger)getpagesize();
        const q4_bitcache_options cacheOptions = {.slab = {
            .mem_budget_bytes = options.splitMemoryBudgetBytes, .resident_bytes = _layers.residentBuffer.length,
            .state_bytes = options.splitStateReserveBytes + prefixBytes,
            .scratch_bytes = (readyBytes+pageBytes-1)/pageBytes*pageBytes,
        }, .commands = 8};
        int status = q4_bitcache_open(path.fileSystemRepresentation,splitPath.fileSystemRepresentation,device,&cacheOptions,&_cache);
        if (status) { cache_error(error,@"Opening complete split cache",status); return nil; }
        _cacheSize = q4_bitcache_get_sizes(_cache);
        if (readyBytes) {
            _exactReady = [device newBufferWithLength:readyBytes options:MTLResourceStorageModeShared];
            if (!_exactReady) { reject(error,@"Could not allocate event-gated exact readiness"); return nil; }
        }
        const q4bp_info *f = q4_bitcache_get_format(_cache);
        if (!f->base_verified || f->scope != Q4BP_SCOPE_ALL_LAYERS || f->base_main_layers != _layerCount ||
            _cacheSize.experts_per_layer != ExpertCount || f->geometry.hidden != _edges.hiddenSize ||
            ((exact || options.heavyExact) && (f->geometry.lo_bits == 1 ||
             _cacheSize.low.slots < (uint64_t)_configuredTileLimit*Q4_ROUTER_K))) {
            reject(error,@"Split target geometry or low budget cannot hold one exact layer tile"); return nil;
        }
        if (!exact) {
            _calibratedMidpoint = !options.legacyMidpointGain && f->geometry.scale_format == Q4BP_SCALE_F16 &&
                !memcmp(f->base_pack_id,calibrated_midpoint_pack_id,sizeof calibrated_midpoint_pack_id);
            _highPresent = [device newBufferWithLength:_cacheSize.layers*ExpertCount*sizeof(uint32_t)
                                               options:MTLResourceStorageModeShared];
            if (!_highPresent) { reject(error,@"Could not allocate split high-presence table"); return nil; }
        }
        for (uint32_t layer=0; layer<_layerCount; ++layer) {
            if (q4_bitcache_layer_slot(_cache,layer,false,&_cacheSlots[layer]) || _cacheSlots[layer] != layer) {
                reject(error,@"Split target is missing a dense native text layer"); return nil;
            }
            if (_highPresent)
                for (uint32_t e=0; e<ExpertCount; ++e)
                    ((uint32_t *)_highPresent.contents)[_cacheSlots[layer]*ExpertCount+e] =
                        q4_bitcache_has_expert(_cache,(q4_bitcache_key){_cacheSlots[layer],e});
        }
        if (seedFile) {
            if (!prewarm_lo2(_cache,seedFile,_cacheSlots,&_lo2SeedStartup,error)) return nil;
            _lo2Seeded = YES;
        }
    }
    return self;
}
- (void)dealloc {
    q4_bitcache_release(_prediction);
    if (_cache) q4_bitcache_destroy(_cache);
    _edges = nil; _layers = nil;
    if (_pack) packfmt_close(_pack);
}
- (uint32_t)vocabSize { return _edges.vocabSize; }
- (hc_slice)lastTileHidden { return whole(_lastBuffer); }
- (uint32_t)lastTileCount { return _lastTileCount; }
- (id<MTLCommandQueue>)queue { return _queue; }
- (Q4NativeEdges *)edges { return _edges; }
- (BOOL)lmHeadBuffer:(id<MTLBuffer> *)buffer view:(q4_affine_view *)view {
    packfmt_resident_view v;
    if (!buffer || !view || packfmt_resident(_pack,"lm_head.weight",&v) || !v.is_affine) return NO;
    *buffer = _layers.residentBuffer; *view = v.affine; return YES;
}
- (BOOL)setDFlash2TapCaptureEnabled:(BOOL)enabled error:(NSError **)error {
    if (_pending) return reject(error,@"Cannot change DFlash2 tap capture during verification");
    tap_enable(&_taps,enabled);
    return YES;
}
- (BOOL)getDFlash2TargetTaps:(q4_dflash2_target_taps *)out {
    if (!_capacity) {
        if (out) *out = (q4_dflash2_target_taps){0};
        return NO;
    }
    return tap_snapshot(&_taps,_tileLimit,_edges.hiddenSize,out);
}
- (void)setStepProfilingEnabled:(BOOL)enabled gpuRanges:(BOOL)ranges {
    _profileEnabled = enabled;
    _gpuSamples = nil;
    if (enabled && ranges && [_device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
        for (id<MTLCounterSet> set in _device.counterSets) {
            if (![set.name isEqualToString:MTLCommonCounterSetTimestamp]) continue;
            MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
            d.label = @"Decoder stage timestamps";
            d.counterSet = set;
            d.storageMode = MTLStorageModeShared;
            d.sampleCount = 2*Q4_DECODE_RANGES;
            _gpuSamples = [_device newCounterSampleBufferWithDescriptor:d error:NULL];
            break;
        }
    }
    [self clearStepProfile];
}
- (void)clearStepProfile {
    _profile = (q4_decoder_profile){.gpu_ranges_available = _gpuSamples != nil};
}
- (BOOL)getStepProfile:(q4_decoder_profile *)out {
    if (!out) return NO;
    *out = _profile;
    return _profileEnabled;
}
- (BOOL)getMemoryFootprint:(q4_decoder_memory *)out {
    if (!out) return NO;
    task_vm_info_data_t info = {0};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    const BOOL valid = task_info(mach_task_self(),TASK_VM_INFO,(task_info_t)&info,&count) == KERN_SUCCESS &&
                       count >= TASK_VM_INFO_REV1_COUNT;
    *out = (q4_decoder_memory){
        .metal_allocated_bytes = _device.currentAllocatedSize,
        .process_phys_footprint_bytes = valid ? info.phys_footprint : 0,
        .prefix_checkpoint_bytes = _txn.prefixCheckpointBytes,
        .heavy_rollback_bytes = _heavyRollbackBytes,
        .process_phys_footprint_available = valid,
        .split_high_bytes = _cacheSize.hi_bytes,
        .split_low_bytes = _cacheSize.low.slab_bytes, .split_low_slots = _cacheSize.low.slots,
        .split_cache_charged_bytes = _cacheSize.low.reserved_bytes + _cacheSize.low.metadata_bytes + _cacheSize.low.slab_bytes,
    };
    return YES;
}
- (BOOL)usesCalibratedMidpointGain { return _calibratedMidpoint; }
- (uint32_t)prefillTileLimit { return _tileLimit; }
- (BOOL)getLo2SeedStartup:(q4_decoder_seed_startup *)out {
    if (!out) return NO;
    *out = _lo2SeedStartup;
    return _lo2Seeded;
}
- (BOOL)getSplitRouteTrace:(q4_decoder_route_trace *)out {
    if (!out) return NO;
    *out = _capacity && _trace.verdicts ? _trace : (q4_decoder_route_trace){0};
    return out->verdicts != NULL;
}
- (BOOL)copyCommittedLowLRU:(uint32_t *)keys capacity:(size_t)capacity count:(size_t *)count error:(NSError **)error {
    if (!_options.commitOnlyLo2 || !_cache || !_capacity || _pending)
        return reject(error,@"Committed low LRU readback requires commit-only split decoding");
    const int status = q4_bitcache_copy_ready_lru(_cache,keys,capacity,count);
    return !status || cache_error(error,@"Reading committed low LRU",status);
}
- (uint64_t)profileClock {
    return _profileEnabled ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
}
- (step_encode_timing)beginEncodeTiming {
    return (step_encode_timing){.start = [self profileClock], .prior_ple_ns = _profile.ple_join_ns};
}
- (q4_layer_gpu_range)range:(unsigned)range timing:(step_encode_timing *)timing {
    if (!_gpuSamples) return (q4_layer_gpu_range){0};
    timing->ranges |= UINT64_C(1) << range;
    return (q4_layer_gpu_range){_gpuSamples,range*2,range*2+1};
}
- (void)collectGPU:(id<MTLCommandBuffer>)cb ranges:(uint64_t)ranges {
    if (cb.GPUStartTime > 0 && cb.GPUEndTime >= cb.GPUStartTime) {
        _profile.gpu_elapsed_ns += (uint64_t)((cb.GPUEndTime-cb.GPUStartTime)*1e9);
        ++_profile.gpu_timestamped_buffers;
    }
    if (!ranges) return;
    NSData *data = [_gpuSamples resolveCounterRange:NSMakeRange(0,2*Q4_DECODE_RANGES)];
    if (data.length != 2*Q4_DECODE_RANGES*sizeof(MTLCounterResultTimestamp)) return;
    const MTLCounterResultTimestamp *samples = data.bytes;
    while (ranges) {
        const unsigned r = (unsigned)__builtin_ctzll(ranges);
        ranges &= ranges-1;
        const uint64_t a = samples[2*r].timestamp, b = samples[2*r+1].timestamp;
        if (a && b != MTLCounterErrorValue && b >= a) {
            _profile.gpu_range_ticks[r] += b-a;
            ++_profile.gpu_range_samples[r];
        }
    }
}
- (BOOL)finishCommand:(id<MTLCommandBuffer>)cb snapshot:(q4_bitcache_command *)snapshot
             deferred:(Q4EdgeChunk *)chunk timing:(step_encode_timing)timing error:(NSError **)error {
    if (!cb) return reject(error,@"Could not create decoder command buffer");
    if (timing.start) _profile.cpu_encode_ns += [self profileClock]-timing.start-(_profile.ple_join_ns-timing.prior_ple_ns);
    uint64_t waiting;
    if (chunk) {
        dispatch_semaphore_t finished = dispatch_semaphore_create(0);
        void (^signal)(void) = ^{ dispatch_semaphore_signal(finished); };
        __block NSError *submissionError = nil;
        __block uint64_t submitAt = 0;
        waiting = [self profileClock];
        if (![_edges whenRowsReady:chunk perform:^(NSError *rowError) {
            submissionError = rowError;
            if (!rowError) {
                if (waiting) submitAt = [self profileClock];
                if (snapshot) {
                    const int status = q4_bitcache_submit_notifying(cb,snapshot,NULL,signal);
                    if (!status) return;
                    cache_error(&submissionError,@"Submitting deferred split snapshot",status);
                } else {
                    [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) { (void)completed; signal(); }];
                    [cb commit];
                    return;
                }
            }
            signal();
        } error:error]) return NO;
        dispatch_semaphore_wait(finished,DISPATCH_TIME_FOREVER);
        if (submissionError) {
            if (error) *error = submissionError;
            return NO;
        }
        if (waiting) {
            ++_profile.deferred_buffers;
            _profile.deferred_submit_delay_ns += submitAt-waiting;
        }
    } else if (snapshot && _options.commitOnlyLo2) {
        /* Do not let later canonical prefetch observe a varying subset of
         * GPU pins. The notification runs after cleanup, including on error. */
        dispatch_semaphore_t retired = dispatch_semaphore_create(0);
        const int status = q4_bitcache_submit_notifying(cb,snapshot,NULL,^{ dispatch_semaphore_signal(retired); });
        if (status) return cache_error(error,@"Submitting commit-only split snapshot",status);
        waiting = [self profileClock];
        dispatch_semaphore_wait(retired,DISPATCH_TIME_FOREVER);
    } else {
        if (snapshot) {
            const int status = q4_bitcache_submit(cb,snapshot,NULL);
            if (status) return cache_error(error,@"Submitting split snapshot",status);
        } else [cb commit];
        waiting = [self profileClock];
        [cb waitUntilCompleted];
    }
    if (_profileEnabled) {
        ++_profile.command_buffers;
        ++_profile.gpu_host_waits;
        _profile.gpu_host_wait_ns += [self profileClock]-waiting;
        if (cb.status == MTLCommandBufferStatusCompleted) [self collectGPU:cb ranges:timing.ranges];
    }
    return cb.status == MTLCommandBufferStatusCompleted ||
        reject(error,cb.error.localizedDescription ?: @"Metal decoder did not complete");
}
- (BOOL)waitForPLE:(Q4EdgeChunk *)chunk error:(NSError **)error {
    const uint64_t begin = [self profileClock];
    const BOOL ok = [_edges waitForPLE:chunk error:error];
    if (begin) _profile.ple_join_ns += [self profileClock]-begin;
    return ok;
}

- (BOOL)resetWithCapacity:(uint32_t)capacity error:(NSError **)error {
    _capacity = 0;
    q4_bitcache_release(_prediction); _prediction = NULL;
    _trace = (q4_decoder_route_trace){0};
    _causalValid = NO;
    if (_pending) { [_edges finishChunk:_pending success:NO error:NULL]; _pending = nil; }
    [_txn invalidate];
    _txn = nil; _lastBuffer = nil; _lastTileCount = 0;
    tap_clear(&_taps);
    if (!capacity || capacity > _maxPositions) return reject(error,@"Sequence capacity outside model position limit");
    _pendingHeavyReplay = NO;
    _tileLimit = MIN(_configuredTileLimit,capacity);
    if (![_edges resetSequence]) return reject(error,@"Previous Engram tile still active");
    if (![_layers resetWithCapacity:capacity tileLimit:_tileLimit error:error]) return NO;
    NSUInteger bytes = (NSUInteger)_tileLimit * _edges.hiddenSize * 4 * sizeof(float);
    for (int i=0; i<2; ++i) {
        if (_residual[i].length < bytes) _residual[i] = [_device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!_residual[i]) return reject(error,@"Could not allocate decoder residuals");
    }
    if (_cache) {
        const NSUInteger bytes = (NSUInteger)_layerCount*_tileLimit*sizeof(moe_split_verdict);
        if (_verdictBuffer.length < bytes)
            _verdictBuffer = [_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!_verdictBuffer) return reject(error,@"Could not allocate split route verdicts");
        memcpy(_trace.split_id,q4_bitcache_get_format(_cache)->split_id,sizeof _trace.split_id);
        arc4random_buf(&_trace.nonce,sizeof _trace.nonce);
        _trace.layerStride = _tileLimit;
    }
    _capacity = capacity; _cursor = 0; return YES;
}
- (BOOL)cacheHealthy:(NSError **)error {
    const int status = _cache ? q4_bitcache_io_error(_cache) : 0;
    return !status || cache_error(error,@"Low-plane worker failed",status);
}
- (BOOL)beginTile:(Q4EdgeChunk *)chunk command:(id<MTLCommandBuffer>)cb transaction:(BOOL)transaction
       checkpoint:(BOOL)checkpoint deferred:(BOOL)deferred prefix:(BOOL)prefix timing:(step_encode_timing *)timing error:(NSError **)error {
    if (!cb) return reject(error,@"Could not create tile command buffer");
    if (prefix && ![_edges preparePrefixCommitForChunk:chunk error:error]) return NO;
    if (transaction) {
        if (!_txn) _txn = [[Q4NativeTransaction alloc] initWithLayers:_layers device:_device];
        if (!_txn) return reject(error,@"Could not allocate target transaction");
        if (![_txn begin:cb tokens:chunk.tokenCount capacity:_capacity prefixSnapshots:prefix error:error]) return NO;
    }
    if (checkpoint) {
        const NSUInteger rowBytes = (NSUInteger)_edges.hiddenSize*4*sizeof(float);
        if (!_priorRow) _priorRow = [_device newBufferWithLength:rowBytes options:MTLResourceStorageModePrivate];
        if (!_priorRow) return reject(error,@"Could not checkpoint target hidden row");
        if (_lastBuffer != _priorRow) {
            id<MTLBlitCommandEncoder> blit = cb.blitCommandEncoder;
            if (!blit) return reject(error,@"Could not encode hidden row checkpoint");
            [blit copyFromBuffer:_lastBuffer sourceOffset:(_lastTileCount-1)*rowBytes
                        toBuffer:_priorRow destinationOffset:0 size:rowBytes];
            [blit endEncoding];
        }
    }
    q4_layer_gpu_range range = [self range:Q4_DECODE_RANGE_INGRESS timing:timing];
    id<MTLComputeCommandEncoder> enc = q4_layer_compute_encoder(cb,range,YES,YES);
    if (!enc) return reject(error,@"Could not begin ingress encoder");
    const BOOL ok = [_edges encodeIngress:enc chunk:chunk output:whole(_residual[0]) error:error];
    [enc endEncoding];
    return ok && (deferred || [self waitForPLE:chunk error:error]);
}
- (BOOL)prepareLayer:(unsigned)layer chunk:(Q4EdgeChunk *)chunk command:(id<MTLCommandBuffer>)cb
               model:(q4_layer_model *)bound frame:(q4_layer_frame *)frame residual:(unsigned *)cur
          plePending:(BOOL *)plePending timing:(step_encode_timing *)timing error:(NSError **)error {
    const q4_layer_model *model = [_layers modelAtLayer:layer];
    if (!model) return reject(error,@"Decoder layer unavailable");
    *bound = *model;
    if (![_layers prepareFrame:frame layer:layer tokens:chunk.tokenCount capacity:_capacity error:error]) return NO;
    if (bound->ple) {
        if (plePending && *plePending) {
            if (![self waitForPLE:chunk error:error]) return NO;
            *plePending = NO;
        }
        const NSUInteger bytes = [_edges pleWorkspaceBytesForChunk:chunk layer:layer];
        if (bytes > _pleWork.length) _pleWork = [_device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!bytes || !_pleWork) return reject(error,@"Could not allocate PLE workspace");
        q4_layer_gpu_range range = [self range:Q4_DECODE_RANGE_PLE timing:timing];
        id<MTLComputeCommandEncoder> enc = q4_layer_compute_encoder(cb,range,YES,YES);
        if (!enc) return reject(error,@"Could not begin PLE encoder");
        const BOOL ok = [_edges encodePLE:enc chunk:chunk layer:layer hidden:whole(_residual[*cur])
                                  output:whole(_residual[*cur^1]) workspace:whole(_pleWork) error:error];
        [enc endEncoding];
        if (!ok) return NO;
        *cur ^= 1; bound->ple = NULL;
    }
    return YES;
}
- (BOOL)encodeHead:(id<MTLCommandBuffer>)cb tokens:(uint32_t)n logits:(BOOL)logits greedy:(BOOL)greedy
            verify:(BOOL)verify result:(tile_result *)result timing:(step_encode_timing *)timing error:(NSError **)error {
    if (!verify && !logits && !greedy) return YES;
    q4_layer_gpu_range range = [self range:Q4_DECODE_RANGE_HEAD timing:timing];
    id<MTLComputeCommandEncoder> enc = q4_layer_compute_encoder(cb,range,YES,YES);
    if (!enc) return reject(error,@"Could not begin output encoder");
    const hc_slice hidden = whole(_residual[result->residual]);
    if (verify) {
        id<MTLBuffer> __autoreleasing captured = nil;
        Q4EdgeTailDispatches dispatches = 0;
        result->decisions = [_edges encodeGreedyRows:enc hidden:hidden tokenCount:n logits:logits ? &captured : NULL
                                        dispatches:_profileEnabled ? &dispatches : NULL error:error];
        result->verificationLogits = captured;
        if (dispatches & Q4EdgeFinalHCUpMMA) ++_profile.final_hc_up_mma_dispatches;
        if (dispatches & Q4EdgeLMHeadMMA) ++_profile.lm_head_mma_dispatches;
    } else {
        uint32_t row = n-1;
        result->output = [_edges encodeOutput:enc hidden:hidden tokenCount:n logitsRows:logits ? &row : NULL
                                       count:logits ? 1 : 0 greedyLast:greedy error:error];
    }
    [enc endEncoding];
    return verify ? result->decisions != nil : result->output != nil;
}
- (moe_split_buffers)splitAtLayer:(unsigned)layer ready:(id<MTLBuffer>)ready {
    const uint32_t slot = _cacheSlots[layer];
    const NSUInteger offset = (NSUInteger)slot*_cacheSize.experts_per_layer*sizeof(uint32_t);
    return (moe_split_buffers){
        .high = q4_bitcache_hi_layer_buffer(_cache, slot), .low = q4_bitcache_lo_buffer(_cache),
        .ready = ready, .verdicts = _verdictBuffer,
        .high_offset = 0, .ready_offset = offset,
        .verdicts_offset = (NSUInteger)layer*_tileLimit*sizeof(moe_split_verdict),
        .layer = layer, .low_slots = (q4_u32)_cacheSize.low.slots, .geometry = &q4_bitcache_get_format(_cache)->geometry,
        .policy = _highPresent ? MOE_SPLIT_RESEARCH_ACTUAL_MISSES : MOE_SPLIT_BOUNDED_BOTTOM,
        .high_present = _highPresent, .high_present_offset = _highPresent ? offset : 0,
        .midpoint_gain = _calibratedMidpoint ? q4bp_qwen4_hi2_miss_gain(layer) : 1.0f,
    };
}
- (BOOL)inspectSplit:(q4_bitcache_command *)snapshot tokens:(uint32_t)n recovery:(BOOL)recovery
              guarded:(BOOL *)guarded error:(NSError **)error {
    if (![self cacheHealthy:error]) return NO;
    const moe_split_verdict *verdicts = _verdictBuffer.contents;
    q4_bitcache_key keys[Q4_DECODER_MAX_TILE*Q4_ROUTER_K];
    BOOL heavyTile = NO;
    for (unsigned layer=0; layer<_layerCount; ++layer) {
        uint64_t misses = 0;
        BOOL replay = NO;
        uint64_t heavyRows = 0;
        for (unsigned t=0; t<n; ++t) {
            const moe_split_verdict *v = verdicts+layer*_tileLimit+t;
            const uint32_t missing = v->missing_mask, midpoint = v->midpoint_mask, retry = v->replay_mask;
            if (v->layer != layer || v->token != t || missing >= (1u << Q4_ROUTER_K) ||
                (midpoint | retry) != missing || (midpoint & retry) || (!_highPresent && midpoint) ||
                (retry && midpoint) || (recovery && missing))
                return reject(error,@"Invalid split policy verdict");
            replay |= retry != 0;
            if (_highPresent && !recovery && (_options.heavyExact || _profileEnabled))
                heavyRows += heavy_token_layer(missing);
            for (unsigned k=0; k<Q4_ROUTER_K; ++k) {
                if (v->ids[k] >= _cacheSize.experts_per_layer) return reject(error,@"Split route outside checked geometry");
                keys[t*Q4_ROUTER_K+k] = (q4_bitcache_key){_cacheSlots[layer],v->ids[k]};
                const BOOL miss = (missing & (1u<<k)) != 0;
                misses += miss;
                if (_profileEnabled && !recovery) {
                    ++_profile.split_rank_routes[k];
                    _profile.split_rank_misses[k] += miss;
                    _profile.split_rank_midpoints[k] += (midpoint & (1u<<k)) != 0;
                }
            }
        }
        if (snapshot) {
            q4_bitcache_matches result;
            const int status = q4_bitcache_count_matches(snapshot,keys,n*Q4_ROUTER_K,&result);
            if (status) return cache_error(error,@"Checking realized split routes",status);
            if (result.misses != misses) return reject(error,@"Metal verdict disagrees with immutable readiness snapshot");
        }
        if (replay) {
            if (_highPresent) return reject(error,@"Research split hit malformed metadata or absent high data");
            *guarded = YES;
            break; /* Downstream route IDs were computed from invalid output. */
        }
        if (_profileEnabled && _highPresent && !recovery) {
            ++_profile.split_layer_steps;
            _profile.split_token_layer_steps += n;
            _profile.heavy_layer_steps += heavyRows != 0;
            _profile.heavy_token_layer_steps += heavyRows;
        }
        heavyTile |= heavyRows != 0;
    }
    if (_profileEnabled && heavyTile) ++_profile.heavy_candidate_tiles;
    if (_options.heavyExact && heavyTile) *guarded = YES;
    return YES;
}
- (BOOL)sealRecoveryLayer:(unsigned)layer work:(id<MTLBuffer>)work tokens:(uint32_t)n
                   snapshot:(q4_bitcache_command **)snapshot error:(NSError **)error {
    moe_workspace layout;
    if (!moe_workspace_layout(([_layers modelAtLayer:layer])->moe,n,&layout))
        return reject(error,@"Could not locate recovery router output");
    const q4_router_topk *routes = (const void *)((const uint8_t *)work.contents+layout.topk);
    q4_bitcache_key keys[Q4_NATIVE_TRANSACTION_MAX*Q4_ROUTER_K];
    for (unsigned t=0; t<n; ++t)
        for (unsigned k=0; k<Q4_ROUTER_K; ++k) keys[t*Q4_ROUTER_K+k] = (q4_bitcache_key){_cacheSlots[layer],routes[t].ids[k]};
    int status = q4_bitcache_begin(_cache,snapshot);
    if (status) return cache_error(error,@"Beginning exact layer snapshot",status);
    const uint64_t joining = [self profileClock];
    status = q4_bitcache_freeze_exact(*snapshot,keys,n*Q4_ROUTER_K);
    if (joining) {
        _profile.cache_join_ns += [self profileClock]-joining;
        const q4_bitcache_stats stats = q4_bitcache_get_stats(*snapshot);
        _profile.exact_pread_calls += stats.pread_calls;
        _profile.exact_pread_bytes += stats.pread_bytes;
    }
    return !status || cache_error(error,@"Reading exact routed experts",status);
}
- (BOOL)finishRecoveryCommand:(id<MTLCommandBuffer>)cb snapshot:(q4_bitcache_command *)snapshot
                       timing:(step_encode_timing)timing error:(NSError **)error {
    const uint64_t before = _profile.command_buffers;
    const BOOL ok = [self finishCommand:cb snapshot:snapshot deferred:nil timing:timing error:error];
    _profile.exact_recovery_buffers += _profile.command_buffers-before;
    return ok;
}
- (BOOL)finishEventRecovery:(id<MTLCommandBuffer>)cb routerEvent:(id<MTLSharedEvent>)routerEvent
                   lowEvent:(id<MTLSharedEvent>)lowEvent first:(unsigned)first end:(unsigned)end
                       work:(id<MTLBuffer> const *)work tokens:(uint32_t)n timing:(step_encode_timing)timing error:(NSError **)error {
    if (timing.start) _profile.cpu_encode_ns += [self profileClock]-timing.start-(_profile.ple_join_ns-timing.prior_ple_ns);
    const NSUInteger rowBytes = _cacheSize.experts_per_layer*sizeof(uint32_t);
    q4_bitcache_command *pins = NULL;
    BOOL staged = YES;
    [cb commit];
    @try {
        for (unsigned layer=first; layer<end; ++layer) {
            const uint64_t begin = [self profileClock], value = layer+1;
            /* A failed GPU command may never signal, and a deferred event
             * may stall without reaching terminal status. Bound the stage
             * wait (2 s), checking the command error every 25 ms. */
            BOOL arrived = NO;
            for (unsigned attempt=0; attempt<80 && cb.status < MTLCommandBufferStatusCompleted; ++attempt)
                if ((arrived = [routerEvent waitUntilSignaledValue:value timeoutMS:25])) break;
            const uint64_t publishedFrom = [self profileClock];
            if (begin) {
                ++_profile.exact_route_waits;
                _profile.exact_route_wait_ns += publishedFrom-begin;
            }
            if (!arrived) {
                staged = reject(error,cb.error.localizedDescription ?: @"Timed out waiting for the exact router event");
                break;
            }

            /* This milestone follows the previous expert encoder. The GPU
             * is now blocked on lowEvent, so the previous slots can be
             * recycled before pinning the current layer, even at minimum
             * capacity. Keep the current pins until the next milestone. */
            q4_bitcache_release(pins); pins = NULL;
            if (![self sealRecoveryLayer:layer work:work[layer] tokens:n snapshot:&pins error:error]) {
                staged = NO;
                break;
            }
            const NSUInteger offset = _cacheSlots[layer]*rowBytes;
            id<MTLBuffer> frozen = q4_bitcache_ready_buffer(pins);
            memcpy((uint8_t *)_exactReady.contents+offset,(const uint8_t *)frozen.contents+offset,rowBytes);
            lowEvent.signaledValue = value;
            if (publishedFrom) {
                ++_profile.exact_recovery_layer_steps;
                _profile.exact_low_publication_ns += [self profileClock]-publishedFrom;
            }
        }
    } @finally {
        /* On an IO error, unpublished rows retain the invalid sentinel and
         * bounded-bottom expert dispatches cannot read any low slot there.
         * Drain the command before unpinning or returning the first error. */
        if (lowEvent.signaledValue < end) lowEvent.signaledValue = end;
        const uint64_t waiting = [self profileClock];
        [cb waitUntilCompleted];
        q4_bitcache_release(pins);
        if (waiting) {
            ++_profile.exact_recovery_buffers;
            ++_profile.command_buffers;
            ++_profile.gpu_host_waits;
            _profile.gpu_host_wait_ns += [self profileClock]-waiting;
            if (cb.status == MTLCommandBufferStatusCompleted) [self collectGPU:cb ranges:timing.ranges];
        }
    }
    return staged && (cb.status == MTLCommandBufferStatusCompleted ||
        reject(error,cb.error.localizedDescription ?: @"Metal event-gated recovery did not complete"));
}
- (BOOL)runTile:(Q4EdgeChunk *)chunk taps:(id<MTLBuffer>)taps logits:(BOOL)logits greedy:(BOOL)greedy
         verify:(BOOL)verify transaction:(BOOL)transaction recovery:(BOOL)recovery result:(tile_result *)result
        guarded:(BOOL *)guarded error:(NSError **)error {
    const hc_tile tile = {chunk.tokenCount,_edges.hiddenSize,_edges.rmsEpsilon};
    const uint32_t widths = _options.exactRecoveryCBWidthMask ?: Q4_DECODER_EXACT_EVENT_WIDTH_MASK;
    const unsigned segment = recovery && (verify || tile.tokens == 1) &&
        tile.tokens < Q4_DECODER_EXACT_EVENT_WIDTH_COUNT && (widths & (1u << tile.tokens)) ?
        _options.exactRecoveryCBLayers : 0;
    id<MTLSharedEvent> routerEvent = nil, lowEvent = nil;
    id<MTLBuffer> routeWork[Q4_DECODER_LAYERS];
    unsigned segmentFirst = 0;
    if (segment) {
        routerEvent = [_device newSharedEvent]; lowEvent = [_device newSharedEvent];
        if (!routerEvent || !lowEvent) return reject(error,@"Could not create exact recovery events");
        memset(_exactReady.contents,0xff,_exactReady.length);
    }
    q4_bitcache_command *snapshot = NULL;
    @try {
        if (_cache && !recovery) {
            if (_options.commitOnlyLo2) {
                /* Only committed predictions can be pending here. A draft
                 * taking longer must not expose a different READY subset. */
                const uint64_t joining = [self profileClock];
                const int status = q4_bitcache_wait_io_idle(_cache);
                if (joining) _profile.cache_join_ns += [self profileClock]-joining;
                if (status) return cache_error(error,@"Fencing committed low-plane reads",status);
            }
            snapshot = _prediction; _prediction = NULL;
            int status = snapshot ? 0 : q4_bitcache_begin(_cache,&snapshot);
            if (!status) status = q4_bitcache_freeze(snapshot,0,_layerCount);
            if (status) return cache_error(error,@"Freezing causal split readiness",status);
        }
        step_encode_timing timing = [self beginEncodeTiming];
        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        if (!cb) return reject(error,@"Could not create tile command buffer");
        if (snapshot) {
            const int status = q4_bitcache_encode_wait(cb,snapshot);
            if (status) return cache_error(error,@"Binding split readiness",status);
        }
        const BOOL prefix = verify && _options.prefixCommit && chunk.tokenCount>1;
        const BOOL checkpoint = verify && (!recovery || _options.forceExactSplit);
        if (![self beginTile:chunk command:cb transaction:transaction checkpoint:checkpoint
                    deferred:_options.deferredEngram prefix:prefix timing:&timing error:error]) return NO;
        if (_profileEnabled && recovery) ++_profile.exact_recovery_tiles;
        BOOL plePending = recovery && _options.deferredEngram;
        unsigned tapSlot = 0, cur = 0;
        for (unsigned layer=0; layer<_layerCount; ++layer) {
            q4_layer_model model;
            q4_layer_frame frame = {0};
            if (![self prepareLayer:layer chunk:chunk command:cb model:&model frame:&frame residual:&cur
                         plePending:&plePending timing:&timing error:error]) return NO;
            if (prefix) [_txn bindPrefixFrame:&frame layer:layer];
            hc_slice read = {0};
            if (taps && tapSlot<Q4_DFLASH2_TAP_COUNT && layer==tap_layers[tapSlot])
                read = (hc_slice){taps,tapSlot++*tap_stride(_tileLimit,tile.hidden)};
            const unsigned rangeID = Q4_DECODE_RANGE_LAYER0+layer;
            q4_layer_gpu_range range = [self range:rangeID timing:&timing];
            if (segment) {
                q4_layer_gpu_range routerRange = range;
                routerRange.end = MTLCounterDontSample;
                if (!q4_layer_encode_router(cb,&model,&frame,tile,_cursor,whole(_residual[cur]),read,routerRange,error)) return NO;
                routeWork[layer] = frame.moe_work;
                /* The router-to-low handshake owns the shared MoE scratch
                 * until the CPU has gathered routes for every tile row. */
                [cb encodeSignalEvent:routerEvent value:layer+1];
                [cb encodeWaitForEvent:lowEvent value:layer+1];
                moe_split_buffers split = [self splitAtLayer:layer ready:_exactReady];
                /* Failed publication drains with no routed low or midpoint
                 * reads, even in a heavy-exact research replay. */
                split.policy = MOE_SPLIT_BOUNDED_BOTTOM;
                split.high_present = nil;
                split.high_present_offset = 0;
                range.start = MTLCounterDontSample;
                if (!q4_layer_encode_routed(cb,&model,&frame,tile,whole(_residual[cur^1]),&split,_options.batchedMoE,range,error)) return NO;
                if (layer+1 != _layerCount && layer+1-segmentFirst == segment) {
                    if (![self finishEventRecovery:cb routerEvent:routerEvent lowEvent:lowEvent first:segmentFirst
                                               end:layer+1 work:routeWork tokens:tile.tokens timing:timing error:error]) return NO;
                    segmentFirst = layer+1;
                    timing = [self beginEncodeTiming];
                    cb = [_queue commandBuffer];
                    if (!cb) return reject(error,@"Could not create next event-gated command buffer");
                }
            } else if (recovery) {
                if (!q4_layer_encode_router(cb,&model,&frame,tile,_cursor,whole(_residual[cur]),read,range,error) ||
                    ![self finishRecoveryCommand:cb snapshot:NULL timing:timing error:error] ||
                    ![self sealRecoveryLayer:layer work:frame.moe_work tokens:tile.tokens snapshot:&snapshot error:error]) return NO;
                timing = [self beginEncodeTiming];
                if (_profileEnabled) ++_profile.exact_recovery_layer_steps;
                cb = [_queue commandBuffer];
                if (!cb) return reject(error,@"Could not create exact expert command buffer");
                const int status = q4_bitcache_encode_wait(cb,snapshot);
                if (status) return cache_error(error,@"Binding exact layer snapshot",status);
                const moe_split_buffers split = [self splitAtLayer:layer ready:q4_bitcache_ready_buffer(snapshot)];
                range = [self range:rangeID timing:&timing];
                if (!q4_layer_encode_routed(cb,&model,&frame,tile,whole(_residual[cur^1]),&split,_options.batchedMoE,range,error)) return NO;
                if (layer+1 != _layerCount) {
                    if (![self finishRecoveryCommand:cb snapshot:snapshot timing:timing error:error]) return NO;
                    q4_bitcache_release(snapshot); snapshot = NULL;
                    timing = [self beginEncodeTiming];
                    cb = [_queue commandBuffer];
                    if (!cb) return reject(error,@"Could not create exact router command buffer");
                }
            } else {
                moe_split_buffers split;
                if (snapshot) split = [self splitAtLayer:layer ready:q4_bitcache_ready_buffer(snapshot)];
                if (!q4_layer_encode_mode(cb,&model,&frame,tile,_cursor,whole(_residual[cur]),whole(_residual[cur^1]),read,
                                          snapshot ? &split : NULL,_options.batchedMoE,range,error))
                    return NO;
            }
            cur ^= 1;
        }
        result->residual = cur;
        if (plePending && ![self waitForPLE:chunk error:error]) return NO;
        const uint64_t affineBeforeHead = _profile.b1_affine_dispatches;
        if (![self encodeHead:cb tokens:tile.tokens logits:logits greedy:greedy verify:verify
                       result:result timing:&timing error:error]) return NO;
        _profile.b1_affine_head_range_dispatches += _profile.b1_affine_dispatches-affineBeforeHead;
        const BOOL ok = segment ? [self finishEventRecovery:cb routerEvent:routerEvent lowEvent:lowEvent first:segmentFirst
                                                       end:_layerCount work:routeWork tokens:tile.tokens timing:timing error:error] :
                         recovery ? [self finishRecoveryCommand:cb snapshot:snapshot timing:timing error:error] :
                                    [self finishCommand:cb snapshot:snapshot deferred:_options.deferredEngram ? chunk : nil
                                                 timing:timing error:error];
        if (ok && segment && _profileEnabled) ++_profile.exact_event_width_tiles[tile.tokens];
        if (ok && prefix && ![_txn sealPrefixAfterCommand:cb error:error]) return NO;
        return ok && (!_cache || [self inspectSplit:recovery ? NULL : snapshot tokens:tile.tokens
                                           recovery:recovery guarded:guarded error:error]);
    } @finally {
        q4_bitcache_release(snapshot);
    }
}
- (void)enqueueCausalPrediction {
    if (!_causalValid) return;
    q4_bitcache_release(_prediction); _prediction = NULL;
    if (!q4_bitcache_begin(_cache,&_prediction))
        (void)q4_bitcache_prefetch(_prediction,_causalKeys,RouteKeysPerToken); /* backpressure is not a wait */
}
- (void)prefetchCommittedRoutes {
    if (!_cache || _options.forceExactSplit || !_trace.committed || !_trace.verdicts) return;
    for (unsigned l=0; l<_layerCount; ++l) {
        const moe_split_verdict *v = _trace.verdicts+l*_tileLimit+_trace.tokenCount-1;
        for (unsigned k=0; k<Q4_ROUTER_K; ++k)
            _causalKeys[l*Q4_ROUTER_K+k] = (q4_bitcache_key){_cacheSlots[l],v->ids[k]};
    }
    _causalValid = YES;
    [self enqueueCausalPrediction];
}
- (BOOL)rollbackTile:(NSError **)error {
    step_encode_timing timing = [self beginEncodeTiming];
    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    if (![_txn rollback:cb error:error]) return NO;
    const uint64_t before = _profile.command_buffers;
    const BOOL ok = [self finishCommand:cb snapshot:NULL deferred:nil timing:timing error:error];
    _profile.rollback_buffers += _profile.command_buffers-before;
    return ok;
}
- (BOOL)tile:(const uint32_t *)ids count:(uint32_t)n logits:(float *)logits greedy:(uint32_t *)greedy
    verifying:(uint32_t *)targets forceExact:(BOOL)forceExact error:(NSError **)error {
    _trace.verdicts = NULL; _trace.committed = NO;
    if (![self cacheHealthy:error]) return NO;
    forceExact |= _options.forceExactSplit;
    Q4EdgeChunk *chunk = [_edges beginChunkWithTokenIDs:ids count:n validMask:NULL
                                           deferredRows:_options.deferredEngram error:error];
    if (!chunk) return NO; /* Engram I/O starts before any encoder. */
    const BOOL previousBatch = q4_affine_set_batch_enabled(_options.batchedAffine);
    /* Only the resident target owns this opt-in approximation. MTP and split
     * recovery use the same layer encoders but retain their existing projections. */
    const BOOL previousDense = q4_affine_set_dense_mma_enabled(_options.denseMMA && n >= 4 && n <= 8);
    const q4_affine_b1_scope b1 = {_b1Affine, _profileEnabled ? &_profile.b1_affine_dispatches : NULL};
    const q4_affine_b1_scope *previousB1 = q4_affine_set_b1_scope(n == 1 && _b1Affine ? &b1 : NULL);
    const hc_b1_fusion_scope fusion = {
        .pipeline={_b1HC[HC_B1_DOWN_INJECT_RANK],_b1HC[HC_B1_UP_MIX],_b1HC[HC_B1_COMBINE_NORM]},
        .dispatches=_profileEnabled ? _profile.b1_hc_fusion_dispatches : NULL};
    const hc_b1_fusion_scope *previousHC = hc_set_b1_fusion_scope(
        n == 1 && _options.b1HCFusions ? &fusion : NULL);
    @try {
        const BOOL recoveringMode = _options.expertMode == Q4DecoderExpertSplitExact || _options.heavyExact;
        const BOOL transaction = targets || (recoveringMode && _cursor);
        id<MTLBuffer> taps = _taps.enabled ? tap_prepare(&_taps,_device,targets != NULL,_tileLimit,_edges.hiddenSize) : nil;
        if (_taps.enabled && !taps) return reject(error,@"Could not allocate DFlash2 attention reads");
        tile_result result = {0};
        BOOL guarded = NO;
        if (![self runTile:chunk taps:taps logits:logits != NULL greedy:greedy != NULL verify:targets != NULL
               transaction:transaction recovery:forceExact result:&result guarded:&guarded error:error]) return NO;
        const BOOL heavyReplay = guarded && _options.heavyExact;
        if (guarded) {
            if (_profileEnabled) ++_profile.split_replays;
            if (_profileEnabled && heavyReplay) ++_profile.heavy_replay_tiles;
            if (![_edges finishChunk:chunk success:NO error:error]) return NO;
            chunk = nil;
            if (transaction) {
                if (![self rollbackTile:error]) return NO;
            } else if (![_layers resetWithCapacity:_capacity tileLimit:_tileLimit error:error]) return NO;
            const uint64_t joining = [self profileClock];
            const int status = q4_bitcache_wait_io_idle(_cache);
            if (joining) _profile.cache_join_ns += [self profileClock]-joining;
            if (status) return cache_error(error,@"Draining low reads for exact recovery",status);
            chunk = [_edges beginChunkWithTokenIDs:ids count:n validMask:NULL
                                      deferredRows:_options.deferredEngram error:error];
            if (!chunk) return NO;
            result = (tile_result){0}; guarded = NO;
            /* runTile rebuilds the frame after rollback; keep the same HC
             * scope for the replay, but distinguish the second dispatch dose. */
            const BOOL countHCReplay = heavyReplay && n == 1 && _options.b1HCFusions && _profileEnabled;
            uint64_t hcBefore[HC_B1_FUSION_COUNT];
            if (countHCReplay) memcpy(hcBefore,_profile.b1_hc_fusion_dispatches,sizeof hcBefore);
            if (![self runTile:chunk taps:taps logits:logits != NULL greedy:greedy != NULL verify:targets != NULL
                   transaction:transaction recovery:YES result:&result guarded:&guarded error:error]) return NO;
            if (guarded) return reject(error,@"Exact split recovery still needs replay");
            if (countHCReplay)
                for (unsigned i=0; i<HC_B1_FUSION_COUNT; ++i)
                    _profile.b1_hc_heavy_replay_dispatches[i] += _profile.b1_hc_fusion_dispatches[i]-hcBefore[i];
        } else if (_cache && _profileEnabled && !forceExact) ++_profile.fast_split_tiles;
        if (targets) {
            memcpy(targets,result.decisions.contents,n*sizeof(*targets));
            if (!_options.prefixCommit) memcpy(_ids,ids,n*sizeof(*ids));
            _pendingHeavyReplay = heavyReplay;
            _pending = chunk;
        } else {
            if (transaction && ![_txn commit:error]) return NO;
            if (![_edges finishChunk:chunk success:YES error:error]) return NO;
        }
        chunk = nil;
        if (logits) {
            id<MTLBuffer> output = targets ? result.verificationLogits : result.output.logits;
            memcpy(logits,output.contents,(size_t)(targets ? n : 1)*_edges.vocabSize*sizeof(float));
        }
        if (greedy) memcpy(greedy,result.output.greedy.contents,sizeof *greedy);
        _lastBuffer = _residual[result.residual]; _lastTileCount = n;
        if (taps) tap_record(&_taps,targets != NULL,_cursor,n);
        if (_cache) {
            _trace.firstToken = _cursor; _trace.tokenCount = n; ++_trace.ordinal;
            _trace.verdicts = _verdictBuffer.contents; _trace.committed = targets == NULL;
            if (_trace.committed) [self prefetchCommittedRoutes];
        }
        if (_profileEnabled) { ++_profile.tiles; ++_profile.tile_rows[n]; }
        return YES;
    } @finally {
        q4_affine_set_batch_enabled(previousBatch);
        q4_affine_set_dense_mma_enabled(previousDense);
        q4_affine_set_b1_scope(previousB1);
        hc_set_b1_fusion_scope(previousHC);
        if (chunk) [_edges finishChunk:chunk success:NO error:NULL];
    }
}
- (BOOL)appendTiles:(const uint32_t *)ids count:(uint32_t)n logits:(float *)logits greedy:(uint32_t *)greedy
          forceExact:(BOOL)forceExact error:(NSError **)error {
    if (_pending || !ids || !n || !_capacity || n > _capacity-_cursor) return reject(error,@"Invalid append, pending verification or insufficient sequence capacity");
    for (uint32_t start=0; start<n;) @autoreleasepool {
        uint32_t count = MIN(_tileLimit,n-start); BOOL last = count==n-start;
        if (![self tile:ids+start count:count logits:last ? logits : NULL greedy:last ? greedy : NULL
               verifying:NULL forceExact:forceExact error:error]) {
            [_txn invalidate];
            _capacity = 0; return NO; /* Some layer state may have advanced; force reset. */
        }
        _cursor += count; start += count;
    }
    return YES;
}
- (BOOL)append:(const uint32_t *)ids count:(uint32_t)n logits:(float *)logits greedy:(uint32_t *)greedy error:(NSError **)error {
    const uint64_t begin = [self profileClock];
    @try { return [self appendTiles:ids count:n logits:logits greedy:greedy forceExact:NO error:error]; }
    @finally { if (begin) _profile.host_wall_ns += [self profileClock]-begin; }
}
- (BOOL)verifyInputs:(const uint32_t *)ids count:(uint32_t)n argmax:(uint32_t *)rows error:(NSError **)error {
    return [self verifyInputs:ids count:n argmax:rows logits:NULL error:error];
}

- (BOOL)verifyInputs:(const uint32_t *)ids count:(uint32_t)n argmax:(uint32_t *)rows
               logits:(float *)logits error:(NSError **)error {
    if (_options.commitOnlyLo2)
        return reject(error,@"Commit-only low-plane cache requires canonical appends, not speculative verification");
    if (!_cursor || !_capacity || _pending || !rows || !ids || !n || n > Q4_SPARSE_ATTN_SPECULATION_MAX ||
        n > _tileLimit || n > _capacity-_cursor) return reject(error,@"Verify requires a committed prefix and room for 1–8 inputs");
    const uint64_t begin = [self profileClock];
    const BOOL ok = [self tile:ids count:n logits:logits greedy:NULL verifying:rows forceExact:NO error:error];
    if (!ok) { [_txn invalidate]; _capacity = 0; }
    if (begin) _profile.host_wall_ns += [self profileClock]-begin;
    return ok;
}
- (BOOL)resolveTargetPrefix:(uint32_t)keep error:(NSError **)error {
    uint32_t n = _pending.tokenCount;
    if (!n || !_capacity || keep>n) return reject(error,@"No such pending target prefix");
    Q4EdgeChunk *chunk = _pending; _pending = nil;
    _lastResolveReplayed = NO;
    const BOOL replayExactPrefix = _pendingHeavyReplay;
    _pendingHeavyReplay = NO;
    if (![self cacheHealthy:error]) {
        [_edges finishChunk:chunk success:NO error:NULL];
        [_txn invalidate]; _capacity = 0; return NO;
    }
    if (keep == n) {
        const BOOL ok = [_txn commit:error];
        if (![_edges finishChunk:chunk success:ok error:ok ? error : NULL] || !ok) { _capacity = 0; return NO; }
        tap_resolve(&_taps,keep);
        _cursor += n;
        _trace.committed = _trace.verdicts != NULL;
        [self prefetchCommittedRoutes];
        return YES;
    }
    if (_options.prefixCommit && keep) {
        step_encode_timing timing = [self beginEncodeTiming];
        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        const uint64_t before = _profile.command_buffers;
        BOOL ok = [_txn restorePrefix:keep command:cb error:error] &&
            [_edges encodePrefixHistory:chunk keep:keep command:cb error:error] &&
            [self finishCommand:cb snapshot:NULL deferred:nil timing:timing error:error];
        _profile.prefix_restore_buffers += _profile.command_buffers-before;
        if (ok) ok = [_edges finishChunk:chunk keepingPrefix:keep error:error];
        if (!ok) {
            [_edges finishChunk:chunk success:NO error:NULL];
            [_txn invalidate]; _capacity = 0; return NO;
        }
        _lastTileCount = keep;
        tap_resolve(&_taps,keep);
        _cursor += keep;
        if (_trace.verdicts) {
            _trace.tokenCount = keep; _trace.committed = YES;
            [self prefetchCommittedRoutes];
        }
        return YES;
    }
    const BOOL ok = [self rollbackTile:error];
    if (![_edges finishChunk:chunk success:NO error:ok ? error : NULL] || !ok) { _capacity = 0; return NO; }
    _lastBuffer = _priorRow; _lastTileCount = 1;
    tap_resolve(&_taps,0);
    _trace.verdicts = NULL; _trace.committed = NO;
    if (!keep || !replayExactPrefix) [self enqueueCausalPrediction];
    if (!keep) return YES;
    /* The exact verify already drained all pending low IO. Do not prefetch
     * another approximate snapshot or replace the accepted exact prefix. */
    if (![self appendTiles:_ids count:keep logits:NULL greedy:NULL forceExact:replayExactPrefix error:error]) return NO;
    _lastResolveReplayed = YES;
    if (_profileEnabled && replayExactPrefix) ++_profile.exact_prefix_replay_tiles;
    if (_profileEnabled) ++_profile.prefix_replay_tiles; /* keep < verified width <= physical tile limit */
    return YES;
}
- (BOOL)resolveKeeping:(uint32_t)keep error:(NSError **)error {
    const uint64_t begin = [self profileClock];
    @try { return [self resolveTargetPrefix:keep error:error]; }
    @finally { if (begin) _profile.host_wall_ns += [self profileClock]-begin; }
}
@end
