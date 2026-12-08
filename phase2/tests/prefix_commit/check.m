/* Independent end-to-end regression for replay-free speculative prefix retention on the REAL resident 40-layer target.
 *
 *   prefix_check selftest
 *   prefix_check legacy|commit PACK PROMPTS_JSON [--tiers matrix,chain,long] [--quick] [--tol X] [--tol-legacy X]
 *                [--chain-tol X] [--dump DIR | --compare DIR] [--deadline-s N] [--matrix-key K] [--long-key K]
 *                [--long-ks 0,2,3,7,8] [--no-dense] [--no-deferred] [--b1-affine]
 *
 * One resident decoder per process (the pack is ~30 GB). `legacy` builds the decoder with prefixCommit=NO (rollback then
 * replay the kept ids), `commit` with prefixCommit=YES. Both modes run the SAME cases on the same real prompt tokens:
 *
 *   case (P, n, k): reset, append P real prompt tokens, verifyInputs X[0..n), resolveKeeping k immediately, then capture
 *     the published DFlash2 taps and lastTileHidden, then append two real follow tokens one at a time with the full
 *     next-step logits (and taps/hidden after each). Everything is compared with
 *       (a) an in-process CLEAN reference: reset, append P, append X[0..k) as one tile, same two follow tokens;
 *       (b) in `commit` mode with --compare DIR, the `legacy` process' dump of the same case (cross-process);
 *       (c) a wrong-state control: the candidate must differ from the clean state with k+-1 kept tokens by far more
 *           than the tolerance, otherwise the comparison could not detect a wrong restore.
 *   counters of the resolve itself (profile cleared right before) must show: keep==n 0 command buffers; keep==0 one
 *   rollback buffer; 0<keep<n in commit mode ONE restore buffer, ONE host wait, ZERO forward tiles and
 *   prefix_replay_tiles==0; in legacy mode rollback + one replay tile (prefix_replay_tiles==1).
 *   chain: consecutive all/none/partial rounds on one sequence (each followed by two next-step logits); compared round by
 *     round with the legacy dump, and at the end against a clean refill of the whole committed token list.
 *   long: the same with a ~2046-token prefix so the rounds straddle the 2048-token indexer budget and block boundaries.
 *
 * Exit: 0 all checks passed, 3 a check failed (receipt says which), 1 setup/engine error. No output is simulated. */
#import "../../../src/runtime/decoder.h"
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { FollowCount = 2, MaxVerify = 8, FollowOffset = 8 };

static uint32_t g_hidden = 2048;
static BOOL g_commit = NO;
static Q4Decoder *g_d = nil;
static id<MTLDevice> g_gpu = nil;
static double g_tol = 1e-4, g_tolLegacy = 1e-4, g_chainTol = 2e-3;
static NSString *g_dump = nil, *g_compare = nil;
static uint64_t g_start = 0, g_deadlineNS = 0;
static NSMutableArray<NSString *> *g_failures = nil;
static uint64_t g_cases = 0, g_casesFailed = 0, g_bitwiseClean = 0, g_comparedClean = 0, g_bitwiseLegacy = 0, g_comparedLegacy = 0;
static uint64_t g_resolveTiles = 0, g_replayTiles = 0, g_restoreBuffers = 0, g_partialCases = 0, g_fullCases = 0, g_zeroCases = 0;
static double g_maxRelClean = 0, g_maxRelLegacy = 0, g_minSensitivity = INFINITY;
static BOOL g_incomplete = NO, g_memoryChecked = NO;

static uint64_t clock_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static void emit(NSDictionary *record) {
    NSError *err = nil;
    NSData *data = [NSJSONSerialization dataWithJSONObject:record options:NSJSONWritingSortedKeys error:&err];
    if (!data || fwrite(data.bytes,1,data.length,stdout)!=data.length || fputc('\n',stdout)==EOF || fflush(stdout)) {
        fprintf(stderr,"prefix-commit: cannot write receipt: %s\n",err.localizedDescription.UTF8String);
        exit(EXIT_FAILURE);
    }
}
static void need(BOOL pass, NSString *reason) {
    if (pass) return;
    fprintf(stderr,"prefix-commit: %s\n",reason.UTF8String);
    emit(@{@"kind":@"error",@"reason":reason});
    exit(EXIT_FAILURE);
}
static void need_ok(BOOL ok, NSError *err, NSString *what) {
    need(ok,[NSString stringWithFormat:@"%@: %@",what,err.localizedDescription ?: @"failed"]);
}
static id read_json(NSString *path) {
    NSError *err = nil;
    NSData *data = [NSData dataWithContentsOfFile:path options:0 error:&err];
    id doc = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:&err] : nil;
    need(doc!=nil,[NSString stringWithFormat:@"%@: %@",path,err.localizedDescription ?: @"could not read JSON"]);
    return doc;
}
static NSString *hex(const unsigned char *digest, unsigned n) {
    NSMutableString *s = [NSMutableString stringWithCapacity:2*n];
    for (unsigned i=0; i<n; ++i) [s appendFormat:@"%02x",digest[i]];
    return s;
}
static NSString *sha256(NSData *raw) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    need(raw.length<=UINT32_MAX,@"Oversize digest payload");
    CC_SHA256(raw.bytes,(CC_LONG)raw.length,digest);
    return hex(digest,sizeof digest);
}
static NSString *sha256_file(NSString *path) {
    NSData *raw = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:NULL];
    need(raw!=nil,[NSString stringWithFormat:@"Cannot read %@",path]);
    CC_SHA256_CTX c;
    CC_SHA256_Init(&c);
    for (NSUInteger at=0; at<raw.length;) {
        const NSUInteger step = MIN(raw.length-at,(NSUInteger)(64u<<20));
        CC_SHA256_Update(&c,(const uint8_t *)raw.bytes+at,(CC_LONG)step);
        at += step;
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest,&c);
    return hex(digest,sizeof digest);
}
static id num(double v) {
    if (isnan(v)) return @"nan";
    if (isinf(v)) return v>0 ? @"inf" : @"-inf";
    return @(v);
}
static void flag(NSMutableArray<NSString *> *errs, NSString *fmt, ...) NS_FORMAT_FUNCTION(2,3);
static void flag(NSMutableArray<NSString *> *errs, NSString *fmt, ...) {
    va_list ap;
    va_start(ap,fmt);
    [errs addObject:[[NSString alloc] initWithFormat:fmt arguments:ap]];
    va_end(ap);
}

/* ---------------------------------------------------------------- numeric comparison */

typedef struct { BOOL bitwise; double max_abs, rel_l2; uint64_t nonfinite, elements; } diff_t;

/* got vs want over FP32 arrays: rel_l2 = ||got-want|| / ||want||. A size mismatch is an infinite error. */
static diff_t diff_f32(NSData *got, NSData *want) {
    diff_t r = {YES,0,0,0,0};
    if (got.length!=want.length || got.length%sizeof(float)) {
        r.bitwise = NO; r.max_abs = r.rel_l2 = INFINITY;
        return r;
    }
    const float *a = got.bytes, *b = want.bytes;
    r.elements = got.length/sizeof(float);
    r.bitwise = !got.length || !memcmp(a,b,got.length);
    double e2 = 0, w2 = 0;
    for (uint64_t i=0; i<r.elements; ++i) {
        if (!isfinite(a[i]) || !isfinite(b[i])) { ++r.nonfinite; continue; }
        const double d = (double)a[i]-(double)b[i];
        r.max_abs = MAX(r.max_abs,fabs(d));
        e2 += d*d; w2 += (double)b[i]*b[i];
    }
    r.rel_l2 = w2>0 ? sqrt(e2/w2) : (e2>0 ? INFINITY : 0);
    return r;
}
static NSDictionary *diff_json(diff_t d) {
    return @{@"bitwise":@(d.bitwise),@"max_abs":num(d.max_abs),@"rel_l2":num(d.rel_l2),@"nonfinite":@(d.nonfinite)};
}
static uint32_t argmax_f32(NSData *logits) {
    const float *v = logits.bytes;
    uint32_t best = 0;
    for (uint32_t i=1; i<logits.length/sizeof(float); ++i) if (v[i]>v[best]) best = i;
    return best;
}

/* ---------------------------------------------------------------- expectations (pure, unit-tested by selftest) */

static void check_resolve_profile(const q4_decoder_profile *p, BOOL commit, uint32_t n, uint32_t k, NSNumber *replayed,
                                  NSMutableArray<NSString *> *errs) {
    if (p->command_buffers!=p->gpu_host_waits) flag(errs,@"resolve: %llu command buffers but %llu host waits",p->command_buffers,p->gpu_host_waits);
    if (k==n) {
        if (p->command_buffers || p->tiles || p->rollback_buffers || p->prefix_restore_buffers || p->prefix_replay_tiles)
            flag(errs,@"keep-all must enqueue nothing: cb=%llu tiles=%llu rollback=%llu restore=%llu replay=%llu",
                 p->command_buffers,p->tiles,p->rollback_buffers,p->prefix_restore_buffers,p->prefix_replay_tiles);
    } else if (!k) {
        if (p->command_buffers!=1 || p->rollback_buffers!=1 || p->tiles || p->prefix_restore_buffers || p->prefix_replay_tiles)
            flag(errs,@"keep-none must be exactly one rollback buffer: cb=%llu rollback=%llu tiles=%llu restore=%llu replay=%llu",
                 p->command_buffers,p->rollback_buffers,p->tiles,p->prefix_restore_buffers,p->prefix_replay_tiles);
    } else if (commit) {
        if (p->command_buffers!=1 || p->gpu_host_waits!=1 || p->prefix_restore_buffers!=1 || p->tiles || p->prefix_replay_tiles || p->rollback_buffers)
            flag(errs,@"partial keep must be 1 restore buffer / 1 wait / 0 forward tiles: cb=%llu waits=%llu restore=%llu tiles=%llu replay=%llu rollback=%llu",
                 p->command_buffers,p->gpu_host_waits,p->prefix_restore_buffers,p->tiles,p->prefix_replay_tiles,p->rollback_buffers);
    } else {
        if (p->command_buffers!=2 || p->rollback_buffers!=1 || p->tiles!=1 || p->tile_rows[k]!=1 || p->prefix_replay_tiles!=1 || p->prefix_restore_buffers)
            flag(errs,@"legacy partial keep must be rollback + one replay tile: cb=%llu rollback=%llu tiles=%llu rows[%u]=%llu replay=%llu restore=%llu",
                 p->command_buffers,p->rollback_buffers,p->tiles,k,p->tile_rows[k],p->prefix_replay_tiles,p->prefix_restore_buffers);
    }
    if (replayed) {
        const BOOL expected = !commit && k && k<n;
        if ([replayed boolValue]!=expected) flag(errs,@"lastResolveReplayed=%d expected %d",[replayed boolValue],expected);
    }
}
static void check_verify_profile(const q4_decoder_profile *p, uint32_t n, NSMutableArray<NSString *> *errs) {
    if (p->tiles!=1 || p->tile_rows[n]!=1 || p->command_buffers!=p->gpu_host_waits || p->rollback_buffers ||
        p->prefix_restore_buffers || p->prefix_replay_tiles)
        flag(errs,@"verify must be one physical tile of %u rows: tiles=%llu rows[%u]=%llu cb=%llu waits=%llu rollback=%llu restore=%llu replay=%llu",
             n,p->tiles,n,p->tile_rows[n],p->command_buffers,p->gpu_host_waits,p->rollback_buffers,p->prefix_restore_buffers,p->prefix_replay_tiles);
}
static void check_follow_profile(const q4_decoder_profile *p, NSMutableArray<NSString *> *errs) {
    if (p->tiles!=1 || p->tile_rows[1]!=1 || p->command_buffers!=1 || p->gpu_host_waits!=1 || p->rollback_buffers ||
        p->prefix_restore_buffers || p->prefix_replay_tiles)
        flag(errs,@"follow-up token must be one single-row tile: tiles=%llu cb=%llu waits=%llu rollback=%llu restore=%llu replay=%llu",
             p->tiles,p->command_buffers,p->gpu_host_waits,p->rollback_buffers,p->prefix_restore_buffers,p->prefix_replay_tiles);
}

/* ---------------------------------------------------------------- snapshots */

@interface Snap : NSObject
@property(nonatomic) BOOL tapsValid, tapsCommitted;
@property(nonatomic) uint32_t tapFirst, tapCount, hiddenRows;
@property(nonatomic, strong) NSData *taps, *hidden;
@end
@implementation Snap
@end
@interface Outcome : NSObject
@property(nonatomic, strong) NSData *verify;
@property(nonatomic, strong) Snap *after;
@property(nonatomic, strong) NSArray<Snap *> *follow;
@property(nonatomic, strong) NSArray<NSData *> *logits;
@property(nonatomic, strong) NSArray<NSNumber *> *greedy;
@end
@implementation Outcome
@end

typedef struct { id<MTLBuffer> buffer; NSUInteger offset, bytes; } span;

/* Tap and residual buffers are Private: copy through the decoder's own queue (ordered after its completed work). */
static NSArray<NSData *> *read_spans(const span *sp, unsigned n) {
    NSUInteger total = 0;
    for (unsigned i=0; i<n; ++i) {
        need(sp[i].buffer!=nil && sp[i].bytes && sp[i].buffer.length>=sp[i].offset+sp[i].bytes,@"Published tap/hidden slice is short");
        total += sp[i].bytes;
    }
    id<MTLBuffer> dst = [g_gpu newBufferWithLength:total options:MTLResourceStorageModeShared];
    need(dst!=nil,@"Readback buffer allocation");
    id<MTLCommandBuffer> cb = [g_d.queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    NSUInteger at = 0;
    for (unsigned i=0; i<n; ++i) {
        [blit copyFromBuffer:sp[i].buffer sourceOffset:sp[i].offset toBuffer:dst destinationOffset:at size:sp[i].bytes];
        at += sp[i].bytes;
    }
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    need(cb.status==MTLCommandBufferStatusCompleted,@"Readback command buffer failed");
    NSMutableArray<NSData *> *out = [NSMutableArray arrayWithCapacity:n];
    at = 0;
    for (unsigned i=0; i<n; ++i) {
        [out addObject:[NSData dataWithBytes:(const uint8_t *)dst.contents+at length:sp[i].bytes]];
        at += sp[i].bytes;
    }
    return out;
}
static Snap *capture(void) {
    Snap *s = [Snap new];
    span sp[Q4_DFLASH2_TAP_COUNT+1];
    unsigned n = 0;
    q4_dflash2_target_taps t;
    if ([g_d getDFlash2TargetTaps:&t]) {
        need(t.feature==Q4_DFLASH2_FEATURE_HC_MIXED_ATTN_READ && t.hiddenSize==g_hidden && t.tokenCount,@"Wrong DFlash2 tap publication");
        s.tapsValid = YES; s.tapFirst = t.firstToken; s.tapCount = t.tokenCount; s.tapsCommitted = t.committed;
        for (unsigned i=0; i<Q4_DFLASH2_TAP_COUNT; ++i)
            sp[n++] = (span){t.reads[i].buffer,t.reads[i].offset,(NSUInteger)t.tokenCount*g_hidden*sizeof(float)};
    }
    const hc_slice h = g_d.lastTileHidden;
    const uint32_t rows = g_d.lastTileCount;
    need(h.buffer!=nil && rows,@"No last-tile hidden published");
    sp[n++] = (span){h.buffer,h.offset,(NSUInteger)rows*4*g_hidden*sizeof(float)};
    NSArray<NSData *> *data = read_spans(sp,n);
    if (s.tapsValid) {
        NSMutableData *all = [NSMutableData data];
        for (unsigned i=0; i<Q4_DFLASH2_TAP_COUNT; ++i) [all appendData:data[i]];
        s.taps = all;
    }
    s.hidden = data[n-1]; s.hiddenRows = rows;
    return s;
}
static Snap *last_row(Snap *s) {
    Snap *r = [Snap new];
    r.tapsValid = s.tapsValid; r.tapsCommitted = s.tapsCommitted; r.tapFirst = s.tapFirst; r.tapCount = s.tapCount; r.taps = s.taps;
    const NSUInteger row = (NSUInteger)4*g_hidden*sizeof(float);
    r.hiddenRows = 1; r.hidden = [s.hidden subdataWithRange:NSMakeRange(s.hidden.length-row,row)];
    return r;
}
static NSDictionary *snap_meta(Snap *s) {
    return @{@"taps_valid":@(s.tapsValid),@"taps_committed":@(s.tapsCommitted),@"tap_first":@(s.tapFirst),
             @"tap_count":@(s.tapCount),@"hidden_rows":@(s.hiddenRows)};
}
static NSDictionary *snap_hashes(Snap *s) {
    return @{@"taps":s.taps ? sha256(s.taps) : @"none",@"hidden":sha256(s.hidden)};
}

/* got/want snapshot comparison; violations append to errs. */
static NSDictionary *compare_snap(Snap *got, Snap *want, double tol, BOOL needBitwise, NSMutableArray<NSString *> *errs, NSString *label) {
    NSMutableDictionary *r = [NSMutableDictionary dictionary];
    BOOL meta = got.tapsValid==want.tapsValid && got.hiddenRows==want.hiddenRows;
    if (got.tapsValid && want.tapsValid)
        meta = meta && got.tapFirst==want.tapFirst && got.tapCount==want.tapCount && got.tapsCommitted==want.tapsCommitted;
    r[@"meta_equal"] = @(meta);
    r[@"got_meta"] = snap_meta(got); r[@"want_meta"] = snap_meta(want);
    if (!meta) flag(errs,@"%@: published tap/hidden shape differs: got %@ want %@",label,snap_meta(got),snap_meta(want));
    if (got.tapsValid && !got.tapsCommitted) flag(errs,@"%@: taps still tentative after resolve",label);
    if (!meta) return r;
    NSArray *pairs = got.tapsValid ? @[@[@"taps",got.taps,want.taps],@[@"hidden",got.hidden,want.hidden]] : @[@[@"hidden",got.hidden,want.hidden]];
    for (NSArray *pr in pairs) {
        const diff_t d = diff_f32(pr[1],pr[2]);
        r[pr[0]] = diff_json(d);
        if (d.nonfinite) flag(errs,@"%@ %@: %llu nonfinite values",label,pr[0],d.nonfinite);
        if (!(d.rel_l2<=tol)) flag(errs,@"%@ %@: rel_l2 %.3g above %.3g (max_abs %.3g)",label,pr[0],d.rel_l2,tol,d.max_abs);
        if (needBitwise && !d.bitwise) flag(errs,@"%@ %@: not bitwise equal (rel_l2 %.3g)",label,pr[0],d.rel_l2);
    }
    return r;
}
static NSDictionary *compare_logits(NSData *got, uint32_t gotGreedy, NSData *want, uint32_t wantGreedy, double tol, BOOL needBitwise,
                                    NSMutableArray<NSString *> *errs, NSString *label, diff_t *out) {
    const diff_t d = diff_f32(got,want);
    if (out) *out = d;
    const uint32_t a = argmax_f32(got), b = argmax_f32(want);
    if (d.nonfinite) flag(errs,@"%@ logits: %llu nonfinite values",label,d.nonfinite);
    if (!(d.rel_l2<=tol)) flag(errs,@"%@ logits: rel_l2 %.3g above %.3g (max_abs %.3g)",label,d.rel_l2,tol,d.max_abs);
    if (needBitwise && !d.bitwise) flag(errs,@"%@ logits: not bitwise equal (rel_l2 %.3g)",label,d.rel_l2);
    if (a!=b || gotGreedy!=a || wantGreedy!=b) flag(errs,@"%@ logits: argmax mismatch (got %u/%u want %u/%u)",label,a,gotGreedy,b,wantGreedy);
    NSMutableDictionary *r = [NSMutableDictionary dictionaryWithDictionary:diff_json(d)];
    r[@"argmax_got"] = @(a); r[@"argmax_want"] = @(b);
    return r;
}

/* got vs want outcome: after-resolve state and both follow-up positions. */
static NSDictionary *compare_outcomes(Outcome *got, Outcome *want, double tol, BOOL needBitwise, NSMutableArray<NSString *> *errs,
                                      NSString *label, uint64_t *bitwiseHits, uint64_t *compared, double *maxRel) {
    NSMutableDictionary *r = [NSMutableDictionary dictionary];
    r[@"after"] = compare_snap(got.after,want.after,tol,needBitwise,errs,[label stringByAppendingString:@" after-resolve"]);
    for (unsigned i=0; i<FollowCount; ++i) {
        NSString *name = [NSString stringWithFormat:@"follow%u",i];
        NSMutableDictionary *f = [NSMutableDictionary dictionary];
        diff_t d;
        f[@"logits"] = compare_logits(got.logits[i],got.greedy[i].unsignedIntValue,want.logits[i],want.greedy[i].unsignedIntValue,tol,needBitwise,
                                      errs,[label stringByAppendingFormat:@" %@",name],&d);
        ++*compared; *bitwiseHits += d.bitwise; *maxRel = MAX(*maxRel,d.rel_l2);
        NSDictionary *s = compare_snap(got.follow[i],want.follow[i],tol,needBitwise,errs,[label stringByAppendingFormat:@" %@",name]);
        f[@"snap"] = s;
        r[name] = f;
    }
    return r;
}

/* ---------------------------------------------------------------- dump files for the cross-process comparison */

static void write_blob(NSString *dir, NSString *name, NSData *d) {
    NSError *err = nil;
    need([d writeToFile:[dir stringByAppendingPathComponent:name] options:NSDataWritingAtomic error:&err],
         [NSString stringWithFormat:@"Cannot write dump %@: %@",name,err.localizedDescription]);
}
static NSData *read_blob(NSString *dir, NSString *name) {
    return [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:name]];
}
static NSDictionary *snap_dump_meta(Snap *s) { return snap_meta(s); }
static void dump_snap(NSString *dir, NSString *base, Snap *s) {
    if (s.taps) write_blob(dir,[base stringByAppendingString:@".taps.f32"],s.taps);
    write_blob(dir,[base stringByAppendingString:@".hidden.f32"],s.hidden);
}
static Snap *load_snap(NSString *dir, NSString *base, NSDictionary *meta) {
    Snap *s = [Snap new];
    s.tapsValid = [meta[@"taps_valid"] boolValue]; s.tapsCommitted = [meta[@"taps_committed"] boolValue];
    s.tapFirst = [meta[@"tap_first"] unsignedIntValue]; s.tapCount = [meta[@"tap_count"] unsignedIntValue];
    s.hiddenRows = [meta[@"hidden_rows"] unsignedIntValue];
    if (s.tapsValid) s.taps = read_blob(dir,[base stringByAppendingString:@".taps.f32"]);
    s.hidden = read_blob(dir,[base stringByAppendingString:@".hidden.f32"]);
    return (s.hidden && (!s.tapsValid || s.taps)) ? s : nil;
}
static void dump_outcome(NSString *id, Outcome *o) {
    NSMutableDictionary *meta = [NSMutableDictionary dictionary];
    meta[@"after"] = snap_dump_meta(o.after);
    NSMutableArray *follow = [NSMutableArray array], *greedy = [NSMutableArray array];
    for (unsigned i=0; i<FollowCount; ++i) { [follow addObject:snap_dump_meta(o.follow[i])]; [greedy addObject:o.greedy[i]]; }
    meta[@"follow"] = follow; meta[@"greedy"] = greedy;
    if (o.verify) meta[@"verify_rows"] = [NSData dataWithData:o.verify].length ? [o.verify base64EncodedStringWithOptions:0] : @"";
    NSError *err = nil;
    NSData *j = [NSJSONSerialization dataWithJSONObject:meta options:NSJSONWritingSortedKeys error:&err];
    need(j!=nil,@"Dump meta serialization");
    write_blob(g_dump,[id stringByAppendingString:@".json"],j);
    dump_snap(g_dump,[id stringByAppendingString:@".after"],o.after);
    for (unsigned i=0; i<FollowCount; ++i) {
        NSString *base = [id stringByAppendingFormat:@".f%u",i];
        write_blob(g_dump,[base stringByAppendingString:@".logits.f32"],o.logits[i]);
        dump_snap(g_dump,base,o.follow[i]);
    }
}
static Outcome *load_outcome(NSString *id) {
    NSData *j = read_blob(g_compare,[id stringByAppendingString:@".json"]);
    if (!j) return nil;
    NSDictionary *meta = [NSJSONSerialization JSONObjectWithData:j options:0 error:NULL];
    if (![meta isKindOfClass:NSDictionary.class]) return nil;
    Outcome *o = [Outcome new];
    NSString *vr = meta[@"verify_rows"];
    o.verify = vr.length ? [[NSData alloc] initWithBase64EncodedString:vr options:0] : nil;
    o.after = load_snap(g_compare,[id stringByAppendingString:@".after"],meta[@"after"]);
    NSMutableArray *follow = [NSMutableArray array], *logits = [NSMutableArray array];
    for (unsigned i=0; i<FollowCount; ++i) {
        NSString *base = [id stringByAppendingFormat:@".f%u",i];
        Snap *s = load_snap(g_compare,base,meta[@"follow"][i]);
        NSData *l = read_blob(g_compare,[base stringByAppendingString:@".logits.f32"]);
        if (!s || !l) return nil;
        [follow addObject:s]; [logits addObject:l];
    }
    o.follow = follow; o.logits = logits; o.greedy = meta[@"greedy"];
    return o.after ? o : nil;
}

/* ---------------------------------------------------------------- real decoder operations */

static NSDictionary *profile_json(const q4_decoder_profile *p) {
    NSMutableDictionary *hist = [NSMutableDictionary dictionary];
    for (unsigned i=1; i<=Q4_DECODER_MAX_TILE; ++i)
        if (p->tile_rows[i]) hist[[NSString stringWithFormat:@"%u",i]] = @(p->tile_rows[i]);
    return @{@"tile_rows":hist,@"tiles":@(p->tiles),@"command_buffers":@(p->command_buffers),@"gpu_host_waits":@(p->gpu_host_waits),
             @"rollback_buffers":@(p->rollback_buffers),@"prefix_restore_buffers":@(p->prefix_restore_buffers),
             @"prefix_replay_tiles":@(p->prefix_replay_tiles),@"host_wall_ns":@(p->host_wall_ns),
             @"cpu_encode_ns":@(p->cpu_encode_ns),@"gpu_done_host_wait_ns":@(p->gpu_host_wait_ns),
             @"deferred_buffers":@(p->deferred_buffers),@"b1_affine_dispatches":@(p->b1_affine_dispatches)};
}
static NSDictionary *memory_json(q4_decoder_memory *out) {
    q4_decoder_memory m;
    need([g_d getMemoryFootprint:&m],@"Memory footprint sample");
    if (out) *out = m;
    return @{@"metal_allocated_bytes":@(m.metal_allocated_bytes),@"process_phys_footprint_available":@(m.process_phys_footprint_available),
             @"process_phys_footprint_bytes":@(m.process_phys_footprint_bytes),@"prefix_checkpoint_bytes":@(m.prefix_checkpoint_bytes)};
}
static q4_decoder_profile profile_now(void) {
    q4_decoder_profile p;
    need([g_d getStepProfile:&p],@"Missing target profile");
    return p;
}
static NSNumber *resolve_replayed(void) {
    SEL sel = NSSelectorFromString(@"lastResolveReplayed");
    return [g_d respondsToSelector:sel] ? [g_d valueForKey:@"lastResolveReplayed"] : nil;
}
static void reset_to(uint32_t capacity) {
    NSError *err = nil;
    need_ok([g_d resetWithCapacity:capacity error:&err],err,@"reset");
}
static void append_ids(const uint32_t *ids, uint32_t count) {
    NSError *err = nil;
    need_ok([g_d append:ids count:count logits:NULL greedy:NULL error:&err],err,@"append");
}
/* Two single-token next steps with the complete logits; first == position of the first follow-up token. */
static void run_follow(Outcome *o, const uint32_t *follow, uint32_t first, BOOL checkProfile, NSMutableArray<NSString *> *errs, NSMutableArray *profiles) {
    NSMutableArray<Snap *> *snaps = [NSMutableArray array];
    NSMutableArray<NSData *> *logits = [NSMutableArray array];
    NSMutableArray<NSNumber *> *greedy = [NSMutableArray array];
    for (unsigned i=0; i<FollowCount; ++i) {
        NSMutableData *l = [NSMutableData dataWithLength:(NSUInteger)g_d.vocabSize*sizeof(float)];
        uint32_t g = UINT32_MAX;
        NSError *err = nil;
        [g_d clearStepProfile];
        need_ok([g_d append:follow+i count:1 logits:l.mutableBytes greedy:&g error:&err],err,@"follow-up append");
        const q4_decoder_profile p = profile_now();
        if (checkProfile) check_follow_profile(&p,errs);
        if (profiles) [profiles addObject:profile_json(&p)];
        Snap *s = capture();
        if (!s.tapsValid || s.tapFirst!=first+i || s.tapCount!=1 || !s.tapsCommitted)
            flag(errs,@"follow-up %u taps must be committed row at position %u, got %@",i,first+i,snap_meta(s));
        [snaps addObject:s]; [logits addObject:l]; [greedy addObject:@(g)];
    }
    o.follow = snaps; o.logits = logits; o.greedy = greedy;
}

/* clean reference: prefix, kept inputs as one tile, two follow-ups (cached per prompt/P/k). */
static NSMutableDictionary<NSString *, Outcome *> *g_refs = nil;
static Outcome *ref_for(NSString *label, const uint32_t *ids, uint32_t P, uint32_t k) {
    NSString *key = [NSString stringWithFormat:@"%@/%u/%u",label,P,k];
    Outcome *hit = g_refs[key];
    if (hit) return hit;
    Outcome *o = [Outcome new];
    NSMutableArray<NSString *> *errs = [NSMutableArray array];
    reset_to(P+32);
    append_ids(ids,P);
    if (k) append_ids(ids+P,k);
    Snap *after = capture();
    o.after = k ? after : last_row(after);
    run_follow(o,ids+P+FollowOffset,P+k,NO,errs,nil);
    need(!errs.count,[NSString stringWithFormat:@"Clean reference misbehaved: %@",errs.firstObject]);
    g_refs[key] = o;
    return o;
}
static BOOL out_of_time(void) {
    if (g_deadlineNS && clock_ns()-g_start>g_deadlineNS) { g_incomplete = YES; return YES; }
    return NO;
}

/* ---------------------------------------------------------------- one verify/resolve case */

typedef struct { uint32_t n, k; } round_t;

/* Runs one verify of n inputs at the current cursor and resolves keep k. `known` carries the clean state the
 * candidate must match (nil in chains). Returns the outcome; fills the record. */
static Outcome *do_round(const uint32_t *X, uint32_t n, uint32_t k, const uint32_t *F, uint32_t cursor, NSMutableArray<NSString *> *errs,
                         NSMutableDictionary *rec) {
    Outcome *o = [Outcome new];
    NSError *err = nil;
    Snap *pre = capture();
    uint32_t rows[MaxVerify] = {0};
    [g_d clearStepProfile];
    need_ok([g_d verifyInputs:X count:n argmax:rows error:&err],err,@"verify");
    q4_decoder_profile vp = profile_now();
    check_verify_profile(&vp,n,errs);
    Snap *tentative = capture();
    if (!tentative.tapsValid || tentative.tapsCommitted || tentative.tapFirst!=cursor || tentative.tapCount!=n)
        flag(errs,@"verify taps must be tentative rows [%u,%u): %@",cursor,cursor+n,snap_meta(tentative));
    q4_decoder_memory mem;
    NSDictionary *memAfterVerify = memory_json(&mem);
    // a one-input verify needs no intermediate prefix checkpoints (width-1 rows), so commit mode is checked at the first wider verify
    if (!g_memoryChecked && (n >= 2 || !g_commit)) {
        g_memoryChecked = YES;
        if (g_commit && !mem.prefix_checkpoint_bytes) flag(errs,@"commit mode reports prefix_checkpoint_bytes==0 after a verify");
        if (!g_commit && mem.prefix_checkpoint_bytes) flag(errs,@"legacy mode reports prefix_checkpoint_bytes=%llu",mem.prefix_checkpoint_bytes);
    }
    o.verify = [NSData dataWithBytes:rows length:n*sizeof(uint32_t)];
    [g_d clearStepProfile];
    const uint64_t t0 = clock_ns();
    need_ok([g_d resolveKeeping:k error:&err],err,@"resolve");
    const uint64_t resolveNS = clock_ns()-t0;
    const q4_decoder_profile rp = profile_now();
    NSNumber *replayed = resolve_replayed();
    check_resolve_profile(&rp,g_commit,n,k,replayed,errs);
    g_resolveTiles += rp.tiles; g_replayTiles += rp.prefix_replay_tiles; g_restoreBuffers += rp.prefix_restore_buffers;
    if (k==n) ++g_fullCases; else if (k) ++g_partialCases; else ++g_zeroCases;
    o.after = capture();
    if (!k) {
        // zero keep restores the previous committed tile and its final hidden row, bit for bit
        const diff_t t = diff_f32(o.after.taps ?: [NSData data],pre.taps ?: [NSData data]);
        const Snap *lr = last_row(pre);
        const diff_t h = diff_f32(o.after.hidden,lr.hidden);
        if (!t.bitwise || o.after.tapFirst!=pre.tapFirst || o.after.tapCount!=pre.tapCount) flag(errs,@"keep-none did not restore the previous committed taps");
        if (!h.bitwise || o.after.hiddenRows!=1) flag(errs,@"keep-none did not restore the prior final hidden row");
    } else {
        if (!o.after.tapsValid || !o.after.tapsCommitted || o.after.tapFirst!=cursor || o.after.tapCount!=k || o.after.hiddenRows!=k)
            flag(errs,@"keep %u must publish exactly %u committed rows at %u: %@",k,k,cursor,snap_meta(o.after));
    }
    rec[@"verify_rows"] = @[@(rows[0]),@(n>1?rows[1]:0),@(n>2?rows[2]:0),@(n>3?rows[3]:0),@(n>4?rows[4]:0),@(n>5?rows[5]:0),@(n>6?rows[6]:0),@(n>7?rows[7]:0)];
    rec[@"verify_profile"] = profile_json(&vp);
    rec[@"resolve_profile"] = profile_json(&rp);
    rec[@"resolve_wall_ns"] = @(resolveNS);
    rec[@"last_resolve_replayed"] = replayed ?: [NSNull null];
    rec[@"memory_after_verify"] = memAfterVerify;
    NSMutableArray *followProfiles = [NSMutableArray array];
    run_follow(o,F,cursor+k,YES,errs,followProfiles);
    rec[@"follow_profiles"] = followProfiles;
    return o;
}
static NSDictionary *outcome_hashes(Outcome *o) {
    NSMutableDictionary *h = [NSMutableDictionary dictionary];
    h[@"verify_rows"] = sha256(o.verify);
    h[@"after"] = snap_hashes(o.after);
    for (unsigned i=0; i<FollowCount; ++i) {
        h[[NSString stringWithFormat:@"follow%u_logits",i]] = sha256(o.logits[i]);
        h[[NSString stringWithFormat:@"follow%u",i]] = snap_hashes(o.follow[i]);
    }
    return h;
}
static void finish_case(NSMutableDictionary *rec, NSString *id, NSMutableArray<NSString *> *errs, uint64_t beginNS) {
    ++g_cases;
    rec[@"kind"] = @"case"; rec[@"id"] = id;
    rec[@"failures"] = [errs copy]; rec[@"pass"] = @(!errs.count);
    rec[@"wall_ms"] = @((clock_ns()-beginNS)/1000000);
    if (errs.count) {
        ++g_casesFailed;
        for (NSString *e in errs) [g_failures addObject:[NSString stringWithFormat:@"%@: %@",id,e]];
    }
    emit(rec);
}
/* compare to the legacy dump when asked */
static void compare_legacy(NSMutableDictionary *rec, NSString *id, Outcome *o, NSMutableArray<NSString *> *errs) {
    if (!g_compare) return;
    Outcome *want = load_outcome(id);
    if (!want) { flag(errs,@"legacy dump has no case %@",id); rec[@"vs_legacy"] = [NSNull null]; return; }
    if (![want.verify isEqualToData:o.verify]) flag(errs,@"verify argmax rows differ from legacy");
    NSMutableDictionary *r = [NSMutableDictionary dictionaryWithDictionary:
        compare_outcomes(o,want,g_tolLegacy,NO,errs,@"vs legacy",&g_bitwiseLegacy,&g_comparedLegacy,&g_maxRelLegacy)];
    r[@"verify_rows_equal"] = @([want.verify isEqualToData:o.verify]);
    rec[@"vs_legacy"] = r;
}

static void run_matrix_case(NSString *label, const uint32_t *ids, uint32_t P, uint32_t n, uint32_t k) {
    const uint64_t begin = clock_ns();
    NSString *id = [NSString stringWithFormat:@"%@-P%04u-n%u-k%u",label,P,n,k];
    NSMutableArray<NSString *> *errs = [NSMutableArray array];
    NSMutableDictionary *rec = [NSMutableDictionary dictionaryWithDictionary:@{@"tier":label,@"prefix":@(P),@"inputs":@(n),@"keep":@(k)}];
    reset_to(P+32);
    append_ids(ids,P);
    Outcome *o = do_round(ids+P,n,k,ids+P+FollowOffset,P,errs,rec);
    Outcome *clean = ref_for(label,ids,P,k);
    // legacy replay is the same arithmetic as the clean refill (one k-row tile): it must be bitwise; commit only needs the tolerance
    rec[@"vs_clean"] = compare_outcomes(o,clean,g_tol,!g_commit,errs,@"vs clean",&g_bitwiseClean,&g_comparedClean,&g_maxRelClean);
    // detection power: the wrong amount of retained state must be visible far above the tolerance
    const uint32_t wrong = k<MaxVerify ? k+1 : k-1;
    Outcome *wrongRef = ref_for(label,ids,P,wrong);
    const diff_t w = diff_f32(o.logits[0],wrongRef.logits[0]);
    const double ratio = g_tol>0 ? w.rel_l2/g_tol : INFINITY;
    g_minSensitivity = MIN(g_minSensitivity,ratio);
    rec[@"sensitivity"] = @{@"wrong_keep":@(wrong),@"follow0_logits_rel_l2_vs_wrong_keep":num(w.rel_l2),@"ratio_to_tol":num(ratio)};
    if (!(ratio>=10)) flag(errs,@"cannot distinguish keep %u from keep %u: rel_l2 %.3g is under 10x tol",k,wrong,w.rel_l2);
    compare_legacy(rec,id,o,errs);
    rec[@"hashes"] = outcome_hashes(o);
    if (g_dump) dump_outcome(id,o);
    finish_case(rec,id,errs,begin);
}

/* ---------------------------------------------------------------- consecutive rounds on one sequence */

static void run_chain(NSString *label, const uint32_t *ids, uint32_t P, const round_t *sched, unsigned rounds) {
    const uint64_t chainBegin = clock_ns();
    NSMutableArray<NSString *> *chainErrs = [NSMutableArray array];
    uint32_t total = 0;
    for (unsigned r=0; r<rounds; ++r) total += sched[r].n+FollowCount;
    reset_to(P+total+16);
    append_ids(ids,P);
    NSMutableData *committed = [NSMutableData dataWithBytes:ids length:P*sizeof(uint32_t)];
    uint32_t cursor = P, at = P;
    Outcome *last = nil;
    for (unsigned r=0; r<rounds; ++r) {
        if (out_of_time()) break;
        const uint64_t begin = clock_ns();
        const uint32_t n = sched[r].n, k = sched[r].k;
        NSString *id = [NSString stringWithFormat:@"%@-P%04u-r%02u-n%uk%u",label,P,r,n,k];
        NSMutableArray<NSString *> *errs = [NSMutableArray array];
        NSMutableDictionary *rec = [NSMutableDictionary dictionaryWithDictionary:@{@"tier":label,@"prefix":@(P),@"round":@(r),@"cursor":@(cursor),@"inputs":@(n),@"keep":@(k)}];
        Outcome *o = do_round(ids+at,n,k,ids+at+n,cursor,errs,rec);
        [committed appendBytes:ids+at length:k*sizeof(uint32_t)];
        [committed appendBytes:ids+at+n length:FollowCount*sizeof(uint32_t)];
        cursor += k+FollowCount; at += n+FollowCount;
        compare_legacy(rec,id,o,errs);
        rec[@"hashes"] = outcome_hashes(o);
        rec[@"cursor_after"] = @(cursor);
        if (g_dump) dump_outcome(id,o);
        finish_case(rec,id,errs,begin);
        last = o;
    }
    if (g_incomplete || !last) return;
    // final clean refill of the whole committed token list, one logit vector for the last position
    const uint32_t count = (uint32_t)(committed.length/sizeof(uint32_t));
    NSMutableData *l = [NSMutableData dataWithLength:(NSUInteger)g_d.vocabSize*sizeof(float)];
    uint32_t g = UINT32_MAX;
    reset_to(count+16);
    NSError *err = nil;
    need_ok([g_d append:committed.bytes count:count-1 logits:NULL greedy:NULL error:&err],err,@"clean refill");
    need_ok([g_d append:(const uint32_t *)committed.bytes+count-1 count:1 logits:l.mutableBytes greedy:&g error:&err],err,@"clean refill tail");
    NSDictionary *cmp = compare_logits(last.logits[FollowCount-1],last.greedy[FollowCount-1].unsignedIntValue,l,g,g_chainTol,NO,chainErrs,
                                       @"chain final vs clean refill",NULL);
    NSString *id = [NSString stringWithFormat:@"%@-P%04u-final",label,P];
    ++g_cases;
    if (chainErrs.count) { ++g_casesFailed; for (NSString *e in chainErrs) [g_failures addObject:[NSString stringWithFormat:@"%@: %@",id,e]]; }
    emit(@{@"kind":@"chain-final",@"id":id,@"tier":label,@"prefix":@(P),@"rounds":@(rounds),@"committed_tokens":@(count),
           @"committed_ids_sha256_u32le":sha256(committed),@"tolerance_rel_l2":@(g_chainTol),@"final_logits_vs_clean_refill":cmp,
           @"note":@"tile partitions differ (verify/restore/single-token vs one refill), so this is a drift bound, not a bitwise claim",
           @"failures":[chainErrs copy],@"pass":@(!chainErrs.count),@"wall_ms":@((clock_ns()-chainBegin)/1000000)});
}

/* ---------------------------------------------------------------- self test: no GPU, no model */

static int selftest(void) {
    NSMutableArray<NSString *> *bad = [NSMutableArray array];
    float aa[4] = {1,2,3,4}, bb[4] = {1,2,3,4}, cc[4] = {1,2,3,4.5f};
    NSData *a = [NSData dataWithBytes:aa length:sizeof aa], *b = [NSData dataWithBytes:bb length:sizeof bb], *c = [NSData dataWithBytes:cc length:sizeof cc];
    diff_t d = diff_f32(a,b);
    if (!d.bitwise || d.rel_l2!=0 || d.max_abs!=0) [bad addObject:@"identical arrays must be bitwise and zero error"];
    d = diff_f32(c,a);
    if (d.bitwise || fabs(d.max_abs-0.5)>1e-12 || fabs(d.rel_l2-sqrt(0.25/30.0))>1e-12) [bad addObject:@"known error metric mismatch"];
    d = diff_f32(a,[NSData dataWithBytes:aa length:8]);
    if (d.bitwise || !isinf(d.rel_l2)) [bad addObject:@"length mismatch must be an infinite error"];
    cc[0] = NAN;
    d = diff_f32([NSData dataWithBytes:cc length:sizeof cc],a);
    if (d.nonfinite!=1) [bad addObject:@"nonfinite values must be counted"];
    if (argmax_f32(c)!=3) [bad addObject:@"argmax"];

    q4_decoder_profile p;
    NSMutableArray<NSString *> *errs;
    // commit partial keep: 1 restore buffer, 1 wait, no tiles
    memset(&p,0,sizeof p); p.command_buffers = 1; p.gpu_host_waits = 1; p.prefix_restore_buffers = 1;
    errs = [NSMutableArray array]; check_resolve_profile(&p,YES,8,3,@NO,errs);
    if (errs.count) [bad addObject:@"valid commit partial rejected"];
    p.tiles = 1; p.prefix_replay_tiles = 1;
    errs = [NSMutableArray array]; check_resolve_profile(&p,YES,8,3,@YES,errs);
    if (errs.count<2) [bad addObject:@"commit partial with a replay tile accepted"];
    // legacy partial keep: rollback + one replay tile
    memset(&p,0,sizeof p); p.command_buffers = 2; p.gpu_host_waits = 2; p.rollback_buffers = 1; p.tiles = 1; p.tile_rows[3] = 1; p.prefix_replay_tiles = 1;
    errs = [NSMutableArray array]; check_resolve_profile(&p,NO,8,3,@YES,errs);
    if (errs.count) [bad addObject:@"valid legacy partial rejected"];
    errs = [NSMutableArray array]; check_resolve_profile(&p,NO,8,3,@NO,errs);
    if (!errs.count) [bad addObject:@"legacy partial claiming no replay accepted"];
    // keep-none: one rollback buffer; keep-all: nothing
    memset(&p,0,sizeof p); p.command_buffers = 1; p.gpu_host_waits = 1; p.rollback_buffers = 1;
    errs = [NSMutableArray array]; check_resolve_profile(&p,YES,5,0,@NO,errs); check_resolve_profile(&p,NO,5,0,@NO,errs);
    if (errs.count) [bad addObject:@"valid keep-none rejected"];
    memset(&p,0,sizeof p);
    errs = [NSMutableArray array]; check_resolve_profile(&p,YES,5,5,@NO,errs); check_resolve_profile(&p,NO,5,5,@NO,errs);
    if (errs.count) [bad addObject:@"valid keep-all rejected"];
    p.command_buffers = 1; p.gpu_host_waits = 1; p.prefix_restore_buffers = 1;
    errs = [NSMutableArray array]; check_resolve_profile(&p,YES,5,5,@NO,errs);
    if (!errs.count) [bad addObject:@"keep-all with a restore buffer accepted"];
    memset(&p,0,sizeof p); p.tiles = 1; p.tile_rows[4] = 1; p.command_buffers = 1; p.gpu_host_waits = 1;
    errs = [NSMutableArray array]; check_verify_profile(&p,4,errs);
    if (errs.count) [bad addObject:@"valid verify rejected"];
    errs = [NSMutableArray array]; check_verify_profile(&p,5,errs);
    if (!errs.count) [bad addObject:@"verify of the wrong width accepted"];
    emit(@{@"kind":@"selftest",@"checks":@19,@"failures":bad,@"pass":@(!bad.count),
           @"note":@"host-only checks of the comparison and counter-expectation code; no model, GPU, or decoder result"});
    return bad.count ? 3 : 0;
}

/* ---------------------------------------------------------------- driver */

static NSArray<NSNumber *> *parse_list(const char *s) {
    NSMutableArray<NSNumber *> *a = [NSMutableArray array];
    for (NSString *p in [[NSString stringWithUTF8String:s] componentsSeparatedByString:@","]) {
        char *end = NULL;
        const unsigned long v = strtoul(p.UTF8String,&end,10);
        need(p.length && end && !*end && v<=4096,@"Bad number list");
        [a addObject:@(v)];
    }
    return a;
}
static const uint32_t *prompt_ids(NSDictionary *prompts, NSString *key, uint32_t need_len, NSMutableData *store) {
    NSArray *ids = prompts[key][@"input_ids"];
    need([ids isKindOfClass:NSArray.class] && ids.count>=need_len,[NSString stringWithFormat:@"Prompt %@ needs at least %u tokens",key,need_len]);
    store.length = ids.count*sizeof(uint32_t);
    uint32_t *out = store.mutableBytes;
    for (NSUInteger i=0; i<ids.count; ++i) {
        NSNumber *v = ids[i];
        need([v isKindOfClass:NSNumber.class] && v.doubleValue==v.unsignedIntValue,@"Malformed actual prompt ID");
        out[i] = v.unsignedIntValue;
    }
    return out;
}

int main(int argc, const char *argv[]) { @autoreleasepool {
    if (argc==2 && !strcmp(argv[1],"selftest")) return selftest();
    need(argc>=4,@"usage: prefix_check selftest | legacy|commit PACK PROMPTS_JSON [--tiers matrix,chain,long] [--quick] [--tol X] [--tol-legacy X] [--chain-tol X] [--dump DIR|--compare DIR] [--deadline-s N] [--matrix-key K] [--long-key K] [--long-ks 0,2,3,7,8] [--no-dense] [--no-deferred] [--b1-affine]");
    NSString *mode = [NSString stringWithUTF8String:argv[1]], *pack = [NSString stringWithUTF8String:argv[2]], *promptPath = [NSString stringWithUTF8String:argv[3]];
    need([mode isEqualToString:@"legacy"] || [mode isEqualToString:@"commit"],@"Mode must be legacy or commit");
    g_commit = [mode isEqualToString:@"commit"];
    NSString *tiers = @"matrix,chain,long", *matrixKey = @"tool_weather", *longKey = @"long_ledger";
    NSArray<NSNumber *> *longKs = nil;
    BOOL quick = NO, dense = YES, deferred = YES, b1 = NO;
    for (int i=4; i<argc; ++i) {
        const char *a = argv[i];
        const BOOL more = i+1<argc;
        if (!strcmp(a,"--quick")) quick = YES;
        else if (!strcmp(a,"--no-dense")) dense = NO;
        else if (!strcmp(a,"--no-deferred")) deferred = NO;
        else if (!strcmp(a,"--b1-affine")) b1 = YES;
        else if (!strcmp(a,"--tiers") && more) tiers = [NSString stringWithUTF8String:argv[++i]];
        else if (!strcmp(a,"--tol") && more) g_tol = strtod(argv[++i],NULL);
        else if (!strcmp(a,"--tol-legacy") && more) g_tolLegacy = strtod(argv[++i],NULL);
        else if (!strcmp(a,"--chain-tol") && more) g_chainTol = strtod(argv[++i],NULL);
        else if (!strcmp(a,"--dump") && more) g_dump = [NSString stringWithUTF8String:argv[++i]];
        else if (!strcmp(a,"--compare") && more) g_compare = [NSString stringWithUTF8String:argv[++i]];
        else if (!strcmp(a,"--deadline-s") && more) g_deadlineNS = (uint64_t)strtoull(argv[++i],NULL,10)*1000000000ull;
        else if (!strcmp(a,"--matrix-key") && more) matrixKey = [NSString stringWithUTF8String:argv[++i]];
        else if (!strcmp(a,"--long-key") && more) longKey = [NSString stringWithUTF8String:argv[++i]];
        else if (!strcmp(a,"--long-ks") && more) longKs = parse_list(argv[++i]);
        else need(NO,[NSString stringWithFormat:@"Unknown or incomplete argument %s",a]);
    }
    need(!(g_dump && g_compare),@"--dump and --compare are exclusive");
    need(!g_compare || g_commit,@"--compare reads the legacy dump from a commit run");
    need(!g_dump || !g_commit,@"--dump records the legacy run");
    need(g_tol>0 && g_tolLegacy>0 && g_chainTol>0,@"Tolerances must be positive");
    if (g_dump) {
        NSError *e = nil;
        need_ok([NSFileManager.defaultManager createDirectoryAtPath:g_dump withIntermediateDirectories:YES attributes:nil error:&e],e,@"dump directory");
    }
    NSSet<NSString *> *tierSet = [NSSet setWithArray:[tiers componentsSeparatedByString:@","]];
    for (NSString *t in tierSet) need([@[@"matrix",@"chain",@"long"] containsObject:t],@"Unknown tier");
    if (!longKs) longKs = quick ? @[@3,@7] : @[@0,@2,@3,@7,@8];

    NSURL *dir = NSBundle.mainBundle.executableURL.URLByDeletingLastPathComponent;
    NSDictionary *cfg = read_json([dir.path stringByAppendingPathComponent:@"config.json"])[@"text_config"];
    g_hidden = [cfg[@"hidden_size"] unsignedIntValue];
    need(g_hidden==2048,@"Unexpected hidden size");
    NSDictionary *prompts = read_json(promptPath);
    NSMutableData *matrixStore = [NSMutableData data], *longStore = [NSMutableData data];
    const BOOL needLong = [tierSet containsObject:@"long"];
    const uint32_t longP = 2046;
    const uint32_t *mIds = prompt_ids(prompts,matrixKey,160,matrixStore);
    const uint32_t mCount = (uint32_t)(matrixStore.length/sizeof(uint32_t));
    const uint32_t *lIds = needLong ? prompt_ids(prompts,longKey,longP+FollowOffset+FollowCount+9*(MaxVerify+FollowCount)+8,longStore) : NULL;
    const uint32_t lCount = needLong ? (uint32_t)(longStore.length/sizeof(uint32_t)) : 0;
    for (uint32_t i=0; i<mCount; ++i) need(mIds[i]<[cfg[@"vocab_size"] unsignedIntValue],@"Prompt token outside vocabulary");

    NSError *err = nil;
    g_gpu = MTLCreateSystemDefaultDevice();
    need(g_gpu!=nil,@"No Metal device");
    id<MTLLibrary> library = [g_gpu newLibraryWithURL:[dir URLByAppendingPathComponent:@"decoder.metallib"] error:&err];
    need(library!=nil,err.localizedDescription ?: @"Metal library unavailable");
    const q4_decoder_options options = {.expertMode=Q4DecoderExpertResident,.batchedAffine=dense,.deferredEngram=deferred,.b1Affine=b1,
                                        .prefixCommit=g_commit,.tileLimit=0};
    g_start = clock_ns();
    g_d = [[Q4Decoder alloc] initWithPackDirectory:pack config:cfg device:g_gpu library:library splitDirectory:nil options:options error:&err];
    need(g_d!=nil,err.localizedDescription ?: @"Target unavailable");
    const uint64_t loadNS = clock_ns()-g_start;
    [g_d setStepProfilingEnabled:YES gpuRanges:NO];
    need_ok([g_d setDFlash2TapCaptureEnabled:YES error:&err],err,@"tap capture");
    g_failures = [NSMutableArray array];
    g_refs = [NSMutableDictionary dictionary];

    NSMutableData *mIdBytes = [NSMutableData dataWithBytes:mIds length:mCount*sizeof(uint32_t)];
    NSMutableDictionary *identity = [@{@"kind":@"identity",@"mode":mode,@"prefix_commit":@(g_commit),
        @"build":read_json([dir.path stringByAppendingPathComponent:@"build.json"]),@"device":g_gpu.name,
        @"os":NSProcessInfo.processInfo.operatingSystemVersionString,
        @"pack_manifest_sha256":sha256_file([pack stringByAppendingPathComponent:@"manifest.json"]),
        @"config_sha256":sha256_file([dir.path stringByAppendingPathComponent:@"config.json"]),
        @"prompt_file_sha256":sha256_file(promptPath),@"matrix_key":matrixKey,@"matrix_ids_sha256_u32le":sha256(mIdBytes),
        @"options":@{@"batched_affine":@(dense),@"deferred_engram":@(deferred),@"b1_affine":@(b1),@"prefix_commit":@(g_commit),
                     @"tile_limit":@0,@"expert_mode":@"resident"},
        @"tiers":[tierSet.allObjects sortedArrayUsingSelector:@selector(compare:)],@"quick":@(quick),
        @"tolerances":@{@"clean_rel_l2":@(g_tol),@"legacy_rel_l2":@(g_tolLegacy),@"chain_final_rel_l2":@(g_chainTol),
                        @"note":@"this harness' own thresholds; legacy-vs-clean must be bitwise, commit-vs-clean may differ only by batch-width arithmetic"},
        @"follow_tokens":@(FollowCount),@"follow_offset":@(FollowOffset),@"deadline_s":@(g_deadlineNS/1000000000ull),
        @"load_ns_cold_process":@(loadNS),@"memory_after_load":memory_json(NULL),
        @"compare_dir":g_compare ?: [NSNull null],@"dump_dir":g_dump ?: [NSNull null]} mutableCopy];
    if (needLong) identity[@"long_key"] = longKey, identity[@"long_ids_sha256_u32le"] = sha256([NSData dataWithBytes:lIds length:lCount*sizeof(uint32_t)]),
        identity[@"long_prefix"] = @(longP), identity[@"long_ks"] = longKs;
    emit(identity);

    static const round_t shortChain[] = {{8,3},{8,8},{8,0},{5,5},{8,7},{3,2},{1,0},{8,1},{4,4},{8,5},{2,0},{8,8}};
    static const round_t longChain[] = {{8,1},{8,5},{8,0},{5,5},{8,7},{3,2},{8,8},{2,0},{8,4}};

    if ([tierSet containsObject:@"matrix"]) {
        // base prefix 98 (two-row index tail before the tile): every n=1..8, every k=0..n
        const uint32_t base = 98;
        for (uint32_t n=1; n<=MaxVerify && !g_incomplete; ++n) {
            if (quick && n!=1 && n!=3 && n!=8) continue;
            for (uint32_t k=0; k<=n; ++k) { if (out_of_time()) break; run_matrix_case(@"matrix",mIds,base,n,k); }
        }
        // the other three index-tail phases, widest and a narrow tile
        for (uint32_t P=96; P<=99 && !g_incomplete; ++P) {
            if (P==base || (quick && P!=97)) continue;
            for (uint32_t n=3; n<=MaxVerify; n+=5) {
                if (quick && n==3) continue;
                for (uint32_t k=0; k<=n; ++k) {
                    if (quick && k!=0 && k!=4 && k!=7) continue;
                    if (out_of_time()) break;
                    run_matrix_case(@"matrix",mIds,P,n,k);
                }
            }
        }
        [g_refs removeAllObjects];
    }
    if ([tierSet containsObject:@"chain"] && !g_incomplete)
        run_chain(@"chain",mIds,98,shortChain,quick ? 6 : (unsigned)(sizeof shortChain/sizeof *shortChain));
    if (needLong && !g_incomplete) {
        const uint32_t P = longP;
        for (NSNumber *kn in longKs) { if (out_of_time()) break; run_matrix_case(@"long",lIds,P,MaxVerify,kn.unsignedIntValue); }
        [g_refs removeAllObjects];
        if (!g_incomplete) run_chain(@"long-chain",lIds,P,longChain,quick ? 5 : (unsigned)(sizeof longChain/sizeof *longChain));
    }

    q4_decoder_profile finalProfile = profile_now();
    (void)finalProfile;
    if (g_incomplete) [g_failures addObject:@"deadline reached before every requested case ran"];
    if (g_cases==0) [g_failures addObject:@"no case ran"];
    if (g_compare && !g_comparedLegacy) [g_failures addObject:@"legacy comparison requested but no case was compared"];
    if (g_minSensitivity<10 && g_cases) [g_failures addObject:@"wrong-keep control not detectable at 10x tolerance"];
    NSMutableDictionary *summary = [@{@"kind":@"summary",@"mode":mode,@"cases":@(g_cases),@"cases_failed":@(g_casesFailed),
        @"incomplete":@(g_incomplete),@"failures":g_failures,@"pass":@(!g_failures.count),
        @"cases_keep_all":@(g_fullCases),@"cases_keep_partial":@(g_partialCases),@"cases_keep_none":@(g_zeroCases),
        @"resolve_forward_tiles_total":@(g_resolveTiles),@"resolve_prefix_replay_tiles_total":@(g_replayTiles),
        @"resolve_prefix_restore_buffers_total":@(g_restoreBuffers),
        @"clean_follow_logits_compared":@(g_comparedClean),@"clean_follow_logits_bitwise":@(g_bitwiseClean),
        @"max_rel_l2_vs_clean":num(g_maxRelClean),
        @"legacy_follow_logits_compared":@(g_comparedLegacy),@"legacy_follow_logits_bitwise":@(g_bitwiseLegacy),
        @"max_rel_l2_vs_legacy":num(g_maxRelLegacy),@"min_wrong_keep_sensitivity_ratio":num(g_minSensitivity),
        @"elapsed_s":@((double)(clock_ns()-g_start)*1e-9),@"memory_end":memory_json(NULL)} mutableCopy];
    emit(summary);
    return g_failures.count ? 3 : 0;
} }
