// ane.m -- phase0 ANE probe: per-case driver for a 1x1-conv-shaped linear layer on the Apple
// Neural Engine, baked weights vs dynamic (input-IOSurface) weights, plus the ANE->GPU handoff
// (measureMetal, interop.h).
//
//   ./probe IN OUT S baked|dynamic     -> exactly one JSON object on stdout, diagnostics on stderr
//
// Route (private AppleNeuralEngine.framework, normal runtime APIs only):
//   _ANEInMemoryModelDescriptor modelWithMILText:weights:optionsPlist:
//   -> _ANEInMemoryModel inMemoryModelWithDescriptor:   (compileWithQoS: / loadWithQoS: wrapper calls)
//   -> _ANERequest + _ANEIOSurfaceObject, evaluated with -[_ANEClient evaluateWithModel:options:request:qos:error:]
// The wrapper's own evaluateWithQoS:, -[_ANEClient doEvaluateDirectWithModel:...] and a client route
// with pre-mapped IOSurfaces are timed as comparisons.  Nothing falls back silently: every
// failure becomes status failed/unsupported with the stage and the NSError text.
#define ACCELERATE_NEW_LAPACK 1
#import <Foundation/Foundation.h>
#import <Accelerate/Accelerate.h>
#import <IOSurface/IOSurface.h>
#import <CommonCrypto/CommonDigest.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <signal.h>
#import <unistd.h>
#import <sys/stat.h>
#import <sys/sysctl.h>
#import <time.h>
#import "interop.h"
#import "kernels.h"

// ------------------------------------------------------------------ globals / plumbing

static int gSavedStdout = -1;
static volatile const char *gStage = "startup";
static char gWatchdogPrefix[400];
static const unsigned kQoS = 21;
static const int kWatchdogSeconds = 105;

static void stage(const char *s) { gStage = s; fprintf(stderr, "[ane] stage: %s\n", s); }

static void watchdogHandler(int sig) {
    (void)sig;
    const char *st = (const char *)gStage;
    (void)!write(gSavedStdout, gWatchdogPrefix, strlen(gWatchdogPrefix));
    (void)!write(gSavedStdout, st, strlen(st));
    (void)!write(gSavedStdout, "\"}\n", 3);
    _exit(4);
}

static inline uint64_t nowNs(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static inline double usBetween(uint64_t a, uint64_t b) { return (double)(b - a) / 1e3; }
static inline double msBetween(uint64_t a, uint64_t b) { return (double)(b - a) / 1e6; }

static NSString *errText(NSError *e) {
    if (!e) return @"returned NO without NSError";
    NSString *t = [NSString stringWithFormat:@"%@ code=%ld: %@", e.domain, (long)e.code, e.localizedDescription];
    return t.length > 700 ? [t substringToIndex:700] : t;
}

// ------------------------------------------------------------------ statistics

static int cmpDouble(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y);
}

// n, unit, min, p50, mean, p90, p99, max, stdev (sample), samples (execution order, raw).
// Percentiles are nearest-rank on the sorted samples.
static NSDictionary *akDist(const double *v, size_t n, NSString *unit) {
    if (!n) return @{@"n": @0, @"unit": unit};
    double *s = malloc(n * sizeof(double));
    memcpy(s, v, n * sizeof(double));
    qsort(s, n, sizeof(double), cmpDouble);
    double sum = 0;
    for (size_t i = 0; i < n; i++) sum += v[i];
    double mean = sum / (double)n, var = 0;
    for (size_t i = 0; i < n; i++) var += (v[i] - mean) * (v[i] - mean);
    double sd = n > 1 ? sqrt(var / (double)(n - 1)) : 0;
    NSMutableArray *samples = [NSMutableArray arrayWithCapacity:n];
    for (size_t i = 0; i < n; i++) [samples addObject:@(v[i])];
    #define PCT(p) s[(size_t)MAX(0.0, ceil((p) * (double)n) - 1.0)]
    NSDictionary *d = @{@"n": @(n), @"unit": unit, @"min": @(s[0]), @"p50": @(PCT(0.5)), @"mean": @(mean),
                        @"p90": @(PCT(0.9)), @"p99": @(PCT(0.99)), @"max": @(s[n - 1]), @"stdev": @(sd),
                        @"percentile_method": @"nearest-rank", @"samples": samples};
    #undef PCT
    free(s);
    return d;
}

static double distP50(NSDictionary *d) { return [d[@"p50"] doubleValue]; }

// ------------------------------------------------------------------ deterministic data + references

typedef struct { uint64_t s; } AKRng;
static uint64_t rngNext(AKRng *r) {
    r->s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = r->s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double rngU(AKRng *r) { return (double)(rngNext(r) >> 11) * (1.0 / 9007199254740992.0); }

// Mixed-sign, |v| >= 0.045 (no zeros), sparse 5x outliers, rounded to fp16.
static void genValues(_Float16 *x, size_t n, uint64_t seed, double scale, unsigned outlierEvery) {
    AKRng r = {seed};
    for (size_t i = 0; i < n; i++) {
        double mag = 0.05 + 0.95 * rngU(&r);
        double v = ((rngNext(&r) & 1) ? 1.0 : -1.0) * mag * scale;
        if (rngNext(&r) % outlierEvery == 0) v *= 5.0;
        x[i] = (_Float16)v;
    }
}

// Reference tolerances (all reported in the JSON).  Scaled by rms of the reference output.
static const double kRtol = 1.0 / 512.0;       // 2 * half-ulp(fp16) ~ 2 * 4.9e-4 relative, per element
static const double kAtolFrac = 1.0 / 256.0;   // absolute floor = kAtolFrac * rms(ref)
static const double kFloorFrac = 1.0 / 16.0;   // floored relative error uses max(|r|, kFloorFrac*rms)
static const double kL2Tol = 2.0e-3;           // ||y-r||_2 / ||r||_2
static const double kRefAgreeTol = 1.0e-11;    // naive-fp64 vs cblas-fp64, max|diff| / max|ref|

typedef struct {
    double maxAbs, maxRef, rmsRef, outRms, maxRelRaw, maxRelFloored, relL2, atol, floorv;
    double relRefVal, relOutVal;
    size_t count, nonfinite, violations, zeroRef, zeroRefNonzeroOut, exact, idxAbs, idxRel;
} AKMetrics;

static AKMetrics akCompare(const uint8_t *base, size_t pitch, const double *ref, size_t oc, size_t s) {
    AKMetrics m;
    memset(&m, 0, sizeof m);
    m.count = oc * s;
    double sumsq = 0;
    for (size_t i = 0; i < m.count; i++) {
        double a = fabs(ref[i]);
        if (a > m.maxRef) m.maxRef = a;
        sumsq += a * a;
    }
    m.rmsRef = sqrt(sumsq / (double)m.count);
    m.atol = kAtolFrac * m.rmsRef;
    m.floorv = kFloorFrac * m.rmsRef;
    double errsq = 0, outsq = 0;
    for (size_t o = 0; o < oc; o++) {
        const _Float16 *row = (const _Float16 *)(base + o * pitch);
        for (size_t t = 0; t < s; t++) {
            double r = ref[o * s + t], y = (double)row[t];
            if (!isfinite(y)) { m.nonfinite++; m.violations++; continue; }
            double e = fabs(y - r);
            errsq += e * e;
            outsq += y * y;
            if (e == 0) m.exact++;
            if (e > m.maxAbs) { m.maxAbs = e; m.idxAbs = o * s + t; }
            if (e > m.atol + kRtol * fabs(r)) m.violations++;
            if (r != 0) {
                double rel = e / fabs(r);
                if (rel > m.maxRelRaw) { m.maxRelRaw = rel; m.idxRel = o * s + t; m.relRefVal = r; m.relOutVal = y; }
            } else {
                m.zeroRef++;
                if (y != 0) m.zeroRefNonzeroOut++;
            }
            double rf = e / fmax(fabs(r), m.floorv);
            if (rf > m.maxRelFloored) m.maxRelFloored = rf;
        }
    }
    m.relL2 = sumsq > 0 ? sqrt(errsq) / sqrt(sumsq) : INFINITY;
    m.outRms = sqrt(outsq / (double)m.count);
    return m;
}

static BOOL akPass(const AKMetrics *m) {
    return m->nonfinite == 0 && m->violations == 0 && m->maxRef > 0 && m->outRms > 0 && m->relL2 <= kL2Tol &&
           isfinite(m->relL2);
}

static NSDictionary *metricsDict(const AKMetrics *m, NSString *refName) {
    return @{@"reference": refName, @"pass": @(akPass(m)), @"elements": @(m->count), @"nonfinite": @(m->nonfinite),
             @"max_abs_err": @(m->maxAbs), @"max_abs_err_index": @(m->idxAbs), @"max_ref_abs": @(m->maxRef),
             @"rms_ref": @(m->rmsRef), @"rms_out": @(m->outRms),
             @"max_rel_err_raw": @(m->maxRelRaw), @"max_rel_err_raw_index": @(m->idxRel),
             @"max_rel_err_raw_ref": @(m->relRefVal), @"max_rel_err_raw_out": @(m->relOutVal),
             @"max_rel_err_floored": @(m->maxRelFloored), @"rel_floor": @(m->floorv),
             @"rel_l2_err": @(m->relL2), @"atol": @(m->atol), @"tolerance_violations": @(m->violations),
             @"zero_ref_elements": @(m->zeroRef), @"zero_ref_nonzero_out": @(m->zeroRefNonzeroOut),
             @"bit_exact_elements": @(m->exact)};
}

static uint64_t fnv1aLogical(const uint8_t *base, size_t pitch, size_t oc, size_t s) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t o = 0; o < oc; o++) {
        const uint8_t *p = base + o * pitch;
        for (size_t i = 0; i < s * 2; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    }
    return h;
}

static void refNaive(const double *W, const double *X, double *Y, size_t ic, size_t oc, size_t s) {
    for (size_t o = 0; o < oc; o++) {
        double *y = Y + o * s;
        memset(y, 0, s * sizeof(double));
        for (size_t c = 0; c < ic; c++) {
            double w = W[o * ic + c];
            const double *x = X + c * s;
            for (size_t t = 0; t < s; t++) y[t] += w * x[t];
        }
    }
}
static void refBlas(const double *W, const double *X, double *Y, size_t ic, size_t oc, size_t s) {
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)oc, (int)s, (int)ic, 1.0, W, (int)ic, X, (int)s, 0.0, Y,
                (int)s);
}

// One checked case: inputs (fp16) plus two independently computed fp64 references.
@interface AKRef : NSObject {
  @public
    NSString *name;
    double *r1, *r2;       // r1: direct/naive, r2: independent (cblas / dgemm)
    size_t n;
    double agree;          // max|r1-r2| / max|r1|
}
@end
@implementation AKRef
- (void)dealloc { free(r1); free(r2); }
@end

// ------------------------------------------------------------------ ANE model run

static NSDictionary *gEmpty;

static NSString *hexNonce(void) {
    return [NSString stringWithFormat:@"%08X%08X%08X", arc4random(), arc4random(), (unsigned)getpid()];
}

static NSString *sha256Hex(NSData *d) {
    uint8_t h[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(d.bytes, (CC_LONG)d.length, h);
    NSMutableString *s = [NSMutableString string];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) [s appendFormat:@"%02x", h[i]];
    return s;
}

static IOSurfaceRef makeSurface(size_t bytes) {
    size_t alloc = (bytes + 65535) & ~(size_t)65535;
    if (alloc < 65536) alloc = 65536;
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef) @{
        (id)kIOSurfaceWidth: @(alloc), (id)kIOSurfaceHeight: @1, (id)kIOSurfaceBytesPerElement: @1,
        (id)kIOSurfaceBytesPerRow: @(alloc), (id)kIOSurfaceAllocSize: @(alloc), (id)kIOSurfacePixelFormat: @0});
    if (s) {
        IOSurfaceLock(s, 0, NULL);
        memset(IOSurfaceGetBaseAddress(s), 0, IOSurfaceGetAllocSize(s));
        IOSurfaceUnlock(s, 0, NULL);
    }
    return s;
}

static size_t align64(size_t v) { return (v + 63) / 64 * 64; }

enum { AKRouteClient = 0, AKRouteWrapper = 1, AKRouteDirect = 2, AKRouteClientMapped = 3 };
static NSString *routeName(int r) {
    switch (r) {
        case AKRouteClient: return @"_ANEClient evaluateWithModel:options:request:qos:error: (model = _ANEInMemoryModel)";
        case AKRouteWrapper: return @"_ANEInMemoryModel evaluateWithQoS:options:request:error: (wrapper)";
        case AKRouteDirect: return @"_ANEClient doEvaluateDirectWithModel:options:request:qos:error: (model = _ANEInMemoryModel)";
        default: return @"_ANEClient mapIOSurfacesWithModel:request:cacheInference: + evaluateWithModel:... (model = _ANEModel)";
    }
}

@interface AKRun : NSObject {
  @public
    AKKind kind;
    int ic, oc, s, width;               // logical tokens s, MIL column count width (>= s)
    size_t pitchIn, pitchOut;
    IOSurfaceRef in, out;
    BOOL unsupported;                   // last failure was a platform "cannot do this" rather than a runtime failure
    double compileMs, loadMs;
    BOOL existsBefore, existsAfter, dirRemoved;
    NSString *nonce, *hex, *dir, *milSha, *cleanupNote;
    NSString *milText;
}
- (instancetype)initKind:(AKKind)k ic:(int)i oc:(int)o s:(int)sv width:(int)w;
- (NSString *)compileWithWeights:(const _Float16 *)W;
- (NSString *)load;
- (NSString *)allocPitchIn:(size_t)pi pitchOut:(size_t)po;
- (void)writeAct:(const _Float16 *)X;
- (void)writeWeightsPacked:(const _Float16 *)WT;   // dynamic kinds; WT is [ic][oc]
- (void)poisonOutput;
- (BOOL)eval:(int)route err:(NSString **)err;
- (void)teardown;
- (size_t)rowBytesIn;
- (size_t)rowBytesOut;
- (BOOL)isDynamic;
@end

@implementation AKRun {
    id _desc, _model, _client, _request, _inObj, _outObj, _mappedModel;
    BOOL _loaded, _mapped;
}
- (instancetype)initKind:(AKKind)k ic:(int)i oc:(int)o s:(int)sv width:(int)w {
    if ((self = [super init])) { kind = k; ic = i; oc = o; s = sv; width = w; }
    return self;
}
- (BOOL)isDynamic { return kind != AKKindBakedConv; }
- (size_t)rowBytesIn { return (size_t)(width + ([self isDynamic] ? oc : 0)) * 2; }
- (size_t)rowBytesOut { return (size_t)width * 2; }

- (NSString *)compileWithWeights:(const _Float16 *)W {
    Class cDesc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    Class cModel = NSClassFromString(@"_ANEInMemoryModel");
    Class cClient = NSClassFromString(@"_ANEClient");
    if (!cDesc || !cModel || !cClient) { unsupported = YES; return @"private ANE classes missing (_ANEInMemoryModelDescriptor/_ANEInMemoryModel/_ANEClient)"; }
    SEL selDesc = NSSelectorFromString(@"modelWithMILText:weights:optionsPlist:");
    SEL selModel = NSSelectorFromString(@"inMemoryModelWithDescriptor:");
    SEL selCompile = NSSelectorFromString(@"compileWithQoS:options:error:");
    SEL selShared = NSSelectorFromString(@"sharedConnection");
    if (![cDesc respondsToSelector:selDesc] || ![cModel respondsToSelector:selModel] ||
        ![cModel instancesRespondToSelector:selCompile] || ![cClient respondsToSelector:selShared]) {
        unsupported = YES;
        return @"required _ANE descriptor/model/client selectors missing";
    }
    nonce = hexNonce();
    milText = AKMil(kind, ic, oc, width, nonce);
    NSData *milData = [milText dataUsingEncoding:NSUTF8StringEncoding];
    milSha = sha256Hex(milData);
    NSData *blob = nil;
    NSDictionary *weights = @{};
    if (kind == AKKindBakedConv) {
        blob = AKWeightBlob(W, (size_t)ic * oc);
        weights = @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": blob}};
    }
    @try {
        _desc = ((id (*)(Class, SEL, id, id, id))objc_msgSend)(cDesc, selDesc, milData, weights, nil);
        if (!_desc) return @"modelWithMILText:weights:optionsPlist: returned nil";
        _model = ((id (*)(Class, SEL, id))objc_msgSend)(cModel, selModel, _desc);
        if (!_model) return @"inMemoryModelWithDescriptor: returned nil";
        _client = ((id (*)(Class, SEL))objc_msgSend)(cClient, selShared);
        if (!_client) return @"_ANEClient sharedConnection returned nil";
        hex = ((id (*)(id, SEL))objc_msgSend)(_model, NSSelectorFromString(@"hexStringIdentifier"));
        if (!hex.length) return @"hexStringIdentifier empty";
        dir = [NSTemporaryDirectory() stringByAppendingPathComponent:hex];
        NSFileManager *fm = [NSFileManager defaultManager];
        if ([fm fileExistsAtPath:dir]) return [NSString stringWithFormat:@"model directory unexpectedly pre-exists (%@)", hex];
        NSError *e = nil;
        if (![fm createDirectoryAtPath:[dir stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:&e])
            return [NSString stringWithFormat:@"create model dir: %@", errText(e)];
        if (![milData writeToFile:[dir stringByAppendingPathComponent:@"model.mil"] atomically:YES])
            return @"write model.mil failed";
        if (blob && ![blob writeToFile:[dir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES])
            return @"write weight.bin failed";
        SEL selExists = NSSelectorFromString(@"compiledModelExists");
        existsBefore = [_model respondsToSelector:selExists] ? ((BOOL (*)(id, SEL))objc_msgSend)(_model, selExists) : NO;
        e = nil;
        uint64_t t0 = nowNs();
        BOOL ok = ((BOOL (*)(id, SEL, unsigned, id, NSError **))objc_msgSend)(_model, selCompile, kQoS, gEmpty, &e);
        compileMs = msBetween(t0, nowNs());
        existsAfter = [_model respondsToSelector:selExists] ? ((BOOL (*)(id, SEL))objc_msgSend)(_model, selExists) : NO;
        if (!ok) { unsupported = YES; return [NSString stringWithFormat:@"compile rejected: %@", errText(e)]; }
    } @catch (NSException *x) {
        return [NSString stringWithFormat:@"compile exception: %@", x.reason];
    }
    return nil;
}

- (NSString *)load {
    SEL selLoad = NSSelectorFromString(@"loadWithQoS:options:error:");
    if (![_model respondsToSelector:selLoad]) { unsupported = YES; return @"loadWithQoS:options:error: missing"; }
    @try {
        NSError *e = nil;
        uint64_t t0 = nowNs();
        BOOL ok = ((BOOL (*)(id, SEL, unsigned, id, NSError **))objc_msgSend)(_model, selLoad, kQoS, gEmpty, &e);
        loadMs = msBetween(t0, nowNs());
        if (!ok) return [NSString stringWithFormat:@"load failed: %@", errText(e)];
        _loaded = YES;
    } @catch (NSException *x) {
        return [NSString stringWithFormat:@"load exception: %@", x.reason];
    }
    return nil;
}

- (NSString *)allocPitchIn:(size_t)pi pitchOut:(size_t)po {
    if (_mapped) { [self unmap]; }
    if (in) { CFRelease(in); in = NULL; }
    if (out) { CFRelease(out); out = NULL; }
    pitchIn = pi;
    pitchOut = po;
    in = makeSurface((size_t)ic * pi);
    out = makeSurface((size_t)oc * po);
    if (!in || !out) return @"IOSurfaceCreate failed";
    Class cIO = NSClassFromString(@"_ANEIOSurfaceObject");
    Class cReq = NSClassFromString(@"_ANERequest");
    SEL selObj = NSSelectorFromString(@"objectWithIOSurface:");
    SEL selReq = NSSelectorFromString(@"requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:");
    if (!cIO || !cReq || ![cIO respondsToSelector:selObj] || ![cReq respondsToSelector:selReq]) {
        unsupported = YES;
        return @"_ANEIOSurfaceObject/_ANERequest selectors missing";
    }
    @try {
        _inObj = ((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(cIO, selObj, in);
        _outObj = ((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(cIO, selObj, out);
        _request = ((id (*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(cReq, selReq, @[_inObj], @[@0], @[_outObj], @[@0], nil, nil, @0);
        if (!_request) return @"_ANERequest creation returned nil";
    } @catch (NSException *x) {
        return [NSString stringWithFormat:@"request exception: %@", x.reason];
    }
    return nil;
}

- (void)writeAct:(const _Float16 *)X {
    IOSurfaceLock(in, 0, NULL);
    uint8_t *b = IOSurfaceGetBaseAddress(in);
    for (int c = 0; c < ic; c++) memcpy(b + (size_t)c * pitchIn, X + (size_t)c * s, (size_t)s * 2);
    IOSurfaceUnlock(in, 0, NULL);
}

- (void)writeWeightsPacked:(const _Float16 *)WT {
    IOSurfaceLock(in, 0, NULL);
    uint8_t *b = IOSurfaceGetBaseAddress(in);
    for (int c = 0; c < ic; c++) memcpy(b + (size_t)c * pitchIn + (size_t)width * 2, WT + (size_t)c * oc, (size_t)oc * 2);
    IOSurfaceUnlock(in, 0, NULL);
}

- (void)poisonOutput {
    IOSurfaceLock(out, 0, NULL);
    memset(IOSurfaceGetBaseAddress(out), 0x7F, (size_t)oc * pitchOut);   // fp16 0x7F7F = NaN
    IOSurfaceUnlock(out, 0, NULL);
}

- (void)unmap {
    SEL selUnmap = NSSelectorFromString(@"unmapIOSurfacesWithModel:request:");
    if (_mapped && _mappedModel && [_client respondsToSelector:selUnmap]) {
        @try { ((void (*)(id, SEL, id, id))objc_msgSend)(_client, selUnmap, _mappedModel, _request); } @catch (NSException *x) {}
    }
    _mapped = NO;
}

- (BOOL)eval:(int)route err:(NSString **)err {
    NSError *e = nil;
    BOOL ok = NO;
    @try {
        switch (route) {
            case AKRouteClient: {
                SEL sel = NSSelectorFromString(@"evaluateWithModel:options:request:qos:error:");
                if (![_client respondsToSelector:sel]) { if (err) *err = @"_ANEClient evaluateWithModel:... missing"; return NO; }
                ok = ((BOOL (*)(id, SEL, id, id, id, unsigned, NSError **))objc_msgSend)(_client, sel, _model, gEmpty, _request, kQoS, &e);
                break;
            }
            case AKRouteWrapper: {
                SEL sel = NSSelectorFromString(@"evaluateWithQoS:options:request:error:");
                if (![_model respondsToSelector:sel]) { if (err) *err = @"evaluateWithQoS:options:request:error: missing"; return NO; }
                ok = ((BOOL (*)(id, SEL, unsigned, id, id, NSError **))objc_msgSend)(_model, sel, kQoS, gEmpty, _request, &e);
                break;
            }
            case AKRouteDirect: {
                SEL sel = NSSelectorFromString(@"doEvaluateDirectWithModel:options:request:qos:error:");
                if (![_client respondsToSelector:sel]) { if (err) *err = @"_ANEClient doEvaluateDirectWithModel:... missing"; return NO; }
                ok = ((BOOL (*)(id, SEL, id, id, id, unsigned, NSError **))objc_msgSend)(_client, sel, _model, gEmpty, _request, kQoS, &e);
                break;
            }
            default: {
                SEL selMap = NSSelectorFromString(@"mapIOSurfacesWithModel:request:cacheInference:error:");
                SEL selEv = NSSelectorFromString(@"evaluateWithModel:options:request:qos:error:");
                if (!_mapped) {
                    if (![_client respondsToSelector:selMap]) { if (err) *err = @"_ANEClient mapIOSurfaces... missing"; return NO; }
                    _mappedModel = ((id (*)(id, SEL))objc_msgSend)(_model, NSSelectorFromString(@"model"));
                    if (!_mappedModel) { if (err) *err = @"_ANEInMemoryModel model returned nil"; return NO; }
                    BOOL mok = ((BOOL (*)(id, SEL, id, id, BOOL, NSError **))objc_msgSend)(_client, selMap, _mappedModel, _request, YES, &e);
                    if (!mok) { if (err) *err = [NSString stringWithFormat:@"mapIOSurfaces failed: %@", errText(e)]; return NO; }
                    _mapped = YES;
                }
                ok = ((BOOL (*)(id, SEL, id, id, id, unsigned, NSError **))objc_msgSend)(_client, selEv, _mappedModel, gEmpty, _request, kQoS, &e);
            }
        }
    } @catch (NSException *x) {
        if (err) *err = [NSString stringWithFormat:@"eval exception: %@", x.reason];
        return NO;
    }
    if (!ok && err) *err = errText(e);
    return ok;
}

- (void)teardown {
    [self unmap];
    NSFileManager *fm = [NSFileManager defaultManager];
    @try {
        if (_loaded) {
            NSError *e = nil;
            ((BOOL (*)(id, SEL, unsigned, NSError **))objc_msgSend)(_model, NSSelectorFromString(@"unloadWithQoS:error:"), kQoS, &e);
            _loaded = NO;
        }
        SEL selPurge = NSSelectorFromString(@"purgeCompiledModel");
        if (_model && [_model respondsToSelector:selPurge]) ((void (*)(id, SEL))objc_msgSend)(_model, selPurge);
    } @catch (NSException *x) { cleanupNote = [NSString stringWithFormat:@"unload/purge exception: %@", x.reason]; }
    if (dir.length) {
        // Only ever remove the exact per-model directory: <tmp>/<hexStringIdentifier>, which this run
        // created (it must not have pre-existed) and whose identity embeds this run's nonce.
        NSString *expect = [NSTemporaryDirectory() stringByAppendingPathComponent:hex];
        NSCharacterSet *bad = [[NSCharacterSet characterSetWithCharactersInString:@"0123456789ABCDEFabcdef_"] invertedSet];
        struct stat st;
        BOOL idOK = hex.length >= 32 && [hex rangeOfCharacterFromSet:bad].location == NSNotFound;
        if (!idOK || ![dir isEqualToString:expect]) {
            cleanupNote = @"refused to remove unexpected model directory";
        } else if (lstat(dir.fileSystemRepresentation, &st) != 0) {
            dirRemoved = YES;   // already gone (purged by the framework)
        } else if (!S_ISDIR(st.st_mode)) {
            cleanupNote = @"model path is not a directory; left in place";
        } else {
            NSError *e = nil;
            dirRemoved = [fm removeItemAtPath:dir error:&e];
            if (!dirRemoved) cleanupNote = [NSString stringWithFormat:@"remove failed: %@", errText(e)];
        }
    }
    if (in) { CFRelease(in); in = NULL; }
    if (out) { CFRelease(out); out = NULL; }
}
@end

// ------------------------------------------------------------------ case context

@interface AKCtx : NSObject {
  @public
    int ic, oc, s;
    BOOL dynamic;
    NSMutableDictionary *R, *N;          // top-level result, numerical details
    NSMutableArray *sets, *failures;
    BOOL unsupported;
    double aggMaxRelRaw, aggMaxAbs, aggMaxRelL2, aggMaxRelFloored;
    size_t aggSetsChecked;
    _Float16 *X1, *X2, *WA, *WB, *WC;     // X*: [ic][s]; W*: [oc][ic]
    _Float16 *WTA, *WTB, *WTC;            // packed K-major [ic][oc] (dynamic)
    double *Xd1, *Xd2, *WdA, *WdB, *WdC;
    AKRef *refA, *refB, *refAX2, *refC;
}
@end
@implementation AKCtx
- (void)dealloc {
    free(X1); free(X2); free(WA); free(WB); free(WC); free(WTA); free(WTB); free(WTC);
    free(Xd1); free(Xd2); free(WdA); free(WdB); free(WdC);
}
@end

static void toDouble(const _Float16 *a, double *d, size_t n) { for (size_t i = 0; i < n; i++) d[i] = (double)a[i]; }
static void packK(const _Float16 *W, _Float16 *WT, size_t ic, size_t oc) {
    for (size_t o = 0; o < oc; o++) for (size_t c = 0; c < ic; c++) WT[c * oc + o] = W[o * ic + c];
}

static AKRef *buildRef(NSString *name, const double *W, const double *X, size_t ic, size_t oc, size_t s, BOOL gather, const size_t *gatherIdx, const double *gatherSign) {
    AKRef *r = [AKRef new];
    r->name = name;
    r->n = oc * s;
    r->r1 = malloc(r->n * sizeof(double));
    r->r2 = malloc(r->n * sizeof(double));
    if (gather) {   // selector weights: y[o][t] = sign[o] * x[idx[o]][t], independent of the dgemm below
        for (size_t o = 0; o < oc; o++) for (size_t t = 0; t < s; t++) r->r1[o * s + t] = gatherSign[o] * X[gatherIdx[o] * s + t];
    } else {
        refNaive(W, X, r->r1, ic, oc, s);
    }
    refBlas(W, X, r->r2, ic, oc, s);
    double maxDiff = 0, maxRef = 0;
    for (size_t i = 0; i < r->n; i++) {
        maxDiff = fmax(maxDiff, fabs(r->r1[i] - r->r2[i]));
        maxRef = fmax(maxRef, fabs(r->r1[i]));
    }
    r->agree = maxRef > 0 ? maxDiff / maxRef : INFINITY;
    return r;
}

// Compare the run's output surface to both references and record a set entry; returns pass.
// fatal: the check counts in the aggregate and a failure is appended to the case failures; a
// non-fatal check (comparison routes) is only reported in its set entry.
static BOOL verifyRun(AKCtx *c, AKRun *run, NSString *label, AKRef *ref, NSDictionary *extra, uint64_t *hashOut, BOOL fatal) {
    IOSurfaceLock(run->out, kIOSurfaceLockReadOnly, NULL);
    const uint8_t *base = IOSurfaceGetBaseAddress(run->out);
    AKMetrics m1 = akCompare(base, run->pitchOut, ref->r1, run->oc, run->s);
    AKMetrics m2 = akCompare(base, run->pitchOut, ref->r2, run->oc, run->s);
    uint64_t h = fnv1aLogical(base, run->pitchOut, run->oc, run->s);
    IOSurfaceUnlock(run->out, kIOSurfaceLockReadOnly, NULL);
    if (hashOut) *hashOut = h;
    BOOL refsOK = ref->agree <= kRefAgreeTol;
    BOOL pass = akPass(&m1) && akPass(&m2) && refsOK;
    if (fatal) {
        c->aggSetsChecked++;
        c->aggMaxRelRaw = fmax(c->aggMaxRelRaw, fmax(m1.maxRelRaw, m2.maxRelRaw));
        c->aggMaxAbs = fmax(c->aggMaxAbs, fmax(m1.maxAbs, m2.maxAbs));
        c->aggMaxRelL2 = fmax(c->aggMaxRelL2, fmax(m1.relL2, m2.relL2));
        c->aggMaxRelFloored = fmax(c->aggMaxRelFloored, fmax(m1.maxRelFloored, m2.maxRelFloored));
    }
    NSMutableDictionary *d = [@{@"label": label, @"pass": @(pass), @"reference_agreement_rel": @(ref->agree),
                                @"reference_agreement_pass": @(refsOK),
                                @"vs_ref1": metricsDict(&m1, [NSString stringWithFormat:@"%@ ref1 (direct/naive fp64)", ref->name]),
                                @"vs_ref2": metricsDict(&m2, [NSString stringWithFormat:@"%@ ref2 (cblas_dgemm fp64)", ref->name]),
                                @"output_fnv1a64": [NSString stringWithFormat:@"%016llx", h]} mutableCopy];
    if (extra) [d addEntriesFromDictionary:extra];
    [c->sets addObject:d];
    if (!pass && fatal) [c->failures addObject:[NSString stringWithFormat:@"numerical check failed: %@ (rel_l2 ref1 %.3e, violations %zu, nonfinite %zu, refs agree %d)",
                                       label, m1.relL2, m1.violations, m1.nonfinite, refsOK]];
    return pass;
}

// Timed eval loop; samples in microseconds (wall, single synchronous call each).
static NSString *timeEvals(AKRun *run, int route, size_t n, double *samples) {
    for (size_t i = 0; i < n; i++) {
        NSString *e = nil;
        uint64_t t0 = nowNs();
        BOOL ok = [run eval:route err:&e];
        uint64_t t1 = nowNs();
        samples[i] = usBetween(t0, t1);
        if (!ok) return [NSString stringWithFormat:@"eval %zu failed: %@", i, e];
    }
    return nil;
}

// ------------------------------------------------------------------ JSON

static id sanitize(id v) {
    if ([v isKindOfClass:[NSNumber class]]) {
        NSNumber *n = v;
        if (CFGetTypeID((__bridge CFTypeRef)n) == CFBooleanGetTypeID()) return n;
        if (!isfinite(n.doubleValue)) return [NSNull null];
        return n;
    }
    if ([v isKindOfClass:[NSDictionary class]]) {
        NSMutableDictionary *o = [NSMutableDictionary dictionaryWithCapacity:[v count]];
        [(NSDictionary *)v enumerateKeysAndObjectsUsingBlock:^(id k, id x, BOOL *stop) { o[[k description]] = sanitize(x); }];
        return o;
    }
    if ([v isKindOfClass:[NSArray class]]) {
        NSMutableArray *o = [NSMutableArray arrayWithCapacity:[v count]];
        for (id x in (NSArray *)v) [o addObject:sanitize(x)];
        return o;
    }
    if ([v isKindOfClass:[NSString class]] || v == [NSNull null]) return v;
    return [v description];
}

static void emit(NSDictionary *result) {
    NSDictionary *clean = sanitize(result);
    NSError *e = nil;
    NSData *d = [NSJSONSerialization dataWithJSONObject:clean options:NSJSONWritingSortedKeys error:&e];
    if (!d) {
        fprintf(stderr, "[ane] JSON serialization failed: %s\n", errText(e).UTF8String);
        NSDictionary *fb = @{@"status": @"failed", @"error": @"JSON serialization failed",
                             @"in_c": result[@"in_c"] ?: @0, @"out_c": result[@"out_c"] ?: @0, @"s": result[@"s"] ?: @0, @"mode": result[@"mode"] ?: @""};
        d = [NSJSONSerialization dataWithJSONObject:fb options:0 error:nil];
    }
    const uint8_t *p = d.bytes;
    size_t left = d.length;
    while (left) { ssize_t w = write(gSavedStdout, p, left); if (w <= 0) break; p += w; left -= (size_t)w; }
    (void)!write(gSavedStdout, "\n", 1);
}

static NSString *sysctlString(const char *name) {
    size_t n = 0;
    if (sysctlbyname(name, NULL, &n, NULL, 0) != 0 || !n) return @"";
    char *b = malloc(n);
    sysctlbyname(name, b, &n, NULL, 0);
    NSString *s = [NSString stringWithUTF8String:b];
    free(b);
    return s ?: @"";
}

// ------------------------------------------------------------------ the case

static NSString *failCase(AKCtx *c, NSString *msg) {
    [c->failures addObject:msg];
    return msg;
}

// Run stages; returns nil on success, a failure message otherwise (also appended to c->failures).
static NSString *runStages(AKCtx *c, AKRun **outPrimary) {
    const int ic = c->ic, oc = c->oc, s = c->s;
    const BOOL dyn = c->dynamic;
    NSMutableDictionary *N = c->N;
    const double flopsLogical = 2.0 * ic * oc * s;

    // ---- data + references
    stage("data_and_references");
    uint64_t seedBase = 0x414E450000000000ULL ^ ((uint64_t)ic << 36) ^ ((uint64_t)oc << 20) ^ (uint64_t)s;
    size_t nx = (size_t)ic * s, nw = (size_t)ic * oc;
    c->X1 = malloc(nx * 2); c->X2 = malloc(nx * 2);
    c->WA = malloc(nw * 2); c->WB = malloc(nw * 2); c->WC = malloc(nw * 2);
    genValues(c->X1, nx, seedBase ^ 0x11, 0.9, 29);
    genValues(c->X2, nx, seedBase ^ 0x22, 0.9, 31);
    double wscale = 1.6 / sqrt((double)ic);
    genValues(c->WA, nw, seedBase ^ 0x33, wscale, 37);
    genValues(c->WB, nw, seedBase ^ 0x44, wscale, 41);
    // Selector weights: row o picks input channel idx[o] with sign sgn[o] (exactly +-1.0, rest 0).
    size_t *gidx = malloc((size_t)oc * sizeof(size_t));
    double *gsgn = malloc((size_t)oc * sizeof(double));
    memset(c->WC, 0, nw * 2);
    for (int o = 0; o < oc; o++) {
        gidx[o] = ((size_t)o * 37 + 11) % (size_t)ic;
        gsgn[o] = (o & 1) ? -1.0 : 1.0;
        c->WC[(size_t)o * ic + gidx[o]] = (_Float16)gsgn[o];
    }
    c->Xd1 = malloc(nx * 8); c->Xd2 = malloc(nx * 8);
    c->WdA = malloc(nw * 8); c->WdB = malloc(nw * 8); c->WdC = malloc(nw * 8);
    toDouble(c->X1, c->Xd1, nx); toDouble(c->X2, c->Xd2, nx);
    toDouble(c->WA, c->WdA, nw); toDouble(c->WB, c->WdB, nw); toDouble(c->WC, c->WdC, nw);
    if (dyn) {
        c->WTA = malloc(nw * 2); c->WTB = malloc(nw * 2); c->WTC = malloc(nw * 2);
        packK(c->WA, c->WTA, ic, oc); packK(c->WB, c->WTB, ic, oc); packK(c->WC, c->WTC, ic, oc);
    }
    uint64_t tr0 = nowNs();
    c->refA = buildRef(@"W_A,X_1", c->WdA, c->Xd1, ic, oc, s, NO, NULL, NULL);
    if (dyn) {
        c->refB = buildRef(@"W_B,X_1", c->WdB, c->Xd1, ic, oc, s, NO, NULL, NULL);
        c->refC = buildRef(@"W_selector,X_2", c->WdC, c->Xd2, ic, oc, s, YES, gidx, gsgn);
    } else {
        c->refB = buildRef(@"W_B,X_1 (rebaked)", c->WdB, c->Xd1, ic, oc, s, NO, NULL, NULL);
        c->refAX2 = buildRef(@"W_A,X_2", c->WdA, c->Xd2, ic, oc, s, NO, NULL, NULL);
    }
    double refMs = msBetween(tr0, nowNs());
    free(gidx); free(gsgn);
    N[@"references"] = @{@"ref1": @"direct fp64 accumulation (ordered per output row: for c, y[t] += w*x[t]) / gather for selector",
                         @"ref2": @"Accelerate cblas_dgemm fp64 (independent blocked/FMA summation order)",
                         @"inputs": @"fp16 values widened exactly to fp64; output compared as fp16 widened to fp64",
                         @"reference_agreement_rel_A": @(c->refA->agree), @"reference_agreement_tol": @(kRefAgreeTol),
                         @"wall_ms": @(refMs),
                         @"selector": dyn ? @"W_selector: row o has a single +-1.0 at channel (37*o+11) mod in_c, sign (-1)^o; y must equal +-x gathered from X_2 (no accumulation involved)" : @"n/a"};
    N[@"data"] = @{@"seed_base": [NSString stringWithFormat:@"%016llx", seedBase],
                   @"generator": @"splitmix64; |v| in [0.05,1] * scale with random sign, sparse x5 outliers, rounded to fp16; never zero",
                   @"activation_scale": @0.9, @"weight_scale": @(wscale), @"activation_layout": @"X[c][t], c < in_c, t < S",
                   @"weight_layout": @"W[o][c]; dynamic packing wt[c][o] = W[o][c] at row offset S (scalars)"};
    N[@"tolerance"] = @{@"rule": @"per element |y-r| <= atol + rtol*|r| with atol = atol_frac*rms(r); also rel_l2 <= l2_tol; any nonfinite fails; both references must pass and agree",
                        @"rtol": @(kRtol), @"atol_frac": @(kAtolFrac), @"l2_tol": @(kL2Tol), @"floor_frac_for_floored_rel": @(kFloorFrac),
                        @"max_rel_err_raw": @"max over |r|>0 of |y-r|/|r| (unfloored; dominated by near-zero references, informational)"};

    // ---- primary kernel
    stage("compile");
    AKKind kind = dyn ? AKKindDynMatmul : AKKindBakedConv;
    AKRun *run = [[AKRun alloc] initKind:kind ic:ic oc:oc s:s width:s];
    *outPrimary = run;
    NSString *err = [run compileWithWeights:dyn ? NULL : c->WA];
    if (err) { c->unsupported = run->unsupported; return failCase(c, [NSString stringWithFormat:@"primary compile: %@", err]); }
    c->R[@"compile_ms"] = @(run->compileMs);
    stage("load");
    err = [run load];
    if (err) { c->unsupported = run->unsupported; return failCase(c, [NSString stringWithFormat:@"primary load: %@", err]); }
    c->R[@"load_ms"] = @(run->loadMs);
    N[@"kernel"] = @{@"kind": @(AKKindName(kind)), @"mil_width": @(s), @"mil_sha256": run->milSha, @"nonce": run->nonce,
                     @"model_hex_id": run->hex, @"compiled_model_exists_before_compile": @(run->existsBefore),
                     @"compiled_model_exists_after_compile": @(run->existsAfter),
                     @"compile_unique_nonce_cold": @(!run->existsBefore)};

    // ---- geometry probe (row pitch) + first eval
    stage("geometry_and_first_eval");
    size_t rbIn = [run rowBytesIn], rbOut = [run rowBytesOut];
    size_t cands[4] = {align64(rbIn), rbIn, (rbIn + 127) / 128 * 128, (rbIn + 255) / 256 * 256};
    size_t candsO[4] = {align64(rbOut), rbOut, (rbOut + 127) / 128 * 128, (rbOut + 255) / 256 * 256};
    NSMutableArray *probes = [NSMutableArray array];
    BOOL geomOK = NO;
    double firstEvalUs = -1;
    NSString *firstEvalNote = @"";
    for (int i = 0; i < 4 && !geomOK; i++) {
        BOOL dup = NO;
        for (int j = 0; j < i; j++) if (cands[j] == cands[i] && candsO[j] == candsO[i]) dup = YES;
        if (dup) continue;
        err = [run allocPitchIn:cands[i] pitchOut:candsO[i]];
        if (err) { c->unsupported = run->unsupported; return failCase(c, [NSString stringWithFormat:@"surfaces: %@", err]); }
        [run writeAct:c->X1];
        if (dyn) [run writeWeightsPacked:c->WTA];
        [run poisonOutput];
        NSString *e = nil;
        uint64_t t0 = nowNs();
        BOOL ok = [run eval:AKRouteClient err:&e];
        double us = usBetween(t0, nowNs());
        if (firstEvalUs < 0) { firstEvalUs = us; firstEvalNote = ok ? @"first eval after load (geometry candidate 0)" : @"first eval after load failed"; }
        if (!ok) { [probes addObject:@{@"input_row_bytes": @(cands[i]), @"output_row_bytes": @(candsO[i]), @"status": @"eval_failed", @"error": e ?: @""}]; continue; }
        IOSurfaceLock(run->out, kIOSurfaceLockReadOnly, NULL);
        AKMetrics m = akCompare(IOSurfaceGetBaseAddress(run->out), run->pitchOut, c->refA->r1, oc, s);
        IOSurfaceUnlock(run->out, kIOSurfaceLockReadOnly, NULL);
        BOOL pass = akPass(&m);
        [probes addObject:@{@"input_row_bytes": @(cands[i]), @"output_row_bytes": @(candsO[i]), @"status": pass ? @"pass" : @"numerics_failed",
                            @"max_abs_err": @(m.maxAbs), @"rel_l2_err": @(m.relL2), @"eval_us": @(us)}];
        geomOK = pass;
    }
    if (!geomOK) {
        N[@"geometry"] = @{@"pitch_probe": probes, @"status": @"no row pitch candidate produced correct output"};
        return failCase(c, @"no IOSurface row-pitch candidate (align64, dense, align128, align256) passed numerics");
    }
    N[@"geometry"] = @{@"logical_tokens": @(s), @"mil_width": @(s), @"input_row_bytes": @(run->pitchIn), @"output_row_bytes": @(run->pitchOut),
                       @"logical_row_bytes_in": @(rbIn), @"logical_row_bytes_out": @(rbOut),
                       @"pitch_rule": @"row pitch = round_up(logical row bytes, 64) (first candidate tried); each candidate is accepted only if the ANE output passes the numeric check",
                       @"pitch_probe": probes, @"padding_bytes_per_input_row": @(run->pitchIn - rbIn),
                       @"padding_bytes_per_output_row": @(run->pitchOut - rbOut),
                       @"exact_logical_s_mil": @YES, @"input_surface_bytes": @((size_t)ic * run->pitchIn),
                       @"output_surface_bytes": @((size_t)oc * run->pitchOut),
                       @"dynamic_weights_row_offset_scalars": dyn ? @(s) : [NSNull null]};
    double flopsPitch = 2.0 * ic * oc * (double)(run->pitchOut / 2);
    N[@"flops"] = @{@"logical": @(flopsLogical), @"executed_mil_exact": @(flopsLogical),
                    @"physical_row_pitch_upper_bound": @(flopsPitch),
                    @"note": @"logical = 2*in*out*S. executed_mil_exact: the compiled MIL tensor width equals logical S. physical_row_pitch_upper_bound: if the engine processed every pitch column of the output rows (hardware padding is not observable). tflops at top level uses logical flops."};
    uint64_t hA0 = 0;
    if (!verifyRun(c, run, @"A/X1 first eval", c->refA, @{@"phase": @"first"}, &hA0, YES)) return failCase(c, @"first-eval numerics failed");

    // ---- warmup + repeated (static weights)
    stage("warmup_repeated");
    double warm[20];
    [run poisonOutput];
    err = timeEvals(run, AKRouteClient, 20, warm);
    if (err) return failCase(c, [NSString stringWithFormat:@"warmup: %@", err]);
    uint64_t hWarm = 0, hRep = 0;
    if (!verifyRun(c, run, @"A/X1 after warmup (poisoned output)", c->refA, @{@"phase": @"warmup"}, &hWarm, YES)) return failCase(c, @"warmup numerics failed");
    enum { NREP = 300 };
    double rep[NREP];
    err = timeEvals(run, AKRouteClient, NREP, rep);
    if (err) return failCase(c, [NSString stringWithFormat:@"repeated: %@", err]);
    if (!verifyRun(c, run, @"A/X1 after repeated evals", c->refA, @{@"phase": @"repeated"}, &hRep, YES)) return failCase(c, @"repeated-eval numerics failed");
    NSDictionary *repD = akDist(rep, NREP, @"us");
    NSMutableDictionary *T = [NSMutableDictionary dictionary];
    T[@"definition"] = @"wall clock around one synchronous _ANEClient evaluateWithModel call (mach uptime ns), IOSurfaces pre-created, request reused";
    T[@"first_eval_us"] = @(firstEvalUs);
    T[@"first_eval_note"] = firstEvalNote;
    T[@"warmup_us"] = akDist(warm, 20, @"us");
    T[@"repeated_us"] = repD;
    T[@"outputs_bit_identical_across_phases"] = @(hA0 == hWarm && hWarm == hRep);
    c->R[@"eval_us"] = @(distP50(repD));
    c->R[@"tflops"] = @(flopsLogical / (distP50(repD) * 1e-6) / 1e12);
    T[@"tflops_logical_at_p50"] = @(flopsLogical / (distP50(repD) * 1e-6) / 1e12);
    T[@"tflops_at_mean"] = @(flopsLogical / ([repD[@"mean"] doubleValue] * 1e-6) / 1e12);
    N[@"timing"] = T;

    // ---- route comparison (same model, state A/X1)
    stage("route_comparison");
    NSMutableArray *routes = [NSMutableArray array];
    int altRoutes[3] = {AKRouteWrapper, AKRouteDirect, AKRouteClientMapped};
    for (int i = 0; i < 3; i++) {
        int r = altRoutes[i];
        double v[100];
        [run poisonOutput];
        NSString *e = timeEvals(run, r, 100, v);
        if (e) { [routes addObject:@{@"route": routeName(r), @"status": @"failed", @"error": e}]; continue; }
        BOOL ok = verifyRun(c, run, [NSString stringWithFormat:@"A/X1 via %@", routeName(r)], c->refA, @{@"phase": @"route_comparison"}, NULL, NO);
        [routes addObject:@{@"route": routeName(r), @"status": ok ? @"pass" : @"numerics_failed", @"eval_us": akDist(v, 100, @"us")}];
    }
    T[@"route_comparison"] = routes;
    // restore the output to the primary route's result
    [run poisonOutput];
    if (![run eval:AKRouteClient err:&err]) return failCase(c, [NSString stringWithFormat:@"post-route eval: %@", err]);

    NSMutableDictionary *upd = [NSMutableDictionary dictionary];
    if (dyn) {
        // ---- changed dynamic weights under the same compiled/loaded model
        stage("dynamic_weight_change");
        uint64_t t0 = nowNs();
        [run writeWeightsPacked:c->WTB];
        double writeBUs = usBetween(t0, nowNs());
        [run poisonOutput];
        if (![run eval:AKRouteClient err:&err]) return failCase(c, [NSString stringWithFormat:@"eval with weights B: %@", err]);
        uint64_t hB = 0;
        if (!verifyRun(c, run, @"B/X1 same compiled model, weights rewritten in IOSurface", c->refB, @{@"phase": @"weight_change", @"weight_write_us": @(writeBUs)}, &hB, YES))
            return failCase(c, @"changed-weights numerics failed");
        // output must differ from the A output (proves weights are actually read per eval)
        double dsq = 0, asq = 0;
        IOSurfaceLock(run->out, kIOSurfaceLockReadOnly, NULL);
        for (int o = 0; o < oc; o++) {
            const _Float16 *row = (const _Float16 *)((const uint8_t *)IOSurfaceGetBaseAddress(run->out) + (size_t)o * run->pitchOut);
            for (int t = 0; t < s; t++) { double d = (double)row[t] - c->refA->r1[(size_t)o * s + t]; dsq += d * d; asq += c->refA->r1[(size_t)o * s + t] * c->refA->r1[(size_t)o * s + t]; }
        }
        IOSurfaceUnlock(run->out, kIOSurfaceLockReadOnly, NULL);
        double relDiffAB = sqrt(dsq / asq);
        upd[@"out_B_vs_ref_A_rel_l2"] = @(relDiffAB);
        if (!(relDiffAB > 0.2)) return failCase(c, [NSString stringWithFormat:@"changed weights did not change the output (rel diff %.3e)", relDiffAB]);
        // selector weights + different activations, still the same compiled model: exact structural proof
        [run writeAct:c->X2];
        [run writeWeightsPacked:c->WTC];
        [run poisonOutput];
        if (![run eval:AKRouteClient err:&err]) return failCase(c, [NSString stringWithFormat:@"eval with selector weights: %@", err]);
        if (!verifyRun(c, run, @"selector/X2 same compiled model (gather proof, activations and weights both changed)", c->refC, @{@"phase": @"selector"}, NULL, YES))
            return failCase(c, @"selector numerics failed");
        // per-layer replacement: rewrite weights (alternating A/B) before every eval
        stage("dynamic_weight_replacement_loop");
        [run writeAct:c->X1];
        enum { NLOOP = 60 };
        double wr[NLOOP], ev[NLOOP], tot[NLOOP];
        for (int i = 0; i < NLOOP; i++) {
            BOOL useB = (i & 1);
            uint64_t a = nowNs();
            [run writeWeightsPacked:useB ? c->WTB : c->WTA];
            uint64_t b = nowNs();
            NSString *e = nil;
            BOOL ok = [run eval:AKRouteClient err:&e];
            uint64_t d = nowNs();
            wr[i] = usBetween(a, b); ev[i] = usBetween(b, d); tot[i] = usBetween(a, d);
            if (!ok) return failCase(c, [NSString stringWithFormat:@"replacement loop eval %d: %@", i, e]);
            IOSurfaceLock(run->out, kIOSurfaceLockReadOnly, NULL);
            AKMetrics m = akCompare(IOSurfaceGetBaseAddress(run->out), run->pitchOut, useB ? c->refB->r1 : c->refA->r1, oc, s);
            IOSurfaceUnlock(run->out, kIOSurfaceLockReadOnly, NULL);
            c->aggSetsChecked++;
            c->aggMaxRelRaw = fmax(c->aggMaxRelRaw, m.maxRelRaw);
            c->aggMaxAbs = fmax(c->aggMaxAbs, m.maxAbs);
            c->aggMaxRelL2 = fmax(c->aggMaxRelL2, m.relL2);
            c->aggMaxRelFloored = fmax(c->aggMaxRelFloored, m.maxRelFloored);
            if (!akPass(&m)) return failCase(c, [NSString stringWithFormat:@"replacement loop iteration %d (%s) numerics failed rel_l2 %.3e", i, useB ? "B" : "A", m.relL2]);
        }
        upd[@"static_weights"] = @{@"description": @"weights unchanged between evals (timing.repeated_us)", @"eval_us": repD};
        upd[@"per_layer_replacement"] = @{@"method": @"rewrite the packed weight scalars of every input IOSurface row (lock, memcpy, unlock) before each eval, alternating weight sets A/B; no recompile, no reload, same request",
                                           @"iterations": @(NLOOP), @"weight_bytes_written": @((size_t)ic * oc * 2),
                                           @"write_us": akDist(wr, NLOOP, @"us"), @"eval_us": akDist(ev, NLOOP, @"us"), @"total_us": akDist(tot, NLOOP, @"us"),
                                           @"each_iteration_output_verified_vs_ref1": @YES};
        upd[@"weight_write_B_first_us"] = @(writeBUs);
        upd[@"recompile_equivalent"] = @"not needed: weights live in the input IOSurface";
        // restore A/X1 for the Metal handoff
        [run writeWeightsPacked:c->WTA];
    } else {
        // ---- baked: activations change under the same model; weight change needs a rebake
        stage("baked_activation_change");
        [run writeAct:c->X2];
        [run poisonOutput];
        if (![run eval:AKRouteClient err:&err]) return failCase(c, [NSString stringWithFormat:@"eval with X2: %@", err]);
        if (!verifyRun(c, run, @"A/X2 same compiled model, activations rewritten", c->refAX2, @{@"phase": @"activation_change"}, NULL, YES))
            return failCase(c, @"changed-activation numerics failed");
        [run writeAct:c->X1];
        stage("baked_rebake_weights");
        AKRun *b = [[AKRun alloc] initKind:AKKindBakedConv ic:ic oc:oc s:s width:s];
        NSString *e = [b compileWithWeights:c->WB];
        if (!e) e = [b load];
        if (!e) e = [b allocPitchIn:run->pitchIn pitchOut:run->pitchOut];
        if (e) { [b teardown]; c->unsupported = b->unsupported; return failCase(c, [NSString stringWithFormat:@"rebake with weights B: %@", e]); }
        [b writeAct:c->X1];
        [b poisonOutput];
        uint64_t t0 = nowNs();
        BOOL ok = [b eval:AKRouteClient err:&e];
        double firstUs = usBetween(t0, nowNs());
        double v[50];
        NSString *e2 = ok ? timeEvals(b, AKRouteClient, 50, v) : e;
        BOOL vp = ok && !e2 && verifyRun(c, b, @"B/X1 rebaked model (new compile with weights B)", c->refB, @{@"phase": @"rebake"}, NULL, YES);
        upd[@"per_layer_replacement"] = @{@"method": @"baked weights change only by recompiling and reloading a new model",
                                           @"rebake_compile_ms": @(b->compileMs), @"rebake_load_ms": @(b->loadMs), @"rebake_first_eval_us": @(firstUs),
                                           @"rebake_eval_us": ok && !e2 ? akDist(v, 50, @"us") : [NSNull null],
                                           @"rebake_compiled_model_exists_before": @(b->existsBefore),
                                           @"rebake_replacement_total_ms": @(b->compileMs + b->loadMs + firstUs / 1e3),
                                           @"weight_bytes_baked": @((size_t)ic * oc * 2)};
        [b teardown];
        upd[@"rebake_cleanup"] = @{@"model_dir_removed": @(b->dirRemoved), @"note": b->cleanupNote ?: [NSNull null]};
        if (!vp) return failCase(c, [NSString stringWithFormat:@"rebaked model failed: %@", e2 ?: e ?: @"numerics"]);
        upd[@"dynamic_changed_weights"] = @"n/a (baked)";
    }
    N[@"weight_update"] = upd;

    // ---- alternative geometry / kernels (diagnostics; never replace the primary result)
    stage("alternatives");
    NSMutableArray *alts = [NSMutableArray array];
    // (a) physically padded MIL width 32 for small logical S (compute S'=32 columns, logical S compared)
    if (s < 32) {
        AKRun *p = [[AKRun alloc] initKind:kind ic:ic oc:oc s:s width:32];
        NSString *e = [p compileWithWeights:dyn ? NULL : c->WA];
        if (!e) e = [p load];
        NSMutableDictionary *a = [@{@"name": @"padded_mil_width_32", @"mil_width": @32, @"logical_s": @(s),
                                     @"flops_executed": @(2.0 * ic * oc * 32)} mutableCopy];
        if (!e) {
            size_t pi = align64([p rowBytesIn]), po = align64([p rowBytesOut]);
            e = [p allocPitchIn:pi pitchOut:po];
            if (!e) {
                [p writeAct:c->X1];
                if (dyn) [p writeWeightsPacked:c->WTA];
                [p poisonOutput];
                double v0[1], w[20], r[200];
                e = timeEvals(p, AKRouteClient, 1, v0);
                if (!e) e = timeEvals(p, AKRouteClient, 20, w);
                if (!e) e = timeEvals(p, AKRouteClient, 200, r);
                if (!e) {
                    IOSurfaceLock(p->out, kIOSurfaceLockReadOnly, NULL);
                    AKMetrics m = akCompare(IOSurfaceGetBaseAddress(p->out), p->pitchOut, c->refA->r1, oc, s);
                    IOSurfaceUnlock(p->out, kIOSurfaceLockReadOnly, NULL);
                    NSDictionary *rd = akDist(r, 200, @"us");
                    a[@"status"] = akPass(&m) ? @"pass" : @"numerics_failed";
                    a[@"metrics_vs_ref1"] = metricsDict(&m, @"A/X1 ref1");
                    a[@"compile_ms"] = @(p->compileMs); a[@"load_ms"] = @(p->loadMs);
                    a[@"first_eval_us"] = @(v0[0]); a[@"warmup_us"] = akDist(w, 20, @"us"); a[@"repeated_us"] = rd;
                    a[@"input_row_bytes"] = @(pi); a[@"output_row_bytes"] = @(po);
                    a[@"tflops_logical_at_p50"] = @(flopsLogical / (distP50(rd) * 1e-6) / 1e12);
                    a[@"tflops_executed_padded_at_p50"] = @(2.0 * ic * oc * 32 / (distP50(rd) * 1e-6) / 1e12);
                    a[@"p50_vs_exact_ratio"] = @(distP50(rd) / distP50(repD));
                }
            }
        }
        if (e) { a[@"status"] = p->unsupported ? @"unsupported" : @"failed"; a[@"error"] = e; }
        [p teardown];
        a[@"cleanup"] = @{@"model_dir_removed": @(p->dirRemoved), @"note": p->cleanupNote ?: [NSNull null]};
        [alts addObject:a];
    }
    // (b) dynamic only: conv with a dynamic (sliced) weight tensor instead of matmul
    if (dyn) {
        AKRun *q = [[AKRun alloc] initKind:AKKindDynConv ic:ic oc:oc s:s width:s];
        NSString *e = [q compileWithWeights:NULL];
        if (!e) e = [q load];
        NSMutableDictionary *a = [@{@"name": @"dynamic_conv_weight_tensor", @"kind": @(AKKindName(AKKindDynConv)), @"mil_width": @(s)} mutableCopy];
        if (!e) {
            e = [q allocPitchIn:run->pitchIn pitchOut:run->pitchOut];
            if (!e) {
                [q writeAct:c->X1]; [q writeWeightsPacked:c->WTA]; [q poisonOutput];
                double v0[1], w[20], r[200];
                e = timeEvals(q, AKRouteClient, 1, v0);
                if (!e) e = timeEvals(q, AKRouteClient, 20, w);
                if (!e) e = timeEvals(q, AKRouteClient, 200, r);
                if (!e) {
                    IOSurfaceLock(q->out, kIOSurfaceLockReadOnly, NULL);
                    AKMetrics m = akCompare(IOSurfaceGetBaseAddress(q->out), q->pitchOut, c->refA->r1, oc, s);
                    IOSurfaceUnlock(q->out, kIOSurfaceLockReadOnly, NULL);
                    NSDictionary *rd = akDist(r, 200, @"us");
                    a[@"status"] = akPass(&m) ? @"pass" : @"numerics_failed";
                    a[@"metrics_vs_ref1"] = metricsDict(&m, @"A/X1 ref1");
                    a[@"compile_ms"] = @(q->compileMs); a[@"load_ms"] = @(q->loadMs);
                    a[@"first_eval_us"] = @(v0[0]); a[@"warmup_us"] = akDist(w, 20, @"us"); a[@"repeated_us"] = rd;
                    a[@"tflops_logical_at_p50"] = @(flopsLogical / (distP50(rd) * 1e-6) / 1e12);
                    a[@"p50_vs_primary_matmul_ratio"] = @(distP50(rd) / distP50(repD));
                }
            }
        }
        if (e) { a[@"status"] = q->unsupported ? @"unsupported" : @"failed"; a[@"error"] = e; }
        [q teardown];
        a[@"cleanup"] = @{@"model_dir_removed": @(q->dirRemoved), @"note": q->cleanupNote ?: [NSNull null]};
        [alts addObject:a];
        // (c) state-op route: MIL `state` tensor + read_state feeding the conv weight.  Compile and
        // load only: the request API for binding a state buffer is not exercised, so nothing is
        // evaluated and no numerics are claimed for this route.
        AKRun *st = [[AKRun alloc] initKind:AKKindStateConv ic:ic oc:oc s:s width:s];
        NSString *se = [st compileWithWeights:NULL];
        NSMutableDictionary *sa = [@{@"name": @"state_read_state_conv", @"kind": @(AKKindName(AKKindStateConv)), @"mil_width": @(s),
                                      @"evaluated": @NO} mutableCopy];
        if (!se) se = [st load];
        if (se) {
            sa[@"status"] = st->unsupported ? @"unsupported" : @"failed";
            sa[@"error"] = se;
        } else {
            sa[@"status"] = @"compile_and_load_ok_not_evaluated";
            sa[@"compile_ms"] = @(st->compileMs);
            sa[@"load_ms"] = @(st->loadMs);
        }
        [st teardown];
        sa[@"cleanup"] = @{@"model_dir_removed": @(st->dirRemoved), @"note": st->cleanupNote ?: [NSNull null]};
        [alts addObject:sa];
    }
    N[@"alternatives"] = alts;

    // ---- pitch diagnostics: the candidate row pitches not yet tried, on the same compiled model
    // (reported only; the primary measurements above were taken at the accepted pitch)
    stage("pitch_diagnostics");
    NSMutableArray *pdiag = [NSMutableArray array];
    size_t chosenIn = run->pitchIn, chosenOut = run->pitchOut;
    for (int i = 0; i < 4; i++) {
        BOOL seen = NO;
        for (NSDictionary *p in probes) if ([p[@"input_row_bytes"] unsignedLongValue] == cands[i] && [p[@"output_row_bytes"] unsignedLongValue] == candsO[i]) seen = YES;
        for (NSDictionary *p in pdiag) if ([p[@"input_row_bytes"] unsignedLongValue] == cands[i] && [p[@"output_row_bytes"] unsignedLongValue] == candsO[i]) seen = YES;
        if (seen) continue;
        NSString *e = [run allocPitchIn:cands[i] pitchOut:candsO[i]];
        if (e) { [pdiag addObject:@{@"input_row_bytes": @(cands[i]), @"output_row_bytes": @(candsO[i]), @"status": @"surface_alloc_failed", @"error": e}]; continue; }
        [run writeAct:c->X1];
        if (dyn) [run writeWeightsPacked:c->WTA];
        [run poisonOutput];
        uint64_t t0 = nowNs();
        BOOL ok = [run eval:AKRouteClient err:&e];
        double us = usBetween(t0, nowNs());
        if (!ok) { [pdiag addObject:@{@"input_row_bytes": @(cands[i]), @"output_row_bytes": @(candsO[i]), @"status": @"eval_failed", @"error": e ?: @"", @"eval_us": @(us)}]; continue; }
        IOSurfaceLock(run->out, kIOSurfaceLockReadOnly, NULL);
        AKMetrics m = akCompare(IOSurfaceGetBaseAddress(run->out), run->pitchOut, c->refA->r1, oc, s);
        IOSurfaceUnlock(run->out, kIOSurfaceLockReadOnly, NULL);
        [pdiag addObject:@{@"input_row_bytes": @(cands[i]), @"output_row_bytes": @(candsO[i]), @"status": akPass(&m) ? @"pass" : @"numerics_failed",
                           @"max_abs_err": @(m.maxAbs), @"rel_l2_err": @(m.relL2), @"nonfinite": @(m.nonfinite), @"eval_us": @(us)}];
    }
    N[@"pitch_diagnostics"] = @{@"note": @"remaining candidate row pitches evaluated once each on the same compiled model after all primary measurements; informational (a numerics_failed entry means the ANE does not interpret that physical pitch as the logical layout)",
                                @"candidates": pdiag};
    err = [run allocPitchIn:chosenIn pitchOut:chosenOut];
    if (err) return failCase(c, [NSString stringWithFormat:@"restore primary surfaces: %@", err]);
    [run writeAct:c->X1];
    if (dyn) [run writeWeightsPacked:c->WTA];

    // ---- final state check before the handoff
    stage("pre_metal_check");
    [run poisonOutput];
    if (![run eval:AKRouteClient err:&err]) return failCase(c, [NSString stringWithFormat:@"pre-metal eval: %@", err]);
    if (!verifyRun(c, run, @"A/X1 pre-metal re-check", c->refA, @{@"phase": @"pre_metal"}, NULL, YES)) return failCase(c, @"pre-metal numerics failed");
    return nil;
}

static NSString *runMetal(AKCtx *c, AKRun *run) {
    const int ic = c->ic, oc = c->oc, s = c->s;
    stage("metal_handoff");
    size_t inBytes = (size_t)ic * run->pitchIn;
    uint8_t *snap = malloc(inBytes);
    IOSurfaceLock(run->in, kIOSurfaceLockReadOnly, NULL);
    memcpy(snap, IOSurfaceGetBaseAddress(run->in), inBytes);
    IOSurfaceUnlock(run->in, kIOSurfaceLockReadOnly, NULL);
    __block size_t evalCalls = 0, evalFailures = 0;
    BOOL (^evaluate)(void) = ^BOOL {
        NSString *e = nil;
        evalCalls++;
        BOOL ok = [run eval:AKRouteClient err:&e];
        if (!ok) { evalFailures++; fprintf(stderr, "[ane] handoff eval failed: %s\n", e.UTF8String); }
        return ok;
    };
    NSDictionary *metal = nil;
    @try {
        metal = measureMetal(run->in, run->out, (NSUInteger)ic, (NSUInteger)oc, (NSUInteger)s, run->pitchIn, run->pitchOut, evaluate);
    } @catch (NSException *x) {
        free(snap);
        return [NSString stringWithFormat:@"measureMetal threw: %@", x.reason];
    }
    c->R[@"metal"] = metal ?: [NSNull null];
    NSMutableDictionary *post = [NSMutableDictionary dictionary];
    post[@"evaluate_calls_from_metal"] = @(evalCalls);
    post[@"evaluate_failures_from_metal"] = @(evalFailures);
    IOSurfaceLock(run->in, kIOSurfaceLockReadOnly, NULL);
    size_t diff = 0, firstDiff = (size_t)-1;
    const uint8_t *cur = IOSurfaceGetBaseAddress(run->in);
    for (size_t i = 0; i < inBytes; i++) if (cur[i] != snap[i]) { if (firstDiff == (size_t)-1) firstDiff = i; diff++; }
    IOSurfaceUnlock(run->in, kIOSurfaceLockReadOnly, NULL);
    free(snap);
    post[@"input_surface_bytes_checked"] = @(inBytes);
    post[@"input_surface_bytes_modified"] = @(diff);
    if (diff) post[@"first_modified_byte"] = @(firstDiff);
    NSString *err = nil;
    [run poisonOutput];
    BOOL ok = [run eval:AKRouteClient err:&err];
    post[@"post_eval_ok"] = @(ok);
    BOOL num = NO;
    if (ok) {
        num = verifyRun(c, run, @"A/X1 after Metal handoff", c->refA, @{@"phase": @"post_metal"}, NULL, YES);
        post[@"post_numerics_pass"] = @(num);
    }
    c->N[@"post_metal"] = post;
    NSString *ms = [metal[@"status"] isKindOfClass:[NSString class]] ? metal[@"status"] : @"failed";
    if (diff) return [NSString stringWithFormat:@"Metal handoff modified %zu input surface bytes (first at %zu)", diff, firstDiff];
    if (!ok) return [NSString stringWithFormat:@"eval after Metal handoff failed: %@", err];
    if (!num) return @"ANE numerics failed after Metal handoff";
    if ([ms isEqualToString:@"unsupported"]) { c->unsupported = YES; return [NSString stringWithFormat:@"metal: %@", metal[@"error"] ?: @"unsupported"]; }
    if (![ms isEqualToString:@"pass"]) return [NSString stringWithFormat:@"metal: %@", metal[@"error"] ?: @"failed"];
    return nil;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        gSavedStdout = dup(1);
        dup2(2, 1);   // any stray library prints go to stderr; stdout carries exactly one JSON object
        gEmpty = @{};
        int ic = argc > 1 ? atoi(argv[1]) : 0, oc = argc > 2 ? atoi(argv[2]) : 0, s = argc > 3 ? atoi(argv[3]) : 0;
        NSString *mode = argc > 4 ? [NSString stringWithUTF8String:argv[4]] : @"";
        snprintf(gWatchdogPrefix, sizeof gWatchdogPrefix,
                 "{\"status\":\"failed\",\"in_c\":%d,\"out_c\":%d,\"s\":%d,\"mode\":\"%s\",\"error\":\"watchdog timeout after %d s in stage: ",
                 ic, oc, s, ([mode isEqualToString:@"baked"] || [mode isEqualToString:@"dynamic"]) ? mode.UTF8String : "invalid", kWatchdogSeconds);
        NSMutableDictionary *R = [NSMutableDictionary dictionary];
        R[@"schema"] = @"ane-probe-v1";
        R[@"in_c"] = @(ic); R[@"out_c"] = @(oc); R[@"s"] = @(s); R[@"mode"] = mode;
        if (argc != 5 || ic <= 0 || oc <= 0 || s <= 0 || ic > 8192 || oc > 8192 || s > 4096 ||
            !([mode isEqualToString:@"baked"] || [mode isEqualToString:@"dynamic"])) {
            fprintf(stderr, "usage: %s IN OUT S baked|dynamic\n", argv[0]);
            R[@"status"] = @"failed";
            R[@"error"] = @"invalid arguments";
            emit(R);
            return 2;
        }
        signal(SIGALRM, watchdogHandler);
        alarm(kWatchdogSeconds);
        uint64_t tStart = nowNs();
        AKCtx *c = [AKCtx new];
        c->ic = ic; c->oc = oc; c->s = s; c->dynamic = [mode isEqualToString:@"dynamic"];
        c->R = R; c->N = [NSMutableDictionary dictionary]; c->sets = [NSMutableArray array]; c->failures = [NSMutableArray array];
        c->N[@"sets"] = c->sets;
        R[@"numerical"] = c->N;
        R[@"host"] = @{@"hw_model": sysctlString("hw.model"), @"cpu": sysctlString("machdep.cpu.brand_string"),
                       @"os": NSProcessInfo.processInfo.operatingSystemVersionString, @"pid": @(getpid())};
        c->N[@"route"] = @{
            @"descriptor": @"_ANEInMemoryModelDescriptor modelWithMILText:weights:optionsPlist:",
            @"model": @"_ANEInMemoryModel inMemoryModelWithDescriptor:",
            @"compile": @"-[_ANEInMemoryModel compileWithQoS:options:error:] (wrapper; unique-nonce MIL text so every compile is cold)",
            @"load": @"-[_ANEInMemoryModel loadWithQoS:options:error:] (wrapper)",
            @"eval_primary": @"-[_ANEClient evaluateWithModel:options:request:qos:error:] on [_ANEClient sharedConnection] (explicit client; model argument = the _ANEInMemoryModel)",
            @"request": @"_ANERequest requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex: with _ANEIOSurfaceObject objectWithIOSurface:",
            @"qos": @(kQoS),
            @"wrapper_used_for": @"compile and load only (development probing on macOS 26.5.1: -[_ANEClient compileModel:...] fails issueSandboxExtensionForPath for in-memory models and -[_ANEClient loadModel:...] raises getUUID unrecognized selector; the in-memory wrapper drives the same _ANEClient connection internally)",
            @"dynamic_weights": @"packed input [1,in_c,1,S+out_c] fp16: per channel row, S activations at scalar offset 0 then out_c weights wt[c][o]=W[o][c]; slice_by_size + reshape + matmul(transpose_x) (maderix/ANE dynamic-training style)",
            @"state_op": @"MIL `state` tensor + read_state: compile/load probed per run under numerical.alternatives (name state_read_state_conv); never evaluated, not used for any result",
            @"model_dir": @"framework-owned <NSTemporaryDirectory()>/<hexStringIdentifier>; NSTemporaryDirectory ignores the TMPDIR environment variable on this host; only that exact per-nonce directory is ever removed"};
        NSString *verdict = nil;
        AKRun *run = nil;
        @try {
            stage("framework_load");
            void *h = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
            if (!h) {
                c->unsupported = YES;
                verdict = failCase(c, [NSString stringWithFormat:@"cannot dlopen AppleNeuralEngine.framework: %s", dlerror()]);
            } else {
                verdict = runStages(c, &run);
            }
            if (!verdict) {
                verdict = runMetal(c, run);
                if (verdict) [c->failures addObject:verdict];
            } else {
                R[@"metal"] = [NSNull null];
                R[@"metal_skipped_reason"] = @"ANE case did not pass numerically";
            }
        } @catch (NSException *x) {
            verdict = [NSString stringWithFormat:@"exception in stage %s: %@", (const char *)gStage, x.reason];
            [c->failures addObject:verdict];
        }
        stage("teardown");
        NSMutableDictionary *cleanup = [NSMutableDictionary dictionary];
        if (run) {
            [run teardown];
            cleanup[@"primary_model_dir_removed"] = @(run->dirRemoved);
            if (run->cleanupNote) cleanup[@"primary_note"] = run->cleanupNote;
        }
        c->N[@"cleanup"] = cleanup;
        c->N[@"failures"] = c->failures;
        c->N[@"aggregate"] = @{@"checked_outputs": @(c->aggSetsChecked), @"max_rel_err_raw": @(c->aggMaxRelRaw),
                               @"max_abs_err": @(c->aggMaxAbs), @"max_rel_l2_err": @(c->aggMaxRelL2),
                               @"max_rel_err_floored": @(c->aggMaxRelFloored)};
        R[@"max_rel_err"] = @(c->aggMaxRelRaw);
        R[@"max_abs_err"] = @(c->aggMaxAbs);
        R[@"wall_ms"] = @(msBetween(tStart, nowNs()));
        BOOL pass = !verdict && c->failures.count == 0;
        R[@"status"] = pass ? @"pass" : (c->unsupported ? @"unsupported" : @"failed");
        if (!pass) R[@"error"] = verdict ?: [c->failures componentsJoinedByString:@"; "];
        alarm(0);
        emit(R);
        return pass ? 0 : 1;
    }
}
