// swiglu.m -- phase0 harness for the baked whole-block ANE shared-expert sidecar.
//
//   ./probe DATADIR S gate|nogate|coexist      -> exactly one JSON object on stdout, diagnostics on stderr
//
// One process = one case.  The ANE block itself lives in src/ane_baked/swiglu.{h,m} (compiled together with
// this file); this file provides the fp64 CPU reference, the paired Metal-only baseline of the same block,
// the producer/consumer handoff timing, and the ANE-vs-GPU contention windows.
//
// DATADIR (private, written by run.py; weights never leave it): meta.json, gate.f16, up.f16 ([inter][hidden]),
// down.f16 ([hidden][inter]), sgate.f16 ([hidden]), act.f16 ([smax][hidden] token-major fp16), golden.f64
// (optional, [n][hidden] float64 outputs of an independent pure-python evaluation of the first n tokens).
//
// Metal-only baseline: fp16 dense MPS gemms on channel-major matrices (no transposes inside the block).
// The production Metal path may use q4 weights instead; that variant is NOT measured here.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <Accelerate/Accelerate.h>
#import <IOSurface/IOSurface.h>
#import <pthread.h>
#import <signal.h>
#import <unistd.h>
#import <ane_baked/swiglu.h>

// Pass rule for the fp16 three-stage block (all three bounds apply; every raw statistic is reported so a stricter rule can be re-applied):
//   no non-finite output; rel_l2 = rms(err)/rms(ref) <= kL2Tol; per element |err| <= kAtolFrac*rms(ref) + kRtol*|ref| (zero violations).
// Chosen a priori from the precision of the model's own bf16 path (one rounding ~ 2^-9 relative; the block has ~5 roundings), not from
// observed ANE error.  The Gate1 single-matmul rule (2e-3 L2) does not apply to a fused three-stage chain.
static const double kL2Tol = 1e-2, kAtolFrac = 0.1, kRtol = 0.02;
static const size_t kEvalN = 300, kEvalWarm = 30;
static const size_t kRounds = 5, kPerRound = 40, kRoundWarm = 10;
static const size_t kFloorN = 300, kCoexN = 200;

static inline uint64_t nowNs(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static void dlog(NSString *fmt, ...) NS_FORMAT_FUNCTION(1, 2);
static void dlog(NSString *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    NSString *s = [[NSString alloc] initWithFormat:fmt arguments:ap];
    va_end(ap);
    fprintf(stderr, "[swiglu] %s\n", s.UTF8String);
}
static void onAlarm(int sig) { (void)sig; static const char m[] = "[swiglu] watchdog: case exceeded its time budget\n"; write(2, m, sizeof m - 1); _exit(124); }

static inline double h2d(uint16_t b) { _Float16 h; memcpy(&h, &b, 2); return (double)h; }
static inline float h2f(uint16_t b) { _Float16 h; memcpy(&h, &b, 2); return (float)h; }
static inline uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t b; memcpy(&b, &h, 2); return b; }

static id jr(double v, int dec) {
    if (!isfinite(v)) return [NSNull null];
    double k = pow(10.0, dec);
    return @(round(v * k) / k);
}

// ------------------------------------------------------------------------------------------ statistics
static int cmpD(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double nearestRank(const double *sorted, size_t n, double p) {
    size_t r = (size_t)ceil(p * (double)n); if (r < 1) r = 1; if (r > n) r = n;
    return sorted[r - 1];
}
static double medianOf(const double *v, size_t n) {
    if (!n) return NAN;
    double *c = malloc(n * sizeof *c); memcpy(c, v, n * sizeof *c); qsort(c, n, sizeof *c, cmpD);
    double m = nearestRank(c, n, 0.5); free(c); return m;
}
static NSMutableDictionary *distOf(const double *v, size_t n, int dec, BOOL samples) {
    NSMutableDictionary *d = [NSMutableDictionary dictionary];
    d[@"n"] = @(n);
    if (!n) return d;
    double *c = malloc(n * sizeof *c); memcpy(c, v, n * sizeof *c); qsort(c, n, sizeof *c, cmpD);
    double sum = 0; for (size_t i = 0; i < n; i++) sum += v[i];
    d[@"min"] = jr(c[0], dec); d[@"p50"] = jr(nearestRank(c, n, 0.5), dec); d[@"p90"] = jr(nearestRank(c, n, 0.9), dec);
    d[@"p99"] = jr(nearestRank(c, n, 0.99), dec); d[@"max"] = jr(c[n - 1], dec); d[@"mean"] = jr(sum / (double)n, dec);
    free(c);
    if (samples) { NSMutableArray *a = [NSMutableArray arrayWithCapacity:n]; for (size_t i = 0; i < n; i++) [a addObject:jr(v[i], dec)]; d[@"samples"] = a; }
    return d;
}

// ------------------------------------------------------------------------------------------ data
typedef struct { uint32_t hidden, inter; size_t smax; uint16_t *gate, *up, *down, *sgate, *act; double *golden; size_t goldenN; } Data;

static void *slurp(NSString *dir, NSString *name, size_t want, NSString **err) {
    NSData *d = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:name]];
    if (!d) { *err = [NSString stringWithFormat:@"cannot read %@", name]; return NULL; }
    if (want && d.length != want) { *err = [NSString stringWithFormat:@"%@ has %zu bytes, expected %zu", name, (size_t)d.length, want]; return NULL; }
    void *p = malloc(d.length); memcpy(p, d.bytes, d.length);
    return p;
}
static BOOL loadData(NSString *dir, Data *D, NSString **err) {
    NSData *m = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"meta.json"]];
    NSDictionary *meta = m ? [NSJSONSerialization JSONObjectWithData:m options:0 error:nil] : nil;
    if (![meta isKindOfClass:[NSDictionary class]]) { *err = @"meta.json missing or invalid"; return NO; }
    D->hidden = [meta[@"hidden"] unsignedIntValue]; D->inter = [meta[@"inter"] unsignedIntValue]; D->smax = [meta[@"smax"] unsignedLongValue];
    if (!D->hidden || !D->inter || !D->smax || D->hidden % 32) { *err = @"meta.json geometry invalid"; return NO; }
    size_t hi = (size_t)D->hidden * D->inter;
    if (!(D->gate = slurp(dir, @"gate.f16", hi * 2, err)) || !(D->up = slurp(dir, @"up.f16", hi * 2, err)) ||
        !(D->down = slurp(dir, @"down.f16", hi * 2, err)) || !(D->sgate = slurp(dir, @"sgate.f16", (size_t)D->hidden * 2, err)) ||
        !(D->act = slurp(dir, @"act.f16", D->smax * D->hidden * 2, err))) return NO;
    NSData *g = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"golden.f64"]];
    if (g && g.length % (D->hidden * 8) == 0) { D->goldenN = g.length / (D->hidden * 8); D->golden = malloc(g.length); memcpy(D->golden, g.bytes, g.length); }
    return YES;
}

// ------------------------------------------------------------------------------------------ fp64 reference
static double *toD(const uint16_t *w, size_t n) { double *d = malloc(n * sizeof *d); for (size_t i = 0; i < n; i++) d[i] = h2d(w[i]); return d; }

// y[H][S] (channel-major) = sigmoid(wsg . x) * Wd (silu(Wg x) * Wu x), all fp64 from the given fp16 values.
static double *refBlock(const uint16_t *gate, const uint16_t *up, const uint16_t *down, const uint16_t *sg, const uint16_t *act,
                        uint32_t H, uint32_t NI, size_t S, BOOL withGate) {
    double *Wg = toD(gate, (size_t)NI * H), *Wu = toD(up, (size_t)NI * H), *Wd = toD(down, (size_t)H * NI);
    double *X = malloc((size_t)H * S * 8);                           // channel-major
    for (size_t t = 0; t < S; t++) for (size_t c = 0; c < H; c++) X[c * S + t] = h2d(act[t * H + c]);
    double *G = malloc((size_t)NI * S * 8), *U = malloc((size_t)NI * S * 8), *Y = malloc((size_t)H * S * 8);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, NI, (int)S, H, 1.0, Wg, H, X, (int)S, 0.0, G, (int)S);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, NI, (int)S, H, 1.0, Wu, H, X, (int)S, 0.0, U, (int)S);
    for (size_t i = 0; i < (size_t)NI * S; i++) G[i] = G[i] / (1.0 + exp(-G[i])) * U[i];
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, H, (int)S, NI, 1.0, Wd, NI, G, (int)S, 0.0, Y, (int)S);
    if (withGate) {
        double *wsg = toD(sg, H);
        for (size_t t = 0; t < S; t++) {
            double z = 0; for (size_t c = 0; c < H; c++) z += wsg[c] * X[c * S + t];
            double s = 1.0 / (1.0 + exp(-z));
            for (size_t c = 0; c < H; c++) Y[c * S + t] *= s;
        }
        free(wsg);
    }
    free(Wg); free(Wu); free(Wd); free(X); free(G); free(U);
    return Y;
}

// One token with plain loops (independent of cblas).
static void naiveToken(const uint16_t *gate, const uint16_t *up, const uint16_t *down, const uint16_t *sg, const uint16_t *x,
                       uint32_t H, uint32_t NI, BOOL withGate, double *y) {
    double *h = malloc(NI * 8);
    for (uint32_t i = 0; i < NI; i++) {
        double g = 0, u = 0;
        for (uint32_t k = 0; k < H; k++) { double xv = h2d(x[k]); g += h2d(gate[(size_t)i * H + k]) * xv; u += h2d(up[(size_t)i * H + k]) * xv; }
        h[i] = g / (1.0 + exp(-g)) * u;
    }
    double z = 0; if (withGate) for (uint32_t k = 0; k < H; k++) z += h2d(sg[k]) * h2d(x[k]);
    double s = withGate ? 1.0 / (1.0 + exp(-z)) : 1.0;
    for (uint32_t o = 0; o < H; o++) { double a = 0; for (uint32_t i = 0; i < NI; i++) a += h2d(down[(size_t)o * NI + i]) * h[i]; y[o] = a * s; }
    free(h);
}

typedef struct { double maxRel, rmsRel, maxAbs, rmsRef, refMaxAbs, worstAbsRef, worstAbsGot, p50, p99, p999; size_t n, nonfinite, worstC, worstT, worstAbsC, worstAbsT, violations; } Cmp;
// got: fp16 channel-major with row pitch `pitch` elements; ref: double [H][S].
static Cmp cmpHalf(const uint16_t *got, size_t pitch, const double *ref, uint32_t H, size_t S) {
    Cmp r = {0}; double ss = 0, se = 0;
    for (size_t i = 0; i < (size_t)H * S; i++) { ss += ref[i] * ref[i]; if (fabs(ref[i]) > r.refMaxAbs) r.refMaxAbs = fabs(ref[i]); }
    r.rmsRef = sqrt(ss / (double)((size_t)H * S)); double floor_ = 0.01 * r.rmsRef;
    double *errs = malloc((size_t)H * S * sizeof *errs); size_t ne = 0;
    for (size_t c = 0; c < H; c++) for (size_t t = 0; t < S; t++) {
        double g = h2d(got[c * pitch + t]), e = ref[c * S + t];
        r.n++;
        if (!isfinite(g)) { r.nonfinite++; continue; }
        double ad = fabs(g - e), rel = ad / fmax(fabs(e), floor_);
        se += ad * ad; errs[ne++] = ad;
        if (ad > r.maxAbs) { r.maxAbs = ad; r.worstAbsC = c; r.worstAbsT = t; r.worstAbsRef = e; r.worstAbsGot = g; }
        if (rel > r.maxRel) { r.maxRel = rel; r.worstC = c; r.worstT = t; }
        if (ad > kAtolFrac * r.rmsRef + kRtol * fabs(e)) r.violations++;
    }
    r.rmsRel = r.rmsRef > 0 ? sqrt(se / (double)r.n) / r.rmsRef : NAN;
    if (ne) {
        qsort(errs, ne, sizeof *errs, cmpD);
        r.p50 = errs[ne / 2]; r.p99 = errs[(size_t)((double)ne * 0.99)]; r.p999 = errs[(size_t)((double)ne * 0.999)];
    }
    free(errs);
    return r;
}
static NSDictionary *cmpJSON(Cmp c) {
    return @{@"max_rel_err": jr(c.maxRel, 6), @"rms_rel_err": jr(c.rmsRel, 6), @"rel_l2_err": jr(c.rmsRel, 6), @"tolerance_violations": @(c.violations),
             @"max_abs_err": jr(c.maxAbs, 6), @"ref_rms": jr(c.rmsRef, 6),
             @"ref_max_abs": jr(c.refMaxAbs, 6), @"abs_err_p50": jr(c.p50, 6), @"abs_err_p99": jr(c.p99, 6), @"abs_err_p999": jr(c.p999, 6),
             @"elements": @(c.n), @"nonfinite": @(c.nonfinite), @"worst_channel": @(c.worstC), @"worst_token": @(c.worstT),
             @"worst_abs_err_channel": @(c.worstAbsC), @"worst_abs_err_token": @(c.worstAbsT), @"worst_abs_err_ref": jr(c.worstAbsRef, 6),
             @"worst_abs_err_ane": jr(c.worstAbsGot, 6)};
}
static BOOL cmpOK(Cmp c) { return c.nonfinite == 0 && c.violations == 0 && c.rmsRel <= kL2Tol; }
static NSDictionary *tolJSON(void) {
    return @{@"rule": @"pass iff no non-finite output, rel_l2_err <= l2_tol, and every element satisfies |ane - ref| <= atol_frac*rms(ref) + rtol*|ref|",
             @"l2_tol": jr(kL2Tol, 4), @"atol_frac": jr(kAtolFrac, 4), @"rtol": jr(kRtol, 4),
             @"basis": @"chosen a priori from bf16 per-op precision of the model path (~5 roundings in the block), not fitted to the observed ANE error; "
                       @"max_rel_err is |err| / max(|ref|, 0.01*rms(ref)) and is informational"};
}

// ------------------------------------------------------------------------------------------ surfaces
static void surfWriteAct(IOSurfaceRef s, size_t rowBytes, const uint16_t *act, uint32_t H, size_t S, BOOL swapOrder) {
    (void)swapOrder;
    IOSurfaceLock(s, 0, NULL);
    uint8_t *b = IOSurfaceGetBaseAddress(s);
    for (size_t c = 0; c < H; c++) { uint16_t *row = (uint16_t *)(b + c * rowBytes); for (size_t t = 0; t < S; t++) row[t] = act[t * H + c]; }
    IOSurfaceUnlock(s, 0, NULL);
}
static uint16_t *surfCopyOut(IOSurfaceRef s, size_t rowBytes, uint32_t H) {
    uint16_t *c = malloc((size_t)H * rowBytes);
    IOSurfaceLock(s, kIOSurfaceLockReadOnly, NULL);
    memcpy(c, IOSurfaceGetBaseAddress(s), (size_t)H * rowBytes);
    IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, NULL);
    return c;
}

// ------------------------------------------------------------------------------------------ Metal
#define SRC(...) #__VA_ARGS__
static const char kShader[] = "#include <metal_stdlib>\nusing namespace metal;\n" SRC(
struct P { uint H; uint S; uint pitch; uint gate; };

kernel void noop_k(device uint *o [[buffer(0)]], uint t [[thread_position_in_grid]]) { if (t == 0xFFFFFFFFu) o[0] = 1u; }

// token-major act[S][H] -> channel-major X[H][pitch]
kernel void produce(device const half *act [[buffer(0)]], device half *X [[buffer(1)]], constant P &p [[buffer(2)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint2 l [[thread_position_in_threadgroup]]) {
  threadgroup half tile[32][33];
  uint c0 = tg.x * 32u, t0 = tg.y * 32u;
  for (uint j = l.y; j < 32u; j += 8u) { uint t = t0 + j, c = c0 + l.x; if (t < p.S && c < p.H) tile[j][l.x] = act[t * p.H + c]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = l.y; j < 32u; j += 8u) { uint c = c0 + j, t = t0 + l.x; if (c < p.H && t < p.S) X[c * p.pitch + t] = tile[l.x][j]; }
}

// channel-major Y[H][pitch] (optionally * sigmoid(Z[t])) -> out[t][c] = base[t][c] + y
kernel void consume(device const half *Y [[buffer(0)]], device const half *Z [[buffer(1)]], device const float *base [[buffer(2)]],
                    device float *out [[buffer(3)]], constant P &p [[buffer(4)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint2 l [[thread_position_in_threadgroup]]) {
  threadgroup float tile[32][33];
  uint c0 = tg.x * 32u, t0 = tg.y * 32u;
  for (uint j = l.y; j < 32u; j += 8u) { uint c = c0 + j, t = t0 + l.x; if (c < p.H && t < p.S) tile[j][l.x] = float(Y[c * p.pitch + t]); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = l.y; j < 32u; j += 8u) {
    uint t = t0 + j, c = c0 + l.x;
    if (t < p.S && c < p.H) {
      float y = tile[l.x][j];
      if (p.gate != 0u) y *= 1.0f / (1.0f + exp(-float(Z[t])));
      out[t * p.H + c] = base[t * p.H + c] + y;
    }
  }
}

// h = silu(g) * u over the padded [NI][pitch] matrices.
kernel void swiglu_k(device const half4 *G [[buffer(0)]], device const half4 *U [[buffer(1)]], device half4 *Hh [[buffer(2)]],
                     constant uint &n4 [[buffer(3)]], uint t [[thread_position_in_grid]]) {
  if (t >= n4) return;
  float4 g = float4(G[t]), u = float4(U[t]);
  Hh[t] = half4(g / (1.0f + exp(-g)) * u);
}
);

typedef struct { uint32_t H, S, pitch, gate; } PParams;

@interface MCtx : NSObject {
  @public
    id<MTLDevice> dev; id<MTLCommandQueue> q;
    id<MTLComputePipelineState> psNoop, psProd, psCons, psSwi;
    id<MTLBuffer> act, base, outAne, outMet, Wg, Wu, Wd, Wsg, Xm, G, U, Hh, Ym, Zm, Xane, Yane, Zdummy;
    MPSMatrixMultiplication *mmG, *mmU, *mmD, *mmZ;
    MPSMatrix *mWg, *mWu, *mWd, *mWsg, *mXm, *mG, *mU, *mHh, *mYm, *mZm;
    uint32_t H, NI; size_t S, pitch; BOOL gate;
    BOOL (^evalAne)(void);
}
@end
@implementation MCtx
@end

static BOOL cbOK(id<MTLCommandBuffer> cb, NSString **err) {
    if (cb.status == MTLCommandBufferStatusCompleted) return YES;
    *err = [NSString stringWithFormat:@"command buffer status %ld: %@", (long)cb.status, cb.error.localizedDescription ?: @"no error object"];
    return NO;
}
static id<MTLComputePipelineState> mkPS(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, NSString **err) {
    id<MTLFunction> f = [lib newFunctionWithName:name];
    if (!f) { *err = [NSString stringWithFormat:@"missing function %@", name]; return nil; }
    NSError *e = nil; id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
    if (!p) *err = [NSString stringWithFormat:@"pipeline %@: %@", name, e.localizedDescription];
    return p;
}
static id<MTLBuffer> bufFrom(id<MTLDevice> dev, const void *p, size_t n, MTLResourceOptions o) {
    return [dev newBufferWithBytes:p length:n options:o];
}
static MPSMatrix *mat(id<MTLBuffer> b, size_t rows, size_t cols, size_t rowBytes) {
    MPSMatrixDescriptor *d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols rowBytes:rowBytes dataType:MPSDataTypeFloat16];
    return [[MPSMatrix alloc] initWithBuffer:b offset:0 descriptor:d];
}
static MPSMatrixMultiplication *mm(id<MTLDevice> dev, size_t M, size_t N, size_t K) {
    return [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:NO resultRows:M resultColumns:N interiorColumns:K alpha:1.0 beta:0.0];
}

static void encProduce(MCtx *c, id<MTLCommandBuffer> cb, id<MTLBuffer> dst) {
    PParams p = {c->H, (uint32_t)c->S, (uint32_t)c->pitch, 0};
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:c->psProd]; [e setBuffer:c->act offset:0 atIndex:0]; [e setBuffer:dst offset:0 atIndex:1]; [e setBytes:&p length:sizeof p atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake((c->H + 31) / 32, (c->S + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [e endEncoding];
}
static void encConsume(MCtx *c, id<MTLCommandBuffer> cb, id<MTLBuffer> Y, id<MTLBuffer> Z, id<MTLBuffer> out, uint32_t gateMul) {
    PParams p = {c->H, (uint32_t)c->S, (uint32_t)c->pitch, gateMul};
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:c->psCons]; [e setBuffer:Y offset:0 atIndex:0]; [e setBuffer:Z offset:0 atIndex:1]; [e setBuffer:c->base offset:0 atIndex:2];
    [e setBuffer:out offset:0 atIndex:3]; [e setBytes:&p length:sizeof p atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake((c->H + 31) / 32, (c->S + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [e endEncoding];
}
static void encBlock(MCtx *c, id<MTLCommandBuffer> cb) {
    [c->mmG encodeToCommandBuffer:cb leftMatrix:c->mWg rightMatrix:c->mXm resultMatrix:c->mG];
    [c->mmU encodeToCommandBuffer:cb leftMatrix:c->mWu rightMatrix:c->mXm resultMatrix:c->mU];
    uint32_t n4 = (uint32_t)((size_t)c->NI * c->pitch / 4);
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:c->psSwi]; [e setBuffer:c->G offset:0 atIndex:0]; [e setBuffer:c->U offset:0 atIndex:1]; [e setBuffer:c->Hh offset:0 atIndex:2];
    [e setBytes:&n4 length:sizeof n4 atIndex:3];
    [e dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e endEncoding];
    [c->mmD encodeToCommandBuffer:cb leftMatrix:c->mWd rightMatrix:c->mHh resultMatrix:c->mYm];
    if (c->gate) [c->mmZ encodeToCommandBuffer:cb leftMatrix:c->mWsg rightMatrix:c->mXm resultMatrix:c->mZm];
}

// One Metal-only pass: producer + block + consumer in one command buffer. Returns wall us; gpuUs = GPUEnd-GPUStart.
static BOOL pipelineOnce(MCtx *c, double *wallUs, double *gpuUs, NSString **err) {
    @autoreleasepool {
        uint64_t t0 = nowNs();
        id<MTLCommandBuffer> cb = [c->q commandBuffer];
        encProduce(c, cb, c->Xm); encBlock(c, cb); encConsume(c, cb, c->Ym, c->Zm, c->outMet, c->gate ? 1 : 0);
        [cb commit]; [cb waitUntilCompleted];
        uint64_t t1 = nowNs();
        if (!cbOK(cb, err)) return NO;
        if (wallUs) *wallUs = (double)(t1 - t0) / 1e3;
        if (gpuUs) *gpuUs = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
        return YES;
    }
}
static BOOL blockOnce(MCtx *c, double *wallUs, double *gpuUs, NSString **err) {
    @autoreleasepool {
        uint64_t t0 = nowNs();
        id<MTLCommandBuffer> cb = [c->q commandBuffer];
        encBlock(c, cb);
        [cb commit]; [cb waitUntilCompleted];
        uint64_t t1 = nowNs();
        if (!cbOK(cb, err)) return NO;
        *wallUs = (double)(t1 - t0) / 1e3; *gpuUs = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
        return YES;
    }
}
static BOOL floorOnce(MCtx *c, double *wallUs, NSString **err) {
    @autoreleasepool {
        uint64_t t0 = nowNs();
        id<MTLCommandBuffer> cb = [c->q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:c->psNoop]; [e setBuffer:c->Zdummy offset:0 atIndex:0];
        [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)]; [e endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        uint64_t t1 = nowNs();
        if (!cbOK(cb, err)) return NO;
        *wallUs = (double)(t1 - t0) / 1e3;
        return YES;
    }
}
// Sidecar iteration: cb1 (producer into the ANE input surface) -> wait -> ANE eval -> cb2 (consumer of the ANE output surface) -> wait.
static BOOL sidecarOnce(MCtx *c, double *pUs, double *eUs, double *cUs, double *totUs, NSString **err) {
    @autoreleasepool {
        uint64_t t0 = nowNs();
        id<MTLCommandBuffer> cb1 = [c->q commandBuffer];
        encProduce(c, cb1, c->Xane);
        [cb1 commit]; [cb1 waitUntilCompleted];
        uint64_t t1 = nowNs();
        if (!cbOK(cb1, err)) return NO;
        BOOL ok = c->evalAne();
        uint64_t t2 = nowNs();
        if (!ok) { *err = @"ANE evaluate failed in sidecar loop"; return NO; }
        id<MTLCommandBuffer> cb2 = [c->q commandBuffer];
        encConsume(c, cb2, c->Yane, c->Zdummy, c->outAne, 0);
        [cb2 commit]; [cb2 waitUntilCompleted];
        uint64_t t3 = nowNs();
        if (!cbOK(cb2, err)) return NO;
        *pUs = (double)(t1 - t0) / 1e3; *eUs = (double)(t2 - t1) / 1e3; *cUs = (double)(t3 - t2) / 1e3; *totUs = (double)(t3 - t0) / 1e3;
        return YES;
    }
}

// ------------------------------------------------------------------------------------------ contention windows
typedef struct { uint64_t *s, *e; size_t n, cap; } Rec;
static Rec recNew(size_t cap) { Rec r = {malloc(cap * 8), malloc(cap * 8), 0, cap}; return r; }
static void recFree(Rec *r) { free(r->s); free(r->e); }
static void recAdd(Rec *r, uint64_t s, uint64_t e) { if (r->n < r->cap) { r->s[r->n] = s; r->e[r->n] = e; r->n++; } }

typedef struct { MCtx *c; uint64_t t0, t1; Rec *rec; BOOL failed; char err[256]; } AneThread;
static void *aneThreadMain(void *arg) {
    AneThread *a = arg;
    while (nowNs() < a->t0) {}
    while (nowNs() < a->t1) {
        uint64_t s = nowNs();
        @autoreleasepool { if (!a->c->evalAne()) { a->failed = YES; snprintf(a->err, sizeof a->err, "ANE evaluate failed during contention window"); break; } }
        recAdd(a->rec, s, nowNs());
    }
    return NULL;
}
static double overlapNs(const Rec *a, const Rec *b) {   // total time of a's intervals covered by b's intervals (both time-sorted, disjoint)
    double tot = 0; size_t j = 0;
    for (size_t i = 0; i < a->n; i++) {
        while (j < b->n && b->e[j] <= a->s[i]) j++;
        for (size_t k = j; k < b->n && b->s[k] < a->e[i]; k++) {
            uint64_t lo = MAX(a->s[i], b->s[k]), hi = MIN(a->e[i], b->e[k]); if (hi > lo) tot += (double)(hi - lo);
        }
    }
    return tot;
}
static NSDictionary *recSummary(const Rec *r, uint64_t t0, uint64_t t1, BOOL samples) {
    double *d = malloc((r->n + 1) * 8);
    for (size_t i = 0; i < r->n; i++) d[i] = (double)(r->e[i] - r->s[i]) / 1e3;
    double busy = 0; for (size_t i = 0; i < r->n; i++) busy += d[i];
    NSMutableDictionary *o = distOf(d, r->n, 1, samples);
    o[@"completed"] = @(r->n); o[@"rate_per_s"] = jr((double)r->n / ((double)(t1 - t0) / 1e9), 1);
    o[@"busy_fraction"] = jr(busy * 1e3 / (double)(t1 - t0), 4);
    free(d); return o;
}
// kind: 0 ANE only, 1 GPU only, 2 both.
static NSDictionary *window(MCtx *c, int kind, uint64_t windowNs, NSString **err) {
    Rec ra = recNew(400000), rg = recNew(100000);
    uint64_t t0 = nowNs() + 20000000ull, t1 = t0 + windowNs;
    AneThread at = {c, t0, t1, &ra, NO, ""};
    pthread_t th; BOOL started = NO;
    if (kind != 1) { if (pthread_create(&th, NULL, aneThreadMain, &at)) { *err = @"pthread_create failed"; recFree(&ra); recFree(&rg); return nil; } started = YES; }
    BOOL gpuFail = NO; NSString *gerr = nil;
    if (kind != 0) {
        while (nowNs() < t0) {}
        while (nowNs() < t1) {
            uint64_t s = nowNs(); double w, g;
            if (!pipelineOnce(c, &w, &g, &gerr)) { gpuFail = YES; break; }
            recAdd(&rg, s, nowNs());
        }
    }
    if (started) pthread_join(th, NULL);
    NSDictionary *res = nil;
    if (at.failed || gpuFail) *err = at.failed ? [NSString stringWithUTF8String:at.err] : gerr;
    else {
        NSMutableDictionary *o = [NSMutableDictionary dictionary];
        o[@"window_ms"] = jr((double)windowNs / 1e6, 1);
        if (kind != 1) o[@"ane"] = recSummary(&ra, t0, t1, YES);
        if (kind != 0) o[@"gpu"] = recSummary(&rg, t0, t1, YES);
        if (kind == 2) {
            double ab = 0; for (size_t i = 0; i < ra.n; i++) ab += (double)(ra.e[i] - ra.s[i]);
            double gb = 0; for (size_t i = 0; i < rg.n; i++) gb += (double)(rg.e[i] - rg.s[i]);
            double ov = overlapNs(&ra, &rg);
            o[@"ane_busy_overlapped_by_gpu_busy"] = jr(ab > 0 ? ov / ab : NAN, 4);
            o[@"gpu_busy_overlapped_by_ane_busy"] = jr(gb > 0 ? ov / gb : NAN, 4);
        }
        res = o;
    }
    recFree(&ra); recFree(&rg);
    return res;
}

// ------------------------------------------------------------------------------------------ metal measurement
static NSDictionary *measureMetal(ane_swiglu *h, const Data *D, size_t S, BOOL gate, const double *ref, double flops) {
    NSMutableDictionary *M = [NSMutableDictionary dictionary];
    NSString *err = nil;
    @autoreleasepool {
        MCtx *c = [MCtx new];
        c->dev = MTLCreateSystemDefaultDevice();
        if (!c->dev) { M[@"status"] = @"unsupported"; M[@"error"] = @"no Metal device"; return M; }
        c->q = [c->dev newCommandQueue];
        M[@"device"] = c->dev.name;
        NSError *e = nil;
        id<MTLLibrary> lib = [c->dev newLibraryWithSource:[NSString stringWithUTF8String:kShader] options:nil error:&e];
        if (!lib) { M[@"status"] = @"failed"; M[@"error"] = [@"shader compile: " stringByAppendingString:e.localizedDescription ?: @"?"]; return M; }
        if (!(c->psNoop = mkPS(c->dev, lib, @"noop_k", &err)) || !(c->psProd = mkPS(c->dev, lib, @"produce", &err)) ||
            !(c->psCons = mkPS(c->dev, lib, @"consume", &err)) || !(c->psSwi = mkPS(c->dev, lib, @"swiglu_k", &err))) {
            M[@"status"] = @"failed"; M[@"error"] = err; return M;
        }
        const ane_swiglu_info *info = ane_swiglu_get_info(h);
        c->H = D->hidden; c->NI = D->inter; c->S = S; c->gate = gate; c->pitch = info->row_bytes / 2;
        size_t H = c->H, NI = c->NI, pb = info->row_bytes;
        MTLResourceOptions sh = MTLResourceStorageModeShared, pr = MTLResourceStorageModePrivate;
        c->act = bufFrom(c->dev, D->act, S * H * 2, sh);
        float *bs = malloc(S * H * 4); for (size_t i = 0; i < S * H; i++) bs[i] = h2f(D->act[i]);
        c->base = bufFrom(c->dev, bs, S * H * 4, sh); free(bs);
        c->outAne = [c->dev newBufferWithLength:S * H * 4 options:sh]; c->outMet = [c->dev newBufferWithLength:S * H * 4 options:sh];
        c->Wg = bufFrom(c->dev, D->gate, NI * H * 2, sh); c->Wu = bufFrom(c->dev, D->up, NI * H * 2, sh);
        c->Wd = bufFrom(c->dev, D->down, H * NI * 2, sh); c->Wsg = bufFrom(c->dev, D->sgate, H * 2, sh);
        c->Xm = [c->dev newBufferWithLength:H * pb options:pr]; c->G = [c->dev newBufferWithLength:NI * pb options:pr];
        c->U = [c->dev newBufferWithLength:NI * pb options:pr]; c->Hh = [c->dev newBufferWithLength:NI * pb options:pr];
        c->Ym = [c->dev newBufferWithLength:H * pb options:pr]; c->Zm = [c->dev newBufferWithLength:pb options:pr];
        c->Zdummy = [c->dev newBufferWithLength:pb options:sh];
        // ANE surfaces aliased as no-copy shared MTLBuffers.
        IOSurfaceRef sin = ane_swiglu_input(h), sout = ane_swiglu_output(h);
        size_t page = (size_t)getpagesize();
        void *bin = IOSurfaceGetBaseAddress(sin), *bout = IOSurfaceGetBaseAddress(sout);
        size_t lin = IOSurfaceGetAllocSize(sin) / page * page, lout = IOSurfaceGetAllocSize(sout) / page * page;
        if (((uintptr_t)bin % page) || ((uintptr_t)bout % page)) { M[@"status"] = @"unsupported"; M[@"error"] = @"IOSurface base not page aligned"; return M; }
        c->Xane = [c->dev newBufferWithBytesNoCopy:bin length:lin options:sh deallocator:nil];
        c->Yane = [c->dev newBufferWithBytesNoCopy:bout length:lout options:sh deallocator:nil];
        if (!c->Xane || !c->Yane || c->Xane.contents != bin || c->Yane.contents != bout) {
            M[@"status"] = @"unsupported"; M[@"error"] = @"newBufferWithBytesNoCopy did not alias the IOSurface memory"; return M;
        }
        M[@"handoff_mode"] = @"IOSurface memory aliased as shared MTLBuffer (no copy); producer/consumer are GPU kernels, command buffers waited before/after the ANE evaluate";
        M[@"metal_only_weights"] = @"fp16 dense, MPSMatrixMultiplication; production q4 Metal path not measured";
        c->mWg = mat(c->Wg, NI, H, H * 2); c->mWu = mat(c->Wu, NI, H, H * 2); c->mWd = mat(c->Wd, H, NI, NI * 2); c->mWsg = mat(c->Wsg, 1, H, H * 2);
        c->mXm = mat(c->Xm, H, S, pb); c->mG = mat(c->G, NI, S, pb); c->mU = mat(c->U, NI, S, pb); c->mHh = mat(c->Hh, NI, S, pb);
        c->mYm = mat(c->Ym, H, S, pb); c->mZm = mat(c->Zm, 1, S, pb);
        c->mmG = mm(c->dev, NI, S, H); c->mmU = mm(c->dev, NI, S, H); c->mmD = mm(c->dev, H, S, NI); c->mmZ = mm(c->dev, 1, S, H);
        c->evalAne = ^BOOL{ char eb[300]; return ane_swiglu_eval(h, eb, sizeof eb) == ANE_SWIGLU_OK; };

        // ---- correctness of both full pipelines against the fp64 reference
        NSMutableDictionary *num = [NSMutableDictionary dictionary];
        double w, g, pu, eu, cu, tot;
        if (!pipelineOnce(c, &w, &g, &err)) { M[@"status"] = @"failed"; M[@"error"] = [@"metal-only pipeline: " stringByAppendingString:err]; return M; }
        if (!sidecarOnce(c, &pu, &eu, &cu, &tot, &err)) { M[@"status"] = @"failed"; M[@"error"] = [@"ane sidecar pipeline: " stringByAppendingString:err]; return M; }
        uint16_t *ym = malloc(H * pb), *ya = malloc(H * pb);   // y = out - base, re-quantised to fp16 channel-major for the shared comparator
        memset(ym, 0, H * pb); memset(ya, 0, H * pb);
        const float *om = c->outMet.contents, *oa = c->outAne.contents, *bsb = c->base.contents;
        double maxMA = 0, ss = 0;
        for (size_t t = 0; t < S; t++) for (size_t ch = 0; ch < H; ch++) {
            float a = oa[t * H + ch] - bsb[t * H + ch], m = om[t * H + ch] - bsb[t * H + ch];
            ((uint16_t *)((uint8_t *)ya + ch * pb))[t] = f2h(a); ((uint16_t *)((uint8_t *)ym + ch * pb))[t] = f2h(m);
        }
        Cmp ca = cmpHalf(ya, c->pitch, ref, (uint32_t)H, S), cm = cmpHalf(ym, c->pitch, ref, (uint32_t)H, S);
        for (size_t t = 0; t < S; t++) for (size_t ch = 0; ch < H; ch++) {
            double d = fabs(h2d(((uint16_t *)((uint8_t *)ya + ch * pb))[t]) - h2d(((uint16_t *)((uint8_t *)ym + ch * pb))[t]));
            if (d > maxMA) maxMA = d; ss += d * d;
        }
        free(ym); free(ya);
        num[@"sidecar_pipeline_vs_ref"] = cmpJSON(ca); num[@"metal_only_pipeline_vs_ref"] = cmpJSON(cm);
        num[@"sidecar_vs_metal_only_max_abs"] = jr(maxMA, 6);
        num[@"sidecar_vs_metal_only_rms_rel_of_ref"] = jr(ca.rmsRef > 0 ? sqrt(ss / (double)(S * H)) / ca.rmsRef : NAN, 6);
        num[@"tolerance"] = tolJSON();
        M[@"numerical"] = num;
        M[@"numerics_within_tolerance"] = @(cmpOK(ca) && cmpOK(cm));
        if (ca.nonfinite || cm.nonfinite) { M[@"status"] = @"failed"; M[@"error"] = @"non-finite handoff pipeline output; timing skipped"; return M; }

        // ---- timing
        NSMutableArray<NSNumber *> *dummy = nil; (void)dummy;
        double *fl = malloc(kFloorN * 8);
        for (size_t i = 0; i < 20; i++) if (!floorOnce(c, &w, &err)) { M[@"status"] = @"failed"; M[@"error"] = err; return M; }
        for (size_t i = 0; i < kFloorN; i++) if (!floorOnce(c, &fl[i], &err)) { M[@"status"] = @"failed"; M[@"error"] = err; return M; }
        M[@"sync_floor_us"] = distOf(fl, kFloorN, 1, YES); free(fl);

        size_t N = kRounds * kPerRound;
        double *pipW = malloc(N * 8), *pipG = malloc(N * 8), *sP = malloc(N * 8), *sE = malloc(N * 8), *sC = malloc(N * 8), *sT = malloc(N * 8);
        double *blkW = malloc(N * 8), *blkG = malloc(N * 8);
        for (size_t i = 0; i < kRoundWarm; i++) {
            if (!pipelineOnce(c, &w, &g, &err) || !sidecarOnce(c, &pu, &eu, &cu, &tot, &err) || !blockOnce(c, &w, &g, &err)) { M[@"status"] = @"failed"; M[@"error"] = err; return M; }
        }
        for (size_t r = 0; r < kRounds; r++) {         // alternate the order each round so drift/thermal state does not favour one side
            for (int phase = 0; phase < 3; phase++) {
                int which = (int)((phase + r) % 3);
                for (size_t k = 0; k < kPerRound; k++) {
                    size_t i = r * kPerRound + k; BOOL ok;
                    if (which == 0) ok = pipelineOnce(c, &pipW[i], &pipG[i], &err);
                    else if (which == 1) ok = sidecarOnce(c, &sP[i], &sE[i], &sC[i], &sT[i], &err);
                    else ok = blockOnce(c, &blkW[i], &blkG[i], &err);
                    if (!ok) { M[@"status"] = @"failed"; M[@"error"] = err; return M; }
                }
            }
        }
        NSMutableDictionary *T = [NSMutableDictionary dictionary];
        T[@"order"] = [NSString stringWithFormat:@"%zu rounds x %zu iterations of each of three loops, loop order rotated per round", kRounds, kPerRound];
        T[@"metal_only_pipeline_wall_us"] = distOf(pipW, N, 1, YES);
        T[@"metal_only_pipeline_gpu_us"] = distOf(pipG, N, 1, YES);
        T[@"metal_only_block_wall_us"] = distOf(blkW, N, 1, YES);
        T[@"metal_only_block_gpu_us"] = distOf(blkG, N, 1, YES);
        T[@"sidecar_producer_cb_wall_us"] = distOf(sP, N, 1, YES);
        T[@"sidecar_ane_eval_wall_us"] = distOf(sE, N, 1, YES);
        T[@"sidecar_consumer_cb_wall_us"] = distOf(sC, N, 1, YES);
        T[@"sidecar_total_wall_us"] = distOf(sT, N, 1, YES);
        double mp = medianOf(pipW, N), st = medianOf(sT, N), mb = medianOf(blkW, N), se = medianOf(sE, N);
        T[@"derived"] = @{@"sidecar_total_over_metal_only_pipeline_p50": jr(st / mp, 3), @"ane_eval_over_metal_only_block_wall_p50": jr(se / mb, 3),
                          @"note": @"ratios of p50 wall times of the same S-token block, solo; not a per-layer or end-to-end speedup claim"};
        M[@"timing"] = T;
        free(pipW); free(pipG); free(sP); free(sE); free(sC); free(sT); free(blkW); free(blkG);

        // ---- contention
        NSMutableArray *reps = [NSMutableArray array];
        double winMs = [[NSProcessInfo processInfo].environment[@"BAKED_WINDOW_MS"] doubleValue]; if (winMs < 50) winMs = 1000;
        for (size_t r = 0; r < 3; r++) {
            NSMutableDictionary *R = [NSMutableDictionary dictionary];
            int order[3][3] = {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}};
            NSMutableArray *ord = [NSMutableArray array];
            for (int k = 0; k < 3; k++) {
                int kind = order[r][k];
                NSDictionary *wres = window(c, kind, (uint64_t)(winMs * 1e6), &err);
                if (!wres) { M[@"status"] = @"failed"; M[@"error"] = [@"contention window: " stringByAppendingString:err ?: @"?"]; return M; }
                R[kind == 0 ? @"ane_alone" : kind == 1 ? @"gpu_alone" : @"concurrent"] = wres;
                [ord addObject:kind == 0 ? @"ane_alone" : kind == 1 ? @"gpu_alone" : @"concurrent"];
            }
            R[@"order"] = ord;
            [reps addObject:R];
        }
        M[@"contention"] = @{@"gpu_load": @"Metal-only pipeline (producer + MPS block + consumer) in a loop on its own command queue thread",
                             @"ane_load": @"ANE evaluate of the same block in a loop on a second thread", @"repetitions": reps};
        M[@"flops_per_block"] = @(flops);
        M[@"status"] = @"pass";
    }
    return M;
}

// ------------------------------------------------------------------------------------------ main
static void emit(NSDictionary *o, int rc) {
    NSError *e = nil;
    NSData *d = [NSJSONSerialization dataWithJSONObject:o options:0 error:&e];
    if (!d) { fprintf(stderr, "JSON encode failed: %s\n", e.localizedDescription.UTF8String); d = [@"{\"status\":\"failed\",\"error\":\"JSON encode failed\"}" dataUsingEncoding:NSUTF8StringEncoding]; rc = 3; }
    fwrite(d.bytes, 1, d.length, stdout); fputc('\n', stdout); fflush(stdout);
    exit(rc);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 4) { fprintf(stderr, "usage: %s DATADIR S gate|nogate|coexist\n", argv[0]); return 2; }
        signal(SIGALRM, onAlarm); alarm(280);
        NSString *dir = [NSString stringWithUTF8String:argv[1]]; size_t S = (size_t)strtoul(argv[2], NULL, 10);
        NSString *mode = [NSString stringWithUTF8String:argv[3]];
        BOOL coexist = [mode isEqualToString:@"coexist"], gate = ![mode isEqualToString:@"nogate"];
        NSMutableDictionary *R = [NSMutableDictionary dictionaryWithDictionary:@{@"s": @(S), @"mode": mode, @"status": @"failed"}];
        NSString *err = nil;
        Data D = {0};
        if (!S || (!coexist && ![mode isEqualToString:@"gate"] && ![mode isEqualToString:@"nogate"]) || !loadData(dir, &D, &err) || S > D.smax) {
            R[@"error"] = err ?: @"bad arguments or S exceeds the staged activations"; emit(R, 1);
        }
        uint32_t H = D.hidden, NI = D.inter;
        R[@"in_c"] = @(H); R[@"out_c"] = @(H); R[@"inter"] = @(NI);
        double flops = (2.0 * H * NI * 2 + 2.0 * NI * H) * (double)S + (gate ? 2.0 * H * (double)S : 0.0);
        R[@"flops_per_eval"] = @(flops);

        // ---- fp64 reference and its cross-checks
        double *ref = refBlock(D.gate, D.up, D.down, D.sgate, D.act, H, NI, S, gate);
        NSMutableDictionary *num = [NSMutableDictionary dictionary];
        num[@"reference"] = @"fp64 CPU (cblas_dgemm + libm exp) from the same fp16 weights and fp16 inputs sent to the ANE";
        {
            double worst = 0; size_t toks[2] = {0, S - 1};
            double *y = malloc(H * 8);
            for (int k = 0; k < 2; k++) {
                naiveToken(D.gate, D.up, D.down, D.sgate, D.act + toks[k] * H, H, NI, gate, y);
                double ss = 0; for (uint32_t c = 0; c < H; c++) ss += y[c] * y[c];
                double fl = 0.01 * sqrt(ss / H);
                for (uint32_t c = 0; c < H; c++) { double d = fabs(y[c] - ref[(size_t)c * S + toks[k]]) / fmax(fabs(y[c]), fl); if (d > worst) worst = d; }
            }
            free(y);
            num[@"ref_cblas_vs_naive_loops_max_rel"] = @(worst);
            if (D.golden && gate) {
                double gw = 0;
                for (size_t k = 0; k < D.goldenN && k < S; k++) {
                    double ss = 0; for (uint32_t c = 0; c < H; c++) ss += D.golden[k * H + c] * D.golden[k * H + c];
                    double fl = 0.01 * sqrt(ss / H);
                    for (uint32_t c = 0; c < H; c++) { double d = fabs(D.golden[k * H + c] - ref[(size_t)c * S + k]) / fmax(fabs(D.golden[k * H + c]), fl); if (d > gw) gw = d; }
                }
                num[@"ref_vs_python_golden_max_rel"] = @(gw); num[@"python_golden_tokens"] = @(MIN(D.goldenN, S));
            } else if (D.golden) num[@"ref_vs_python_golden_max_rel"] = @"golden covers the gated block only; not compared in this mode";
        }

        // ---- ANE block
        ane_swiglu_desc desc = {H, NI, (uint32_t)S, D.gate, D.up, D.down, gate ? D.sgate : NULL, NULL};
        char eb[800] = "";
        ane_swiglu *h = NULL;
        int rc = ane_swiglu_create(&desc, &h, eb, sizeof eb);
        if (rc != ANE_SWIGLU_OK) {
            R[@"status"] = rc == ANE_SWIGLU_UNSUPPORTED ? @"unsupported" : @"failed"; R[@"error"] = [NSString stringWithUTF8String:eb];
            R[@"numerical"] = num; emit(R, rc == ANE_SWIGLU_UNSUPPORTED ? 0 : 1);
        }
        const ane_swiglu_info *info = ane_swiglu_get_info(h);
        R[@"compile_ms"] = jr(info->compile_ms, 3); R[@"load_ms"] = jr(info->load_ms, 3);
        R[@"ane_info"] = @{@"weight_bytes": @(info->weight_bytes), @"model_dir_bytes": @(info->model_dir_bytes), @"row_bytes": @(info->row_bytes),
                           @"live_functions": @(info->live_functions), @"has_shared_gate": @(info->has_shared_gate),
                           @"mil_sha256": [NSString stringWithUTF8String:info->mil_sha256]};
        size_t rb = info->row_bytes, pitch = rb / 2;
        IOSurfaceRef sin = ane_swiglu_input(h), sout = ane_swiglu_output(h);
        surfWriteAct(sin, rb, D.act, H, S, NO);
        NSString *failure = nil;
        uint16_t *o1 = NULL, *o2 = NULL;
        if (ane_swiglu_eval(h, eb, sizeof eb) != ANE_SWIGLU_OK) failure = [@"first evaluate: " stringByAppendingString:[NSString stringWithUTF8String:eb]];
        else {
            o1 = surfCopyOut(sout, rb, H);
            if (ane_swiglu_eval(h, eb, sizeof eb) != ANE_SWIGLU_OK) failure = [@"second evaluate: " stringByAppendingString:[NSString stringWithUTF8String:eb]];
            else o2 = surfCopyOut(sout, rb, H);
        }
        BOOL pass = NO, tolOK = NO;   // pass: evaluated, finite and repeatable (timing is collected); tolOK: inside the numerical tolerance (verdict)
        if (!failure) {
            Cmp c = cmpHalf(o1, pitch, ref, H, S);
            BOOL identical = YES; for (size_t ch = 0; ch < H && identical; ch++) identical = memcmp((uint8_t *)o1 + ch * rb, (uint8_t *)o2 + ch * rb, S * 2) == 0;
            [num addEntriesFromDictionary:cmpJSON(c)];
            num[@"tolerance"] = tolJSON();
            num[@"tolerance_definition"] = @"max_rel_err = max over elements of |ane - ref| / max(|ref|, 0.01 * rms(ref)) (informational); rel_l2_err = rms(err) / rms(ref); tolerance_violations counts elements outside atol_frac*rms(ref) + rtol*|ref|";
            num[@"repeat_eval_bit_identical"] = @(identical);
            R[@"max_rel_err"] = jr(c.maxRel, 6);
            pass = c.nonfinite == 0 && identical; tolOK = cmpOK(c);
            if (!pass) failure = c.nonfinite ? @"non-finite ANE output" : @"repeat evaluation not bit-identical";
        }
        free(o1); free(o2);
        R[@"numerical"] = num;

        if (pass && !coexist) {
            // ---- ANE evaluate time (inputs are re-used; the input surface is untouched between evaluations)
            double *ev = malloc(kEvalN * 8); BOOL ok = YES;
            for (size_t i = 0; i < kEvalWarm && ok; i++) ok = ane_swiglu_eval(h, eb, sizeof eb) == ANE_SWIGLU_OK;
            for (size_t i = 0; i < kEvalN && ok; i++) { uint64_t t0 = nowNs(); ok = ane_swiglu_eval(h, eb, sizeof eb) == ANE_SWIGLU_OK; ev[i] = (double)(nowNs() - t0) / 1e3; }
            if (!ok) { failure = [@"timed evaluate: " stringByAppendingString:[NSString stringWithUTF8String:eb]]; pass = NO; }
            else {
                NSMutableDictionary *ed = distOf(ev, kEvalN, 1, YES);
                R[@"eval_us"] = ed; R[@"tflops"] = jr(flops / (medianOf(ev, kEvalN) * 1e-6) / 1e12, 4);
            }
            free(ev);
            if (pass) {
                surfWriteAct(sin, rb, D.act, H, S, NO);   // identical content; the input surface is never modified by the GPU path except through the same producer
                R[@"metal"] = measureMetal(h, &D, S, gate, ref, flops);
                if (![R[@"metal"][@"status"] isEqual:@"pass"]) { failure = [@"metal: " stringByAppendingString:R[@"metal"][@"error"] ?: @"failed"]; pass = NO; }
                else if (![R[@"metal"][@"numerics_within_tolerance"] boolValue]) tolOK = NO;
            }
        } else if (pass && coexist) {
            // ---- two distinct compiled functions alive at once (second = same shapes, gate/up weights swapped, distinct tag)
            NSMutableDictionary *C = [NSMutableDictionary dictionary];
            ane_swiglu_desc d2 = {H, NI, (uint32_t)S, D.up, D.gate, D.down, D.sgate, "fn2"};
            ane_swiglu *h2 = NULL; char e2[800] = "";
            int rc2 = ane_swiglu_create(&d2, &h2, e2, sizeof e2);
            if (rc2 != ANE_SWIGLU_OK) {
                C[@"second_function_status"] = rc2 == ANE_SWIGLU_UNSUPPORTED ? @"unsupported" : @"failed"; C[@"second_function_error"] = [NSString stringWithUTF8String:e2];
                failure = @"second function could not be created while the first is loaded"; pass = NO;
            } else {
                const ane_swiglu_info *i2 = ane_swiglu_get_info(h2);
                C[@"second_function"] = @{@"compile_ms": jr(i2->compile_ms, 3), @"load_ms": jr(i2->load_ms, 3), @"live_functions": @(i2->live_functions),
                                          @"model_dir_bytes": @(i2->model_dir_bytes), @"weight_bytes": @(i2->weight_bytes), @"mil_sha256": [NSString stringWithUTF8String:i2->mil_sha256]};
                double *ref2 = refBlock(D.up, D.gate, D.down, D.sgate, D.act, H, NI, S, gate);
                surfWriteAct(ane_swiglu_input(h2), i2->row_bytes, D.act, H, S, NO);
                BOOL ok = ane_swiglu_eval(h2, e2, sizeof e2) == ANE_SWIGLU_OK;
                if (ok) {
                    uint16_t *b2 = surfCopyOut(ane_swiglu_output(h2), i2->row_bytes, H);
                    Cmp c2 = cmpHalf(b2, i2->row_bytes / 2, ref2, H, S); free(b2);
                    C[@"second_function_vs_ref"] = cmpJSON(c2);
                    ok = cmpOK(c2);
                    if (!ok) failure = @"second function outside tolerance";
                } else failure = [@"second function evaluate: " stringByAppendingString:[NSString stringWithUTF8String:e2]];
                free(ref2);
                // the first function must still be correct, then alternate both
                if (ok) {
                    uint16_t *b1 = NULL;
                    ok = ane_swiglu_eval(h, eb, sizeof eb) == ANE_SWIGLU_OK;
                    if (ok) { b1 = surfCopyOut(sout, rb, H); Cmp c1 = cmpHalf(b1, pitch, ref, H, S); free(b1); C[@"first_function_after_second_loaded_vs_ref"] = cmpJSON(c1); ok = cmpOK(c1); if (!ok) failure = @"first function outside tolerance after second loaded"; }
                    else failure = @"first function evaluate failed after second loaded";
                }
                if (ok) {
                    double *e1 = malloc(kCoexN * 8), *ee2 = malloc(kCoexN * 8);
                    for (size_t i = 0; i < 10 && ok; i++) ok = ane_swiglu_eval(h, eb, sizeof eb) == ANE_SWIGLU_OK && ane_swiglu_eval(h2, e2, sizeof e2) == ANE_SWIGLU_OK;
                    for (size_t i = 0; i < kCoexN && ok; i++) {
                        uint64_t t0 = nowNs(); ok = ane_swiglu_eval(h, eb, sizeof eb) == ANE_SWIGLU_OK; uint64_t t1 = nowNs();
                        ok = ok && ane_swiglu_eval(h2, e2, sizeof e2) == ANE_SWIGLU_OK; uint64_t t2 = nowNs();
                        e1[i] = (double)(t1 - t0) / 1e3; ee2[i] = (double)(t2 - t1) / 1e3;
                    }
                    if (ok) { C[@"alternating_eval_first_us"] = distOf(e1, kCoexN, 1, YES); C[@"alternating_eval_second_us"] = distOf(ee2, kCoexN, 1, YES); }
                    else failure = @"alternating evaluation failed";
                    free(e1); free(ee2);
                }
                pass = pass && ok;
                char d2e[200] = ""; BOOL rem2 = ane_swiglu_destroy(h2, d2e, sizeof d2e);
                C[@"second_function_dir_removed"] = @(rem2);
            }
            C[@"caveat"] = @"only two coexisting functions were tried; no device limit, size cap or headroom is inferred from this";
            R[@"metal"] = @{@"status": @"not_applicable", @"note": @"coexistence case does not run the Metal side"};
            R[@"coexistence"] = C;
        }
        free(ref);
        char de[300] = ""; int removed = ane_swiglu_destroy(h, de, sizeof de);
        R[@"cleanup"] = @{@"model_dir_removed": @(removed != 0), @"note": [NSString stringWithUTF8String:de]};
        if (!removed) { pass = NO; failure = failure ?: @"model directory was not removed"; }
        if (pass && !tolOK && !coexist) { failure = @"numerical tolerance exceeded (see numerical; timing was still collected and is not a validated result)"; pass = NO; }
        else if (pass && !tolOK && coexist) { failure = @"first function outside numerical tolerance"; pass = NO; }
        if (pass) R[@"status"] = @"pass"; else { R[@"status"] = @"failed"; R[@"error"] = failure ?: @"unknown failure"; }
        emit(R, pass ? 0 : 1);
    }
}
