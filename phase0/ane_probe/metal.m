// metal.m - Metal side of the Phase 0.5 ANE/GPU interop probe: zero-copy IOSurface handoff and ANE/GPU contention.
// Implements measureMetal() from interop.h. No CPU tensor copies exist in any timed path: the GPU writes (in place)
// the ANE input surface, the ANE evaluates, the GPU reads the ANE output surface; all three share one IOSurface
// mapping wrapped by newBufferWithBytesNoCopy (page aligned, verified alias).
//
// Returned NSDictionary (schema "metal-interop-v1", JSON-safe, non-finite numbers become null). Times are wall
// clock (CLOCK_UPTIME_RAW) in microseconds unless a key says "gpu_kernel" (GPU timestamps of the same command buffer).
//   schema, status("pass"|"failed"|"unsupported"), error, failed_stages[], wall_ms, device{}, config{}, definitions{}
//   dims{in_c,out_c,tokens,input_row_bytes,output_row_bytes}
//   alias{input{},output{}}     buffer_no_copy view facts: surface id/geometry, page alignment, contents==base, mapped length
//   headline{}                  renderer scalars: paired_transport_us, end_to_end_us, eval_only_us, <wl>_gpu_slowdown, <wl>_ane_slowdown
//   handoff{status,error,iterations,paired_transport_us,end_to_end_us,eval_only_us,timing_us{...stat dicts with samples},
//           derived{...},verification{...},bytes{...}}
//   workloads{gemm{},q4_matvec{}}  each: status,error,shape,unit,numerical,ane,windows[],summary{...}
//     summary: gpu_slowdown, ane_slowdown (idle throughput / concurrent throughput, ratio of medians over paired reps),
//              gpu_retention, ane_retention (their inverses), gpu_under_ane, ane_under_gpu (stat dicts of per-rep paired
//              retention = concurrent/idle), rates (stat dicts), overlap{}, repeatability{}
// Env knobs: INTEROP_WINDOW_MS (200), INTEROP_REPS (6), INTEROP_HANDOFF_ITERS (auto), INTEROP_RAW (full|summary).
#import "interop.h"
#import <Metal/Metal.h>
#import <Accelerate/Accelerate.h>
#include <stdatomic.h>
#include <unistd.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>

static void mlog(NSString *fmt, ...) NS_FORMAT_FUNCTION(1, 2);
static void mlog(NSString *fmt, ...) {
  va_list ap; va_start(ap, fmt); NSString *s = [[NSString alloc] initWithFormat:fmt arguments:ap]; va_end(ap);
  fprintf(stderr, "[metal] %s\n", s.UTF8String);
}
#define LOG(...) mlog(__VA_ARGS__)

// ------------------------------------------------------------------------------------------------ tunables
static const double kTolHandoff = 5e-3;   // out(-x) vs -out(x), relative to max(|ref|, 0.01*rms)
static const double kTolGemm = 2e-3;
static const double kTolQ4 = 2e-3;
static const uint64_t kSeed = 0x1234ABCDull;

typedef struct {
  double windowMs, windowCapMs, cbTargetMs, overlapMin, handoffBudgetMs;
  int reps, handoffIters, rawFull, minUnits, pauseMs, depth;
} Cfg;

static double envD(const char *k, double d) {
  const char *s = getenv(k);
  if (!s || !*s) return d;
  char *e = NULL; double v = strtod(s, &e);
  return (e == s || !isfinite(v)) ? d : v;
}
static Cfg loadCfg(void) {
  Cfg c;
  c.windowMs = envD("INTEROP_WINDOW_MS", 200); c.windowCapMs = 600; c.cbTargetMs = 4; c.overlapMin = 0.90;
  c.handoffBudgetMs = 800; c.reps = (int)envD("INTEROP_REPS", 6); c.handoffIters = (int)envD("INTEROP_HANDOFF_ITERS", 0);
  const char *raw = getenv("INTEROP_RAW"); c.rawFull = !(raw && strcmp(raw, "summary") == 0);
  c.minUnits = 20; c.pauseMs = 40; c.depth = 2;
  c.cbTargetMs = fmin(fmax(c.windowMs / 80.0, 1.0), 4.0);   // >= ~80 GPU units per window so the counting window never starves
  if (c.reps < 1) c.reps = 1;
  return c;
}

// ------------------------------------------------------------------------------------------------ small helpers
static inline uint64_t now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static void spinUntil(uint64_t t) {
  for (;;) {
    uint64_t n = now_ns();
    if (n >= t) return;
    if (t - n > 400000) usleep(200);
  }
}
static id jr(double v, int dec) {
  if (!isfinite(v)) return [NSNull null];
  double p = pow(10.0, dec);
  return @(round(v * p) / p);
}
static inline float h2f(uint16_t b) { _Float16 h; memcpy(&h, &b, 2); return (float)h; }
static inline uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t b; memcpy(&b, &h, 2); return b; }
static uint64_t sm64(uint64_t *s) {
  uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
static float urand(uint64_t *s) { return (float)((sm64(s) >> 40) * (1.0 / 16777216.0)) * 2.0f - 1.0f; }

typedef struct { size_t n; double min, p50, mean, p90, max, stdev, cv; } Stat;
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double quant(const double *s, size_t n, double p) {
  if (!n) return NAN;
  double pos = p * (n - 1); size_t lo = (size_t)pos; double f = pos - lo;
  return lo + 1 < n ? s[lo] * (1 - f) + s[lo + 1] * f : s[lo];
}
static Stat statOf(const double *v, size_t n) {
  Stat st = {0, NAN, NAN, NAN, NAN, NAN, NAN, NAN};
  if (!n) return st;
  double *s = malloc(n * sizeof(double)); memcpy(s, v, n * sizeof(double)); qsort(s, n, sizeof(double), cmpd);
  double sum = 0; for (size_t i = 0; i < n; i++) sum += s[i];
  double mean = sum / n, ss = 0; for (size_t i = 0; i < n; i++) ss += (s[i] - mean) * (s[i] - mean);
  st.n = n; st.min = s[0]; st.max = s[n - 1]; st.mean = mean; st.p50 = quant(s, n, 0.5); st.p90 = quant(s, n, 0.9);
  st.stdev = n > 1 ? sqrt(ss / (n - 1)) : 0; st.cv = mean != 0 ? 100.0 * st.stdev / fabs(mean) : NAN;
  free(s);
  return st;
}
static NSMutableDictionary *statDict(const double *v, size_t n, int dec, BOOL samples) {
  Stat s = statOf(v, n);
  NSMutableDictionary *d = [@{@"n": @(n), @"min": jr(s.min, dec), @"p50": jr(s.p50, dec), @"mean": jr(s.mean, dec),
                              @"p90": jr(s.p90, dec), @"max": jr(s.max, dec), @"stdev": jr(s.stdev, dec), @"cv_pct": jr(s.cv, 2)} mutableCopy];
  if (samples) {
    NSMutableArray *a = [NSMutableArray arrayWithCapacity:n];
    for (size_t i = 0; i < n; i++) [a addObject:jr(v[i], dec)];
    d[@"samples"] = a;
  }
  return d;
}
static double medianOf(const double *v, size_t n) { return statOf(v, n).p50; }

// ------------------------------------------------------------------------------------------------ shaders
#define SRC(...) #__VA_ARGS__
static const char kShaderPre[] = "#include <metal_stdlib>\nusing namespace metal;\n";
static const char kShaderBody[] = SRC(
struct RowParams { uint rowElems; uint S; uint rows; uint slot; uint ctr; uint pad0; uint pad1; uint pad2; };

kernel void noop_k(device uint *o [[buffer(0)]], uint t [[thread_position_in_grid]]) { if (t == 0xFFFFFFFFu) o[0] = 1u; }

// x -> -x on the S logical fp16 scalars of each row, as an exact sign-bit flip (padding / dynamic weights untouched).
kernel void flip_rows(device ushort *buf [[buffer(0)]], constant RowParams &p [[buffer(1)]],
                      device atomic_uint *ctr [[buffer(3)]],
                      uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                      uint tgsz [[threads_per_threadgroup]]) {
  device ushort *r = buf + (ulong)row * (ulong)p.rowElems;
  for (uint s = tid; s < p.S; s += tgsz) r[s] = r[s] ^ (ushort)0x8000;
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0u) atomic_fetch_add_explicit(&ctr[p.ctr], 1u, memory_order_relaxed);
}

// Reads the S logical scalars of every row: position-weighted wrap-around checksum, non-finite count, rows seen.
kernel void read_checksum(device const ushort *buf [[buffer(0)]], constant RowParams &p [[buffer(1)]],
                          device atomic_uint *sink [[buffer(2)]], device atomic_uint *ctr [[buffer(3)]],
                          threadgroup uint *red [[threadgroup(0)]],
                          uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                          uint tgsz [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  device const ushort *r = buf + (ulong)row * (ulong)p.rowElems;
  uint cs = 0u, bad = 0u;
  for (uint s = tid; s < p.S; s += tgsz) {
    uint v = (uint)r[s];
    uint idx = row * p.S + s;
    cs += v * ((idx % 251u) + 1u);
    bad += ((v & 0x7C00u) == 0x7C00u) ? 1u : 0u;
  }
  cs = simd_sum(cs); bad = simd_sum(bad);
  if (lane == 0u) { red[sg * 2u] = cs; red[sg * 2u + 1u] = bad; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint a = 0u, b = 0u;
    for (uint i = 0u; i < nsg; i++) { a += red[i * 2u]; b += red[i * 2u + 1u]; }
    atomic_fetch_add_explicit(&sink[p.slot * 4u + 0u], a, memory_order_relaxed);
    atomic_fetch_add_explicit(&sink[p.slot * 4u + 1u], b, memory_order_relaxed);
    atomic_fetch_add_explicit(&sink[p.slot * 4u + 2u], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctr[p.ctr], 1u, memory_order_relaxed);
  }
}

// C[M x N] (fp32) = A[M x K] (fp16) * B[K x N] (fp16); 64x64 tile / threadgroup, 4 simdgroups, fp32 accumulation.
kernel void gemm_f16(device const half *A [[buffer(0)]], device const half *B [[buffer(1)]], device float *C [[buffer(2)]],
                     constant uint3 &mnk [[buffer(3)]], threadgroup half *shm [[threadgroup(0)]],
                     uint2 tgp [[threadgroup_position_in_grid]], uint sgi [[simdgroup_index_in_threadgroup]],
                     uint tid [[thread_index_in_threadgroup]]) {
  const uint N = mnk.y, K = mnk.z;
  threadgroup half *As = shm;
  threadgroup half *Bs = shm + 64 * 32;
  const uint row0 = tgp.y * 64u, col0 = tgp.x * 64u;
  const uint sgr = (sgi >> 1) * 32u, sgc = (sgi & 1u) * 32u;
  simdgroup_float8x8 acc[16];
  for (uint i = 0; i < 16; i++) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint k0 = 0; k0 < K; k0 += 32u) {
    {
      uint r = tid >> 1, c = (tid & 1u) * 16u;
      device const half4 *src = (device const half4 *)(A + (ulong)(row0 + r) * K + k0 + c);
      threadgroup half4 *dst = (threadgroup half4 *)(As + r * 32u + c);
      dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
    }
    {
      uint r = tid >> 2, c = (tid & 3u) * 16u;
      device const half4 *src = (device const half4 *)(B + (ulong)(k0 + r) * N + col0 + c);
      threadgroup half4 *dst = (threadgroup half4 *)(Bs + r * 64u + c);
      dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < 32u; kk += 8u) {
      simdgroup_half8x8 ma[4], mb[4];
      for (uint i = 0; i < 4; i++) simdgroup_load(ma[i], As + (sgr + i * 8u) * 32u + kk, 32);
      for (uint j = 0; j < 4; j++) simdgroup_load(mb[j], Bs + kk * 64u + sgc + j * 8u, 64);
      for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i * 4 + j], ma[i], mb[j], acc[i * 4 + j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < 4; i++)
    for (uint j = 0; j < 4; j++)
      simdgroup_store(acc[i * 4 + j], C + (ulong)(row0 + sgr + i * 8u) * N + col0 + sgc + j * 8u, N);
}

inline void acc8(uint u, half4 xa, half4 xb, thread float &aq, thread float &ax) {
  float4 fa = float4(xa), fb = float4(xb);
  aq += float(u & 15u) * fa.x + float((u >> 4) & 15u) * fa.y + float((u >> 8) & 15u) * fa.z + float((u >> 12) & 15u) * fa.w
      + float((u >> 16) & 15u) * fb.x + float((u >> 20) & 15u) * fb.y + float((u >> 24) & 15u) * fb.z + float((u >> 28) & 15u) * fb.w;
  ax += fa.x + fa.y + fa.z + fa.w + fb.x + fb.y + fb.z + fb.w;
}

struct Q4Params { uint R; uint K; uint E; uint pad; };
// y[t][row] = sum_k (scale_g * q + bias_g) * x[t][k]; 4-bit affine, group 64 (32 nibble bytes + half2{scale,bias}).
// Token t uses expert t % E (distinct weight blobs, so the pool streams from RAM like routed experts).
kernel void q4_matvec(device const uchar *qw [[buffer(0)]], device const half2 *sb [[buffer(1)]],
                      device const half *x [[buffer(2)]], device float *y [[buffer(3)]], constant Q4Params &p [[buffer(4)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sgi [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.x * 4u + sgi;
  if (row >= p.R) return;
  const uint t = tg.y, e = t % p.E, G = p.K / 64u;
  const ulong wrow = (ulong)e * p.R + row;
  float total = 0.0f;
  for (uint g = lane; g < G; g += 32u) {
    device const uint4 *q = (device const uint4 *)(qw + wrow * (p.K / 2u) + (ulong)g * 32u);
    uint4 q0 = q[0], q1 = q[1];
    half2 s_b = sb[wrow * G + g];
    device const half4 *xv = (device const half4 *)(x + (ulong)t * p.K + (ulong)g * 64u);
    float aq = 0.0f, ax = 0.0f;
    acc8(q0.x, xv[0], xv[1], aq, ax); acc8(q0.y, xv[2], xv[3], aq, ax);
    acc8(q0.z, xv[4], xv[5], aq, ax); acc8(q0.w, xv[6], xv[7], aq, ax);
    acc8(q1.x, xv[8], xv[9], aq, ax); acc8(q1.y, xv[10], xv[11], aq, ax);
    acc8(q1.z, xv[12], xv[13], aq, ax); acc8(q1.w, xv[14], xv[15], aq, ax);
    total += float(s_b.x) * aq + float(s_b.y) * ax;
  }
  total = simd_sum(total);
  if (lane == 0u) y[(ulong)t * p.R + row] = total;
}
);

typedef struct { uint32_t rowElems, S, rows, slot, ctr, pad0, pad1, pad2; } RowParams;
typedef struct { uint32_t R, K, E, pad; } Q4Params;

// ------------------------------------------------------------------------------------------------ objects
@interface MIContext : NSObject
@property (nonatomic, strong) id<MTLDevice> dev;
@property (nonatomic, strong) id<MTLCommandQueue> q, qw;
@property (nonatomic, strong) id<MTLLibrary> lib;
@property (nonatomic, strong) id<MTLComputePipelineState> psFlip, psRead, psNoop, psGemm, psQ4;
@end
@implementation MIContext
@end

@interface MISurf : NSObject
@property (nonatomic) IOSurfaceRef surf;
@property (nonatomic) uint8_t *base;
@property (nonatomic) size_t allocSize, mappedLen, regionBytes, rowBytes, rows, S;
@property (nonatomic, strong) id<MTLBuffer> buf;
@end
@implementation MISurf
- (void)dealloc { if (_surf) CFRelease(_surf); }
@end

@interface MIWorkload : NSObject
@property (nonatomic, copy) NSString *name;
@property (nonatomic, strong) id<MTLComputePipelineState> ps;
@property (nonatomic) NSUInteger tgMem, reps;
@property (nonatomic, copy) void (^encode)(id<MTLComputeCommandEncoder>);
@property (nonatomic) double flops, bytes;           // per dispatch
@property (nonatomic, copy) BOOL (^verify)(NSMutableDictionary *num, NSString **err);  // checks output vs CPU ref, stores golden
@property (nonatomic, copy) BOOL (^matchesGolden)(void);
@property (nonatomic, strong) NSDictionary *shape;
@end
@implementation MIWorkload
@end

// ------------------------------------------------------------------------------------------------ surfaces
static void surfRead(MISurf *s, void *dst, size_t off, size_t n) {
  IOSurfaceLock(s.surf, kIOSurfaceLockReadOnly, NULL);
  memcpy(dst, s.base + off, n);
  IOSurfaceUnlock(s.surf, kIOSurfaceLockReadOnly, NULL);
}

static MISurf *wrapSurface(id<MTLDevice> dev, IOSurfaceRef surf, size_t rows, size_t rowBytes, size_t S,
                           NSMutableDictionary *info, NSString **err, BOOL *unsupported) {
  *unsupported = NO;
  if (!surf) { *err = @"null IOSurface"; return nil; }
  if (rowBytes % 2 || rowBytes < 2 * S || !rows || !S) {
    *err = [NSString stringWithFormat:@"bad geometry rows=%zu rowBytes=%zu S=%zu", rows, rowBytes, S]; return nil;
  }
  MISurf *v = [MISurf new];
  CFRetain(surf); v.surf = surf;
  size_t page = (size_t)getpagesize();
  IOSurfaceLock(surf, kIOSurfaceLockReadOnly, NULL);
  void *base = IOSurfaceGetBaseAddress(surf);
  IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, NULL);
  size_t alloc = IOSurfaceGetAllocSize(surf);
  size_t logicalEnd = (rows - 1) * rowBytes + 2 * S;
  size_t mapped = alloc / page * page;
  info[@"surface_id"] = @(IOSurfaceGetID(surf));
  info[@"alloc_size"] = @(alloc); info[@"width"] = @(IOSurfaceGetWidth(surf)); info[@"height"] = @(IOSurfaceGetHeight(surf));
  info[@"bytes_per_row"] = @(IOSurfaceGetBytesPerRow(surf)); info[@"bytes_per_element"] = @(IOSurfaceGetBytesPerElement(surf));
  info[@"page_size"] = @(page); info[@"mapped_length"] = @(mapped); info[@"rows"] = @(rows); info[@"row_bytes"] = @(rowBytes);
  info[@"mode"] = @"buffer_no_copy"; info[@"texture_view"] = @"not used: ANE surfaces are 1-D byte surfaces, no row-pitch texture view exists";
  if (!base) { *err = @"IOSurfaceGetBaseAddress returned NULL"; *unsupported = YES; return nil; }
  info[@"base_page_aligned"] = @(((uintptr_t)base % page) == 0);
  if ((uintptr_t)base % page) { *err = @"IOSurface base address is not page aligned"; *unsupported = YES; return nil; }
  if (alloc < logicalEnd) { *err = [NSString stringWithFormat:@"surface %zu B smaller than logical extent %zu B", alloc, logicalEnd]; return nil; }
  if (mapped < logicalEnd || mapped > dev.maxBufferLength) { *err = @"mapped surface length unusable for MTLBuffer"; *unsupported = YES; return nil; }
  id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:base length:mapped options:MTLResourceStorageModeShared deallocator:nil];
  if (!b) { *err = @"newBufferWithBytesNoCopy rejected the IOSurface memory"; *unsupported = YES; return nil; }
  info[@"buffer_contents_equals_surface_base"] = @(b.contents == base);
  if (b.contents != base) { *err = @"MTLBuffer contents != IOSurface base (not an alias)"; return nil; }
  v.base = base; v.allocSize = alloc; v.mappedLen = mapped; v.rowBytes = rowBytes; v.rows = rows; v.S = S; v.buf = b;
  v.regionBytes = MIN(rows * rowBytes, alloc);
  return v;
}

// ------------------------------------------------------------------------------------------------ CPU verification helpers
typedef struct { double maxRel, maxAbs, rms; size_t n, exact, nonfinite; } CmpStat;
static void cmpLogical(const uint8_t *got, const uint8_t *ref, size_t rows, size_t rb, size_t S, BOOL negateRef, CmpStat *st) {
  double ss = 0; size_t n = rows * S;
  for (size_t r = 0; r < rows; r++) {
    const uint16_t *b = (const uint16_t *)(ref + r * rb);
    for (size_t s = 0; s < S; s++) { double v = h2f(b[s]); ss += v * v; }
  }
  double rms = sqrt(ss / (double)n), floorv = rms > 0 ? 0.01 * rms : 1e-30;
  st->rms = rms; st->n = n; st->exact = 0; st->nonfinite = 0; st->maxRel = 0; st->maxAbs = 0;
  for (size_t r = 0; r < rows; r++) {
    const uint16_t *a = (const uint16_t *)(got + r * rb), *b = (const uint16_t *)(ref + r * rb);
    for (size_t s = 0; s < S; s++) {
      float av = h2f(a[s]), bv = h2f(b[s]);
      if (negateRef) bv = -bv;
      if (!isfinite(av)) { st->nonfinite++; st->maxRel = INFINITY; continue; }
      double e = fabs((double)av - (double)bv), den = fmax(fabs((double)bv), floorv);
      if (e == 0) st->exact++;
      if (e > st->maxAbs) st->maxAbs = e;
      if (e / den > st->maxRel) st->maxRel = e / den;
    }
  }
}
static uint32_t cpuChecksum(const uint8_t *base, size_t rows, size_t rb, size_t S, uint32_t *nonfinite) {
  uint32_t cs = 0, bad = 0;
  for (size_t r = 0; r < rows; r++) {
    const uint16_t *p = (const uint16_t *)(base + r * rb);
    for (size_t s = 0; s < S; s++) {
      uint32_t v = p[s], idx = (uint32_t)(r * S + s);
      cs += v * ((idx % 251u) + 1u); bad += ((v & 0x7C00u) == 0x7C00u);
    }
  }
  *nonfinite = bad;
  return cs;
}

// ------------------------------------------------------------------------------------------------ GPU stages (handoff)
@interface HCtx : NSObject
@property (nonatomic, strong) MIContext *c;
@property (nonatomic, strong) MISurf *in, *out;
@property (nonatomic) RowParams pin, pout;
@property (nonatomic, strong) id<MTLBuffer> sink, ctr;
@property (nonatomic, strong) id<MTLSharedEvent> evt;
@property (nonatomic) uint64_t evBase;
@property (nonatomic) uint32_t ctrNext;
@end
@implementation HCtx
@end

typedef struct { uint64_t tBegin, tCommit, tEnd; double execUs; } StageT;

static void encodeStage(HCtx *h, id<MTLCommandBuffer> cb, id<MTLComputePipelineState> ps, id<MTLBuffer> buf, const RowParams *p,
                        BOOL isRead, NSUInteger groups) {
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:ps];
  [e setBuffer:buf offset:0 atIndex:0];
  [e setBytes:p length:sizeof(RowParams) atIndex:1];
  [e setBuffer:h.sink offset:0 atIndex:2];
  [e setBuffer:h.ctr offset:0 atIndex:3];
  if (isRead) [e setThreadgroupMemoryLength:64 atIndex:0];
  [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [e endEncoding];
}
static BOOL cbOK(id<MTLCommandBuffer> cb, NSString **err) {
  if (cb.status == MTLCommandBufferStatusCompleted && !cb.error) return YES;
  *err = [NSString stringWithFormat:@"GPU command buffer failed: %@", cb.error ? cb.error.localizedDescription : @"status != completed"];
  return NO;
}
// Cold stage: encode + commit + waitUntilCompleted, all on the critical path.
static BOOL gpuStage(HCtx *h, id<MTLComputePipelineState> ps, id<MTLBuffer> buf, const RowParams *p, BOOL isRead, NSUInteger groups,
                     StageT *t, NSString **err) {
  t->tBegin = now_ns();
  id<MTLCommandBuffer> cb = [h.c.q commandBuffer];
  encodeStage(h, cb, ps, buf, p, isRead, groups);
  [cb commit];
  t->tCommit = now_ns();
  [cb waitUntilCompleted];
  t->tEnd = now_ns();
  t->execUs = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
  return cbOK(cb, err);
}
static BOOL syncFloor(HCtx *h, double *us, NSString **err) {
  uint64_t t0 = now_ns();
  id<MTLCommandBuffer> cb = [h.c.q commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:h.c.psNoop];
  [e setBuffer:h.sink offset:0 atIndex:0];
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [e endEncoding];
  [cb commit]; [cb waitUntilCompleted];
  *us = (now_ns() - t0) / 1e3;
  return cbOK(cb, err);
}
static BOOL evalOnce(BOOL (^ev)(void), NSString **err) {
  @try { if (ev()) return YES; *err = @"evaluate() returned NO"; return NO; }
  @catch (NSException *x) { *err = [NSString stringWithFormat:@"evaluate() threw %@: %@", x.name, x.reason]; return NO; }
}

typedef struct { double total, write, wEnc, wWait, eval, read, rEnc, rWait, wExec, rExec; } Trip;

// Cold trip: GPU write (commit+wait) -> ANE evaluate() -> GPU read (commit+wait).
static BOOL tripCold(HCtx *h, BOOL (^ev)(void), uint32_t slot, Trip *tr, NSString **err) {
  RowParams pi = h.pin, po = h.pout; pi.ctr = 0; po.ctr = 1; po.slot = slot;
  StageT w, r;
  if (!gpuStage(h, h.c.psFlip, h.in.buf, &pi, NO, h.in.rows, &w, err)) return NO;
  uint64_t e0 = now_ns();
  if (!evalOnce(ev, err)) return NO;
  uint64_t e1 = now_ns();
  if (!gpuStage(h, h.c.psRead, h.out.buf, &po, YES, h.out.rows, &r, err)) return NO;
  tr->total = (r.tEnd - w.tBegin) / 1e3; tr->write = (w.tEnd - w.tBegin) / 1e3; tr->wEnc = (w.tCommit - w.tBegin) / 1e3;
  tr->wWait = (w.tEnd - w.tCommit) / 1e3; tr->eval = (e1 - e0) / 1e3; tr->read = (r.tEnd - r.tBegin) / 1e3;
  tr->rEnc = (r.tCommit - r.tBegin) / 1e3; tr->rWait = (r.tEnd - r.tCommit) / 1e3; tr->wExec = w.execUs; tr->rExec = r.execUs;
  return YES;
}

static BOOL spinCtr(const uint32_t *p, uint32_t want, uint64_t deadline) {
  uint32_t n = 0;
  while (__atomic_load_n(p, __ATOMIC_ACQUIRE) < want) if ((++n & 0x3FF) == 0 && now_ns() > deadline) return NO;
  return YES;
}
static const uint64_t kArmSettleNs = 150000;   // untimed: both command buffers are committed and parked on the event this long before the trip starts
static const uint64_t kArmTimeoutNs = 2000000000ull;

// Armed trip: the write and read command buffers are committed (untimed) and parked on an MTLSharedEvent before the trip starts.
// Timed: CPU releases the event -> GPU flip kernel bumps a per-row-group counter in shared memory -> CPU polls it -> ANE evaluate()
// -> CPU releases the event for the read kernel -> its counter is polled. No encode, commit or waitUntilCompleted inside the timed span.
static BOOL tripArmed(HCtx *h, BOOL (^ev)(void), uint32_t slot, Trip *tr, NSString **err) {
  MIContext *c = h.c;
  uint32_t cw = h.ctrNext++, cr = h.ctrNext++;
  uint64_t b = h.evBase; h.evBase += 2;
  RowParams pi = h.pin, po = h.pout; pi.ctr = cw; po.ctr = cr; po.slot = slot;
  id<MTLCommandBuffer> cbW = [c.q commandBuffer];
  [cbW encodeWaitForEvent:h.evt value:b + 1];
  encodeStage(h, cbW, c.psFlip, h.in.buf, &pi, NO, h.in.rows);
  id<MTLCommandBuffer> cbR = [c.q commandBuffer];
  [cbR encodeWaitForEvent:h.evt value:b + 2];
  encodeStage(h, cbR, c.psRead, h.out.buf, &po, YES, h.out.rows);
  [cbW commit]; [cbR commit];
  const uint32_t *cp = (const uint32_t *)h.ctr.contents;
  spinUntil(now_ns() + kArmSettleNs);
  uint64_t dl = now_ns() + kArmTimeoutNs;
  uint64_t t0 = now_ns();
  h.evt.signaledValue = b + 1;
  BOOL ok = spinCtr(cp + cw, (uint32_t)h.in.rows, dl);
  uint64_t tW = now_ns(), e0 = 0, e1 = 0, tR = 0;
  NSString *e2 = nil;
  if (!ok) e2 = @"armed write hop: GPU flip kernel did not complete within 2 s of the event release";
  if (ok) { e0 = now_ns(); ok = evalOnce(ev, &e2); e1 = now_ns(); }
  if (ok) {
    h.evt.signaledValue = b + 2;
    ok = spinCtr(cp + cr, (uint32_t)h.out.rows, dl);
    tR = now_ns();
    if (!ok) e2 = @"armed read hop: GPU read kernel did not complete within 2 s of the event release";
  }
  if (!ok) h.evt.signaledValue = b + 0x1000000ull;   // release anything still parked
  [cbW waitUntilCompleted]; [cbR waitUntilCompleted];
  if (!ok) { *err = e2; return NO; }
  if (!cbOK(cbW, err) || !cbOK(cbR, err)) return NO;
  tr->total = (tR - t0) / 1e3; tr->write = (tW - t0) / 1e3; tr->wEnc = 0; tr->wWait = tr->write;
  tr->eval = (e1 - e0) / 1e3; tr->read = (tR - e1) / 1e3; tr->rEnc = 0; tr->rWait = tr->read;
  tr->wExec = (cbW.GPUEndTime - cbW.GPUStartTime) * 1e6; tr->rExec = (cbR.GPUEndTime - cbR.GPUStartTime) * 1e6;
  return YES;
}

// ------------------------------------------------------------------------------------------------ handoff
static NSDictionary *u32Check(id<MTLBuffer> sink, size_t slot, uint32_t wantCs, uint32_t wantBad, uint32_t wantRows, BOOL *ok) {
  const uint32_t *w = (const uint32_t *)sink.contents + slot * 4;
  *ok = (w[0] == wantCs && w[1] == wantBad && w[2] == wantRows);
  return @{@"gpu_checksum": @(w[0]), @"cpu_checksum": @(wantCs), @"gpu_nonfinite": @(w[1]), @"cpu_nonfinite": @(wantBad),
           @"gpu_rows_seen": @(w[2]), @"rows_expected": @(wantRows)};
}

enum { S_TOT, S_WR, S_WENC, S_WWAIT, S_EVAL, S_RD, S_RENC, S_RWAIT, S_WX, S_RX, S_EO, S_SYNC, S_PAIR, S_GAP, S_COUNT };
typedef struct { const uint8_t *outPos, *outNeg, *in0; uint8_t *scratch; size_t stride; NSUInteger inC, outC, S; } HRef;
static const size_t kWarmTrips = 8, kMaxTrips = 4096;

// Restores the full input surface to in0 if anything left it modified (error paths). GPU flip first, CPU copy of logical scalars last.
static BOOL ensureRestored(HCtx *h, const HRef *ref, NSMutableDictionary *V, NSString *tag) {
  MISurf *in = h.in;
  surfRead(in, ref->scratch, 0, in.regionBytes);
  if (memcmp(ref->scratch, ref->in0, in.regionBytes) == 0) return YES;
  NSString *e = nil; StageT st; RowParams pi = h.pin; pi.ctr = 0;
  NSString *method = @"gpu_flip";
  BOOL g = gpuStage(h, h.c.psFlip, in.buf, &pi, NO, in.rows, &st, &e);
  surfRead(in, ref->scratch, 0, in.regionBytes);
  BOOL ok = g && memcmp(ref->scratch, ref->in0, in.regionBytes) == 0;
  if (!ok) {
    method = @"cpu_copy_of_logical_scalars_error_path";
    IOSurfaceLock(in.surf, 0, NULL);
    for (size_t r = 0; r < in.rows; r++) memcpy(in.base + r * in.rowBytes, ref->in0 + r * in.rowBytes, 2 * in.S);
    IOSurfaceUnlock(in.surf, 0, NULL);
    surfRead(in, ref->scratch, 0, in.regionBytes);
    ok = memcmp(ref->scratch, ref->in0, in.regionBytes) == 0;
  }
  V[tag] = @{@"input_was_left_modified": @YES, @"restore_method": method, @"restored_bit_exact": @(ok)};
  return ok;
}

// One timed strategy. State alternates +x/-x each trip (even total restores); no CPU tensor access inside a timed span.
static BOOL timedLoop(HCtx *h, BOOL armed, BOOL (^ev)(void), size_t N, size_t sinkBase, const HRef *ref, BOOL full, NSMutableDictionary *D) {
  MISurf *out = h.out;
  NSString *e2 = nil; BOOL fail = NO;
  const size_t WARM = kWarmTrips;
  double *A = calloc((size_t)S_COUNT * N, 8);
#define SER(k) (A + (size_t)(k) * N)
  size_t verN = 0, csBad = 0, relBad = 0, nfBad = 0, rowBad = 0; double maxRel = 0;
  uint64_t t0wall = now_ns();
  for (size_t k = 0; k < WARM + N && !fail; k++) @autoreleasepool {
    BOOL meas = k >= WARM; size_t i = meas ? k - WARM : 0;
    uint32_t slot = (uint32_t)(sinkBase + k);
    Trip tr; uint64_t eo0 = 0, eo1 = 0; double sy = 0;
    if (meas && !(i & 1)) { eo0 = now_ns(); fail = !evalOnce(ev, &e2); eo1 = now_ns(); }
    if (!fail) fail = armed ? !tripArmed(h, ev, slot, &tr, &e2) : !tripCold(h, ev, slot, &tr, &e2);
    if (!fail && meas && (i & 1)) { eo0 = now_ns(); fail = !evalOnce(ev, &e2); eo1 = now_ns(); }
    if (!fail && meas && !armed) fail = !syncFloor(h, &sy, &e2);
    if (fail) break;
    // untimed per-trip checks of what the GPU read
    const uint32_t *w = (const uint32_t *)h.sink.contents + (size_t)slot * 4;
    nfBad += (w[1] != 0); rowBad += (w[2] != ref->outC);
    if (k < 16 || k % ref->stride == 0) {
      surfRead(out, ref->scratch, 0, out.regionBytes);
      uint32_t nf, ck = cpuChecksum(ref->scratch, ref->outC, out.rowBytes, ref->S, &nf);
      CmpStat cs; cmpLogical(ref->scratch, (k & 1) ? ref->outPos : ref->outNeg, ref->outC, out.rowBytes, ref->S, NO, &cs);
      verN++; csBad += (w[0] != ck || w[1] != nf); relBad += !(cs.maxRel <= kTolHandoff); maxRel = fmax(maxRel, cs.maxRel);
    }
    if (!meas) continue;
    SER(S_TOT)[i] = tr.total; SER(S_WR)[i] = tr.write; SER(S_WENC)[i] = tr.wEnc; SER(S_WWAIT)[i] = tr.wWait; SER(S_EVAL)[i] = tr.eval;
    SER(S_RD)[i] = tr.read; SER(S_RENC)[i] = tr.rEnc; SER(S_RWAIT)[i] = tr.rWait; SER(S_WX)[i] = tr.wExec; SER(S_RX)[i] = tr.rExec;
    SER(S_EO)[i] = (eo1 - eo0) / 1e3; SER(S_SYNC)[i] = sy; SER(S_PAIR)[i] = tr.total - tr.eval;
    SER(S_GAP)[i] = tr.total - (tr.write + tr.eval + tr.read);
  }
  double loopMs = (now_ns() - t0wall) / 1e6;
  NSMutableDictionary *V = [NSMutableDictionary dictionary]; D[@"verification"] = V;
  BOOL restored = ensureRestored(h, ref, V, @"input_restore");
  V[@"input_bit_identical_after_loop"] = @(restored);
  V[@"trips_verified_on_cpu"] = @(verN); V[@"verify_stride"] = @(ref->stride);
  V[@"gpu_vs_cpu_checksum_mismatches"] = @(csBad); V[@"ane_output_relation_failures"] = @(relBad);
  V[@"gpu_nonfinite_trips"] = @(nfBad); V[@"gpu_row_count_mismatches"] = @(rowBad);
  V[@"max_rel_err"] = jr(maxRel, 8);
  V[@"relation"] = @"after trip k the output surface must equal the golden output of the flipped (k even: -x) or restored (k odd: +x) input within tolerance, and the GPU read checksum must equal the CPU checksum of the same surface bytes";
  BOOL pass = NO;
  if (fail) D[@"error"] = e2;
  else if (csBad || relBad || nfBad || rowBad) D[@"error"] = [NSString stringWithFormat:@"timed trips: %zu checksum, %zu output-relation, %zu non-finite, %zu row-count failures", csBad, relBad, nfBad, rowBad];
  else if (!restored) D[@"error"] = @"input surface could not be restored bit-exactly";
  else {
    D[@"iterations"] = @(N); D[@"warmup_trips"] = @(WARM); D[@"loop_wall_ms"] = jr(loopMs, 2);
    double pt = medianOf(SER(S_PAIR), N), e2e = medianOf(SER(S_TOT), N), eo = medianOf(SER(S_EO), N);
    D[@"paired_transport_us"] = jr(pt, 2); D[@"end_to_end_us"] = jr(e2e, 2); D[@"eval_only_us"] = jr(eo, 2);
    D[@"max_rel_err"] = jr(maxRel, 8);
    NSMutableDictionary *T = [NSMutableDictionary dictionary]; D[@"timing_us"] = T;
    T[@"handoff_total"] = statDict(SER(S_TOT), N, 2, full); T[@"ane_eval_in_handoff"] = statDict(SER(S_EVAL), N, 2, full);
    T[@"eval_only"] = statDict(SER(S_EO), N, 2, full); T[@"paired_transport"] = statDict(SER(S_PAIR), N, 2, full);
    T[@"gpu_write_hop"] = statDict(SER(S_WR), N, 2, NO); T[@"gpu_read_hop"] = statDict(SER(S_RD), N, 2, NO);
    T[@"host_gap_between_stages"] = statDict(SER(S_GAP), N, 2, NO);
    T[@"gpu_write_cb_span"] = statDict(SER(S_WX), N, 2, NO); T[@"gpu_read_cb_span"] = statDict(SER(S_RX), N, 2, NO);
    if (!armed) {
      T[@"gpu_write_encode_commit"] = statDict(SER(S_WENC), N, 2, NO); T[@"gpu_write_wait"] = statDict(SER(S_WWAIT), N, 2, NO);
      T[@"gpu_read_encode_commit"] = statDict(SER(S_RENC), N, 2, NO); T[@"gpu_read_wait"] = statDict(SER(S_RWAIT), N, 2, NO);
      T[@"gpu_sync_floor"] = statDict(SER(S_SYNC), N, 2, NO);
    }
    D[@"derived"] = @{
      @"handoff_total_over_eval_only": jr(e2e / eo, 4),
      @"median_total_minus_median_eval_only_us": jr(e2e - eo, 2),
      @"median_total_minus_median_eval_only_note": @"difference of two independently measured medians, shown only for comparison; paired_transport_us is the per-trip pairing",
      @"gpu_write_plus_read_hop_median_us": jr(medianOf(SER(S_WR), N) + medianOf(SER(S_RD), N), 2)};
    pass = YES;
  }
#undef SER
  free(A);
  D[@"status"] = pass ? @"pass" : @"failed";
  return pass;
}

static BOOL doHandoff(MIContext *c, MISurf *in, MISurf *out, NSUInteger inC, NSUInteger outC, NSUInteger S, BOOL (^ev)(void),
                      const Cfg *cfg, NSMutableDictionary *H, BOOL *evalOK) {
  NSMutableDictionary *V = [NSMutableDictionary dictionary]; H[@"verification"] = V;
  NSString *err = nil;
  *evalOK = NO;
  const size_t inRB = in.rowBytes, outRB = out.rowBytes;
  uint8_t *in0 = malloc(in.regionBytes), *in1 = malloc(in.regionBytes), *outP = malloc(out.regionBytes), *outN = malloc(out.regionBytes), *outP2 = malloc(out.regionBytes);
  const size_t maxSlots = 16 + 2 * (kWarmTrips + kMaxTrips) + 64;
  HCtx *h = [HCtx new];
  h.c = c; h.in = in; h.out = out;
  RowParams pin = {(uint32_t)(inRB / 2), (uint32_t)S, (uint32_t)inC, 0, 0, 0, 0, 0}, pout = {(uint32_t)(outRB / 2), (uint32_t)S, (uint32_t)outC, 0, 0, 0, 0, 0};
  h.pin = pin; h.pout = pout;
  h.sink = [c.dev newBufferWithLength:maxSlots * 16 options:MTLResourceStorageModeShared];
  const size_t ctrWords = 4 + 2 * (2 * (kWarmTrips + kMaxTrips) + 64);
  h.ctr = [c.dev newBufferWithLength:ctrWords * 4 options:MTLResourceStorageModeShared];
  h.evt = [c.dev newSharedEvent]; h.evBase = 0; h.ctrNext = 2;
  memset(h.sink.contents, 0, maxSlots * 16); memset(h.ctr.contents, 0, ctrWords * 4);
  id<MTLBuffer> sink = h.sink;
  BOOL pass = NO; BOOL stop = NO;
  HRef ref = {outP2, outN, in0, in1, 1, inC, outC, S};
  H[@"transform"] = @"in-place exact sign-bit flip (x -> -x) of the S logical fp16 scalars of every input row, done by a Metal kernel on the ANE input surface memory";
  do {
    surfRead(in, in0, 0, in.regionBytes);
    for (int i = 0; i < 3 && !stop; i++) if (!evalOnce(ev, &err)) stop = YES;
    if (stop) { H[@"error"] = [NSString stringWithFormat:@"baseline %@", err]; break; }
    *evalOK = YES;
    surfRead(out, outP, 0, out.regionBytes);
    uint32_t nfP, ckP = cpuChecksum(outP, outC, outRB, S, &nfP);
    { CmpStat z; cmpLogical(outP, outP, outC, outRB, S, NO, &z); V[@"ane_output_rms"] = jr(z.rms, 6);
      if (!(z.rms > 0) || nfP) { H[@"error"] = z.rms > 0 ? @"ANE output has non-finite values" : @"ANE output is all zero: sign-flip validation would be vacuous"; break; } }

    // 1. GPU writes the negated activations in place; CPU checks every byte of the input surface.
    StageT st;
    if (!gpuStage(h, c.psFlip, in.buf, &pin, NO, inC, &st, &err)) { H[@"error"] = err; break; }
    surfRead(in, in1, 0, in.regionBytes);
    size_t flipBad = 0, untouchedBad = 0;
    for (size_t r = 0; r < inC; r++) {
      size_t off = r * inRB, lim = MIN(inRB, in.regionBytes - off);
      const uint16_t *a = (const uint16_t *)(in0 + off), *b = (const uint16_t *)(in1 + off);
      for (size_t s = 0; s < S; s++) flipBad += (b[s] != (uint16_t)(a[s] ^ 0x8000));
      if (lim > 2 * S) untouchedBad += memcmp(in0 + off + 2 * S, in1 + off + 2 * S, lim - 2 * S) != 0;
    }
    V[@"input_flip_mismatched_scalars"] = @(flipBad); V[@"input_rows_with_modified_nonlogical_bytes"] = @(untouchedBad);
    if (flipBad || untouchedBad) { H[@"error"] = @"GPU write did not produce exactly the negated logical scalars (alias or touch-only violation)"; break; }

    // 2. ANE consumes the GPU-written input; out(-x) must equal -out(x).
    if (!evalOnce(ev, &err)) { H[@"error"] = err; break; }
    surfRead(out, outN, 0, out.regionBytes);
    CmpStat cs; cmpLogical(outN, outP, outC, outRB, S, YES, &cs);
    V[@"negation_relation"] = @{@"check": @"ANE(-x) vs -ANE(x), linear op without bias", @"max_rel_err": jr(cs.maxRel, 8), @"max_abs_err": jr(cs.maxAbs, 8),
                                @"rms_ref": jr(cs.rms, 6), @"elements": @(cs.n), @"bit_exact_fraction": jr((double)cs.exact / cs.n, 6),
                                @"nonfinite": @(cs.nonfinite), @"tolerance": jr(kTolHandoff, 6), @"floor": @"0.01*rms"};
    V[@"max_rel_err"] = jr(cs.maxRel, 8);
    if (!(cs.maxRel <= kTolHandoff) || cs.nonfinite) { H[@"error"] = @"ANE output for the GPU-negated input does not equal the negated output"; break; }

    // 3. GPU reads the ANE output in place; its checksum must equal the CPU checksum of the same bytes.
    uint32_t nfN, ckN = cpuChecksum(outN, outC, outRB, S, &nfN);
    BOOL okR;
    pout.slot = 0; pout.ctr = 1;
    if (!gpuStage(h, c.psRead, out.buf, &pout, YES, outC, &st, &err)) { H[@"error"] = err; break; }
    V[@"gpu_read_negated_output"] = u32Check(sink, 0, ckN, nfN, (uint32_t)outC, &okR);
    if (!okR) { H[@"error"] = @"GPU read of the ANE output disagrees with CPU read of the same IOSurface bytes"; break; }

    // 4. Restore the input; it must be bit-identical to the original full surface.
    if (!gpuStage(h, c.psFlip, in.buf, &pin, NO, inC, &st, &err)) { H[@"error"] = err; break; }
    surfRead(in, in1, 0, in.regionBytes);
    BOOL restored = memcmp(in0, in1, in.regionBytes) == 0;
    V[@"input_restored_bit_exact"] = @(restored);
    if (!restored) { H[@"error"] = @"input surface not bit-identical after restoring flip"; break; }
    if (!evalOnce(ev, &err)) { H[@"error"] = err; break; }
    surfRead(out, outP2, 0, out.regionBytes);
    CmpStat cd; cmpLogical(outP2, outP, outC, outRB, S, NO, &cd);
    V[@"repeat_eval_after_restore"] = @{@"max_rel_err": jr(cd.maxRel, 8), @"bit_exact_fraction": jr((double)cd.exact / cd.n, 6)};
    if (!(cd.maxRel <= kTolHandoff)) { H[@"error"] = @"ANE output changed after restoring the input"; break; }
    uint32_t nfP2, ckP2 = cpuChecksum(outP2, outC, outRB, S, &nfP2);
    pout.slot = 1;
    if (!gpuStage(h, c.psRead, out.buf, &pout, YES, outC, &st, &err)) { H[@"error"] = err; break; }
    V[@"gpu_read_restored_output"] = u32Check(sink, 1, ckP2, nfP2, (uint32_t)outC, &okR);
    if (!okR) { H[@"error"] = @"GPU read of restored ANE output disagrees with CPU"; break; }
    (void)ckP;

    // 5. Timed trips: pick N from a few cold pilot trips, then run both strategies.
    Trip tr; NSString *e2 = nil; BOOL fail = NO;
    size_t N = 0;
    for (size_t i = 0; i < kWarmTrips && !fail; i++) fail = !tripCold(h, ev, 2, &tr, &e2);
    if (fail) { H[@"error"] = e2; break; }
    if (cfg->handoffIters > 0) N = (size_t)cfg->handoffIters;
    else {
      double tt[8];
      for (size_t i = 0; i < 8 && !fail; i++) { fail = !tripCold(h, ev, 2, &tr, &e2); tt[i] = tr.total; }
      if (fail) { H[@"error"] = e2; break; }
      N = (size_t)(cfg->handoffBudgetMs * 1e3 / fmax(medianOf(tt, 8), 50.0));
    }
    N = MIN(MAX(N, 100), 1000);
    if (cfg->handoffIters > 0) N = MIN(MAX((size_t)cfg->handoffIters, 2), kMaxTrips);
    N &= ~(size_t)1;
    ref.stride = MAX((size_t)1, ((size_t)outC * S + 262143) / 262144);
    size_t slotsPerLoop = kWarmTrips + N + 8;
    NSMutableDictionary *Dc = [NSMutableDictionary dictionary], *Da = [NSMutableDictionary dictionary];
    H[@"cold"] = Dc; H[@"armed"] = Da;
    Dc[@"mechanism"] = @"per hop: encode + commit + waitUntilCompleted of a one-kernel command buffer, on the critical path";
    Da[@"mechanism"] = @"per trip: write and read command buffers committed untimed and parked on an MTLSharedEvent; timed span = CPU event release, GPU kernel, CPU poll of a shared-memory counter, ANE evaluate(), event release, GPU kernel, counter poll; no encode/commit/waitUntilCompleted inside";
    Da[@"arm_settle_us"] = jr(kArmSettleNs / 1e3, 0);
    Da[@"completion_detection"] = @"CPU polls a per-trip atomic counter the kernels bump after their threadgroup barrier(mem_device); command buffers are completed (untimed) after the trip and per-trip data checks run on the CPU";
    BOOL okC = timedLoop(h, NO, ev, N, 16, &ref, cfg->rawFull, Dc);
    BOOL okA = timedLoop(h, YES, ev, N, 16 + slotsPerLoop, &ref, cfg->rawFull, Da);
    NSDictionary *prim = okA ? Da : (okC ? Dc : nil);
    H[@"strategy"] = okA ? @"armed" : (okC ? @"cold" : [NSNull null]);
    H[@"strategy_note"] = @"headline numbers come from 'strategy'; both strategies are always measured and reported; a failed strategy is never replaced by the other one";
    if (prim) { H[@"paired_transport_us"] = prim[@"paired_transport_us"]; H[@"end_to_end_us"] = prim[@"end_to_end_us"]; H[@"eval_only_us"] = prim[@"eval_only_us"]; H[@"iterations"] = @(N); }
    if (okC) { H[@"paired_transport_cold_us"] = Dc[@"paired_transport_us"]; H[@"end_to_end_cold_us"] = Dc[@"end_to_end_us"]; }
    if (okA) { H[@"paired_transport_armed_us"] = Da[@"paired_transport_us"]; H[@"end_to_end_armed_us"] = Da[@"end_to_end_us"]; }
    H[@"bytes"] = @{@"input_logical_bytes_written_by_gpu": @(inC * S * 2), @"output_logical_bytes_read_by_gpu": @(outC * S * 2),
                    @"cpu_tensor_bytes_touched_in_timed_path": @0, @"copied_bytes_between_accelerators": @0};
    if (!okC || !okA) {
      NSMutableArray *parts = [NSMutableArray array];
      if (!okC) [parts addObject:[NSString stringWithFormat:@"cold: %@", Dc[@"error"] ?: @"failed"]];
      if (!okA) [parts addObject:[NSString stringWithFormat:@"armed: %@", Da[@"error"] ?: @"failed"]];
      H[@"error"] = [parts componentsJoinedByString:@"; "];
      break;
    }
    pass = YES;
  } while (0);
  { HRef r2 = ref; NSMutableDictionary *V2 = [NSMutableDictionary dictionary];
    BOOL ok = ensureRestored(h, &r2, V2, @"final_restore");
    if (V2.count) V[@"final_restore"] = V2[@"final_restore"];
    V[@"input_bit_identical_on_return"] = @(ok);
    if (!ok) { pass = NO; H[@"error"] = H[@"error"] ?: @"input surface not restored"; } }
  free(in0); free(in1); free(outP); free(outN); free(outP2);
  if (!pass && !H[@"error"]) H[@"error"] = @"handoff failed";
  H[@"status"] = pass ? @"pass" : @"failed";
  return pass;
}

// ------------------------------------------------------------------------------------------------ workloads
static id<MTLComputePipelineState> mkPS(MIContext *c, NSString *name, NSString **err) {
  NSError *e = nil;
  id<MTLFunction> f = [c.lib newFunctionWithName:name];
  if (!f) { *err = [NSString stringWithFormat:@"missing kernel %@", name]; return nil; }
  id<MTLComputePipelineState> ps = [c.dev newComputePipelineStateWithFunction:f error:&e];
  if (!ps) *err = [NSString stringWithFormat:@"pipeline %@: %@", name, e.localizedDescription];
  return ps;
}

static MIWorkload *makeGemm(MIContext *c, NSUInteger tokens, NSString **err) {
  const NSUInteger M = tokens, Mp = (M + 63) / 64 * 64, K = 2048, N = 4096;
  id<MTLBuffer> A = [c.dev newBufferWithLength:Mp * K * 2 options:MTLResourceStorageModeShared];
  id<MTLBuffer> B = [c.dev newBufferWithLength:K * N * 2 options:MTLResourceStorageModeShared];
  id<MTLBuffer> C = [c.dev newBufferWithLength:Mp * N * 4 options:MTLResourceStorageModeShared];
  if (!A || !B || !C) { *err = @"gemm buffer allocation failed"; return nil; }
  uint64_t seed = kSeed ^ 0x6e6d;
  uint16_t *a = A.contents, *b = B.contents;
  memset(a, 0, Mp * K * 2);
  for (size_t i = 0; i < M * K; i++) a[i] = f2h(urand(&seed));
  for (size_t i = 0; i < K * N; i++) b[i] = f2h(urand(&seed));
  memset(C.contents, 0, Mp * N * 4);
  MIWorkload *w = [MIWorkload new];
  w.name = @"gemm"; w.ps = c.psGemm; w.tgMem = 64 * 32 * 2 * 2; w.reps = 1;
  w.flops = 2.0 * M * K * N; w.bytes = (double)(M * K * 2 + K * N * 2 + M * N * 4);
  w.shape = @{@"kind": @"dense fp16 GEMM, fp32 accumulate and fp32 C, simdgroup_matrix 64x64 tiles", @"m_tokens": @(M), @"m_padded": @(Mp), @"k": @(K), @"n": @(N),
              @"flops_per_dispatch": @(w.flops), @"logical_bytes_per_dispatch": @(w.bytes), @"padding_note": @"rows beyond m_tokens are zero and computed but not counted in flops"};
  struct { uint32_t m, n, k, pad; } mnk = {(uint32_t)Mp, (uint32_t)N, (uint32_t)K, 0};
  w.encode = ^(id<MTLComputeCommandEncoder> e) {
    [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:B offset:0 atIndex:1]; [e setBuffer:C offset:0 atIndex:2];
    [e setBytes:&mnk length:sizeof mnk atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(N / 64, Mp / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  };
  __block NSData *golden = nil;
  w.verify = ^BOOL(NSMutableDictionary *num, NSString **verr) {
    float *Af = malloc(M * K * 4), *Bf = malloc(K * N * 4), *Cr = malloc(M * N * 4);
    for (size_t i = 0; i < M * K; i++) Af[i] = h2f(a[i]);
    for (size_t i = 0; i < K * N; i++) Bf[i] = h2f(b[i]);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)M, (int)N, (int)K, 1.0f, Af, (int)K, Bf, (int)N, 0.0f, Cr, (int)N);
    const float *g = C.contents;
    double ss = 0; for (size_t i = 0; i < M * N; i++) ss += (double)Cr[i] * Cr[i];
    double rms = sqrt(ss / (M * N)), fl = 0.01 * rms, maxRel = 0, maxAbs = 0; size_t bad = 0;
    for (size_t i = 0; i < M * N; i++) {
      if (!isfinite(g[i])) { bad++; continue; }
      double e = fabs((double)g[i] - Cr[i]); maxAbs = fmax(maxAbs, e); maxRel = fmax(maxRel, e / fmax(fabs((double)Cr[i]), fl));
    }
    free(Af); free(Bf); free(Cr);
    num[@"reference"] = @"CPU Accelerate cblas_sgemm on the same fp16 inputs widened to fp32";
    num[@"max_rel_err"] = jr(maxRel, 8); num[@"max_abs_err"] = jr(maxAbs, 8); num[@"rms_ref"] = jr(rms, 6); num[@"elements_checked"] = @(M * N);
    num[@"nonfinite"] = @(bad); num[@"tolerance"] = jr(kTolGemm, 6); num[@"rel_floor"] = @"0.01*rms";
    if (bad || !(maxRel <= kTolGemm)) { *verr = [NSString stringWithFormat:@"gemm numerics: max_rel_err %.3g (tol %.1g), %zu non-finite", maxRel, kTolGemm, bad]; return NO; }
    golden = [NSData dataWithBytes:C.contents length:Mp * N * 4];
    return YES;
  };
  w.matchesGolden = ^BOOL { return golden && memcmp(C.contents, golden.bytes, golden.length) == 0; };
  return w;
}

static MIWorkload *makeQ4(MIContext *c, NSUInteger tokens, NSString **err) {
  const NSUInteger R = 1024, K = 2048, E = 128, G = K / 64, T = tokens;
  const size_t qBytes = (size_t)E * R * (K / 2), sbCount = (size_t)E * R * G;
  id<MTLBuffer> Q = [c.dev newBufferWithLength:qBytes options:MTLResourceStorageModeShared];
  id<MTLBuffer> SB = [c.dev newBufferWithLength:sbCount * 4 options:MTLResourceStorageModeShared];
  id<MTLBuffer> X = [c.dev newBufferWithLength:T * K * 2 options:MTLResourceStorageModeShared];
  id<MTLBuffer> Y = [c.dev newBufferWithLength:T * R * 4 options:MTLResourceStorageModeShared];
  if (!Q || !SB || !X || !Y) { *err = @"q4 buffer allocation failed"; return nil; }
  uint64_t seed = kSeed ^ 0x9a4;
  uint64_t *qq = Q.contents; for (size_t i = 0; i < qBytes / 8; i++) qq[i] = sm64(&seed);
  uint16_t *sb = SB.contents;
  for (size_t i = 0; i < sbCount; i++) {
    float s = 0.004f + 0.012f * (urand(&seed) * 0.5f + 0.5f), bia = -8.0f * s + 0.2f * s * urand(&seed);
    sb[2 * i] = f2h(s); sb[2 * i + 1] = f2h(bia);
  }
  uint16_t *x = X.contents; for (size_t i = 0; i < T * K; i++) x[i] = f2h(urand(&seed));
  memset(Y.contents, 0, T * R * 4);
  MIWorkload *w = [MIWorkload new];
  w.name = @"q4_matvec"; w.ps = c.psQ4; w.tgMem = 0; w.reps = 1;
  w.flops = 2.0 * T * R * K;
  w.bytes = (double)T * (R * (K / 2.0 + G * 4.0) + K * 2.0 + R * 4.0);
  w.shape = @{@"kind": @"Q4 affine (group 64, fp16 scale+bias) batched matvec, one matvec per token against a pool of distinct expert blobs",
              @"tokens": @(T), @"rows": @(R), @"k": @(K), @"expert_pool": @(E), @"pool_bytes": @(qBytes + sbCount * 4),
              @"expert_matrix_bytes": @(R * (K / 2 + G * 4)), @"token_to_expert": @"t % expert_pool", @"flops_per_dispatch": @(w.flops),
              @"logical_bytes_per_dispatch": @(w.bytes), @"bytes_note": @"logical bytes assume no cache reuse (weights per token + x + y)"};
  Q4Params qp = {(uint32_t)R, (uint32_t)K, (uint32_t)E, 0};
  w.encode = ^(id<MTLComputeCommandEncoder> e) {
    [e setBuffer:Q offset:0 atIndex:0]; [e setBuffer:SB offset:0 atIndex:1]; [e setBuffer:X offset:0 atIndex:2]; [e setBuffer:Y offset:0 atIndex:3];
    [e setBytes:&qp length:sizeof qp atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(R / 4, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  };
  __block NSData *golden = nil;
  w.verify = ^BOOL(NSMutableDictionary *num, NSString **verr) {
    float *Yr = malloc(T * R * 4);
    const uint8_t *qb = Q.contents;
    dispatch_apply(MIN(E, T), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t e) {
      float *W = malloc(R * K * 4);
      for (size_t r = 0; r < R; r++) {
        const uint8_t *row = qb + ((size_t)e * R + r) * (K / 2);
        const uint16_t *sbr = sb + (((size_t)e * R + r) * G) * 2;
        for (size_t g = 0; g < G; g++) {
          float s = h2f(sbr[2 * g]), bi = h2f(sbr[2 * g + 1]);
          for (size_t j = 0; j < 32; j++) {
            uint8_t v = row[g * 32 + j];
            W[r * K + g * 64 + 2 * j] = s * (v & 15) + bi; W[r * K + g * 64 + 2 * j + 1] = s * (v >> 4) + bi;
          }
        }
      }
      size_t cnt = 0; for (size_t t = e; t < T; t += E) cnt++;
      float *Xe = malloc(cnt * K * 4), *Ye = malloc(cnt * R * 4);
      size_t j = 0; for (size_t t = e; t < T; t += E, j++) for (size_t k = 0; k < K; k++) Xe[j * K + k] = h2f(x[t * K + k]);
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)cnt, (int)R, (int)K, 1.0f, Xe, (int)K, W, (int)K, 0.0f, Ye, (int)R);
      j = 0; for (size_t t = e; t < T; t += E, j++) memcpy(Yr + t * R, Ye + j * R, R * 4);
      free(W); free(Xe); free(Ye);
    });
    const float *g = Y.contents;
    double ss = 0; for (size_t i = 0; i < T * R; i++) ss += (double)Yr[i] * Yr[i];
    double rms = sqrt(ss / (T * R)), fl = 0.01 * rms, maxRel = 0, maxAbs = 0; size_t bad = 0;
    for (size_t i = 0; i < T * R; i++) {
      if (!isfinite(g[i])) { bad++; continue; }
      double e = fabs((double)g[i] - Yr[i]); maxAbs = fmax(maxAbs, e); maxRel = fmax(maxRel, e / fmax(fabs((double)Yr[i]), fl));
    }
    free(Yr);
    num[@"reference"] = @"CPU Accelerate cblas_sgemm per expert on dequantised fp32 weights (w = scale*q + bias)";
    num[@"max_rel_err"] = jr(maxRel, 8); num[@"max_abs_err"] = jr(maxAbs, 8); num[@"rms_ref"] = jr(rms, 6); num[@"elements_checked"] = @(T * R);
    num[@"nonfinite"] = @(bad); num[@"tolerance"] = jr(kTolQ4, 6); num[@"rel_floor"] = @"0.01*rms";
    if (bad || !(maxRel <= kTolQ4)) { *verr = [NSString stringWithFormat:@"q4 numerics: max_rel_err %.3g (tol %.1g), %zu non-finite", maxRel, kTolQ4, bad]; return NO; }
    golden = [NSData dataWithBytes:Y.contents length:T * R * 4];
    return YES;
  };
  w.matchesGolden = ^BOOL { return golden && memcmp(Y.contents, golden.bytes, golden.length) == 0; };
  return w;
}

static id<MTLCommandBuffer> encodeUnit(id<MTLCommandQueue> q, MIWorkload *w, NSUInteger reps) {
  id<MTLCommandBuffer> cb = [q commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
  [e setComputePipelineState:w.ps];
  if (w.tgMem) [e setThreadgroupMemoryLength:w.tgMem atIndex:0];
  for (NSUInteger i = 0; i < reps; i++) w.encode(e);
  [e endEncoding];
  return cb;
}
static BOOL runCb(id<MTLCommandBuffer> cb, double *execUs, NSString **err) {
  [cb commit]; [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted || cb.error) {
    *err = [NSString stringWithFormat:@"GPU command buffer failed: %@", cb.error ? cb.error.localizedDescription : @"status != completed"]; return NO;
  }
  if (execUs) *execUs = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
  return YES;
}

// ------------------------------------------------------------------------------------------------ windows
typedef struct { uint64_t submit, gs, ge, done; } CbRec;
typedef struct { _Atomic uint64_t go, we; } Gate;

@interface GpuJob : NSObject
@property (nonatomic, strong) MIContext *c;
@property (nonatomic, strong) MIWorkload *w;
@property (nonatomic) NSUInteger reps, depth;
@property (nonatomic, strong) dispatch_semaphore_t ready, done;
@property (nonatomic) Gate *gate;
@property (nonatomic) CbRec *recs;
@property (nonatomic) size_t cap, n;
@property (nonatomic, copy) NSString *err;
@end
@implementation GpuJob
@end
@interface InCB : NSObject
@property (nonatomic, strong) id<MTLCommandBuffer> cb;
@property (nonatomic) uint64_t submit;
@end
@implementation InCB
@end

static void gpuRetire(GpuJob *j, InCB *f) {
  [f.cb waitUntilCompleted];
  uint64_t done = now_ns();
  if (f.cb.status != MTLCommandBufferStatusCompleted || f.cb.error) {
    if (!j.err) j.err = [NSString stringWithFormat:@"GPU command buffer failed under load: %@", f.cb.error ? f.cb.error.localizedDescription : @"status != completed"];
    return;
  }
  if (j.n < j.cap) {
    CbRec *r = &j.recs[j.n++];
    r->submit = f.submit; r->done = done; r->gs = (uint64_t)(f.cb.GPUStartTime * 1e9); r->ge = (uint64_t)(f.cb.GPUEndTime * 1e9);
  } else if (!j.err) j.err = @"GPU unit record capacity exceeded";
}
static void gpuThread(GpuJob *j) {
  @autoreleasepool {
    NSMutableArray<InCB *> *fl = [NSMutableArray array];
    NSMutableArray<id<MTLCommandBuffer>> *pre = [NSMutableArray array];
    for (NSUInteger i = 0; i < j.depth; i++) [pre addObject:encodeUnit(j.c.qw, j.w, j.reps)];
    dispatch_semaphore_signal(j.ready);
    uint64_t go;
    while (!(go = atomic_load_explicit(&j.gate->go, memory_order_acquire))) usleep(50);
    uint64_t we = atomic_load_explicit(&j.gate->we, memory_order_acquire);
    spinUntil(go);
    for (id<MTLCommandBuffer> cb in pre) { InCB *f = [InCB new]; f.cb = cb; f.submit = now_ns(); [cb commit]; [fl addObject:f]; }
    pre = nil;
    while (!j.err) {
      if (fl.count >= j.depth) { InCB *f = fl.firstObject; [fl removeObjectAtIndex:0]; gpuRetire(j, f); if (j.err) break; }
      if (now_ns() >= we) break;
      @autoreleasepool {
        id<MTLCommandBuffer> cb = encodeUnit(j.c.qw, j.w, j.reps);
        InCB *f = [InCB new]; f.cb = cb; f.submit = now_ns(); [cb commit]; [fl addObject:f];
      }
    }
    for (InCB *f in fl) gpuRetire(j, f);
  }
  dispatch_semaphore_signal(j.done);
}

@interface WinRaw : NSObject {
 @public
  uint64_t *aS, *aE; size_t aN, aCap;
  CbRec *g; size_t gN;
  uint64_t go, ws, we;
}
@property (nonatomic, copy) NSString *err;
@end
@implementation WinRaw
- (void)dealloc { free(aS); free(aE); free(g); }
@end

static WinRaw *runWindow(MIContext *c, MIWorkload *w, NSUInteger reps, BOOL useGpu, BOOL useAne, uint64_t windowNs, BOOL (^ev)(void), const Cfg *cfg) {
  WinRaw *r = [WinRaw new];
  Gate gate; atomic_store(&gate.go, 0); atomic_store(&gate.we, 0);
  GpuJob *job = nil;
  if (useGpu) {
    job = [GpuJob new]; job.c = c; job.w = w; job.reps = reps; job.depth = cfg->depth;
    job.ready = dispatch_semaphore_create(0); job.done = dispatch_semaphore_create(0); job.gate = &gate;
    job.cap = 200000; job.recs = calloc(job.cap, sizeof(CbRec));
    NSThread *th = [[NSThread alloc] initWithBlock:^{ gpuThread(job); }];
    th.qualityOfService = NSQualityOfServiceUserInitiated;
    [th start];
    dispatch_semaphore_wait(job.ready, DISPATCH_TIME_FOREVER);
  }
  uint64_t go = now_ns() + 3000000ull, we = go + windowNs;
  r->go = go; r->ws = go + windowNs / 10; r->we = we;
  atomic_store_explicit(&gate.we, we, memory_order_release);
  atomic_store_explicit(&gate.go, go, memory_order_release);
  if (useAne) {
    r->aCap = 400000; r->aS = calloc(r->aCap, 8); r->aE = calloc(r->aCap, 8);
    spinUntil(go);
    NSString *e = nil;
    for (;;) {
      uint64_t t0 = now_ns();
      BOOL ok = evalOnce(ev, &e);
      uint64_t t1 = now_ns();
      if (!ok) { r.err = e; break; }
      if (r->aN >= r->aCap) { r.err = @"ANE unit record capacity exceeded"; break; }
      r->aS[r->aN] = t0; r->aE[r->aN++] = t1;
      if (t1 >= we) break;
    }
  }
  if (useGpu) {
    dispatch_semaphore_wait(job.done, DISPATCH_TIME_FOREVER);
    r->g = job.recs; r->gN = job.n;
    job.recs = NULL;
    if (job.err && !r.err) r.err = job.err;
  }
  return r;
}

typedef struct { uint64_t s, e; } Iv;
static size_t clipMerge(const uint64_t *st, const uint64_t *en, size_t n, uint64_t ws, uint64_t we, Iv *out) {
  size_t m = 0;
  for (size_t i = 0; i < n; i++) {
    uint64_t a = st[i] > ws ? st[i] : ws, b = en[i] < we ? en[i] : we;
    if (b <= a) continue;
    if (m && a <= out[m - 1].e) { if (b > out[m - 1].e) out[m - 1].e = b; } else { out[m].s = a; out[m].e = b; m++; }
  }
  return m;
}
static double ivSum(const Iv *v, size_t n) { double s = 0; for (size_t i = 0; i < n; i++) s += (double)(v[i].e - v[i].s); return s; }
static double ivInter(const Iv *a, size_t na, const Iv *b, size_t nb) {
  double s = 0; size_t i = 0, j = 0;
  while (i < na && j < nb) {
    uint64_t lo = a[i].s > b[j].s ? a[i].s : b[j].s, hi = a[i].e < b[j].e ? a[i].e : b[j].e;
    if (hi > lo) s += (double)(hi - lo);
    if (a[i].e < b[j].e) i++; else j++;
  }
  return s;
}

static NSArray *relArr(const uint64_t *v, size_t n, uint64_t go) {
  NSMutableArray *a = [NSMutableArray arrayWithCapacity:n];
  for (size_t i = 0; i < n; i++) [a addObject:@((int64_t)(v[i] - go) / 1000)];
  return a;
}

// One analysed window: rates are computed only from units fully inside [ws, we]; busy/overlap only inside [ws, we].
typedef struct { double gUnitsPerS, aUnitsPerS, overlapFrac, overlapOfAne, overlapOfGpu; size_t gC, aC; BOOL valid; } WinRes;

static NSMutableDictionary *analyzeWindow(WinRaw *r, const char *kind, size_t rep, size_t slot, MIWorkload *w, NSUInteger reps, double aneFlops,
                                         const Cfg *cfg, BOOL useGpu, BOOL useAne, WinRes *res, NSString **err) {
  NSMutableDictionary *d = [@{@"rep": @(rep), @"slot": @(slot), @"kind": @(kind), @"window_ms": jr((r->we - r->go) / 1e6, 3),
                              @"count_from_us": @((int64_t)(r->ws - r->go) / 1000), @"count_to_us": @((int64_t)(r->we - r->go) / 1000)} mutableCopy];
  memset(res, 0, sizeof *res);
  uint64_t ws = r->ws, we = r->we;
  size_t cap = (r->aN > r->gN ? r->aN : r->gN) + 4;
  Iv *ia = calloc(cap, sizeof(Iv)), *ig = calloc(cap, sizeof(Iv));
  size_t na = 0, ng = 0;
  if (useAne) {
    ssize_t i0 = -1, i1 = -1; double gapMax = 0; double *dur = calloc(r->aN + 1, 8); size_t nd = 0;
    for (size_t i = 0; i < r->aN; i++) if (r->aS[i] >= ws && r->aE[i] <= we) { if (i0 < 0) i0 = i; i1 = i; dur[nd++] = (r->aE[i] - r->aS[i]) / 1e3; }
    for (ssize_t i = i0; i >= 0 && i < i1; i++) gapMax = fmax(gapMax, (double)(r->aS[i + 1] - r->aE[i]));
    size_t cnt = i0 < 0 ? 0 : (size_t)(i1 - i0 + 1);
    res->aC = cnt;
    NSMutableDictionary *a = [@{@"evals_total": @(r->aN), @"evals_counted": @(cnt)} mutableCopy];
    if (cnt >= 1) {
      double span = (double)(r->aE[i1] - r->aS[i0]);
      res->aUnitsPerS = cnt / (span / 1e9);
      a[@"span_us"] = jr(span / 1e3, 2); a[@"evals_per_s"] = jr(res->aUnitsPerS, 3); a[@"tflops"] = jr(aneFlops * res->aUnitsPerS / 1e12, 5);
      a[@"max_gap_between_evals_us"] = jr(gapMax / 1e3, 2); a[@"eval_us"] = statDict(dur, nd, 2, NO);
    }
    free(dur);
    na = clipMerge(r->aS, r->aE, r->aN, ws, we, ia);
    a[@"busy_us_in_count_window"] = jr(ivSum(ia, na) / 1e3, 2);
    if (cfg->rawFull) { a[@"unit_start_us"] = relArr(r->aS, r->aN, r->go); a[@"unit_end_us"] = relArr(r->aE, r->aN, r->go); }
    d[@"ane"] = a;
    if (cnt < (size_t)cfg->minUnits) { *err = [NSString stringWithFormat:@"only %zu ANE evals inside the %s counting window (need %d)", cnt, kind, cfg->minUnits]; free(ia); free(ig); return d; }
  }
  if (useGpu) {
    uint64_t *gs = calloc(r->gN + 1, 8), *ge = calloc(r->gN + 1, 8);
    ssize_t i0 = -1, i1 = -1; double gapMax = 0; double *dur = calloc(r->gN + 1, 8); size_t nd = 0;
    size_t bad = 0;
    for (size_t i = 0; i < r->gN; i++) {
      gs[i] = r->g[i].gs; ge[i] = r->g[i].ge;
      // GPU timestamps must be on the uptime clock: a cb cannot start before commit nor end after the wait returned.
      if (gs[i] + 1000000ull < r->g[i].submit || ge[i] > r->g[i].done + 1000000ull || ge[i] < gs[i]) bad++;
    }
    if (bad) { *err = [NSString stringWithFormat:@"GPU timestamps inconsistent with wall clock in %zu of %zu command buffers", bad, r->gN]; free(gs); free(ge); free(dur); free(ia); free(ig); return d; }
    for (size_t i = 0; i < r->gN; i++) if (gs[i] >= ws && ge[i] <= we) { if (i0 < 0) i0 = i; i1 = i; dur[nd++] = (ge[i] - gs[i]) / 1e3; }
    for (ssize_t i = i0; i >= 0 && i < i1; i++) gapMax = fmax(gapMax, (double)((int64_t)gs[i + 1] - (int64_t)ge[i]));
    size_t cnt = i0 < 0 ? 0 : (size_t)(i1 - i0 + 1);
    res->gC = cnt;
    NSMutableDictionary *g = [@{@"units_total": @(r->gN), @"units_counted": @(cnt), @"dispatches_per_unit": @(reps)} mutableCopy];
    if (cnt >= 1) {
      double span = (double)(ge[i1] - gs[i0]);
      res->gUnitsPerS = cnt / (span / 1e9);
      double dps = res->gUnitsPerS * reps;
      g[@"span_us"] = jr(span / 1e3, 2); g[@"units_per_s"] = jr(res->gUnitsPerS, 3); g[@"dispatches_per_s"] = jr(dps, 3);
      g[@"tflops"] = jr(w.flops * dps / 1e12, 5); g[@"logical_gb_per_s"] = jr(w.bytes * dps / 1e9, 4);
      g[@"max_gap_between_units_us"] = jr(gapMax / 1e3, 2); g[@"unit_kernel_us"] = statDict(dur, nd, 2, NO);
    }
    free(dur);
    ng = clipMerge(gs, ge, r->gN, ws, we, ig);
    g[@"busy_us_in_count_window"] = jr(ivSum(ig, ng) / 1e3, 2);
    if (cfg->rawFull) { g[@"unit_start_us"] = relArr(gs, r->gN, r->go); g[@"unit_end_us"] = relArr(ge, r->gN, r->go); }
    d[@"gpu"] = g;
    free(gs); free(ge);
    if (cnt < (size_t)cfg->minUnits) { *err = [NSString stringWithFormat:@"only %zu GPU units inside the %s counting window (need %d)", cnt, kind, cfg->minUnits]; free(ia); free(ig); return d; }
  }
  if (useGpu && useAne) {
    double win = (double)(we - ws), ov = ivInter(ia, na, ig, ng), ab = ivSum(ia, na), gb = ivSum(ig, ng);
    res->overlapFrac = ov / win; res->overlapOfAne = ab > 0 ? ov / ab : 0; res->overlapOfGpu = gb > 0 ? ov / gb : 0;
    double firstA = na ? (double)ia[0].s : 0, firstG = ng ? (double)ig[0].s : 0;
    d[@"overlap"] = @{@"definition": @"intersection of ANE evaluate() wall intervals and GPU kernel [GPUStartTime,GPUEndTime] intervals, clipped to the counting window",
                      @"overlap_us": jr(ov / 1e3, 2), @"fraction_of_window": jr(res->overlapFrac, 5), @"fraction_of_ane_busy": jr(res->overlapOfAne, 5),
                      @"fraction_of_gpu_busy": jr(res->overlapOfGpu, 5), @"ane_busy_fraction": jr(ab / win, 5), @"gpu_busy_fraction": jr(gb / win, 5),
                      @"first_gpu_kernel_minus_first_ane_eval_us": jr((firstG - firstA) / 1e3, 2),
                      @"required_fraction_of_window": jr(cfg->overlapMin, 3)};
    if (res->overlapFrac < cfg->overlapMin) { *err = [NSString stringWithFormat:@"overlap %.3f of the counting window below required %.2f", res->overlapFrac, cfg->overlapMin]; }
  }
  res->valid = (*err == nil);
  free(ia); free(ig);
  return d;
}

static NSDictionary *rateStats(NSArray<NSNumber *> *vals, int dec) {
  size_t n = vals.count; double *v = calloc(n + 1, 8);
  for (size_t i = 0; i < n; i++) v[i] = vals[i].doubleValue;
  NSDictionary *d = statDict(v, n, dec, YES); free(v); return d;
}

// ------------------------------------------------------------------------------------------------ workload driver
static BOOL runWorkload(MIContext *c, MIWorkload *w, MISurf *in, MISurf *out, NSUInteger inC, NSUInteger outC, NSUInteger S, BOOL (^ev)(void),
                        const Cfg *cfg, NSMutableDictionary *W) {
  NSString *err = nil;
  NSMutableDictionary *num = [NSMutableDictionary dictionary]; W[@"numerical"] = num; W[@"shape"] = w.shape;
  const double aneFlops = 2.0 * inC * outC * S;
  W[@"ane"] = @{@"flops_per_eval": @(aneFlops), @"flops_definition": @"2*in_c*out_c*tokens"};
  // GPU numerics first: one dispatch, compare with CPU reference, keep bitwise golden.
  { id<MTLCommandBuffer> cb = encodeUnit(c.qw, w, 1); double ex; if (!runCb(cb, &ex, &err)) { W[@"error"] = err; return NO; } }
  if (!w.verify(num, &err)) { W[@"error"] = err; return NO; }
  // Calibrate: dispatches per command buffer so one unit is ~cbTargetMs of GPU time; warm the GPU.
  { double ex, ts[5]; BOOL ok = YES;
    for (int i = 0; i < 3 && ok; i++) ok = runCb(encodeUnit(c.qw, w, 4), &ex, &err);
    for (int i = 0; i < 5 && ok; i++) { ok = runCb(encodeUnit(c.qw, w, 8), &ex, &err); ts[i] = ex / 8.0; }
    if (!ok) { W[@"error"] = err; return NO; }
    double td = medianOf(ts, 5);
    w.reps = (NSUInteger)MIN(MAX(llround(cfg->cbTargetMs * 1e3 / td), 1), 4096);
    W[@"unit"] = @{@"dispatches_per_command_buffer": @(w.reps), @"calibrated_single_dispatch_us": jr(td, 2), @"command_buffer_target_ms": jr(cfg->cbTargetMs, 2),
                   @"command_buffers_in_flight": @(cfg->depth)};
    uint64_t end = now_ns() + 120000000ull;
    while (now_ns() < end && ok) ok = runCb(encodeUnit(c.qw, w, w.reps), &ex, &err);
    if (!ok) { W[@"error"] = err; return NO; }
  }
  // ANE reference (input is at +x) and pilot eval time.
  uint8_t *outRef = malloc(out.regionBytes), *outNow = malloc(out.regionBytes), *in0 = malloc(in.regionBytes), *in1 = malloc(in.regionBytes);
  BOOL ok = YES;
  double pe[9];
  for (int i = 0; i < 9 && ok; i++) { uint64_t a = now_ns(); ok = evalOnce(ev, &err); pe[i] = (now_ns() - a) / 1e3; }
  if (!ok) { W[@"error"] = err; free(outRef); free(outNow); free(in0); free(in1); return NO; }
  double evalMedianUs = medianOf(pe, 9);
  surfRead(out, outRef, 0, out.regionBytes); surfRead(in, in0, 0, in.regionBytes);
  double windowMs = MIN(MAX(cfg->windowMs, 40.0 * evalMedianUs / 1e3), MAX(cfg->windowCapMs, cfg->windowMs));
  uint64_t windowNs = (uint64_t)(windowMs * 1e6);
  W[@"window_plan"] = @{@"window_ms": jr(windowMs, 2), @"requested_window_ms": jr(cfg->windowMs, 2), @"pilot_eval_us_median": jr(evalMedianUs, 2),
                        @"count_window": @"[go + 10% of window, go + window]; units must lie fully inside",
                        @"reps": @(cfg->reps), @"pause_ms": @(cfg->pauseMs), @"orders": @"all 6 permutations of [gpu_alone, ane_alone, concurrent], cycled by rep"};
  static const int perms[6][3] = {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}, {0, 2, 1}, {1, 0, 2}};
  static const char *kinds[3] = {"gpu_alone", "ane_alone", "concurrent"};
  NSMutableArray *wins = [NSMutableArray array];
  NSMutableArray *gAlone = [NSMutableArray array], *gConc = [NSMutableArray array], *aAlone = [NSMutableArray array], *aConc = [NSMutableArray array];
  NSMutableArray *gAloneT = [NSMutableArray array], *gConcT = [NSMutableArray array], *aAloneT = [NSMutableArray array], *aConcT = [NSMutableArray array];
  NSMutableArray *gGb = [NSMutableArray array], *gGbC = [NSMutableArray array], *ovl = [NSMutableArray array];
  NSMutableArray *gRet = [NSMutableArray array], *aRet = [NSMutableArray array], *gSl = [NSMutableArray array], *aSl = [NSMutableArray array];
  double gAr[64] = {0}, gCr[64] = {0}, aAr[64] = {0}, aCr[64] = {0};
  W[@"windows"] = wins;
  W[@"status"] = @"running";
  // one discarded warm window of each device alone (ramp), recorded compactly
  for (int k = 0; k < 2 && ok; k++) {
    WinRaw *r = runWindow(c, w, w.reps, k == 0, k == 1, windowNs / 2, ev, cfg);
    WinRes wr; NSString *e2 = nil; NSMutableDictionary *d = analyzeWindow(r, k == 0 ? "warmup_gpu" : "warmup_ane", 0, 0, w, w.reps, aneFlops, cfg, k == 0, k == 1, &wr, &e2);
    if (cfg->rawFull) { [(NSMutableDictionary *)d[@"gpu"] removeObjectsForKeys:@[@"unit_start_us", @"unit_end_us"]]; [(NSMutableDictionary *)d[@"ane"] removeObjectsForKeys:@[@"unit_start_us", @"unit_end_us"]]; }
    W[k == 0 ? @"warmup_gpu" : @"warmup_ane"] = @{@"rate": k == 0 ? (d[@"gpu"] ?: [NSNull null]) : (d[@"ane"] ?: [NSNull null])};
    if (r.err) { err = r.err; ok = NO; }
    usleep(cfg->pauseMs * 1000);
  }
  size_t nOk = 0;
  for (int rep = 0; rep < cfg->reps && ok; rep++) {
    for (int pos = 0; pos < 3 && ok; pos++) {
      int kind = perms[rep % 6][pos];
      BOOL useG = kind != 1, useA = kind != 0;
      WinRaw *r = runWindow(c, w, w.reps, useG, useA, windowNs, ev, cfg);
      WinRes wr; NSString *e2 = r.err;
      NSMutableDictionary *d = analyzeWindow(r, kinds[kind], rep, pos, w, w.reps, aneFlops, cfg, useG, useA, &wr, &e2);
      // numerical / integrity checks after the window (untimed)
      NSMutableDictionary *chk = [NSMutableDictionary dictionary];
      if (useG) { BOOL g = w.matchesGolden(); chk[@"gpu_output_bit_identical_to_verified"] = @(g); if (!g && !e2) e2 = @"GPU output changed during the window (numerical error)"; }
      if (useA) {
        surfRead(out, outNow, 0, out.regionBytes); surfRead(in, in1, 0, in.regionBytes);
        CmpStat cs; cmpLogical(outNow, outRef, outC, out.rowBytes, S, NO, &cs);
        BOOL inSame = memcmp(in0, in1, in.regionBytes) == 0;
        chk[@"ane_output_max_rel_err_vs_idle_eval"] = jr(cs.maxRel, 8); chk[@"ane_output_bit_exact_fraction"] = jr((double)cs.exact / cs.n, 6); chk[@"ane_input_unchanged"] = @(inSame);
        if ((!(cs.maxRel <= kTolHandoff) || cs.nonfinite) && !e2) e2 = @"ANE output changed under load (numerical error)";
        if (!inSame && !e2) e2 = @"ANE input surface changed during the window";
      }
      d[@"checks"] = chk;
      d[@"valid"] = @(e2 == nil);
      if (e2) d[@"error"] = e2;
      [wins addObject:d];
      if (e2) { err = [NSString stringWithFormat:@"rep %d %s: %@", rep, kinds[kind], e2]; ok = NO; break; }
      double gTf = useG ? wr.gUnitsPerS * w.reps * w.flops / 1e12 : 0, aTf = useA ? wr.aUnitsPerS * aneFlops / 1e12 : 0;
      if (kind == 0) { gAr[rep] = wr.gUnitsPerS; [gAlone addObject:@(gTf)]; [gAloneT addObject:@(wr.gUnitsPerS)]; [gGb addObject:@(wr.gUnitsPerS * w.reps * w.bytes / 1e9)]; }
      if (kind == 1) { aAr[rep] = wr.aUnitsPerS; [aAlone addObject:@(aTf)]; [aAloneT addObject:@(wr.aUnitsPerS)]; }
      if (kind == 2) { gCr[rep] = wr.gUnitsPerS; aCr[rep] = wr.aUnitsPerS; [gConc addObject:@(gTf)]; [aConc addObject:@(wr.aUnitsPerS * aneFlops / 1e12)];
                       [gConcT addObject:@(wr.gUnitsPerS)]; [aConcT addObject:@(wr.aUnitsPerS)]; [gGbC addObject:@(wr.gUnitsPerS * w.reps * w.bytes / 1e9)]; [ovl addObject:@(wr.overlapFrac)]; }
      usleep(cfg->pauseMs * 1000);
    }
    if (ok) nOk++;
  }
  free(outRef); free(outNow); free(in0); free(in1);
  if (!ok) { W[@"error"] = err; W[@"status"] = @"failed"; return NO; }
  // paired per-rep ratios
  for (int rep = 0; rep < cfg->reps; rep++) {
    [gRet addObject:@(gCr[rep] / gAr[rep])]; [aRet addObject:@(aCr[rep] / aAr[rep])];
    [gSl addObject:@(gAr[rep] / gCr[rep])]; [aSl addObject:@(aAr[rep] / aCr[rep])];
  }
  double *t1 = calloc(cfg->reps, 8), *t2 = calloc(cfg->reps, 8), *t3 = calloc(cfg->reps, 8), *t4 = calloc(cfg->reps, 8);
  for (int i = 0; i < cfg->reps; i++) { t1[i] = gAr[i]; t2[i] = gCr[i]; t3[i] = aAr[i]; t4[i] = aCr[i]; }
  double mGa = medianOf(t1, cfg->reps), mGc = medianOf(t2, cfg->reps), mAa = medianOf(t3, cfg->reps), mAc = medianOf(t4, cfg->reps);
  Stat sGa = statOf(t1, cfg->reps), sGc = statOf(t2, cfg->reps), sAa = statOf(t3, cfg->reps), sAc = statOf(t4, cfg->reps);
  free(t1); free(t2); free(t3); free(t4);
  double gSlow = mGa / mGc, aSlow = mAa / mAc;
  double *ov = calloc(ovl.count, 8); for (size_t i = 0; i < ovl.count; i++) ov[i] = [ovl[i] doubleValue];
  Stat so = statOf(ov, ovl.count); free(ov);
  W[@"summary"] = @{
    @"gpu_slowdown": jr(gSlow, 5), @"ane_slowdown": jr(aSlow, 5),
    @"gpu_retention": jr(1.0 / gSlow, 5), @"ane_retention": jr(1.0 / aSlow, 5),
    @"gpu_under_ane": rateStats(gRet, 5), @"ane_under_gpu": rateStats(aRet, 5),
    @"gpu_slowdown_paired": rateStats(gSl, 5), @"ane_slowdown_paired": rateStats(aSl, 5),
    @"gpu_tflops_alone": rateStats(gAlone, 4), @"gpu_tflops_concurrent": rateStats(gConc, 4),
    @"ane_tflops_alone": rateStats(aAlone, 4), @"ane_tflops_concurrent": rateStats(aConc, 4),
    @"gpu_logical_gb_per_s_alone": rateStats(gGb, 3), @"gpu_logical_gb_per_s_concurrent": rateStats(gGbC, 3),
    @"gpu_units_per_s_alone": rateStats(gAloneT, 3), @"gpu_units_per_s_concurrent": rateStats(gConcT, 3),
    @"ane_evals_per_s_alone": rateStats(aAloneT, 3), @"ane_evals_per_s_concurrent": rateStats(aConcT, 3),
    @"overlap": @{@"fraction_of_window_min": jr(so.min, 5), @"fraction_of_window_median": jr(so.p50, 5), @"required": jr(cfg->overlapMin, 3), @"proven": @(so.min >= cfg->overlapMin),
                  @"proof": @"start barrier + aligned counting window; GPU kernel timestamps vs ANE evaluate() intervals intersected, windows with overlap below 'required' fail the workload"},
    @"repeatability": @{@"gpu_alone_cv_pct": jr(sGa.cv, 3), @"gpu_concurrent_cv_pct": jr(sGc.cv, 3), @"ane_alone_cv_pct": jr(sAa.cv, 3), @"ane_concurrent_cv_pct": jr(sAc.cv, 3)},
    @"definitions": @{
      @"gpu_slowdown": @"median over reps of GPU units/s with ANE idle (gpu_alone windows) / median over reps of GPU units/s with ANE continuously evaluating (concurrent windows); 1.0 = no interference, >1 = GPU slower under ANE",
      @"ane_slowdown": @"median over reps of ANE evals/s with GPU idle (ane_alone windows) / median over reps of ANE evals/s with GPU continuously running this workload (concurrent windows); >1 = ANE slower under GPU",
      @"gpu_under_ane": @"per-rep retention = gpu rate concurrent / gpu rate alone (same rep); samples; 1.0 = unaffected",
      @"ane_under_gpu": @"per-rep retention = ane rate concurrent / ane rate alone (same rep)",
      @"gpu_slowdown_paired": @"per-rep alone/concurrent ratios (same rep) for gpu; ane_slowdown_paired likewise"}};
  W[@"status"] = @"pass";
  (void)nOk;
  return YES;
}

// ------------------------------------------------------------------------------------------------ entry point
NSDictionary *measureMetal(IOSurfaceRef input, IOSurfaceRef output, NSUInteger inC, NSUInteger outC, NSUInteger tokens,
                           NSUInteger inputRowBytes, NSUInteger outputRowBytes, BOOL (^evaluate)(void)) {
  @autoreleasepool {
    uint64_t tStart = now_ns();
    Cfg cfg = loadCfg();
    NSMutableDictionary *R = [NSMutableDictionary dictionary];
    NSMutableArray *failed = [NSMutableArray array];
    R[@"schema"] = @"metal-interop-v1";
    R[@"dims"] = @{@"in_c": @(inC), @"out_c": @(outC), @"tokens": @(tokens), @"input_row_bytes": @(inputRowBytes), @"output_row_bytes": @(outputRowBytes)};
    R[@"config"] = @{@"window_ms": jr(cfg.windowMs, 1), @"window_cap_ms": jr(cfg.windowCapMs, 1), @"reps": @(cfg.reps), @"handoff_iters": @(cfg.handoffIters),
                     @"raw": cfg.rawFull ? @"full" : @"summary", @"min_units_per_window": @(cfg.minUnits), @"gpu_command_buffers_in_flight": @(cfg.depth),
                     @"overlap_required": jr(cfg.overlapMin, 3), @"clock": @"CLOCK_UPTIME_RAW (== CACurrentMediaTime base used by MTLCommandBuffer GPU timestamps)"};
    R[@"definitions"] = @{
      @"time_units": @"microseconds, wall clock, every stage synchronised (commit + waitUntilCompleted); *_kernel keys are GPU timestamps of the same command buffer",
      @"handoff_total": @"one trip = GPU in-place negate of input logical scalars (encode+commit+wait) -> ANE evaluate() -> GPU read of output logical scalars (encode+commit+wait)",
      @"paired_transport_us": @"median over trips of (handoff_total - ane_eval_in_handoff) of the SAME trip: write wall + read wall + host gaps, everything that is not the ANE evaluate() call",
      @"end_to_end_us": @"median handoff_total (includes the ANE evaluation)",
      @"eval_only_us": @"median wall of evaluate() alone, interleaved ABBA with the trips",
      @"gpu_sync_floor": @"wall of an empty compute command buffer (commit+wait), the sync latency floor of this process",
      @"throughput_windows": @"units (evaluate() calls / GPU command buffers) lying fully inside the counting window; rate = units / (last end - first start)"};
    @try {
      if (!input || !output || !evaluate || !inC || !outC || !tokens || tokens > 65535) {
        R[@"status"] = @"failed"; R[@"error"] = @"invalid arguments to measureMetal"; return R;
      }
      NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      if (!dev) { R[@"status"] = @"unsupported"; R[@"error"] = @"no Metal device"; return R; }
      NSMutableDictionary *dd = [@{@"name": dev.name, @"unified_memory": @(dev.hasUnifiedMemory), @"registry_id": @(dev.registryID), @"device_count": @(devs.count),
                                   @"max_buffer_length": @(dev.maxBufferLength), @"page_size": @(getpagesize()),
                                   @"os": [NSProcessInfo processInfo].operatingSystemVersionString} mutableCopy];
      NSMutableArray *fam = [NSMutableArray array];
      if ([dev supportsFamily:MTLGPUFamilyApple7]) [fam addObject:@"apple7"];
      if ([dev supportsFamily:MTLGPUFamilyApple8]) [fam addObject:@"apple8"];
      if (@available(macOS 14.0, *)) { if ([dev supportsFamily:MTLGPUFamilyApple9]) [fam addObject:@"apple9"]; }
      dd[@"gpu_families"] = fam; R[@"device"] = dd;

      MIContext *c = [MIContext new];
      c.dev = dev; c.q = [dev newCommandQueue]; c.qw = [dev newCommandQueue];
      NSMutableString *src = [NSMutableString stringWithUTF8String:kShaderPre]; [src appendString:[NSString stringWithUTF8String:kShaderBody]];
      uint64_t tc0 = now_ns(); NSError *le = nil;
      c.lib = [dev newLibraryWithSource:src options:nil error:&le];
      if (!c.lib) { R[@"status"] = @"failed"; R[@"error"] = [NSString stringWithFormat:@"Metal shader compile failed: %@", le.localizedDescription]; return R; }
      NSString *perr = nil;
      c.psFlip = mkPS(c, @"flip_rows", &perr); c.psRead = mkPS(c, @"read_checksum", &perr); c.psNoop = mkPS(c, @"noop_k", &perr);
      c.psGemm = mkPS(c, @"gemm_f16", &perr); c.psQ4 = mkPS(c, @"q4_matvec", &perr);
      if (perr || c.psFlip.maxTotalThreadsPerThreadgroup < 128 || c.psRead.maxTotalThreadsPerThreadgroup < 128 || c.psGemm.maxTotalThreadsPerThreadgroup < 128 ||
          c.psQ4.maxTotalThreadsPerThreadgroup < 128) {
        R[@"status"] = @"failed"; R[@"error"] = perr ?: @"pipeline cannot run 128 threads per threadgroup"; return R;
      }
      dd[@"shader_compile_ms"] = jr((now_ns() - tc0) / 1e6, 2);

      NSMutableDictionary *ai = [NSMutableDictionary dictionary], *ao = [NSMutableDictionary dictionary];
      NSString *werr = nil; BOOL uns = NO;
      MISurf *in = wrapSurface(dev, input, inC, inputRowBytes, tokens, ai, &werr, &uns);
      R[@"alias"] = @{@"input": ai, @"output": ao};
      if (!in) { R[@"status"] = uns ? @"unsupported" : @"failed"; R[@"error"] = [@"input surface: " stringByAppendingString:werr]; return R; }
      MISurf *out = wrapSurface(dev, output, outC, outputRowBytes, tokens, ao, &werr, &uns);
      if (!out) { R[@"status"] = uns ? @"unsupported" : @"failed"; R[@"error"] = [@"output surface: " stringByAppendingString:werr]; return R; }
      if (in.base == out.base || (in.base < out.base + out.mappedLen && out.base < in.base + in.mappedLen)) {
        R[@"status"] = @"failed"; R[@"error"] = @"input and output IOSurface mappings overlap"; return R;
      }

      NSMutableDictionary *H = [NSMutableDictionary dictionary]; R[@"handoff"] = H;
      BOOL evalOK = NO;
      BOOL hOK = doHandoff(c, in, out, inC, outC, tokens, evaluate, &cfg, H, &evalOK);
      if (!hOK) { [failed addObject:@"handoff"]; LOG(@"handoff failed: %@", H[@"error"]); }
      // alias stability after all handoff work
      { IOSurfaceLock(input, kIOSurfaceLockReadOnly, NULL); void *b = IOSurfaceGetBaseAddress(input); IOSurfaceUnlock(input, kIOSurfaceLockReadOnly, NULL);
        ai[@"base_stable_after_handoff"] = @(b == (void *)in.base); }

      NSMutableDictionary *WL = [NSMutableDictionary dictionary]; R[@"workloads"] = WL;
      NSArray<NSString *> *names = @[@"gemm", @"q4_matvec"];
      for (int i = 0; i < 2; i++) {
        NSMutableDictionary *W = [NSMutableDictionary dictionary]; WL[names[i]] = W;
        if (!evalOK) { W[@"status"] = @"failed"; W[@"error"] = @"not attempted: ANE evaluate() failed during the handoff baseline"; [failed addObject:names[i]]; continue; }
        NSString *me = nil;
        MIWorkload *w = i == 0 ? makeGemm(c, tokens, &me) : makeQ4(c, tokens, &me);
        if (!w) { W[@"status"] = @"failed"; W[@"error"] = me; [failed addObject:names[i]]; continue; }
        @try { if (!runWorkload(c, w, in, out, inC, outC, tokens, evaluate, &cfg, W)) { W[@"status"] = @"failed"; [failed addObject:names[i]]; LOG(@"%@ failed: %@", names[i], W[@"error"]); } }
        @catch (NSException *x) { W[@"status"] = @"failed"; W[@"error"] = [NSString stringWithFormat:@"exception %@: %@", x.name, x.reason]; [failed addObject:names[i]]; }
      }

      NSMutableDictionary *hl = [NSMutableDictionary dictionary];
      if (H[@"paired_transport_us"]) { hl[@"paired_transport_us"] = H[@"paired_transport_us"]; hl[@"end_to_end_us"] = H[@"end_to_end_us"]; hl[@"eval_only_us"] = H[@"eval_only_us"]; }
      for (NSString *n in names) {
        NSDictionary *s = WL[n][@"summary"];
        if (!s) continue;
        hl[[n stringByAppendingString:@"_gpu_slowdown"]] = s[@"gpu_slowdown"]; hl[[n stringByAppendingString:@"_ane_slowdown"]] = s[@"ane_slowdown"];
      }
      R[@"headline"] = hl;
      R[@"failed_stages"] = failed;
      if (failed.count) {
        R[@"status"] = @"failed";
        NSMutableArray *parts = [NSMutableArray array];
        if (!hOK) [parts addObject:[NSString stringWithFormat:@"handoff: %@", H[@"error"]]];
        for (NSString *n in names) if ([failed containsObject:n]) [parts addObject:[NSString stringWithFormat:@"%@: %@", n, WL[n][@"error"] ?: @"failed"]];
        R[@"error"] = [parts componentsJoinedByString:@"; "];
      } else R[@"status"] = @"pass";
    } @catch (NSException *x) {
      R[@"status"] = @"failed"; R[@"error"] = [NSString stringWithFormat:@"exception %@: %@", x.name, x.reason];
    }
    R[@"wall_ms"] = jr((now_ns() - tStart) / 1e6, 1);
    return R;
  }
}
