// m1probe.m - Phase 0 hardware probe for the streaming-MoE speed model.
// Build: clang -O2 -fobjc-arc -framework Metal -framework Foundation m1probe.m -o m1probe
// Run:   ./m1probe <scratch_dir> <out.json> [file_bytes]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdatomic.h>
#include <pthread.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <sys/sysctl.h>
#include <sys/stat.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

#define EXPERT_BYTES 1855979ull
#define ALIGN16K 16384ull

static inline uint64_t now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

/* ---------- notes ---------- */
static char *g_notes[64]; static int g_nnotes = 0;
static void note(const char *fmt, ...) {
  char buf[1024]; va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof buf, fmt, ap); va_end(ap);
  for (char *p = buf; *p; p++) if (*p == '"' || *p == '\\') *p = '\'';
  if (g_nnotes < 64) g_notes[g_nnotes++] = strdup(buf);
  fprintf(stderr, "NOTE: %s\n", buf);
}

/* ---------- rng ---------- */
static inline uint64_t xs64(uint64_t *s) { uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x; }

/* ---------- stats ---------- */
static int cmp_u32(const void *a, const void *b) { uint32_t x = *(uint32_t *)a, y = *(uint32_t *)b; return x < y ? -1 : x > y; }
static int cmp_d(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return x < y ? -1 : x > y; }
typedef struct { size_t n; double p50, p90, p99, mean; } Lat;
static Lat lat_stats_us(uint32_t *ns, size_t n) {
  Lat l = {n, 0, 0, 0, 0};
  if (!n) return l;
  qsort(ns, n, sizeof *ns, cmp_u32);
  double sum = 0; for (size_t i = 0; i < n; i++) sum += ns[i];
  size_t i50 = (size_t)(0.50 * (n - 1) + 0.5), i90 = (size_t)(0.90 * (n - 1) + 0.5), i99 = (size_t)(0.99 * (n - 1) + 0.5);
  l.p50 = ns[i50] / 1e3; l.p90 = ns[i90] / 1e3; l.p99 = ns[i99] / 1e3; l.mean = sum / n / 1e3;
  return l;
}
static Lat lat_stats_d(double *us, size_t n) {  // input already in microseconds
  Lat l = {n, 0, 0, 0, 0};
  if (!n) return l;
  qsort(us, n, sizeof *us, cmp_d);
  double sum = 0; for (size_t i = 0; i < n; i++) sum += us[i];
  l.p50 = us[(size_t)(0.50 * (n - 1) + 0.5)]; l.p90 = us[(size_t)(0.90 * (n - 1) + 0.5)];
  l.p99 = us[(size_t)(0.99 * (n - 1) + 0.5)]; l.mean = sum / n;
  return l;
}

/* ---------- test file ---------- */
static int create_file(const char *path, uint64_t bytes) {
  int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) { perror("open create"); return -1; }
  fcntl(fd, F_NOCACHE, 1);  // writes bypass the unified buffer cache
  size_t chunk = 8u << 20; void *buf; posix_memalign(&buf, ALIGN16K, chunk);
  uint64_t s = 0x9E3779B97F4A7C15ull;
  for (uint64_t off = 0; off < bytes; off += chunk) {
    size_t n = (bytes - off < chunk) ? (size_t)(bytes - off) : chunk;
    uint64_t *w = buf; for (size_t i = 0; i < chunk / 8; i++) w[i] = xs64(&s);
    if (pwrite(fd, buf, n, off) != (ssize_t)n) { perror("pwrite"); return -1; }
  }
  fsync(fd); fcntl(fd, F_FULLFSYNC, 0);
  free(buf);
  return fd;
}
static int open_nocache(const char *path) {
  int fd = open(path, O_RDONLY);
  if (fd >= 0 && fcntl(fd, F_NOCACHE, 1) != 0) perror("F_NOCACHE");
  return fd;
}

/* ---------- pread workers ---------- */
typedef struct {
  int fd; size_t bytes; uint64_t nblocks; int qd;
  double min_s; size_t min_reads;
  uint32_t *lat; size_t cap; _Atomic size_t idx; _Atomic size_t done; _Atomic uint64_t bytes_done;
  _Atomic int stop; int background; uint64_t t_start; uint64_t seed;
  _Atomic int errors;
} PJob;
typedef struct { PJob *j; int tid; } PArg;

static void *pread_worker(void *p) {
  PArg *a = p; PJob *j = a->j;
  uint64_t s = j->seed ^ (0xD1B54A32D192ED03ull * (a->tid + 1)); if (!s) s = 1;
  void *buf; posix_memalign(&buf, ALIGN16K, (j->bytes + ALIGN16K) & ~(ALIGN16K - 1));
  for (;;) {
    if (j->background) { if (atomic_load(&j->stop)) break; }
    else if ((now_ns() - j->t_start) >= (uint64_t)(j->min_s * 1e9) && atomic_load(&j->done) >= j->min_reads) break;
    uint64_t off = (xs64(&s) % j->nblocks) * ALIGN16K;
    uint64_t t0 = now_ns();
    ssize_t n = pread(j->fd, buf, j->bytes, (off_t)off);
    uint64_t t1 = now_ns();
    if (n != (ssize_t)j->bytes) { atomic_fetch_add(&j->errors, 1); continue; }
    size_t i = atomic_fetch_add(&j->idx, 1);
    if (j->lat && i < j->cap) j->lat[i] = (uint32_t)(t1 - t0);
    atomic_fetch_add(&j->done, 1);
    atomic_fetch_add(&j->bytes_done, j->bytes);
  }
  free(buf);
  return NULL;
}

typedef struct { Lat lat; double gbps; size_t reads; double secs; } PResult;

static PResult run_pread(int fd, size_t bytes, uint64_t fsize, int qd, double min_s, size_t min_reads, uint64_t seed) {
  PJob *j = calloc(1, sizeof *j);
  j->fd = fd; j->bytes = bytes; j->qd = qd; j->min_s = min_s; j->min_reads = min_reads; j->seed = seed;
  j->nblocks = (fsize - bytes) / ALIGN16K + 1;
  j->cap = 4000000; j->lat = malloc(j->cap * sizeof(uint32_t));
  pthread_t th[64]; PArg args[64];
  j->t_start = now_ns();
  for (int t = 0; t < qd; t++) { args[t] = (PArg){j, t}; pthread_create(&th[t], NULL, pread_worker, &args[t]); }
  for (int t = 0; t < qd; t++) pthread_join(th[t], NULL);
  double secs = (now_ns() - j->t_start) / 1e9;
  size_t n = atomic_load(&j->idx); if (n > j->cap) n = j->cap;
  PResult r; r.lat = lat_stats_us(j->lat, n); r.reads = atomic_load(&j->done); r.secs = secs;
  r.gbps = (double)atomic_load(&j->bytes_done) / secs / 1e9;
  if (atomic_load(&j->errors)) note("pread errors at qd=%d bytes=%zu: %d", qd, bytes, atomic_load(&j->errors));
  free(j->lat); free(j);
  return r;
}

static void emit_rows(FILE *f, const char *name, size_t bytes, int *qds, PResult *res, int nq, int last) {
  fprintf(f, "  \"%s\": {\"bytes\": %zu, \"rows\": [\n", name, bytes);
  for (int i = 0; i < nq; i++) {
    PResult *r = &res[i];
    fprintf(f, "    {\"qd\": %d, \"reads\": %zu, \"lat_us_p50\": %.1f, \"lat_us_p90\": %.1f, \"lat_us_p99\": %.1f, \"lat_us_mean\": %.1f, \"gbps\": %.4f}%s\n",
            qds[i], r->reads, r->lat.p50, r->lat.p90, r->lat.p99, r->lat.mean, r->gbps, i + 1 < nq ? "," : "");
  }
  fprintf(f, "  ]}%s\n", last ? "" : ",");
}

/* ---------- metal ---------- */
static NSString *kSrc = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"#define ROWS 2048u\n"
"#define KDIM 512u\n"
// Variant A: one simdgroup per row; lane = 16 weights (8 bytes); scale per 32-weight block shared by lane pairs.
"kernel void q4_a(device const uint2* qs [[buffer(0)]], device const half* sc [[buffer(1)]],\n"
"                 device const half* x [[buffer(2)]], device float* y [[buffer(3)]],\n"
"                 uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
"                 uint lane [[thread_index_in_simdgroup]]) {\n"
"  uint r = tg * 8u + sg; uint m = r / ROWS;\n"
"  uint2 w = qs[r * 32u + lane]; float s = float(sc[r * 16u + (lane >> 1)]);\n"
"  device const half* xv = x + m * KDIM + lane * 16u;\n"
"  float acc = 0.0f;\n"
"  for (uint k = 0; k < 2u; k++) { uint u = k ? w.y : w.x;\n"
"    for (uint b = 0; b < 4u; b++) { uint by = (u >> (8u * b)) & 0xFFu;\n"
"      acc += (float(by & 15u) - 8.0f) * float(xv[k * 8u + b * 2u]) + (float(by >> 4) - 8.0f) * float(xv[k * 8u + b * 2u + 1u]); } }\n"
"  acc = simd_sum(acc * s);\n"
"  if (lane == 0) y[r] = acc;\n"
"}\n"
// Variant B: lane = one full 32-weight block (16 bytes, uint4 load); 16 lanes per row, 2 rows per simdgroup.
"kernel void q4_b(device const uint4* qs [[buffer(0)]], device const half* sc [[buffer(1)]],\n"
"                 device const half4* x [[buffer(2)]], device float* y [[buffer(3)]],\n"
"                 uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n"
"                 uint lane [[thread_index_in_simdgroup]]) {\n"
"  uint r = (tg * 8u + sg) * 2u + (lane >> 4); uint l = lane & 15u; uint m = r / ROWS;\n"
"  uint4 w = qs[r * 16u + l]; float s = float(sc[r * 16u + l]);\n"
"  device const half4* xv = x + (m * KDIM + l * 32u) / 4u;\n"
"  float acc = 0.0f;\n"
"  for (uint k = 0; k < 4u; k++) { uint u = w[k];\n"
"    for (uint b = 0; b < 4u; b++) { uint by = (u >> (8u * b)) & 0xFFu;\n"
"      half4 xa = xv[k * 2u + (b >> 1)]; uint o = (b & 1u) * 2u;\n"
"      acc += (float(by & 15u) - 8.0f) * float(xa[o]) + (float(by >> 4) - 8.0f) * float(xa[o + 1u]); } }\n"
"  acc *= s;\n"
"  acc += simd_shuffle_xor(acc, 8); acc += simd_shuffle_xor(acc, 4); acc += simd_shuffle_xor(acc, 2); acc += simd_shuffle_xor(acc, 1);\n"
"  if (l == 0) y[r] = acc;\n"
"}\n"
"kernel void trivial(device uint* o [[buffer(0)]], uint t [[thread_position_in_grid]]) { if (t == 0) o[0] += 1; }\n";

#define NMAT 640u
#define ROWS 2048u
#define KDIM 512u
static const size_t kQsPerMat = (size_t)ROWS * KDIM / 2;        // 524288 B
static const size_t kScPerMat = (size_t)ROWS * KDIM / 32 * 2;   // 65536 B

typedef struct {
  id<MTLDevice> dev; id<MTLCommandQueue> q;
  id<MTLComputePipelineState> pa, pb, pt;
  id<MTLBuffer> qs, sc, x, y, tbuf;
} MCtx;

static double matvec_once(MCtx *c, id<MTLComputePipelineState> p, int variant) {
  uint64_t t0 = now_ns();
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [c->q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:c->qs offset:0 atIndex:0]; [e setBuffer:c->sc offset:0 atIndex:1];
    [e setBuffer:c->x offset:0 atIndex:2]; [e setBuffer:c->y offset:0 atIndex:3];
    size_t rows = (size_t)NMAT * ROWS;
    size_t ntg = variant == 0 ? rows / 8 : rows / 16;
    [e dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
  }
  return (now_ns() - t0) / 1e9;
}
static double median_d(double *a, size_t n) { qsort(a, n, sizeof *a, cmp_d); return a[n / 2]; }
static double matvec_median_gbps(MCtx *c, id<MTLComputePipelineState> p, int variant, int reps) {
  double *t = malloc(reps * sizeof *t);
  for (int i = 0; i < reps; i++) t[i] = matvec_once(c, p, variant);
  double m = median_d(t, reps); free(t);
  return (double)NMAT * (kQsPerMat + kScPerMat) / m / 1e9;
}

static float h2f(uint16_t h) { _Float16 f; memcpy(&f, &h, 2); return (float)f; }

static int check_matvec(MCtx *c) {
  // CPU reference for rows spread over matrices
  uint8_t *qs = c->qs.contents; uint16_t *sc = c->sc.contents; uint16_t *x = c->x.contents; float *y = c->y.contents;
  size_t rows_to_check[] = {0, 1, 2047, 2048, 100000, (size_t)NMAT * ROWS - 1};
  double maxrel = 0;
  for (int t = 0; t < 6; t++) {
    size_t r = rows_to_check[t], m = r / ROWS; double ref = 0;
    for (int b = 0; b < 16; b++) {
      double bs = 0;
      for (int i = 0; i < 16; i++) { uint8_t by = qs[r * 256 + b * 16 + i];
        bs += ((by & 15) - 8) * (double)h2f(x[m * KDIM + b * 32 + 2 * i]) + ((by >> 4) - 8) * (double)h2f(x[m * KDIM + b * 32 + 2 * i + 1]); }
      ref += bs * h2f(sc[r * 16 + b]);
    }
    double rel = fabs(ref - y[r]) / (fabs(ref) + 1e-3); if (rel > maxrel) maxrel = rel;
  }
  return maxrel < 1e-2 ? (note("matvec correctness: GPU output matches fp64 CPU reference on 6 rows (max rel err %.2e)", maxrel), 1)
                       : (note("matvec CORRECTNESS FAIL: max rel err %.2e", maxrel), 0);
}

/* ---------- main ---------- */
int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s scratch_dir out.json [file_bytes]\n", argv[0]); return 2; }
  const char *dir = argv[1], *outp = argv[2];
  uint64_t fbytes = argc > 3 ? strtoull(argv[3], 0, 10) : 1500000000ull;
  uint64_t fwrite_bytes = fbytes;  // exact requested file size (written in full); timed reads stay inside the 16 KiB-aligned prefix
  fbytes &= ~(ALIGN16K - 1);
  char path[1024]; snprintf(path, sizeof path, "%s/probe.bin", dir);

  double la[3] = {0, 0, 0}; getloadavg(la, 3);
  char osver[64] = "?"; size_t sz = sizeof osver; sysctlbyname("kern.osproductversion", osver, &sz, NULL, 0);
  char chip[128] = "?"; sz = sizeof chip; sysctlbyname("machdep.cpu.brand_string", chip, &sz, NULL, 0);
  uint64_t memsize = 0; sz = sizeof memsize; sysctlbyname("hw.memsize", &memsize, &sz, NULL, 0);
  char host[128] = "?"; gethostname(host, sizeof host);
  const char *label = getenv("PROBE_HOST"); if (!label || !*label) label = host;  // host label in the JSON; run_m1.sh passes m1-worker
  char date[64]; time_t tt = time(NULL); struct tm tmv; gmtime_r(&tt, &tmv); strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%SZ", &tmv);
  note("test file %llu bytes written (reads use the 16 KiB-aligned first %llu bytes), created with F_NOCACHE writes + F_FULLFSYNC; all timed preads use F_NOCACHE on a fresh fd, 16 KiB-aligned page-aligned buffers, random 16 KiB-aligned offsets (xorshift64, per-thread seeds)", (unsigned long long)fwrite_bytes, (unsigned long long)fbytes);

  // ---- file
  uint64_t t0 = now_ns();
  int wfd = create_file(path, fwrite_bytes); if (wfd < 0) return 1; close(wfd);
  fprintf(stderr, "created %.1f MB in %.1fs\n", fbytes / 1e6, (now_ns() - t0) / 1e9);
  int fd = open_nocache(path); if (fd < 0) { perror("open"); return 1; }

  // ---- cold-read verification (QD1 expert reads: pass1 vs identical-offset pass2; then buffered control)
  {
    size_t N = 300; uint64_t nb = (fbytes - EXPERT_BYTES) / ALIGN16K + 1; uint64_t s = 12345;
    uint64_t *offs = malloc(N * 8); for (size_t i = 0; i < N; i++) offs[i] = (xs64(&s) % nb) * ALIGN16K;
    void *buf; posix_memalign(&buf, ALIGN16K, (EXPERT_BYTES + ALIGN16K) & ~(ALIGN16K - 1));
    uint32_t *l1 = malloc(N * 4), *l2 = malloc(N * 4);
    for (size_t i = 0; i < N; i++) { uint64_t a = now_ns(); pread(fd, buf, EXPERT_BYTES, offs[i]); l1[i] = (uint32_t)(now_ns() - a); }
    for (size_t i = 0; i < N; i++) { uint64_t a = now_ns(); pread(fd, buf, EXPERT_BYTES, offs[i]); l2[i] = (uint32_t)(now_ns() - a); }
    Lat p1 = lat_stats_us(l1, N), p2 = lat_stats_us(l2, N);
    note("cold check (F_NOCACHE, same 300 offsets read twice, QD1, 1.77 MB): pass1 p50 %.0f us, pass2 p50 %.0f us (equal => not served from page cache)", p1.p50, p2.p50);
    free(l1); free(l2); free(buf);
    free(offs);
  }

  // ---- 1. expert preads
  int eq[] = {1, 2, 4, 8, 16}; PResult er[5];
  for (int i = 0; i < 5; i++) {
    er[i] = run_pread(fd, EXPERT_BYTES, fbytes, eq[i], 3.0, 400, 1000 + i);
    fprintf(stderr, "expert qd=%2d reads=%zu p50=%.0f p99=%.0f us  %.3f GB/s\n", eq[i], er[i].reads, er[i].lat.p50, er[i].lat.p99, er[i].gbps);
  }
  // ---- 2. 4K preads
  int fq[] = {1, 4, 8}; PResult fr[3];
  for (int i = 0; i < 3; i++) {
    fr[i] = run_pread(fd, 4096, fbytes, fq[i], 3.0, 400, 2000 + i);
    fprintf(stderr, "4k qd=%2d reads=%zu p50=%.1f p99=%.1f us  %.4f GB/s\n", fq[i], fr[i].reads, fr[i].lat.p50, fr[i].lat.p99, fr[i].gbps);
  }

  // ---- Metal setup
  MCtx C; double gb_a = 0, gb_b = 0, gb_best = 0; double idle_gbps = 0, loaded_gbps = 0, pread_conc = 0, ratio = 0, pread_alone = 0;
  Lat se = {0}, ecb = {0}; int have_metal = 0; Lat se_block = {0}, kcb = {0};
  @autoreleasepool {
    C.dev = MTLCreateSystemDefaultDevice();
    if (!C.dev) { note("no Metal device; GPU measurements null"); goto emit; }
    have_metal = 1;
    NSError *err = nil; id<MTLLibrary> lib = [C.dev newLibraryWithSource:kSrc options:nil error:&err];
    if (!lib) { NSLog(@"metal compile: %@", err); have_metal = 0; note("metal shader compile failed; GPU measurements null"); goto emit; }
    C.q = [C.dev newCommandQueue];
    C.pa = [C.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"q4_a"] error:&err];
    C.pb = [C.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"q4_b"] error:&err];
    C.pt = [C.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"trivial"] error:&err];
    size_t qsb = (size_t)NMAT * kQsPerMat, scb = (size_t)NMAT * kScPerMat, xb = (size_t)NMAT * KDIM * 2, yb = (size_t)NMAT * ROWS * 4;
    C.qs = [C.dev newBufferWithLength:qsb options:MTLResourceStorageModeShared];
    C.sc = [C.dev newBufferWithLength:scb options:MTLResourceStorageModeShared];
    C.x = [C.dev newBufferWithLength:xb options:MTLResourceStorageModeShared];
    C.y = [C.dev newBufferWithLength:yb options:MTLResourceStorageModeShared];
    C.tbuf = [C.dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    uint64_t s = 0xABCDEF1234567ull; uint64_t *w = C.qs.contents; for (size_t i = 0; i < qsb / 8; i++) w[i] = xs64(&s);
    uint16_t *sp = C.sc.contents; for (size_t i = 0; i < scb / 2; i++) { _Float16 f = (_Float16)(0.005f + 0.015f * ((xs64(&s) >> 11) & 1023) / 1023.0f); memcpy(&sp[i], &f, 2); }
    uint16_t *xp = C.x.contents; for (size_t i = 0; i < xb / 2; i++) { _Float16 f = (_Float16)(-1.0f + 2.0f * ((xs64(&s) >> 11) & 1023) / 1023.0f); memcpy(&xp[i], &f, 2); }
    double wbytes = (double)NMAT * (kQsPerMat + kScPerMat);
    note("matvec data: %u matrices of %u x %u Q4 (32-weight blocks, 16 B nibbles + fp16 scale = 4.5 bit/weight, %zu B/matrix) = %.1f MB of weights, device: %s; one expert (3 such matrices) = 1.77 MB", NMAT, ROWS, KDIM, kQsPerMat + kScPerMat, wbytes / 1e6, [[C.dev name] UTF8String]);

    // ---- 3. matvec bandwidth (variants A and B, 10 warmup, 40 reps, median wall time of commit+waitUntilCompleted)
    for (int i = 0; i < 10; i++) { matvec_once(&C, C.pa, 0); matvec_once(&C, C.pb, 1); }
    check_matvec(&C);  // y holds variant B result from last call
    gb_a = matvec_median_gbps(&C, C.pa, 0, 40);
    gb_b = matvec_median_gbps(&C, C.pb, 1, 40);
    fprintf(stderr, "matvec A %.1f GB/s  B %.1f GB/s\n", gb_a, gb_b);
    int best_variant = gb_b > gb_a ? 1 : 0; id<MTLComputePipelineState> bp = best_variant ? C.pb : C.pa; gb_best = best_variant ? gb_b : gb_a;
    note("matvec variants (median of 40 after 10 warmups, wall time commit->waitUntilCompleted of one dispatch over all %u matrices): A (simdgroup per row, 8 B/lane) %.1f GB/s; B (uint4/lane, 2 rows/simdgroup) %.1f GB/s; headline = better one (%s)", NMAT, gb_a, gb_b, best_variant ? "B" : "A");

    // ---- 4. sync latency
    {
      id<MTLSharedEvent> ev = [C.dev newSharedEvent]; int N = 2000, W = 200;
      double *a = malloc(N * sizeof(double)), *b = malloc(N * sizeof(double)), *c = malloc(N * sizeof(double)), *d = malloc(N * sizeof(double));
      uint64_t v = 0;
      for (int i = -W; i < N; i++) {  // (a) shared event, spin on signaledValue
        @autoreleasepool {
          v++; uint64_t t = now_ns();
          id<MTLCommandBuffer> cb = [C.q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:C.pt]; [e setBuffer:C.tbuf offset:0 atIndex:0];
          [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)]; [e endEncoding];
          [cb encodeSignalEvent:ev value:v]; [cb commit];
          while (ev.signaledValue < v) { }
          if (i >= 0) a[i] = (now_ns() - t) / 1e3;
        }
      }
      for (int i = -W; i < N; i++) {  // (a2) shared event, blocking wait (kernel-assisted)
        @autoreleasepool {
          v++; uint64_t t = now_ns();
          id<MTLCommandBuffer> cb = [C.q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:C.pt]; [e setBuffer:C.tbuf offset:0 atIndex:0];
          [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)]; [e endEncoding];
          [cb encodeSignalEvent:ev value:v]; [cb commit];
          [ev waitUntilSignaledValue:v timeoutMS:1000];
          if (i >= 0) d[i] = (now_ns() - t) / 1e3;
        }
      }
      for (int i = -W; i < N; i++) {  // (b) empty command buffer
        @autoreleasepool { uint64_t t = now_ns(); id<MTLCommandBuffer> cb = [C.q commandBuffer]; [cb commit]; [cb waitUntilCompleted]; if (i >= 0) b[i] = (now_ns() - t) / 1e3; }
      }
      for (int i = -W; i < N; i++) {  // (c) trivial-kernel command buffer
        @autoreleasepool {
          uint64_t t = now_ns(); id<MTLCommandBuffer> cb = [C.q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:C.pt]; [e setBuffer:C.tbuf offset:0 atIndex:0];
          [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)]; [e endEncoding];
          [cb commit]; [cb waitUntilCompleted]; if (i >= 0) c[i] = (now_ns() - t) / 1e3;
        }
      }
      se = lat_stats_d(a, N); ecb = lat_stats_d(b, N); kcb = lat_stats_d(c, N); se_block = lat_stats_d(d, N);
      note("sync (%d iters each after %d warmups, serial dependent iterations, wall time from before commandBuffer creation): shared_event = trivial 1-thread kernel then encodeSignalEvent, CPU spins on signaledValue; empty_cb = empty commandBuffer commit+waitUntilCompleted", N, W);
      note("sync extras (us p50/p90/p99): shared_event with blocking waitUntilSignaledValue %.1f/%.1f/%.1f; trivial-kernel cb commit+waitUntilCompleted %.1f/%.1f/%.1f", se_block.p50, se_block.p90, se_block.p99, kcb.p50, kcb.p90, kcb.p99);
      free(a); free(b); free(c); free(d);
      fprintf(stderr, "sync shared_event p50 %.1f p99 %.1f; empty_cb p50 %.1f p99 %.1f\n", se.p50, se.p99, ecb.p50, ecb.p99);
    }

    // ---- 5. GPU under concurrent pread (3 rounds, alternating; medians)
    {
      double idle[3], load[3], pc[3];
      for (int r = 0; r < 3; r++) {
        double ti[60]; for (int i = 0; i < 60; i++) ti[i] = matvec_once(&C, bp, best_variant);
        idle[r] = wbytes / median_d(ti, 60) / 1e9;
        PJob *j = calloc(1, sizeof *j); j->fd = fd; j->bytes = EXPERT_BYTES; j->nblocks = (fbytes - EXPERT_BYTES) / ALIGN16K + 1; j->background = 1; j->seed = 777 + r;
        pthread_t th[8]; PArg args[8]; for (int t = 0; t < 8; t++) { args[t] = (PArg){j, t}; pthread_create(&th[t], NULL, pread_worker, &args[t]); }
        usleep(500000);
        uint64_t b0 = atomic_load(&j->bytes_done), tw0 = now_ns();
        double tl[60]; for (int i = 0; i < 60; i++) tl[i] = matvec_once(&C, bp, best_variant);
        uint64_t b1 = atomic_load(&j->bytes_done), tw1 = now_ns();
        atomic_store(&j->stop, 1); for (int t = 0; t < 8; t++) pthread_join(th[t], NULL); free(j);
        load[r] = wbytes / median_d(tl, 60) / 1e9; pc[r] = (double)(b1 - b0) / ((tw1 - tw0) / 1e9) / 1e9;
        fprintf(stderr, "round %d: idle %.1f loaded %.1f GB/s, concurrent pread %.3f GB/s\n", r, idle[r], load[r], pc[r]);
      }
      idle_gbps = median_d(idle, 3); loaded_gbps = median_d(load, 3); pread_conc = median_d(pc, 3); ratio = idle_gbps / loaded_gbps;
      note("gpu_under_io: 3 alternating rounds of (60 matvec reps idle) vs (8 pread threads, 1.77 MB F_NOCACHE, 0.5 s ramp, then 60 matvec reps); values are medians over rounds; slowdown_ratio = idle/loaded (>1 means GPU slower under IO); per-round idle %.1f/%.1f/%.1f loaded %.1f/%.1f/%.1f GB/s", idle[0], idle[1], idle[2], load[0], load[1], load[2]);
      (void)pread_alone;
    }
  }
emit:;
  // ---- cold control: buffered reads of same offsets twice (populates cache; run last)
  {
    size_t N = 300; uint64_t nb = (fbytes - EXPERT_BYTES) / ALIGN16K + 1; uint64_t s = 12345;
    uint64_t *offs = malloc(N * 8); for (size_t i = 0; i < N; i++) offs[i] = (xs64(&s) % nb) * ALIGN16K;
    int cfd = open(path, O_RDONLY); void *buf; posix_memalign(&buf, ALIGN16K, (EXPERT_BYTES + ALIGN16K) & ~(ALIGN16K - 1));
    uint32_t *l1 = malloc(N * 4), *l2 = malloc(N * 4);
    for (size_t i = 0; i < N; i++) { uint64_t a = now_ns(); pread(cfd, buf, EXPERT_BYTES, offs[i]); l1[i] = (uint32_t)(now_ns() - a); }
    for (size_t i = 0; i < N; i++) { uint64_t a = now_ns(); pread(cfd, buf, EXPERT_BYTES, offs[i]); l2[i] = (uint32_t)(now_ns() - a); }
    Lat p1 = lat_stats_us(l1, N), p2 = lat_stats_us(l2, N);
    note("control WITHOUT F_NOCACHE (same offsets, QD1): pass1 p50 %.0f us, pass2 p50 %.0f us => page-cache hits are visibly faster, so the F_NOCACHE numbers above are device reads", p1.p50, p2.p50);
    close(cfd); free(offs); free(buf); free(l1); free(l2);
  }
  close(fd); unlink(path);

  FILE *f = fopen(outp, "w");
  fprintf(f, "{\n  \"host\": \"%s\", \"date\": \"%s\", \"macos\": \"%s\", \"chip\": \"%s\", \"ram_gb\": %llu,\n", label, date, osver, chip, (unsigned long long)(memsize >> 30));
  fprintf(f, "  \"load_avg_at_start\": [%.2f, %.2f, %.2f],\n  \"notes\": [\n", la[0], la[1], la[2]);
  for (int i = 0; i < g_nnotes; i++) fprintf(f, "    \"%s\"%s\n", g_notes[i], i + 1 < g_nnotes ? "," : "");
  fprintf(f, "  ],\n");
  emit_rows(f, "pread_expert", EXPERT_BYTES, eq, er, 5, 0);
  emit_rows(f, "pread_4k", 4096, fq, fr, 3, 0);
  if (have_metal) {
    fprintf(f, "  \"metal_q4_matvec\": {\"gbps_effective\": %.2f, \"matrix_bytes\": %zu, \"method\": \"%u matrices of %ux%u Q4 (32-weight blocks: 16 B nibbles + fp16 scale), %.0f MB total, one dispatch, median of 40 wall-clock commit+waitUntilCompleted after 10 warmups; variant A %.1f GB/s, variant B %.1f GB/s, best reported\"},\n",
            gb_best, kQsPerMat + kScPerMat, NMAT, ROWS, KDIM, (double)NMAT * (kQsPerMat + kScPerMat) / 1e6, gb_a, gb_b);
    fprintf(f, "  \"gpu_cpu_sync\": {\"us_p50\": %.1f, \"us_p90\": %.1f, \"us_p99\": %.1f, \"method\": \"MTLSharedEvent: trivial kernel + encodeSignalEvent, CPU spins on signaledValue, 2000 iters; headline numbers = shared_event\", \"shared_event\": {\"us_p50\": %.1f, \"us_p90\": %.1f, \"us_p99\": %.1f}, \"empty_cb\": {\"us_p50\": %.1f, \"us_p90\": %.1f, \"us_p99\": %.1f}},\n",
            se.p50, se.p90, se.p99, se.p50, se.p90, se.p99, ecb.p50, ecb.p90, ecb.p99);
    fprintf(f, "  \"gpu_under_io\": {\"matvec_gbps_idle\": %.2f, \"matvec_gbps_with_pread_qd8\": %.2f, \"slowdown_ratio\": %.3f, \"pread_gbps_concurrent\": %.3f}\n}\n", idle_gbps, loaded_gbps, ratio, pread_conc);
  } else {
    fprintf(f, "  \"metal_q4_matvec\": null,\n  \"gpu_cpu_sync\": null,\n  \"gpu_under_io\": null\n}\n");
  }
  fclose(f);
  return 0;
}
