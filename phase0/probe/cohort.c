// cohort.c - fixed-cohort synthetic pread probe (Phase 0, extends m1probe).
// 8 persistent threads, common start (condvar broadcast), a cohort of m concurrent F_NOCACHE preads,
// batch time = from just before the broadcast (includes dispatch/wakeup) until the LAST read completes
// (timestamp taken by the last-finishing worker). Serial control at m=8 reads the same offsets one after another.
// Build: clang -O2 -o cohort cohort.c -lpthread
// Run:   ./cohort <scratch_dir> <out.json> [seed] [measured_cohorts] [warmups]
// Env (optional, copied into the receipt): COHORT_SRC_SHA COHORT_BIN_SHA COHORT_COMPILER
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdatomic.h>
#include <pthread.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <time.h>
#include <sys/sysctl.h>

#define EXPERT_BYTES 1855979ull
#ifndef FILE_BYTES
#define FILE_BYTES (1ull << 30)  // default (M1 runs); override at build time with -DFILE_BYTES=<bytes>ull
#endif
#define ALIGN16K 16384ull
#define NT 8

static inline uint64_t now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static inline uint64_t xs64(uint64_t *s) { uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x; }

static int g_fd;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t go_cv = PTHREAD_COND_INITIALIZER, done_cv = PTHREAD_COND_INITIALIZER;
static uint64_t gen = 0; static int quit = 0;
static int g_m; static size_t g_bytes; static uint64_t g_offs[NT];
static atomic_int remaining; static atomic_int g_err; static int finished;
static _Atomic uint64_t t_end;
static volatile uint64_t deadline_ns;

static void *worker(void *p) {
  int tid = (int)(intptr_t)p; uint64_t mygen = 0;
  void *buf; posix_memalign(&buf, ALIGN16K, (EXPERT_BYTES + ALIGN16K) & ~(ALIGN16K - 1));
  for (;;) {
    pthread_mutex_lock(&mu);
    while (gen == mygen && !quit) pthread_cond_wait(&go_cv, &mu);
    if (quit) { pthread_mutex_unlock(&mu); break; }
    mygen = gen; int m = g_m; size_t bytes = g_bytes; uint64_t off = g_offs[tid];
    pthread_mutex_unlock(&mu);
    if (tid < m) {
      ssize_t n = pread(g_fd, buf, bytes, (off_t)off);
      uint64_t t = now_ns();
      if (n != (ssize_t)bytes) atomic_store(&g_err, 1);
      if (atomic_fetch_sub(&remaining, 1) == 1) atomic_store(&t_end, t);
      pthread_mutex_lock(&mu); finished++; pthread_cond_signal(&done_cv); pthread_mutex_unlock(&mu);
    }
  }
  free(buf); return NULL;
}

// run one cohort of m concurrent reads at offs[0..m-1]; returns batch time in us
static double run_cohort(int m, size_t bytes, const uint64_t *offs) {
  pthread_mutex_lock(&mu);
  g_m = m; g_bytes = bytes; memcpy(g_offs, offs, m * sizeof(uint64_t));
  atomic_store(&remaining, m); finished = 0;
  uint64_t t0 = now_ns();
  gen++; pthread_cond_broadcast(&go_cv);
  while (finished < m) pthread_cond_wait(&done_cv, &mu);
  pthread_mutex_unlock(&mu);
  if (atomic_load(&g_err)) { fprintf(stderr, "FAIL: short read or error in cohort m=%d bytes=%zu\n", m, bytes); exit(3); }
  return (atomic_load(&t_end) - t0) / 1e3;
}

static void *g_mainbuf;
static double run_serial(int m, size_t bytes, const uint64_t *offs) {
  uint64_t t0 = now_ns();
  for (int i = 0; i < m; i++) {
    ssize_t n = pread(g_fd, g_mainbuf, bytes, (off_t)offs[i]);
    if (n != (ssize_t)bytes) { fprintf(stderr, "FAIL: serial short read/error errno=%d\n", errno); exit(3); }
  }
  return (now_ns() - t0) / 1e3;
}

static int cmp_d(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return x < y ? -1 : x > y; }
static void emit_row(FILE *f, int qd, const double *s, size_t n, int last) {
  double *c = malloc(n * sizeof *c); memcpy(c, s, n * sizeof *c); qsort(c, n, sizeof *c, cmp_d);
  double sum = 0; for (size_t i = 0; i < n; i++) sum += c[i];
  fprintf(f, "    {\"qd\": %d, \"batch_us_mean\": %.1f, \"batch_us_p90\": %.1f, \"samples_us\": [", qd, sum / n, c[(size_t)(0.9 * (n - 1) + 0.5)]);
  for (size_t i = 0; i < n; i++) fprintf(f, "%.1f%s", s[i], i + 1 < n ? ", " : "");
  fprintf(f, "]}%s\n", last ? "" : ",");
  free(c);
}
static double pct50(const double *s, size_t n) { double *c = malloc(n * sizeof *c); memcpy(c, s, n * sizeof *c); qsort(c, n, sizeof *c, cmp_d); double r = c[n / 2]; free(c); return r; }

static void iso(char *b, size_t n) { time_t t = time(NULL); struct tm tm; gmtime_r(&t, &tm); strftime(b, n, "%Y-%m-%dT%H:%M:%SZ", &tm); }

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s scratch_dir out.json [seed] [cohorts] [warmups]\n", argv[0]); return 2; }
  const char *dir = argv[1], *outp = argv[2];
  uint64_t seed = argc > 3 ? strtoull(argv[3], 0, 10) : 20261208ull;
  int N = argc > 4 ? atoi(argv[4]) : 300, W = argc > 5 ? atoi(argv[5]) : 30;
  deadline_ns = now_ns() + 240ull * 1000000000ull;  // internal bound; wrapper adds `timeout`
  char start[40], end[40]; iso(start, sizeof start);
  double la0[3] = {0}, la1[3] = {0}; getloadavg(la0, 3);
  char path[1024]; snprintf(path, sizeof path, "%s/cohort.bin", dir);

  // FILE_BYTES real file (written in full, exact size), F_NOCACHE writes
  int wfd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600); if (wfd < 0) { perror("open"); return 1; }
  fcntl(wfd, F_NOCACHE, 1);
  { size_t chunk = 8u << 20; void *b; posix_memalign(&b, ALIGN16K, chunk); uint64_t s = 0x9E3779B97F4A7C15ull ^ seed;
    for (uint64_t off = 0; off < FILE_BYTES; off += chunk) { uint64_t *w = b; for (size_t i = 0; i < chunk / 8; i++) w[i] = xs64(&s);
      size_t n = FILE_BYTES - off < chunk ? (size_t)(FILE_BYTES - off) : chunk;
      if (pwrite(wfd, b, n, off) != (ssize_t)n) { perror("pwrite"); return 1; } }
    fsync(wfd); fcntl(wfd, F_FULLFSYNC, 0); free(b); }
  close(wfd);
  g_fd = open(path, O_RDONLY); if (g_fd < 0) { perror("open ro"); return 1; }
  int nc = fcntl(g_fd, F_NOCACHE, 1);
  posix_memalign(&g_mainbuf, ALIGN16K, (EXPERT_BYTES + ALIGN16K) & ~(ALIGN16K - 1));

  pthread_t th[NT]; for (int i = 0; i < NT; i++) pthread_create(&th[i], NULL, worker, (void *)(intptr_t)i);

  // cold check: same 100 random expert offsets read twice (QD1 serial) with F_NOCACHE; then buffered control
  double cold1, cold2, ctl1, ctl2;
  { int K = 100; uint64_t s = seed * 7 + 1; uint64_t nb = (FILE_BYTES - EXPERT_BYTES) / ALIGN16K + 1; double a[100], b[100];
    uint64_t o[100]; for (int i = 0; i < K; i++) o[i] = (xs64(&s) % nb) * ALIGN16K;
    for (int i = 0; i < K; i++) a[i] = run_serial(1, EXPERT_BYTES, &o[i]);
    for (int i = 0; i < K; i++) b[i] = run_serial(1, EXPERT_BYTES, &o[i]);
    cold1 = pct50(a, K); cold2 = pct50(b, K);
    int cfd = open(path, O_RDONLY); int save = g_fd; g_fd = cfd;  // buffered control (populates cache; file is deleted afterwards)
    for (int i = 0; i < K; i++) a[i] = run_serial(1, EXPERT_BYTES, &o[i]);
    for (int i = 0; i < K; i++) b[i] = run_serial(1, EXPERT_BYTES, &o[i]);
    ctl1 = pct50(a, K); ctl2 = pct50(b, K); g_fd = save; close(cfd); }
  // The buffered control leaves pages cached: delete and re-create the file so measured reads cannot hit them.
  close(g_fd); unlink(path);
  wfd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600); fcntl(wfd, F_NOCACHE, 1);
  { size_t chunk = 8u << 20; void *b; posix_memalign(&b, ALIGN16K, chunk); uint64_t s = 0xC2B2AE3D27D4EB4Full ^ seed;
    for (uint64_t off = 0; off < FILE_BYTES; off += chunk) { uint64_t *w = b; for (size_t i = 0; i < chunk / 8; i++) w[i] = xs64(&s);
      size_t n = FILE_BYTES - off < chunk ? (size_t)(FILE_BYTES - off) : chunk;
      if (pwrite(wfd, b, n, off) != (ssize_t)n) { perror("pwrite"); return 1; } }
    fsync(wfd); fcntl(wfd, F_FULLFSYNC, 0); free(b); }
  close(wfd);
  g_fd = open(path, O_RDONLY); nc |= fcntl(g_fd, F_NOCACHE, 1);

  uint64_t rs = seed;
  uint64_t nbE = (FILE_BYTES - EXPERT_BYTES) / ALIGN16K + 1, nbK = (FILE_BYTES - 4096) / ALIGN16K + 1;
  int total_expert = 0, total_k4 = 0, total_serial = 0, total_warm = 0;
  double *e[9], *k[9], *ser = malloc(N * sizeof(double)); for (int i = 0; i < 9; i++) { e[i] = malloc(N * sizeof(double)); k[i] = malloc(N * sizeof(double)); }
  uint64_t offs[NT];

  for (int m = 1; m <= 8; m++) {
    for (int i = -W; i < N; i++) {
      if (now_ns() > deadline_ns) { fprintf(stderr, "FAIL: internal deadline exceeded\n"); exit(4); }
      for (int j = 0; j < m; j++) offs[j] = (xs64(&rs) % nbE) * ALIGN16K;
      double t = run_cohort(m, EXPERT_BYTES, offs);
      double ts = 0; if (m == 8) ts = run_serial(8, EXPERT_BYTES, offs);  // matched serial control on identical offsets
      if (i < 0) { total_warm++; continue; }
      e[m][i] = t; total_expert++;
      if (m == 8) { ser[i] = ts; total_serial++; }
    }
    fprintf(stderr, "expert m=%d mean=%.0f us\n", m, ({ double s = 0; for (int i = 0; i < N; i++) s += e[m][i]; s / N; }));
  }
  int km[] = {1, 4, 8};
  for (int q = 0; q < 3; q++) { int m = km[q];
    for (int i = -W; i < N; i++) {
      if (now_ns() > deadline_ns) { fprintf(stderr, "FAIL: internal deadline exceeded\n"); exit(4); }
      for (int j = 0; j < m; j++) offs[j] = (xs64(&rs) % nbK) * ALIGN16K;
      double t = run_cohort(m, 4096, offs);
      if (i < 0) { total_warm++; continue; }
      k[m][i] = t; total_k4++;
    }
    fprintf(stderr, "k4 m=%d mean=%.1f us\n", m, ({ double s = 0; for (int i = 0; i < N; i++) s += k[m][i]; s / N; }));
  }

  pthread_mutex_lock(&mu); quit = 1; pthread_cond_broadcast(&go_cv); pthread_mutex_unlock(&mu);
  for (int i = 0; i < NT; i++) pthread_join(th[i], NULL);
  close(g_fd); unlink(path);
  getloadavg(la1, 3); iso(end, sizeof end);

  char osv[64] = "?", chip[128] = "?", hostn[128] = "?", model[64] = "?"; size_t sz = sizeof osv; sysctlbyname("kern.osproductversion", osv, &sz, NULL, 0);
  sz = sizeof chip; sysctlbyname("machdep.cpu.brand_string", chip, &sz, NULL, 0); gethostname(hostn, sizeof hostn);
  sz = sizeof model; sysctlbyname("hw.model", model, &sz, NULL, 0);
  uint64_t mem = 0; sz = sizeof mem; sysctlbyname("hw.memsize", &mem, &sz, NULL, 0);
  int ncpu = 0, npc = 0, nec = 0; sz = sizeof ncpu; sysctlbyname("hw.ncpu", &ncpu, &sz, NULL, 0);
  sz = sizeof npc; sysctlbyname("hw.perflevel0.logicalcpu", &npc, &sz, NULL, 0); sz = sizeof nec; sysctlbyname("hw.perflevel1.logicalcpu", &nec, &sz, NULL, 0);
  const char *ssha = getenv("COHORT_SRC_SHA"), *bsha = getenv("COHORT_BIN_SHA"), *comp = getenv("COHORT_COMPILER");
  const char *label = getenv("PROBE_HOST"); if (!label || !*label) label = hostn;  // run_cohort.sh passes m1-worker

  FILE *f = fopen(outp, "w");
  fprintf(f, "{\n  \"expert_bytes\": %llu,\n  \"k4_bytes\": 4096,\n  \"expert\": [\n", EXPERT_BYTES);
  for (int m = 1; m <= 8; m++) emit_row(f, m, e[m], N, m == 8);
  fprintf(f, "  ],\n  \"k4\": [\n");
  for (int q = 0; q < 3; q++) emit_row(f, km[q], k[km[q]], N, q == 2);
  fprintf(f, "  ],\n  \"serial8\": ");
  { // reuse emit_row but inline (no trailing comma/indent issues)
    double *c = malloc(N * sizeof(double)); memcpy(c, ser, N * sizeof(double)); qsort(c, N, sizeof(double), cmp_d);
    double sum = 0; for (int i = 0; i < N; i++) sum += c[i];
    fprintf(f, "{\"qd\": 8, \"batch_us_mean\": %.1f, \"batch_us_p90\": %.1f, \"samples_us\": [", sum / N, c[(size_t)(0.9 * (N - 1) + 0.5)]);
    for (int i = 0; i < N; i++) fprintf(f, "%.1f%s", ser[i], i + 1 < N ? ", " : ""); fprintf(f, "]},\n"); free(c); }
  fprintf(f, "  \"receipt\": {\n");
  fprintf(f, "    \"host\": \"%s\", \"hostname\": \"%s\", \"chip\": \"%s\", \"hw_model\": \"%s\", \"macos\": \"%s\", \"ram_bytes\": %llu, \"ncpu\": %d, \"perf_cores\": %d, \"eff_cores\": %d,\n",
          label, hostn, chip, model, osv, (unsigned long long)mem, ncpu, npc, nec);
  fprintf(f, "    \"start\": \"%s\", \"end\": \"%s\", \"load_avg_start\": [%.2f, %.2f, %.2f], \"load_avg_end\": [%.2f, %.2f, %.2f],\n", start, end, la0[0], la0[1], la0[2], la1[0], la1[1], la1[2]);
  fprintf(f, "    \"compiler\": \"%s\", \"source_sha256\": \"%s\", \"binary_sha256\": \"%s\",\n", comp ? comp : "", ssha ? ssha : "", bsha ? bsha : "");
  fprintf(f, "    \"seed\": %llu, \"cohorts_per_row\": %d, \"warmup_cohorts_per_row\": %d, \"measured_cohorts\": {\"expert\": %d, \"k4\": %d, \"serial8\": %d}, \"warmup_cohorts_total\": %d,\n", (unsigned long long)seed, N, W, total_expert, total_k4, total_serial, total_warm);
  fprintf(f, "    \"file_bytes\": %llu, \"read_alignment\": 16384, \"worker_threads\": %d, \"dispatch\": \"pthread condvar broadcast to 8 persistent workers; workers with tid < m read; batch = main timestamp before broadcast -> timestamp of last-finishing read (taken by that worker); main-thread wakeup after last completion excluded\",\n", (unsigned long long)FILE_BYTES, NT);
  fprintf(f, "    \"short_read_or_error_policy\": \"any short read or error aborts the run with exit 3 (none occurred; run completed)\",\n");
  fprintf(f, "    \"serial8\": \"main thread preads the same 8 offsets as the m=8 cohort, back to back, immediately after each m=8 cohort (interleaved pairs)\",\n");
  fprintf(f, "    \"cache\": {\"f_nocache_rc\": %d, \"method\": \"file written and read with F_NOCACHE; file re-created after the control so no pages from the buffered control remain\", \"cold_check_nocache_qd1_p50_us\": [%.0f, %.0f], \"buffered_control_qd1_p50_us\": [%.0f, %.0f]},\n", nc, cold1, cold2, ctl1, ctl2);
  fprintf(f, "    \"cleanup\": {\"temp_file_unlinked_by_program\": true}\n  }\n}\n");
  fclose(f);
  return 0;
}
