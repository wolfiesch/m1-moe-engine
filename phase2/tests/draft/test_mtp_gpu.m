/* Q4MTP (blk.40 on Metal) against the CPU double oracle (src/draft/mtp_oracle.c).
 *
 * Both sides decode the same packed MTP weights and the same native embedding / lm_head rows, so the
 * differences measured here are the Metal implementation (fp32 kernels, fp32 chain residuals) against
 * an independent double-precision graph written from the HF modeling code, not quantization.
 * Hidden inputs are the real layer-3 trunk output of the chat_sky fixture (8 rows) and Gaussian rows
 * with the same RMS; real final-layer parity belongs to the integrated target + draft run.
 *
 * usage: test_mtp_gpu METALLIB CONFIG_JSON PACK_DIR MTP_DIR FIXTURE_L03_DIR */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#import "../../../src/draft/mtp.h"
#include "../../../src/draft/mtp_oracle.h"

enum { Hid = MTP_HIDDEN, Flat = MTP_FLAT, MaxPos = 192 };

static int g_checks, g_failures;
#define CHECK(cond, ...)                                                                   \
    do {                                                                                   \
        g_checks++;                                                                        \
        if (!(cond)) {                                                                     \
            g_failures++;                                                                  \
            fprintf(stderr, "FAIL %s:%d: %s ", __FILE__, __LINE__, #cond);                \
            fprintf(stderr, "" __VA_ARGS__);                                               \
            fprintf(stderr, "\n");                                                         \
        }                                                                                  \
    } while (0)

/* ---- rig ---- */
static id<MTLDevice> g_dev;
static Q4MTP *g_mtp;
static mtp_matrix g_emb, g_lm;
static uint32_t g_vocab;
static id<MTLBuffer> g_hbuf; /* the borrowed target tile */
#define HBUF slice_of(g_hbuf)
static hc_slice slice_of(id<MTLBuffer> b) { return (hc_slice){b, 0}; }
static double g_eps, g_theta;
static float *g_h;           /* hidden rows by position [MaxPos][Flat] */
static uint32_t g_tok[MaxPos]; /* the token following each position */
static mtp_taps *g_taps;     /* oracle taps by position */
static mtp_oracle *g_orc;
static double *g_lg;         /* oracle logits */
static float *g_gl;          /* GPU logits */
static double g_rms_hidden;

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) {
    uint64_t x = (g_rng += 0x9E3779B97F4A7C15ull);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
static double gauss(void) {
    const double u = ((rnd() >> 11) + 0.5) / 9007199254740992.0, v = ((rnd() >> 11) + 0.5) / 9007199254740992.0;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static NSData *read_file(NSString *path) {
    NSData *d = [NSData dataWithContentsOfFile:path];
    if (!d) fprintf(stderr, "cannot read %s\n", path.fileSystemRepresentation);
    return d;
}

static float bf16(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static mtp_matrix matrix_of(const uint8_t *base, const q4_affine_view *v) {
    return (mtp_matrix){v->rows, v->cols, v->bits, base + v->q.offset, (const uint16_t *)(base + v->scale.offset),
                        (const uint16_t *)(base + v->bias.offset), NULL};
}

/* ---- comparison ---- */
typedef struct { double rel_max, rel_rms; } errs;
static errs diff_f(const float *g, const double *r, size_t n) {
    double dmax = 0, rmax = 0, d2 = 0, r2 = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = fabs((double)g[i] - r[i]);
        if (!(d <= dmax)) dmax = isnan(d) ? INFINITY : d;
        rmax = fmax(rmax, fabs(r[i]));
        d2 += d * d;
        r2 += r[i] * r[i];
    }
    return (errs){dmax / fmax(rmax, 1e-30), sqrt(d2 / fmax(r2, 1e-60))};
}
static double g_worst_act, g_worst_logit;
static void check_close(const char *what, errs e, double tol_max, double *worst) {
    printf("    %-34s rel_max %.3e  rel_rms %.3e\n", what, e.rel_max, e.rel_rms);
    if (worst && e.rel_max > *worst) *worst = e.rel_max;
    CHECK(e.rel_max < tol_max, "%s rel_max %.3e >= %.1e", what, e.rel_max, tol_max);
}
static const double kActTol = 5e-5, kLogitTol = 5e-5;

static const float *dbg(NSString *name) { return (const float *)g_mtp.debugBuffers[name].contents; }

static uint32_t host_argmax(const float *l, uint32_t n) {
    uint32_t best = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (isnan(l[i])) return i;
        if (l[i] > l[best]) best = i;
    }
    return best;
}

/* The oracle's greedy token and the head / logits comparison after a GPU step that produced `argmax`. */
static void check_head(const char *tag, const mtp_taps *t, uint32_t argmax) {
    char name[96];
    snprintf(name, sizeof(name), "%s head", tag);
    check_close(name, diff_f(dbg(@"head"), t->head, Hid), kActTol, &g_worst_act);
    mtp_oracle_logits(&g_lm, t->head, g_lg);
    snprintf(name, sizeof(name), "%s logits", tag);
    check_close(name, diff_f(g_gl, g_lg, g_vocab), kLogitTol, &g_worst_logit);
    CHECK(argmax == host_argmax(g_gl, g_vocab), "%s: kernel argmax %u != host argmax of its own logits %u", tag, argmax,
          host_argmax(g_gl, g_vocab));
    const uint32_t ref = mtp_argmax_f64(g_lg, g_vocab);
    double lo = INFINITY, hi = -INFINITY;
    for (uint32_t i = 0; i < g_vocab; ++i) lo = fmin(lo, g_lg[i]), hi = fmax(hi, g_lg[i]);
    const double margin = g_lg[ref] - g_lg[argmax];
    printf("    %-34s gpu %u oracle %u (margin %.3e of range %.2f)\n", "argmax", argmax, ref, margin, hi - lo);
    CHECK(argmax == ref || margin <= 1e-4 * (hi - lo), "%s: argmax %u vs oracle %u margin %.3e", tag, argmax, ref, margin);
}

/* ---- drivers ---- */
static void load_tile(uint32_t first, uint32_t n) { memcpy(g_hbuf.contents, g_h + (size_t)first * Flat, (size_t)n * Flat * 4); }

static void oracle_position(uint32_t p, uint32_t token, const float *h) {
    float e[Hid];
    mtp_matrix_decode_row(&g_emb, token, e);
    CHECK(mtp_oracle_len(g_orc) == p, "oracle at %u, expected %u", mtp_oracle_len(g_orc), p);
    CHECK(mtp_oracle_step(g_orc, e, h, &g_taps[p]) == 0, "oracle step %u", p);
}

static BOOL tile(uint32_t first, uint32_t n, uint32_t *argmax) {
    NSError *err = nil;
    load_tile(first, n);
    const BOOL ok = [g_mtp appendTile:&g_tok[first] count:n targetHidden:HBUF argmax:argmax logits:g_gl error:&err];
    if (!ok) fprintf(stderr, "appendTile(%u,%u) failed: %s\n", first, n, err.localizedDescription.UTF8String);
    return ok;
}

/* GPU tile of n rows at `first`, the oracle fed the same rows one position at a time. */
static uint32_t run_tile(const char *tag, uint32_t first, uint32_t n) {
    char name[96];
    uint32_t argmax = 0;
    for (uint32_t i = 0; i < n; ++i) oracle_position(first + i, g_tok[first + i], g_h + (size_t)(first + i) * Flat);
    const double t0 = now_ms();
    const BOOL ok = tile(first, n, &argmax);
    const double dt = now_ms() - t0;
    CHECK(ok, "%s: appendTile", tag);
    if (!ok) return 0;
    printf("  %s (n=%u at %u, %.1f ms)\n", tag, n, first, dt);
    CHECK(g_mtp.length == first + n, "length %u", g_mtp.length);
    CHECK(g_mtp.lastRows == n, "lastRows %u", g_mtp.lastRows);
    snprintf(name, sizeof(name), "fused [%u rows]", n);
    double *fused = malloc((size_t)n * Flat * sizeof(double)), *next = malloc((size_t)n * Flat * sizeof(double));
    for (uint32_t i = 0; i < n; ++i) {
        memcpy(fused + (size_t)i * Flat, g_taps[first + i].fused, Flat * sizeof(double));
        memcpy(next + (size_t)i * Flat, g_taps[first + i].next, Flat * sizeof(double));
    }
    check_close(name, diff_f(dbg(@"fused"), fused, (size_t)n * Flat), kActTol, &g_worst_act);
    snprintf(name, sizeof(name), "next [%u rows]", n);
    check_close(name, diff_f(dbg(@"next"), next, (size_t)n * Flat), kActTol, &g_worst_act);
    free(fused);
    free(next);
    check_head(tag, &g_taps[first + n - 1], argmax);
    return argmax;
}

static float *oracle_next_f32(uint32_t p) {
    static float h[Flat];
    for (uint32_t i = 0; i < Flat; ++i) h[i] = (float)g_taps[p].next[i];
    return h;
}

/* One chained row at position p; the oracle consumes its own previous residual. */
static uint32_t run_chain(const char *tag, uint32_t p, uint32_t token) {
    uint32_t argmax = 0;
    NSError *err = nil;
    oracle_position(p, token, oracle_next_f32(p - 1));
    const double t0 = now_ms();
    const BOOL ok = [g_mtp chainToken:token argmax:&argmax logits:g_gl error:&err];
    const double dt = now_ms() - t0;
    CHECK(ok, "%s: chainToken: %s", tag, err.localizedDescription.UTF8String);
    if (!ok) return 0;
    printf("  %s (pos %u, token %u, %.1f ms)\n", tag, p, token, dt);
    CHECK(g_mtp.length == p + 1, "length %u", g_mtp.length);
    check_close("next", diff_f(dbg(@"next"), g_taps[p].next, Flat), kActTol, &g_worst_act);
    check_head(tag, &g_taps[p], argmax);
    return argmax;
}

static void truncate_to(const char *tag, uint32_t len, uint32_t keep_pos_for_hist) {
    NSError *err = nil;
    if (mtp_oracle_len(g_orc) > len) mtp_oracle_rollback(g_orc, len);
    const double t0 = now_ms();
    const BOOL ok = [g_mtp truncateToLength:len error:&err];
    printf("  %s -> length %u (%.1f ms)\n", tag, len, now_ms() - t0);
    CHECK(ok, "%s: truncate: %s", tag, err.localizedDescription.UTF8String);
    CHECK(g_mtp.length == len, "length %u", g_mtp.length);
    if (keep_pos_for_hist != UINT32_MAX)
        check_close("chain state (hist row 0)", diff_f(dbg(@"hist"), g_taps[keep_pos_for_hist].next, Flat), kActTol, &g_worst_act);
}

static void reset(uint32_t cap) {
    NSError *err = nil;
    CHECK([g_mtp resetWithCapacity:cap error:&err], "reset(%u): %s", cap, err.localizedDescription.UTF8String);
    mtp_oracle_free(g_orc);
    g_orc = mtp_oracle_new(&g_mtp.weights->packed, MaxPos, g_eps, g_theta);
}

/* ---- scenarios ---- */
static void scenario_fixture(const char *dir) {
    printf("== real layer-3 hidden rows (chat_sky) ==\n");
    NSString *d = [NSString stringWithUTF8String:dir];
    NSData *payload = read_file([d stringByAppendingPathComponent:@"payload.bin"]);
    NSData *index = read_file([d stringByAppendingPathComponent:@"index.json"]);
    NSString *text = [[NSString alloc] initWithData:index encoding:NSUTF8StringEncoding];
    const BOOL layout = [text containsString:@"\"in.input_ids\": {\"dtype\":\"I64\",\"shape\":[8],\"offset\":0,"] &&
                        [text containsString:@"\"ref.hidden\": {\"dtype\":\"BF16\",\"shape\":[8,8192],\"offset\":131328,"];
    CHECK(layout && payload.length >= 262400, "fixture layout");
    if (!layout || payload.length < 262400) return;
    const uint8_t *p = payload.bytes;
    const int64_t *ids = (const int64_t *)p;
    const uint16_t *hid = (const uint16_t *)(p + 131328);
    double sum = 0;
    for (uint32_t r = 0; r < 8; ++r)
        for (uint32_t i = 0; i < Flat; ++i) {
            g_h[(size_t)r * Flat + i] = bf16(hid[(size_t)r * Flat + i]);
            sum += (double)g_h[(size_t)r * Flat + i] * g_h[(size_t)r * Flat + i];
        }
    g_rms_hidden = sqrt(sum / (8.0 * Flat));
    printf("  fixture hidden rms %.4f\n", g_rms_hidden);
    for (uint32_t r = 0; r < 8; ++r) g_tok[r] = r < 7 ? (uint32_t)ids[r + 1] : (uint32_t)ids[0];

    reset(64);
    uint32_t a = run_tile("fixture tile", 0, 7);
    float *first = malloc(g_vocab * sizeof(float));
    memcpy(first, g_gl, g_vocab * sizeof(float));
    /* A real draft chain: each chained token is the previous argmax. */
    uint32_t t = a;
    for (uint32_t k = 0; k < 3; ++k) t = run_chain("fixture chain", 7 + k, t);
    truncate_to("accept 1 of 3", 8, 7);
    /* determinism: the same tile after reset is bit identical */
    reset(64);
    uint32_t b = 0;
    CHECK(tile(0, 7, &b), "replay tile");
    CHECK(a == b && !memcmp(first, g_gl, g_vocab * sizeof(float)), "repeat run differs (argmax %u vs %u)", a, b);
    free(first);
    CHECK(g_mtp.length == 7, "length after replay");
}

static void scenario_random(void) {
    printf("== Gaussian hidden rows, tiles / chain / rollback / replay ==\n");
    for (uint32_t p = 0; p < MaxPos; ++p) {
        for (uint32_t i = 0; i < Flat; ++i) g_h[(size_t)p * Flat + i] = (float)(gauss() * g_rms_hidden);
        g_tok[p] = (uint32_t)(rnd() % g_vocab);
    }
    reset(300);
    uint32_t a = 0;
    a = run_tile("tile 1", 0, 1);
    a = run_tile("tile 6", 1, 6);
    a = run_tile("tile 32", 7, 32);
    a = run_tile("tile 3", 39, 3);
    CHECK(g_mtp.length == 42, "length");

    const uint32_t base = 42;
    uint32_t t = a;
    for (uint32_t k = 0; k < 4; ++k) t = run_chain("chain", base + k, t);       /* rows 42..45 */
    truncate_to("replay 2 of 4 (rollback + rebuild)", base + 2, base + 1);      /* hist row 0 = next of position 43 */
    run_chain("chain after replay", base + 2, (uint32_t)(rnd() % g_vocab));    /* row 44 */
    truncate_to("commit 3 chain rows", base + 3, UINT32_MAX);
    for (uint32_t i = 0; i < 5; ++i) g_tok[base + 3 + i] = (uint32_t)(rnd() % g_vocab);
    run_tile("tile 5 after commit", base + 3, 5);                               /* 45..49, base = 50 */

    for (uint32_t k = 0; k < 3; ++k) run_chain("chain", 50 + k, (uint32_t)(rnd() % g_vocab)); /* 50..52 */
    truncate_to("reject all (pure rollback)", 50, UINT32_MAX);
    run_chain("chain after rollback", 50, (uint32_t)(rnd() % g_vocab));
    run_chain("chain", 51, (uint32_t)(rnd() % g_vocab));
    CHECK(g_mtp.length == 52, "length");

    /* Errors that must leave the sequence usable. */
    NSError *err = nil;
    uint32_t out = 0;
    CHECK(![g_mtp truncateToLength:49 error:&err] && err, "truncate below the committed end must fail");
    CHECK(![g_mtp appendTile:g_tok count:1 targetHidden:HBUF argmax:&out logits:NULL error:&err],
          "appendTile with open chain rows must fail");
    CHECK(![g_mtp chainToken:g_vocab argmax:&out logits:NULL error:&err], "token outside the vocabulary");
    CHECK(g_mtp.length == 52, "failed calls changed the length");
    truncate_to("keep chain", 52, UINT32_MAX);
    CHECK(![g_mtp appendTile:g_tok count:0 targetHidden:HBUF argmax:&out logits:NULL error:&err], "empty tile");
    CHECK(![g_mtp appendTile:g_tok count:33 targetHidden:HBUF argmax:&out logits:NULL error:&err], "33-row tile");
    uint32_t bad[2] = {1, g_vocab};
    CHECK(![g_mtp appendTile:bad count:2 targetHidden:HBUF argmax:&out logits:NULL error:&err], "bad id in tile");
    id<MTLBuffer> small = [g_dev newBufferWithLength:Flat * 4 options:MTLResourceStorageModeShared];
    CHECK(![g_mtp appendTile:g_tok count:2 targetHidden:slice_of(small) argmax:&out logits:NULL error:&err], "hidden buffer too small");

    /* Chain depth and capacity limits. */
    reset(40);
    load_tile(0, 32);
    CHECK([g_mtp appendTile:g_tok count:32 targetHidden:HBUF argmax:&out logits:NULL error:&err], "fill 32/40");
    uint32_t c = out;
    for (uint32_t k = 0; k < 8; ++k) {
        CHECK([g_mtp chainToken:c argmax:&c logits:NULL error:&err], "chain %u", k);
    }
    CHECK(g_mtp.length == 40, "length 40");
    CHECK(![g_mtp chainToken:c argmax:&out logits:NULL error:&err], "ninth chain row / capacity");
    CHECK([g_mtp truncateToLength:32 error:&err], "reject all");
    CHECK([g_mtp appendTile:&g_tok[32] count:8 targetHidden:HBUF argmax:&out logits:NULL error:&err], "exactly fill");
    CHECK(![g_mtp appendTile:&g_tok[40] count:1 targetHidden:HBUF argmax:&out logits:NULL error:&err], "past capacity");
}

static void scenario_drift(const char *what, uint32_t first_row) {
    printf("== packed versus BF16 source weights (oracle only; %s) ==\n", what);
    mtp_oracle *src = mtp_oracle_new(&g_mtp.weights->source, MaxPos, g_eps, g_theta);
    mtp_oracle *pk = mtp_oracle_new(&g_mtp.weights->packed, MaxPos, g_eps, g_theta);
    static double lp[1 << 18], ls[1 << 18];
    int agree = 0, total = 0;
    double worst = 0;
    for (uint32_t c = 0; c < 4; ++c) {
        mtp_oracle_rollback(src, 0);
        mtp_oracle_rollback(pk, 0);
        static mtp_taps a, b;
        for (uint32_t p = 0; p < 3; ++p) {
            float e[Hid];
            mtp_matrix_decode_row(&g_emb, (uint32_t)(rnd() % g_vocab), e);
            const float *h = g_h + (size_t)(first_row + (c * 3 + p) % 8) * Flat;
            CHECK(!mtp_oracle_step(src, e, h, &a) && !mtp_oracle_step(pk, e, h, &b), "oracle step");
        }
        mtp_oracle_logits(&g_lm, a.head, ls);
        mtp_oracle_logits(&g_lm, b.head, lp);
        double dmax = 0, rmax = 0;
        for (uint32_t i = 0; i < g_vocab; ++i) dmax = fmax(dmax, fabs(ls[i] - lp[i])), rmax = fmax(rmax, fabs(ls[i]));
        worst = fmax(worst, dmax / rmax);
        total++;
        agree += mtp_argmax_f64(ls, g_vocab) == mtp_argmax_f64(lp, g_vocab);
    }
    printf("    logits rel_max packed vs BF16 %.3e, argmax agreement %d/%d\n", worst, agree, total);
    mtp_oracle_free(src);
    mtp_oracle_free(pk);
}

static void scenario_perf(void) {
    printf("== wall time (synchronous, includes lm_head + argmax) ==\n");
    uint32_t out = 0;
    NSError *err = nil;
    for (uint32_t n = 1; n <= 32; n *= 2) {
        double best = INFINITY;
        for (int rep = 0; rep < 5; ++rep) {
            CHECK([g_mtp resetWithCapacity:64 error:&err], "reset");
            load_tile(0, n);
            const double t0 = now_ms();
            CHECK([g_mtp appendTile:g_tok count:n targetHidden:HBUF argmax:&out logits:NULL error:&err], "tile");
            best = fmin(best, now_ms() - t0);
        }
        printf("    appendTile n=%-2u best of 5: %.2f ms\n", n, best);
    }
    CHECK([g_mtp resetWithCapacity:64 error:&err], "reset");
    load_tile(0, 8);
    CHECK([g_mtp appendTile:g_tok count:8 targetHidden:HBUF argmax:&out logits:NULL error:&err], "tile");
    double best = INFINITY, sum = 0;
    for (int rep = 0; rep < 5; ++rep) {
        uint32_t t = out;
        const double t0 = now_ms();
        for (int k = 0; k < 4; ++k) CHECK([g_mtp chainToken:t argmax:&t logits:NULL error:&err], "chain");
        const double dt = (now_ms() - t0) / 4;
        best = fmin(best, dt);
        sum += dt;
        CHECK([g_mtp truncateToLength:8 error:&err], "rollback");
    }
    printf("    chainToken best %.2f ms, mean %.2f ms (4-row chains)\n", best, sum / 5);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 6) {
            fprintf(stderr, "usage: test_mtp_gpu METALLIB CONFIG_JSON PACK_DIR MTP_DIR FIXTURE_L03_DIR\n");
            return 2;
        }
        g_dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [g_dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&err];
        NSData *cfgData = read_file(@(argv[2]));
        NSDictionary *cfg = cfgData ? [NSJSONSerialization JSONObjectWithData:cfgData options:0 error:nil][@"text_config"] : nil;
        if (!g_dev || !lib || !cfg) { fprintf(stderr, "setup failed: %s\n", err.localizedDescription.UTF8String); return 2; }
        g_eps = [cfg[@"rms_norm_eps"] doubleValue];
        g_theta = [cfg[@"rope_parameters"][@"rope_theta"] doubleValue];

        packfmt *pack = NULL;
        char msg[256] = "";
        if (packfmt_open(argv[3], &pack, msg, sizeof(msg)) != PACKFMT_OK) { fprintf(stderr, "pack: %s\n", msg); return 2; }
        packfmt_resident_view ev, lv;
        if (packfmt_resident(pack, "model.language_model.embed_tokens.weight", &ev) != PACKFMT_OK || !ev.is_affine ||
            packfmt_resident(pack, "lm_head.weight", &lv) != PACKFMT_OK || !lv.is_affine) {
            fprintf(stderr, "pack lacks native embed_tokens / lm_head\n");
            return 2;
        }
        struct stat st;
        fstat(ev.fd, &st);
        const size_t page = (size_t)getpagesize(), bytes = ((size_t)st.st_size + page - 1) / page * page;
        void *map = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE, ev.fd, 0);
        if (map == MAP_FAILED) { perror("mmap resident"); return 2; }
        id<MTLBuffer> resident = [g_dev newBufferWithBytesNoCopy:map length:bytes options:MTLResourceStorageModeShared deallocator:nil];
        if (!resident) { fprintf(stderr, "cannot wrap resident.bin\n"); return 2; }
        g_emb = matrix_of(map, &ev.affine);
        g_lm = matrix_of(map, &lv.affine);
        g_vocab = lv.affine.rows;

        const double t0 = now_ms();
        g_mtp = [[Q4MTP alloc] initWithDevice:g_dev queue:[g_dev newCommandQueue] library:lib mtpDirectory:@(argv[4]) config:cfg
                                    embedding:resident embedView:ev.affine lmHead:resident lmHeadView:lv.affine error:&err];
        if (!g_mtp) { fprintf(stderr, "Q4MTP init: %s\n", err.localizedDescription.UTF8String); return 1; }
        printf("Q4MTP ready in %.0f ms (vocab %u, embed bits %u, lm_head bits %u)\n", now_ms() - t0, g_vocab, ev.affine.bits,
               lv.affine.bits);

        g_hbuf = [g_dev newBufferWithLength:32 * Flat * 4 options:MTLResourceStorageModeShared];
        g_h = malloc((size_t)MaxPos * Flat * sizeof(float));
        g_taps = calloc(MaxPos, sizeof(mtp_taps));
        g_lg = malloc((size_t)g_vocab * sizeof(double));
        g_gl = malloc((size_t)g_vocab * sizeof(float));

        scenario_fixture(argv[5]);
        scenario_drift("real layer-3 hidden rows", 0);
        scenario_random();
        scenario_drift("Gaussian hidden rows", 60);
        scenario_perf();

        printf("worst activation rel_max %.3e, worst logits rel_max %.3e\n", g_worst_act, g_worst_logit);
        printf("test_mtp_gpu: %d checks, %d failures\n", g_checks, g_failures);
        packfmt_close(pack);
        return g_failures ? 1 : 0;
    }
}
