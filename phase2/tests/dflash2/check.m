/* Q4DFlash2 device witness (pure Metal drafter) - GPU side.
 *
 * usage: check METALLIB PACK_DIR DFLASH2_DIR DATA_DIR OUT_DIR [verify_sha=1 [HEAD_MODE [PACKED_DRAFT_DIR BITS]]]
 * (HEAD_MODE: `default` (FP32 MMA head) or `scalar-head` (pre-MMA control);
 * PACKED_DRAFT_DIR BITS also run the fused gate/up checks on that packed draft)
 *
 * DATA_DIR comes from `compare.py gen`: scenarios.json + one tap-feature file per scenario
 * ([tap 5][T][2048] FP32, tap order = target layers 20,24,28,32,36). This program
 *   1. loads the pinned DFlash2 checkpoint (SHA-256 verified) and the target's resident Q4 embed/lm_head,
 *   2. feeds every scenario through appendContext/proposeAnchor and dumps the raw witnesses (rings,
 *      per-layer activations, final rows, logits, top-16, gate, scores, walk) to OUT_DIR/<scenario>/,
 *   3. checks the host contract without any oracle (rejections leave state unchanged, idempotent
 *      overlap, stateless propose, argument validation, reset),
 *   4. drives the df2_attention kernel directly with q=0,k=0 (uniform softmax) and one-hot values to
 *      read the exact per-row visibility set (context window, ctx_start, ring wrap, block causality).
 * `compare.py verify` then compares the dumps against an independent float64 oracle.
 * Exit 0 = every host-side check passed; numerics are judged by compare.py. */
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

#include "../../../include/q4_contract.h"
#import "../../../src/draft/dflash2.h"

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

enum { H = 2048, NTap = 5, Vocab = 248320 };

static id<MTLDevice> g_dev;
static id<MTLLibrary> g_lib;
static id<MTLBuffer> g_resident;
static q4_affine_view g_ev, g_lv;
static NSString *g_weights;
static BOOL g_sha = YES;

static uint64_t g_rng = 0x2545F4914F6CDD1Dull;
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

/* ---------------------------------------------------------------- helpers */

static Q4DFlash2 *make_drafter(NSError **err) {
    return [[Q4DFlash2 alloc] initWithDevice:g_dev
                                       queue:[g_dev newCommandQueue]
                                     library:g_lib
                            weightsDirectory:g_weights
                                verifySHA256:g_sha
                                   embedding:g_resident
                                   embedView:g_ev
                                      lmHead:g_resident
                                  lmHeadView:g_lv
                                       error:err];
}

/* Five tap buffers [n][2048] FP32 copied from feats[tap][T][2048] rows [from, from+n). */
static NSArray<id<MTLBuffer>> *tap_buffers(const float *feats, uint32_t T, uint32_t from, uint32_t n) {
    NSMutableArray *a = [NSMutableArray array];
    for (uint32_t k = 0; k < NTap; ++k)
        [a addObject:[g_dev newBufferWithBytes:feats + ((size_t)k * T + from) * H length:(size_t)n * H * 4
                                       options:MTLResourceStorageModeShared]];
    return a;
}

static q4_dflash2_target_taps make_taps(NSArray<id<MTLBuffer>> *bufs, uint32_t first, uint32_t n) {
    q4_dflash2_target_taps t = {.feature = Q4_DFLASH2_FEATURE_HC_MIXED_ATTN_READ, .firstToken = first, .tokenCount = n,
                                .hiddenSize = H, .committed = YES};
    static const uint32_t layers[NTap] = {20, 24, 28, 32, 36};
    for (uint32_t k = 0; k < NTap; ++k) {
        t.layers[k] = layers[k];
        t.reads[k] = (hc_slice){bufs[k], 0};
    }
    return t;
}

static NSArray<id<MTLBuffer>> *random_taps(uint32_t n) {
    NSMutableArray *a = [NSMutableArray array];
    for (uint32_t k = 0; k < NTap; ++k) {
        id<MTLBuffer> b = [g_dev newBufferWithLength:(size_t)n * H * 4 options:MTLResourceStorageModeShared];
        float *p = b.contents;
        for (size_t i = 0; i < (size_t)n * H; ++i) p[i] = (float)gauss();
        [a addObject:b];
    }
    return a;
}

/* FNV-1a over both rings (20 MB). */
static uint64_t ring_hash(Q4DFlash2 *d) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (NSString *n in @[ @"ring_k", @"ring_v" ]) {
        id<MTLBuffer> b = d.debugBuffers[n];
        const uint64_t *p = b.contents;
        for (size_t i = 0; i < b.length / 8; ++i) h = (h ^ p[i]) * 0x100000001b3ull;
    }
    return h;
}
static uint64_t buf_hash(Q4DFlash2 *d, NSString *name) {
    id<MTLBuffer> b = d.debugBuffers[name];
    uint64_t h = 0xcbf29ce484222325ull;
    const uint64_t *p = b.contents;
    for (size_t i = 0; i < b.length / 8; ++i) h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
}

static void expect_reject_append(Q4DFlash2 *d, const q4_dflash2_target_taps *t, const char *label, NSString *needle) {
    const uint32_t len = d.contextLength, st = d.contextStart;
    const uint64_t h = ring_hash(d);
    NSError *err = nil;
    uint32_t ap = 77;
    const BOOL ok = [d appendContext:t appended:&ap error:&err];
    CHECK(!ok && err, "%s: expected rejection", label);
    CHECK(ap == 0, "%s: appended = %u after rejection", label, ap);
    CHECK(d.contextLength == len && d.contextStart == st, "%s: context moved to [%u,%u)", label, d.contextStart, d.contextLength);
    CHECK(ring_hash(d) == h, "%s: ring contents changed by a rejected append", label);
    if (needle) CHECK([err.localizedDescription containsString:needle], "%s: message '%s' lacks '%s'", label,
                      err.localizedDescription.UTF8String, needle.UTF8String);
    printf("    rejected %-34s -> %s\n", label, err.localizedDescription.UTF8String);
}

static void expect_reject_propose(Q4DFlash2 *d, uint32_t anchor, uint32_t count, const char *label) {
    const uint32_t len = d.contextLength;
    const uint64_t h = ring_hash(d);
    uint32_t tok[8] = {0};
    NSError *err = nil;
    const BOOL ok = [d proposeAnchor:anchor count:count tokens:tok error:&err];
    CHECK(!ok && err, "%s: expected rejection", label);
    CHECK(d.contextLength == len && ring_hash(d) == h, "%s: state changed by a rejected propose", label);
    printf("    rejected %-34s -> %s\n", label, err.localizedDescription.UTF8String);
}

static NSString *g_out;
static void dump(NSString *dir, NSString *file, const void *p, size_t n) {
    NSData *d = [NSData dataWithBytesNoCopy:(void *)p length:n freeWhenDone:NO];
    if (![d writeToFile:[dir stringByAppendingPathComponent:file] atomically:NO]) {
        g_failures++;
        fprintf(stderr, "FAIL: cannot write %s/%s\n", dir.UTF8String, file.UTF8String);
    }
}

/* The witnesses of a propose, with the byte count of the part a propose with 7 proposals defines. */
static const struct { const char *key; size_t bytes; } kDump[] = {
    {"ring_k", (size_t)5 * 2048 * 256 * 4}, {"ring_v", (size_t)5 * 2048 * 256 * 4}, {"layer_x", (size_t)5 * 8 * H * 4},
    {"final", (size_t)8 * H * 4},           {"logits", (size_t)7 * Vocab * 4},        {"cand_ids", 7 * 16 * 4},
    {"cand_logits", 7 * 16 * 4},            {"gate", 7 * 256 * 4},                    {"scores", (size_t)7 * 16 * 16 * 4},
    {"walk", 16 * 4},                       {"status", 16},                           {"emb", (size_t)8 * H * 4}};

/* ---------------------------------------------------------------- scenarios -> dumps */

static void run_scenario(Q4DFlash2 *d, NSDictionary *sc, NSString *dataDir) {
    NSString *name = sc[@"name"];
    const uint32_t T = [sc[@"total"] unsignedIntValue], first = [sc[@"first_token"] unsignedIntValue];
    const uint32_t anchor = [sc[@"anchor_token"] unsignedIntValue], count = [sc[@"count"] unsignedIntValue];
    NSData *feats = [NSData dataWithContentsOfFile:[dataDir stringByAppendingPathComponent:sc[@"feats"]]];
    printf("== scenario %s: T=%u first=%u appends=%s anchor=%u count=%u\n", name.UTF8String, T, first,
           [[sc[@"appends"] componentsJoinedByString:@","] UTF8String], anchor, count);
    if (feats.length != (size_t)NTap * T * H * 4) {
        CHECK(NO, "%s: feature file has %lu bytes, expected %zu", name.UTF8String, (unsigned long)feats.length,
              (size_t)NTap * T * H * 4);
        return;
    }
    NSError *err = nil;
    CHECK([d resetWithError:&err], "reset: %s", err.localizedDescription.UTF8String);
    CHECK(d.contextLength == 0, "reset leaves contextLength %u", d.contextLength);
    uint32_t off = 0;
    NSMutableArray *appendSeconds = [NSMutableArray array];
    for (NSNumber *nn in sc[@"appends"]) {
        const uint32_t n = nn.unsignedIntValue;
        NSArray *bufs = tap_buffers(feats.bytes, T, off, n);
        q4_dflash2_target_taps taps = make_taps(bufs, first + off, n);
        uint32_t got = ~0u;
        const BOOL ok = [d appendContext:&taps appended:&got error:&err];
        CHECK(ok, "append [%u,%u): %s", first + off, first + off + n, err.localizedDescription.UTF8String);
        CHECK(got == n, "append reported %u rows, expected %u", got, n);
        [appendSeconds addObject:@(d.lastAppendGPUSeconds)];
        off += n;
    }
    CHECK(d.contextLength == first + T && d.contextStart == first, "context [%u,%u) expected [%u,%u)", d.contextStart,
          d.contextLength, first, first + T);
    uint32_t tokens[8] = {0};
    const uint64_t floatBefore = d.floatMMAHeadDispatches;
    const BOOL ok = [d proposeAnchor:anchor count:count tokens:tokens error:&err];
    CHECK(ok, "propose: %s", err.localizedDescription.UTF8String);
    if (!ok) return;
    const uint64_t floatDispatched = d.floatMMAHeadDispatches - floatBefore;
    CHECK(floatDispatched == (d.floatMMAHead && d.floatMMAHeadAvailable && count >= 4 ? 1u : 0u),
          "FP32 MMA head dispatches for count %u: %llu", count, (unsigned long long)floatDispatched);
    printf("   tokens:");
    for (uint32_t i = 0; i < count; ++i) printf(" %u", tokens[i]);
    printf("\n   gpu seconds (single observation): appends %s propose %.6f\n",
           [[appendSeconds componentsJoinedByString:@","] UTF8String], d.lastProposeGPUSeconds);

    NSString *dir = [g_out stringByAppendingPathComponent:name];
    [[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
    for (size_t i = 0; i < sizeof kDump / sizeof kDump[0]; ++i) {
        id<MTLBuffer> b = d.debugBuffers[@(kDump[i].key)];
        CHECK(b && b.length >= kDump[i].bytes, "debug buffer %s missing or short", kDump[i].key);
        if (b && b.length >= kDump[i].bytes) dump(dir, [@(kDump[i].key) stringByAppendingString:@".bin"], b.contents, kDump[i].bytes);
    }
    NSMutableArray *tk = [NSMutableArray array];
    for (uint32_t i = 0; i < count; ++i) [tk addObject:@(tokens[i])];
    NSDictionary *meta = @{
        @"name" : name, @"context_start" : @(d.contextStart), @"context_length" : @(d.contextLength),
        @"ring_capacity" : @(d.ringCapacity), @"vocab" : @(d.vocabSize), @"anchor_token" : @(anchor), @"count" : @(count),
        @"tokens" : tk, @"append_gpu_seconds" : appendSeconds, @"propose_gpu_seconds" : @(d.lastProposeGPUSeconds),
        @"float_mma_head_dispatched" : @(floatDispatched),
        @"non_finite_logits" : @(((const uint32_t *)d.debugBuffers[@"status"].contents)[0]),
    };
    [[NSJSONSerialization dataWithJSONObject:meta options:NSJSONWritingPrettyPrinted error:nil]
        writeToFile:[dir stringByAppendingPathComponent:@"meta.json"] atomically:NO];

    if (T > d.ringCapacity && [sc[@"appends"] count] > 1) {
        /* The wrapped fixture also exercises a single streaming macro-chunk.
         * Compare every K/V byte and the proposal with the multi-append oracle. */
        const uint64_t ref = ring_hash(d);
        CHECK([d resetWithError:&err], "reset before single append");
        NSArray *all = tap_buffers(feats.bytes, T, 0, T);
        q4_dflash2_target_taps taps = make_taps(all, first, T);
        uint32_t got = 0, single[8] = {0};
        CHECK([d appendContext:&taps appended:&got error:&err] && got == T &&
              d.contextLength == first + T && d.contextStart == first, "single append lost logical context");
        CHECK(ring_hash(d) == ref, "single append changed wrapped K/V");
        CHECK([d proposeAnchor:anchor count:count tokens:single error:&err] &&
              !memcmp(single, tokens, count * sizeof *tokens), "single append changed proposal");
    }
}

/* ---------------------------------------------------------------- host-contract checks (no oracle) */

static void host_contract(void) {
    printf("== host contract (random taps, no oracle)\n");
    NSError *err = nil;
    Q4DFlash2 *d = make_drafter(&err);
    if (!d) {
        CHECK(NO, "init: %s", err.localizedDescription.UTF8String);
        return;
    }
    CHECK(d.ringCapacity == 2048 && d.vocabSize == Vocab, "ring %u vocab %u", d.ringCapacity, d.vocabSize);

    /* propose before any context */
    expect_reject_propose(d, 760, 7, "propose before any context");

    const uint32_t N = 50;
    NSArray *taps50 = random_taps(N);
    /* sub-tiles are rows of one logical stream: tile A = rows [0,37), tile B = rows [30,50) */
    NSMutableArray *tileA = [NSMutableArray array], *tileB = [NSMutableArray array];
    for (uint32_t k = 0; k < NTap; ++k) {
        id<MTLBuffer> full = taps50[k];
        [tileA addObject:[g_dev newBufferWithBytes:full.contents length:(size_t)37 * H * 4 options:MTLResourceStorageModeShared]];
        [tileB addObject:[g_dev newBufferWithBytes:(const float *)full.contents + (size_t)30 * H length:(size_t)20 * H * 4
                                           options:MTLResourceStorageModeShared]];
    }

    /* reference: one 50-row append */
    q4_dflash2_target_taps whole = make_taps(taps50, 100, N);
    uint32_t ap = 0;
    CHECK([d appendContext:&whole appended:&ap error:&err] && ap == N && d.contextStart == 100 && d.contextLength == 150,
          "single append: %s", err.localizedDescription.UTF8String);
    const uint64_t refRing = ring_hash(d);
    uint32_t refTok[8] = {0};
    CHECK([d proposeAnchor:5 count:7 tokens:refTok error:&err], "ref propose: %s", err.localizedDescription.UTF8String);
    const uint64_t refFinal = buf_hash(d, @"final");

    /* tile A, then overlapping tile B: 7 held rows skipped, 13 new */
    CHECK([d resetWithError:&err] && d.contextLength == 0 && d.contextStart == 0, "reset");
    q4_dflash2_target_taps ta = make_taps(tileA, 100, 37), tb = make_taps(tileB, 130, 20);
    CHECK([d appendContext:&ta appended:&ap error:&err] && ap == 37, "tile A: appended %u", ap);
    CHECK(d.contextLength == 137 && d.contextStart == 100, "tile A context [%u,%u)", d.contextStart, d.contextLength);
    expect_reject_propose(d, Vocab, 7, "anchor == vocab");
    expect_reject_propose(d, 5, 0, "count 0");
    expect_reject_propose(d, 5, 8, "count 8");
    {
        /* republishing a held committed tile is a no-op: appended 0, nothing changes */
        const uint64_t h = ring_hash(d);
        q4_dflash2_target_taps held = make_taps(tileA, 100, 37);
        ap = 99;
        CHECK([d appendContext:&held appended:&ap error:&err] && ap == 0 && d.contextLength == 137 && ring_hash(d) == h,
              "idempotent republish: appended %u", ap);
        q4_dflash2_target_taps inner = make_taps(@[ taps50[0], taps50[1], taps50[2], taps50[3], taps50[4] ], 100, 20);
        ap = 99;
        CHECK([d appendContext:&inner appended:&ap error:&err] && ap == 0 && ring_hash(d) == h, "idempotent inner republish");
    }
    ap = 0;
    CHECK([d appendContext:&tb appended:&ap error:&err], "tile B: %s", err.localizedDescription.UTF8String);
    CHECK(ap == 13, "overlapping tile B appended %u rows, expected 13", ap);
    CHECK(d.contextLength == 150 && d.contextStart == 100, "after overlap context [%u,%u)", d.contextStart, d.contextLength);
    CHECK(ring_hash(d) == refRing, "ring after tile A + overlapping tile B differs bitwise from one 50-row append");
    uint32_t tok[8] = {0};
    CHECK([d proposeAnchor:5 count:7 tokens:tok error:&err], "propose: %s", err.localizedDescription.UTF8String);
    CHECK(memcmp(tok, refTok, 7 * 4) == 0 && buf_hash(d, @"final") == refFinal, "propose after overlap differs from single append");
    printf("    overlap append: %u new rows, ring bitwise equal to a single append: %s\n", ap, ring_hash(d) == refRing ? "yes" : "NO");

    /* stateless propose; repeat equal; count prefix */
    {
        const uint64_t h = ring_hash(d), fin = buf_hash(d, @"final"), lg = buf_hash(d, @"logits");
        uint32_t t7[8] = {0}, t3[8] = {0}, t7b[8] = {0};
        CHECK([d proposeAnchor:77 count:7 tokens:t7 error:&err], "propose a");
        CHECK([d proposeAnchor:77 count:7 tokens:t7b error:&err], "propose b");
        CHECK(memcmp(t7, t7b, 28) == 0, "repeated propose differs");
        CHECK([d proposeAnchor:77 count:3 tokens:t3 error:&err], "propose count 3");
        CHECK(memcmp(t3, t7, 12) == 0, "count-3 tokens are not a prefix of the count-7 tokens");
        for (uint32_t c = 1; c <= 7; ++c) {
            uint32_t tc[8] = {0};
            CHECK([d proposeAnchor:77 count:c tokens:tc error:&err] && memcmp(tc, t7, c * 4) == 0, "count %u not a prefix", c);
        }
        CHECK(ring_hash(d) == h, "propose changed the rings");
        CHECK(d.contextLength == 150 && d.contextStart == 100, "propose changed the context window");
        (void)fin;
        (void)lg;
        /* a different anchor changes the block but not the context */
        uint32_t t8[8] = {0};
        CHECK([d proposeAnchor:Vocab - 1 count:7 tokens:t8 error:&err], "anchor vocab-1: %s", err.localizedDescription.UTF8String);
        CHECK(ring_hash(d) == h, "propose(vocab-1) changed the rings");
    }

    /* rejected appends leave everything untouched */
    {
        NSArray *good = tileB;
        q4_dflash2_target_taps t = make_taps(good, 150, 20);
        t.feature = 0;
        expect_reject_append(d, &t, "feature != HC mixed attn read", @"feature");
        t = make_taps(good, 150, 20);
        t.committed = NO;
        expect_reject_append(d, &t, "tentative (committed == NO)", @"tentative");
        t = make_taps(good, 150, 20);
        t.hiddenSize = 1024;
        expect_reject_append(d, &t, "hiddenSize 1024", @"hidden size");
        t = make_taps(good, 150, 20);
        t.tokenCount = 0;
        expect_reject_append(d, &t, "tokenCount 0", @"empty");
        t = make_taps(good, 150, 20);
        t.layers[0] = 19;
        expect_reject_append(d, &t, "layers[0] = 19 (not id+1)", @"layer");
        t = make_taps(good, 150, 20);
        t.layers[4] = 35;
        expect_reject_append(d, &t, "layers[4] = 35", @"layer");
        t = make_taps(good, 150, 20);
        t.reads[3].buffer = nil;
        expect_reject_append(d, &t, "null read buffer (slot 3)", @"slot 3");
        t = make_taps(good, 150, 20);
        id<MTLBuffer> shortRead = [g_dev newBufferWithLength:(size_t)19 * H * 4 options:MTLResourceStorageModeShared];
        t.reads[1].buffer = shortRead; /* unsafe_unretained field: shortRead keeps it alive */
        expect_reject_append(d, &t, "read buffer one row short (slot 1)", @"slot 1");
        t = make_taps(good, 150, 20);
        t.reads[2].offset = 4;
        expect_reject_append(d, &t, "offset pushes read past buffer", @"slot 2");
        t = make_taps(good, 152, 20);
        expect_reject_append(d, &t, "gap: first 152, context ends 150", @"gap");
        t = make_taps(good, 99, 20);
        expect_reject_append(d, &t, "starts before contextStart (99<100)", @"before");
        expect_reject_append(d, NULL, "NULL taps", @"taps");
    }
    /* still usable after every rejection; a contiguous append works and moves the window */
    {
        q4_dflash2_target_taps t = make_taps(tileB, 150, 20);
        CHECK([d appendContext:&t appended:&ap error:&err] && ap == 20 && d.contextLength == 170, "append after rejections: %s",
              err.localizedDescription.UTF8String);
        CHECK([d proposeAnchor:9 count:7 tokens:tok error:&err], "propose after rejections");
    }

    /* reset clears */
    CHECK([d resetWithError:&err] && d.contextLength == 0 && d.contextStart == 0, "reset");
    expect_reject_propose(d, 5, 7, "propose after reset");
    {
        /* first append after reset defines contextStart again */
        q4_dflash2_target_taps t = make_taps(tileB, 4000, 20);
        CHECK([d appendContext:&t appended:&ap error:&err] && ap == 20 && d.contextStart == 4000 && d.contextLength == 4020,
              "restart at 4000: [%u,%u)", d.contextStart, d.contextLength);
        CHECK([d proposeAnchor:9 count:7 tokens:tok error:&err], "propose at 4020");
    }
}

/* ---------------------------------------------------------------- round fusion, concurrent dispatch, fused gate/up */

static uint64_t witness_hash(Q4DFlash2 *d) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < sizeof kDump / sizeof kDump[0]; ++i) {
        const uint64_t *p = d.debugBuffers[@(kDump[i].key)].contents;
        for (size_t j = 0; j < kDump[i].bytes / 8; ++j) h = (h ^ p[j]) * 0x100000001b3ull;
    }
    return h;
}

enum { FBase = 100, FBaseRows = 50 };

typedef struct {
    uint64_t ring, witness;
    uint32_t tokens[8], appended, start, length, dispatches, levels;
    uint64_t fused, projections;
} Round;

/* Reset, append rows [100,150), then rows [first, first+n) and a propose: either as two calls or as one combined call. */
static BOOL do_round(Q4DFlash2 *d, NSArray *base, NSArray *extra, uint32_t first, uint32_t n, uint32_t anchor, uint32_t count,
                     BOOL combined, BOOL wantAppended, Round *r) {
    NSError *err = nil;
    memset(r, 0, sizeof *r);
    uint32_t ap = 0;
    q4_dflash2_target_taps tb = make_taps(base, FBase, FBaseRows);
    if (![d resetWithError:&err] || ![d appendContext:&tb appended:&ap error:&err] || ap != FBaseRows) {
        CHECK(NO, "round setup: %s", err.localizedDescription.UTF8String);
        return NO;
    }
    const uint64_t fusedBefore = d.fusedGateUpSiluDispatches, projBefore = d.packedProjectionDispatches;
    q4_dflash2_target_taps tx = make_taps(extra, first, n);
    uint32_t *appended = wantAppended ? &r->appended : NULL;
    BOOL ok;
    if (combined) {
        ok = [d appendContext:&tx appended:appended thenProposeAnchor:anchor count:count tokens:r->tokens error:&err];
    } else {
        ok = [d appendContext:&tx appended:appended error:&err];
        if (ok) ok = [d proposeAnchor:anchor count:count tokens:r->tokens error:&err];
    }
    CHECK(ok, "%s round (first %u, %u rows): %s", combined ? "combined" : "sequential", first, n, err.localizedDescription.UTF8String);
    if (!ok) return NO;
    r->start = d.contextStart;
    r->length = d.contextLength;
    r->dispatches = d.lastPassDispatches;
    r->levels = d.lastPassLevels;
    r->fused = d.fusedGateUpSiluDispatches - fusedBefore;
    r->projections = d.packedProjectionDispatches - projBefore;
    r->ring = ring_hash(d);
    r->witness = witness_hash(d);
    return YES;
}

static void expect_reject_combined(Q4DFlash2 *d, const q4_dflash2_target_taps *t, uint32_t anchor, uint32_t count, const char *label,
                                   NSString *needle) {
    const uint32_t len = d.contextLength, st = d.contextStart;
    const uint64_t ring = ring_hash(d), wit = witness_hash(d);
    uint32_t tok[8] = {0}, ap = 77;
    NSError *err = nil;
    const BOOL ok = [d appendContext:t appended:&ap thenProposeAnchor:anchor count:count tokens:tok error:&err];
    CHECK(!ok && err, "combined %s: expected rejection", label);
    CHECK(ap == 0, "combined %s: appended = %u after rejection", label, ap);
    CHECK(d.contextLength == len && d.contextStart == st, "combined %s: context moved to [%u,%u)", label, d.contextStart, d.contextLength);
    CHECK(ring_hash(d) == ring && witness_hash(d) == wit, "combined %s: a rejected call touched the rings or witnesses", label);
    if (needle) CHECK([err.localizedDescription containsString:needle], "combined %s: message '%s' lacks '%s'", label,
                      err.localizedDescription.UTF8String, needle.UTF8String);
    printf("    rejected combined %-30s -> %s\n", label, err.localizedDescription.UTF8String);
}

static void fusion_contract(Q4DFlash2 *d, const char *variant, BOOL packed) {
    printf("== round fusion / concurrent dispatch%s (%s)\n", packed ? " / fused gate-up" : "", variant);
    NSArray *base = random_taps(FBaseRows), *extra = random_taps(80);
    static const struct { const char *name; uint32_t first, n; } kCases[] = {
        {"1 row", 150, 1},       {"2 rows", 150, 2},      {"7 rows", 150, 7},       {"8 rows", 150, 8},      {"9 rows", 150, 9},
        {"33 rows", 150, 33},    {"64 rows", 150, 64},    {"65 rows (standalone first)", 150, 65},
        {"20 rows, 10 held", 140, 20},                    {"20 rows, all held", 120, 20}};
    enum { NCases = sizeof kCases / sizeof kCases[0], Nine = 4 };
    const uint32_t anchor = 760;
    Round ref[NCases];
    uint32_t fusedBound = d.maxFusedAppendRows;
    CHECK(fusedBound == 64, "maxFusedAppendRows %u", fusedBound);
    d.concurrentDispatch = YES;
    d.fusedGateUp = YES;

    /* Reference: two calls, concurrent, fused gate/up. Every other variant must match it bitwise. */
    for (int c = 0; c < NCases; ++c) {
        if (!do_round(d, base, extra, kCases[c].first, kCases[c].n, anchor, 7, NO, YES, &ref[c])) return;
        const uint32_t end = kCases[c].first + kCases[c].n, expectedRows = end > 150 ? end - 150 : 0;
        CHECK(ref[c].appended == expectedRows && ref[c].length == (end > 150 ? end : 150) && ref[c].start == FBase,
              "%s: appended %u (expected %u), context [%u,%u)", kCases[c].name, ref[c].appended, expectedRows, ref[c].start, ref[c].length);
        CHECK(ref[c].dispatches > 0 && ref[c].levels > 0 && ref[c].levels < ref[c].dispatches,
              "%s: propose pass has %u dispatches in %u levels, expected overlap", kCases[c].name, ref[c].dispatches, ref[c].levels);
        CHECK(ref[c].fused == (packed ? 5u : 0u), "%s: %llu fused gate/up dispatches", kCases[c].name, ref[c].fused);
    }
    printf("    propose pass: %u dispatches in %u dependency levels (concurrent)\n", ref[Nine].dispatches, ref[Nine].levels);

    uint32_t combinedDispatches = 0;
    for (int conc = 1; conc >= 0; --conc) {
        for (int fused = 1; fused >= (packed ? 0 : 1); --fused) {
            d.concurrentDispatch = conc;
            d.fusedGateUp = fused;
            for (int c = 0; c < NCases; ++c) {
                for (int combined = 0; combined < 2; ++combined) {
                    Round r;
                    if (!do_round(d, base, extra, kCases[c].first, kCases[c].n, anchor, 7, combined, YES, &r)) continue;
                    const char *nm = kCases[c].name;
                    CHECK(!memcmp(r.tokens, ref[c].tokens, 7 * 4), "%s conc=%d fused=%d combined=%d: tokens differ", nm, conc, fused, combined);
                    CHECK(r.ring == ref[c].ring, "%s conc=%d fused=%d combined=%d: ring contents differ", nm, conc, fused, combined);
                    CHECK(r.witness == ref[c].witness, "%s conc=%d fused=%d combined=%d: witnesses differ bitwise", nm, conc, fused, combined);
                    CHECK(r.appended == ref[c].appended && r.start == ref[c].start && r.length == ref[c].length,
                          "%s conc=%d fused=%d combined=%d: appended %u [%u,%u) vs %u [%u,%u)", nm, conc, fused, combined, r.appended, r.start,
                          r.length, ref[c].appended, ref[c].start, ref[c].length);
                    if (!conc) CHECK(r.levels == r.dispatches, "%s serial: %u levels for %u dispatches", nm, r.levels, r.dispatches);
                    if (packed) {
                        CHECK(r.fused == (fused ? 5u : 0u), "%s fused=%d: %llu fused dispatches", nm, fused, r.fused);
                        CHECK(r.projections == ref[c].projections, "%s fused=%d: %llu packed projections vs %llu", nm, fused, r.projections,
                              ref[c].projections);
                    }
                    if (combined && conc && fused && kCases[c].n == 9) combinedDispatches = r.dispatches;
                }
            }
        }
    }
    printf("    combined 9-row round pass: %u dispatches (propose alone %u); %d cases x concurrent/serial%s x one/two calls bitwise equal\n",
           combinedDispatches, ref[Nine].dispatches, (int)NCases, packed ? " x fused/unfused" : "");
    CHECK(combinedDispatches > ref[Nine].dispatches, "combined pass %u dispatches is not larger than a propose %u", combinedDispatches,
          ref[Nine].dispatches);

    /* The propose count: one call or two, tokens are the first `count` of the 7-proposal walk. */
    d.concurrentDispatch = YES;
    d.fusedGateUp = YES;
    for (uint32_t cnt = 1; cnt <= 7; ++cnt)
        for (int combined = 0; combined < 2; ++combined) {
            Round r;
            if (do_round(d, base, extra, 150, 9, anchor, cnt, combined, NO, &r))
                CHECK(!memcmp(r.tokens, ref[Nine].tokens, cnt * 4) && r.length == 159, "count %u combined=%d: tokens or context differ", cnt, combined);
        }

    /* Repeated identical rounds: any race between concurrent dispatches shows up as a differing witness. */
    {
        int bad = 0;
        for (int i = 0; i < 24; ++i) {
            Round r;
            if (!do_round(d, base, extra, 150, 9, anchor, 7, i & 1, YES, &r)) break;
            bad += r.witness != ref[Nine].witness || r.ring != ref[Nine].ring || memcmp(r.tokens, ref[Nine].tokens, 28);
        }
        CHECK(!bad, "%d of 24 repeated concurrent rounds differ from the reference", bad);
    }

    /* A rejected combined call changes nothing, including the append it carries. */
    {
        Round r;
        if (!do_round(d, base, extra, 150, 9, anchor, 7, NO, YES, &r)) return;
        q4_dflash2_target_taps t = make_taps(extra, 159, 9);
        expect_reject_combined(d, &t, anchor, 0, "count 0", nil);
        expect_reject_combined(d, &t, anchor, 8, "count 8", nil);
        expect_reject_combined(d, &t, Vocab, 7, "anchor == vocab", nil);
        t = make_taps(extra, 159, 9); t.feature = 0;
        expect_reject_combined(d, &t, anchor, 7, "feature != HC mixed attn read", @"feature");
        t = make_taps(extra, 159, 9); t.committed = NO;
        expect_reject_combined(d, &t, anchor, 7, "tentative (committed == NO)", @"tentative");
        t = make_taps(extra, 159, 9); t.hiddenSize = 1024;
        expect_reject_combined(d, &t, anchor, 7, "hiddenSize 1024", @"hidden size");
        t = make_taps(extra, 159, 9); t.tokenCount = 0;
        expect_reject_combined(d, &t, anchor, 7, "tokenCount 0", @"empty");
        t = make_taps(extra, 159, 9); t.layers[4] = 35;
        expect_reject_combined(d, &t, anchor, 7, "layers[4] = 35", @"layer");
        t = make_taps(extra, 159, 9); t.reads[3].buffer = nil;
        expect_reject_combined(d, &t, anchor, 7, "null read buffer (slot 3)", @"slot 3");
        t = make_taps(extra, 161, 9);
        expect_reject_combined(d, &t, anchor, 7, "gap: first 161, context ends 159", @"gap");
        t = make_taps(extra, 99, 20);
        expect_reject_combined(d, &t, anchor, 7, "starts before contextStart", @"before");
        expect_reject_combined(d, NULL, anchor, 7, "NULL taps", @"taps");
        /* Validation failures leave the object usable: the same combined call now succeeds, on tap rows 9...17. */
        t = make_taps(extra, 159, 9);
        for (int k = 0; k < NTap; ++k) t.reads[k].offset = (NSUInteger)9 * H * 4;
        uint32_t tok[8] = {0}, ap = 0;
        NSError *err = nil;
        CHECK([d appendContext:&t appended:&ap thenProposeAnchor:anchor count:7 tokens:tok error:&err] && ap == 9 && d.contextLength == 168,
              "combined after rejections: %s", err.localizedDescription.UTF8String);
        const uint64_t afterRing = ring_hash(d), afterWitness = witness_hash(d);
        /* the same 18 rows [150,168) in one two-call round must give the same rings, witnesses and tokens */
        Round seq;
        if (do_round(d, base, extra, 150, 18, anchor, 7, NO, YES, &seq))
            CHECK(!memcmp(seq.tokens, tok, 28) && seq.ring == afterRing && seq.witness == afterWitness,
                  "combined after rejections differs from one 18-row two-call round");
        /* An empty drafter holds no rows, so no tile can be all-held there: the tile starts the context, and the combined call
         * must equal reset + appendContext + proposeAnchor exactly. The propose alone still needs a context. */
        CHECK([d resetWithError:&err], "reset");
        t = make_taps(extra, 100, 9);
        uint32_t tokC[8] = {0}, apC = 77, tokS[8] = {0}, apS = 77, tokN[8] = {0};
        CHECK(![d proposeAnchor:anchor count:7 tokens:tokN error:&err] && err, "propose on an empty drafter: expected rejection");
        CHECK([d appendContext:&t appended:&apC thenProposeAnchor:anchor count:7 tokens:tokC error:&err] && apC == 9 &&
                  d.contextStart == 100 && d.contextLength == 109,
              "combined on an empty drafter: %s appended %u context [%u,%u)", err.localizedDescription.UTF8String, apC, d.contextStart,
              d.contextLength);
        const uint64_t emptyRing = ring_hash(d), emptyWitness = witness_hash(d);
        CHECK([d resetWithError:&err], "reset");
        CHECK([d appendContext:&t appended:&apS error:&err] && [d proposeAnchor:anchor count:7 tokens:tokS error:&err] && apS == 9,
              "two calls on an empty drafter: %s", err.localizedDescription.UTF8String);
        CHECK(!memcmp(tokS, tokC, 28) && ring_hash(d) == emptyRing && witness_hash(d) == emptyWitness,
              "combined call on an empty drafter differs from reset + append + propose");
    }
    d.concurrentDispatch = YES;
    d.fusedGateUp = YES;
}

/* ---------------------------------------------------------------- df2_attention visibility probe */

static void probe_case(id<MTLComputePipelineState> pso, const char *label, uint32_t pos0, uint32_t cstart, const uint32_t *keys,
                       uint32_t nkeys) {
    enum { R = 8, Ring = 2048, KV = 256 };
    const uint32_t held_lo = MAX(cstart, pos0 > Ring ? pos0 - Ring : 0);
    id<MTLBuffer> bq = [g_dev newBufferWithLength:R * H * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bk = [g_dev newBufferWithLength:R * KV * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bv = [g_dev newBufferWithLength:R * KV * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> rk = [g_dev newBufferWithLength:(size_t)Ring * KV * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> rv = [g_dev newBufferWithLength:(size_t)Ring * KV * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [g_dev newBufferWithLength:R * H * 4 options:MTLResourceStorageModeShared];
    memset(bq.contents, 0, bq.length), memset(bk.contents, 0, bk.length), memset(bv.contents, 0, bv.length);
    memset(rk.contents, 0, rk.length), memset(rv.contents, 0, rv.length), memset(bo.contents, 0xFF, bo.length);
    float *rvp = rv.contents, *bvp = bv.contents;
    /* slots whose position is outside the held range carry a huge sentinel in dim 127 of both kv heads */
    BOOL held[Ring] = {0};
    for (uint32_t kp = held_lo; kp < pos0; ++kp) held[kp % Ring] = YES;
    for (uint32_t s = 0; s < Ring; ++s)
        if (!held[s]) rvp[(size_t)s * KV + 127] = 1e6f, rvp[(size_t)s * KV + 128 + 127] = 1e6f;
    for (uint32_t j = 0; j < nkeys; ++j) {
        CHECK(keys[j] >= held_lo && keys[j] < pos0, "%s: probe key %u is not held", label, keys[j]);
        rvp[(size_t)(keys[j] % Ring) * KV + j] = 1.0f;                    /* kv head 0: dim j <-> key j */
        rvp[(size_t)(keys[j] % Ring) * KV + 128 + (nkeys - 1 - j)] = 1.0f; /* kv head 1: reversed */
    }
    for (uint32_t c = 0; c < R; ++c) bvp[c * KV + 100 + c] = 1.0f, bvp[c * KV + 128 + 110 + c] = 1.0f;

    struct { uint32_t pos0, ctx_start, ring_mod, window; float scale; uint32_t pad[3]; } args = {pos0, cstart, Ring, 2048, 0.088388347648f, {0}};
    id<MTLCommandQueue> q = [g_dev newCommandQueue];
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    [e setComputePipelineState:pso];
    id<MTLBuffer> bufs[6] = {bq, bk, bv, rk, rv, bo};
    for (int i = 0; i < 6; ++i) [e setBuffer:bufs[i] offset:0 atIndex:i];
    [e setBytes:&args length:sizeof args atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(16, R, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    CHECK(cmd.status == MTLCommandBufferStatusCompleted, "%s: attention probe failed: %s", label, cmd.error.localizedDescription.UTF8String);

    const float *out = bo.contents;
    int bad = 0;
    double worst = 0;
    int visible_cells = 0, hidden_cells = 0;
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t qpos = pos0 + r;
        const uint32_t lo = MAX(MAX(cstart, qpos >= 2047 ? qpos - 2047 : 0), 0u);
        const uint32_t nctx = pos0 > lo ? pos0 - lo : 0;
        const double inv = 1.0 / (double)(nctx + r + 1);
        for (uint32_t h = 0; h < 16; ++h) {
            for (uint32_t dim = 0; dim < 128; ++dim) {
                /* dim < nkeys: the probe key mapped to that dim (head 0: dim j <-> key j; head 1: reversed);
                 * dims 100+c / 110+c: block key c (head 0 / head 1); everything else (sentinel dim 127 too): 0 */
                const uint32_t blockBase = h < 8 ? 100 : 110;
                double want = 0;
                if (dim < nkeys) {
                    const uint32_t kp = keys[h < 8 ? dim : nkeys - 1 - dim];
                    want = (kp >= cstart && kp < pos0 && kp + 2048 > qpos) ? inv : 0;
                } else if (dim >= blockBase && dim < blockBase + R) {
                    want = (dim - blockBase <= r) ? inv : 0;
                }
                const double got = out[(size_t)r * H + h * 128 + dim];
                const double err = want == 0 ? fabs(got) : fabs(got - want) / want;
                const double tol = want == 0 ? 1e-7 : 1e-5;
                worst = fmax(worst, want == 0 ? 0 : err);
                if (want == 0) hidden_cells++; else visible_cells++;
                if (!(err <= tol)) {
                    if (bad++ < 6)
                        fprintf(stderr, "  %s: row %u head %u dim %u: got %.9g want %.9g\n", label, r, h, dim, got, want);
                }
            }
        }
    }
    CHECK(bad == 0, "%s: %d attention cells disagree with the mask model", label, bad);
    printf("    %-44s pos0=%-5u ctx_start=%-5u cells visible %d hidden %d  max rel err (visible) %.2e  %s\n", label, pos0, cstart,
           visible_cells, hidden_cells, worst, bad ? "MISMATCH" : "ok");
}

static void attention_probe(void) {
    printf("== df2_attention visibility probe (q=0,k=0: uniform softmax over the visible set; one-hot values)\n");
    id<MTLFunction> f = [g_lib newFunctionWithName:@"df2_attention"];
    NSError *err = nil;
    id<MTLComputePipelineState> pso = f ? [g_dev newComputePipelineStateWithFunction:f error:&err] : nil;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < 256) {
        CHECK(NO, "df2_attention pipeline unavailable: %s", err.localizedDescription.UTF8String);
        return;
    }
    /* A: wrapped ring, window binds on every row: keys pos0-2048+j (j=0..9) straddle each row's bound */
    {
        const uint32_t pos0 = 4101;
        uint32_t keys[18];
        for (uint32_t j = 0; j < 10; ++j) keys[j] = pos0 - 2048 + j;
        const uint32_t more[] = {pos0 - 1, pos0 - 2, pos0 - 8, pos0 - 100, pos0 - 1024, pos0 - 1500, pos0 - 1999, pos0 - 2030};
        for (uint32_t j = 0; j < 8; ++j) keys[10 + j] = more[j];
        probe_case(pso, "A window binds, ring wrapped", pos0, 0, keys, 18);
    }
    /* B: context of 2041 positions: only row 7 reaches distance 2048 at key 0 */
    {
        const uint32_t keys[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 1000, 2038, 2039, 2040};
        probe_case(pso, "B 2041 positions: row 7 loses key 0", 2041, 0, keys, 13);
        const uint32_t keys40[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 1000, 2037, 2038, 2039};
        probe_case(pso, "B' 2040 positions: everything visible", 2040, 0, keys40, 13);
    }
    /* C: short context starting mid-ring; slots outside [ctx_start,pos0) hold a sentinel */
    {
        const uint32_t keys[] = {40, 41, 42, 60, 98, 99};
        probe_case(pso, "C ctx_start=40 pos0=100", 100, 40, keys, 6);
    }
    /* D: context starts at a large position (rope offset case); held slots 904..943 */
    {
        const uint32_t keys[] = {5000, 5001, 5002, 5020, 5038, 5039};
        probe_case(pso, "D ctx_start=5000 pos0=5040", 5040, 5000, keys, 6);
    }
    /* E: ctx_start above the window bound */
    {
        const uint32_t keys[] = {2500, 2501, 2502, 2503, 2800, 2998, 2999};
        probe_case(pso, "E ctx_start=2500 pos0=3000 (< window)", 3000, 2500, keys, 7);
    }
    /* F: ctx_start inside the window: ctx_start binds for early rows, the window never does */
    {
        const uint32_t keys[] = {2100, 2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108, 2109};
        probe_case(pso, "F ctx_start=2100 pos0=4100 window bound 2052", 4100, 2100, keys, 10);
    }
    /* G: no context at all: block causality only */
    {
        const uint32_t none[] = {0};
        probe_case(pso, "G empty context (block causal only)", 100, 100, none, 0);
    }
}

/* ---------------------------------------------------------------- main */

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 6) {
            fprintf(stderr, "usage: check METALLIB PACK_DIR DFLASH2_DIR DATA_DIR OUT_DIR [verify_sha=1 [HEAD_MODE [PACKED_DRAFT_DIR BITS]]]\n");
            return 2;
        }
        if (argc > 6) g_sha = atoi(argv[6]) != 0;
        g_dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        g_lib = g_dev ? [g_dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&err] : nil;
        if (!g_dev || !g_lib) {
            fprintf(stderr, "setup failed: %s\n", err.localizedDescription.UTF8String);
            return 2;
        }
        g_weights = @(argv[3]);
        NSString *dataDir = @(argv[4]);
        g_out = @(argv[5]);
        [[NSFileManager defaultManager] createDirectoryAtPath:g_out withIntermediateDirectories:YES attributes:nil error:nil];
        printf("device: %s\n", g_dev.name.UTF8String);

        packfmt *pack = NULL;
        char msg[256] = "";
        if (packfmt_open(argv[2], &pack, msg, sizeof msg) != PACKFMT_OK) {
            fprintf(stderr, "pack: %s\n", msg);
            return 2;
        }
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
        if (map == MAP_FAILED) {
            perror("mmap resident");
            return 2;
        }
        g_resident = [g_dev newBufferWithBytesNoCopy:map length:bytes options:MTLResourceStorageModeShared deallocator:nil];
        if (!g_resident) {
            fprintf(stderr, "cannot wrap resident.bin\n");
            return 2;
        }
        g_ev = ev.affine;
        g_lv = lv.affine;

        NSData *sj = [NSData dataWithContentsOfFile:[dataDir stringByAppendingPathComponent:@"scenarios.json"]];
        NSDictionary *spec = sj ? [NSJSONSerialization JSONObjectWithData:sj options:0 error:nil] : nil;
        if (!spec) {
            fprintf(stderr, "cannot read %s/scenarios.json (run compare.py gen)\n", dataDir.UTF8String);
            return 2;
        }

        Q4DFlash2 *d = make_drafter(&err);
        if (!d) {
            fprintf(stderr, "Q4DFlash2 init: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        /* argv[7]: omitted or "default" = the default FP32 MMA head; "scalar-head" = the pre-MMA scalar control. */
        const BOOL scalarHead = argc > 7 && !strcmp(argv[7], "scalar-head");
        if (argc > 7 && !scalarHead && strcmp(argv[7], "default")) {
            fprintf(stderr, "unknown head mode '%s' (expected default or scalar-head)\n", argv[7]);
            return 2;
        }
        const BOOL floatHead = !scalarHead;
        if (scalarHead) d.floatMMAHead = NO;
        const BOOL deviceMMA = [g_dev.name isEqualToString:@"Apple M4 Pro"] || [g_dev.name isEqualToString:@"Apple M5 Pro"];
        const BOOL floatExpected = deviceMMA && [g_lib.functionNames containsObject:@"df2_head_mma_q4"];
        CHECK(d.floatMMAHeadAvailable == floatExpected, "FP32 MMA head available=%d, expected %d on %s", d.floatMMAHeadAvailable,
              floatExpected, g_dev.name.UTF8String);
        printf("MMA head: fp32 available=%d enabled=%d (%s)\n", d.floatMMAHeadAvailable, d.floatMMAHead,
               scalarHead ? "scalar head control" : "default FP32 MMA head");
        printf("loaded DFlash2 weights %s (sha256 %s), target embed_tokens/lm_head in place from %s\n", g_weights.UTF8String,
               g_sha ? "verified" : "NOT verified", [@(argv[2]) lastPathComponent].UTF8String);
        for (NSDictionary *sc in spec[@"scenarios"]) run_scenario(d, sc, dataDir);
        CHECK(floatHead ? (!floatExpected || d.floatMMAHeadDispatches > 0) : d.floatMMAHeadDispatches == 0,
              "FP32 MMA head dispatches after the scenarios: %llu", (unsigned long long)d.floatMMAHeadDispatches);
        printf("FP32 MMA head dispatches over the scenarios: %llu\n", (unsigned long long)d.floatMMAHeadDispatches);
        host_contract();
        fusion_contract(d, "BF16 weights", NO);
        if (argc > 9) {
            Q4DFlash2 *pd = [[Q4DFlash2 alloc] initWithDevice:g_dev queue:[g_dev newCommandQueue] library:g_lib weightsDirectory:nil
                                                 verifySHA256:NO packedDirectory:@(argv[8]) bits:(unsigned)atoi(argv[9]) batchedHead:NO
                                                    embedding:g_resident embedView:g_ev lmHead:g_resident lmHeadView:g_lv error:&err];
            if (!pd) {
                fprintf(stderr, "packed Q4DFlash2 init: %s\n", err.localizedDescription.UTF8String);
                return 1;
            }
            fusion_contract(pd, [NSString stringWithFormat:@"packed %s-bit weights", argv[9]].UTF8String, YES);
        } else {
            printf("== SKIP packed fused gate/up checks: no PACKED_DRAFT_DIR BITS given\n");
        }
        attention_probe();
        printf("%d checks, %d failures\n", g_checks, g_failures);
        packfmt_close(pack);
        return g_failures ? 1 : 0;
    }
}
