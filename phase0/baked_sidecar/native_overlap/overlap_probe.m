// overlap_probe.m -- native all-Metal MoE block vs split (GPU routed experts || ANE shared expert), real L00.
//
// usage: overlap_probe METALLIB STAGED_DIR S [ITERS [WARMUP]]        one JSON object on stdout, diagnostics on stderr
//
// STAGED_DIR holds manifest.json + payload.bin written by run.py: only the L00 MoE tensors (router, shared expert,
// shared-expert gate, the referenced routed-expert planes) and the independent packed oracle tensors moe.*.
// The 8 real oracle rows are tiled to S rows when S > 8 (a controlled input, labelled as such in the JSON).
#pragma STDC FP_CONTRACT OFF
#include <libproc.h>
#include <sys/resource.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "../../../src/ane_baked/overlap.h"
#include "../../../src/ane_baked/swiglu.h"

// ----------------------------------------------------------------------------------------------- preset thresholds
// Written before this harness was first run; not tuned on its output.
static const double kNativeMaxAbs = 1e-4, kNativeRelL2 = 3e-5;                 // repo packed-math budget (phase2 fixture_test)
static const double kAneL2 = 1e-2, kAneAtolFrac = 0.1, kAneRtol = 0.02;        // ANE shared contribution (same rule as the baked-sidecar receipt)
static const double kCombL2 = 5e-3, kCombAtolFrac = 0.05, kCombRtol = 0.02;    // combined split output
static const double kClockSlackNs = 2e6;                                       // GPU/CPU clock-base sanity slack

static NSString *gFailure = nil;

// ----------------------------------------------------------------------------------------------- json helpers
static id jr(double v, int digits) {
    if (!isfinite(v)) return [NSNull null];
    double s = pow(10.0, digits);
    return @(round(v * s) / s);
}
static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}
static NSMutableDictionary *dist(const double *v, size_t n, int digits) {
    NSMutableDictionary *o = [NSMutableDictionary dictionary];
    o[@"n"] = @(n);
    NSMutableArray *raw = [NSMutableArray arrayWithCapacity:n];
    for (size_t i = 0; i < n; ++i) [raw addObject:jr(v[i], digits)];
    o[@"samples"] = raw;
    if (!n) return o;
    double *s = malloc(n * sizeof(double));
    memcpy(s, v, n * sizeof(double));
    qsort(s, n, sizeof(double), cmpd);
    double sum = 0;
    for (size_t i = 0; i < n; ++i) sum += s[i];
    #define Q(q) jr(s[(size_t)floor((q) * (double)(n - 1) + 0.5)], digits)
    o[@"min"] = jr(s[0], digits); o[@"p10"] = Q(0.10); o[@"p50"] = Q(0.50); o[@"p90"] = Q(0.90);
    o[@"p99"] = Q(0.99); o[@"max"] = jr(s[n - 1], digits); o[@"mean"] = jr(sum / (double)n, digits);
    #undef Q
    free(s);
    return o;
}
static double median_of(const double *v, size_t n) {
    if (!n) return NAN;
    double *s = malloc(n * sizeof(double));
    memcpy(s, v, n * sizeof(double));
    qsort(s, n, sizeof(double), cmpd);
    double m = s[(size_t)floor(0.5 * (double)(n - 1) + 0.5)];
    free(s);
    return m;
}

static void say(const char *format, ...) __attribute__((format(printf, 1, 2)));
static void say(const char *format, ...) {
    va_list args;
    va_start(args, format);
    vfprintf(stderr, format, args);
    fputc('\n', stderr);
    va_end(args);
}

// ----------------------------------------------------------------------------------------------- staged data
static NSDictionary *gTensors = nil;
static const uint8_t *gPayload = NULL;
static NSData *gPayloadData = nil;

typedef struct { const uint8_t *data; size_t bytes; } Blob;

static NSString *sha256_hex(const void *data, size_t bytes) {
    uint8_t d[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data, (CC_LONG)bytes, d);
    NSMutableString *s = [NSMutableString string];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) [s appendFormat:@"%02x", d[i]];
    return s;
}

static BOOL stage_open(NSString *dir, NSMutableDictionary *R, NSString **err) {
    NSData *m = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"manifest.json"]];
    if (!m) { *err = @"manifest.json missing"; return NO; }
    NSDictionary *doc = [NSJSONSerialization JSONObjectWithData:m options:0 error:nil];
    gTensors = doc[@"tensors"];
    if (![doc isKindOfClass:[NSDictionary class]] || ![gTensors isKindOfClass:[NSDictionary class]]) { *err = @"manifest.json malformed"; return NO; }
    gPayloadData = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"payload.bin"]
                                          options:NSDataReadingMappedIfSafe error:nil];
    if (!gPayloadData) { *err = @"payload.bin missing"; return NO; }
    gPayload = gPayloadData.bytes;
    if ([doc[@"payload_bytes"] unsignedLongLongValue] != gPayloadData.length) { *err = @"payload.bin size differs from manifest"; return NO; }
    NSUInteger verified = 0, bytes = 0;
    for (NSString *name in gTensors) {
        NSDictionary *t = gTensors[name];
        size_t off = [t[@"offset"] unsignedLongValue], n = [t[@"bytes"] unsignedLongValue];
        if (off > gPayloadData.length || n > gPayloadData.length - off) { *err = [@"tensor out of range: " stringByAppendingString:name]; return NO; }
        if (![sha256_hex(gPayload + off, n) isEqualToString:t[@"sha256"]]) { *err = [@"sha256 mismatch: " stringByAppendingString:name]; return NO; }
        ++verified; bytes += n;
    }
    R[@"staged"] = @{@"tensors_verified_sha256": @(verified), @"tensor_bytes": @(bytes),
                     @"payload_sha256": doc[@"payload_sha256"] ?: [NSNull null],
                     @"fixture_payload_sha256": doc[@"source_fixture_payload_sha256"] ?: [NSNull null],
                     @"oracle_payload_sha256": doc[@"source_oracle_payload_sha256"] ?: [NSNull null],
                     @"experts": doc[@"experts"] ?: [NSNull null]};
    return YES;
}

static BOOL blob(const char *name, size_t expected_bytes, Blob *out) {
    NSDictionary *t = gTensors[[NSString stringWithUTF8String:name]];
    if (!t) { gFailure = [NSString stringWithFormat:@"staged tensor missing: %s", name]; return NO; }
    size_t n = [t[@"bytes"] unsignedLongValue];
    if (expected_bytes && n != expected_bytes) { gFailure = [NSString stringWithFormat:@"%s: %zu bytes, expected %zu", name, n, expected_bytes]; return NO; }
    out->data = gPayload + [t[@"offset"] unsignedLongValue];
    out->bytes = n;
    return YES;
}

// ----------------------------------------------------------------------------------------------- pack layouts
// Mirrors phase2/tests/moe/support.h (resident_layout / expert_layout) for the L00 shape.
static q4_range reserve(NSUInteger *cursor, q4_u64 bytes, NSUInteger alignment) {
    *cursor = (*cursor + alignment - 1) & ~(alignment - 1);
    q4_range range = {*cursor, bytes};
    *cursor += bytes;
    return range;
}
static q4_affine_view affine_layout(NSUInteger *cursor, q4_u32 rows, q4_u32 cols, q4_u32 bits) {
    q4_u64 n = (q4_u64)rows * cols;
    q4_u64 meta = n / Q4_GROUP_SIZE * sizeof(q4_f16_bits);
    q4_u64 codes = n * bits / 8;
    q4_range q = reserve(cursor, codes, codes >= (1u << 20) ? Q4_FILE_PAGE_BYTES : 256);
    q4_range scale = reserve(cursor, meta, 256);
    q4_range bias = reserve(cursor, meta, 256);
    return (q4_affine_view){rows, cols, bits, Q4_GROUP_SIZE, q, scale, bias};
}
static moe_resident_views resident_layout(NSUInteger *cursor, moe_shape s) {
    moe_resident_views v;
    v.router = affine_layout(cursor, s.experts, s.hidden, 8);
    v.shared_gate = affine_layout(cursor, s.shared_intermediate, s.hidden, 4);
    v.shared_up = affine_layout(cursor, s.shared_intermediate, s.hidden, 4);
    v.shared_down = affine_layout(cursor, s.hidden, s.shared_intermediate, 4);
    v.shared_router = affine_layout(cursor, 1, s.hidden, 4);
    return v;
}
static moe_expert_view expert_layout(NSUInteger *cursor, moe_shape s) {
    reserve(cursor, 0, Q4_FILE_PAGE_BYTES);
    moe_expert_view v;
    v.gate_up = affine_layout(cursor, 2 * s.intermediate, s.hidden, 4);
    v.down = affine_layout(cursor, s.hidden, s.intermediate, 4);
    reserve(cursor, 0, Q4_FILE_PAGE_BYTES);
    return v;
}
static BOOL copy_affine(const char *base, q4_affine_view v, id<MTLBuffer> dest) {
    const char *suffix[] = {"q", "scale", "bias"};
    q4_range range[] = {v.q, v.scale, v.bias};
    char name[160];
    for (int i = 0; i < 3; ++i) {
        snprintf(name, sizeof name, "%s.%s", base, suffix[i]);
        Blob b;
        if (!blob(name, range[i].bytes, &b)) return NO;
        memcpy((uint8_t *)dest.contents + range[i].offset, b.data, range[i].bytes);
    }
    return YES;
}

// w = fp32(q*scale) + bias in fp32 per 64-column group, rounded to fp16 (RNE); same rule as the baked-sidecar receipt.
static uint16_t *decode_fp16(const char *base, q4_u32 rows, q4_u32 cols) {
    char name[160];
    Blob q, s, b;
    snprintf(name, sizeof name, "%s.q", base);
    if (!blob(name, (size_t)rows * cols / 2, &q)) return NULL;
    snprintf(name, sizeof name, "%s.scale", base);
    if (!blob(name, (size_t)rows * cols / 64 * 2, &s)) return NULL;
    snprintf(name, sizeof name, "%s.bias", base);
    if (!blob(name, (size_t)rows * cols / 64 * 2, &b)) return NULL;
    uint16_t *out = malloc((size_t)rows * cols * sizeof(uint16_t));
    const _Float16 *sc = (const _Float16 *)s.data, *bi = (const _Float16 *)b.data;
    size_t groups = cols / 64;
    for (size_t r = 0; r < rows; ++r)
        for (size_t g = 0; g < groups; ++g) {
            float scale = (float)sc[r * groups + g], bias = (float)bi[r * groups + g];
            for (size_t e = 0; e < 64; ++e) {
                size_t idx = r * cols + g * 64 + e;
                uint8_t byte = q.data[idx / 2];
                float code = (float)((idx & 1) ? byte >> 4 : byte & 15);
                float prod = code * scale;
                float w = prod + bias;
                _Float16 h = (_Float16)w;
                memcpy(&out[idx], &h, 2);
            }
        }
    return out;
}

// ----------------------------------------------------------------------------------------------- comparison
typedef struct {
    double maxabs, rel_l2, rms_ref, max_rel_floored;
    size_t violations, nonfinite, n;
    // descriptive only (no pass/fail rule uses these): |err|/ref_rms quantiles, violations among the first `rows`
    // tokens (distinct inputs), and where the worst element sits
    double q50, q99, q999;
    size_t violations_first_rows, worst_t, worst_c;
    double worst_got, worst_ref;
} Cmp;

static int cmp_float(const void *x, const void *y) {
    float a = *(const float *)x, b = *(const float *)y;
    return (a > b) - (a < b);
}

// a[t*H+c] against ref[(t%rows)*H+c]
static Cmp compare(const float *a, const float *ref, size_t S, size_t rows, size_t H, double atol_frac, double rtol) {
    Cmp r = {0};
    r.n = S * H;
    double sq = 0, nr = 0;
    for (size_t i = 0; i < S * H; ++i) {
        double e = ref[(i / H % rows) * H + i % H];
        nr += e * e;
    }
    r.rms_ref = sqrt(nr / (double)(S * H));
    float *dev = malloc(S * H * sizeof(float));
    size_t nd = 0;
    for (size_t t = 0; t < S; ++t)
        for (size_t c = 0; c < H; ++c) {
            double x = a[t * H + c], e = ref[(t % rows) * H + c];
            if (!isfinite(x)) { r.nonfinite++; continue; }
            double d = fabs(x - e);
            if (d > r.maxabs) { r.maxabs = d; r.worst_t = t; r.worst_c = c; r.worst_got = x; r.worst_ref = e; }
            sq += d * d;
            if (dev) dev[nd++] = (float)(d / (r.rms_ref > 0 ? r.rms_ref : 1));
            if (d > atol_frac * r.rms_ref + rtol * fabs(e)) { r.violations++; if (t < rows) r.violations_first_rows++; }
            double rel = d / fmax(fabs(e), 0.01 * r.rms_ref);
            if (rel > r.max_rel_floored) r.max_rel_floored = rel;
        }
    r.rel_l2 = nr > 0 ? sqrt(sq / nr) : sqrt(sq);
    if (dev && nd) {
        qsort(dev, nd, sizeof(float), cmp_float);
        r.q50 = dev[nd / 2];
        r.q99 = dev[(size_t)((double)(nd - 1) * 0.99)];
        r.q999 = dev[(size_t)((double)(nd - 1) * 0.999)];
    }
    free(dev);
    return r;
}
static NSDictionary *cmp_json(Cmp c) {
    return @{@"max_abs_err": jr(c.maxabs, 8), @"rel_l2_err": jr(c.rel_l2, 8), @"ref_rms": jr(c.rms_ref, 6),
             @"max_rel_err": jr(c.max_rel_floored, 6), @"tolerance_violations": @(c.violations),
             @"nonfinite": @(c.nonfinite), @"elements": @(c.n),
             @"abs_err_over_ref_rms_p50": jr(c.q50, 6), @"abs_err_over_ref_rms_p99": jr(c.q99, 6), @"abs_err_over_ref_rms_p999": jr(c.q999, 6),
             @"tolerance_violations_first_rows": @(c.violations_first_rows),
             @"worst_element": @{@"token": @(c.worst_t), @"channel": @(c.worst_c), @"got": jr(c.worst_got, 8), @"ref": jr(c.worst_ref, 8)}};
}

// ----------------------------------------------------------------------------------------------- native (single CB) run
static BOOL wait_cb(id<MTLCommandBuffer> cb, dispatch_semaphore_t done, NSString **err) {
    if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 20ull * NSEC_PER_SEC)) != 0) { *err = @"native command buffer timed out"; return NO; }
    if (cb.status != MTLCommandBufferStatusCompleted) { *err = [NSString stringWithFormat:@"native command buffer failed: %@", cb.error.localizedDescription]; return NO; }
    return YES;
}

typedef struct { uint64_t wall_ns, gpu_ns; } NativeSample;

static BOOL native_run(M1MoE *moe, id<MTLCommandQueue> q, id<MTLBuffer> resident, id<MTLBuffer> slab, id<MTLBuffer> table,
                       const moe_buffers *b, q4_u32 S, NativeSample *s, NSString **err) {
    uint64_t t0 = overlap_now_ns();
    id<MTLCommandBuffer> cb = [q commandBuffer];
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    [cb addCompletedHandler:^(__unused id<MTLCommandBuffer> c) { dispatch_semaphore_signal(done); }];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!moe_encode(moe, e, resident, slab, table, b, S)) { [e endEncoding]; *err = @"moe_encode rejected its buffers"; return NO; }
    [e endEncoding];
    [cb commit];
    BOOL ok = wait_cb(cb, done, err);
    uint64_t t1 = overlap_now_ns();
    if (!ok) return NO;
    if (s) { s->wall_ns = t1 - t0; s->gpu_ns = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9); }
    return YES;
}

// CB B alone (router + routed experts), for the contention attribution.
static BOOL routed_alone(M1Overlap *o, id<MTLCommandQueue> q, id<MTLBuffer> resident, id<MTLBuffer> slab, id<MTLBuffer> table,
                         const moe_buffers *b, q4_u32 S, NativeSample *s, NSString **err) {
    uint64_t t0 = overlap_now_ns();
    id<MTLCommandBuffer> cb = [q commandBuffer];
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    [cb addCompletedHandler:^(__unused id<MTLCommandBuffer> c) { dispatch_semaphore_signal(done); }];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!overlap_encode_routed(o, e, resident, slab, table, b, S)) { [e endEncoding]; *err = @"overlap_encode_routed rejected its buffers"; return NO; }
    [e endEncoding];
    [cb commit];
    BOOL ok = wait_cb(cb, done, err);
    uint64_t t1 = overlap_now_ns();
    if (!ok) return NO;
    s->wall_ns = t1 - t0;
    s->gpu_ns = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
    return YES;
}

// ----------------------------------------------------------------------------------------------- trace metrics
typedef struct {
    double wall, encode, ane, routed_gpu, produce_gpu, combine_gpu, overlap, ane_covered, routed_covered;
    double commit_to_ane, routed_end_to_combine, signal_to_combine, tail;
    BOOL clock_ok;
} TraceMetrics;

static TraceMetrics metrics(const overlap_trace *t) {
    TraceMetrics m;
    memset(&m, 0, sizeof m);
    m.clock_ok = YES;
    for (int i = 0; i < 3; ++i) {
        if (!t->commit_ns[i] || !t->handler_ns[i]) { m.clock_ok = NO; continue; }
        if (t->gpu_start_ns[i] + kClockSlackNs < t->commit_ns[i] || t->gpu_end_ns[i] > t->handler_ns[i] + kClockSlackNs ||
            t->gpu_end_ns[i] < t->gpu_start_ns[i]) m.clock_ok = NO;
    }
    m.wall = (double)(t->end_ns - t->begin_ns) / 1e3;
    m.encode = (double)(t->encoded_ns - t->begin_ns) / 1e3;
    m.ane = (double)(t->ane_end_ns - t->ane_start_ns) / 1e3;
    m.routed_gpu = (double)(t->gpu_end_ns[1] - t->gpu_start_ns[1]) / 1e3;
    m.produce_gpu = (double)(t->gpu_end_ns[0] - t->gpu_start_ns[0]) / 1e3;
    m.combine_gpu = (double)(t->gpu_end_ns[2] - t->gpu_start_ns[2]) / 1e3;
    uint64_t lo = MAX(t->ane_start_ns, t->gpu_start_ns[1]), hi = MIN(t->ane_end_ns, t->gpu_end_ns[1]);
    m.overlap = hi > lo ? (double)(hi - lo) / 1e3 : 0;
    m.ane_covered = m.ane > 0 ? m.overlap / m.ane : NAN;
    m.routed_covered = m.routed_gpu > 0 ? m.overlap / m.routed_gpu : NAN;
    m.commit_to_ane = (double)((int64_t)t->ane_start_ns - (int64_t)t->commit_ns[0]) / 1e3;
    m.routed_end_to_combine = (double)((int64_t)t->gpu_start_ns[2] - (int64_t)t->gpu_end_ns[1]) / 1e3;
    m.signal_to_combine = (double)((int64_t)t->gpu_start_ns[2] - (int64_t)t->signal_ns) / 1e3;
    m.tail = (double)((int64_t)t->end_ns - (int64_t)t->gpu_end_ns[2]) / 1e3;
    return m;
}

// ----------------------------------------------------------------------------------------------- main
static const uint32_t kPoison = 0x7FC0DEADu;   // quiet NaN with a recognisable payload

static void poison(id<MTLBuffer> ws) {
    uint32_t *p = ws.contents;
    for (NSUInteger i = 0; i < ws.length / 4; ++i) p[i] = kPoison;
}
static BOOL all_poison(const void *base, size_t bytes) {
    const uint32_t *p = base;
    for (size_t i = 0; i < bytes / 4; ++i) if (p[i] != kPoison) return NO;
    return YES;
}

static ane_swiglu *gAne = NULL;
static char gAneErr[400] = "";
static NSMutableDictionary *gMem = nil;

// Process footprint counters from normal runtime APIs (proc_pid_rusage) plus the Metal device allocation.
static NSDictionary *mem_snapshot(id<MTLDevice> device) {
    NSMutableDictionary *o = [NSMutableDictionary dictionary];
    struct rusage_info_v4 ri;
    memset(&ri, 0, sizeof ri);
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&ri) == 0) {
        o[@"phys_footprint_bytes"] = @(ri.ri_phys_footprint);
        o[@"lifetime_max_phys_footprint_bytes"] = @(ri.ri_lifetime_max_phys_footprint);
        o[@"resident_bytes"] = @(ri.ri_resident_size);
    }
    if (device) o[@"metal_current_allocated_bytes"] = @(device.currentAllocatedSize);
    o[@"uptime_ns"] = @(overlap_now_ns());
    return o;
}

static void run_case(int argc, const char *argv[], NSMutableDictionary *R) {
    @autoreleasepool {
        const q4_u32 S = (q4_u32)strtoul(argv[3], NULL, 10);
        const size_t iters = argc > 4 ? strtoul(argv[4], NULL, 10) : 90, warm = argc > 5 ? strtoul(argv[5], NULL, 10) : 12;
        const moe_shape shape = {2048, 512, 512, 256};
        const size_t H = shape.hidden, rows8 = 8;
        R[@"schema"] = @"native-overlap-case/1";
        R[@"hidden"] = @(H); R[@"inter"] = @(shape.intermediate); R[@"shared_inter"] = @(shape.shared_intermediate);
        R[@"experts"] = @(shape.experts); R[@"s"] = @(S);
        R[@"input_kind"] = S == rows8 ? @"real_oracle_rows" : @"tiled_real_oracle_rows_controlled";
        R[@"tile_factor"] = @(S / (double)rows8);
        R[@"distinct_input_rows"] = @(MIN((size_t)S, rows8));
        R[@"iters"] = @(iters); R[@"warmup"] = @(warm);
        R[@"thresholds"] = @{
            @"native_vs_oracle": @{@"max_abs": @(kNativeMaxAbs), @"rel_l2": @(kNativeRelL2), @"basis": @"phase2 fixture_test packed-math budget for FP32 Metal"},
            @"split_routed_vs_native_routed": @"bit-exact (same kernels, same dispatch geometry)",
            @"ane_shared_vs_oracle": @{@"rel_l2": @(kAneL2), @"atol_frac_of_rms": @(kAneAtolFrac), @"rtol": @(kAneRtol), @"violations_allowed": @0},
            @"split_combined_vs_oracle": @{@"rel_l2": @(kCombL2), @"atol_frac_of_rms": @(kCombAtolFrac), @"rtol": @(kCombRtol), @"violations_allowed": @0},
            @"basis": @"fixed in source before the first run of this harness (fp16 ANE shared path, ~5e-3 rel L2 expected from the baked-sidecar receipt); not fitted to observed output"};
        R[@"status"] = @"failed";
        NSString *err = nil;

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { R[@"status"] = @"unsupported"; R[@"error"] = @"no Metal device"; return; }
        R[@"device"] = device.name;
        NSError *nerr = nil;
        id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:&nerr];
        if (!lib) { R[@"error"] = [@"metallib: " stringByAppendingString:nerr.localizedDescription ?: @"?"]; return; }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!stage_open([NSString stringWithUTF8String:argv[2]], R, &err)) { R[@"error"] = err; return; }

        // ---- real L00 resident weights, input and oracle
        NSUInteger resident_bytes = 0;
        moe_resident_views views = resident_layout(&resident_bytes, shape);
        id<MTLBuffer> resident = [device newBufferWithLength:resident_bytes options:MTLResourceStorageModeShared];
        if (!resident ||
            !copy_affine("layers.0.mlp.gate.weight", views.router, resident) ||
            !copy_affine("layers.0.mlp.shared_expert.gate_proj.weight", views.shared_gate, resident) ||
            !copy_affine("layers.0.mlp.shared_expert.up_proj.weight", views.shared_up, resident) ||
            !copy_affine("layers.0.mlp.shared_expert.down_proj.weight", views.shared_down, resident) ||
            !copy_affine("layers.0.mlp.shared_expert_gate.weight", views.shared_router, resident)) { R[@"error"] = gFailure ?: @"resident planes"; return; }
        Blob moe_in, moe_out, moe_routed, moe_shared, moe_logit;
        if (!blob("moe.in", rows8 * H * 4, &moe_in) || !blob("moe.out", rows8 * H * 4, &moe_out) ||
            !blob("moe.routed.out", rows8 * H * 4, &moe_routed) || !blob("moe.shared.out", rows8 * H * 4, &moe_shared) ||
            !blob("moe.shared_gate.out", rows8 * 4, &moe_logit)) { R[@"error"] = gFailure; return; }
        const float *oin = (const void *)moe_in.data, *oout = (const void *)moe_out.data, *orouted = (const void *)moe_routed.data;
        const float *oshared = (const void *)moe_shared.data, *ologit = (const void *)moe_logit.data;
        float *ogated = malloc(rows8 * H * 4);
        for (size_t t = 0; t < rows8; ++t)
            for (size_t c = 0; c < H; ++c) ogated[t * H + c] = (float)((1.0 / (1.0 + exp(-(double)ologit[t]))) * (double)oshared[t * H + c]);
        float max_in = 0;
        id<MTLBuffer> input = [device newBufferWithLength:(NSUInteger)S * H * 4 options:MTLResourceStorageModeShared];
        float *ip = input.contents;
        for (size_t t = 0; t < S; ++t) memcpy(ip + t * H, oin + (t % rows8) * H, H * 4);
        for (size_t i = 0; i < rows8 * H; ++i) max_in = fmaxf(max_in, fabsf(oin[i]));
        R[@"input_max_abs"] = jr(max_in, 4);
        if (max_in > 60000.0f) { R[@"error"] = @"input exceeds fp16 range"; return; }
        id<MTLBuffer> input_ref = [device newBufferWithBytes:ip length:input.length options:MTLResourceStorageModeShared];

        M1MoE *moe = moe_create(device, lib, &views, shape.intermediate, &nerr);
        if (!moe) { R[@"error"] = [@"moe_create: " stringByAppendingString:nerr.localizedDescription ?: @"?"]; return; }
        moe_workspace w;
        if (!moe_workspace_layout(moe, S, &w)) { R[@"error"] = @"workspace layout"; return; }
        id<MTLBuffer> space = [device newBufferWithLength:256 + w.bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_native = [device newBufferWithLength:(NSUInteger)S * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_split = [device newBufferWithLength:(NSUInteger)S * H * 4 options:MTLResourceStorageModeShared];
        moe_buffers bn = {input, space, out_native, 0, 256, 0};
        moe_buffers bs = {input, space, out_split, 0, 256, 0};
        uint8_t *ws = (uint8_t *)space.contents + 256;
        NativeSample ns0;

        // ---- route once on the GPU, load exactly the experts it selects from the staged real planes
        poison(space);
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            if (!moe_encode_router(moe, e, resident, &bn, S)) { R[@"error"] = @"router encode"; return; }
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { R[@"error"] = @"router command buffer failed"; return; }
        }
        bool selected[MOE_MAX_EXPERTS] = {false};
        const q4_router_topk *routes = (const void *)(ws + w.topk);
        for (q4_u32 t = 0; t < S; ++t)
            for (q4_u32 k = 0; k < Q4_ROUTER_K; ++k) {
                if (routes[t].ids[k] >= shape.experts) { R[@"error"] = @"router id out of range"; return; }
                selected[routes[t].ids[k]] = true;
            }
        id<MTLBuffer> table = [device newBufferWithLength:shape.experts * sizeof(moe_expert_view) options:MTLResourceStorageModeShared];
        moe_expert_view *entries = table.contents;
        memset(entries, 0, table.length);
        NSUInteger slab_bytes = 0;
        unsigned loaded = 0;
        for (q4_u32 id = 0; id < shape.experts; ++id)
            if (selected[id]) { entries[id] = expert_layout(&slab_bytes, shape); ++loaded; }
        id<MTLBuffer> slab = [device newBufferWithLength:slab_bytes options:MTLResourceStorageModeShared];
        for (q4_u32 id = 0; id < shape.experts; ++id) {
            if (!selected[id]) continue;
            char name[96];
            if (!moe_validate_expert(moe, &entries[id], slab.length)) { R[@"error"] = @"invalid expert view"; return; }
            snprintf(name, sizeof name, "layers.0.experts.%u.gate_up", id);
            if (!copy_affine(name, entries[id].gate_up, slab)) { R[@"error"] = gFailure; return; }
            snprintf(name, sizeof name, "layers.0.experts.%u.down", id);
            if (!copy_affine(name, entries[id].down, slab)) { R[@"error"] = gFailure; return; }
        }
        R[@"experts_loaded"] = @(loaded);
        R[@"expert_slab_bytes"] = @(slab_bytes);

        // ---- the baked shared expert on the ANE: fp16 weights decoded from the same packed planes
        uint16_t *wg = decode_fp16("layers.0.mlp.shared_expert.gate_proj.weight", shape.shared_intermediate, shape.hidden);
        uint16_t *wu = decode_fp16("layers.0.mlp.shared_expert.up_proj.weight", shape.shared_intermediate, shape.hidden);
        uint16_t *wd = decode_fp16("layers.0.mlp.shared_expert.down_proj.weight", shape.hidden, shape.shared_intermediate);
        uint16_t *wsg = decode_fp16("layers.0.mlp.shared_expert_gate.weight", 1, shape.hidden);
        if (!wg || !wu || !wd || !wsg) { R[@"error"] = gFailure; return; }
        char tag[96];
        snprintf(tag, sizeof tag, "ovl%d-%u-%llu", getpid(), S, (unsigned long long)overlap_now_ns());
        ane_swiglu_desc desc = {shape.hidden, shape.shared_intermediate, S, wg, wu, wd, wsg, tag};
        int rc = ane_swiglu_create(&desc, &gAne, gAneErr, sizeof gAneErr);
        free(wg); free(wu); free(wd); free(wsg);
        if (rc != ANE_SWIGLU_OK) {
            R[@"status"] = rc == ANE_SWIGLU_UNSUPPORTED ? @"unsupported" : @"failed";
            R[@"error"] = [NSString stringWithFormat:@"ane_swiglu_create: %s", gAneErr];
            return;
        }
        const ane_swiglu_info *info = ane_swiglu_get_info(gAne);
        R[@"compile_ms"] = jr(info->compile_ms, 3);
        R[@"load_ms"] = jr(info->load_ms, 3);
        R[@"ane"] = @{@"row_bytes": @(info->row_bytes), @"model_id": [NSString stringWithUTF8String:info->model_id],
                      @"mil_sha256": [NSString stringWithUTF8String:info->mil_sha256], @"weight_bytes": @(info->weight_bytes),
                      @"live_functions": @(info->live_functions), @"has_shared_gate": @(info->has_shared_gate),
                      @"weights": @"fp16 decoded from the L00 packed shared-expert q4 planes (w = fp32(q*scale)+bias, RNE)"};
        IOSurfaceRef surf_in = ane_swiglu_input(gAne), surf_out = ane_swiglu_output(gAne);
        M1Overlap *ov = overlap_create(device, lib, moe, &views, surf_in, surf_out, info->row_bytes, &nerr);
        if (!ov) { R[@"status"] = @"unsupported"; R[@"error"] = [@"overlap_create: " stringByAppendingString:nerr.localizedDescription ?: @"?"]; return; }
        gMem[@"after_load"] = mem_snapshot(device);
        BOOL (^evaluate)(void) = ^BOOL {
            return ane_swiglu_eval(gAne, gAneErr, sizeof gAneErr) == ANE_SWIGLU_OK;
        };
        // Snapshot the ANE input row padding: the producer must only touch logical scalars.
        size_t pb = info->row_bytes;
        uint8_t *pad_before = malloc(H * (pb - S * 2) + 1);
        {
            IOSurfaceLock(surf_in, kIOSurfaceLockReadOnly, NULL);
            const uint8_t *base = IOSurfaceGetBaseAddress(surf_in);
            for (size_t c = 0; c < H; ++c) memcpy(pad_before + c * (pb - S * 2), base + c * pb + S * 2, pb - S * 2);
            IOSurfaceUnlock(surf_in, kIOSurfaceLockReadOnly, NULL);
        }

        // ---- correctness: native, split serial, split concurrent
        NSMutableDictionary *num = [NSMutableDictionary dictionary], *safe = [NSMutableDictionary dictionary];
        BOOL pass = YES;
        NSMutableArray *why = [NSMutableArray array];
        #define CHECK(cond, text) do { if (!(cond)) { pass = NO; [why addObject:(text)]; } } while (0)
        for (int rep = 0; rep < 3; ++rep) if (!native_run(moe, queue, resident, slab, table, &bn, S, &ns0, &err)) { R[@"error"] = err; return; }
        poison(space);
        if (!native_run(moe, queue, resident, slab, table, &bn, S, &ns0, &err)) { R[@"error"] = err; return; }
        float *nat_routed = malloc((size_t)S * H * 4), *nat_shared = malloc((size_t)S * H * 4), *nat_out = malloc((size_t)S * H * 4);
        memcpy(nat_routed, ws + w.routed, (size_t)S * H * 4);
        memcpy(nat_shared, ws + w.shared, (size_t)S * H * 4);
        memcpy(nat_out, out_native.contents, (size_t)S * H * 4);
        float *nat_logit = malloc(S * 4);
        memcpy(nat_logit, ws + w.shared_logit, S * 4);
        uint8_t *nat_topk = malloc((size_t)S * sizeof(q4_router_topk));
        memcpy(nat_topk, ws + w.topk, (size_t)S * sizeof(q4_router_topk));
        const q4_u32 *nat_missing = (const void *)(ws + w.missing);
        for (q4_u32 t = 0; t < S; ++t) CHECK(nat_missing[t] == 0, @"native: token missed a loaded expert");
        // native vs oracle, with the repo's native budget
        Cmp c_out = compare(nat_out, oout, S, rows8, H, 0.1, 0.02), c_rt = compare(nat_routed, orouted, S, rows8, H, 0.1, 0.02);
        Cmp c_sh = compare(nat_shared, oshared, S, rows8, H, 0.1, 0.02), c_lg = compare(nat_logit, ologit, S, rows8, 1, 0.1, 0.02);
        num[@"native_out_vs_oracle"] = cmp_json(c_out); num[@"native_routed_vs_oracle"] = cmp_json(c_rt);
        num[@"native_shared_vs_oracle"] = cmp_json(c_sh); num[@"native_shared_logit_vs_oracle"] = cmp_json(c_lg);
        Cmp nat[4] = {c_out, c_rt, c_sh, c_lg};
        const char *nat_names[4] = {"native moe.out", "native moe.routed.out", "native moe.shared.out", "native moe.shared_gate.out"};
        for (int i = 0; i < 4; ++i)
            CHECK(nat[i].nonfinite == 0 && nat[i].maxabs <= kNativeMaxAbs && nat[i].rel_l2 <= kNativeRelL2,
                  ([NSString stringWithFormat:@"%s exceeds the packed-math budget", nat_names[i]]));

        // split: poison, concurrent run, then validate
        float *spl_routed = malloc((size_t)S * H * 4), *spl_out = malloc((size_t)S * H * 4), *spl_ane = malloc((size_t)S * H * 4);
        __block overlap_trace tr;
        BOOL (^split_run)(overlap_mode, NSError **) = ^BOOL(overlap_mode mode, NSError **e) {
            return overlap_run(ov, queue, resident, slab, table, &bs, S, mode, evaluate, &tr, e);
        };
        for (int rep = 0; rep < 3; ++rep) if (!split_run(OVERLAP_CONCURRENT, &nerr)) { R[@"error"] = [@"split warm-up: " stringByAppendingString:nerr.localizedDescription ?: @"?"]; R[@"ane_error"] = [NSString stringWithUTF8String:gAneErr]; return; }
        poison(space);
        memset(out_split.contents, 0xFF, out_split.length);
        if (!split_run(OVERLAP_CONCURRENT, &nerr)) { R[@"error"] = [@"split run: " stringByAppendingString:nerr.localizedDescription ?: @"?"]; return; }
        memcpy(spl_routed, ws + w.routed, (size_t)S * H * 4);
        memcpy(spl_out, out_split.contents, (size_t)S * H * 4);
        {   // direct ANE shared contribution: channel-major fp16 surface -> token-major fp32
            IOSurfaceLock(surf_out, kIOSurfaceLockReadOnly, NULL);
            const uint8_t *base = IOSurfaceGetBaseAddress(surf_out);
            for (size_t c = 0; c < H; ++c) {
                const _Float16 *row = (const _Float16 *)(base + c * pb);
                for (size_t t = 0; t < S; ++t) spl_ane[t * H + c] = (float)row[t];
            }
            IOSurfaceUnlock(surf_out, kIOSurfaceLockReadOnly, NULL);
        }
        // no duplicate shared compute: every shared-path workspace region still holds the poison
        BOOL no_shared_logit = all_poison(ws + w.shared_logit, S * 4), no_shared_gate = all_poison(ws + w.shared_gate, S * 4);
        BOOL no_shared = all_poison(ws + w.shared, (size_t)S * H * 4), no_missing = all_poison(ws + w.missing, S * 4);
        safe[@"shared_branch_untouched"] = @{@"shared_logit": @(no_shared_logit), @"shared_gate": @(no_shared_gate),
                                             @"shared_out": @(no_shared), @"missing_mask_written_by_moe_down": @(!no_missing),
                                             @"method": @"workspace NaN-poisoned before the split run; shared-path regions must still hold the pattern. Combine derives the miss mask itself."};
        CHECK(no_shared_logit && no_shared_gate && no_shared, @"split path wrote a shared-expert workspace region (duplicate shared compute)");
        CHECK(no_missing, @"split path executed moe_down's shared branch (miss mask written)");
        BOOL routed_exact = !memcmp(spl_routed, nat_routed, (size_t)S * H * 4);
        BOOL topk_exact = !memcmp(ws + w.topk, nat_topk, (size_t)S * sizeof(q4_router_topk));
        safe[@"split_routed_bit_identical_to_native"] = @(routed_exact);
        safe[@"split_topk_bit_identical_to_native"] = @(topk_exact);
        CHECK(routed_exact && topk_exact, @"split routed/top-k differ from the native kernels");
        Cmp s_sh = compare(spl_ane, ogated, S, rows8, H, kAneAtolFrac, kAneRtol);
        Cmp s_out = compare(spl_out, oout, S, rows8, H, kCombAtolFrac, kCombRtol);
        Cmp s_rt = compare(spl_routed, orouted, S, rows8, H, 0.1, 0.02);
        Cmp s_vs_n = compare(spl_out, nat_out, S, S, H, 0.1, 0.02);
        num[@"split_ane_shared_vs_oracle_gated"] = cmp_json(s_sh);
        num[@"split_out_vs_oracle"] = cmp_json(s_out);
        num[@"split_routed_vs_oracle"] = cmp_json(s_rt);
        num[@"split_out_vs_native_out"] = cmp_json(s_vs_n);
        CHECK(s_sh.nonfinite == 0 && s_sh.rel_l2 <= kAneL2 && s_sh.violations == 0, @"ANE shared contribution outside its preset tolerance");
        CHECK(s_out.nonfinite == 0 && s_out.rel_l2 <= kCombL2 && s_out.violations == 0, @"combined split output outside its preset tolerance");
        // serial mode reproduces the concurrent result bit for bit
        float *spl_serial = malloc((size_t)S * H * 4);
        memset(out_split.contents, 0xFF, out_split.length);
        if (!split_run(OVERLAP_SERIAL, &nerr)) { R[@"error"] = [@"split serial run: " stringByAppendingString:nerr.localizedDescription ?: @"?"]; return; }
        memcpy(spl_serial, out_split.contents, (size_t)S * H * 4);
        safe[@"serial_equals_concurrent_bitwise"] = @(!memcmp(spl_serial, spl_out, (size_t)S * H * 4));
        CHECK(!memcmp(spl_serial, spl_out, (size_t)S * H * 4), @"serial and concurrent split outputs differ");
        safe[@"input_unmodified"] = @(!memcmp(input.contents, input_ref.contents, input.length));
        CHECK(!memcmp(input.contents, input_ref.contents, input.length), @"input activations were modified");
        {   // ANE input padding untouched
            BOOL same = YES;
            IOSurfaceLock(surf_in, kIOSurfaceLockReadOnly, NULL);
            const uint8_t *base = IOSurfaceGetBaseAddress(surf_in);
            for (size_t c = 0; c < H && same; ++c) same = !memcmp(pad_before + c * (pb - S * 2), base + c * pb + S * 2, pb - S * 2);
            IOSurfaceUnlock(surf_in, kIOSurfaceLockReadOnly, NULL);
            safe[@"ane_input_row_padding_untouched"] = @(same);
            CHECK(same, @"producer wrote outside the logical ANE scalars");
        }
        // expert-miss: zero one routed expert; both routes must NaN exactly the affected tokens and leave others alone
        {
            q4_u32 missing_id = routes[0].ids[3];
            moe_expert_view saved = entries[missing_id];
            entries[missing_id] = (moe_expert_view){0};
            float *mn = malloc((size_t)S * H * 4), *ms = malloc((size_t)S * H * 4);
            BOOL ok_n = native_run(moe, queue, resident, slab, table, &bn, S, &ns0, &err);
            if (ok_n) { memcpy(mn, out_native.contents, (size_t)S * H * 4); }
            BOOL ok_s = ok_n && split_run(OVERLAP_CONCURRENT, &nerr);
            if (ok_s) memcpy(ms, out_split.contents, (size_t)S * H * 4);
            entries[missing_id] = saved;
            BOOL miss_ok = ok_n && ok_s;
            size_t masked = 0;
            for (q4_u32 t = 0; miss_ok && t < S; ++t) {
                q4_u32 mask = 0;
                for (q4_u32 k = 0; k < Q4_ROUTER_K; ++k) if (routes[t].ids[k] == missing_id) mask |= 1u << k;
                masked += mask != 0;
                for (size_t c = 0; c < H && miss_ok; ++c) {
                    size_t i = t * H + c;
                    if (mask) miss_ok = isnan(mn[i]) && isnan(ms[i]);
                    else miss_ok = !memcmp(&mn[i], &nat_out[i], 4) && !memcmp(&ms[i], &spl_out[i], 4);
                }
            }
            safe[@"expert_miss"] = @{@"expert": @(missing_id), @"tokens_masked": @(masked), @"nan_exact_and_others_unchanged": @(miss_ok),
                                     @"error": ok_n && ok_s ? (id)[NSNull null] : (id)(err ?: nerr.localizedDescription ?: @"run failed")};
            CHECK(miss_ok && masked > 0, @"expert-miss handling differs between native and split");
            free(mn); free(ms);
        }
        num[@"native_vs_oracle_rule"] = @"max_abs <= 1e-4 and rel_l2 <= 3e-5, rows t compared to oracle row t % 8";
        R[@"numerical"] = num;
        R[@"safety"] = safe;
        R[@"max_rel_err"] = jr(s_out.max_rel_floored, 6);
        R[@"numerics_pass"] = @(pass);
        R[@"numerics_failures"] = why;
        say("S=%u numerics %s", S, pass ? "pass" : "FAIL");

        // ---- timing (always collected; marked by numerics_pass)
        NSMutableArray<NSNumber *> *dummy_unused = nil; (void)dummy_unused;
        size_t total = warm + iters;
        double *wall[3], *gpu_native = calloc(total, sizeof(double));
        for (int v = 0; v < 3; ++v) wall[v] = calloc(total, sizeof(double));
        TraceMetrics *tm[2] = {calloc(total, sizeof(TraceMetrics)), calloc(total, sizeof(TraceMetrics))};
        for (size_t r = 0; r < total; ++r)
            for (int k = 0; k < 3; ++k) {
                int v = (int)((r + (size_t)k) % 3);
                @autoreleasepool {
                    if (v == 0) {
                        if (!native_run(moe, queue, resident, slab, table, &bn, S, &ns0, &err)) { R[@"error"] = err; return; }
                        wall[0][r] = (double)ns0.wall_ns / 1e3; gpu_native[r] = (double)ns0.gpu_ns / 1e3;
                    } else {
                        if (!split_run(v == 1 ? OVERLAP_SERIAL : OVERLAP_CONCURRENT, &nerr)) { R[@"error"] = [@"split timing: " stringByAppendingString:nerr.localizedDescription ?: @"?"]; return; }
                        tm[v - 1][r] = metrics(&tr);
                        wall[v][r] = tm[v - 1][r].wall;
                    }
                }
            }
        NSMutableDictionary *T = [NSMutableDictionary dictionary];
        T[@"order"] = @"each round runs native, split_serial, split_concurrent once, cyclically rotated; first `warmup` rounds discarded";
        T[@"definition"] = @"wall = CLOCK_UPTIME_RAW from before command-buffer creation/encoding to completion of the last command buffer, all synchronised; includes encoding";
        T[@"native"] = dist(wall[0] + warm, iters, 2);
        T[@"native"][@"gpu_us"] = dist(gpu_native + warm, iters, 2);
        const char *vname[2] = {"split_serial", "split_concurrent"};
        for (int v = 1; v <= 2; ++v) {
            NSMutableDictionary *o = dist(wall[v] + warm, iters, 2);
            #define SERIES(key, field) do { double *a = calloc(iters, sizeof(double)); \
                for (size_t i = 0; i < iters; ++i) a[i] = tm[v - 1][warm + i].field; \
                o[@key] = dist(a, iters, 2); free(a); } while (0)
            SERIES("encode_us", encode); SERIES("ane_eval_us", ane); SERIES("routed_gpu_us", routed_gpu);
            SERIES("produce_gpu_us", produce_gpu); SERIES("combine_gpu_us", combine_gpu); SERIES("overlap_us", overlap);
            SERIES("ane_fraction_covered_by_routed_gpu", ane_covered); SERIES("routed_gpu_fraction_covered_by_ane", routed_covered);
            SERIES("commit_to_ane_start_us", commit_to_ane); SERIES("routed_end_to_combine_start_us", routed_end_to_combine);
            SERIES("signal_to_combine_start_us", signal_to_combine); SERIES("tail_after_combine_gpu_us", tail);
            #undef SERIES
            size_t okc = 0;
            for (size_t i = 0; i < iters; ++i) okc += tm[v - 1][warm + i].clock_ok;
            o[@"gpu_clock_consistent_samples"] = @(okc);
            T[[NSString stringWithUTF8String:vname[v - 1]]] = o;
        }
        {   // pairing within a round
            double *dc = calloc(iters, sizeof(double)), *ds = calloc(iters, sizeof(double));
            size_t faster = 0;
            for (size_t i = 0; i < iters; ++i) {
                dc[i] = wall[2][warm + i] - wall[0][warm + i];
                ds[i] = wall[1][warm + i] - wall[0][warm + i];
                faster += dc[i] < 0;
            }
            T[@"paired"] = @{@"concurrent_minus_native_us": dist(dc, iters, 2), @"serial_minus_native_us": dist(ds, iters, 2),
                             @"rounds_concurrent_faster_than_native": @(faster), @"rounds": @(iters)};
            double nat50 = median_of(wall[0] + warm, iters), con50 = median_of(wall[2] + warm, iters), ser50 = median_of(wall[1] + warm, iters);
            R[@"comparison"] = @{@"native_wall_p50_us": jr(nat50, 2), @"split_serial_wall_p50_us": jr(ser50, 2), @"split_concurrent_wall_p50_us": jr(con50, 2),
                                 @"native_over_concurrent": jr(nat50 / con50, 4), @"native_over_serial": jr(nat50 / ser50, 4),
                                 @"paired_median_concurrent_minus_native_us": jr(median_of(dc, iters), 2),
                                 @"concurrent_faster_at_p50": @(con50 < nat50),
                                 @"note": @"comparison of the same L00 MoE block; not a TFLOPS figure; split numerics are only valid when numerics_pass is true"};
            free(dc); free(ds);
        }
        // attribution: ANE alone and CB B alone (no contention)
        {
            double *a = calloc(iters, sizeof(double)), *bw = calloc(iters, sizeof(double)), *bg = calloc(iters, sizeof(double));
            for (size_t i = 0; i < warm; ++i) { if (!evaluate()) { R[@"error"] = @"ANE alone warm-up failed"; return; } }
            for (size_t i = 0; i < iters; ++i) {
                uint64_t t0 = overlap_now_ns();
                BOOL ok = evaluate();
                a[i] = (double)(overlap_now_ns() - t0) / 1e3;
                if (!ok) { R[@"error"] = @"ANE alone eval failed"; return; }
            }
            for (size_t i = 0; i < warm + iters; ++i) {
                NativeSample s;
                if (!routed_alone(ov, queue, resident, slab, table, &bn, S, &s, &err)) { R[@"error"] = err; return; }
                if (i >= warm) { bw[i - warm] = (double)s.wall_ns / 1e3; bg[i - warm] = (double)s.gpu_ns / 1e3; }
            }
            T[@"ane_alone_eval_us"] = dist(a, iters, 2);
            NSMutableDictionary *ra = dist(bw, iters, 2);
            ra[@"gpu_us"] = dist(bg, iters, 2);
            T[@"routed_cb_alone"] = ra;
            free(a); free(bw); free(bg);
        }
        R[@"timing"] = T;
        gMem[@"after_timing"] = mem_snapshot(device);
        R[@"status"] = pass ? @"pass" : @"failed";
        if (!pass) R[@"error"] = [@"numerical/safety check failed (timing collected, not a validated result): " stringByAppendingString:[why componentsJoinedByString:@"; "]];
        else [R removeObjectForKey:@"error"];
        free(nat_routed); free(nat_shared); free(nat_out); free(nat_logit); free(nat_topk); free(spl_routed); free(spl_out); free(spl_ane); free(spl_serial);
    }
}

int main(int argc, const char *argv[]) {
    if (argc < 4) { fputs("usage: overlap_probe METALLIB STAGED_DIR S [ITERS [WARMUP]]\n", stderr); return 2; }
    @autoreleasepool {
        NSMutableDictionary *R = [NSMutableDictionary dictionary];
        gMem = [NSMutableDictionary dictionary];
        gMem[@"at_start"] = mem_snapshot(nil);
        run_case(argc, argv, R);
        gMem[@"at_end_before_cleanup"] = mem_snapshot(nil);
        // Always unload the ANE function and remove only its own model directory.
        if (gAne) {
            char cerr[400] = "";
            int gone = ane_swiglu_destroy(gAne, cerr, sizeof cerr);
            gAne = NULL;
            R[@"ane_model_dir_removed"] = @(gone == 1);
            if (cerr[0]) R[@"ane_cleanup_note"] = [NSString stringWithUTF8String:cerr];
        }
        gMem[@"after_cleanup"] = mem_snapshot(nil);
        R[@"memory"] = gMem;
        if (gAneErr[0]) R[@"ane_last_error"] = [NSString stringWithUTF8String:gAneErr];
        NSError *je = nil;
        NSData *json = [NSJSONSerialization dataWithJSONObject:R options:NSJSONWritingSortedKeys error:&je];
        if (!json) {
            fprintf(stderr, "JSON serialisation failed: %s\n", je.localizedDescription.UTF8String);
            return 1;
        }
        fwrite(json.bytes, 1, json.length, stdout);
        fputc('\n', stdout);
        fflush(stdout);
    }
    return 0;
}
