#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#import "../../../src/draft/dflash2.h"
#import "../../../src/kernels/affine.h"

enum {
    H = DFLASH2_HIDDEN, Layers = DFLASH2_LAYERS, Taps = DFLASH2_NUM_TAPS,
    Vocab = DFLASH2_VOCAB, Ring = DFLASH2_WINDOW, KV = DFLASH2_KV_WIDTH,
    P = DFLASH2_PROPOSALS, Rank = DFLASH2_SELECTOR_RANK, Top = DFLASH2_SELECTOR_TOP_K,
    First = Ring - 3, Rows = 15, Prefix = 64,
    AppendProjections = 1 + Layers * 2, BlockProjections = Layers * 9 + 1,
};

static void require(BOOL ok, NSString *why) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", why.UTF8String);
        exit(1);
    }
}

static void dump(NSString *dir, NSString *key, const void *ptr, size_t bytes) {
    NSData *data = [NSData dataWithBytesNoCopy:(void *)ptr length:bytes freeWhenDone:NO];
    require([data writeToFile:[dir stringByAppendingPathComponent:[key stringByAppendingString:@".bin"]]
                   atomically:NO], key);
}

static NSData *held(Q4DFlash2 *d, NSString *key) {
    const float *src = d.debugBuffers[key].contents;
    NSMutableData *out = [NSMutableData dataWithLength:Layers * Rows * KV * sizeof(float)];
    float *dst = out.mutableBytes;
    for (unsigned l = 0; l < Layers; ++l)
        for (unsigned r = 0; r < Rows; ++r) {
            const unsigned slot = (First + r) % Ring;
            memcpy(dst + (l * Rows + r) * KV, src + (l * Ring + slot) * KV, KV * sizeof(float));
        }
    return out;
}

static void append(Q4DFlash2 *d, NSArray<id<MTLBuffer>> *bufs, unsigned at, unsigned rows, unsigned added) {
    q4_dflash2_target_taps taps = {.feature = Q4_DFLASH2_FEATURE_HC_MIXED_ATTN_READ,
        .firstToken = First + at, .tokenCount = rows, .hiddenSize = H, .committed = YES};
    for (unsigned k = 0; k < Taps; ++k) {
        taps.layers[k] = (uint32_t)DFLASH2_TARGET_LAYER_IDS[k] + 1;
        taps.reads[k] = (hc_slice){bufs[k], Prefix + at * H * sizeof(float)};
    }
    NSError *error = nil;
    uint32_t got = 0;
    const BOOL ok = [d appendContext:&taps appended:&got error:&error];
    require(ok && got == added, [NSString stringWithFormat:@"append %u/%u returned %u, expected %u: %@",
                                 at, rows, got, added, error]);
}

static const struct { __unsafe_unretained NSString *key; unsigned row; BOOL ids; } outputs[] = {
    {@"logits", Vocab, NO}, {@"cand_ids", Top, YES}, {@"cand_logits", Top, NO},
    {@"gate", Rank, NO}, {@"scores", Top * Top, NO},
};

static BOOL prefix_matches(const void *a, const void *b, unsigned count, BOOL ids) {
    if (ids) return memcmp(a, b, count * sizeof(uint32_t)) == 0;
    const float *x = a, *y = b;
    for (unsigned j = 0; j < count; ++j)
        if (!isfinite(x[j]) || !isfinite(y[j]) || fabsf(x[j] - y[j]) > 2e-5f * fmaxf(1, fabsf(y[j]))) return NO;
    return YES;
}

/* Fused gate/up+SiLU dispatches: one per layer per propose call on packed weights (counted as two projections above), none on BF16. */
static void verify_fused(Q4DFlash2 *d, unsigned bits, unsigned proposes) {
    const uint64_t want = bits ? (uint64_t)proposes * Layers : 0;
    require(d.fusedGateUp == (bits != 0) && d.fusedGateUpSiluDispatches == want,
            [NSString stringWithFormat:@"fused gate/up dispatches: got %llu (enabled %d), expected %llu",
                (unsigned long long)d.fusedGateUpSiluDispatches, (int)d.fusedGateUp, (unsigned long long)want]);
}

/* This check's metallib carries the draft FP32 head kernel: with the default head (not the explicit tile) on an allowlisted
 * device, each 4...7-row proposal dispatches it; every other mode never builds it. */
static BOOL g_floatHeadKernel;
static void verify_counts(Q4DFlash2 *d, uint64_t packed, uint64_t tiled, uint64_t head, BOOL floatAvailable, uint64_t floats) {
    require(d.packedProjectionDispatches == packed && d.batchedPackedProjectionDispatches == tiled &&
            d.batchedHeadDispatches == head, [NSString stringWithFormat:@"dispatch counts: got %llu/%llu/%llu, expected %llu/%llu/%llu",
                (unsigned long long)d.packedProjectionDispatches, (unsigned long long)d.batchedPackedProjectionDispatches,
                (unsigned long long)d.batchedHeadDispatches, (unsigned long long)packed, (unsigned long long)tiled,
                (unsigned long long)head]);
    require(d.floatMMAHeadAvailable == floatAvailable && d.floatMMAHeadDispatches == floats,
            [NSString stringWithFormat:@"FP32 MMA head: available %d (expected %d), dispatches %llu (expected %llu)", d.floatMMAHeadAvailable,
                floatAvailable, (unsigned long long)d.floatMMAHeadDispatches, (unsigned long long)floats]);
}

static void check_mode(id<MTLDevice> device, id<MTLLibrary> lib, id<MTLBuffer> resident,
                       q4_affine_view ev, q4_affine_view hv, NSArray<id<MTLBuffer>> *taps, unsigned anchor,
                       NSString *raw, NSString *packed, unsigned bits, BOOL head, BOOL scalar, NSString *out) {
    NSError *err = nil;
    NSFileManager *fm = [NSFileManager defaultManager];
    require([fm createDirectoryAtPath:out withIntermediateDirectories:YES attributes:nil error:&err],
            @"cannot create output directory");
    id<MTLCommandQueue> queue = [device newCommandQueue];
    Q4DFlash2 *d;
    if (!bits && !head) {
        /* Exact old entry point and default head path. */
        d = [[Q4DFlash2 alloc] initWithDevice:device queue:queue library:lib weightsDirectory:raw verifySHA256:YES
                                   embedding:resident embedView:ev lmHead:resident lmHeadView:hv error:&err];
    } else {
        /* A packed run has no BF16 source directory, so cannot fall back to or retain it. */
        d = [[Q4DFlash2 alloc] initWithDevice:device queue:queue library:lib weightsDirectory:bits ? nil : raw
                                verifySHA256:YES packedDirectory:packed bits:bits batchedHead:head
                                   embedding:resident embedView:ev lmHead:resident lmHeadView:hv error:&err];
    }
    require(d != nil, [NSString stringWithFormat:@"init: %@", err]);
    d.floatMMAHead = !scalar; /* scalar: the exact c7d control. The pipeline is still built; it just must never dispatch. */
    const BOOL floatAvailable = g_floatHeadKernel && !head;
    verify_counts(d, 0, 0, 0, floatAvailable, 0);
    const uint32_t initRows = 12; /* two tiled projections per matrix: 8 + 4 */
    append(d, taps, 0, initRows, initRows);
    uint64_t total = bits ? 2 * AppendProjections : 0, tiled = total, heads = 0, floats = 0;
    verify_counts(d, total, tiled, heads, floatAvailable, floats);
    append(d, taps, 10, Rows - 10, Rows - initRows); /* skip overlap, then 3-row baseline */
    total += bits ? AppendProjections : 0;
    verify_counts(d, total, tiled, heads, floatAvailable, floats);
    append(d, taps, 10, Rows - 10, 0); /* repeated publication */
    verify_counts(d, total, tiled, heads, floatAvailable, floats);
    require(d.contextStart == First && d.contextLength == First + Rows, @"context span");
    verify_fused(d, bits, 0);

    NSDictionary<NSString *, id<MTLBuffer>> *b = d.debugBuffers;
    NSData *ringK = held(d, @"ring_k"), *ringV = held(d, @"ring_v");
    dump(out, @"ring_k", ringK.bytes, ringK.length);
    dump(out, @"ring_v", ringV.bytes, ringV.length);
    dump(out, @"context_hidden", b[@"context_hidden"].contents, (Rows - initRows) * H * sizeof(float));

    NSMutableArray<NSData *> *full = [NSMutableArray array];
    uint32_t fullTokens[P];
    /* Reverse order makes the full-depth output the prefix reference for all six tail sizes. */
    for (unsigned n = P; n > 0; --n) {
        for (size_t k = 0; k < sizeof outputs / sizeof outputs[0]; ++k)
            memset(b[outputs[k].key].contents, 0xa5, P * outputs[k].row * sizeof(uint32_t));
        uint32_t tokens[P];
        memset(tokens, 0xa5, sizeof tokens);
        const BOOL ok = [d proposeAnchor:anchor count:n tokens:tokens error:&err];
        require(ok, [NSString stringWithFormat:@"propose %u: %@", n, err]);
        if (bits) {
            total += BlockProjections;
            tiled += BlockProjections - (n < 4); /* only the selector projection shrinks with n */
        }
        heads += head && n >= 4;
        floats += floatAvailable && !scalar && n >= 4;
        verify_counts(d, total, tiled, heads, floatAvailable, floats);
        const uint32_t *walk = b[@"walk"].contents;
        for (unsigned j = 0; j < n; ++j) require(tokens[j] == walk[8 + j], @"returned tokens differ from walk");
        for (unsigned j = n; j < P; ++j) require(tokens[j] == 0xa5a5a5a5, @"proposal wrote beyond n tokens");
        if (n == P) {
            memcpy(fullTokens, tokens, sizeof tokens);
            dump(out, @"tokens", tokens, sizeof tokens);
            for (NSString *key in @[@"emb", @"layer_x", @"final", @"walk"])
                dump(out, key, b[key].contents, b[key].length);
        } else {
            require(memcmp(tokens, fullTokens, n * sizeof(uint32_t)) == 0,
                    [NSString stringWithFormat:@"walk prefix at n=%u", n]);
        }
        for (size_t k = 0; k < sizeof outputs / sizeof outputs[0]; ++k) {
            const unsigned count = n * outputs[k].row;
            const uint32_t *ptr = b[outputs[k].key].contents;
            if (n == P) {
                [full addObject:[NSData dataWithBytes:ptr length:count * sizeof(uint32_t)]];
                dump(out, outputs[k].key, ptr, count * sizeof(uint32_t));
            } else {
                require(prefix_matches(ptr, full[k].bytes, count, outputs[k].ids),
                        [NSString stringWithFormat:@"%@ prefix at n=%u", outputs[k].key, n]);
                for (unsigned j = count; j < P * outputs[k].row; ++j)
                    require(ptr[j] == 0xa5a5a5a5, @"kernel wrote beyond n rows");
            }
        }
    }
    require([ringK isEqualToData:held(d, @"ring_k")] && [ringV isEqualToData:held(d, @"ring_v")] &&
            d.contextStart == First && d.contextLength == First + Rows, @"proposals mutated the committed context");
    verify_fused(d, bits, P);
    require(d.weightPayloadSHA256.length == 64 && d.weightPayloadBytes > 0, @"payload identity missing");
    NSDictionary *meta = @{@"bytes": @(d.weightPayloadBytes), @"sha256": d.weightPayloadSHA256,
                           @"packed_projections": @(total), @"tiled_packed_projections": @(tiled), @"tiled_heads": @(heads), @"float_mma_heads": @(floats)};
    NSData *json = [NSJSONSerialization dataWithJSONObject:meta options:NSJSONWritingPrettyPrinted error:&err];
    require([json writeToFile:[out stringByAppendingPathComponent:@"payload.json"] atomically:NO], @"write payload metadata");
    printf("%s: verified native n=1..7, packed=%llu tiled-packed=%llu tiled-head=%llu fp32-mma-head=%llu\n", out.lastPathComponent.UTF8String,
           (unsigned long long)total, (unsigned long long)tiled, (unsigned long long)heads, (unsigned long long)floats);
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc != 7) {
            fprintf(stderr, "usage: check METALLIB TARGET_PACK RAW_DRAFT PACKED_Q4 PACKED_Q8 WORKDIR\n");
            return 2;
        }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&err];
        require(lib != nil, [NSString stringWithFormat:@"Metal library: %@", err]);
        printf("device: %s\n", device.name.UTF8String);
        g_floatHeadKernel = ([device.name isEqualToString:@"Apple M4 Pro"] || [device.name isEqualToString:@"Apple M5 Pro"]) &&
                            [lib.functionNames containsObject:@"df2_head_mma_q4"];
        packfmt *pack = NULL;
        char msg[256] = "";
        const int opened = packfmt_open(argv[2], &pack, msg, sizeof msg);
        require(opened == PACKFMT_OK, [NSString stringWithFormat:@"target pack: %s", msg]);
        packfmt_resident_view ev, hv;
        require(packfmt_resident(pack, "model.language_model.embed_tokens.weight", &ev) == PACKFMT_OK && ev.is_affine &&
                packfmt_resident(pack, "lm_head.weight", &hv) == PACKFMT_OK && hv.is_affine && hv.fd == ev.fd,
                @"target pack must expose native embed_tokens and lm_head in the same resident file");
        require(packfmt_verify_resident(&ev) == PACKFMT_OK && packfmt_verify_resident(&hv) == PACKFMT_OK,
                @"target embedding or lm_head payload CRC mismatch");
        struct stat st;
        require(!fstat(ev.fd, &st) && st.st_size > 0, @"resident file size");
        const size_t page = (size_t)getpagesize(), len = ((size_t)st.st_size + page - 1) / page * page;
        void *map = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE, ev.fd, 0);
        require(map != MAP_FAILED, @"cannot mmap resident file");
        id<MTLBuffer> resident = [device newBufferWithBytesNoCopy:map length:len options:MTLResourceStorageModeShared
                                                     deallocator:^(void *p, NSUInteger bytes) { munmap(p, bytes); }];
        require(resident != nil, @"cannot wrap resident file");

        NSString *work = @(argv[6]);
        NSData *fixture = [NSData dataWithContentsOfFile:[work stringByAppendingPathComponent:@"fixture.bin"]];
        const size_t tapBytes = Rows * H * sizeof(float);
        require(fixture.length == sizeof(uint32_t) + Taps * tapBytes, @"run prepare to produce fixture.bin");
        uint32_t anchor;
        const uint8_t *bytes = fixture.bytes;
        memcpy(&anchor, bytes, sizeof anchor);
        NSMutableArray<id<MTLBuffer>> *taps = [NSMutableArray array];
        for (unsigned k = 0; k < Taps; ++k) {
            id<MTLBuffer> b = [device newBufferWithLength:Prefix + tapBytes options:MTLResourceStorageModeShared];
            require(b != nil, @"cannot create test taps");
            memset(b.contents, 0xa5, Prefix);
            memcpy((uint8_t *)b.contents + Prefix, bytes + sizeof anchor + k * tapBytes, tapBytes);
            [taps addObject:b];
        }

        id<MTLComputePipelineState> b1 = q4_affine_b1_pipeline(device, lib, &err);
        require(b1 != nil, [NSString stringWithFormat:@"B1 pipeline: %@", err]);
        uint64_t b1Dispatches = 0;
        const q4_affine_b1_scope scope = {.pipeline = b1, .dispatches = &b1Dispatches};
        const q4_affine_b1_scope *prevB1 = q4_affine_set_b1_scope(&scope);
        const BOOL prevBatch = q4_affine_set_batch_enabled(NO);
        /* bf16-scalar/q4-scalar: the exact c7d control (floatMMAHead NO); bf16/q4-fp32: the unflagged default FP32 MMA head;
         * bf16-head/q4/q8: the explicit pre-existing tile (batchedHead). */
        const char *names[] = {"bf16-scalar", "bf16", "bf16-head", "q4-scalar", "q4-fp32", "q4", "q8"};
        const unsigned bits[] = {0, 0, 0, 4, 4, 4, 8};
        const BOOL tile[] = {NO, NO, YES, NO, NO, YES, YES};
        const BOOL scalar[] = {YES, NO, NO, YES, NO, NO, NO};
        for (unsigned i = 0; i < sizeof bits / sizeof bits[0]; ++i) @autoreleasepool {
            check_mode(device, lib, resident, ev.affine, hv.affine, taps, anchor, @(argv[3]),
                       bits[i] ? @(argv[bits[i] == 4 ? 4 : 5]) : nil, bits[i], tile[i], scalar[i],
                       [work stringByAppendingPathComponent:@(names[i])]);
        }
        require(q4_affine_set_batch_enabled(prevBatch) == NO, @"draft changed target batch override");
        require(q4_affine_set_b1_scope(prevB1) == &scope && !b1Dispatches, @"draft changed or used target B1 override");
        packfmt_close(pack);
        return 0;
    }
}
