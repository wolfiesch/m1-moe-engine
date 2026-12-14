/* Persistent greedy DFlash2 worker speaking one JSON object per line.
 *
 *   wolf_worker PACK SPLIT DRAFT Q4DRAFT TOKENIZER_DIR [--budget-mib N] [--context N]
 *               [--routing fixed16|legacy] [--[no-]prefix-checkpoint] [--[no-]selective-prefill]
 *
 * decoder.metallib and config.json sit beside the executable (build_full.sh --worker writes all three).
 * The target is the proven M5 DFlash2 configuration: Q4Decoder in split-exact mode with a whole-expert LRU
 * (default budget 6750 MiB, automatic state reserve sized for --context), pressure adaptation, base streaming,
 * dense prefill, deferred engram, B1 affine with HC fusions 7, batched MoE, prefix commit and the final-tail
 * MMA, with the 4-bit packed DFlash2 draft, batched head and K=4. Decoding is greedy; stop IDs are 248046 and
 * 248044 and stay in the token stream.
 *
 * stdin, one request per line (an object):
 *   {"messages":[...],"tools":[...]?,"max_tokens":N,"reuse":bool}   chat, serialized by WolfChatCodec
 *   {"input_ids":[...],"max_tokens":N,"reuse":bool}                  raw IDs, bypasses the codec
 * "reuse" defaults to false. With true, prefer a strict extension of the committed IDs, then an exact shared
 * system/tool prefix. False, failures and cancellation discard previous state. Unknown fields are refused. The prompt
 * and max_tokens must fit --context (default 4096) together.
 *
 * stdout, flushed one event per line, no greeting:
 *   {"type":"delta","content":"..."}                                   zero or more, chat only
 *   {"type":"done","message":{...},"finish_reason":"length|stop|tool_calls",
 *    "prompt_tokens":N,"cached_tokens":N,"completion_tokens":N}        chat
 *   {"type":"done","tokens":[...],"finish_reason":"length|stop",...}    raw: generated IDs, stop ID included, no message
 *   {"type":"error","error":"..."}                                     the request failed; the worker stays up
 * SIGUSR1 cancels the in-flight request ("cancelled" error). EOF on stdin exits 0. Startup failures write one
 * line to stderr and exit nonzero. Tool calls are only parsed, never executed. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#import "chat_codec.h"
#import "../../src/runtime/dflash2_decode.h"
#import "../../src/draft/dflash2.h"
#import "../../src/draft/spec_verify.h"
#import "../../src/kernels/dense_affine.h"
#import "../../src/kernels/dense_experts.h"
#import "../../phase2/tests/dflash2_decode/state_estimate.h"

enum {
    WolfDefaultContext = 4096,
    WolfDefaultBudgetMiB = 6750,
    WolfDraftK = 4,
    WolfTileLimit = 5,
    WolfIOWorkers = 8,
    WolfMinPrefix = 64, /* avoid splitting short template headers into a separate prefill */
};
static const int32_t WolfStopIDs[] = {248046, 248044};

static volatile sig_atomic_t gCancel;
static int gOutFD = -1;
static BOOL gOutBroken;

static void on_cancel(int signal) { (void)signal; gCancel = 1; }

static int die(NSString *message) {
    fprintf(stderr, "wolf_worker: %s\n", message.UTF8String);
    return 1;
}

#pragma mark - events

static BOOL write_all(int fd, const void *bytes, size_t count) {
    const char *p = bytes;
    while (count) {
        const ssize_t n = write(fd, p, count);
        if (n < 0) {
            if (errno == EINTR) continue;
            return NO;
        }
        p += n;
        count -= (size_t)n;
    }
    return YES;
}

/* One flushed line. NO means the event could not be serialized or the reader is gone (gOutBroken). */
static BOOL emit_event(NSDictionary *event) {
    if (gOutBroken || ![NSJSONSerialization isValidJSONObject:event]) return NO;
    NSData *json = [NSJSONSerialization dataWithJSONObject:event
        options:NSJSONWritingSortedKeys | NSJSONWritingWithoutEscapingSlashes error:NULL];
    if (!json) return NO;
    NSMutableData *line = [json mutableCopy];
    [line appendBytes:"\n" length:1];
    if (!write_all(gOutFD, line.bytes, line.length)) { gOutBroken = YES; return NO; }
    return YES;
}

static BOOL reject(NSString *message) {
    emit_event(@{@"type": @"error", @"error": message.length ? message : @"request failed"});
    return NO;
}

#pragma mark - validation

static BOOL parse_uint(const char *text, uint64_t maximum, uint64_t *value) {
    if (!*text) return NO;
    uint64_t n = 0;
    for (; *text; ++text) {
        if (*text < '0' || *text > '9') return NO;
        const unsigned digit = (unsigned)(*text - '0');
        if (digit > maximum || n > (maximum - digit) / 10) return NO;
        n = n * 10 + digit;
    }
    *value = n;
    return YES;
}

/* Exact JSON integers only: not booleans, fractions, exponents or values outside int64. */
static BOOL json_integer(id value, int64_t *out) {
    if (![value isKindOfClass:NSNumber.class] || [value isKindOfClass:NSDecimalNumber.class]) return NO;
    CFNumberRef number = (__bridge CFNumberRef)value;
    if (CFGetTypeID(number) == CFBooleanGetTypeID() || CFNumberIsFloatType(number)) return NO;
    return CFNumberGetValue(number, kCFNumberSInt64Type, out) && [value compare:@(*out)] == NSOrderedSame;
}

static BOOL json_bool(id value, BOOL *out) {
    if (![value isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID()) return NO;
    *out = [value boolValue];
    return YES;
}

#pragma mark - model identity

static id json_file(NSString *path, NSError **error) {
    NSData *data = [NSData dataWithContentsOfFile:path options:0 error:error];
    return data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:error] : nil;
}

static NSString *identity_of(NSDictionary *source) {
    if (![source isKindOfClass:NSDictionary.class]) return nil;
    NSString *repo = source[@"repo"], *revision = source[@"revision"], *config = source[@"config_sha256"];
    if (![repo isKindOfClass:NSString.class] || ![revision isKindOfClass:NSString.class] ||
        ![config isKindOfClass:NSString.class] || !repo.length || !revision.length || !config.length) return nil;
    return [NSString stringWithFormat:@"%@@%@#%@", repo, revision, config];
}

/* `base_model: X` inside the leading --- front matter of README.md */
static NSString *readme_base_model(NSString *path) {
    NSString *text = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
    if (!text) return nil;
    NSArray<NSString *> *lines = [text componentsSeparatedByString:@"\n"];
    NSCharacterSet *blank = NSCharacterSet.whitespaceCharacterSet;
    if (!lines.count || ![[lines[0] stringByTrimmingCharactersInSet:blank] isEqualToString:@"---"]) return nil;
    for (NSUInteger i = 1; i < lines.count; ++i) {
        NSString *line = [lines[i] stringByTrimmingCharactersInSet:blank];
        if ([line isEqualToString:@"---"]) break;
        if ([line hasPrefix:@"base_model:"]) return [[line substringFromIndex:11] stringByTrimmingCharactersInSet:blank];
    }
    return nil;
}

#pragma mark - requests

/* Per-request state the token handler reads; the handler is installed once. */
@interface WolfRequest : NSObject {
  @public
    WolfChatCodec *codec; /* nil in raw mode */
    uint32_t maxNew, delivered;
    BOOL cancelled;
    NSString *failure;
}
@end
@implementation WolfRequest
@end

static Q4DFlash2Runner *gRunner;
static Q4Decoder *gStableTarget;
static BOOL gCheckpoint;
static WolfChatCodec *gCodec;
static WolfRequest *gRequest;
static uint32_t gContext, gVocab;
static uint32_t gStreamRows, gMaxCaptureRows, gMaxCheckpointSuffix;
static uint32_t *gPrompt, *gTokens; /* gContext entries each: prompt <= context-1, output <= max_tokens <= context-1 */

static BOOL serve(NSData *line) {
    NSError *err = nil;
    id parsed = [NSJSONSerialization JSONObjectWithData:line options:0 error:&err];
    if (![parsed isKindOfClass:NSDictionary.class]) return reject(@"request must be a JSON object");
    NSDictionary *request = parsed;
    static NSSet *allowed;
    if (!allowed) allowed = [NSSet setWithObjects:@"messages", @"tools", @"input_ids", @"max_tokens", @"reuse", nil];
    for (id key in request)
        if (![allowed containsObject:key]) return reject([NSString stringWithFormat:@"unknown request field %@", key]);

    int64_t maxTokens = 0;
    if (!json_integer(request[@"max_tokens"], &maxTokens) || maxTokens < 1 || maxTokens >= (int64_t)gContext)
        return reject([NSString stringWithFormat:@"max_tokens must be an integer in 1...%u", gContext - 1]);
    BOOL reuse = NO;
    if (request[@"reuse"] && !json_bool(request[@"reuse"], &reuse)) return reject(@"reuse must be a boolean");

    id messages = request[@"messages"], inputIDs = request[@"input_ids"];
    if ((messages != nil) == (inputIDs != nil)) return reject(@"supply exactly one of messages or input_ids");
    const BOOL raw = inputIDs != nil;
    uint32_t count = 0;
    if (raw) {
        if (request[@"tools"]) return reject(@"tools require messages");
        if (![inputIDs isKindOfClass:NSArray.class]) return reject(@"input_ids must be an array");
        NSArray *ids = inputIDs;
        if (!ids.count || ids.count >= gContext)
            return reject([NSString stringWithFormat:@"input_ids must hold 1...%u tokens", gContext - 1]);
        for (NSUInteger i = 0; i < ids.count; ++i) {
            int64_t id64 = 0;
            if (!json_integer(ids[i], &id64) || id64 < 0 || id64 >= (int64_t)gVocab)
                return reject([NSString stringWithFormat:@"input_ids[%lu] is not a token ID in 0...%u",
                               (unsigned long)i, gVocab - 1]);
            gPrompt[i] = (uint32_t)id64;
        }
        count = (uint32_t)ids.count;
    } else {
        NSMutableDictionary *chat = [@{@"messages": messages} mutableCopy];
        if (request[@"tools"]) chat[@"tools"] = request[@"tools"];
        NSData *encoded = [gCodec encodeRequest:chat error:&err];
        if (!encoded) return reject(err.localizedDescription ?: @"cannot encode the chat request");
        if (!encoded.length || encoded.length % sizeof(uint32_t)) return reject(@"the chat codec returned a malformed prompt");
        const size_t n = encoded.length / sizeof(uint32_t);
        if (n >= gContext)
            return reject([NSString stringWithFormat:@"prompt of %zu tokens leaves no room to generate in a %u token context", n, gContext]);
        memcpy(gPrompt, encoded.bytes, encoded.length);
        for (size_t i = 0; i < n; ++i)
            if (gPrompt[i] >= gVocab) return reject(@"the chat codec produced a token outside the vocabulary");
        count = (uint32_t)n;
    }
    if (maxTokens > (int64_t)(gContext - count))
        return reject([NSString stringWithFormat:@"prompt of %u tokens plus max_tokens %lld exceeds the %u token context",
                       count, (long long)maxTokens, gContext]);

    if (!reuse) [gRunner invalidateSession];
    const uint32_t prefix = raw ? 0 : (uint32_t)gCodec.systemPrefixTokens;
    uint32_t checkpoint = 0;
    if (prefix >= WolfMinPrefix && count - prefix <= gMaxCheckpointSuffix && gStreamRows) {
        const uint32_t start = (prefix - 1) / gStreamRows * gStreamRows;
        const uint32_t rows = MIN(gStreamRows, count - start);
        if (rows > WolfTileLimit && rows <= gMaxCaptureRows) checkpoint = prefix;
    }
    if (gStableTarget) {
        /* A suffix on the single-token path does not use streaming arithmetic.
         * A suffix crossing the macro boundary would replay a different tile. */
        if (checkpoint && (count - checkpoint <= WolfTileLimit ||
            count > (checkpoint - 1) / gStreamRows * gStreamRows + gStreamRows)) checkpoint = 0;
        gStableTarget.streamPrefixBoundary = checkpoint;
    }
    gRunner.sessionPrefixTokens = gCheckpoint ? checkpoint : 0;
    WolfRequest *state = [WolfRequest new];
    state->codec = raw ? nil : gCodec;
    state->maxNew = (uint32_t)maxTokens;
    gRequest = state;
    const Q4SpecOptions options = {.k = WolfDraftK, .max_new = (uint32_t)maxTokens,
        .eos = WolfStopIDs, .n_eos = sizeof WolfStopIDs / sizeof *WolfStopIDs};
    Q4DFlash2Stats stats = {0};
    const BOOL ok = [gRunner generate:gPrompt count:count options:options output:gTokens stats:&stats error:&err];
    gRequest = nil;

    if (!ok || state->cancelled || state->failure) {
        return reject(state->cancelled ? @"cancelled" : state->failure ?: err.localizedDescription ?: @"generation failed");
    }
    if (!stats.n_tokens || stats.n_tokens > (uint64_t)maxTokens || state->delivered != stats.n_tokens) {
        return reject([NSString stringWithFormat:@"token stream disagrees with the output (%u streamed, %llu generated)",
                       state->delivered, (unsigned long long)stats.n_tokens]);
    }
    const uint32_t n = (uint32_t)stats.n_tokens;
    NSMutableDictionary *done = [@{@"type": @"done", @"prompt_tokens": @(count),
        @"cached_tokens": @(gRunner.cachedPromptTokens), @"completion_tokens": @(n)} mutableCopy];
    NSString *finish = stats.stop == SD_STOP_EOS ? @"stop" : @"length";
    if (raw) {
        NSMutableArray *tokens = [NSMutableArray arrayWithCapacity:n];
        for (uint32_t i = 0; i < n; ++i) [tokens addObject:@(gTokens[i])];
        done[@"tokens"] = tokens;
    } else {
        NSDictionary *message = [gCodec finishWithError:&err];
        if (!message) {
            return reject(err.localizedDescription ?: @"invalid assistant response");
        }
        if ([message[@"tool_calls"] count]) finish = @"tool_calls";
        done[@"message"] = message;
    }
    done[@"finish_reason"] = finish;
    if (![NSJSONSerialization isValidJSONObject:done]) {
        return reject(@"the assistant response is not serializable");
    }
    return emit_event(done);
}

/* Newline-delimited reader on fd 0 with a hard line limit; an overlong line is drained and flagged, never stored.
 * 1: a line (possibly final without newline), 0: EOF, -1: read error. */
static int read_line(NSMutableData *line, size_t limit, BOOL *tooLong) {
    static unsigned char buffer[1 << 16];
    static size_t position, length;
    line.length = 0;
    *tooLong = NO;
    BOOL any = NO;
    for (;;) {
        if (position == length) {
            ssize_t n;
            do n = read(STDIN_FILENO, buffer, sizeof buffer); while (n < 0 && errno == EINTR);
            if (n < 0) return -1;
            if (n == 0) return any ? 1 : 0;
            position = 0;
            length = (size_t)n;
        }
        any = YES;
        const unsigned char *newline = memchr(buffer + position, '\n', length - position);
        const size_t take = newline ? (size_t)(newline - (buffer + position)) : length - position;
        if (!*tooLong) {
            if (line.length + take > limit) { *tooLong = YES; line.length = 0; }
            else [line appendBytes:buffer + position length:take];
        }
        position += take + (newline ? 1 : 0);
        if (newline) return 1;
    }
}

static BOOL blank(NSData *line) {
    const unsigned char *p = line.bytes;
    for (NSUInteger i = 0; i < line.length; ++i)
        if (p[i] != ' ' && p[i] != '\t' && p[i] != '\r') return NO;
    return YES;
}

#pragma mark - startup

int main(int argc, const char *argv[]) { @autoreleasepool {
    const BOOL help = argc == 2 && !strcmp(argv[1], "--help");
    if (help || argc < 6) {
        fprintf(help ? stdout : stderr,
                "usage: wolf_worker PACK SPLIT DRAFT Q4DRAFT TOKENIZER_DIR [--budget-mib N] [--context N]\n"
                "  --routing fixed16|legacy                       default: fixed16\n"
                "  --prefix-checkpoint | --no-prefix-checkpoint   default: on\n"
                "  --selective-prefill | --no-selective-prefill   default: off\n"
                "Use --routing legacy --selective-prefill for the previous worker defaults.\n"
                "Without --routing, M1MOE_STABLE_PREFIX=0 selects legacy and 1 selects fixed16.\n");
        return help ? 0 : 2;
    }
    NSString *paths[5];
    for (int i = 0; i < 5; ++i) {
        paths[i] = [NSString stringWithUTF8String:argv[i + 1]];
        if (!paths[i].length) return die(@"PACK SPLIT DRAFT Q4DRAFT TOKENIZER_DIR must be non-empty UTF-8 paths");
    }
    NSString *pack = paths[0], *splitDir = paths[1], *draftDir = paths[2], *q4Dir = paths[3], *tokenizerDir = paths[4];
    uint64_t budgetMiB = WolfDefaultBudgetMiB, context = WolfDefaultContext;
    BOOL budgetSet = NO, contextSet = NO;
    const char *stable = getenv("M1MOE_STABLE_PREFIX");
    BOOL fixed16 = !stable || !strcmp(stable, "1");
    BOOL checkpoint = YES, selective = NO;
    BOOL routingSet = NO, checkpointSet = NO, selectiveSet = NO;
    const uint64_t physicalMiB = NSProcessInfo.processInfo.physicalMemory >> 20;
    for (int i = 6; i < argc; ++i) {
        const BOOL more = i + 1 < argc;
        if (!strcmp(argv[i], "--budget-mib") && more && !budgetSet) {
            budgetSet = YES;
            if (!parse_uint(argv[++i], physicalMiB, &budgetMiB) || !budgetMiB)
                return die([NSString stringWithFormat:@"--budget-mib must be an integer in 1...%llu (physical memory)", physicalMiB]);
        } else if (!strcmp(argv[i], "--context") && more && !contextSet) {
            contextSet = YES;
            if (!parse_uint(argv[++i], INT32_MAX, &context) || context < 2)
                return die(@"--context must be an integer of at least 2 and at most 2147483647");
        } else if (!strcmp(argv[i], "--routing") && more && !routingSet) {
            routingSet = YES;
            const char *policy = argv[++i];
            if (strcmp(policy, "fixed16") && strcmp(policy, "legacy"))
                return die(@"--routing must be fixed16 or legacy");
            fixed16 = !strcmp(policy, "fixed16");
        } else if (!checkpointSet && (!strcmp(argv[i], "--prefix-checkpoint") || !strcmp(argv[i], "--no-prefix-checkpoint"))) {
            checkpointSet = YES;
            checkpoint = !strcmp(argv[i], "--prefix-checkpoint");
        } else if (!selectiveSet && (!strcmp(argv[i], "--selective-prefill") || !strcmp(argv[i], "--no-selective-prefill"))) {
            selectiveSet = YES;
            selective = !strcmp(argv[i], "--selective-prefill");
        } else {
            return die([NSString stringWithFormat:@"unknown, repeated or incomplete argument %s", argv[i]]);
        }
    }

    /* Protocol output owns a private descriptor; anything the engine prints to fd 1 goes to stderr. */
    gOutFD = dup(STDOUT_FILENO);
    if (gOutFD < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) return die(@"cannot reserve the protocol output descriptor");
    signal(SIGPIPE, SIG_IGN);
    struct sigaction action = {.sa_handler = on_cancel, .sa_flags = SA_RESTART};
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGUSR1, &action, NULL)) return die(@"cannot install the SIGUSR1 handler");

    NSError *err = nil;
    NSString *dir = NSBundle.mainBundle.executableURL.URLByResolvingSymlinksInPath.URLByDeletingLastPathComponent.path;
    NSDictionary *cfgRoot = json_file([dir stringByAppendingPathComponent:@"config.json"], &err);
    NSDictionary *cfg = [cfgRoot isKindOfClass:NSDictionary.class] ? cfgRoot[@"text_config"] : nil;
    if (![cfg isKindOfClass:NSDictionary.class]) return die(@"config.json with text_config must sit beside the executable");
    if ([cfg[@"max_position_embeddings"] respondsToSelector:@selector(unsignedLongLongValue)] &&
        context > [cfg[@"max_position_embeddings"] unsignedLongLongValue])
        return die(@"--context exceeds the model's max_position_embeddings");

    /* Identity: the draft must name the repository the pack was built from; the runner then compares the pack's
     * full repo@revision#config_sha256 on both sides, and the packed payload is verified against its pinned source. */
    NSDictionary *manifest = json_file([pack stringByAppendingPathComponent:@"manifest.json"], &err);
    NSString *identity = [manifest isKindOfClass:NSDictionary.class] ? identity_of(manifest[@"source"]) : nil;
    if (!identity) return die(@"pack manifest.json carries no source{repo,revision,config_sha256}");
    NSString *baseModel = readme_base_model([draftDir stringByAppendingPathComponent:@"README.md"]);
    if (![baseModel isEqualToString:manifest[@"source"][@"repo"]])
        return die([NSString stringWithFormat:@"DFlash2 base_model %@ is not the pack's source repository %@",
                    baseModel ?: @"(missing)", manifest[@"source"][@"repo"]]);

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) return die(@"Metal is unavailable");

    q4_decoder_options options = {0};
    options.expertMode = Q4DecoderExpertSplitExact;
    options.batchedAffine = YES;      /* --target-dense */
    options.deferredEngram = YES;
    options.b1Affine = YES;
    options.b1HCFusions = 7;
    options.batchedMoE = YES;
    options.prefixCommit = YES;
    options.finalTailMMA = YES;
    options.wholeExpertLRU = YES;
    options.forceExactSplit = YES;    /* implied by the whole-expert LRU */
    options.pressureAdapt = YES;
    options.streamBase = YES;
    options.selectivePrefill = selective;
    options.tileLimit = WolfTileLimit;
    options.splitIoWorkers = WolfIOWorkers;
    options.splitMemoryBudgetBytes = budgetMiB << 20;
    options.exactRecoveryCBLayers = Q4_DECODER_LAYERS;
    options.exactRecoveryCBWidthMask = Q4_DECODER_EXACT_EVENT_WIDTH_MASK;
    options.specIndirectChunkLayers = Q4_DECODER_SPEC_INDIRECT_AUTO;

    /* Automatic state reserve for the largest request this context admits, with dense prefill and draft taps. */
    state_model model;
    if (!state_model_from_config(cfg, &model)) return die(@"config.json text_config lacks a dimension the state estimate needs");
    const uint64_t streamM = context > options.tileLimit ? MIN(context, (uint64_t)q4_stream_prefill_limit(YES, YES)) : 0;
    const state_estimate estimate = state_estimate_compute(model, (state_run){
        .cap = context, .maxPrompt = context, .streamM = streamM, .dense = streamM >= 64,
        .tileLimit = options.tileLimit, .rollback = state_needs_rollback(&options, YES),
        .taps = YES, .cpuZ = q4_decoder_stream_cpu_z_enabled(),
        .cpuRouted = q4_stream_cpu_routed(device, streamM, YES)});
    const uint64_t baseReserve = estimate.totalBytes;
    if (baseReserve >= options.splitMemoryBudgetBytes)
        return die([NSString stringWithFormat:@"state reserve of %llu MiB for a %llu token context exhausts the %llu MiB budget",
                    baseReserve >> 20, (unsigned long long)context, (unsigned long long)budgetMiB]);
    const uint64_t wiredWeights = dflash2_weights_metal_budget_bytes(
        [q4Dir stringByAppendingPathComponent:@"weights.bin"].fileSystemRepresentation, 4);
    const uint64_t draftReserve = wiredWeights ? wiredWeights + [Q4DFlash2 workingBufferBytes] : 0;
    if (!draftReserve || draftReserve >= options.splitMemoryBudgetBytes - baseReserve)
        return die(@"draft Metal reserve plus state reserve exhausts the budget, or the packed draft payload is missing");
    options.splitStateReserveBytes = baseReserve + draftReserve;

    id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:[dir stringByAppendingPathComponent:@"decoder.metallib"]] error:&err];
    if (!library) return die(err.localizedDescription ?: @"cannot load decoder.metallib beside the executable");
    Q4Decoder *decoder = [[Q4Decoder alloc] initWithPackDirectory:pack config:cfg device:device library:library
                                                   splitDirectory:splitDir options:options error:&err];
    if (!decoder) return die(err.localizedDescription ?: @"cannot load the target model");
    Q4DenseAffine *dense = [[Q4DenseAffine alloc] initWithDevice:device library:library error:&err];
    Q4DenseExperts *denseExperts = dense ? [[Q4DenseExperts alloc] initWithDevice:device library:library error:&err] : nil;
    if (!denseExperts) return die(err.localizedDescription ?: @"dense prefill projections are unavailable");
    [decoder setPrefillDense:dense experts:denseExperts];
    if (!decoder.finalTailMMAAvailable) return die(@"final-tail MMA is unavailable on this device or metallib");
    gVocab = decoder.vocabSize;
    for (size_t i = 0; i < sizeof WolfStopIDs / sizeof *WolfStopIDs; ++i)
        if (WolfStopIDs[i] < 0 || (uint32_t)WolfStopIDs[i] >= gVocab) return die(@"a stop token lies outside the model vocabulary");

    Q4DFlash2 *draft = [[Q4DFlash2 alloc] initWithDecoder:decoder weightsDirectory:draftDir library:library
                                          packedDirectory:q4Dir bits:4 batchedHead:YES error:&err];
    if (!draft) return die(err.localizedDescription ?: @"cannot load the DFlash2 draft");
    if (!draft.weightPayloadSHA256.length) return die(@"the DFlash2 draft payload carries no verified digest");
    draft.concurrentDispatch = YES;
    draft.fusedGateUp = YES;
    gRunner = [[Q4DFlash2Runner alloc] initWithTarget:decoder draft:draft targetIdentity:identity draftIdentity:identity
                                            draftName:@"qwen4-dflash2-162f0a55" artifactSHA256:draft.weightPayloadSHA256];
    gRunner.combinedRoundAppend = YES;

    gCodec = [[WolfChatCodec alloc] initWithDirectory:tokenizerDir error:&err];
    if (!gCodec) return die(err.localizedDescription ?: @"cannot load the tokenizer");

    gContext = (uint32_t)context;
    gPrompt = calloc(gContext, sizeof *gPrompt);
    gTokens = calloc(gContext, sizeof *gTokens);
    if (!gPrompt || !gTokens) return die(@"cannot allocate the request buffers");
    gRunner.sessionCapacity = gContext;
    /* Capture overlaps the original prefill, but not its discarded speculative
     * rollback arena. The draft backup is copied after stream scratch release.
     * On a hit both snapshots coexist with the suffix. Charge any excess to
     * unused rows of hStream, mlpIn, moeOut and streamTaps, never headroom. */
    gCheckpoint = checkpoint;
    if (fixed16) gStableTarget = decoder;
    if ((checkpoint || gStableTarget) && streamM && decoder.sessionPrefixBytes) {
        const uint64_t row = (model.hcCount + 2 + Q4_DFLASH2_TAP_COUNT) * model.hidden * sizeof(float);
        uint64_t available = baseReserve - estimate.bufferBytes - estimate.hostBytes - estimate.headroomBytes;
        for (unsigned i = 0; i < estimate.count; ++i)
            if (!strcmp(estimate.terms[i].name, "deltanet_rollback_snapshots")) available += estimate.terms[i].bytes;
        const uint64_t target = decoder.sessionPrefixBytes + gStableTarget.sessionRouteBytes;
        const uint64_t extra = target > available ? target - available : 0;
        const uint64_t captureRows = (extra + row - 1) / row;
        gStreamRows = (uint32_t)streamM;
        if (captureRows < streamM) gMaxCaptureRows = (uint32_t)(streamM - captureRows);
        const uint64_t bytes = target + (context > draft.ringCapacity ? draft.sessionPrefixBytes : 0);
        const uint64_t borrowed = (bytes + row - 1) / row;
        if (borrowed < streamM) gMaxCheckpointSuffix = (uint32_t)(streamM - borrowed);
    }
    gRunner.tokenHandler = ^BOOL(const uint32_t *tokens, uint32_t count) {
        WolfRequest *state = gRequest;
        if (!state) return NO;
        if (gCancel) { state->cancelled = YES; return NO; }
        if (!tokens || !count) return YES;
        if (count > state->maxNew - state->delivered) {
            state->failure = @"the runner streamed more tokens than max_tokens";
            return NO;
        }
        state->delivered += count;
        if (!state->codec) return YES;
        @autoreleasepool {
            NSString *text = [state->codec consumeTokens:tokens count:count];
            if (text.length && !emit_event(@{@"type": @"delta", @"content": text})) {
                state->failure = gOutBroken ? @"worker output closed" : @"cannot serialize a text delta";
                return NO;
            }
        }
        return YES;
    };
    [decoder resetPressureClock];

    q4_decoder_memory memory = {0};
    [decoder getMemoryFootprint:&memory];
    fprintf(stderr, "wolf_worker: ready %s, context %u, budget %llu MiB (state %llu MiB, draft %llu MiB, %llu expert slots), "
                    "routing=%s checkpoint=%s selective=%s, K=%d\n",
            identity.UTF8String, gContext, (unsigned long long)budgetMiB, (unsigned long long)(baseReserve >> 20),
            (unsigned long long)(draftReserve >> 20), (unsigned long long)memory.split_low_slots,
            fixed16 ? "fixed16" : "legacy", checkpoint ? "on" : "off", selective ? "on" : "off", WolfDraftK);

    /* An accepted line may hold a full context of token text; nothing larger is read into memory. */
    const size_t maxLine = ((size_t)1 << 20) + (size_t)gContext * 512;
    NSMutableData *line = [NSMutableData data];
    for (;;) {
        BOOL tooLong = NO;
        const int status = read_line(line, maxLine, &tooLong);
        if (status < 0) return die(@"cannot read stdin");
        if (!status) return 0;
        @autoreleasepool {
            gCancel = 0; /* a cancel for an already finished request must not abort this one */
            if (tooLong) {
                [gRunner invalidateSession];
                reject([NSString stringWithFormat:@"request line exceeds %zu bytes", maxLine]);
            } else if (!blank(line) && !serve(line)) {
                [gRunner invalidateSession];
            }
        }
        if (gOutBroken) return die(@"stdout closed");
    }
} }
