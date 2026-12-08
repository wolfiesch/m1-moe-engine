/* Real full-model witness: MTP-drafted speculative greedy vs plain greedy on ONE resident target.
 *
 *   mtp_run PACK MTP_DIR OUT.json [--prompts NAME,NAME|all] [--k 1,2,..7] [--max-new N] [--repeats R] [--eos config|ID,ID] [--trace]
 *
 * One process holds exactly one trunk (Q4Decoder) and one MTP executor sharing its queue and lm_head. For every
 * prompt and repeat it runs plain greedy (single-token appends) and, for every k, the speculative runner, and
 * compares the generated ids. Counters are exact; wall times are one clock per run and carry the load average
 * seen when the run started. The JSON artifact is rewritten after every prompt. No fallback: any engine error
 * ends the run and is recorded. Prompts are processed shortest first when `all`. Exit: 0 all sequences identical,
 * 3 a spec run differed from plain greedy (or plain was not repeatable), 1 an engine/setup error. */
#import "../../../src/runtime/mtp_decode.h"
#import "../../../src/draft/mtp.h"
#import <CommonCrypto/CommonDigest.h>
#include <mach/mach.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <time.h>

static int die(NSString *m) { fprintf(stderr, "mtp_run: %s\n", m.UTF8String); return 1; }
static double now_s(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }

static id json_file(NSString *path, NSError **err) {
    NSData *d = [NSData dataWithContentsOfFile:path options:0 error:err];
    return d ? [NSJSONSerialization JSONObjectWithData:d options:0 error:err] : nil;
}

static NSString *identity_of(NSDictionary *source) {
    NSString *repo = source[@"repo"], *rev = source[@"revision"], *cfg = source[@"config_sha256"];
    if (![repo isKindOfClass:NSString.class] || ![rev isKindOfClass:NSString.class] || ![cfg isKindOfClass:NSString.class] || !repo.length || !rev.length || !cfg.length) return nil;
    return [NSString stringWithFormat:@"%@@%@#%@", repo, rev, cfg];
}

static NSString *sha256_file(NSString *path) {
    FILE *f = fopen(path.fileSystemRepresentation, "rb"); if (!f) return nil;
    CC_SHA256_CTX c; CC_SHA256_Init(&c);
    size_t cap = 8u << 20; unsigned char *buf = malloc(cap); size_t n;
    while ((n = fread(buf, 1, cap, f)) > 0) CC_SHA256_Update(&c, buf, (CC_LONG)n);
    BOOL bad = ferror(f); fclose(f); free(buf); if (bad) return nil;
    unsigned char h[CC_SHA256_DIGEST_LENGTH]; CC_SHA256_Final(h, &c);
    NSMutableString *s = [NSMutableString string];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) [s appendFormat:@"%02x", h[i]];
    return s;
}

static NSDictionary *mem(id<MTLDevice> dev, NSString *label) {
    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    task_vm_info_data_t vm; mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &cnt);
    return @{@"at": label, @"rss_peak_bytes": @((uint64_t)ru.ru_maxrss), @"phys_footprint_bytes": @(vm.phys_footprint),
             @"resident_bytes": @(vm.resident_size), @"metal_allocated_bytes": @(dev.currentAllocatedSize)};
}

static NSString *sysctl_str(const char *name) {
    char buf[256]; size_t n = sizeof buf;
    return sysctlbyname(name, buf, &n, NULL, 0) == 0 ? [NSString stringWithUTF8String:buf] : @"";
}

static NSArray *u32_array(const uint32_t *v, uint64_t n) {
    NSMutableArray *a = [NSMutableArray arrayWithCapacity:n]; for (uint64_t i = 0; i < n; ++i) [a addObject:@(v[i])]; return a;
}

static NSDictionary *stats_dict(const Q4SpecStats *s) {
    NSMutableArray *hist = [NSMutableArray array]; for (int i = 0; i <= Q4_SPEC_MAX_DRAFT; ++i) [hist addObject:@(s->matched_hist[i])];
    return @{@"stop": @(s->stop), @"n_tokens": @(s->n_tokens), @"rounds": @(s->rounds), @"drafted": @(s->drafted), @"matched": @(s->matched),
             @"emitted": @(s->emitted), @"verified_inputs": @(s->verified_inputs), @"matched_hist": hist, @"no_draft_rounds": @(s->no_draft_rounds),
             @"target_prefill_passes": @(s->target_prefill_passes), @"target_decode_passes": @(s->target_decode_passes),
             @"target_replay_rounds": @(s->target_replay_rounds), @"draft_tiles": @(s->draft_tiles), @"draft_tile_rows": @(s->draft_tile_rows),
             @"draft_chain_steps": @(s->draft_chain_steps), @"draft_truncations": @(s->draft_truncations),
             @"prefill_s": @(s->prefill_s), @"decode_s": @(s->decode_s), @"target_verify_s": @(s->target_verify_s),
             @"target_resolve_s": @(s->target_resolve_s), @"draft_tile_s": @(s->draft_tile_s), @"draft_chain_s": @(s->draft_chain_s),
             @"draft_truncate_s": @(s->draft_truncate_s)};
}

static int64_t first_divergence(const uint32_t *a, uint64_t na, const uint32_t *b, uint64_t nb) {
    uint64_t n = MIN(na, nb); for (uint64_t i = 0; i < n; ++i) if (a[i] != b[i]) return (int64_t)i;
    return na == nb ? -1 : (int64_t)n;
}

static double median(NSArray<NSNumber *> *v) {
    if (!v.count) return 0; NSArray *s = [v sortedArrayUsingSelector:@selector(compare:)];
    return s.count % 2 ? [s[s.count / 2] doubleValue] : ([s[s.count / 2 - 1] doubleValue] + [s[s.count / 2] doubleValue]) / 2;
}

static BOOL write_json(NSDictionary *root, NSString *path) {
    NSData *j = [NSJSONSerialization dataWithJSONObject:root options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:nil];
    return j && [j writeToFile:path atomically:YES];
}

int main(int argc, const char *argv[]) { @autoreleasepool {
    if (argc < 4) return die(@"usage: mtp_run PACK MTP_DIR OUT.json [--prompts NAME,..|all] [--k 1,2,..] [--max-new N] [--repeats R] [--eos config|ID,..] [--trace]");
    NSString *pack = [NSString stringWithUTF8String:argv[1]], *mtpDir = [NSString stringWithUTF8String:argv[2]], *outPath = [NSString stringWithUTF8String:argv[3]];
    NSString *promptsArg = @"all", *kArg = @"1", *eosArg = nil; long maxNew = 32, repeats = 1; BOOL trace = NO;
    for (int i = 4; i < argc; ++i) {
        const char *a = argv[i]; BOOL more = i + 1 < argc;
        if (!strcmp(a, "--trace")) trace = YES;
        else if (!strcmp(a, "--prompts") && more) promptsArg = [NSString stringWithUTF8String:argv[++i]];
        else if (!strcmp(a, "--k") && more) kArg = [NSString stringWithUTF8String:argv[++i]];
        else if (!strcmp(a, "--eos") && more) eosArg = [NSString stringWithUTF8String:argv[++i]];
        else if (!strcmp(a, "--max-new") && more) maxNew = strtol(argv[++i], NULL, 10);
        else if (!strcmp(a, "--repeats") && more) repeats = strtol(argv[++i], NULL, 10);
        else return die([NSString stringWithFormat:@"unknown or incomplete argument %s", a]);
    }
    if (maxNew < 1 || maxNew > 4096 || repeats < 1 || repeats > 100) return die(@"--max-new must be 1...4096 and --repeats 1...100");
    NSMutableArray<NSNumber *> *ks = [NSMutableArray array];
    for (NSString *p in [kArg componentsSeparatedByString:@","]) {
        long k = strtol(p.UTF8String, NULL, 10); if (k < 1 || k > Q4_SPEC_MAX_DRAFT) return die(@"--k values must be 1...7"); [ks addObject:@(k)];
    }
    NSError *err = nil;
    NSString *dir = NSBundle.mainBundle.executableURL.URLByDeletingLastPathComponent.path;
    NSDictionary *cfgRoot = json_file([dir stringByAppendingPathComponent:@"config.json"], &err), *cfg = cfgRoot[@"text_config"];
    NSDictionary *prompts = json_file([dir stringByAppendingPathComponent:@"prompt_tokens.json"], &err);
    if (!cfg || !prompts) return die(err.localizedDescription ?: @"missing config.json / prompt_tokens.json next to the executable");
    NSMutableArray<NSString *> *names = [NSMutableArray array];
    if ([promptsArg isEqualToString:@"all"]) names = [[[prompts allKeys] sortedArrayUsingComparator:^NSComparisonResult(NSString *a, NSString *b) {
        NSComparisonResult c = [prompts[a][@"n_tokens"] compare:prompts[b][@"n_tokens"]]; return c ?: [a compare:b]; }] mutableCopy];
    else for (NSString *n in [promptsArg componentsSeparatedByString:@","]) { if (!prompts[n]) return die([@"unknown prompt " stringByAppendingString:n]); [names addObject:n]; }

    int32_t eosIds[8]; uint32_t nEos = 0;
    if (eosArg) {
        NSArray *list;
        if ([eosArg isEqualToString:@"config"]) { NSDictionary *g = json_file([dir stringByAppendingPathComponent:@"generation_config.json"], &err); list = g[@"eos_token_id"]; if (![list isKindOfClass:NSArray.class]) return die(@"generation_config.json has no eos_token_id list"); }
        else list = [eosArg componentsSeparatedByString:@","];
        for (id e in list) { if (nEos == 8) return die(@"too many stop tokens"); eosIds[nEos++] = (int32_t)[e intValue]; }
    }

    /* identities: the draft must name the exact source revision the pack was built from */
    NSDictionary *manifest = json_file([pack stringByAppendingPathComponent:@"manifest.json"], &err);
    NSDictionary *mtpSource = json_file([mtpDir stringByAppendingPathComponent:@"source.json"], &err);
    NSString *tid = identity_of(manifest[@"source"]), *did = identity_of(mtpSource[@"source"]);
    if (!tid || !did) return die(@"pack manifest.json or MTP source.json carries no source{repo,revision,config_sha256}");
    NSString *artifact = [mtpDir stringByAppendingPathComponent:@"mtp.safetensors"];
    double t0 = now_s(); NSString *sha = sha256_file(artifact); double shaS = now_s() - t0;
    if (!sha) return die(@"cannot hash mtp.safetensors");

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:[dir stringByAppendingPathComponent:@"decoder.metallib"]] error:&err];
    if (!lib) return die(err.localizedDescription ?: @"Metal unavailable");
    NSMutableArray *memory = [NSMutableArray arrayWithObject:mem(device, @"start")];
    t0 = now_s();
    Q4Decoder *dec = [[Q4Decoder alloc] initWithPackDirectory:pack config:cfg device:device library:lib error:&err];
    if (!dec) return die(err.localizedDescription);
    double decS = now_s() - t0; [memory addObject:mem(device, @"after trunk load")];
    t0 = now_s();
    Q4MTP *mtp = [[Q4MTP alloc] initWithDecoder:dec mtpDirectory:mtpDir library:lib config:cfg error:&err];
    if (!mtp) return die(err.localizedDescription ?: @"MTP init failed");
    double mtpS = now_s() - t0; [memory addObject:mem(device, @"after MTP load")];
    Q4SpecRunner *runner = [[Q4SpecRunner alloc] initWithTarget:dec draft:mtp targetIdentity:tid draftIdentity:did draftName:@"qwen4-mtp-blk40" artifactSHA256:sha];

    NSMutableDictionary *root = [@{
        @"tool": @"phase2/tests/mtp_decode/mtp_run.m", @"pack": pack, @"mtp_dir": mtpDir, @"pack_id": manifest[@"pack_id"] ?: @"",
        @"target_identity": tid, @"draft_identity": did, @"mtp_artifact_sha256": sha, @"mtp_artifact_hash_s": @(shaS),
        @"hardware": @{@"model": sysctl_str("hw.model"), @"cpu": sysctl_str("machdep.cpu.brand_string"), @"os": NSProcessInfo.processInfo.operatingSystemVersionString,
                       @"physical_memory_bytes": @(NSProcessInfo.processInfo.physicalMemory), @"metal_device": device.name},
        @"options": @{@"prompts": names, @"k": ks, @"max_new": @(maxNew), @"repeats": @(repeats), @"eos": eosArg ?: @"none (fixed-count)", @"trace": @(trace)},
        @"load_s": @{@"trunk": @(decS), @"mtp": @(mtpS)}, @"memory": memory,
        @"clock": @"CLOCK_UPTIME_RAW wall per generation; plain = single-token appends on the same decoder; MTP shares the decoder queue/lm_head",
        @"complete": @NO,
    } mutableCopy];
    NSMutableArray *runs = [NSMutableArray array], *warm = [NSMutableArray array];
    root[@"runs"] = runs; root[@"warmup"] = warm;

    /* fresh-process warmup on the shortest selected prompt: compiles/caches pipelines for the plain and the speculative path; not measured */
    NSString *wname = names[0];
    for (NSString *n in names) if ([prompts[n][@"n_tokens"] intValue] < [prompts[wname][@"n_tokens"] intValue]) wname = n;
    NSArray *wids = prompts[wname][@"input_ids"];
    uint32_t wp[4096]; if (wids.count > 4096) return die(@"warmup prompt too long");
    for (NSUInteger i = 0; i < wids.count; ++i) wp[i] = [wids[i] unsignedIntValue];
    uint32_t wo[16]; Q4SpecStats ws;
    Q4SpecOptions wopt = {.k = (uint32_t)[ks.lastObject unsignedIntValue], .max_new = 8, .eos = NULL, .n_eos = 0, .trace = NO};
    for (int pass = 0; pass < 2; ++pass) {
        BOOL ok = pass == 0 ? [runner generatePlain:wp count:(uint32_t)wids.count options:wopt output:wo stats:&ws error:&err]
                            : [runner generate:wp count:(uint32_t)wids.count options:wopt output:wo stats:&ws error:&err];
        if (!ok) { root[@"error"] = [NSString stringWithFormat:@"warmup %s failed: %@", pass ? "spec" : "plain", err.localizedDescription]; write_json(root, outPath); return die(root[@"error"]); }
        [warm addObject:@{@"mode": pass ? @"spec" : @"plain", @"prompt": wname, @"stats": stats_dict(&ws), @"memory": mem(device, @"warmup")}];
    }

    int exitCode = 0;
    uint32_t *plain = calloc(maxNew + 8, sizeof *plain), *spec = calloc(maxNew + 8, sizeof *spec), *plain0 = calloc(maxNew + 8, sizeof *plain0);
    for (NSString *name in names) {
        NSArray *ids = prompts[name][@"input_ids"]; NSUInteger count = ids.count;
        uint32_t *p = malloc(count * sizeof *p); for (NSUInteger i = 0; i < count; ++i) p[i] = [ids[i] unsignedIntValue];
        uint64_t plain0N = 0; NSMutableDictionary<NSNumber *, NSMutableDictionary *> *firstSpec = [NSMutableDictionary dictionary];
        for (long r = 0; r < repeats; ++r) {
            Q4SpecOptions o = {.k = 1, .max_new = (uint32_t)maxNew, .eos = nEos ? eosIds : NULL, .n_eos = nEos, .trace = trace};
            Q4SpecStats ps; double load[1] = {0}; getloadavg(load, 1);
            if (![runner generatePlain:p count:(uint32_t)count options:o output:plain stats:&ps error:&err]) {
                root[@"error"] = [NSString stringWithFormat:@"%@ plain r%ld: %@", name, r, err.localizedDescription]; write_json(root, outPath); return die(root[@"error"]);
            }
            BOOL repeatable = YES;
            if (r == 0) { memcpy(plain0, plain, ps.n_tokens * sizeof *plain); plain0N = ps.n_tokens; }
            else repeatable = first_divergence(plain, ps.n_tokens, plain0, plain0N) < 0;
            if (!repeatable) { exitCode = 3; fprintf(stderr, "mtp_run: %s plain greedy NOT repeatable on repeat %ld\n", name.UTF8String, r); }
            [runs addObject:@{@"prompt": name, @"prompt_tokens": @(count), @"repeat": @(r), @"mode": @"plain", @"k": @0, @"loadavg1": @(load[0]),
                              @"stats": stats_dict(&ps), @"tokens": u32_array(plain, ps.n_tokens), @"plain_repeatable": @(repeatable)}];
            fprintf(stderr, "[%s r%ld] plain  n=%llu decode_s=%.3f prefill_s=%.3f load=%.2f\n", name.UTF8String, r, ps.n_tokens, ps.decode_s, ps.prefill_s, load[0]);
            for (NSNumber *kn in ks) {
                o.k = kn.unsignedIntValue; Q4SpecStats ss; getloadavg(load, 1);
                if (![runner generate:p count:(uint32_t)count options:o output:spec stats:&ss error:&err]) {
                    root[@"error"] = [NSString stringWithFormat:@"%@ spec k=%u r%ld: %@", name, o.k, r, err.localizedDescription]; write_json(root, outPath);
                    return die(root[@"error"]);
                }
                int64_t div = first_divergence(spec, ss.n_tokens, plain, ps.n_tokens);
                NSMutableDictionary *rec = [@{@"prompt": name, @"prompt_tokens": @(count), @"repeat": @(r), @"mode": @"spec", @"k": kn, @"loadavg1": @(load[0]),
                    @"stats": stats_dict(&ss), @"tokens": u32_array(spec, ss.n_tokens), @"identical_to_plain": @(div < 0), @"first_divergence": @(div)} mutableCopy];
                if (div >= 0) {
                    exitCode = 3;
                    rec[@"divergence"] = @{@"index": @(div), @"spec": div < (int64_t)ss.n_tokens ? @(spec[div]) : [NSNull null], @"plain": div < (int64_t)ps.n_tokens ? @(plain[div]) : [NSNull null]};
                    fprintf(stderr, "[%s r%ld] k=%u SEQUENCE DIFFERS from plain greedy at token %lld (spec %lld tokens, plain %llu)\n", name.UTF8String, r, o.k, div, (long long)ss.n_tokens, ps.n_tokens);
                }
                if (trace) { NSMutableArray *tr = [NSMutableArray array]; for (NSDictionary *x in runner.roundTrace) [tr addObject:x]; rec[@"rounds_trace"] = tr; }
                /* counters are deterministic: a repeat that changes them is flagged */
                NSDictionary *sd = rec[@"stats"]; NSMutableDictionary *base = firstSpec[kn];
                if (!base) firstSpec[kn] = [@{@"rounds": sd[@"rounds"], @"matched": sd[@"matched"], @"hist": sd[@"matched_hist"]} mutableCopy];
                else if (![base[@"rounds"] isEqual:sd[@"rounds"]] || ![base[@"matched"] isEqual:sd[@"matched"]] || ![base[@"hist"] isEqual:sd[@"matched_hist"]]) {
                    rec[@"counters_changed_vs_repeat0"] = @YES; exitCode = 3; fprintf(stderr, "[%s r%ld] k=%u acceptance counters differ from repeat 0\n", name.UTF8String, r, o.k);
                }
                [runs addObject:rec];
                fprintf(stderr, "[%s r%ld] k=%u %s rounds=%llu drafted=%llu matched=%llu hist=%s replay=%llu decode_s=%.3f (plain %.3f)\n", name.UTF8String, r, o.k,
                        div < 0 ? "identical" : "DIFFERS", ss.rounds, ss.drafted, ss.matched, [[stats_dict(&ss)[@"matched_hist"] componentsJoinedByString:@","] UTF8String],
                        ss.target_replay_rounds, ss.decode_s, ps.decode_s);
            }
        }
        free(p);
        [memory addObject:mem(device, [@"after prompt " stringByAppendingString:name])];
        write_json(root, outPath);
    }

    /* per-k totals over every selected prompt (repeat 0 counters; wall = sum over prompts of the per-prompt median across repeats) */
    NSMutableDictionary *summary = [NSMutableDictionary dictionary];
    for (NSNumber *kn in ks) {
        uint64_t rounds = 0, drafted = 0, matched = 0, emitted = 0, replay = 0, tokens = 0, ident = 0, runsN = 0; uint64_t hist[Q4_SPEC_MAX_DRAFT + 1] = {0};
        double specWall = 0, plainWall = 0;
        for (NSString *name in names) {
            NSMutableArray *sw = [NSMutableArray array], *pw = [NSMutableArray array];
            for (NSDictionary *x in runs) {
                if (![x[@"prompt"] isEqual:name]) continue;
                if ([x[@"mode"] isEqual:@"plain"]) [pw addObject:x[@"stats"][@"decode_s"]];
                else if ([x[@"k"] isEqual:kn]) {
                    [sw addObject:x[@"stats"][@"decode_s"]]; runsN++; ident += [x[@"identical_to_plain"] boolValue];
                    if ([x[@"repeat"] intValue] == 0) {
                        NSDictionary *s = x[@"stats"]; rounds += [s[@"rounds"] unsignedLongLongValue]; drafted += [s[@"drafted"] unsignedLongLongValue];
                        matched += [s[@"matched"] unsignedLongLongValue]; emitted += [s[@"emitted"] unsignedLongLongValue];
                        replay += [s[@"target_replay_rounds"] unsignedLongLongValue]; tokens += [s[@"n_tokens"] unsignedLongLongValue];
                        for (int h = 0; h <= Q4_SPEC_MAX_DRAFT; ++h) hist[h] += [s[@"matched_hist"][h] unsignedLongLongValue];
                    }
                }
            }
            specWall += median(sw); plainWall += median(pw);
        }
        NSMutableArray *h = [NSMutableArray array]; for (int i = 0; i <= Q4_SPEC_MAX_DRAFT; ++i) [h addObject:@(hist[i])];
        BOOL eligible = repeats >= 3;
        summary[[kn stringValue]] = @{@"runs": @(runsN), @"identical_to_plain_runs": @(ident), @"rounds": @(rounds), @"drafted": @(drafted), @"matched": @(matched), @"emitted": @(emitted),
            @"accept_rate": drafted ? @((double)matched / (double)drafted) : [NSNull null], @"matched_hist": h, @"target_replay_rounds": @(replay), @"generated_tokens": @(tokens),
            @"tokens_per_verify_pass": rounds ? @((double)emitted / (double)rounds) : [NSNull null],
            @"spec_decode_s_sum_of_medians": @(specWall), @"plain_decode_s_sum_of_medians": @(plainWall),
            @"decode_wall_ratio_plain_over_spec": eligible && specWall > 0 ? @(plainWall / specWall) : [NSNull null],
            @"speed_claim_note": eligible ? @"median of >=3 repeats on a possibly shared machine: check loadavg1 per run before quoting" : @"fewer than 3 repeats: not a speed claim"};
    }
    root[@"summary_by_k"] = summary; root[@"complete"] = @YES; root[@"exit_code"] = @(exitCode);
    [memory addObject:mem(device, @"end")];
    if (!write_json(root, outPath)) return die(@"cannot write artifact");
    fprintf(stderr, "mtp_run: wrote %s (%lu runs), %s\n", outPath.UTF8String, (unsigned long)runs.count, exitCode ? "FAILURES RECORDED" : "all speculative sequences identical to plain greedy");
    free(plain); free(spec); free(plain0);
    return exitCode;
} }
