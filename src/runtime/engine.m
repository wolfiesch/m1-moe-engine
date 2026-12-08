#import "decoder.h"
#include "../tok/engine.h"
#include "../tok/util.h"
#include <limits.h>

static int failure(char *err, size_t size, NSError *error) {
    return m1_err(err,size,M1_EIO,"%s",error.localizedDescription.UTF8String ?: "Metal runtime unavailable");
}
int m1_engine_open(const m1_engine_opts *opts, m1_engine **out, char *err, size_t size) {
    if (!out) return M1_EINVAL;
    *out = NULL;
    if (!opts || !opts->model || !*opts->model) return m1_err(err,size,M1_EINVAL,"--engine-model requires a packed model directory");
    if (opts->mem_budget_bytes) return m1_err(err,size,M1_EUNSUPPORTED,"Resident reference backend has no streaming budget; omit --mem-budget on a host with sufficient RAM");
    @autoreleasepool {
        NSURL *dir = NSBundle.mainBundle.executableURL.URLByDeletingLastPathComponent;
        NSError *e = nil;
        NSData *data = [NSData dataWithContentsOfURL:[dir URLByAppendingPathComponent:@"config.json"] options:0 error:&e];
        if (!data) return failure(err,size,e);
        NSDictionary *cfg = [NSJSONSerialization JSONObjectWithData:data options:0 error:&e];
        if (![cfg isKindOfClass:NSDictionary.class] || ![cfg[@"text_config"] isKindOfClass:NSDictionary.class]) return m1_err(err,size,M1_EDATA,"Invalid config.json beside executable");
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return m1_err(err,size,M1_EUNSUPPORTED,"No Metal device available");
        id<MTLLibrary> lib = [device newLibraryWithURL:[dir URLByAppendingPathComponent:@"decoder.metallib"] error:&e];
        if (!lib) return failure(err,size,e);
        NSString *pack = [NSString stringWithUTF8String:opts->model];
        if ([pack.lastPathComponent isEqual:@"manifest.json"]) pack = pack.stringByDeletingLastPathComponent;
        Q4Decoder *decoder = [[Q4Decoder alloc] initWithPackDirectory:pack config:cfg[@"text_config"] device:device library:lib error:&e];
        if (!decoder) return failure(err,size,e);
        *out = (__bridge_retained void *)decoder;
        return M1_OK;
    }
}
const char *m1_engine_name(const m1_engine *e) { (void)e; return "metal-resident-40layer-v1"; }
int m1_engine_last_logits(m1_engine *e, const int32_t *ids, size_t n, float *logits, size_t vocab, char *err, size_t size) {
    @autoreleasepool {
        Q4Decoder *d = (__bridge Q4Decoder *)(void *)e;
        if (!d || !ids || !logits || !n || n>UINT32_MAX || vocab!=d.vocabSize) return m1_err(err,size,M1_EINVAL,"Invalid prefix length, vocabulary or logits buffer");
        NSError *why = nil;
        return [d resetWithCapacity:(uint32_t)n error:&why] && [d append:(const uint32_t *)ids count:(uint32_t)n logits:logits greedy:NULL error:&why] ? M1_OK : failure(err,size,why);
    }
}
void m1_engine_close(m1_engine *e) { if (e) CFRelease(e); }
