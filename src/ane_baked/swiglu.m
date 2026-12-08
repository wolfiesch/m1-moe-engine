// swiglu.m -- baked shared-expert block on the Apple Neural Engine (see swiglu.h for the contract).
//
// Route (private AppleNeuralEngine.framework, normal runtime calls only; the same route as the
// phase0/ane_probe baked kernels):
//   _ANEInMemoryModelDescriptor modelWithMILText:weights:optionsPlist:
//   -> _ANEInMemoryModel inMemoryModelWithDescriptor:  (compileWithQoS:/loadWithQoS: wrapper calls)
//   -> _ANERequest + _ANEIOSurfaceObject, evaluated with -[_ANEClient evaluateWithModel:options:request:qos:error:]
// The framework reads the model from <NSTemporaryDirectory()>/<hexStringIdentifier>; this file creates
// that directory (it must not pre-exist) with model.mil and weights/<name>.bin, and on destroy removes
// only that exact directory after validating its name.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <CommonCrypto/CommonDigest.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <stdatomic.h>
#import <sys/stat.h>
#import <time.h>
#import "swiglu.h"

static const unsigned kAswQoS = 21;
static atomic_uint gAswLive = 0;

static inline uint64_t aswNowNs(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static inline double aswMs(uint64_t a, uint64_t b) { return (double)(b - a) / 1e6; }

static NSString *aswErr(NSError *e) {
    if (!e) return @"returned NO without NSError";
    NSString *t = [NSString stringWithFormat:@"%@ code=%ld: %@", e.domain, (long)e.code, e.localizedDescription];
    return t.length > 700 ? [t substringToIndex:700] : t;
}

static NSString *aswSha256(NSData *d) {
    uint8_t h[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(d.bytes, (CC_LONG)d.length, h);
    NSMutableString *s = [NSMutableString string];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) [s appendFormat:@"%02x", h[i]];
    return s;
}

static IOSurfaceRef aswSurface(size_t bytes) {
    size_t alloc = (bytes + 65535) & ~(size_t)65535;
    if (alloc < 65536) alloc = 65536;
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef) @{
        (id)kIOSurfaceWidth: @(alloc), (id)kIOSurfaceHeight: @1, (id)kIOSurfaceBytesPerElement: @1,
        (id)kIOSurfaceBytesPerRow: @(alloc), (id)kIOSurfaceAllocSize: @(alloc), (id)kIOSurfacePixelFormat: @0});
    if (s) {
        IOSurfaceLock(s, 0, NULL);
        memset(IOSurfaceGetBaseAddress(s), 0, IOSurfaceGetAllocSize(s));
        IOSurfaceUnlock(s, 0, NULL);
    }
    return s;
}

// BLOBFILE container: 128-byte header (data chunk header at +64, payload at +128), BLOBFILE offset=64.
static NSData *aswBlob(const uint16_t *w, size_t n) {
    NSMutableData *d = [NSMutableData dataWithLength:128 + n * 2];
    uint8_t *b = d.mutableBytes;
    b[0] = 1; b[4] = 2;
    b[64] = 0xEF; b[65] = 0xBE; b[66] = 0xAD; b[67] = 0xDE; b[68] = 1;
    *(uint32_t *)(b + 72) = (uint32_t)(n * 2);
    *(uint32_t *)(b + 80) = 128;
    memcpy(b + 128, w, n * 2);
    return d;
}

static NSString *aswMil(uint32_t H, uint32_t I, uint32_t S, BOOL gate, NSString *tag) {
    NSMutableString *m = [NSMutableString stringWithString:
        @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
        @"{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
        @"{\"coremltools-version\", \"9.0\"}})]\n{\n"];
    [m appendFormat:@"  func main<ios18>(tensor<fp16, [1, %u, 1, %u]> x) {\n", H, S];
    [m appendString:
        @"    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
        @"    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"
        @"    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
        @"    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"
        @"    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"];
    NSString *(^wconst)(NSString *, uint32_t, uint32_t, NSString *) = ^NSString *(NSString *var, uint32_t o, uint32_t i, NSString *file) {
        return [NSString stringWithFormat:
            @"    tensor<fp16, [%u, %u, 1, 1]> %@ = const()[name=string(\"%@\"), val=tensor<fp16, [%u, %u, 1, 1]>"
            @"(BLOBFILE(path=string(\"@model_path/weights/%@.bin\"), offset=uint64(64)))];\n", o, i, var, var, o, i, file];
    };
    [m appendString:wconst(@"wg", I, H, @"gate")];
    [m appendString:wconst(@"wu", I, H, @"up")];
    [m appendString:wconst(@"wd", H, I, @"down")];
    if (gate) [m appendString:wconst(@"ws", 1, H, @"sgate")];
    NSString *(^conv)(NSString *, uint32_t, uint32_t, NSString *, NSString *) = ^NSString *(NSString *out, uint32_t oc, uint32_t ww, NSString *w, NSString *in) {
        return [NSString stringWithFormat:
            @"    tensor<fp16, [1, %u, 1, %u]> %@ = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, "
            @"weight=%@, x=%@)[name=string(\"c_%@\")];\n", oc, ww, out, w, in, out];
    };
    [m appendString:conv(@"g", I, S, @"wg", @"x")];
    [m appendString:conv(@"u", I, S, @"wu", @"x")];
    [m appendFormat:@"    tensor<fp16, [1, %u, 1, %u]> gs = sigmoid(x=g)[name=string(\"sig_g\")];\n", I, S];
    [m appendFormat:@"    tensor<fp16, [1, %u, 1, %u]> sg = mul(x=g, y=gs)[name=string(\"silu_g\")];\n", I, S];
    [m appendFormat:@"    tensor<fp16, [1, %u, 1, %u]> h = mul(x=sg, y=u)[name=string(\"silu_mul\")];\n", I, S];
    if (gate) {
        [m appendString:conv(@"d", H, S, @"wd", @"h")];
        [m appendString:conv(@"z", 1, S, @"ws", @"x")];
        [m appendFormat:@"    tensor<fp16, [1, 1, 1, %u]> zs = sigmoid(x=z)[name=string(\"sig_z\")];\n", S];
        [m appendFormat:@"    tensor<fp16, [1, %u, 1, %u]> y = mul(x=d, y=zs)[name=string(\"out_%@\")];\n", H, S, tag ?: @"static"];
    } else {
        [m appendFormat:
            @"    tensor<fp16, [1, %u, 1, %u]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, "
            @"weight=wd, x=h)[name=string(\"out_%@\")];\n", H, S, tag ?: @"static"];
    }
    [m appendString:@"  } -> (y);\n}\n"];
    return m;
}

static size_t aswDirBytes(NSString *dir) {
    size_t total = 0;
    NSDirectoryEnumerator *en = [[NSFileManager defaultManager] enumeratorAtPath:dir];
    for (NSString *p in en) {
        struct stat st;
        if (lstat([dir stringByAppendingPathComponent:p].fileSystemRepresentation, &st) == 0 && S_ISREG(st.st_mode)) total += (size_t)st.st_size;
    }
    return total;
}

static BOOL aswLoadFramework(NSString **why) {
    static BOOL ok;
    static NSString *reason;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        void *h = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        if (!h) reason = [NSString stringWithFormat:@"cannot dlopen AppleNeuralEngine.framework: %s", dlerror()];
        ok = h != NULL;
    });
    if (!ok && why) *why = reason;
    return ok;
}

@interface ASWImpl : NSObject {
  @public
    ane_swiglu_info info;
    uint32_t hidden, inter, tokens;
    IOSurfaceRef in, out;
    BOOL dirRemoved;
    NSString *dir, *hex, *note;
    id model, client, request, inObj, outObj;
    BOOL loaded;
}
- (int)buildFrom:(const ane_swiglu_desc *)d error:(NSString **)err;
- (int)evalError:(NSString **)err;
- (void)teardown;
@end

@implementation ASWImpl

- (int)buildFrom:(const ane_swiglu_desc *)d error:(NSString **)err {
    NSString *why = nil;
    if (!aswLoadFramework(&why)) { *err = why; return ANE_SWIGLU_UNSUPPORTED; }
    Class cDesc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    Class cModel = NSClassFromString(@"_ANEInMemoryModel");
    Class cClient = NSClassFromString(@"_ANEClient");
    Class cIO = NSClassFromString(@"_ANEIOSurfaceObject");
    Class cReq = NSClassFromString(@"_ANERequest");
    SEL selDesc = NSSelectorFromString(@"modelWithMILText:weights:optionsPlist:");
    SEL selModel = NSSelectorFromString(@"inMemoryModelWithDescriptor:");
    SEL selCompile = NSSelectorFromString(@"compileWithQoS:options:error:");
    SEL selLoad = NSSelectorFromString(@"loadWithQoS:options:error:");
    SEL selShared = NSSelectorFromString(@"sharedConnection");
    SEL selObj = NSSelectorFromString(@"objectWithIOSurface:");
    SEL selReq = NSSelectorFromString(@"requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:");
    if (!cDesc || !cModel || !cClient || !cIO || !cReq || ![cDesc respondsToSelector:selDesc] ||
        ![cModel respondsToSelector:selModel] || ![cModel instancesRespondToSelector:selCompile] ||
        ![cModel instancesRespondToSelector:selLoad] || ![cClient respondsToSelector:selShared] ||
        ![cIO respondsToSelector:selObj] || ![cReq respondsToSelector:selReq]) {
        *err = @"required _ANE descriptor/model/client/request classes or selectors missing";
        return ANE_SWIGLU_UNSUPPORTED;
    }
    BOOL gate = d->shared_gate != NULL;
    NSString *tag = d->unique_tag ? [NSString stringWithUTF8String:d->unique_tag] : nil;
    NSString *mil = aswMil(hidden, inter, tokens, gate, tag);
    NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
    snprintf(info.mil_sha256, sizeof info.mil_sha256, "%s", aswSha256(milData).UTF8String);

    size_t hi = (size_t)hidden * inter;
    NSMutableArray<NSString *> *names = [NSMutableArray arrayWithObjects:@"gate", @"up", @"down", nil];
    NSMutableArray<NSData *> *blobs = [NSMutableArray arrayWithObjects:aswBlob(d->gate_proj, hi), aswBlob(d->up_proj, hi),
                                                                         aswBlob(d->down_proj, hi), nil];
    if (gate) { [names addObject:@"sgate"]; [blobs addObject:aswBlob(d->shared_gate, hidden)]; }
    NSMutableDictionary *weights = [NSMutableDictionary dictionary];
    info.weight_bytes = 0;
    for (NSUInteger i = 0; i < names.count; i++) {
        weights[[NSString stringWithFormat:@"@model_path/weights/%@.bin", names[i]]] = @{@"offset": @0, @"data": blobs[i]};
        info.weight_bytes += blobs[i].length - 128;
    }
    info.has_shared_gate = gate;
    @try {
        id desc = ((id (*)(Class, SEL, id, id, id))objc_msgSend)(cDesc, selDesc, milData, weights, nil);
        if (!desc) { *err = @"modelWithMILText:weights:optionsPlist: returned nil"; return ANE_SWIGLU_FAILED; }
        model = ((id (*)(Class, SEL, id))objc_msgSend)(cModel, selModel, desc);
        if (!model) { *err = @"inMemoryModelWithDescriptor: returned nil"; return ANE_SWIGLU_FAILED; }
        client = ((id (*)(Class, SEL))objc_msgSend)(cClient, selShared);
        if (!client) { *err = @"_ANEClient sharedConnection returned nil"; return ANE_SWIGLU_FAILED; }
        hex = ((id (*)(id, SEL))objc_msgSend)(model, NSSelectorFromString(@"hexStringIdentifier"));
        if (!hex.length) { *err = @"hexStringIdentifier empty"; return ANE_SWIGLU_FAILED; }
        snprintf(info.model_id, sizeof info.model_id, "%s", hex.UTF8String);
        dir = [NSTemporaryDirectory() stringByAppendingPathComponent:hex];
        NSFileManager *fm = [NSFileManager defaultManager];
        if ([fm fileExistsAtPath:dir]) { *err = [NSString stringWithFormat:@"model directory unexpectedly pre-exists (%@)", hex]; dir = nil; return ANE_SWIGLU_FAILED; }
        NSError *e = nil;
        if (![fm createDirectoryAtPath:[dir stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:&e]) {
            *err = [NSString stringWithFormat:@"create model dir: %@", aswErr(e)]; dir = nil; return ANE_SWIGLU_FAILED;
        }
        if (![milData writeToFile:[dir stringByAppendingPathComponent:@"model.mil"] atomically:YES]) { *err = @"write model.mil failed"; return ANE_SWIGLU_FAILED; }
        for (NSUInteger i = 0; i < names.count; i++) {
            NSString *p = [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"weights/%@.bin", names[i]]];
            if (![blobs[i] writeToFile:p atomically:YES]) { *err = [NSString stringWithFormat:@"write %@.bin failed", names[i]]; return ANE_SWIGLU_FAILED; }
        }
        e = nil;
        uint64_t t0 = aswNowNs();
        BOOL ok = ((BOOL (*)(id, SEL, unsigned, id, NSError **))objc_msgSend)(model, selCompile, kAswQoS, @{}, &e);
        info.compile_ms = aswMs(t0, aswNowNs());
        if (!ok) { *err = [NSString stringWithFormat:@"compile rejected: %@", aswErr(e)]; return ANE_SWIGLU_UNSUPPORTED; }
        e = nil;
        t0 = aswNowNs();
        ok = ((BOOL (*)(id, SEL, unsigned, id, NSError **))objc_msgSend)(model, selLoad, kAswQoS, @{}, &e);
        info.load_ms = aswMs(t0, aswNowNs());
        if (!ok) { *err = [NSString stringWithFormat:@"load failed: %@", aswErr(e)]; return ANE_SWIGLU_FAILED; }
        loaded = YES;
        info.model_dir_bytes = aswDirBytes(dir);

        size_t row = ((size_t)tokens * 2 + 63) / 64 * 64;
        info.row_bytes = row;
        in = aswSurface((size_t)hidden * row);
        out = aswSurface((size_t)hidden * row);
        if (!in || !out) { *err = @"IOSurfaceCreate failed"; return ANE_SWIGLU_FAILED; }
        inObj = ((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(cIO, selObj, in);
        outObj = ((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(cIO, selObj, out);
        request = ((id (*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(cReq, selReq, @[inObj], @[@0], @[outObj], @[@0], nil, nil, @0);
        if (!request) { *err = @"_ANERequest creation returned nil"; return ANE_SWIGLU_FAILED; }
    } @catch (NSException *x) {
        *err = [NSString stringWithFormat:@"exception: %@", x.reason];
        return ANE_SWIGLU_FAILED;
    }
    return ANE_SWIGLU_OK;
}

- (int)evalError:(NSString **)err {
    NSError *e = nil;
    BOOL ok;
    @try {
        ok = ((BOOL (*)(id, SEL, id, id, id, unsigned, NSError **))objc_msgSend)(
            client, NSSelectorFromString(@"evaluateWithModel:options:request:qos:error:"), model, @{}, request, kAswQoS, &e);
    } @catch (NSException *x) {
        *err = [NSString stringWithFormat:@"eval exception: %@", x.reason];
        return ANE_SWIGLU_FAILED;
    }
    if (!ok) { *err = aswErr(e); return ANE_SWIGLU_FAILED; }
    return ANE_SWIGLU_OK;
}

- (void)teardown {
    @try {
        if (loaded) {
            NSError *e = nil;
            ((BOOL (*)(id, SEL, unsigned, NSError **))objc_msgSend)(model, NSSelectorFromString(@"unloadWithQoS:error:"), kAswQoS, &e);
            loaded = NO;
        }
        SEL selPurge = NSSelectorFromString(@"purgeCompiledModel");
        if (model && [model respondsToSelector:selPurge]) ((void (*)(id, SEL))objc_msgSend)(model, selPurge);
    } @catch (NSException *x) { note = [NSString stringWithFormat:@"unload/purge exception: %@", x.reason]; }
    if (dir.length) {
        // Only the exact per-model directory this instance created: <tmp>/<hexStringIdentifier>.
        NSString *expect = [NSTemporaryDirectory() stringByAppendingPathComponent:hex];
        NSCharacterSet *bad = [[NSCharacterSet characterSetWithCharactersInString:@"0123456789ABCDEFabcdef_"] invertedSet];
        struct stat st;
        BOOL idOK = hex.length >= 32 && [hex rangeOfCharacterFromSet:bad].location == NSNotFound;
        if (!idOK || ![dir isEqualToString:expect]) {
            note = @"refused to remove unexpected model directory";
        } else if (lstat(dir.fileSystemRepresentation, &st) != 0) {
            dirRemoved = YES;
        } else if (!S_ISDIR(st.st_mode)) {
            note = @"model path is not a directory; left in place";
        } else {
            NSError *e = nil;
            dirRemoved = [[NSFileManager defaultManager] removeItemAtPath:dir error:&e];
            if (!dirRemoved) note = [NSString stringWithFormat:@"remove failed: %@", aswErr(e)];
        }
    } else {
        dirRemoved = YES;   // nothing was created
    }
    if (in) { CFRelease(in); in = NULL; }
    if (out) { CFRelease(out); out = NULL; }
}
@end

static void aswSetErr(char *err, size_t cap, NSString *s) {
    if (err && cap) snprintf(err, cap, "%s", s.UTF8String);
}

struct ane_swiglu { void *impl; };   // CFBridgingRetain'd ASWImpl

int ane_swiglu_create(const ane_swiglu_desc *d, ane_swiglu **outH, char *err, size_t errcap) {
    if (outH) *outH = NULL;
    if (!d || !outH || !d->hidden || !d->inter || !d->tokens || !d->gate_proj || !d->up_proj || !d->down_proj) {
        aswSetErr(err, errcap, @"invalid arguments");
        return ANE_SWIGLU_FAILED;
    }
    @autoreleasepool {
        ASWImpl *impl = [ASWImpl new];
        impl->hidden = d->hidden; impl->inter = d->inter; impl->tokens = d->tokens;
        NSString *why = nil;
        int rc = [impl buildFrom:d error:&why];
        if (rc != ANE_SWIGLU_OK) {
            [impl teardown];
            if (!impl->dirRemoved) why = [why stringByAppendingFormat:@" (cleanup: %@)", impl->note ?: @"model dir not removed"];
            aswSetErr(err, errcap, why);
            return rc;
        }
        ane_swiglu *h = malloc(sizeof *h);
        impl->info.live_functions = atomic_fetch_add(&gAswLive, 1) + 1;
        h->impl = (void *)CFBridgingRetain(impl);
        *outH = h;
    }
    return ANE_SWIGLU_OK;
}

static ASWImpl *aswImpl(const ane_swiglu *h) { return (__bridge ASWImpl *)h->impl; }

IOSurfaceRef ane_swiglu_input(const ane_swiglu *h) { return h ? aswImpl(h)->in : NULL; }
IOSurfaceRef ane_swiglu_output(const ane_swiglu *h) { return h ? aswImpl(h)->out : NULL; }
const ane_swiglu_info *ane_swiglu_get_info(const ane_swiglu *h) { return h ? &aswImpl(h)->info : NULL; }

int ane_swiglu_eval(ane_swiglu *h, char *err, size_t errcap) {
    if (!h) { aswSetErr(err, errcap, @"null handle"); return ANE_SWIGLU_FAILED; }
    @autoreleasepool {
        NSString *why = nil;
        int rc = [aswImpl(h) evalError:&why];
        if (rc != ANE_SWIGLU_OK) aswSetErr(err, errcap, why);
        return rc;
    }
}

int ane_swiglu_destroy(ane_swiglu *h, char *err, size_t errcap) {
    if (!h) return 1;
    int removed;
    @autoreleasepool {
        ASWImpl *impl = (ASWImpl *)CFBridgingRelease(h->impl);
        [impl teardown];
        removed = impl->dirRemoved ? 1 : 0;
        if (!removed || impl->note) aswSetErr(err, errcap, impl->note ?: @"model dir not removed");
        atomic_fetch_sub(&gAswLive, 1);
    }
    free(h);
    return removed;
}
