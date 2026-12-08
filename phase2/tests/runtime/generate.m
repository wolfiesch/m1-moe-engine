/* Generate from raw token IDs (JSON array on stdin); logits and greedy selection both run on Metal. */
#import "../../../src/runtime/decoder.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fail(NSString *message) { fprintf(stderr,"generate: %s\n",message.UTF8String); return 1; }
#include "verify_target.h"
int main(int argc, const char *argv[]) { @autoreleasepool {
    if (argc != 3) return fail(@"usage: generate PACK NEW_TOKENS|--check-target < token-ids.json");
    const BOOL check = strcmp(argv[2],"--check-target")==0;
    char *end = NULL; errno = 0; long requested = strtol(check ? "5" : argv[2],&end,10);
    if (errno || !end || *end || requested <= 0 || requested > UINT32_MAX) return fail(@"Expected positive new-token count fitting uint32");
    NSError *err = nil;
    NSData *input = [NSFileHandle.fileHandleWithStandardInput readDataToEndOfFileAndReturnError:&err];
    if (!input) return fail(err.localizedDescription);
    NSArray *tokens = [NSJSONSerialization JSONObjectWithData:input options:0 error:&err];
    if (![tokens isKindOfClass:NSArray.class] || !tokens.count || tokens.count > UINT32_MAX-(uint32_t)requested) return fail(@"Expected nonempty JSON token array within position limit");
    NSURL *dir = NSBundle.mainBundle.executableURL.URLByDeletingLastPathComponent;
    NSData *raw = [NSData dataWithContentsOfURL:[dir URLByAppendingPathComponent:@"config.json"] options:0 error:&err];
    NSDictionary *cfg = raw ? [NSJSONSerialization JSONObjectWithData:raw options:0 error:&err][@"text_config"] : nil;
    if (!cfg) return fail(err.localizedDescription ?: @"No text_config");
    NSMutableData *ids = [NSMutableData dataWithLength:tokens.count * sizeof(uint32_t)]; uint32_t *v = ids.mutableBytes;
    for (NSUInteger i=0; i<tokens.count; ++i) {
        NSNumber *t = tokens[i];
        if (![t isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)t) == CFBooleanGetTypeID() || t.doubleValue != t.unsignedIntValue || t.unsignedIntValue >= [cfg[@"vocab_size"] unsignedIntValue]) return fail(@"Invalid token ID");
        v[i] = t.unsignedIntValue;
    }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLLibrary> lib = [device newLibraryWithURL:[dir URLByAppendingPathComponent:@"decoder.metallib"] error:&err];
    if (!lib) return fail(err.localizedDescription ?: @"Metal unavailable");
    Q4Decoder *d = [[Q4Decoder alloc] initWithPackDirectory:[NSString stringWithUTF8String:argv[1]] config:cfg device:device library:lib error:&err];
    if (!d) return fail(err.localizedDescription);
    if (check) return verify_target(d,v,(uint32_t)tokens.count);
    if (![d resetWithCapacity:(uint32_t)(tokens.count+requested-1) error:&err]) return fail(err.localizedDescription);
    NSMutableArray *output = [NSMutableArray array]; uint32_t token;
    if (![d append:v count:(uint32_t)tokens.count logits:NULL greedy:&token error:&err]) return fail(err.localizedDescription);
    /* A fixed-count raw engine witness, independent of chat stop-string policy. */
    for (long i=0; i<requested; i++) {
        [output addObject:@(token)];
        if (i+1<requested && ![d append:&token count:1 logits:NULL greedy:&token error:&err]) return fail(err.localizedDescription);
    }
    NSData *json = [NSJSONSerialization dataWithJSONObject:@{@"mode":@"fixed-count greedy",@"prefix_tokens":@(tokens.count),@"generated_ids":output} options:0 error:&err];
    if (!json) return fail(err.localizedDescription);
    fwrite(json.bytes,1,json.length,stdout); fputc('\n',stdout); return 0;
} }
