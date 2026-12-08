// metalfamily.m - prints the default Metal device's name and supported GPU families as JSON (read-only).
// Build: clang -O2 -fobjc-arc -framework Metal -framework Foundation metalfamily.m -o metalfamily
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
int main(void) {
  @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    if (!d) { printf("{\"device\": null}\n"); return 1; }
    NSMutableArray *fam = [NSMutableArray array];
    struct { const char *n; long f; } t[] = {
      {"Apple1", MTLGPUFamilyApple1}, {"Apple2", MTLGPUFamilyApple2}, {"Apple3", MTLGPUFamilyApple3}, {"Apple4", MTLGPUFamilyApple4},
      {"Apple5", MTLGPUFamilyApple5}, {"Apple6", MTLGPUFamilyApple6}, {"Apple7", MTLGPUFamilyApple7}, {"Apple8", MTLGPUFamilyApple8},
      {"Apple9", MTLGPUFamilyApple9}, {"Common1", MTLGPUFamilyCommon1}, {"Common2", MTLGPUFamilyCommon2}, {"Common3", MTLGPUFamilyCommon3},
      {"Metal3", MTLGPUFamilyMetal3},
    };
    for (size_t i = 0; i < sizeof t / sizeof t[0]; i++) if ([d supportsFamily:(MTLGPUFamily)t[i].f]) [fam addObject:@(t[i].n)];
    if (@available(macOS 26.0, *)) { if ([d supportsFamily:MTLGPUFamilyMetal4]) [fam addObject:@"Metal4"]; }
    NSDictionary *o = @{ @"device": d.name, @"supported_families": fam, @"has_unified_memory": @(d.hasUnifiedMemory),
                         @"recommended_max_working_set_bytes": @(d.recommendedMaxWorkingSetSize), @"max_buffer_length": @(d.maxBufferLength) };
    NSData *j = [NSJSONSerialization dataWithJSONObject:o options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:nil];
    printf("%s\n", (const char *)[[[NSString alloc] initWithData:j encoding:NSUTF8StringEncoding] UTF8String]);
  }
  return 0;
}
