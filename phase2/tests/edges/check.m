#import "../../../src/runtime/edges.h"
#include "../../diff/fixture.h"
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define REQUIRE(...) do { if (!(__VA_ARGS__)) { fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,#__VA_ARGS__); exit(1); } } while (0)

static id<MTLDevice> device;
static id<MTLLibrary> library;
static id<MTLCommandQueue> queue;

static id<MTLBuffer> mapped_resident(const char *root) {
    NSString *path = [@(root) stringByAppendingPathComponent:@"resident.bin"];
    int fd = open(path.fileSystemRepresentation,O_RDONLY);
    REQUIRE(fd >= 0);
    struct stat st;
    REQUIRE(fstat(fd,&st) == 0);
    void *p = mmap(NULL,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
    close(fd);
    REQUIRE(p != MAP_FAILED);
    id<MTLBuffer> b = [device newBufferWithBytesNoCopy:p length:st.st_size options:MTLResourceStorageModeShared
                                          deallocator:^(void *a, NSUInteger size) { munmap(a,size); }];
    REQUIRE(b);
    return b;
}

static Q4NativeEdges *load_edges(const char *path, NSDictionary *config, packfmt **pack) {
    char err[256];
    const int rc = packfmt_open(path,pack,err,sizeof err);
    if (rc) fprintf(stderr,"%s: %s\n",path,err);
    REQUIRE(!rc);
    NSError *error = nil;
    Q4NativeEdges *edges = [[Q4NativeEdges alloc] initWithPack:*pack device:device library:library
                                                    resident:mapped_resident(path) textConfig:config error:&error];
    if (!edges) NSLog(@"Edges: %@",error);
    REQUIRE(edges);
    return edges;
}

static fixture *open_fixture(const char *directory) {
    fixture *f;
    char err[256];
    if (fixture_open(directory,&f,err,sizeof err)) { fprintf(stderr,"%s\n",err); exit(1); }
    return f;
}

static fixture_tensor_view tensor(fixture *f, const char *name) {
    fixture_tensor_view v;
    if (fixture_tensor(f,name,&v)) { fprintf(stderr,"Missing tensor %s\n",name); exit(1); }
    return v;
}

static void complete(id<MTLCommandBuffer> command) {
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) NSLog(@"Metal command: %@",command.error);
    REQUIRE(command.status == MTLCommandBufferStatusCompleted);
}

static id<MTLBuffer> shared(NSUInteger size) {
    id<MTLBuffer> result = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
    REQUIRE(result);
    return result;
}

/* Inject EOF into this test's own reader FD without modifying the pack. */
static void fail_prefetch(Q4NativeEdges *edges, packfmt *pack, uint32_t token) {
    packfmt_engram_view view;
    REQUIRE(packfmt_engram_row(pack,1,0,&view)==PACKFMT_OK);
    const int saved = dup(view.fd), empty = open("/dev/null",O_RDONLY);
    REQUIRE(saved >= 0 && empty >= 0 && dup2(empty,view.fd)==view.fd);
    close(empty);
    NSError *why = nil;
    Q4EdgeChunk *chunk = [edges beginChunkWithTokenIDs:&token count:1 validMask:NULL deferredRows:YES error:&why];
    REQUIRE(chunk);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block NSError *failure = nil;
    REQUIRE([edges whenRowsReady:chunk perform:^(NSError *e) {
        failure = e;
        if (!e) [cb commit];
        dispatch_semaphore_signal(done);
    } error:&why]);
    REQUIRE(!dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,5*NSEC_PER_SEC)));
    REQUIRE(failure && cb.status == MTLCommandBufferStatusNotEnqueued);
    REQUIRE(![edges whenRowsReady:chunk perform:^(NSError *e) { (void)e; abort(); } error:&why]);
    REQUIRE([edges finishChunk:chunk success:NO error:NULL]);
    REQUIRE(dup2(saved,view.fd)==view.fd);
    close(saved);
}

static id<MTLBuffer> prefix_tile(Q4NativeEdges *edges, const uint32_t *ids, const uint8_t *mask, size_t count,
                               const float *embedding, id<MTLBuffer> layerIn, NSUInteger start,
                               BOOL keep, BOOL deferred, uint32_t prefix) {
    NSError *error = nil;
    const size_t hidden = edges.hiddenSize, width = hidden*Q4_HC_STREAMS;
    const size_t bytes = count*width*sizeof(float);
    Q4EdgeChunk *tile = [edges beginChunkWithTokenIDs:ids count:(uint32_t)count validMask:mask deferredRows:deferred error:&error];
    if (!tile) NSLog(@"Tile: %@",error);
    REQUIRE(tile);
    REQUIRE(![edges resetSequence]);
    if (prefix) REQUIRE([edges preparePrefixCommitForChunk:tile error:&error]);
    id<MTLBuffer> ingress = shared(bytes), fused = shared(bytes);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    REQUIRE([edges encodeIngress:enc chunk:tile output:(hc_slice){ingress,0} error:&error]);
    [enc endEncoding];
    if (!deferred) {
        [cb commit];
        REQUIRE([edges waitForPLE:tile error:&error]);
    }
    REQUIRE([edges pleWorkspaceBytesForChunk:tile layer:2] == 0);
    const NSUInteger bytesWork = [edges pleWorkspaceBytesForChunk:tile layer:1];
    REQUIRE(bytesWork);
    id<MTLBuffer> scratch = shared(bytesWork);
    id<MTLCommandBuffer> pleCB = deferred ? cb : [queue commandBuffer];
    id<MTLComputeCommandEncoder> pleEnc = [pleCB computeCommandEncoder];
    const BOOL encoded = [edges encodePLE:pleEnc chunk:tile layer:1
                                    hidden:(hc_slice){layerIn,start*width*sizeof(float)} output:(hc_slice){fused,0}
                                 workspace:(hc_slice){scratch,0} error:&error];
    if (!encoded) NSLog(@"PLE: %@",error);
    REQUIRE(encoded);
    [pleEnc endEncoding];
    if (deferred) {
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        REQUIRE([edges whenRowsReady:tile perform:^(NSError *rowError) {
            REQUIRE(!rowError);
            [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
                REQUIRE(completed.status == MTLCommandBufferStatusCompleted);
                dispatch_semaphore_signal(done);
            }];
            [cb commit];
        } error:&error]);
        REQUIRE(!dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,10*NSEC_PER_SEC)));
    } else {
        [pleCB commit]; complete(cb); complete(pleCB);
    }
    if (prefix && prefix < count) {
        id<MTLCommandBuffer> resolve = [queue commandBuffer];
        REQUIRE([edges encodePrefixHistory:tile keep:prefix command:resolve error:&error]);
        REQUIRE(![edges finishChunk:tile keepingPrefix:prefix error:NULL]);
        REQUIRE(![edges finishChunk:tile success:YES error:NULL]);
        [resolve commit]; complete(resolve);
        if (keep) {
            REQUIRE(![edges finishChunk:tile keepingPrefix:prefix+1 error:NULL]);
            REQUIRE([edges finishChunk:tile keepingPrefix:prefix error:&error]);
        } else REQUIRE([edges finishChunk:tile success:NO error:&error]);
    } else REQUIRE([edges finishChunk:tile success:keep error:&error]);
    const float *actual = ingress.contents;
    if (embedding) for (size_t i = 0; i < count; ++i) for (size_t c = 0; c < Q4_HC_STREAMS; ++c)
        REQUIRE(!memcmp(actual+i*width+c*hidden,embedding+(start+i)*hidden,hidden*sizeof(float)));
    return fused;
}

static id<MTLBuffer> real_tile(Q4NativeEdges *edges, const uint32_t *ids, const uint8_t *mask, size_t count,
                             const float *embedding, id<MTLBuffer> layerIn, NSUInteger start, BOOL keep, BOOL deferred) {
    return prefix_tile(edges,ids,mask,count,embedding,layerIn,start,keep,deferred,0);
}

static void compare_rows(id<MTLBuffer> actual, id<MTLBuffer> sequential, NSUInteger first,
                         NSUInteger count, NSUInteger rowBytes) {
    REQUIRE(!memcmp(actual.contents,(const char *)sequential.contents+first*rowBytes,count*rowBytes));
}

static void partial_tiles(Q4NativeEdges *edges, const uint32_t *ids, const uint8_t *mask, id<MTLBuffer> hidden) {
    const NSUInteger rowBytes = (NSUInteger)edges.hiddenSize*Q4_HC_STREAMS*sizeof(float), rows = hidden.length/rowBytes;
    id<MTLBuffer> sequential = shared(hidden.length);
    REQUIRE([edges resetSequence]);
    for (NSUInteger i = 0; i < rows; ++i) @autoreleasepool {
        id<MTLBuffer> one = real_tile(edges,ids+i,mask+i,1,NULL,hidden,i,YES,i%2);
        memcpy((char *)sequential.contents+i*rowBytes,one.contents,rowBytes);
    }

    // Every strict partial keep of every DFlash2 width, then a tile wider
    // than the nine-row PLE history to exercise retention of evicted inputs.
    const uint32_t widths[] = {2,3,4,5,6,7,8,12};
    for (unsigned w = 0; w < sizeof widths/sizeof *widths; ++w) {
        const uint32_t width = widths[w];
        for (uint32_t keep = 1; keep < width; ++keep) @autoreleasepool {
            const NSUInteger start = width == 12 ? 6 : keep%3 == 0 ? 6 : keep%3 == 1 ? 15 : 0;
            const BOOL deferred = (width+keep)%2;
            REQUIRE([edges resetSequence]);
            if (start) real_tile(edges,ids,mask,start,NULL,hidden,0,YES,!deferred);
            id<MTLBuffer> candidate = prefix_tile(edges,ids+start,mask+start,width,NULL,hidden,start,YES,deferred,keep);
            compare_rows(candidate,sequential,start,keep,rowBytes);
            const NSUInteger next = start+keep;
            id<MTLBuffer> follow = real_tile(edges,ids+next,mask+next,4,NULL,hidden,next,YES,!deferred);
            compare_rows(follow,sequential,next,4,rowBytes);
        }
    }

    REQUIRE([edges resetSequence]);
    const uint32_t consecutive[][2] = {{8,3}, {8,7}, {6,4}};
    NSUInteger start = 6;
    real_tile(edges,ids,mask,start,NULL,hidden,0,YES,YES);
    for (unsigned i = 0; i < sizeof consecutive/sizeof *consecutive; ++i) {
        const uint32_t width = consecutive[i][0], keep = consecutive[i][1];
        id<MTLBuffer> candidate = prefix_tile(edges,ids+start,mask+start,width,NULL,hidden,start,YES,i%2,keep);
        compare_rows(candidate,sequential,start,keep,rowBytes);
        start += keep;
    }
    // The prepared full/zero paths and abandoning a completed selection
    // must leave the same next rows as the corresponding clean history.
    prefix_tile(edges,ids+start,mask+start,4,NULL,hidden,start,NO,YES,2);
    prefix_tile(edges,ids+start,mask+start,4,NULL,hidden,start,NO,NO,4);
    id<MTLBuffer> full = prefix_tile(edges,ids+start,mask+start,3,NULL,hidden,start,YES,YES,3);
    compare_rows(full,sequential,start,3,rowBytes);
    start += 3;
    compare_rows(real_tile(edges,ids+start,mask+start,3,NULL,hidden,start,YES,NO),sequential,start,3,rowBytes);
}

static void draft_embedding(Q4NativeEdges *edges, const uint32_t *ids, const float *embedding) {
    const uint32_t order[] = {7,1,7,0};
    const uint32_t count = sizeof order/sizeof order[0];
    const NSUInteger rowBytes = (NSUInteger)edges.hiddenSize*sizeof(float);
    const NSUInteger offset = 16;
    id<MTLBuffer> staging = shared(sizeof order);
    for (uint32_t i = 0; i < count; ++i) ((uint32_t *)staging.contents)[i] = ids[order[i]];
    id<MTLBuffer> gpuIDs = [device newBufferWithLength:sizeof order options:MTLResourceStorageModePrivate];
    REQUIRE(gpuIDs);
    id<MTLBuffer> output = shared(offset+(NSUInteger)count*Q4_HC_STREAMS*rowBytes);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:staging sourceOffset:0 toBuffer:gpuIDs destinationOffset:0 size:sizeof order];
    [blit endEncoding];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    NSError *error = nil;
    REQUIRE([edges encodeEmbeddings:enc tokenIDs:gpuIDs count:count output:(hc_slice){output,offset} error:&error]);
    [enc endEncoding]; [cb commit]; complete(cb);
    const char *actual = (const char *)output.contents+offset;
    for (uint32_t i = 0; i < count; ++i) for (uint32_t c = 0; c < Q4_HC_STREAMS; ++c)
        REQUIRE(!memcmp(actual+(i*Q4_HC_STREAMS+c)*rowBytes,embedding+order[i]*edges.hiddenSize,rowBytes));
}

static void real_edges(const char *path) {
    NSError *error = nil;
    NSData *configData = [NSData dataWithContentsOfFile:@"phase2/fixtures/common/config.json"];
    NSDictionary *config = [NSJSONSerialization JSONObjectWithData:configData options:0 error:&error][@"text_config"];
    REQUIRE(config);
    packfmt *pack;
    Q4NativeEdges *edges = load_edges(path,config,&pack);
    REQUIRE(edges.hiddenSize == 2048);
    fixture *l0 = open_fixture("phase2/fixtures/L00"), *l1 = open_fixture("phase2/oracle/results/L01");
    const fixture_tensor_view tok = tensor(l0,"in.input_ids"), embed = tensor(l0,"pref.embeddings");
    const fixture_tensor_view h = tensor(l1,"ple.in"), oracle = tensor(l1,"hc.attn.in");
    const size_t count = tok.tensor.shape[0], width = edges.hiddenSize*Q4_HC_STREAMS;
    uint32_t ids[8];
    REQUIRE(count == sizeof ids/sizeof ids[0]);
    for (size_t i = 0; i < count; ++i) ids[i] = (uint32_t)((const int64_t *)tok.data)[i];
    id<MTLBuffer> hidden = [device newBufferWithBytes:h.data length:h.tensor.range.bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> full = real_tile(edges,ids,NULL,count,embed.data,hidden,0,YES,NO);
    const float *got = full.contents, *want = oracle.data;
    double max = 0;
    for (size_t i = 0; i < count*width; ++i) {
        REQUIRE(isfinite(got[i]));
        max = fmax(max,fabs((double)got[i]-want[i]));
    }
    REQUIRE(max < 3e-5);
    REQUIRE([edges resetSequence]);
    fail_prefetch(edges,pack,ids[0]);
    const size_t split = 3;
    id<MTLBuffer> first = real_tile(edges,ids,NULL,split,embed.data,hidden,0,YES,YES);
    REQUIRE(!memcmp(first.contents,got,split*width*sizeof(float)));
    draft_embedding(edges,ids,embed.data);  // must leave the committed prefix unchanged
    id<MTLBuffer> aborted = real_tile(edges,ids+split,NULL,count-split,embed.data,hidden,split,NO,YES);
    id<MTLBuffer> rest = real_tile(edges,ids+split,NULL,count-split,embed.data,hidden,split,YES,YES);
    REQUIRE(!memcmp(rest.contents,got+split*width,(count-split)*width*sizeof(float)));
    REQUIRE(!memcmp(aborted.contents,rest.contents,rest.length));
    /* Put EOS and padding at tile boundaries after full convolution history.
     * Neither resets the convolution; both must reset subsequent n-grams. */
    uint32_t extended[26];
    uint8_t mask[26];
    id<MTLBuffer> extendedHidden = shared(26*width*sizeof(float));
    for (size_t i = 0; i < 26; ++i) {
        const size_t original = i % count;
        extended[i] = ids[original];
        mask[i] = i != 17;
        memcpy((float *)extendedHidden.contents+i*width,(const float *)h.data+original*width,width*sizeof(float));
    }
    memcpy(extended,ids,sizeof ids); memcpy(extended+9,ids,sizeof ids); memcpy(extended+18,ids,sizeof ids);
    extended[8] = [config[@"eos_token_id"] unsignedIntValue];
    REQUIRE([edges resetSequence]);
    id<MTLBuffer> longFull = real_tile(edges,extended,mask,26,NULL,extendedHidden,0,YES,NO);
    REQUIRE([edges resetSequence]);
    const size_t spans[] = {8,1,8,1,8};
    size_t start = 0;
    for (size_t i = 0; i < sizeof spans/sizeof spans[0]; ++i) {
        id<MTLBuffer> piece = real_tile(edges,extended+start,mask+start,spans[i],NULL,extendedHidden,start,YES,YES);
        REQUIRE(!memcmp(piece.contents,(const float *)longFull.contents+start*width,piece.length));
        start += spans[i];
    }
    /* Tiles staged ahead of time must give the rows of tiles planned when begun: in order, with a different tile
     * begun first, with the right tokens but a changed token tail, and after a reset discarded them. */
    REQUIRE([edges resetSequence]);
    id<MTLBuffer> plain = real_tile(edges,extended,NULL,26,NULL,extendedHidden,0,YES,NO);
    REQUIRE([edges resetSequence]);
    [edges stageTilesForTokenIDs:extended count:26 tile:8];
    for (size_t s = 0; s < 26; s += 8) {
        id<MTLBuffer> piece = real_tile(edges,extended+s,NULL,MIN((size_t)8,26-s),NULL,extendedHidden,s,YES,NO);
        REQUIRE(!memcmp(piece.contents,(const float *)plain.contents+s*width,piece.length));
    }
    REQUIRE([edges resetSequence]);
    id<MTLBuffer> lateRef = real_tile(edges,extended+8,NULL,8,NULL,extendedHidden,8,YES,NO);
    id<MTLBuffer> tailRef = real_tile(edges,extended,NULL,8,NULL,extendedHidden,0,YES,NO);
    REQUIRE([edges resetSequence]);
    [edges stageTilesForTokenIDs:extended count:26 tile:8];
    id<MTLBuffer> lateGot = real_tile(edges,extended+8,NULL,8,NULL,extendedHidden,8,YES,NO);
    id<MTLBuffer> tailGot = real_tile(edges,extended,NULL,8,NULL,extendedHidden,0,YES,NO);
    REQUIRE(!memcmp(lateGot.contents,lateRef.contents,lateRef.length));
    REQUIRE(!memcmp(tailGot.contents,tailRef.contents,tailRef.length));
    REQUIRE([edges resetSequence]);
    [edges stageTilesForTokenIDs:extended count:26 tile:8];
    REQUIRE([edges resetSequence]);
    id<MTLBuffer> fresh = real_tile(edges,extended+8,NULL,8,NULL,extendedHidden,8,YES,NO);
    REQUIRE(!memcmp(fresh.contents,lateRef.contents,lateRef.length));
    REQUIRE([edges resetSequence]);
    partial_tiles(edges,extended,mask,extendedHidden);
    REQUIRE(![edges beginChunkWithTokenIDs:(uint32_t[]){edges.vocabSize} count:1 validMask:NULL error:&error]);
    printf("L00 native embedding exact on all streams; L01 async prefetch/fusion vs packed maxabs %.9g; chunk/retry and EOS/pad boundaries exact\n",max);
    puts("PLE partial commits match sequential rows for every keep at widths 2–8 and 12; consecutive, masked/EOS, and abandon paths match");
    fixture_close(l0); fixture_close(l1);
    edges = nil;
    packfmt_close(pack);
}

static uint32_t expected_greedy(float amplitude) { return amplitude < 0 ? 3u : amplitude > 0 ? 17u : 0u; }

static void egress_case(Q4NativeEdges *edges, id<MTLBuffer> hidden, const uint32_t *rows, uint32_t count,
                        const float *amplitude, BOOL greedy) {
    NSError *error = nil;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    Q4EdgeResult *out = [edges encodeOutput:enc hidden:(hc_slice){hidden,0} tokenCount:3
                                 logitsRows:rows count:count greedyLast:greedy error:&error];
    if (!out) NSLog(@"Output: %@",error);
    REQUIRE(out && (out.logits != nil) == (count != 0) && (out.greedy != nil) == greedy);
    [enc endEncoding]; [cb commit]; complete(cb);
    REQUIRE(out.logits.length == (NSUInteger)count*edges.vocabSize*sizeof(float));
    if (greedy) REQUIRE(*(const uint32_t *)out.greedy.contents == expected_greedy(amplitude[2]));
    const float *fp = out.logits.contents;
    for (uint32_t row = 0; row < count; ++row) {
        const float a = amplitude[rows[row]];
        const float mixed = 0.5f*a/sqrtf(a*a/edges.hiddenSize+edges.rmsEpsilon);
        for (uint32_t v = 0; v < edges.vocabSize; ++v) {
            const float weight = v == 17 || v == 401 ? 1 : v == 3 || v == 450 ? -1 : 0.25f;
            REQUIRE(fabsf(fp[(size_t)row*edges.vocabSize+v]-mixed*weight) < 2e-6f);
        }
    }
}

static void row_greedy(Q4NativeEdges *edges, id<MTLBuffer> hidden, const float *amplitude) {
    NSError *error = nil;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    const NSUInteger stride = (NSUInteger)edges.hiddenSize*Q4_HC_STREAMS*sizeof(float);
    id<MTLBuffer> all = [edges encodeGreedyRows:enc hidden:(hc_slice){hidden,0} tokenCount:3 error:&error];
    if (!all) NSLog(@"Row greedy: %@",error);
    REQUIRE(all && all.storageMode == MTLStorageModeShared && all.length == 3*sizeof(uint32_t));
    id<MTLBuffer> tail = [edges encodeGreedyRows:enc hidden:(hc_slice){hidden,stride} tokenCount:2 error:&error];
    REQUIRE(tail && tail.length == 2*sizeof(uint32_t));
    [enc endEncoding]; [cb commit]; complete(cb);
    const uint32_t *full = all.contents, *part = tail.contents;
    for (int i = 0; i < 3; ++i) REQUIRE(full[i] == expected_greedy(amplitude[i]));
    REQUIRE(part[0] == full[1] && part[1] == full[2]);
}

static void logits_edges(const char *path) {
    NSDictionary *config = @{@"hidden_size":@64,@"vocab_size":@513,@"hc_lowrank":@64,
                             @"hc_count":@4,@"rms_norm_eps":@1e-6,@"ple_layer_ids":@[]};
    packfmt *pack;
    Q4NativeEdges *edges = load_edges(path,config,&pack);
    id<MTLBuffer> h = shared(3*Q4_HC_STREAMS*edges.hiddenSize*sizeof(float));
    const float amplitudes[][3] = {{0,2,-1},{-1,0,2},{1,2,0}};
    for (size_t trial = 0; trial < 3; ++trial) {
        memset(h.contents,0,h.length);
        for (size_t t = 0; t < 3; ++t) for (size_t c = 0; c < Q4_HC_STREAMS; ++c)
            ((float *)h.contents)[(t*Q4_HC_STREAMS+c)*edges.hiddenSize] = amplitudes[trial][t];
        egress_case(edges,h,(uint32_t[]){1,0,1},3,amplitudes[trial],YES);
        egress_case(edges,h,(uint32_t[]){0,1},2,amplitudes[trial],YES);
        egress_case(edges,h,(uint32_t[]){2},1,amplitudes[trial],YES);
        egress_case(edges,h,NULL,0,amplitudes[trial],YES);
        egress_case(edges,h,(uint32_t[]){0},1,amplitudes[trial],NO);
        row_greedy(edges,h,amplitudes[trial]);
    }
    puts("Native final mixer + Q4 head match all selected logits; batch and last greedy keep row order and resolve ties across groups");
    edges = nil;
    packfmt_close(pack);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        REQUIRE(argc == 4);
        device = MTLCreateSystemDefaultDevice(); REQUIRE(device);
        queue = [device newCommandQueue]; REQUIRE(queue);
        NSError *error = nil;
        library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
        if (!library) NSLog(@"Library: %@",error);
        REQUIRE(library);
        printf("Metal device: %s\n",device.name.UTF8String);
        real_edges(argv[2]); logits_edges(argv[3]);
    }
    return 0;
}
