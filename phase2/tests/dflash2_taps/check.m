/* Exercise the decoder's real tap store without instantiating the 40-layer
 * resident trunk. Reuse the existing integrated layer harness for the actual
 * mixer/attention identity on pinned L01 (PLE + DeltaNet). */
#import "../../../src/runtime/decoder.m"

static BOOL layer_probe(id<MTLCommandBuffer> command, const q4_layer_model *model, const q4_layer_frame *frame,
                         hc_tile tile, q4_u32 first, hc_slice input, hc_slice output, NSError **error);
#define q4_layer_encode layer_probe
#define main integrated_layer_main
#include "../layer/check.m"
#undef main
#undef q4_layer_encode

static BOOL capture;
static id<MTLBuffer> layer_output, attention_read;
static const NSUInteger Guard = 256;

static BOOL layer_probe(id<MTLCommandBuffer> command, const q4_layer_model *model, const q4_layer_frame *frame,
                         hc_tile tile, q4_u32 first, hc_slice input, hc_slice output, NSError **error) {
    layer_output = output.buffer;
    if (!capture) return q4_layer_encode(command,model,frame,tile,first,input,output,error);
    const NSUInteger bytes = (NSUInteger)tile.tokens*tile.hidden*sizeof(float);
    attention_read = [command.device newBufferWithLength:bytes+2*Guard options:MTLResourceStorageModeShared];
    CHECK(attention_read);
    memset(attention_read.contents,0x6b,attention_read.length);
    return q4_layer_encode_with_attention_read(command,model,frame,tile,first,input,output,
                                               (hc_slice){attention_read,Guard},error);
}

static void check_route(id<MTLDevice> device, id<MTLLibrary> library, id<MTLCommandQueue> queue,
                        NSDictionary *config, unsigned layer) {
    capture = NO;
    @autoreleasepool { runLayer(device,library,queue,layer,config); }
    id<MTLBuffer> original = layer_output;
    capture = YES;
    @autoreleasepool { runLayer(device,library,queue,layer,config); }
    CHECK(original.length == layer_output.length && !memcmp(original.contents,layer_output.contents,original.length));
    fixture *f = openf([NSString stringWithFormat:@"phase2/oracle/results/L%02u",layer]);
    const fixture_tensor_view v = tensor(f,@"attn.in");
    CHECK(v.tensor.dtype == Q4_DTYPE_F32 && v.tensor.range.bytes+2*Guard == attention_read.length);
    const uint8_t *bytes = attention_read.contents;
    for (NSUInteger i = 0; i < Guard; ++i) CHECK(bytes[i] == 0x6b && bytes[attention_read.length-Guard+i] == 0x6b);
    const float *got = (const float *)(bytes+Guard), *ref = v.data;
    double max = 0, ref2 = 0, err2 = 0;
    for (NSUInteger i = 0; i < v.tensor.range.bytes/sizeof(float); ++i) {
        const double err = (double)got[i]-ref[i];
        CHECK(isfinite(err));
        max = fmax(max,fabs(err));
        ref2 += (double)ref[i]*ref[i];
        err2 += err*err;
    }
    const double rel = sqrt(err2/ref2);
    CHECK(rel < 2e-5 && max < 4e-5);
    printf("L%02u mixed attention read vs packed maxabs=%.9g rel_l2=%.9g; enabled/disabled layer output bitwise equal\n",
           layer,max,rel);
    fixture_close(f);
    attention_read = layer_output = nil;
}

enum { Limit = 8, Width = 64 };
static const NSUInteger RowBytes = Width*sizeof(float);

static void submit_blit(id<MTLCommandBuffer> command, id<MTLBlitCommandEncoder> blit) {
    [blit endEncoding];
    [command commit]; [command waitUntilCompleted];
    CHECK(command.status == MTLCommandBufferStatusCompleted);
}

static id<MTLBuffer> write_tile(tap_store *store, id<MTLDevice> device, id<MTLCommandQueue> queue,
                               BOOL pending, uint32_t first, uint32_t count, uint8_t seed) {
    id<MTLBuffer> dst = tap_prepare(store,device,pending,Limit,Width);
    CHECK(dst && dst.storageMode == MTLStorageModePrivate);
    id<MTLCommandBuffer> command = queue.commandBuffer;
    id<MTLBlitCommandEncoder> blit = command.blitCommandEncoder;
    for (NSUInteger slot = 0; slot < Q4_DFLASH2_TAP_COUNT; ++slot)
        for (NSUInteger row = 0; row < count; ++row)
            [blit fillBuffer:dst range:NSMakeRange((slot*Limit+row)*RowBytes,RowBytes) value:seed+slot*Limit+row];
    submit_blit(command,blit);
    tap_record(store,pending,first,count);
    return dst;
}

static void check_tile(const tap_store *store, id<MTLDevice> device, id<MTLCommandQueue> queue,
                       BOOL committed, uint32_t first, uint32_t count, uint8_t seed, id<MTLBuffer> buffer) {
    q4_dflash2_target_taps taps;
    CHECK(tap_snapshot(store,Limit,Width,&taps));
    CHECK(taps.feature == Q4_DFLASH2_FEATURE_HC_MIXED_ATTN_READ && taps.committed == committed);
    CHECK(taps.firstToken == first && taps.tokenCount == count && taps.hiddenSize == Width);
    id<MTLBuffer> readback = [device newBufferWithLength:Q4_DFLASH2_TAP_COUNT*count*RowBytes
                                                options:MTLResourceStorageModeShared];
    CHECK(readback);
    const uint32_t layers[] = {20,24,28,32,36};
    id<MTLCommandBuffer> command = queue.commandBuffer;
    id<MTLBlitCommandEncoder> blit = command.blitCommandEncoder;
    for (NSUInteger slot = 0; slot < Q4_DFLASH2_TAP_COUNT; ++slot) {
        CHECK(taps.layers[slot] == layers[slot] && taps.reads[slot].buffer == buffer);
        [blit copyFromBuffer:taps.reads[slot].buffer sourceOffset:taps.reads[slot].offset
                    toBuffer:readback destinationOffset:slot*count*RowBytes size:count*RowBytes];
    }
    submit_blit(command,blit);
    const uint8_t *got = readback.contents;
    for (NSUInteger slot = 0; slot < Q4_DFLASH2_TAP_COUNT; ++slot)
        for (NSUInteger row = 0; row < count; ++row)
            for (NSUInteger byte = 0; byte < RowBytes; ++byte)
                CHECK(got[(slot*count+row)*RowBytes+byte] == seed+slot*Limit+row);
}

static void check_transactions(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    tap_store s = {0};
    q4_dflash2_target_taps out;
    CHECK(!tap_prepare(&s,device,NO,Limit,Width) && !tap_prepare(&s,device,YES,Limit,Width));
    CHECK(!tap_snapshot(&s,Limit,Width,&out) && !s.buffers[0] && !s.buffers[1]);
    tap_enable(&s,YES);
    CHECK(!tap_snapshot(&s,Limit,Width,&out));
    id<MTLBuffer> a = write_tile(&s,device,queue,NO,6,3,1);
    check_tile(&s,device,queue,YES,6,3,1,a);
    id<MTLBuffer> b = write_tile(&s,device,queue,YES,9,5,51);
    CHECK(a != b);
    check_tile(&s,device,queue,NO,9,5,51,b);
    tap_resolve(&s,0);
    check_tile(&s,device,queue,YES,6,3,1,a);
    CHECK(write_tile(&s,device,queue,YES,9,5,101) == b);
    tap_resolve(&s,2);
    check_tile(&s,device,queue,YES,6,3,1,a);
    /* Decoder partial-keep replay takes the ordinary append path: only its
     * output, not the corresponding tentative bytes, becomes committed. */
    CHECK(write_tile(&s,device,queue,NO,9,2,151) == a);
    check_tile(&s,device,queue,YES,9,2,151,a);
    CHECK(write_tile(&s,device,queue,YES,11,5,201) == b);
    tap_resolve(&s,5);
    check_tile(&s,device,queue,YES,11,5,201,b);
    CHECK(tap_prepare(&s,device,YES,Limit,Width) == a);
    tap_clear(&s);
    CHECK(!tap_snapshot(&s,Limit,Width,&out));
    tap_enable(&s,NO);
    CHECK(!tap_prepare(&s,device,YES,Limit,Width) && !s.buffers[0] && !s.buffers[1]);
    puts("Tap store: disabled, tentative, keep-zero, replayed partial, keep-all and reset use the correct GPU banks");
}

int main(int argc, char **argv) {
    setvbuf(stdout,NULL,_IOLBF,0);
    @autoreleasepool {
        CHECK(argc == 2);
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        CHECK(device);
        id<MTLCommandQueue> queue = device.newCommandQueue;
        CHECK(queue);
        NSError *err = nil;
        id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&err];
        CHECK(library && !err);
        check_transactions(device,queue);
        NSDictionary *config = jsonFile(@"phase2/fixtures/common/config.json")[@"text_config"];
        check_route(device,library,queue,config,1);
    }
    return 0;
}
