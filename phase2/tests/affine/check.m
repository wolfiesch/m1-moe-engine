/* Run from repository root with phase2/tests/affine/run.sh. Uses both real quant widths. */
#import <Metal/Metal.h>
#import "../../../src/kernels/affine.h"
#include "../../diff/fixture.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

static fixture_tensor_view get(fixture *f, NSString *key) {
    fixture_tensor_view v; assert(!fixture_tensor(f,key.UTF8String,&v)); return v;
}
static void check(id<MTLDevice> gpu, id<MTLCommandQueue> queue, id<MTLComputePipelineState> p,
                  fixture *slice, fixture *oracle, NSString *projection, uint32_t bits, uint32_t ax, uint32_t ay) {
    NSString *base = [@"layers.0.linear_attn." stringByAppendingFormat:@"%@.weight", projection];
    fixture_tensor_view q = get(slice,[base stringByAppendingString:@".q"]),
        s = get(slice,[base stringByAppendingString:@".scale"]), b = get(slice,[base stringByAppendingString:@".bias"]);
    fixture_tensor_view x = get(oracle,[@"attn." stringByAppendingFormat:@"%@.in",projection]);
    fixture_tensor_view y = get(oracle,[@"attn." stringByAppendingFormat:@"%@.out",projection]);
    uint32_t T=(uint32_t)x.tensor.shape[1], C=(uint32_t)x.tensor.shape[2], R=(uint32_t)y.tensor.shape[2];
    q4_affine_view v = {R,C,bits,64,{16,q.tensor.range.bytes},{16+q.tensor.range.bytes,s.tensor.range.bytes},
                                  {16+q.tensor.range.bytes+s.tensor.range.bytes,b.tensor.range.bytes}};
    id<MTLBuffer> w=[gpu newBufferWithLength:v.bias.offset+v.bias.bytes options:MTLResourceStorageModeShared];
    uint8_t *wp=w.contents; memcpy(wp+v.q.offset,q.data,v.q.bytes); memcpy(wp+v.scale.offset,s.data,v.scale.bytes); memcpy(wp+v.bias.offset,b.data,v.bias.bytes);
    int xs=ax==Q4_DTYPE_F32?4:2, ys=ay==Q4_DTYPE_F32?4:2;
    id<MTLBuffer> xb=[gpu newBufferWithLength:8+(size_t)T*C*xs options:MTLResourceStorageModeShared],
                  yb=[gpu newBufferWithLength:12+(size_t)T*R*ys options:MTLResourceStorageModeShared];
    char *xv=(char *)xb.contents+8,*yv=(char *)yb.contents+12;
    if(xs==4)memcpy(xv,x.data,T*C*4);else for(size_t i=0;i<T*C;i++)((_Float16*)xv)[i]=((const float*)x.data)[i];
    id<MTLCommandBuffer> cb=queue.commandBuffer; id<MTLComputeCommandEncoder> e=cb.computeCommandEncoder;
    assert(!q4_affine_encode(e,p,w,v,xb,8,yb,13,T,ax,ay));
    assert(q4_affine_encode(e,p,w,v,xb,8,yb,12,T,ax,ay)); [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; assert(cb.status==MTLCommandBufferStatusCompleted);
    double se=0,sr=0,maxAbs=0; for(size_t i=0;i<T*R;i++){
        double ref=((const float*)y.data)[i], val=ys==4?((float*)yv)[i]:((_Float16*)yv)[i], diff=val-ref;
        assert(isfinite(diff)); se+=diff*diff;sr+=ref*ref;maxAbs=fmax(maxAbs,fabs(diff));
    }
    double relative=sqrt(se/sr); printf("%s q%u x%d y%d rel_l2=%.8g max_abs=%.8g\n",projection.UTF8String,bits,xs*8,ys*8,relative,maxAbs);
    assert(relative < ((xs==4 && ys==4)?3e-6:0.001));
}
int main(int argc,char **argv){ @autoreleasepool {
    assert(argc==2); id<MTLDevice> d=MTLCreateSystemDefaultDevice(); NSError *err=nil;
    id<MTLLibrary> lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&err];
    id<MTLComputePipelineState> p=q4_affine_pipeline(d,lib,&err); if(!p){NSLog(@"%@",err);return 1;}
    id<MTLCommandQueue> queue=[d newCommandQueue]; fixture *slice,*oracle; char msg[256];
    assert(!fixture_open("phase2/fixtures/L00",&slice,msg,sizeof msg));assert(!fixture_open("phase2/oracle/results/L00",&oracle,msg,sizeof msg));
    for (NSNumber *a in @[@(Q4_DTYPE_F16),@(Q4_DTYPE_F32)]) for (NSNumber *b in @[@(Q4_DTYPE_F16),@(Q4_DTYPE_F32)]){
        check(d,queue,p,slice,oracle,@"in_proj_a",8,a.unsignedIntValue,b.unsignedIntValue);
        check(d,queue,p,slice,oracle,@"in_proj_qkv",4,a.unsignedIntValue,b.unsignedIntValue);
    }
    fixture_close(oracle);fixture_close(slice);return 0;
}}
