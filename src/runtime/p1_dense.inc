/* Dense GEMMs for streaming prefill Phase 1 (FP32 MPS), included by decoder.m only.
 *
 * decoder.m also builds into runners that do not link MetalPerformanceShaders, so nothing here may reference an
 * MPS class symbol at link time: the classes are looked up by name. Without MPS loaded, init returns nil and
 * the caller keeps the non-dense Phase 1 path. */
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

@interface Q4P1Gemm : NSObject
- (instancetype)initWithDevice:(id<MTLDevice>)device;
/* Blocks implementing the hc_gemm_block / moe_gemm_block contracts on `commandBuffer`. */
- (hc_gemm_block)blockForCommandBuffer:(id<MTLCommandBuffer>)commandBuffer;
- (moe_gemm_block)moeBlockForCommandBuffer:(id<MTLCommandBuffer>)commandBuffer;
@end

@implementation Q4P1Gemm {
    id<MTLDevice> _device;
    Class _multiply, _matrix, _descriptor;
    NSMutableDictionary<NSArray<NSNumber *> *, MPSMatrixMultiplication *> *_kernels;
}

- (instancetype)initWithDevice:(id<MTLDevice>)device {
    if (!(self = [super init])) return nil;
    _device = device;
    _multiply = NSClassFromString(@"MPSMatrixMultiplication");
    _matrix = NSClassFromString(@"MPSMatrix");
    _descriptor = NSClassFromString(@"MPSMatrixDescriptor");
    if (!_multiply || !_matrix || !_descriptor) return nil;
    _kernels = [NSMutableDictionary new];
    return self;
}

- (MPSMatrix *)matrix:(id<MTLBuffer>)buffer offset:(NSUInteger)offset rows:(NSUInteger)rows columns:(NSUInteger)cols
            rowFloats:(NSUInteger)rowFloats {
    MPSMatrixDescriptor *d = [_descriptor matrixDescriptorWithRows:rows columns:cols
                                                          rowBytes:rowFloats * sizeof(float)
                                                          dataType:MPSDataTypeFloat32];
    return [[_matrix alloc] initWithBuffer:buffer offset:offset descriptor:d];
}

/* y[t][r] = sum_c x[t][c] * w[r][c]; ends *enc and leaves a fresh encoder on cb. */
- (BOOL)gemm:(id<MTLCommandBuffer>)cb enc:(id<MTLComputeCommandEncoder> __strong *)enc
           x:(id<MTLBuffer>)xb xOffset:(NSUInteger)xo ldx:(NSUInteger)ldx
           w:(id<MTLBuffer>)wb wOffset:(NSUInteger)wo
           y:(id<MTLBuffer>)yb yOffset:(NSUInteger)yo ldy:(NSUInteger)ldy
      tokens:(NSUInteger)tokens rows:(NSUInteger)rows cols:(NSUInteger)cols {
    if (!enc || !*enc || !tokens || !rows || !cols || ldx < cols || ldy < rows ||
        xo % sizeof(float) || wo % sizeof(float) || yo % sizeof(float) ||
        xo + (tokens * ldx - (ldx - cols)) * sizeof(float) > xb.length ||
        wo + rows * cols * sizeof(float) > wb.length ||
        yo + (tokens * ldy - (ldy - rows)) * sizeof(float) > yb.length) return NO;
    NSArray<NSNumber *> *key = @[@(tokens), @(rows), @(cols)];
    MPSMatrixMultiplication *kernel = _kernels[key];
    if (!kernel) {
        kernel = [[_multiply alloc] initWithDevice:_device transposeLeft:NO transposeRight:YES
                                        resultRows:tokens resultColumns:rows interiorColumns:cols
                                             alpha:1 beta:0];
        if (!kernel) return NO;
        _kernels[key] = kernel;
    }
    [*enc endEncoding];
    [kernel encodeToCommandBuffer:cb
                       leftMatrix:[self matrix:xb offset:xo rows:tokens columns:cols rowFloats:ldx]
                      rightMatrix:[self matrix:wb offset:wo rows:rows columns:cols rowFloats:cols]
                     resultMatrix:[self matrix:yb offset:yo rows:tokens columns:rows rowFloats:ldy]];
    *enc = [cb computeCommandEncoder];
    return *enc != nil;
}

- (hc_gemm_block)blockForCommandBuffer:(id<MTLCommandBuffer>)cb {
    return ^BOOL(id<MTLComputeCommandEncoder> __strong *enc, hc_slice x, NSUInteger ldx, hc_slice w,
                 hc_slice y, NSUInteger ldy, NSUInteger tokens, NSUInteger rows, NSUInteger cols) {
        return [self gemm:cb enc:enc x:x.buffer xOffset:x.offset ldx:ldx w:w.buffer wOffset:w.offset
                        y:y.buffer yOffset:y.offset ldy:ldy tokens:tokens rows:rows cols:cols];
    };
}

- (moe_gemm_block)moeBlockForCommandBuffer:(id<MTLCommandBuffer>)cb {
    return ^BOOL(id<MTLComputeCommandEncoder> __strong *enc, moe_slice x, NSUInteger ldx, moe_slice w,
                 moe_slice y, NSUInteger ldy, NSUInteger tokens, NSUInteger rows, NSUInteger cols) {
        return [self gemm:cb enc:enc x:x.buffer xOffset:x.offset ldx:ldx w:w.buffer wOffset:w.offset
                        y:y.buffer yOffset:y.offset ldy:ldy tokens:tokens rows:rows cols:cols];
    };
}
@end
