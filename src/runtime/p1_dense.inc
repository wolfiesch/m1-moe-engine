/* Dense GEMMs for streaming prefill Phase 1 (FP32 MPS), included by decoder.m only.
 *
 * decoder.m also builds into runners that do not link MetalPerformanceShaders, so nothing here may reference an
 * MPS class symbol at link time: the classes are looked up by name. Without MPS loaded, init returns nil and
 * the caller keeps the non-dense Phase 1 path. */
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

@interface Q4P1Gemm : NSObject
- (instancetype)initWithDevice:(id<MTLDevice>)device;
/* Block implementing the hc_gemm_block contract on `commandBuffer`. */
- (hc_gemm_block)blockForCommandBuffer:(id<MTLCommandBuffer>)commandBuffer;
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

- (MPSMatrix *)matrix:(hc_slice)s rows:(NSUInteger)rows columns:(NSUInteger)cols rowFloats:(NSUInteger)rowFloats {
    MPSMatrixDescriptor *d = [_descriptor matrixDescriptorWithRows:rows columns:cols
                                                          rowBytes:rowFloats * sizeof(float)
                                                          dataType:MPSDataTypeFloat32];
    return [[_matrix alloc] initWithBuffer:s.buffer offset:s.offset descriptor:d];
}

- (hc_gemm_block)blockForCommandBuffer:(id<MTLCommandBuffer>)cb {
    return ^BOOL(id<MTLComputeCommandEncoder> __strong *enc, hc_slice x, NSUInteger ldx, hc_slice w,
                 hc_slice y, NSUInteger ldy, NSUInteger tokens, NSUInteger rows, NSUInteger cols) {
        if (!enc || !*enc || !tokens || !rows || !cols || ldx < cols || ldy < rows ||
            x.offset % sizeof(float) || w.offset % sizeof(float) || y.offset % sizeof(float) ||
            x.offset + (tokens * ldx - (ldx - cols)) * sizeof(float) > x.buffer.length ||
            w.offset + rows * cols * sizeof(float) > w.buffer.length ||
            y.offset + (tokens * ldy - (ldy - rows)) * sizeof(float) > y.buffer.length) return NO;
        NSArray<NSNumber *> *key = @[@(tokens), @(rows), @(cols)];
        MPSMatrixMultiplication *kernel = self->_kernels[key];
        if (!kernel) {
            kernel = [[self->_multiply alloc] initWithDevice:self->_device transposeLeft:NO transposeRight:YES
                                                  resultRows:tokens resultColumns:rows interiorColumns:cols
                                                       alpha:1 beta:0];
            if (!kernel) return NO;
            self->_kernels[key] = kernel;
        }
        [*enc endEncoding];
        [kernel encodeToCommandBuffer:cb
                           leftMatrix:[self matrix:x rows:tokens columns:cols rowFloats:ldx]
                          rightMatrix:[self matrix:w rows:rows columns:cols rowFloats:cols]
                         resultMatrix:[self matrix:y rows:tokens columns:rows rowFloats:ldy]];
        *enc = [cb computeCommandEncoder];
        return *enc != nil;
    };
}
@end
