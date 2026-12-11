#import "dense_affine.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <string.h>

typedef struct {
    const void *weights; /* identity only, never dereferenced; NULL = empty */
    uint64_t source, offset; /* q-plane byte offset in weights; first float in the dense buffer */
    uint32_t rows, cols;
} dense_slot;

static BOOL fits(id<MTLBuffer> b, NSUInteger offset, uint64_t floats) {
    return b && !(offset & 3) && offset <= b.length && floats <= (b.length - offset) / sizeof(float);
}

@implementation Q4DenseAffine {
    id<MTLDevice> _device;
    id<MTLComputePipelineState> _decode;
    BOOL _hostReadable;
    id<MTLBuffer> _buffer;
    dense_slot _slots[Q4_DENSE_AFFINE_SLOTS];
    NSMutableDictionary<NSArray<NSNumber *> *, MPSMatrixMultiplication *> *_kernels;
    NSMutableDictionary<NSArray<NSNumber *> *, MPSMatrixMultiplication *> *_products;
}

- (instancetype)initWithDevice:(id<MTLDevice>)device library:(id<MTLLibrary>)library error:(NSError **)error {
    if (!(self = [super init])) return nil;
    _device = device;
    _decode = q4_affine_decode_pipeline(device, library, error);
    if (!_decode) return nil;
    _kernels = [NSMutableDictionary new];
    _products = [NSMutableDictionary new];
    return self;
}

- (void)setHostReadable:(BOOL)hostReadable {
    if (hostReadable == _hostReadable) return;
    _hostReadable = hostReadable;
    [self releaseBuffers];
}

- (BOOL)hostReadable { return _hostReadable; }

- (BOOL)slot:(NSUInteger)slot buffer:(id<MTLBuffer> __strong *)buffer offset:(NSUInteger *)offset
        rows:(uint32_t *)rows columns:(uint32_t *)columns {
    if (!_hostReadable || slot >= Q4_DENSE_AFFINE_SLOTS || !_slots[slot].weights || !_buffer) return NO;
    *buffer = _buffer;
    *offset = (NSUInteger)(_slots[slot].offset * sizeof(float));
    *rows = _slots[slot].rows;
    *columns = _slots[slot].cols;
    return YES;
}

- (void)invalidate { memset(_slots, 0, sizeof _slots); }

- (void)releaseBuffers {
    [self invalidate];
    _buffer = nil;
}

- (BOOL)encodeExpand:(id<MTLComputeCommandEncoder>)encoder
             sources:(const q4_dense_affine_source *)sources count:(NSUInteger)count {
    return [self encodeExpand:encoder sources:sources count:count slotMask:~(NSUInteger)0];
}

- (BOOL)encodeExpand:(id<MTLComputeCommandEncoder>)encoder
             sources:(const q4_dense_affine_source *)sources count:(NSUInteger)count slotMask:(NSUInteger)slotMask {
    if (!encoder || !sources || !count || count > Q4_DENSE_AFFINE_SLOTS) return NO;
    uint64_t total = 0;
    for (NSUInteger i = 0; i < count; ++i) {
        if (!sources[i].weights) return NO;
        total += (uint64_t)sources[i].view.rows * sources[i].view.cols;
    }
    if (total > _buffer.length / sizeof(float)) {
        _buffer = nil;
        [self invalidate];
        id<MTLBuffer> grown = total <= _device.maxBufferLength / sizeof(float) ?
            [_device newBufferWithLength:(NSUInteger)(total * sizeof(float))
                                 options:_hostReadable ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate] : nil;
        if (!grown) return NO;
        _buffer = grown;
    }
    uint64_t offset = 0;
    for (NSUInteger i = 0; i < count; ++i) {
        const q4_affine_view v = sources[i].view;
        const dense_slot want = {(__bridge const void *)sources[i].weights, v.q.offset, offset, v.rows, v.cols};
        dense_slot *s = &_slots[i];
        if ((slotMask >> i & 1) &&
            (s->weights != want.weights || s->source != want.source || s->offset != want.offset ||
             s->rows != want.rows || s->cols != want.cols)) {
            s->weights = NULL;
            if (!q4_affine_encode_decode_f32(encoder, _decode, sources[i].weights, v, _buffer,
                                             (NSUInteger)(offset * sizeof(float)))) return NO;
            *s = want;
        }
        offset += (uint64_t)v.rows * v.cols;
    }
    for (NSUInteger i = count; i < Q4_DENSE_AFFINE_SLOTS; ++i) _slots[i].weights = NULL;
    return YES;
}

- (BOOL)encodeMultiply:(id<MTLCommandBuffer>)commandBuffer slot:(NSUInteger)slot
                 input:(id<MTLBuffer>)input inputOffset:(NSUInteger)inputOffset
                output:(id<MTLBuffer>)output outputOffset:(NSUInteger)outputOffset tokens:(NSUInteger)tokens {
    return [self encodeMultiply:commandBuffer slot:slot count:1 input:input inputOffset:inputOffset
                         output:output outputOffset:outputOffset tokens:tokens];
}

- (BOOL)encodeMultiply:(id<MTLCommandBuffer>)commandBuffer slot:(NSUInteger)slot count:(NSUInteger)count
                 input:(id<MTLBuffer>)input inputOffset:(NSUInteger)inputOffset
                output:(id<MTLBuffer>)output outputOffset:(NSUInteger)outputOffset tokens:(NSUInteger)tokens {
    if (!commandBuffer || !count || slot >= Q4_DENSE_AFFINE_SLOTS || count > Q4_DENSE_AFFINE_SLOTS - slot ||
        !_slots[slot].weights || !tokens) return NO;
    dense_slot s = _slots[slot];
    for (NSUInteger i = 1; i < count; ++i) {
        const dense_slot next = _slots[slot + i];
        if (!next.weights || next.cols != s.cols || next.offset != s.offset + (uint64_t)s.rows * s.cols) return NO;
        s.rows += next.rows;
    }
    if (!fits(input, inputOffset, (uint64_t)tokens * s.cols) || !fits(output, outputOffset, (uint64_t)tokens * s.rows)) return NO;
    NSArray<NSNumber *> *key = @[@(tokens), @(s.rows), @(s.cols)];
    MPSMatrixMultiplication *kernel = _kernels[key];
    if (!kernel) {
        kernel = [[MPSMatrixMultiplication alloc] initWithDevice:_device transposeLeft:NO transposeRight:YES
                                                      resultRows:tokens resultColumns:s.rows interiorColumns:s.cols
                                                           alpha:1 beta:0];
        _kernels[key] = kernel;
    }
    MPSMatrix *(^matrix)(id<MTLBuffer>, NSUInteger, NSUInteger, NSUInteger) =
        ^(id<MTLBuffer> b, NSUInteger offset, NSUInteger rows, NSUInteger cols) {
            return [[MPSMatrix alloc] initWithBuffer:b offset:offset descriptor:
                [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols rowBytes:cols * sizeof(float)
                                                     dataType:MPSDataTypeFloat32]];
        };
    [kernel encodeToCommandBuffer:commandBuffer leftMatrix:matrix(input, inputOffset, tokens, s.cols)
                      rightMatrix:matrix(_buffer, (NSUInteger)(s.offset * sizeof(float)), s.rows, s.cols)
                     resultMatrix:matrix(output, outputOffset, tokens, s.rows)];
    return YES;
}

- (BOOL)encodeProduct:(id<MTLCommandBuffer>)commandBuffer
                 left:(q4_dense_operand)left right:(q4_dense_operand)right result:(q4_dense_operand)result
                 rows:(NSUInteger)rows columns:(NSUInteger)columns interior:(NSUInteger)interior
       transposeRight:(BOOL)transposeRight {
    if (!commandBuffer || !rows || !columns || !interior) return NO;
    const NSUInteger rightRows = transposeRight ? columns : interior, rightColumns = transposeRight ? interior : columns;
    /* The last row must end inside the buffer. */
    BOOL (^operand)(q4_dense_operand, NSUInteger, NSUInteger) = ^BOOL(q4_dense_operand o, NSUInteger r, NSUInteger c) {
        const uint64_t last = (uint64_t)(r - 1) * o.row_bytes + (uint64_t)c * sizeof(float);
        return o.buffer && o.buffer.device == _device && !((o.offset | o.row_bytes) & 15) &&
               o.row_bytes >= c * sizeof(float) && o.offset <= o.buffer.length && last <= o.buffer.length - o.offset;
    };
    if (!operand(left, rows, interior) || !operand(right, rightRows, rightColumns) || !operand(result, rows, columns)) return NO;
    NSArray<NSNumber *> *key = @[@(rows), @(columns), @(interior), @(transposeRight)];
    MPSMatrixMultiplication *kernel = _products[key];
    if (!kernel) {
        kernel = [[MPSMatrixMultiplication alloc] initWithDevice:_device transposeLeft:NO transposeRight:transposeRight
                                                      resultRows:rows resultColumns:columns interiorColumns:interior
                                                           alpha:1 beta:0];
        _products[key] = kernel;
    }
    MPSMatrix *(^matrix)(q4_dense_operand, NSUInteger, NSUInteger) = ^(q4_dense_operand o, NSUInteger r, NSUInteger c) {
        return [[MPSMatrix alloc] initWithBuffer:o.buffer offset:o.offset descriptor:
            [MPSMatrixDescriptor matrixDescriptorWithRows:r columns:c rowBytes:o.row_bytes
                                                 dataType:MPSDataTypeFloat32]];
    };
    [kernel encodeToCommandBuffer:commandBuffer leftMatrix:matrix(left, rows, interior)
                      rightMatrix:matrix(right, rightRows, rightColumns) resultMatrix:matrix(result, rows, columns)];
    return YES;
}
@end
