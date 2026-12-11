#ifndef M1MOE_DENSE_AFFINE_H
#define M1MOE_DENSE_AFFINE_H
#import "affine.h"

enum { Q4_DENSE_AFFINE_SLOTS = 5 };

typedef struct { __unsafe_unretained id<MTLBuffer> weights; q4_affine_view view; } q4_dense_affine_source;

/* FP32 row-major matrices at `offset` into `buffer`: matrix i starts at offset + i * matrix_bytes, row r of a
 * matrix at + r * row_bytes. matrix_bytes 0 repeats the first matrix for every i. */
typedef struct {
    __unsafe_unretained id<MTLBuffer> buffer;
    NSUInteger offset, row_bytes, matrix_bytes;
} q4_dense_operand;

/* Dense FP32 copies of one layer's wide native affine matrices, applied to a prefill tile as one GEMM each.
 * The GEMM sums each row in a different order than the tile kernels, so results match them to rounding, not
 * bitwise. Storage is private GPU memory sized for the largest layer expanded so far (rows * cols * 4 bytes
 * per matrix), allocated at the first expansion.
 *
 * A slot is identified by its weight buffer and view. Weight buffers must keep their contents while the
 * object remembers them; call -invalidate after replacing weights in place or after dropping a command
 * buffer that carries an expansion. Encode every expansion and multiply on one serial command queue. */
@interface Q4DenseAffine : NSObject
- (instancetype)init NS_UNAVAILABLE;
- (instancetype)initWithDevice:(id<MTLDevice>)device library:(id<MTLLibrary>)library error:(NSError **)error;

/* Makes slot i hold sources[i] ([rows, cols], cols a multiple of 8) for i < count and forgets later slots.
 * A slot that already holds its matrix is not expanded again. */
- (BOOL)encodeExpand:(id<MTLComputeCommandEncoder>)encoder
             sources:(const q4_dense_affine_source *)sources count:(NSUInteger)count;

/* output[tokens, rows] = input[tokens, cols] . W^T for the matrix in slot, FP32 row-major. No encoder may be
 * open on commandBuffer. */
- (BOOL)encodeMultiply:(id<MTLCommandBuffer>)commandBuffer slot:(NSUInteger)slot
                 input:(id<MTLBuffer>)input inputOffset:(NSUInteger)inputOffset
                output:(id<MTLBuffer>)output outputOffset:(NSUInteger)outputOffset tokens:(NSUInteger)tokens;

/* As above for `count` consecutive slots of equal cols read as one matrix whose rows are the slots' rows stacked
 * in slot order: output[tokens, sum of rows]. */
- (BOOL)encodeMultiply:(id<MTLCommandBuffer>)commandBuffer slot:(NSUInteger)slot count:(NSUInteger)count
                 input:(id<MTLBuffer>)input inputOffset:(NSUInteger)inputOffset
                output:(id<MTLBuffer>)output outputOffset:(NSUInteger)outputOffset tokens:(NSUInteger)tokens;

/* result[i] = left[i] . right[i] (right[i]^T when transposeRight) for i < matrices, FP32, one batched GEMM.
 * left is [rows, interior], right is [columns, interior] when transposed and [interior, columns] otherwise, result
 * is [rows, columns]. No encoder may be open on commandBuffer. */
- (BOOL)encodeBatchedProduct:(id<MTLCommandBuffer>)commandBuffer
                        left:(q4_dense_operand)left right:(q4_dense_operand)right result:(q4_dense_operand)result
                        rows:(NSUInteger)rows columns:(NSUInteger)columns interior:(NSUInteger)interior
                    matrices:(NSUInteger)matrices transposeRight:(BOOL)transposeRight;

- (void)invalidate;
/* Drops the expanded FP32 scratch buffer and clears slots so idle decode does not hold prefill GPU memory. */
- (void)releaseBuffers;
@end
#endif
