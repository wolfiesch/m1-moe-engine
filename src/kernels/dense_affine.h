#ifndef M1MOE_DENSE_AFFINE_H
#define M1MOE_DENSE_AFFINE_H
#import "affine.h"

enum { Q4_DENSE_AFFINE_SLOTS = 5 };

typedef struct { __unsafe_unretained id<MTLBuffer> weights; q4_affine_view view; } q4_dense_affine_source;

/* An FP32 row-major matrix at `offset` into `buffer`: row r at + r * row_bytes. */
typedef struct {
    __unsafe_unretained id<MTLBuffer> buffer;
    NSUInteger offset, row_bytes;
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

/* As above, expanding only the slots whose bit is set in slotMask. Every source still fixes its slot's place, so
 * a layer can be expanded in several encoders, in any order, with the same result as one call. */
- (BOOL)encodeExpand:(id<MTLComputeCommandEncoder>)encoder
             sources:(const q4_dense_affine_source *)sources count:(NSUInteger)count slotMask:(NSUInteger)slotMask;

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

/* result = left . right (right^T when transposeRight), FP32, one GEMM. left is [rows, interior], right is
 * [columns, interior] when transposed and [interior, columns] otherwise, result is [rows, columns]. Products that
 * share a right operand are better stacked into one: MPS runs a batched descriptor (even of one matrix) at about half
 * the rate of the plain one. No encoder may be open on commandBuffer. */
- (BOOL)encodeProduct:(id<MTLCommandBuffer>)commandBuffer
                 left:(q4_dense_operand)left right:(q4_dense_operand)right result:(q4_dense_operand)result
                 rows:(NSUInteger)rows columns:(NSUInteger)columns interior:(NSUInteger)interior
       transposeRight:(BOOL)transposeRight;

/* Shared storage for the expanded matrices, so the CPU can read them. Off by default: the scratch buffer is private
 * GPU memory. Changing the setting drops the buffer and the slots; set it before the first expansion of a run. */
@property (nonatomic) BOOL hostReadable;

/* Where the matrix in `slot` sits in the scratch buffer, for a CPU job that reads it in place: rows * cols floats
 * at buffer.contents + offset, valid until the next expansion that replaces the slot. NO unless hostReadable is set
 * and the slot holds a matrix. The job must retain `buffer`, which -releaseBuffers and a growing expansion replace. */
- (BOOL)slot:(NSUInteger)slot buffer:(id<MTLBuffer> __strong *)buffer offset:(NSUInteger *)offset
        rows:(uint32_t *)rows columns:(uint32_t *)columns;

- (void)invalidate;
/* Drops the expanded FP32 scratch buffer and clears slots so idle decode does not hold prefill GPU memory. */
- (void)releaseBuffers;
@end
#endif
