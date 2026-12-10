#ifndef M1MOE_DENSE_EXPERTS_H
#define M1MOE_DENSE_EXPERTS_H
#import <Metal/Metal.h>
#import "moe.h"

enum { Q4_DENSE_EXPERT_SLOTS = 8 };

/* Routed experts of one streaming prefill batch as dense FP32 GEMMs: each expert's split planes are expanded
 * to FP32 once, then its gate/up and down projections run as one matrix product each over all of its routed
 * tokens. That pays off once an expert serves a few dozen tokens; the grouped tile kernels stay cheaper below.
 * The GEMM sums each row in a different order than the tile kernels, so results match them to rounding, not
 * bitwise.
 *
 * Holds private GPU memory, allocated at first use: Q4_DENSE_EXPERT_SLOTS experts of FP32 weights
 * (3 * hidden * intermediate * 4 bytes each) plus the gathered inputs and gate/up products of one batch
 * ((hidden + 2 * intermediate) * 4 bytes per assignment). Nothing is kept between batches. Encode every batch
 * on one serial command queue. */
@interface Q4DenseExperts : NSObject
- (instancetype)init NS_UNAVAILABLE;
/* library must include moe.metal. */
- (instancetype)initWithDevice:(id<MTLDevice>)device library:(id<MTLLibrary>)library error:(NSError **)error;

/* For each range (expert, first, count), count <= Q4_DENSE_EXPERT_SLOTS ranges per call: fills
 * batch->activated and batch->down rows [first, first + count) from the inputs batch->assign_tok names, as
 * moe_encode_stream_split_batch does for a tile. Ranges must not overlap each other or the batch's tiles, and
 * their experts must be pinned and READY in split->ready. Encode this before the batch's
 * moe_encode_stream_split_batch on the same command buffer; no encoder may be open on it. */
- (BOOL)encodeRanges:(const moe_batch_tile *)ranges count:(NSUInteger)count
                 moe:(M1MoE *)moe split:(const moe_split_buffers *)split
               input:(id<MTLBuffer>)input inputOffset:(NSUInteger)inputOffset
               batch:(const moe_stream_batch *)batch commandBuffer:(id<MTLCommandBuffer>)commandBuffer;
/* Drops the private FP32 expert and batch scratch buffers so decode does not retain prefill GPU memory. */
- (void)releaseBuffers;
@end
#endif
