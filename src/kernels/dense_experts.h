#ifndef M1MOE_DENSE_EXPERTS_H
#define M1MOE_DENSE_EXPERTS_H
#import <Metal/Metal.h>
#import "moe.h"

enum {
    /* Dense pieces per encodeRanges call. */
    Q4_DENSE_BATCH_PIECES = 8,
    /* Pieces that share one batched matrix product, and the weight slots of one set. Two sets alternate, so the
     * next group's weights expand while the current group's products run. */
    Q4_DENSE_GROUP_MAX = 4,
    /* Pieces below this many rows may be padded to a common row count and multiplied as one batched product. */
    Q4_DENSE_BATCH_MAX_ROWS = 128
};

/* One routed expert's dense piece: `count` real rows at batch row `first`, inside a block of `rows` >= count
 * rows reserved for it (the rows past `count` are padding the products compute and nothing reads). */
typedef struct { q4_u32 expert, first, count, rows; } q4_dense_piece;

/* Batch rows needed for `rows` real dense rows once small pieces are padded: padding adds at most a quarter. */
static inline NSUInteger q4_dense_storage_rows(NSUInteger rows) { return rows + rows / 4; }

/* Operand width of the dense products (FP16) and the number of alternating weight sets. */
enum { Q4_DENSE_OPERAND_BYTES = sizeof(uint16_t), Q4_DENSE_WEIGHT_SETS = 2 };

/* Private GPU bytes a Q4DenseExperts holds once reserve:assignments: has run for `shape` and `assignments` batch
 * rows (q4_dense_storage_rows of the real rows): the weight sets, the gathered FP16 input rows and the FP32 gate/up
 * products. reserve:assignments: allocates exactly these sizes, and the run's state estimate charges them. */
static inline NSUInteger q4_dense_gate_up_set_bytes(moe_shape s) {
    return Q4_DENSE_GROUP_MAX * 2 * (NSUInteger)s.hidden * s.intermediate * Q4_DENSE_OPERAND_BYTES;
}
static inline NSUInteger q4_dense_down_set_bytes(moe_shape s) {
    return Q4_DENSE_GROUP_MAX * (NSUInteger)s.hidden * s.intermediate * Q4_DENSE_OPERAND_BYTES;
}
static inline NSUInteger q4_dense_rows_bytes(moe_shape s, NSUInteger assignments) {
    return assignments * s.hidden * Q4_DENSE_OPERAND_BYTES;
}
static inline NSUInteger q4_dense_products_bytes(moe_shape s, NSUInteger assignments) {
    return assignments * 2 * s.intermediate * sizeof(float);
}
static inline NSUInteger q4_dense_experts_bytes(moe_shape s, NSUInteger assignments) {
    return Q4_DENSE_WEIGHT_SETS * (q4_dense_gate_up_set_bytes(s) + q4_dense_down_set_bytes(s)) +
           q4_dense_rows_bytes(s, assignments) + q4_dense_products_bytes(s, assignments);
}

/* Lays out `count` (<= Q4_DENSE_BATCH_PIECES) pieces whose `expert` and `count` are set: fills `first` and `rows`
 * (batch rows from 0) and `order`, the sequence to pass to encodeRanges. Pieces under Q4_DENSE_BATCH_MAX_ROWS rows
 * whose sizes are within a quarter of each other are placed side by side at their largest size, up to
 * Q4_DENSE_GROUP_MAX per group, so each stage runs as one batched product. Returns the rows used, at most
 * q4_dense_storage_rows of the real rows. */
NSUInteger q4_dense_layout(q4_dense_piece *pieces, NSUInteger count, q4_dense_piece *encode);

/* Routed experts of one streaming prefill batch as dense FP16 GEMMs: each expert's split planes are expanded
 * to FP16 once and the routed tokens' input rows are gathered as FP16, then its gate/up and down projections run
 * as one FP16 x FP16 matrix product each over all of its routed tokens, with FP32 results. The gate/up
 * activation is computed in FP32 and rounded to FP16 for the down product; the routed-expert outputs, and the
 * scatter-add into the FP32 hidden state that follows, stay FP32. That pays off once an expert serves a few
 * dozen tokens; the grouped tile kernels stay cheaper below. The weights, rows and activations are rounded to
 * FP16 and the GEMM sums each row in a different order than the tile kernels, so results match them to FP16
 * rounding, not bitwise. A row's result does not depend on the other rows of its product, so a padded batched
 * product returns the same bits as one product per expert.
 *
 * Holds private GPU memory, allocated by reserve:assignments: (encodeRanges reserves what it needs): two sets of
 * Q4_DENSE_GROUP_MAX experts of FP16 weights (3 * hidden * intermediate * 2 bytes each) plus the gathered FP16
 * inputs and FP32 gate/up products of one batch (2 * hidden + 8 * intermediate bytes per assignment). Nothing is
 * kept between batches. Encode every batch on one serial command queue.
 *
 * The values rounded to FP16 at run time, the gathered input rows and the gate/up activations, are not clamped. One
 * outside the finite FP16 range (|v| > 65504, infinity or NaN) is recorded with the layer of its batch, and
 * overflowedAtLayer reports it once that batch's command buffer has completed. The expanded weights are not checked
 * at run time: they depend only on the pack, not on the prompt, so no prompt can push them out of range. The padding
 * rows of a batched product are checked like the real ones. */
@interface Q4DenseExperts : NSObject
- (instancetype)init NS_UNAVAILABLE;
/* library must include moe.metal. */
- (instancetype)initWithDevice:(id<MTLDevice>)device library:(id<MTLLibrary>)library error:(NSError **)error;

/* For each piece, count <= Q4_DENSE_BATCH_PIECES pieces per call: fills batch->activated and batch->down rows
 * [first, first + count) from the inputs batch->assign_tok names, as moe_encode_stream_split_batch does for a
 * tile; rows [first + count, first + rows) are computed from whatever assign_tok names there and left unused.
 * Consecutive pieces with the same `rows` that follow one another in the batch (first + rows is the next
 * first) run as one batched product, Q4_DENSE_GROUP_MAX at a time. Pieces must not overlap each other or the
 * batch's tiles, and their experts must be pinned and READY in split->ready. Encode this before the batch's
 * moe_encode_stream_split_batch on the same command buffer; no encoder may be open on it. `layer` names the batch's
 * layer in overflowedAtLayer. */
- (BOOL)encodeRanges:(const q4_dense_piece *)pieces count:(NSUInteger)count
                 moe:(M1MoE *)moe split:(const moe_split_buffers *)split
               input:(id<MTLBuffer>)input inputOffset:(NSUInteger)inputOffset
               batch:(const moe_stream_batch *)batch layer:(q4_u32)layer commandBuffer:(id<MTLCommandBuffer>)commandBuffer;
/* YES, with the lowest layer whose encoded batches rounded a value outside the FP16 range, if any batch that has
 * completed did. Read only after the command buffers of the batches to check have completed. */
- (BOOL)overflowedAtLayer:(q4_u32 *)layer;
/* Allocates the weight sets and the row and product buffers for batches of up to `assignments` rows. Call it once
 * per prefill with the most rows any batch will use: encodeRanges grows the buffers on demand otherwise, and a
 * buffer it replaces stays allocated until the command buffers that reference it are released, so every growth
 * step adds to the peak footprint for the rest of the prefill. */
- (BOOL)reserve:(moe_shape)shape assignments:(NSUInteger)assignments;
/* Drops the private expert and batch scratch buffers so decode does not retain prefill GPU memory. */
- (void)releaseBuffers;
@end
#endif
