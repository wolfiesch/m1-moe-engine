#ifndef M1MOE_RUNTIME_TXN_H
#define M1MOE_RUNTIME_TXN_H

#import "bind.h"

NS_ASSUME_NONNULL_BEGIN

enum { Q4_NATIVE_TRANSACTION_MAX = Q4_SPARSE_ATTN_SPECULATION_MAX };

/* One speculative branch of one active sequence. All calls are serialized by
 * the decoder. Use command buffers with retained references, on the same
 * ordered queue as the appends. This object never commits or waits and does
 * not own the token cursor, PLE history, or accepted-prefix replay. */
@interface Q4NativeTransaction : NSObject
- (instancetype)init NS_UNAVAILABLE;
- (nullable instancetype)initWithLayers:(Q4NativeLayers *)layers device:(id<MTLDevice>)device NS_DESIGNATED_INITIALIZER;

/* Encode snapshots before speculative appends, width 1...8. Submit this
 * command buffer ahead of any later append command buffers. Retire any
 * previous rollback command before beginning another branch. */
- (BOOL)begin:(id<MTLCommandBuffer>)command tokens:(uint32_t)width capacity:(uint32_t)capacity
        error:(NSError * _Nullable * _Nullable)error;

/* Drain and check ALL speculative GPU work before either resolution. A
 * rollback encodes state restoration on the original queue; replay can be
 * encoded after it in the same command buffer. Commit encodes no GPU work. */
- (BOOL)rollback:(id<MTLCommandBuffer>)command error:(NSError * _Nullable * _Nullable)error;
- (BOOL)commit:(NSError * _Nullable * _Nullable)error;

/* On failed/discarded append or before reset with a transaction still in
 * flight, invalidate it. This drops reservations, not state changes. Discard
 * any partially encoded command and drain submitted work before a full
 * sequence reset. A poisoned transaction must be replaced after reset. */
- (void)invalidate;
@end

NS_ASSUME_NONNULL_END
#endif
