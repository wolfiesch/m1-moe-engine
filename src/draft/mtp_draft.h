#ifndef M1MOE_DRAFT_MTP_DRAFT_H
#define M1MOE_DRAFT_MTP_DRAFT_H
#import <Metal/Metal.h>

#import "../kernels/hc_engram.h"

NS_ASSUME_NONNULL_BEGIN

/* Greedy MTP (blk.40) draft executor. The same Metal device and serial queue as the target decoder;
 * every call is synchronous (the command buffer completes before the call returns).
 *
 * Row p consumes the target's final residual h_p (before head mixing) and the embedding of x_{p+1},
 * and predicts x_{p+2}. */
@protocol Q4MTPDraft <NSObject>
/* MTP KV rows: the committed rows plus any open chain rows. */
@property(nonatomic, readonly) uint32_t length;

/* Empty the sequence (positions restart at 0). Capacity is in positions. */
- (BOOL)resetWithCapacity:(uint32_t)capacity error:(NSError *_Nullable *_Nullable)error;

/* Causal tile at absolute positions [length, length + n), n <= 32. Row i consumes row i of
 * targetHidden ([n,4,H] FP32, device resident, borrowed) and the embedding of next[i], the token that
 * follows that target position. Appends K/V (length += n). *argmax receives the full-vocabulary greedy
 * token (ties to the smallest id) of the LAST row's head-mixed output; `logits`, when not NULL, receives
 * the vocabulary-size FP32 logits of that row. The last row's post-MoE residual becomes the chain state.
 * Fails if chain rows are still open (truncateToLength first). */
- (BOOL)appendTile:(const uint32_t *)next
             count:(uint32_t)count
      targetHidden:(hc_slice)hidden
            argmax:(uint32_t *)argmax
            logits:(float *_Nullable)logits
             error:(NSError *_Nullable *_Nullable)error;

/* One chained row at position `length`: the embedding of `token` plus the chain state from the previous
 * appendTile / chainToken. At most 8 chain rows may be open. Same outputs as appendTile. */
- (BOOL)chainToken:(uint32_t)token
            argmax:(uint32_t *)argmax
            logits:(float *_Nullable)logits
             error:(NSError *_Nullable *_Nullable)error;

/* length = len, for len between the end of the last appendTile and the current length. Equal to the
 * current length keeps the open chain rows (they become committed); anything shorter discards the rows
 * past len, restoring the speculative state, including incomplete indexer blocks. */
- (BOOL)truncateToLength:(uint32_t)len error:(NSError *_Nullable *_Nullable)error;
@end

NS_ASSUME_NONNULL_END
#endif
