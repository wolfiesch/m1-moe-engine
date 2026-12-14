#ifndef M1MOE_NATIVE_EDGES_H
#define M1MOE_NATIVE_EDGES_H

#include "../kernels/hc_engram.h"

#ifdef __OBJC__
NS_ASSUME_NONNULL_BEGIN

@interface Q4EdgeChunk : NSObject
@property(nonatomic, readonly) uint32_t tokenCount;
@end

@interface Q4EdgeResult : NSObject
@property(nonatomic, readonly, nullable) id<MTLBuffer> logits;  /* FP32 [logits count, vocab] in request order */
@property(nonatomic, readonly, nullable) id<MTLBuffer> greedy;  /* one U32 ID for the last tile position */
@end

typedef NS_OPTIONS(uint32_t, Q4EdgeTailDispatches) {
    Q4EdgeFinalHCUpMMA = 1u << 0,
    Q4EdgeLMHeadMMA = 1u << 1,
};

/* One sequence and at most one active tile. Methods take place on the caller's
 * serial runner thread; the object owns a private CPU Engram prefetch queue.
 * Pack is borrowed until no object/active tile remains; resident is retained.
 * Use Metal command buffers with retained references. No method commits or
 * waits for a Metal command buffer. */
@interface Q4NativeEdges : NSObject
@property(nonatomic, readonly) uint32_t hiddenSize, vocabSize;
@property(nonatomic, readonly) float rmsEpsilon;
- (nullable instancetype)initWithPack:(const packfmt *)pack device:(id<MTLDevice>)device
                              library:(id<MTLLibrary>)library resident:(id<MTLBuffer>)resident
                           textConfig:(NSDictionary *)config error:(NSError **)error;

/* Copies the IDs/mask and starts native Engram reads as soon as IDs are known.
 * A masked token still embeds its own ID; only its PLE hash uses EOS. */
- (nullable Q4EdgeChunk *)beginChunkWithTokenIDs:(const uint32_t *)ids count:(uint32_t)count
                                     validMask:(const uint8_t * _Nullable)mask error:(NSError **)error;
/* Deferred mode binds immutable layouts/buffers up front. Encode before I/O
 * completes; submit ONLY inside the successful whenRowsReady callback. */
- (nullable Q4EdgeChunk *)beginChunkWithTokenIDs:(const uint32_t *)ids count:(uint32_t)count
                                     validMask:(const uint8_t * _Nullable)mask
                                  deferredRows:(BOOL)deferred error:(NSError **)error;
/* Streaming prefill: starts planning and reading the Engram rows of the consecutive tiles of `tile` tokens (the last one
 * shorter) that beginChunk will be asked for, so their joins find the rows ready. A staged tile is used only by a begin
 * call with the same tokens, no mask, no deferral and the token tail it was planned against; any other call plans as usual. */
- (void)stageTilesForTokenIDs:(const uint32_t *)ids count:(uint32_t)count tile:(uint32_t)tile;
/* Waits for the reads of staged tiles that were never begun and forgets the tiles. Call before closing the pack. */
- (void)dropStagedTiles;
/* Opt in for a verification tile of width > 1 before encoding ingress/PLE. */
- (BOOL)preparePrefixCommitForChunk:(Q4EdgeChunk *)chunk error:(NSError **)error;
/* Register once after encoding. On success the row buffers are CPU-published;
 * on failure discard the unsubmitted command and abandon the chunk. The
 * serial runner must keep the chunk active until this callback completes. */
- (BOOL)whenRowsReady:(Q4EdgeChunk *)chunk perform:(void (^)(NSError * _Nullable rowError))submit
                error:(NSError **)error;
- (BOOL)encodeIngress:(id<MTLComputeCommandEncoder>)encoder chunk:(Q4EdgeChunk *)chunk
                output:(hc_slice)output error:(NSError **)error;
/* Mark ingress as externally encoded via encodeEmbeddings: so sub-tiled
 * encodePLE: + finishChunk:success:YES can advance Engram state cleanly. */
- (BOOL)markExternalIngressForChunk:(Q4EdgeChunk *)chunk error:(NSError **)error;
/* Stateless embedding-only path; tokenIDs contains count valid U32 vocabulary
 * IDs at byte offset zero, independently of CPU visibility. The distinct
 * output slice receives dense FP32 [count,4,H]. Does not touch Engram state. */
- (BOOL)encodeEmbeddings:(id<MTLComputeCommandEncoder>)encoder tokenIDs:(id<MTLBuffer>)tokenIDs
                    count:(uint32_t)count output:(hc_slice)output error:(NSError **)error;
/* Join once before L00 (e.g. after submitting ingress GPU work). */
- (BOOL)waitForPLE:(Q4EdgeChunk *)chunk error:(NSError **)error;
- (NSUInteger)pleWorkspaceBytesForChunk:(Q4EdgeChunk *)chunk layer:(uint32_t)layer;
/* Only configured zero-based PLE layers are valid. Uses prefetched rows and
 * per-layer history; next history is not committed until finishChunk. */
- (BOOL)encodePLE:(id<MTLComputeCommandEncoder>)encoder chunk:(Q4EdgeChunk *)chunk layer:(uint32_t)layer
            hidden:(hc_slice)hidden output:(hc_slice)output workspace:(hc_slice)workspace error:(NSError **)error;
/* After all encoded GPU work has settled. Pass NO to abandon (including after
 * prefetch/encode failure); previous token and convolution history survives. */
- (BOOL)finishChunk:(Q4EdgeChunk *)chunk success:(BOOL)success error:(NSError **)error;
- (void)resetUnencodedPLEForChunk:(Q4EdgeChunk *)chunk fromLayer:(uint32_t)layer;
/* After the forward settles, encode the selected convolution tail on the
 * caller's unsubmitted resolve command (with no encoder open). Strict
 * partial keeps only. Neither this nor completing the command commits CPU
 * state: finish keeping the same prefix after successful GPU completion,
 * or abandon with finishChunk:success:NO:error: after work settles. */
- (BOOL)encodePrefixHistory:(Q4EdgeChunk *)chunk keep:(uint32_t)keep
                    command:(id<MTLCommandBuffer>)cb error:(NSError **)error;
- (BOOL)finishChunk:(Q4EdgeChunk *)chunk keepingPrefix:(uint32_t)keep error:(NSError **)error;
- (BOOL)beginDraftSpeculationOnCommand:(id<MTLCommandBuffer>)cb error:(NSError **)error;
- (BOOL)rollbackDraftSpeculationOnCommand:(id<MTLCommandBuffer>)cb error:(NSError **)error;
- (BOOL)resetSequence;
/* Session prefix checkpoint of the committed Engram state: the token tail (host) and each PLE
 * convolution history (sessionCheckpointBytes of device storage at the caller's buffer offset),
 * captured inside a normal streaming tile. Restore requires no active tile or draft speculation and
 * encodes blits on an unenqueued command (none when no history is live); the caller orders and
 * completes it. Restore keeps the checkpoint and drops staged tiles; without PLE layers it always
 * succeeds (the state is empty). A sequence reset discards it. */
- (NSUInteger)sessionCheckpointBytes;
- (BOOL)restoreSessionCheckpointOnCommand:(id<MTLCommandBuffer>)cb buffer:(id<MTLBuffer>)buffer
                                   offset:(NSUInteger)offset error:(NSError **)error;
- (void)discardSessionCheckpoint;
/* Captures the checkpoint after the first `keep` tokens (1..tokenCount) of the active tile, inside it and
 * with no prior setup. Call for EVERY configured PLE layer, right after its encodePLE on the same open
 * encoder (it reads that layer's workspace before anything reuses it), all at one keep; `buffer`/`offset`
 * are the base of the whole checkpoint region, as for restore. The first call discards any previous
 * checkpoint; the new one is published only when this tile commits (finishChunk success, or keepingPrefix
 * at least `keep`) with every layer captured since its latest encode. Not during draft speculation. */
- (BOOL)captureSessionCheckpointForChunk:(Q4EdgeChunk *)chunk layer:(uint32_t)layer keep:(uint32_t)keep
                                 encoder:(id<MTLComputeCommandEncoder>)encoder buffer:(id<MTLBuffer>)buffer
                                  offset:(NSUInteger)offset error:(NSError **)error;
/* The native token-embedding / LM-head matrices this object bound and validated at init
 * (group-64 Q4/Q8 [vocab,hidden], planes inside `buffer`). Read-only borrow of the resident
 * buffer, so a consumer shares the target's verified pack instead of reopening one. NO when an
 * argument is NULL. */
- (BOOL)embeddingBuffer:(id<MTLBuffer> _Nullable *_Nonnull)buffer view:(q4_affine_view *_Nonnull)view;
- (BOOL)lmHeadBuffer:(id<MTLBuffer> _Nullable *_Nonnull)buffer view:(q4_affine_view *_Nonnull)view;

/* Select tile-local row indices, in caller order (duplicates allowed). No
 * full-vocabulary projection for unrequested rows except the last row if
 * needed for greedy. Greedy ties select the smallest ID. */
- (nullable Q4EdgeResult *)encodeOutput:(id<MTLComputeCommandEncoder>)encoder hidden:(hc_slice)hidden
                            tokenCount:(uint32_t)tokenCount logitsRows:(const uint32_t * _Nullable)rows
                                 count:(uint32_t)count greedyLast:(BOOL)greedyLast error:(NSError **)error;
/* Greedy IDs for all tile rows in original order, with the same tie rule.
 * Returns shared U32[tokenCount], ready after the caller's GPU work completes. */
- (nullable id<MTLBuffer>)encodeGreedyRows:(id<MTLComputeCommandEncoder>)encoder hidden:(hc_slice)hidden
                                 tokenCount:(uint32_t)tokenCount error:(NSError **)error;
/* Optional paired PSOs. NO leaves the previous path active (unsupported
 * device, pack geometry, or library). Only full-row verification uses them. */
- (BOOL)prepareFinalTailMMAWithLibrary:(id<MTLLibrary>)library;
/* If requested, logits are shared FP32 [tokenCount,vocab], produced by the
 * same dispatch as the argmax input. `dispatches` flags actual MMA encodes. */
- (nullable id<MTLBuffer>)encodeGreedyRows:(id<MTLComputeCommandEncoder>)encoder hidden:(hc_slice)hidden
                                 tokenCount:(uint32_t)tokenCount
                                      logits:(id<MTLBuffer> _Nullable __autoreleasing * _Nullable)logits
                                  dispatches:(Q4EdgeTailDispatches * _Nullable)dispatches error:(NSError **)error;
@end
NS_ASSUME_NONNULL_END
#endif
#endif
