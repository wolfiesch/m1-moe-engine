#ifndef M1MOE_DRAFT_DFLASH2_H
#define M1MOE_DRAFT_DFLASH2_H
#import <Metal/Metal.h>

#import "../runtime/decoder.h" /* q4_dflash2_target_taps, Q4Decoder */
#include "dflash2_weights.h"

NS_ASSUME_NONNULL_BEGIN

/* DFlash2 block drafter on Metal (RadixArk/Qwen4-35B-A3B-Dflash2): a 5-layer, H2048, 16q/2kv GQA
 * transformer with dynamic depthwise "attention_conv"/"mlp_conv" mixers and a rank-256 candidate
 * selector. Everything after the committed target taps lives on the GPU: fc inject, per-layer
 * K/V rings, the 8-row block pass, the target-lm_head logits, top-16, selector scores and the
 * greedy predecessor walk. There is no CPU forward; the host only builds RoPE tables
 * (double -> float) and reads the proposed token ids back.
 *
 * Weights are the raw BF16 checkpoint in ONE shared no-copy buffer (dflash2_weights). Activations
 * and the K/V rings are FP32 (rings: 5 layers x 2 x 2048 slots x 256 floats ~ 21 MB).
 * Embedding and lm_head are the TARGET's resident Q4 affine matrices, read in place.
 *
 * Context semantics (what the drafter attends to):
 *   - appendContext: ONLY COMMITTED target tap slices (q4_dflash2_target_taps.committed == YES).
 *     Row j of the tap is target position firstToken + j. The rows become K/V context for
 *     positions < contextLength. Tentative rows are rejected; the executor never holds them.
 *   - propose: the anchor token is the next token (position contextLength, not yet fed to the
 *     target). The 8-row block is [anchor, MASK x 7] at positions contextLength ... +7. All
 *     context positions are visible within a 2048 sliding window (per row), block rows are
 *     causal, and nothing from the block is retained: propose is stateless w.r.t. the rings, so
 *     one call after any append, repeatable. Rejected proposals therefore need no rollback.
 *
 * The context start: the first append after a reset defines contextStart = firstToken. The
 * decoder exposes only the final internal tile of a long prefill, so a long prompt yields a
 * drafter context that begins at that tile (earlier positions absent, NOT a trained condition;
 * acceptance impact unmeasured). Later appends must be contiguous.
 *
 * All calls encode one command buffer on the supplied queue and wait. Use the target decoder's
 * queue so the borrowed tap buffers are ordered against decoder work. After any failure the
 * object is unusable until resetWithError:. Not thread safe. */
@interface Q4DFlash2 : NSObject
- (instancetype)init NS_UNAVAILABLE;

/* embedding/lm_head are the target's resident Q4 views (rows = vocab 248320, cols = 2048; one
 * buffer normally, the decoder's resident file). weightsDirectory holds model.safetensors and
 * config.json (dflash2_weights_open; verifySHA256 hashes the 790 MB file once). The library
 * must contain affine.metal and dflash2.metal. The K/V rings hold ringCapacity (= 2048,
 * the sliding window) positions. */
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                                  queue:(id<MTLCommandQueue>)queue
                                library:(id<MTLLibrary>)library
                       weightsDirectory:(NSString *)weightsDirectory
                           verifySHA256:(BOOL)verifySHA256
                              embedding:(id<MTLBuffer>)embeddingBuffer
                              embedView:(q4_affine_view)embeddingView
                                 lmHead:(id<MTLBuffer>)lmHeadBuffer
                             lmHeadView:(q4_affine_view)lmHeadView
                                  error:(NSError *_Nullable *_Nullable)error NS_DESIGNATED_INITIALIZER;

/* Target-decoder entry: queue plus the embedding and lm_head matrices the decoder's edges bound
 * (decoder.edges embeddingBuffer/lmHeadBuffer), so the draft reads the target's own verified
 * resident pack; no second pack path exists to mismatch. The DFlash2 checkpoint is SHA-256
 * verified against the pin once per load, here, outside any decode. */
- (nullable instancetype)initWithDecoder:(Q4Decoder *)decoder
                        weightsDirectory:(NSString *)weightsDirectory
                                 library:(id<MTLLibrary>)library
                                   error:(NSError *_Nullable *_Nullable)error;

@property(nonatomic, readonly) uint32_t vocabSize;
/* Next position (one past the last committed context row) and the first position held. */
@property(nonatomic, readonly) uint32_t contextLength;
@property(nonatomic, readonly) uint32_t contextStart;

/* Forget all context (new sequence). Clears a failed state. */
- (BOOL)resetWithError:(NSError *_Nullable *_Nullable)error;

/* Append committed target taps. Rejected (nothing changes) when: taps NULL, feature !=
 * Q4_DFLASH2_FEATURE_HC_MIXED_ATTN_READ, committed == NO, hiddenSize != 2048, layers[] !=
 * {20,24,28,32,36}, any read buffer missing/too small, tokenCount == 0, or, once a context
 * exists, firstToken > contextLength (gap) or firstToken < contextStart. Rows already held (firstToken + j < contextLength) are
 * skipped, so re-publishing a committed tile is idempotent; *appended (optional) reports rows
 * actually added. */
- (BOOL)appendContext:(const q4_dflash2_target_taps *)taps
             appended:(uint32_t *_Nullable)appended
                error:(NSError *_Nullable *_Nullable)error;

/* Block pass at position contextLength for `anchor`. Always computes the 8 rows; the selector
 * and greedy walk run for the first `count` proposals (1...7). tokens[count] receives the
 * walk's tokens for positions contextLength+1 ... +count. Requires contextLength > 0. The block
 * leaves rings and context untouched. */
- (BOOL)proposeAnchor:(uint32_t)anchor
                count:(uint32_t)count
               tokens:(uint32_t *)tokens
                error:(NSError *_Nullable *_Nullable)error;

/* Witnesses of the most recent propose/append (FP32 unless noted, shared storage):
 *   "ring_k","ring_v"   [5][ringCapacity][256], slot = position % ringCapacity (K roped)
 *   "layer_x"           [5][8][2048] block activations after each layer
 *   "final"             [8][2048] final-norm rows (selector hidden = rows 1...count)
 *   "logits"            [7][vocab] target lm_head of rows 1...count
 *   "cand_ids"          U32 [7][16], "cand_logits" [7][16]  top-16 (desc, ties lower id)
 *   "gate"              [7][256] hidden_projection(final row)
 *   "scores"            [7][16 pred][16 cand]; row 1 uses pred 0 only (pred id = anchor)
 *   "walk"              U32 [16]: [j] = chosen candidate index of proposal j, [8+j] = its token (j = 0...count-1)
 *   "status"            U32 [4]: [0] = count of non-finite logits seen (call fails when != 0)
 *   "emb"               [8][2048] block input embeddings (anchor, then MASK x 7)
 *   "context_hidden"    [8][2048] hidden_norm(fc(taps)) of the LAST 8-row chunk of the last append */
@property(nonatomic, readonly) NSDictionary<NSString *, id<MTLBuffer>> *debugBuffers;
@property(nonatomic, readonly) uint32_t ringCapacity;
/* Wall-clock-free GPU execution time (GPUEndTime - GPUStartTime) of the last successful append /
 * propose command buffer, in seconds. Single raw observations, not benchmarks. */
@property(nonatomic, readonly) double lastAppendGPUSeconds;
@property(nonatomic, readonly) double lastProposeGPUSeconds;
@end

NS_ASSUME_NONNULL_END
#endif
