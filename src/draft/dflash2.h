#ifndef M1MOE_DRAFT_DFLASH2_H
#define M1MOE_DRAFT_DFLASH2_H
#import <Metal/Metal.h>

#import "../runtime/decoder.h" /* q4_dflash2_target_taps, Q4Decoder */
#include "df2_walk.h" /* q4_dflash2_greedy_walk: the host-side selector walk */
#include "dflash2_weights.h"

NS_ASSUME_NONNULL_BEGIN

/* DFlash2 block drafter on Metal (RadixArk/Qwen4-35B-A3B-Dflash2): a 5-layer, H2048, 16q/2kv GQA
 * transformer with dynamic depthwise "attention_conv"/"mlp_conv" mixers and a rank-256 candidate
 * selector. Everything after the committed target taps lives on the GPU: fc inject, per-layer
 * K/V rings, the 8-row block pass, the target-lm_head logits, top-16, selector scores and the
 * greedy predecessor walk. There is no CPU forward; the host builds RoPE tables (double ->
 * float), runs the 7-step greedy predecessor walk over the 7x16x16 selector scores after the
 * command buffer completes, and reads the proposed token ids back.
 *
 * Draft weights live in one shared no-copy buffer: either the raw BF16 checkpoint or a packed
 * payload with affine dense projections and raw BF16 norms, conv bases and selector codebooks.
 * Activations and K/V rings are FP32 (rings: 5 x 2 x 2048 x 256 floats ~ 21 MB).
 * Embedding and lm_head are the TARGET's resident native affine matrices, read in place.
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
 * All calls encode one command buffer on the supplied queue and wait (a combined
 * appendContext:thenProposeAnchor: encodes both in one). Use the target decoder's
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
                                  error:(NSError *_Nullable *_Nullable)error;

/* Explicit modes. With a packedDirectory and 4 or 8 bits, only the validated packed payload
 * is opened; weightsDirectory and verifySHA256 are not used. Without a packedDirectory,
 * bits must be 0 and the raw checkpoint is opened as above. Independently, batchedHead
 * tiles the target lm_head for 4...7 proposals; 1...3 always use the baseline. */
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                                  queue:(id<MTLCommandQueue>)queue
                                library:(id<MTLLibrary>)library
                       weightsDirectory:(nullable NSString *)weightsDirectory
                           verifySHA256:(BOOL)verifySHA256
                        packedDirectory:(nullable NSString *)packedDirectory
                                   bits:(unsigned)bits
                            batchedHead:(BOOL)batchedHead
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
- (nullable instancetype)initWithDecoder:(Q4Decoder *)decoder
                        weightsDirectory:(nullable NSString *)weightsDirectory
                                 library:(id<MTLLibrary>)library
                         packedDirectory:(nullable NSString *)packedDirectory
                                    bits:(unsigned)bits
                             batchedHead:(BOOL)batchedHead
                                   error:(NSError *_Nullable *_Nullable)error;

/* Verified full file digest (nil only for an explicitly unverified BF16 load), and
 * payload bytes excluding page padding and target weights. */
@property(nonatomic, readonly, nullable) NSString *weightPayloadSHA256;
@property(nonatomic, readonly) NSUInteger weightPayloadBytes;
@property(nonatomic, readonly) NSUInteger wiredWeightBytes;
@property(nonatomic, readonly) NSUInteger metalAllocatedBytes;
/* Exact page-rounded sum of Q4DFlash2's working/ring/logits Metal buffers (excluding weights). */
+ (NSUInteger)workingBufferBytes;
/* Cumulative, successful dispatches, not reset with context. Each packed projection
 * counts once regardless of number of rows or dispatch kind; tiled is the subset
 * with at least four rows. The target head and codebook gathers are not projections. */
@property(nonatomic, readonly) uint64_t packedProjectionDispatches;
@property(nonatomic, readonly) uint64_t batchedPackedProjectionDispatches;
@property(nonatomic, readonly) uint64_t batchedHeadDispatches;
/* Default YES (floatMMAHead): the lm_head over 4...7 proposals runs a draft-local simdgroup_float8x8 kernel (FP32
 * activations, FP32 reconstructed weights, FP32 accumulate), which passes the DFlash2 oracle's candidate gate and moves
 * the logits by ~1e-6 against the float64 reference. It needs the library to carry df2_head_mma_q4, the device and head
 * shape on the MMA allowlist, and batchedHead NO; otherwise the scalar head runs. With a Q4 head, 1 or 2 rows run the
 * draft-local FP32 row kernels (df2_head_rows{1,2}_q4) instead of padding the MMA to 8 tokens; 3 rows pad the MMA.
 * floatMMAHeadDispatches counts only the 4...7-row MMA. Set NO to force the scalar head (the pre-MMA default, kept as
 * the control). */
@property(nonatomic) BOOL floatMMAHead;
@property(nonatomic, readonly) BOOL floatMMAHeadAvailable;
@property(nonatomic, readonly) uint64_t floatMMAHeadDispatches;
/* Dispatches the fused gate/up/SiLU kernel replaced (packed variants only): each one is counted
 * in packedProjectionDispatches and batchedPackedProjectionDispatches twice, as the gate and the
 * up projection it contains. */
@property(nonatomic, readonly) uint64_t fusedGateUpSiluDispatches;

/* Packed variants only (ignored for the raw BF16 weights): compute silu(gate x) * (up x) of the
 * 8-row block pass as one fused dispatch (YES, default) instead of two projections and an
 * elementwise multiply. Bit-identical results. */
@property(nonatomic) BOOL fusedGateUp;
/* YES (default): a pass encodes into one concurrent compute encoder; independent dispatches may
 * overlap, ordered by barriers derived from the byte ranges each dispatch reads and writes (see
 * df2_dag.h). NO: every dispatch in program order on a serial encoder. Bit-identical results. */
@property(nonatomic) BOOL concurrentDispatch;
/* Append rows (committed tap rows not already held) up to this many share the command buffer of
 * a combined append + propose; larger tiles run as a standalone append first. */
@property(nonatomic, readonly) uint32_t maxFusedAppendRows;
/* Dispatch count, dependency levels (the critical path, in dispatches) and explicit memory barriers of the most recent
 * recorded pass: serial runs have levels == dispatches and no explicit barrier (the serial encoder orders every dispatch);
 * concurrent runs have barriers == levels - 1. All 0 after a standalone append of more than maxFusedAppendRows rows.
 * The total* counters sum the same three over every recorded pass and count those passes (one command buffer each), so a
 * span of calls reads off as a delta. */
@property(nonatomic, readonly) uint32_t lastPassDispatches;
@property(nonatomic, readonly) uint32_t lastPassLevels;
@property(nonatomic, readonly) uint32_t lastPassBarriers;
@property(nonatomic, readonly) uint64_t totalPassDispatches;
@property(nonatomic, readonly) uint64_t totalPassLevels;
@property(nonatomic, readonly) uint64_t totalPassBarriers;
@property(nonatomic, readonly) uint64_t totalPasses;

@property(nonatomic, readonly) uint32_t vocabSize;
/* Next position (one past the last committed context row) and the first position held. */
@property(nonatomic, readonly) uint32_t contextLength;
@property(nonatomic, readonly) uint32_t contextStart;

/* Forget all context (new sequence). Clears a failed state. */
- (BOOL)resetWithError:(NSError *_Nullable *_Nullable)error;

/* Session prefix checkpoint for reusing a shared committed prefix after the target restores its own.
 * sessionPrefixBytes: storage of one saved copy of both K/V rings (5 x 2 x 2048 x 256 FP32, 20 MiB),
 * allocated by the first save and released by discard or reset; not counted in metalAllocatedBytes.
 * saveSessionPrefix: copy the rings at contextLength or an interior boundary before wrap.
 * Rewind to exactly that length survives ring wrap. Only needed when the session can append
 * more than ringCapacity positions past the prefix. A new save replaces the old one.
 * rewindSessionPrefix: contextStart <= length <= contextLength. The rings are reused in place when no
 * slot a propose at `length` reads ([max(contextStart, length - 2047), length)) was overwritten;
 * otherwise only length == the saved length succeeds, by copying the saved rings back. Rewinding below
 * a saved length drops the save; length == contextStart empties the context as a reset does. Rejected
 * (nothing changes) after a failure, without context, outside the range, or when the prefix was
 * overwritten and not saved. */
@property(nonatomic, readonly) NSUInteger sessionPrefixBytes;
- (BOOL)saveSessionPrefix:(uint32_t)length error:(NSError *_Nullable *_Nullable)error;
- (BOOL)rewindSessionPrefix:(uint32_t)length error:(NSError *_Nullable *_Nullable)error;
- (void)discardSessionPrefix;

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

/* appendContext: and proposeAnchor:count: in ONE command buffer. Same validation and
 * semantics as calling them back to back, except that everything (tap tile and propose
 * arguments) is validated before anything changes. A tile whose rows are all already held is
 * a no-op append; the propose then runs on the existing context (which must exist). The
 * propose block sits at the position after the rows appended. More than maxFusedAppendRows
 * new rows run as a standalone append first. *appended (optional) reports the rows added.
 * lastProposeGPUSeconds covers the whole command buffer and lastAppendGPUSeconds is 0. */
- (BOOL)appendContext:(const q4_dflash2_target_taps *)taps
             appended:(uint32_t *_Nullable)appended
    thenProposeAnchor:(uint32_t)anchor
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
/* Cumulative GPU seconds of successful proposals with available timestamps, and the
 * corresponding number of timed buffers. Neither is reset with context. */
@property(nonatomic, readonly) double totalProposeGPUSeconds;
@property(nonatomic, readonly) uint64_t timedProposeCommandBuffers;
@end

NS_ASSUME_NONNULL_END
#endif
