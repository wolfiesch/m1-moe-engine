#ifndef M1MOE_DRAFT_MTP_H
#define M1MOE_DRAFT_MTP_H
#import "mtp_draft.h"

#import "../kernels/moe.h"
#include "mtp_weights.h"

@class Q4Decoder;

NS_ASSUME_NONNULL_BEGIN

/* The native MTP block on Metal: eh_proj fuse, one trunk-identical sparse-attention + MoE layer
 * (q4_layer_encode), head hyper-connection mixer, the target's lm_head, greedy argmax over the full
 * vocabulary. The packed blk.40 weights come from mtp_weights (host-quantized per phase1/pack/FORMAT.md);
 * embed_tokens and lm_head are read in place from the target's resident buffer, so no second copy of
 * either 248320 x 2048 matrix exists. The Metal library must contain the trunk kernels (affine,
 * sparse_attn, hc_engram, moe) and mtp.metal. Every call encodes one command buffer on the target's
 * queue and waits for it. After any failure the object is unusable until resetWithCapacity:error:. */
@interface Q4MTP : NSObject <Q4MTPDraft>
- (instancetype)init NS_UNAVAILABLE;

/* The embedding and lm_head views index their buffers (normally one buffer, the decoder's resident
 * file). textConfig is the Qwen4 text_config the decoder was built from; every dimension this block
 * uses is checked against it. mtpDirectory holds mtp.safetensors. */
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                                  queue:(id<MTLCommandQueue>)queue
                                library:(id<MTLLibrary>)library
                           mtpDirectory:(NSString *)mtpDirectory
                                 config:(NSDictionary *)textConfig
                              embedding:(id<MTLBuffer>)embeddingBuffer
                              embedView:(q4_affine_view)embeddingView
                                 lmHead:(id<MTLBuffer>)lmHeadBuffer
                             lmHeadView:(q4_affine_view)lmHeadView
                                  error:(NSError *_Nullable *_Nullable)error NS_DESIGNATED_INITIALIZER;

/* Target-decoder entry: queue and lm_head from the decoder, embed_tokens from the pack index. */
- (nullable instancetype)initWithDecoder:(Q4Decoder *)decoder
                           packDirectory:(NSString *)packDirectory
                            mtpDirectory:(NSString *)mtpDirectory
                                 library:(id<MTLLibrary>)library
                                  config:(NSDictionary *)textConfig
                                   error:(NSError *_Nullable *_Nullable)error;

@property(nonatomic, readonly) uint32_t vocabSize;
@property(nonatomic, readonly) const mtp_weights *weights;
/* Rows of the most recent step (tile rows, or 1), and the intermediates it left behind, for witnesses:
 * fused [n,4,H] (after eh_proj), mid (after the attention combine, [32,4,H] frame), next [n,4,H]
 * (post-MoE residual), head [H] (head-mixer output), logits [vocab], moeWork (see moeLayout), hist
 * (chain residuals, 9 rows of [4,H]). All FP32, shared storage. */
@property(nonatomic, readonly) uint32_t lastRows;
@property(nonatomic, readonly) NSDictionary<NSString *, id<MTLBuffer>> *debugBuffers;
@property(nonatomic, readonly) moe_workspace moeLayout;
@end

NS_ASSUME_NONNULL_END
#endif
