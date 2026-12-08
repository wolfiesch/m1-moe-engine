#import "edges.h"

enum {
    Q4_DFLASH2_TAP_COUNT = 5,
    Q4_DFLASH2_FEATURE_HC_MIXED_ATTN_READ = 1
};

/* Published target_layer_ids = [19,23,27,31,35]; gufo's Qwen4 checkpoint
 * convention uses config ID + 1 as the zero-based attention layer. Each
 * FP32 [tokenCount,hiddenSize] slice is its actual HC mixed read. */
typedef struct {
    uint32_t feature, firstToken, tokenCount, hiddenSize;
    BOOL committed;
    uint32_t layers[Q4_DFLASH2_TAP_COUNT];
    hc_slice reads[Q4_DFLASH2_TAP_COUNT];
} q4_dflash2_target_taps;

/* Resident 40-layer reference backend. One active sequence; all methods are
 * synchronous at tile boundaries. No layer-to-host activation transfers. */
@interface Q4Decoder : NSObject
- (instancetype)init NS_UNAVAILABLE;
- (instancetype)initWithPackDirectory:(NSString *)path config:(NSDictionary *)textConfig
                               device:(id<MTLDevice>)device library:(id<MTLLibrary>)library
                                error:(NSError **)error NS_DESIGNATED_INITIALIZER;
@property(nonatomic, readonly) uint32_t vocabSize;
- (BOOL)resetWithCapacity:(uint32_t)capacity error:(NSError **)error;
/* Append real IDs to the current sequence. Return only the last position's
 * requested outputs. On error, reset before using the decoder again. */
- (BOOL)append:(const uint32_t *)ids count:(uint32_t)count logits:(float *)lastLogits
        greedy:(uint32_t *)lastID error:(NSError **)error;
/* Natural target argmax for [anchor, proposals...]. Up to eight inputs.
 * Resolve the batch before another append. `keep` counts consumed INPUTS,
 * not emitted tokens; zero restores the state before the anchor. */
- (BOOL)verifyInputs:(const uint32_t *)ids count:(uint32_t)count argmax:(uint32_t *)rows error:(NSError **)error;
- (BOOL)resolveKeeping:(uint32_t)keep error:(NSError **)error;
/* Last completed tile, before head mixing, [lastTileCount,4,H]. Borrowed
 * until the next append/verify/reset. After a zero-keep only the prior
 * final row is retained. Use the same queue for cooperating draft work. */
@property(nonatomic, readonly) hc_slice lastTileHidden;
@property(nonatomic, readonly) uint32_t lastTileCount;
@property(nonatomic, readonly) id<MTLCommandQueue> queue;
@property(nonatomic, readonly) Q4NativeEdges *edges;
- (BOOL)lmHeadBuffer:(id<MTLBuffer> *)buffer view:(q4_affine_view *)view;
/* Off by default. Enable before append to observe that tile. Changing the
 * mode during pending verification is invalid. A reset clears old taps. */
- (BOOL)setDFlash2TapCaptureEnabled:(BOOL)enabled error:(NSError **)error;
/* Last captured tile, on this decoder's queue. Borrowed only until the next
 * append, verify, resolve, reset or capture toggle. Long appends expose only
 * their final internal tile. Pending verify is tentative (committed == NO).
 * Keep-all commits it, partial keep publishes replayed rows, keep-zero
 * restores the previous committed tap tile (or no taps). */
- (BOOL)getDFlash2TargetTaps:(q4_dflash2_target_taps *)out;
@end
