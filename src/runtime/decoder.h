#import "edges.h"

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
@end
