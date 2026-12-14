#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

// One request at a time. Encoding resets the stream, including any prior error.
@interface WolfChatCodec : NSObject
- (instancetype)init NS_UNAVAILABLE;
- (nullable instancetype)initWithDirectory:(NSString *)directory error:(NSError **)error;
// Contiguous native uint32_t prompt IDs, including the thinking-off generation header.
- (nullable NSData *)encodeRequest:(NSDictionary *)request error:(NSError **)error;
// Token offset after the template's tools and all leading system/developer turns.
@property(nonatomic, readonly) NSUInteger systemPrefixTokens;
// Only complete, visible UTF-8 scalars. Stream errors are reported at finish.
- (NSString *)consumeTokens:(const uint32_t * _Nullable)tokens count:(uint32_t)count;
- (nullable NSDictionary *)finishWithError:(NSError **)error;
@end

NS_ASSUME_NONNULL_END
