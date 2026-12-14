#ifndef M1MOE_Q4_PRESSURE_H
#define M1MOE_Q4_PRESSURE_H

#import <Foundation/Foundation.h>
#include "bitcache.h"
#include "pressure_policy.h"

/* Free plus inactive pages, or zero if the host sample is unavailable. */
uint64_t q4_available_memory_bytes(void);

/* Drives the capacity of a pressure-adaptive whole-expert cache from macOS
 * memory pressure (or a deterministic script) and records what it did.
 *
 * Threading and safe points: -poll is called by the decode thread only, at a
 * point where it holds no cache command and no command buffer that reads the
 * cache is in flight. The OS monitor never touches the cache: its handler only
 * stores the latest level in an atomic. A private blit can wire an approved
 * larger prefix while decode uses the old slots. Only -poll or final -flush
 * publishes it on the decode thread through q4_bitcache_resize, which
 * additionally waits for the cache to drain and refuses (EBUSY) while any slot
 * is pinned. A refused or failed resize leaves the capacity unchanged, which
 * is always exact: capacity only decides which experts stay resident. */
@interface Q4PressureController : NSObject
- (instancetype)init NS_UNAVAILABLE;
/* script NULL: follow the OS memory-pressure source. Otherwise the script
 * replaces the OS source (see q4_pressure_script_parse). */
- (instancetype)initWithCache:(q4_bitcache *)cache config:(q4_pressure_config)config
                       script:(const char *)script error:(NSError **)error NS_DESIGNATED_INITIALIZER;
@property(readonly) size_t activeSlots;
/* Check before issuing optional reads; never consume a scripted transition here. */
- (BOOL)allowsReadAhead;
/* Zero the script/regrow clock and tile counter, and open the timeline. */
- (void)resetClock;
/* One safe-point step; YES if the active slot count changed. */
- (BOOL)poll;
/* Finish pending growth and page-release passes (blocks up to a few seconds) and
 * record the final state. Call once, after the last decode. */
- (void)flush;
- (NSDictionary *)report;
@end

#endif
