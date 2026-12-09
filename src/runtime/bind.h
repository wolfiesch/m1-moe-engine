#ifndef M1MOE_RUNTIME_BIND_H
#define M1MOE_RUNTIME_BIND_H

#import "../layer.h"

NS_ASSUME_NONNULL_BEGIN

/* Resident Qwen4-35B-A3B text decoder. A single instance runs one active
 * sequence at a time on an ordered Metal queue. Keep it alive through GPU
 * completion; layer descriptors and frame references are borrowed. */
@interface Q4NativeLayers : NSObject
- (instancetype)init NS_UNAVAILABLE;
- (nullable instancetype)initWithPack:(packfmt *)pack
                               config:(NSDictionary *)textConfig
                               device:(id<MTLDevice>)device
                              library:(id<MTLLibrary>)lib
                                error:(NSError * _Nullable * _Nullable)error;
- (nullable instancetype)initWithPack:(packfmt *)pack config:(NSDictionary *)textConfig
                               device:(id<MTLDevice>)device library:(id<MTLLibrary>)lib
                         splitExperts:(BOOL)split batchedMoE:(BOOL)batched
                                error:(NSError * _Nullable * _Nullable)error;
- (nullable instancetype)initWithPack:(packfmt *)pack config:(NSDictionary *)textConfig
                               device:(id<MTLDevice>)device library:(id<MTLLibrary>)lib
                         splitExperts:(BOOL)split batchedMoE:(BOOL)batched
                          mmapExperts:(BOOL)mmapExperts
                                error:(NSError * _Nullable * _Nullable)error NS_DESIGNATED_INITIALIZER;

/* The pack is borrowed only during init; keep it open separately for Engram
 * row I/O. Resident tensor views retain their native file-relative offsets.
 * The PLE descriptor has all resident weights, but its rows are unset; supply
 * them on a stack copy of that layer's model for each tile. */
- (const q4_layer_model * _Nullable)modelAtLayer:(NSUInteger)layer;
- (id<MTLBuffer>)residentBuffer;

/* Call after prior GPU work completes. Reuse allocations that fit the new
 * prompt, reset DeltaNet state, and begin each layer's next append at token 0.
 * Sparse attention retains layer-local KV and scratch under its cache API. */
- (BOOL)resetWithCapacity:(uint32_t)capacity tileLimit:(uint32_t)tileLimit
                    error:(NSError * _Nullable * _Nullable)error;

/* Does not allocate or submit GPU work. Fills all non-PLE frame fields for a
 * tile within the most recent reset's limits. PLE workspace and I/O are left
 * unchanged; caller sets them, plus input/output bindings, independently. */
- (BOOL)prepareFrame:(q4_layer_frame *)frame layer:(NSUInteger)layer
               tokens:(uint32_t)tokens capacity:(uint32_t)capacity
                error:(NSError * _Nullable * _Nullable)error;
@end

NS_ASSUME_NONNULL_END
#endif
