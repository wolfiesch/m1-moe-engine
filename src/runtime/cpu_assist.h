#ifndef M1MOE_RUNTIME_CPU_ASSIST_H
#define M1MOE_RUNTIME_CPU_ASSIST_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

NS_ASSUME_NONNULL_BEGIN

/// Runs CPU jobs beside the GPU. Jobs of one instance run in submission order on one serial worker thread.
///
/// A job's ticket is finished once its block has returned (or was skipped because the command buffer that
/// triggers it failed); a command buffer that joins on a ticket resumes then. The buffers a job reads or
/// writes must stay alive until `drain` returns or the job's ticket has been joined and completed.
@interface M1CpuAssist : NSObject
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device label:(NSString *)label;
/// Host-triggered job: `work` starts as soon as the worker is free. Returns the job's ticket.
- (uint64_t)submit:(dispatch_block_t)work;
/// GPU-triggered job: encodes a signal into `cb` at the current point; `work` starts when the GPU reaches it.
/// Returns the ticket. `cb` must be committed, and the command buffers of GPU-triggered jobs in ticket order.
/// When `cb` fails before the signal, the job is skipped and its ticket still finishes.
- (uint64_t)submit:(dispatch_block_t)work afterCommandBuffer:(id<MTLCommandBuffer>)cb;
/// Encodes a wait into `cb`: commands encoded after this call do not start until the job with `ticket` has finished.
- (void)encodeJoin:(uint64_t)ticket inCommandBuffer:(id<MTLCommandBuffer>)cb;
/// Blocks until every submitted job has finished. Call on every error path before any buffer a job touches is released.
- (void)drain;
@end

NS_ASSUME_NONNULL_END

#endif
