#ifndef M1MOE_RUNTIME_CPU_ASSIST_H
#define M1MOE_RUNTIME_CPU_ASSIST_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

NS_ASSUME_NONNULL_BEGIN

/// Runs CPU jobs beside the GPU. Jobs of one instance run in submission order on one serial worker thread.
///
/// A job's result reaches the GPU through a shared event: encodeJoin makes the commands encoded after it wait until
/// the job with that ticket has finished. Everything a job reads or writes that the GPU also touches must be in
/// shared storage; the job block must retain what it uses. The worker never blocks on a command buffer, so a job can
/// never deadlock against a join that waits for it.
///
/// A ticket always finishes, but its work runs only when its input is known to be written: a GPU-triggered job is
/// skipped when its command buffer fails before the signal, or when `drain` is called before the signal has fired.
/// The caller learns of both from its own error handling (the failed command buffer, the path that called `drain`).
@interface M1CpuAssist : NSObject
- (instancetype)init NS_UNAVAILABLE;
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device label:(NSString *)label;
/// Host-triggered job: `work` starts as soon as the worker is free. Returns the job's ticket.
- (uint64_t)submit:(dispatch_block_t)work;
/// GPU-triggered job: encodes a signal into `cb` at the current point; `work` starts when the GPU reaches it. Returns the ticket.
/// No encoder may be open on `cb`. The signal fires once everything encoded earlier in `cb` has completed.
/// A signal in the middle of a long command buffer reaches the host many milliseconds late; end `cb` with it and commit
/// `cb` at once, and the job starts within a fraction of a millisecond.
- (uint64_t)submit:(dispatch_block_t)work afterCommandBuffer:(id<MTLCommandBuffer>)cb;
/// Encodes a wait into `cb`: commands encoded after this call do not start until the job with `ticket` has finished.
/// No encoder may be open on `cb`.
- (void)encodeJoin:(uint64_t)ticket inCommandBuffer:(id<MTLCommandBuffer>)cb;
/// Blocks until every submitted job has finished or been skipped. Call on every error path before any buffer a job
/// touches is released. A GPU-triggered job whose signal has not fired yet (its command buffer was never committed, or
/// is still running) is skipped, so the call cannot hang, a command buffer that joins on the job can complete, and no
/// job reads a buffer the GPU is still writing. Jobs whose signal has fired, and host-triggered jobs, run to the end.
- (void)drain;
@end

NS_ASSUME_NONNULL_END
#endif
