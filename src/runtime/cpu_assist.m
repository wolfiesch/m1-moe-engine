#import "cpu_assist.h"

#import <stdatomic.h>

/* Two shared events carry every hand-off. `done` counts finished jobs: the worker sets it to a job's ticket when the
 * job returns, and the GPU waits for a ticket with a wait command. `trigger` counts GPU-triggered jobs: the GPU
 * signals the n-th value from the command buffer the job was submitted with, and the worker waits for it before
 * starting that job. Tickets and trigger values only grow, and jobs run in ticket order, so a value that has been
 * reached is never waited for again. Submit, join and drain from one host thread; GPU-triggered jobs must sit in
 * command buffers that run in submission order (one serial queue). */
enum { TriggerPollMS = 20 };

@implementation M1CpuAssist {
    id<MTLSharedEvent> _done;
    id<MTLSharedEvent> _trigger;
    dispatch_queue_t _worker;
    uint64_t _tickets, _triggers;
    _Atomic uint64_t _skipAbove; /* while drain runs: the last trigger value the GPU had signaled when it started */
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device label:(NSString *)label {
    if (!(self = [super init])) return nil;
    _done = [device newSharedEvent];
    _trigger = [device newSharedEvent];
    if (!_done || !_trigger) return nil;
    _done.label = [label stringByAppendingString:@".done"];
    _trigger.label = [label stringByAppendingString:@".trigger"];
    dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0);
    _worker = dispatch_queue_create(label.UTF8String, attr);
    atomic_init(&_skipAbove, UINT64_MAX);
    return self;
}

- (uint64_t)enqueue:(dispatch_block_t)work trigger:(uint64_t)trigger producer:(nullable id<MTLCommandBuffer>)producer {
    const uint64_t ticket = ++_tickets;
    id<MTLSharedEvent> done = _done, gate = _trigger;
    dispatch_async(_worker, ^{
        BOOL run = YES;
        if (trigger) {
            /* The producer reaches its signal, fails before it, or drain gives up on it. Only the first leaves the
             * job's input written. */
            while (run && ![gate waitUntilSignaledValue:trigger timeoutMS:TriggerPollMS])
                run = producer.status != MTLCommandBufferStatusError;
            run = run && trigger <= atomic_load(&self->_skipAbove);
        }
        if (run) @autoreleasepool { work(); }
        done.signaledValue = ticket;
    });
    return ticket;
}

- (uint64_t)submit:(dispatch_block_t)work {
    return [self enqueue:work trigger:0 producer:nil];
}

- (uint64_t)submit:(dispatch_block_t)work afterCommandBuffer:(id<MTLCommandBuffer>)cb {
    const uint64_t trigger = ++_triggers;
    [cb encodeSignalEvent:_trigger value:trigger];
    return [self enqueue:work trigger:trigger producer:cb];
}

- (void)encodeJoin:(uint64_t)ticket inCommandBuffer:(id<MTLCommandBuffer>)cb {
    [cb encodeWaitForEvent:_done value:ticket];
}

- (void)drain {
    /* Give up on every job whose signal the GPU has not sent: its producer was never committed, or is still writing
     * the job's input. Releasing the event lets the worker pass those jobs without running them. When the GPU does
     * reach one of the signals later it sets the event to an older value, which no later job waits for. */
    const uint64_t fired = _trigger.signaledValue;
    if (fired < _triggers) {
        atomic_store(&_skipAbove, fired);
        _trigger.signaledValue = _triggers;
    }
    dispatch_sync(_worker, ^{});
    atomic_store(&_skipAbove, UINT64_MAX);
}
@end
