#import "cpu_assist.h"

/* Two shared events carry every hand-off. `done` counts finished jobs: the worker sets it to a job's ticket when the
 * job returns, and the GPU waits for a ticket with a wait command. `trigger` counts GPU-triggered jobs: the GPU
 * signals the n-th value from the command buffer the job was submitted with, and the worker waits for it before
 * starting that job. Tickets and trigger values only grow, and jobs run in ticket order, so a value that has been
 * reached is never waited for again. Submit, join and drain from one host thread; GPU-triggered jobs must sit in
 * command buffers that run in submission order (one serial queue). */
@implementation M1CpuAssist {
    id<MTLSharedEvent> _done;
    id<MTLSharedEvent> _trigger;
    dispatch_queue_t _worker;
    uint64_t _tickets, _triggers;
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
    return self;
}

- (uint64_t)enqueue:(dispatch_block_t)work trigger:(uint64_t)trigger {
    const uint64_t ticket = ++_tickets;
    id<MTLSharedEvent> done = _done, gate = _trigger;
    dispatch_async(_worker, ^{
        if (trigger) [gate waitUntilSignaledValue:trigger timeoutMS:UINT64_MAX];
        @autoreleasepool { work(); }
        done.signaledValue = ticket;
    });
    return ticket;
}

- (uint64_t)submit:(dispatch_block_t)work {
    return [self enqueue:work trigger:0];
}

- (uint64_t)submit:(dispatch_block_t)work afterCommandBuffer:(id<MTLCommandBuffer>)cb {
    const uint64_t trigger = ++_triggers;
    [cb encodeSignalEvent:_trigger value:trigger];
    return [self enqueue:work trigger:trigger];
}

- (void)encodeJoin:(uint64_t)ticket inCommandBuffer:(id<MTLCommandBuffer>)cb {
    [cb encodeWaitForEvent:_done value:ticket];
}

- (void)drain {
    /* Release every job still waiting for a signal the GPU has not sent. When the GPU does reach one it sets the event
     * to an older value, which no later job waits for. */
    if (_triggers && _trigger.signaledValue < _triggers) _trigger.signaledValue = _triggers;
    dispatch_sync(_worker, ^{});
}
@end
