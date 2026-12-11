#import "cpu_assist.h"

#import <os/lock.h>

/* Command buffers wait on `_done` (the CPU raises it to a job's ticket when the job has finished) and the worker
 * waits on `_trigger` (a command buffer raises it to the ticket of the job it releases). Both values only grow, so
 * a wait for ticket N is satisfied by any later ticket too. */
enum { TriggerPollMS = 20 };

@implementation M1CpuAssist {
    id<MTLSharedEvent> _done;
    id<MTLSharedEvent> _trigger;
    dispatch_queue_t _worker;
    os_unfair_lock _lock;
    uint64_t _lastTicket;
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device label:(NSString *)label {
    if (!(self = [super init])) return nil;
    if (!device) return nil;
    _done = [device newSharedEvent];
    _trigger = [device newSharedEvent];
    if (!_done || !_trigger) return nil;
    _done.label = [label stringByAppendingString:@" done"];
    _trigger.label = [label stringByAppendingString:@" trigger"];
    dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,
                                                                         QOS_CLASS_USER_INITIATED, 0);
    _worker = dispatch_queue_create([label UTF8String], attr);
    _lock = OS_UNFAIR_LOCK_INIT;
    return self;
}

/* Ticket assignment and enqueue happen under one lock, so tickets and queue order agree. */
- (uint64_t)enqueue:(void (^)(uint64_t ticket))job {
    os_unfair_lock_lock(&_lock);
    const uint64_t ticket = ++_lastTicket;
    dispatch_async(_worker, ^{ job(ticket); });
    os_unfair_lock_unlock(&_lock);
    return ticket;
}

- (uint64_t)submit:(dispatch_block_t)work {
    id<MTLSharedEvent> done = _done;
    return [self enqueue:^(uint64_t ticket) {
        @try { work(); } @finally { done.signaledValue = ticket; }
    }];
}

- (uint64_t)submit:(dispatch_block_t)work afterCommandBuffer:(id<MTLCommandBuffer>)cb {
    id<MTLSharedEvent> done = _done, trigger = _trigger;
    os_unfair_lock_lock(&_lock);
    /* The signal value is the ticket the next enqueue will assign. */
    const uint64_t ticket = _lastTicket + 1;
    [cb encodeSignalEvent:trigger value:ticket];
    _lastTicket = ticket;
    dispatch_async(_worker, ^{
        BOOL released = YES;
        while (![trigger waitUntilSignaledValue:ticket timeoutMS:TriggerPollMS]) {
            if (cb.status == MTLCommandBufferStatusError) { released = NO; break; }
        }
        @try { if (released) work(); } @finally { done.signaledValue = ticket; }
    });
    os_unfair_lock_unlock(&_lock);
    return ticket;
}

- (void)encodeJoin:(uint64_t)ticket inCommandBuffer:(id<MTLCommandBuffer>)cb {
    [cb encodeWaitForEvent:_done value:ticket];
}

- (void)drain {
    dispatch_sync(_worker, ^{});
}

@end
