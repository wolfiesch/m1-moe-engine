#import "overlap.h"
#include <time.h>
#include <unistd.h>

@interface M1Overlap : NSObject {
@public
    M1MoE *moe;
    moe_shape shape;
    moe_resident_views views;
    NSUInteger simd_threads, row_bytes, pitch;
    id<MTLComputePipelineState> router_project, router_topk, gate_up, down, produce, combine;
    id<MTLBuffer> ane_in, ane_out;
    id<MTLSharedEvent> event;
    uint64_t event_value;
}
@end
@implementation M1Overlap
@end

uint64_t overlap_now_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static NSError *fail(NSString *reason) {
    return [NSError errorWithDomain:@"M1Overlap" code:1 userInfo:@{NSLocalizedDescriptionKey: reason}];
}

static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString *name,
                                             NSError **error) {
    id<MTLFunction> fn = [library newFunctionWithName:name];
    if (!fn) {
        if (error) *error = fail([@"Missing Metal function: " stringByAppendingString:name]);
        return nil;
    }
    return [device newComputePipelineStateWithFunction:fn error:error];
}

static id<MTLBuffer> alias(id<MTLDevice> device, IOSurfaceRef surface, NSUInteger need, const char *what,
                           NSError **error) {
    size_t page = (size_t)getpagesize();
    void *base = IOSurfaceGetBaseAddress(surface);
    size_t length = IOSurfaceGetAllocSize(surface) / page * page;
    if (!base || (uintptr_t)base % page || length < need) {
        if (error) *error = fail([NSString stringWithFormat:@"ANE %s surface cannot be aliased (base %p, usable %zu of %zu bytes)",
                                  what, base, length, (size_t)need]);
        return nil;
    }
    id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:base length:length
                                                    options:MTLResourceStorageModeShared deallocator:nil];
    if (!buffer || buffer.contents != base) {
        if (error) *error = fail([NSString stringWithFormat:@"newBufferWithBytesNoCopy did not alias the ANE %s surface", what]);
        return nil;
    }
    return buffer;
}

M1Overlap *overlap_create(id<MTLDevice> device, id<MTLLibrary> library, M1MoE *moe,
                          const moe_resident_views *views, IOSurfaceRef ane_input,
                          IOSurfaceRef ane_output, NSUInteger row_bytes, NSError **error) {
    if (error) *error = nil;
    if (!device || !library || !moe || !views || !ane_input || !ane_output || row_bytes % 64 || !row_bytes) {
        if (error) *error = fail(@"invalid overlap arguments");
        return nil;
    }
    M1Overlap *o = [M1Overlap new];
    o->moe = moe;
    o->shape = moe_get_shape(moe);
    o->views = *views;
    o->row_bytes = row_bytes;
    o->pitch = row_bytes / sizeof(uint16_t);
    NSUInteger need = (NSUInteger)o->shape.hidden * row_bytes;
    if (!(o->ane_in = alias(device, ane_input, need, "input", error)) ||
        !(o->ane_out = alias(device, ane_output, need, "output", error))) return nil;
    if (!(o->router_project = pipeline(device, library, @"moe_router_project", error)) ||
        !(o->router_topk = pipeline(device, library, @"moe_router_topk", error)) ||
        !(o->gate_up = pipeline(device, library, @"moe_gate_up", error)) ||
        !(o->down = pipeline(device, library, @"moe_down", error)) ||
        !(o->produce = pipeline(device, library, @"overlap_produce", error)) ||
        !(o->combine = pipeline(device, library, @"overlap_combine", error))) return nil;
    o->simd_threads = [device supportsFamily:MTLGPUFamilyApple9] ? 128 : 64;
    if (o->router_project.threadExecutionWidth != 32 || o->gate_up.threadExecutionWidth != 32 ||
        o->down.threadExecutionWidth != 32 || o->router_topk.threadExecutionWidth != 32 ||
        o->router_project.maxTotalThreadsPerThreadgroup < o->simd_threads ||
        o->gate_up.maxTotalThreadsPerThreadgroup < o->simd_threads ||
        o->down.maxTotalThreadsPerThreadgroup < o->simd_threads ||
        o->produce.maxTotalThreadsPerThreadgroup < 256 || o->combine.maxTotalThreadsPerThreadgroup < 256) {
        if (error) *error = fail(@"overlap requires SIMD32 and the Apple-family threadgroup geometry");
        return nil;
    }
    o->event = [device newSharedEvent];
    if (!o->event) {
        if (error) *error = fail(@"MTLSharedEvent unavailable");
        return nil;
    }
    return o;
}

static BOOL contains(NSUInteger length, NSUInteger offset, NSUInteger bytes) {
    return offset <= length && bytes <= length - offset;
}

// Mirrors check_buffers() of moe.m plus the ANE surface bounds.
static BOOL check(M1Overlap *o, id<MTLComputeCommandEncoder> encoder, const moe_buffers *b, q4_u32 tokens,
                  moe_workspace *w, BOOL output) {
    if (!o || !b || !encoder || !tokens || !moe_workspace_layout(o->moe, tokens, w) || !b->input || !b->workspace ||
        b->input_offset % 16 || b->workspace_offset % 256 || !contains(b->workspace.length, b->workspace_offset, w->bytes) ||
        (NSUInteger)tokens * sizeof(uint16_t) > o->row_bytes) return NO;
    NSUInteger bytes = (NSUInteger)tokens * o->shape.hidden * sizeof(float);
    return contains(b->input.length, b->input_offset, bytes) &&
           (!output || (b->output && b->output_offset % sizeof(float) == 0 &&
                        contains(b->output.length, b->output_offset, bytes)));
}

#define WORK(arg, member) [e setBuffer:b->workspace offset:b->workspace_offset + w.member atIndex:arg]
#define BUFFER(arg, buf) [e setBuffer:(buf) offset:0 atIndex:arg]
#define BYTES(arg, value) [e setBytes:&(value) length:sizeof(value) atIndex:arg]

static void rows(M1Overlap *o, id<MTLComputeCommandEncoder> e, NSUInteger n, q4_u32 tokens, NSUInteger slots) {
    NSUInteger simds = o->simd_threads / 32;
    [e dispatchThreadgroups:MTLSizeMake((n + simds - 1) / simds, tokens, slots)
        threadsPerThreadgroup:MTLSizeMake(o->simd_threads, 1, 1)];
}

static overlap_params params(M1Overlap *o, q4_u32 tokens) {
    return (overlap_params){o->shape.hidden, tokens, (q4_u32)o->pitch, 0};
}

BOOL overlap_encode_produce(M1Overlap *o, id<MTLComputeCommandEncoder> e, const moe_buffers *b, q4_u32 tokens) {
    moe_workspace w;
    if (!check(o, e, b, tokens, &w, NO)) return NO;
    overlap_params p = params(o, tokens);
    [e setComputePipelineState:o->produce];
    [e setBuffer:b->input offset:b->input_offset atIndex:0];
    BUFFER(1, o->ane_in);
    BYTES(2, p);
    [e dispatchThreadgroups:MTLSizeMake((o->shape.hidden + 31) / 32, (tokens + 31) / 32, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return YES;
}

BOOL overlap_encode_routed(M1Overlap *o, id<MTLComputeCommandEncoder> e, id<MTLBuffer> resident,
                           id<MTLBuffer> slab, id<MTLBuffer> experts, const moe_buffers *b, q4_u32 tokens) {
    moe_workspace w;
    if (!check(o, e, b, tokens, &w, NO) || !slab || !resident || resident.length == 0 ||
        experts.length < o->shape.experts * sizeof(moe_expert_view)) return NO;
    // Router: `experts` rows only -- the extra row of moe.m's dispatch is the shared-expert logit.
    [e setComputePipelineState:o->router_project];
    BUFFER(0, resident);
    [e setBuffer:b->input offset:b->input_offset atIndex:1];
    WORK(2, logits);
    WORK(3, shared_logit);
    BYTES(4, o->views);
    WORK(5, shared_gate);
    rows(o, e, o->shape.experts, tokens, 1);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:o->router_topk];
    WORK(0, logits);
    WORK(1, topk);
    BYTES(2, o->shape.experts);
    [e dispatchThreadgroups:MTLSizeMake(tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    BUFFER(0, resident);
    BUFFER(1, slab);
    BUFFER(2, experts);
    WORK(3, topk);
    // Depth Q4_ROUTER_K (8) slots: routed experts 0..7; the shared slot is depth 8 and is never dispatched.
    [e setComputePipelineState:o->gate_up];
    [e setBuffer:b->input offset:b->input_offset atIndex:4];
    WORK(5, activated);
    BYTES(6, o->views);
    BYTES(7, o->shape);
#if M1MOE_MOE_PAIR_GATE_UP
    rows(o, e, o->shape.intermediate / 2, tokens, Q4_ROUTER_K);
#else
    rows(o, e, o->shape.intermediate, tokens, Q4_ROUTER_K);
#endif
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:o->down];
    WORK(4, activated);
    WORK(5, down);
    WORK(6, shared);
    BYTES(7, o->views.shared_down);
    BYTES(8, o->shape);
    WORK(9, missing);
#if M1MOE_MOE_PAIR_DOWN
    rows(o, e, o->shape.hidden / 2, tokens, Q4_ROUTER_K);
#else
    rows(o, e, o->shape.hidden, tokens, Q4_ROUTER_K);
#endif
    return YES;
}

BOOL overlap_encode_combine(M1Overlap *o, id<MTLComputeCommandEncoder> e, id<MTLBuffer> experts,
                            const moe_buffers *b, q4_u32 tokens) {
    moe_workspace w;
    if (!check(o, e, b, tokens, &w, YES) || experts.length < o->shape.experts * sizeof(moe_expert_view)) return NO;
    overlap_params p = params(o, tokens);
    [e setComputePipelineState:o->combine];
    WORK(0, topk);
    WORK(1, down);
    BUFFER(2, o->ane_out);
    [e setBuffer:b->workspace offset:b->workspace_offset + w.routed atIndex:3];
    [e setBuffer:b->output offset:b->output_offset atIndex:4];
    BUFFER(5, experts);
    BYTES(6, p);
    [e dispatchThreadgroups:MTLSizeMake((o->shape.hidden + 31) / 32, (tokens + 31) / 32, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return YES;
}
#undef WORK
#undef BUFFER
#undef BYTES

static BOOL wait_done(id<MTLCommandBuffer> cb, dispatch_semaphore_t done, const char *what, NSError **error) {
    if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 20ull * NSEC_PER_SEC)) != 0) {
        if (error) *error = fail([NSString stringWithFormat:@"%s command buffer timed out after 20 s", what]);
        return NO;
    }
    if (cb.status != MTLCommandBufferStatusCompleted) {
        if (error) *error = fail([NSString stringWithFormat:@"%s command buffer failed: %@", what,
                                  cb.error.localizedDescription ?: @"unknown error"]);
        return NO;
    }
    return YES;
}

static uint64_t ns(CFTimeInterval seconds) {
    return (uint64_t)(seconds * 1e9);
}

BOOL overlap_run(M1Overlap *o, id<MTLCommandQueue> queue, id<MTLBuffer> resident, id<MTLBuffer> slab,
                 id<MTLBuffer> experts, const moe_buffers *buffers, q4_u32 tokens, overlap_mode mode,
                 BOOL (^evaluate)(void), overlap_trace *trace, NSError **error) {
    if (error) *error = nil;
    overlap_trace tr;
    memset(&tr, 0, sizeof tr);
    tr.begin_ns = overlap_now_ns();
    id<MTLCommandBuffer> cb[3] = {[queue commandBuffer], [queue commandBuffer], [queue commandBuffer]};
    dispatch_semaphore_t done[3] = {dispatch_semaphore_create(0), dispatch_semaphore_create(0),
                                    dispatch_semaphore_create(0)};
    __block struct { uint64_t ns[3]; } handler = {{0, 0, 0}};
    for (int i = 0; i < 3; ++i) {
        dispatch_semaphore_t sem = done[i];
        int index = i;
        [cb[i] addCompletedHandler:^(__unused id<MTLCommandBuffer> finished) {
            handler.ns[index] = overlap_now_ns();
            dispatch_semaphore_signal(sem);
        }];
    }
    uint64_t value = ++o->event_value;
    [cb[2] encodeWaitForEvent:o->event value:value];
    id<MTLComputeCommandEncoder> e = [cb[0] computeCommandEncoder];
    BOOL ok = overlap_encode_produce(o, e, buffers, tokens);
    [e endEncoding];
    e = [cb[1] computeCommandEncoder];
    ok = ok && overlap_encode_routed(o, e, resident, slab, experts, buffers, tokens);
    [e endEncoding];
    e = [cb[2] computeCommandEncoder];
    ok = ok && overlap_encode_combine(o, e, experts, buffers, tokens);
    [e endEncoding];
    if (!ok) {
        // Release the queue: unsignalled waits would otherwise stall later work; nothing was committed.
        o->event.signaledValue = value;
        if (error) *error = fail(@"overlap encode rejected its buffers");
        return NO;
    }
    tr.encoded_ns = overlap_now_ns();
    NSError *local = nil;
    BOOL good = YES;
    if (mode == OVERLAP_CONCURRENT) {
        for (int i = 0; i < 3; ++i) {
            tr.commit_ns[i] = overlap_now_ns();
            [cb[i] commit];
        }
        good = wait_done(cb[0], done[0], "producer", &local);
        if (good) {
            tr.ane_start_ns = overlap_now_ns();
            tr.ane_ok = evaluate();
            tr.ane_end_ns = overlap_now_ns();
        }
        // Always release CB C so the queue drains even when the producer or the ANE failed.
        tr.signal_ns = overlap_now_ns();
        o->event.signaledValue = value;
        if (good && !tr.ane_ok) {
            local = fail(@"ANE evaluation failed");
            good = NO;
        }
        BOOL routed = wait_done(cb[1], done[1], "routed", good ? &local : NULL);
        BOOL combined = wait_done(cb[2], done[2], "combine", good && routed ? &local : NULL);
        good = good && routed && combined;
        if (!good && !local) local = fail(@"overlapped command buffers failed");
    } else {
        tr.commit_ns[0] = overlap_now_ns();
        [cb[0] commit];
        good = wait_done(cb[0], done[0], "producer", &local);
        if (good) {
            tr.ane_start_ns = overlap_now_ns();
            tr.ane_ok = evaluate();
            tr.ane_end_ns = overlap_now_ns();
            if (!tr.ane_ok) {
                local = fail(@"ANE evaluation failed");
                good = NO;
            }
        }
        tr.signal_ns = overlap_now_ns();
        o->event.signaledValue = value;
        if (good) {
            tr.commit_ns[1] = overlap_now_ns();
            [cb[1] commit];
            tr.commit_ns[2] = overlap_now_ns();
            [cb[2] commit];
            good = wait_done(cb[1], done[1], "routed", &local) && wait_done(cb[2], done[2], "combine", &local);
        } else {
            // Never committed: abandon the encoded work; cb[1]/cb[2] are simply dropped.
        }
    }
    tr.end_ns = overlap_now_ns();
    for (int i = 0; i < 3; ++i) {
        tr.handler_ns[i] = handler.ns[i];
        if (cb[i].status == MTLCommandBufferStatusCompleted) {
            tr.gpu_start_ns[i] = ns(cb[i].GPUStartTime);
            tr.gpu_end_ns[i] = ns(cb[i].GPUEndTime);
        }
    }
    if (trace) *trace = tr;
    if (!good && error) *error = local ?: fail(@"overlap run failed");
    return good;
}
