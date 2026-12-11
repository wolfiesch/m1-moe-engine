#import "dense_experts.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

static BOOL contains(NSUInteger length, NSUInteger offset, NSUInteger bytes) {
    return offset <= length && bytes <= length - offset;
}

static MPSMatrix *matrix(id<MTLBuffer> buffer, NSUInteger offset, NSUInteger rows, NSUInteger cols) {
    return [[MPSMatrix alloc] initWithBuffer:buffer offset:offset descriptor:
        [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols rowBytes:cols * sizeof(float)
                                             dataType:MPSDataTypeFloat32]];
}

@implementation Q4DenseExperts {
    id<MTLDevice> _device;
    id<MTLComputePipelineState> _expand, _gather, _activate;
    /* FP32 [2 * intermediate, hidden] and [hidden, intermediate] per slot. One buffer per slot, so the GPU may expand the
     * next expert's weights while the current expert's products run: encoders overlap only when they share no buffer. */
    id<MTLBuffer> _gateUp[Q4_DENSE_EXPERT_SLOTS], _down[Q4_DENSE_EXPERT_SLOTS];
    id<MTLBuffer> _rows, _products; /* [assignments, hidden] gathered inputs, [assignments, 2 * intermediate] */
    /* Product kernels by token count: @[gate_up, down]. MPS fixes the result shape per kernel object. */
    NSMutableDictionary<NSNumber *, NSArray<MPSMatrixMultiplication *> *> *_kernels;
    moe_shape _shape;
}

- (instancetype)initWithDevice:(id<MTLDevice>)device library:(id<MTLLibrary>)library error:(NSError **)error {
    if (!(self = [super init])) return nil;
    _device = device;
    __strong id<MTLComputePipelineState> *states[] = {&_expand, &_gather, &_activate};
    NSArray<NSString *> *names = @[@"moe_stream_split_expand", @"moe_stream_gather", @"moe_stream_activate"];
    for (NSUInteger i = 0; i < names.count; ++i) {
        id<MTLFunction> fn = [library newFunctionWithName:names[i]];
        if (!fn) {
            if (error) *error = [NSError errorWithDomain:@"M1MoE" code:1 userInfo:@{
                NSLocalizedDescriptionKey: [@"Missing Metal function: " stringByAppendingString:names[i]]}];
            return nil;
        }
        *states[i] = [device newComputePipelineStateWithFunction:fn error:error];
        if (!*states[i]) return nil;
    }
    _kernels = [NSMutableDictionary new];
    return self;
}

- (void)releaseBuffers {
    for (NSUInteger i = 0; i < Q4_DENSE_EXPERT_SLOTS; ++i) _gateUp[i] = _down[i] = nil;
    _rows = _products = nil;
}

- (BOOL)reserve:(moe_shape)s assignments:(NSUInteger)assignments {
    if (memcmp(&s, &_shape, sizeof s)) {
        [self releaseBuffers];
        [_kernels removeAllObjects];
        _shape = s;
    }
    const NSUInteger gateUpBytes = 2 * (NSUInteger)s.hidden * s.intermediate * sizeof(float);
    const NSUInteger downBytes = (NSUInteger)s.hidden * s.intermediate * sizeof(float);
    BOOL ok = YES;
    for (NSUInteger i = 0; i < Q4_DENSE_EXPERT_SLOTS; ++i) {
        if (!_gateUp[i]) _gateUp[i] = [_device newBufferWithLength:gateUpBytes options:MTLResourceStorageModePrivate];
        if (!_down[i]) _down[i] = [_device newBufferWithLength:downBytes options:MTLResourceStorageModePrivate];
        ok = ok && _gateUp[i] && _down[i];
    }
    const NSUInteger rows = assignments * s.hidden * sizeof(float), products = assignments * 2 * s.intermediate * sizeof(float);
    if (_rows.length < rows) { _rows = nil; _rows = [_device newBufferWithLength:rows options:MTLResourceStorageModePrivate]; }
    if (_products.length < products) { _products = nil; _products = [_device newBufferWithLength:products options:MTLResourceStorageModePrivate]; }
    return ok && _rows && _products;
}

/* Expands one expert's packed weights into its slot's FP32 matrices. */
- (BOOL)encodeExpansion:(NSUInteger)slot expert:(q4_u32)expert split:(const moe_split_buffers *)split
                 shape:(moe_shape)s commandBuffer:(id<MTLCommandBuffer>)cb {
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!e) return NO;
    const q4_u32 whole = split->whole_expert_lru;
    [e setComputePipelineState:_expand];
    [e setBuffer:split->high offset:split->high_offset atIndex:0];
    [e setBuffer:split->low offset:0 atIndex:1];
    [e setBuffer:split->ready offset:split->ready_offset atIndex:2];
    [e setBytes:split->geometry length:sizeof(*split->geometry) atIndex:4];
    [e setBytes:&whole length:sizeof(whole) atIndex:5];
    const MTLSize expandGroup = MTLSizeMake(_expand.threadExecutionWidth, 1, 1);
    moe_stream_expand_args args = {expert, 0};
    [e setBuffer:_gateUp[slot] offset:0 atIndex:3];
    [e setBytes:&args length:sizeof(args) atIndex:6];
    [e dispatchThreads:MTLSizeMake(s.hidden / 8, 2 * s.intermediate, 1) threadsPerThreadgroup:expandGroup];
    args.down = 1;
    [e setBuffer:_down[slot] offset:0 atIndex:3];
    [e setBytes:&args length:sizeof(args) atIndex:6];
    [e dispatchThreads:MTLSizeMake(s.intermediate / 8, s.hidden, 1) threadsPerThreadgroup:expandGroup];
    [e endEncoding];
    return YES;
}

- (BOOL)encodeRanges:(const moe_batch_tile *)ranges count:(NSUInteger)count
                 moe:(M1MoE *)moe split:(const moe_split_buffers *)split
               input:(id<MTLBuffer>)input inputOffset:(NSUInteger)inputOffset
               batch:(const moe_stream_batch *)b commandBuffer:(id<MTLCommandBuffer>)cb {
    if (!ranges || !count || count > Q4_DENSE_EXPERT_SLOTS || !cb || !input || !b || !b->assignments ||
        !b->macro_tokens || !b->assign_tok || !b->activated || !b->down || !moe_stream_split_valid(moe, split))
        return NO;
    const moe_shape s = moe_get_shape(moe);
    const NSUInteger hidden = s.hidden, inter = s.intermediate, F = sizeof(float);
    if (hidden % 8 || inter % 8 || inputOffset % 16 ||
        !contains(input.length, inputOffset, (NSUInteger)b->macro_tokens * hidden * F) ||
        !contains(b->assign_tok.length, b->assign_tok_offset, (NSUInteger)b->assignments * sizeof(q4_u32)) ||
        b->activated.length < (NSUInteger)b->assignments * inter * F ||
        b->down.length < (NSUInteger)b->assignments * hidden * F)
        return NO;
    for (NSUInteger i = 0; i < count; ++i) {
        if (ranges[i].expert >= s.experts || !ranges[i].count || ranges[i].first > b->assignments ||
            ranges[i].count > b->assignments - ranges[i].first)
            return NO;
    }
    if (![self reserve:s assignments:b->assignments]) return NO;

    /* Expand the first expert, then gather every expert's input rows; nothing else is ready to overlap the first expansion. */
    if (![self encodeExpansion:0 expert:ranges[0].expert split:split shape:s commandBuffer:cb]) return NO;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!e) return NO;
    const q4_u32 quads = (q4_u32)(hidden / 4);
    [e setComputePipelineState:_gather];
    [e setBuffer:input offset:inputOffset atIndex:1];
    [e setBytes:&quads length:sizeof(quads) atIndex:3];
    for (NSUInteger i = 0; i < count; ++i) {
        const NSUInteger first = ranges[i].first;
        [e setBuffer:b->assign_tok offset:b->assign_tok_offset + first * sizeof(q4_u32) atIndex:0];
        [e setBuffer:_rows offset:first * hidden * F atIndex:2];
        [e dispatchThreads:MTLSizeMake(quads, ranges[i].count, 1)
     threadsPerThreadgroup:MTLSizeMake(_gather.threadExecutionWidth, 1, 1)];
    }
    [e endEncoding];

    /* Expert i's products run while expert i + 1 expands: they touch disjoint buffers, so the GPU overlaps them. */
    const q4_u32 intermediate = s.intermediate;
    for (NSUInteger i = 0; i < count; ++i) {
        if (i + 1 < count &&
            ![self encodeExpansion:i + 1 expert:ranges[i + 1].expert split:split shape:s commandBuffer:cb]) return NO;
        const NSUInteger first = ranges[i].first, n = ranges[i].count;
        NSArray<MPSMatrixMultiplication *> *products = _kernels[@(n)];
        if (!products) {
            products = @[
                [[MPSMatrixMultiplication alloc] initWithDevice:_device transposeLeft:NO transposeRight:YES
                    resultRows:n resultColumns:2 * inter interiorColumns:hidden alpha:1 beta:0],
                [[MPSMatrixMultiplication alloc] initWithDevice:_device transposeLeft:NO transposeRight:YES
                    resultRows:n resultColumns:hidden interiorColumns:inter alpha:1 beta:0],
            ];
            _kernels[@(n)] = products;
        }
        [products[0] encodeToCommandBuffer:cb leftMatrix:matrix(_rows, first * hidden * F, n, hidden)
                               rightMatrix:matrix(_gateUp[i], 0, 2 * inter, hidden)
                              resultMatrix:matrix(_products, first * 2 * inter * F, n, 2 * inter)];
        e = [cb computeCommandEncoder];
        if (!e) return NO;
        [e setComputePipelineState:_activate];
        [e setBytes:&intermediate length:sizeof(intermediate) atIndex:2];
        [e setBuffer:_products offset:first * 2 * inter * F atIndex:0];
        [e setBuffer:b->activated offset:first * inter * F atIndex:1];
        [e dispatchThreads:MTLSizeMake(inter, n, 1) threadsPerThreadgroup:MTLSizeMake(_activate.threadExecutionWidth, 1, 1)];
        [e endEncoding];
        [products[1] encodeToCommandBuffer:cb leftMatrix:matrix(b->activated, first * inter * F, n, inter)
                               rightMatrix:matrix(_down[i], 0, hidden, inter)
                              resultMatrix:matrix(b->down, first * hidden * F, n, hidden)];
    }
    return YES;
}
@end
