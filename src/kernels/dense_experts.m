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
    id<MTLBuffer> _gateUp, _down;   /* FP32 [2 * intermediate, hidden] and [hidden, intermediate] per slot */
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
    _gateUp = _down = _rows = _products = nil;
}

- (BOOL)reserve:(moe_shape)s assignments:(NSUInteger)assignments {
    if (memcmp(&s, &_shape, sizeof s)) {
        _gateUp = _down = _rows = _products = nil;
        [_kernels removeAllObjects];
        _shape = s;
    }
    const NSUInteger weights = (NSUInteger)s.hidden * s.intermediate * sizeof(float) * Q4_DENSE_EXPERT_SLOTS;
    if (!_gateUp) _gateUp = [_device newBufferWithLength:2 * weights options:MTLResourceStorageModePrivate];
    if (!_down) _down = [_device newBufferWithLength:weights options:MTLResourceStorageModePrivate];
    const NSUInteger rows = assignments * s.hidden * sizeof(float), products = assignments * 2 * s.intermediate * sizeof(float);
    if (_rows.length < rows) { _rows = nil; _rows = [_device newBufferWithLength:rows options:MTLResourceStorageModePrivate]; }
    if (_products.length < products) { _products = nil; _products = [_device newBufferWithLength:products options:MTLResourceStorageModePrivate]; }
    return _gateUp && _down && _rows && _products;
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
    const NSUInteger gateUpBytes = 2 * inter * hidden * F, downBytes = hidden * inter * F;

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
    for (NSUInteger i = 0; i < count; ++i) {
        moe_stream_expand_args args = {ranges[i].expert, 0};
        [e setBuffer:_gateUp offset:i * gateUpBytes atIndex:3];
        [e setBytes:&args length:sizeof(args) atIndex:6];
        [e dispatchThreads:MTLSizeMake(hidden / 8, 2 * inter, 1) threadsPerThreadgroup:expandGroup];
        args.down = 1;
        [e setBuffer:_down offset:i * downBytes atIndex:3];
        [e setBytes:&args length:sizeof(args) atIndex:6];
        [e dispatchThreads:MTLSizeMake(inter / 8, hidden, 1) threadsPerThreadgroup:expandGroup];
    }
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

    NSArray<MPSMatrixMultiplication *> *products[Q4_DENSE_EXPERT_SLOTS];
    for (NSUInteger i = 0; i < count; ++i) {
        const NSUInteger first = ranges[i].first, n = ranges[i].count;
        products[i] = _kernels[@(n)];
        if (!products[i]) {
            products[i] = @[
                [[MPSMatrixMultiplication alloc] initWithDevice:_device transposeLeft:NO transposeRight:YES
                    resultRows:n resultColumns:2 * inter interiorColumns:hidden alpha:1 beta:0],
                [[MPSMatrixMultiplication alloc] initWithDevice:_device transposeLeft:NO transposeRight:YES
                    resultRows:n resultColumns:hidden interiorColumns:inter alpha:1 beta:0],
            ];
            _kernels[@(n)] = products[i];
        }
        [products[i][0] encodeToCommandBuffer:cb leftMatrix:matrix(_rows, first * hidden * F, n, hidden)
                                  rightMatrix:matrix(_gateUp, i * gateUpBytes, 2 * inter, hidden)
                                 resultMatrix:matrix(_products, first * 2 * inter * F, n, 2 * inter)];
    }

    e = [cb computeCommandEncoder];
    if (!e) return NO;
    const q4_u32 intermediate = s.intermediate;
    [e setComputePipelineState:_activate];
    [e setBytes:&intermediate length:sizeof(intermediate) atIndex:2];
    for (NSUInteger i = 0; i < count; ++i) {
        const NSUInteger first = ranges[i].first;
        [e setBuffer:_products offset:first * 2 * inter * F atIndex:0];
        [e setBuffer:b->activated offset:first * inter * F atIndex:1];
        [e dispatchThreads:MTLSizeMake(inter, ranges[i].count, 1)
     threadsPerThreadgroup:MTLSizeMake(_activate.threadExecutionWidth, 1, 1)];
    }
    [e endEncoding];

    for (NSUInteger i = 0; i < count; ++i) {
        const NSUInteger first = ranges[i].first, n = ranges[i].count;
        [products[i][1] encodeToCommandBuffer:cb leftMatrix:matrix(b->activated, first * inter * F, n, inter)
                                  rightMatrix:matrix(_down, i * downBytes, hidden, inter)
                                 resultMatrix:matrix(b->down, first * hidden * F, n, hidden)];
    }
    return YES;
}
@end
