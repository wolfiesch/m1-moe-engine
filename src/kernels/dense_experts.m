#import "dense_experts.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

/* Both matrices of every product are FP16: the expanded expert weights (right) and the gathered input rows or the
 * activations (left). The products' results and everything after them stay FP32. */
#define OPERAND_TYPE MPSDataTypeFloat16
enum { OperandBytes = sizeof(uint16_t), WeightSets = 2 };
static const uint32_t NoOverflow = 0xffffffffu;

static BOOL contains(NSUInteger length, NSUInteger offset, NSUInteger bytes) {
    return offset <= length && bytes <= length - offset;
}

/* `count` matrices of rows x cols, `stride` bytes apart. */
static MPSMatrix *matrices(id<MTLBuffer> buffer, NSUInteger offset, NSUInteger rows, NSUInteger cols, MPSDataType type,
                           NSUInteger count, NSUInteger stride) {
    const NSUInteger element = (type & 0xffff) / 8;
    return [[MPSMatrix alloc] initWithBuffer:buffer offset:offset descriptor:
        [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols matrices:count rowBytes:cols * element
                                          matrixBytes:stride dataType:type]];
}

NSUInteger q4_dense_layout(q4_dense_piece *pieces, NSUInteger count, q4_dense_piece *encode) {
    /* Small pieces by size, then runs of sizes within a quarter of the run's smallest. */
    NSUInteger small[Q4_DENSE_BATCH_PIECES], smalls = 0, placed = 0, rows = 0;
    BOOL taken[Q4_DENSE_BATCH_PIECES] = {NO};
    for (NSUInteger i = 0; i < count; ++i) {
        if (pieces[i].count >= Q4_DENSE_BATCH_MAX_ROWS) continue;
        NSUInteger at = smalls++;
        while (at && pieces[small[at - 1]].count > pieces[i].count) { small[at] = small[at - 1]; --at; }
        small[at] = i;
    }
    for (NSUInteger begin = 0, end; begin < smalls; begin = end) {
        end = begin + 1;
        const q4_u32 least = pieces[small[begin]].count;
        while (end < smalls && end - begin < Q4_DENSE_GROUP_MAX && 4 * (NSUInteger)pieces[small[end]].count <= 5 * (NSUInteger)least) ++end;
        if (end - begin < 2) continue;
        const q4_u32 padded = pieces[small[end - 1]].count;
        for (NSUInteger m = begin; m < end; ++m) {
            q4_dense_piece *p = &pieces[small[m]];
            p->first = (q4_u32)rows;
            p->rows = padded;
            rows += padded;
            taken[small[m]] = YES;
            encode[placed++] = *p;
        }
    }
    for (NSUInteger i = 0; i < count; ++i) {
        if (taken[i]) continue;
        pieces[i].first = (q4_u32)rows;
        pieces[i].rows = pieces[i].count;
        rows += pieces[i].count;
        encode[placed++] = pieces[i];
    }
    return rows;
}

@implementation Q4DenseExperts {
    id<MTLDevice> _device;
    id<MTLComputePipelineState> _expand, _gather, _activate;
    /* FP16 weights of Q4_DENSE_GROUP_MAX experts per set, one buffer for all gate/up planes ([2 * intermediate,
     * hidden] each) and one for the down planes ([hidden, intermediate]), so a group's slots are the matrices of
     * one batched product. Groups alternate sets and a set is a buffer of its own: the GPU may expand the next
     * group's weights while the current group's products run, since encoders overlap only when they share no buffer. */
    id<MTLBuffer> _gateUp[WeightSets], _down[WeightSets];
    id<MTLBuffer> _rows, _products; /* FP16 [assignments, hidden] gathered inputs, FP32 [assignments, 2 * intermediate] */
    id<MTLBuffer> _overflow; /* shared uint: lowest layer that rounded a value outside the FP16 range, else NoOverflow */
    /* Product kernels by rows and matrices per product: @[gate_up, down]. MPS fixes the result shape per kernel object. */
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
    for (NSUInteger i = 0; i < WeightSets; ++i) _gateUp[i] = _down[i] = nil;
    _rows = _products = _overflow = nil;
}

- (BOOL)reserve:(moe_shape)s assignments:(NSUInteger)assignments {
    if (memcmp(&s, &_shape, sizeof s)) {
        [self releaseBuffers];
        [_kernels removeAllObjects];
        _shape = s;
    }
    const NSUInteger gateUpBytes = Q4_DENSE_GROUP_MAX * 2 * (NSUInteger)s.hidden * s.intermediate * OperandBytes;
    const NSUInteger downBytes = Q4_DENSE_GROUP_MAX * (NSUInteger)s.hidden * s.intermediate * OperandBytes;
    BOOL ok = YES;
    for (NSUInteger i = 0; i < WeightSets; ++i) {
        if (!_gateUp[i]) _gateUp[i] = [_device newBufferWithLength:gateUpBytes options:MTLResourceStorageModePrivate];
        if (!_down[i]) _down[i] = [_device newBufferWithLength:downBytes options:MTLResourceStorageModePrivate];
        ok = ok && _gateUp[i] && _down[i];
    }
    const NSUInteger rows = assignments * s.hidden * OperandBytes, products = assignments * 2 * s.intermediate * sizeof(float);
    if (_rows.length < rows) { _rows = nil; _rows = [_device newBufferWithLength:rows options:MTLResourceStorageModePrivate]; }
    if (_products.length < products) { _products = nil; _products = [_device newBufferWithLength:products options:MTLResourceStorageModePrivate]; }
    if (!_overflow) {
        _overflow = [_device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (_overflow) *(uint32_t *)_overflow.contents = NoOverflow;
    }
    return ok && _rows && _products && _overflow;
}

/* Expands the packed weights of pieces [begin, end), one group, into the slots of weight set `set`. */
- (BOOL)encodeExpansion:(const q4_dense_piece *)pieces begin:(NSUInteger)begin end:(NSUInteger)end set:(NSUInteger)set
                  split:(const moe_split_buffers *)split shape:(moe_shape)s commandBuffer:(id<MTLCommandBuffer>)cb {
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!e) return NO;
    const q4_u32 whole = split->whole_expert_lru;
    const NSUInteger gateUpSlot = 2 * (NSUInteger)s.hidden * s.intermediate * OperandBytes;
    const NSUInteger downSlot = (NSUInteger)s.hidden * s.intermediate * OperandBytes;
    [e setComputePipelineState:_expand];
    [e setBuffer:split->high offset:split->high_offset atIndex:0];
    [e setBuffer:split->low offset:0 atIndex:1];
    [e setBuffer:split->ready offset:split->ready_offset atIndex:2];
    [e setBytes:split->geometry length:sizeof(*split->geometry) atIndex:4];
    [e setBytes:&whole length:sizeof(whole) atIndex:5];
    const MTLSize expandGroup = MTLSizeMake(_expand.threadExecutionWidth, 1, 1);
    const NSUInteger gateUpWords = s.hidden / 8, downWords = s.intermediate / 8;
    for (NSUInteger i = begin; i < end; ++i) {
        const NSUInteger slot = i - begin;
        moe_stream_expand_args args = {pieces[i].expert, 0};
        [e setBuffer:_gateUp[set] offset:slot * gateUpSlot atIndex:3];
        [e setBytes:&args length:sizeof(args) atIndex:6];
        [e dispatchThreads:MTLSizeMake(gateUpWords, 2 * s.intermediate, 1) threadsPerThreadgroup:expandGroup];
        args.down = 1;
        [e setBuffer:_down[set] offset:slot * downSlot atIndex:3];
        [e setBytes:&args length:sizeof(args) atIndex:6];
        [e dispatchThreads:MTLSizeMake(downWords, s.hidden, 1) threadsPerThreadgroup:expandGroup];
    }
    [e endEncoding];
    return YES;
}

- (BOOL)encodeRanges:(const q4_dense_piece *)pieces count:(NSUInteger)count
                 moe:(M1MoE *)moe split:(const moe_split_buffers *)split
               input:(id<MTLBuffer>)input inputOffset:(NSUInteger)inputOffset
               batch:(const moe_stream_batch *)b layer:(q4_u32)layer commandBuffer:(id<MTLCommandBuffer>)cb {
    if (!pieces || !count || count > Q4_DENSE_BATCH_PIECES || !cb || !input || !b || !b->assignments ||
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
        if (pieces[i].expert >= s.experts || !pieces[i].count || pieces[i].count > pieces[i].rows ||
            pieces[i].first > b->assignments || pieces[i].rows > b->assignments - pieces[i].first)
            return NO;
    }
    if (![self reserve:s assignments:b->assignments]) return NO;

    /* Groups: runs of pieces with the same row count that follow one another in the batch. */
    NSUInteger groupEnd[Q4_DENSE_BATCH_PIECES], groups = 0;
    for (NSUInteger i = 0; i < count;) {
        NSUInteger j = i + 1;
        while (j < count && j - i < Q4_DENSE_GROUP_MAX && pieces[j].rows == pieces[i].rows &&
               pieces[j].first == pieces[j - 1].first + pieces[j - 1].rows) ++j;
        groupEnd[groups++] = j;
        i = j;
    }

    /* Expand the first group, then gather every piece's input rows; nothing else is ready to overlap the first expansion. */
    if (![self encodeExpansion:pieces begin:0 end:groupEnd[0] set:0 split:split shape:s commandBuffer:cb]) return NO;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!e) return NO;
    const q4_u32 quads = (q4_u32)(hidden / 4);
    [e setComputePipelineState:_gather];
    [e setBuffer:input offset:inputOffset atIndex:1];
    [e setBytes:&quads length:sizeof(quads) atIndex:3];
    [e setBuffer:_overflow offset:0 atIndex:4];
    [e setBytes:&layer length:sizeof(layer) atIndex:5];
    for (NSUInteger i = 0; i < count;) {
        NSUInteger j = i + 1, rows = pieces[i].rows;
        while (j < count && pieces[j].first == pieces[j - 1].first + pieces[j - 1].rows) rows += pieces[j++].rows;
        const NSUInteger first = pieces[i].first;
        [e setBuffer:b->assign_tok offset:b->assign_tok_offset + first * sizeof(q4_u32) atIndex:0];
        [e setBuffer:_rows offset:first * hidden * OperandBytes atIndex:2];
        [e dispatchThreads:MTLSizeMake(quads, rows, 1) threadsPerThreadgroup:MTLSizeMake(_gather.threadExecutionWidth, 1, 1)];
        i = j;
    }
    [e endEncoding];

    /* Group g's products run while group g + 1 expands: they touch disjoint buffers, so the GPU overlaps them. */
    const q4_u32 intermediate = s.intermediate;
    const NSUInteger gateUpSlot = 2 * hidden * inter * OperandBytes, downSlot = hidden * inter * OperandBytes;
    for (NSUInteger g = 0, begin = 0; g < groups; begin = groupEnd[g++]) {
        const NSUInteger set = g % WeightSets, k = groupEnd[g] - begin;
        if (g + 1 < groups &&
            ![self encodeExpansion:pieces begin:groupEnd[g] end:groupEnd[g + 1] set:(g + 1) % WeightSets split:split
                             shape:s commandBuffer:cb]) return NO;
        const NSUInteger first = pieces[begin].first, n = pieces[begin].rows;
        NSArray<MPSMatrixMultiplication *> *products = _kernels[@(n * Q4_DENSE_GROUP_MAX + k)];
        if (!products) {
            MPSMatrixMultiplication *gateUp = [[MPSMatrixMultiplication alloc] initWithDevice:_device transposeLeft:NO
                transposeRight:YES resultRows:n resultColumns:2 * inter interiorColumns:hidden alpha:1 beta:0];
            MPSMatrixMultiplication *down = [[MPSMatrixMultiplication alloc] initWithDevice:_device transposeLeft:NO
                transposeRight:YES resultRows:n resultColumns:hidden interiorColumns:inter alpha:1 beta:0];
            gateUp.batchStart = down.batchStart = 0;
            gateUp.batchSize = down.batchSize = k;
            products = @[gateUp, down];
            _kernels[@(n * Q4_DENSE_GROUP_MAX + k)] = products;
        }
        [products[0] encodeToCommandBuffer:cb
            leftMatrix:matrices(_rows, first * hidden * OperandBytes, n, hidden, OPERAND_TYPE, k, n * hidden * OperandBytes)
            rightMatrix:matrices(_gateUp[set], 0, 2 * inter, hidden, OPERAND_TYPE, k, gateUpSlot)
            resultMatrix:matrices(_products, first * 2 * inter * F, n, 2 * inter, MPSDataTypeFloat32, k, n * 2 * inter * F)];
        /* The activation writes FP16 rows, packed from the group's FP32 row offset in batch->activated; they fit
         * in the group's FP32 span, so no tile's rows are touched. */
        e = [cb computeCommandEncoder];
        if (!e) return NO;
        [e setComputePipelineState:_activate];
        [e setBytes:&intermediate length:sizeof(intermediate) atIndex:2];
        [e setBuffer:_overflow offset:0 atIndex:3];
        [e setBytes:&layer length:sizeof(layer) atIndex:4];
        [e setBuffer:_products offset:first * 2 * inter * F atIndex:0];
        [e setBuffer:b->activated offset:first * inter * F atIndex:1];
        [e dispatchThreads:MTLSizeMake(inter, k * n, 1) threadsPerThreadgroup:MTLSizeMake(_activate.threadExecutionWidth, 1, 1)];
        [e endEncoding];
        [products[1] encodeToCommandBuffer:cb
            leftMatrix:matrices(b->activated, first * inter * F, n, inter, OPERAND_TYPE, k, n * inter * OperandBytes)
            rightMatrix:matrices(_down[set], 0, hidden, inter, OPERAND_TYPE, k, downSlot)
            resultMatrix:matrices(b->down, first * hidden * F, n, hidden, MPSDataTypeFloat32, k, n * hidden * F)];
    }
    return YES;
}

- (BOOL)overflowedAtLayer:(q4_u32 *)layer {
    const uint32_t lowest = _overflow ? *(const uint32_t *)_overflow.contents : NoOverflow;
    if (lowest == NoOverflow) return NO;
    *layer = lowest;
    return YES;
}
@end
