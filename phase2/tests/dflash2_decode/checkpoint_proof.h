/* Proof-only adapter: request the same last-row greedy head output plus its
 * logits and the complete committed low-plane LRU. Never use for timing. */
@interface Q4CheckpointDecoder : Q4Decoder
@property(nonatomic, copy) NSString *checkpointDirectory;
@property(nonatomic) NSUInteger checkpointTurn;
@property(nonatomic, readonly) NSArray<NSDictionary *> *checkpointRows;
@end

@implementation Q4CheckpointDecoder {
    uint32_t _position, _prefillEnd;
    NSMutableArray<NSDictionary *> *_rows;
    NSMutableData *_logits, *_lowKeys;
}
- (NSArray<NSDictionary *> *)checkpointRows { return _rows; }
- (BOOL)resetWithCapacity:(uint32_t)capacity error:(NSError **)error {
    if (![super resetWithCapacity:capacity error:error]) return NO;
    _position = _prefillEnd = 0;
    _rows = [NSMutableArray array];
    return YES;
}
- (BOOL)append:(const uint32_t *)ids count:(uint32_t)n logits:(float *)logits
        greedy:(uint32_t *)greedy error:(NSError **)error {
    const uint32_t end = _position + n;
    const uint32_t decode = _prefillEnd ? end - _prefillEnd : 0;
    const BOOL capture = greedy && (decode <= 16 || decode % 32 == 0);
    if (capture && !_logits) {
        q4_decoder_memory m;
        [self getMemoryFootprint:&m];
        _logits = [NSMutableData dataWithLength:(NSUInteger)self.vocabSize*sizeof(float)];
        _lowKeys = [NSMutableData dataWithLength:(NSUInteger)m.split_slot_capacity*sizeof(uint32_t)];
    }
    float *destination = capture && !logits ? _logits.mutableBytes : logits;
    if (![super append:ids count:n logits:destination greedy:greedy error:error]) return NO;
    _position = end;
    if (!_prefillEnd && greedy) _prefillEnd = end;
    if (!capture) return YES;
    size_t nKeys;
    if (![self copyCommittedLowLRU:_lowKeys.mutableBytes capacity:_lowKeys.length/sizeof(uint32_t) count:&nKeys error:error]) return NO;
    NSString *stem = [NSString stringWithFormat:@"turn-%lu-row-%u", (unsigned long)self.checkpointTurn, decode];
    NSString *logitName = [stem stringByAppendingString:@".f32le"];
    NSString *lruName = [stem stringByAppendingString:@".lru.u32le"];
    NSData *logitBytes = logits ? [NSData dataWithBytesNoCopy:logits length:_logits.length freeWhenDone:NO] : _logits;
    NSData *lruBytes = [NSData dataWithBytesNoCopy:_lowKeys.mutableBytes length:nKeys*sizeof(uint32_t) freeWhenDone:NO];
    if (![logitBytes writeToFile:[self.checkpointDirectory stringByAppendingPathComponent:logitName]
                        options:NSDataWritingWithoutOverwriting error:error] ||
        ![lruBytes writeToFile:[self.checkpointDirectory stringByAppendingPathComponent:lruName]
                      options:NSDataWritingWithoutOverwriting error:error]) return NO;
    q4_decoder_profile p;
    [self getStepProfile:&p];
    [_rows addObject:@{@"consumed":@(end), @"decode":@(decode), @"next_id":@(*greedy), @"vocab":@(self.vocabSize),
                       @"logits":logitName, @"low_lru":lruName, @"low_keys":@(nKeys),
                       @"exact_pread_bytes":@(p.exact_pread_bytes)}];
    return YES;
}
@end
