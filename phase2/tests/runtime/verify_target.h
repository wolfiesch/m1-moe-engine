/* Correctness witness on a single resident model: branch, resolve and compare
 * the next complete logit vector against a fresh chain with no rejected IDs. */
static int verify_target(Q4Decoder *d, const uint32_t *prefix, uint32_t n) {
    enum { width=4 }; const uint32_t tail[width]={11,35,641,12};
    const uint32_t follow=9707, capacity=n+width+1;
    NSError *err=nil; const NSUInteger bytes=(NSUInteger)d.vocabSize*sizeof(float);
    NSMutableData *ref=[NSMutableData dataWithLength:bytes], *actual=[NSMutableData dataWithLength:bytes];
    uint32_t seq[width], spec[width];
    id<MTLBuffer> head=nil; q4_affine_view headView;
    if (![d lmHeadBuffer:&head view:&headView] || headView.rows!=d.vocabSize || !head) return fail(@"No shared native output head");
#define RUN(x) do { if (!(x)) return fail(err.localizedDescription ?: @"Target verification failed"); } while(0)
    RUN([d resetWithCapacity:capacity error:&err]);
    RUN([d append:prefix count:n logits:NULL greedy:NULL error:&err]);
    for (unsigned j=0;j<width;++j) RUN([d append:tail+j count:1 logits:NULL greedy:seq+j error:&err]);
    for (uint32_t keep=0;keep<=width;++keep) {
        RUN([d resetWithCapacity:capacity error:&err]);
        RUN([d append:prefix count:n logits:NULL greedy:NULL error:&err]);
        if (keep) RUN([d append:tail count:keep logits:NULL greedy:NULL error:&err]);
        RUN([d append:&follow count:1 logits:ref.mutableBytes greedy:NULL error:&err]);
        RUN([d resetWithCapacity:capacity error:&err]);
        RUN([d append:prefix count:n logits:NULL greedy:NULL error:&err]);
        RUN([d verifyInputs:tail count:width argmax:spec error:&err]);
        if (memcmp(seq,spec,sizeof seq)) return fail(@"Batched greedy differs from serial target");
        if ([d append:&follow count:1 logits:NULL greedy:NULL error:NULL]) return fail(@"Accepted append inside pending verification");
        RUN([d resolveKeeping:keep error:&err]);
        RUN([d append:&follow count:1 logits:actual.mutableBytes greedy:NULL error:&err]);
        if (memcmp(ref.bytes,actual.bytes,bytes)) return fail([NSString stringWithFormat:@"Next logits after keep=%u differ from clean chain",keep]);
    }
#undef RUN
    printf("{\"target_width\":4,\"keep_tested\":[0,1,2,3,4],\"vocabulary\":%u,\"post_resolve_logits\":\"bitwise equal\",\"greedy_rows\":\"match sequential\"}\n",d.vocabSize);
    return 0;
}
