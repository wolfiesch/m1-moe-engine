#import "layer.h"

static BOOL invalid(NSString *stage, NSError **error) {
    if (error)
        *error = [NSError errorWithDomain:@"m1moe.layer"
                                     code:1
                                 userInfo:@{NSLocalizedDescriptionKey : stage}];
    return NO;
}
static hc_slice base(id<MTLBuffer> b) { return (hc_slice){b, 0}; }
id<MTLComputeCommandEncoder> q4_layer_compute_encoder(id<MTLCommandBuffer> command,
    q4_layer_gpu_range range, BOOL start, BOOL end) {
    if (!range.samples) return command.computeCommandEncoder;
    MTLComputePassDescriptor *pass = [MTLComputePassDescriptor computePassDescriptor];
    MTLComputePassSampleBufferAttachmentDescriptor *sample = pass.sampleBufferAttachments[0];
    sample.sampleBuffer = range.samples;
    sample.startOfEncoderSampleIndex = start ? range.start : MTLCounterDontSample;
    sample.endOfEncoderSampleIndex = end ? range.end : MTLCounterDontSample;
    return [command computeCommandEncoderWithDescriptor:pass];
}
/* A staged pass samples its stage pair only: the range's own start and end
 * slots stay unwritten, and the reader takes them from the outermost stages. */
static id<MTLComputeCommandEncoder> stage_encoder(id<MTLCommandBuffer> command, q4_layer_gpu_range range,
    q4_layer_stage stage, BOOL start, BOOL end) {
    if (!range.stages) return q4_layer_compute_encoder(command, range, start, end);
    range.start = range.stages + 2 * stage;
    range.end = range.start + 1;
    return q4_layer_compute_encoder(command, range, YES, YES);
}

static id<MTLComputeCommandEncoder> encode_attention(id<MTLCommandBuffer> command, const q4_layer_model *m,
    const q4_layer_frame *f, hc_tile tile, q4_u32 first_token, hc_slice input, hc_slice attention_read,
    q4_layer_gpu_range range, NSError **error) {
    if (!command || !m || !f || !m->hc || !m->moe || !!m->delta == !!m->sparse ||
        (m->delta && !m->delta_weights) ||
        (!m->delta && (f->delta_prefix_log || f->delta_prefix_log_offset)) || !input.buffer) {
        invalid(@"Incomplete decoder bindings", error);
        return nil;
    }
    const BOOL singleSparse = m->sparse && q4_sparse_attn_fuses_encoder(m->sparse);
    const BOOL staged = range.stages != 0;
    id<MTLComputeCommandEncoder> e =
        stage_encoder(command, range, Q4_LAYER_STAGE_MIX, YES, !staged && (!m->sparse || singleSparse));
    if (!e) {
        invalid(@"Could not begin attention encoder", error);
        return nil;
    }
    NSString *bad = nil;
    hc_slice residual = input;
    const hc_slice attn_read = attention_read.buffer ? attention_read : base(f->mixed);
    if (m->ple) {
        residual = hc_encode_ple(m->hc, e, tile, m->ple, input, f->ple_io, base(f->ple_work));
        if (!residual.buffer)
            bad = @"PLE fusion";
    }
    if (!bad && !hc_encode_mix(m->hc, e, tile, &m->attn_mix, residual, attn_read, base(f->inject),
                               base(f->hc_work)))
        bad = @"Attention hyper-connection";
    if (!bad && staged && (m->delta || singleSparse)) {
        [e endEncoding];
        e = command.computeCommandEncoder;
        if (!e) {
            invalid(@"Could not begin attention stage encoder", error);
            return nil;
        }
    }
    if (!bad && m->delta) {
        if (![m->delta encode:e
                      weights:m->delta_weights
                        input:attn_read.buffer
                  inputOffset:attn_read.offset
                       output:f->block
                 outputOffset:0
                        state:f->delta_state
                    workspace:f->delta_work
                    prefixLog:f->delta_prefix_log
                 prefixOffset:f->delta_prefix_log_offset
                       tokens:tile.tokens])
            bad = @"DeltaNet";
    } else if (!bad && singleSparse) {
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (!q4_sparse_attn_encode_in_encoder(m->sparse, f->sparse_cache, command, e, first_token, tile.tokens,
                                              attn_read.buffer, attn_read.offset, f->block, 0, nil, 0, error)) {
            [e endEncoding];
            return nil;
        }
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    } else if (!bad) {
        [e endEncoding];
        if (!q4_sparse_attn_encode(m->sparse, f->sparse_cache, command, first_token, tile.tokens, attn_read.buffer, attn_read.offset,
                                   f->block, 0, nil, 0, error))
            return nil;
        e = stage_encoder(command, range, Q4_LAYER_STAGE_RESIDUAL, NO, !staged);
        if (!e) {
            invalid(@"Could not resume sparse attention residual encoder", error);
            return nil;
        }
    }
    if (!bad && staged && (m->delta || singleSparse)) {
        [e endEncoding];
        e = stage_encoder(command, range, Q4_LAYER_STAGE_RESIDUAL, NO, NO);
        if (!e) {
            invalid(@"Could not begin residual stage encoder", error);
            return nil;
        }
    }
    /* Attention residual and MoE norm share this encoder and workspace. No
     * normalized scratch is carried across a layer/encoder/PLE boundary. */
    const BOOL norm_ready = !bad && hc_encode_combine_norm(m->hc,e,tile,residual,base(f->block),
        base(f->inject),base(f->mid),&m->mlp_mix,base(f->hc_work));
    if (!bad && !norm_ready && !hc_encode_combine(m->hc, e, tile, residual, base(f->block), base(f->inject), base(f->mid)))
        bad = @"Attention residual";
    if (!bad) {
        BOOL (*mix)(Q4HCMetal *, id<MTLComputeCommandEncoder>, hc_tile, const hc_mix_weights *,
                    hc_slice, hc_slice, hc_slice, hc_slice) = norm_ready ? hc_encode_mix_from_norm : hc_encode_mix;
        if (!mix(m->hc,e,tile,&m->mlp_mix,base(f->mid),base(f->mixed),base(f->inject),base(f->hc_work)))
            bad = @"MoE hyper-connection";
    }
    if (bad) {
        [e endEncoding];
        invalid(bad, error);
        return nil;
    }
    return e;
}

static moe_buffers moe_io(const q4_layer_frame *f) {
    return (moe_buffers){f->mixed, f->moe_work, f->block, 0, 0, 0};
}

static BOOL finish_layer(id<MTLComputeCommandEncoder> e, const q4_layer_model *m, const q4_layer_frame *f,
                         hc_tile tile, hc_slice output, BOOL encoded, NSError **error) {
    BOOL combined = encoded && hc_encode_combine(m->hc, e, tile, base(f->mid), base(f->block), base(f->inject), output);
    [e endEncoding];
    return combined || invalid(encoded ? @"MoE residual" : @"MoE", error);
}

BOOL q4_layer_encode_mode(id<MTLCommandBuffer> command, const q4_layer_model *m, const q4_layer_frame *f,
    hc_tile tile, q4_u32 first_token, hc_slice input, hc_slice output, hc_slice attention_read,
    const moe_split_buffers *split, BOOL batched, q4_layer_gpu_range range, NSError **error) {
    if (!output.buffer) return invalid(@"Missing layer output", error);
    range.stages = 0; /* Stage pairs need the split router and routed passes. */
    id<MTLComputeCommandEncoder> e = encode_attention(command, m, f, tile, first_token, input, attention_read, range, error);
    if (!e) return NO;
    moe_buffers io = moe_io(f);
    batched = batched && tile.tokens >= 4;
    BOOL ok = split ? (batched ? moe_encode_batched_split(m->moe, e, m->moe_resident, split, &io, tile.tokens) :
                                  moe_encode_split(m->moe, e, m->moe_resident, split, &io, tile.tokens)) :
                      (batched ? moe_encode_batched(m->moe, e, m->moe_resident, m->expert_slab, m->expert_table, &io, tile.tokens) :
                                  moe_encode(m->moe, e, m->moe_resident, m->expert_slab, m->expert_table, &io, tile.tokens));
    return finish_layer(e, m, f, tile, output, ok, error);
}

BOOL q4_layer_encode_router(id<MTLCommandBuffer> command, const q4_layer_model *m, const q4_layer_frame *f,
    hc_tile tile, q4_u32 first_token, hc_slice input, hc_slice attention_read, q4_layer_gpu_range range, NSError **error) {
    id<MTLComputeCommandEncoder> e = encode_attention(command, m, f, tile, first_token, input, attention_read, range, error);
    if (!e) return NO;
    if (range.stages) {
        [e endEncoding];
        e = stage_encoder(command, range, Q4_LAYER_STAGE_ROUTER, NO, YES);
        if (!e) return invalid(@"Could not begin router stage encoder", error);
    }
    moe_buffers io = moe_io(f);
    BOOL ok = moe_encode_router(m->moe, e, m->moe_resident, &io, tile.tokens);
    [e endEncoding];
    return ok || invalid(@"Exact recovery router", error);
}

BOOL q4_layer_encode_lookahead(id<MTLCommandBuffer> command, const q4_layer_model *const *targets,
    const q4_layer_lookahead *scratch, unsigned count, const q4_layer_frame *f, hc_tile tile,
    BOOL remix, NSError **error) {
    if (!command || !targets || !scratch || !count || !f || !f->mixed || (remix && !f->mid))
        return invalid(@"Incomplete router lookahead bindings", error);
    id<MTLComputeCommandEncoder> e = command.computeCommandEncoder;
    if (!e) return invalid(@"Could not begin router lookahead encoder", error);
    BOOL ok = YES;
    for (unsigned i = 0; ok && remix && i < count; ++i)
        ok = targets[i] && scratch[i].mixed && scratch[i].inject && scratch[i].hc_work &&
             hc_encode_mix(targets[i]->hc, e, tile, &targets[i]->mlp_mix, base(f->mid), base(scratch[i].mixed),
                           base(scratch[i].inject), base(scratch[i].hc_work));
    for (unsigned i = 0; ok && i < count; ++i) {
        const moe_buffers io = {remix ? scratch[i].mixed : f->mixed, scratch[i].moe_work, nil,
                                0, scratch[i].moe_work_offset, 0};
        ok = targets[i] && scratch[i].moe_work && moe_encode_router(targets[i]->moe, e, targets[i]->moe_resident, &io, tile.tokens);
    }
    [e endEncoding];
    return ok || invalid(@"Router lookahead", error);
}

BOOL q4_layer_encode_routed(id<MTLCommandBuffer> command, const q4_layer_model *m, const q4_layer_frame *f,
    hc_tile tile, hc_slice output, const moe_split_buffers *split, BOOL batched, q4_layer_gpu_range range,
    NSError **error) {
    id<MTLComputeCommandEncoder> e = stage_encoder(command, range, Q4_LAYER_STAGE_EXPERTS, YES, !range.stages);
    if (!e) return invalid(@"Could not begin exact recovery expert encoder", error);
    moe_buffers io = moe_io(f);
    const BOOL ok = batched && tile.tokens >= 4
        ? moe_encode_batched_split_experts(m->moe, e, m->moe_resident, split, &io, tile.tokens)
        : moe_encode_split_experts(m->moe, e, m->moe_resident, split, &io, tile.tokens);
    if (range.stages) {
        [e endEncoding];
        e = stage_encoder(command, range, Q4_LAYER_STAGE_COMBINE, NO, YES);
        if (!e) return invalid(@"Could not begin combine stage encoder", error);
    }
    return finish_layer(e, m, f, tile, output, ok, error);
}

BOOL q4_layer_encode_with_attention_read(id<MTLCommandBuffer> command, const q4_layer_model *m,
                                         const q4_layer_frame *f, hc_tile tile, q4_u32 first_token,
                                         hc_slice input, hc_slice output, hc_slice attention_read,
                                         NSError **error) {
    return q4_layer_encode_mode(command, m, f, tile, first_token, input, output, attention_read,
                                NULL, NO, (q4_layer_gpu_range){0}, error);
}

BOOL q4_layer_encode(id<MTLCommandBuffer> command, const q4_layer_model *m, const q4_layer_frame *f,
                     hc_tile tile, q4_u32 first_token, hc_slice input, hc_slice output, NSError **error) {
    return q4_layer_encode_with_attention_read(command,m,f,tile,first_token,input,output,(hc_slice){0},error);
}
