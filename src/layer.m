#import "layer.h"

static BOOL invalid(NSString *stage, NSError **error) {
    if (error)
        *error = [NSError errorWithDomain:@"m1moe.layer"
                                     code:1
                                 userInfo:@{NSLocalizedDescriptionKey : stage}];
    return NO;
}
static hc_slice base(id<MTLBuffer> b) { return (hc_slice){b, 0}; }
BOOL q4_layer_encode_with_attention_read(id<MTLCommandBuffer> command, const q4_layer_model *m,
                                         const q4_layer_frame *f, hc_tile tile, q4_u32 first_token,
                                         hc_slice input, hc_slice output, hc_slice attention_read,
                                         NSError **error) {
    if (!command || !m || !f || !m->hc || !m->moe || !!m->delta == !!m->sparse ||
        (m->delta && !m->delta_weights) || !input.buffer || !output.buffer)
        return invalid(@"Incomplete decoder bindings", error);
    id<MTLComputeCommandEncoder> e = command.computeCommandEncoder;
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
    if (!bad && m->delta) {
        if (![m->delta encode:e
                      weights:m->delta_weights
                        input:attn_read.buffer
                  inputOffset:attn_read.offset
                       output:f->block
                 outputOffset:0
                        state:f->delta_state
                    workspace:f->delta_work
                       tokens:tile.tokens])
            bad = @"DeltaNet";
    } else if (!bad) {
        [e endEncoding];
        if (!q4_sparse_attn_encode(m->sparse, f->sparse_cache, command, first_token, tile.tokens, attn_read.buffer, attn_read.offset,
                                   f->block, 0, nil, 0, error))
            return NO;
        e = command.computeCommandEncoder;
    }
    if (!bad && !hc_encode_combine(m->hc, e, tile, residual, base(f->block), base(f->inject), base(f->mid)))
        bad = @"Attention residual";
    if (!bad && !hc_encode_mix(m->hc, e, tile, &m->mlp_mix, base(f->mid), base(f->mixed), base(f->inject),
                               base(f->hc_work)))
        bad = @"MoE hyper-connection";
    moe_buffers io = {f->mixed, f->moe_work, f->block, 0, 0, 0};
    if (!bad && !moe_encode(m->moe, e, m->moe_resident, m->expert_slab, m->expert_table, &io, tile.tokens))
        bad = @"MoE";
    if (!bad && !hc_encode_combine(m->hc, e, tile, base(f->mid), base(f->block), base(f->inject), output))
        bad = @"MoE residual";
    [e endEncoding];
    return bad ? invalid(bad, error) : YES;
}

BOOL q4_layer_encode(id<MTLCommandBuffer> command, const q4_layer_model *m, const q4_layer_frame *f,
                     hc_tile tile, q4_u32 first_token, hc_slice input, hc_slice output, NSError **error) {
    return q4_layer_encode_with_attention_read(command,m,f,tile,first_token,input,output,(hc_slice){0},error);
}
