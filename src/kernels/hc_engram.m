#import "hc_engram.h"
#import "affine.h"
#include <math.h>
#ifdef M1MOE_HC_VERIFY_WITNESS
#include <stdatomic.h>
#endif

#define HC_PIPELINES(X)  \
    X(hc_other_projection) X(hc_norm) X(hc_rank_silu) X(hc_rank_silu_inject) X(hc_mix_out) X(hc_combine) X(hc_combine_add) \
    X(hc_ple_gather) X(hc_ple_gate) X(hc_ple_norm_value) X(hc_ple_fuse) X(hc_ple_state)

@implementation Q4HCMetal {
@package
    id<MTLComputePipelineState> affine, affineBatch, decode;
    id<MTLComputePipelineState> affineDense[2];
    id<MTLComputePipelineState> verify[HC_VERIFY_FUSION_COUNT];
    id<MTLComputePipelineState> q8DownInject, q8UpMix, fastCombineNorm;
#ifdef M1MOE_HC_VERIFY_WITNESS
    _Atomic uint64_t verifyDispatches[HC_VERIFY_FUSION_COUNT];
#endif
#define DECLARE(name) id<MTLComputePipelineState> name;
    HC_PIPELINES(DECLARE)
#undef DECLARE
}

- (instancetype)initWithDevice:(id<MTLDevice>)device library:(id<MTLLibrary>)library error:(NSError **)error {
    if (!(self = [super init])) return nil;
    affine = q4_affine_pipeline(device, library, error);
    if (!affine) return nil;
    affineBatch = q4_affine_batch_pipeline(device, library, error);
    if (!affineBatch) return nil;
    affineDense[0] = q4_affine_dense_mma_pipeline(device, library, 4);
    affineDense[1] = q4_affine_dense_mma_pipeline(device, library, 8);
    decode = q4_affine_decode_pipeline(device, library, NULL);  /* optional: only the dense prefill mix uses it */
#define LOAD(name) do { \
    id<MTLFunction> f = [library newFunctionWithName:@#name]; \
    if (!f) { \
        if (error) *error = [NSError errorWithDomain:@"m1moe.hc" code:1 \
                    userInfo:@{NSLocalizedDescriptionKey:@"Missing Metal function " @#name}]; \
        return nil; \
    } \
    name = [device newComputePipelineStateWithFunction:f error:error]; \
    if (!name) return nil; \
} while (0);
    HC_PIPELINES(LOAD)
#undef LOAD
    if (affine.threadExecutionWidth == 32 && [device supportsFamily:MTLGPUFamilyApple7]) {
        id<MTLFunction> fDown = [library newFunctionWithName:@"hc_q8_down_inject_silu"];
        id<MTLComputePipelineState> pDown = fDown ? [device newComputePipelineStateWithFunction:fDown error:NULL] : nil;
        if (pDown && pDown.threadExecutionWidth == 32 && pDown.maxTotalThreadsPerThreadgroup >= 256)
            q8DownInject = pDown;
        id<MTLFunction> fUp = [library newFunctionWithName:@"hc_q8_up_mix"];
        id<MTLComputePipelineState> pUp = fUp ? [device newComputePipelineStateWithFunction:fUp error:NULL] : nil;
        if (pUp && pUp.threadExecutionWidth == 32 && pUp.maxTotalThreadsPerThreadgroup >= 128)
            q8UpMix = pUp;
        id<MTLFunction> fComb = [library newFunctionWithName:@"hc_verify_combine_norm"];
        id<MTLComputePipelineState> pComb = fComb ? [device newComputePipelineStateWithFunction:fComb error:NULL] : nil;
        if (pComb && pComb.threadExecutionWidth == 32 && pComb.maxTotalThreadsPerThreadgroup >= 128)
            fastCombineNorm = pComb;
    }
    return self;
}

- (BOOL)prepareVerifyFusionsWithLibrary:(id<MTLLibrary>)lib error:(NSError **)error {
    @synchronized (self) {
        if (verify[HC_VERIFY_DOWN_INJECT_RANK]) return YES;
        static NSString *const names[] = {
            @"hc_verify_down_inject_rank", @"hc_verify_up_mix", @"hc_verify_combine_norm"
        };
        id<MTLDevice> device = affine.device;
        id<MTLComputePipelineState> pipelines[HC_VERIFY_FUSION_COUNT];
        for (unsigned i = 0; i < HC_VERIFY_FUSION_COUNT; ++i) {
            id<MTLFunction> f = lib.device == device ? [lib newFunctionWithName:names[i]] : nil;
            if (f) {
                pipelines[i] = [device newComputePipelineStateWithFunction:f error:error];
                if (!pipelines[i]) return NO;
                const NSUInteger simds = i == HC_VERIFY_COMBINE_NORM ? 4 : Q4_AFFINE_BATCH_ROWS;
                if (pipelines[i].threadExecutionWidth == 32 &&
                    pipelines[i].maxTotalThreadsPerThreadgroup >= simds * 32) continue;
            }
            if (error) *error = [NSError errorWithDomain:@"m1moe.hc" code:3 userInfo:
                @{NSLocalizedDescriptionKey:[@"Missing or incompatible verify HC SIMD32 pipeline: "
                                                stringByAppendingString:names[i]]}];
            return NO;
        }
        for (unsigned i = 0; i < HC_VERIFY_FUSION_COUNT; ++i) verify[i] = pipelines[i];
    }
    return YES;
}
@end
#undef HC_PIPELINES

#ifdef M1MOE_HC_VERIFY_WITNESS
void hc_verify_fusion_dispatches(Q4HCMetal *gpu, uint64_t dispatches[HC_VERIFY_FUSION_COUNT]) {
    for (unsigned i = 0; i < HC_VERIFY_FUSION_COUNT; ++i)
        dispatches[i] = atomic_load_explicit(&gpu->verifyDispatches[i], memory_order_relaxed);
}
#define count_verify_fusion(gpu, fusion) \
    ((void)atomic_fetch_add_explicit(&(gpu)->verifyDispatches[fusion], 1, memory_order_relaxed))
#else
#define count_verify_fusion(gpu, fusion) ((void)0)
#endif

static _Thread_local const hc_b1_fusion_scope *b1_fusions;

const hc_b1_fusion_scope *hc_set_b1_fusion_scope(const hc_b1_fusion_scope *scope) {
    const hc_b1_fusion_scope *previous = b1_fusions;
    b1_fusions = scope;
    return previous;
}

id<MTLComputePipelineState> hc_b1_fusion_pipeline(id<MTLDevice> device, id<MTLLibrary> lib,
                                                  unsigned fusion, NSError **error) {
    static NSString *const names[] = {@"b1_hc_down_inject", @"b1_hc_up_mix", @"b1_hc_combine_norm"};
    id<MTLFunction> f = [lib newFunctionWithName:names[fusion]];
    if (f) {
        id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:f error:error];
        if (!p) return nil;
        const NSUInteger n = fusion == HC_B1_COMBINE_NORM ? 1 : Q4_AFFINE_B1_ROWS;
        if (p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= n * 32) return p;
    }
    if (error)
        *error = [NSError errorWithDomain:@"m1moe.hc" code:2 userInfo:
                  @{NSLocalizedDescriptionKey:[@"Missing or incompatible SIMD32 pipeline: " stringByAppendingString:names[fusion]]}];
    return nil;
}

static id<MTLComputePipelineState> b1_pipeline(hc_tile tile, unsigned fusion) {
    // Only combine/norm supports a token grid. For multi-row projections
    // use the ordered affine tile and the separate activation kernels.
    if (tile.tokens != 1 && fusion != HC_B1_COMBINE_NORM) return nil;
    return tile.hidden == HC_VERIFY_HIDDEN && b1_fusions ? b1_fusions->pipeline[fusion] : nil;
}

static void count_b1_fusion(unsigned fusion) {
    if (b1_fusions->dispatches) ++b1_fusions->dispatches[fusion];
}

static BOOL fits(hc_slice s, NSUInteger size, NSUInteger alignment) {
    return s.buffer && s.offset % alignment == 0 && s.offset <= s.buffer.length && size <= s.buffer.length - s.offset;
}

static BOOL range_fits(id<MTLBuffer> b, q4_range r, NSUInteger need, NSUInteger alignment) {
    return r.bytes == need && r.offset <= NSUIntegerMax && fits((hc_slice){b, (NSUInteger)r.offset}, need, alignment);
}

static BOOL raw_is(hc_weight w, q4_u32 rank, q4_u32 a, q4_u32 b, q4_u32 c) {
    if (w.layout.affine.bits) return NO;
    const q4_tensor_view *v = &w.layout.raw;
    const NSUInteger step = v->dtype == Q4_DTYPE_F32 ? 4 :
        (v->dtype == Q4_DTYPE_F16 || v->dtype == Q4_DTYPE_BF16 ? 2 : 0);
    if (!step || v->rank != rank) return NO;
    const q4_u32 shape[] = {a,b,c};
    NSUInteger stride = step;
    for (q4_u32 i = rank; i--;) {
        if (v->shape[i] != shape[i] || v->strides[i] != stride) return NO;
        stride *= shape[i];
    }
    return range_fits(w.buffer, v->range, stride, step);
}

static BOOL matrix_is(hc_weight w, q4_u32 rows, q4_u32 cols) {
    const q4_affine_view v = w.layout.affine;
    if (!v.bits) return raw_is(w, 2, rows, cols, 0);
    if (v.rows != rows || v.cols != cols || cols % Q4_GROUP_SIZE || v.group != Q4_GROUP_SIZE ||
        (v.bits != 4 && v.bits != 5 && v.bits != 6 && v.bits != 8)) return NO;
    const NSUInteger groups = (NSUInteger)rows*(cols/Q4_GROUP_SIZE);
    return range_fits(w.buffer, v.q, groups*8*v.bits, 1) &&
        range_fits(w.buffer, v.scale, groups*2, 2) && range_fits(w.buffer, v.bias, groups*2, 2);
}

/* The native verify H/R shapes and the full Q8 mix (not the no-inject
 * final/edge path). The caller also validates the corresponding views. */
static BOOL verify_mix_shape(hc_tile tile, const hc_mix_weights *w) {
    return tile.tokens >= HC_VERIFY_MIN_TOKENS && tile.tokens <= HC_VERIFY_MAX_TOKENS &&
        tile.hidden == HC_VERIFY_HIDDEN && w->rank == HC_VERIFY_RANK && w->inject.buffer &&
        w->down.layout.affine.bits == 8 && w->up.layout.affine.bits == 8 && w->inject.layout.affine.bits == 8;
}

static void bind(id<MTLComputeCommandEncoder> enc, hc_slice s, NSUInteger i) {
    [enc setBuffer:s.buffer offset:s.offset atIndex:i];
}

#define ARG(value, index) [enc setBytes:&(value) length:sizeof(value) atIndex:index]

static void groups(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, NSUInteger x, NSUInteger y) {
    [enc dispatchThreadgroups:MTLSizeMake(x,y,1) threadsPerThreadgroup:MTLSizeMake(p.threadExecutionWidth,1,1)];
}

static void threads(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, NSUInteger x, NSUInteger y) {
    [enc dispatchThreads:MTLSizeMake(x,y,1) threadsPerThreadgroup:MTLSizeMake(p.threadExecutionWidth,1,1)];
}

static id<MTLComputePipelineState> const __strong *dense_projectors(Q4HCMetal *gpu, q4_u32 tokens) {
    return tokens >= 4 && tokens <= 8 && q4_affine_dense_mma_enabled() ? gpu->affineDense : NULL;
}

static BOOL project(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc,
                    id<MTLComputePipelineState> const __strong *dense, hc_weight w,
                    hc_slice x, hc_slice y, q4_u32 rows, q4_u32 tokens) {
    const q4_affine_view v = w.layout.affine;
    if (v.bits == 4 || v.bits == 8) {
        id<MTLComputePipelineState> mma = dense ? dense[v.bits == 8] : nil;
        if (mma && q4_affine_encode_dense_mma_f32(enc, mma, w.buffer, v, x.buffer, x.offset, y.buffer, y.offset, tokens))
            return YES;
        return q4_affine_encode_batched(enc, gpu->affine, gpu->affineBatch, w.buffer, v,
                                        x.buffer, x.offset, y.buffer, y.offset, tokens, Q4_DTYPE_F32, Q4_DTYPE_F32);
    }
    [enc setComputePipelineState:gpu->hc_other_projection];
    bind(enc, (hc_slice){w.buffer,0}, 0);
    ARG(w.layout,1);
    bind(enc,x,2); bind(enc,y,3);
    groups(enc,gpu->hc_other_projection,rows,tokens);
    return YES;
}

static NSUInteger floats(NSUInteger items) { return items*sizeof(float); }
static NSUInteger aligned(NSUInteger bytes) { return (bytes+15u)&~(NSUInteger)15u; }
static hc_slice take(hc_slice *cursor, NSUInteger items) {
    const hc_slice start = *cursor;
    cursor->offset += aligned(floats(items));
    return start;
}

static BOOL valid_tile(hc_tile tile) {
    return tile.tokens && tile.hidden && tile.hidden <= UINT32_MAX/Q4_HC_STREAMS/tile.tokens &&
        isfinite(tile.epsilon) && tile.epsilon > 0.0f;
}

NSUInteger hc_mix_workspace_bytes(hc_tile tile, q4_u32 rank) {
    if (!valid_tile(tile) || !rank || rank > UINT32_MAX/tile.tokens) return 0;
    const NSUInteger wide = floats((NSUInteger)tile.tokens*tile.hidden*Q4_HC_STREAMS);
    return aligned(wide)*2 + aligned(floats((NSUInteger)tile.tokens*rank));
}

static void encode_down_inject(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                               const hc_mix_weights *w, hc_slice norm, hc_slice lo, hc_slice inject) {
    const BOOL has_inject = w->inject.buffer != nil;
    const q4_affine_view injection = has_inject ? w->inject.layout.affine : (q4_affine_view){0};
    [enc setComputePipelineState:p];
    bind(enc,(hc_slice){w->down.buffer,0},0); ARG(w->down.layout.affine,1);
    bind(enc,(hc_slice){has_inject ? w->inject.buffer : w->down.buffer,0},2); ARG(injection,3);
    bind(enc,norm,4); bind(enc,lo,5); bind(enc,has_inject ? inject : lo,6);
    const NSUInteger rows = (256 + injection.rows) / Q4_AFFINE_B1_ROWS;
    [enc dispatchThreadgroups:MTLSizeMake(rows,1,1)
         threadsPerThreadgroup:MTLSizeMake(32*Q4_AFFINE_B1_ROWS,1,1)];
    count_b1_fusion(HC_B1_DOWN_INJECT_RANK);
}

static void encode_up_mix(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                          const hc_mix_weights *w, hc_slice lo, hc_slice norm, hc_slice mixed,
                          hc_slice injection, q4_u32 activate_inject) {
    [enc setComputePipelineState:p];
    bind(enc,(hc_slice){w->up.buffer,0},0); ARG(w->up.layout.affine,1);
    bind(enc,lo,2); bind(enc,norm,3); bind(enc,mixed,4);
    bind(enc,activate_inject ? injection : mixed,5); ARG(activate_inject,6);
    [enc dispatchThreadgroups:MTLSizeMake(2048/Q4_AFFINE_B1_ROWS,1,1)
         threadsPerThreadgroup:MTLSizeMake(32*Q4_AFFINE_B1_ROWS,1,1)];
    count_b1_fusion(HC_B1_UP_MIX);
}

static void encode_verify_mix(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                              const hc_mix_weights *w, hc_slice norm, hc_slice lo,
                              hc_slice mixed, hc_slice injection) {
    const NSUInteger simds = Q4_AFFINE_BATCH_ROWS;
    const MTLSize threads_per_group = MTLSizeMake(32 * simds,1,1);
    [enc setComputePipelineState:gpu->verify[HC_VERIFY_DOWN_INJECT_RANK]];
    bind(enc,(hc_slice){w->down.buffer,0},0); ARG(w->down.layout.affine,1);
    bind(enc,(hc_slice){w->inject.buffer,0},2); ARG(w->inject.layout.affine,3);
    bind(enc,norm,4); bind(enc,lo,5); bind(enc,injection,6); ARG(tile.tokens,7);
    [enc dispatchThreadgroups:MTLSizeMake((HC_VERIFY_RANK + Q4_HC_STREAMS) / simds,1,1)
         threadsPerThreadgroup:threads_per_group];
    count_verify_fusion(gpu, HC_VERIFY_DOWN_INJECT_RANK);

    [enc setComputePipelineState:gpu->verify[HC_VERIFY_UP_MIX]];
    bind(enc,(hc_slice){w->up.buffer,0},0); ARG(w->up.layout.affine,1);
    bind(enc,lo,2); bind(enc,norm,3); bind(enc,mixed,4); ARG(tile.tokens,5);
    [enc dispatchThreadgroups:MTLSizeMake(HC_VERIFY_HIDDEN / simds,1,1)
         threadsPerThreadgroup:threads_per_group];
    count_verify_fusion(gpu, HC_VERIFY_UP_MIX);
}

static void encode_q8_fused_mix(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                                const hc_mix_weights *w, hc_slice norm, hc_slice lo,
                                hc_slice mixed, hc_slice injection) {
    const BOOL has_inject = w->inject.buffer != nil;
    const q4_affine_view iv = has_inject ? w->inject.layout.affine : (q4_affine_view){0};
    const uint64_t downOffs[4] = {norm.offset, lo.offset, has_inject ? injection.offset : 0, has_inject ? 1u : 0u};
    const NSUInteger downGroups = ((NSUInteger)w->rank + 7) / 8 + (has_inject ? Q4_HC_STREAMS : 0);
    const NSUInteger tokenTiles = ((NSUInteger)tile.tokens + Q4_AFFINE_BATCH_TOKENS - 1) / Q4_AFFINE_BATCH_TOKENS;
    [enc setComputePipelineState:gpu->q8DownInject];
    bind(enc, (hc_slice){w->down.buffer, 0}, 0); ARG(w->down.layout.affine, 1);
    bind(enc, (hc_slice){has_inject ? w->inject.buffer : w->down.buffer, 0}, 2); ARG(iv, 3);
    bind(enc, (hc_slice){norm.buffer, 0}, 4);
    bind(enc, (hc_slice){lo.buffer, 0}, 5);
    bind(enc, (hc_slice){has_inject ? injection.buffer : lo.buffer, 0}, 6);
    [enc setBytes:downOffs length:sizeof downOffs atIndex:7];
    ARG(tile.tokens, 8);
    [enc dispatchThreadgroups:MTLSizeMake(downGroups, tokenTiles, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    const uint64_t upOffs[4] = {lo.offset, norm.offset, mixed.offset, tile.hidden};
    const NSUInteger upGroups = ((NSUInteger)tile.hidden + 15) / 16;
    [enc setComputePipelineState:gpu->q8UpMix];
    bind(enc, (hc_slice){w->up.buffer, 0}, 0); ARG(w->up.layout.affine, 1);
    bind(enc, (hc_slice){lo.buffer, 0}, 2);
    bind(enc, (hc_slice){norm.buffer, 0}, 3);
    bind(enc, (hc_slice){mixed.buffer, 0}, 4);
    [enc setBytes:upOffs length:sizeof upOffs atIndex:5];
    ARG(tile.tokens, 6);
    [enc dispatchThreadgroups:MTLSizeMake(upGroups, tokenTiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encode_norm(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                        const hc_mix_weights *w, hc_slice hidden, hc_slice norm) {
    [enc setComputePipelineState:gpu->hc_norm];
    bind(enc,hidden,0); bind(enc,(hc_slice){w->norm.buffer,0},1); ARG(w->norm.layout.raw,2);
    bind(enc,norm,3); ARG(tile,4);
    const NSUInteger normThreads = gpu->hc_norm.maxTotalThreadsPerThreadgroup >= 128 ? 128 : gpu->hc_norm.threadExecutionWidth;
    [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_STREAMS, tile.tokens, 1)
        threadsPerThreadgroup:MTLSizeMake(normThreads, 1, 1)];
}

static BOOL encode_mix(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                       const hc_mix_weights *w, hc_slice hidden, hc_slice mixed, hc_slice injection,
                       hc_slice workspace, BOOL norm_ready, BOOL trunk,
                       id<MTLComputePipelineState> upMMA, BOOL *usedMMA) {
    if (!gpu || !enc || !w) return NO;
    const NSUInteger scratch = hc_mix_workspace_bytes(tile,w->rank);
    if (!scratch || !fits(workspace,scratch,16)) return NO;
    const q4_u32 width = tile.hidden*Q4_HC_STREAMS;
    const q4_u32 has_inject = w->inject.buffer != nil;
    const NSUInteger wide_count = (NSUInteger)tile.tokens*width;
    if (!fits(hidden,floats(wide_count),4) || !fits(mixed,floats((NSUInteger)tile.tokens*tile.hidden),4) ||
        !raw_is(w->norm,1,width,0,0) || !matrix_is(w->down,w->rank,width) || !matrix_is(w->up,width,w->rank) ||
        (has_inject && (!matrix_is(w->inject,Q4_HC_STREAMS,width) ||
                        !fits(injection,floats((NSUInteger)tile.tokens*Q4_HC_STREAMS),4)))) return NO;
    hc_slice norm = take(&workspace,wide_count), gate = take(&workspace,wide_count);
    hc_slice lo = take(&workspace,(NSUInteger)tile.tokens*w->rank);
    // The final mixer owns a separate, explicit tail choice and fallback.
    id<MTLComputePipelineState> const __strong *dense = trunk ? dense_projectors(gpu, tile.tokens) : NULL;
    if (!norm_ready) encode_norm(gpu, enc, tile, w, hidden, norm);
    if (!b1_fusions && q4_affine_batch_enabled() && !dense && !upMMA && tile.tokens >= 2 &&
        gpu->q8DownInject && gpu->q8UpMix &&
        w->down.layout.affine.bits == 8 && w->up.layout.affine.bits == 8 &&
        (!has_inject || w->inject.layout.affine.bits == 8)) {
        encode_q8_fused_mix(gpu, enc, tile, w, norm, lo, mixed, injection);
        if (gpu->verify[HC_VERIFY_DOWN_INJECT_RANK] && verify_mix_shape(tile, w)) {
            count_verify_fusion(gpu, HC_VERIFY_DOWN_INJECT_RANK);
            count_verify_fusion(gpu, HC_VERIFY_UP_MIX);
        }
        if (usedMMA) *usedMMA = NO;
        return YES;
    }
    if (!b1_fusions && gpu->verify[HC_VERIFY_DOWN_INJECT_RANK] && verify_mix_shape(tile,w)) {
        encode_verify_mix(gpu,enc,tile,w,norm,lo,mixed,injection);
        if (usedMMA) *usedMMA = NO;
        return YES;
    }
    id<MTLComputePipelineState> down = w->rank == 256 && w->down.layout.affine.bits == 8 &&
        (!has_inject || w->inject.layout.affine.bits == 8) ? b1_pipeline(tile, HC_B1_DOWN_INJECT_RANK) : nil;
    if (down) {
        encode_down_inject(enc,down,w,norm,lo,injection);
    } else {
        if (!project(gpu,enc,dense,w->down,norm,lo,w->rank,tile.tokens)) return NO;
        const q4_u32 siluCount = tile.tokens * w->rank;
        [enc setComputePipelineState:gpu->hc_rank_silu]; bind(enc,lo,0); ARG(siluCount,1);
        threads(enc,gpu->hc_rank_silu,siluCount,1);
    }
    /* Native mix only activates the injection logits not already computed
     * as multipliers by the fused down kernel. */
    const q4_u32 activate_inject = has_inject && !down;
    id<MTLComputePipelineState> up = w->rank == 256 && w->up.layout.affine.bits == 8 ?
        b1_pipeline(tile, HC_B1_UP_MIX) : nil;
    if (up) {
        if (activate_inject && !project(gpu,enc,NULL,w->inject,norm,injection,Q4_HC_STREAMS,tile.tokens)) return NO;
        encode_up_mix(enc,up,w,lo,norm,mixed,injection,activate_inject);
        if (usedMMA) *usedMMA = NO;
        return YES;
    }
    const BOOL used = upMMA && q4_affine_encode_tail_mma_f32(enc,upMMA,w->up.buffer,w->up.layout.affine,
                                                            lo.buffer,lo.offset,gate.buffer,gate.offset,tile.tokens);
    if (usedMMA) *usedMMA = used;
    if ((!used && !project(gpu,enc,dense,w->up,lo,gate,width,tile.tokens)) ||
        (activate_inject && !project(gpu,enc,dense,w->inject,norm,injection,Q4_HC_STREAMS,tile.tokens))) return NO;
    [enc setComputePipelineState:gpu->hc_mix_out];
    bind(enc,norm,0); bind(enc,gate,1); bind(enc,mixed,2); bind(enc,has_inject ? injection : mixed,3);
    ARG(tile,4); ARG(activate_inject,5);
    threads(enc,gpu->hc_mix_out,MAX(tile.hidden,(q4_u32)Q4_HC_STREAMS),tile.tokens);
    return YES;
}

BOOL hc_encode_mix(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                   const hc_mix_weights *w, hc_slice hidden, hc_slice mixed,
                   hc_slice injection, hc_slice workspace) {
    return encode_mix(gpu,enc,tile,w,hidden,mixed,injection,workspace,NO,YES,nil,NULL);
}

BOOL hc_encode_mix_from_norm(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                             const hc_mix_weights *w, hc_slice hidden, hc_slice mixed,
                             hc_slice injection, hc_slice workspace) {
    return encode_mix(gpu,enc,tile,w,hidden,mixed,injection,workspace,YES,YES,nil,NULL);
}

static BOOL dense_bits(hc_weight w) { return w.layout.affine.bits == 4 || w.layout.affine.bits == 8; }

BOOL hc_dense_mix_supported(Q4HCMetal *gpu, hc_tile tile, const hc_mix_weights *w) {
    if (!gpu || !gpu->decode || !w || !w->inject.buffer || !valid_tile(tile) || !w->rank ||
        w->rank > UINT32_MAX/tile.tokens - Q4_HC_STREAMS) return NO;
    const q4_u32 width = tile.hidden*Q4_HC_STREAMS;
    return dense_bits(w->down) && dense_bits(w->up) && dense_bits(w->inject) &&
        raw_is(w->norm,1,width,0,0) && matrix_is(w->down,w->rank,width) &&
        matrix_is(w->up,width,w->rank) && matrix_is(w->inject,Q4_HC_STREAMS,width);
}

BOOL hc_encode_decode_f32(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> weights, q4_affine_view view,
                          id<MTLBuffer> output, NSUInteger offset) {
    return gpu && gpu->decode && q4_affine_encode_decode_f32(enc, gpu->decode, weights, view, output, offset);
}

NSUInteger hc_dense_mix_workspace_bytes(hc_tile tile, q4_u32 rank) {
    if (!hc_mix_workspace_bytes(tile,rank)) return 0;
    const NSUInteger width = (NSUInteger)tile.hidden*Q4_HC_STREAMS;
    return aligned(floats((NSUInteger)tile.tokens*width))*2 +
        aligned(floats((NSUInteger)tile.tokens*(rank + Q4_HC_STREAMS)));
}

NSUInteger hc_dense_mix_weight_bytes(q4_u32 hidden, q4_u32 rank) {
    if (!hidden || !rank) return 0;
    return aligned(floats((NSUInteger)(2*rank + Q4_HC_STREAMS)*hidden*Q4_HC_STREAMS));
}

BOOL hc_encode_mix_dense_decode(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                                const hc_mix_weights *w, hc_slice weights) {
    if (!enc || !hc_dense_mix_supported(gpu, tile, w)) return NO;
    const q4_u32 rank = w->rank, width = tile.hidden*Q4_HC_STREAMS;
    if (!fits(weights,hc_dense_mix_weight_bytes(tile.hidden,rank),16)) return NO;
    /* [down; inject] as one [rank+4, 4H] matrix, then up as [4H, rank]. */
    const hc_slice wInject = {weights.buffer, weights.offset + floats((NSUInteger)rank*width)};
    const hc_slice wUp = {weights.buffer, weights.offset + floats((NSUInteger)(rank + Q4_HC_STREAMS)*width)};
    return q4_affine_encode_decode_f32(enc, gpu->decode, w->down.buffer, w->down.layout.affine, weights.buffer, weights.offset) &&
        q4_affine_encode_decode_f32(enc, gpu->decode, w->inject.buffer, w->inject.layout.affine, wInject.buffer, wInject.offset) &&
        q4_affine_encode_decode_f32(enc, gpu->decode, w->up.buffer, w->up.layout.affine, wUp.buffer, wUp.offset);
}

BOOL hc_encode_mix_dense(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> __strong *encp, hc_tile tile,
                         const hc_mix_weights *w, hc_slice hidden, hc_slice mixed, hc_slice injection,
                         hc_slice workspace, hc_slice weights, BOOL norm_ready, hc_gemm_block gemm) {
    if (!encp || !*encp || !gemm || !hc_dense_mix_supported(gpu, tile, w)) return NO;
    const NSUInteger scratch = hc_dense_mix_workspace_bytes(tile, w->rank);
    const q4_u32 rank = w->rank, width = tile.hidden*Q4_HC_STREAMS, projWidth = rank + Q4_HC_STREAMS;
    const NSUInteger wide_count = (NSUInteger)tile.tokens*width;
    if (!scratch || !fits(workspace,scratch,16) || !fits(weights,hc_dense_mix_weight_bytes(tile.hidden,rank),16) ||
        !fits(hidden,floats(wide_count),4) ||
        !fits(mixed,floats((NSUInteger)tile.tokens*tile.hidden),4) ||
        !fits(injection,floats((NSUInteger)tile.tokens*Q4_HC_STREAMS),4)) return NO;
    const hc_slice norm = take(&workspace,wide_count), gate = take(&workspace,wide_count);
    const hc_slice proj = take(&workspace,(NSUInteger)tile.tokens*projWidth);
    const hc_slice wDown = weights;
    const hc_slice wUp = {weights.buffer, weights.offset + floats((NSUInteger)projWidth*width)};
    id<MTLComputeCommandEncoder> enc = *encp;
    if (!norm_ready) encode_norm(gpu, enc, tile, w, hidden, norm);
    if (!gemm(encp, norm, width, wDown, proj, projWidth, tile.tokens, projWidth, width)) return NO;
    enc = *encp;
    [enc setComputePipelineState:gpu->hc_rank_silu_inject];
    bind(enc,proj,0); bind(enc,injection,1); ARG(rank,2); ARG(tile.tokens,3);
    threads(enc,gpu->hc_rank_silu_inject,projWidth,tile.tokens);
    if (!gemm(encp, proj, projWidth, wUp, gate, width, tile.tokens, width, rank)) return NO;
    enc = *encp;
    const q4_u32 no_activation = 0;
    [enc setComputePipelineState:gpu->hc_mix_out];
    bind(enc,norm,0); bind(enc,gate,1); bind(enc,mixed,2); bind(enc,mixed,3);
    ARG(tile,4); ARG(no_activation,5);
    threads(enc,gpu->hc_mix_out,MAX(tile.hidden,(q4_u32)Q4_HC_STREAMS),tile.tokens);
    return YES;
}

BOOL hc_encode_final_mix(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                         const hc_mix_weights *w, hc_slice hidden, hc_slice mixed, hc_slice workspace,
                         id<MTLComputePipelineState> upMMA, BOOL *usedMMA) {
    return encode_mix(gpu,enc,tile,w,hidden,mixed,(hc_slice){0},workspace,NO,NO,upMMA,usedMMA);
}

BOOL hc_encode_combine(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                       hc_slice hidden, hc_slice block, hc_slice injection, hc_slice output) {
    if (!gpu || !enc || !valid_tile(tile)) return NO;
    const NSUInteger mixed = (NSUInteger)tile.tokens*tile.hidden;
    if (!fits(hidden,floats(mixed*Q4_HC_STREAMS),4) || !fits(output,floats(mixed*Q4_HC_STREAMS),4) ||
        !fits(block,floats(mixed),4) || !fits(injection,floats((NSUInteger)tile.tokens*Q4_HC_STREAMS),4)) return NO;
    [enc setComputePipelineState:gpu->hc_combine];
    bind(enc,hidden,0); bind(enc,block,1); bind(enc,injection,2); bind(enc,output,3); ARG(tile.hidden,4);
    threads(enc,gpu->hc_combine,tile.hidden*Q4_HC_STREAMS,tile.tokens);
    return YES;
}

BOOL hc_encode_combine_add(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                           hc_slice hidden, hc_slice block, hc_slice extra, hc_slice injection, hc_slice output) {
    if (!gpu || !enc || !valid_tile(tile)) return NO;
    const NSUInteger mixed = (NSUInteger)tile.tokens*tile.hidden;
    if (!fits(hidden,floats(mixed*Q4_HC_STREAMS),4) || !fits(output,floats(mixed*Q4_HC_STREAMS),4) ||
        !fits(block,floats(mixed),4) || !fits(extra,floats(mixed),4) ||
        !fits(injection,floats((NSUInteger)tile.tokens*Q4_HC_STREAMS),4)) return NO;
    [enc setComputePipelineState:gpu->hc_combine_add];
    bind(enc,hidden,0); bind(enc,block,1); bind(enc,extra,2); bind(enc,injection,3); bind(enc,output,4);
    ARG(tile.hidden,5);
    threads(enc,gpu->hc_combine_add,tile.hidden*Q4_HC_STREAMS,tile.tokens);
    return YES;
}

BOOL hc_encode_combine_norm(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                            hc_slice hidden, hc_slice block, hc_slice injection, hc_slice output,
                            const hc_mix_weights *next, hc_slice workspace) {
    if (!gpu || !enc || !next || !valid_tile(tile)) return NO;
    const NSUInteger width = Q4_HC_STREAMS * tile.hidden;
    id<MTLComputePipelineState> p = b1_pipeline(tile, HC_B1_COMBINE_NORM);
    const BOOL verify_path = !p && gpu->verify[HC_VERIFY_COMBINE_NORM] && verify_mix_shape(tile,next);
    const BOOL fast_path = !p && !verify_path && gpu->fastCombineNorm && tile.hidden == HC_VERIFY_HIDDEN &&
        q4_affine_batch_enabled();
    if (verify_path) {
        if (!matrix_is(next->down,next->rank,(q4_u32)width) ||
            !matrix_is(next->up,(q4_u32)width,next->rank) ||
            !matrix_is(next->inject,Q4_HC_STREAMS,(q4_u32)width)) return NO;
        p = gpu->verify[HC_VERIFY_COMBINE_NORM];
    } else if (fast_path) {
        p = gpu->fastCombineNorm;
    }
    if (!p) return NO;
    const NSUInteger wide = (NSUInteger)tile.tokens * width;
    if (!fits(hidden,floats(wide),4) || !fits(output,floats(wide),4) ||
        !fits(block,floats((NSUInteger)tile.tokens*tile.hidden),4) ||
        !fits(injection,floats((NSUInteger)tile.tokens*Q4_HC_STREAMS),4) ||
        !raw_is(next->norm,1,(q4_u32)width,0,0) || !fits(workspace,floats(wide),16)) return NO;
    [enc setComputePipelineState:p];
    bind(enc,hidden,0); bind(enc,block,1); bind(enc,injection,2); bind(enc,(hc_slice){next->norm.buffer,0},3);
    ARG(next->norm.layout.raw,4); ARG(tile,5); bind(enc,output,6); bind(enc,workspace,7);
    if (verify_path || fast_path) {
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_STREAMS, tile.tokens, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (verify_path) count_verify_fusion(gpu, HC_VERIFY_COMBINE_NORM);
    } else {
        groups(enc,p,Q4_HC_STREAMS,tile.tokens);
        count_b1_fusion(HC_B1_COMBINE_NORM);
    }
    return YES;
}

NSUInteger hc_ple_workspace_bytes(hc_tile tile, const hc_ple_weights *w) {
    if (!w || !valid_tile(tile) || !w->heads || !w->row_width || !w->kernel || !w->dilation ||
        (NSUInteger)w->heads*w->row_width > UINT32_MAX/tile.tokens ||
        (NSUInteger)(w->kernel-1)*w->dilation > UINT32_MAX) return 0;
    const NSUInteger emb = (NSUInteger)tile.tokens*w->heads*w->row_width;
    const NSUInteger size = (NSUInteger)tile.tokens*tile.hidden;
    return aligned(floats(emb)) + aligned(floats(Q4_HC_STREAMS*size)) +
        aligned(floats(size)) + aligned(floats((NSUInteger)Q4_HC_STREAMS*tile.tokens));
}

static void ple_state(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_slice normalized,
                      hc_slice history, hc_slice destination, q4_u32 width, q4_u32 previous,
                      q4_u32 tokens, q4_u32 count) {
    const q4_u32 args[] = {width, previous, tokens, count};
    [enc setComputePipelineState:gpu->hc_ple_state];
    bind(enc,normalized,0); bind(enc,history,1); bind(enc,destination,2); ARG(args,3);
    threads(enc,gpu->hc_ple_state,width,count);
}

hc_slice hc_encode_ple(Q4HCMetal *gpu, id<MTLComputeCommandEncoder> enc, hc_tile tile,
                       const hc_ple_weights *w, hc_slice hidden, hc_ple_io io, hc_slice workspace) {
    if (!w) return hidden;
    const hc_slice invalid = {0};
    const NSUInteger scratch = hc_ple_workspace_bytes(tile,w);
    if (!gpu || !enc || !scratch || !fits(workspace,scratch,16)) return invalid;
    const q4_u32 width = tile.hidden*Q4_HC_STREAMS, embed = w->heads*w->row_width;
    const q4_u32 limit = (w->kernel-1)*w->dilation;
    const q4_u32 has_indices = io.indices.buffer != nil, has_mask = io.valid.buffer != nil;
    const q4_u32 evicted = tile.tokens > limit ? tile.tokens-limit : 0;
    const q4_u64 table_rows = w->rows.layout.affine.bits ? w->rows.layout.affine.rows : w->rows.layout.raw.shape[0];
    const NSUInteger wide = (NSUInteger)tile.tokens*width, requests = (NSUInteger)tile.tokens*w->heads;
    if (!table_rows || table_rows > UINT32_MAX || (!has_indices && table_rows < requests) ||
        (has_indices && !fits(io.indices,requests*sizeof(q4_u32),4)) || (has_mask && !fits(io.valid,tile.tokens,1)) ||
        io.previous > limit || (io.previous && !fits(io.history,floats((NSUInteger)io.previous*width),4)) ||
        (io.next_history.buffer && !fits(io.next_history,floats((NSUInteger)limit*width),4)) ||
        (io.evicted_history.buffer && (!limit || !evicted ||
            !fits(io.evicted_history,floats((NSUInteger)evicted*width),4))) ||
        (io.embedding.buffer && !fits(io.embedding,floats((NSUInteger)tile.tokens*embed),4)) ||
        (io.delta.buffer && !fits(io.delta,floats(wide),4)) || !fits(hidden,floats(wide),4) ||
        !fits(io.hidden_out,floats(wide),4) || !matrix_is(w->rows,(q4_u32)table_rows,w->row_width) ||
        !matrix_is(w->key,width,embed) || !matrix_is(w->value,tile.hidden,embed) ||
        !raw_is(w->norm_key,1,width,0,0) || !raw_is(w->norm_query,1,width,0,0) ||
        !raw_is(w->norm_conv,1,width,0,0) || !raw_is(w->conv,3,width,1,w->kernel)) return invalid;
    hc_slice embedding = take(&workspace,(NSUInteger)tile.tokens*embed);
    if (io.embedding.buffer) embedding = io.embedding;
    hc_slice key = take(&workspace,wide), value = take(&workspace,(NSUInteger)tile.tokens*tile.hidden);
    hc_slice gate = take(&workspace,(NSUInteger)tile.tokens*Q4_HC_STREAMS);
    const hc_slice normalized = key;  // key is dead after the gate dispatch
    const hc_slice mask = has_mask ? io.valid : hidden;
    const hc_slice history = io.previous ? io.history : hidden;
    const hc_ple_params p = {width,w->heads,w->row_width,w->kernel,w->dilation,io.previous,
                             has_mask,has_indices,io.delta.buffer != nil};
    [enc setComputePipelineState:gpu->hc_ple_gather];
    bind(enc,(hc_slice){w->rows.buffer,0},0); ARG(w->rows.layout,1);
    bind(enc,has_indices ? io.indices : hidden,2); bind(enc,embedding,3); ARG(p,4);
    threads(enc,gpu->hc_ple_gather,embed,tile.tokens);
    id<MTLComputePipelineState> const __strong *dense = dense_projectors(gpu, tile.tokens);
    if (!project(gpu,enc,dense,w->key,embedding,key,width,tile.tokens) ||
        !project(gpu,enc,dense,w->value,embedding,value,tile.hidden,tile.tokens)) return invalid;
    [enc setComputePipelineState:gpu->hc_ple_gate];
    bind(enc,key,0); bind(enc,hidden,1);
    bind(enc,(hc_slice){w->norm_key.buffer,0},2); ARG(w->norm_key.layout.raw,3);
    bind(enc,(hc_slice){w->norm_query.buffer,0},4); ARG(w->norm_query.layout.raw,5);
    bind(enc,gate,6); ARG(tile,7);
    groups(enc,gpu->hc_ple_gate,Q4_HC_STREAMS,tile.tokens);
    [enc setComputePipelineState:gpu->hc_ple_norm_value];
    bind(enc,value,0); bind(enc,gate,1); bind(enc,(hc_slice){w->norm_conv.buffer,0},2); ARG(w->norm_conv.layout.raw,3);
    bind(enc,mask,4); bind(enc,normalized,5); ARG(tile,6); ARG(p,7);
    groups(enc,gpu->hc_ple_norm_value,Q4_HC_STREAMS,tile.tokens);
    [enc setComputePipelineState:gpu->hc_ple_fuse];
    bind(enc,hidden,0); bind(enc,value,1); bind(enc,gate,2); bind(enc,normalized,3); bind(enc,history,4);
    bind(enc,(hc_slice){w->conv.buffer,0},5); ARG(w->conv.layout.raw,6); bind(enc,mask,7); bind(enc,io.hidden_out,8);
    bind(enc,io.delta.buffer ? io.delta : io.hidden_out,9); ARG(p,10);
    threads(enc,gpu->hc_ple_fuse,width,tile.tokens);
    if (limit && io.next_history.buffer)
        ple_state(gpu,enc,normalized,history,io.next_history,width,io.previous,tile.tokens,limit);
    if (io.evicted_history.buffer)
        ple_state(gpu,enc,normalized,history,io.evicted_history,width,0,evicted,evicted);
    return io.hidden_out;
}
#undef ARG
