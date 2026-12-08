#import "../../../src/kernels/hc_engram.h"
#include "../../../src/engram.h"
#include "../../diff/diff.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REQUIRE(t) do { if (!(t)) { fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,#t); exit(1); } } while (0)

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static Q4HCMetal *gpu;
static NSMutableArray<id<MTLBuffer>> *arena;

static hc_slice alloc_buffer(NSUInteger bytes) {
    id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    REQUIRE(b);
    [arena addObject:b];
    return (hc_slice){b,0};
}

static void *cpu(hc_slice s) { return (char *)s.buffer.contents+s.offset; }

static hc_slice upload(const void *data, NSUInteger bytes) {
    hc_slice s = alloc_buffer(bytes);
    memcpy(cpu(s),data,bytes);
    return s;
}

static hc_slice shifted(hc_slice s, NSUInteger bytes) { s.offset += bytes; return s; }

static void finish(id<MTLCommandBuffer> command, id<MTLComputeCommandEncoder> enc) {
    [enc endEncoding]; [command commit]; [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) NSLog(@"Metal: %@",command.error);
    REQUIRE(command.status == MTLCommandBufferStatusCompleted);
}

static fixture_tensor_view tensor(const fixture *f, const char *name) {
    fixture_tensor_view v;
    if (fixture_tensor(f,name,&v)) { fprintf(stderr,"missing tensor %s\n",name); exit(1); }
    return v;
}

static fixture_tensor_view suffix(const fixture *f, const char *base, const char *tail) {
    char key[256];
    REQUIRE(snprintf(key,sizeof key,"%s%s",base,tail) > 0);
    return tensor(f,key);
}

static hc_weight raw(const fixture *f, const char *base, const char *tail) {
    fixture_tensor_view v = suffix(f,base,tail);
    v.tensor.range.offset = 0;
    return (hc_weight){upload(v.data,v.tensor.range.bytes).buffer,{.raw=v.tensor}};
}

static hc_weight affine_weight(const fixture *f, const char *base, const char *tail) {
    char key[256];
    REQUIRE(snprintf(key,sizeof key,"%s%s",base,tail) > 0);
    const fixture_tensor_view q = suffix(f,key,".q"), s = suffix(f,key,".scale"), b = suffix(f,key,".bias");
    REQUIRE(q.tensor.dtype == Q4_DTYPE_U8 && s.tensor.dtype == Q4_DTYPE_F16 && b.tensor.dtype == Q4_DTYPE_F16);
    const q4_u32 rows = (q4_u32)q.tensor.shape[0], cols = (q4_u32)s.tensor.shape[1]*Q4_GROUP_SIZE;
    REQUIRE(rows && cols && q.tensor.rank == 2 && s.tensor.rank == 2 && b.tensor.rank == 2);
    REQUIRE(s.tensor.shape[0] == rows && b.tensor.shape[0] == rows && b.tensor.shape[1] == s.tensor.shape[1]);
    const q4_u32 bits = (q4_u32)(q.tensor.shape[1]*8/cols);
    const size_t qb = q.tensor.range.bytes, sb = s.tensor.range.bytes, bb = b.tensor.range.bytes;
    hc_slice dst = alloc_buffer(qb+sb+bb);
    memcpy(cpu(dst),q.data,qb); memcpy(cpu(shifted(dst,qb)),s.data,sb); memcpy(cpu(shifted(dst,qb+sb)),b.data,bb);
    return (hc_weight){dst.buffer,{.affine={rows,cols,bits,Q4_GROUP_SIZE,{0,qb},{qb,sb},{qb+sb,bb}}}};
}

static hc_mix_weights mix_weights(const fixture *f, q4_u32 layer, const char *block) {
    char base[96];
    REQUIRE(snprintf(base,sizeof base,"layers.%u.%s_hyper_connection.",layer,block) > 0);
    hc_mix_weights w = {
        .norm = raw(f,base,"hc_norm.weight"),
        .down = affine_weight(f,base,"input_mix_weight_down.weight"),
        .up = affine_weight(f,base,"input_mix_weight_up.weight"),
        .inject = affine_weight(f,base,"block_inject_weight.weight"),
    };
    w.rank = w.down.layout.affine.rows;
    return w;
}

static void exact(const char *name, fixture_tensor_view v, const void *data, size_t bytes, q4_u32 type) {
    if (v.tensor.range.bytes != bytes || v.tensor.dtype != type || memcmp(v.data,data,bytes)) {
        fprintf(stderr,"%s did not match exactly\n",name); exit(1);
    }
}

static void parity(const char *name, const float *got, const float *want, size_t n, double max, double rel) {
    double ab = 0.0, err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double err = (double)got[i]-want[i];
        REQUIRE(isfinite(err));
        ab = fmax(ab,fabs(err)); err2 += err*err; ref2 += (double)want[i]*want[i];
    }
    const double l2 = ref2 ? sqrt(err2/ref2) : sqrt(err2);
    printf("%s: candidate vs packed maxabs=%.9g rel_l2=%.9g\n",name,ab,l2);
    REQUIRE(ab <= max && l2 <= rel);
}

static void stage(const fixture *f, const char *name, hc_slice got, size_t n, double max, double rel) {
    const fixture_tensor_view v = tensor(f,name);
    REQUIRE(v.tensor.dtype == Q4_DTYPE_F32 && v.tensor.range.bytes == n*sizeof(float));
    parity(name,cpu(got),v.data,n,max,rel);
}

static void drift(const char *name, hc_slice got, fixture_tensor_view packed, fixture_tensor_view source,
                  double max, double rel, double point) {
    REQUIRE(source.tensor.rank == 2 && packed.tensor.dtype == Q4_DTYPE_F32);
    /* Packed capture has a singleton batch; source slice drops it. */
    if (packed.tensor.rank == 3) {
        REQUIRE(packed.tensor.shape[0] == 1);
        packed.tensor.rank = 2;
        for (size_t i = 0; i < 2; ++i) {
            packed.tensor.shape[i] = packed.tensor.shape[i+1];
            packed.tensor.strides[i] = packed.tensor.strides[i+1];
        }
    }
    const fixture_tensor_view candidate = {packed.tensor,cpu(got)};
    const diff_metrics budget = {max,rel,point};
    diff_report r;
    char err[256];
    const int rc = diff_layer(&candidate,&packed,&source,1e-3,&budget,&r,err,sizeof err);
    if (rc) fprintf(stderr,"%s: %s\n",name,err);
    REQUIRE(rc != DIFF_INPUT);
    printf("%s: candidate vs packed maxabs=%.9g rel_l2=%.9g; packed vs BF16 maxabs=%.9g rel_l2=%.9g\n",
           name,r.kernel_math.maxabs,r.kernel_math.rel_l2,r.quant_drift.maxabs,r.quant_drift.rel_l2);
    REQUIRE(rc == DIFF_OK);
}

static void hash_edges(void) {
    const int64_t mult[] = {3,5,7}, vocab[] = {13,17}, offsets[] = {0,13};
    const engram_hash_spec s = {3,1,11,mult,vocab,offsets};
    const int64_t tokens[] = {2,0,3,11,4,5}, history[] = {8,9}, missing[] = {8,-1};
    const q4_u8 valid[] = {1,0,1,1,1,1};
    const int64_t expect[][3] = {{2,9,8},{11,2,9},{3,11,11},{11,3,11},{4,11,11},{5,4,11}};
    int64_t rows[12];
    REQUIRE(engram_hash_rows(&s,tokens,6,history,2,valid,rows) == PACKFMT_OK);
    for (size_t i = 0; i < 6; ++i) {
        const int64_t bigram = (expect[i][0]*3) ^ (expect[i][1]*5);
        REQUIRE(rows[2*i] == bigram%13 && rows[2*i+1] == 13+(bigram^(expect[i][2]*7))%17);
    }
    REQUIRE(engram_hash_rows(&s,tokens,1,missing,2,NULL,rows) == PACKFMT_OK);
    REQUIRE(rows[0] == ((2*3)^(11*5))%13 && rows[1] == 13+((2*3)^(11*5)^(11*7))%17);
    const int64_t requested[] = {11,21}, available[] = {10,11,22};
    q4_u32 indices[2];
    REQUIRE(engram_sparse_indices(requested,2,available,3,indices) == PACKFMT_NOT_FOUND);
}

static void pack_edges(const char *path) {
    packfmt *pack;
    char err[256];
    const int rc = packfmt_open(path,&pack,err,sizeof err);
    if (rc) fprintf(stderr,"pack: %s\n",err);
    REQUIRE(rc == PACKFMT_OK);
    const int64_t rows[] = {56,119,55,60,59,56};
    const q4_u32 n = sizeof rows/sizeof rows[0];
    q4_u8 batch[sizeof rows/sizeof rows[0]*72];
    q4_affine_view a;
    q4_tensor_view raw_view;
    REQUIRE(engram_row_batch_bytes(n,128,4) == sizeof batch);
    REQUIRE(engram_read_pack_rows(pack,1,rows,n,128,4,batch,sizeof batch,&a,&raw_view) == PACKFMT_OK);
    REQUIRE(a.rows == n && a.cols == 128 && a.bits == 4 && a.group == 64 && !raw_view.dtype);
    REQUIRE(a.q.offset == 0 && a.scale.offset == n*64 && a.bias.offset == n*68);
    for (q4_u32 i = 0; i < n; ++i) {
        for (size_t j = 0; j < 64; ++j) REQUIRE(batch[a.q.offset+i*64+j] == rows[i]);
        for (size_t j = 0; j < 4; ++j) {
            REQUIRE(batch[a.scale.offset+i*4+j] == rows[i]+1);
            REQUIRE(batch[a.bias.offset+i*4+j] == rows[i]+2);
        }
    }
    REQUIRE(engram_read_pack_rows(pack,2,rows,n,128,4,batch,sizeof batch,&a,&raw_view) == PACKFMT_NOT_FOUND);
    packfmt_close(pack);
}

static hc_slice run_ple(const fixture *f, const fixture *packed, hc_tile t, hc_slice hidden) {
    const char *base = "layers.1.ple.";
    const fixture_tensor_view token = tensor(f,"in.input_ids");
    const fixture_tensor_view ids = suffix(f,base,"ple_embedding.ngram_embedding.rows.ids");
    const engram_hash_spec spec = {3,8,248044,  /* released text config, EOS */
        suffix(f,base,"ple_embedding.layer_multipliers").data,
        suffix(f,base,"ple_embedding.ngram_heads_vocab_sizes").data,
        suffix(f,base,"ple_embedding.ngram_heads_offsets").data};
    const q4_u32 heads = (spec.ngram_size-1)*spec.heads_per_ngram, split = t.tokens/2;
    const size_t n = (size_t)t.tokens*heads;
    REQUIRE(t.tokens >= 4);
    int64_t *rows = malloc(n*sizeof(*rows)), *chunked = malloc(n*sizeof(*rows));
    q4_u32 *indices = malloc(n*sizeof(*indices));
    REQUIRE(rows && chunked && indices);
    const int64_t *tokens = token.data;
    REQUIRE(engram_hash_rows(&spec,tokens,t.tokens,NULL,0,NULL,rows) == PACKFMT_OK);
    exact("L01 source hash",tensor(f,"in.ple_ngram_ids"),rows,n*sizeof(*rows),Q4_DTYPE_I64);
    exact("packed ple.embedding.in",tensor(packed,"ple.embedding.in"),tokens,t.tokens*sizeof(*tokens),Q4_DTYPE_I64);
    exact("packed ple.rows.in",tensor(packed,"ple.rows.in"),rows,n*sizeof(*rows),Q4_DTYPE_I64);
    REQUIRE(engram_hash_rows(&spec,tokens,split,NULL,0,NULL,chunked) == PACKFMT_OK);
    REQUIRE(engram_hash_rows(&spec,tokens+split,t.tokens-split,tokens,split,NULL,chunked+split*heads) == PACKFMT_OK);
    REQUIRE(!memcmp(rows,chunked,n*sizeof(*rows)));
    REQUIRE(engram_sparse_indices(rows,n,ids.data,(q4_u32)ids.tensor.shape[0],indices) == PACKFMT_OK);
    const hc_slice lookup = upload(indices,n*sizeof(*indices));
    free(indices); free(chunked); free(rows);
    const hc_ple_weights w = {
        .rows = affine_weight(f,base,"ple_embedding.ngram_embedding.rows"),
        .key = affine_weight(f,base,"key_proj.weight"), .value = affine_weight(f,base,"value_proj.weight"),
        .norm_key = raw(f,base,"norm_key.weight"), .norm_query = raw(f,base,"norm_query.weight"),
        .norm_conv = raw(f,base,"norm_conv.weight"), .conv = raw(f,base,"conv1d.weight"),
        .heads = heads, .row_width = 128, .kernel = 4, .dilation = spec.ngram_size,
    };
    const q4_u32 width = t.hidden*Q4_HC_STREAMS, history_count = (w.kernel-1)*w.dilation;
    const size_t wide = (size_t)t.tokens*width, embedding = n*w.row_width;
    const size_t history_bytes = (size_t)history_count*width*sizeof(float);
    const hc_slice scratch = alloc_buffer(hc_ple_workspace_bytes(t,&w));
    const hc_ple_io io = {.indices=lookup, .hidden_out=alloc_buffer(wide*sizeof(float)),
        .embedding=alloc_buffer(embedding*sizeof(float)), .delta=alloc_buffer(wide*sizeof(float)),
        .next_history=alloc_buffer(history_bytes)};
    const hc_slice chunk_out = alloc_buffer(wide*sizeof(float)), mid_history = alloc_buffer(history_bytes);
    const hc_slice last_history = alloc_buffer(history_bytes), masked = alloc_buffer(wide*sizeof(float));
    const hc_slice mask = alloc_buffer(t.tokens);
    memset(cpu(mask),0,t.tokens);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    REQUIRE(hc_encode_ple(gpu,enc,t,&w,hidden,io,scratch).buffer == io.hidden_out.buffer);
    hc_tile chunk = t;
    chunk.tokens = split;
    REQUIRE(hc_encode_ple(gpu,enc,chunk,&w,hidden,(hc_ple_io){.indices=lookup,.hidden_out=chunk_out,
                          .next_history=mid_history},scratch).buffer == chunk_out.buffer);
    chunk.tokens = t.tokens-split;
    const NSUInteger offset = (NSUInteger)split*width*sizeof(float);
    REQUIRE(hc_encode_ple(gpu,enc,chunk,&w,shifted(hidden,offset),(hc_ple_io){
                .indices=shifted(lookup,split*heads*sizeof(q4_u32)),.history=mid_history,.previous=history_count,
                .hidden_out=shifted(chunk_out,offset),.next_history=last_history},scratch).buffer == chunk_out.buffer);
    REQUIRE(hc_encode_ple(gpu,enc,t,&w,hidden,(hc_ple_io){.indices=lookup,.valid=mask,
                          .hidden_out=masked},scratch).buffer == masked.buffer);
    finish(cb,enc);
    exact("packed ple.in",tensor(packed,"ple.in"),cpu(hidden),wide*sizeof(float),Q4_DTYPE_F32);
    exact("packed ple.rows.out",tensor(packed,"ple.rows.out"),cpu(io.embedding),embedding*sizeof(float),Q4_DTYPE_F32);
    exact("packed ple.embedding.out",tensor(packed,"ple.embedding.out"),cpu(io.embedding),embedding*sizeof(float),Q4_DTYPE_F32);
    exact("source independent pref.ple_embeddings",tensor(f,"pref.ple_embeddings"),cpu(io.embedding),embedding*sizeof(float),Q4_DTYPE_F32);
    drift("L01 PLE rows",io.embedding,tensor(packed,"ple.embedding.out"),tensor(f,"ref.ple_embeddings"),0,0,0);
    stage(packed,"ple.out",io.delta,wide,3e-4,2e-5);
    stage(packed,"hc.attn.in",io.hidden_out,wide,3e-4,2e-5);
    REQUIRE(!memcmp(cpu(masked),cpu(hidden),wide*sizeof(float)));
    REQUIRE(!memcmp(cpu(chunk_out),cpu(io.hidden_out),wide*sizeof(float)));
    REQUIRE(!memcmp(cpu(last_history),cpu(io.next_history),history_bytes));
    printf("L01: exact hash, sparse row decode, mask and split with convolution history\n");
    return io.hidden_out;
}

static void run_layer(q4_u32 n) {
    char dir[64], ref_dir[64], err[256];
    REQUIRE(snprintf(dir,sizeof dir,"phase2/fixtures/L%02u",n) > 0);
    REQUIRE(snprintf(ref_dir,sizeof ref_dir,"phase2/oracle/results/L%02u",n) > 0);
    fixture *f, *packed;
    int rc = fixture_open(dir,&f,err,sizeof err);
    if (rc) fprintf(stderr,"%s: %s\n",dir,err);
    REQUIRE(!rc);
    rc = fixture_open(ref_dir,&packed,err,sizeof err);
    if (rc) fprintf(stderr,"%s: %s\n",ref_dir,err);
    REQUIRE(!rc);
    const fixture_identity a = fixture_get_identity(f), b = fixture_get_identity(packed);
    REQUIRE(a.layer == n && b.layer == n && !memcmp(a.pack_id,b.pack_id,sizeof a.pack_id));
    printf("L%02u\n",n);
    const fixture_tensor_view entry = tensor(f,"in.hidden");
    REQUIRE(entry.tensor.dtype == Q4_DTYPE_BF16 && entry.tensor.rank == 2 && entry.tensor.shape[1]%Q4_HC_STREAMS == 0);
    const hc_tile t = {(q4_u32)entry.tensor.shape[0],(q4_u32)entry.tensor.shape[1]/Q4_HC_STREAMS,1e-6f};
    const size_t mixed = (size_t)t.tokens*t.hidden, wide = mixed*Q4_HC_STREAMS, inject = t.tokens*Q4_HC_STREAMS;
    const hc_slice hidden = alloc_buffer(wide*sizeof(float));
    for (size_t i = 0; i < wide; ++i) {
        const uint32_t bits = (uint32_t)((const uint16_t *)entry.data)[i] << 16;
        memcpy((float *)cpu(hidden)+i,&bits,sizeof bits);
    }
    exact("packed layer.in",tensor(packed,"layer.in"),cpu(hidden),wide*sizeof(float),Q4_DTYPE_F32);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    hc_slice residual;
    if (n == 1) residual = run_ple(f,packed,t,hidden);
    else {
        fixture_tensor_view absent;
        REQUIRE(fixture_tensor(f,"in.ple_ngram_ids",&absent) == FIXTURE_NOT_FOUND);
        REQUIRE(fixture_tensor(packed,"ple.in",&absent) == FIXTURE_NOT_FOUND);
        residual = hc_encode_ple(gpu,enc,t,NULL,hidden,(hc_ple_io){0},(hc_slice){0});
        REQUIRE(residual.buffer == hidden.buffer && residual.offset == hidden.offset);
        exact("L02 PLE bypass vs captured hc.attn.in",tensor(packed,"hc.attn.in"),cpu(residual),wide*sizeof(float),Q4_DTYPE_F32);
        puts("L02: exact no-PLE bypass");
    }
    const hc_mix_weights attn = mix_weights(f,n,"attn"), mlp = mix_weights(f,n,"mlp");
    const hc_slice scratch = alloc_buffer(MAX(hc_mix_workspace_bytes(t,attn.rank),hc_mix_workspace_bytes(t,mlp.rank)));
    const hc_slice attn_mix = alloc_buffer(mixed*sizeof(float)), attn_inject = alloc_buffer(inject*sizeof(float));
    const hc_slice mlp_mix = alloc_buffer(mixed*sizeof(float)), mlp_inject = alloc_buffer(inject*sizeof(float));
    const hc_slice after_attn = alloc_buffer(wide*sizeof(float)), out = alloc_buffer(wide*sizeof(float));
    const fixture_tensor_view attn_block = tensor(packed,"attn.out"), mlp_block = tensor(packed,"moe.out");
    REQUIRE(attn_block.tensor.dtype == Q4_DTYPE_F32 && mlp_block.tensor.dtype == Q4_DTYPE_F32 &&
            attn_block.tensor.range.bytes == mixed*sizeof(float) && mlp_block.tensor.range.bytes == mixed*sizeof(float));
    const hc_slice attn_output = upload(attn_block.data,attn_block.tensor.range.bytes);
    const hc_slice mlp_output = upload(mlp_block.data,mlp_block.tensor.range.bytes);
    REQUIRE(hc_encode_mix(gpu,enc,t,&attn,residual,attn_mix,attn_inject,scratch));
    REQUIRE(hc_encode_combine(gpu,enc,t,residual,attn_output,attn_inject,after_attn));
    REQUIRE(hc_encode_mix(gpu,enc,t,&mlp,after_attn,mlp_mix,mlp_inject,scratch));
    REQUIRE(hc_encode_combine(gpu,enc,t,after_attn,mlp_output,mlp_inject,out));
    finish(cb,enc);
    stage(packed,"hc.attn.out.0",attn_mix,mixed,3e-4,2e-5);
    stage(packed,"hc.attn.out.1",residual,wide,3e-4,2e-5);
    stage(packed,"hc.attn.out.2",attn_inject,inject,3e-4,2e-5);
    stage(packed,"hc.mlp.in",after_attn,wide,3e-4,2e-5);
    stage(packed,"hc.mlp.out.0",mlp_mix,mixed,3e-4,2e-5);
    stage(packed,"hc.mlp.out.1",after_attn,wide,3e-4,2e-5);
    stage(packed,"hc.mlp.out.2",mlp_inject,inject,3e-4,2e-5);
    drift("HC combine with captured attention/MoE block outputs",out,tensor(packed,"layer.out"),tensor(f,"ref.hidden"),3e-4,2e-5,1e-2);
    fixture_close(packed); fixture_close(f);
    [arena removeAllObjects];
}

int main(int argc, char **argv) {
    @autoreleasepool {
        REQUIRE(argc == 3);
        hash_edges(); pack_edges(argv[2]);
        device = MTLCreateSystemDefaultDevice(); REQUIRE(device);
        queue = [device newCommandQueue]; REQUIRE(queue);
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
        if (!library) NSLog(@"Metal library: %@",error);
        REQUIRE(library);
        gpu = [[Q4HCMetal alloc] initWithDevice:device library:library error:&error];
        if (!gpu) NSLog(@"Metal pipelines: %@",error);
        REQUIRE(gpu);
        printf("Metal device: %s\n",device.name.UTF8String);
        arena = [NSMutableArray array];
        run_layer(1); run_layer(2);
    }
    return 0;
}
