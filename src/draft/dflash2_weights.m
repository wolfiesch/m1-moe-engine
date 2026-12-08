#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "dflash2_weights.h"

const int32_t DFLASH2_TARGET_LAYER_IDS[DFLASH2_NUM_TAPS] = {19, 23, 27, 31, 35};

/* ---- the pinned tensor table: checkpoint name -> shape -> member of dflash2_model_weights ---- */

typedef struct {
    const char *suffix; /* name; "layers.%d." prefix is added for per-layer entries */
    int layer;          /* 1 = per layer */
    uint32_t rank;
    uint64_t shape[3];
    size_t offset;      /* offsetof(dflash2_model_weights, ...) for layer 0 or the global tensor */
} entry;

#define G(n, r, s0, s1, s2, member) \
    {n, 0, r, {s0, s1, s2}, offsetof(dflash2_model_weights, member)}
#define L(n, r, s0, s1, s2, member) \
    {n, 1, r, {s0, s1, s2}, offsetof(dflash2_model_weights, layer[0].member)}

static const entry TABLE[] = {
    G("fc.weight", 2, DFLASH2_HIDDEN, DFLASH2_FEATURES, 0, fc),
    G("hidden_norm.weight", 1, DFLASH2_HIDDEN, 0, 0, hidden_norm),
    G("norm.weight", 1, DFLASH2_HIDDEN, 0, 0, final_norm),
    G("candidate_selector.hidden_projection.weight", 2, DFLASH2_SELECTOR_RANK, DFLASH2_HIDDEN, 0,
      selector_hidden),
    G("candidate_selector.predecessor_codebook", 2, DFLASH2_VOCAB, DFLASH2_SELECTOR_RANK, 0, predecessor),
    G("candidate_selector.successor_codebook", 2, DFLASH2_VOCAB, DFLASH2_SELECTOR_RANK, 0, successor),
    L("attention_conv.base_kernel", 3, 2, DFLASH2_CONV_TAPS, DFLASH2_HIDDEN, attn_conv_base),
    L("attention_conv.kernel_projection.weight", 2, DFLASH2_CONV_COEF_ROWS, DFLASH2_HIDDEN, 0, attn_conv_proj),
    L("mlp_conv.base_kernel", 3, 2, DFLASH2_CONV_TAPS, DFLASH2_HIDDEN, mlp_conv_base),
    L("mlp_conv.kernel_projection.weight", 2, DFLASH2_CONV_COEF_ROWS, DFLASH2_HIDDEN, 0, mlp_conv_proj),
    L("input_layernorm.weight", 1, DFLASH2_HIDDEN, 0, 0, input_norm),
    L("post_attention_layernorm.weight", 1, DFLASH2_HIDDEN, 0, 0, post_attn_norm),
    L("self_attn.q_proj.weight", 2, DFLASH2_Q_WIDTH, DFLASH2_HIDDEN, 0, q_proj),
    L("self_attn.k_proj.weight", 2, DFLASH2_KV_WIDTH, DFLASH2_HIDDEN, 0, k_proj),
    L("self_attn.v_proj.weight", 2, DFLASH2_KV_WIDTH, DFLASH2_HIDDEN, 0, v_proj),
    L("self_attn.o_proj.weight", 2, DFLASH2_HIDDEN, DFLASH2_Q_WIDTH, 0, o_proj),
    L("self_attn.q_norm.weight", 1, DFLASH2_HEAD_DIM, 0, 0, q_norm),
    L("self_attn.k_norm.weight", 1, DFLASH2_HEAD_DIM, 0, 0, k_norm),
    L("mlp.gate_proj.weight", 2, DFLASH2_FFN, DFLASH2_HIDDEN, 0, gate_proj),
    L("mlp.up_proj.weight", 2, DFLASH2_FFN, DFLASH2_HIDDEN, 0, up_proj),
    L("mlp.down_proj.weight", 2, DFLASH2_HIDDEN, DFLASH2_FFN, 0, down_proj),
};
#define TABLE_N ((int)(sizeof TABLE / sizeof TABLE[0]))

typedef struct {
    char names[DFLASH2_TENSOR_COUNT][96]; /* backs dflash2_tensor.name */
    int n_names;
    const dflash2_tensor *sorted[DFLASH2_TENSOR_COUNT];
} impl_t;

static int fail(char *err, size_t n, const char *fmt, ...) {
    if (err && n) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, n, fmt, ap);
        va_end(ap);
    }
    return -1;
}

static dflash2_tensor *slot(dflash2_model_weights *m, const entry *e, int layer) {
    size_t off = e->offset;
    if (e->layer) off += (size_t)layer * sizeof(dflash2_layer_weights);
    return (dflash2_tensor *)((char *)m + off);
}

static int num_eq(id v, double want) {
    return [v isKindOfClass:[NSNumber class]] && [(NSNumber *)v doubleValue] == want;
}

#define REQ(cond, ...)                                  \
    do {                                                \
        if (!(cond)) return fail(err, en, __VA_ARGS__); \
    } while (0)

static int check_config(NSString *dir, char *err, size_t en) {
    NSData *raw = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"config.json"]];
    REQ(raw, "config.json missing in %s", dir.UTF8String);
    NSError *je = nil;
    NSDictionary *c = [NSJSONSerialization JSONObjectWithData:raw options:0 error:&je];
    REQ([c isKindOfClass:[NSDictionary class]], "config.json is not a JSON object");
    NSDictionary *d = c[@"dflash_config"];
    REQ([d isKindOfClass:[NSDictionary class]], "config.json: no dflash_config");
    NSArray *arch = c[@"architectures"];
    REQ([arch isKindOfClass:[NSArray class]] && arch.count == 1 &&
            [arch[0] isEqual:@"DFlash2DraftModel"],
        "config.json: architectures != [DFlash2DraftModel]");
    static const struct { const char *key; double want; } top[] = {
        {"hidden_size", DFLASH2_HIDDEN},          {"num_hidden_layers", DFLASH2_LAYERS},
        {"num_attention_heads", DFLASH2_HEADS},   {"num_key_value_heads", DFLASH2_KV_HEADS},
        {"head_dim", DFLASH2_HEAD_DIM},           {"intermediate_size", DFLASH2_FFN},
        {"vocab_size", DFLASH2_VOCAB},            {"draft_vocab_size", DFLASH2_VOCAB},
        {"block_size", DFLASH2_BLOCK},            {"sliding_window", DFLASH2_WINDOW},
        {"rms_norm_eps", DFLASH2_RMS_EPS},        {"rope_theta", DFLASH2_ROPE_THETA},
        {"partial_rotary_factor", 1.0},
    };
    for (size_t i = 0; i < sizeof top / sizeof top[0]; i++)
        REQ(num_eq(c[@(top[i].key)], top[i].want), "config.json: %s != %g", top[i].key, top[i].want);
    static const struct { const char *key; double want; } nested[] = {
        {"block_size", DFLASH2_BLOCK},          {"mask_token_id", DFLASH2_MASK_TOKEN_ID},
        {"conv_kernel_size", DFLASH2_CONV_TAPS}, {"conv_group_size", DFLASH2_CONV_GROUP},
        {"selector_rank", DFLASH2_SELECTOR_RANK}, {"selector_top_k", DFLASH2_SELECTOR_TOP_K},
        {"output_multiplier", 1.0},
    };
    for (size_t i = 0; i < sizeof nested / sizeof nested[0]; i++)
        REQ(num_eq(d[@(nested[i].key)], nested[i].want), "config.json: dflash_config.%s != %g",
            nested[i].key, nested[i].want);
    NSArray *ids = d[@"target_layer_ids"];
    REQ([ids isKindOfClass:[NSArray class]] && ids.count == DFLASH2_NUM_TAPS,
        "config.json: target_layer_ids length");
    for (int i = 0; i < DFLASH2_NUM_TAPS; i++)
        REQ(num_eq(ids[i], DFLASH2_TARGET_LAYER_IDS[i]), "config.json: target_layer_ids[%d] != %d", i,
            DFLASH2_TARGET_LAYER_IDS[i]);
    REQ(d[@"final_logit_softcapping"] == nil || [d[@"final_logit_softcapping"] isKindOfClass:[NSNull class]],
        "config.json: final_logit_softcapping must be null");
    REQ([c[@"is_causal"] isEqual:@YES], "config.json: is_causal must be true (block-causal draft)");
    REQ([c[@"tie_word_embeddings"] isEqual:@NO], "config.json: tie_word_embeddings must be false");
    REQ([c[@"is_neox_style"] isEqual:@YES], "config.json: rope must be neox style");
    NSArray *lt = c[@"layer_types"];
    REQ([lt isKindOfClass:[NSArray class]] && lt.count == DFLASH2_LAYERS, "config.json: layer_types length");
    for (NSString *t in lt)
        REQ([t isEqual:@"sliding_attention"], "config.json: every layer must be sliding_attention");
    REQ([d[@"attention_mode"] isEqual:@"gqa"], "config.json: attention_mode != gqa");
    return 0;
}

static int check_header(const uint8_t *map, uint64_t file_bytes, dflash2_weights *out, impl_t *im,
                        char *err, size_t en) {
    uint64_t hn;
    memcpy(&hn, map, 8); /* little-endian host */
    REQ(hn == DFLASH2_HEADER_BYTES, "safetensors header length %llu != %d", (unsigned long long)hn,
        DFLASH2_HEADER_BYTES);
    NSData *hd = [NSData dataWithBytesNoCopy:(void *)(map + 8) length:(NSUInteger)hn freeWhenDone:NO];
    NSError *je = nil;
    NSDictionary *h = [NSJSONSerialization JSONObjectWithData:hd options:0 error:&je];
    REQ([h isKindOfClass:[NSDictionary class]], "safetensors header is not JSON");
    uint64_t data_bytes = file_bytes - DFLASH2_DATA_OFFSET;
    int seen = 0;
    dflash2_model_weights *m = &out->model;
    for (int layer = -1; layer < DFLASH2_LAYERS; layer++) {
        for (int t = 0; t < TABLE_N; t++) {
            const entry *e = &TABLE[t];
            if ((layer < 0) == (e->layer != 0)) continue;
            char name[160];
            if (e->layer) snprintf(name, sizeof name, "layers.%d.%s", layer, e->suffix);
            else snprintf(name, sizeof name, "%s", e->suffix);
            NSDictionary *info = h[@(name)];
            REQ([info isKindOfClass:[NSDictionary class]], "tensor missing: %s", name);
            REQ([info[@"dtype"] isEqual:@"BF16"], "%s: dtype %s != BF16", name,
                [[info[@"dtype"] description] UTF8String]);
            NSArray *shape = info[@"shape"];
            REQ([shape isKindOfClass:[NSArray class]] && shape.count == e->rank, "%s: rank", name);
            uint64_t elements = 1;
            for (uint32_t i = 0; i < e->rank; i++) {
                REQ(num_eq(shape[i], (double)e->shape[i]), "%s: shape[%u] != %llu", name, i,
                    (unsigned long long)e->shape[i]);
                elements *= e->shape[i];
            }
            NSArray *off = info[@"data_offsets"];
            REQ([off isKindOfClass:[NSArray class]] && off.count == 2, "%s: data_offsets", name);
            uint64_t b = [off[0] unsignedLongLongValue], en2 = [off[1] unsignedLongLongValue];
            REQ(en2 >= b && en2 <= data_bytes && en2 - b == elements * 2, "%s: data_offsets size", name);
            REQ(((DFLASH2_DATA_OFFSET + b) & 15) == 0, "%s: offset not 16-byte aligned", name);
            dflash2_tensor *dst = slot(m, e, layer < 0 ? 0 : layer);
            REQ(im->n_names < DFLASH2_TENSOR_COUNT && strlen(name) < sizeof im->names[0], "name table overflow");
            memcpy(im->names[im->n_names], name, strlen(name) + 1);
            dst->name = im->names[im->n_names++];
            dst->rank = e->rank;
            memcpy(dst->shape, e->shape, sizeof dst->shape);
            dst->elements = elements;
            dst->file_offset = DFLASH2_DATA_OFFSET + b;
            dst->nbytes = elements * 2;
            dst->bf16 = (const uint16_t *)(map + dst->file_offset);
            seen++;
        }
    }
    REQ(seen == DFLASH2_TENSOR_COUNT, "table covers %d tensors, expected %d", seen, DFLASH2_TENSOR_COUNT);
    NSUInteger keys = h.count - (h[@"__metadata__"] ? 1 : 0);
    REQ(keys == DFLASH2_TENSOR_COUNT, "header lists %lu tensors, expected %d", (unsigned long)keys,
        DFLASH2_TENSOR_COUNT);
    /* gap-free, non-overlapping, covering the whole data section */
    int n = 0;
    for (int layer = -1; layer < DFLASH2_LAYERS; layer++)
        for (int t = 0; t < TABLE_N; t++) {
            const entry *e = &TABLE[t];
            if ((layer < 0) == (e->layer != 0)) continue;
            im->sorted[n++] = slot(m, e, layer < 0 ? 0 : layer);
        }
    for (int i = 1; i < n; i++) /* insertion sort by file offset */
        for (int j = i; j > 0 && im->sorted[j]->file_offset < im->sorted[j - 1]->file_offset; j--) {
            const dflash2_tensor *x = im->sorted[j];
            im->sorted[j] = im->sorted[j - 1];
            im->sorted[j - 1] = x;
        }
    uint64_t cursor = DFLASH2_DATA_OFFSET;
    for (int i = 0; i < n; i++) {
        REQ(im->sorted[i]->file_offset == cursor, "%s: gap or overlap at offset %llu", im->sorted[i]->name,
            (unsigned long long)cursor);
        cursor += im->sorted[i]->nbytes;
    }
    REQ(cursor == file_bytes, "tensors end at %llu, file is %llu bytes", (unsigned long long)cursor,
        (unsigned long long)file_bytes);
    return 0;
}

static int verify_sha256(const uint8_t *map, uint64_t bytes, char *err, size_t en) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    for (uint64_t off = 0; off < bytes;) {
        uint64_t n = bytes - off < (64u << 20) ? bytes - off : (64u << 20);
        CC_SHA256_Update(&ctx, map + off, (CC_LONG)n);
        off += n;
    }
    uint8_t d[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(d, &ctx);
    char hex[65];
    for (int i = 0; i < 32; i++) snprintf(hex + 2 * i, 3, "%02x", d[i]);
    REQ(strcmp(hex, DFLASH2_SOURCE_SHA256) == 0, "sha256 %s != pinned %s", hex, DFLASH2_SOURCE_SHA256);
    return 0;
}

int dflash2_weights_open(const char *dir, unsigned flags, dflash2_weights *out, char *err, size_t en) {
    if (!out) return fail(err, en, "out is NULL");
    memset(out, 0, sizeof *out);
    if (!dir) return fail(err, en, "dir is NULL");
    int rc = -1;
    @autoreleasepool {
        NSString *d = @(dir);
        char path[4096];
        snprintf(path, sizeof path, "%s/model.safetensors", dir);
        int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return fail(err, en, "%s: cannot open", path);
        struct stat st;
        if (fstat(fd, &st) || !S_ISREG(st.st_mode)) {
            close(fd);
            return fail(err, en, "%s: not a regular file", path);
        }
        if ((uint64_t)st.st_size != DFLASH2_FILE_BYTES) {
            close(fd);
            return fail(err, en, "%s: %lld bytes, pinned file is %d", path, (long long)st.st_size,
                        DFLASH2_FILE_BYTES);
        }
        size_t page = (size_t)getpagesize();
        size_t map_bytes = ((size_t)st.st_size + page - 1) / page * page;
        void *map = mmap(NULL, map_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (map == MAP_FAILED) return fail(err, en, "%s: mmap failed", path);
        impl_t *im = (impl_t *)calloc(1, sizeof *im);
        if (!im) {
            munmap(map, map_bytes);
            return fail(err, en, "out of memory");
        }
        out->file = (const uint8_t *)map;
        out->file_bytes = (uint64_t)st.st_size;
        out->map_bytes = map_bytes;
        out->impl = im;
        rc = check_config(d, err, en);
        if (!rc) rc = check_header(out->file, out->file_bytes, out, im, err, en);
        if (!rc && (flags & DFLASH2_OPEN_VERIFY_SHA256)) rc = verify_sha256(out->file, out->file_bytes, err, en);
        if (rc) {
            dflash2_weights_close(out);
            memset(out, 0, sizeof *out);
        }
    }
    return rc;
}

void dflash2_weights_close(dflash2_weights *w) {
    if (!w || !w->file) return;
    impl_t *im = (impl_t *)w->impl;
    free(im);
    munmap((void *)w->file, w->map_bytes);
    memset(w, 0, sizeof *w);
}

const dflash2_tensor *dflash2_weights_at(const dflash2_weights *w, int index) {
    if (!w || !w->impl || index < 0 || index >= DFLASH2_TENSOR_COUNT) return NULL;
    return ((impl_t *)w->impl)->sorted[index];
}

const dflash2_tensor *dflash2_weights_find(const dflash2_weights *w, const char *name) {
    if (!w || !name) return NULL;
    for (int i = 0; i < DFLASH2_TENSOR_COUNT; i++) {
        const dflash2_tensor *t = dflash2_weights_at(w, i);
        if (t && strcmp(t->name, name) == 0) return t;
    }
    return NULL;
}

id<MTLBuffer> dflash2_weights_newBuffer(const dflash2_weights *w, id<MTLDevice> device) {
    if (!w || !w->file || !device) return nil;
    id<MTLBuffer> b = [device newBufferWithBytesNoCopy:(void *)w->file
                                                length:w->map_bytes
                                               options:MTLResourceStorageModeShared
                                           deallocator:nil];
    b.label = @"DFlash2 weights (BF16, read-only)";
    return b;
}
