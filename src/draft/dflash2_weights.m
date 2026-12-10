#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#import <Foundation/Foundation.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "dflash2_pack_format.h"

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
    char names[DFLASH2_TENSOR_COUNT][DF2P_NAME_BYTES]; /* backs dflash2_tensor.name */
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

static int init_schema(dflash2_model_weights *m, impl_t *im, char *err, size_t en) {
    for (int layer = -1; layer < DFLASH2_LAYERS; layer++) {
        for (int t = 0; t < TABLE_N; t++) {
            const entry *e = &TABLE[t];
            if ((layer < 0) == (e->layer != 0)) continue;
            REQ(im->n_names < DFLASH2_TENSOR_COUNT, "tensor table overflow");
            char *name = im->names[im->n_names];
            size_t cap = sizeof im->names[0];
            int len = e->layer ? snprintf(name, cap, "layers.%d.%s", layer, e->suffix)
                               : snprintf(name, cap, "%s", e->suffix);
            REQ(len > 0 && (size_t)len < cap, "tensor name overflow");
            dflash2_tensor *dst = slot(m, e, layer < 0 ? 0 : layer);
            dst->name = name;
            dst->rank = e->rank;
            memcpy(dst->shape, e->shape, sizeof dst->shape);
            dst->elements = 1;
            for (uint32_t i = 0; i < e->rank; i++) dst->elements *= e->shape[i];
            im->sorted[im->n_names++] = dst;
        }
    }
    REQ(im->n_names == DFLASH2_TENSOR_COUNT, "table covers %d tensors, expected %d", im->n_names,
        DFLASH2_TENSOR_COUNT);
    return 0;
}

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

static int check_header(const uint8_t *map, uint64_t file_bytes, impl_t *im, char *err, size_t en) {
    uint64_t hn;
    memcpy(&hn, map, 8); /* little-endian host */
    REQ(hn == DFLASH2_HEADER_BYTES, "safetensors header length %llu != %d", (unsigned long long)hn,
        DFLASH2_HEADER_BYTES);
    NSData *hd = [NSData dataWithBytesNoCopy:(void *)(map + 8) length:(NSUInteger)hn freeWhenDone:NO];
    NSError *je = nil;
    NSDictionary *h = [NSJSONSerialization JSONObjectWithData:hd options:0 error:&je];
    REQ([h isKindOfClass:[NSDictionary class]], "safetensors header is not JSON");
    uint64_t data_bytes = file_bytes - DFLASH2_DATA_OFFSET;
    for (int t = 0; t < im->n_names; t++) {
        dflash2_tensor *dst = (dflash2_tensor *)im->sorted[t];
        const char *name = dst->name;
        NSDictionary *info = h[@(name)];
        REQ([info isKindOfClass:[NSDictionary class]], "tensor missing: %s", name);
        REQ([info[@"dtype"] isEqual:@"BF16"], "%s: dtype %s != BF16", name,
            [[info[@"dtype"] description] UTF8String]);
        NSArray *shape = info[@"shape"];
        REQ([shape isKindOfClass:[NSArray class]] && shape.count == dst->rank, "%s: rank", name);
        for (uint32_t i = 0; i < dst->rank; i++)
            REQ(num_eq(shape[i], (double)dst->shape[i]), "%s: shape[%u] != %llu", name, i,
                (unsigned long long)dst->shape[i]);
        NSArray *off = info[@"data_offsets"];
        REQ([off isKindOfClass:[NSArray class]] && off.count == 2 &&
            [off[0] isKindOfClass:[NSNumber class]] && [off[1] isKindOfClass:[NSNumber class]],
            "%s: data_offsets", name);
        uint64_t b = [off[0] unsignedLongLongValue], en2 = [off[1] unsignedLongLongValue];
        REQ(en2 >= b && en2 <= data_bytes && en2 - b == dst->elements * 2 &&
            num_eq(off[0], (double)b) && num_eq(off[1], (double)en2), "%s: data_offsets size", name);
        REQ(((DFLASH2_DATA_OFFSET + b) & 15) == 0, "%s: offset not 16-byte aligned", name);
        dst->file_offset = DFLASH2_DATA_OFFSET + b;
        dst->nbytes = dst->elements * 2;
        dst->bf16 = (const uint16_t *)(map + dst->file_offset);
    }
    NSUInteger keys = h.count - (h[@"__metadata__"] ? 1 : 0);
    REQ(keys == DFLASH2_TENSOR_COUNT, "header lists %lu tensors, expected %d", (unsigned long)keys,
        DFLASH2_TENSOR_COUNT);
    /* gap-free, non-overlapping, covering the whole data section */
    const int n = im->n_names;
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

static int verify_source_sha256(dflash2_weights *w, char *err, size_t en) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    df2p_hash_update(&ctx, w->file, w->file_bytes);
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    df2p_digest_hex(digest, w->payload_sha256);
    REQ(strcmp(w->payload_sha256, DFLASH2_SOURCE_SHA256) == 0,
        "sha256 %s != pinned %s", w->payload_sha256, DFLASH2_SOURCE_SHA256);
    return 0;
}

static int check_packed(dflash2_weights *w, impl_t *im, unsigned bits, char *err, size_t en) {
    const df2p_header *h = (const df2p_header *)w->file;
    df2p_header want = df2p_make_header(bits, w->file_bytes);
    REQ(memcmp(h->magic, want.magic, sizeof h->magic) == 0 && h->version == want.version,
        "packed weights magic/version");
    REQ(h->bits == bits, "packed width %u != requested %u", h->bits, bits);
    REQ(memcmp(h->source_sha256, want.source_sha256, sizeof h->source_sha256) == 0,
        "packed source sha256 != pinned checkpoint");
    REQ(memcmp(h, &want, sizeof want) == 0, "packed header geometry");
    for (size_t i = DF2P_TABLE_END; i < DF2P_PAYLOAD; i++)
        REQ(w->file[i] == 0, "packed catalog padding");

    const df2p_record *table = (const df2p_record *)(h + 1);
    const uint64_t payload_end = w->file_bytes - DF2P_FOOTER;
    uint64_t cursor = DF2P_PAYLOAD;
    qsort(im->sorted, im->n_names, sizeof im->sorted[0], df2p_name_cmp);
    for (int i = 0; i < im->n_names; i++) {
        dflash2_tensor *t = (dflash2_tensor *)im->sorted[i];
        df2p_record r = df2p_layout(t, bits, &cursor);
        const df2p_record *got = &table[i];
        REQ(memcmp(got->name, r.name, sizeof r.name) == 0, "packed tensor identity: expected %s", t->name);
        REQ(got->rank == r.rank && memcmp(got->shape, r.shape, sizeof r.shape) == 0,
            "%s: packed shape", t->name);
        REQ(got->bits == r.bits && (!r.bits || t->shape[1] % Q4_GROUP_SIZE == 0),
            "%s: packed tensor width", t->name);
        REQ(cursor <= payload_end && memcmp(got, &r, sizeof r) == 0,
            "%s: packed row/plane ranges", t->name);
        t->file_offset = r.q.offset;
        t->nbytes = r.q.bytes + r.scale.bytes + r.bias.bytes;
        if (r.bits) {
            t->affine = (q4_affine_view){(uint32_t)t->shape[0], (uint32_t)t->shape[1],
                                         r.bits, Q4_GROUP_SIZE, r.q, r.scale, r.bias};
        } else {
            t->bf16 = (const uint16_t *)(w->file + t->file_offset);
        }
    }
    REQ(cursor == payload_end, "packed payload length");

    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    df2p_hash_update(&ctx, w->file, payload_end);
    CC_SHA256_CTX prefix = ctx;
    uint8_t digest[DF2P_FOOTER];
    CC_SHA256_Final(digest, &prefix);
    REQ(memcmp(digest, w->file + payload_end, sizeof digest) == 0, "packed payload sha256 mismatch");
    df2p_hash_update(&ctx, w->file + payload_end, DF2P_FOOTER);
    CC_SHA256_Final(digest, &ctx);
    df2p_digest_hex(digest, w->payload_sha256);
    return 0;
}

static int map_weights(const char *dir, const char *file, uint64_t min, uint64_t max,
                       dflash2_weights *out, char *err, size_t en) {
    char path[4096];
    int len = snprintf(path, sizeof path, "%s/%s", dir, file);
    REQ(len > 0 && (size_t)len < sizeof path, "weights path too long");
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    REQ(fd >= 0, "%s: cannot open", path);
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode)) {
        close(fd);
        return fail(err, en, "%s: not a regular file", path);
    }
    if (st.st_size < 0 || (uint64_t)st.st_size < min || (uint64_t)st.st_size > max) {
        close(fd);
        if (min == max)
            return fail(err, en, "%s: %lld bytes, pinned file is %llu", path, (long long)st.st_size,
                        (unsigned long long)min);
        return fail(err, en, "%s: packed file length out of bounds", path);
    }
    size_t page = (size_t)getpagesize();
    size_t map_bytes = ((size_t)st.st_size + page - 1) / page * page;
    void *map = mmap(NULL, map_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    REQ(map != MAP_FAILED, "%s: mmap failed", path);
    impl_t *im = calloc(1, sizeof *im);
    if (!im) {
        munmap(map, map_bytes);
        return fail(err, en, "out of memory");
    }
    out->file = map;
    out->file_bytes = (uint64_t)st.st_size;
    out->map_bytes = map_bytes;
    out->impl = im;
    return 0;
}

int dflash2_weights_open(const char *dir, unsigned flags, dflash2_weights *out, char *err, size_t en) {
    if (!out) return fail(err, en, "out is NULL");
    memset(out, 0, sizeof *out);
    if (!dir) return fail(err, en, "dir is NULL");
    if (map_weights(dir, "model.safetensors", DFLASH2_FILE_BYTES, DFLASH2_FILE_BYTES, out, err, en))
        return -1;
    int rc;
    @autoreleasepool {
        rc = check_config(@(dir), err, en);
        if (!rc) rc = init_schema(&out->model, out->impl, err, en);
        if (!rc) rc = check_header(out->file, out->file_bytes, out->impl, err, en);
        if (!rc && (flags & DFLASH2_OPEN_VERIFY_SHA256)) rc = verify_source_sha256(out, err, en);
    }
    if (rc) dflash2_weights_close(out);
    return rc;
}

int dflash2_weights_open_packed(const char *packed_dir, unsigned bits, dflash2_weights *out,
                                char *err, size_t en) {
    REQ(out, "out is NULL");
    memset(out, 0, sizeof *out);
    REQ(packed_dir, "packed_dir is NULL");
    REQ(bits == 4 || bits == 8, "unsupported packed width %u", bits);
    if (map_weights(packed_dir, DF2P_FILE, DF2P_PAYLOAD + DF2P_FOOTER, DFLASH2_FILE_BYTES, out, err, en))
        return -1;
    int rc = init_schema(&out->model, out->impl, err, en);
    if (!rc) rc = check_packed(out, out->impl, bits, err, en);
    if (rc) dflash2_weights_close(out);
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

static uint64_t df2_tensor_end(const dflash2_tensor *t) {
    if (t->affine.bits) {
        const q4_range p[3] = {t->affine.q, t->affine.scale, t->affine.bias};
        uint64_t end = 0;
        for (int i = 0; i < 3; ++i)
            if (p[i].offset + p[i].bytes > end) end = p[i].offset + p[i].bytes;
        return end;
    }
    return t->file_offset + t->nbytes;
}

uint64_t dflash2_weights_metal_budget_bytes(const char *path, unsigned packed_bits) {
    if (!path) return 0;
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) return 0;
    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t map_bytes = ((uint64_t)st.st_size + page - 1) / page * page;
    uint64_t hidden_end = 0, fc_start = 0;
    if (packed_bits == 0) {
        hidden_end = (uint64_t)DFLASH2_DATA_OFFSET +
                     (uint64_t)DFLASH2_SELECTOR_RANK * DFLASH2_HIDDEN * sizeof(q4_bf16_bits);
        const uint64_t codebooks = 2ull * DFLASH2_VOCAB * DFLASH2_SELECTOR_RANK * sizeof(q4_bf16_bits);
        fc_start = hidden_end + codebooks;
    } else if (packed_bits == 4 || packed_bits == 8) {
        uint64_t cursor = DF2P_PAYLOAD;
        const dflash2_tensor h = {
            .name = "candidate_selector.hidden_projection.weight", .rank = 2,
            .shape = {DFLASH2_SELECTOR_RANK, DFLASH2_HIDDEN, 0},
            .elements = (uint64_t)DFLASH2_SELECTOR_RANK * DFLASH2_HIDDEN,
        };
        const dflash2_tensor cb = {
            .name = "candidate_selector.predecessor_codebook", .rank = 2,
            .shape = {DFLASH2_VOCAB, DFLASH2_SELECTOR_RANK, 0},
            .elements = (uint64_t)DFLASH2_VOCAB * DFLASH2_SELECTOR_RANK,
        };
        (void)df2p_layout(&h, packed_bits, &cursor);
        hidden_end = cursor;
        (void)df2p_layout(&cb, packed_bits, &cursor);
        (void)df2p_layout(&cb, packed_bits, &cursor);
        fc_start = (cursor + DF2P_ALIGN - 1) & ~(uint64_t)(DF2P_ALIGN - 1);
    } else {
        return 0;
    }
    const uint64_t head_bytes = (hidden_end + page - 1) / page * page;
    const uint64_t tail_base = fc_start / page * page;
    if (tail_base > head_bytes && tail_base < map_bytes)
        return head_bytes + (map_bytes - tail_base);
    return map_bytes;
}

id<MTLBuffer> dflash2_weights_newBuffer(const dflash2_weights *w, id<MTLDevice> device) {
    if (!w || !w->file || !device) return nil;
    id<MTLBuffer> b = [device newBufferWithBytesNoCopy:(void *)w->file
                                                length:w->map_bytes
                                               options:MTLResourceStorageModeShared
                                           deallocator:nil];
    b.label = @"DFlash2 weights (read-only)";
    return b;
}

BOOL dflash2_weights_newMetalBuffers(const dflash2_weights *w, id<MTLDevice> device,
                                     id<MTLBuffer> *headOut, id<MTLBuffer> *tailOut,
                                     uint64_t *tailBaseOut, uint64_t *wiredBytesOut) {
    if (!w || !w->file || !device || !headOut || !tailOut || !tailBaseOut || !wiredBytesOut) return NO;
    *headOut = nil;
    *tailOut = nil;
    *tailBaseOut = 0;
    *wiredBytesOut = 0;
    const dflash2_tensor *pred = &w->model.predecessor, *succ = &w->model.successor;
    const uint64_t cb_start = pred->file_offset < succ->file_offset ? pred->file_offset : succ->file_offset;
    const uint64_t p_end = df2_tensor_end(pred), s_end = df2_tensor_end(succ);
    const uint64_t cb_end = p_end > s_end ? p_end : s_end;
    uint64_t head_end = 0, tail_start = UINT64_MAX;
    BOOL clean_gap = YES;
    for (int i = 0; i < DFLASH2_TENSOR_COUNT; ++i) {
        const dflash2_tensor *t = dflash2_weights_at(w, i);
        if (!t || t == pred || t == succ) continue;
        const uint64_t s = t->file_offset, e = df2_tensor_end(t);
        if (e <= cb_start) {
            if (e > head_end) head_end = e;
        } else if (s >= cb_end) {
            if (s < tail_start) tail_start = s;
        } else {
            clean_gap = NO;
            break;
        }
    }
    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t head_bytes = head_end ? (head_end + page - 1) / page * page : 0;
    const uint64_t tail_base = tail_start < UINT64_MAX ? (tail_start / page * page) : 0;
    if (clean_gap && head_bytes > 0 && tail_base > head_bytes && tail_base < w->map_bytes) {
        const size_t tail_bytes = w->map_bytes - (size_t)tail_base;
        id<MTLBuffer> head = [device newBufferWithBytesNoCopy:(void *)w->file
                                                       length:(NSUInteger)head_bytes
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
        id<MTLBuffer> tail = [device newBufferWithBytesNoCopy:(void *)(w->file + tail_base)
                                                       length:(NSUInteger)tail_bytes
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
        if (!head || !tail) return NO;
        head.label = @"DFlash2 weights head (read-only)";
        tail.label = @"DFlash2 weights tail (read-only)";
        *headOut = head;
        *tailOut = tail;
        *tailBaseOut = tail_base;
        *wiredBytesOut = head_bytes + tail_bytes;
        return YES;
    }
    id<MTLBuffer> full = dflash2_weights_newBuffer(w, device);
    if (!full) return NO;
    *tailOut = full;
    *tailBaseOut = 0;
    *wiredBytesOut = w->map_bytes;
    return YES;
}
