#ifndef M1MOE_DRAFT_DFLASH2_WEIGHTS_H
#define M1MOE_DRAFT_DFLASH2_WEIGHTS_H
/* Validated, read-only provider of the pinned DFlash2 draft checkpoint or its compact pack.
 *
 * Source: RadixArk/Qwen4-35B-A3B-Dflash2 @ 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8
 *   model.safetensors, 790326352 bytes, sha256 50dd263e...3dc9d (Apache-2.0).
 * Layout (phase2/results/dflash2-source.json): 81 BF16 tensors, safetensors header 8776 bytes,
 * data section starts at file offset 8784 and is gap-free; every tensor offset is 16-byte aligned.
 * Embedding and LM head are NOT in this checkpoint: the target's (resident) ones are used.
 *
 * dflash2_weights_open() mmaps the file PROT_READ/MAP_PRIVATE, parses the header and rejects any
 * deviation from the pinned structure (names, shapes, dtype, contiguity, sizes, config.json
 * fields) with a message. It never converts, copies or touches tensor pages. Pass
 * DFLASH2_OPEN_VERIFY_SHA256 to also hash the whole file against the pin.
 *
 * dflash2_weights_open_packed() maps only weights.bin; no source BF16 mapping is needed.
 * Dense GEMV weights use native group64 affine Q4/Q8; other tensors remain BF16.
 *
 * Plain C header (Objective-C Metal helper is guarded by __OBJC__). Every view below is valid
 * until dflash2_weights_close(). Matrices are row-major [rows, cols] = [out_features, in_features]
 * exactly as in the checkpoint (y = W x). BF16 vectors/matrices are consumed as uint16 bit patterns.
 */
#include <stddef.h>
#include <stdint.h>
#include "../../include/q4_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    DFLASH2_HIDDEN = 2048,
    DFLASH2_LAYERS = 5,
    DFLASH2_HEADS = 16,
    DFLASH2_KV_HEADS = 2,
    DFLASH2_HEAD_DIM = 128,
    DFLASH2_Q_WIDTH = 2048,   /* HEADS * HEAD_DIM */
    DFLASH2_KV_WIDTH = 256,   /* KV_HEADS * HEAD_DIM */
    DFLASH2_FFN = 6144,
    DFLASH2_BLOCK = 8,        /* anchor + 7 proposals */
    DFLASH2_PROPOSALS = 7,
    DFLASH2_CONV_TAPS = 2,
    DFLASH2_CONV_GROUP = 16,  /* channels sharing one dynamic coefficient */
    DFLASH2_CONV_GROUPS = 128, /* HIDDEN / CONV_GROUP */
    DFLASH2_CONV_COEF_ROWS = 512, /* kernel_projection rows = 2 sides * 2 taps * 128 groups */
    DFLASH2_NUM_TAPS = 5,     /* target feature layers */
    DFLASH2_FEATURES = 10240, /* NUM_TAPS * target hidden (2048) */
    DFLASH2_VOCAB = 248320,
    DFLASH2_SELECTOR_RANK = 256,
    DFLASH2_SELECTOR_TOP_K = 16,
    DFLASH2_WINDOW = 2048,    /* sliding window (distance < 2048) on every layer */
    DFLASH2_MASK_TOKEN_ID = 248077,
    DFLASH2_TENSOR_COUNT = 81,
    DFLASH2_FILE_BYTES = 790326352,
    DFLASH2_HEADER_BYTES = 8776,
    DFLASH2_DATA_OFFSET = 8784 /* 8 + DFLASH2_HEADER_BYTES */
};

#define DFLASH2_ROPE_THETA 10000000.0 /* neox pairing (d, d+64), full 128-dim rotation */
#define DFLASH2_RMS_EPS 1e-6
#define DFLASH2_SOURCE_REPO "RadixArk/Qwen4-35B-A3B-Dflash2"
#define DFLASH2_SOURCE_REVISION "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"
#define DFLASH2_SOURCE_SHA256 "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"

/* Zero-based target layers whose output stream feeds the 5 context features, in concat order. */
extern const int32_t DFLASH2_TARGET_LAYER_IDS[DFLASH2_NUM_TAPS]; /* {19, 23, 27, 31, 35} */

/* One tensor. rank 1: shape[0]; rank 2: [rows, cols]; rank 3: [2, 2, 2048] (base_kernel). */
typedef struct {
    const char *name;         /* checkpoint name, e.g. "layers.2.mlp.gate_proj.weight" */
    uint32_t rank;
    uint64_t shape[3];
    uint64_t elements;
    uint64_t file_offset;     /* absolute raw BF16 offset, or affine.q.offset */
    uint64_t nbytes;          /* physical BF16 bytes, or q.bytes + scale.bytes + bias.bytes */
    const uint16_t *bf16;     /* mmap view of raw BF16 bits; NULL for affine */
    q4_affine_view affine;    /* bits==0 for BF16; otherwise absolute ranges in w.file */
} dflash2_tensor;

typedef struct {
    dflash2_tensor attn_conv_base;  /* attention_conv.base_kernel       [2 side, 2 tap, 2048] */
    dflash2_tensor attn_conv_proj;  /* attention_conv.kernel_projection [512, 2048] */
    dflash2_tensor mlp_conv_base;   /* mlp_conv.base_kernel             [2, 2, 2048] */
    dflash2_tensor mlp_conv_proj;   /* mlp_conv.kernel_projection       [512, 2048] */
    dflash2_tensor input_norm;      /* input_layernorm.weight           [2048] (plain scale: x * w) */
    dflash2_tensor post_attn_norm;  /* post_attention_layernorm.weight  [2048] */
    dflash2_tensor q_proj;          /* self_attn.q_proj.weight          [2048, 2048] */
    dflash2_tensor k_proj;          /* self_attn.k_proj.weight          [256, 2048] */
    dflash2_tensor v_proj;          /* self_attn.v_proj.weight          [256, 2048] */
    dflash2_tensor o_proj;          /* self_attn.o_proj.weight          [2048, 2048] */
    dflash2_tensor q_norm;          /* self_attn.q_norm.weight          [128] per head */
    dflash2_tensor k_norm;          /* self_attn.k_norm.weight          [128] per head */
    dflash2_tensor gate_proj;       /* mlp.gate_proj.weight             [6144, 2048] */
    dflash2_tensor up_proj;         /* mlp.up_proj.weight               [6144, 2048] */
    dflash2_tensor down_proj;       /* mlp.down_proj.weight             [2048, 6144] */
} dflash2_layer_weights;

typedef struct {
    dflash2_tensor fc;                 /* fc.weight                       [2048, 10240] */
    dflash2_tensor hidden_norm;        /* hidden_norm.weight              [2048] */
    dflash2_tensor final_norm;         /* norm.weight                     [2048] */
    dflash2_layer_weights layer[DFLASH2_LAYERS];
    dflash2_tensor selector_hidden;    /* candidate_selector.hidden_projection.weight [256, 2048] */
    dflash2_tensor predecessor;        /* candidate_selector.predecessor_codebook     [248320, 256] */
    dflash2_tensor successor;          /* candidate_selector.successor_codebook       [248320, 256] */
} dflash2_model_weights;

typedef struct {
    dflash2_model_weights model;       /* typed views of all 81 tensors */
    const uint8_t *file;               /* mapping base (page aligned), file_bytes long */
    uint64_t file_bytes;               /* logical length of the raw or packed file */
    size_t map_bytes;                  /* file_bytes rounded up to the page size (for NoCopy) */
    char payload_sha256[65];           /* full mapped file digest; empty on unverified raw opens */
    void *impl;                        /* private */
} dflash2_weights;

enum { DFLASH2_OPEN_VERIFY_SHA256 = 1 };

/* dir holds model.safetensors and config.json. Returns 0 on success, else -1 with a message in
 * err (out is then zeroed). */
int dflash2_weights_open(const char *dir, unsigned flags, dflash2_weights *out, char *err,
                         size_t err_len);
/* packed_dir holds weights.bin. Validates geometry, the source pin and the file integrity digest
 * unconditionally. bits must be 4 or 8 and match the artifact. Same error semantics as raw open. */
int dflash2_weights_open_packed(const char *packed_dir, unsigned bits, dflash2_weights *out,
                                char *err, size_t err_len);
void dflash2_weights_close(dflash2_weights *w);

/* Look a tensor up by checkpoint name; NULL if absent. */
const dflash2_tensor *dflash2_weights_find(const dflash2_weights *w, const char *name);
/* All 81 tensors in file-offset order (index 0 .. DFLASH2_TENSOR_COUNT - 1). */
const dflash2_tensor *dflash2_weights_at(const dflash2_weights *w, int index);

/* Exact Metal wired bytes that dflash2_weights_newMetalBuffers will map for this file
 * (excluding the two CPU-only BF16 vocab codebooks), rounded to system pages.
 * packed_bits is 0 for raw model.safetensors, or 4/8 for packed weights.bin. Returns 0 on error. */
uint64_t dflash2_weights_metal_budget_bytes(const char *path, unsigned packed_bits);

#ifdef __cplusplus
}
#endif

#ifdef __OBJC__
#import <Metal/Metal.h>
/* One shared no-copy buffer over the whole mapping (read-only data; do not write it).
 * BF16 uses t->file_offset; affine uses t->affine with this same base buffer. Returns nil if
 * Metal refuses the mapping. Keep `w` open for the lifetime of the buffer. */
id<MTLBuffer> dflash2_weights_newBuffer(const dflash2_weights *w, id<MTLDevice> device);
/* Split no-copy GPU mapping that leaves the two CPU-only BF16 vocab codebooks
 * (predecessor_codebook, successor_codebook; ~242.5 MiB) unmapped from Metal.
 * Tensors with file_offset >= *tailBaseOut live in *tailOut at (offset - *tailBaseOut);
 * tensors with file_offset < *tailBaseOut live in *headOut at offset. Keep `w` open
 * for the lifetime of the returned buffers. */
BOOL dflash2_weights_newMetalBuffers(const dflash2_weights *w, id<MTLDevice> device,
                                     id<MTLBuffer> *headOut, id<MTLBuffer> *tailOut,
                                     uint64_t *tailBaseOut, uint64_t *wiredBytesOut);
#endif

#endif
