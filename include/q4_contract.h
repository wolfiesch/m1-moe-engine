#ifndef M1MOE_Q4_CONTRACT_H
#define M1MOE_Q4_CONTRACT_H

/* phase1/pack/FORMAT.md §§2–7; little-endian storage; pointer-free C/Metal ABI.
 * Shapes/strides are outermost first. Offsets and strides count bytes, not
 * elements. A range is relative to its specified file or buffer base. */
#ifdef __METAL_VERSION__
typedef uchar q4_u8;
typedef ushort q4_u16;
typedef uint q4_u32;
typedef ulong q4_u64;
#else
#include <stdint.h>
typedef uint8_t q4_u8;
typedef uint16_t q4_u16;
typedef uint32_t q4_u32;
typedef uint64_t q4_u64;
#endif

typedef q4_u16 q4_f16_bits;
typedef q4_u16 q4_bf16_bits;
typedef float q4_f32;

enum {
    Q4_GROUP_SIZE = 64,
    Q4_ROUTER_K = 8,
    Q4_MAX_RANK = 8,
    Q4_FILE_PAGE_BYTES = 16384,
    Q4_ENGRAM_PAGE_BYTES = 4096,
    Q4_HC_STREAMS = 4
};

/* These tags describe storage, not an accumulation type. BF16/F16 are
 * distinct 16-bit encodings; kernels can accumulate from either in FP32. */
enum {
    Q4_DTYPE_INVALID = 0, Q4_DTYPE_BF16 = 1, Q4_DTYPE_F16 = 2,
    Q4_DTYPE_F32 = 3, Q4_DTYPE_U8 = 4, Q4_DTYPE_I64 = 5,
    Q4_DTYPE_I32 = 6, Q4_DTYPE_U32 = 7, Q4_DTYPE_I16 = 8,
    Q4_DTYPE_I8 = 9, Q4_DTYPE_BOOL = 10, Q4_DTYPE_F64 = 11
};

typedef struct { q4_u64 offset, bytes; } q4_range;

typedef struct {
    q4_u32 dtype, rank;                      /* rank 0 is a single scalar */
    q4_u64 shape[Q4_MAX_RANK];
    q4_u64 strides[Q4_MAX_RANK];
    q4_range range;                          /* backing span starting at logical element zero */
} q4_tensor_view;

/* A resident stream tile has shape [tokens, HC streams, hidden] and byte
 * strides [token_stride, stream_stride, hidden_stride]. In a dense tile
 * these are [HC*hidden*itemsize, hidden*itemsize, itemsize]. Phase 1 golden
 * hidden tensors flatten the inner two axes to [tokens, HC*hidden] without
 * changing element order; reshape only when the tensor is dense. */
enum { Q4_HC_TOKEN_AXIS = 0, Q4_HC_STREAM_AXIS = 1, Q4_HC_HIDDEN_AXIS = 2 };

typedef struct {
    q4_u32 rows, cols, bits, group;           /* logical matrix [rows, cols] */
    q4_range q, scale, bias;                 /* separate dense planes, common base */
} q4_affine_view;

/* q row stride = cols*bits/8; scale and bias row strides = 2*cols/64.
 * Scale/bias are F16. Decode as FP32 q*s+b. For Q4, even k is the low
 * nibble of byte k/2, odd k is the high nibble. Expert gate/up rows
 * interleave as gate_i, up_i. */
static inline q4_u32 q4_nibble(q4_u8 packed, q4_u32 k) {
    return (packed >> ((k & 1u) * 4u)) & 15u;
}

/* One record per token (64 bytes). Select K=8 on the FP32 router softmax
 * probabilities and normalize the selected weights to sum to one. ID
 * and weight order is paired; the shared expert is out-of-band. Consumers
 * must not assume normalized scores are sorted or use a different K. */
typedef struct {
    q4_u32 ids[Q4_ROUTER_K];
    q4_f32 weights[Q4_ROUTER_K];
} q4_router_topk;

#ifdef __METAL_VERSION__
#define Q4_ABI_ASSERT static_assert
#elif defined(__cplusplus)
#define Q4_ABI_ASSERT static_assert
#else
#define Q4_ABI_ASSERT _Static_assert
#endif
Q4_ABI_ASSERT(sizeof(q4_range) == 16, "q4_range ABI");
Q4_ABI_ASSERT(sizeof(q4_tensor_view) == 152, "q4_tensor_view ABI");
Q4_ABI_ASSERT(sizeof(q4_affine_view) == 64, "q4_affine_view ABI");
Q4_ABI_ASSERT(sizeof(q4_router_topk) == 64, "q4_router_topk ABI");
#undef Q4_ABI_ASSERT

/* Host-only pack access. Metal consumers see the same pointer-free tensor ABI above. */
#ifndef __METAL_VERSION__
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct packfmt packfmt;
enum {
    PACKFMT_OK = 0, PACKFMT_NOT_FOUND = 1, PACKFMT_INVALID = 2,
    PACKFMT_IO = 3, PACKFMT_CHECKSUM = 4, PACKFMT_NOMEM = 5
};

typedef struct {
    int fd;                                 /* borrowed until packfmt_close; use pread */
    bool is_affine;
    q4_tensor_view tensor;                   /* original dtype/shape; no backing span when affine */
    q4_affine_view affine;                   /* valid only when is_affine */
    uint32_t crc32;                          /* raw, or q + scale + bias, in this order */
} packfmt_resident_view;

typedef struct {
    int fd;
    q4_range blob;                           /* whole stride, including any padding */
    q4_affine_view gate_up, down;            /* absolute file offsets, not relative to blob */
    uint32_t crc32;                          /* whole stride */
} packfmt_expert_view;

typedef struct {
    int fd;
    q4_range row;                            /* row record, not the remainder of its 4 KiB page */
    bool is_affine;
    q4_tensor_view tensor;                   /* raw BF16 (bits=16), otherwise logical BF16 shape */
    q4_affine_view affine;                   /* valid only when is_affine */
    q4_range section;
    uint32_t section_crc32;                 /* whole section including padding; no per-row CRC */
} packfmt_engram_view;

/* Validates manifest, common headers/CRC and layout before exposing offsets.
 * Payload CRC is explicit below; open never scans model-size payloads. Keep
 * pack files immutable and descriptors open until no borrowed views are in use. */
int packfmt_open(const char *directory, packfmt **out, char *error, size_t error_size);
void packfmt_close(packfmt *pack);
int packfmt_pack_id(const packfmt *pack, uint8_t out[16]);
int packfmt_resident(const packfmt *pack, const char *name, packfmt_resident_view *out);
int packfmt_expert(const packfmt *pack, uint32_t layer, bool mtp, uint32_t expert,
                   packfmt_expert_view *out);
int packfmt_engram_row(const packfmt *pack, uint32_t layer, uint64_t row, packfmt_engram_view *out);

/* CRC helpers stream only the ranges in a successful native view. Engram v1
 * offers a section checksum, so checking an individual row scans its section. */
int packfmt_verify_resident(const packfmt_resident_view *view);
int packfmt_verify_expert(const packfmt_expert_view *view);
int packfmt_verify_engram_section(const packfmt_engram_view *view);

#ifdef __cplusplus
}
#endif
#endif
#endif
