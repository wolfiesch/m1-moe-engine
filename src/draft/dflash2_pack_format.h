#ifndef M1MOE_DRAFT_DFLASH2_PACK_FORMAT_H
#define M1MOE_DRAFT_DFLASH2_PACK_FORMAT_H

/* Private weights.bin v1. Fixed little-endian header, then 81 records in bytewise
 * checkpoint-name order. The payload starts on a 256-byte boundary and holds each
 * record's BF16 data or its native group64 code/F16-scale/F16-bias planes, in order.
 * All ranges are absolute; alignment padding is zero. The last 32 bytes are SHA-256
 * of every preceding byte (integrity, not a signature). See dflash2-source.json for
 * the upstream checkpoint and config pins used by the converter.
 */
#include "dflash2_weights.h"
#include <CommonCrypto/CommonDigest.h>
#include <string.h>

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error DFlash2 packed weights require a little-endian host
#endif

#define DF2P_FILE "weights.bin"
#define DF2P_MAGIC "DF2PACK"
enum { DF2P_VERSION = 1, DF2P_ALIGN = 256, DF2P_NAME_BYTES = 96 };

typedef struct {
    char magic[8];
    uint32_t version, bits, count, group;
    uint64_t payload_offset, file_bytes;
    char source_sha256[64]; /* ASCII, no terminating NUL */
    uint8_t reserved[24];
} df2p_header;

typedef struct {
    char name[DF2P_NAME_BYTES];
    uint32_t rank, bits; /* 0 for BF16 */
    uint64_t shape[3];
    q4_range q, scale, bias; /* q is the raw byte range for BF16; scale/bias then zero */
} df2p_record;

_Static_assert(sizeof(df2p_header) == 128 && offsetof(df2p_header, reserved) == 104,
               "DFlash2 packed header ABI");
_Static_assert(sizeof(df2p_record) == 176 && offsetof(df2p_record, q) == 128,
               "DFlash2 packed record ABI");

enum {
    DF2P_TABLE_END = sizeof(df2p_header) + DFLASH2_TENSOR_COUNT * sizeof(df2p_record),
    DF2P_PAYLOAD = (DF2P_TABLE_END + DF2P_ALIGN - 1) / DF2P_ALIGN * DF2P_ALIGN,
    DF2P_FOOTER = CC_SHA256_DIGEST_LENGTH
};

static inline int df2p_name_cmp(const void *a, const void *b) {
    return strcmp((*(const dflash2_tensor *const *)a)->name, (*(const dflash2_tensor *const *)b)->name);
}

static inline q4_range df2p_place(uint64_t *cursor, uint64_t bytes) {
    uint64_t off = (*cursor + DF2P_ALIGN - 1) & ~(uint64_t)(DF2P_ALIGN - 1);
    *cursor = off + bytes;
    return (q4_range){off, bytes};
}

/* Only rank-2 GEMV matrices use quantization. The vocab-sized rank-2 tensors
 * are the two BF16 gather codebooks, not GEMVs. Called on the pinned schema only. */
static inline df2p_record df2p_layout(const dflash2_tensor *t, unsigned bits, uint64_t *cursor) {
    df2p_record r = {.rank = t->rank};
    memcpy(r.name, t->name, strlen(t->name) + 1);
    memcpy(r.shape, t->shape, sizeof r.shape);
    if (r.rank == 2 && r.shape[0] != DFLASH2_VOCAB) {
        r.bits = bits;
        uint64_t coeff_bytes = (t->elements / Q4_GROUP_SIZE) * sizeof(q4_f16_bits);
        r.q = df2p_place(cursor, t->elements * bits / 8);
        r.scale = df2p_place(cursor, coeff_bytes);
        r.bias = df2p_place(cursor, coeff_bytes);
    } else {
        r.q = df2p_place(cursor, t->elements * sizeof(q4_bf16_bits));
    }
    return r;
}

static inline df2p_header df2p_make_header(unsigned bits, uint64_t file_bytes) {
    df2p_header h = {.magic = DF2P_MAGIC, .version = DF2P_VERSION, .bits = bits,
                    .count = DFLASH2_TENSOR_COUNT, .group = Q4_GROUP_SIZE,
                    .payload_offset = DF2P_PAYLOAD, .file_bytes = file_bytes};
    memcpy(h.source_sha256, DFLASH2_SOURCE_SHA256, sizeof h.source_sha256);
    return h;
}

static inline void df2p_hash_update(CC_SHA256_CTX *ctx, const uint8_t *p, uint64_t bytes) {
    while (bytes) {
        CC_LONG n = bytes < (64u << 20) ? (CC_LONG)bytes : (64u << 20);
        CC_SHA256_Update(ctx, p, n);
        p += n;
        bytes -= n;
    }
}

static inline void df2p_digest_hex(const uint8_t digest[CC_SHA256_DIGEST_LENGTH], char hex[65]) {
    static const char digits[] = "0123456789abcdef";
    for (unsigned i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        hex[i * 2] = digits[digest[i] >> 4];
        hex[i * 2 + 1] = digits[digest[i] & 15];
    }
    hex[64] = '\0';
}

#endif
