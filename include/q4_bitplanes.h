#ifndef M1MOE_Q4_BITPLANES_H
#define M1MOE_Q4_BITPLANES_H

/* Split Q4 expert sidecar ("bit planes"): ABI v1, FROZEN. Standalone C / C++ / Metal header.
 * Specification: phase1/pack/SPLIT.md. Producer: phase1/pack/split.py. Reader: src/packfmt/bitplanes.c.
 *
 * A base m1moe-pack expert blob (FORMAT.md section 6) holds, per expert, two 4-bit affine matrices
 *   gate_up [2*inter, hidden] (rows interleaved gate_i, up_i)   and   down [hidden, inter],
 * code planes q (Q4) + F16 scale + F16 bias per 64-group. The sidecar never rewrites the base pack; it
 * stores a derived copy in two files per layer:
 *   hi/layer_LL.bin  RESIDENT: per expert one record = hi2 planes + the ORIGINAL F16 scale/bias planes
 *   lo/layer_LL.bin  STREAMED: per expert one pure lo2 blob = lo2 planes only (one pread per expert)
 *
 * Bit order (normative). For a q4 element with code c in [0,15] at row r, column k of a matrix with
 * `cols` columns (cols % 64 == 0), where c is the base code (even k = low nibble of byte k/2, odd k =
 * high nibble):
 *     hi2 = c >> 2        lo2 = c & 3        c = lo2 | (hi2 << 2)
 * Both planes are 2-bit packed exactly like the pack's own rule at bits=2, in element order, LSB first:
 *     plane[r * (cols/4) + k/4] >> (2 * (k % 4)) & 3            (row stride cols/4 bytes)
 * A 64-group is 16 consecutive bytes, 4 elements per byte; scale/bias planes are the base planes
 * byte for byte (F16 [rows, cols/64], row stride cols/32 bytes). Plane byte j of a row covers the base q
 * bytes 2j and 2j+1: base q bytes = q4bp_merge4(hi byte, lo byte).
 *
 * hi2-only decode of a missed expert: w = (4*hi2 + 1.5) * scale + bias (midpoint of the 4-code bin);
 * exact decode: w = (lo2 | hi2 << 2) * scale + bias, FP32 arithmetic as in q4_contract.h.
 *
 * Ranges: little-endian, byte units. Offsets in q4bp_geometry are RELATIVE (hi/scale/bias to the start of
 * one expert's hi record, lo to the start of one expert's lo blob); offsets in q4bp_expert_view are ABSOLUTE
 * within the hi file (hi, scale, bias) and lo file (lo). Expert e of a layer starts at first + e * stride.
 * Every first offset and stride is a multiple of 16384 (real model: hi record 983040 B = 60 pages,
 * lo blob 786432 B = 48 pages, header page 16384), so a whole hi file can be mmap'd / wrapped as a no-copy
 * buffer and every lo read is page aligned. */

#ifdef __METAL_VERSION__
typedef uchar q4bp_u8;
typedef ushort q4bp_u16;
typedef uint q4bp_u32;
typedef ulong q4bp_u64;
#else
#include <stdint.h>
typedef uint8_t q4bp_u8;
typedef uint16_t q4bp_u16;
typedef uint32_t q4bp_u32;
typedef uint64_t q4bp_u64;
#endif

enum {
    Q4BP_VERSION = 1,
    Q4BP_PLANE_BITS = 2,
    Q4BP_GROUP_SIZE = 64,
    Q4BP_PAGE_BYTES = 16384,
    Q4BP_KIND_HI = 4,                  /* common header `kind` of high-plane files (base kinds 1..3 are the base pack) */
    Q4BP_KIND_LO = 5,
    Q4BP_SCOPE_ALL_LAYERS = 1,         /* every expert of every main-layer expert file of the base pack is present */
    Q4BP_SCOPE_LAYER_SUBSET = 2,       /* whole layers only, not every layer: fixture / partial run */
    Q4BP_SCOPE_EXPERT_SUBSET = 3       /* some layers hold only the listed experts (sparse files, holes read as zero) */
};

typedef struct { q4bp_u64 offset, bytes; } q4bp_range;   /* ABI-identical to q4_range */

typedef struct {
    q4bp_u32 rows, cols;               /* logical q4 matrix [rows, cols] */
    q4bp_range hi;                     /* hi2 plane  [rows, cols/4] bytes */
    q4bp_range scale, bias;            /* F16 [rows, cols/64]; base planes, byte-identical */
    q4bp_range lo;                     /* lo2 plane  [rows, cols/4] bytes (in the lo blob / lo file) */
} q4bp_matrix;

/* Identical for every expert of every layer. Layer-independent, relative offsets. */
typedef struct {
    q4bp_u32 experts, hidden, inter, group;
    q4bp_u32 plane_bits, reserved0;                       /* plane_bits == 2 */
    q4bp_u64 hi_first, hi_stride, hi_record_bytes;        /* hi file: 16384, 983040, 983040 (real model) */
    q4bp_u64 lo_first, lo_stride, lo_blob_bytes;          /* lo file: 16384, 786432, 786432 */
    q4bp_matrix gate_up, down;                            /* relative offsets; gu.lo = 0, down.lo = gu lo bytes */
    q4bp_u64 base_stride, base_blob_bytes;                /* base pack expert blob geometry (rebuild / verify) */
    q4bp_range base_q[2], base_scale[2], base_bias[2];    /* [0] = gate_up, [1] = down; relative to the base blob */
} q4bp_geometry;

#ifdef __METAL_VERSION__
#define Q4BP_ABI_ASSERT static_assert
#elif defined(__cplusplus)
#define Q4BP_ABI_ASSERT static_assert
#else
#define Q4BP_ABI_ASSERT _Static_assert
#endif
Q4BP_ABI_ASSERT(sizeof(q4bp_range) == 16, "q4bp_range ABI");
Q4BP_ABI_ASSERT(sizeof(q4bp_matrix) == 72, "q4bp_matrix ABI");
Q4BP_ABI_ASSERT(sizeof(q4bp_geometry) == 328, "q4bp_geometry ABI");

/* Element code from the two plane bytes that hold element k (the byte index within a row is k / 4). */
static inline q4bp_u32 q4bp_code(q4bp_u8 hi_byte, q4bp_u8 lo_byte, q4bp_u32 k) {
    q4bp_u32 s = (k & 3u) * 2u;
    return (((q4bp_u32)hi_byte >> s) & 3u) << 2 | (((q4bp_u32)lo_byte >> s) & 3u);
}

/* Spread four 2-bit fields (element order, LSB first) to the low 2 bits of four nibbles. */
static inline q4bp_u32 q4bp_spread2(q4bp_u32 x) {
    return (x & 0x03u) | ((x & 0x0Cu) << 2) | ((x & 0x30u) << 4) | ((x & 0xC0u) << 6);
}

/* One hi byte + one lo byte (elements 4j..4j+3) -> the two base q4 bytes 2j and 2j+1 as a little-endian
 * 16-bit word: byte 2j = low 8 bits, byte 2j+1 = high 8 bits. */
static inline q4bp_u32 q4bp_merge4(q4bp_u8 hi_byte, q4bp_u8 lo_byte) {
    return q4bp_spread2(lo_byte) | (q4bp_spread2(hi_byte) << 2);
}

#undef Q4BP_ABI_ASSERT

/* ------------------------------------------------------------------------------------------------ host */
#ifndef __METAL_VERSION__
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Missed-expert output gains, indexed by main decoder layer, for Q4 pack
 * 8efc6d133ee4afebcfb5b526ab2cf6c7. Frozen gain_only.json at 3ab43f1,
 * SHA-256 4737e7f06735740c411203b6e5f4cca1bbf19b507a28629b052f38c53ef16deb.
 * Not part of the sidecar ABI; exact Q4 and shared outputs do not use these. */
static inline float q4bp_qwen4_hi2_miss_gain(uint32_t layer) {
    static const float gains[] = {
        0.993047953f, 0.925654233f, 0.932285905f, 0.923475385f, 0.917683423f,
        0.89224726f, 0.884464979f, 0.891014814f, 0.902080119f, 0.920125663f,
        0.906096697f, 0.901845694f, 0.852482438f, 0.868432939f, 0.912145913f,
        0.879543662f, 0.813894689f, 0.836072087f, 0.92049098f, 0.835621774f,
        0.842066109f, 0.827619672f, 0.836144865f, 0.856247008f, 0.86162746f,
        0.857711077f, 0.839763403f, 0.82894206f, 0.829712033f, 0.782749593f,
        0.81655091f, 0.820883274f, 0.782679439f, 0.783292413f, 0.81579411f,
        0.793827295f, 0.74255383f, 0.74422276f, 0.968072593f, 0.97475177f,
    };
    return layer < sizeof(gains) / sizeof(gains[0]) ? gains[layer] : 1.0f;
}

typedef struct q4bp q4bp;
enum {                                  /* values below 6 match PACKFMT_* */
    Q4BP_OK = 0, Q4BP_NOT_FOUND = 1, Q4BP_INVALID = 2, Q4BP_IO = 3, Q4BP_CHECKSUM = 4, Q4BP_NOMEM = 5,
    Q4BP_BASE_MISMATCH = 6              /* sidecar is not derived from this exact base pack */
};

typedef struct {
    uint8_t split_id[16];
    uint8_t base_pack_id[16];           /* pack_id of the immutable base pack this was derived from */
    q4bp_u32 scope;                     /* Q4BP_SCOPE_*: the honest inventory flag, never infer from fixtures */
    q4bp_u32 layer_count;               /* layers present in this sidecar (main + mtp) */
    q4bp_u32 base_main_layers;          /* main layers the base pack holds (40 for the real model) */
    q4bp_u32 has_mtp;
    q4bp_u32 base_verified;             /* 1: q4bp_open was given the base pack and matched it */
    q4bp_u32 reserved;
    q4bp_u64 key_count;                 /* layer_count * geometry.experts */
    q4bp_geometry geometry;
} q4bp_info;

typedef struct {
    q4bp_u32 layer, mtp, slot, experts_present;   /* experts_present == info.geometry.experts unless EXPERT_SUBSET */
    int hi_fd, lo_fd;                   /* borrowed until q4bp_close; pread-only, distinct open files */
    q4bp_u64 hi_file_bytes, lo_file_bytes;
    q4bp_range hi_experts;              /* [hi_first, experts * hi_stride): page aligned, mmap / no-copy ready */
    q4bp_range lo_experts;              /* [lo_first, experts * lo_stride) */
} q4bp_layer_view;

typedef struct {
    q4bp_u32 layer, mtp, slot, expert;
    q4bp_u64 key;                       /* dense key = slot * experts + expert; slot == layer for ALL_LAYERS */
    int hi_fd, lo_fd;
    q4bp_range hi_record;               /* absolute in the hi file: hi2 + scale + bias of this expert */
    q4bp_range lo_blob;                 /* absolute in the lo file: the single read, pure lo2 */
    q4bp_u32 hi_crc32, lo_crc32;        /* crc32 of the whole hi record / lo blob, as written */
    q4bp_u32 base_blob_crc32, reserved; /* crc32 of the base blob (stride bytes) this expert was derived from */
    q4bp_matrix gate_up, down;          /* ABSOLUTE offsets: hi/scale/bias in the hi file, lo in the lo file */
} q4bp_expert_view;

/* Opens and validates <split_dir>/split_manifest.json, every hi/lo file's header page, CRC, size, kind and
 * split_id, and all geometry (ranges inside files, strides, alignment, F16 plane sizes) before exposing any
 * offset. Never scans payload. With base_dir (the immutable base pack) it also requires the manifest's
 * pack_id, manifest crc32, per-file sizes and per-expert blob crc32 to equal the sidecar's recorded base
 * binding, else Q4BP_BASE_MISMATCH; without it q4bp_info.base_verified is 0. Holds 2 * layer_count fds. */
int q4bp_open(const char *split_dir, const char *base_dir, q4bp **out, char *error, size_t error_size);
void q4bp_close(q4bp *sc);
const q4bp_info *q4bp_get_info(const q4bp *sc);                 /* valid until q4bp_close */

int q4bp_layer_slot(const q4bp *sc, uint32_t layer, bool mtp, uint32_t *slot);   /* NOT_FOUND if absent */
int q4bp_layer(const q4bp *sc, uint32_t slot, q4bp_layer_view *out);
int q4bp_expert(const q4bp *sc, uint32_t slot, uint32_t expert, q4bp_expert_view *out);
int q4bp_has_expert(const q4bp *sc, uint32_t slot, uint32_t expert);   /* 1 present, 0 absent/out of range */
size_t q4bp_metadata_bytes(const q4bp *sc);   /* exact heap bytes retained by the open handle (parser tables, CRC arrays) */
int q4bp_expert_by_key(const q4bp *sc, uint64_t key, q4bp_expert_view *out);
int q4bp_key(const q4bp *sc, uint32_t layer, bool mtp, uint32_t expert, uint64_t *key);

/* Bounded, pread-only checks; scratch <= 1 MiB. q4bp_verify_expert streams the hi record and lo blob and
 * checks hi_crc32 / lo_crc32. q4bp_rebuild_base_expert writes the exact base blob (info.geometry.base_stride
 * bytes, padding zero) into dst; q4bp_verify_roundtrip rebuilds it and checks base_blob_crc32. */
int q4bp_verify_expert(const q4bp_expert_view *view);
int q4bp_rebuild_base_expert(const q4bp_expert_view *view, const q4bp_geometry *geometry, void *dst, size_t dst_bytes);
int q4bp_verify_roundtrip(const q4bp_expert_view *view, const q4bp_geometry *geometry);

#ifdef __cplusplus
}
#endif
#endif
#endif
