#ifndef M1MOE_Q4_BITPLANES_H
#define M1MOE_Q4_BITPLANES_H

/* Split Q4 expert sidecar ("bit planes"): standalone C / C++ / Metal header.
 * Specification: phase1/pack/SPLIT.md (v1). Producer: phase1/pack/split.py. Reader: src/packfmt/bitplanes.c.
 *
 * A base m1moe-pack expert blob (FORMAT.md section 6) holds two 4-bit affine matrices:
 * gate_up [2*inter, hidden] (rows interleaved gate_i, up_i) and down [hidden, inter],
 * with Q4 codes and F16 scale and bias per 64-group. The sidecar never rewrites the base pack.
 * Each layer has a hi file (hi2 planes plus affine parameters) and a lo file (one lo read per expert).
 *
 * For base code c (even element = low nibble), v1 and v2 store hi2 = c >> 2. v1 stores lo2 = c & 3
 * and byte-identical F16 scale/bias. v2 stores lo1 = (c >> 1) & 1, U8 scales, I8 biases, and F16 row
 * superscales. Planes are LSB-first in element order: hi2/lo2 pack four codes per byte, lo1 packs eight.
 *
 * v3 keeps v1's hi record layout and F16 metadata, and its down planes are v1's. Its gate_up planes hold
 * a 3-bit code c3 fitted from the full-precision weights (decode c3 * s + b) in place of the base code:
 * hi2 = c3 >> 1, lo1 = c3 & 1 packed as in v2, scale = s / 2 and bias = b - s / 4 rounded to F16.
 *
 * v4 mixes two record kinds by main layer: layers below q4bp_info.fit_layers hold v3 records, every later
 * layer holds v1 records. The hi record layout is the same in both. The lo blob and its stride differ, so
 * each layer has its own geometry (q4bp_layer_geometry) and the rules below apply per layer.
 *
 * The v1 hit code is exact (4*hi2 + lo2), as is the v3 down hit. The v2 hit uses a lossy midpoint
 * (4*hi2 + 2*lo1 + 0.5) with scale_u8 * (scale_max / 255) and bias_i8 * (bias_max / 127). The v3 gate_up
 * hit uses the same code (4*hi2 + 2*lo1 + 0.5) with its F16 scale and bias, which is the fitted weight.
 * A miss in every version uses the midpoint 4*hi2 + 1.5 with that version's affine parameters; in v3
 * gate_up that is the mean of the two weights the missing lo1 bit selects between.
 *
 * Ranges use byte units. Geometry offsets are relative to one expert's hi record or lo blob; in an
 * expert view they are absolute within the appropriate file. Expert e begins at first + e * stride.
 * The first offsets, lo strides and complete hi expert regions are 16384-byte aligned for paging.
 * Depending on expert count and record size, v2 hi strides can be only 256-byte aligned. */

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
    Q4BP_VERSION = 4,                  /* latest supported wire version */
    Q4BP_PLANE_BITS = 2,               /* hi plane width in every version */
    Q4BP_SCALE_F16 = 1,
    Q4BP_SCALE_U8_SUPERSCALE = 2,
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
    q4bp_range scale, bias;            /* [rows, cols/64]: F16 in v1 and v3; U8 scale and I8 bias in v2 */
    q4bp_range lo;                     /* packed lo plane in the lo blob / lo file */
    q4bp_range scale_max, bias_max;    /* v2: F16 [rows] in the hi record; v1 and v3: both ranges zero */
} q4bp_matrix;

/* Identical for every expert of a layer, and for every layer except in v4 (q4bp_layer_geometry).
 * Relative offsets. */
typedef struct {
    q4bp_u32 experts, hidden, inter, group;
    q4bp_u32 plane_bits, down_lo_bits;                    /* plane_bits == 2; down_lo_bits: v3 2, else 0 = lo_bits */
    q4bp_u64 hi_first, hi_stride, hi_record_bytes;        /* hi file: 16384, 983040, 983040 (real model) */
    q4bp_u64 lo_first, lo_stride, lo_blob_bytes;          /* lo file: 16384, 786432, 786432 (v3: 524288) */
    q4bp_matrix gate_up, down;                            /* relative offsets; gu.lo = 0, down.lo = gu lo bytes */
    q4bp_u64 base_stride, base_blob_bytes;                /* base pack expert blob geometry (rebuild / verify) */
    q4bp_range base_q[2], base_scale[2], base_bias[2];    /* [0] = gate_up, [1] = down; relative to the base blob */
    q4bp_u32 lo_bits, scale_format, expert_align;        /* v1: 2, F16, 16384; v2: 1, U8_SUPERSCALE, 256 or 16384; */
                                                       /* v3: 1 (gate_up), F16, 16384 */
                                                       /* legacy static v1 initializers can leave these zero */
} q4bp_geometry;

#ifdef __METAL_VERSION__
#define Q4BP_ABI_ASSERT static_assert
#elif defined(__cplusplus)
#define Q4BP_ABI_ASSERT static_assert
#else
#define Q4BP_ABI_ASSERT _Static_assert
#endif
Q4BP_ABI_ASSERT(sizeof(q4bp_range) == 16, "q4bp_range ABI");
Q4BP_ABI_ASSERT(sizeof(q4bp_matrix) == 104, "q4bp_matrix ABI");
Q4BP_ABI_ASSERT(sizeof(q4bp_geometry) == 408, "q4bp_geometry ABI");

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

/* Spread four packed bits to the low bit of four nibbles, in element order. */
static inline q4bp_u32 q4bp_spread1(q4bp_u32 x) {
    return (x & 1u) | ((x & 2u) << 3) | ((x & 4u) << 6) | ((x & 8u) << 9);
}

/* Place four lo1 hit code floors in the base nibble positions. The decoder adds 0.5 to each code. */
static inline q4bp_u32 q4bp_merge3(q4bp_u8 hi_byte, q4bp_u8 lo1_nibble) {
    return (q4bp_spread2(hi_byte) << 2) | (q4bp_spread1(lo1_nibble) << 1);
}

/* Lo plane width (2 or 1) of gate_up (down == 0) or down, from q4bp_geometry.lo_bits and .down_lo_bits. */
static inline q4bp_u32 q4bp_matrix_lo_bits(q4bp_u32 lo_bits, q4bp_u32 down_lo_bits, q4bp_u32 down) {
    return down && down_lo_bits ? down_lo_bits : lo_bits ? lo_bits : Q4BP_PLANE_BITS;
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
    Q4BP_BASE_MISMATCH = 6,            /* sidecar is not derived from this exact base pack */
    Q4BP_LOSSY = 7                     /* exact base rebuild is unavailable for v2 and v3 records */
};

typedef struct {
    uint8_t split_id[16];
    uint8_t base_pack_id[16];           /* pack_id of the immutable base pack this was derived from */
    q4bp_u32 scope;                     /* Q4BP_SCOPE_*: the honest inventory flag, never infer from fixtures */
    q4bp_u32 layer_count;               /* layers present in this sidecar (main + mtp) */
    q4bp_u32 base_main_layers;          /* main layers the base pack holds (40 for the real model) */
    q4bp_u32 has_mtp;
    q4bp_u32 base_verified;             /* 1: q4bp_open was given the base pack and matched it */
    q4bp_u32 fit_layers;                /* v4: main layers below this hold v3 records, later ones v1; else 0 */
    q4bp_u64 key_count;                 /* layer_count * geometry.experts */
    q4bp_geometry geometry;             /* every layer; in v4 the layers below fit_layers */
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
    q4bp_range hi_record;               /* absolute in the hi file: hi2 and affine parameters of this expert */
    q4bp_range lo_blob;                 /* absolute in the lo file: the single read, packed low bits only */
    q4bp_u32 hi_crc32, lo_crc32;        /* crc32 of the whole hi record / lo blob, as written */
    q4bp_u32 base_blob_crc32, reserved; /* crc32 of the base blob (stride bytes) this expert was derived from */
    q4bp_matrix gate_up, down;          /* ABSOLUTE offsets: lo in the lo file, all other nonempty ranges in hi */
} q4bp_expert_view;

/* Opens and validates <split_dir>/split_manifest.json, every hi/lo file's header page, CRC, size, kind and
 * split_id, and all geometry (ranges, strides, alignment and tensor sizes) before exposing any offset.
 * Never scans payload. With base_dir (the immutable base pack) it also checks each bound base file's
 * v1 header and matches the pack_id, manifest crc32, per-file sizes and recorded per-expert blob crc32s,
 * else Q4BP_BASE_MISMATCH; without it q4bp_info.base_verified is 0. Holds 2 * layer_count fds. */
int q4bp_open(const char *split_dir, const char *base_dir, q4bp **out, char *error, size_t error_size);
void q4bp_close(q4bp *sc);
const q4bp_info *q4bp_get_info(const q4bp *sc);                 /* valid until q4bp_close */
/* Geometry of the layer at `slot`: &info.geometry, except for v4 layers at or past info.fit_layers, whose
 * v1 records have v1's lo blob, lo stride and lo ranges. Both geometries share experts, hidden, inter, the
 * whole hi layout and the base layout. NULL if slot is out of range; valid until q4bp_close. */
const q4bp_geometry *q4bp_layer_geometry(const q4bp *sc, uint32_t slot);

int q4bp_layer_slot(const q4bp *sc, uint32_t layer, bool mtp, uint32_t *slot);   /* NOT_FOUND if absent */
int q4bp_layer(const q4bp *sc, uint32_t slot, q4bp_layer_view *out);
int q4bp_expert(const q4bp *sc, uint32_t slot, uint32_t expert, q4bp_expert_view *out);
int q4bp_has_expert(const q4bp *sc, uint32_t slot, uint32_t expert);   /* 1 present, 0 absent/out of range */
size_t q4bp_metadata_bytes(const q4bp *sc);   /* exact heap bytes retained by the open handle (parser tables, CRC arrays) */
int q4bp_expert_by_key(const q4bp *sc, uint64_t key, q4bp_expert_view *out);
int q4bp_key(const q4bp *sc, uint32_t layer, bool mtp, uint32_t expert, uint64_t *key);

/* Bounded, pread-only checks; scratch <= 1 MiB. q4bp_verify_expert streams the hi record and lo blob and
 * checks hi_crc32 / lo_crc32 for any version. Given a v1 geometry (every v1 layer, and through
 * q4bp_layer_geometry the v4 layers at or past fit_layers), q4bp_rebuild_base_expert writes the exact base
 * blob (geometry->base_stride bytes, padding zero) into dst; q4bp_verify_roundtrip rebuilds it and checks
 * base_blob_crc32. Given a v2 or v3 geometry, both return Q4BP_LOSSY without reading payload or modifying
 * dst. */
int q4bp_verify_expert(const q4bp_expert_view *view);
int q4bp_rebuild_base_expert(const q4bp_expert_view *view, const q4bp_geometry *geometry, void *dst, size_t dst_bytes);
int q4bp_verify_roundtrip(const q4bp_expert_view *view, const q4bp_geometry *geometry);

#ifdef __cplusplus
}
#endif
#endif
#endif
