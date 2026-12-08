#ifndef M1MOE_PACKFMT_H
#define M1MOE_PACKFMT_H

#include "../../include/q4_contract.h"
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
