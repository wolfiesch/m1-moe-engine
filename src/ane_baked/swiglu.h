/* swiglu.h -- optional baked shared-expert block on the Apple Neural Engine.
 *
 * One compiled ANE function evaluates, for S tokens in channel-major fp16 layout,
 *
 *     g = Wg x        (inter x hidden)          y = Wd (silu(g) * u)            (hidden x inter)
 *     u = Wu x        (inter x hidden)          y = y * sigmoid(wsg . x)        (optional scalar shared gate)
 *
 * with every weight a static (baked) constant of the compiled model: nothing is written per call and
 * no intermediate leaves the ANE.  The function is specific to (hidden, inter, tokens, weights); a
 * different layer is a different compiled function.  Distinct-function count and size limits of the
 * device are NOT known here: call ane_swiglu_create once per layer you want resident, and treat a
 * non-OK status as "ANE path unavailable" -- there is no silent fallback inside this API.
 *
 * Private AppleNeuralEngine.framework classes are used through normal runtime calls only
 * (_ANEInMemoryModelDescriptor / _ANEInMemoryModel for compile+load, _ANEClient for evaluation).
 *
 * Layout.  Input and output are IOSurfaces with one row per channel: row c holds the `tokens` fp16
 * scalars of channel c at byte offset 0 of the row, rows are `row_bytes` apart (64-byte aligned).
 * Element (c, t) lives at base + c * row_bytes + 2 * t.  The caller (CPU or a GPU kernel through a
 * no-copy MTLBuffer alias) writes the input surface and reads the output surface; ane_swiglu_eval is
 * synchronous.  One thread at a time per handle.
 *
 * Weights are fp16 bit patterns, row-major [out][in]:
 *     gate_proj, up_proj : [inter][hidden]      down_proj : [hidden][inter]      shared_gate : [hidden]
 */
#ifndef M1MOE_ANE_BAKED_SWIGLU_H
#define M1MOE_ANE_BAKED_SWIGLU_H

#include <stddef.h>
#include <stdint.h>
#include <IOSurface/IOSurfaceRef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    ANE_SWIGLU_OK = 0,
    ANE_SWIGLU_UNSUPPORTED = 1,   /* platform cannot do this (classes/selectors missing, compile rejected) */
    ANE_SWIGLU_FAILED = 2         /* runtime failure (bad arguments, load/eval error, allocation) */
};

typedef struct ane_swiglu ane_swiglu;

typedef struct {
    uint32_t hidden;                   /* input and output channels, e.g. 2048 */
    uint32_t inter;                    /* shared-expert intermediate channels, e.g. 512 */
    uint32_t tokens;                   /* S, fixed for this compiled function */
    const uint16_t *gate_proj;         /* fp16 bits [inter][hidden] */
    const uint16_t *up_proj;           /* fp16 bits [inter][hidden] */
    const uint16_t *down_proj;         /* fp16 bits [hidden][inter] */
    const uint16_t *shared_gate;       /* fp16 bits [hidden], or NULL for no scalar gate */
    const char *unique_tag;            /* non-NULL: embedded in an op name so the compile cannot hit any
                                          compile cache (cold-compile measurement); NULL: deterministic text */
} ane_swiglu_desc;

typedef struct {
    double compile_ms, load_ms;        /* wall-clock of the compile and load calls */
    size_t weight_bytes;               /* baked fp16 payload bytes across all blobs */
    size_t model_dir_bytes;            /* bytes of the framework model directory after load */
    size_t row_bytes;                  /* input and output surface row pitch */
    uint32_t live_functions;           /* ane_swiglu handles alive in this process, including this one */
    int has_shared_gate;
    char model_id[160];                /* framework hexStringIdentifier */
    char mil_sha256[65];
} ane_swiglu_info;

/* Compiles and loads the block, creates the surfaces and the evaluation request.
 * On failure *out is NULL and err (if non-NULL) receives a message. */
int ane_swiglu_create(const ane_swiglu_desc *desc, ane_swiglu **out, char *err, size_t errcap);

IOSurfaceRef ane_swiglu_input(const ane_swiglu *h);    /* hidden rows x row_bytes; borrowed, valid until destroy */
IOSurfaceRef ane_swiglu_output(const ane_swiglu *h);   /* hidden rows x row_bytes */
const ane_swiglu_info *ane_swiglu_get_info(const ane_swiglu *h);

/* One synchronous evaluation of the whole block. */
int ane_swiglu_eval(ane_swiglu *h, char *err, size_t errcap);

/* Unloads the model and removes only its own model directory.  Returns 1 when that directory is
 * confirmed gone, else 0 (a note goes to err).  NULL is accepted. */
int ane_swiglu_destroy(ane_swiglu *h, char *err, size_t errcap);

#ifdef __cplusplus
}
#endif
#endif
