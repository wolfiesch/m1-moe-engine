#ifndef M1MOE_TOK_ENGINE_H
#define M1MOE_TOK_ENGINE_H

/* Full-model forward hook for the golden runner. The tokenizer/golden tooling only *calls* this interface; a real
 * engine supplies these four symbols by linking its own object in place of engine_stub.c. The default build links
 * the stub, which reports that no full model forward exists (only the L00..L03 layer slices do).
 *
 * Contract for implementations: m1_engine_last_logits() must run the model over the given token IDs and write the
 * logits of the LAST input position. It must not consult golden or oracle logits, and the IDs it receives are the
 * ones produced by the C tokenizer from raw chat input. */
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct m1_engine m1_engine;

typedef struct {
    const char *model;            /* pack directory / manifest path handed through from --engine-model */
    uint64_t mem_budget_bytes;    /* resolved --mem-budget (0 = unset) */
    uint64_t slab_slots;          /* q4_slab_plan() result for that budget (0 = unset) */
    uint64_t expert_stride_bytes;
} m1_engine_opts;

/* 0 on success; M1_EUNSUPPORTED (1001) when this build has no model forward. */
int m1_engine_open(const m1_engine_opts *opts, m1_engine **out, char *err, size_t err_size);
/* Human-readable identity, e.g. the engine build; never NULL for an open engine. */
const char *m1_engine_name(const m1_engine *e);
/* logits: vocab floats for the last position of ids[0..n). Returns 0 or an errno-style code. */
int m1_engine_last_logits(m1_engine *e, const int32_t *ids, size_t n, float *logits, size_t vocab,
                          char *err, size_t err_size);
void m1_engine_close(m1_engine *e);

#ifdef __cplusplus
}
#endif
#endif
