#include "engine.h"

#include "util.h"

int m1_engine_open(const m1_engine_opts *opts, m1_engine **out, char *err, size_t err_size) {
    (void)opts;
    *out = NULL;
    return m1_err(err, err_size, M1_EUNSUPPORTED,
                  "no full-model forward is linked into this build (only the L00..L03 layer slices exist); "
                  "link an engine providing m1_engine_open/last_logits/close or pass --candidate-logits");
}
const char *m1_engine_name(const m1_engine *e) { (void)e; return "unavailable"; }
int m1_engine_last_logits(m1_engine *e, const int32_t *ids, size_t n, float *logits, size_t vocab,
                          char *err, size_t err_size) {
    (void)e; (void)ids; (void)n; (void)logits; (void)vocab;
    return m1_err(err, err_size, M1_EUNSUPPORTED, "no model forward linked");
}
void m1_engine_close(m1_engine *e) { (void)e; }
