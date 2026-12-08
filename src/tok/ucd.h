#ifndef M1MOE_TOK_UCD_H
#define M1MOE_TOK_UCD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Code point classes of the Qwen4 pre-tokenizer regex. LM = \p{L}|\p{M} (interchangeable in every alternative),
 * NUM = \p{N}, SPACE = \s (White_Space). Tables are generated from tiktoken's own regex engine
 * (phase2/tests/tok/gen_ucd.py), so they carry the oracle's Unicode version. */
enum { M1_CLS_OTHER = 0, M1_CLS_LM = 1, M1_CLS_NUM = 2, M1_CLS_SPACE = 3 };
int m1_ucd_class(uint32_t cp);

#ifdef __cplusplus
}
#endif
#endif
