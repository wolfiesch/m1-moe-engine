#ifndef M1MOE_TOK_JSON_H
#define M1MOE_TOK_JSON_H

/* Minimal JSON value tree whose parse/dump behaviour matches Python's json.loads / json.dumps(ensure_ascii=False)
 * where the Qwen4 chat encoder depends on it: ordered objects (a duplicate key keeps its first position and takes
 * the last value), ints kept as exact decimal text, floats printed with repr(), NaN/Infinity accepted, lone
 * surrogate escapes retained as WTF-8, separators ", " and ": ". All values live in a caller-owned arena. */
#include "util.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { JV_NULL, JV_BOOL, JV_INT, JV_FLOAT, JV_STRING, JV_ARRAY, JV_OBJECT } jv_type;

typedef struct jv jv;
struct jv {
    jv_type type;
    bool b;
    double f;                  /* JV_FLOAT */
    const char *s;             /* JV_STRING bytes (WTF-8) / JV_INT canonical decimal text; NUL terminated */
    size_t len;                /* JV_STRING / JV_INT byte length */
    size_t n, cap;             /* JV_ARRAY / JV_OBJECT element count and capacity */
    jv **items;                /* array items, or object values */
    const char **keys;         /* object keys (NUL terminated) */
    size_t *key_lens;
};

jv *jv_parse(m1_arena *a, const char *text, size_t len, char *err, size_t err_size);

jv *jv_null(m1_arena *a);
jv *jv_bool(m1_arena *a, bool v);
jv *jv_int(m1_arena *a, long long v);
jv *jv_str(m1_arena *a, const char *s, size_t n);   /* copies */
jv *jv_arr(m1_arena *a);
jv *jv_obj(m1_arena *a);
int jv_arr_push(m1_arena *a, jv *arr, jv *item);
/* Python dict assignment: replace in place when the key exists, else append. */
int jv_obj_set(m1_arena *a, jv *obj, const char *key, size_t key_len, jv *value);

const jv *jv_get(const jv *obj, const char *key);   /* NULL when obj is not an object or has no key */
size_t jv_find(const jv *obj, const char *key, size_t key_len);   /* member index or (size_t)-1 */

/* json.dumps(v, ensure_ascii=False) appended to out. */
int jv_dumps(const jv *v, m1_buf *out);
int jv_dump_string(m1_buf *out, const char *s, size_t n);   /* quoted + escaped like json.dumps */
/* Python float repr(): shortest round-trip digits, 'e+XX' exponent form when decpt <= -4 or > 16. */
int jv_float_repr(double v, char out[40]);

#ifdef __cplusplus
}
#endif
#endif
