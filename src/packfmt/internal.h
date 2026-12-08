#ifndef M1MOE_PACKFMT_INTERNAL_H
#define M1MOE_PACKFMT_INTERNAL_H

#include "../../include/q4_contract.h"
#include <sys/stat.h>

/* Internal helpers shared by the native pack and Phase 2 fixture readers. */
enum mj_kind { MJ_OBJECT = 1, MJ_ARRAY, MJ_STRING, MJ_NUMBER, MJ_TRUE, MJ_FALSE, MJ_NULL };
typedef struct {
    enum mj_kind kind;
    size_t next, size, length;  /* subtree end, immediate child count (pairs for objects), text bytes */
    const char *text;
} mj_token;
typedef struct {
    char *storage;
    mj_token *tokens;
    size_t count, capacity;
} mj_doc;

int mj_read_at(int dirfd, const char *name, mj_doc *doc);
int mj_parse(mj_doc *doc, const char *text, size_t size);
void mj_free(mj_doc *doc);
const mj_token *mj_key(const mj_doc *doc, const mj_token *object, const char *key);
const mj_token *mj_first(const mj_doc *doc, const mj_token *container);
const mj_token *mj_next(const mj_doc *doc, const mj_token *node);
bool mj_is(const mj_token *node, enum mj_kind kind);
bool mj_eq(const mj_token *node, const char *string);
bool mj_u64(const mj_token *node, uint64_t *value);
bool mj_hex(const mj_token *node, unsigned char *out, size_t size);
bool pf_add(uint64_t a, uint64_t b, uint64_t *out);
bool pf_mul(uint64_t a, uint64_t b, uint64_t *out);
bool pf_align(uint64_t a, uint64_t alignment, uint64_t *out);
bool pf_dense(q4_tensor_view *view, uint32_t dtype, const mj_doc *doc, const mj_token *shape);
bool pf_float_dtype(uint32_t dtype);
uint32_t pf_dtype(const mj_token *node);
uint32_t pf_itemsize(uint32_t dtype);
int pf_open_regular(int dirfd, const char *name, int *fd, uint64_t *size);
int pf_pread(int fd, void *buf, size_t bytes, uint64_t offset);
int pf_error(char *dst, size_t size, int code, const char *fmt, ...);
#endif
