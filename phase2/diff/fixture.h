#ifndef M1MOE_FIXTURE_H
#define M1MOE_FIXTURE_H

#include "../../include/q4_contract.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct fixture fixture;
enum {
    FIXTURE_OK = 0, FIXTURE_NOT_FOUND = 1, FIXTURE_INVALID = 2,
    FIXTURE_IO = 3, FIXTURE_CHECKSUM = 4, FIXTURE_NOMEM = 5
};

typedef struct {
    q4_tensor_view tensor;       /* original exact dtype and dense byte strides */
    const void *data;           /* borrowed; range.offset already applied */
} fixture_tensor_view;

typedef struct {
    unsigned char pack_id[16];
    q4_u32 layer;                /* zero-based model layer; PLE is L01 */
    size_t tensor_count;
} fixture_identity;

/* m1moe-fixture v1: index.json {format,version,pack_id,layer,tensors};
 * tensors[name] {dtype,shape,offset,bytes,sha256}. Optional payload identity
 * and alignment are checked when present. Unrecognized fields are retained
 * in the producer's index but do not affect tensor interpretation here.
 * Requires immutable files until close. The reader maps, validates all SHA256
 * slices and only then lends read-only views; it never copies the payload. */
int fixture_open(const char *directory, fixture **out, char *error, size_t error_size);
void fixture_close(fixture *f);
fixture_identity fixture_get_identity(const fixture *f);
int fixture_tensor(const fixture *f, const char *name, fixture_tensor_view *out);

#ifdef __cplusplus
}
#endif
#endif
