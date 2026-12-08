#define _POSIX_C_SOURCE 200809L
#include "fixture.h"
#include "../../src/packfmt/internal.h"

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

struct fixture_entry {
    const char *name;
    q4_tensor_view tensor;
    unsigned char sha256[CC_SHA256_DIGEST_LENGTH];
};
struct fixture {
    mj_doc index;
    fixture_identity id;
    struct fixture_entry *entries;
    const unsigned char *payload;
    size_t size;
};

static bool zero(const unsigned char *p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (p[i]) return false;
    return true;
}

static bool digest_matches(const unsigned char *p, size_t bytes, const unsigned char *expected) {
    CC_SHA256_CTX ctx;
    unsigned char have[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Init(&ctx);
    while (bytes) {
        const CC_LONG chunk = bytes > UINT32_MAX ? UINT32_MAX : (CC_LONG)bytes;
        CC_SHA256_Update(&ctx, p, chunk);
        p += chunk;
        bytes -= chunk;
    }
    CC_SHA256_Final(have, &ctx);
    return memcmp(have, expected, sizeof have) == 0;
}

static int by_offset(const void *a, const void *b) {
    const q4_range ra = ((const struct fixture_entry *)a)->tensor.range;
    const q4_range rb = ((const struct fixture_entry *)b)->tensor.range;
    if (ra.offset != rb.offset) return ra.offset < rb.offset ? -1 : 1;
    return (ra.bytes > rb.bytes) - (ra.bytes < rb.bytes);
}
static int by_name(const void *a, const void *b) {
    return strcmp(((const struct fixture_entry *)a)->name, ((const struct fixture_entry *)b)->name);
}

static int read_index(fixture *f, int root, char *err, size_t cap) {
    mj_doc *d = &f->index;
    int rc = mj_read_at(root, "index.json", d);
    if (rc) return pf_error(err, cap, rc, "could not read fixture index.json (%d)", rc);
    const mj_token *head = d->tokens, *entries = mj_key(d, head, "tensors");
    const mj_token *alignment_token = mj_key(d, head, "alignment");
    uint64_t layer, version, alignment = 1;
    if (!mj_eq(mj_key(d, head, "format"), "m1moe-fixture") ||
        !mj_u64(mj_key(d, head, "version"), &version) || version != 1 ||
        !mj_hex(mj_key(d, head, "pack_id"), f->id.pack_id, sizeof f->id.pack_id) ||
        !mj_u64(mj_key(d, head, "layer"), &layer) || layer > UINT32_MAX || !mj_is(entries, MJ_OBJECT) ||
        (alignment_token && (!mj_u64(alignment_token, &alignment) || !alignment || (alignment & (alignment - 1)))))
        return pf_error(err, cap, FIXTURE_INVALID, "invalid fixture index identity or tensors object");
    f->id.layer = (uint32_t)layer;
    f->id.tensor_count = entries->size;
    if (entries->size) {
        f->entries = calloc(entries->size, sizeof *f->entries);
        if (!f->entries) return pf_error(err, cap, FIXTURE_NOMEM, "cannot allocate tensor index");
    }
    int fd;
    uint64_t size;
    rc = pf_open_regular(root, "payload.bin", &fd, &size);
    if (rc) return pf_error(err, cap, rc, "cannot open regular payload.bin");
    const mj_token *payload = mj_key(d, head, "payload");
    uint64_t listed;
    unsigned char payload_sha[CC_SHA256_DIGEST_LENGTH];
    if (size > SIZE_MAX || (payload && (!mj_eq(mj_key(d, payload, "file"), "payload.bin") ||
        !mj_u64(mj_key(d, payload, "bytes"), &listed) || listed != size ||
        !mj_hex(mj_key(d, payload, "sha256"), payload_sha, sizeof payload_sha)))) {
        close(fd);
        return pf_error(err, cap, FIXTURE_INVALID, "payload size/metadata mismatch");
    }
    f->size = (size_t)size;
    const mj_token *key = mj_first(d, entries);
    for (size_t i = 0; i < entries->size; ++i, key = mj_next(d, key + 1)) {
        const mj_token *val = key + 1;
        struct fixture_entry *e = &f->entries[i];
        uint64_t off, bytes;
        e->name = key->text;
        if (!key->length || !pf_dense(&e->tensor, pf_dtype(mj_key(d, val, "dtype")), d, mj_key(d, val, "shape")) ||
            !mj_u64(mj_key(d, val, "offset"), &off) || off % alignment || off > size ||
            !mj_u64(mj_key(d, val, "bytes"), &bytes) || bytes != e->tensor.range.bytes || bytes > size - off ||
            !mj_hex(mj_key(d, val, "sha256"), e->sha256, sizeof e->sha256)) {
            close(fd);
            return pf_error(err, cap, FIXTURE_INVALID, "%s: invalid dtype/shape, range, or SHA256", e->name);
        }
        e->tensor.range.offset = off;
    }
    /* Producers may sort object keys lexically; byte order is independent. */
    if (entries->size) qsort(f->entries, entries->size, sizeof *f->entries, by_offset);
    uint64_t end = 0;
    for (size_t i = 0; i < entries->size; ++i) {
        const struct fixture_entry *e = &f->entries[i];
        if (e->tensor.range.offset < end) {
            close(fd);
            return pf_error(err, cap, FIXTURE_INVALID, "%s: overlapping payload range", e->name);
        }
        end = e->tensor.range.offset + e->tensor.range.bytes;
    }
    if (size) {
        void *mapping = mmap(NULL, f->size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapping == MAP_FAILED) {
            const int saved = errno;
            close(fd);
            return pf_error(err, cap, FIXTURE_IO, "cannot map payload.bin: %s", strerror(saved));
        }
        f->payload = mapping;
    }
    close(fd);
    end = 0;
    for (size_t i = 0; i < entries->size; ++i) {
        const struct fixture_entry *e = &f->entries[i];
        const uint64_t off = e->tensor.range.offset, bytes = e->tensor.range.bytes;
        if (off > end && !zero(f->payload + end, (size_t)(off - end)))
            return pf_error(err, cap, FIXTURE_INVALID, "%s: nonzero payload padding before tensor", e->name);
        if (!digest_matches(f->payload ? f->payload + off : NULL, (size_t)bytes, e->sha256))
            return pf_error(err, cap, FIXTURE_CHECKSUM, "%s: tensor SHA256 mismatch", e->name);
        end = off + bytes;
    }
    if (size > end && !zero(f->payload + end, (size_t)(size - end)))
        return pf_error(err, cap, FIXTURE_INVALID, "nonzero payload padding after last tensor");
    if (payload && !digest_matches(f->payload, f->size, payload_sha))
        return pf_error(err, cap, FIXTURE_CHECKSUM, "payload SHA256 mismatch");
    if (entries->size) qsort(f->entries, entries->size, sizeof *f->entries, by_name);
    return FIXTURE_OK;
}

int fixture_open(const char *directory, fixture **out, char *error, size_t error_size) {
    if (error && error_size) *error = 0;
    if (!out) return pf_error(error, error_size, FIXTURE_INVALID, "missing fixture output handle");
    *out = NULL;
    if (!directory) return pf_error(error, error_size, FIXTURE_INVALID, "missing fixture directory");
    int root = open(directory, O_RDONLY | O_CLOEXEC | O_DIRECTORY);
    if (root < 0) return pf_error(error, error_size, FIXTURE_IO, "cannot open fixture directory: %s", strerror(errno));
    fixture *f = calloc(1, sizeof *f);
    if (!f) { close(root); return pf_error(error, error_size, FIXTURE_NOMEM, "cannot allocate fixture handle"); }
    int rc = read_index(f, root, error, error_size);
    close(root);
    if (rc) { fixture_close(f); return rc; }
    free(f->index.tokens);  /* only string storage is borrowed by tensor names */
    f->index.tokens = NULL;
    *out = f;
    return FIXTURE_OK;
}

void fixture_close(fixture *f) {
    if (!f) return;
    if (f->payload) munmap((void *)f->payload, f->size);
    free(f->entries);
    mj_free(&f->index);
    free(f);
}

fixture_identity fixture_get_identity(const fixture *f) { return f->id; }

int fixture_tensor(const fixture *f, const char *name, fixture_tensor_view *out) {
    if (!f || !name || !out) return FIXTURE_INVALID;
    if (!f->id.tensor_count) return FIXTURE_NOT_FOUND;
    const struct fixture_entry key = {.name = name};
    const struct fixture_entry *entry = bsearch(&key, f->entries, f->id.tensor_count, sizeof *entry, by_name);
    if (!entry) return FIXTURE_NOT_FOUND;
    *out = (fixture_tensor_view){entry->tensor, f->payload ? f->payload + entry->tensor.range.offset : NULL};
    return FIXTURE_OK;
}
