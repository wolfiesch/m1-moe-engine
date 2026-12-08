#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE
#include "internal.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <zlib.h>

/* Normative phase1/pack/FORMAT.md §§1–3, 5–7, 10. */
enum { RESIDENT = 1, EXPERTS, ENGRAM, PLANE_ALIGN = 256, BIG_PLANE = 1 << 20 };
static const char *const kinds[] = {NULL, "resident", "experts", "engram"};
static const char rule[] = "affine-u-g64-f16sb-rne-v1";
static const char *const plane_keys[] = {"q", "scale", "bias"};
static const char gate_up_interleave[] = "row 2i=gate_i, row 2i+1=up_i";

struct resident_entry { const char *name; packfmt_resident_view view; };
struct expert_file { int fd; uint32_t *crc; };
struct engram_section { uint64_t row_start, rows; q4_range range; uint32_t crc; };
struct engram_file {
    uint32_t layer, dim, bits, section_count;
    int fd;
    uint64_t rows, rows_per_page, row_bytes, q_bytes, scale_bytes;
    struct engram_section *sections;
};
struct packfmt {
    mj_doc manifest;
    unsigned char id[16];
    int resident_fd;
    size_t resident_count, expert_file_count, engram_file_count;
    struct resident_entry *resident;
    struct expert_file *expert_files;
    struct engram_file *engram_files;
    uint32_t experts, layers, mtp_layers;
    uint64_t first_expert, expert_stride;
    q4_affine_view gate_up, down;
};

static bool get(const mj_doc *d, const mj_token *obj, const char *k, uint64_t *v) {
    return mj_u64(mj_key(d, obj, k), v);
}
static bool get32(const mj_doc *d, const mj_token *obj, const char *k, uint32_t *v) {
    uint64_t n;
    if (!get(d, obj, k, &n) || n > UINT32_MAX) return false;
    *v = (uint32_t)n;
    return true;
}
static bool eq(const mj_doc *d, const mj_token *obj, const char *k, uint64_t expected) {
    uint64_t v;
    return get(d, obj, k, &v) && v == expected;
}
static bool streq(const mj_doc *d, const mj_token *obj, const char *k, const char *s) {
    return mj_eq(mj_key(d, obj, k), s);
}
static bool str_clean(const mj_token *token) {
    return mj_is(token, MJ_STRING) && token->length && strlen(token->text) == token->length;
}
static bool bits_valid(uint32_t bits) { return bits == 4 || bits == 5 || bits == 6 || bits == 8; }

static uint32_t le32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t le64(const unsigned char *p) { return le32(p) | ((uint64_t)le32(p + 4) << 32); }

static int open_bin(const packfmt *p, int dirfd, const char *rel, uint32_t kind, uint64_t expected,
                    int *fd, mj_doc *meta) {
    const mj_doc *d = &p->manifest;
    const mj_token *listed = mj_key(d, mj_key(d, d->tokens, "files"), rel);
    if (!eq(d, listed, "bytes", expected) || !streq(d, listed, "kind", kinds[kind]) ||
        expected < Q4_FILE_PAGE_BYTES || expected % Q4_FILE_PAGE_BYTES) return PACKFMT_INVALID;
    const char *filename = strrchr(rel, '/');
    uint64_t actual;
    int rc = pf_open_regular(dirfd, filename ? filename + 1 : rel, fd, &actual);
    if (rc) return rc;
    if (actual != expected) return PACKFMT_INVALID;
    unsigned char header[Q4_FILE_PAGE_BYTES];
    rc = pf_pread(*fd, header, sizeof header, 0);
    if (rc) return rc;
    const size_t crc_pos = sizeof header - 4;
    if (crc32(0, header, (uInt)crc_pos) != le32(header + crc_pos)) return PACKFMT_CHECKSUM;
    const uint32_t len = le32(header + 48);
    if (memcmp(header, "M1MOEPK\0", 8) || le32(header + 8) != 1 || le32(header + 12) != kind ||
        memcmp(header + 16, p->id, sizeof p->id) || le64(header + 32) != actual ||
        le64(header + 40) != Q4_FILE_PAGE_BYTES || !len || len > crc_pos - 56 || le32(header + 52))
        return PACKFMT_INVALID;
    for (size_t z = 56 + len; z < crc_pos; ++z)
        if (header[z]) return PACKFMT_INVALID;
    return mj_parse(meta, (const char *)header + 56, len);
}

static bool same_plan(const mj_doc *d, const mj_token *plan, const mj_doc *h, const mj_token *copy) {
    if (!mj_is(plan, MJ_OBJECT) || !mj_is(copy, MJ_OBJECT) || plan->size != copy->size) return false;
    const mj_token *k = mj_first(d, plan);
    for (size_t i = 0; i < plan->size; ++i, k = mj_next(d, k + 1)) {
        uint64_t n;
        if (!mj_u64(k + 1, &n) || n > UINT32_MAX || (n != 16 && !bits_valid((uint32_t)n)) ||
            !eq(h, copy, k->text, n)) return false;
    }
    return true;
}

static bool check_plane(const mj_doc *d, const mj_token *planes, const char *name, uint64_t bytes,
                        uint64_t align, uint64_t *cursor, uint64_t limit, q4_range *out) {
    const mj_token *pair = mj_key(d, planes, name), *off = mj_first(d, pair);
    if (!mj_is(pair, MJ_ARRAY) || pair->size != 2 ||
        !mj_u64(off, &out->offset) || !mj_u64(mj_next(d, off), &out->bytes) || out->bytes != bytes ||
        !pf_align(*cursor, align, cursor) || out->offset != *cursor ||
        !pf_add(*cursor, bytes, cursor) || *cursor > limit) return false;
    return true;
}

static bool affine_sizes(uint32_t rows, uint32_t cols, uint32_t bits, uint64_t *q, uint64_t *sb) {
    if (!rows || !cols || cols % Q4_GROUP_SIZE || !bits_valid(bits)) return false;
    const uint64_t elems = (uint64_t)rows * cols;
    return pf_mul(elems / 8, bits, q) && pf_mul(elems / Q4_GROUP_SIZE, 2, sb);
}

static bool affine_planes(const mj_doc *d, const mj_token *planes, q4_affine_view *v, bool resident,
                          uint64_t *cursor, uint64_t limit) {
    uint64_t q, sb;
    if (!affine_sizes(v->rows, v->cols, v->bits, &q, &sb) ||
        !mj_is(planes, MJ_OBJECT) || planes->size != 3) return false;
    const uint64_t widths[] = {q, sb, sb};
    q4_range *const ranges[] = {&v->q, &v->scale, &v->bias};
    for (size_t i = 0; i < 3; ++i) {
        const uint64_t alignment = resident && widths[i] >= BIG_PLANE ? Q4_FILE_PAGE_BYTES : PLANE_ALIGN;
        if (!check_plane(d, planes, plane_keys[i], widths[i], alignment, cursor, limit, ranges[i])) return false;
    }
    return true;
}

static int resident_compare(const void *a, const void *b) {
    return strcmp(((const struct resident_entry *)a)->name, ((const struct resident_entry *)b)->name);
}

static int read_resident(packfmt *p, int dir) {
    const mj_doc *d = &p->manifest;
    const mj_token *res = mj_key(d, d->tokens, "resident");
    const mj_token *tensors = mj_key(d, res, "tensors");
    const mj_token *classes = mj_key(d, mj_key(d, d->tokens, "quant"), "classes");
    uint64_t size;
    if (!streq(d, res, "file", "resident.bin") || !get(d, res, "bytes", &size) ||
        !mj_is(tensors, MJ_ARRAY)) return PACKFMT_INVALID;
    mj_doc h = {0};
    int rc = open_bin(p, dir, "resident.bin", RESIDENT, size, &p->resident_fd, &h);
    if (!rc && (!eq(&h, h.tokens, "tensors", tensors->size) || !streq(&h, h.tokens, "quant_rule", rule) ||
                !streq(&h, h.tokens, "manifest", "manifest.json") ||
                !same_plan(d, classes, &h, mj_key(&h, h.tokens, "plan")))) rc = PACKFMT_INVALID;
    mj_free(&h);
    if (rc) return rc;
    p->resident_count = tensors->size;
    if (p->resident_count) {
        p->resident = calloc(p->resident_count, sizeof *p->resident);
        if (!p->resident) return PACKFMT_NOMEM;
    }
    uint64_t cursor = Q4_FILE_PAGE_BYTES;
    const mj_token *t = mj_first(d, tensors);
    for (size_t i = 0; i < p->resident_count; ++i, t = mj_next(d, t)) {
        const mj_token *name = mj_key(d, t, "name"), *cls = mj_key(d, t, "class");
        const mj_token *planes = mj_key(d, t, "planes");
        const uint32_t dtype = pf_dtype(mj_key(d, t, "dtype"));
        struct resident_entry *r = &p->resident[i];
        packfmt_resident_view *v = &r->view;
        uint64_t class_bits = 16;
        if (!str_clean(name) || !str_clean(cls) ||
            (!mj_eq(cls, "verbatim") && !get(d, classes, cls->text, &class_bits)) ||
            !pf_dense(&v->tensor, dtype, d, mj_key(d, t, "shape")) ||
            !mj_is(planes, MJ_OBJECT) || !get32(d, t, "crc32", &v->crc32)) return PACKFMT_INVALID;
        r->name = name->text;
        v->fd = p->resident_fd;
        if (streq(d, t, "storage", "raw")) {
            const uint64_t bytes = v->tensor.range.bytes;
            if (class_bits != 16 || planes->size != 1 ||
                !check_plane(d, planes, "data", bytes, bytes >= BIG_PLANE ? Q4_FILE_PAGE_BYTES : PLANE_ALIGN,
                             &cursor, size, &v->tensor.range)) return PACKFMT_INVALID;
        } else if (streq(d, t, "storage", "affine")) {
            if (!pf_float_dtype(dtype) || v->tensor.rank != 2 ||
                v->tensor.shape[0] > UINT32_MAX || v->tensor.shape[1] > UINT32_MAX ||
                !get32(d, t, "bits", &v->affine.bits) || v->affine.bits != class_bits) return PACKFMT_INVALID;
            v->is_affine = true;
            v->tensor.range = (q4_range){0, 0};
            v->affine.rows = (uint32_t)v->tensor.shape[0];
            v->affine.cols = (uint32_t)v->tensor.shape[1];
            v->affine.group = Q4_GROUP_SIZE;
            if (!affine_planes(d, planes, &v->affine, true, &cursor, size)) return PACKFMT_INVALID;
        } else return PACKFMT_INVALID;
    }
    if (!pf_align(cursor, Q4_FILE_PAGE_BYTES, &cursor) || cursor != size) return PACKFMT_INVALID;
    if (p->resident_count) qsort(p->resident, p->resident_count, sizeof *p->resident, resident_compare);
    for (size_t i = 1; i < p->resident_count; ++i)
        if (!resident_compare(&p->resident[i - 1], &p->resident[i])) return PACKFMT_INVALID;
    return PACKFMT_OK;
}

static bool expert_geom(const mj_doc *d, const mj_token *geo, uint32_t hidden, uint32_t inter,
                        uint64_t *stride, uint64_t *blob, q4_affine_view *gu, q4_affine_view *dn) {
    if (!eq(d, geo, "group", Q4_GROUP_SIZE) || !eq(d, geo, "bits", 4) || inter > UINT32_MAX / 2)
        return false;
    *gu = (q4_affine_view){.rows = 2 * inter, .cols = hidden, .bits = 4, .group = Q4_GROUP_SIZE};
    *dn = (q4_affine_view){.rows = hidden, .cols = inter, .bits = 4, .group = Q4_GROUP_SIZE};
    const mj_token *ts = mj_key(d, geo, "tensors");
    const mj_token *gate = mj_key(d, ts, "gate_up"), *down = mj_key(d, ts, "down");
    uint64_t cursor = 0;
    return mj_is(ts, MJ_OBJECT) && ts->size == 2 &&
           eq(d, gate, "rows", gu->rows) && eq(d, gate, "k", gu->cols) &&
           eq(d, down, "rows", dn->rows) && eq(d, down, "k", dn->cols) &&
           affine_planes(d, mj_key(d, gate, "planes"), gu, false, &cursor, UINT64_MAX) &&
           affine_planes(d, mj_key(d, down, "planes"), dn, false, &cursor, UINT64_MAX) &&
           pf_align(cursor, PLANE_ALIGN, blob) && eq(d, geo, "blob_bytes", *blob) &&
           pf_align(*blob, Q4_FILE_PAGE_BYTES, stride) && eq(d, geo, "stride", *stride);
}

static int read_experts(packfmt *p, int dir) {
    const mj_doc *d = &p->manifest;
    const mj_token *ex = mj_key(d, d->tokens, "experts"), *model = mj_key(d, d->tokens, "model");
    const mj_token *list = mj_key(d, ex, "files");
    const bool with_mtp = mj_is(mj_key(d, d->tokens, "with_mtp"), MJ_TRUE);
    uint32_t hidden, inter, layers, mtp_layers = 0;
    uint64_t blob, size;
    if (!get32(d, model, "hidden", &hidden) || !get32(d, model, "moe_intermediate", &inter) ||
        !get32(d, model, "layers", &layers) || !layers ||
        (with_mtp && (!get32(d, model, "mtp_layers", &mtp_layers) || !mtp_layers)) ||
        !get32(d, ex, "experts_per_file", &p->experts) || !p->experts || !eq(d, model, "experts", p->experts) ||
        !get(d, ex, "first_offset", &p->first_expert) || p->first_expert != Q4_FILE_PAGE_BYTES ||
        !expert_geom(d, mj_key(d, ex, "geometry"), hidden, inter, &p->expert_stride, &blob, &p->gate_up, &p->down) ||
        !pf_mul(p->expert_stride, p->experts, &size) || !pf_add(size, p->first_expert, &size) ||
        !mj_is(list, MJ_ARRAY) || list->size != (uint64_t)layers + mtp_layers) return PACKFMT_INVALID;
    p->expert_files = calloc(list->size, sizeof *p->expert_files);
    if (!p->expert_files) return PACKFMT_NOMEM;
    p->expert_file_count = list->size;
    p->layers = layers;
    p->mtp_layers = mtp_layers;
    for (size_t i = 0; i < list->size; ++i) p->expert_files[i].fd = -1;
    const mj_token *file = mj_first(d, list);
    for (size_t i = 0; i < list->size; ++i, file = mj_next(d, file)) {
        const mj_token *flag = mj_key(d, file, "mtp"), *crcs = mj_key(d, file, "blob_crc32");
        const bool mtp = mj_is(flag, MJ_TRUE);
        uint32_t layer;
        if ((!mtp && !mj_is(flag, MJ_FALSE)) || !get32(d, file, "layer", &layer) ||
            layer >= (mtp ? mtp_layers : layers) || !eq(d, file, "bytes", size) ||
            !mj_is(crcs, MJ_ARRAY) || crcs->size != p->experts) return PACKFMT_INVALID;
        struct expert_file *ef = &p->expert_files[(mtp ? (size_t)layers : 0) + layer];
        if (ef->fd >= 0) return PACKFMT_INVALID;
        char path[64];
        snprintf(path, sizeof path, "experts/%s_%02u.bin", mtp ? "mtp" : "layer", layer);
        if (!streq(d, file, "file", path)) return PACKFMT_INVALID;
        mj_doc h = {0};
        int rc = open_bin(p, dir, path, EXPERTS, size, &ef->fd, &h);
        if (!rc) {
            uint64_t head_stride, head_blob;
            q4_affine_view gu, dn;
            if (!eq(&h, h.tokens, "layer", layer) ||
                !mj_is(mj_key(&h, h.tokens, "mtp"), mtp ? MJ_TRUE : MJ_FALSE) ||
                !eq(&h, h.tokens, "experts", p->experts) || !eq(&h, h.tokens, "hidden", hidden) ||
                !eq(&h, h.tokens, "inter", inter) || !eq(&h, h.tokens, "first_offset", p->first_expert) ||
                !streq(&h, h.tokens, "gate_up_interleave", gate_up_interleave) ||
                !expert_geom(&h, h.tokens, hidden, inter, &head_stride, &head_blob, &gu, &dn)) rc = PACKFMT_INVALID;
        }
        mj_free(&h);
        if (rc) return rc;
        ef->crc = calloc(p->experts, sizeof *ef->crc);
        if (!ef->crc) return PACKFMT_NOMEM;
        const mj_token *crc = mj_first(d, crcs);
        for (uint32_t e = 0; e < p->experts; ++e, crc = mj_next(d, crc)) {
            uint64_t n;
            if (!mj_u64(crc, &n) || n > UINT32_MAX) return PACKFMT_INVALID;
            ef->crc[e] = (uint32_t)n;
        }
    }
    return PACKFMT_OK;
}

static bool engram_geom(const mj_doc *d, const mj_token *geo, struct engram_file *f) {
    if (!get32(d, geo, "dim", &f->dim) || !f->dim || !get32(d, geo, "bits", &f->bits)) return false;
    if (f->bits == 16) {
        f->q_bytes = (uint64_t)f->dim * 2;
        f->scale_bytes = 0;
    } else if (!affine_sizes(1, f->dim, f->bits, &f->q_bytes, &f->scale_bytes)) return false;
    f->row_bytes = f->q_bytes + 2 * f->scale_bytes;
    f->rows_per_page = Q4_ENGRAM_PAGE_BYTES / f->row_bytes;
    return f->rows_per_page && eq(d, geo, "rows_per_page", f->rows_per_page) &&
           eq(d, geo, "page_bytes", Q4_ENGRAM_PAGE_BYTES) && eq(d, geo, "row_bytes", f->row_bytes) &&
           eq(d, geo, "q_bytes", f->q_bytes) && eq(d, geo, "scale_bytes", f->scale_bytes);
}

static bool section_header(const mj_doc *h, const mj_token *section, const uint64_t values[5]) {
    if (!mj_is(section, MJ_ARRAY) || section->size != 5) return false;
    const mj_token *field = mj_first(h, section);
    for (size_t i = 0; i < 5; ++i, field = mj_next(h, field)) {
        uint64_t n;
        if (!mj_u64(field, &n) || n != values[i]) return false;
    }
    return true;
}

static int check_engram(const mj_doc *d, const mj_token *table, struct engram_file *f, uint64_t size,
                        const mj_doc *h) {
    const mj_token *sections = mj_key(d, table, "sections");
    const mj_token *hsections = mj_key(h, h->tokens, "sections");
    struct engram_file header_geo;
    if (!eq(h, h->tokens, "layer", f->layer) || !eq(h, h->tokens, "rows", f->rows) ||
        !engram_geom(h, h->tokens, &header_geo) || header_geo.dim != f->dim || header_geo.bits != f->bits ||
        !mj_is(hsections, MJ_ARRAY) || !mj_is(sections, MJ_ARRAY) || hsections->size != f->section_count ||
        sections->size != f->section_count || !eq(h, h->tokens, "shards", f->section_count)) return PACKFMT_INVALID;
    f->sections = calloc(f->section_count, sizeof *f->sections);
    if (!f->sections) return PACKFMT_NOMEM;
    uint64_t row_start = 0, off = Q4_FILE_PAGE_BYTES;
    const mj_token *s = mj_first(d, sections), *hs = mj_first(h, hsections);
    for (uint32_t i = 0; i < f->section_count; ++i, s = mj_next(d, s), hs = mj_next(h, hs)) {
        struct engram_section *sec = &f->sections[i];
        if (!eq(d, s, "shard", i) || !get(d, s, "rows", &sec->rows) || !sec->rows ||
            !eq(d, s, "row_start", row_start) || !eq(d, s, "offset", off) ||
            !get32(d, s, "crc32", &sec->crc)) return PACKFMT_INVALID;
        const uint64_t pages = 1 + (sec->rows - 1) / f->rows_per_page;
        uint64_t bytes;
        if (!eq(d, s, "pages", pages) || !pf_mul(pages, Q4_ENGRAM_PAGE_BYTES, &bytes) ||
            !pf_align(bytes, Q4_FILE_PAGE_BYTES, &bytes) || !eq(d, s, "bytes", bytes) ||
            !section_header(h, hs, (uint64_t[]){row_start, sec->rows, pages, off, bytes})) return PACKFMT_INVALID;
        sec->row_start = row_start;
        sec->range = (q4_range){off, bytes};
        if (!pf_add(row_start, sec->rows, &row_start) || !pf_add(off, bytes, &off)) return PACKFMT_INVALID;
    }
    return row_start == f->rows && off == size ? PACKFMT_OK : PACKFMT_INVALID;
}

static int read_engrams(packfmt *p, int dir) {
    const mj_doc *d = &p->manifest;
    const mj_token *list = mj_key(d, d->tokens, "engram"), *model = mj_key(d, d->tokens, "model");
    const mj_token *ple = mj_key(d, model, "ple_layer_ids");
    const mj_token *classes = mj_key(d, mj_key(d, d->tokens, "quant"), "classes");
    uint32_t split, layers, embed_dim, ngram_size, heads_per_ngram, bits;
    uint64_t heads;
    if (!mj_is(list, MJ_ARRAY) || !mj_is(ple, MJ_ARRAY) || list->size != ple->size ||
        !get32(d, model, "layers", &layers)) return PACKFMT_INVALID;
    if (!list->size) return PACKFMT_OK;
    if (!get32(d, model, "split_ngram_parts", &split) || !split || !get32(d, model, "ple_embed_dim", &embed_dim) ||
        !get32(d, model, "ngram_size", &ngram_size) || ngram_size < 2 ||
        !get32(d, model, "heads_per_ngram", &heads_per_ngram) || !heads_per_ngram ||
        !get32(d, classes, "engram_table", &bits)) return PACKFMT_INVALID;
    heads = (uint64_t)(ngram_size - 1) * heads_per_ngram;
    if (embed_dim % heads) return PACKFMT_INVALID;
    p->engram_files = calloc(list->size, sizeof *p->engram_files);
    if (!p->engram_files) return PACKFMT_NOMEM;
    p->engram_file_count = list->size;
    for (size_t i = 0; i < list->size; ++i) p->engram_files[i].fd = -1;
    const mj_token *t = mj_first(d, list);
    for (size_t i = 0; i < list->size; ++i, t = mj_next(d, t)) {
        struct engram_file *f = &p->engram_files[i];
        uint64_t size, ple_index, ple_layer;
        if (!get32(d, t, "layer", &f->layer) || f->layer >= layers ||
            (i && f->layer <= p->engram_files[i - 1].layer) ||
            !get(d, t, "ple_layer_index", &ple_index) || ple_index >= ple->size ||
            !get(d, t, "rows", &f->rows) || !get(d, t, "bytes", &size) ||
            !engram_geom(d, mj_key(d, t, "geometry"), f) || f->bits != bits || f->dim != embed_dim / heads)
            return PACKFMT_INVALID;
        const mj_token *id = mj_first(d, ple);
        for (uint64_t j = 0; j < ple_index; ++j) id = mj_next(d, id);
        if (!mj_u64(id, &ple_layer) || ple_layer != (uint64_t)f->layer + 1) return PACKFMT_INVALID;
        f->section_count = split;
        char path[64];
        snprintf(path, sizeof path, "engram/layer_%02u.bin", f->layer);
        if (!streq(d, t, "file", path)) return PACKFMT_INVALID;
        mj_doc h = {0};
        int rc = open_bin(p, dir, path, ENGRAM, size, &f->fd, &h);
        if (!rc) rc = check_engram(d, t, f, size, &h);
        mj_free(&h);
        if (rc) return rc;
    }
    return PACKFMT_OK;
}

/* Validate the known directory inventory, including interrupted conversion
 * markers. Never follow a manifest-supplied path into another directory. */
static int check_dir(const mj_doc *d, int fd, const char *dir, size_t count, bool engram) {
    int copy = dup(fd);
    if (copy < 0) return PACKFMT_IO;
    DIR *stream = fdopendir(copy);
    if (!stream) { close(copy); return PACKFMT_IO; }
    size_t seen = 0;
    const mj_token *files = mj_key(d, d->tokens, "files");
    int rc = PACKFMT_OK;
    for (;;) {
        errno = 0;
        const struct dirent *e = readdir(stream);
        if (!e) { if (errno) rc = PACKFMT_IO; break; }
        const char *n = e->d_name;
        if (!strcmp(n, ".") || !strcmp(n, "..")) continue;
        if (dir) {
            char path[80];
            int len = snprintf(path, sizeof path, "%s/%s", dir, n);
            if (len < 0 || (size_t)len >= sizeof path || !mj_key(d, files, path)) { rc = PACKFMT_INVALID; break; }
        } else if (strcmp(n, "manifest.json") && strcmp(n, "resident.bin") && strcmp(n, "experts") &&
                   (!engram || strcmp(n, "engram"))) { rc = PACKFMT_INVALID; break; }
        ++seen;
    }
    closedir(stream);
    return rc ? rc : seen == count ? PACKFMT_OK : PACKFMT_INVALID;
}

static int open_pack(packfmt *p, int root, const char **where) {
    *where = "manifest.json";
    mj_doc *d = &p->manifest;
    int rc = mj_read_at(root, *where, d);
    if (rc) return rc;
    const mj_token *m = d->tokens, *al = mj_key(d, m, "alignment"), *qu = mj_key(d, m, "quant");
    const mj_token *mtp = mj_key(d, m, "with_mtp"), *files = mj_key(d, m, "files");
    if (!streq(d, m, "format", "m1moe-pack") || !eq(d, m, "format_version", 1) ||
        !mj_is(mj_key(d, m, "complete"), MJ_TRUE) || !mj_hex(mj_key(d, m, "pack_id"), p->id, sizeof p->id) ||
        !eq(d, al, "page", Q4_FILE_PAGE_BYTES) || !eq(d, al, "plane", PLANE_ALIGN) ||
        !eq(d, al, "big_plane", BIG_PLANE) || !eq(d, al, "engram_page", Q4_ENGRAM_PAGE_BYTES) ||
        !streq(d, qu, "rule", rule) || !eq(d, qu, "group", Q4_GROUP_SIZE) || !eq(d, qu, "expert_bits", 4) ||
        !streq(d, qu, "scale_bias_dtype", "float16") || (!mj_is(mtp, MJ_TRUE) && !mj_is(mtp, MJ_FALSE)) ||
        !mj_is(files, MJ_OBJECT)) return PACKFMT_INVALID;
    *where = "resident.bin";
    rc = read_resident(p, root);
    if (rc) return rc;
    *where = "experts";
    int sub = openat(root, *where, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_DIRECTORY);
    if (sub < 0) return PACKFMT_IO;
    rc = read_experts(p, sub);
    if (!rc) rc = check_dir(d, sub, *where, p->expert_file_count, false);
    close(sub);
    if (rc) return rc;
    *where = "engram";
    const mj_token *engram = mj_key(d, m, "engram");
    if (!mj_is(engram, MJ_ARRAY)) return PACKFMT_INVALID;
    sub = openat(root, *where, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_DIRECTORY);
    if (sub < 0 && (engram->size || errno != ENOENT)) return PACKFMT_IO;
    const bool have_engram_dir = sub >= 0;
    rc = read_engrams(p, sub);
    if (!rc && sub >= 0) rc = check_dir(d, sub, *where, p->engram_file_count, false);
    if (sub >= 0) close(sub);
    if (rc) return rc;
    *where = "pack inventory";
    if (files->size != 1 + p->expert_file_count + p->engram_file_count) return PACKFMT_INVALID;
    return check_dir(d, root, NULL, have_engram_dir ? 4 : 3, have_engram_dir);
}

int packfmt_open(const char *directory, packfmt **out, char *error, size_t error_size) {
    if (error && error_size) *error = 0;
    if (!out) return pf_error(error, error_size, PACKFMT_INVALID, "missing pack output handle");
    *out = NULL;
    if (!directory) return pf_error(error, error_size, PACKFMT_INVALID, "missing pack directory");
    int root = open(directory, O_RDONLY | O_CLOEXEC | O_DIRECTORY);
    if (root < 0) return pf_error(error, error_size, PACKFMT_IO, "cannot open pack directory: %s", strerror(errno));
    packfmt *p = calloc(1, sizeof *p);
    if (!p) { close(root); return pf_error(error, error_size, PACKFMT_NOMEM, "cannot allocate pack handle"); }
    p->resident_fd = -1;
    const char *where;
    int rc = open_pack(p, root, &where);
    close(root);
    if (rc) {
        packfmt_close(p);
        return pf_error(error, error_size, rc, "%s: %s", where,
                        rc == PACKFMT_CHECKSUM ? "header CRC32 mismatch" : rc == PACKFMT_INVALID ?
                        "invalid format or layout" : rc == PACKFMT_NOMEM ? "out of memory" : "I/O error");
    }
    free(p->manifest.tokens);  /* only string storage is borrowed by resident names */
    p->manifest.tokens = NULL;
    *out = p;
    return PACKFMT_OK;
}

void packfmt_close(packfmt *p) {
    if (!p) return;
    if (p->resident_fd >= 0) close(p->resident_fd);
    for (size_t i = 0; i < p->expert_file_count; ++i) {
        if (p->expert_files[i].fd >= 0) close(p->expert_files[i].fd);
        free(p->expert_files[i].crc);
    }
    for (size_t i = 0; i < p->engram_file_count; ++i) {
        if (p->engram_files[i].fd >= 0) close(p->engram_files[i].fd);
        free(p->engram_files[i].sections);
    }
    free(p->resident);
    free(p->expert_files);
    free(p->engram_files);
    mj_free(&p->manifest);
    free(p);
}

int packfmt_pack_id(const packfmt *p, uint8_t out[16]) {
    if (!p || !out) return PACKFMT_INVALID;
    memcpy(out, p->id, sizeof p->id);
    return PACKFMT_OK;
}

int packfmt_resident(const packfmt *p, const char *name, packfmt_resident_view *out) {
    if (!p || !name || !out) return PACKFMT_INVALID;
    if (!p->resident_count) return PACKFMT_NOT_FOUND;
    const struct resident_entry key = {.name = name};
    const struct resident_entry *r = bsearch(&key, p->resident, p->resident_count, sizeof *r, resident_compare);
    if (!r) return PACKFMT_NOT_FOUND;
    *out = r->view;
    return PACKFMT_OK;
}

static void relocate(q4_affine_view *v, uint64_t base) {
    v->q.offset += base;
    v->scale.offset += base;
    v->bias.offset += base;
}

int packfmt_expert(const packfmt *p, uint32_t layer, bool mtp, uint32_t expert, packfmt_expert_view *out) {
    if (!p || !out) return PACKFMT_INVALID;
    if (expert >= p->experts || layer >= (mtp ? p->mtp_layers : p->layers)) return PACKFMT_NOT_FOUND;
    const struct expert_file *f = &p->expert_files[(mtp ? (size_t)p->layers : 0) + layer];
    const uint64_t off = p->first_expert + p->expert_stride * expert;
    *out = (packfmt_expert_view){.fd = f->fd, .blob = {off, p->expert_stride},
                               .gate_up = p->gate_up, .down = p->down, .crc32 = f->crc[expert]};
    relocate(&out->gate_up, off);
    relocate(&out->down, off);
    return PACKFMT_OK;
}

int packfmt_engram_row(const packfmt *p, uint32_t layer, uint64_t row, packfmt_engram_view *out) {
    if (!p || !out) return PACKFMT_INVALID;
    for (size_t i = 0; i < p->engram_file_count; ++i) {
        const struct engram_file *f = &p->engram_files[i];
        if (f->layer != layer) continue;
        if (row >= f->rows) return PACKFMT_NOT_FOUND;
        uint32_t lo = 0, hi = f->section_count;
        while (hi - lo > 1) {
            const uint32_t mid = lo + (hi - lo) / 2;
            if (f->sections[mid].row_start <= row) lo = mid; else hi = mid;
        }
        const struct engram_section *s = &f->sections[lo];
        const uint64_t local = row - s->row_start;
        const uint64_t off = s->range.offset + (local / f->rows_per_page) * Q4_ENGRAM_PAGE_BYTES +
                             (local % f->rows_per_page) * f->row_bytes;
        *out = (packfmt_engram_view){.fd = f->fd, .row = {off, f->row_bytes}, .is_affine = f->bits != 16,
                                    .tensor = {.dtype = Q4_DTYPE_BF16, .rank = 1,
                                               .shape = {f->dim}, .strides = {2}},
                                    .section = s->range, .section_crc32 = s->crc};
        if (out->is_affine) {
            const uint64_t scale = off + f->q_bytes;
            out->affine = (q4_affine_view){.rows = 1, .cols = f->dim, .bits = f->bits, .group = Q4_GROUP_SIZE,
                                           .q = {off, f->q_bytes}, .scale = {scale, f->scale_bytes},
                                           .bias = {scale + f->scale_bytes, f->scale_bytes}};
        } else out->tensor.range = out->row;
        return PACKFMT_OK;
    }
    return PACKFMT_NOT_FOUND;
}

static int verify_crc(int fd, const q4_range *ranges, size_t count, uint32_t expected) {
    unsigned char buf[64 * 1024];
    uLong crc = 0;
    for (size_t i = 0; i < count; ++i) {
        uint64_t off = ranges[i].offset, left = ranges[i].bytes;
        while (left) {
            const size_t n = left < sizeof buf ? (size_t)left : sizeof buf;
            int rc = pf_pread(fd, buf, n, off);
            if (rc) return rc;
            crc = crc32(crc, buf, (uInt)n);
            off += n;
            left -= n;
        }
    }
    return crc == expected ? PACKFMT_OK : PACKFMT_CHECKSUM;
}

int packfmt_verify_resident(const packfmt_resident_view *view) {
    if (!view) return PACKFMT_INVALID;
    if (!view->is_affine) return verify_crc(view->fd, &view->tensor.range, 1, view->crc32);
    return verify_crc(view->fd, (q4_range[]){view->affine.q, view->affine.scale, view->affine.bias}, 3, view->crc32);
}
int packfmt_verify_expert(const packfmt_expert_view *view) {
    return view ? verify_crc(view->fd, &view->blob, 1, view->crc32) : PACKFMT_INVALID;
}
int packfmt_verify_engram_section(const packfmt_engram_view *view) {
    return view ? verify_crc(view->fd, &view->section, 1, view->section_crc32) : PACKFMT_INVALID;
}
