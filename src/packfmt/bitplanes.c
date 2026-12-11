#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE
#include "../../include/q4_bitplanes.h"
#include "internal.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <zlib.h>

/* Normative phase1/pack/SPLIT.md. Reads the split sidecar manifest and per-layer hi/lo files of a base pack;
 * every number that locates bytes is re-derived from hidden/inter/experts and compared with the file before
 * it is exposed. Payload is never scanned at open. */
enum {
    PLANE_ALIGN = 256, MAX_LAYERS = 1024, MAX_EXPERTS = 1 << 16, MAX_DIM = 1 << 20,
    PLANE_CHUNK = 16384, FIXED_HEADER = 56, JSON_BASE_LIMIT = 16 * 1024 * 1024,
    SPLIT_V1 = 1, SPLIT_V2 = 2, SPLIT_V3 = 3, SPLIT_V4 = 4, BASE_VERSION = 1, BASE_KIND_EXPERTS = 2
};
static const char FORMAT_NAME[] = "m1moe-bitplanes";
static const char BASE_FORMAT_NAME[] = "m1moe-pack";
static const unsigned char MAGIC[8] = {'M', '1', 'M', 'O', 'E', 'B', 'P', 0};
static const unsigned char BASE_MAGIC[8] = {'M', '1', 'M', 'O', 'E', 'P', 'K', 0};

struct layer {
    uint32_t layer, mtp, present;
    int hi_fd, lo_fd;
    uint32_t *crc;      /* [3 * experts]: hi, lo, base blob crc32 indexed by expert id */
    uint8_t *has;       /* [experts] */
};
struct q4bp {
    q4bp_info info;
    q4bp_geometry tail;     /* v4: layers at or past info.fit_layers; unset otherwise */
    struct layer *layers;
    size_t meta_bytes;
};
struct ctx { char *err; size_t err_size; };
struct expect {
    uint32_t layer, mtp, slot, present, version;
    const uint32_t *ids;
    const char *base_file;
    char base_pack_hex[33];
};

static int fail(const struct ctx *c, int code, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static int fail(const struct ctx *c, int code, const char *fmt, ...) {
    if (c && c->err && c->err_size) {
        va_list args;
        va_start(args, fmt);
        vsnprintf(c->err, c->err_size, fmt, args);
        va_end(args);
    }
    return code;
}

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
static bool pair_eq(const mj_doc *d, const mj_token *obj, const char *key, q4bp_range r) {
    const mj_token *a = mj_key(d, obj, key), *x = mj_first(d, a);
    uint64_t offset, bytes;
    return mj_is(a, MJ_ARRAY) && a->size == 2 && mj_u64(x, &offset) && mj_u64(mj_next(d, x), &bytes) &&
           offset == r.offset && bytes == r.bytes;
}
static bool u32_array(const mj_doc *d, const mj_token *arr, uint32_t n, uint32_t *out) {
    if (!mj_is(arr, MJ_ARRAY) || arr->size != n) return false;
    const mj_token *x = mj_first(d, arr);
    for (uint32_t i = 0; i < n; ++i, x = mj_next(d, x)) {
        uint64_t v;
        if (!mj_u64(x, &v) || v > UINT32_MAX) return false;
        out[i] = (uint32_t)v;
    }
    return true;
}
static bool bool_is(const mj_token *t, bool value) { return mj_is(t, value ? MJ_TRUE : MJ_FALSE); }

static uint32_t le32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t le64(const unsigned char *p) { return le32(p) | ((uint64_t)le32(p + 4) << 32); }
static uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

/* --------------------------------------------------------------------------------------- geometry */

static q4bp_range append_plane(uint64_t *end, uint64_t bytes) {
    const uint64_t offset = align_up(*end, PLANE_ALIGN);
    *end = offset + bytes;
    return (q4bp_range){offset, bytes};
}

static bool derive(uint32_t version, uint32_t hidden, uint32_t inter, uint32_t experts, q4bp_geometry *g) {
    memset(g, 0, sizeof *g);
    if (!hidden || !inter || !experts || hidden > MAX_DIM || inter > MAX_DIM || experts > MAX_EXPERTS ||
        hidden % Q4BP_GROUP_SIZE || inter % Q4BP_GROUP_SIZE) return false;
    const bool compact = version == SPLIT_V2;
    g->experts = experts;
    g->hidden = hidden;
    g->inter = inter;
    g->group = Q4BP_GROUP_SIZE;
    g->plane_bits = Q4BP_PLANE_BITS;
    g->lo_bits = version == SPLIT_V1 ? 2 : 1;
    g->down_lo_bits = version == SPLIT_V3 ? 2 : 0;
    g->scale_format = compact ? Q4BP_SCALE_U8_SUPERSCALE : Q4BP_SCALE_F16;
    q4bp_matrix *const mats[2] = {&g->gate_up, &g->down};
    const uint32_t rows[2] = {2 * inter, hidden}, cols[2] = {hidden, inter};
    uint64_t hi = 0, lo = 0, base = 0;
    for (int i = 0; i < 2; ++i) {
        q4bp_matrix *m = mats[i];
        m->rows = rows[i];
        m->cols = cols[i];
        const uint64_t plane = (uint64_t)rows[i] * cols[i] / 4;
        const uint64_t groups = (uint64_t)rows[i] * (cols[i] / Q4BP_GROUP_SIZE);
        const uint64_t sb = groups * (compact ? 1 : 2);
        m->hi = append_plane(&hi, plane);
        m->scale = append_plane(&hi, sb);
        m->bias = append_plane(&hi, sb);
        if (compact) {
            m->scale_max = append_plane(&hi, 2 * (uint64_t)rows[i]);
            m->bias_max = append_plane(&hi, 2 * (uint64_t)rows[i]);
        }
        const uint32_t lo_bits = q4bp_matrix_lo_bits(g->lo_bits, g->down_lo_bits, i);
        m->lo = (q4bp_range){lo, plane * lo_bits / 2};
        lo += m->lo.bytes;
        g->base_q[i] = append_plane(&base, 2 * plane);
        g->base_scale[i] = append_plane(&base, 2 * groups);
        g->base_bias[i] = append_plane(&base, 2 * groups);
    }
    g->hi_first = g->lo_first = Q4BP_PAGE_BYTES;
    g->hi_record_bytes = align_up(hi, PLANE_ALIGN);
    g->expert_align = compact && (experts * g->hi_record_bytes) % Q4BP_PAGE_BYTES == 0 ?
        PLANE_ALIGN : Q4BP_PAGE_BYTES;
    g->hi_stride = align_up(g->hi_record_bytes, g->expert_align);
    g->lo_blob_bytes = lo;
    g->lo_stride = align_up(lo, Q4BP_PAGE_BYTES);
    g->base_blob_bytes = align_up(base, PLANE_ALIGN);
    g->base_stride = align_up(g->base_blob_bytes, Q4BP_PAGE_BYTES);
    return true;
}

/* Both sidecar headers and the manifest geometry repeat the same encoding. v1 omits these fields. */
static bool encoding_matches(const mj_doc *d, const mj_token *obj, const q4bp_geometry *g) {
    if (!eq(d, obj, "plane_bits", g->plane_bits)) return false;
    if (g->lo_bits == 1) {
        const bool fitted = g->down_lo_bits != 0;
        return eq(d, obj, "hi_bits", g->plane_bits) && eq(d, obj, "lo_bits", g->lo_bits) &&
               streq(d, obj, "scale_format", fitted ? "f16" : "u8_superscale") &&
               eq(d, obj, "expert_align", g->expert_align) &&
               (fitted ? eq(d, obj, "down_lo_bits", g->down_lo_bits) : !mj_key(d, obj, "down_lo_bits"));
    }
    return !mj_key(d, obj, "hi_bits") && !mj_key(d, obj, "lo_bits") &&
           !mj_key(d, obj, "scale_format") && !mj_key(d, obj, "expert_align");
}

static bool hi_ranges_match(const mj_doc *d, const mj_token *obj, const q4bp_matrix *m, bool compact) {
    return pair_eq(d, obj, "hi", m->hi) && pair_eq(d, obj, "scale", m->scale) && pair_eq(d, obj, "bias", m->bias) &&
           (!compact || (pair_eq(d, obj, "scale_max", m->scale_max) && pair_eq(d, obj, "bias_max", m->bias_max)));
}

static bool geometry_matches(const mj_doc *d, const mj_token *geo, const q4bp_geometry *g) {
    const mj_token *hi = mj_key(d, geo, "hi"), *lo = mj_key(d, geo, "lo"), *ts = mj_key(d, geo, "tensors");
    const mj_token *base = mj_key(d, geo, "base"), *bts = mj_key(d, base, "tensors");
    const bool compact = g->scale_format == Q4BP_SCALE_U8_SUPERSCALE;
    if (!mj_is(geo, MJ_OBJECT) || !mj_is(ts, MJ_OBJECT) || ts->size != 2 || !mj_is(bts, MJ_OBJECT) || bts->size != 2 ||
        !encoding_matches(d, geo, g) || !eq(d, geo, "group", g->group) ||
        !eq(d, geo, "hidden", g->hidden) || !eq(d, geo, "inter", g->inter) || !eq(d, geo, "experts", g->experts) ||
        !eq(d, hi, "first", g->hi_first) || !eq(d, hi, "record_bytes", g->hi_record_bytes) ||
        !eq(d, hi, "stride", g->hi_stride) || !eq(d, hi, "file_bytes", g->hi_first + (uint64_t)g->experts * g->hi_stride) ||
        !eq(d, lo, "first", g->lo_first) || !eq(d, lo, "blob_bytes", g->lo_blob_bytes) ||
        !eq(d, lo, "stride", g->lo_stride) || !eq(d, lo, "file_bytes", g->lo_first + (uint64_t)g->experts * g->lo_stride) ||
        !eq(d, base, "stride", g->base_stride) || !eq(d, base, "blob_bytes", g->base_blob_bytes)) return false;
    const char *const names[2] = {"gate_up", "down"};
    const q4bp_matrix *const mats[2] = {&g->gate_up, &g->down};
    for (int i = 0; i < 2; ++i) {
        const mj_token *t = mj_key(d, ts, names[i]), *b = mj_key(d, bts, names[i]);
        if (!mj_is(t, MJ_OBJECT) || t->size != (compact ? 8u : 6u) ||
            !eq(d, t, "rows", mats[i]->rows) || !eq(d, t, "cols", mats[i]->cols) ||
            !hi_ranges_match(d, t, mats[i], compact) || !pair_eq(d, t, "lo", mats[i]->lo) ||
            !mj_is(b, MJ_OBJECT) || b->size != 3 || !pair_eq(d, b, "q", g->base_q[i]) ||
            !pair_eq(d, b, "scale", g->base_scale[i]) || !pair_eq(d, b, "bias", g->base_bias[i])) return false;
    }
    return true;
}

/* ------------------------------------------------------------------------------- file headers */

static bool header_meta_matches(const mj_doc *d, uint32_t kind, const struct expect *x, const q4bp_geometry *g) {
    const mj_token *root = d->tokens;
    const bool hi = kind == Q4BP_KIND_HI;
    const bool compact = g->scale_format == Q4BP_SCALE_U8_SUPERSCALE;
    const mj_token *ts = mj_key(d, root, "tensors"), *ids = mj_key(d, root, "expert_ids");
    if (!mj_is(root, MJ_OBJECT) || !eq(d, root, "layer", x->layer) || !bool_is(mj_key(d, root, "mtp"), x->mtp != 0) ||
        !eq(d, root, "slot", x->slot) || !eq(d, root, "experts", g->experts) || !eq(d, root, "hidden", g->hidden) ||
        !eq(d, root, "inter", g->inter) || !eq(d, root, "group", g->group) || !encoding_matches(d, root, g) ||
        !eq(d, root, "first_offset", hi ? g->hi_first : g->lo_first) ||
        !eq(d, root, "stride", hi ? g->hi_stride : g->lo_stride) ||
        !eq(d, root, hi ? "record_bytes" : "blob_bytes", hi ? g->hi_record_bytes : g->lo_blob_bytes) ||
        !streq(d, root, "base_pack_id", x->base_pack_hex) || !streq(d, root, "base_file", x->base_file) ||
        !mj_is(ids, MJ_ARRAY) || ids->size != x->present || !mj_is(ts, MJ_OBJECT) || ts->size != 2) return false;
    const mj_token *id = mj_first(d, ids);
    for (uint32_t i = 0; i < x->present; ++i, id = mj_next(d, id)) {
        uint64_t v;
        if (!mj_u64(id, &v) || v != x->ids[i]) return false;
    }
    const char *const names[2] = {"gate_up", "down"};
    const q4bp_matrix *const mats[2] = {&g->gate_up, &g->down};
    for (int i = 0; i < 2; ++i) {
        const mj_token *t = mj_key(d, ts, names[i]);
        if (!mj_is(t, MJ_OBJECT) || t->size != (hi ? (compact ? 7u : 5u) : 3u) ||
            !eq(d, t, "rows", mats[i]->rows) || !eq(d, t, "cols", mats[i]->cols)) return false;
        if (!(hi ? hi_ranges_match(d, t, mats[i], compact) : pair_eq(d, t, "lo", mats[i]->lo))) return false;
    }
    return true;
}

static int read_header_page(const struct ctx *c, const char *rel, int fd, uint64_t actual,
                            const unsigned char magic[8], uint32_t version, uint32_t kind,
                            const unsigned char id[16], unsigned char header[Q4BP_PAGE_BYTES]) {
    int rc = pf_pread(fd, header, Q4BP_PAGE_BYTES, 0);
    if (rc) return fail(c, rc, "%s: cannot read the header page", rel);
    const size_t crc_pos = Q4BP_PAGE_BYTES - 4;
    if (crc32(0, header, (uInt)crc_pos) != le32(header + crc_pos)) return fail(c, Q4BP_CHECKSUM, "%s: header CRC mismatch", rel);
    const uint32_t len = le32(header + 48);
    if (memcmp(header, magic, 8) || le32(header + 8) != version || le32(header + 12) != kind ||
        memcmp(header + 16, id, 16) || le64(header + 32) != actual || le64(header + 40) != Q4BP_PAGE_BYTES ||
        !len || len > crc_pos - FIXED_HEADER || le32(header + 52))
        return fail(c, Q4BP_INVALID, "%s: header magic, version, kind, ID, size or metadata length is wrong", rel);
    for (size_t z = FIXED_HEADER + len; z < crc_pos; ++z)
        if (header[z]) return fail(c, Q4BP_INVALID, "%s: header padding is not zero", rel);
    return Q4BP_OK;
}

static int open_data(const struct ctx *c, int dirfd, const char *rel, uint32_t kind, uint64_t expected,
                     const unsigned char split_id[16], const struct expect *x, const q4bp_geometry *g, int *fd) {
    uint64_t actual;
    int rc = pf_open_regular(dirfd, rel, fd, &actual);
    if (rc) return fail(c, rc, "%s: cannot open as a regular file", rel);
    if (actual != expected) return fail(c, Q4BP_INVALID, "%s: size %llu != expected %llu", rel,
                                        (unsigned long long)actual, (unsigned long long)expected);
    unsigned char header[Q4BP_PAGE_BYTES];
    rc = read_header_page(c, rel, *fd, actual, MAGIC, x->version, kind, split_id, header);
    if (rc) return rc;
    mj_doc meta = {0};
    rc = mj_parse(&meta, (const char *)header + FIXED_HEADER, le32(header + 48));
    if (rc) return fail(c, rc, "%s: header metadata is not valid JSON", rel);
    const bool ok = header_meta_matches(&meta, kind, x, g);
    mj_free(&meta);
    return ok ? Q4BP_OK : fail(c, Q4BP_INVALID, "%s: header metadata does not match the manifest and derived geometry", rel);
}

/* ------------------------------------------------------------------------------------- layers */

/* v4 keeps v1 records in the main layers at or past fit_layers; every other layer uses info.geometry. */
static const q4bp_geometry *layer_geometry(const q4bp *sc, uint32_t layer) {
    return sc->info.fit_layers && layer >= sc->info.fit_layers ? &sc->tail : &sc->info.geometry;
}

static bool name_eq(const mj_doc *d, const mj_token *obj, const char *key, const char *dir, bool mtp, uint32_t layer) {
    char want[64];
    snprintf(want, sizeof want, "%s/%s_%02u.bin", dir, mtp ? "mtp" : "layer", layer);
    return streq(d, obj, key, want);
}

static int load_layer(const struct ctx *c, q4bp *sc, int dirfd, const mj_doc *d, const mj_token *files,
                      const mj_token *e, uint32_t index, uint32_t version, const unsigned char split_id[16]) {
    const q4bp_geometry *g = &sc->info.geometry;    /* experts and the base layout are shared by both v4 classes */
    struct layer *L = &sc->layers[index];
    L->hi_fd = L->lo_fd = -1;
    const mj_token *flag = mj_key(d, e, "mtp");
    const bool mtp = mj_is(flag, MJ_TRUE);
    uint32_t layer, slot, present;
    if ((!mtp && !mj_is(flag, MJ_FALSE)) || !get32(d, e, "layer", &layer) || !get32(d, e, "slot", &slot) ||
        slot != index || !get32(d, e, "experts_present", &present) || !present || present > g->experts)
        return fail(c, Q4BP_INVALID, "split_manifest.json: layers[%u] has no valid layer/mtp/slot/experts_present", index);
    L->layer = layer;
    L->mtp = mtp;
    L->present = present;
    g = layer_geometry(sc, layer);
    if (!name_eq(d, e, "hi_file", "hi", mtp, layer) || !name_eq(d, e, "lo_file", "lo", mtp, layer) ||
        !name_eq(d, e, "base_file", "experts", mtp, layer) ||
        !eq(d, e, "base_file_bytes", Q4BP_PAGE_BYTES + (uint64_t)g->experts * g->base_stride))
        return fail(c, Q4BP_INVALID, "split_manifest.json: layers[%u] file names or base_file_bytes are not canonical", index);

    L->crc = calloc(3 * (size_t)g->experts, sizeof *L->crc);
    L->has = calloc(g->experts, 1);
    uint32_t *ids = malloc((size_t)present * sizeof *ids), *tmp = malloc((size_t)present * sizeof *tmp);
    int rc = Q4BP_OK;
    if (!L->crc || !L->has || !ids || !tmp) {
        rc = fail(c, Q4BP_NOMEM, "out of memory");
        goto done;
    }
    sc->meta_bytes += 3 * (size_t)g->experts * sizeof *L->crc + g->experts;
    if (!u32_array(d, mj_key(d, e, "expert_ids"), present, ids)) {
        rc = fail(c, Q4BP_INVALID, "split_manifest.json: layers[%u].expert_ids is not %u integers", index, present);
        goto done;
    }
    for (uint32_t i = 0; i < present; ++i) {
        if (ids[i] >= g->experts || (i && ids[i] <= ids[i - 1])) {
            rc = fail(c, Q4BP_INVALID, "split_manifest.json: layers[%u].expert_ids is not strictly ascending below %u", index, g->experts);
            goto done;
        }
        L->has[ids[i]] = 1;
    }
    static const char *const keys[3] = {"hi_crc32", "lo_crc32", "base_blob_crc32"};
    for (int k = 0; k < 3; ++k) {
        if (!u32_array(d, mj_key(d, e, keys[k]), present, tmp)) {
            rc = fail(c, Q4BP_INVALID, "split_manifest.json: layers[%u].%s is not %u checksums", index, keys[k], present);
            goto done;
        }
        for (uint32_t i = 0; i < present; ++i) L->crc[(size_t)k * g->experts + ids[i]] = tmp[i];
    }
    char rel[2][64];
    snprintf(rel[0], sizeof rel[0], "hi/%s_%02u.bin", mtp ? "mtp" : "layer", layer);
    snprintf(rel[1], sizeof rel[1], "lo/%s_%02u.bin", mtp ? "mtp" : "layer", layer);
    struct expect x = {.layer = layer, .mtp = mtp, .slot = slot, .present = present, .version = version, .ids = ids};
    char base_file[64];
    snprintf(base_file, sizeof base_file, "experts/%s_%02u.bin", mtp ? "mtp" : "layer", layer);
    x.base_file = base_file;
    for (int i = 0; i < 16; ++i) snprintf(x.base_pack_hex + 2 * i, 3, "%02x", sc->info.base_pack_id[i]);
    const uint64_t bytes[2] = {g->hi_first + (uint64_t)g->experts * g->hi_stride,
                               g->lo_first + (uint64_t)g->experts * g->lo_stride};
    const char *const kinds[2] = {"hi", "lo"};
    int *const fds[2] = {&L->hi_fd, &L->lo_fd};
    for (int k = 0; k < 2; ++k) {
        const mj_token *listed = mj_key(d, files, rel[k]);
        if (!eq(d, listed, "bytes", bytes[k]) || !streq(d, listed, "kind", kinds[k])) {
            rc = fail(c, Q4BP_INVALID, "split_manifest.json: files[%s] bytes/kind do not match the geometry", rel[k]);
            goto done;
        }
        rc = open_data(c, dirfd, rel[k], k ? Q4BP_KIND_LO : Q4BP_KIND_HI, bytes[k], split_id, &x, g, fds[k]);
        if (rc) goto done;
    }
done:
    free(ids);
    free(tmp);
    return rc;
}

/* ------------------------------------------------------------------------------------- base binding */

static int bind_base(const struct ctx *c, q4bp *sc, const mj_doc *m, const mj_token *base_tok,
                     const mj_token *layers, bool base_mtp, const char *base_dir) {
    const q4bp_geometry *g = &sc->info.geometry;
    int dirfd = open(base_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dirfd < 0) return fail(c, Q4BP_IO, "%s: cannot open the base pack directory", base_dir);
    int fd = -1, rc = Q4BP_OK;
    uint64_t size = 0, want_bytes = 0, want_crc = 0;
    char *raw = NULL;
    uint32_t *crc = NULL;
    mj_doc b = {0};
    if (!get(m, base_tok, "manifest_bytes", &want_bytes) || !get(m, base_tok, "manifest_crc32", &want_crc)) {
        rc = fail(c, Q4BP_INVALID, "split_manifest.json: base binding lacks manifest_bytes/manifest_crc32");
        goto done;
    }
    rc = pf_open_regular(dirfd, "manifest.json", &fd, &size);
    if (rc) {
        rc = fail(c, rc, "%s/manifest.json: cannot open", base_dir);
        goto done;
    }
    if (size != want_bytes || size > JSON_BASE_LIMIT) {
        rc = fail(c, Q4BP_BASE_MISMATCH, "base manifest.json is %llu bytes; the split was derived from %llu",
                  (unsigned long long)size, (unsigned long long)want_bytes);
        goto done;
    }
    raw = malloc((size_t)size + 1);
    if (!raw) { rc = fail(c, Q4BP_NOMEM, "out of memory"); goto done; }
    rc = pf_pread(fd, raw, (size_t)size, 0);
    if (rc) { rc = fail(c, rc, "base manifest.json: read failed"); goto done; }
    if (crc32(0, (const Bytef *)raw, (uInt)size) != want_crc) {
        rc = fail(c, Q4BP_BASE_MISMATCH, "base manifest.json crc32 differs from the one the split was derived from");
        goto done;
    }
    rc = mj_parse(&b, raw, (size_t)size);
    if (rc) { rc = fail(c, rc, "base manifest.json is not valid JSON"); goto done; }
    const mj_token *root = b.tokens, *model = mj_key(&b, root, "model"), *ex = mj_key(&b, root, "experts");
    const mj_token *list = mj_key(&b, ex, "files");
    unsigned char id[16];
    if (!streq(&b, root, "format", BASE_FORMAT_NAME) || !eq(&b, root, "format_version", BASE_VERSION) ||
        !mj_is(mj_key(&b, root, "complete"), MJ_TRUE) || !mj_hex(mj_key(&b, root, "pack_id"), id, 16) ||
        memcmp(id, sc->info.base_pack_id, 16) || !eq(&b, model, "hidden", g->hidden) ||
        !eq(&b, model, "moe_intermediate", g->inter) || !eq(&b, model, "experts", g->experts) ||
        !eq(&b, model, "layers", sc->info.base_main_layers) || !eq(&b, ex, "experts_per_file", g->experts) ||
        !eq(&b, ex, "first_offset", Q4BP_PAGE_BYTES) || !bool_is(mj_key(&b, root, "with_mtp"), base_mtp) ||
        !mj_is(list, MJ_ARRAY)) {
        rc = fail(c, Q4BP_BASE_MISMATCH, "base manifest.json identity or model dimensions differ from the split's binding");
        goto done;
    }
    crc = malloc((size_t)g->experts * sizeof *crc);
    if (!crc) { rc = fail(c, Q4BP_NOMEM, "out of memory"); goto done; }
    const mj_token *e = mj_first(m, layers);
    for (uint32_t i = 0; i < sc->info.layer_count; ++i, e = mj_next(m, e)) {
        const struct layer *L = &sc->layers[i];
        const mj_token *file = mj_first(&b, list);
        for (size_t n = 0; n < list->size; ++n, file = mj_next(&b, file)) {
            uint32_t layer;
            if (get32(&b, file, "layer", &layer) && layer == L->layer && bool_is(mj_key(&b, file, "mtp"), L->mtp != 0)) break;
        }
        const mj_token *name = file ? mj_key(&b, file, "file") : NULL;
        const mj_token *want = mj_key(m, e, "base_file");
        if (!file || !mj_is(name, MJ_STRING) || !mj_is(want, MJ_STRING) || name->length != want->length ||
            memcmp(name->text, want->text, name->length) ||
            !eq(&b, file, "bytes", Q4BP_PAGE_BYTES + (uint64_t)g->experts * g->base_stride)) {
            rc = fail(c, Q4BP_BASE_MISMATCH, "base manifest has no matching expert file entry for split layer %u%s", L->layer, L->mtp ? " (mtp)" : "");
            goto done;
        }
        int base_fd;
        uint64_t actual;
        rc = pf_open_regular(dirfd, name->text, &base_fd, &actual);
        if (rc) { rc = fail(c, rc, "%s: base expert file cannot be opened", name->text); goto done; }
        if (actual != Q4BP_PAGE_BYTES + (uint64_t)g->experts * g->base_stride) {
            close(base_fd);
            rc = fail(c, Q4BP_BASE_MISMATCH, "%s: base expert file size %llu differs", name->text, (unsigned long long)actual);
            goto done;
        }
        unsigned char header[Q4BP_PAGE_BYTES];
        rc = read_header_page(NULL, name->text, base_fd, actual, BASE_MAGIC, BASE_VERSION, BASE_KIND_EXPERTS, id, header);
        close(base_fd);
        if (rc) {
            rc = fail(c, rc == Q4BP_IO ? rc : Q4BP_BASE_MISMATCH, "%s: invalid base expert file v1 header", name->text);
            goto done;
        }
        if (!u32_array(&b, mj_key(&b, file, "blob_crc32"), g->experts, crc)) {
            rc = fail(c, Q4BP_BASE_MISMATCH, "%s: base manifest blob_crc32 is not %u checksums", name->text, g->experts);
            goto done;
        }
        for (uint32_t x = 0; x < g->experts; ++x) {
            if (L->has[x] && L->crc[2 * (size_t)g->experts + x] != crc[x]) {
                rc = fail(c, Q4BP_BASE_MISMATCH, "%s: expert %u blob crc32 differs from the one the split was derived from", name->text, x);
                goto done;
            }
        }
    }
    sc->info.base_verified = 1;
    rc = Q4BP_OK;
done:
    if (fd >= 0) close(fd);
    close(dirfd);
    free(raw);
    free(crc);
    mj_free(&b);
    return rc;
}

/* ------------------------------------------------------------------------------------ open / close */

static int load(const struct ctx *c, q4bp *sc, int dirfd, const mj_doc *m, const char *base_dir) {
    const mj_token *root = m->tokens, *base = mj_key(m, root, "base"), *model = mj_key(m, root, "model");
    const mj_token *layers = mj_key(m, root, "layers"), *files = mj_key(m, root, "files"), *inv = mj_key(m, root, "inventory");
    q4bp_info *info = &sc->info;
    uint32_t version, hidden, inter, experts, base_layers, base_files;
    unsigned char split_id[16];
    if (!mj_is(root, MJ_OBJECT) || !streq(m, root, "format", FORMAT_NAME) ||
        !get32(m, root, "format_version", &version) || version < SPLIT_V1 || version > SPLIT_V4 ||
        !mj_is(mj_key(m, root, "complete"), MJ_TRUE) || !mj_hex(mj_key(m, root, "split_id"), split_id, 16) ||
        !mj_hex(mj_key(m, base, "pack_id"), info->base_pack_id, 16) || !get32(m, model, "hidden", &hidden) ||
        !get32(m, model, "moe_intermediate", &inter) || !get32(m, model, "experts", &experts) ||
        !get32(m, base, "main_layers", &base_layers) || !eq(m, base, "experts_per_file", experts) ||
        !mj_is(layers, MJ_ARRAY) || !layers->size || layers->size > MAX_LAYERS ||
        !mj_is(files, MJ_OBJECT) || files->size != 2 * layers->size || !mj_is(inv, MJ_OBJECT) ||
        !get32(m, inv, "base_expert_files", &base_files) || !eq(m, inv, "covered_expert_files", layers->size) ||
        !eq(m, inv, "base_main_layers", base_layers) || !eq(m, inv, "experts_per_base_file", experts))
        return fail(c, Q4BP_INVALID, "split_manifest.json: not a complete %s v1 to v4 manifest", FORMAT_NAME);
    const bool hybrid = version == SPLIT_V4, fitted = hybrid || version == SPLIT_V3;
    if (fitted && !mj_is(mj_key(m, root, "gate_up_fit"), MJ_OBJECT))
        return fail(c, Q4BP_INVALID, "split_manifest.json: v3 and v4 require a gate_up_fit object");
    if (!derive(hybrid ? SPLIT_V3 : version, hidden, inter, experts, &info->geometry) ||
        !geometry_matches(m, mj_key(m, root, "geometry"), &info->geometry))
        return fail(c, Q4BP_INVALID, "split_manifest.json: geometry differs from the one derived from hidden/inter/experts");
    if (hybrid) {
        if (!get32(m, root, "fit_layers", &info->fit_layers) || !info->fit_layers || info->fit_layers >= base_layers)
            return fail(c, Q4BP_INVALID, "split_manifest.json: v4 fit_layers must lie strictly between 0 and the base pack's %u main layers", base_layers);
        if (!derive(SPLIT_V1, hidden, inter, experts, &sc->tail) ||
            !geometry_matches(m, mj_key(m, root, "tail_geometry"), &sc->tail))
            return fail(c, Q4BP_INVALID, "split_manifest.json: tail_geometry differs from the v1 geometry derived from hidden/inter/experts");
    }
    memcpy(info->split_id, split_id, 16);
    info->layer_count = (uint32_t)layers->size;
    info->base_main_layers = base_layers;
    info->key_count = (uint64_t)info->layer_count * experts;
    const mj_token *flag = mj_key(m, base, "with_mtp");
    if (!mj_is(flag, MJ_TRUE) && !mj_is(flag, MJ_FALSE))
        return fail(c, Q4BP_INVALID, "split_manifest.json: base.with_mtp is not boolean");
    const bool base_mtp = mj_is(flag, MJ_TRUE);
    if (base_files < base_layers || (base_files == base_layers) == base_mtp)
        return fail(c, Q4BP_INVALID, "split_manifest.json: inventory.base_expert_files disagrees with base.with_mtp");

    sc->layers = calloc(info->layer_count, sizeof *sc->layers);
    if (!sc->layers) return fail(c, Q4BP_NOMEM, "out of memory");
    sc->meta_bytes += sizeof *sc->layers * info->layer_count;
    for (uint32_t i = 0; i < info->layer_count; ++i) sc->layers[i].hi_fd = sc->layers[i].lo_fd = -1;
    const mj_token *e = mj_first(m, layers);
    uint32_t main_count = 0, full = 0;
    for (uint32_t i = 0; i < info->layer_count; ++i, e = mj_next(m, e)) {
        int rc = load_layer(c, sc, dirfd, m, files, e, i, version, split_id);
        if (rc) return rc;
        const struct layer *L = &sc->layers[i];
        if (fitted && L->mtp)
            return fail(c, Q4BP_INVALID, "split_manifest.json: v3 and v4 do not support MTP coverage");
        if (i && (L->mtp < sc->layers[i - 1].mtp || (L->mtp == sc->layers[i - 1].mtp && L->layer <= sc->layers[i - 1].layer)))
            return fail(c, Q4BP_INVALID, "split_manifest.json: layers are not ordered main layers ascending, then mtp ascending");
        main_count += !L->mtp;
        full += L->present == experts;
        info->has_mtp |= L->mtp;
    }
    for (uint32_t i = 0; i < main_count; ++i)
        if (sc->layers[i].layer >= base_layers)
            return fail(c, Q4BP_INVALID, "split_manifest.json: layer %u is outside the base pack's %u main layers", sc->layers[i].layer, base_layers);

    const mj_token *scope = mj_key(m, root, "scope");
    const bool complete = mj_is(mj_key(m, inv, "complete_inventory"), MJ_TRUE);
    const bool covers_all = info->layer_count == base_files && main_count == base_layers && complete;
    if (mj_eq(scope, "all_layers")) {
        info->scope = Q4BP_SCOPE_ALL_LAYERS;
        if (!covers_all || full != info->layer_count)
            return fail(c, Q4BP_INVALID, "split_manifest.json: scope all_layers but the inventory is not every expert of every layer");
        for (uint32_t i = 0; i < main_count; ++i)
            if (sc->layers[i].layer != i) return fail(c, Q4BP_INVALID, "split_manifest.json: scope all_layers but main layers are not 0..N-1");
    } else if (mj_eq(scope, "layer_subset")) {
        info->scope = Q4BP_SCOPE_LAYER_SUBSET;
        if (complete || info->layer_count >= base_files || full != info->layer_count)
            return fail(c, Q4BP_INVALID, "split_manifest.json: scope layer_subset but the inventory says otherwise");
    } else if (mj_eq(scope, "expert_subset")) {
        info->scope = Q4BP_SCOPE_EXPERT_SUBSET;
        if (complete || full)
            return fail(c, Q4BP_INVALID, "split_manifest.json: scope expert_subset but some layer holds every expert");
    } else return fail(c, Q4BP_INVALID, "split_manifest.json: unknown scope");

    if (base_dir) {
        int rc = bind_base(c, sc, m, base, layers, base_mtp, base_dir);
        if (rc) return rc;
    }
    return Q4BP_OK;
}

void q4bp_close(q4bp *sc) {
    if (!sc) return;
    for (uint32_t i = 0; sc->layers && i < sc->info.layer_count; ++i) {
        if (sc->layers[i].hi_fd >= 0) close(sc->layers[i].hi_fd);
        if (sc->layers[i].lo_fd >= 0) close(sc->layers[i].lo_fd);
        free(sc->layers[i].crc);
        free(sc->layers[i].has);
    }
    free(sc->layers);
    free(sc);
}

int q4bp_open(const char *split_dir, const char *base_dir, q4bp **out, char *error, size_t error_size) {
    const struct ctx c = {error, error_size};
    if (error && error_size) error[0] = 0;
    if (!split_dir || !out) return fail(&c, Q4BP_INVALID, "split_dir and out are required");
    *out = NULL;
    q4bp *sc = calloc(1, sizeof *sc);
    if (!sc) return fail(&c, Q4BP_NOMEM, "out of memory");
    sc->meta_bytes = sizeof *sc;
    int dirfd = open(split_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dirfd < 0) {
        free(sc);
        return fail(&c, Q4BP_IO, "%s: cannot open the split directory", split_dir);
    }
    mj_doc m = {0};
    int rc = mj_read_at(dirfd, "split_manifest.json", &m);
    if (rc) rc = fail(&c, rc, "%s/split_manifest.json: cannot read or parse", split_dir);
    else rc = load(&c, sc, dirfd, &m, base_dir);
    mj_free(&m);
    close(dirfd);
    if (rc) {
        q4bp_close(sc);
        return rc;
    }
    *out = sc;
    return Q4BP_OK;
}

const q4bp_info *q4bp_get_info(const q4bp *sc) { return sc ? &sc->info : NULL; }
size_t q4bp_metadata_bytes(const q4bp *sc) { return sc ? sc->meta_bytes : 0; }

/* -------------------------------------------------------------------------------------- lookups */

int q4bp_layer_slot(const q4bp *sc, uint32_t layer, bool mtp, uint32_t *slot) {
    if (!sc || !slot) return Q4BP_INVALID;
    for (uint32_t i = 0; i < sc->info.layer_count; ++i)
        if (sc->layers[i].layer == layer && (sc->layers[i].mtp != 0) == mtp) {
            *slot = i;
            return Q4BP_OK;
        }
    return Q4BP_NOT_FOUND;
}

int q4bp_layer(const q4bp *sc, uint32_t slot, q4bp_layer_view *out) {
    if (!sc || !out) return Q4BP_INVALID;
    if (slot >= sc->info.layer_count) return Q4BP_NOT_FOUND;
    const struct layer *L = &sc->layers[slot];
    const q4bp_geometry *g = layer_geometry(sc, L->layer);
    *out = (q4bp_layer_view){.layer = L->layer, .mtp = L->mtp, .slot = slot, .experts_present = L->present,
                             .hi_fd = L->hi_fd, .lo_fd = L->lo_fd,
                             .hi_file_bytes = g->hi_first + (uint64_t)g->experts * g->hi_stride,
                             .lo_file_bytes = g->lo_first + (uint64_t)g->experts * g->lo_stride,
                             .hi_experts = {g->hi_first, (uint64_t)g->experts * g->hi_stride},
                             .lo_experts = {g->lo_first, (uint64_t)g->experts * g->lo_stride}};
    return Q4BP_OK;
}

const q4bp_geometry *q4bp_layer_geometry(const q4bp *sc, uint32_t slot) {
    return sc && slot < sc->info.layer_count ? layer_geometry(sc, sc->layers[slot].layer) : NULL;
}

int q4bp_has_expert(const q4bp *sc, uint32_t slot, uint32_t expert) {
    return sc && slot < sc->info.layer_count && expert < sc->info.geometry.experts && sc->layers[slot].has[expert];
}

static q4bp_matrix place(const q4bp_matrix *rel, uint64_t hi_base, uint64_t lo_base) {
    q4bp_matrix m = *rel;
    m.hi.offset += hi_base;
    m.scale.offset += hi_base;
    m.bias.offset += hi_base;
    if (m.scale_max.bytes) {
        m.scale_max.offset += hi_base;
        m.bias_max.offset += hi_base;
    }
    m.lo.offset += lo_base;
    return m;
}

int q4bp_expert(const q4bp *sc, uint32_t slot, uint32_t expert, q4bp_expert_view *out) {
    if (!sc || !out) return Q4BP_INVALID;
    if (!q4bp_has_expert(sc, slot, expert)) return Q4BP_NOT_FOUND;
    const struct layer *L = &sc->layers[slot];
    const q4bp_geometry *g = layer_geometry(sc, L->layer);
    const uint64_t hi_base = g->hi_first + (uint64_t)expert * g->hi_stride;
    const uint64_t lo_base = g->lo_first + (uint64_t)expert * g->lo_stride;
    *out = (q4bp_expert_view){
        .layer = L->layer, .mtp = L->mtp, .slot = slot, .expert = expert,
        .key = (uint64_t)slot * g->experts + expert, .hi_fd = L->hi_fd, .lo_fd = L->lo_fd,
        .hi_record = {hi_base, g->hi_record_bytes}, .lo_blob = {lo_base, g->lo_blob_bytes},
        .hi_crc32 = L->crc[expert], .lo_crc32 = L->crc[(size_t)g->experts + expert],
        .base_blob_crc32 = L->crc[2 * (size_t)g->experts + expert],
        .gate_up = place(&g->gate_up, hi_base, lo_base), .down = place(&g->down, hi_base, lo_base)};
    return Q4BP_OK;
}

int q4bp_expert_by_key(const q4bp *sc, uint64_t key, q4bp_expert_view *out) {
    if (!sc) return Q4BP_INVALID;
    if (key >= sc->info.key_count) return Q4BP_NOT_FOUND;
    return q4bp_expert(sc, (uint32_t)(key / sc->info.geometry.experts), (uint32_t)(key % sc->info.geometry.experts), out);
}

int q4bp_key(const q4bp *sc, uint32_t layer, bool mtp, uint32_t expert, uint64_t *key) {
    uint32_t slot;
    if (!key) return Q4BP_INVALID;
    int rc = q4bp_layer_slot(sc, layer, mtp, &slot);
    if (rc) return rc;
    if (!q4bp_has_expert(sc, slot, expert)) return Q4BP_NOT_FOUND;
    *key = (uint64_t)slot * sc->info.geometry.experts + expert;
    return Q4BP_OK;
}

/* --------------------------------------------------------------------------------- bounded checks */

static int stream_crc(int fd, q4bp_range r, uint32_t *crc) {
    unsigned char buf[PLANE_CHUNK * 4];
    uint32_t c = (uint32_t)crc32(0, Z_NULL, 0);
    for (uint64_t done = 0; done < r.bytes;) {
        const size_t n = r.bytes - done < sizeof buf ? (size_t)(r.bytes - done) : sizeof buf;
        int rc = pf_pread(fd, buf, n, r.offset + done);
        if (rc) return rc;
        c = (uint32_t)crc32(c, buf, (uInt)n);
        done += n;
    }
    *crc = c;
    return Q4BP_OK;
}

int q4bp_verify_expert(const q4bp_expert_view *view) {
    uint32_t crc;
    if (!view || view->hi_fd < 0 || view->lo_fd < 0) return Q4BP_INVALID;
    int rc = stream_crc(view->hi_fd, view->hi_record, &crc);
    if (rc) return rc;
    if (crc != view->hi_crc32) return Q4BP_CHECKSUM;
    rc = stream_crc(view->lo_fd, view->lo_blob, &crc);
    if (rc) return rc;
    return crc == view->lo_crc32 ? Q4BP_OK : Q4BP_CHECKSUM;
}

/* The rebuilt base blob is produced in file order as a stream of chunks, so the same walk fills a
 * caller buffer or only feeds the crc. */
struct sink {
    unsigned char *dst;
    uint64_t pos;
    uint32_t crc;
};
static void emit(struct sink *s, const unsigned char *p, size_t n) {
    if (s->dst) memcpy(s->dst + s->pos, p, n);
    else s->crc = (uint32_t)crc32(s->crc, p, (uInt)n);
    s->pos += n;
}
static void emit_zeros(struct sink *s, uint64_t n) {
    static const unsigned char zeros[PLANE_CHUNK];
    while (n) {
        const size_t k = n < sizeof zeros ? (size_t)n : sizeof zeros;
        emit(s, zeros, k);
        n -= k;
    }
}

static int rebuild(const q4bp_expert_view *view, const q4bp_geometry *g, struct sink *s) {
    if (!view || !g || view->hi_fd < 0 || view->lo_fd < 0 ||
        g->group != Q4BP_GROUP_SIZE || g->plane_bits != Q4BP_PLANE_BITS) return Q4BP_INVALID;
    if (g->lo_bits == 1 && ((!g->down_lo_bits && g->scale_format == Q4BP_SCALE_U8_SUPERSCALE) ||
                            (g->down_lo_bits == 2 && g->scale_format == Q4BP_SCALE_F16))) return Q4BP_LOSSY;
    if (g->down_lo_bits || (g->lo_bits && g->lo_bits != 2) || (g->scale_format && g->scale_format != Q4BP_SCALE_F16) ||
        (g->expert_align && g->expert_align != Q4BP_PAGE_BYTES)) return Q4BP_INVALID;
    const q4bp_matrix *const mats[2] = {&view->gate_up, &view->down};
    const q4bp_matrix *const rel[2] = {&g->gate_up, &g->down};
    for (int i = 0; i < 2; ++i) {
        const q4bp_matrix *m = mats[i];
        const uint64_t plane = (uint64_t)rel[i]->rows * rel[i]->cols / 4;
        const uint64_t sb = (uint64_t)rel[i]->rows * (rel[i]->cols / g->group) * 2;
        if (m->rows != rel[i]->rows || m->cols != rel[i]->cols || m->hi.bytes != plane || m->lo.bytes != plane ||
            m->scale.bytes != sb || m->bias.bytes != sb || g->base_q[i].bytes != 2 * plane ||
            g->base_scale[i].bytes != sb || g->base_bias[i].bytes != sb) return Q4BP_INVALID;
    }
    struct segment { q4bp_range base, src, lo; bool merge; } seg[6];
    for (int i = 0; i < 2; ++i) {
        seg[3 * i + 0] = (struct segment){g->base_q[i], mats[i]->hi, mats[i]->lo, true};
        seg[3 * i + 1] = (struct segment){g->base_scale[i], mats[i]->scale, {0, 0}, false};
        seg[3 * i + 2] = (struct segment){g->base_bias[i], mats[i]->bias, {0, 0}, false};
    }
    unsigned char hi[PLANE_CHUNK], lo[PLANE_CHUNK], out[2 * PLANE_CHUNK];
    for (int i = 0; i < 6; ++i) {
        if (seg[i].base.offset < s->pos || seg[i].base.offset > g->base_stride ||
            seg[i].base.bytes > g->base_stride - seg[i].base.offset) return Q4BP_INVALID;
        emit_zeros(s, seg[i].base.offset - s->pos);
        for (uint64_t done = 0; done < seg[i].src.bytes;) {
            const size_t n = seg[i].src.bytes - done < PLANE_CHUNK ? (size_t)(seg[i].src.bytes - done) : PLANE_CHUNK;
            int rc = pf_pread(view->hi_fd, hi, n, seg[i].src.offset + done);
            if (rc) return rc;
            if (!seg[i].merge) {
                emit(s, hi, n);
            } else {
                rc = pf_pread(view->lo_fd, lo, n, seg[i].lo.offset + done);
                if (rc) return rc;
                for (size_t j = 0; j < n; ++j) {
                    const q4bp_u32 w = q4bp_merge4(hi[j], lo[j]);
                    out[2 * j] = (unsigned char)(w & 0xffu);
                    out[2 * j + 1] = (unsigned char)(w >> 8);
                }
                emit(s, out, 2 * n);
            }
            done += n;
        }
    }
    emit_zeros(s, g->base_stride - s->pos);
    return Q4BP_OK;
}

int q4bp_rebuild_base_expert(const q4bp_expert_view *view, const q4bp_geometry *geometry, void *dst, size_t dst_bytes) {
    if (!dst || !geometry || dst_bytes < geometry->base_stride) return Q4BP_INVALID;
    struct sink s = {.dst = dst};
    return rebuild(view, geometry, &s);
}

int q4bp_verify_roundtrip(const q4bp_expert_view *view, const q4bp_geometry *geometry) {
    struct sink s = {.crc = (uint32_t)crc32(0, Z_NULL, 0)};
    int rc = rebuild(view, geometry, &s);
    if (rc) return rc;
    return s.crc == view->base_blob_crc32 ? Q4BP_OK : Q4BP_CHECKSUM;
}
