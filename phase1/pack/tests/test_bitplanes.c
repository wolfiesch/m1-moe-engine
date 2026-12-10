/* Harness for src/packfmt/bitplanes.c, driven by tests/test_split.py.
 *   test_bitplanes <split_dir> [<base_pack_dir>]
 * Opens the split (bound to the base pack when given), then for every present expert checks the view,
 * the stored hi/lo checksums, the key round trip and the behavior of base rebuilds for that layer's
 * records (exact on v1 and on the v1 layers of v4, rejected on v2, v3 and the fitted layers of v4);
 * every absent expert must be NOT_FOUND.
 * Exit 0 and one `OK ...` line, or exit 2 with `open rc=N: message`, or exit 1 with `FAIL ...` lines. */
#define _POSIX_C_SOURCE 200809L
#include "../../../include/q4_bitplanes.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int failures;
#define CHECK(cond, ...) do { if (!(cond)) { ++failures; printf("FAIL "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static void print_matrix(const char *tag, const char *name, const q4bp_matrix *m, const q4bp_range *bq, const q4bp_range *bs,
                         const q4bp_range *bb) {
    printf("%s %s rows=%u cols=%u hi=%llu,%llu scale=%llu,%llu bias=%llu,%llu lo=%llu,%llu base_q=%llu,%llu base_scale=%llu,%llu "
           "base_bias=%llu,%llu\n", tag, name, m->rows, m->cols, (unsigned long long)m->hi.offset, (unsigned long long)m->hi.bytes,
           (unsigned long long)m->scale.offset, (unsigned long long)m->scale.bytes, (unsigned long long)m->bias.offset,
           (unsigned long long)m->bias.bytes, (unsigned long long)m->lo.offset, (unsigned long long)m->lo.bytes,
           (unsigned long long)bq->offset, (unsigned long long)bq->bytes, (unsigned long long)bs->offset,
           (unsigned long long)bs->bytes, (unsigned long long)bb->offset, (unsigned long long)bb->bytes);
}

static void print_geometry(const char *tag, const q4bp_geometry *g) {
    printf("%s experts=%u hidden=%u inter=%u group=%u hi_first=%llu hi_stride=%llu hi_record=%llu lo_first=%llu lo_stride=%llu "
           "lo_blob=%llu base_stride=%llu base_blob=%llu\n", tag, g->experts, g->hidden, g->inter, g->group,
           (unsigned long long)g->hi_first, (unsigned long long)g->hi_stride, (unsigned long long)g->hi_record_bytes,
           (unsigned long long)g->lo_first, (unsigned long long)g->lo_stride, (unsigned long long)g->lo_blob_bytes,
           (unsigned long long)g->base_stride, (unsigned long long)g->base_blob_bytes);
    print_matrix(tag, "gate_up", &g->gate_up, &g->base_q[0], &g->base_scale[0], &g->base_bias[0]);
    print_matrix(tag, "down", &g->down, &g->base_q[1], &g->base_scale[1], &g->base_bias[1]);
}

static void check_merge3(void) {
    for (uint32_t hi = 0; hi < 256; ++hi) {
        for (uint32_t lo = 0; lo < 16; ++lo) {
            uint32_t want = 0;
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t code = 4 * ((hi >> (2 * k)) & 3u) + 2 * ((lo >> k) & 1u);
                want |= code << (4 * k);
            }
            CHECK(q4bp_merge3((q4bp_u8)hi, (q4bp_u8)(0xf0u | lo)) == want, "merge3 %u/%u", hi, lo);
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) return 3;
    char error[512] = "";
    q4bp *sc = NULL;
    const int rc = q4bp_open(argv[1], argc == 3 ? argv[2] : NULL, &sc, error, sizeof error);
    if (rc) {
        printf("open rc=%d: %s\n", rc, error);
        return 2;
    }
    const q4bp_info *info = q4bp_get_info(sc);
    const q4bp_geometry *g = &info->geometry;
    const bool compact = g->scale_format == Q4BP_SCALE_U8_SUPERSCALE;
    const bool fitted = g->down_lo_bits != 0, lossy = compact || fitted;
    const uint32_t align = compact && (g->experts * g->hi_record_bytes) % Q4BP_PAGE_BYTES == 0 ? 256 : Q4BP_PAGE_BYTES;
    CHECK(g->plane_bits == 2 && g->lo_bits == (lossy ? 1u : 2u) &&
          g->down_lo_bits == (fitted ? 2u : 0u) &&
          g->scale_format == (compact ? Q4BP_SCALE_U8_SUPERSCALE : Q4BP_SCALE_F16) &&
          g->expert_align == align, "encoding and expert alignment");
    if (compact) check_merge3();
    CHECK(info->base_verified == (argc == 3), "base_verified %u", info->base_verified);
    CHECK(info->key_count == (uint64_t)info->layer_count * g->experts, "key_count");
    CHECK(g->hi_first % Q4BP_PAGE_BYTES == 0 && g->hi_stride % align == 0 &&
          (g->experts * g->hi_stride) % Q4BP_PAGE_BYTES == 0 && g->lo_stride % Q4BP_PAGE_BYTES == 0, "page alignment");
    CHECK(q4bp_metadata_bytes(sc) >= sizeof(q4bp_info), "metadata bytes");
    print_geometry("GEOM", g);
    if (compact) {
        printf("V2 hi_bits=%u lo_bits=%u scale_format=%u expert_align=%u\n",
               g->plane_bits, g->lo_bits, g->scale_format, g->expert_align);
        printf("V2 gate_up scale_max=%llu,%llu bias_max=%llu,%llu\n",
               (unsigned long long)g->gate_up.scale_max.offset, (unsigned long long)g->gate_up.scale_max.bytes,
               (unsigned long long)g->gate_up.bias_max.offset, (unsigned long long)g->gate_up.bias_max.bytes);
        printf("V2 down scale_max=%llu,%llu bias_max=%llu,%llu\n",
               (unsigned long long)g->down.scale_max.offset, (unsigned long long)g->down.scale_max.bytes,
               (unsigned long long)g->down.bias_max.offset, (unsigned long long)g->down.bias_max.bytes);
    } else if (fitted) {
        printf("V3 hi_bits=%u lo_bits=%u down_lo_bits=%u scale_format=%u expert_align=%u\n",
               g->plane_bits, g->lo_bits, g->down_lo_bits, g->scale_format, g->expert_align);
    }
    /* A v4 split keeps v1 records in its main layers at or past fit_layers; no other split has a second geometry. */
    const q4bp_geometry *tail = NULL;
    for (uint32_t slot = 0; slot < info->layer_count && !tail; ++slot)
        if (q4bp_layer_geometry(sc, slot) != g) tail = q4bp_layer_geometry(sc, slot);
    CHECK(info->fit_layers ? fitted : !tail, "only a v4 split has a second geometry");
    CHECK(!q4bp_layer_geometry(sc, info->layer_count), "geometry of a slot out of range");
    if (info->fit_layers) printf("V4 fit_layers=%u\n", info->fit_layers);
    if (tail) {
        print_geometry("TAIL", tail);
        CHECK(tail->lo_bits == 2 && !tail->down_lo_bits && tail->scale_format == Q4BP_SCALE_F16 &&
              tail->expert_align == Q4BP_PAGE_BYTES && tail->experts == g->experts &&
              tail->base_stride == g->base_stride, "tail encoding");
    }
    unsigned char *rebuilt = malloc(g->base_stride), *expected = malloc(g->base_stride);
    if (!rebuilt || !expected) {
        puts("FAIL allocating test buffers");
        free(rebuilt);
        free(expected);
        q4bp_close(sc);
        return 1;
    }
    size_t present = 0;
    for (uint32_t slot = 0; slot < info->layer_count; ++slot) {
        q4bp_layer_view lv;
        CHECK(q4bp_layer(sc, slot, &lv) == Q4BP_OK, "layer %u", slot);
        uint32_t found;
        CHECK(q4bp_layer_slot(sc, lv.layer, lv.mtp != 0, &found) == Q4BP_OK && found == slot, "layer_slot %u", slot);
        const q4bp_geometry *const sg = q4bp_layer_geometry(sc, slot);
        CHECK(sg && (sg != g) == (info->fit_layers && lv.layer >= info->fit_layers), "layer %u geometry", slot);
        if (!sg) continue;
        const bool slot_lossy = sg->lo_bits == 1;
        CHECK(lv.hi_experts.offset == sg->hi_first && lv.hi_experts.bytes == (uint64_t)sg->experts * sg->hi_stride &&
              lv.lo_experts.offset == sg->lo_first && lv.lo_experts.bytes == (uint64_t)sg->experts * sg->lo_stride &&
              lv.hi_file_bytes == lv.hi_experts.offset + lv.hi_experts.bytes &&
              lv.lo_file_bytes == lv.lo_experts.offset + lv.lo_experts.bytes, "layer %u file bytes", slot);
        int base_fd = -1;
        if (argc == 3 && !slot_lossy) {
            char path[1024];
            snprintf(path, sizeof path, "%s/experts/%s_%02u.bin", argv[2], lv.mtp ? "mtp" : "layer", lv.layer);
            base_fd = open(path, O_RDONLY);
            CHECK(base_fd >= 0, "open %s", path);
        }
        uint32_t counted = 0;
        for (uint32_t e = 0; e < sg->experts; ++e) {
            q4bp_expert_view v;
            const int erc = q4bp_expert(sc, slot, e, &v);
            if (!q4bp_has_expert(sc, slot, e)) {
                CHECK(erc == Q4BP_NOT_FOUND, "absent expert %u/%u rc %d", slot, e, erc);
                continue;
            }
            ++counted;
            ++present;
            CHECK(erc == Q4BP_OK, "expert %u/%u rc %d", slot, e, erc);
            if (erc) continue;
            CHECK(v.hi_record.offset == sg->hi_first + (uint64_t)e * sg->hi_stride && v.hi_record.bytes == sg->hi_record_bytes &&
                  v.lo_blob.offset == sg->lo_first + (uint64_t)e * sg->lo_stride && v.lo_blob.bytes == sg->lo_blob_bytes,
                  "expert %u/%u ranges", slot, e);
            CHECK(v.gate_up.hi.offset == v.hi_record.offset + sg->gate_up.hi.offset &&
                  v.down.lo.offset == v.lo_blob.offset + sg->down.lo.offset &&
                  v.gate_up.lo.bytes == sg->gate_up.lo.bytes && v.down.lo.bytes == sg->down.lo.bytes,
                  "expert %u/%u matrix offsets", slot, e);
            const q4bp_matrix *const actual[2] = {&v.gate_up, &v.down}, *const rel[2] = {&sg->gate_up, &sg->down};
            for (int i = 0; i < 2; ++i) {
                const uint64_t hi_base = compact ? v.hi_record.offset : 0;
                CHECK(actual[i]->scale_max.offset == hi_base + rel[i]->scale_max.offset &&
                      actual[i]->scale_max.bytes == (compact ? 2 * (uint64_t)rel[i]->rows : 0) &&
                      actual[i]->bias_max.offset == hi_base + rel[i]->bias_max.offset &&
                      actual[i]->bias_max.bytes == (compact ? 2 * (uint64_t)rel[i]->rows : 0),
                      "expert %u/%u matrix %d superscales", slot, e, i);
            }
            uint64_t key;
            q4bp_expert_view w;
            CHECK(q4bp_key(sc, lv.layer, lv.mtp != 0, e, &key) == Q4BP_OK && key == v.key &&
                  q4bp_expert_by_key(sc, key, &w) == Q4BP_OK && w.slot == slot && w.expert == e, "expert %u/%u key", slot, e);
            const int vrc = q4bp_verify_expert(&v);
            CHECK(vrc == Q4BP_OK, "verify_expert %u/%u rc %d", slot, e, vrc);
            const int rrc = q4bp_verify_roundtrip(&v, sg);
            CHECK(rrc == (slot_lossy ? Q4BP_LOSSY : Q4BP_OK), "verify_roundtrip %u/%u rc %d", slot, e, rrc);
            if (slot_lossy && counted == 1) {
                memset(rebuilt, 0xa5, sg->base_stride);
                CHECK(q4bp_rebuild_base_expert(&v, sg, rebuilt, sg->base_stride) == Q4BP_LOSSY, "lossy rebuild %u/%u", slot, e);
                size_t untouched = 0;
                while (untouched < sg->base_stride && rebuilt[untouched] == 0xa5) ++untouched;
                CHECK(untouched == sg->base_stride, "lossy rebuild changed the destination at byte %zu", untouched);
            }
            if (!slot_lossy && counted == 1) {
                q4bp_geometry legacy = *sg;
                legacy.lo_bits = legacy.scale_format = legacy.expert_align = 0;
                CHECK(q4bp_verify_roundtrip(&v, &legacy) == Q4BP_OK, "legacy v1 geometry");
            }
            if (base_fd >= 0 && !vrc) {
                CHECK(q4bp_rebuild_base_expert(&v, sg, rebuilt, sg->base_stride) == Q4BP_OK, "rebuild %u/%u", slot, e);
                const ssize_t got = pread(base_fd, expected, sg->base_stride, (off_t)(sg->hi_first + (uint64_t)e * sg->base_stride));
                CHECK(got == (ssize_t)sg->base_stride && !memcmp(rebuilt, expected, sg->base_stride), "rebuilt blob %u/%u differs from the base file", slot, e);
            }
        }
        CHECK(counted == lv.experts_present, "layer %u present %u != %u", slot, counted, lv.experts_present);
        if (base_fd >= 0) close(base_fd);
    }
    q4bp_expert_view none = {0};
    CHECK(q4bp_expert(sc, info->layer_count, 0, &none) == Q4BP_NOT_FOUND, "slot out of range");
    CHECK(q4bp_expert(sc, 0, g->experts, &none) == Q4BP_NOT_FOUND, "expert out of range");
    CHECK(q4bp_expert_by_key(sc, info->key_count, &none) == Q4BP_NOT_FOUND, "key out of range");
    unsigned char small_dst;
    CHECK(q4bp_rebuild_base_expert(&none, g, &small_dst, 1) == Q4BP_INVALID, "small destination");
    if (!failures)
        printf("OK scope=%u layers=%u experts=%u present=%zu base_verified=%u metadata=%zu\n", info->scope, info->layer_count,
               g->experts, present, info->base_verified, q4bp_metadata_bytes(sc));
    free(rebuilt);
    free(expected);
    q4bp_close(sc);
    return failures ? 1 : 0;
}
