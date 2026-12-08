/* Offline converter: pack <pinned-source-dir> <new-sibling-output-dir> <4|8> */
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <limits.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include "../../../src/draft/dflash2_pack_format.h"
#include "../../../src/draft/mtp_weights.h"

/* phase2/results/dflash2-source.json, checkpoint.config.json */
#define CONFIG_SHA256 "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"
#define FREE_FLOOR (50ULL << 30)
#define PARTIAL ".weights.bin.partial"

static bool verify_config_pin(const char *source) {
    NSString *path = [@(source) stringByAppendingPathComponent:@"config.json"];
    NSData *raw = [NSData dataWithContentsOfFile:path];
    if (raw.length != 2072) return false;
    uint8_t d[CC_SHA256_DIGEST_LENGTH];
    char hex[65];
    CC_SHA256(raw.bytes, (CC_LONG)raw.length, d);
    df2p_digest_hex(d, hex);
    return strcmp(hex, CONFIG_SHA256) == 0;
}

static int pack_matrix(const dflash2_tensor *t, const df2p_record *r, uint8_t *out) {
    const uint32_t rows = (uint32_t)t->shape[0], cols = (uint32_t)t->shape[1];
    if (cols % Q4_GROUP_SIZE || cols > DFLASH2_FEATURES) return -1;
    const size_t qstride = (size_t)cols * r->bits / 8, cstride = cols / Q4_GROUP_SIZE;
    uint8_t *q = out + r->q.offset;
    uint16_t *scale = (uint16_t *)(out + r->scale.offset), *bias = (uint16_t *)(out + r->bias.offset);
    __block _Atomic bool bad = false;
    enum { TILE = 32 };
    dispatch_apply((rows + TILE - 1) / TILE, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^(size_t tile) {
        float x[DFLASH2_FEATURES];
        for (size_t row = tile * TILE, end = row + TILE; row < end && row < rows; ++row) {
            const uint16_t *src = t->bf16 + row * cols;
            for (uint32_t c = 0; c < cols; ++c) {
                uint32_t bits = (uint32_t)src[c] << 16;
                memcpy(&x[c], &bits, sizeof bits);
            }
            if (mtp_quantize_row_f32(x, cols, r->bits, q + row * qstride,
                                     scale + row * cstride, bias + row * cstride))
                atomic_store_explicit(&bad, true, memory_order_relaxed);
        }
    });
    return atomic_load_explicit(&bad, memory_order_relaxed) ? -1 : 0;
}

/* Build exclusively in a directory this process just created. Link the final filename only
 * after the mmap write, hash and sync succeed; linkat cannot replace an existing artifact. */
static int pack_to(int parent, const char *leaf, const dflash2_weights *w, unsigned bits) {
    const dflash2_tensor *tensors[DFLASH2_TENSOR_COUNT];
    df2p_record table[DFLASH2_TENSOR_COUNT];
    for (int i = 0; i < DFLASH2_TENSOR_COUNT; ++i) tensors[i] = dflash2_weights_at(w, i);
    qsort(tensors, DFLASH2_TENSOR_COUNT, sizeof tensors[0], df2p_name_cmp);
    uint64_t payload_end = DF2P_PAYLOAD;
    uint64_t raw_bytes = 0, q_bytes = 0, scale_bytes = 0, bias_bytes = 0;
    unsigned affine_count = 0;
    for (int i = 0; i < DFLASH2_TENSOR_COUNT; ++i) {
        df2p_record r = df2p_layout(tensors[i], bits, &payload_end);
        table[i] = r;
        if (r.bits) {
            ++affine_count;
            q_bytes += r.q.bytes;
            scale_bytes += r.scale.bytes;
            bias_bytes += r.bias.bytes;
        } else raw_bytes += r.q.bytes;
    }
    const uint64_t bytes = payload_end + DF2P_FOOTER;
    struct statvfs fs;
    if (fstatvfs(parent, &fs) || (uint64_t)fs.f_bavail * fs.f_frsize < FREE_FLOOR + bytes) {
        fprintf(stderr, "cannot keep 50 GiB available after packing\n");
        return -1;
    }
    if (mkdirat(parent, leaf, 0700)) {
        perror("cannot create exclusive output directory");
        return -1;
    }
    int dir = openat(parent, leaf, O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW);
    int fd = -1, rc = -1;
    uint8_t *map = MAP_FAILED;
    if (dir < 0 || (fd = openat(dir, PARTIAL, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600)) < 0 ||
        ftruncate(fd, (off_t)bytes) ||
        (map = mmap(NULL, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)) == MAP_FAILED) {
        perror("cannot create packed mapping");
        goto done;
    }
    df2p_header h = df2p_make_header(bits, bytes);
    memcpy(map, &h, sizeof h);
    memcpy(map + sizeof h, table, sizeof table);
    for (int i = 0; i < DFLASH2_TENSOR_COUNT; ++i) {
        const dflash2_tensor *t = tensors[i];
        const df2p_record *r = &table[i];
        if (!r->bits) memcpy(map + r->q.offset, t->bf16, (size_t)r->q.bytes);
        else if (pack_matrix(t, r, map)) {
            fprintf(stderr, "%s: cannot quantize pinned GEMV\n", t->name);
            goto done;
        }
    }
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    df2p_hash_update(&ctx, map, payload_end);
    CC_SHA256_CTX prefix = ctx;
    CC_SHA256_Final(map + payload_end, &prefix);
    char footer[65], file[65];
    df2p_digest_hex(map + payload_end, footer);
    df2p_hash_update(&ctx, map + payload_end, DF2P_FOOTER);
    uint8_t digest[DF2P_FOOTER];
    CC_SHA256_Final(digest, &ctx);
    df2p_digest_hex(digest, file);
    if (msync(map, (size_t)bytes, MS_SYNC) || fchmod(fd, 0400) || fsync(fd) ||
        linkat(dir, PARTIAL, dir, DF2P_FILE, 0)) {
        perror("cannot finalize packed weights");
        goto done;
    }
    uint64_t pad = payload_end - DF2P_TABLE_END - raw_bytes - q_bytes - scale_bytes - bias_bytes;
    printf("{\"bits\":%u,\"file_bytes\":%llu,\"sha256\":\"%s\",\"footer_sha256\":\"%s\","
           "\"source_sha256\":\"%s\",\"source_file_bytes\":%llu,\"source_tensor_bytes\":%llu,"
           "\"affine_tensors\":%u,\"retained_bf16_tensors\":%u,\"retained_bf16_bytes\":%llu,"
           "\"codes_bytes\":%llu,\"scale_bytes\":%llu,\"bias_bytes\":%llu,"
           "\"catalog_bytes\":%u,\"padding_bytes\":%llu,\"footer_bytes\":%u}\n",
           bits, (unsigned long long)bytes, file, footer, w->payload_sha256,
           (unsigned long long)w->file_bytes, (unsigned long long)(w->file_bytes - DFLASH2_DATA_OFFSET),
           affine_count, DFLASH2_TENSOR_COUNT - affine_count, (unsigned long long)raw_bytes,
           (unsigned long long)q_bytes, (unsigned long long)scale_bytes, (unsigned long long)bias_bytes,
           DF2P_TABLE_END, (unsigned long long)pad, DF2P_FOOTER);
    rc = 0;
done:
    if (map != MAP_FAILED) munmap(map, (size_t)bytes);
    if (fd >= 0) {
        close(fd);
        unlinkat(dir, PARTIAL, 0);
    }
    if (dir >= 0) close(dir);
    if (rc) unlinkat(parent, leaf, AT_REMOVEDIR);
    return rc;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 4 || (strcmp(argv[3], "4") && strcmp(argv[3], "8"))) {
            fprintf(stderr, "usage: %s <pinned-source-dir> <new-sibling-output-dir> <4|8>\n", argv[0]);
            return 64;
        }
        char source[PATH_MAX], parent_arg[PATH_MAX], parent[PATH_MAX];
        if (!realpath(argv[1], source)) {
            perror("cannot resolve source directory");
            return 2;
        }
        const char *slash = strrchr(argv[2], '/'), *leaf = slash ? slash + 1 : argv[2];
        size_t n = slash ? (size_t)(slash - argv[2]) : 0;
        if (!*leaf || !strcmp(leaf, ".") || !strcmp(leaf, "..") || n >= sizeof parent_arg) {
            fprintf(stderr, "invalid output directory path\n");
            return 2;
        }
        if (n) memcpy(parent_arg, argv[2], n);
        else parent_arg[n++] = slash ? '/' : '.';
        parent_arg[n] = '\0';
        if (!realpath(parent_arg, parent)) {
            perror("cannot resolve output parent");
            return 2;
        }
        const char *source_leaf = strrchr(source, '/');
        size_t parent_len = strlen(parent);
        size_t source_parent_len = source_leaf == source ? 1 : (size_t)(source_leaf - source);
        if (parent_len != source_parent_len || memcmp(parent, source, parent_len)) {
            fprintf(stderr, "output directory must be adjacent to the pinned source\n");
            return 2;
        }
        if (!verify_config_pin(source)) {
            fprintf(stderr, "config.json sha256 does not match the pinned source receipt\n");
            return 2;
        }
        char err[512];
        dflash2_weights w;
        if (dflash2_weights_open(source, DFLASH2_OPEN_VERIFY_SHA256, &w, err, sizeof err)) {
            fprintf(stderr, "%s\n", err);
            return 2;
        }
        const int fd = open(parent, O_RDONLY | O_CLOEXEC | O_DIRECTORY);
        int rc = fd < 0 ? -1 : pack_to(fd, leaf, &w, (unsigned)(argv[3][0] - '0'));
        if (fd < 0) perror("cannot open output parent");
        else close(fd);
        dflash2_weights_close(&w);
        return rc ? 2 : 0;
    }
}
