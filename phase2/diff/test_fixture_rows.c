/* Focused real-fixture smoke: reconstruct lookup outputs from the native v1
 * row planes, not from model weights or the exported packed oracle. */
#include "diff.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t id_at(const unsigned char *bytes, size_t i) {
    uint64_t id = 0;
    for (unsigned j = 0; j < 8; ++j) id |= (uint64_t)bytes[8 * i + j] << (j * 8);
    return id;
}

static float half_at(const unsigned char *data, size_t i) {
    const unsigned bits = data[2 * i] | ((unsigned)data[2 * i + 1] << 8);
    const int exp = (int)((bits >> 10) & 31u);
    const unsigned frac = bits & 1023u;
    float x = exp == 31 ? (frac ? NAN : INFINITY) : ldexpf((float)(exp ? 1024 + frac : frac), exp ? exp - 25 : -24);
    return bits & 0x8000 ? -x : x;
}

static int tensor(const fixture *f, const char *base, const char *suffix, fixture_tensor_view *view) {
    char key[512];
    const int n = snprintf(key, sizeof key, "%s%s", base, suffix);
    if (n < 0 || (size_t)n >= sizeof key || fixture_tensor(f, key, view)) {
        fprintf(stderr, "missing tensor: %s%s\n", base, suffix);
        return 1;
    }
    return 0;
}

static int gather(const fixture *f, const fixture *reference, const char *base, const char *requests,
                  const char *bf16, const char *packed) {
    fixture_tensor_view q, scale, bias, ids, req, golden, pref;
    if (tensor(f, base, ".q", &q) || tensor(f, base, ".scale", &scale) || tensor(f, base, ".bias", &bias) ||
        tensor(f, base, ".ids", &ids) || tensor(f, requests, "", &req) || tensor(f, bf16, "", &golden) ||
        tensor(reference, packed, "", &pref)) return DIFF_INPUT;
    const size_t rows = q.tensor.shape[0], groups = scale.tensor.shape[1];
    const size_t requested = req.tensor.range.bytes / 8;
    if (q.tensor.dtype != Q4_DTYPE_U8 || q.tensor.rank != 2 || !rows ||
        scale.tensor.dtype != Q4_DTYPE_F16 || scale.tensor.rank != 2 || scale.tensor.shape[0] != rows || !groups ||
        bias.tensor.dtype != Q4_DTYPE_F16 || bias.tensor.rank != 2 || bias.tensor.shape[0] != rows ||
        bias.tensor.shape[1] != groups || q.tensor.shape[1] % 32 || q.tensor.shape[1] / 32 != groups ||
        ids.tensor.dtype != Q4_DTYPE_I64 || ids.tensor.rank != 1 || ids.tensor.shape[0] != rows ||
        req.tensor.dtype != Q4_DTYPE_I64 || !requested || pref.tensor.dtype != Q4_DTYPE_F32 ||
        pref.tensor.range.bytes % sizeof(float) || pref.tensor.range.bytes / sizeof(float) % requested ||
        groups > SIZE_MAX / Q4_GROUP_SIZE || pref.tensor.range.bytes / sizeof(float) / requested != groups * Q4_GROUP_SIZE) {
        fprintf(stderr, "invalid Q4 group64 lookup planes, row IDs, or reference shape\n");
        return DIFF_INPUT;
    }
    const size_t cols = groups * Q4_GROUP_SIZE;
    float *out = malloc((size_t)pref.tensor.range.bytes);
    if (!out) return DIFF_INPUT;
    for (size_t i = 0; i < requested; ++i) {
        const uint64_t wanted = id_at(req.data, i);
        size_t row = 0;
        while (row < rows && wanted != id_at(ids.data, row)) ++row;
        if (row == rows) {
            fprintf(stderr, "request %zu: row ID not present\n", i);
            free(out);
            return DIFF_INPUT;
        }
        const unsigned char *codes = (const unsigned char *)q.data + row * (cols / 2);
        for (size_t g = 0; g < groups; ++g) {
            const float s = half_at(scale.data, row * groups + g), b = half_at(bias.data, row * groups + g);
            for (size_t k = g * Q4_GROUP_SIZE; k < (g + 1) * Q4_GROUP_SIZE; ++k)
                out[i * cols + k] = (float)q4_nibble(codes[k / 2], (uint32_t)k) * s + b;
        }
    }
    const fixture_tensor_view candidate = {.tensor = pref.tensor, .data = out};
    const diff_metrics budget = {0};
    diff_report report;
    char error[256];
    int rc = diff_layer(&candidate, &pref, &golden, 1e-6, &budget, &report, error, sizeof error);
    if (rc) fprintf(stderr, "%s\n", error);
    if (rc != DIFF_INPUT)
        printf("%s: %zu x %zu values | kernel_math maxabs=%.9g rel_l2=%.9g max_point_rel=%.9g | "
               "quant_drift maxabs=%.9g rel_l2=%.9g max_point_rel=%.9g\n", base, requested, cols,
               report.kernel_math.maxabs, report.kernel_math.rel_l2, report.kernel_math.max_point_rel,
               report.quant_drift.maxabs, report.quant_drift.rel_l2, report.quant_drift.max_point_rel);
    free(out);
    return rc;
}

int main(int argc, char **argv) {
    if (argc != 6 && argc != 7) {
        fprintf(stderr, "Usage: %s FIXTURE ROW_PLANE_BASE REQUEST_ID_KEY BF16_KEY PACKED_F32_KEY [PACKED_FIXTURE]\n",
                argv[0]);
        return DIFF_INPUT;
    }
    fixture *f;
    char error[256];
    if (fixture_open(argv[1], &f, error, sizeof error)) {
        fprintf(stderr, "%s: %s\n", argv[1], error);
        return DIFF_INPUT;
    }
    fixture *reference = f;
    if (argc == 7) {
        if (fixture_open(argv[6], &reference, error, sizeof error)) {
            fprintf(stderr, "%s: %s\n", argv[6], error);
            fixture_close(f);
            return DIFF_INPUT;
        }
        const fixture_identity left = fixture_get_identity(f), right = fixture_get_identity(reference);
        if (left.layer != right.layer || memcmp(left.pack_id, right.pack_id, sizeof left.pack_id)) {
            fprintf(stderr, "packed reference layer or pack_id disagrees with input fixture\n");
            fixture_close(reference);
            fixture_close(f);
            return DIFF_INPUT;
        }
    }
    int rc = gather(f, reference, argv[2], argv[3], argv[4], argv[5]);
    if (reference != f) fixture_close(reference);
    fixture_close(f);
    return rc;
}
