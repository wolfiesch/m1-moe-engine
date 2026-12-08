/* CPU-only consumer of dflash2_weights_open_packed; never creates a Metal device. */
#include <dispatch/dispatch.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../../src/draft/dflash2_weights.h"

static const char *const classes[] = {
    "fc.weight", "candidate_selector.hidden_projection.weight",
    "attention_conv.kernel_projection.weight", "mlp_conv.kernel_projection.weight",
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
    "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
};

enum { NCLASS = sizeof classes / sizeof classes[0] };

typedef struct {
    double abs_sum, squared, source_squared;
    float max_abs;
    uint64_t count;
} metrics;

typedef struct {
    bool ok;
    int kind;
    metrics m;
} result;

static int class_of(const char *name) {
    const char *suffix = !strncmp(name, "layers.", 7) ? strchr(name + 7, '.') + 1 : name;
    for (int i = 0; i < NCLASS; ++i)
        if (!strcmp(suffix, classes[i])) return i;
    return -1;
}

static float bf16(uint16_t p) {
    float f;
    uint32_t bits = (uint32_t)p << 16;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static result check_tensor(const dflash2_tensor *t, const dflash2_tensor *ref,
                           const uint8_t *file, unsigned bits) {
    int kind = class_of(t->name);
    result r = {.kind = kind};
    if (!ref || t->rank != ref->rank || t->elements != ref->elements ||
        memcmp(t->shape, ref->shape, sizeof t->shape)) return r;
    if (kind < 0) {
        r.ok = !t->affine.bits && t->bf16 == (const uint16_t *)(file + t->file_offset) &&
               t->nbytes == ref->nbytes && !memcmp(t->bf16, ref->bf16, (size_t)t->nbytes);
        return r;
    }
    const q4_affine_view v = t->affine;
    if (v.rows != t->shape[0] || v.cols != t->shape[1] || v.group != 64 ||
        v.bits != bits || t->bf16 || t->file_offset != v.q.offset ||
        t->nbytes != v.q.bytes + v.scale.bytes + v.bias.bytes) return r;
    const uint8_t *q = file + v.q.offset;
    const _Float16 *scale = (const _Float16 *)(file + v.scale.offset);
    const _Float16 *bias = (const _Float16 *)(file + v.bias.offset);
    const uint16_t *source = ref->bf16;
    const size_t groups_per_row = v.cols / 64, row_bytes = (size_t)v.cols * bits / 8;
    const unsigned levels = (1u << bits) - 1;
    for (uint32_t row = 0; row < v.rows; ++row) {
        for (size_t g = 0; g < groups_per_row; ++g) {
            size_t ci = (size_t)row * groups_per_row + g;
            const uint16_t *src = source + (size_t)row * v.cols + g * 64;
            const uint8_t *codes = q + (size_t)row * row_bytes + g * 8 * bits;
            float s = (float)scale[ci], b = (float)bias[ci], top = fmaf((float)levels, s, b);
            if (!(s > 0) || !isfinite(s) || !isfinite(b)) return r;
            float mn = bf16(src[0]), mx = mn;
            for (unsigned c = 0; c < 64; ++c) {
                unsigned code = bits == 8 ? codes[c] : (codes[c / 2] >> (4 * (c & 1))) & 15u;
                float x = bf16(src[c]), y = fmaf((float)code, s, b);
                float abs_err = fabsf(y - x);
                /* Interior nearest-code bound, plus any clipping after F16 rounding. */
                float limit = fmaxf(s * 0.5f, fmaxf(b - x, x - top));
                if (!isfinite(x) || abs_err > limit + 8 * FLT_EPSILON * (fabsf(x) + s + fabsf(b)))
                    return r;
                if (x < mn) mn = x;
                if (x > mx) mx = x;
                r.m.abs_sum += abs_err;
                r.m.squared += (double)abs_err * abs_err;
                r.m.source_squared += (double)x * x;
                if (abs_err > r.m.max_abs) r.m.max_abs = abs_err;
            }
            _Float16 want_scale = (_Float16)((mx - mn) / (float)levels);
            if (!want_scale) want_scale = (_Float16)1;
            if (scale[ci] != want_scale || bias[ci] != (_Float16)mn) return r;
        }
    }
    r.m.count = t->elements;
    r.ok = true;
    return r;
}

static int compare(const char *source, const dflash2_weights *packed, unsigned bits) {
    dflash2_weights raw;
    char err[512];
    if (dflash2_weights_open(source, DFLASH2_OPEN_VERIFY_SHA256, &raw, err, sizeof err)) {
        fprintf(stderr, "%s\n", err);
        return 2;
    }
    result results[DFLASH2_TENSOR_COUNT];
    result *out = results; /* dispatch writers have disjoint tensor indices */
    const dflash2_weights *reference = &raw;
    dispatch_apply(DFLASH2_TENSOR_COUNT, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^(size_t i) {
        const dflash2_tensor *t = dflash2_weights_at(packed, (int)i);
        out[i] = check_tensor(t, dflash2_weights_find(reference, t->name), packed->file, bits);
    });
    metrics by_class[NCLASS] = {0};
    uint64_t retained_bf16_bytes = 0;
    unsigned retained_tensors = 0;
    for (int i = 0; i < DFLASH2_TENSOR_COUNT; ++i) {
        result r = results[i];
        const dflash2_tensor *t = dflash2_weights_at(packed, i);
        if (!r.ok) {
            fprintf(stderr, "%s: BF16 copy, decode formula, coefficients or group error bound differs\n", t->name);
            dflash2_weights_close(&raw);
            return 3;
        }
        if (r.kind < 0) {
            retained_bf16_bytes += t->nbytes;
            ++retained_tensors;
            continue;
        }
        metrics *m = &by_class[r.kind];
        m->abs_sum += r.m.abs_sum;
        m->squared += r.m.squared;
        m->source_squared += r.m.source_squared;
        m->max_abs = fmaxf(m->max_abs, r.m.max_abs);
        m->count += r.m.count;
    }
    dflash2_weights_close(&raw);
    for (int i = 0; i < NCLASS; ++i) {
        if (!by_class[i].count || !(by_class[i].source_squared > 0)) {
            fprintf(stderr, "%s: no measured source values\n", classes[i]);
            return 3;
        }
    }
    printf("{\"bits\":%u,\"file_bytes\":%llu,\"sha256\":\"%s\",\"retained_bf16_tensors\":%u,"
           "\"retained_bf16_bytes\":%llu,\"classes\":{\n", bits, (unsigned long long)packed->file_bytes,
           packed->payload_sha256, retained_tensors, (unsigned long long)retained_bf16_bytes);
    for (int i = 0; i < NCLASS; ++i) {
        metrics m = by_class[i];
        printf("%s\"%s\":{\"elements\":%llu,\"max_abs\":%.10g,\"mae\":%.10g,"
               "\"rmse\":%.10g,\"relative_l2\":%.10g}", i ? ",\n" : "", classes[i],
               (unsigned long long)m.count, m.max_abs, m.abs_sum / (double)m.count,
               sqrt(m.squared / (double)m.count), sqrt(m.squared / m.source_squared));
    }
    puts("\n}}");
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) return 64;
    char *end;
    unsigned long bits = strtoul(argv[2], &end, 10);
    if (end == argv[2] || *end || bits > UINT32_MAX) return 64;
    char err[512] = "";
    dflash2_weights w;
    memset(&w, 0xaa, sizeof w);
    if (dflash2_weights_open_packed(argv[1], (unsigned)bits, &w, err, sizeof err)) {
        const unsigned char *raw = (const unsigned char *)&w;
        for (size_t i = 0; i < sizeof w; ++i)
            if (raw[i]) { fprintf(stderr, "rejected open retained state\n"); return 3; }
        fprintf(stderr, "%s\n", err);
        return 2;
    }
    int rc = 0;
    if (argc == 4) rc = compare(argv[3], &w, (unsigned)bits);
    else printf("%llu %s\n", (unsigned long long)w.file_bytes, w.payload_sha256);
    dflash2_weights_close(&w);
    return rc;
}
