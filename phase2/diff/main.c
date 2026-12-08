#include "diff.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(const char *exe) {
    fprintf(stderr,
            "Usage: %s --check FIXTURE [FIXTURE ...]\n"
            "       %s CAND_DIR CAND_KEY BF16_DIR BF16_KEY PACKED_DIR PACKED_KEY MAXABS REL_L2 MAX_POINT_REL [POINT_FLOOR]\n"
            "Each directory has index.json + payload.bin; use the same path for tensors in one fixture.\n"
            "Only candidate vs. independent packed math gates the three inclusive limits.\n"
            "Packed math vs. BF16 (quantization drift) and candidate vs. BF16 are reported separately.\n",
            exe, exe);
}

static int open_fixture(const char *path, fixture **f) {
    char error[512];
    int rc = fixture_open(path, f, error, sizeof error);
    if (rc) fprintf(stderr, "%s: %s\n", path, error);
    return rc;
}

static int check(int argc, char **argv) {
    for (int i = 0; i < argc; ++i) {
        fixture *f;
        if (open_fixture(argv[i], &f)) return DIFF_INPUT;
        const fixture_identity id = fixture_get_identity(f);
        printf("%s: layer=%u tensors=%zu pack_id=", argv[i], id.layer, id.tensor_count);
        for (size_t j = 0; j < sizeof id.pack_id; ++j) printf("%02x", (unsigned)id.pack_id[j]);
        putchar('\n');
        fixture_close(f);
    }
    return DIFF_OK;
}

static int number(const char *s, double *out) {
    char *end;
    errno = 0;
    *out = strtod(s, &end);
    return end != s && !*end && !errno && isfinite(*out) && *out >= 0;
}

static void print_metrics(const char *label, const diff_metrics *m) {
    printf("%s maxabs=%.17g rel_l2=%.17g max_point_rel=%.17g\n", label, m->maxabs, m->rel_l2, m->max_point_rel);
}

int main(int argc, char **argv) {
    if (argc >= 3 && !strcmp(argv[1], "--check")) return check(argc - 2, argv + 2);
    if (argc == 2 && !strcmp(argv[1], "--help")) { usage(argv[0]); return DIFF_OK; }
    if (argc != 10 && argc != 11) { usage(argv[0]); return DIFF_INPUT; }
    diff_metrics budget;
    double point_floor = 0;
    if (!number(argv[7], &budget.maxabs) || !number(argv[8], &budget.rel_l2) ||
        !number(argv[9], &budget.max_point_rel) || (argc == 11 && !number(argv[10], &point_floor))) {
        fprintf(stderr, "The three budgets and optional point floor must be finite nonnegative numbers.\n");
        return DIFF_INPUT;
    }
    fixture *owned[3] = {NULL, NULL, NULL};
    fixture_tensor_view views[3];
    fixture_identity original;
    int rc = DIFF_INPUT;
    for (size_t i = 0; i < 3; ++i) {
        const char *path = argv[1 + 2 * i], *name = argv[2 + 2 * i];
        fixture *f = NULL;
        for (size_t j = 0; j < i; ++j) {
            if (owned[j] && !strcmp(path, argv[1 + 2 * j])) { f = owned[j]; break; }
        }
        if (!f) {
            if (open_fixture(path, &owned[i])) goto done;
            f = owned[i];
        }
        const fixture_identity id = fixture_get_identity(f);
        if (i == 0) original = id;
        else if (id.layer != original.layer || memcmp(id.pack_id, original.pack_id, sizeof id.pack_id)) {
            fprintf(stderr, "%s: fixture layer or pack_id disagrees with candidate\n", path);
            goto done;
        }
        if (fixture_tensor(f, name, &views[i])) {
            fprintf(stderr, "%s: missing tensor %s\n", path, name);
            goto done;
        }
    }
    if ((views[0].data && (views[0].data == views[1].data || views[0].data == views[2].data)) ||
        (views[1].data && views[1].data == views[2].data)) {
        fprintf(stderr, "Candidate and the two independent references must be distinct tensors.\n");
        goto done;
    }
    diff_report report;
    char error[256];
    rc = diff_layer(&views[0], &views[2], &views[1], point_floor, &budget, &report, error, sizeof error);
    if (rc != DIFF_INPUT) {
        printf("layer=%u candidate=%s bf16=%s packed=%s point_floor=%.17g\n",
               original.layer, argv[2], argv[4], argv[6], point_floor);
        print_metrics("kernel_math", &report.kernel_math);
        print_metrics("quant_drift", &report.quant_drift);
        print_metrics("total_vs_bf16", &report.total);
    }
    if (rc) fprintf(stderr, "%s\n", error);
done:
    for (size_t i = 0; i < 3; ++i) fixture_close(owned[i]);
    return rc;
}
