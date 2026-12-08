/* Speculative verification over the real Qwen4 logit rows of the golden oracle
 * (phase2/oracle/results/logits). Usage: test_real_logits PAYLOAD EXPECTED
 * where EXPECTED lines are "name offset bytes vocab expected_argmax", computed
 * independently by run_real_logits.py. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "check.h"
#include "spec_verify.h"

#define MAX_CASES 64

typedef struct {
    char name[64];
    size_t offset, bytes, vocab;
    int32_t expected;
} row_case;

static uint16_t *payload;
static row_case cases[MAX_CASES];
static size_t ncases;

static const uint16_t *row_of(size_t i) { return (const uint16_t *)((const uint8_t *)payload + cases[i].offset); }

static int load(const char *payload_path, const char *expected_path) {
    FILE *f = fopen(payload_path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", payload_path); return -1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    payload = malloc((size_t)sz);
    if (!payload || fread(payload, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); return -1; }
    fclose(f);
    FILE *e = fopen(expected_path, "r");
    if (!e) { fprintf(stderr, "cannot open %s\n", expected_path); return -1; }
    while (ncases < MAX_CASES) {
        row_case *c = &cases[ncases];
        if (fscanf(e, "%63s %zu %zu %zu %d", c->name, &c->offset, &c->bytes, &c->vocab, &c->expected) != 5) break;
        if (c->offset + c->bytes > (size_t)sz || c->bytes != c->vocab * 2) { fprintf(stderr, "bad case %s\n", c->name); return -1; }
        ncases++;
    }
    fclose(e);
    return ncases ? 0 : -1;
}

static void test_argmax_matches_independent(void) {
    for (size_t i = 0; i < ncases; i++) {
        int32_t got;
        CHECK_EQ(sd_argmax_bf16(row_of(i), cases[i].vocab, &got), SD_OK);
        if (got != cases[i].expected) fprintf(stderr, "case %s: got %d expected %d\n", cases[i].name, got, cases[i].expected);
        CHECK_EQ(got, cases[i].expected);
    }
}

static const sd_limits NO_EOS = {NULL, 0, 1000, 1000};

/* Rows i..i+k of the payload as a verification batch. The oracle rows are
 * contiguous, so the payload itself is a (rows x vocab) matrix. */
static void test_rounds_on_real_rows(void) {
    size_t vocab = cases[0].vocab;
    for (size_t i = 1; i < ncases; i++) CHECK(cases[i].offset == i * cases[0].bytes && cases[i].vocab == vocab);
    /* rows 6..9 have argmax 760,15893,760,15893: the EOS test needs row 1 != row 0 */
    enum { BASE = 6 };
    CHECK(ncases >= BASE + 4);
    const uint16_t *m = row_of(BASE);
    int32_t tgt[8];
    for (size_t i = 0; i < 4; i++) tgt[i] = cases[BASE + i].expected;
    CHECK(tgt[0] != tgt[1]);
    int32_t out[8];
    sd_verdict v;

    /* every draft equals the real argmax: k accepted + the bonus token */
    int32_t d[3] = {tgt[0], tgt[1], tgt[2]};
    CHECK_EQ(sd_verify_logits(SD_DTYPE_BF16, m, vocab, vocab, d, 3, &NO_EOS, 100, out, &v), SD_OK);
    CHECK_EQ(v.matched, 3);
    CHECK_EQ(v.mismatch, 0);
    CHECK_EQ(v.emitted, 4);
    CHECK(memcmp(out, tgt, 4 * sizeof *out) == 0);
    CHECK_EQ(v.pending, tgt[3]);

    /* first mismatch at each position, with a near-miss token (real argmax + 1) */
    for (uint32_t bad = 0; bad < 3; bad++) {
        int32_t dd[3] = {tgt[0], tgt[1], tgt[2]};
        dd[bad] = (dd[bad] + 1) % (int32_t)vocab;
        CHECK_EQ(sd_verify_logits(SD_DTYPE_BF16, m, vocab, vocab, dd, 3, &NO_EOS, 100, out, &v), SD_OK);
        CHECK_EQ(v.matched, bad);
        CHECK_EQ(v.first_mismatch, bad);
        CHECK_EQ(v.mismatch, 1);
        CHECK_EQ(v.emitted, bad + 1);
        CHECK(memcmp(out, tgt, (bad + 1) * sizeof *out) == 0); /* the correction is the real argmax */
        /* a later draft that happens to be right must not rescue the round */
    }

    /* EOS set to the real argmax of row 1 */
    int32_t eos[] = {tgt[1]};
    sd_limits lim = {eos, 1, 100, 100};
    CHECK_EQ(sd_verify_logits(SD_DTYPE_BF16, m, vocab, vocab, d, 3, &lim, 100, out, &v), SD_OK);
    CHECK_EQ(v.emitted, 2);
    CHECK_EQ(v.stop, SD_STOP_EOS);
    CHECK_EQ(v.keep, 2);

    /* length limit lands mid-round */
    CHECK_EQ(sd_verify_logits(SD_DTYPE_BF16, m, vocab, vocab, d, 3, &NO_EOS, 2, out, &v), SD_OK);
    CHECK_EQ(v.emitted, 2);
    CHECK_EQ(v.stop, SD_STOP_LENGTH);

    /* padded row stride: padding holds the largest finite BF16 and must never be read */
    size_t stride = vocab + 17;
    uint16_t *padded = malloc(4 * stride * sizeof *padded);
    CHECK(padded != NULL);
    for (size_t r = 0; r < 4; r++) {
        memcpy(padded + r * stride, row_of(BASE + r), vocab * sizeof *padded);
        for (size_t p = vocab; p < stride; p++) padded[r * stride + p] = 0x7F7F;
    }
    CHECK_EQ(sd_verify_logits(SD_DTYPE_BF16, padded, vocab, stride, d, 3, &NO_EOS, 100, out, &v), SD_OK);
    CHECK_EQ(v.matched, 3);
    CHECK(memcmp(out, tgt, 4 * sizeof *out) == 0);

    /* a tie planted on a real row: lower index wins, higher index does not */
    uint16_t *row = padded; /* reuse row 0 copy */
    int32_t am = tgt[0];
    uint16_t top = row[am];
    int32_t lo = am / 2, got;
    uint16_t keep_lo = row[lo];
    row[lo] = top;
    CHECK_EQ(sd_argmax_bf16(row, vocab, &got), SD_OK);
    CHECK_EQ(got, lo);
    row[lo] = keep_lo;
    int32_t hi = am + 1 < (int32_t)vocab ? am + 1 : am;
    uint16_t keep_hi = row[hi];
    row[hi] = top;
    CHECK_EQ(sd_argmax_bf16(row, vocab, &got), SD_OK);
    CHECK_EQ(got, am);
    row[hi] = keep_hi;

    /* +0/-0: all-zero row with a negative zero in front still picks index 0 */
    uint16_t *zeros = calloc(vocab, sizeof *zeros);
    zeros[0] = 0x8000;
    CHECK_EQ(sd_argmax_bf16(zeros, vocab, &got), SD_OK);
    CHECK_EQ(got, 0);
    free(zeros);

    /* NaN planted in a real row is reported, not guessed around */
    row[vocab / 3] = 0x7FC0;
    CHECK_EQ(sd_argmax_bf16(row, vocab, &got), SD_ERR_NAN);
    CHECK_EQ(sd_verify_logits(SD_DTYPE_BF16, padded, vocab, stride, d, 3, &NO_EOS, 100, out, &v), SD_ERR_NAN);
    free(padded);
}

/* Ties in real rows are informative: count rows whose maximum is not unique. */
static void report_ties(void) {
    size_t tied = 0;
    for (size_t i = 0; i < ncases; i++) {
        const uint16_t *r = row_of(i);
        uint16_t top = r[cases[i].expected];
        size_t n = 0;
        for (size_t j = 0; j < cases[i].vocab; j++) n += r[j] == top;
        tied += n > 1;
    }
    printf("real rows: %zu cases, %zu with a tied maximum\n", ncases, tied);
}

int main(int argc, char **argv) {
    if (argc != 3 || load(argv[1], argv[2])) { fprintf(stderr, "usage: test_real_logits PAYLOAD EXPECTED\n"); return 2; }
    test_argmax_matches_independent();
    test_rounds_on_real_rows();
    report_ties();
    free(payload);
    return check_report("test_real_logits");
}
