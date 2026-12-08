#include <math.h>
#include <stdint.h>
#include <string.h>

#include "check.h"
#include "spec_verify.h"

static uint16_t f16_bits(float x) {
    _Float16 h = (_Float16)x;
    uint16_t b;
    memcpy(&b, &h, sizeof b);
    return b;
}

static uint16_t bf16_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof u);
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float x;
    memcpy(&x, &u, sizeof x);
    return x;
}

static void test_argmax(void) {
    int32_t i;
    float f[] = {1.f, 3.f, 3.f, -2.f};
    CHECK_EQ(sd_argmax_f32(f, 4, &i), SD_OK);
    CHECK_EQ(i, 1); /* first maximum wins the tie */

    float z[] = {-0.f, 0.f, -0.f};
    CHECK_EQ(sd_argmax_f32(z, 3, &i), SD_OK);
    CHECK_EQ(i, 0); /* +0 and -0 are equal */

    float neg[] = {-5.f, -1.5f, -9.f, -1.5f};
    CHECK_EQ(sd_argmax_f32(neg, 4, &i), SD_OK);
    CHECK_EQ(i, 1);

    float inf[] = {1.f, INFINITY, INFINITY, 2.f};
    CHECK_EQ(sd_argmax_f32(inf, 4, &i), SD_OK);
    CHECK_EQ(i, 1);
    float ninf[] = {-INFINITY, -INFINITY};
    CHECK_EQ(sd_argmax_f32(ninf, 2, &i), SD_OK);
    CHECK_EQ(i, 0);

    float nan1[] = {1.f, NAN, 7.f};
    CHECK_EQ(sd_argmax_f32(nan1, 3, &i), SD_ERR_NAN);
    float nan0[] = {NAN};
    CHECK_EQ(sd_argmax_f32(nan0, 1, &i), SD_ERR_NAN);
    CHECK_EQ(sd_argmax_f32(f, 0, &i), SD_ERR_ARG);
    CHECK_EQ(sd_argmax_f32(NULL, 1, &i), SD_ERR_ARG);

    /* 16-bit formats: compare against the float value of every element. */
    float vals_sets[3][10] = {
        {-3.f, -0.f, 0.f, 0.25f, 1.5f, -1.5f, 1.5f, 1e-5f, -65000.f, 255.f},    /* unique maximum */
        {-3.f, 7.5f, 0.f, 0.25f, 1.5f, 7.5f, 1.5f, 1e-5f, -65000.f, 7.5f},      /* maximum repeated */
        {-0.f, 0.f, -0.f, -1.f, 0.f, -2.f, -0.f, -3.f, 0.f, -4.f},              /* signed zeros tie at the top */
    };
    size_t n = 10;
    for (size_t set = 0; set < 3; set++)
    for (size_t rot = 0; rot < n; rot++) {
        const float *vals = vals_sets[set];
        uint16_t h[16], b[16];
        float hf[16], bf[16];
        for (size_t j = 0; j < n; j++) {
            float v = vals[(j + rot) % n];
            h[j] = f16_bits(v);
            b[j] = bf16_bits(v);
            hf[j] = (float)(_Float16)v;
            bf[j] = bf16_to_f32(b[j]);
        }
        int32_t want_h, want_b, got_h, got_b;
        CHECK_EQ(sd_argmax_f32(hf, n, &want_h), SD_OK);
        CHECK_EQ(sd_argmax_f32(bf, n, &want_b), SD_OK);
        CHECK_EQ(sd_argmax_f16(h, n, &got_h), SD_OK);
        CHECK_EQ(sd_argmax_bf16(b, n, &got_b), SD_OK);
        CHECK_EQ(got_h, want_h);
        CHECK_EQ(got_b, want_b);
    }
    uint16_t hnan[] = {f16_bits(1.f), 0x7E00};
    uint16_t hinf[] = {f16_bits(1.f), 0x7C00};
    CHECK_EQ(sd_argmax_f16(hnan, 2, &i), SD_ERR_NAN);
    CHECK_EQ(sd_argmax_f16(hinf, 2, &i), SD_OK);
    CHECK_EQ(i, 1);
    uint16_t bnan[] = {bf16_bits(1.f), 0x7FC0};
    uint16_t bninf[] = {0xFF80, bf16_bits(-1e30f)};
    CHECK_EQ(sd_argmax_bf16(bnan, 2, &i), SD_ERR_NAN);
    CHECK_EQ(sd_argmax_bf16(bninf, 2, &i), SD_OK);
    CHECK_EQ(i, 1);

    /* Rows with stride > vocab: padding is never read as a candidate. */
    float rows[2 * 5] = {1, 2, 0, 99, 99, 5, 4, 3, 99, 99};
    int32_t out[2];
    CHECK_EQ(sd_argmax_rows(SD_DTYPE_F32, rows, 2, 3, 5, out), SD_OK);
    CHECK_EQ(out[0], 1);
    CHECK_EQ(out[1], 0);
    rows[7] = NAN;
    CHECK_EQ(sd_argmax_rows(SD_DTYPE_F32, rows, 2, 3, 5, out), SD_ERR_NAN);
    CHECK_EQ(sd_argmax_rows(SD_DTYPE_F32, rows, 2, 3, 2, out), SD_ERR_ARG);
}

static const sd_limits NO_EOS = {NULL, 0, 1000, 1000};

static void test_plan(void) {
    int32_t eos[] = {7};
    sd_limits lim = {eos, 1, 10, 100};
    sd_progress p = {1, 20};
    uint32_t k;
    int stop;
    CHECK_EQ(sd_plan_round(&lim, &p, 8, &k, &stop), SD_OK);
    CHECK_EQ(stop, SD_STOP_NONE);
    CHECK_EQ(k, 8);
    p.generated = 8; /* remaining 2: the round may emit at most 2 tokens, so k <= 1 */
    CHECK_EQ(sd_plan_round(&lim, &p, 8, &k, &stop), SD_OK);
    CHECK_EQ(k, 1);
    p.generated = 9; /* remaining 1: no draft fits */
    CHECK_EQ(sd_plan_round(&lim, &p, 8, &k, &stop), SD_OK);
    CHECK_EQ(k, 0);
    CHECK_EQ(stop, SD_STOP_NONE);
    p.generated = 10;
    CHECK_EQ(sd_plan_round(&lim, &p, 8, &k, &stop), SD_OK);
    CHECK_EQ(stop, SD_STOP_LENGTH);
    p.generated = 1;
    p.committed = 98; /* room 2: pass consumes 1 + k <= 2 */
    CHECK_EQ(sd_plan_round(&lim, &p, 8, &k, &stop), SD_OK);
    CHECK_EQ(k, 1);
    p.committed = 99;
    CHECK_EQ(sd_plan_round(&lim, &p, 8, &k, &stop), SD_OK);
    CHECK_EQ(k, 0);
    CHECK_EQ(stop, SD_STOP_NONE);
    p.committed = 100;
    CHECK_EQ(sd_plan_round(&lim, &p, 8, &k, &stop), SD_OK);
    CHECK_EQ(stop, SD_STOP_CONTEXT);
    /* length is reported before context when both are exhausted */
    p.generated = 10;
    CHECK_EQ(sd_plan_round(&lim, &p, 8, &k, &stop), SD_OK);
    CHECK_EQ(stop, SD_STOP_LENGTH);
    CHECK_EQ(sd_plan_round(NULL, &p, 8, &k, &stop), SD_ERR_ARG);
}

static sd_verdict verify_ok(const int32_t *d, uint32_t k, const int32_t *t, const sd_limits *lim,
                            uint64_t remaining, int32_t *out) {
    sd_verdict v;
    memset(&v, 0xAB, sizeof v);
    CHECK_EQ(sd_verify(d, k, t, lim, remaining, out, &v), SD_OK);
    return v;
}

static void test_verify_cases(void) {
    int32_t out[16];

    /* all accepted: k drafts + bonus token */
    int32_t d4[] = {5, 6, 7, 8}, t5[] = {5, 6, 7, 8, 9};
    sd_verdict v = verify_ok(d4, 4, t5, &NO_EOS, 100, out);
    CHECK_EQ(v.matched, 4);
    CHECK_EQ(v.first_mismatch, 4);
    CHECK_EQ(v.mismatch, 0);
    CHECK_EQ(v.emitted, 5);
    CHECK_EQ(v.keep, 5);
    CHECK_EQ(v.pending, 9);
    CHECK_EQ(v.stop, SD_STOP_NONE);
    CHECK(memcmp(out, t5, sizeof t5) == 0);

    /* mismatch at index 0: only the correction is emitted, drafts 1.. ignored
     * even though they would have matched later target rows */
    int32_t t_m0[] = {9, 6, 7, 8, 1};
    v = verify_ok(d4, 4, t_m0, &NO_EOS, 100, out);
    CHECK_EQ(v.matched, 0);
    CHECK_EQ(v.first_mismatch, 0);
    CHECK_EQ(v.mismatch, 1);
    CHECK_EQ(v.emitted, 1);
    CHECK_EQ(v.keep, 1);
    CHECK_EQ(out[0], 9);
    CHECK_EQ(v.pending, 9);

    /* mismatch in the middle (index 2): later agreement does not resurrect */
    int32_t t_m2[] = {5, 6, 0, 8, 9};
    v = verify_ok(d4, 4, t_m2, &NO_EOS, 100, out);
    CHECK_EQ(v.matched, 2);
    CHECK_EQ(v.first_mismatch, 2);
    CHECK_EQ(v.emitted, 3);
    CHECK_EQ(v.keep, 3);
    CHECK_EQ(out[0], 5);
    CHECK_EQ(out[1], 6);
    CHECK_EQ(out[2], 0);
    CHECK_EQ(v.pending, 0);

    /* mismatch at the last draft */
    int32_t t_m3[] = {5, 6, 7, 0, 9};
    v = verify_ok(d4, 4, t_m3, &NO_EOS, 100, out);
    CHECK_EQ(v.matched, 3);
    CHECK_EQ(v.emitted, 4);
    CHECK_EQ(v.pending, 0);

    /* k == 0 is plain greedy */
    int32_t t1[] = {42};
    v = verify_ok(NULL, 0, t1, &NO_EOS, 100, out);
    CHECK_EQ(v.drafted, 0);
    CHECK_EQ(v.mismatch, 0);
    CHECK_EQ(v.emitted, 1);
    CHECK_EQ(v.pending, 42);

    /* EOS: accepted draft that is EOS ends emission with the token included */
    int32_t eos[] = {6, 99};
    sd_limits lim = {eos, 2, 100, 100};
    v = verify_ok(d4, 4, t5, &lim, 100, out);
    CHECK_EQ(v.matched, 4);
    CHECK_EQ(v.emitted, 2);
    CHECK_EQ(v.keep, 2);
    CHECK_EQ(v.stop, SD_STOP_EOS);
    CHECK_EQ(v.pending, 6);
    CHECK_EQ(out[1], 6);

    /* EOS as the correction token */
    int32_t t_c[] = {5, 99, 7, 8, 9};
    v = verify_ok(d4, 4, t_c, &lim, 100, out);
    CHECK_EQ(v.matched, 1);
    CHECK_EQ(v.emitted, 2);
    CHECK_EQ(v.stop, SD_STOP_EOS);
    CHECK_EQ(v.pending, 99);

    /* EOS as the bonus token */
    int32_t d2[] = {1, 2}, t_b[] = {1, 2, 99};
    v = verify_ok(d2, 2, t_b, &lim, 100, out);
    CHECK_EQ(v.matched, 2);
    CHECK_EQ(v.emitted, 3);
    CHECK_EQ(v.stop, SD_STOP_EOS);

    /* a draft EOS that the target does not produce is not a stop */
    int32_t d_e[] = {1, 6}, t_e[] = {1, 3, 4};
    v = verify_ok(d_e, 2, t_e, &lim, 100, out);
    CHECK_EQ(v.matched, 1);
    CHECK_EQ(v.emitted, 2);
    CHECK_EQ(v.stop, SD_STOP_NONE);
    CHECK_EQ(out[1], 3);

    /* EOS at the very first target token with drafts that would have matched */
    int32_t d_f[] = {99, 5}, t_f[] = {99, 5, 1};
    v = verify_ok(d_f, 2, t_f, &lim, 100, out);
    CHECK_EQ(v.emitted, 1);
    CHECK_EQ(v.stop, SD_STOP_EOS);

    /* length: remaining_new caps the emission; planner keeps k <= remaining-1,
     * but verify stays correct if a caller passes a smaller remainder */
    v = verify_ok(d4, 4, t5, &NO_EOS, 3, out);
    CHECK_EQ(v.emitted, 3);
    CHECK_EQ(v.keep, 3);
    CHECK_EQ(v.stop, SD_STOP_LENGTH);
    CHECK_EQ(v.pending, 7);
    v = verify_ok(d4, 4, t5, &NO_EOS, 5, out);
    CHECK_EQ(v.emitted, 5);
    CHECK_EQ(v.stop, SD_STOP_LENGTH); /* exactly the last token */
    v = verify_ok(d4, 4, t_m0, &NO_EOS, 1, out);
    CHECK_EQ(v.emitted, 1);
    CHECK_EQ(v.stop, SD_STOP_LENGTH);
    v = verify_ok(d4, 4, t5, &NO_EOS, 6, out);
    CHECK_EQ(v.stop, SD_STOP_NONE);

    /* EOS wins over length on the same token */
    int32_t eos7[] = {7};
    sd_limits lim7 = {eos7, 1, 100, 100};
    v = verify_ok(d4, 4, t5, &lim7, 3, out);
    CHECK_EQ(v.emitted, 3);
    CHECK_EQ(v.stop, SD_STOP_EOS);

    /* out may alias target */
    int32_t alias[] = {5, 6, 0, 8, 9};
    v = verify_ok(d4, 4, alias, &NO_EOS, 100, alias);
    CHECK_EQ(v.emitted, 3);
    CHECK_EQ(alias[2], 0);

    /* argument errors */
    sd_verdict vv;
    CHECK_EQ(sd_verify(d4, 4, t5, &NO_EOS, 0, out, &vv), SD_ERR_ARG);
    CHECK_EQ(sd_verify(NULL, 4, t5, &NO_EOS, 5, out, &vv), SD_ERR_ARG);
    CHECK_EQ(sd_verify(d4, 4, NULL, &NO_EOS, 5, out, &vv), SD_ERR_ARG);
    sd_limits bad = {NULL, 2, 10, 10};
    CHECK_EQ(sd_verify(d4, 4, t5, &bad, 5, out, &vv), SD_ERR_ARG);
}

/* Independent reference: walk the stream the way single-token greedy decoding
 * does, consuming target tokens one at a time until a draft disagrees. */
static uint32_t ref_round(const int32_t *d, uint32_t k, const int32_t *t, const sd_limits *lim,
                          uint64_t remaining, int32_t *out, int *stop, uint32_t *matched) {
    uint32_t m = 0;
    *stop = SD_STOP_NONE;
    *matched = 0;
    int alive = 1;
    for (uint32_t j = 0; j <= k && alive; j++) {
        out[m++] = t[j];
        if (sd_is_eos(lim, t[j])) { *stop = SD_STOP_EOS; return m; }
        if (m == remaining) { *stop = SD_STOP_LENGTH; return m; }
        if (j < k && d[j] == t[j]) (*matched)++;
        else alive = 0;
    }
    return m;
}

static uint64_t lcg(uint64_t *s) {
    *s = *s * 6364136223846793005ull + 1442695040888963407ull;
    return *s >> 33;
}

static void test_fuzz(void) {
    uint64_t seed = 0x5eedull;
    for (int iter = 0; iter < 20000; iter++) {
        uint32_t k = (uint32_t)(lcg(&seed) % 9);
        int32_t d[8], t[9], out[9], ref[9];
        uint32_t alpha = 2 + (uint32_t)(lcg(&seed) % 4);
        for (uint32_t i = 0; i <= k; i++) {
            t[i] = (int32_t)(lcg(&seed) % alpha);
            if (i < k) d[i] = (lcg(&seed) % 4) ? t[i] : (int32_t)(lcg(&seed) % alpha);
        }
        int32_t eos[2] = {(int32_t)(lcg(&seed) % (alpha + 2)), (int32_t)(lcg(&seed) % (alpha + 2))};
        sd_limits lim = {eos, (uint32_t)(lcg(&seed) % 3), 1000, 1000};
        uint64_t remaining = 1 + lcg(&seed) % (k + 3);
        sd_verdict v;
        CHECK_EQ(sd_verify(d, k, t, &lim, remaining, out, &v), SD_OK);
        int rstop;
        uint32_t rmatched;
        uint32_t rm = ref_round(d, k, t, &lim, remaining, ref, &rstop, &rmatched);
        CHECK_EQ(v.emitted, rm);
        CHECK_EQ(v.keep, rm);
        CHECK_EQ(v.stop, rstop);
        CHECK(memcmp(out, ref, rm * sizeof *out) == 0);
        CHECK_EQ(v.pending, ref[rm - 1]);
        /* matched is the raw draft/target prefix agreement before any stop truncation */
        uint32_t raw = 0;
        while (raw < k && d[raw] == t[raw]) raw++;
        CHECK_EQ(v.matched, raw);
        CHECK_EQ(v.mismatch, raw < k);
        if (g_failures) return;
    }
}

static void test_verify_logits(void) {
    enum { V = 6 };
    /* rows: argmax 2, 4, 4 (tie -> first), 1 */
    float rows[4 * V] = {0, 1, 9, 3, 3, 0,   //
                         0, 1, 2, 3, 8, 0,   //
                         1, 0, 5, 0, 5, 0,   //
                         0, 7, 6, 0, 0, 0};
    int32_t tgt[4];
    CHECK_EQ(sd_argmax_rows(SD_DTYPE_F32, rows, 4, V, V, tgt), SD_OK);
    CHECK_EQ(tgt[0], 2);
    CHECK_EQ(tgt[1], 4);
    CHECK_EQ(tgt[2], 2); /* tie between 2 and 4: lowest index */
    CHECK_EQ(tgt[3], 1);

    int32_t d[3] = {2, 4, 4};
    int32_t out[4];
    sd_verdict v;
    CHECK_EQ(sd_verify_logits(SD_DTYPE_F32, rows, V, V, d, 3, &NO_EOS, 100, out, &v), SD_OK);
    CHECK_EQ(v.matched, 2); /* d[2]=4 loses the tie to 2 */
    CHECK_EQ(v.emitted, 3);
    CHECK_EQ(out[2], 2);
    CHECK_EQ(v.pending, 2);

    rows[2 * V + 1] = NAN;
    CHECK_EQ(sd_verify_logits(SD_DTYPE_F32, rows, V, V, d, 3, &NO_EOS, 100, out, &v), SD_ERR_NAN);
}

int main(void) {
    test_argmax();
    test_plan();
    test_verify_cases();
    test_fuzz();
    test_verify_logits();
    return check_report("test_verify");
}
