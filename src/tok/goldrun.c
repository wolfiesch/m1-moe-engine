#include "goldrun.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bpe.h"
#include "json.h"
#include "sha256.h"

static void jnum(m1_buf *b, double v) {
    if (!isfinite(v)) m1_buf_puts(b, "null");
    else m1_buf_printf(b, "%.17g", v);
}
static void jstr(m1_buf *b, const char *s) { jv_dump_string(b, s, strlen(s)); }
static void jbool(m1_buf *b, bool v) { m1_buf_puts(b, v ? "true" : "false"); }

typedef struct {
    const m1_logit_case *gold;
    const m1_prompt *prompt;
    float *golden, *cand, *packed;      /* cand/packed may be NULL */
} row;

typedef struct {
    size_t rows, invalid, argmax_ok, bit_identical;
    double max_abs, max_rel_l2, max_kl, mean_kl, min_top5, min_top1;
} summary;

static void metrics_json(m1_buf *b, const m1_logit_metrics *m) {
    m1_buf_puts(b, "\"nonfinite_candidate\": ");
    m1_buf_printf(b, "%zu, \"nonfinite_reference\": %zu", m->nonfinite_a, m->nonfinite_b);
    m1_buf_puts(b, ", \"max_abs\": "); jnum(b, m->max_abs);
    m1_buf_puts(b, ", \"mean_abs\": "); jnum(b, m->mean_abs);
    m1_buf_puts(b, ", \"rel_l2\": "); jnum(b, m->rel_l2);
    m1_buf_puts(b, ", \"cosine\": "); jnum(b, m->cosine);
    m1_buf_printf(b, ", \"argmax_candidate\": %lld, \"argmax_reference\": %lld, \"argmax_match\": ",
                  (long long)m->argmax_a, (long long)m->argmax_b);
    jbool(b, m->argmax_match);
    m1_buf_puts(b, ", \"topk_overlap\": {");
    for (int t = 0; t < 5; ++t) {
        m1_buf_printf(b, "%s\"%zu\": ", t ? ", " : "", M1_TOPK[t]);
        jnum(b, m->top_overlap[t]);
    }
    m1_buf_puts(b, "}, \"kl_reference_to_candidate\": "); jnum(b, m->kl_ref_cand);
    m1_buf_puts(b, ", \"kl_candidate_to_reference\": "); jnum(b, m->kl_cand_ref);
    m1_buf_puts(b, ", \"logprob_reference_argmax_under_candidate\": "); jnum(b, m->logprob_ref_argmax_cand);
    m1_buf_puts(b, ", \"logprob_reference_argmax_under_reference\": "); jnum(b, m->logprob_ref_argmax_ref);
    m1_buf_printf(b, ", \"rank_of_reference_argmax_in_candidate\": %zu", m->rank_of_ref_argmax_in_cand);
}

/* a_rows = "candidate side", b_rows = "reference side". Emits {"rows":[...],"summary":{...}}. */
static int compare_all(m1_buf *b, const row *rows, size_t n, size_t vocab, int which_a, int which_b, summary *s) {
    memset(s, 0, sizeof *s);
    s->min_top5 = s->min_top1 = INFINITY;
    m1_buf_puts(b, "{\"rows\": [");
    for (size_t i = 0; i < n; ++i) {
        const float *pa = which_a == 0 ? rows[i].golden : which_a == 1 ? rows[i].cand : rows[i].packed;
        const float *pb = which_b == 0 ? rows[i].golden : which_b == 1 ? rows[i].cand : rows[i].packed;
        m1_logit_metrics m;
        m1_logit_compare(pa, pb, vocab, &m);
        bool valid = !m.nonfinite_a && !m.nonfinite_b;
        bool ident = m1_logit_rows_identical(pa, pb, vocab);
        m1_buf_puts(b, i ? ",\n  {\"name\": " : "\n  {\"name\": ");
        jstr(b, rows[i].gold->name);
        m1_buf_printf(b, ", \"eval_position\": %zu, \"valid\": ", rows[i].gold->eval_position);
        jbool(b, valid);
        m1_buf_puts(b, ", \"bit_identical\": ");
        jbool(b, ident);
        m1_buf_puts(b, ", ");
        metrics_json(b, &m);
        m1_buf_putc(b, '}');
        s->rows++;
        s->bit_identical += ident;
        if (!valid) { s->invalid++; continue; }
        s->argmax_ok += m.argmax_match;
        if (m.max_abs > s->max_abs) s->max_abs = m.max_abs;
        if (m.rel_l2 > s->max_rel_l2) s->max_rel_l2 = m.rel_l2;
        if (m.kl_ref_cand > s->max_kl) s->max_kl = m.kl_ref_cand;
        s->mean_kl += m.kl_ref_cand;
        if (m.top_overlap[1] < s->min_top5) s->min_top5 = m.top_overlap[1];
        if (m.top_overlap[0] < s->min_top1) s->min_top1 = m.top_overlap[0];
    }
    size_t ok = s->rows - s->invalid;
    if (ok) s->mean_kl /= (double)ok; else s->mean_kl = NAN;
    m1_buf_puts(b, "\n ], \"summary\": {");
    m1_buf_printf(b, "\"rows\": %zu, \"invalid_rows\": %zu, \"argmax_matches\": %zu, \"bit_identical_rows\": %zu",
                  s->rows, s->invalid, s->argmax_ok, s->bit_identical);
    m1_buf_puts(b, ", \"max_abs\": "); jnum(b, ok ? s->max_abs : NAN);
    m1_buf_puts(b, ", \"max_rel_l2\": "); jnum(b, ok ? s->max_rel_l2 : NAN);
    m1_buf_puts(b, ", \"max_kl_reference_to_candidate\": "); jnum(b, ok ? s->max_kl : NAN);
    m1_buf_puts(b, ", \"mean_kl_reference_to_candidate\": "); jnum(b, s->mean_kl);
    m1_buf_puts(b, ", \"min_top1_overlap\": "); jnum(b, ok ? s->min_top1 : NAN);
    m1_buf_puts(b, ", \"min_top5_overlap\": "); jnum(b, ok ? s->min_top5 : NAN);
    m1_buf_puts(b, "}}");
    return b->oom ? M1_ENOMEM : 0;
}

static bool in_filter(const char *only, const char *name) {
    if (!only) return true;
    size_t nl = strlen(name);
    for (const char *p = only; *p;) {
        const char *e = strchr(p, ',');
        size_t l = e ? (size_t)(e - p) : strlen(p);
        if (l == nl && !memcmp(p, name, l)) return true;
        if (!e) break;
        p = e + 1;
    }
    return false;
}

static int load_rows_for(const m1_logit_set *set, const char *what, row *rows, size_t n, size_t vocab, float **dst_of_row,
                         char *err, size_t es) {
    for (size_t i = 0; i < n; ++i) {
        const m1_logit_case *c = m1_logit_set_find(set, rows[i].gold->name);
        if (!c) return m1_err(err, es, M1_EDATA, "%s logit set has no row for prompt '%s'", what, rows[i].gold->name);
        if (c->vocab != vocab || c->eval_position != rows[i].gold->eval_position ||
            c->prefix_token_count != rows[i].gold->prefix_token_count)
            return m1_err(err, es, M1_EDATA, "%s row '%s' disagrees with the golden row (vocab/eval_position/prefix_token_count)", what, c->name);
        dst_of_row[i] = malloc(vocab * sizeof(float));
        if (!dst_of_row[i]) return M1_ENOMEM;
        m1_logit_row_f32(set, c, dst_of_row[i]);
    }
    return 0;
}

static void gate(m1_buf *b, size_t *count, size_t *fails, const char *name, double limit, double observed, bool pass) {
    m1_buf_puts(b, *count ? ", {\"name\": " : "{\"name\": ");
    jstr(b, name);
    m1_buf_puts(b, ", \"limit\": "); jnum(b, limit);
    m1_buf_puts(b, ", \"observed\": "); jnum(b, observed);
    m1_buf_puts(b, ", \"pass\": "); jbool(b, pass);
    m1_buf_putc(b, '}');
    ++*count;
    if (!pass) ++*fails;
}

int m1_golden_run(const m1_golden_args *a, m1_buf *out, int *status, char *err, size_t es) {
    int rc = 0;
    m1_logit_set *gold = NULL, *candset = NULL, *packset = NULL;
    row *rows = NULL;
    size_t n = 0, vocab = 0;
    m1_engine *eng = NULL;
    char engine_err[512] = "";
    bool engine_unavailable = false;
    m1_buf rep;
    m1_buf_init(&rep);
    *status = M1_GOLD_NO_CANDIDATE;

    if ((rc = m1_logit_set_load(a->golden_dir, true, true, &gold, err, es))) goto done;
    if (gold->prompt_lock_sha256[0] && strcmp(gold->prompt_lock_sha256, a->ps->lock_file_sha256)) {
        rc = m1_err(err, es, M1_EDATA, "golden index provenance.prompt_lock_sha256 (%s) != sha256 of the prompt lock (%s)",
                    gold->prompt_lock_sha256, a->ps->lock_file_sha256);
        goto done;
    }
    rows = calloc(gold->n ? gold->n : 1, sizeof *rows);
    if (!rows) { rc = M1_ENOMEM; goto done; }
    for (size_t i = 0; i < gold->n; ++i) {
        const m1_logit_case *c = &gold->cases[i];
        if (!in_filter(a->only, c->name)) continue;
        const m1_prompt *p = NULL;
        for (size_t k = 0; k < a->ps->n; ++k) if (!strcmp(a->ps->p[k].name, c->name)) p = &a->ps->p[k];
        if (!p) { rc = m1_err(err, es, M1_EDATA, "golden row '%s' has no matching prompt", c->name); goto done; }
        if (!p->n_eval || c->eval_position != p->eval_pos[0]) {
            rc = m1_err(err, es, M1_EDATA, "golden row '%s' eval_position %zu is not the C tokenizer's first eval position (%zu)",
                        c->name, c->eval_position, p->n_eval ? p->eval_pos[0] : (size_t)0);
            goto done;
        }
        if (c->prefix_token_count > p->ids.n) {
            rc = m1_err(err, es, M1_EDATA, "golden row '%s' prefix_token_count %zu exceeds the prompt's %zu tokens", c->name, c->prefix_token_count, p->ids.n);
            goto done;
        }
        if (!vocab) vocab = c->vocab;
        if (c->vocab != vocab || vocab != m1_tok_vocab_size(a->tok)) {
            rc = m1_err(err, es, M1_EDATA, "golden row '%s' vocab %zu != tokenizer vocab %u", c->name, c->vocab, m1_tok_vocab_size(a->tok));
            goto done;
        }
        rows[n].gold = c;
        rows[n].prompt = p;
        ++n;
    }
    if (!n) { rc = m1_err(err, es, M1_EDATA, "no golden rows selected"); goto done; }
    for (size_t i = 0; i < n; ++i) {
        rows[i].golden = malloc(vocab * sizeof(float));
        if (!rows[i].golden) { rc = M1_ENOMEM; goto done; }
        m1_logit_row_f32(gold, rows[i].gold, rows[i].golden);
    }

    const char *source = "none";
    if (a->candidate_dir && a->use_engine) { rc = m1_err(err, es, M1_EINVAL, "choose either --candidate-logits or --engine"); goto done; }
    if (a->candidate_dir) {
        source = "candidate-logits";
        if ((rc = m1_logit_set_load(a->candidate_dir, true, false, &candset, err, es))) goto done;
        if (candset->prompt_lock_sha256[0] && strcmp(candset->prompt_lock_sha256, a->ps->lock_file_sha256)) {
            rc = m1_err(err, es, M1_EDATA, "candidate provenance.prompt_lock_sha256 does not match the prompt lock");
            goto done;
        }
        float **dst = calloc(n, sizeof *dst);
        if (!dst) { rc = M1_ENOMEM; goto done; }
        rc = load_rows_for(candset, "candidate", rows, n, vocab, dst, err, es);
        for (size_t i = 0; i < n; ++i) rows[i].cand = dst[i];
        free(dst);
        if (rc) goto done;
    } else if (a->use_engine) {
        source = "engine";
        rc = m1_engine_open(a->engine_opts, &eng, engine_err, sizeof engine_err);
        if (rc == M1_EUNSUPPORTED) { engine_unavailable = true; rc = 0; }
        else if (rc) { rc = m1_err(err, es, rc, "engine open failed: %s", engine_err); goto done; }
        else {
            for (size_t i = 0; i < n; ++i) {
                rows[i].cand = malloc(vocab * sizeof(float));
                if (!rows[i].cand) { rc = M1_ENOMEM; goto done; }
                for (size_t k = 0; k < vocab; ++k) rows[i].cand[k] = NAN;   /* an engine that writes nothing is caught as non-finite */
                const m1_prompt *p = rows[i].prompt;
                rc = m1_engine_last_logits(eng, p->ids.v, rows[i].gold->prefix_token_count, rows[i].cand, vocab, engine_err, sizeof engine_err);
                if (rc) { rc = m1_err(err, es, rc, "engine forward failed on '%s': %s", p->name, engine_err); goto done; }
            }
            if (a->dump_dir) {
                m1_logit_case *cs = calloc(n, sizeof *cs);
                const float **rp = calloc(n, sizeof *rp);
                if (!cs || !rp) { free(cs); free(rp); rc = M1_ENOMEM; goto done; }
                for (size_t i = 0; i < n; ++i) { cs[i] = *rows[i].gold; rp[i] = rows[i].cand; }
                rc = m1_logit_write_f32(a->dump_dir, cs, n, rp, m1_engine_name(eng), a->ps->lock_file_sha256, err, es);
                free(cs); free(rp);
                if (rc) goto done;
            }
        }
    }
    if (a->packed_dir) {
        if ((rc = m1_logit_set_load(a->packed_dir, true, false, &packset, err, es))) goto done;
        float **dst = calloc(n, sizeof *dst);
        if (!dst) { rc = M1_ENOMEM; goto done; }
        rc = load_rows_for(packset, "packed", rows, n, vocab, dst, err, es);
        for (size_t i = 0; i < n; ++i) rows[i].packed = dst[i];
        free(dst);
        if (rc) goto done;
    }
    bool have_cand = rows[0].cand != NULL;
    if (have_cand && !a->allow_identical)
        for (size_t i = 0; i < n; ++i)
            if (m1_logit_rows_identical(rows[i].cand, rows[i].golden, vocab)) {
                rc = m1_err(err, es, M1_EDATA, "candidate row '%s' is bit-identical to the golden BF16 row; refusing to treat expected logits as engine output", rows[i].gold->name);
                goto done;
            }

    /* ---- report ---------------------------------------------------------------------------------------------- */
    m1_buf *b = &rep;
    m1_buf_puts(b, "{\n\"tool\": \"m1moe golden\",\n\"tokenizer\": {\"vocab_sha256\": ");
    jstr(b, m1_tok_vocab_sha256(a->tok));
    m1_buf_printf(b, ", \"vocab_size\": %u, \"base_size\": %u, \"matches_lock\": ", m1_tok_vocab_size(a->tok), m1_tok_base_size(a->tok));
    jbool(b, !strcmp(a->ps->lock_vocab_sha256, m1_tok_vocab_sha256(a->tok)) && a->ps->lock_vocab_size == m1_tok_vocab_size(a->tok) &&
                 a->ps->lock_base_size == m1_tok_base_size(a->tok));
    m1_buf_puts(b, "},\n\"prompts\": {\"count\": ");
    m1_buf_printf(b, "%zu, \"all_match_locks\": ", a->ps->n);
    jbool(b, m1_promptset_ok(a->ps, a->tok));
    m1_buf_puts(b, ", \"input\": \"raw chat messages/tools tokenized by the C encoder; locked ids only compared\", \"lock_file_sha256\": ");
    jstr(b, a->ps->lock_file_sha256);
    m1_buf_puts(b, "},\n\"golden\": {\"dir\": ");
    jstr(b, gold->dir);
    m1_buf_puts(b, ", \"pack_id\": "); jstr(b, gold->pack_id);
    m1_buf_printf(b, ", \"rows\": %zu, \"rows_selected\": %zu, \"vocab\": %zu, \"payload_sha256\": ", gold->n, n, vocab);
    jstr(b, gold->payload_sha256);
    m1_buf_puts(b, ", \"row_digests_verified\": true, \"prompt_lock_provenance_matches\": ");
    jbool(b, gold->prompt_lock_sha256[0] != 0);
    m1_buf_puts(b, ", \"first_eval_positions_match_c_tokenizer\": true, \"role\": \"expected output from the BF16 source model; read, not executed\"},\n");
    m1_buf_puts(b, "\"mem_budget\": ");
    m1_buf_puts(b, a->mem_budget_json ? a->mem_budget_json : "null");
    m1_buf_puts(b, ",\n\"forward\": {\"candidate_source\": ");
    jstr(b, source);
    m1_buf_puts(b, ", \"forward_executed_in_process\": ");
    jbool(b, eng != NULL);
    m1_buf_puts(b, ", \"engine\": ");
    if (eng) jstr(b, m1_engine_name(eng)); else m1_buf_puts(b, "null");
    m1_buf_puts(b, ", \"status\": ");
    jstr(b, have_cand ? "candidate rows compared" : engine_unavailable ? "model forward unavailable in this build" : "no candidate supplied");
    if (engine_unavailable) { m1_buf_puts(b, ", \"detail\": "); jstr(b, engine_err); }
    if (a->candidate_dir) {
        m1_buf_puts(b, ", \"candidate_pack_id\": "); jstr(b, candset->pack_id);
        m1_buf_puts(b, ", \"candidate_payload_sha256\": "); jstr(b, candset->payload_sha256);
        m1_buf_puts(b, ", \"note\": \"rows were produced outside this process; this tool cannot attest an engine ran\"");
    }
    m1_buf_puts(b, "},\n\"comparisons\": {");

    summary s_total = {0}, s_arith = {0}, s_quant = {0};
    bool first = true;
    if (have_cand) {
        m1_buf_puts(b, "\"candidate_vs_golden_bf16\": {\"meaning\": \"total: arithmetic + quantization + BF16 source drift\", \"data\": ");
        if ((rc = compare_all(b, rows, n, vocab, 1, 0, &s_total))) goto done;
        m1_buf_putc(b, '}');
        first = false;
    }
    if (have_cand && a->packed_dir) {
        m1_buf_puts(b, ",\n\"candidate_vs_packed_cpu_fp32\": {\"meaning\": \"arithmetic only: same quantized weights, candidate arithmetic vs independent CPU FP32\", \"data\": ");
        if ((rc = compare_all(b, rows, n, vocab, 1, 2, &s_arith))) goto done;
        m1_buf_putc(b, '}');
    }
    if (a->packed_dir) {
        m1_buf_puts(b, first ? "" : ",\n");
        m1_buf_puts(b, "\"packed_cpu_fp32_vs_golden_bf16\": {\"meaning\": \"quantization + BF16 source drift of the packed weights, no GPU involved\", \"data\": ");
        if ((rc = compare_all(b, rows, n, vocab, 2, 0, &s_quant))) goto done;
        m1_buf_putc(b, '}');
    }
    m1_buf_puts(b, "},\n\"gates\": [");
    size_t gates = 0, fails = 0;
    bool any_gate = !isnan(a->max_kl) || !isnan(a->max_rel_l2) || !isnan(a->max_abs) || a->require_argmax ||
                    !isnan(a->arith_max_kl) || !isnan(a->arith_max_rel_l2);
    if (have_cand) {
        bool tv = s_total.invalid == 0;
        if (!isnan(a->max_kl)) gate(b, &gates, &fails, "max_kl_vs_golden", a->max_kl, tv ? s_total.max_kl : NAN, tv && s_total.max_kl <= a->max_kl);
        if (!isnan(a->max_rel_l2)) gate(b, &gates, &fails, "max_rel_l2_vs_golden", a->max_rel_l2, tv ? s_total.max_rel_l2 : NAN, tv && s_total.max_rel_l2 <= a->max_rel_l2);
        if (!isnan(a->max_abs)) gate(b, &gates, &fails, "max_abs_vs_golden", a->max_abs, tv ? s_total.max_abs : NAN, tv && s_total.max_abs <= a->max_abs);
        if (a->require_argmax) gate(b, &gates, &fails, "argmax_matches_all_rows", (double)n, (double)s_total.argmax_ok, s_total.argmax_ok == n);
        if (!isnan(a->arith_max_kl) || !isnan(a->arith_max_rel_l2)) {
            bool av = a->packed_dir && s_arith.invalid == 0;
            if (!isnan(a->arith_max_kl)) gate(b, &gates, &fails, "max_kl_vs_packed", a->arith_max_kl, av ? s_arith.max_kl : NAN, av && s_arith.max_kl <= a->arith_max_kl);
            if (!isnan(a->arith_max_rel_l2)) gate(b, &gates, &fails, "max_rel_l2_vs_packed", a->arith_max_rel_l2, av ? s_arith.max_rel_l2 : NAN, av && s_arith.max_rel_l2 <= a->arith_max_rel_l2);
        }
    } else if (any_gate) {
        gate(b, &gates, &fails, "candidate_available", 1, 0, false);
    }
    m1_buf_puts(b, "],\n\"verdict\": ");
    if (!have_cand) { jstr(b, "not_run: no candidate logits (model forward unavailable)"); *status = M1_GOLD_NO_CANDIDATE; }
    else if (fails) { jstr(b, "fail"); *status = M1_GOLD_GATE_FAIL; }
    else if (any_gate) { jstr(b, "pass"); *status = M1_GOLD_PASS; }
    else { jstr(b, "measured (no gates requested)"); *status = M1_GOLD_PASS; }
    m1_buf_puts(b, "\n}\n");
    if (b->oom) { rc = M1_ENOMEM; goto done; }
    rc = m1_buf_put(out, b->p, b->len);
done:
    if (rows) for (size_t i = 0; i < gold->n; ++i) { free(rows[i].golden); free(rows[i].cand); free(rows[i].packed); }
    free(rows);
    m1_buf_free(&rep);
    if (eng) m1_engine_close(eng);
    m1_logit_set_free(gold);
    m1_logit_set_free(candset);
    m1_logit_set_free(packset);
    return rc;
}
