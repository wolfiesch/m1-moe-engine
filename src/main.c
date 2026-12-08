/* m1moe: standalone command-line front end for the C tokenizer, chat serializer, prompt locks, golden-logit runner
 * and the --mem-budget slab planner.
 *
 *   m1moe tokenize|decode|chat|parse-response [...]     single inputs
 *   m1moe tokenize-batch|decode-batch|chat-batch|parse-batch   JSONL on stdin -> JSONL on stdout (differential tests)
 *   m1moe prompts [--dump-ids DIR]                       tokenize the 20 raw prompts, compare with the locks
 *   m1moe golden  [...]                                  full-vocabulary candidate-vs-BF16 comparison
 *   m1moe budget  --mem-budget SIZE [...]                runtime slab plan (src/cache/budget.c, not a copy)
 *
 * Exit status: 0 success, 1 failure / mismatch, 2 usage, 3 no model forward available (nothing was compared),
 * 4 numeric gate failed (a candidate was compared and missed a requested threshold). */
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "cache/internal.h"
#include "tok/bpe.h"
#include "tok/chat.h"
#include "tok/goldrun.h"
#include "tok/json.h"
#include "tok/prompts.h"
#include "tok/sha256.h"

enum { EXIT_FAIL = 1, EXIT_USAGE = 2, EXIT_NOFORWARD = 3, EXIT_GATE = 4 };
#define DEFAULT_EXPERT_STRIDE 1769472ull   /* 108 * 16384: one packed expert in a layer file */

/* ---- argument helpers ---------------------------------------------------------------------------------------- */

static int usage_err(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static int usage_err(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("m1moe: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputs("\n(run 'm1moe help' for usage)\n", stderr);
    va_end(ap);
    return EXIT_USAGE;
}

/* "--name value" or "--name=value" */
static const char *take(const char *arg, const char *name, int argc, char **argv, int *i, bool *bad) {
    size_t n = strlen(name);
    if (strncmp(arg, name, n)) return NULL;
    if (arg[n] == '=') return arg + n + 1;
    if (arg[n]) return NULL;
    if (*i + 1 >= argc) { *bad = true; return NULL; }
    return argv[++*i];
}
#define TAKE(name) ((v = take(argv[i], name, argc, argv, &i, &bad)) != NULL)

static int read_stream(FILE *f, char **data, size_t *len) {
    size_t cap = 1 << 16, n = 0;
    char *p = malloc(cap);
    if (!p) return M1_ENOMEM;
    for (;;) {
        size_t got = fread(p + n, 1, cap - n - 1, f);
        n += got;
        if (n + 1 < cap) { if (feof(f) || ferror(f)) break; else continue; }
        cap *= 2;
        char *q = realloc(p, cap);
        if (!q) { free(p); return M1_ENOMEM; }
        p = q;
    }
    p[n] = 0;
    *data = p; *len = n;
    return ferror(f) ? M1_EIO : 0;
}

static int read_path_or_stdin(const char *path, char **data, size_t *len, char *err, size_t es) {
    if (path && strcmp(path, "-")) return m1_read_file(path, data, len, err, es);
    int rc = read_stream(stdin, data, len);
    return rc ? m1_err(err, es, rc, "reading stdin failed") : 0;
}

typedef struct { const char *root, *tok_dir, *inputs, *locked, *lock, *pj, *golden; } cfg;
static char path_buf[7][4096];

static bool common_opt(cfg *c, int argc, char **argv, int *i, bool *bad) {
    const char *v;
    char **arg = argv;
    if ((v = take(arg[*i], "--root", argc, argv, i, bad))) c->root = v;
    else if ((v = take(arg[*i], "--tokenizer", argc, argv, i, bad))) c->tok_dir = v;
    else if ((v = take(arg[*i], "--prompt-inputs", argc, argv, i, bad))) c->inputs = v;
    else if ((v = take(arg[*i], "--locked-tokens", argc, argv, i, bad))) c->locked = v;
    else if ((v = take(arg[*i], "--lock", argc, argv, i, bad))) c->lock = v;
    else if ((v = take(arg[*i], "--prompts-json", argc, argv, i, bad))) c->pj = v;
    else if ((v = take(arg[*i], "--golden", argc, argv, i, bad))) c->golden = v;
    else return false;
    return true;
}
static void cfg_defaults(cfg *c) {
    const char *r = c->root ? c->root : ".";
    struct { const char **slot; const char *rel; } d[] = {
        {&c->tok_dir, "phase2/fixtures/common/tokenizer"},
        {&c->inputs, "phase2/tests/tok/data/prompts_in.json"},
        {&c->locked, "phase2/fixtures/common/prompt_tokens.json"},
        {&c->lock, "phase1/reference/prompts_v1.lock.json"},
        {&c->pj, "phase2/fixtures/common/prompts.json"},
        {&c->golden, "phase2/oracle/results/logits"},
    };
    for (int k = 0; k < 6; ++k)
        if (!*d[k].slot) { snprintf(path_buf[k], sizeof path_buf[k], "%s/%s", r, d[k].rel); *d[k].slot = path_buf[k]; }
}

static int fail(const char *what, const char *err) {
    fprintf(stderr, "m1moe: %s: %s\n", what, err);
    return EXIT_FAIL;
}

static void put_ids(m1_buf *b, const int32_t *v, size_t n) {
    m1_buf_putc(b, '[');
    for (size_t i = 0; i < n; ++i) m1_buf_printf(b, i ? ",%d" : "%d", v[i]);
    m1_buf_putc(b, ']');
}

static int flush_buf(m1_buf *b, FILE *f) {
    if (b->oom) return M1_ENOMEM;
    if (b->len && fwrite(b->p, 1, b->len, f) != b->len) return M1_EIO;
    b->len = 0;
    return 0;
}

static int parse_ids_arg(const char *text, m1_ids *ids) {
    /* "1,2,3" or a JSON array "[1, 2, 3]" */
    const char *p = text;
    while (*p) {
        while (*p == ' ' || *p == ',' || *p == '[' || *p == ']' || *p == '\n' || *p == '\t') ++p;
        if (!*p) break;
        char *end;
        long long x = strtoll(p, &end, 10);
        if (end == p || x < 0 || x > INT32_MAX) return EINVAL;
        if (m1_ids_push(ids, (int32_t)x)) return M1_ENOMEM;
        p = end;
    }
    return 0;
}

/* ---- tokenize / decode --------------------------------------------------------------------------------------- */

static int cmd_tokenize(int argc, char **argv) {
    cfg c = {0};
    const char *text = NULL, *file = NULL, *v;
    bool special = false, bad = false;
    for (int i = 2; i < argc; ++i) {
        if (TAKE("--text")) text = v;
        else if (TAKE("--file")) file = v;
        else if (!strcmp(argv[i], "--special")) special = true;
        else if (!common_opt(&c, argc, argv, &i, &bad)) return usage_err("tokenize: unknown option %s", argv[i]);
        if (bad) return usage_err("tokenize: missing value for %s", argv[argc - 1]);
    }
    cfg_defaults(&c);
    char err[512], *data = NULL;
    size_t len = 0;
    if (text) { data = strdup(text); len = strlen(text); }
    else if (read_path_or_stdin(file, &data, &len, err, sizeof err)) return fail("tokenize", err);
    m1_tok *tok;
    if (m1_tok_load(c.tok_dir, &tok, err, sizeof err)) { free(data); return fail("tokenizer", err); }
    m1_ids ids = {0};
    int rc = m1_tok_encode(tok, data, len, special, &ids, err, sizeof err);
    free(data);
    if (rc) { m1_tok_free(tok); return fail("encode", err); }
    m1_buf b;
    m1_buf_init(&b);
    m1_buf_puts(&b, "{\"ids\": ");
    put_ids(&b, ids.v, ids.n);
    m1_buf_printf(&b, ", \"n\": %zu}\n", ids.n);
    rc = flush_buf(&b, stdout);
    m1_buf_free(&b); m1_ids_free(&ids); m1_tok_free(tok);
    return rc ? EXIT_FAIL : 0;
}

static int cmd_decode(int argc, char **argv) {
    cfg c = {0};
    const char *ids_arg = NULL, *file = NULL, *v;
    bool bad = false, raw_bytes = false;
    for (int i = 2; i < argc; ++i) {
        if (TAKE("--ids")) ids_arg = v;
        else if (TAKE("--file")) file = v;
        else if (!strcmp(argv[i], "--bytes")) raw_bytes = true;
        else if (!common_opt(&c, argc, argv, &i, &bad)) return usage_err("decode: unknown option %s", argv[i]);
        if (bad) return usage_err("decode: missing option value");
    }
    cfg_defaults(&c);
    char err[512], *data = NULL;
    size_t len = 0;
    if (ids_arg) { data = strdup(ids_arg); }
    else if (read_path_or_stdin(file, &data, &len, err, sizeof err)) return fail("decode", err);
    m1_ids ids = {0};
    if (parse_ids_arg(data, &ids)) { free(data); m1_ids_free(&ids); return usage_err("decode: ids must be non-negative integers"); }
    free(data);
    m1_tok *tok;
    if (m1_tok_load(c.tok_dir, &tok, err, sizeof err)) { m1_ids_free(&ids); return fail("tokenizer", err); }
    m1_buf out;
    m1_buf_init(&out);
    int rc = raw_bytes ? m1_tok_decode_bytes(tok, ids.v, ids.n, &out) : m1_tok_decode(tok, ids.v, ids.n, &out);
    if (rc) fail("decode", "id outside the vocabulary");
    else if (fwrite(out.p, 1, out.len, stdout) != out.len) rc = M1_EIO;
    m1_buf_free(&out); m1_ids_free(&ids); m1_tok_free(tok);
    return rc ? EXIT_FAIL : 0;
}

/* ---- JSONL batch commands ------------------------------------------------------------------------------------ */

typedef int (*line_fn)(const m1_tok *tok, m1_arena *a, const jv *req, m1_buf *out);

static int run_batch(const char *name, int argc, char **argv, line_fn fn) {
    cfg c = {0};
    bool bad = false;
    for (int i = 2; i < argc; ++i)
        if (!common_opt(&c, argc, argv, &i, &bad) || bad) return usage_err("%s: unknown option or missing value: %s", name, argv[i]);
    cfg_defaults(&c);
    char err[512], *data;
    size_t len;
    if (read_stream(stdin, &data, &len)) return fail(name, "reading stdin failed");
    m1_tok *tok;
    if (m1_tok_load(c.tok_dir, &tok, err, sizeof err)) { free(data); return fail("tokenizer", err); }
    m1_buf out;
    m1_buf_init(&out);
    int rc = 0;
    for (size_t pos = 0; pos < len && !rc;) {
        char *nl = memchr(data + pos, '\n', len - pos);
        size_t end = nl ? (size_t)(nl - data) : len;
        if (end > pos) {
            m1_arena *a = m1_arena_new();
            char msg[256];
            jv *req = a ? jv_parse(a, data + pos, end - pos, msg, sizeof msg) : NULL;
            if (!a) rc = M1_ENOMEM;
            else if (!req) {
                m1_buf_puts(&out, "{\"error\": ");
                jv_dump_string(&out, msg, strlen(msg));
                m1_buf_puts(&out, "}");
            } else rc = fn(tok, a, req, &out);
            m1_buf_putc(&out, '\n');
            if (a) m1_arena_free(a);
            if (!rc && out.len > (1u << 20)) rc = flush_buf(&out, stdout);
        }
        pos = end + 1;
    }
    if (!rc) rc = flush_buf(&out, stdout);
    free(data); m1_buf_free(&out); m1_tok_free(tok);
    return rc ? fail(name, "out of memory or I/O error") : 0;
}

static void put_error(m1_buf *out, const char *msg) {
    m1_buf_puts(out, "{\"error\": ");
    jv_dump_string(out, msg, strlen(msg));
    m1_buf_putc(out, '}');
}

static int req_ids(const jv *req, m1_ids *ids) {
    const jv *arr = jv_get(req, "ids");
    if (!arr || arr->type != JV_ARRAY) return EINVAL;
    for (size_t i = 0; i < arr->n; ++i) {
        if (arr->items[i]->type != JV_INT) return EINVAL;
        long long x = strtoll(arr->items[i]->s, NULL, 10);
        if (x < INT32_MIN || x > INT32_MAX) return EINVAL;
        if (m1_ids_push(ids, (int32_t)x)) return M1_ENOMEM;
    }
    return 0;
}

static int fn_tokenize(const m1_tok *tok, m1_arena *a, const jv *req, m1_buf *out) {
    (void)a;
    const jv *text = jv_get(req, "text"), *sp = jv_get(req, "special");
    if (!text || text->type != JV_STRING) { put_error(out, "request needs a string 'text'"); return 0; }
    m1_ids ids = {0};
    char err[256];
    int rc = m1_tok_encode(tok, text->s, text->len, sp && sp->type == JV_BOOL && sp->b, &ids, err, sizeof err);
    if (rc == M1_ENOMEM) { m1_ids_free(&ids); return rc; }
    if (rc) put_error(out, err);
    else { m1_buf_puts(out, "{\"ids\": "); put_ids(out, ids.v, ids.n); m1_buf_putc(out, '}'); }
    m1_ids_free(&ids);
    return 0;
}

static int fn_decode(const m1_tok *tok, m1_arena *a, const jv *req, m1_buf *out) {
    (void)a;
    m1_ids ids = {0};
    int rc = req_ids(req, &ids);
    if (rc == M1_ENOMEM) return rc;
    if (rc) { put_error(out, "request needs an integer array 'ids'"); m1_ids_free(&ids); return 0; }
    m1_buf raw, txt;
    m1_buf_init(&raw);
    m1_buf_init(&txt);
    rc = m1_tok_decode_bytes(tok, ids.v, ids.n, &raw);
    if (!rc) rc = m1_tok_decode(tok, ids.v, ids.n, &txt);
    if (rc == M1_EDATA) put_error(out, "id outside the vocabulary");
    else if (!rc) {
        m1_buf_puts(out, "{\"text\": ");
        jv_dump_string(out, txt.p ? txt.p : "", txt.len);
        m1_buf_puts(out, ", \"bytes_hex\": \"");
        for (size_t i = 0; i < raw.len; ++i) m1_buf_printf(out, "%02x", (unsigned char)raw.p[i]);
        m1_buf_puts(out, "\"}");
    }
    m1_buf_free(&raw); m1_buf_free(&txt); m1_ids_free(&ids);
    return rc == M1_ENOMEM ? rc : 0;
}

/* -1 = null/absent, 0/1 = bool, 2 = any other JSON type (chat.c rejects it, as the Python encoder's isinstance check does) */
static int opt_tristate(const jv *v) { return !v || v->type == JV_NULL ? -1 : v->type == JV_BOOL ? v->b : 2; }

static int fn_chat(const m1_tok *tok, m1_arena *a, const jv *req, m1_buf *out) {
    const jv *messages = jv_get(req, "messages"), *tools = jv_get(req, "tools"), *eff = jv_get(req, "reasoning_effort");
    const jv *gen = jv_get(req, "add_generation_prompt");
    if (eff && eff->type != JV_NULL && eff->type != JV_STRING) { put_error(out, "unsupported reasoning_effort value: not a string"); return 0; }
    m1_chat_opts o = {opt_tristate(jv_get(req, "enable_thinking")), eff && eff->type == JV_STRING ? eff->s : NULL,
                      opt_tristate(jv_get(req, "preserve_thinking")), gen && gen->type == JV_BOOL && gen->b};
    char err[512];
    m1_segs segs = {0};
    m1_ids ids = {0};
    uint8_t *tr = NULL;
    m1_buf text;
    m1_buf_init(&text);
    int rc = m1_chat_encode(a, messages, tools && tools->type != JV_NULL ? tools : NULL, &o, &segs, err, sizeof err);
    if (!rc) rc = m1_chat_render_string(&segs, &text);
    if (!rc) rc = m1_chat_to_tokens(tok, &segs, &ids, &tr, err, sizeof err);
    if (rc == M1_ENOMEM) goto done;
    if (rc) { put_error(out, err); rc = 0; goto done; }
    m1_buf_puts(out, "{\"text\": ");
    jv_dump_string(out, text.p ? text.p : "", text.len);
    m1_buf_puts(out, ", \"ids\": ");
    put_ids(out, ids.v, ids.n);
    m1_buf_puts(out, ", \"trainable\": \"");
    for (size_t i = 0; i < ids.n; ++i) m1_buf_putc(out, tr[i] ? '1' : '0');
    m1_buf_puts(out, "\"}");
done:
    m1_segs_free(&segs); m1_ids_free(&ids); free(tr); m1_buf_free(&text);
    return rc;
}

static int fn_parse(const m1_tok *tok, m1_arena *a, const jv *req, m1_buf *out) {
    (void)a;
    m1_ids ids = {0};
    char err[512];
    int rc;
    const jv *text = jv_get(req, "text");
    if (text && text->type == JV_STRING) rc = m1_tok_encode(tok, text->s, text->len, true, &ids, err, sizeof err);
    else if ((rc = req_ids(req, &ids)) == EINVAL) { put_error(out, "request needs 'ids' or 'text'"); m1_ids_free(&ids); return 0; }
    else if (rc) { m1_ids_free(&ids); return rc; }
    m1_buf res;
    m1_buf_init(&res);
    if (!rc) rc = m1_parse_assistant_ids(tok, ids.v, ids.n, &res, err, sizeof err);
    if (rc == M1_ENOMEM) { m1_buf_free(&res); m1_ids_free(&ids); return rc; }
    if (rc) put_error(out, err);
    else { m1_buf_puts(out, "{\"result\": "); m1_buf_put(out, res.p, res.len); m1_buf_putc(out, '}'); }
    m1_buf_free(&res); m1_ids_free(&ids);
    return 0;
}

static int cmd_chat(int argc, char **argv) {
    cfg c = {0};
    const char *messages = NULL, *tools = NULL, *effort = NULL, *v, *format = "render";
    int thinking = -1, preserve = -1;
    bool bad = false, gen = false;
    for (int i = 2; i < argc; ++i) {
        if (TAKE("--messages")) messages = v;
        else if (TAKE("--tools")) tools = v;
        else if (TAKE("--effort")) effort = v;
        else if (TAKE("--format")) format = v;
        else if (TAKE("--thinking")) thinking = atoi(v);
        else if (TAKE("--preserve-thinking")) preserve = atoi(v);
        else if (!strcmp(argv[i], "--gen-prompt")) gen = true;
        else if (!common_opt(&c, argc, argv, &i, &bad)) return usage_err("chat: unknown option %s", argv[i]);
        if (bad) return usage_err("chat: missing option value");
    }
    if (strcmp(format, "render") && strcmp(format, "json")) return usage_err("chat: --format is render or json");
    cfg_defaults(&c);
    char err[512], *mt = NULL, *tt = NULL;
    size_t ml, tl;
    if (read_path_or_stdin(messages, &mt, &ml, err, sizeof err)) return fail("chat", err);
    m1_arena *a = m1_arena_new();
    jv *mj = jv_parse(a, mt, ml, err, sizeof err), *tj = NULL;
    free(mt);
    if (!mj) { m1_arena_free(a); return fail("messages", err); }
    if (tools) {
        if (m1_read_file(tools, &tt, &tl, err, sizeof err)) { m1_arena_free(a); return fail("tools", err); }
        tj = jv_parse(a, tt, tl, err, sizeof err);
        free(tt);
        if (!tj) { m1_arena_free(a); return fail("tools", err); }
    }
    m1_chat_opts o = {thinking, effort, preserve, gen};
    m1_segs segs = {0};
    m1_buf text;
    m1_buf_init(&text);
    int rc = m1_chat_encode(a, mj, tj, &o, &segs, err, sizeof err);
    if (!rc) rc = m1_chat_render_string(&segs, &text);
    if (rc) { m1_arena_free(a); m1_buf_free(&text); return fail("chat", err); }
    if (!strcmp(format, "render")) { fwrite(text.p, 1, text.len, stdout); }
    else {
        m1_tok *tok;
        m1_ids ids = {0};
        uint8_t *tr = NULL;
        if (m1_tok_load(c.tok_dir, &tok, err, sizeof err)) { m1_arena_free(a); return fail("tokenizer", err); }
        rc = m1_chat_to_tokens(tok, &segs, &ids, &tr, err, sizeof err);
        if (rc) fail("chat", err);
        else {
            m1_buf b;
            m1_buf_init(&b);
            m1_buf_puts(&b, "{\"text\": ");
            jv_dump_string(&b, text.p, text.len);
            m1_buf_puts(&b, ", \"ids\": ");
            put_ids(&b, ids.v, ids.n);
            m1_buf_puts(&b, ", \"trainable\": \"");
            for (size_t i = 0; i < ids.n; ++i) m1_buf_putc(&b, tr[i] ? '1' : '0');
            m1_buf_puts(&b, "\"}\n");
            rc = flush_buf(&b, stdout);
            m1_buf_free(&b);
        }
        free(tr); m1_ids_free(&ids); m1_tok_free(tok);
    }
    m1_segs_free(&segs); m1_arena_free(a); m1_buf_free(&text);
    return rc ? EXIT_FAIL : 0;
}

/* ---- prompts ------------------------------------------------------------------------------------------------- */

static int load_promptset(const cfg *c, m1_tok **tok, m1_promptset **ps, char *err, size_t es) {
    int rc = m1_tok_load(c->tok_dir, tok, err, es);
    if (rc) return rc;
    rc = m1_promptset_load(c->inputs, c->locked, c->lock, c->pj, ps, err, es);
    if (rc) { m1_tok_free(*tok); *tok = NULL; return rc; }
    rc = m1_promptset_tokenize(*ps, *tok, err, es);
    if (rc) { m1_promptset_free(*ps); m1_tok_free(*tok); *tok = NULL; *ps = NULL; }
    return rc;
}

static int cmd_prompts(int argc, char **argv) {
    cfg c = {0};
    const char *dump = NULL, *v;
    bool bad = false;
    for (int i = 2; i < argc; ++i) {
        if (TAKE("--dump-ids")) dump = v;
        else if (!common_opt(&c, argc, argv, &i, &bad)) return usage_err("prompts: unknown option %s", argv[i]);
        if (bad) return usage_err("prompts: missing option value");
    }
    cfg_defaults(&c);
    char err[512];
    m1_tok *tok;
    m1_promptset *ps;
    if (load_promptset(&c, &tok, &ps, err, sizeof err)) return fail("prompts", err);
    m1_buf b;
    m1_buf_init(&b);
    bool tok_ok = !strcmp(ps->lock_vocab_sha256, m1_tok_vocab_sha256(tok)) && ps->lock_vocab_size == m1_tok_vocab_size(tok) &&
                  ps->lock_base_size == m1_tok_base_size(tok);
    bool all = m1_promptset_ok(ps, tok);
    m1_buf_puts(&b, "{\"tool\": \"m1moe prompts\", \"input\": \"raw chat messages/tools; ids produced by the C encoder, locked ids only compared\", ");
    m1_buf_printf(&b, "\"tokenizer\": {\"vocab_sha256\": \"%s\", \"vocab_size\": %u, \"base_size\": %u, \"matches_lock\": %s}, ",
                  m1_tok_vocab_sha256(tok), m1_tok_vocab_size(tok), m1_tok_base_size(tok), tok_ok ? "true" : "false");
    m1_buf_printf(&b, "\"lock_file_sha256\": \"%s\", \"count\": %zu, \"all_match\": %s, \"prompts\": [", ps->lock_file_sha256, ps->n, all ? "true" : "false");
    for (size_t i = 0; i < ps->n; ++i) {
        const m1_prompt *p = &ps->p[i];
        m1_buf_puts(&b, i ? ",\n  {\"name\": " : "\n  {\"name\": ");
        jv_dump_string(&b, p->name, strlen(p->name));
        m1_buf_printf(&b, ", \"n_tokens\": %zu, \"n_trainable_positions\": %zu, \"n_eval_positions\": %zu, \"first_eval_position\": %zu, "
                      "\"ids_match\": %s, \"eval_positions_match\": %s, \"ids_sha256_match\": %s, \"eval_sha256_match\": %s, \"counts_match\": %s, \"ids_sha256\": \"%s\"}",
                      p->ids.n, p->n_full_eval, p->n_eval, p->n_eval ? p->eval_pos[0] : 0, p->ids_match ? "true" : "false",
                      p->eval_match ? "true" : "false", p->ids_sha_match ? "true" : "false", p->eval_sha_match ? "true" : "false",
                      p->counts_match ? "true" : "false", p->ids_sha256);
    }
    m1_buf_puts(&b, "\n]}\n");
    int rc = flush_buf(&b, stdout);
    if (!rc && dump) {
        if (mkdir(dump, 0777) && errno != EEXIST) rc = M1_EIO;
        m1_buf man;
        m1_buf_init(&man);
        m1_buf_puts(&man, "{\"format\": \"m1moe-prompt-ids-v1\", \"dtype\": \"int32-le\", \"prompts\": [");
        for (size_t i = 0; i < ps->n && !rc; ++i) {
            const m1_prompt *p = &ps->p[i];
            char path[4096];
            snprintf(path, sizeof path, "%s/%s.i32", dump, p->name);
            FILE *f = fopen(path, "wb");
            if (!f || fwrite(p->ids.v, sizeof(int32_t), p->ids.n, f) != p->ids.n) rc = M1_EIO;
            if (f && fclose(f)) rc = M1_EIO;
            m1_buf_puts(&man, i ? ", {\"name\": " : "{\"name\": ");
            jv_dump_string(&man, p->name, strlen(p->name));
            m1_buf_printf(&man, ", \"n_tokens\": %zu, \"eval_positions\": [", p->ids.n);
            for (size_t k = 0; k < p->n_eval; ++k) m1_buf_printf(&man, k ? ",%zu" : "%zu", p->eval_pos[k]);
            m1_buf_puts(&man, "]}");
        }
        m1_buf_puts(&man, "]}\n");
        if (!rc) {
            char path[4096];
            snprintf(path, sizeof path, "%s/manifest.json", dump);
            FILE *f = fopen(path, "wb");
            if (!f || fwrite(man.p, 1, man.len, f) != man.len) rc = M1_EIO;
            if (f && fclose(f)) rc = M1_EIO;
        }
        m1_buf_free(&man);
        if (rc) fprintf(stderr, "m1moe: prompts: writing %s failed\n", dump);
    }
    m1_buf_free(&b); m1_promptset_free(ps); m1_tok_free(tok);
    return rc || !all ? EXIT_FAIL : 0;
}

/* ---- --mem-budget -------------------------------------------------------------------------------------------- */

typedef struct {
    const char *text;
    uint64_t stride, resident, state, scratch;
    unsigned io_workers, gpu_pins;
} bcfg;

static int parse_size(const char *text, uint64_t *out) {
    if (!strcmp(text, "0")) { *out = 0; return 0; }
    char e[128];
    return q4_slab_parse_budget(text, out, e, sizeof e);
}

static bool budget_opt(bcfg *b, int argc, char **argv, int *i, bool *bad, int *usage) {
    const char *v;
    *usage = 0;
    if ((v = take(argv[*i], "--mem-budget", argc, argv, i, bad))) b->text = v;
    else if ((v = take(argv[*i], "--expert-stride", argc, argv, i, bad))) { if (q4_slab_parse_budget(v, &b->stride, NULL, 0)) *usage = 1; }
    else if ((v = take(argv[*i], "--resident-bytes", argc, argv, i, bad))) { if (parse_size(v, &b->resident)) *usage = 1; }
    else if ((v = take(argv[*i], "--state-bytes", argc, argv, i, bad))) { if (parse_size(v, &b->state)) *usage = 1; }
    else if ((v = take(argv[*i], "--scratch-bytes", argc, argv, i, bad))) { if (parse_size(v, &b->scratch)) *usage = 1; }
    else if ((v = take(argv[*i], "--io-workers", argc, argv, i, bad))) b->io_workers = (unsigned)strtoul(v, NULL, 10);
    else if ((v = take(argv[*i], "--gpu-pins", argc, argv, i, bad))) b->gpu_pins = (unsigned)strtoul(v, NULL, 10);
    else return false;
    return true;
}

/* Runs the runtime's own parser and planner and renders the result. Returns 0, EXIT_USAGE or EXIT_FAIL. */
static int resolve_budget(const bcfg *c, m1_buf *json, uint64_t *bytes, uint64_t *slots) {
    char err[256];
    *bytes = *slots = 0;
    int rc = q4_slab_parse_budget(c->text, bytes, err, sizeof err);
    if (rc) { fprintf(stderr, "m1moe: --mem-budget '%s': %s\n", c->text, err); return EXIT_USAGE; }
    q4_slab_options o = {.mem_budget_bytes = *bytes, .resident_bytes = c->resident, .state_bytes = c->state,
                         .scratch_bytes = c->scratch, .io_workers = c->io_workers, .gpu_pins = c->gpu_pins};
    q4_slab_plan_info info;
    rc = q4_slab_plan(&o, c->stride, &info);
    m1_buf_printf(json, "{\"mem_budget_text\": ");
    jv_dump_string(json, c->text, strlen(c->text));
    m1_buf_printf(json, ", \"mem_budget_bytes\": %llu, \"expert_stride_bytes\": %llu, \"resident_bytes\": %llu, \"state_bytes\": %llu, "
                  "\"scratch_bytes\": %llu, \"io_workers\": %u, \"gpu_pins\": %u, \"slot_metadata_bytes\": %zu, \"page_bytes\": %ld, "
                  "\"file_page_bytes\": %d, \"planner\": \"q4_slab_plan (src/cache/budget.c)\", ",
                  (unsigned long long)*bytes, (unsigned long long)c->stride, (unsigned long long)c->resident,
                  (unsigned long long)c->state, (unsigned long long)c->scratch, slab_workers(&o), slab_gpu_pins(&o),
                  slab_slot_metadata(), sysconf(_SC_PAGESIZE), (int)Q4_FILE_PAGE_BYTES);
    if (rc) {
        m1_buf_printf(json, "\"ok\": false, \"errno\": %d, \"error\": \"%s\"}", rc, strerror(rc));
        fprintf(stderr, "m1moe: --mem-budget %s: slab plan failed: %s\n", c->text, strerror(rc));
        return rc == EINVAL ? EXIT_USAGE : EXIT_FAIL;
    }
    m1_buf_printf(json, "\"ok\": true, \"plan\": {\"slots\": %llu, \"reserved_total\": %llu, \"free_for_cache\": %llu, "
                  "\"metadata_bytes\": %llu, \"slab_bytes\": %llu}}",
                  (unsigned long long)info.slots, (unsigned long long)info.reserved_total, (unsigned long long)info.free_for_cache,
                  (unsigned long long)info.metadata_bytes, (unsigned long long)info.slab_bytes);
    *slots = info.slots;
    return 0;
}

static int cmd_budget(int argc, char **argv) {
    bcfg b = {.stride = DEFAULT_EXPERT_STRIDE};
    bool bad = false;
    for (int i = 2; i < argc; ++i) {
        int usage;
        if (!budget_opt(&b, argc, argv, &i, &bad, &usage)) return usage_err("budget: unknown option %s", argv[i]);
        if (bad) return usage_err("budget: missing value for %s", argv[argc - 1]);
        if (usage) return usage_err("budget: bad size in %s", argv[i]);
    }
    if (!b.text) return usage_err("budget: --mem-budget SIZE is required");
    m1_buf j;
    m1_buf_init(&j);
    uint64_t bytes, slots;
    int rc = resolve_budget(&b, &j, &bytes, &slots);
    if (rc != EXIT_USAGE || bytes) { m1_buf_putc(&j, '\n'); flush_buf(&j, stdout); }
    m1_buf_free(&j);
    return rc;
}

/* ---- golden -------------------------------------------------------------------------------------------------- */

static int cmd_golden(int argc, char **argv) {
    cfg c = {0};
    bcfg bud = {.stride = DEFAULT_EXPERT_STRIDE};
    m1_golden_args ga = {.max_kl = NAN, .max_rel_l2 = NAN, .max_abs = NAN, .arith_max_kl = NAN, .arith_max_rel_l2 = NAN};
    const char *v, *out_path = NULL, *engine_model = NULL;
    bool bad = false;
    for (int i = 2; i < argc; ++i) {
        int usage;
        if (budget_opt(&bud, argc, argv, &i, &bad, &usage)) { if (usage) return usage_err("golden: bad size in %s", argv[i]); }
        else if (TAKE("--candidate-logits")) ga.candidate_dir = v;
        else if (TAKE("--packed-logits")) ga.packed_dir = v;
        else if (TAKE("--dump-logits")) ga.dump_dir = v;
        else if (TAKE("--engine-model")) engine_model = v;
        else if (TAKE("--prompts")) ga.only = v;
        else if (TAKE("--out")) out_path = v;
        else if (TAKE("--max-kl")) ga.max_kl = atof(v);
        else if (TAKE("--max-rel-l2")) ga.max_rel_l2 = atof(v);
        else if (TAKE("--max-abs")) ga.max_abs = atof(v);
        else if (TAKE("--arith-max-kl")) ga.arith_max_kl = atof(v);
        else if (TAKE("--arith-max-rel-l2")) ga.arith_max_rel_l2 = atof(v);
        else if (!strcmp(argv[i], "--require-argmax")) ga.require_argmax = true;
        else if (!strcmp(argv[i], "--engine")) ga.use_engine = true;
        else if (!strcmp(argv[i], "--allow-identical")) ga.allow_identical = true;
        else if (!common_opt(&c, argc, argv, &i, &bad)) return usage_err("golden: unknown option %s", argv[i]);
        if (bad) return usage_err("golden: missing option value");
    }
    if (engine_model) ga.use_engine = true;
    if (ga.dump_dir && !ga.use_engine) return usage_err("golden: --dump-logits only applies with --engine");
    cfg_defaults(&c);
    m1_buf budget_json;
    m1_buf_init(&budget_json);
    m1_engine_opts eo = {.model = engine_model, .expert_stride_bytes = bud.stride};
    if (bud.text) {
        int rc = resolve_budget(&bud, &budget_json, &eo.mem_budget_bytes, &eo.slab_slots);
        if (rc) { m1_buf_free(&budget_json); return rc; }
        m1_buf_putc(&budget_json, 0);
        ga.mem_budget_json = budget_json.p;
    }
    char err[512];
    m1_tok *tok;
    m1_promptset *ps;
    if (load_promptset(&c, &tok, &ps, err, sizeof err)) { m1_buf_free(&budget_json); return fail("golden", err); }
    if (!m1_promptset_ok(ps, tok)) {
        m1_buf_free(&budget_json); m1_promptset_free(ps); m1_tok_free(tok);
        return fail("golden", "C tokenization does not reproduce the locked prompts (run 'm1moe prompts' for details)");
    }
    ga.tok = tok; ga.ps = ps; ga.golden_dir = c.golden; ga.engine_opts = &eo;
    m1_buf report;
    m1_buf_init(&report);
    int status = 0;
    int rc = m1_golden_run(&ga, &report, &status, err, sizeof err);
    int exit_code = EXIT_FAIL;
    if (rc) fail("golden", err);
    else {
        fwrite(report.p, 1, report.len, stdout);
        if (out_path) {
            FILE *f = fopen(out_path, "wb");
            if (!f || fwrite(report.p, 1, report.len, f) != report.len || fclose(f)) fprintf(stderr, "m1moe: golden: cannot write %s\n", out_path);
        }
        exit_code = status == M1_GOLD_PASS ? 0 : status == M1_GOLD_GATE_FAIL ? EXIT_GATE : EXIT_NOFORWARD;
        if (status == M1_GOLD_NO_CANDIDATE)
            fputs("m1moe: golden: no candidate logits and no model forward available: only tokenization/golden self-checks ran\n", stderr);
    }
    m1_buf_free(&report); m1_buf_free(&budget_json); m1_promptset_free(ps); m1_tok_free(tok);
    return exit_code;
}

/* ---- main ---------------------------------------------------------------------------------------------------- */

static void help(FILE *f) {
    fputs(
"usage: m1moe <command> [options]\n"
"  tokenize [--text S | --file F | stdin] [--special]     ids for raw text (specials literal unless --special)\n"
"  decode   [--ids 1,2,3 | --file F | stdin] [--bytes]    text (U+FFFD for invalid UTF-8) or raw bytes\n"
"  chat     --messages F [--tools F] [--effort E] [--thinking 0|1] [--preserve-thinking 0|1] [--gen-prompt]\n"
"           [--format render|json]                         ChatML text, or text+ids+trainable flags\n"
"  tokenize-batch | decode-batch | chat-batch | parse-batch    JSONL stdin -> JSONL stdout (test drivers)\n"
"  prompts  [--dump-ids DIR]                               tokenize the 20 locked prompts from raw chat input,\n"
"                                                          compare ids/eval positions/digests with the locks\n"
"  golden   [--candidate-logits DIR | --engine [--engine-model P] [--dump-logits DIR]] [--packed-logits DIR]\n"
"           [--prompts a,b] [--mem-budget SIZE ...] [--max-kl X --max-rel-l2 X --max-abs X --require-argmax]\n"
"           [--arith-max-kl X --arith-max-rel-l2 X] [--out FILE]\n"
"                                                          full-vocabulary candidate vs BF16 golden rows;\n"
"                                                          exit 3 when no candidate / no model forward exists, 4 on a gate failure\n"
"  budget   --mem-budget SIZE [--expert-stride N] [--resident-bytes N --state-bytes N --scratch-bytes N]\n"
"           [--io-workers N] [--gpu-pins N]                runtime slab plan from src/cache/budget.c\n"
"common: --root DIR (default .) --tokenizer DIR --prompt-inputs F --locked-tokens F --lock F --prompts-json F --golden DIR\n", f);
}

int main(int argc, char **argv) {
    if (argc < 2 || !strcmp(argv[1], "help") || !strcmp(argv[1], "--help") || !strcmp(argv[1], "-h")) { help(argc < 2 ? stderr : stdout); return argc < 2 ? EXIT_USAGE : 0; }
    const char *cmd = argv[1];
    if (!strcmp(cmd, "tokenize")) return cmd_tokenize(argc, argv);
    if (!strcmp(cmd, "decode")) return cmd_decode(argc, argv);
    if (!strcmp(cmd, "chat")) return cmd_chat(argc, argv);
    if (!strcmp(cmd, "tokenize-batch")) return run_batch(cmd, argc, argv, fn_tokenize);
    if (!strcmp(cmd, "decode-batch")) return run_batch(cmd, argc, argv, fn_decode);
    if (!strcmp(cmd, "chat-batch")) return run_batch(cmd, argc, argv, fn_chat);
    if (!strcmp(cmd, "parse-batch")) return run_batch(cmd, argc, argv, fn_parse);
    if (!strcmp(cmd, "prompts")) return cmd_prompts(argc, argv);
    if (!strcmp(cmd, "golden")) return cmd_golden(argc, argv);
    if (!strcmp(cmd, "budget")) return cmd_budget(argc, argv);
    return usage_err("unknown command '%s'", cmd);
}
