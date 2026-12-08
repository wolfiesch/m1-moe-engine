#include "bpe.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "sha256.h"
#include "ucd.h"
#include "utf8.h"

enum { NUM_RESERVED_SPECIAL = 276, MAX_SPECIAL_LEN = 128 };
#define NONE UINT32_MAX

struct m1_tok {
    uint32_t base, vocab;
    uint8_t *bytes;            /* concatenated token bytes for ranks [0, base) */
    uint64_t *off;             /* off[r]..off[r+1] */
    uint32_t *slots;           /* open-addressing table: rank + 1, 0 = empty */
    size_t slot_mask;
    char *special_store;
    const char **special_name;   /* [NUM_RESERVED_SPECIAL] */
    size_t *special_len;
    uint32_t *special_slots;     /* hash over special names: index + 1 */
    size_t special_mask;
    size_t max_special;
    char sha[65];
};

/* ---- ids ----------------------------------------------------------------------------------------------------- */
void m1_ids_free(m1_ids *ids) { free(ids->v); memset(ids, 0, sizeof *ids); }
int m1_ids_append(m1_ids *ids, const int32_t *v, size_t n) {
    if (ids->cap - ids->n < n) {
        size_t cap = ids->cap ? ids->cap : 256;
        while (cap - ids->n < n) cap *= 2;
        int32_t *p = realloc(ids->v, cap * sizeof *p);
        if (!p) return M1_ENOMEM;
        ids->v = p;
        ids->cap = cap;
    }
    if (n) memcpy(ids->v + ids->n, v, n * sizeof *v);
    ids->n += n;
    return 0;
}
int m1_ids_push(m1_ids *ids, int32_t id) { return m1_ids_append(ids, &id, 1); }

/* ---- hash ---------------------------------------------------------------------------------------------------- */
static uint64_t hash_bytes(const uint8_t *p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull ^ (uint64_t)n;
    while (n >= 8) {
        uint64_t w;
        memcpy(&w, p, 8);
        h = (h ^ w) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 32;
        p += 8;
        n -= 8;
    }
    uint64_t w = 0;
    memcpy(&w, p, n);
    h = (h ^ w) * 0x9E3779B97F4A7C15ull;
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ull;
    return h ^ (h >> 32);
}

static uint32_t rank_of(const m1_tok *t, const uint8_t *p, size_t n) {
    size_t i = hash_bytes(p, n) & t->slot_mask;
    for (;;) {
        uint32_t s = t->slots[i];
        if (!s) return NONE;
        uint32_t r = s - 1;
        if (t->off[r + 1] - t->off[r] == n && !memcmp(t->bytes + t->off[r], p, n)) return r;
        i = (i + 1) & t->slot_mask;
    }
}

/* ---- loading ------------------------------------------------------------------------------------------------- */
static int b64val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static int load_ranks(m1_tok *t, const char *data, size_t len, char *err, size_t err_size) {
    size_t lines = 0;
    for (size_t i = 0; i < len; ++i) lines += data[i] == '\n';
    if (len && data[len - 1] != '\n') ++lines;
    if (!lines) return m1_err(err, err_size, M1_EDATA, "tiktoken.model is empty");
    t->base = (uint32_t)lines;
    t->bytes = malloc(len + 1);   /* decoded bytes are never longer than the base64 text */
    t->off = calloc(lines + 1, sizeof *t->off);
    size_t cap = 1;
    while (cap < lines * 2) cap <<= 1;
    t->slots = calloc(cap, sizeof *t->slots);
    t->slot_mask = cap - 1;
    unsigned char *seen = calloc(lines, 1);
    uint32_t *order = malloc(lines * sizeof *order);   /* rank per line */
    uint64_t *line_off = malloc((lines + 1) * sizeof *line_off);
    if (!t->bytes || !t->off || !t->slots || !seen || !order || !line_off) {
        free(seen); free(order); free(line_off);
        return m1_err(err, err_size, M1_ENOMEM, "out of memory loading tiktoken.model");
    }
    /* Decode every line into the byte store, remember each line's rank, then lay out by rank. */
    uint8_t *tmp = malloc(len + 1);
    uint64_t *tmp_len = malloc(lines * sizeof *tmp_len);
    uint64_t *tmp_off = malloc(lines * sizeof *tmp_off);
    int rc = 0;
    if (!tmp || !tmp_len || !tmp_off) { rc = M1_ENOMEM; goto done; }
    size_t used = 0, ln = 0;
    for (size_t i = 0; i < len && ln < lines; ++ln) {
        size_t start = i;
        while (i < len && data[i] != '\n') ++i;
        size_t end = i;
        if (i < len) ++i;
        if (end > start && data[end - 1] == '\r') --end;
        size_t sp = start;
        while (sp < end && data[sp] != ' ') ++sp;
        if (sp == end) { rc = m1_err(err, err_size, M1_EDATA, "tiktoken.model line %zu: missing rank", ln + 1); goto done; }
        tmp_off[ln] = used;
        unsigned acc = 0;
        int bits = 0;
        size_t q = start;
        for (; q < sp && data[q] != '='; ++q) {
            int v = b64val((unsigned char)data[q]);
            if (v < 0) { rc = m1_err(err, err_size, M1_EDATA, "tiktoken.model line %zu: bad base64", ln + 1); goto done; }
            acc = acc << 6 | (unsigned)v;
            bits += 6;
            if (bits >= 8) { bits -= 8; tmp[used++] = (uint8_t)(acc >> bits); acc &= (1u << bits) - 1; }
        }
        tmp_len[ln] = used - tmp_off[ln];
        uint64_t rank = 0;
        size_t r = sp + 1;
        if (r >= end) { rc = m1_err(err, err_size, M1_EDATA, "tiktoken.model line %zu: missing rank", ln + 1); goto done; }
        for (; r < end; ++r) {
            if (data[r] < '0' || data[r] > '9') { rc = m1_err(err, err_size, M1_EDATA, "tiktoken.model line %zu: bad rank", ln + 1); goto done; }
            rank = rank * 10 + (uint64_t)(data[r] - '0');
            if (rank >= lines) { rc = m1_err(err, err_size, M1_EDATA, "tiktoken.model line %zu: rank %llu is not dense", ln + 1, (unsigned long long)rank); goto done; }
        }
        if (seen[rank]) { rc = m1_err(err, err_size, M1_EDATA, "tiktoken.model: duplicate rank %llu", (unsigned long long)rank); goto done; }
        seen[rank] = 1;
        order[ln] = (uint32_t)rank;
    }
    {
        /* off[] by rank */
        uint64_t *len_by_rank = calloc(lines, sizeof *len_by_rank);
        uint64_t *src_by_rank = calloc(lines, sizeof *src_by_rank);
        if (!len_by_rank || !src_by_rank) { free(len_by_rank); free(src_by_rank); rc = M1_ENOMEM; goto done; }
        for (size_t k = 0; k < lines; ++k) { len_by_rank[order[k]] = tmp_len[k]; src_by_rank[order[k]] = tmp_off[k]; }
        uint64_t o = 0;
        for (size_t r = 0; r < lines; ++r) {
            t->off[r] = o;
            memcpy(t->bytes + o, tmp + src_by_rank[r], len_by_rank[r]);
            o += len_by_rank[r];
        }
        t->off[lines] = o;
        free(len_by_rank);
        free(src_by_rank);
    }
    for (uint32_t r = 0; r < t->base; ++r) {
        const uint8_t *p = t->bytes + t->off[r];
        size_t n = (size_t)(t->off[r + 1] - t->off[r]);
        size_t i = hash_bytes(p, n) & t->slot_mask;
        while (t->slots[i]) {
            uint32_t o = t->slots[i] - 1;
            if (t->off[o + 1] - t->off[o] == n && !memcmp(t->bytes + t->off[o], p, n)) {
                rc = m1_err(err, err_size, M1_EDATA, "tiktoken.model: duplicate token bytes at ranks %u and %u", o, r);
                goto done;
            }
            i = (i + 1) & t->slot_mask;
        }
        t->slots[i] = r + 1;
    }
    for (int b = 0; b < 256; ++b) {
        uint8_t c = (uint8_t)b;
        if (rank_of(t, &c, 1) == NONE) { rc = m1_err(err, err_size, M1_EDATA, "tiktoken.model lacks single byte 0x%02x", b); goto done; }
    }
done:
    free(tmp); free(tmp_len); free(tmp_off); free(seen); free(order); free(line_off);
    return rc;
}

static int load_specials(m1_tok *t, const char *cfg, size_t cfg_len, char *err, size_t err_size) {
    m1_arena *a = m1_arena_new();
    if (!a) return M1_ENOMEM;
    jv *root = jv_parse(a, cfg, cfg_len, err, err_size);
    if (!root) { m1_arena_free(a); return M1_EDATA; }
    const jv *added = jv_get(root, "added_tokens_decoder");
    t->vocab = t->base + NUM_RESERVED_SPECIAL;
    t->special_name = calloc(NUM_RESERVED_SPECIAL, sizeof *t->special_name);
    t->special_len = calloc(NUM_RESERVED_SPECIAL, sizeof *t->special_len);
    size_t store = 0;
    char names[NUM_RESERVED_SPECIAL][64];
    size_t lens[NUM_RESERVED_SPECIAL];
    for (size_t i = 0; i < NUM_RESERVED_SPECIAL; ++i) {
        lens[i] = (size_t)snprintf(names[i], sizeof names[i], "<|reserved_token_%zu|>", t->base + i);
    }
    int rc = 0;
    if (added && added->type == JV_OBJECT) {
        for (size_t k = 0; k < added->n; ++k) {
            char *end;
            unsigned long id = strtoul(added->keys[k], &end, 10);
            if (*end || id < t->base || id >= t->vocab) continue;
            const jv *content = jv_get(added->items[k], "content");
            if (!content || content->type != JV_STRING) { rc = m1_err(err, err_size, M1_EDATA, "tokenizer_config: added token %s has no content", added->keys[k]); goto out; }
            if (content->len >= sizeof names[0]) { rc = m1_err(err, err_size, M1_EDATA, "tokenizer_config: special token %s too long", added->keys[k]); goto out; }
            memcpy(names[id - t->base], content->s, content->len + 1);
            lens[id - t->base] = content->len;
        }
    }
    for (size_t i = 0; i < NUM_RESERVED_SPECIAL; ++i) store += lens[i] + 1;
    t->special_store = malloc(store);
    size_t cap = 1;
    while (cap < NUM_RESERVED_SPECIAL * 4) cap <<= 1;
    t->special_slots = calloc(cap, sizeof *t->special_slots);
    t->special_mask = cap - 1;
    if (!t->special_store || !t->special_slots || !t->special_name || !t->special_len) { rc = M1_ENOMEM; goto out; }
    char *w = t->special_store;
    for (size_t i = 0; i < NUM_RESERVED_SPECIAL; ++i) {
        memcpy(w, names[i], lens[i] + 1);
        t->special_name[i] = w;
        t->special_len[i] = lens[i];
        w += lens[i] + 1;
        if (lens[i] < 3 || w[-(ptrdiff_t)lens[i] - 1] != '<' || w[-2] != '>' || memchr(t->special_name[i] + 1, '>', lens[i] - 2)) {
            rc = m1_err(err, err_size, M1_EDATA, "special token %zu (%s) is not of the form <...>", t->base + i, t->special_name[i]);
            goto out;
        }
        if (lens[i] > t->max_special) t->max_special = lens[i];
        size_t h = hash_bytes((const uint8_t *)t->special_name[i], lens[i]) & t->special_mask;
        while (t->special_slots[h]) {
            uint32_t o = t->special_slots[h] - 1;
            if (t->special_len[o] == lens[i] && !memcmp(t->special_name[o], t->special_name[i], lens[i])) {
                rc = m1_err(err, err_size, M1_EDATA, "duplicate special token name %s", t->special_name[i]);
                goto out;
            }
            h = (h + 1) & t->special_mask;
        }
        t->special_slots[h] = (uint32_t)i + 1;
    }
    if (t->max_special > MAX_SPECIAL_LEN) rc = m1_err(err, err_size, M1_EDATA, "special token longer than %d bytes", MAX_SPECIAL_LEN);
out:
    m1_arena_free(a);
    return rc;
}

void m1_tok_free(m1_tok *t) {
    if (!t) return;
    free(t->bytes); free(t->off); free(t->slots); free(t->special_store);
    free(t->special_name); free(t->special_len); free(t->special_slots);
    free(t);
}

int m1_tok_load(const char *dir, m1_tok **out, char *err, size_t err_size) {
    *out = NULL;
    char path[4096];
    char *model = NULL, *cfg = NULL;
    size_t model_len, cfg_len;
    int rc;
    snprintf(path, sizeof path, "%s/tiktoken.model", dir);
    if ((rc = m1_read_file(path, &model, &model_len, err, err_size))) return rc;
    snprintf(path, sizeof path, "%s/tokenizer_config.json", dir);
    if ((rc = m1_read_file(path, &cfg, &cfg_len, err, err_size))) { free(model); return rc; }
    m1_tok *t = calloc(1, sizeof *t);
    if (!t) { free(model); free(cfg); return m1_err(err, err_size, M1_ENOMEM, "out of memory"); }
    m1_sha256_hex(model, model_len, t->sha);
    rc = load_ranks(t, model, model_len, err, err_size);
    if (!rc) rc = load_specials(t, cfg, cfg_len, err, err_size);
    free(model);
    free(cfg);
    if (rc) { m1_tok_free(t); return rc; }
    *out = t;
    return 0;
}

uint32_t m1_tok_base_size(const m1_tok *t) { return t->base; }
uint32_t m1_tok_vocab_size(const m1_tok *t) { return t->vocab; }
const char *m1_tok_vocab_sha256(const m1_tok *t) { return t->sha; }

int32_t m1_tok_special_id(const m1_tok *t, const char *name, size_t len) {
    if (len > t->max_special) return -1;
    size_t h = hash_bytes((const uint8_t *)name, len) & t->special_mask;
    while (t->special_slots[h]) {
        uint32_t i = t->special_slots[h] - 1;
        if (t->special_len[i] == len && !memcmp(t->special_name[i], name, len)) return (int32_t)(t->base + i);
        h = (h + 1) & t->special_mask;
    }
    return -1;
}

const char *m1_tok_token_text(const m1_tok *t, int32_t id, size_t *len) {
    if (id < 0 || (uint32_t)id >= t->vocab) return NULL;
    if ((uint32_t)id >= t->base) {
        *len = t->special_len[(uint32_t)id - t->base];
        return t->special_name[(uint32_t)id - t->base];
    }
    *len = (size_t)(t->off[id + 1] - t->off[id]);
    return (const char *)t->bytes + t->off[id];
}

/* ---- pre-tokenizer ------------------------------------------------------------------------------------------- */
static size_t cp_at(const unsigned char *s, size_t n, size_t i, uint32_t *cp) { return m1_utf8_next(s + i, n - i, cp); }

static size_t run_of(const unsigned char *s, size_t n, size_t i, int cls) {
    while (i < n) {
        uint32_t c;
        size_t l = cp_at(s, n, i, &c);
        if (m1_ucd_class(c) != cls) break;
        i += l;
    }
    return i;
}

size_t m1_pretok_next(const char *seg, size_t n, size_t i) {
    const unsigned char *s = (const unsigned char *)seg;
    uint32_t c;
    size_t cl = cp_at(s, n, i, &c);
    /* (?i:'s|'t|'re|'ve|'m|'ll|'d): ASCII case-insensitive; simple case folding adds U+017F for 's'. */
    if (c == '\'' && i + 1 < n) {
        unsigned d = s[i + 1];
        unsigned dl = d >= 'A' && d <= 'Z' ? d + 32 : d;
        if (dl == 's') return i + 2;
        if (d == 0xC5 && i + 2 < n && s[i + 2] == 0xBF) return i + 3;
        if (dl == 't' || dl == 'm' || dl == 'd') return i + 2;
        if (i + 2 < n) {
            unsigned e = s[i + 2];
            unsigned el = e >= 'A' && e <= 'Z' ? e + 32 : e;
            if ((dl == 'r' && el == 'e') || (dl == 'v' && el == 'e') || (dl == 'l' && el == 'l')) return i + 3;
        }
    }
    int cls = m1_ucd_class(c);
    /* [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ */
    if (cls == M1_CLS_LM) return run_of(s, n, i, M1_CLS_LM);
    if (c != '\r' && c != '\n' && cls != M1_CLS_NUM && i + cl < n) {
        uint32_t d;
        cp_at(s, n, i + cl, &d);
        if (m1_ucd_class(d) == M1_CLS_LM) return run_of(s, n, i + cl, M1_CLS_LM);
    }
    /* \p{N} */
    if (cls == M1_CLS_NUM) return i + cl;
    /*  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* */
    {
        size_t j = i;
        bool ok = cls == M1_CLS_OTHER;
        if (!ok && c == ' ' && i + cl < n) {
            uint32_t d;
            cp_at(s, n, i + cl, &d);
            if (m1_ucd_class(d) == M1_CLS_OTHER) { j = i + cl; ok = true; }
        }
        if (ok) {
            j = run_of(s, n, j, M1_CLS_OTHER);
            while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
            return j;
        }
    }
    /* c is white space from here on. \s*[\r\n]+ ends after the last newline of the maximal white-space run. */
    size_t e = run_of(s, n, i, M1_CLS_SPACE), last_nl = 0;
    for (size_t k = i; k < e; ++k) if (s[k] == '\r' || s[k] == '\n') last_nl = k + 1;
    if (last_nl) return last_nl;
    /* \s+(?!\S) then \s+ */
    if (e == n) return e;
    size_t k = e - 1;
    while (k > i && (s[k] & 0xC0) == 0x80) --k;
    return k > i ? k : e;
}

/* ---- BPE ----------------------------------------------------------------------------------------------------- */
typedef struct { uint32_t rank, at, ver; } heap_item;
typedef struct {
    uint32_t *nxt, *prv, *ver;
    heap_item *heap;
    size_t cap, heap_cap;
} bpe_scratch;

static int scratch_reserve(bpe_scratch *sc, size_t n) {
    if (n + 1 > sc->cap) {
        size_t cap = sc->cap ? sc->cap : 256;
        while (cap < n + 1) cap *= 2;
        uint32_t *m = realloc(sc->nxt, cap * 3 * sizeof *m);
        if (!m) return M1_ENOMEM;
        sc->nxt = m; sc->prv = m + cap; sc->ver = m + 2 * cap;
        sc->cap = cap;
    }
    if (3 * n + 4 > sc->heap_cap) {
        size_t cap = sc->heap_cap ? sc->heap_cap : 1024;
        while (cap < 3 * n + 4) cap *= 2;
        heap_item *h = realloc(sc->heap, cap * sizeof *h);
        if (!h) return M1_ENOMEM;
        sc->heap = h;
        sc->heap_cap = cap;
    }
    return 0;
}

static inline bool less(const heap_item *a, const heap_item *b) { return a->rank < b->rank || (a->rank == b->rank && a->at < b->at); }

static void heap_push(heap_item *h, size_t *n, heap_item it) {
    size_t i = (*n)++;
    while (i) {
        size_t p = (i - 1) / 2;
        if (!less(&it, &h[p])) break;
        h[i] = h[p];
        i = p;
    }
    h[i] = it;
}

static heap_item heap_pop(heap_item *h, size_t *n) {
    heap_item top = h[0], last = h[--*n];
    size_t i = 0;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= *n) break;
        if (c + 1 < *n && less(&h[c + 1], &h[c])) ++c;
        if (!less(&h[c], &last)) break;
        h[i] = h[c];
        i = c;
    }
    if (*n) h[i] = last;
    return top;
}

static int bpe_piece(const m1_tok *t, bpe_scratch *sc, const uint8_t *p, size_t n, m1_ids *out) {
    uint32_t r = rank_of(t, p, n);
    if (r != NONE) return m1_ids_push(out, (int32_t)r);
    if (n > UINT32_MAX / 4) return M1_EINVAL;
    if (scratch_reserve(sc, n)) return M1_ENOMEM;
    uint32_t *nxt = sc->nxt, *prv = sc->prv, *ver = sc->ver;
    size_t hn = 0;
    for (size_t i = 0; i < n; ++i) { nxt[i] = (uint32_t)i + 1; prv[i] = i ? (uint32_t)i - 1 : 0; ver[i] = 0; }
    for (size_t i = 0; i + 1 < n; ++i) {
        uint32_t pr = rank_of(t, p + i, 2);
        if (pr != NONE) heap_push(sc->heap, &hn, (heap_item){pr, (uint32_t)i, 0});
    }
    while (hn) {
        heap_item it = heap_pop(sc->heap, &hn);
        uint32_t i = it.at;
        if (ver[i] != it.ver) continue;
        uint32_t j = nxt[i], k = nxt[j];
        nxt[i] = k;
        if (k < n) prv[k] = i;
        ver[j] = UINT32_MAX;
        ++ver[i];
        if (k < n) {
            uint32_t pr = rank_of(t, p + i, nxt[k] - i);
            if (pr != NONE) heap_push(sc->heap, &hn, (heap_item){pr, i, ver[i]});
        }
        if (i) {
            uint32_t h = prv[i];
            ++ver[h];
            uint32_t pr = rank_of(t, p + h, k - h);
            if (pr != NONE) heap_push(sc->heap, &hn, (heap_item){pr, h, ver[h]});
        }
    }
    for (size_t i = 0; i < n; i = nxt[i]) {
        uint32_t tr = rank_of(t, p + i, nxt[i] - i);
        if (tr == NONE) return M1_EDATA;   /* unreachable: every part is a single byte or a merged vocab entry */
        if (m1_ids_push(out, (int32_t)tr)) return M1_ENOMEM;
    }
    return 0;
}

static int encode_ordinary(const m1_tok *t, bpe_scratch *sc, const char *seg, size_t n, m1_ids *out) {
    for (size_t i = 0; i < n;) {
        size_t e = m1_pretok_next(seg, n, i);
        int rc = bpe_piece(t, sc, (const uint8_t *)seg + i, e - i, out);
        if (rc) return rc;
        i = e;
    }
    return 0;
}

int m1_tok_encode(const m1_tok *t, const char *text, size_t len, bool allow_special, m1_ids *out,
                  char *err, size_t err_size) {
    if (!m1_utf8_valid(text, len, true)) return m1_err(err, err_size, M1_EDATA, "text is not valid UTF-8");
    size_t clen = len;
    bool oom;
    char *scrubbed = m1_utf8_scrub_surrogates(text, len, &clen, &oom);
    if (oom) return m1_err(err, err_size, M1_ENOMEM, "out of memory");
    const char *s = scrubbed ? scrubbed : text;
    bpe_scratch sc = {0};
    int rc = 0;
    size_t seg = 0;
    if (allow_special) {
        for (size_t q = 0; q < clen && !rc;) {
            const char *lt = memchr(s + q, '<', clen - q);
            if (!lt) break;
            q = (size_t)(lt - s);
            size_t room = clen - q < t->max_special ? clen - q : t->max_special;
            const char *gt = memchr(s + q + 1, '>', room > 1 ? room - 1 : 0);
            int32_t id = gt ? m1_tok_special_id(t, s + q, (size_t)(gt - s) - q + 1) : -1;
            if (id < 0) { ++q; continue; }
            rc = encode_ordinary(t, &sc, s + seg, q - seg, out);
            if (!rc) rc = m1_ids_push(out, id);
            q = (size_t)(gt - s) + 1;
            seg = q;
        }
    }
    if (!rc) rc = encode_ordinary(t, &sc, s + seg, clen - seg, out);
    free(sc.nxt);
    free(sc.heap);
    free(scrubbed);
    if (rc == M1_ENOMEM) return m1_err(err, err_size, rc, "out of memory");
    if (rc) return m1_err(err, err_size, rc, "internal BPE error");
    return 0;
}

int m1_tok_decode_bytes(const m1_tok *t, const int32_t *ids, size_t n, m1_buf *out) {
    for (size_t i = 0; i < n; ++i) {
        size_t l;
        const char *p = m1_tok_token_text(t, ids[i], &l);
        if (!p) return M1_EDATA;
        if (m1_buf_put(out, p, l)) return M1_ENOMEM;
    }
    return 0;
}

int m1_tok_decode(const m1_tok *t, const int32_t *ids, size_t n, m1_buf *out) {
    m1_buf raw;
    m1_buf_init(&raw);
    int rc = m1_tok_decode_bytes(t, ids, n, &raw);
    if (!rc) rc = m1_utf8_decode_replace(raw.p ? raw.p : "", raw.len, out);
    m1_buf_free(&raw);
    return rc;
}
