// trace_router: teacher-force a corpus through llama.cpp and record, per token and
// MoE layer, the routed experts and their router weights. Optionally also records
// the router input vector (for pre-gating analysis) and the router matrices.
//
// Output per document <id>:
//   <id>.tok.i32    [T]            token ids
//   <id>.topk.u8    [T][L][K]      expert ids
//   <id>.w.f16      [T][L][K]      router weight of each selected expert (as the graph computes it)
//   <id>.x.f16      [T][L][D]      router input (only with --x-docs listing <id>)
// Once per run: router_w.f32 [L][E][D] (only with --dump-router), meta.json.
//
// Corpus manifest: TSV lines "<id>\t<domain>\t<path-to-utf8-text>". Text may contain
// chat special tokens; they are parsed as special tokens.

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Capture {
    int n_layer = 0;
    int n_expert = 0;
    int k = 0;
    int d = 0;
    bool want_x = false;
    bool want_router = false;
    // per-ubatch staging, indexed [layer]
    std::vector<std::vector<int32_t>> topk;
    std::vector<std::vector<float>> w;
    std::vector<std::vector<float>> x;
    std::vector<int> seen_topk, seen_w, seen_x;
    std::vector<std::vector<float>> router;  // [layer] E*D, filled once
    std::vector<char> router_done;
    int ub_tokens = -1;
};

bool parse_layer(const char * name, const char * prefix, int & il) {
    const size_t n = strlen(prefix);
    if (strncmp(name, prefix, n) != 0 || name[n] != '-') return false;
    char * end = nullptr;
    long v = strtol(name + n + 1, &end, 10);
    if (end == name + n + 1 || *end != '\0') return false;
    il = (int) v;
    return true;
}

void tensor_to_f32(const ggml_tensor * t, std::vector<float> & out) {
    const int64_t n = ggml_nelements(t);
    out.resize(n);
    if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
        ggml_backend_tensor_get(t, out.data(), 0, n * sizeof(float));
        return;
    }
    if (!ggml_is_contiguous(t)) {
        fprintf(stderr, "non-contiguous tensor %s\n", t->name);
        exit(1);
    }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    const auto * tr = ggml_get_type_traits(t->type);
    if (!tr->to_float) {
        fprintf(stderr, "no to_float for type %s (%s)\n", ggml_type_name(t->type), t->name);
        exit(1);
    }
    tr->to_float(raw.data(), out.data(), n);
}

bool eval_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * c = (Capture *) ud;
    int il = -1;
    const bool is_topk = parse_layer(t->name, "ffn_moe_topk", il);
    const bool is_w = !is_topk && parse_layer(t->name, "ffn_moe_weights", il);
    const bool is_logits = !is_topk && !is_w && parse_layer(t->name, "ffn_moe_logits", il);
    if (!is_topk && !is_w && !is_logits) return ask ? false : true;
    if (il < 0 || il >= c->n_layer) return ask ? false : true;
    if (is_logits && !c->want_x && !(c->want_router && !c->router_done[il])) return ask ? false : true;
    if (ask) return true;

    if (is_topk) {
        // [k, n_tokens], i32, possibly a view of argsort
        const int k = (int) t->ne[0];
        const int nt = (int) t->ne[1];
        if (c->k == 0) c->k = k;
        if (k != c->k) { fprintf(stderr, "k mismatch %d vs %d\n", k, c->k); exit(1); }
        std::vector<int32_t> buf((size_t) k * nt);
        if (ggml_is_contiguous(t)) {
            ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(int32_t));
        } else {
            // strided view: copy row by row
            for (int j = 0; j < nt; ++j) {
                ggml_backend_tensor_get(t, buf.data() + (size_t) j * k, (size_t) j * t->nb[1], k * sizeof(int32_t));
            }
        }
        c->topk[il] = std::move(buf);
        c->seen_topk[il]++;
        c->ub_tokens = nt;
    } else if (is_w) {
        // [1, k, n_tokens] or [k, n_tokens]
        std::vector<float> f;
        tensor_to_f32(t, f);
        c->w[il] = std::move(f);
        c->seen_w[il]++;
    } else {
        // logits = gate_inp(src0) x input(src1)
        const ggml_tensor * inp = t->src[1];
        const ggml_tensor * wt = t->src[0];
        if (c->want_x && inp) {
            std::vector<float> f;
            tensor_to_f32(inp, f);
            if (c->d == 0) c->d = (int) inp->ne[0];
            c->x[il] = std::move(f);
            c->seen_x[il]++;
        }
        if (c->want_router && wt && !c->router_done[il]) {
            tensor_to_f32(wt, c->router[il]);
            if (c->n_expert == 0) c->n_expert = (int) wt->ne[1];
            if (c->d == 0) c->d = (int) wt->ne[0];
            c->router_done[il] = 1;
        }
    }
    return true;
}

std::string read_file(const std::string & p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot read %s\n", p.c_str()); exit(1); }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

template <typename T>
void write_vec(const std::string & path, const std::vector<T> & v) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); }
    fwrite(v.data(), sizeof(T), v.size(), f);
    fclose(f);
}

void usage() {
    fprintf(stderr,
        "usage: trace_router -m MODEL.gguf --manifest corpus.tsv --out DIR\n"
        "       [--ctx 32768] [--ubatch 2048] [--threads 16] [--x-docs id1,id2] [--dump-router]\n"
        "       [--max-tokens-per-doc N]\n");
    exit(2);
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path, manifest, out_dir;
    int n_ctx = 32768, n_ubatch = 2048, n_threads = 16, max_tok = 0;
    std::set<std::string> x_docs;
    bool dump_router = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage(); return argv[++i]; };
        if (a == "-m") model_path = next();
        else if (a == "--manifest") manifest = next();
        else if (a == "--out") out_dir = next();
        else if (a == "--ctx") n_ctx = std::stoi(next());
        else if (a == "--ubatch") n_ubatch = std::stoi(next());
        else if (a == "--threads") n_threads = std::stoi(next());
        else if (a == "--max-tokens-per-doc") max_tok = std::stoi(next());
        else if (a == "--dump-router") dump_router = true;
        else if (a == "--x-docs") {
            std::stringstream ss(next());
            std::string s;
            while (std::getline(ss, s, ',')) if (!s.empty()) x_docs.insert(s);
        } else usage();
    }
    if (model_path.empty() || manifest.empty() || out_dir.empty()) usage();

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    // Weight repacking copies ~7 GB of experts into anonymous memory; keep every
    // weight file-backed so only the page cache grows under the unit's memory cap.
    mp.use_extra_bufts = false;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    Capture cap;
    cap.n_layer = llama_model_n_layer(model);
    cap.topk.resize(cap.n_layer);
    cap.w.resize(cap.n_layer);
    cap.x.resize(cap.n_layer);
    cap.seen_topk.assign(cap.n_layer, 0);
    cap.seen_w.assign(cap.n_layer, 0);
    cap.seen_x.assign(cap.n_layer, 0);
    cap.router.resize(cap.n_layer);
    cap.router_done.assign(cap.n_layer, 0);
    cap.want_router = dump_router;

    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_ubatch;
    cp.n_ubatch = n_ubatch;
    cp.n_seq_max = 1;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = &cap;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context init failed\n"); return 1; }

    // manifest
    struct Doc { std::string id, domain, path; };
    std::vector<Doc> docs;
    {
        std::ifstream f(manifest);
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::stringstream ss(line);
            Doc d;
            std::getline(ss, d.id, '\t');
            std::getline(ss, d.domain, '\t');
            std::getline(ss, d.path, '\t');
            if (d.path.empty()) { fprintf(stderr, "bad manifest line: %s\n", line.c_str()); return 1; }
            docs.push_back(d);
        }
    }

    FILE * index = fopen((out_dir + "/index.tsv").c_str(), "a");
    // Every token must be an output: otherwise the graph drops non-output rows before
    // the last layer and its FFN (and router) only sees the final token.
    std::vector<int8_t> all_out(n_ubatch, 1);
    long long total_tokens = 0;
    const auto t_run = std::chrono::steady_clock::now();

    for (const auto & d : docs) {
        const std::string base = out_dir + "/" + d.id;
        if (FILE * done = fopen((base + ".topk.u8").c_str(), "rb")) {  // resumable
            fclose(done);
            fprintf(stderr, "skip %s (exists)\n", d.id.c_str());
            continue;
        }
        const std::string text = read_file(d.path);
        std::vector<llama_token> toks(text.size() + 16);
        int n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), false, true);
        if (n < 0) { fprintf(stderr, "tokenize failed for %s\n", d.id.c_str()); return 1; }
        toks.resize(n);
        if (max_tok > 0 && (int) toks.size() > max_tok) toks.resize(max_tok);
        if ((int) toks.size() > n_ctx) toks.resize(n_ctx);
        const int T = (int) toks.size();
        if (T < 2) continue;

        cap.want_x = x_docs.count(d.id) > 0;
        llama_memory_clear(llama_get_memory(ctx), true);

        std::vector<uint8_t> out_topk;
        std::vector<ggml_fp16_t> out_w, out_x;
        out_topk.reserve((size_t) T * cap.n_layer * 8);
        out_w.reserve((size_t) T * cap.n_layer * 8);

        const auto t0 = std::chrono::steady_clock::now();
        for (int pos = 0; pos < T; pos += n_ubatch) {
            const int nb = std::min(n_ubatch, T - pos);
            std::fill(cap.seen_topk.begin(), cap.seen_topk.end(), 0);
            std::fill(cap.seen_w.begin(), cap.seen_w.end(), 0);
            std::fill(cap.seen_x.begin(), cap.seen_x.end(), 0);
            cap.ub_tokens = -1;
            llama_batch b = llama_batch_get_one(toks.data() + pos, nb);
            b.logits = all_out.data();
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed at %s pos %d\n", d.id.c_str(), pos); return 1; }

            const int k = cap.k;
            for (int il = 0; il < cap.n_layer; ++il) {
                if (cap.seen_topk[il] != 1 || cap.seen_w[il] != 1) {
                    fprintf(stderr, "layer %d: topk seen %d, weights seen %d (expected 1 each)\n", il, cap.seen_topk[il], cap.seen_w[il]);
                    return 1;
                }
                if ((int) cap.topk[il].size() != k * nb || (int) cap.w[il].size() != k * nb) {
                    fprintf(stderr, "layer %d: size mismatch topk %zu w %zu expected %d\n", il, cap.topk[il].size(), cap.w[il].size(), k * nb);
                    return 1;
                }
                if (cap.want_x && (cap.seen_x[il] != 1 || (int64_t) cap.x[il].size() != (int64_t) cap.d * nb)) {
                    fprintf(stderr, "layer %d: router input missing or wrong size\n", il);
                    return 1;
                }
            }
            // reorder to [token][layer][k]
            for (int j = 0; j < nb; ++j) {
                for (int il = 0; il < cap.n_layer; ++il) {
                    for (int s = 0; s < k; ++s) {
                        const int32_t e = cap.topk[il][(size_t) j * k + s];
                        if (e < 0 || e > 255) { fprintf(stderr, "expert id %d out of u8 range\n", e); return 1; }
                        out_topk.push_back((uint8_t) e);
                        out_w.push_back(ggml_fp32_to_fp16(cap.w[il][(size_t) j * k + s]));
                    }
                    if (cap.want_x) {
                        const float * xv = cap.x[il].data() + (size_t) j * cap.d;
                        for (int q = 0; q < cap.d; ++q) out_x.push_back(ggml_fp32_to_fp16(xv[q]));
                    }
                }
            }
        }
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        write_vec(base + ".tok.i32", std::vector<int32_t>(toks.begin(), toks.end()));
        write_vec(base + ".w.f16", out_w);
        if (cap.want_x) write_vec(base + ".x.f16", out_x);
        write_vec(base + ".topk.u8", out_topk);  // written last: marks the doc complete
        fprintf(index, "%s\t%s\t%d\t%d\n", d.id.c_str(), d.domain.c_str(), T, cap.want_x ? 1 : 0);
        fflush(index);
        total_tokens += T;
        fprintf(stderr, "%s [%s] T=%d %.1fs (%.0f tok/s)\n", d.id.c_str(), d.domain.c_str(), T, secs, T / secs);
    }
    fclose(index);

    // Router weights, k and d are captured during decode; a resumed run that skipped
    // every document has none of them, so it keeps the files the earlier run wrote.
    if (total_tokens == 0) {
        const bool have_meta = std::ifstream(out_dir + "/meta.json").good();
        fprintf(stderr, "nothing decoded this run; %s\n", have_meta ? "keeping existing meta.json" : "no meta.json either");
        llama_free(ctx);
        llama_model_free(model);
        return have_meta ? 0 : 1;
    }

    if (dump_router) {
        for (int il = 0; il < cap.n_layer; ++il) {
            if (!cap.router_done[il]) { fprintf(stderr, "router %d not captured\n", il); return 1; }
        }
        FILE * f = fopen((out_dir + "/router_w.f32").c_str(), "wb");
        for (int il = 0; il < cap.n_layer; ++il) fwrite(cap.router[il].data(), sizeof(float), cap.router[il].size(), f);
        fclose(f);
    }
    {
        FILE * f = fopen((out_dir + "/meta.json").c_str(), "w");
        fprintf(f, "{\"n_layer\": %d, \"k\": %d, \"n_expert\": %d, \"d\": %d, \"model\": \"%s\"}\n",
                cap.n_layer, cap.k, cap.n_expert, cap.d, model_path.c_str());
        fclose(f);
    }
    const double run_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_run).count();
    fprintf(stderr, "done: %lld tokens in %.0fs\n", total_tokens, run_s);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
