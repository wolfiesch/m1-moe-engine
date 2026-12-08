// Teacher-forced full-vocabulary logit stream from a GGUF model through the public libllama C API.
//
// One process, one model load. For every prompt in the prompt file the locked token ids are decoded as ONE batch (one
// ubatch, no retokenisation, no sampling) and the fp32 logits row of every requested eval position is written to stdout
// as a framed binary record. Nothing is stored here: the consumer (udq4_kl.py) reduces each row as it arrives, so the
// full logit matrix never exists on disk. stderr carries one JSON object per line (load, per-prompt timing, end).
//
// Modes
//   logits    (default)  --model FIRST_SHARD --prompts FILE [--threads N] [--n-batch N]
//   tokenize             --model FIRST_SHARD --texts FILE     vocab only; one `name hex(utf8)` per line -> `name id id ...`
//   vocab                --model FIRST_SHARD                  vocab only; `id hex(token text) attr` per id
//
// Prompt file (text):
//   M1PROMPTS 1
//   <n_prompts>
//   then per prompt:  <name> <n_tokens> <n_eval>\n<ids...>\n<eval positions...>
//
// Row record (little endian): u32 'ROW1', u32 prompt index in file order, u32 position, u32 n_vocab, n_vocab * f32.
// End record: u32 'DONE', u32 rows written.
#include "llama.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Prompt {
    std::string name;
    std::vector<llama_token> ids;
    std::vector<int32_t> eval;
};

constexpr uint32_t MAGIC_ROW = 0x31574f52u;   // "ROW1"
constexpr uint32_t MAGIC_DONE = 0x454e4f44u;  // "DONE"

[[noreturn]] void die(const std::string & msg) {
    fprintf(stderr, "{\"event\":\"error\",\"message\":\"%s\"}\n", msg.c_str());
    exit(2);
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::vector<Prompt> read_prompts(const std::string & path) {
    std::ifstream f(path);
    if (!f) die("cannot open prompt file " + path);
    std::string magic;
    int version = 0, n = 0;
    f >> magic >> version >> n;
    if (magic != "M1PROMPTS" || version != 1 || n <= 0) die("bad prompt file header");
    std::vector<Prompt> out(n);
    for (auto & p : out) {
        size_t nt = 0, ne = 0;
        f >> p.name >> nt >> ne;
        p.ids.resize(nt);
        for (auto & v : p.ids) f >> v;
        p.eval.resize(ne);
        for (auto & v : p.eval) f >> v;
        if (!f) die("truncated prompt file at " + p.name);
        for (size_t i = 0; i < ne; i++) {
            if (p.eval[i] < 0 || (size_t) p.eval[i] >= nt) die("eval position out of range in " + p.name);
            if (i && p.eval[i] <= p.eval[i - 1]) die("eval positions not strictly increasing in " + p.name);
        }
    }
    return out;
}

std::string hex_encode(const char * s, size_t n) {
    static const char * d = "0123456789abcdef";
    std::string o;
    o.reserve(2 * n);
    for (size_t i = 0; i < n; i++) {
        o.push_back(d[(uint8_t) s[i] >> 4]);
        o.push_back(d[(uint8_t) s[i] & 15]);
    }
    return o;
}

std::string hex_decode(const std::string & h) {
    if (h.size() % 2) die("odd hex length");
    std::string o;
    o.reserve(h.size() / 2);
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        die("bad hex digit");
    };
    for (size_t i = 0; i < h.size(); i += 2) o.push_back((char) ((nib(h[i]) << 4) | nib(h[i + 1])));
    return o;
}

llama_model * load_model(const std::string & path, bool vocab_only) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.vocab_only = vocab_only;
    llama_model * m = llama_model_load_from_file(path.c_str(), mp);
    if (!m) die("llama_model_load_from_file failed for " + path);
    return m;
}

int run_vocab(const std::string & model_path) {
    llama_model * model = load_model(model_path, true);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    int32_t n = llama_vocab_n_tokens(vocab);
    printf("n_vocab %d\n", n);
    for (int32_t i = 0; i < n; i++) {
        const char * t = llama_vocab_get_text(vocab, i);
        printf("%d %s %d\n", i, hex_encode(t, strlen(t)).c_str(), (int) llama_vocab_get_attr(vocab, i));
    }
    llama_model_free(model);
    return 0;
}

int run_tokenize(const std::string & model_path, const std::string & texts_path) {
    llama_model * model = load_model(model_path, true);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::ifstream f(texts_path);
    if (!f) die("cannot open texts file");
    std::string name, hex;
    while (f >> name >> hex) {
        std::string text = hex_decode(hex);
        std::vector<llama_token> toks(text.size() + 16);
        int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), false, true);
        if (n < 0) die("tokenize overflow for " + name);
        printf("%s", name.c_str());
        for (int32_t i = 0; i < n; i++) printf(" %d", toks[i]);
        printf("\n");
    }
    llama_model_free(model);
    return 0;
}

int run_logits(const std::string & model_path, const std::string & prompts_path, int threads, int n_batch) {
    std::vector<Prompt> prompts = read_prompts(prompts_path);
    size_t max_tokens = 0, max_eval = 0;
    for (auto & p : prompts) {
        max_tokens = std::max(max_tokens, p.ids.size());
        max_eval = std::max(max_eval, p.eval.size());
    }
    if ((size_t) n_batch < max_tokens) die("--n-batch smaller than the longest prompt: a prompt must be one ubatch");

    double t0 = now_s();
    llama_backend_init();
    llama_model * model = load_model(model_path, false);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) n_batch;
    cp.n_batch = (uint32_t) n_batch;
    cp.n_ubatch = (uint32_t) n_batch;
    cp.n_seq_max = 1;
    cp.n_outputs_max = (uint32_t) max_eval;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.embeddings = false;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) die("llama_init_from_model failed");

    char desc[256];
    llama_model_desc(model, desc, sizeof desc);
    fprintf(stderr,
            "{\"event\":\"load\",\"seconds\":%.2f,\"n_vocab\":%d,\"model_desc\":\"%s\",\"model_size\":%llu,\"n_params\":%llu,"
            "\"n_ctx\":%u,\"n_batch\":%u,\"n_ubatch\":%u,\"n_outputs_max\":%u,\"threads\":%d,\"type_k\":%d,\"type_v\":%d,"
            "\"flash_attn_type\":%d,\"n_prompts\":%zu,\"max_tokens\":%zu,\"max_eval\":%zu}\n",
            now_s() - t0, n_vocab, desc, (unsigned long long) llama_model_size(model),
            (unsigned long long) llama_model_n_params(model), llama_n_ctx(ctx), cp.n_batch, cp.n_ubatch, cp.n_outputs_max, threads,
            (int) cp.type_k, (int) cp.type_v, (int) cp.flash_attn_type, prompts.size(), max_tokens, max_eval);
    fprintf(stderr, "{\"event\":\"system_info\",\"text\":\"%s\"}\n", llama_print_system_info());

    llama_batch batch = llama_batch_init((int32_t) max_tokens, 0, 1);
    uint32_t rows_written = 0;
    for (size_t pi = 0; pi < prompts.size(); pi++) {
        const Prompt & p = prompts[pi];
        llama_memory_clear(llama_get_memory(ctx), true);
        batch.n_tokens = (int32_t) p.ids.size();
        for (int32_t i = 0; i < batch.n_tokens; i++) {
            if (p.ids[i] < 0 || p.ids[i] >= n_vocab) die("token id out of vocabulary in " + p.name);
            batch.token[i] = p.ids[i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 0;
        }
        for (int32_t e : p.eval) batch.logits[e] = 1;
        double t1 = now_s();
        int32_t rc = llama_decode(ctx, batch);
        double dt = now_s() - t1;
        if (rc != 0) die("llama_decode returned " + std::to_string(rc) + " for " + p.name);
        for (int32_t e : p.eval) {
            const float * row = llama_get_logits_ith(ctx, e);
            if (!row) die("no logits row for " + p.name + " position " + std::to_string(e));
            uint32_t hdr[4] = {MAGIC_ROW, (uint32_t) pi, (uint32_t) e, (uint32_t) n_vocab};
            if (fwrite(hdr, sizeof hdr, 1, stdout) != 1 || fwrite(row, sizeof(float), (size_t) n_vocab, stdout) != (size_t) n_vocab)
                die("stdout write failed");
            rows_written++;
        }
        fflush(stdout);
        fprintf(stderr, "{\"event\":\"prompt\",\"index\":%zu,\"name\":\"%s\",\"n_tokens\":%zu,\"n_eval\":%zu,\"decode_seconds\":%.2f}\n", pi,
                p.name.c_str(), p.ids.size(), p.eval.size(), dt);
    }
    uint32_t end[2] = {MAGIC_DONE, rows_written};
    fwrite(end, sizeof end, 1, stdout);
    fflush(stdout);
    fprintf(stderr, "{\"event\":\"end\",\"rows\":%u,\"total_seconds\":%.2f}\n", rows_written, now_s() - t0);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    std::string mode = "logits", model, prompts, texts;
    int threads = 32, n_batch = 3072;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) die("missing value for " + a);
            return argv[++i];
        };
        if (a == "--mode") mode = val();
        else if (a == "--model") model = val();
        else if (a == "--prompts") prompts = val();
        else if (a == "--texts") texts = val();
        else if (a == "--threads") threads = atoi(val().c_str());
        else if (a == "--n-batch") n_batch = atoi(val().c_str());
        else die("unknown argument " + a);
    }
    if (model.empty()) die("--model is required");
    if (mode == "vocab") return run_vocab(model);
    if (mode == "tokenize") {
        if (texts.empty()) die("--texts is required");
        return run_tokenize(model, texts);
    }
    if (mode == "logits") {
        if (prompts.empty()) die("--prompts is required");
        return run_logits(model, prompts, threads, n_batch);
    }
    die("unknown --mode " + mode);
}
