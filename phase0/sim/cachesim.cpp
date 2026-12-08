// cachesim: replay MoE routing traces against expert-cache policies.
//
// Reads trace_router output (index.tsv, <id>.topk.u8, <id>.w.f16). Documents are split
// by order in a seeded shuffle: even positions train (used only to rank experts for
// the static policies), odd positions form the test stream every policy is scored on.
// Documents in the test stream are concatenated, so cache state carries across
// conversations as it would on one machine.
//
// Units: one cache slot holds one expert (all experts are the same size).
// Output: one JSON object on stdout.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int L = 40, K = 8, E = 256;

struct Doc {
    std::string id, domain;
    int T = 0;
    std::vector<uint8_t> topk;  // [T][L][K]
    std::vector<float> w;       // [T][L][K] normalized within (token, layer)
};

float half_to_float(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            int ee = -1; uint32_t mm = m;
            do { ee++; mm <<= 1; } while (!(mm & 0x400));
            f = s | ((uint32_t) (127 - 15 - ee) << 23) | ((mm & 0x3ff) << 13);
        }
    } else if (e == 31) f = s | 0x7f800000u | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float out; memcpy(&out, &f, 4); return out;
}

std::vector<char> read_all(const std::string & p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot read %s\n", p.c_str()); exit(1); }
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// One access stream: expert ids (layer*E + e), token boundaries, domain per token.
struct Stream {
    std::vector<uint16_t> ids;
    std::vector<uint32_t> tok_start;  // index into ids where each token begins
    std::vector<uint16_t> tok_domain;
    std::vector<std::string> domains;
    uint32_t n_tokens() const { return (uint32_t) tok_start.size(); }
    uint32_t tok_end(uint32_t t) const { return t + 1 < tok_start.size() ? tok_start[t + 1] : (uint32_t) ids.size(); }
};

Stream build_stream(const std::vector<const Doc *> & docs, float min_w, double & avg_k) {
    Stream s;
    std::map<std::string, int> dom;
    uint64_t kept = 0, slots = 0;
    for (const Doc * d : docs) {
        if (!dom.count(d->domain)) { dom[d->domain] = (int) s.domains.size(); s.domains.push_back(d->domain); }
        for (int t = 0; t < d->T; ++t) {
            s.tok_start.push_back((uint32_t) s.ids.size());
            s.tok_domain.push_back((uint16_t) dom[d->domain]);
            for (int l = 0; l < L; ++l) {
                const size_t base = ((size_t) t * L + l) * K;
                float best = -1; int best_s = 0;
                for (int k = 0; k < K; ++k) if (d->w[base + k] > best) { best = d->w[base + k]; best_s = k; }
                for (int k = 0; k < K; ++k) {
                    if (k != best_s && d->w[base + k] < min_w) continue;
                    s.ids.push_back((uint16_t) (l * E + d->topk[base + k]));
                    kept++;
                }
                slots += K;
            }
        }
    }
    avg_k = slots ? (double) kept / slots * K : 0;
    return s;
}

struct Result {
    uint64_t hits = 0, accesses = 0;
    std::vector<uint64_t> dom_hits, dom_acc;
    std::vector<uint16_t> miss_per_token;
    // layer_hist[m]: (token, layer) steps with exactly m expert misses; per domain too
    std::vector<uint64_t> layer_hist;
    std::vector<std::vector<uint64_t>> dom_layer_hist;
};

Result make_result(const Stream & s) {
    Result r;
    r.dom_hits.assign(s.domains.size(), 0);
    r.dom_acc.assign(s.domains.size(), 0);
    r.layer_hist.assign(K + 1, 0);
    r.dom_layer_hist.assign(s.domains.size(), std::vector<uint64_t>(K + 1, 0));
    return r;
}

void finish_token(Result & r, uint32_t misses, std::vector<uint8_t> & lmiss, int dom) {
    r.miss_per_token.push_back((uint16_t) std::min<uint32_t>(misses, 65535));
    for (auto & m : lmiss) {
        const int b = std::min<int>(m, K);
        r.layer_hist[b]++;
        r.dom_layer_hist[dom][b]++;
        m = 0;
    }
}

// ---- policies -------------------------------------------------------------------

Result run_lru(const Stream & s, int cap, const std::vector<char> * pinned, int per_layer) {
    const int N = L * E;
    Result r = make_result(s);
    std::vector<uint8_t> lmiss(L, 0);
    // per_layer > 0: separate LRU per layer with that capacity
    const int lists = per_layer > 0 ? L : 1;
    std::vector<int> prev(N, -1), next(N, -1), head(lists, -1), tail(lists, -1), size(lists, 0);
    std::vector<char> in(N, 0);
    auto list_of = [&](int id) { return per_layer > 0 ? id / E : 0; };
    auto unlink = [&](int id) {
        const int li = list_of(id);
        if (prev[id] >= 0) next[prev[id]] = next[id]; else head[li] = next[id];
        if (next[id] >= 0) prev[next[id]] = prev[id]; else tail[li] = prev[id];
        prev[id] = next[id] = -1;
    };
    auto push_front = [&](int id) {
        const int li = list_of(id);
        prev[id] = -1; next[id] = head[li];
        if (head[li] >= 0) prev[head[li]] = id; else tail[li] = id;
        head[li] = id;
    };
    for (uint32_t t = 0; t < s.n_tokens(); ++t) {
        uint32_t misses = 0;
        const int dom = s.tok_domain[t];
        for (uint32_t i = s.tok_start[t]; i < s.tok_end(t); ++i) {
            const int id = s.ids[i];
            r.accesses++; r.dom_acc[dom]++;
            if (pinned && (*pinned)[id]) { r.hits++; r.dom_hits[dom]++; continue; }
            if (in[id]) { r.hits++; r.dom_hits[dom]++; unlink(id); push_front(id); continue; }
            misses++; lmiss[id / E]++;
            if (cap <= 0) continue;
            const int li = list_of(id);
            const int lcap = per_layer > 0 ? per_layer : cap;
            if (size[li] >= lcap) { const int v = tail[li]; unlink(v); in[v] = 0; size[li]--; }
            in[id] = 1; push_front(id); size[li]++;
        }
        finish_token(r, misses, lmiss, dom);
    }
    return r;
}

Result run_lfu_decay(const Stream & s, int cap, double half_life_tokens) {
    const int N = L * E;
    Result r = make_result(s);
    std::vector<uint8_t> lmiss(L, 0);
    // score_i = sum over accesses of 2^((t_access - t_now)/h); kept in a time-inflated
    // domain (score * 2^(t_now/h)) so it only grows; rebased when it gets large.
    std::vector<double> score(N, 0.0);
    std::vector<char> in(N, 0);
    using P = std::pair<double, int>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> heap;
    int size = 0;
    double inflate = 1.0;
    const double step = std::pow(2.0, 1.0 / half_life_tokens);
    for (uint32_t t = 0; t < s.n_tokens(); ++t) {
        inflate *= step;
        if (inflate > 1e200) {  // rebase every score and rebuild the heap
            for (auto & x : score) x /= inflate;
            inflate = 1.0;
            heap = decltype(heap)();
            for (int id = 0; id < N; ++id) if (in[id]) heap.push({score[id], id});
        }
        uint32_t misses = 0;
        const int dom = s.tok_domain[t];
        for (uint32_t i = s.tok_start[t]; i < s.tok_end(t); ++i) {
            const int id = s.ids[i];
            r.accesses++; r.dom_acc[dom]++;
            score[id] += inflate;
            if (in[id]) { r.hits++; r.dom_hits[dom]++; heap.push({score[id], id}); continue; }
            misses++; lmiss[id / E]++;
            if (size >= cap) {
                while (true) {
                    const P top = heap.top(); heap.pop();
                    if (in[top.second] && top.first == score[top.second]) { in[top.second] = 0; size--; break; }
                }
            }
            in[id] = 1; size++; heap.push({score[id], id});
        }
        finish_token(r, misses, lmiss, dom);
    }
    return r;
}

Result run_belady(const Stream & s, int cap) {
    const int N = L * E;
    Result r = make_result(s);
    std::vector<uint8_t> lmiss(L, 0);
    const uint32_t M = (uint32_t) s.ids.size();
    std::vector<uint32_t> next_use(M);
    std::vector<uint32_t> last(N, UINT32_MAX);
    for (uint32_t i = M; i-- > 0;) { next_use[i] = last[s.ids[i]]; last[s.ids[i]] = i; }
    std::vector<char> in(N, 0);
    std::vector<uint32_t> cur_next(N, 0);
    std::priority_queue<std::pair<uint32_t, int>> heap;  // max next use
    int size = 0;
    for (uint32_t t = 0; t < s.n_tokens(); ++t) {
        uint32_t misses = 0;
        const int dom = s.tok_domain[t];
        for (uint32_t i = s.tok_start[t]; i < s.tok_end(t); ++i) {
            const int id = s.ids[i];
            r.accesses++; r.dom_acc[dom]++;
            if (in[id]) {
                r.hits++; r.dom_hits[dom]++;
            } else {
                misses++; lmiss[id / E]++;
                if (size >= cap) {
                    while (true) {
                        auto top = heap.top(); heap.pop();
                        if (in[top.second] && cur_next[top.second] == top.first) { in[top.second] = 0; size--; break; }
                    }
                }
                in[id] = 1; size++;
            }
            cur_next[id] = next_use[i];
            heap.push({next_use[i], id});
        }
        finish_token(r, misses, lmiss, dom);
    }
    return r;
}

std::vector<char> top_pinned(const std::vector<uint64_t> & freq, int n) {
    std::vector<int> order(freq.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return freq[a] > freq[b]; });
    std::vector<char> pinned(freq.size(), 0);
    for (int i = 0; i < n && i < (int) order.size(); ++i) pinned[order[i]] = 1;
    return pinned;
}

// ---- reporting ------------------------------------------------------------------

void print_result(const char * policy, int cap, double param, const Result & r, const Stream & s, bool & first) {
    std::vector<uint16_t> m = r.miss_per_token;
    std::sort(m.begin(), m.end());
    auto pct = [&](double p) { return m.empty() ? 0 : m[std::min(m.size() - 1, (size_t) (p * m.size()))]; };
    double mean = 0; for (auto v : r.miss_per_token) mean += v; mean /= std::max<size_t>(1, r.miss_per_token.size());
    printf("%s    {\"policy\": \"%s\", \"capacity\": %d, \"param\": %g, \"hit_rate\": %.5f, \"miss_mean\": %.3f, "
           "\"miss_p50\": %d, \"miss_p90\": %d, \"miss_p99\": %d, \"by_domain\": {",
           first ? "" : ",\n", policy, cap, param, (double) r.hits / std::max<uint64_t>(1, r.accesses), mean,
           pct(0.5), pct(0.9), pct(0.99));
    for (size_t d = 0; d < s.domains.size(); ++d)
        printf("%s\"%s\": %.5f", d ? ", " : "", s.domains[d].c_str(), (double) r.dom_hits[d] / std::max<uint64_t>(1, r.dom_acc[d]));
    auto hist = [](const std::vector<uint64_t> & h) {
        printf("[");
        for (size_t m = 0; m < h.size(); ++m) printf("%s%llu", m ? ", " : "", (unsigned long long) h[m]);
        printf("]");
    };
    printf("}, \"domain_accesses\": {");
    for (size_t d = 0; d < s.domains.size(); ++d)
        printf("%s\"%s\": %llu", d ? ", " : "", s.domains[d].c_str(), (unsigned long long) r.dom_acc[d]);
    printf("}, \"layer_miss_hist\": ");
    hist(r.layer_hist);
    printf(", \"by_domain_layer_miss_hist\": {");
    for (size_t d = 0; d < s.domains.size(); ++d) {
        printf("%s\"%s\": ", d ? ", " : "", s.domains[d].c_str());
        hist(r.dom_layer_hist[d]);
    }
    printf("}}");
    first = false;
}

void usage() {
    fprintf(stderr,
        "usage: cachesim --trace DIR --caps 1024,2048,... [--seed 7] [--min-weight 0] [--half-life 2000]\n"
        "                [--prefill-chunks 16,64,256,1024,2048] [--pinned-caps 1580,3672]\n");
    exit(2);
}

std::vector<int> parse_list(const std::string & s) {
    std::vector<int> v; std::stringstream ss(s); std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) v.push_back(std::stoi(x));
    return v;
}

}  // namespace

int main(int argc, char ** argv) {
    std::string dir;
    std::vector<int> caps, chunks = {16, 64, 256, 1024, 2048}, pinned_caps;
    int seed = 7;
    float min_w = 0.0f;
    double half_life = 2000.0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage(); return argv[++i]; };
        if (a == "--trace") dir = next();
        else if (a == "--caps") caps = parse_list(next());
        else if (a == "--seed") seed = std::stoi(next());
        else if (a == "--min-weight") min_w = std::stof(next());
        else if (a == "--half-life") half_life = std::stod(next());
        else if (a == "--prefill-chunks") chunks = parse_list(next());
        else if (a == "--pinned-caps") pinned_caps = parse_list(next());
        else usage();
    }
    if (dir.empty() || caps.empty()) usage();

    // meta
    {
        std::string meta(read_all(dir + "/meta.json").data());
        auto get = [&](const char * key, int def) {
            auto p = meta.find(std::string("\"") + key + "\"");
            if (p == std::string::npos) return def;
            const int v = atoi(meta.c_str() + meta.find(':', p) + 1);
            return v > 0 ? v : def;
        };
        L = get("n_layer", 40); K = get("k", 8); E = get("n_expert", 256);
    }

    std::vector<Doc> docs;
    {
        std::ifstream f(dir + "/index.tsv");
        std::string line;
        while (std::getline(f, line)) {
            std::stringstream ss(line);
            Doc d; std::string T;
            std::getline(ss, d.id, '\t'); std::getline(ss, d.domain, '\t'); std::getline(ss, T, '\t');
            d.T = std::stoi(T);
            auto tk = read_all(dir + "/" + d.id + ".topk.u8");
            auto wr = read_all(dir + "/" + d.id + ".w.f16");
            const size_t n = (size_t) d.T * L * K;
            if (tk.size() != n || wr.size() != n * 2) { fprintf(stderr, "size mismatch in %s\n", d.id.c_str()); return 1; }
            d.topk.assign(tk.begin(), tk.end());
            d.w.resize(n);
            for (size_t i = 0; i < n; i += K) {
                float sum = 0;
                for (int k = 0; k < K; ++k) { uint16_t h; memcpy(&h, wr.data() + 2 * (i + k), 2); d.w[i + k] = half_to_float(h); sum += d.w[i + k]; }
                for (int k = 0; k < K; ++k) d.w[i + k] = sum > 0 ? d.w[i + k] / sum : 1.0f / K;
            }
            docs.push_back(std::move(d));
        }
    }
    std::vector<int> order(docs.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<const Doc *> train, test;
    for (size_t i = 0; i < order.size(); ++i) (i % 2 ? test : train).push_back(&docs[order[i]]);

    double avg_k_test = 0, avg_k_train = 0;
    const Stream st = build_stream(test, min_w, avg_k_test);
    const Stream tr = build_stream(train, min_w, avg_k_train);
    std::vector<uint64_t> freq(L * E, 0);
    for (auto id : tr.ids) freq[id]++;

    uint64_t train_tokens = tr.n_tokens(), test_tokens = st.n_tokens();
    printf("{\n  \"layers\": %d, \"k\": %d, \"experts\": %d, \"seed\": %d, \"min_weight\": %g, \"avg_k\": %.4f,\n"
           "  \"train_docs\": %zu, \"train_tokens\": %llu, \"test_docs\": %zu, \"test_tokens\": %llu,\n  \"runs\": [\n",
           L, K, E, seed, min_w, avg_k_test, train.size(), (unsigned long long) train_tokens, test.size(),
           (unsigned long long) test_tokens);
    bool first = true;
    for (int cap : caps) {
        print_result("lru", cap, 0, run_lru(st, cap, nullptr, 0), st, first);
        print_result("lru_per_layer", cap, 0, run_lru(st, cap, nullptr, std::max(1, cap / L)), st, first);
        print_result("lfu_decay", cap, half_life, run_lfu_decay(st, cap, half_life), st, first);
        const auto pinned = top_pinned(freq, cap);
        print_result("static", cap, 1.0, run_lru(st, 0, &pinned, 0), st, first);
        for (double f : {0.5, 0.75}) {
            const int np = (int) (cap * f);
            const auto p = top_pinned(freq, np);
            print_result("static_lru", cap, f, run_lru(st, cap - np, &p, 0), st, first);
        }
        print_result("belady", cap, 0, run_belady(st, cap), st, first);
        fflush(stdout);
    }
    printf("\n  ],\n");

    // temporal overlap: share of (token, layer) experts that token t-1 also used in that layer
    {
        uint64_t same = 0, total = 0;
        for (const Doc * d : test) {
            for (int t = 1; t < d->T; ++t) for (int l = 0; l < L; ++l) {
                const uint8_t * a = &d->topk[((size_t) t * L + l) * K];
                const uint8_t * b = &d->topk[((size_t) (t - 1) * L + l) * K];
                for (int i = 0; i < K; ++i) { total++; for (int j = 0; j < K; ++j) if (a[i] == b[j]) { same++; break; } }
            }
        }
        printf("  \"temporal_overlap_prev_token\": %.5f,\n", (double) same / std::max<uint64_t>(1, total));
    }

    // weight mass by rank (normalized top-8 weights, sorted descending)
    {
        std::vector<double> mass(K, 0); uint64_t n = 0;
        for (const Doc * d : test) for (size_t i = 0; i + K <= d->w.size(); i += K) {
            float v[64]; std::copy(d->w.begin() + i, d->w.begin() + i + K, v);
            std::sort(v, v + K, std::greater<float>());
            for (int k = 0; k < K; ++k) mass[k] += v[k];
            n++;
        }
        printf("  \"weight_mass_by_rank\": [");
        for (int k = 0; k < K; ++k) printf("%s%.5f", k ? ", " : "", mass[k] / std::max<uint64_t>(1, n));
        printf("],\n");
    }

    // prefill: experts touched per layer per chunk, and how many fall outside a pinned set
    printf("  \"prefill\": [");
    bool pf_first = true;
    std::vector<int> pcaps = pinned_caps; pcaps.insert(pcaps.begin(), 0);
    for (int chunk : chunks) {
        for (int pc : pcaps) {
            const auto pinned = top_pinned(freq, pc);
            uint64_t uni = 0, outside = 0, nchunks = 0, ntok = 0;
            std::vector<char> seen(E);
            for (const Doc * d : test) {
                for (int t0 = 0; t0 < d->T; t0 += chunk) {
                    const int t1 = std::min(d->T, t0 + chunk);
                    for (int l = 0; l < L; ++l) {
                        std::fill(seen.begin(), seen.end(), 0);
                        for (int t = t0; t < t1; ++t) for (int k = 0; k < K; ++k) {
                            const int e = d->topk[((size_t) t * L + l) * K + k];
                            if (!seen[e]) { seen[e] = 1; uni++; if (!pinned[l * E + e]) outside++; }
                        }
                    }
                    nchunks++; ntok += t1 - t0;
                }
            }
            printf("%s\n    {\"chunk\": %d, \"pinned\": %d, \"experts_per_chunk\": %.1f, \"loads_per_chunk\": %.1f, "
                   "\"loads_per_token\": %.3f}", pf_first ? "" : ",", chunk, pc, (double) uni / nchunks,
                   (double) outside / nchunks, (double) outside / ntok);
            pf_first = false;
        }
    }
    printf("\n  ]\n}\n");
    return 0;
}
