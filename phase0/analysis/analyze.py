# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "pyyaml>=6", "tqdm>=4"]
# ///
"""Phase 0 analysis: model byte accounting, pre-gating accuracy, and hardware speed models.

Run with PYTHONPATH pointing at llama.cpp/gguf-py (the checkout that knows qwen4exp).

  analyze.py params   --gguf PART1.gguf [--gguf PART2.gguf]      -> params.json
  analyze.py pregate  --trace DIR [--gguf PART1.gguf]           -> pregate.json
  analyze.py speed    --params params.json --sim sim.json [...] [--probe m1-probe.json]
                       [--m4-probe m4-probe.json]              -> speed.json
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# params: classify every tensor in the GGUF and count parameters per class


def classify(name: str, trunk_layers: int) -> str:
    is_block = name.startswith("blk.")
    # The MTP suffix contains full blocks, not just the tensors named nextn.
    if (is_block and int(name.split(".", 2)[1]) >= trunk_layers) or "nextn" in name or ".mtp" in name:
        return "mtp"
    if name.startswith("per_layer_token_embd"):
        return "engram_table"
    if name.startswith("token_embd"):
        return "embedding"
    if name.startswith("output.") or name == "output.weight":
        return "lm_head"
    if "_exps" in name:
        return "routed_experts"
    if "_shexp" in name:
        return "shared_expert"
    if "ffn_gate_inp" in name:
        return "router"
    if ".hc_" in name or name.startswith("hc_"):
        return "hyper_connections"
    if ".ple_" in name:
        return "engram_fusion"
    if is_block:
        return "mixer_and_norms"
    return "other"


def cmd_params(args: argparse.Namespace) -> None:
    from gguf import GGUFReader

    classes: dict[str, dict] = {}
    meta: dict[str, object] = {}
    # Only the first shard carries architecture metadata. Resolve the trunk
    # boundary before classifying tensors from any shard.
    readers = [GGUFReader(path) for path in args.gguf]
    for r in readers:
        for f in r.fields.values():
            if f.name == "general.architecture":
                meta[f.name] = f.contents()
            if f.name.startswith(("general.", "tokenizer.")):
                continue
            try:
                v = f.contents()
            except Exception:  # noqa: BLE001 - some field types have no python view
                continue
            if isinstance(v, list) and len(v) > 64:
                v = f"<list len={len(v)}>"
            meta[f.name] = v

    arch = str(meta["general.architecture"])
    trunk_layers = int(meta[f"{arch}.block_count"]) - int(meta.get(f"{arch}.nextn_predict_layers", 0))
    for r in readers:
        for t in r.tensors:
            c = classes.setdefault(classify(t.name, trunk_layers), {"params": 0, "bytes": 0, "tensors": 0, "types": {}})
            c["params"] += int(t.n_elements)
            c["bytes"] += int(t.n_bytes)
            c["tensors"] += 1
            tn = t.tensor_type.name
            c["types"][tn] = c["types"].get(tn, 0) + int(t.n_elements)
    out = {"meta": meta, "classes": classes, "arch": arch, "trunk_layers": trunk_layers}
    Path(args.out).write_text(json.dumps(out, indent=2, default=str))
    total = sum(c["params"] for c in classes.values())
    for k, c in sorted(classes.items(), key=lambda kv: -kv[1]["params"]):
        print(f"{k:18s} {c['params'] / 1e9:8.3f}B params {c['bytes'] / 1e9:8.3f} GB  {c['tensors']:4d} tensors  {c['types']}")
    print(f"{'total':18s} {total / 1e9:8.3f}B")


# ---------------------------------------------------------------------------
# pregate: how well does layer l+1's router, applied to layer l's router input,
# predict layer l+1's experts?


def cmd_pregate(args: argparse.Namespace) -> None:
    d = Path(args.trace)
    meta = json.loads((d / "meta.json").read_text())
    L, K, E, D = meta["n_layer"], meta["k"], meta["n_expert"], meta["d"]
    W = np.fromfile(d / "router_w.f32", dtype=np.float32).reshape(L, E, D)
    rows = [line.split("\t") for line in (d / "index.tsv").read_text().splitlines() if line.strip()]
    x_docs = [r for r in rows if r[3].strip() == "1"]
    if not x_docs:
        raise SystemExit("no documents with router inputs (.x.f16)")
    # Router input is the hyper-connection mix of streams normalized with layer l's
    # hc_ffn_norm gammas; the rescaled predictor swaps in layer l+1's (stream-mean) gammas.
    ratio = None
    if args.gguf:
        from gguf import GGUFReader

        g = {}
        for t in GGUFReader(args.gguf).tensors:
            parts = t.name.split(".")
            # blk.L (one past the last trunk layer) is the MTP block; it has no router here
            if len(parts) == 4 and parts[0] == "blk" and parts[2] == "hc_ffn_norm" and int(parts[1]) < L:
                g[int(parts[1])] = np.asarray(t.data, dtype=np.float32).reshape(-1, D).mean(axis=0)
        if len(g) == L:
            ratio = np.ones((L, D), dtype=np.float32)
            for l in range(L - 1):
                den = np.where(np.abs(g[l]) < 1e-6, 1.0, g[l])
                ratio[l] = g[l + 1] / den
        else:
            print(f"warning: found hc_ffn_norm for {len(g)}/{L} layers; skipping rescaled predictor")
    same_hit = np.zeros(L)
    next_hit8 = np.zeros(L)
    next_hit16 = np.zeros(L)
    next_hit8_rs = np.zeros(L)
    next_hit16_rs = np.zeros(L)
    n_tok = 0
    for doc_id, _domain, T, _ in x_docs:
        T = int(T)
        x = np.fromfile(d / f"{doc_id}.x.f16", dtype=np.float16).reshape(T, L, D).astype(np.float32)
        topk = np.fromfile(d / f"{doc_id}.topk.u8", dtype=np.uint8).reshape(T, L, K)
        for l in range(L):
            actual = topk[:, l, :]
            logits_same = x[:, l, :] @ W[l].T
            pred_same = np.argpartition(-logits_same, K - 1, axis=1)[:, :K]
            same_hit[l] += _overlap(pred_same, actual)
            if l + 1 < L:
                logits_next = x[:, l, :] @ W[l + 1].T
                # A partition at 16 alone does not rank the first eight of those 16.
                order = np.argpartition(-logits_next, (K - 1, 15), axis=1)
                actual_next = topk[:, l + 1, :]
                next_hit8[l + 1] += _overlap(order[:, :K], actual_next)
                next_hit16[l + 1] += _overlap(order[:, :16], actual_next)
                if ratio is not None:
                    order = np.argpartition(-((x[:, l, :] * ratio[l]) @ W[l + 1].T), (K - 1, 15), axis=1)
                    next_hit8_rs[l + 1] += _overlap(order[:, :K], actual_next)
                    next_hit16_rs[l + 1] += _overlap(order[:, :16], actual_next)
        n_tok += T
    denom = n_tok * K
    out = {
        "tokens": n_tok,
        "docs": [r[0] for r in x_docs],
        "same_layer_recall@8": float(same_hit.sum() / (denom * L)),
        "next_layer_recall@8": float(next_hit8[1:].sum() / (denom * (L - 1))),
        "next_layer_recall@16": float(next_hit16[1:].sum() / (denom * (L - 1))),
        "next_layer_recall@8_by_layer": [float(v / denom) for v in next_hit8],
    }
    if ratio is not None:
        out["next_layer_recall@8_rescaled"] = float(next_hit8_rs[1:].sum() / (denom * (L - 1)))
        out["next_layer_recall@16_rescaled"] = float(next_hit16_rs[1:].sum() / (denom * (L - 1)))
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if not k.endswith("by_layer")}, indent=2))


def _overlap(pred: np.ndarray, actual: np.ndarray) -> int:
    """Count actual experts present in pred, row by row."""
    hits = 0
    for p, a in zip(pred, actual, strict=True):
        hits += len(set(p.tolist()) & set(a.tolist()))
    return hits


# ---------------------------------------------------------------------------
# speed: combine byte accounting, simulated misses and per-hardware I/O + sync costs
#
# Decode is modelled layer by layer. A layer whose routed experts all hit the cache
# costs only its share of DRAM-bound compute. A layer with m >= 1 misses also pays a
# GPU->CPU->GPU round trip (the CPU must see top-k before it can issue reads) plus the
# completion time of m concurrent expert reads (queue depth m). The per-layer miss
# histogram from cachesim gives how often each m occurs.

M1_BW_GBPS = 68.25  # LPDDR4X-4266, 128-bit
M1_GPU_TFLOPS = 2.6  # 8-core GPU, fp16/fp32 peak
M4_BW_GBPS = 273.0
M4_BW_SOURCE = "https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/"
APPLE9_SOURCE = "https://stonesjtu.github.io/2026/09/09/apple-gpu-evolution/#gpu-evolution"
APPLE9_LANES_PER_CORE = 128  # 4 shader cores × 32 SIMD lanes
FLOPS_PER_FMA = 2
PREFILL_PEAK_FRACTION = 0.5
ASSUMED_ETAS = (0.6, 0.7)
BITS_EXPERT = 4.5  # 4-bit affine, group 64, fp16 scale + bias
M1_TARGETS = {
    # usable engine budget after leaving ~6 GB to macOS and apps (16 GB) or ~3.5 GB (8 GB)
    "M1 16 GB": 10.0e9,
    "M1 8 GB": 4.5e9,
}
M4_TARGETS = {
    # User-specified usable engine budgets; both use the same measured hardware inputs.
    "M4 Pro 24 GB (clean)": 16.0e9,
    "M4 Pro 24 GB (shared)": 12.0e9,
}
KV_AND_STATE = 0.8e9  # 32K context KV + indexer keys + DeltaNet state
SCRATCH = 0.3e9
# Used only without a probe: assumed per-layer sync round trip and SSD read floor.
ASSUMED_SYNC_US = 150.0
ASSUMED_READ_FLOOR_US = 80.0


def policy_key(run: dict) -> str:
    return f"static_lru_{run['param']:g}" if run["policy"] == "static_lru" else run["policy"]


def interp_runs(runs: list[dict], policy: str, cap: float, get):
    """Linear interpolation of get(run) over capacity; clamps outside the sweep."""
    rs = sorted((r for r in runs if policy_key(r) == policy), key=lambda r: r["capacity"])
    if not rs:
        return None
    if cap <= rs[0]["capacity"]:
        return get(rs[0])
    for a, b in itertools.pairwise(rs):
        if a["capacity"] <= cap <= b["capacity"]:
            f = (cap - a["capacity"]) / (b["capacity"] - a["capacity"])
            return get(a) * (1 - f) + get(b) * f
    return get(rs[-1])


def _norm_hist(h: list[int]) -> np.ndarray:
    a = np.asarray(h, dtype=np.float64)
    return a / max(1.0, a.sum())


class IoModel:
    """Batch completion time for m concurrent reads, either measured or assumed."""

    def __init__(self, name: str, expert_rows: list[dict], expert_probe_bytes: float, k4_rows: list[dict],
                 sync_s: float, gpu_slowdown: float, stat: str, bulk_gbps: float):
        self.name, self.stat = name, stat
        self.expert = sorted(expert_rows, key=lambda r: r["qd"])
        self.k4 = sorted(k4_rows, key=lambda r: r["qd"])
        self.probe_bytes = expert_probe_bytes
        self.sync_s = sync_s
        self.gpu_slowdown = gpu_slowdown
        self.bulk_gbps = bulk_gbps

    @staticmethod
    def _batch(rows: list[dict], m: int, stat: str) -> float:
        if m <= 0:
            return 0.0
        qmax = rows[-1]["qd"]
        waves, rem = divmod(m, qmax)
        t = waves * rows[-1][stat] * 1e-6
        if rem:
            lo = max((r for r in rows if r["qd"] <= rem), key=lambda r: r["qd"], default=rows[0])
            hi = min((r for r in rows if r["qd"] >= rem), key=lambda r: r["qd"], default=rows[-1])
            f = 0.0 if hi["qd"] == lo["qd"] else (rem - lo["qd"]) / (hi["qd"] - lo["qd"])
            t += (lo[stat] * (1 - f) + hi[stat] * f) * 1e-6
        return t

    def expert_batch(self, m: int, expert_bytes: float) -> float:
        return self._batch(self.expert, m, self.stat) * expert_bytes / self.probe_bytes

    def k4_batch(self, m: int) -> float:
        return self._batch(self.k4, m, self.stat)

    def peak_gbps(self) -> float:
        return self.bulk_gbps


def io_models(probe_name: str, pr: dict | None, expert_bytes: float, c: dict | None) -> list[IoModel]:
    if pr is not None:
        sync_us = sync_p50(pr)
        slow = (pr.get("gpu_under_io") or {}).get("slowdown_ratio") or 1.0
        out = []
        bulk = max(r["gbps"] for r in pr["pread_expert"]["rows"])
        if c is not None:
            experts, small, size, prefix = c["expert"], c["k4"], c["expert_bytes"], "batch_us_"
        else:
            experts, small = pr["pread_expert"]["rows"], pr["pread_4k"]["rows"]
            size, prefix = pr["pread_expert"]["bytes"], "lat_us_"
        for quantile in ("mean", "p90"):
            out.append(IoModel(f"{probe_name}/{quantile}", experts, size, small,
                               sync_us * 1e-6, slow, prefix + quantile, bulk))
        return out
    out = []
    for gbps in (2.0, 2.8, 3.5):
        def rows(nbytes: float, gbps: float = gbps) -> list[dict]:
            return [{"qd": q, "lat_us_model": ASSUMED_READ_FLOOR_US + q * nbytes / (gbps * 1e9) * 1e6, "gbps": gbps}
                    for q in (1, 2, 4, 8, 16)]
        out.append(IoModel(f"assumed/{gbps}GBps", rows(expert_bytes), expert_bytes, rows(4096),
                           ASSUMED_SYNC_US * 1e-6, 1.0, "lat_us_model", gbps))
    return out


def sync_p50(probe: dict) -> float:
    sync = probe["gpu_cpu_sync"]
    return sync.get("us_p50") or sync.get("shared_event", {}).get("us_p50")


def positive_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 < value < float("inf")


def m4_gpu_peak(probe: dict) -> dict:
    if probe.get("chip") not in ("Apple M4 Pro", "M4 Pro"):
        raise SystemExit("--m4-probe must have chip 'Apple M4 Pro'.")
    cores = probe.get("gpu_cores")
    if type(cores) is not int or cores <= 0:
        raise SystemExit("--m4-probe must report a positive integer gpu_cores.")
    clock = probe.get("gpu_max_clock_mhz")
    if clock is None:
        # Apple9 SIMD-group FP16: 4.04 TFLOPS for the 10-core base M4.
        clock = 4.04e6 / (10 * APPLE9_LANES_PER_CORE * FLOPS_PER_FMA)
        clock_source = "inferred from the source's 4.04 TFLOPS for 10-core M4"
    else:
        if not positive_number(clock):
            raise SystemExit("--m4-probe gpu_max_clock_mhz must be positive when present.")
        clock_source = "host GPU OPP table maximum (not a runtime clock measurement)"
    return {
        "tflops": cores * APPLE9_LANES_PER_CORE * FLOPS_PER_FMA * clock / 1e6,
        "cores": cores, "lanes_per_core": APPLE9_LANES_PER_CORE, "flops_per_fma": FLOPS_PER_FMA,
        "clock_mhz": clock, "clock_source": clock_source, "precision": "Apple9 SIMD FP16", "source": APPLE9_SOURCE,
    }


def load_artifact(path: str | None) -> tuple[dict | None, dict | None]:
    if path is None:
        return None, None
    p = Path(path)
    data = p.read_bytes()
    return json.loads(data), {"file": p.name, "sha256": hashlib.sha256(data).hexdigest()}


def hardware_profiles(args: argparse.Namespace, expert_bytes: float) -> dict[str, tuple[dict, list[IoModel]]]:
    profiles = {}
    specs = [
        ("m4", "Apple M4 Pro", M4_TARGETS, M4_BW_GBPS, M4_BW_SOURCE, args.m4_probe, args.m4_cohorts),
        ("m1", "Apple M1", M1_TARGETS, M1_BW_GBPS, "LPDDR4X-4266, 128-bit", args.probe, args.cohorts),
    ]
    for key, chip, targets, bw, bw_source, probe_path, cohorts_path in specs:
        probe_flag = "--m4-probe" if key == "m4" else "--probe"
        if cohorts_path and not probe_path:
            cohorts_flag = "--m4-cohorts" if key == "m4" else "--cohorts"
            raise SystemExit(f"{cohorts_flag} requires {probe_flag} for sync and bulk throughput.")
        if key == "m4" and not probe_path:
            continue
        probe, probe_artifact = load_artifact(probe_path)
        cohorts, cohort_artifact = load_artifact(cohorts_path)
        receipt = (cohorts or {}).get("receipt", {})
        mv = probe["metal_q4_matvec"]["gbps_effective"] if probe is not None else None
        if key == "m4":
            gpu_peak = m4_gpu_peak(probe)
            if receipt.get("chip") not in (None, "Apple M4 Pro", "M4 Pro"):
                raise SystemExit("--m4-cohorts chip does not match the M4 Pro profile.")
            if not all(positive_number(v) for v in (mv, sync_p50(probe), probe["gpu_under_io"]["slowdown_ratio"])):
                raise SystemExit("--m4-probe must report positive matvec bandwidth, sync time, and GPU contention ratio.")
        else:
            gpu_peak = {"tflops": M1_GPU_TFLOPS, "cores": 8, "precision": "FP16/FP32", "source": "legacy nominal peak"}
        ios = io_models(f"{key}-probe", probe, expert_bytes, cohorts)
        profile = {
            "chip": chip, "targets": targets, "bw_gbps": bw, "bw_source": bw_source, "gpu_peak": gpu_peak,
            "prefill_peak_fraction": PREFILL_PEAK_FRACTION, "assumed_etas": ASSUMED_ETAS,
            "measured_matvec_gbps": mv, "measured_eta": round(mv / bw, 3) if mv else None,
            "probe": probe_artifact, "cohorts": cohort_artifact,
            "read_timing": "fixed-cohort" if cohorts is not None else ("per-read" if probe is not None else "assumed"),
            "io_models": {io.name: {"bulk_gbps": io.peak_gbps(), "sync_us": io.sync_s * 1e6,
                                    "gpu_slowdown": io.gpu_slowdown} for io in ios},
        }
        if cohorts is not None:
            profile["cohort_receipt"] = {k: receipt[k] for k in (
                "start", "end", "source_sha256", "binary_sha256", "cohorts_per_row", "warmup_cohorts_per_row",
            ) if k in receipt}
            profile["cohort_timings"] = {
                label: [{k: r[k] for k in ("qd", "batch_us_mean", "batch_us_p90")} for r in cohorts[label]]
                for label in ("expert", "k4")
            }
            profile["cohort_expert_bytes"] = cohorts["expert_bytes"]
        if probe is None:
            profile["assumed_read_floor_us"] = ASSUMED_READ_FLOOR_US
        profiles[key] = profile, ios
    return profiles


def cmd_speed(args: argparse.Namespace) -> None:
    params = json.loads(Path(args.params).read_text())
    cls = params["classes"]
    meta = params["meta"]
    arch = params["arch"]
    if "trunk_layers" not in params:
        raise SystemExit("Params file predates trunk/MTP accounting; rerun params with all GGUF shards.")
    L = params["trunk_layers"]
    E = int(meta[f"{arch}.expert_count"])
    K = int(meta[f"{arch}.expert_used_count"])
    n_embd = int(meta[f"{arch}.embedding_length"])

    expert_params = cls["routed_experts"]["params"] / (L * E)
    expert_bytes = expert_params * BITS_EXPERT / 8
    resident_classes = ["mixer_and_norms", "shared_expert", "router", "hyper_connections", "engram_fusion", "lm_head", "other"]
    resident_params = sum(cls[c]["params"] for c in resident_classes if c in cls)
    # norms, routers and hyper-connection mixers stay at higher precision; treat the
    # resident set at a blended 5 bits per parameter
    resident_bytes = resident_params * 5.0 / 8
    active_params = resident_params + L * K * expert_params
    flops_per_token = 2 * active_params

    # Engram: (ngram_size - 1) * heads_per_ngram table rows per token, gathered once at
    # the input; each row is far below a page, so each costs one 4 KiB random read.
    ngram = meta.get(f"{arch}.ple.ngram_size")
    heads = meta.get(f"{arch}.ple.heads_per_ngram")
    engram_rows = int((int(ngram) - 1) * int(heads)) if ngram and heads else 0
    ple_layers = meta.get(f"{arch}.ple.layers")
    first_ple = min(ple_layers) if isinstance(ple_layers, list) and ple_layers else 0

    sims = [json.loads(Path(p).read_text()) for p in args.sim]
    base = next(s for s in sims if s["min_weight"] == 0)
    policies = ["lru", "lru_per_layer", "lfu_decay", "static", "static_lru_0.5", "static_lru_0.75"]
    profiles = hardware_profiles(args, expert_bytes)
    targets = {machine: (key, budget) for key, (profile, _) in profiles.items()
               for machine, budget in profile["targets"].items()}

    rows = []
    for machine, (key, budget) in targets.items():
        profile, ios = profiles[key]
        bw = profile["bw_gbps"]
        etas = list(ASSUMED_ETAS)
        if (eta_probe := profile["measured_eta"]) and eta_probe not in etas:
            etas.append(eta_probe)
        cache_bytes = budget - resident_bytes - KV_AND_STATE - SCRATCH
        cap = max(0, int(cache_bytes // expert_bytes))
        for sim in sims:
            runs = sim["runs"]
            hits = {p: interp_runs(runs, p, cap, lambda r: r["hit_rate"]) for p in policies}
            hits = {p: h for p, h in hits.items() if h is not None}
            policy = max(hits, key=hits.get)
            domains = ["all"] + sorted(runs[0]["by_domain"])
            for dom in domains:
                if dom == "all":
                    k_eff = sim["avg_k"]
                    belady = interp_runs(runs, "belady", cap, lambda r: r["hit_rate"])
                    hit = hits[policy]
                    hist = interp_runs(runs, policy, cap, lambda r: _norm_hist(r["layer_miss_hist"]))
                else:
                    steps = sum(runs[0]["by_domain_layer_miss_hist"][dom])
                    k_eff = runs[0]["domain_accesses"][dom] / steps
                    belady = interp_runs(runs, "belady", cap, lambda r, d=dom: r["by_domain"][d])
                    hit = interp_runs(runs, policy, cap, lambda r, d=dom: r["by_domain"][d])
                    hist = interp_runs(runs, policy, cap, lambda r, d=dom: _norm_hist(r["by_domain_layer_miss_hist"][d]))
                ms = np.arange(len(hist))
                has_miss = ms > 0
                bytes_per_token = resident_bytes + L * k_eff * expert_bytes
                sync_layers = L * float(hist[1:].sum())
                misses = L * float((hist * ms).sum())
                for io in ios:
                    batch = np.array([io.expert_batch(int(m), expert_bytes) for m in ms])
                    t_sync = sync_layers * io.sync_s
                    stall = np.where(has_miss, io.sync_s + batch, 0.0)
                    t_io = L * float((hist * stall).sum())
                    t_engram = io.k4_batch(engram_rows) if engram_rows else 0.0
                    for eta in etas:
                        t_compute = bytes_per_token / (eta * bw * 1e9)
                        t_layer = t_compute / L
                        t_engram_stall = max(0.0, t_engram - first_ple * t_layer)
                        t_tok = t_compute + t_io + t_engram_stall
                        # upper bound for perfect next-layer prediction: reads for layer l+1
                        # overlap layer l compute (slowed by concurrent I/O) and need no sync
                        slowed = np.where(has_miss, t_layer * io.gpu_slowdown, t_layer)
                        t_ideal = L * float((hist * np.maximum(slowed, batch)).sum()) + t_engram_stall
                        rows.append({
                            "machine": machine, "cache_experts": cap, "cache_share": cap / (L * E),
                            "min_weight": sim["min_weight"], "avg_k": k_eff, "policy": policy, "domain": dom,
                            "hardware_profile": key, "budget_bytes": budget,
                            "hit_rate": hit, "belady_hit_rate": belady, "io_model": io.name, "eta": eta,
                            "miss_layers_per_token": L * float(1 - hist[0]), "misses_per_token": misses,
                            "t_compute_ms": t_compute * 1e3, "t_io_ms": t_io * 1e3,
                            "t_sync_ms": t_sync * 1e3,
                            "t_engram_ms": t_engram * 1e3, "t_engram_stall_ms": t_engram_stall * 1e3,
                            "tok_s": 1 / t_tok, "tok_s_pregate_ideal": 1 / t_ideal,
                            "tok_s_bandwidth_only": 1 / (t_compute + misses * expert_bytes / (io.peak_gbps() * 1e9)),
                        })

    # prefill: expert loads per token at the pinned set, read in bulk at peak bandwidth
    pf = []
    for key, (profile, ios) in profiles.items():
        t_cmp = flops_per_token / (profile["prefill_peak_fraction"] * profile["gpu_peak"]["tflops"] * 1e12)
        for p in base["prefill"]:
            for io in ios:
                if io.stat.endswith("_p90"):
                    continue
                t_io = p["loads_per_token"] * expert_bytes / (io.peak_gbps() * 1e9)
                pf.append({**p, "hardware_profile": key, "io_model": io.name, "t_io_ms_per_token": t_io * 1e3,
                           "t_compute_ms_per_token": t_cmp * 1e3, "tok_s_serial": 1 / (t_io + t_cmp)})

    out = {
        "constants": {"m1_bw_gbps": M1_BW_GBPS, "m1_gpu_tflops": M1_GPU_TFLOPS, "bits_expert": BITS_EXPERT,
                      "resident_bits": 5.0, "machines": {m: budget for m, (_, budget) in targets.items()},
                      "hardware_profiles": {key: profile for key, (profile, _) in profiles.items()},
                      "kv_and_state": KV_AND_STATE, "scratch": SCRATCH,
                      "probe": Path(args.probe).name if args.probe else None,
                      "cohorts": Path(args.cohorts).name if args.cohorts else None,
                      "assumed_sync_us": None if args.probe else ASSUMED_SYNC_US},
        "model": {"layers": L, "experts": E, "k": K, "n_embd": n_embd, "expert_params": expert_params,
                  "expert_bytes": expert_bytes, "resident_params": resident_params, "resident_bytes": resident_bytes,
                  "active_params": active_params, "engram_rows_per_token": engram_rows, "first_ple_layer": first_ple},
        "decode": rows,
        "prefill": pf,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out["model"], indent=2))
    for r in rows:
        first_io = profiles[r["hardware_profile"]][1][0].name
        if r["eta"] == 0.7 and r["io_model"] == first_io and r["domain"] in ("all", "self"):
            print(f"{r['machine']:9s} {r['domain']:4s} minw={r['min_weight']:<5} K={r['avg_k']:.2f} cache={r['cache_experts']} "
                  f"({r['cache_share']:.0%}) {r['policy']:13s} hit={r['hit_rate']:.3f} (opt {r['belady_hit_rate']:.3f}) "
                  f"miss-layers={r['miss_layers_per_token']:.1f} io={r['t_io_ms']:.0f}ms (sync {r['t_sync_ms']:.1f}) "
                  f"cmp={r['t_compute_ms']:.0f}ms -> {r['tok_s']:.1f} tok/s, ideal pregate {r['tok_s_pregate_ideal']:.1f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("params"); p.add_argument("--gguf", action="append", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("pregate"); p.add_argument("--trace", required=True); p.add_argument("--out", required=True)
    p.add_argument("--gguf", help="model GGUF (part 1) to read hc_ffn_norm gammas for the rescaled predictor")
    p = sub.add_parser("speed"); p.add_argument("--params", required=True); p.add_argument("--sim", action="append", required=True); p.add_argument("--out", required=True)
    p.add_argument("--probe", help="m1-probe.json from phase0/probe; without it the I/O model uses assumed constants")
    p.add_argument("--cohorts", help="M1 fixed-cohort dispatch-to-last-read timings; otherwise use per-read latency")
    p.add_argument("--m4-probe", help="M4 Pro component probe; enables the clean and shared M4 Pro targets")
    p.add_argument("--m4-cohorts", help="M4 Pro fixed-cohort timings; otherwise use the M4 Pro probe's per-read latency")
    args = ap.parse_args()
    {"params": cmd_params, "pregate": cmd_pregate, "speed": cmd_speed}[args.cmd](args)


if __name__ == "__main__":
    main()
