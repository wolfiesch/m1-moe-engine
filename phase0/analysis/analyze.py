# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "pyyaml>=6", "tqdm>=4"]
# ///
"""Phase 0 analysis: model byte accounting, pre-gating accuracy, and the M1 speed model.

Run with PYTHONPATH pointing at llama.cpp/gguf-py (the checkout that knows qwen4exp).

  analyze.py params   --gguf PART1.gguf [--gguf PART2.gguf]      -> params.json
  analyze.py pregate  --trace DIR                                -> pregate.json
  analyze.py speed    --params params.json --sim sim.json [...]  -> speed.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# params: classify every tensor in the GGUF and count parameters per class


def classify(name: str) -> str:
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
    if "nextn" in name or ".mtp" in name:
        return "mtp"
    if name.startswith("blk."):
        return "mixer_and_norms"
    return "other"


def cmd_params(args: argparse.Namespace) -> None:
    from gguf import GGUFReader

    classes: dict[str, dict] = {}
    meta: dict[str, object] = {}
    for path in args.gguf:
        r = GGUFReader(path)
        for f in r.fields.values():
            if f.name.startswith(("general.", "tokenizer.")):
                continue
            try:
                v = f.contents()
            except Exception:  # noqa: BLE001 - some field types have no python view
                continue
            if isinstance(v, list) and len(v) > 64:
                v = f"<list len={len(v)}>"
            meta[f.name] = v
        for t in r.tensors:
            c = classes.setdefault(classify(t.name), {"params": 0, "bytes": 0, "tensors": 0, "types": {}})
            c["params"] += int(t.n_elements)
            c["bytes"] += int(t.n_bytes)
            c["tensors"] += 1
            tn = t.tensor_type.name
            c["types"][tn] = c["types"].get(tn, 0) + int(t.n_elements)
    arch = str(meta.get("general.architecture", "qwen4exp"))
    out = {"meta": meta, "classes": classes, "arch": arch}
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
    same_hit = np.zeros(L)
    next_hit8 = np.zeros(L)
    next_hit16 = np.zeros(L)
    n_tok = 0
    for doc_id, domain, T, _ in x_docs:
        T = int(T)
        x = np.fromfile(d / f"{doc_id}.x.f16", dtype=np.float16).reshape(T, L, D).astype(np.float32)
        topk = np.fromfile(d / f"{doc_id}.topk.u8", dtype=np.uint8).reshape(T, L, K)
        for l in range(L):
            actual = topk[:, l, :]
            logits_same = x[:, l, :] @ W[l].T
            pred_same = np.argpartition(-logits_same, K, axis=1)[:, :K]
            same_hit[l] += _overlap(pred_same, actual)
            if l + 1 < L:
                logits_next = x[:, l, :] @ W[l + 1].T
                order = np.argpartition(-logits_next, 16, axis=1)
                actual_next = topk[:, l + 1, :]
                next_hit8[l + 1] += _overlap(order[:, :K], actual_next)
                next_hit16[l + 1] += _overlap(order[:, :16], actual_next)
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
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if not k.endswith("by_layer")}, indent=2))


def _overlap(pred: np.ndarray, actual: np.ndarray) -> int:
    """Count actual experts present in pred, row by row."""
    hits = 0
    for p, a in zip(pred, actual):
        hits += len(set(p.tolist()) & set(a.tolist()))
    return hits


# ---------------------------------------------------------------------------
# speed: combine byte accounting, simulated hit rates and M1 hardware constants

M1_BW_GBPS = 68.25  # LPDDR4X-4266, 128-bit
M1_GPU_TFLOPS = 2.6  # 8-core GPU, fp16/fp32 peak
BITS_EXPERT = 4.5  # 4-bit affine, group 64, fp16 scale + bias
MACHINES = {
    # usable engine budget after leaving ~6 GB to macOS and apps (16 GB) or ~3.5 GB (8 GB)
    "M1 16 GB": 10.0e9,
    "M1 8 GB": 4.5e9,
}
KV_AND_STATE = 0.8e9  # 32K context KV + indexer keys + DeltaNet state
SCRATCH = 0.3e9
def policy_key(run: dict) -> str:
    return f"static_lru_{run['param']:g}" if run["policy"] == "static_lru" else run["policy"]


def interp_hit(runs: list[dict], policy: str, cap: float) -> float:
    pts = sorted((r["capacity"], r["hit_rate"]) for r in runs if policy_key(r) == policy)
    if not pts:
        return float("nan")
    if cap <= pts[0][0]:
        return pts[0][1] * cap / pts[0][0]
    for (c0, h0), (c1, h1) in itertools.pairwise(pts):
        if c0 <= cap <= c1:
            return h0 + (h1 - h0) * (cap - c0) / (c1 - c0)
    return pts[-1][1]
def cmd_speed(args: argparse.Namespace) -> None:
    params = json.loads(Path(args.params).read_text())
    cls = params["classes"]
    meta = params["meta"]
    arch = params["arch"]
    L = int(meta.get(f"{arch}.block_count", 40))
    E = int(meta.get(f"{arch}.expert_count", 256))
    K = int(meta.get(f"{arch}.expert_used_count", 8))
    n_embd = int(meta.get(f"{arch}.embedding_length", 2048))

    expert_params = cls["routed_experts"]["params"] / (L * E)
    expert_bytes = expert_params * BITS_EXPERT / 8
    resident_classes = ["mixer_and_norms", "shared_expert", "router", "hyper_connections", "engram_fusion", "lm_head", "other"]
    resident_params = sum(cls[c]["params"] for c in resident_classes if c in cls)
    # norms, routers and hyper-connection mixers stay at higher precision; treat the
    # resident set at a blended 5 bits per parameter
    resident_bytes = resident_params * 5.0 / 8
    per_token_expert_bytes = L * K * expert_bytes
    per_token_bytes = resident_bytes + per_token_expert_bytes
    active_params = resident_params + L * K * expert_params
    flops_per_token = 2 * active_params

    sims = [json.loads(Path(p).read_text()) for p in args.sim]
    base = next(s for s in sims if s["min_weight"] == 0)
    policies = ["lru", "lru_per_layer", "lfu_decay", "static", "static_lru_0.5", "static_lru_0.75", "belady"]

    rows = []
    for machine, budget in MACHINES.items():
        cache_bytes = budget - resident_bytes - KV_AND_STATE - SCRATCH
        cap = max(0, int(cache_bytes // expert_bytes))
        for sim in sims:
            hits = {p: interp_hit(sim["runs"], p, cap) for p in policies}
            real = {p: h for p, h in hits.items() if p != "belady" and not math.isnan(h)}
            best_policy = max(real, key=real.get)
            hit = real[best_policy]
            k_eff = sim["avg_k"]
            exp_bytes_tok = L * k_eff * expert_bytes
            for eta in (0.6, 0.7):
                t_compute = (resident_bytes + exp_bytes_tok) / (eta * M1_BW_GBPS * 1e9)
                for ssd in (2.0, 2.8, 3.5):
                    misses = L * k_eff * (1 - hit)
                    t_io = misses * expert_bytes / (ssd * 1e9)
                    rows.append({
                        "machine": machine, "cache_experts": cap, "cache_share": cap / (L * E),
                        "min_weight": sim["min_weight"], "avg_k": k_eff, "policy": best_policy, "hit_rate": hit,
                        "belady_hit_rate": hits["belady"], "eta": eta, "ssd_gbps": ssd,
                        "misses_per_token": misses, "t_compute_ms": t_compute * 1e3, "t_io_ms": t_io * 1e3,
                        "tok_s_serial": 1 / (t_compute + t_io), "tok_s_overlap": 1 / max(t_compute, t_io),
                    })

    # prefill: loads per chunk at the 16 GB pinned set, 2,048-token chunks
    pf = []
    for p in base["prefill"]:
        for ssd in (2.0, 2.8, 3.5):
            t_io = p["loads_per_token"] * expert_bytes / (ssd * 1e9)
            t_cmp = flops_per_token / (0.5 * M1_GPU_TFLOPS * 1e12)
            pf.append({**p, "ssd_gbps": ssd, "t_io_ms_per_token": t_io * 1e3, "t_compute_ms_per_token": t_cmp * 1e3,
                       "tok_s_serial": 1 / (t_io + t_cmp)})

    out = {
        "constants": {"m1_bw_gbps": M1_BW_GBPS, "m1_gpu_tflops": M1_GPU_TFLOPS, "bits_expert": BITS_EXPERT,
                      "resident_bits": 5.0, "machines": MACHINES, "kv_and_state": KV_AND_STATE, "scratch": SCRATCH},
        "model": {"layers": L, "experts": E, "k": K, "n_embd": n_embd, "expert_params": expert_params,
                  "expert_bytes": expert_bytes, "resident_params": resident_params, "resident_bytes": resident_bytes,
                  "per_token_bytes": per_token_bytes, "active_params": active_params},
        "decode": rows,
        "prefill": pf,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out["model"], indent=2))
    for r in rows:
        if r["eta"] == 0.7 and r["ssd_gbps"] == 2.8:
            print(f"{r['machine']:9s} minw={r['min_weight']:<5} K={r['avg_k']:.2f} cache={r['cache_experts']} ({r['cache_share']:.0%}) "
                  f"{r['policy']:13s} hit={r['hit_rate']:.3f} (opt {r['belady_hit_rate']:.3f}) "
                  f"io={r['t_io_ms']:.0f}ms cmp={r['t_compute_ms']:.0f}ms -> {r['tok_s_serial']:.1f} tok/s serial, {r['tok_s_overlap']:.1f} overlap")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("params"); p.add_argument("--gguf", action="append", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("pregate"); p.add_argument("--trace", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("speed"); p.add_argument("--params", required=True); p.add_argument("--sim", action="append", required=True); p.add_argument("--out", required=True)
    args = ap.parse_args()
    {"params": cmd_params, "pregate": cmd_pregate, "speed": cmd_speed}[args.cmd](args)


if __name__ == "__main__":
    main()
