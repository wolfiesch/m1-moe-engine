# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Render phase0/RESULTS.md from the Phase 0 JSON outputs.

  report.py --results DIR --probe m1-probe.json --out RESULTS.md [--receipt key=value ...]

DIR holds params.json, pregate.json, speed.json and sim-minw*.json from run_pc.sh.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TARGET, STRETCH = 12.0, 20.0
POLICIES = ["lru", "lru_per_layer", "lfu_decay", "static", "static_lru_0.5", "static_lru_0.75", "belady"]


def policy_key(run: dict) -> str:
    return f"static_lru_{run['param']:g}" if run["policy"] == "static_lru" else run["policy"]


def mark(tok_s: float) -> str:
    return "✅" if tok_s >= TARGET else ("⚠️" if tok_s >= 0.75 * TARGET else "❌")


def table(head: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--receipt", action="append", default=[])
    a = ap.parse_args()

    d = a.results
    params = json.loads((d / "params.json").read_text())
    pregate = json.loads((d / "pregate.json").read_text())
    speed = json.loads((d / "speed.json").read_text())
    sims = sorted((json.loads(p.read_text()) for p in d.glob("sim-minw*.json")), key=lambda s: s["min_weight"])
    probe = json.loads(a.probe.read_text())
    base = sims[0]
    model = speed["model"]
    eta_probe = max(r["eta"] for r in speed["decode"])

    def pick(machine: str, domain: str, minw: float, io: str = "m1-probe/mean", eta: float = 0.7) -> dict:
        return next(r for r in speed["decode"] if r["machine"] == machine and r["domain"] == domain
                    and r["min_weight"] == minw and r["io_model"] == io and r["eta"] == eta)

    L = []
    L += ["# Phase 0 results: Qwen4-35B-A3B expert streaming on M1", ""]
    head = pick("M1 16 GB", "self", 0.0)
    L += [(f"{mark(head['tok_s'])} Projected decode on a 16 GB M1 at K=8: **{head['tok_s']:.1f} tok/s** on the model's own "
          f"reasoning output (target {TARGET:g}, stretch {STRETCH:g}). Projections combine measured routing traces, "
          "cache simulation and M1 hardware probes; no engine exists yet."), ""]

    L += ["## Decode projection", ""]
    rows = []
    for machine in ("M1 16 GB", "M1 8 GB"):
        for minw in [s["min_weight"] for s in sims]:
            for dom in ("self", "all"):
                for eta in (0.7, eta_probe):
                    for io in ("m1-probe/mean", "m1-probe/p90"):
                        r = pick(machine, dom, minw, io, eta)
                        if io.endswith("p90") and eta != 0.7:
                            continue
                        rows.append([f"{mark(r['tok_s'])} {machine}", dom, f"{minw:g}", f"{r['avg_k']:.2f}",
                                     f"{r['cache_experts']} ({r['cache_share']:.0%})", r["policy"], f"{r['hit_rate']:.3f}",
                                     f"{r['belady_hit_rate']:.3f}", f"{r['miss_layers_per_token']:.1f}",
                                     f"{r['t_compute_ms']:.1f}", f"{r['t_io_ms']:.1f}", f"{r['t_sync_ms']:.1f}",
                                     f"{eta:g}", io.split("/")[1], f"**{r['tok_s']:.1f}**", f"{r['tok_s_pregate_ideal']:.1f}",
                                     f"{r['tok_s_bandwidth_only']:.1f}"])
    L += table(["Machine", "Tokens", "Min weight", "Avg K", "Cache", "Policy", "Hit", "Belady", "Miss layers/tok",
                "Compute ms", "I/O ms", "of which sync ms", "η", "Read latency", "tok/s", "Ideal pre-gate tok/s",
                "Bandwidth-only tok/s"], rows)
    L += ["", ("- **Tokens:** `self` is text the model generated itself (decode-like); `all` blends every test document, "
          "most of which is prompt text."),
          "- **Min weight:** experts whose normalized router weight is below it are skipped (adaptive K); the top expert is always kept.",
          f"- **η:** fraction of the 68.25 GB/s bus that compute achieves; {eta_probe:g} is the probe's 4-bit matvec, an upper bound.",
          "- **Ideal pre-gate:** every miss for layer l+1 is fetched during layer l compute, with no sync stall.",
          "- Mean and p90 are read-cost scenarios; neither is an end-to-end throughput percentile.",
          "- **Bandwidth-only:** the earlier model (misses x bytes / peak SSD rate) for comparison; it ignores queue-depth latency and sync.", ""]

    L += ["## Cache hit rate by policy (min weight 0, test stream)", ""]
    caps = sorted({r["capacity"] for r in base["runs"]})
    rows = []
    for cap in caps:
        hits = {policy_key(r): r["hit_rate"] for r in base["runs"] if r["capacity"] == cap}
        rows.append([cap, f"{cap / (base['layers'] * base['experts']):.0%}"] + [f"{hits.get(p, float('nan')):.3f}" for p in POLICIES])
    L += table(["Experts cached", "Share"] + POLICIES, rows)
    L += ["", (f"Train {base['train_docs']} docs / {base['train_tokens']:,} tokens (ranks experts for the static policies); "
          f"test {base['test_docs']} docs / {base['test_tokens']:,} tokens, replayed as one stream."), ""]

    cap16 = head["cache_experts"]
    pol = head["policy"]
    near = min(caps, key=lambda c: abs(c - cap16))
    run = next(r for r in base["runs"] if r["capacity"] == near and policy_key(r) == pol)
    L += [f"## By domain at {near} cached experts ({pol})", ""]
    rows = []
    for dom, hit in sorted(run["by_domain"].items()):
        h = run["by_domain_layer_miss_hist"][dom]
        tot = sum(h) or 1
        rows.append([dom, f"{hit:.3f}"] + [f"{v / tot:.3f}" for v in h])
    h = run["layer_miss_hist"]
    tot = sum(h) or 1
    rows.append(["**all**", f"{run['hit_rate']:.3f}"] + [f"{v / tot:.3f}" for v in h])
    L += table(["Domain", "Hit"] + [f"P({m} misses)" for m in range(len(h))], rows)
    L += ["", "P(m misses) is the share of (token, layer) steps with exactly m expert misses; every m ≥ 1 pays a GPU sync.", ""]

    L += ["## Routing structure", ""]
    rows = [[f"{s['min_weight']:g}", f"{s['avg_k']:.2f}"] for s in sims]
    L += table(["Min weight", "Avg experts kept per layer"], rows)
    L += ["", f"- Weight mass by rank (top-8, normalized): {', '.join(f'{v:.3f}' for v in base['weight_mass_by_rank'])}",
          f"- Share of a token's experts also used by the previous token in the same layer: {base['temporal_overlap_prev_token']:.3f}", ""]

    L += ["## Pre-gating (layer l router input → layer l+1 experts)", ""]
    rows = [["Same layer, top 8 (trace self-check)", f"{pregate['same_layer_recall@8']:.4f}"],
            ["Next layer, top 8", f"{pregate['next_layer_recall@8']:.3f}"],
            ["Next layer, top 16", f"{pregate['next_layer_recall@16']:.3f}"]]
    if "next_layer_recall@8_rescaled" in pregate:
        rows += [["Next layer, top 8, hc_ffn_norm rescaled", f"{pregate['next_layer_recall@8_rescaled']:.3f}"],
                 ["Next layer, top 16, hc_ffn_norm rescaled", f"{pregate['next_layer_recall@16_rescaled']:.3f}"]]
    L += table(["Predictor", "Recall"], rows)
    L += ["", f"{pregate['tokens']:,} tokens from {len(pregate['docs'])} documents with captured router inputs.", ""]

    L += ["## Prefill (chunk-size sweep, bulk reads at peak SSD rate)", ""]
    rows = [[p["chunk"], p["pinned"], f"{p['experts_per_chunk']:.0f}", f"{p['loads_per_token']:.2f}",
             f"{p['t_io_ms_per_token']:.2f}", f"{p['t_compute_ms_per_token']:.2f}", f"{p['tok_s_serial']:.0f}"]
            for p in speed["prefill"] if p["io_model"] == "m1-probe/mean"]
    L += table(["Chunk", "Pinned", "Experts/chunk", "Loads/token", "I/O ms/token", "Compute ms/token", "tok/s"], rows)
    L += [""]

    L += ["## Model bytes (UD-Q4_K_XL GGUF)", ""]
    rows = [[k, f"{c['params'] / 1e9:.3f}B", f"{c['bytes'] / 1e9:.2f} GB", c["tensors"]]
            for k, c in sorted(params["classes"].items(), key=lambda kv: -kv[1]["params"])]
    L += table(["Class", "Params", "GGUF bytes", "Tensors"], rows)
    L += ["", (f"Engine assumptions: expert {model['expert_bytes'] / 1e6:.2f} MB at 4.5 bits, resident set "
          f"{model['resident_bytes'] / 1e9:.2f} GB at 5 bits, {model['engram_rows_per_token']} Engram rows per token "
          f"(gathered once, first use at layer {model['first_ple_layer']})."), ""]

    L += ["## M1 hardware probe (m1-worker, 8 GB M1)", ""]
    rows = [[f"expert {r['qd']}", f"{r['lat_us_p50']:.0f}", f"{r['lat_us_p99']:.0f}", f"{r['gbps']:.2f}"] for r in probe["pread_expert"]["rows"]]
    rows += [[f"4 KiB {r['qd']}", f"{r['lat_us_p50']:.0f}", f"{r['lat_us_p99']:.0f}", f"{r['gbps']:.3f}"] for r in probe["pread_4k"]["rows"]]
    L += table(["pread F_NOCACHE, QD", "p50 µs", "p99 µs", "GB/s"], rows)
    s = probe["gpu_cpu_sync"]
    g = probe["gpu_under_io"]
    L += ["", f"- Metal 4-bit matvec: {probe['metal_q4_matvec']['gbps_effective']:.1f} GB/s",
          f"- GPU→CPU sync (MTLSharedEvent): p50 {s['us_p50']:.0f} µs, p99 {s['us_p99']:.0f} µs",
          (f"- Matvec under 8 concurrent expert reads: {g['matvec_gbps_with_pread_qd8']:.1f} vs {g['matvec_gbps_idle']:.1f} GB/s idle "
          f"(ratio {g['slowdown_ratio']:.3f}); reads sustained {g['pread_gbps_concurrent']:.2f} GB/s"), ""]

    L += ["## Receipts", ""]
    L += [f"- {kv.split('=', 1)[0]}: {kv.split('=', 1)[1]}" for kv in a.receipt]
    L += ["- Model and simulation outputs: `results/*.json`",
          "- [M1 component probe](probe/results/m1-probe.json)", ""]
    if speed["constants"]["cohorts"]:
        L += [("Expert-miss timing uses the [fixed-cohort samples](probe/results/m1-cohorts.json): "
              "dispatch through last completed read, scaled by modeled expert bytes. The streaming "
              "throughput probe above supplies bulk bandwidth only."), ""]
    else:
        L += ["Expert-miss timing approximates batch completion with continuous per-read latency.", ""]

    L += ["## Caveats", "",
          "- Every tok/s figure is a projection, not a measurement of a running engine.",
          "- The probe ran on the 8 GB M1; the 16 GB machine's SSD may differ.",
          "- The sync cost was measured from an idle GPU; inside a busy decode loop it may be lower.",
          "- Routing was traced with llama.cpp CPU inference of UD-Q4_K_XL; a 4.5-bit MLX-style quantization may route slightly differently.",
          "- The test stream concatenates conversations; real use alternates long idle gaps and app memory pressure.", ""]
    a.out.write_text("\n".join(L))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
