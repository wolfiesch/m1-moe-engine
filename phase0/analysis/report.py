# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Render phase0/RESULTS.md from the Phase 0 JSON outputs.

  report.py --results DIR [--probe m1-probe.json] [--m4-probe m4-probe.json]
            --out RESULTS.md [--receipt key=value ...]

DIR holds params.json, pregate.json, speed.json and sim-minw*.json from run_pc.sh.
"""

from __future__ import annotations

import argparse
import hashlib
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


def load_probe(profile: dict | None, path: Path | None, flag: str) -> dict | None:
    artifact = profile["probe"] if profile is not None else None
    if artifact is None:
        if path is not None:
            raise SystemExit(f"{flag} was not used in speed.json; rerun the speed analysis with that probe.")
        return None
    if path is None:
        raise SystemExit(f"speed.json uses {artifact['file']}; supply it with {flag}.")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != artifact["sha256"]:
        raise SystemExit(f"{flag} does not match the {artifact['file']} used in speed.json.")
    return json.loads(data)


def hardware_section(profile: dict, probe: dict | None) -> list[str]:
    peak = profile["gpu_peak"]
    bw_source = profile["bw_source"]
    if bw_source.startswith("https://"):
        bw_source = f"[Apple specification]({bw_source})"
    out = [f"### {profile['chip']}", "",
           f"- Unified-memory bandwidth ceiling: **{profile['bw_gbps']:g} GB/s** ({bw_source}).",
           (f"- Modeled GPU peak: **{peak['tflops']:.2f} TFLOPS** ({peak['precision']}); "
            f"prefill assumes {profile['prefill_peak_fraction']:.0%} of peak.")]
    if "clock_mhz" in peak:
        out += [(f"  {peak['cores']} observed GPU cores × {peak['lanes_per_core']} lanes/core × "
                 f"{peak['flops_per_fma']} FLOPs/FMA × {peak['clock_mhz'] / 1000:.3f} GHz ÷ 1000 "
                 f"([Apple9 SIMD arithmetic]({peak['source']})); clock: {peak['clock_source']}. "
                 "This is not a measured GEMM rate.")]
    else:
        out += [f"  Legacy {peak['cores']}-core nominal assumption, not a measured GEMM rate."]
    eta_levels = ", ".join(f"{eta:g}" for eta in profile["assumed_etas"])
    out += [f"- Assumed decode memory efficiency (η): {eta_levels}."]
    if probe is None:
        ios = profile["io_models"].values()
        rates = ", ".join(f"{io['bulk_gbps']:g}" for io in ios)
        sync = next(iter(ios))["sync_us"]
        return out + [(f"- No component probe: assumed bulk SSD bandwidth scenarios of {rates} GB/s; "
                       f"{sync:g} µs sync and a {profile['assumed_read_floor_us']:g} µs read floor."), ""]

    context = ", ".join(str(v) for v in (
        f"{probe['ram_gb']:g} GB RAM" if "ram_gb" in probe else None,
        f"macOS {probe['macos']}" if "macos" in probe else None, probe.get("date"),
    ) if v is not None)
    if context:
        out += [f"- Component probe: {context}."]
    if "load_avg_at_start" in probe:
        out += ["- Component probe starting load averages: "
                + ", ".join(f"{v:g}" for v in probe["load_avg_at_start"]) + "."]
    sync = probe["gpu_cpu_sync"]
    if "us_p50" not in sync:
        sync = sync["shared_event"]
    g = probe["gpu_under_io"]
    io = next(iter(profile["io_models"].values()))
    out += [(f"- Metal 4-bit matvec: {profile['measured_matvec_gbps']:.1f} GB/s "
             f"(probe η = {profile['measured_eta']:g})."),
            f"- GPU→CPU sync (MTLSharedEvent): p50 {sync['us_p50']:.0f} µs, p99 {sync['us_p99']:.0f} µs.",
            (f"- Matvec under 8 concurrent expert reads: {g['matvec_gbps_with_pread_qd8']:.1f} vs "
             f"{g['matvec_gbps_idle']:.1f} GB/s idle (ratio {io['gpu_slowdown']:.3f}); "
             f"reads sustained {g['pread_gbps_concurrent']:.2f} GB/s."),
            f"- Bulk SSD assumption: highest observed expert pread throughput, {io['bulk_gbps']:.2f} GB/s.", ""]
    rows = [[f"{label} {r['qd']}", r["reads"], f"{r['lat_us_mean']:.0f}", f"{r['lat_us_p50']:.0f}",
             f"{r['lat_us_p90']:.0f}", f"{r['lat_us_p99']:.0f}", f"{r['gbps']:.3f}"]
            for label, key in (("expert", "pread_expert"), ("4 KiB", "pread_4k")) for r in probe[key]["rows"]]
    out += table(["pread F_NOCACHE, QD", "Reads", "Mean µs", "p50 µs", "p90 µs", "p99 µs", "GB/s"], rows)
    if profile["read_timing"] == "fixed-cohort":
        out += ["", ("Miss timing uses dispatch through last completed read from fixed cohorts. "
                     f"The {profile['cohort_expert_bytes']:,}-byte expert timings are scaled by modeled expert size; "
                     "the streaming probe supplies bulk throughput.")]
        receipt = profile["cohort_receipt"]
        if receipt.get("start") and receipt.get("end"):
            out += [f"Cohort run: {receipt['start']} to {receipt['end']}."]
        if "cohorts_per_row" in receipt and "warmup_cohorts_per_row" in receipt:
            out += [(f"Each queue depth used {receipt['cohorts_per_row']} measured cohorts after "
                     f"{receipt['warmup_cohorts_per_row']} warmups.")]
        rows = [[f"{label} {r['qd']}", f"{r['batch_us_mean']:.0f}", f"{r['batch_us_p90']:.0f}"]
                for key, label in (("expert", "expert"), ("k4", "4 KiB")) for r in profile["cohort_timings"][key]]
        out += [""] + table(["Fixed-cohort read, QD", "Mean µs", "p90 µs"], rows)
    else:
        out += ["", "Miss timing approximates batch completion with continuous per-read latency from this probe."]
    return out + [""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--probe", type=Path, help="M1 probe used by speed analysis")
    ap.add_argument("--m4-probe", type=Path, help="M4 Pro probe used by speed analysis")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--receipt", action="append", default=[])
    a = ap.parse_args()

    d = a.results
    params = json.loads((d / "params.json").read_text())
    pregate = json.loads((d / "pregate.json").read_text())
    speed = json.loads((d / "speed.json").read_text())
    sims = sorted((json.loads(p.read_text()) for p in d.glob("sim-minw*.json")), key=lambda s: s["min_weight"])
    profiles = speed["constants"]["hardware_profiles"]
    probes = {"m1": load_probe(profiles.get("m1"), a.probe, "--probe"),
              "m4": load_probe(profiles.get("m4"), a.m4_probe, "--m4-probe")}
    base = sims[0]
    model = speed["model"]
    decode = {(r["machine"], r["domain"], r["min_weight"], r["io_model"], r["eta"]): r for r in speed["decode"]}
    summary = {}
    rows = []
    for profile in profiles.values():
        primary_io = next(iter(profile["io_models"]))
        for machine, budget in profile["targets"].items():
            domain = "self" if (machine, "self", 0.0, primary_io, 0.7) in decode else "all"
            head = decode[machine, domain, 0.0, primary_io, 0.7]
            summary[machine] = head
            rows.append([f"{mark(head['tok_s'])} {machine}", f"{budget / 1e9:g} GB", domain,
                         f"{head['cache_experts']:,}", f"**{head['tok_s']:.1f}**"])

    L = []
    chips = " and ".join(profile["chip"].removeprefix("Apple ") for profile in profiles.values())
    L += [f"# Phase 0 results: Qwen4-35B-A3B expert streaming on {chips}", "",
          (f"Projected decode at K={model['k']}, η=0.7, mean read latency where measured "
           f"(target {TARGET:g}, stretch {STRETCH:g} tok/s). Projections combine routing traces, cache simulation "
           "and hardware inputs; no engine exists yet."), ""]
    L += table(["Target", "Engine budget", "Tokens", "Cached experts", "Projected tok/s"], rows) + [""]
    if "m4" in profiles:
        L += [("**M4 Pro clean/shared are memory-budget scenarios.** Both use the same M4 Pro component and I/O "
               "inputs. Their different projections reflect the cache budget, not a measured VM slowdown, "
               "paging effect, or change in GPU/SSD performance."), ""]

    L += ["## Decode projection", ""]
    rows = []
    for profile in profiles.values():
        scenarios = [(io, 0.7) for io in profile["io_models"]]
        if (eta_probe := profile["measured_eta"]) and eta_probe != 0.7:
            scenarios += [(io, eta_probe) for io in profile["io_models"] if not io.endswith("/p90")]
        for machine in profile["targets"]:
            for sim in sims:
                minw = sim["min_weight"]
                for dom in ("self", "all"):
                    for io, eta in scenarios:
                        r = decode.get((machine, dom, minw, io, eta))
                        if r is None:
                            continue
                        rows.append([f"{mark(r['tok_s'])} {machine}", dom, f"{minw:g}", f"{r['avg_k']:.2f}",
                                     f"{r['cache_experts']} ({r['cache_share']:.0%})", r["policy"], f"{r['hit_rate']:.3f}",
                                     f"{r['belady_hit_rate']:.3f}", f"{r['miss_layers_per_token']:.1f}",
                                     f"{r['t_compute_ms']:.1f}", f"{r['t_io_ms']:.1f}", f"{r['t_sync_ms']:.1f}",
                                     f"{eta:g}", io, f"**{r['tok_s']:.1f}**", f"{r['tok_s_pregate_ideal']:.1f}",
                                     f"{r['tok_s_bandwidth_only']:.1f}"])
    L += table(["Machine", "Tokens", "Min weight", "Avg K", "Cache", "Policy", "Hit", "Belady", "Miss layers/tok",
                "Compute ms", "I/O ms", "of which sync ms", "η", "I/O model", "tok/s", "Ideal pre-gate tok/s",
                "Bandwidth-only tok/s"], rows)
    L += ["", ("- **Tokens:** `self` is text the model generated itself (decode-like); `all` blends every test document, "
          "most of which is prompt text."),
          "- **Min weight:** experts whose normalized router weight is below it are skipped (adaptive K); the top expert is always kept.",
          ("- **η:** fraction of each hardware profile's unified-memory bandwidth. 0.7 is assumed; the other "
           "value, where shown, uses that profile's measured 4-bit matvec as an optimistic reference."),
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

    L += ["## By-domain cache miss distributions", ""]
    groups = {}
    for machine, head in summary.items():
        pol = head["policy"]
        near = min((r["capacity"] for r in base["runs"] if policy_key(r) == pol),
                   key=lambda c: abs(c - head["cache_experts"]))
        groups.setdefault((near, pol), []).append(machine)
    for (near, pol), machines in groups.items():
        run = next(r for r in base["runs"] if r["capacity"] == near and policy_key(r) == pol)
        L += [f"### {near} cached experts ({pol})", "",
              f"Closest simulated capacity for: {', '.join(machines)}.", ""]
        rows = []
        for dom, hit in sorted(run["by_domain"].items()):
            h = run["by_domain_layer_miss_hist"][dom]
            total = sum(h) or 1
            rows.append([dom, f"{hit:.3f}"] + [f"{v / total:.3f}" for v in h])
        h = run["layer_miss_hist"]
        total = sum(h) or 1
        rows.append(["**all**", f"{run['hit_rate']:.3f}"] + [f"{v / total:.3f}" for v in h])
        L += table(["Domain", "Hit"] + [f"P({m} misses)" for m in range(len(h))], rows) + [""]
    L += ["P(m misses) is the share of (token, layer) steps with exactly m expert misses; every m ≥ 1 pays a GPU sync.", ""]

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

    L += ["## Prefill (chunk-size sweep, bulk reads at modeled SSD rate)", "",
          ("Pinned counts are independent simulation inputs, not a claim that each count fits every target budget. "
           "Compute and bulk-read rates are hardware-specific, not budget-specific."), ""]
    rows = [[profiles[p["hardware_profile"]]["chip"], p["io_model"], p["chunk"], p["pinned"],
             f"{p['experts_per_chunk']:.0f}", f"{p['loads_per_token']:.2f}", f"{p['t_io_ms_per_token']:.2f}",
             f"{p['t_compute_ms_per_token']:.2f}", f"{p['tok_s_serial']:.0f}"] for p in speed["prefill"]]
    L += table(["Hardware", "I/O model", "Chunk", "Pinned", "Experts/chunk", "Loads/token",
                "I/O ms/token", "Compute ms/token", "tok/s"], rows) + [""]

    L += ["## Model bytes (UD-Q4_K_XL GGUF)", ""]
    rows = [[k, f"{c['params'] / 1e9:.3f}B", f"{c['bytes'] / 1e9:.2f} GB", c["tensors"]]
            for k, c in sorted(params["classes"].items(), key=lambda kv: -kv[1]["params"])]
    L += table(["Class", "Params", "GGUF bytes", "Tensors"], rows)
    constants = speed["constants"]
    L += ["", (f"Engine assumptions: expert {model['expert_bytes'] / 1e6:.2f} MB at 4.5 bits, resident set "
          f"{model['resident_bytes'] / 1e9:.2f} GB at 5 bits, {constants['kv_and_state'] / 1e9:g} GB KV/state "
          f"at 32K context, and {constants['scratch'] / 1e9:g} GB scratch. The remainder of the engine budget "
          f"is available for the expert cache. {model['engram_rows_per_token']} Engram rows are gathered per token "
          f"(once, first use at layer {model['first_ple_layer']})."), ""]

    L += ["## Hardware measurements and assumptions", ""]
    for key, profile in profiles.items():
        L += hardware_section(profile, probes[key])
    baseline = d / "m4-baseline" / "summary.json"
    if baseline.is_file():
        measured = json.loads(baseline.read_bytes())
        L += ["## M4 Pro runtime baselines", "", *measured["report_lines"], "",
              "[Baseline receipt and raw logs](results/m4-baseline/summary.json)", ""]

    L += ["## Receipts", ""]
    L += [f"- {kv.split('=', 1)[0]}: {kv.split('=', 1)[1]}" for kv in a.receipt]
    L += ["- Model and simulation outputs: `results/*.json`"]
    for profile in profiles.values():
        for field, label in (("probe", "component probe"), ("cohorts", "fixed cohorts")):
            if artifact := profile[field]:
                L += [(f"- [{profile['chip']} {label}](probe/results/{artifact['file']}) "
                       f"(SHA-256 `{artifact['sha256']}`)")]
        if receipt := profile.get("cohort_receipt"):
            for field, label in (("source_sha256", "source SHA-256"), ("binary_sha256", "binary SHA-256")):
                if receipt.get(field):
                    L += [f"- {profile['chip']} cohort {label}: `{receipt[field]}`"]
    L += [""]

    L += ["## Caveats", "",
          "- Decode and prefill model tables are projections. Any measured runtime baseline is labeled separately."]
    if probes["m1"] is not None:
        L += ["- The M1 component probe used the 8 GB M1; the 16 GB machine's SSD may differ."]
    L += ["- Sync timing covers serial probe iterations. GPU power state was not measured; a decode loop may differ.",
          "- Routing was traced with llama.cpp CPU inference of UD-Q4_K_XL; a 4.5-bit MLX-style quantization may route slightly differently.",
          "- The test stream concatenates conversations; real use alternates long idle gaps and app memory pressure.", ""]
    a.out.write_text("\n".join(L))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
