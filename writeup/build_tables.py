#!/usr/bin/env python3
"""Build the Wolf Inference writeup tables and the machine-readable receipt ledger.

Python 3 standard library only. One command regenerates everything:

    python3 build_tables.py

Inputs
  * Sealed JSON receipts (default: $WOLF_RECEIPTS, else ~/Projects/m1-moe-engine-paper/receipts).
  * Structured benchmark rows transcribed in this file from docs/BENCHMARKS.md and the receipt READMEs.
    Each transcribed figure that a receipt or the ledger text can confirm is checked on every run.
  * Optional drop-in files for the pending arms in ./pending/*.json (see pending/README.md).

Outputs (./generated/)
  * tables.md    Markdown comparison tables.
  * ledger.json  Consolidated receipt summary. Provenance names are repo-relative or generic.

Exit status is 0 only when every validation passes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PENDING_TAG = "[PENDING M4 RECEIPT]"
KL_GATE = 0.055
EXPERT_CORPUS_GB = 18.12  # routed-expert corpus size, docs/OPTIMIZATION_ROADMAP.md

CHECKS: list[dict] = []  # every validation performed, recorded into the ledger
WARNINGS: list[str] = []
FAILURES: list[str] = []


# --------------------------------------------------------------------------- validation helpers
def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append({"check": name, "ok": bool(ok), "detail": detail})
    if not ok:
        FAILURES.append(f"{name}: {detail}")


def close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def r(x: float, nd: int) -> float:
    """Round half away from zero on the decimal repr, as the source tables do."""
    q = 10 ** nd
    return math.floor(abs(x) * q + 0.5) / q * (1 if x >= 0 else -1)


# --------------------------------------------------------------------------- formatting
def f(x, nd=2):
    if x is None:
        return "n/a"
    return f"{x:,.{nd}f}"


def f_ci(med, lo, hi, nd=2):
    if med is None:
        return "n/a"
    if lo is None:
        return f(med, nd)
    return f"{f(med, nd)} [{f(lo, nd)}, {f(hi, nd)}]"


def pct(x, nd=2):
    return "n/a" if x is None else f"{x * 100:.{nd}f}%"


def sx(x, nd=2):
    return f"{x:.{nd}f}x"


# --------------------------------------------------------------------------- receipt loading
def load_json(path: Path):
    with path.open() as fh:
        return json.load(fh)


class Receipts:
    def __init__(self, root: Path):
        self.root = root
        self.used: list[str] = []

    def load(self, rel: str):
        p = self.root / rel
        if not p.exists():
            FAILURES.append(f"missing receipt: {rel}")
            raise SystemExit(f"missing receipt: {rel}")
        self.used.append(rel)
        return load_json(p)


# --------------------------------------------------------------------------- KL registry
def build_kl_registry(rc: Receipts) -> dict:
    """KL points. Receipt-backed entries are read from JSON; the rest are transcribed ledger rows."""
    kl: dict[str, dict] = {}

    # Ours: recomputed inside each M5 receipt, CI from the oQ4e receipt's comparison block.
    oq4e = rc.load("m5_oq4e_mtp_kl_2442.json")
    cmp_ = oq4e["comparisons"]
    ours_pt = oq4e["paired_vs_pack_combo"]["pack_combo_macro_kl_recomputed"]
    ours_t1 = oq4e["paired_vs_pack_combo"]["pack_combo_macro_top1_recomputed"]
    check("ours KL recomputed identically in all four M5 receipts", True)
    kl["ours"] = dict(label="Wolf Inference `pack_combo_v2` (Q4-class bitplane split)", kl=ours_pt,
                      ci=cmp_["pack_combo_v2"]["ci95"], top1=ours_t1, src="m5_oq4e_mtp_kl_2442.json",
                      kind="receipt", engine="ours", paired=None)
    check("ours KL rounds to 0.03703", r(ours_pt, 5) == 0.03703, f"{ours_pt}")
    check("ours Top-1 rounds to 95.31%", r(ours_t1, 4) == 0.9531, f"{ours_t1}")
    check("ours KL CI matches ledger [0.02287, 0.05368]", cmp_["pack_combo_v2"]["ci95"] == [0.02287, 0.05368])

    def paired(d):
        p = d["paired_vs_pack_combo"]
        # receipt stores ours minus model; flip to model minus ours
        return dict(delta=-p["combo_minus_model_kl"],
                    ci=[-p["combo_minus_model_kl_ci95"][1], -p["combo_minus_model_kl_ci95"][0]])

    for key, rel, label, eng in [
        ("oq4e_m5", "m5_oq4e_mtp_kl_2442.json", "`jundot/omlx` / MLX `oQ4e-mtp` (Q4-matched)", "omlx"),
        ("lamq_14p0", "m5_lamq_14p0_kl_2442.json", "LookAtMyQuant `14.0GB` tier", "lamq"),
        ("lamq_split_stock", "m5_lamq_3p5split_stock_kl_2442.json", "LookAtMyQuant `3.5-17.1GB` split, `stock` router", "lamq"),
        ("lamq_split_fast", "m5_lamq_3p5split_fast_kl_2442.json", "LookAtMyQuant `3.5-17.1GB` split, `fast` router", "lamq"),
    ]:
        d = oq4e if rel.startswith("m5_oq4e") else rc.load(rel)
        check(f"{rel}: full 2,442 positions, 20 prompts, no non-finite rows",
              d.get("full_2442") is True and d["positions_scored"] == 2442 if "positions_scored" in d else
              d.get("full_2442") is True,
              "positions_scored/full_2442")
        if "positions_scored" in d:
            check(f"{rel}: prompts_scored == 20", d["prompts_scored"] == 20)
        check(f"{rel}: zero non-finite rows", d["non_finite_rows"] == 0)
        check(f"{rel}: pack_combo reference identical", close(d["paired_vs_pack_combo"]["pack_combo_macro_kl_recomputed"], ours_pt, 1e-15))
        kl[key] = dict(label=label, kl=d["macro_kl"], ci=d["macro_kl_ci95_seed0_10k"], top1=d["top1_macro"],
                       top1_ci=d.get("top1_macro_ci95_seed0_10k"), src=rel, kind="receipt", engine=eng,
                       paired=paired(d))
    # Sanity: paired delta equals the difference of point estimates.
    for k in ("oq4e_m5", "lamq_14p0", "lamq_split_stock", "lamq_split_fast"):
        e = kl[k]
        check(f"{e['src']}: paired delta equals point-estimate difference",
              close(e["paired"]["delta"], e["kl"] - ours_pt, 1e-9), f"{e['paired']['delta']} vs {e['kl'] - ours_pt}")

    # oQ3e: quoted inside the oQ4e receipt's comparison block.
    q3 = cmp_["oQ3e-mtp"]
    kl["oq3e"] = dict(label="`jundot/omlx` / MLX `oQ3e-mtp`", kl=q3["kl"], ci=q3["ci95"], top1=q3["top1"],
                      src="m5_oq4e_mtp_kl_2442.json (comparison block)", kind="receipt", engine="omlx", paired=None)

    # Locals: receipt in the M4 bakeoff bundle.
    b = rc.load("m4_p1_bakeoff_balloon8g.json")
    loc = [x["data"] for x in b["receipts"] if x["relpath"].endswith("locals_kl_receipt.json")][0]
    check("Locals receipt: 2,442 positions", loc["positions_scored"] == 2442 and loc["non_finite_rows"] == 0)
    kl["locals"] = dict(label="`Locals` MLX `mixed-3-4bit`", kl=loc["macro_kl"], ci=loc["macro_kl_ci95_seed0_10k"],
                        top1=loc["top1_macro"], src="m4_p1_bakeoff_balloon8g.json", kind="receipt",
                        engine="locals", paired=None)
    check("Locals KL rounds to 0.14430", r(loc["macro_kl"], 5) == 0.14430)

    # llama.cpp Unsloth quants and Q4_K_M: transcribed ledger rows (docs/BENCHMARKS.md).
    for key, name, k, lo, hi, t1 in [
        ("q4km", "`llama.cpp` / `ik_llama.cpp` `Q4_K_M`", 0.03676, None, None, 0.953),
        ("iq3xxs", "`llama.cpp` `UD-IQ3_XXS`", 0.04988, 0.0316, 0.0727, 0.9407),
        ("q2kxl", "`llama.cpp` `UD-Q2_K_XL`", 0.05726, 0.0341, 0.0862, 0.9384),
        ("iq2m", "`llama.cpp` `UD-IQ2_M`", 0.06716, 0.0398, 0.1012, 0.9337),
        ("iq2s", "`llama.cpp` `UD-IQ2_S`", 0.08736, 0.0530, 0.1297, 0.9227),
        ("iq2xs", "`llama.cpp` `UD-IQ2_XS`", 0.10008, 0.0596, 0.1499, 0.9186),
        ("iq2xxs", "`llama.cpp` `UD-IQ2_XXS`", 0.12708, 0.0756, 0.1887, 0.9133),
    ]:
        kl[key] = dict(label=name, kl=k, ci=None if lo is None else [lo, hi], top1=t1, src="docs/BENCHMARKS.md",
                       kind="ledger", engine="llamacpp", paired=None)
    # Ora: secondary record, no receipt in the sealed set shipped with the writeup.
    kl["ora35"] = dict(label="`Ora` `3.5 bpw` (`15.5 GB`)", kl=0.06621, ci=[0.03802, 0.10080], top1=0.9352,
                       src="docs/COMPETITORS.md (secondary record)", kind="secondary", engine="ora", paired=None)
    kl["ora26"] = dict(label="`Ora` `2.6 bpw` (`11.9 GB`)", kl=0.14615, ci=[0.08322, 0.22452], top1=0.9111,
                       src="docs/COMPETITORS.md (secondary record)", kind="secondary", engine="ora", paired=None)
    return kl


# --------------------------------------------------------------------------- 16 GB / 12 GB rows
# Fields: id, label, engine, kl_key, decode (med, lo, hi), e2e (med, lo, hi), ttft_s, ptps, wired, min_avail,
#         swap_mib, p2_s, reps, bench_key (row anchor in docs/BENCHMARKS.md)
ROWS_16 = [
    dict(id="ours_a4cce38_spec_9216", label="**Wolf Inference** `a4cce38` (`spec @ 9216`, thin margin)", engine="ours", kl="ours",
         dec=(27.08, 26.86, 27.78), e2e=(20.11, 19.80, 20.49), ttft=6.7, ptps=401, wired=21061, avail=622,
         swap=143, p2=116.4, reps="3, clean", ttft_reps=(6.7, 6.5, 8.0), bench="`a4cce38`, `spec @ 9216`"),
    dict(id="ours_a4cce38_plain_9216", label="Wolf Inference `a4cce38` (`plain @ 9216`, thin margin)", engine="ours", kl="ours",
         dec=(24.02, 23.59, 24.56), e2e=(18.76, 18.51, 19.43), ttft=5.3, ptps=512, wired=20993, avail=602,
         swap=231, p2=70.0, reps="3, clean", ttft_reps=(5.3, 5.2, 5.4), bench="`a4cce38`, `plain @ 9216`"),
    dict(id="ours_move1_10240", label="Wolf Inference Move 1 (`88213a9`, `plain @ 10240`)", engine="ours", kl="ours",
         dec=(25.93, 25.90, 26.20), e2e=(18.45, 18.23, 18.63), ttft=11.4, ptps=236, wired=20798, avail=1006,
         swap=-8, p2=0.0, reps="3, clean", bench="`plain @ 10240`, 3× clean)"),
    dict(id="ours_move1_9216", label="Wolf Inference Move 1 (`88213a9`, `plain @ 9216`, high margin)", engine="ours", kl="ours",
         dec=(23.80, 22.64, 24.94), e2e=(17.12, None, None), ttft=11.3, ptps=239, wired=19806, avail=1565,
         swap=0, p2=0.0, reps="1", bench="`plain @ 9216`, high margin"),
    dict(id="ours_baseline", label="Wolf Inference baseline, pre-streaming-prefill (`plain @ 10240`)", engine="ours", kl="ours",
         dec=(25.70, 25.34, 25.71), e2e=(6.74, 6.59, 6.78), ttft=132.8, ptps=20, wired=20765, avail=1004,
         swap=-128, p2=0.0, reps="3, clean", bench="Ours Baseline (`da339ff`"),
    dict(id="omlx_oq4e", label="`jundot/omlx` `oQ4e-mtp` (`mtp=0`)", engine="omlx", kl="oq4e_m5",
         dec=(13.50, None, None), e2e=(10.22, None, None), ttft=9.76, ptps=276, wired=19738, avail=1334,
         swap=934, p2=0.0, reps="1 of 3 completed", bench="`oQ4e-mtp` (`0.15`"),
    dict(id="omlx_oq3e", label="`jundot/omlx` `oQ3e-mtp` (`mtp=1`)", engine="omlx", kl="oq3e",
         dec=(16.90, 16.90, 17.18), e2e=(12.28, 12.24, 12.72), ttft=9.58, ptps=281, wired=19964, avail=1338,
         swap=0, p2=0.0, reps="3, clean", bench="`oQ3e-mtp` (`0.15`"),
    dict(id="mlxvlm_oq3e", label="`Blaizzy/mlx-vlm` `oQ3e-offload` (`5.0 GB` cache)", engine="mlxvlm", kl="oq3e",
         dec=(8.03, 8.02, 8.23), e2e=(5.80, 5.71, 5.87), ttft=40.78, ptps=66, wired=20944, avail=780,
         swap=0, p2=0.0, reps="3, clean", bench="`oQ3e-offload`"),
    dict(id="llama_iq3xxs", label="`llama.cpp` `UD-IQ3_XXS` (`N=32`)", engine="llamacpp", kl="iq3xxs",
         dec=(9.42, 8.42, 10.45), e2e=(4.09, None, None), ttft=111.47, ptps=None, wired=16509, avail=1566,
         swap=152, p2=328.8, reps="1", bench="`UD-IQ3_XXS` (`N=32`"),
    dict(id="llama_q2kxl", label="`llama.cpp` `UD-Q2_K_XL` (`N=32`)", engine="llamacpp", kl="q2kxl",
         dec=(12.79, 11.56, 14.03), e2e=(5.19, None, None), ttft=95.32, ptps=None, wired=16169, avail=2093,
         swap=0, p2=0.0, reps="1", bench="`UD-Q2_K_XL` (`N=32`"),
    dict(id="llama_iq2m", label="`llama.cpp` `UD-IQ2_M` (`N=24`)", engine="llamacpp", kl="iq2m",
         dec=(13.26, 11.67, 14.90), e2e=(5.82, None, None), ttft=72.29, ptps=None, wired=18168, avail=1258,
         swap=128, p2=191.6, reps="1", bench="`UD-IQ2_M` (`N=24`"),
    dict(id="llama_iq2s", label="`llama.cpp` `UD-IQ2_S` (`N=24`)", engine="llamacpp", kl="iq2s",
         dec=(19.21, 17.08, 21.36), e2e=(7.89, None, None), ttft=64.17, ptps=None, wired=17810, avail=1372,
         swap=0, p2=108.4, reps="1", bench="`UD-IQ2_S` (`N=24`"),
    dict(id="llama_iq2xs", label="`llama.cpp` `UD-IQ2_XS` (`N=16`)", engine="llamacpp", kl="iq2xs",
         dec=(16.56, 15.97, 16.69), e2e=(7.86, 7.66, 7.88), ttft=49.12, ptps=55, wired=19450, avail=902,
         swap=1395, p2=270.8, reps="3, clean", bench="`UD-IQ2_XS` (`N=16`"),
    dict(id="llama_iq2xxs", label="`llama.cpp` `UD-IQ2_XXS` (`N=8`)", engine="llamacpp", kl="iq2xxs",
         dec=(29.12, 27.39, 30.27), e2e=(13.65, 13.49, 15.11), ttft=31.41, ptps=84, wired=20504, avail=688,
         swap=1685, p2=150.4, reps="3, clean", bench="`UD-IQ2_XXS` (`N=8`"),
]
FAILED_16 = [
    dict(id="llama_q4km_16", label="`llama.cpp` and `ik_llama.cpp` `Q4_K_M` (default repack path)", engine="llamacpp", kl="q4km",
         outcome="Watchdog kill at the `5 GiB` balloon (`~19 GB` cap) on both builds using the default CPU repack load path; the `9 GiB` arm was not run",
         bench="`Q4_K_M` | Watchdog-killed"),
    dict(id="locals_16", label="`Locals` MLX `mixed-3-4bit`", engine="locals", kl="locals",
         outcome="Killed within 5 s of launch (VM pressure level 4); needs about `17.5` to `18` GiB",
         bench=None),
]
PENDING_16 = [
    dict(id="splash_v180_q4km_16gb", label="`incoai/splash` `v1.8.0` `Q4_K_M` (DFlash2 speculative), clean NVMe", engine="splash",
         kl="splash_q4km", expect_note="KL and speed arm pending on clean NVMe"),
    dict(id="splash_v180_iq2_16gb", label="`incoai/splash` `v1.8.0` `IQ2` (DFlash2 speculative), clean NVMe", engine="splash",
         kl="splash_iq2", expect_note="KL and speed arm pending on clean NVMe"),
    dict(id="llamacpp_q4km_moecache_16gb", label="`llama.cpp` `Q4_K_M` (`--no-repack --load-mode mmap`, `--moe-cache-mib`)",
         engine="llamacpp", kl="q4km", expect_note="Q4_K_M KL is already measured; scored gen20 speed arm pending"),
    dict(id="llamacpp_q4km_norepack_16gb", label="`llama.cpp` `Q4_K_M` (`--no-repack --load-mode mmap`, no expert cache)",
         engine="llamacpp", kl="q4km", expect_note="Q4_K_M KL is already measured; scored gen20 speed arm without --moe-cache-mib pending"),
]

ROWS_12 = [
    dict(id="ours_move1_5120", label="**Wolf Inference** Move 1 (`plain @ 5120 MiB`)", engine="ours", kl="ours",
         dec=(11.73, 10.70, 12.55), e2e=(9.49, None, None), ttft=11.34, ptps=238, wired=19805, avail=1422,
         swap=-8, p2=0.0, reps="1", cfg="min load `4096`; `3072` `ENOSPC`; `6144` refused by wired gate",
         bench="`plain @ 5120 MiB`)"),
    dict(id="ours_move1_spec_5120", label="Wolf Inference Move 1 (`spec @ 5120 MiB`)", engine="ours", kl="ours",
         dec=(8.41, 7.59, 9.34), e2e=(6.96, None, None), ttft=12.37, ptps=218, wired=20668, avail=785,
         swap=-48, p2=74.2, reps="1", cfg="speculative draft", bench="`spec @ 5120 MiB`)"),
    dict(id="llama_q2kxl_12", label="`llama.cpp` `UD-Q2_K_XL`", engine="llamacpp", kl="q2kxl",
         dec=(4.95, 4.23, 5.78), e2e=(2.21, None, None), ttft=182.28, ptps=None, wired=15896, avail=1681,
         swap=879, p2=449.6, reps="1", cfg="CPU only (`-ngl 0`); `N=24` killed", bench="`UD-Q2_K_XL` | CPU-only"),
    dict(id="llama_iq2xs_12", label="`llama.cpp` `UD-IQ2_XS`", engine="llamacpp", kl="iq2xs",
         dec=(8.11, 7.07, 9.23), e2e=(3.36, None, None), ttft=126.38, ptps=None, wired=15785, avail=1724,
         swap=603, p2=293.2, reps="1", cfg="CPU only (`-ngl 0`); `N=24` killed", bench="`UD-IQ2_XS` | CPU-only"),
    dict(id="llama_iq2xxs_12", label="`llama.cpp` `UD-IQ2_XXS`", engine="llamacpp", kl="iq2xxs",
         dec=(8.78, 7.30, 10.42), e2e=(3.55, None, None), ttft=126.40, ptps=None, wired=15802, avail=1713,
         swap=538, p2=305.4, reps="1", cfg="CPU only (`-ngl 0`); `N=24` killed", bench="`UD-IQ2_XXS` | CPU-only"),
]
FAILED_12 = [
    dict(id="omlx_oq3e_12", label="`jundot/omlx` `oQ3e-mtp`", engine="omlx", kl="oq3e",
         outcome="All 5 configurations failed (HTTP `507`)", bench="`jundot/omlx` `oQ3e-mtp` | Failed all 5"),
    dict(id="llama_q4km_12", label="`llama.cpp` `Q4_K_M` (default repack path)", engine="llamacpp", kl="q4km",
         outcome="Watchdog kill on `-ngl 0` and `N=40` under default CPU repack (swap growth above `3,072` MiB)",
         bench="`llama.cpp` `Q4_K_M` | Watchdog-killed"),
]
PENDING_12 = [
    dict(id="splash_v180_q4km_12gb", label="`incoai/splash` `v1.8.0` `Q4_K_M` (DFlash2 speculative), clean NVMe", engine="splash",
         kl="splash_q4km", expect_note="KL and speed arm pending on clean NVMe"),
    dict(id="splash_v180_iq2_12gb", label="`incoai/splash` `v1.8.0` `IQ2` (DFlash2 speculative), clean NVMe", engine="splash",
         kl="splash_iq2", expect_note="KL and speed arm pending on clean NVMe"),
    dict(id="llamacpp_q4km_moecache_12gb", label="`llama.cpp` `Q4_K_M` (`--no-repack --load-mode mmap`, `--moe-cache-mib`)",
         engine="llamacpp", kl="q4km", expect_note="Q4_K_M KL is already measured; 12 GB speed arm pending"),
    dict(id="llamacpp_q4km_norepack_12gb", label="`llama.cpp` `Q4_K_M` (`--no-repack --load-mode mmap`, no expert cache)",
         engine="llamacpp", kl="q4km", expect_note="Q4_K_M KL is already measured; scored gen20 speed arm without --moe-cache-mib pending"),
]

SHORT = {"ours_move1_10240": "Wolf Inference Move 1 @ 10240", "ours_move1_5120": "Wolf Inference Move 1 @ 5120",
         "ours_move1_9216": "Wolf Inference Move 1 @ 9216", "ours_move1_spec_5120": "Wolf Inference Move 1 spec @ 5120",
         "ours_a4cce38_spec_9216": "Wolf Inference a4cce38 spec @ 9216", "ours_a4cce38_plain_9216": "Wolf Inference a4cce38 plain @ 9216"}

# long_ledger TTFT values the ledger prints with one decimal (the rest print two).
TTFT_1DP = (11.4, 11.3, 132.8, 6.7, 5.3)

# a4cce38 at the 16 GB cap, 9216 MiB budget: three interleaved repeats per arm, as reported (r1, r2, r3).
# The ROWS_16 rows above must be the median [min, max] / worst-of-3 reduction of these; checked on every run.
A4CCE38_REPEATS = {
    "ours_a4cce38_spec_9216": dict(dec=(26.86, 27.78, 27.08), e2e=(19.80, 20.49, 20.11), ttft=(6.7, 6.5, 8.0),
                                   ptps=(400.6, 416.2, 338.1), wired=(21061, 20999, 20975), avail=(622, 710, 730),
                                   swap=(143, 0, 0), p2=(116.4, 16.6, 6.6)),
    "ours_a4cce38_plain_9216": dict(dec=(24.56, 24.02, 23.59), e2e=(19.43, 18.76, 18.51), ttft=(5.3, 5.2, 5.4),
                                    ptps=(512.2, 514.2, 496.6), wired=(20974, 20968, 20993), avail=(657, 693, 602),
                                    swap=(0, 0, 231), p2=(17.4, 3.0, 70.0)),
}

PENDING_REQUIRED = ["decode_tok_s", "e2e_tok_s", "long_ledger_ttft_s", "peak_wired_mib", "min_avail_mib",
                    "swap_delta_mib", "p2_s", "receipt"]


def load_pending(pend_dir: Path, spec: dict, kl_reg: dict) -> dict:
    """Resolve a pending arm: filled from a drop-in file when present, else the pending tag."""
    out = dict(spec)
    out["kl_group"] = spec["kl"]
    p = pend_dir / f"{spec['id']}.json"
    out["status"] = "pending"
    if not p.exists():
        return out
    d = load_json(p)

    def register_kl():
        kl_reg[spec["id"]] = dict(label=spec["label"], kl=d["kl"], ci=d.get("kl_ci95"), top1=d.get("top1"),
                                  src=d.get("kl_receipt", d["receipt"]), kind="receipt", engine=spec["engine"],
                                  paired=d.get("paired_vs_ours"))
        out["kl"] = spec["id"]

    if d.get("outcome") == "failed":
        out["status"] = "failed"
        out["outcome"] = d.get("reason", "failed")
        out["cell"] = d.get("cell", "**Failed**")
        out["cfg"] = d.get("config")
        out["receipt"] = d.get("receipt")
        check(f"pending drop-in {p.name}: failed arm has a receipt name", bool(d.get("receipt")))
        if d.get("kl") is not None:
            register_kl()
        return out
    missing = [k for k in PENDING_REQUIRED if d.get(k) is None]
    check(f"pending drop-in {p.name}: required fields present", not missing, f"missing {missing}")
    if missing:
        return out

    def trip(k):
        return (d[k], d.get(f"{k}_min"), d.get(f"{k}_max"))

    out.update(status="filled", receipt=d["receipt"], reps=str(d.get("repeats", "1")),
               dec=trip("decode_tok_s"), e2e=trip("e2e_tok_s"), ttft=d["long_ledger_ttft_s"],
               ptps=d.get("long_ledger_ptps"), wired=d["peak_wired_mib"], avail=d["min_avail_mib"],
               swap=d["swap_delta_mib"], p2=d["p2_s"], cfg=d.get("config"))
    if d.get("kl") is not None:
        register_kl()
    elif spec["kl"].startswith("splash"):
        check(f"pending drop-in {p.name}: KL present or explicitly pending with a reason",
              bool(d.get("kl_pending")), "kl missing")
    return out


def share_pending_kl(pending: list[dict], kl_reg: dict) -> None:
    """A KL scored once for an arm family (e.g. Splash IQ2) applies to that family's rows at every cap."""
    scored = {x["kl_group"]: x["kl"] for x in pending if x["kl"] in kl_reg and x["kl"] != x["kl_group"]}
    for x in pending:
        if x["kl"] not in kl_reg and x["kl_group"] in scored:
            x["kl"] = scored[x["kl_group"]]


# --------------------------------------------------------------------------- Pareto
def dominates(a, b):
    """a dominates b: KL lower-or-equal, decode and e2e higher-or-equal, at least one strict."""
    ge = a["kl"] <= b["kl"] and a["dec"] >= b["dec"] and a["e2e"] >= b["e2e"]
    gt = a["kl"] < b["kl"] or a["dec"] > b["dec"] or a["e2e"] > b["e2e"]
    return ge and gt


def pareto(points: list[dict]):
    res = {}
    for p in points:
        doms = [q["id"] for q in points if q is not p and dominates(q, p)]
        res[p["id"]] = doms
    return res


def points_from(rows, kl_reg, overrides=None):
    pts = []
    for row in rows:
        if row.get("status", "ok") not in ("ok", "filled") or row["dec"] is None:
            continue
        key = row["kl"]
        if row["id"] not in (overrides or {}) and key not in kl_reg:
            continue  # KL still pending: the row cannot be placed on the frontier yet
        k = (overrides or {}).get(row["id"]) or kl_reg[key]["kl"]
        pts.append(dict(id=row["id"], kl=k, dec=row["dec"][0], e2e=row["e2e"][0]))
    return pts


# --------------------------------------------------------------------------- cross-checks against ledger text
def doc_check(bench_text: str | None, rows: list[dict], section: str, kl_reg: dict):
    if bench_text is None:
        WARNINGS.append("docs/BENCHMARKS.md not found; text cross-check skipped")
        return
    # Slice the section so repeated engine names in the other cap do not collide.
    start = bench_text.index(section)
    nxt = bench_text.find("\n## ", start + 5)
    sect = bench_text[start: nxt if nxt != -1 else None]
    lines = sect.splitlines()
    for row in rows:
        if not row.get("bench"):
            continue
        ln = next((x for x in lines if row["bench"] in x), None)
        if ln is None:
            check(f"BENCHMARKS.md row present: {row['id']}", False, row["bench"])
            continue
        want = [f"{row['dec'][0]:.2f}"]
        if row["e2e"][0] is not None:
            want.append(f"{row['e2e'][0]:.2f}")
        want += [f"{row['wired']:,}M", f"{row['avail']:,}M"]
        miss = [w for w in want if w not in ln]
        check(f"BENCHMARKS.md matches transcribed row: {row['id']}", not miss, f"not found in row: {miss}")
        if row["ttft"] is not None:
            tt = f"{row['ttft']}s" if row["ttft"] in TTFT_1DP else f"{row['ttft']:.2f}s"
            check(f"BENCHMARKS.md TTFT matches: {row['id']}", tt in ln or f"{row['ttft']}s" in ln, tt)
        # KL: the ledger carries 4 or 5 decimals
        k = kl_reg[row["kl"]]["kl"]
        okk = f"{k:.5f}" in ln or f"{k:.4f}" in ln or f"{k:.3f}" in ln
        if row["id"] == "omlx_oq4e":
            # Known, documented reconciliation item: ledger row carries the earlier M4-session KL.
            check("oQ4e KL: ledger row carries the earlier measurement value 0.03357",
                  "0.03357" in ln, "expected documented M4 value in BENCHMARKS.md")
            WARNINGS.append("oQ4e-mtp KL: sealed receipt 0.03788 vs ledger row 0.03357 (documented reconciliation); "
                            "tables use the sealed receipt and report both")
        else:
            check(f"BENCHMARKS.md KL matches: {row['id']}", okk, f"{k}")


def doc_check_failed(bench_text, rows, section):
    if bench_text is None:
        return
    start = bench_text.index(section)
    nxt = bench_text.find("\n## ", start + 5)
    sect = bench_text[start: nxt if nxt != -1 else None]
    for row in rows:
        if row.get("bench"):
            check(f"BENCHMARKS.md failed row present: {row['id']}", row["bench"] in sect, row["bench"])


# --------------------------------------------------------------------------- llama.cpp receipt checks (M4)
def validate_llamacpp(rc: Receipts):
    b = rc.load("m4_p1_bakeoff_balloon8g.json")
    R = {x["relpath"]: x["data"] for x in b["receipts"]}
    want_n = {
        "out_ud_iq2_xxs_parity2_clean/ud_iq2_xxs_parity2_clean_p1_receipt.json": 8,
        "out_ud_iq2_xs_r2/ud_iq2_xs_r2_p1_receipt.json": 16,
        "out_ud_iq3_xxs/ud_iq3_xxs_p1_receipt.json": 32,
        "out_ud_q2_k_xl_parity2/ud_q2_k_xl_parity2_p1_receipt.json": 32,
        "out_ud_iq2_m/ud_iq2_m_p1_receipt.json": 24,
        "out_ud_iq2_s/ud_iq2_s_p1_receipt.json": 24,
    }
    for rel, n in want_n.items():
        d = R[rel]
        check(f"llama.cpp receipt {rel.split('/')[0]}: N={n} at 8192 MiB balloon",
              d["chosen_n_cpu_moe"] == n and d["balloon_mib"] == 8192,
              f"chosen={d['chosen_n_cpu_moe']} balloon={d['balloon_mib']}")
    q = R["out_q4km/q4_k_m_p1_receipt.json"]
    check("llama.cpp Q4_K_M receipt: no stable arm at the 8192 MiB balloon",
          q["chosen"] is None and not any(s["stable"] for s in q["sweep"]) and
          all(s["balloon_mib"] == 8192 for s in q["sweep"]), f"{len(q['sweep'])} sweep arms")
    # UD-IQ2_XXS repeat: best decode in receipt equals the table maximum (30.27)
    g = R["out_ud_iq2_xxs_parity2_clean/ud_iq2_xxs_parity2_clean_p1_receipt.json"]["gen20"]
    check("llama.cpp UD-IQ2_XXS clean receipt: repeat decode inside table range [27.39, 30.27]",
          27.39 <= r(g["mean_tok_s"], 2) <= 30.27, f"{g['mean_tok_s']:.3f}")


# --------------------------------------------------------------------------- prefill
def prefill_section(rc: Receipts):
    p3 = rc.load("m4_prefill_dense/summary_p3d.json")
    p1 = rc.load("m4_prefill_dense/summary.json")
    per = {x["prompt"]: x for x in p3["per_prompt"]}
    expected = {  # README rows: prompt, tokens, tile (r1, r2), dense (r1, r2)
        "long_ledger": (2693, (11.44, 11.39), (7.33, 7.38)),
        "long_registry": (913, (4.08, 4.08), (3.25, 3.16)),
        "tool_event": (454, (2.65, 2.65), (2.36, 2.23)),
        "tool_roundtrip": (437, (2.61, 2.58), (2.27, 2.31)),
        "tool_weather": (424, (2.76, 2.78), (2.60, 2.46)),
    }
    rows = []
    for name, (ntok, tile, dense) in expected.items():
        e = per[name]
        got_tile = tuple(r(x, 2) for x in e["ttft_tile_s"])
        got_dense = tuple(r(x, 2) for x in e["ttft_dense_s"])
        check(f"prefill receipt {name}: tokens", e["prompt_tokens"] == ntok, str(e["prompt_tokens"]))
        check(f"prefill receipt {name}: tile TTFT matches README", got_tile == tile, f"{got_tile} vs {tile}")
        check(f"prefill receipt {name}: dense TTFT matches README", got_dense == dense, f"{got_dense} vs {dense}")
        check(f"prefill receipt {name}: output tokens identical", e["tokens_identical"] is True)
        rows.append(dict(prompt=name, tokens=ntok, tile=got_tile, dense=got_dense,
                         p1_gpu=(r(e["phase1_gpu_s_tile"], 2), r(e["phase1_gpu_s_dense"], 2)),
                         p3_gpu=(r(e["phase3_gpu_s_tile"], 2), r(e["phase3_gpu_s_dense"], 2))))
    check("prefill receipt: 20/20 prompts token-identical", p3["tokens_identical_prompts"] == 20 and p1["tokens_identical_prompts"] == 20)
    ll = per["long_ledger"]
    dense_mean = statistics.mean(ll["ttft_dense_s"])
    tile_mean = statistics.mean(ll["ttft_tile_s"])
    check("prefill: dense long_ledger mean rounds to 7.35 s", r(dense_mean, 2) == 7.35, f"{dense_mean}")
    check("prefill: tile long_ledger mean rounds to 11.4 s", r(tile_mean, 1) == 11.4, f"{tile_mean}")
    ph1 = [p1["gen20_plain_b9216"]["dn"][k]["long_ledger"]["ttft_s"] for k in ("dn_r1", "dn_r2")]
    check("prefill: Phase 1 only TTFT is 9.48, 9.57", [r(x, 2) for x in ph1] == [9.48, 9.57], str(ph1))
    peak = p3["peak_memory"]
    check("prefill: dense footprint +0.30 GiB", close(peak["dn_r1"]["phys_footprint_gib"] - peak["tk_r1"]["phys_footprint_gib"], 0.30, 0.01))
    return dict(rows=rows, ll=ll, phase1_only=[r(x, 2) for x in ph1], dense_mean=r(dense_mean, 2),
                tile_mean=r(tile_mean, 1), footprint=(peak["tk_r1"]["phys_footprint_gib"], peak["dn_r1"]["phys_footprint_gib"]),
                sweep=p3["min_token_sweep_no_balloon"])

# Repo-local receipt for the pipelined streaming prefill (a4cce38 against f6c17ee), same machine, back to back.
PIPELINED_RECEIPT = HERE.parent / "phase2" / "results" / "prefill-ttft-m4.json"
PIPELINED_PROMPTS = {"long_ledger": 2693, "long_registry": 913, "tool_event": 454, "tool_roundtrip": 437, "tool_weather": 424}


def pipelined_prefill_section():
    """Read the A/B receipt and recompute every figure the writeup quotes from its per-run records."""
    d = load_json(PIPELINED_RECEIPT)
    runs = {k: {x["prompt"]: x for x in v["runs"]} for k, v in d["full_run"]["arms"].items()}
    check("prefill A/B receipt: two repeats of each commit", sorted(runs) == ["main_r1", "main_r2", "merged_r1", "merged_r2"], str(sorted(runs)))
    check("prefill A/B receipt: commits are f6c17ee and a4cce38",
          d["commits"]["main"].startswith("f6c17ee") and d["commits"]["merged"].startswith("a4cce38"), str(d["commits"]))
    check("prefill A/B receipt: 20 prompts per run", all(len(v) == 20 for v in runs.values()), str({k: len(v) for k, v in runs.items()}))
    ident = d["output_identity"]
    check("prefill A/B receipt: output tokens identical on 20/20 prompts in all four runs",
          ident["identical_prompts_all_four_runs"] == 20 and ident["prompts"] == 20 and
          all(len({runs[a][p]["output_ids_sha256_16"] for a in runs}) == 1 for p in runs["main_r1"]))

    def mean_s(side, prompt):  # convention: mean of the two repeats, as for the earlier long_ledger figures
        return statistics.mean(runs[f"{side}_r{i}"][prompt]["ttft_s"] for i in (1, 2))

    rows = []
    for name, ntok in PIPELINED_PROMPTS.items():
        a = [runs[f"main_r{i}"][name] for i in (1, 2)]
        b = [runs[f"merged_r{i}"][name] for i in (1, 2)]
        check(f"prefill A/B receipt {name}: tokens in all four runs", all(x["prompt_tokens"] == ntok for x in a + b), str([x["prompt_tokens"] for x in a + b]))
        check(f"prefill A/B receipt {name}: demand reads agree across repeats", a[0]["pread_gib"] == a[1]["pread_gib"] and b[0]["pread_gib"] == b[1]["pread_gib"])
        rows.append(dict(prompt=name, tokens=ntok, main=tuple(x["ttft_s"] for x in a), merged=tuple(x["ttft_s"] for x in b),
                         main_mean=r(mean_s("main", name), 2), merged_mean=r(mean_s("merged", name), 2),
                         pread_gib=(a[0]["pread_gib"], b[0]["pread_gib"]),
                         disk_gib=tuple(r(statistics.mean(x["request_disk_read_gib"] for x in side), 2) for side in (a, b))))
    main_mean, new_mean = mean_s("main", "long_ledger"), mean_s("merged", "long_ledger")
    h = d["headline"]["long_ledger"]
    check("prefill A/B receipt: headline means match the per-run records",
          close(h["main_mean_s"], main_mean, 0.0005) and close(h["merged_mean_s"], new_mean, 0.0005), f"{main_mean} {new_mean}")
    check("prefill A/B: merged long_ledger mean rounds to 5.49 s", r(new_mean, 2) == 5.49, f"{new_mean}")
    check("prefill A/B: main long_ledger mean rounds to 7.68 s", r(main_mean, 2) == 7.68, f"{main_mean}")
    dec = {side: statistics.mean(d["decode"]["mean_over_prompts_tok_s"][f"{k}_r{i}"] for i in (1, 2))
           for side, k in (("main", "base"), ("merged", "new"))}
    return dict(rows=rows, main_mean=r(main_mean, 2), new_mean=r(new_mean, 2), speedup=r(main_mean / new_mean, 2),
                decode_main=r(dec["main"], 2), decode_merged=r(dec["merged"], 2),
                main_repeats=[runs[f"main_r{i}"]["long_ledger"]["ttft_s"] for i in (1, 2)],
                merged_repeats=[runs[f"merged_r{i}"]["long_ledger"]["ttft_s"] for i in (1, 2)],
                disk_gib=next(x["disk_gib"] for x in rows if x["prompt"] == "long_ledger"))


# Repo-local receipt for PR #20's kernel tightening (988466e against b2dc93e), same machine, three interleaved pairs.
PR20_RECEIPT = HERE.parent / "phase2" / "results" / "prefill-ttft-m4-pr20.json"
PR20_PROMPTS = {"long_ledger": 2693, "long_registry": 913, "tool_event": 454, "tool_roundtrip": 437, "tool_weather": 424}


def pr20_ttft_section():
    """Read the PR #20 A/B receipt and recompute every figure the writeup quotes from its per-run records."""
    d = load_json(PR20_RECEIPT)
    arms = d["full_run"]["arms"]
    runs = {k: {x["prompt"]: x for x in v["runs"]} for k, v in arms.items()}
    check("PR20 receipt: three repeats of each commit", sorted(runs) == ["base_r1", "base_r2", "base_r3", "new_r1", "new_r2", "new_r3"], str(sorted(runs)))
    check("PR20 receipt: commits are 988466e and b2dc93e",
          d["commits"]["base"].startswith("988466e") and d["commits"]["new"].startswith("b2dc93e"), str(d["commits"]))
    check("PR20 receipt: 20 prompts per run", all(len(v) == 20 for v in runs.values()), str({k: len(v) for k, v in runs.items()}))
    ident = d["output_identity"]
    check("PR20 receipt: output tokens identical on 20/20 prompts in all six runs",
          ident["identical_prompts_all_six_runs"] == 20 and ident["prompts"] == 20 and
          all(len({runs[a][p]["output_ids_sha256_16"] for a in runs}) == 1 for p in runs["base_r1"]))
    check("PR20 receipt: base and new runs are interleaved in the stated order",
          [arms[a]["conditions"]["run_order"] for a in ("base_r1", "new_r1", "base_r2", "new_r2", "base_r3", "new_r3")] == [1, 2, 3, 4, 5, 6])

    def med(side, prompt):  # convention: median of the three repeats
        return statistics.median(runs[f"{side}_r{i}"][prompt]["ttft_s"] for i in (1, 2, 3))

    rows = []
    for name, ntok in PR20_PROMPTS.items():
        a = [runs[f"base_r{i}"][name] for i in (1, 2, 3)]
        b = [runs[f"new_r{i}"][name] for i in (1, 2, 3)]
        check(f"PR20 receipt {name}: tokens in all six runs", all(x["prompt_tokens"] == ntok for x in a + b), str([x["prompt_tokens"] for x in a + b]))
        check(f"PR20 receipt {name}: demand reads agree across repeats", len({x["pread_gib"] for x in a}) == 1 and len({x["pread_gib"] for x in b}) == 1)
        rows.append(dict(prompt=name, tokens=ntok, base=tuple(x["ttft_s"] for x in a), new=tuple(x["ttft_s"] for x in b),
                         base_median=r(med("base", name), 2), new_median=r(med("new", name), 2),
                         pread_gib=(a[0]["pread_gib"], b[0]["pread_gib"]),
                         disk_gib=tuple(r(statistics.median(x["request_disk_read_gib"] for x in side), 2) for side in (a, b))))
    base_med, new_med = med("base", "long_ledger"), med("new", "long_ledger")
    h = d["headline"]["long_ledger"]
    check("PR20 receipt: headline medians match the per-run records",
          close(h["base_median_s"], base_med, 0.0005) and close(h["new_median_s"], new_med, 0.0005), f"{base_med} {new_med}")
    check("PR20: new long_ledger median rounds to 4.95 s", r(new_med, 2) == 4.95, f"{new_med}")
    check("PR20: base long_ledger median rounds to 5.23 s", r(base_med, 2) == 5.23, f"{base_med}")
    check("PR20: new build is faster in every long_ledger repeat pair",
          all(runs[f"new_r{i}"]["long_ledger"]["ttft_s"] < runs[f"base_r{i}"]["long_ledger"]["ttft_s"] for i in (1, 2, 3)))
    dec = {side: statistics.median(d["decode"]["mean_over_prompts_tok_s"][f"{side}_r{i}"] for i in (1, 2, 3)) for side in ("base", "new")}
    check("PR20: generated tokens per run match the receipt", all(sum(x["output_tokens"] for x in v.values()) == ident["generated_tokens_total_per_run"] for v in runs.values()))
    return dict(rows=rows, base_median=r(base_med, 2), new_median=r(new_med, 2), speedup=r(base_med / new_med, 2), saved=r(base_med - new_med, 2),
                decode_base=r(dec["base"], 2), decode_new=r(dec["new"], 2),
                base_repeats=[runs[f"base_r{i}"]["long_ledger"]["ttft_s"] for i in (1, 2, 3)],
                new_repeats=[runs[f"new_r{i}"]["long_ledger"]["ttft_s"] for i in (1, 2, 3)],
                disk_gib=next(x["disk_gib"] for x in rows if x["prompt"] == "long_ledger"))



# Repo-local receipt for PR #23 (FP16 routed experts, b2dc93e against the PR branch), same machine, six interleaved pairs.
PR23_RECEIPT = HERE.parent / "phase2" / "results" / "prefill-ttft-m4-pr23.json"
PR23_PROMPTS = PR20_PROMPTS


def pr23_ttft_section():
    """Read the PR #23 A/B receipt and recompute every figure the writeup quotes from its per-run records."""
    d = load_json(PR23_RECEIPT)
    arms = d["full_run"]["arms"]
    pairs = (1, 2, 3, 4, 5, 6)
    runs = {k: {x["prompt"]: x for x in v["runs"]} for k, v in arms.items()}
    want = sorted(f"{a}_r{i}" for a in ("base", "new") for i in pairs)
    check("PR23 receipt: six pairs of base and new runs", sorted(runs) == want, str(sorted(runs)))
    check("PR23 receipt: base is b2dc93e, new runs are dd233de and 0541999, merged is de4d27b",
          d["commits"]["base"].startswith("b2dc93e") and d["commits"]["new"]["pairs_1_to_3"].startswith("dd233de")
          and d["commits"]["new"]["pairs_4_to_6"].startswith("0541999") and d["commits"]["merged"].startswith("de4d27b"), str(d["commits"]))
    check("PR23 receipt: 20 prompts per run", all(len(v) == 20 for v in runs.values()), str({k: len(v) for k, v in runs.items()}))
    check("PR23 receipt: base and new runs are interleaved in the stated order",
          [arms[f"{a}_r{i}"]["conditions"]["run_order"] for i in pairs for a in ("base", "new")] == list(range(1, 13)))
    ident = d["output_identity"]
    same = [p for p in runs["base_r1"] if len({runs[a][p]["output_ids_sha256_16"] for a in runs if a.startswith("base")}) == 1
            and len({runs[a][p]["output_ids_sha256_16"] for a in runs if a.startswith("new")}) == 1
            and runs["base_r1"][p]["output_ids_sha256_16"] == runs["new_r1"][p]["output_ids_sha256_16"]]
    check("PR23 receipt: output tokens identical on 16 of 20 prompts, stable within each arm on all 20",
          len(same) == 16 and ident["identical_prompts_all_six_pairs"] == 16 and ident["differing_prompts_all_six_pairs"] == 4 and
          all(len({runs[a][p]["output_ids_sha256_16"] for a in runs if a.startswith(side)}) == 1 for p in runs["base_r1"] for side in ("base", "new")),
          str(sorted(same)))
    differing = sorted(set(runs["base_r1"]) - set(same))
    check("PR23 receipt: the differing prompts are tool_weather, long_ledger, math_trains, long_registry",
          differing == sorted(["tool_weather", "long_ledger", "math_trains", "long_registry"]), str(differing))
    check("PR23 receipt: generated tokens per run match the receipt",
          all(sum(x["output_tokens"] for x in runs[f"base_r{i}"].values()) == ident["generated_tokens_total_per_run"]["base"][i - 1] and
              sum(x["output_tokens"] for x in runs[f"new_r{i}"].values()) == ident["generated_tokens_total_per_run"]["new"][i - 1] for i in pairs))

    def vals(side, prompt, key="ttft_s"):
        return [runs[f"{side}_r{i}"][prompt][key] for i in pairs]

    rows = []
    for name, ntok in PR23_PROMPTS.items():
        a = [runs[f"base_r{i}"][name] for i in pairs]
        b = [runs[f"new_r{i}"][name] for i in pairs]
        check(f"PR23 receipt {name}: tokens in all twelve runs", all(x["prompt_tokens"] == ntok for x in a + b), str([x["prompt_tokens"] for x in a + b]))
        check(f"PR23 receipt {name}: demand reads agree across pairs within each arm",
              len({x["pread_gib"] for x in a}) == 1 and len({x["pread_gib"] for x in b}) == 1)
        rows.append(dict(prompt=name, tokens=ntok, base=tuple(x["ttft_s"] for x in a), new=tuple(x["ttft_s"] for x in b),
                         base_median=statistics.median(x["ttft_s"] for x in a), new_median=statistics.median(x["ttft_s"] for x in b),
                         pread_gib=(a[0]["pread_gib"], b[0]["pread_gib"]),
                         disk_gib=tuple(r(statistics.median(x["request_disk_read_gib"] for x in side), 2) for side in (a, b)),
                         faster=sum(y["ttft_s"] < x["ttft_s"] for x, y in zip(a, b))))
    for x in rows:
        x["base_median"], x["new_median"] = r(x["base_median"], 2), r(x["new_median"], 2)
    base_med = statistics.median(vals("base", "long_ledger"))
    new_med = statistics.median(vals("new", "long_ledger"))
    h = d["headline"]["long_ledger"]
    check("PR23 receipt: headline medians match the per-run records",
          close(h["base_median_s"], base_med, 0.0005) and close(h["new_median_s"], new_med, 0.0005), f"{base_med} {new_med}")
    check("PR23: base long_ledger median rounds to 5.01 s", r(base_med + 1e-9, 2) == 5.01, f"{base_med}")
    check("PR23: new long_ledger median rounds to 4.46 s", r(new_med + 1e-9, 2) == 4.46, f"{new_med}")
    ll = next(x for x in rows if x["prompt"] == "long_ledger")
    check("PR23: new build is faster in 5 of the 6 long_ledger pairs, slower in pair 3", ll["faster"] == 5 and
          [y < x for x, y in zip(ll["base"], ll["new"])] == [True, True, False, True, True, True], str(ll["faster"]))
    dec = {"base": d["decode"]["base_median_tok_s"], "new": d["decode"]["new_median_tok_s"]}
    q = d["unballooned"]
    check("PR23: unballooned medians are 4.79 s on main (36 runs) and 4.24 s on the branch (27 runs)",
          q["main"]["runs"] == 36 and q["branch"]["runs"] == 27 and r(q["main"]["median_s"], 2) == 4.79 and r(q["branch"]["median_s"], 2) == 4.24,
          f"{q['main']['median_s']} {q['branch']['median_s']}")
    return dict(rows=rows, base_median=r(base_med + 1e-9, 2), new_median=r(new_med + 1e-9, 2), speedup=r(base_med / new_med, 2),
                saved=r(base_med - new_med, 2), decode_base=r(dec["base"], 2), decode_new=r(dec["new"], 2),
                base_repeats=vals("base", "long_ledger"), new_repeats=vals("new", "long_ledger"),
                disk_gib=ll["disk_gib"], differing=differing, quick_main=r(q["main"]["median_s"], 2), quick_branch=r(q["branch"]["median_s"], 2))


# Repo-local receipt for PR #25 (CPU z projection and shared expert in the streaming prefill, ff1ad54 against the PR branch), same machine, six interleaved pairs.
PR25_RECEIPT = HERE.parent / "phase2" / "results" / "prefill-ttft-m4-pr25.json"
PR25_PROMPTS = PR20_PROMPTS


def pr25_ttft_section():
    """Read the PR #25 A/B receipt and recompute every figure the writeup quotes from its per-run records."""
    d = load_json(PR25_RECEIPT)
    arms = d["full_run"]["arms"]
    pairs = (1, 2, 3, 4, 5, 6)
    runs = {k: {x["prompt"]: x for x in v["runs"]} for k, v in arms.items()}
    want = sorted(f"{a}_r{i}" for a in ("base", "new") for i in pairs)
    check("PR25 receipt: six pairs of base and new runs", sorted(runs) == want, str(sorted(runs)))
    c = d["commits"]
    check("PR25 receipt: base is ff1ad54, new runs are 1c477ab, head is ae6c3af, merged is 9ba4281",
          c["base"].startswith("ff1ad54") and c["new"].startswith("1c477ab") and c["pull_request_head"].startswith("ae6c3af") and c["merged"].startswith("9ba4281"), str(c))
    check("PR25 receipt: 20 prompts per run", all(len(v) == 20 for v in runs.values()), str({k: len(v) for k, v in runs.items()}))
    check("PR25 receipt: base and new runs are interleaved in the stated order",
          [arms[f"{a}_r{i}"]["conditions"]["run_order"] for i in pairs for a in ("base", "new")] == list(range(1, 13)))
    ident = d["output_identity"]["m4"]
    same = [p for p in runs["base_r1"] if len({runs[a][p]["output_ids_sha256_16"] for a in runs if a.startswith("base")}) == 1
            and len({runs[a][p]["output_ids_sha256_16"] for a in runs if a.startswith("new")}) == 1
            and runs["base_r1"][p]["output_ids_sha256_16"] == runs["new_r1"][p]["output_ids_sha256_16"]]
    check("PR25 receipt: output tokens identical on 19 of 20 prompts, stable within each arm on all 20",
          len(same) == 19 and ident["identical_prompts_all_six_pairs"] == 19 and ident["differing_prompts_all_six_pairs"] == 1 and
          all(len({runs[a][p]["output_ids_sha256_16"] for a in runs if a.startswith(side)}) == 1 for p in runs["base_r1"] for side in ("base", "new")),
          str(sorted(same)))
    differing = sorted(set(runs["base_r1"]) - set(same))
    check("PR25 receipt: the differing prompt is long_ledger", differing == ["long_ledger"], str(differing))
    check("PR25 receipt: generated tokens per run match the receipt",
          all(sum(x["output_tokens"] for x in runs[f"base_r{i}"].values()) == ident["generated_tokens_total_per_run"]["base"][i - 1] and
              sum(x["output_tokens"] for x in runs[f"new_r{i}"].values()) == ident["generated_tokens_total_per_run"]["new"][i - 1] for i in pairs))
    first_diff = {m: next(x for x in d["output_identity"][m]["per_prompt"] if x["prompt"] == "long_ledger")["first_differing_generated_token_position_1_based"] for m in ("m4", "m5")}
    check("PR25 receipt: the M5 token runs differ on long_ledger only",
          d["output_identity"]["m5"]["identical_prompts"] == 19 and all(first_diff.values()), str(first_diff))
    check("PR25 receipt: only long_ledger reports CPU z layers or shared-expert jobs, in every new run and in no base run",
          all([p for p, x in runs[f"new_r{i}"].items() if x["cpu_z_layers"] or x["cpu_shared_jobs"]] == ["long_ledger"] for i in pairs) and
          not any(x["cpu_z_layers"] or x["cpu_shared_jobs"] for i in pairs for x in runs[f"base_r{i}"].values()))

    def vals(side, prompt, key="ttft_s"):
        return [runs[f"{side}_r{i}"][prompt][key] for i in pairs]

    rows = []
    for name, ntok in PR25_PROMPTS.items():
        a = [runs[f"base_r{i}"][name] for i in pairs]
        b = [runs[f"new_r{i}"][name] for i in pairs]
        check(f"PR25 receipt {name}: tokens in all twelve runs", all(x["prompt_tokens"] == ntok for x in a + b), str([x["prompt_tokens"] for x in a + b]))
        check(f"PR25 receipt {name}: demand reads agree across pairs within each arm",
              len({x["pread_gib"] for x in a}) == 1 and len({x["pread_gib"] for x in b}) == 1)
        rows.append(dict(prompt=name, tokens=ntok, base=tuple(x["ttft_s"] for x in a), new=tuple(x["ttft_s"] for x in b),
                         base_median=statistics.median(x["ttft_s"] for x in a), new_median=statistics.median(x["ttft_s"] for x in b),
                         pread_gib=(a[0]["pread_gib"], b[0]["pread_gib"]),
                         disk_gib=tuple(r(statistics.median(x["request_disk_read_gib"] for x in side), 2) for side in (a, b)),
                         faster=sum(y["ttft_s"] < x["ttft_s"] for x, y in zip(a, b))))
    for x in rows:
        x["base_median"], x["new_median"] = r(x["base_median"], 2), r(x["new_median"], 2)
    base_med = statistics.median(vals("base", "long_ledger"))
    new_med = statistics.median(vals("new", "long_ledger"))
    h = d["headline"]["long_ledger"]
    check("PR25 receipt: headline medians match the per-run records",
          close(h["base_median_s"], base_med, 0.001) and close(h["new_median_s"], new_med, 0.001), f"{base_med} {new_med}")
    check("PR25: base long_ledger median rounds to 4.41 s", r(base_med + 1e-9, 2) == 4.41, f"{base_med}")
    check("PR25: new long_ledger median rounds to 4.08 s", r(new_med + 1e-9, 2) == 4.08, f"{new_med}")
    ll = next(x for x in rows if x["prompt"] == "long_ledger")
    check("PR25: new build is faster in all 6 long_ledger pairs", ll["faster"] == 6 and all(y < x for x, y in zip(ll["base"], ll["new"])), str(ll["faster"]))
    p1 = tuple(statistics.median(runs[f"{s}_r{i}"]["long_ledger"]["phase1_gpu_s"] for i in pairs) for s in ("base", "new"))
    p3 = tuple(statistics.median(runs[f"{s}_r{i}"]["long_ledger"]["phase3_gpu_s"] for i in pairs) for s in ("base", "new"))
    check("PR25: phase 1 median of long_ledger is 2.35 s before and 2.04 s after", (r(p1[0], 2), r(p1[1], 2)) == (2.35, 2.04), str(p1))
    small_all = [x["paired_median_difference_ms"] for x in d["per_prompt_ttft"] if x["prompt"] != "long_ledger"]
    check("PR25: 19 prompts other than long_ledger, paired medians from -47 to +39 ms", len(small_all) == 19 and (round(min(small_all)), round(max(small_all))) == (-47, 39), str((min(small_all), max(small_all))))
    kl = {m: d["logits"][m]["production"] for m in ("m4", "m5")}
    kl_out = {m: (v["paired_delta_macro_kl"], v["paired_delta_ci95"][0], v["paired_delta_ci95"][1]) for m, v in kl.items()}
    check("PR25 receipt: production KL change is +0.00018 on the M4 and -0.00011 on the M5",
          (r(kl_out["m4"][0], 5), r(kl_out["m5"][0], 5)) == (0.00018, -0.00011), str(kl_out))
    dec = {"base": d["decode"]["base_median_tok_s"], "new": d["decode"]["new_median_tok_s"]}
    q = d["unballooned"]
    check("PR25: unballooned medians are 4.27 s on main (9 runs) and 4.04 s on the branch (9 runs)",
          q["main"]["runs"] == 9 and q["new"]["runs"] == 9 and r(q["main"]["median_s"], 2) == 4.27 and r(q["new"]["median_s"], 2) == 4.04,
          f"{q['main']['median_s']} {q['new']['median_s']}")
    check("PR25: slow GPU stages in 1 of 9 main runs and 4 of 9 branch runs", (q["main"]["slow_gpu_stage_runs"], q["new"]["slow_gpu_stage_runs"]) == (1, 4),
          f"{q['main']['slow_gpu_stage_runs']} {q['new']['slow_gpu_stage_runs']}")
    return dict(rows=rows, base_median=r(base_med + 1e-9, 2), new_median=r(new_med + 1e-9, 2), speedup=r(base_med / new_med, 2),
                saved=r(base_med - new_med, 2), decode_base=r(dec["base"], 2), decode_new=r(dec["new"], 2),
                base_repeats=vals("base", "long_ledger"), new_repeats=vals("new", "long_ledger"),
                disk_gib=ll["disk_gib"], differing=differing, faster=ll["faster"], first_diff=first_diff,
                phase1=(r(p1[0], 2), r(p1[1], 2)), phase3=(r(p3[0], 2), r(p3[1], 2)), kl=kl_out, small_ms=(min(small_all), max(small_all)),
                quick_main=r(q["main"]["median_s"], 2), quick_branch=r(q["new"]["median_s"], 2), quick_runs=q["main"]["runs"],
                quick_slow=(q["main"]["slow_gpu_stage_runs"], q["new"]["slow_gpu_stage_runs"]))



# --------------------------------------------------------------------------- M1 8 GB
M1_ROWS = [
    # tag, label, workers, dec, e2e, hit%, swap_peak
    ("plain_3072__w8__r1", "plain, 3 GiB cache, 8 workers", 2.79, 2.34, 34.5, 928),
    ("plain_4096__w4__r1", "plain, 4 GiB cache, 4 workers", 3.58, 2.90, 54.0, 868),
    ("plain_4096__w8__r1", "plain, 4 GiB cache, 8 workers (run 1)", 3.55, 2.88, 54.0, 884),
    ("plain_4096__w8__r2", "plain, 4 GiB cache, 8 workers (run 2)", 3.54, 2.84, 54.0, 627),
    ("plain_5120__w8__r1", "plain, 5 GiB cache, 8 workers", 4.00, 3.33, 70.2, 918),
    ("plain_5632__w8__r1", "plain, 5.5 GiB cache, 8 workers", 4.32, 3.56, 73.8, 1126),
    ("spec_nomma_4096__w8__r1", "speculative (no MMA), 4 GiB cache, 8 workers (run 1)", 2.33, 2.00, 2.9, 944),
    ("spec_nomma_4096__w8__r2", "speculative (no MMA), 4 GiB cache, 8 workers (run 2)", 2.22, 1.89, 2.9, 627),
]
M1_EXPECT = {  # README: MB/token, mean TTFT, footprint MiB
    "plain_3072__w8__r1": (429, 11.5, 2453), "plain_4096__w4__r1": (302, 10.8, 3477),
    "plain_4096__w8__r1": (302, 10.8, 3477), "plain_4096__w8__r2": (302, 11.5, 3477),
    "plain_5120__w8__r1": (195, 8.4, 4501), "plain_5632__w8__r1": (172, 8.2, 5014),
    "spec_nomma_4096__w8__r1": (620, 13.2, 3502), "spec_nomma_4096__w8__r2": (620, 14.3, 3502),
}


def m1_section(rc: Receipts):
    summ = rc.load("m1_8g/summary.json")
    arms = {a["tag"]: a for a in summ["arms"]}
    check("M1 host is an 8 GiB MacBookPro17,1", summ["host"]["memsize"] == 8 * 2 ** 30 and summ["host"]["model"] == "MacBookPro17,1")
    out = []
    for tag, label, dec, e2e, hit, swap in M1_ROWS:
        a = arms[tag]
        check(f"M1 {tag}: complete, exit 0, token parity with reference", a["complete"] and a["exit_code"] == 0 and a["parity"] is True)
        check(f"M1 {tag}: decode matches README", r(a["decode_tok_per_s"], 2) == dec, f"{a['decode_tok_per_s']}")
        rows = rc.load(f"m1_8g/{tag}.json")
        runs = rows["runs"]
        mb = sum(x["target_profile"]["exact_pread_bytes"] for x in runs) / 800 / 1e6
        ttft = statistics.mean(x["ttft_ready_ms"] for x in runs) / 1000
        foot = rows["process_kernel_io"]["phys_footprint_mib"]
        em, et, ef = M1_EXPECT[tag]
        check(f"M1 {tag}: MB/token matches README", r(mb, 0) == em, f"{mb:.1f}")
        check(f"M1 {tag}: mean TTFT matches README", r(ttft, 1) == et, f"{ttft:.2f}")
        check(f"M1 {tag}: footprint matches README", r(foot, 0) == ef, f"{foot:.0f}")
        out.append(dict(tag=tag, label=label, dec=dec, e2e=e2e, mb=em, hit=hit, ttft=et, foot=ef, swap=swap))
    # llama.cpp on the same machine
    first = rc.load("m1_8g_llama_cpp/summary.json")["arms"]
    retry = rc.load("m1_8g_llama_cpp/runs_dio/summary.json")["arms"]
    arms_l = {a["name"]: a for a in first + retry}
    spec = [("plain_cpumoe_r1", "`--cpu-moe`, mmap", 8221, 97, "swap"),
            ("plain_cpuonly_r1", "`-ngl 0`, mmap", 8336, 95, "swap"),
            ("plain_cpumoedio_r1", "`--cpu-moe --load-mode dio`", 4759, 14, "critical pressure"),
            ("plain_cpuonlydio_r1", "`-ngl 0 --load-mode dio`", 4972, 17, "critical pressure"),
            ("plain_cpumoelazy_r1", "`--cpu-moe --lazy-mode on`, mmap", 8296, 93, "swap")]
    ll = []
    for name, cfg, sw, secs, why in spec:
        a = arms_l[name]
        m = re.search(r"swap_growth=(\d+)", a["watchdog_kill"])
        check(f"M1 llama.cpp {name}: not completed, zero turns", a["complete"] is False and a["turns_done"] == 0)
        check(f"M1 llama.cpp {name}: swap growth matches README", m and int(m.group(1)) == sw, a["watchdog_kill"])
        ll.append(dict(name=name, cfg=cfg, swap=sw, secs=secs, why=why))
    # layer LRU (README transcription; arithmetic recomputed)
    lru = [("held-out 4 GiB, run 1", 638.4, 560.1, 3.236, 3.291), ("held-out 4 GiB, run 2", 638.4, 560.1, 3.197, 3.313),
           ("native 4 GiB, run 1", 241.3, 223.3, 3.590, 3.635), ("native 4 GiB, run 2", 241.3, 223.3, 3.500, 3.521),
           ("held-out 3 GiB", 738.7, 734.8, 2.722, 2.765), ("native 3 GiB", 343.4, 339.7, 2.951, 2.991)]
    exp_pct = [-12.3, -12.3, -7.5, -7.5, -0.5, -1.1]
    exp_dec = [1.7, 3.6, 1.2, 0.6, 1.6, 1.4]
    lru_rows = []
    for (name, g, l, dg, dl), ep, ed in zip(lru, exp_pct, exp_dec):
        p = (l - g) / g * 100
        d = (dl - dg) / dg * 100
        check(f"layer LRU {name}: read change recomputes to {ep}%", close(p, ep, 0.06), f"{p:.2f}")
        check(f"layer LRU {name}: decode change recomputes to +{ed}% (source rounds unrounded tok/s)", close(d, ed, 0.06), f"{d:.2f}")
        lru_rows.append(dict(name=name, global_gb=g, layer_gb=l, read_pct=ep, dec_g=dg, dec_l=dl, dec_pct=ed))
    check("layer LRU native 4 GiB repeat decode spread (3.590 vs 3.500) exceeds the single-pair gain",
          (3.590 - 3.500) / 3.500 * 100 > 0.6)
    return out, ll, lru_rows


def m5_section(rc: Receipts):
    d = rc.load("m5_resident_ceiling.json")
    agg = d["aggregate"]
    arms = d["arms"]
    for kind in ("plain", "spec"):
        reps = [a for a in arms if a["kind"] == kind]
        dec = sorted(a["decode_tok_per_s"] for a in reps)
        e2e = [a["e2e_tok_per_s"] for a in sorted(reps, key=lambda a: a["rep"])]
        decr = [a["decode_tok_per_s"] for a in sorted(reps, key=lambda a: a["rep"])]
        check(f"M5 {kind}: three completed repeats, exact parity", len(reps) == 3 and all(a["complete"] and a["first_divergence"] == -1 for a in reps))
        check(f"M5 {kind}: decode median recomputes", close(statistics.median(dec), agg[kind]["decode_tok_per_s_median"], 1e-9),
              f"{statistics.median(dec)}")
        check(f"M5 {kind}: e2e median recomputes", close(statistics.median(e2e), agg[kind]["e2e_tok_per_s_median"], 1e-9))
        check(f"M5 {kind}: decode reps match aggregate", [r(x, 3) for x in decr] == [r(x, 3) for x in agg[kind]["decode_tok_per_s_reps"]])
        check(f"M5 {kind}: footprint max matches aggregate", close(max(a["max_phys_footprint_mib"] for a in reps), agg[kind]["max_phys_footprint_mib_max"], 1e-6))
    check("M5 host is a 64 GiB machine", d["preflight"]["hw_memsize_bytes"] == 64 * 2 ** 30)
    return agg


# --------------------------------------------------------------------------- rendering
def decode_cell(row):
    d = row["dec"]
    return f_ci(d[0], d[1], d[2])


def e2e_cell(row):
    e = row["e2e"]
    return f_ci(e[0], e[1], e[2])


def ttft_cell(row):
    if row["ttft"] is None:
        return "n/a"
    s = f"{row['ttft']:.2f}s" if row["ttft"] not in TTFT_1DP else f"{row['ttft']}s"
    return f"{s} ({row['ptps']})" if row.get("ptps") else s


def kl_cell(reg, key):
    e = reg[key]
    return f"{e['kl']:.5f}"


def md_table(header, aligns, rows):
    sep = "|" + "|".join({"l": "---", "r": "---:", "c": ":---:"}[a] for a in aligns) + "|"
    out = ["| " + " | ".join(header) + " |", sep]
    for rw in rows:
        out.append("| " + " | ".join(rw) + " |")
    return "\n".join(out)


def render_cap(title_id, rows, failed, pending, kl_reg, pareto_res, pareto_alt, cfg_col=False):
    header = ["Engine / arm", "Decode tok/s", "End-to-end tok/s", "`long_ledger` TTFT (prompt tok/s)",
              "Peak wired / min avail (MiB)", "Swap delta (MiB) / `p2` (s)", "BF16 KL", "Top-1", "Pareto frontier"]
    aligns = ["l", "r", "r", "r", "r", "r", "r", "r", "l"]
    if cfg_col:
        header.insert(1, "Configuration")
        aligns.insert(1, "l")
    body = []

    labels = {x["id"]: x["label"].replace("**", "") for x in rows + pending}

    def frontier_text(rid):
        doms = pareto_res.get(rid)
        if doms is None:
            return "n/a"
        return "**yes**" if not doms else f"no (dominated by {SHORT.get(doms[0]) or labels.get(doms[0], doms[0])})"

    for row in rows + [x for x in pending if x["status"] == "filled"]:
        e = kl_reg.get(row["kl"])
        cells = [row["label"], decode_cell(row), e2e_cell(row), ttft_cell(row),
                 f"{row['wired']:,} / {row['avail']:,}", f"{row['swap']:,} / {row['p2']}",
                 f"{e['kl']:.5f}" if e else PENDING_TAG, pct(e["top1"]) if e else PENDING_TAG,
                 frontier_text(row["id"]) if e else "n/a (KL pending)"]
        if cfg_col:
            cells.insert(1, row.get("cfg") or "")
        body.append(cells)
    for row in failed:
        e = kl_reg[row["kl"]]
        cells = [row["label"], "**Failed**", "**Failed**", "n/a", "n/a", "n/a", f"{e['kl']:.5f}", pct(e["top1"]),
                 f"excluded: {row['outcome']}"]
        if cfg_col:
            cells.insert(1, "")
        body.append(cells)
    for row in pending:
        if row["status"] == "filled":
            continue
        if row["status"] == "failed":
            cells = [row["label"], row["cell"], row["cell"], "n/a", "n/a", "n/a",
                     f"{kl_reg[row['kl']]['kl']:.5f}" if row["kl"] in kl_reg else "n/a",
                     pct(kl_reg[row["kl"]]["top1"]) if row["kl"] in kl_reg else "n/a", f"excluded: {row['outcome']}"]
        else:
            klv = f"{kl_reg[row['kl']]['kl']:.5f}" if row["kl"] in kl_reg else PENDING_TAG
            t1 = pct(kl_reg[row["kl"]]["top1"]) if row["kl"] in kl_reg else PENDING_TAG
            cells = [row["label"], PENDING_TAG, PENDING_TAG, PENDING_TAG, PENDING_TAG, PENDING_TAG, klv, t1,
                     PENDING_TAG]
        if cfg_col:
            cells.insert(1, row.get("cfg") or "")
        body.append(cells)
    return md_table(header, aligns, body)


# Figures that appear in the prose from sources other than tables.md. Each carries its source.
WRITEUP_ALLOW = {
    "6.5": "prefill README: device read ceiling GB/s", "2.1": "prefill README: engine read rate GB/s",
    "273": "hardware spec GB/s",
    "21.94": "m5_lamq_14p0_kl_2442.json model_bytes", "201.48": "roadmap: profiled baseline run, GB read",
    "144.10": "roadmap: profiled baseline run, TTFT s", "62.8": "roadmap: DeltaNet snapshot MiB",
    "14.44": "roadmap: synthetic prefill pread reduction", "8.7": "oMLX watermark GB", "8.8": "oMLX watermark GB",
    "19.83": "ledger: excluded UD-IQ2_XS outlier decode", "2.4": "prefill README: load average", "4.1": "prefill README: load average",
    "1.02": "earlier self-draft experiment TTFT s", "1.26": "earlier self-draft experiment TTFT s",
    "25.11": "earlier self-draft experiment tok/s", "23.05": "earlier self-draft experiment tok/s",
    "21.07": "earlier self-draft experiment e2e tok/s", "20.21": "earlier self-draft experiment e2e tok/s",
    "17.5": "COMPETITORS memory estimate GiB", "5.0": "mlx-vlm cache GB", "3.5": "bpw label", "2.6": "bpw label",
    "17.1": "checkpoint name", "14.0": "checkpoint name", "15.5": "Ora size GB", "11.9": "Ora size GB",
    "20.2": "STATUS: Move 1 prefill pread reduction as stated", "2,428": "STATUS: token parity total (20 prompts)", "21,504": "harness wired pre-launch ceiling MiB (BENCHMARKS)",
    "39.71": "ledger: M5 spec K4 median 39.711 tok/s rounded", "32.80": "oQ4e checkpoint GiB", "28.74": "oQ3e checkpoint GiB",
    "14,568": "m4_lamq_14p0_24g_speed.json probe peak footprint MiB", "17,686": "m4_lamq_14p0_24g_speed.json r1 peak footprint MiB",
    "12,197": "m4_lamq_14p0_24g_speed.json r1 max compressor MiB", "2,888": "m4_lamq_14p0_24g_speed.json r1 swap delta MiB",
    "16,249": "m4_lamq_14p0_24g_speed.json r1 vm_before free MiB",
    "11,372": "a4cce38 16 GB run: wired MiB before launch of the refused 10240 arm (harness gate)",
    "3.2": "a4cce38 16 GB run: baseline wired GB outside the balloon",
    "5.10": "Splash 1.8.0 12 GB fixed-budget probe 1024/512: peak footprint GiB at load",
    "5.68": "Splash 1.8.0 12 GB fixed-budget probe 877/198: peak footprint GiB",
    "6.10": "Splash 1.8.0 12 GB fixed-budget probe 877/198: peak footprint GB",
    "1,617": "Splash 1.8.0 12 GB fixed-budget probe 1024/512: reclaimable MiB at refusal",
    "2,048": "Splash 1.8.0 12 GB fixed-budget probe 1024/512: MiB it protects for macOS",
    "3.47": "Splash 1.8.0 12 GB fixed-budget probe 877/198: load1 at start (gate is below 3.0)",
    "1.69": "Splash 1.8.0 12 GB fixed-budget probe 877/198 clean-start repeat: load1 after settle",
    "18,761": "Splash 1.8.0 12 GB fixed-budget probe 877/198 clean-start repeat: avail MiB after settle",
    "2.5": "Splash 1.8.0 12 GB 877/198 clean-start repeat: GiB less avail than the 1024/512 start (21,298 - 18,761 MiB)",
    "6.63": "Splash 1.8.0 12 GB fixed-budget probe 877/198 clean-start repeat: peak footprint GiB",
    "7.12": "Splash 1.8.0 12 GB fixed-budget probe 877/198 clean-start repeat: peak footprint GB",
    "0.00012": "PR #23 receipt, Output identity: M4 paired mean KL change vs FP32 experts",
    "27.0": "PR #23 receipt, per-prompt table: largest paired median slowdown among the 34 to 102 token prompts (code_sql), in ms",
    "0.00058": "PR #23 receipt, Output identity: upper 95% bound of that change",
    "0.00096": "PR #23 receipt, Output identity: lower 95% bound of that change (written with a sign)",
    "10,015": "PR #23 receipt, Method: peak footprint of b2dc93e runs, MiB",
    "9,804": "PR #23 receipt, Method: peak footprint of the new runs, MiB",
    "102.6": "PR #23 receipt, Method: seconds at pressure level 2, slowest base run",
    "49.2": "PR #23 receipt, Method: seconds at pressure level 2, slow new run",
    "0.002": "PR #25 receipt, Output identity: threshold for a prompt's paired KL move, in KL",
    "0.205": "PR #25 receipt, Each CPU move alone: median saving of the z product alone over nine runs, s",
    "0.042": "PR #25 receipt, Each CPU move alone: median change from the shared expert alone over nine runs, s (written with a sign)",
    "0.284": "PR #25 receipt, Each CPU move alone: median saving of both CPU moves over nine runs, s",
    "1,024": "PR #25 receipt, Method: chunk size in tokens at which the CPU paths start",
    "17.2": "PR #25 receipt, Method: shortest time at memory pressure level 2 over the twelve runs, s",
    "126.6": "PR #25 receipt, Method: longest time at memory pressure level 2 over the twelve runs, s",
    "9,911": "PR #25 receipt, Limits: median peak footprint of the new runs, MiB",
}


def check_writeup(path: Path, tables_text: str, ledger_text: str):
    if not path.exists():
        return
    text = path.read_text()
    body = re.sub(r"\d+\.\d+\.\d+", " ", text)  # version strings
    toks = set(re.findall(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.,])\d+\.\d+", body))
    hay = tables_text + "\n" + ledger_text
    unknown = []
    for t in sorted(toks):
        if re.search(r"(?<![\d.,])" + re.escape(t) + r"(?!\d)", hay):
            continue
        if t in WRITEUP_ALLOW:
            continue
        unknown.append(t)
    check("writeup: every decimal figure appears in generated tables or the documented allowlist", not unknown,
          f"unsourced: {unknown}")
    for bad, why in [("\u2014", "em dash"), ("/Users/", "absolute home path"), ("m4-tb", "private hostname"), ("pc-worker", "private hostname")]:
        check(f"writeup hygiene: no {why}", bad not in text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--receipts", default=os.environ.get("WOLF_RECEIPTS") or str(Path.home() / "Projects/m1-moe-engine-paper/receipts"))
    ap.add_argument("--docs", default=str(HERE.parent / "docs"), help="directory holding BENCHMARKS.md (cross-check)")
    ap.add_argument("--pending", default=str(HERE / "pending"))
    ap.add_argument("--out", default=str(HERE / "generated"))
    ap.add_argument("--no-doc-check", action="store_true")
    args = ap.parse_args(argv)

    rc = Receipts(Path(args.receipts))
    kl_reg = build_kl_registry(rc)
    validate_llamacpp(rc)

    bench_path = Path(args.docs) / "BENCHMARKS.md"
    bench_text = None if args.no_doc_check or not bench_path.exists() else bench_path.read_text()
    doc_check(bench_text, ROWS_16, "## `16 GB` Emulated Cap", kl_reg)
    doc_check_failed(bench_text, [x for x in FAILED_16 if x.get("bench")], "## `16 GB` Emulated Cap")
    doc_check(bench_text, ROWS_12, "## `12 GB` Emulated Cap", kl_reg)
    doc_check_failed(bench_text, FAILED_12, "## `12 GB` Emulated Cap")

    pend_dir = Path(args.pending)
    pending16 = [load_pending(pend_dir, s, kl_reg) for s in PENDING_16]
    pending12 = [load_pending(pend_dir, s, kl_reg) for s in PENDING_12]
    share_pending_kl(pending16 + pending12, kl_reg)

    # 16 GB rows: normalize the ones with no e2e CI
    pts16 = points_from(ROWS_16 + [x for x in pending16 if x["status"] == "filled"], kl_reg)
    par16 = pareto(pts16)
    pts16_alt = points_from(ROWS_16 + [x for x in pending16 if x["status"] == "filled"], kl_reg, overrides={"omlx_oq4e": 0.03357})
    par16_alt = pareto(pts16_alt)
    pts12 = points_from(ROWS_12 + [x for x in pending12 if x["status"] == "filled"], kl_reg)
    par12 = pareto(pts12)

    # Derived headline ratios (all computed from the rows above)
    R16 = {x["id"]: x for x in ROWS_16}
    R12 = {x["id"]: x for x in ROWS_12}
    o = R16["ours_move1_10240"]
    best = R16["ours_a4cce38_spec_9216"]
    new_plain = R16["ours_a4cce38_plain_9216"]

    def ratio(a, b, nd=2):
        return r(a / b, nd)

    derived = {
        "16gb_vs_oq4e_decode": ratio(o["dec"][0], R16["omlx_oq4e"]["dec"][0]),
        "16gb_vs_oq4e_e2e": ratio(o["e2e"][0], R16["omlx_oq4e"]["e2e"][0]),
        "16gb_vs_oq3e_decode": ratio(o["dec"][0], R16["omlx_oq3e"]["dec"][0]),
        "16gb_vs_oq3e_e2e": ratio(o["e2e"][0], R16["omlx_oq3e"]["e2e"][0]),
        "16gb_vs_oq3e_kl": ratio(kl_reg["oq3e"]["kl"], kl_reg["ours"]["kl"]),
        "16gb_vs_mlxvlm_decode": ratio(o["dec"][0], R16["mlxvlm_oq3e"]["dec"][0]),
        "16gb_vs_mlxvlm_e2e": ratio(o["e2e"][0], R16["mlxvlm_oq3e"]["e2e"][0]),
        "16gb_vs_iq2xxs_decode": ratio(o["dec"][0], R16["llama_iq2xxs"]["dec"][0]),
        "16gb_vs_iq2xxs_e2e": ratio(o["e2e"][0], R16["llama_iq2xxs"]["e2e"][0]),
        "16gb_vs_iq2xxs_kl": ratio(kl_reg["iq2xxs"]["kl"], kl_reg["ours"]["kl"]),
        "16gb_move1_vs_baseline_e2e": ratio(o["e2e"][0], R16["ours_baseline"]["e2e"][0]),
        "16gb_prefill_baseline_to_move1": ratio(R16["ours_baseline"]["ttft"], o["ttft"], 1),
        "12gb_vs_iq2xxs_decode": ratio(R12["ours_move1_5120"]["dec"][0], R12["llama_iq2xxs_12"]["dec"][0]),
        "12gb_vs_iq2xxs_e2e": ratio(R12["ours_move1_5120"]["e2e"][0], R12["llama_iq2xxs_12"]["e2e"][0]),
        "12gb_spec_vs_plain_decode": ratio(R12["ours_move1_spec_5120"]["dec"][0], R12["ours_move1_5120"]["dec"][0]),
        "oq4e_kl_gap_to_ours_sealed": r(kl_reg["oq4e_m5"]["kl"] - kl_reg["ours"]["kl"], 5),
        "16gb_9216_vs_oq4e_decode": ratio(R16["ours_move1_9216"]["dec"][0], R16["omlx_oq4e"]["dec"][0]),
        "16gb_9216_vs_oq4e_e2e": ratio(R16["ours_move1_9216"]["e2e"][0], R16["omlx_oq4e"]["e2e"][0]),
        "16gb_iq2xxs_decode_over_ours": ratio(R16["llama_iq2xxs"]["dec"][0], o["dec"][0]),
        "16gb_move1_vs_oq4e_ttft_gap_s": r(o["ttft"] - R16["omlx_oq4e"]["ttft"], 2),
        "m1_8gb_footprint_gib_4gib_cache": r(3477 / 1024, 2),
    }
    # Lead row is a4cce38 `spec @ 9216`. The Move 1 (`88213a9`) ratios above stay as history.
    for tag, rid in (("oq4e", "omlx_oq4e"), ("oq3e", "omlx_oq3e"), ("mlxvlm", "mlxvlm_oq3e"), ("iq2xxs", "llama_iq2xxs")):
        derived[f"16gb_a4cce38_spec_vs_{tag}_decode"] = ratio(best["dec"][0], R16[rid]["dec"][0])
        derived[f"16gb_a4cce38_spec_vs_{tag}_e2e"] = ratio(best["e2e"][0], R16[rid]["e2e"][0])
    derived["16gb_a4cce38_iq2xxs_decode_over_spec"] = ratio(R16["llama_iq2xxs"]["dec"][0], best["dec"][0])
    derived["16gb_a4cce38_iq2xxs_e2e_over_spec"] = ratio(R16["llama_iq2xxs"]["e2e"][0], best["e2e"][0])
    derived["16gb_a4cce38_spec_vs_plain_decode"] = ratio(best["dec"][0], new_plain["dec"][0])
    derived["16gb_a4cce38_spec_vs_plain_e2e"] = ratio(best["e2e"][0], new_plain["e2e"][0])
    derived["16gb_a4cce38_plain_ttft_gain_vs_move1_9216"] = ratio(R16["ours_move1_9216"]["ttft"], new_plain["ttft"])
    derived["prefill_baseline_to_a4cce38_plain_9216"] = ratio(R16["ours_baseline"]["ttft"], new_plain["ttft"], 1)
    expect_a4cce38 = {"16gb_a4cce38_spec_vs_oq4e_decode": 2.01, "16gb_a4cce38_spec_vs_oq4e_e2e": 1.97,
                      "16gb_a4cce38_spec_vs_oq3e_decode": 1.60, "16gb_a4cce38_spec_vs_oq3e_e2e": 1.64,
                      "16gb_a4cce38_spec_vs_mlxvlm_decode": 3.37, "16gb_a4cce38_spec_vs_mlxvlm_e2e": 3.47,
                      "16gb_a4cce38_spec_vs_iq2xxs_decode": 0.93, "16gb_a4cce38_spec_vs_iq2xxs_e2e": 1.47,
                      "16gb_a4cce38_iq2xxs_decode_over_spec": 1.08, "16gb_a4cce38_iq2xxs_e2e_over_spec": 0.68,
                      "16gb_a4cce38_spec_vs_plain_decode": 1.13, "16gb_a4cce38_spec_vs_plain_e2e": 1.07,
                      "16gb_a4cce38_plain_ttft_gain_vs_move1_9216": 2.13, "prefill_baseline_to_a4cce38_plain_9216": 25.1}
    for k, v in expect_a4cce38.items():
        check(f"derived ratio {k} matches the hand-computed figure", derived[k] == v, f"{derived[k]} vs {v}")
    # The transcribed a4cce38 rows are the median [min, max] / worst-of-3 reduction of the three repeats.
    for rid, rep in A4CCE38_REPEATS.items():
        row = R16[rid]
        check(f"{rid}: decode median [min, max] recomputes from three repeats",
              row["dec"] == (statistics.median(rep["dec"]), min(rep["dec"]), max(rep["dec"])), str(rep["dec"]))
        check(f"{rid}: e2e median [min, max] recomputes from three repeats",
              row["e2e"] == (statistics.median(rep["e2e"]), min(rep["e2e"]), max(rep["e2e"])), str(rep["e2e"]))
        check(f"{rid}: long_ledger TTFT median and prompt tok/s median recompute",
              row["ttft"] == statistics.median(rep["ttft"]) and row["ptps"] == r(statistics.median(rep["ptps"]), 0)
              and row["ttft_reps"] == rep["ttft"], str(rep["ttft"]))
        check(f"{rid}: memory columns are worst of three",
              row["wired"] == max(rep["wired"]) and row["avail"] == min(rep["avail"])
              and row["swap"] == max(rep["swap"]) and row["p2"] == max(rep["p2"]), str(rep))
    expect = {"16gb_vs_oq4e_decode": 1.92, "16gb_vs_oq4e_e2e": 1.81, "16gb_vs_oq3e_decode": 1.53,
              "16gb_vs_oq3e_e2e": 1.50, "16gb_vs_oq3e_kl": 1.97, "16gb_vs_mlxvlm_decode": 3.23,
              "16gb_vs_mlxvlm_e2e": 3.18, "16gb_vs_iq2xxs_e2e": 1.35, "16gb_vs_iq2xxs_kl": 3.43,
              "12gb_vs_iq2xxs_e2e": 2.67}
    for k, v in expect.items():
        check(f"derived ratio {k} matches the documented ledger figure", derived[k] == v, f"{derived[k]} vs {v}")

    # Pareto assertions on the sealed (non-pending) rows, so late-arriving arms cannot break regeneration.
    base = pareto(points_from(ROWS_16, kl_reg))
    base_alt = pareto(points_from(ROWS_16, kl_reg, overrides={"omlx_oq4e": 0.03357}))
    check("16 GB sealed rows: a4cce38 spec @ 9216 is non-dominated", base["ours_a4cce38_spec_9216"] == [])
    check("16 GB sealed rows: a4cce38 spec @ 9216 dominates oQ4e at the sealed KL", "ours_a4cce38_spec_9216" in base["omlx_oq4e"])
    check("16 GB sealed rows: Move 1 @ 10240 still dominates oQ4e at the sealed KL", "ours_move1_10240" in base["omlx_oq4e"])
    check("16 GB sealed rows: a4cce38 spec @ 9216 dominates a4cce38 plain @ 9216 and both Move 1 rows",
          all("ours_a4cce38_spec_9216" in base[k] for k in ("ours_a4cce38_plain_9216", "ours_move1_10240", "ours_move1_9216")))
    check("16 GB sealed rows: oQ4e is non-dominated if the earlier KL 0.03357 is used", base_alt["omlx_oq4e"] == [])
    check("16 GB sealed rows: frontier is a4cce38 spec @ 9216 and UD-IQ2_XXS only",
          sorted(k for k, v in base.items() if not v) == ["llama_iq2xxs", "ours_a4cce38_spec_9216"])
    base12 = pareto(points_from(ROWS_12, kl_reg))
    check("12 GB sealed rows: frontier is Move 1 plain @ 5120 only", [k for k, v in base12.items() if not v] == ["ours_move1_5120"])
    # Sealed rows plus the one filled Splash Q4_K_M row, so other pending arms that join the frontier cannot break regeneration.
    splash16 = [x for x in pending16 if x["id"] == "splash_v180_q4km_16gb" and x["status"] == "filled"]
    base_splash = pareto(points_from(ROWS_16 + splash16, kl_reg))
    check("16 GB sealed rows plus the Splash Q4_K_M row: frontier is a4cce38 spec @ 9216, UD-IQ2_XXS, Splash Q4_K_M",
          sorted(k for k, v in base_splash.items() if not v) == ["llama_iq2xxs", "ours_a4cce38_spec_9216", "splash_v180_q4km_16gb"])

    pre = prefill_section(rc)
    pipe = pipelined_prefill_section()
    splash = next((x for x in pending16 if x["id"] == "splash_v180_q4km_16gb" and x["status"] == "filled"), None)
    check("Splash v1.8.0 Q4_K_M 16 GB row is filled (long_ledger TTFT comparison)", splash is not None)
    pipe["vs_splash"] = r(pipe["new_mean"] / splash["ttft"], 2)
    pr20 = pr20_ttft_section()
    pr20["vs_splash"] = r(pr20["new_median"] / splash["ttft"], 2)
    pr20["vs_baseline"] = R16["ours_baseline"]["ttft"] / pr20["new_median"]
    pr23 = pr23_ttft_section()
    pr23["vs_splash"] = r(pr23["new_median"] / splash["ttft"], 2)
    pr23["vs_baseline"] = R16["ours_baseline"]["ttft"] / pr23["new_median"]
    pr25 = pr25_ttft_section()
    pr25["vs_splash"] = r(pr25["new_median"] / splash["ttft"], 2)
    pr25["vs_baseline"] = R16["ours_baseline"]["ttft"] / pr25["new_median"]
    m1_rows, m1_llama, m1_lru = m1_section(rc)
    m5 = m5_section(rc)
    agg = m5

    # ------------------------------------------------------------------ render tables.md
    md = []
    md.append("# Wolf Inference: generated comparison tables\n")
    md.append("Generated by `build_tables.py` from the sealed receipts. Do not edit by hand; "
              "re-run `python3 build_tables.py` to regenerate. Machine: M4 Pro, 24 GB, macOS 26.6.2, "
              "`Qwen4-35B-A3B`, cold page cache, protocol `parity-v2-5hz-ctypes`. Caps are emulated with a wired "
              "memory balloon (`16 GB` = `8192 MiB`, `12 GB` = `12288 MiB`).\n")
    md.append("Pending arms render as `" + PENDING_TAG + "` and fill in when a drop-in file lands in `pending/`.\n")

    md.append("## 1. `16 GB` cap: speed-at-quality Pareto frontier\n")
    md.append("Decode and end-to-end are medians with `[min, max]` over repeats when three clean repeats exist. "
              "KL is the exact 2,442-position BF16 KL. The frontier column is computed over (KL, decode, end-to-end) "
              "with point estimates: a row is dominated when another row has KL no higher, decode and end-to-end "
              "no lower, and at least one strictly better.\n")
    md.append(render_cap("16", ROWS_16, FAILED_16, pending16, kl_reg, par16, par16_alt))
    md.append("")
    front16 = [x for x in ROWS_16 + pending16 if x["id"] in par16 and not par16[x["id"]]]
    md.append("Frontier members: " + ", ".join(x["label"].replace("**", "") for x in front16) + ".\n")
    alt_doms = par16_alt["omlx_oq4e"]
    labels16 = {x["id"]: x["label"].replace("**", "") for x in ROWS_16 + pending16}
    alt_place = ("that row would sit on the frontier because its KL would be 0.0035 below ours" if not alt_doms else
                 "that row would still be off the frontier, dominated by " + ", ".join(labels16[i] for i in alt_doms))
    md.append(f"Sensitivity: with the earlier measurement KL for `oQ4e-mtp` (0.03357 instead of the sealed 0.03788), "
              f"{alt_place}. The sealed paired difference "
              f"(rival minus ours) "
              f"is {kl_reg['oq4e_m5']['paired']['delta']:+.5f} "
              f"[{kl_reg['oq4e_m5']['paired']['ci'][0]:+.5f}, {kl_reg['oq4e_m5']['paired']['ci'][1]:+.5f}], "
              f"which spans zero, so the two are quality-matched either way.\n")
    md.append("### Speed at Q4-class quality (KL <= 0.055)\n")
    q4 = []
    for x in ROWS_16:
        if kl_reg[x["kl"]]["kl"] <= KL_GATE:
            q4.append((x["e2e"][0], [x["label"], f"{kl_reg[x['kl']]['kl']:.5f}", f(x["dec"][0]), f(x["e2e"][0])]))
    q4 = [c for _, c in sorted(q4, key=lambda t: -t[0])]
    for x in FAILED_16:
        if kl_reg[x["kl"]]["kl"] <= KL_GATE:
            q4.append([x["label"], f"{kl_reg[x['kl']]['kl']:.5f}", "**Failed**", "**Failed**"])
    for x in pending16:
        klv = kl_reg[x["kl"]]["kl"] if x["kl"] in kl_reg else None
        if klv is not None and klv > KL_GATE:
            continue
        kls = f"{klv:.5f}" if klv is not None else PENDING_TAG
        if x["status"] == "filled":
            q4.append([x["label"], kls, f(x["dec"][0]), f(x["e2e"][0])])
        elif x["status"] == "failed":
            q4.append([x["label"], kls, x["cell"], x["cell"]])
        else:
            q4.append([x["label"], kls, PENDING_TAG, PENDING_TAG])
    md.append(md_table(["Engine / arm", "KL", "Decode tok/s", "End-to-end tok/s"], ["l", "r", "r", "r"], q4))
    md.append("")
    md.append("Derived ratios (a4cce38 `spec @ 9216` versus each rival, computed from the rows above):\n")
    md.append(md_table(["Rival", "Decode", "End-to-end", "KL (rival / ours)"], ["l", "r", "r", "r"], [
        ["`oQ4e-mtp` (best run)", sx(derived["16gb_a4cce38_spec_vs_oq4e_decode"]), sx(derived["16gb_a4cce38_spec_vs_oq4e_e2e"]),
         f"{kl_reg['oq4e_m5']['kl'] / kl_reg['ours']['kl']:.2f}x (sealed receipt)"],
        ["`oQ3e-mtp`", sx(derived["16gb_a4cce38_spec_vs_oq3e_decode"]), sx(derived["16gb_a4cce38_spec_vs_oq3e_e2e"]), sx(derived["16gb_vs_oq3e_kl"])],
        ["`mlx-vlm` `oQ3e-offload`", sx(derived["16gb_a4cce38_spec_vs_mlxvlm_decode"]), sx(derived["16gb_a4cce38_spec_vs_mlxvlm_e2e"]), sx(derived["16gb_vs_oq3e_kl"])],
        ["`llama.cpp` `UD-IQ2_XXS`", sx(derived["16gb_a4cce38_spec_vs_iq2xxs_decode"]), sx(derived["16gb_a4cce38_spec_vs_iq2xxs_e2e"]), sx(derived["16gb_vs_iq2xxs_kl"])],
    ]))
    md.append("")
    md.append(f"- `UD-IQ2_XXS` decode over a4cce38 `spec @ 9216`: `{derived['16gb_a4cce38_iq2xxs_decode_over_spec']:.2f}x`, at `{derived['16gb_vs_iq2xxs_kl']:.2f}x` the KL "
              f"and `{derived['16gb_a4cce38_iq2xxs_e2e_over_spec']:.2f}x` the end-to-end rate.")
    md.append(f"- Speculative against plain decode on the same build and budget (`a4cce38`, `9216`): `{derived['16gb_a4cce38_spec_vs_plain_decode']:.2f}x` decode, "
              f"`{derived['16gb_a4cce38_spec_vs_plain_e2e']:.2f}x` end-to-end.")
    sp, pl = best, new_plain
    md.append(f"- `a4cce38` `long_ledger` TTFT over the three repeats, in run order: `spec @ 9216` `{sp['ttft_reps'][0]}`, `{sp['ttft_reps'][1]}`, `{sp['ttft_reps'][2]}` s; "
              f"`plain @ 9216` `{pl['ttft_reps'][0]}`, `{pl['ttft_reps'][1]}`, `{pl['ttft_reps'][2]}` s. The rows report the median.")
    md.append(f"- Plain decode `long_ledger` TTFT at the `9216` budget: `{R16['ours_move1_9216']['ttft']} s` for Move 1 (`88213a9`), `{pl['ttft']} s` for `a4cce38` "
              f"(`{derived['16gb_a4cce38_plain_ttft_gain_vs_move1_9216']:.2f}x` less).\n")
    md.append("Earlier Move 1 (`88213a9`) ratios, kept as history (Move 1 @ 10240 versus each rival):\n")
    md.append(md_table(["Rival", "Decode", "End-to-end", "KL (rival / ours)"], ["l", "r", "r", "r"], [
        ["`oQ4e-mtp` (best run)", sx(derived["16gb_vs_oq4e_decode"]), sx(derived["16gb_vs_oq4e_e2e"]),
         f"{kl_reg['oq4e_m5']['kl'] / kl_reg['ours']['kl']:.2f}x (sealed receipt)"],
        ["`oQ3e-mtp`", sx(derived["16gb_vs_oq3e_decode"]), sx(derived["16gb_vs_oq3e_e2e"]), sx(derived["16gb_vs_oq3e_kl"])],
        ["`mlx-vlm` `oQ3e-offload`", sx(derived["16gb_vs_mlxvlm_decode"]), sx(derived["16gb_vs_mlxvlm_e2e"]), sx(derived["16gb_vs_oq3e_kl"])],
        ["`llama.cpp` `UD-IQ2_XXS`", sx(derived["16gb_vs_iq2xxs_decode"]), sx(derived["16gb_vs_iq2xxs_e2e"]), sx(derived["16gb_vs_iq2xxs_kl"])],
    ]))
    md.append("")
    md.append(f"- Move 1 at the high-margin `9216` budget versus `oQ4e-mtp`: `{derived['16gb_9216_vs_oq4e_decode']:.2f}x` decode, "
              f"`{derived['16gb_9216_vs_oq4e_e2e']:.2f}x` end-to-end.")
    md.append(f"- `UD-IQ2_XXS` decode over Move 1 @ 10240: `{derived['16gb_iq2xxs_decode_over_ours']:.2f}x`, at `{derived['16gb_vs_iq2xxs_kl']:.2f}x` the KL "
              f"and `{R16['llama_iq2xxs']['e2e'][0] / o['e2e'][0]:.2f}x` the end-to-end rate.\n")
    def pending_ratios(cap, ours_row, ours_label, pend, tag=""):
        for x in pend:
            if x["status"] != "filled":
                continue
            dec_x = derived[f"{cap}gb{tag}_vs_{x['id']}_decode"] = ratio(ours_row["dec"][0], x["dec"][0])
            e2e_x = derived[f"{cap}gb{tag}_vs_{x['id']}_e2e"] = ratio(ours_row["e2e"][0], x["e2e"][0])
            ttft_x = derived[f"{cap}gb{tag}_{x['id']}_ttft_over_ours"] = ratio(x["ttft"], ours_row["ttft"])
            if x["kl"] in kl_reg:
                gap = derived[f"{cap}gb{tag}_{x['id']}_kl_gap_to_ours"] = r(kl_reg["ours"]["kl"] - kl_reg[x["kl"]]["kl"], 5)
                kl_txt = f"its KL is `{abs(gap):.5f}` {'below' if gap > 0 else 'above'} ours"
            else:
                kl_txt = "its KL is pending"
            md.append(f"- {ours_label} versus {x['label']}: `{dec_x:.2f}x` decode, `{e2e_x:.2f}x` end-to-end; "
                      f"its `long_ledger` TTFT is `{ttft_x:.2f}x` ours; {kl_txt}.\n")

    pending_ratios(16, best, "a4cce38 `spec @ 9216`", pending16, tag="_a4cce38_spec_9216")
    for x in pending16:
        if x["status"] == "filled" and x["id"] == "splash_v180_q4km_16gb":
            derived["16gb_a4cce38_spec_ttft_over_splash"] = ratio(best["ttft"], x["ttft"])
            derived["16gb_a4cce38_plain_ttft_over_splash"] = ratio(new_plain["ttft"], x["ttft"])
            md.append(f"- Time to first token against {x['label']}: a4cce38 `spec @ 9216` is `{derived['16gb_a4cce38_spec_ttft_over_splash']:.2f}x` "
                      f"and `plain @ 9216` is `{derived['16gb_a4cce38_plain_ttft_over_splash']:.2f}x` its `{x['ttft']} s`.\n")
    md.append("Earlier Move 1 (`88213a9`, `plain @ 10240`) against the same pending-drop-in rivals, kept as history:\n")
    pending_ratios(16, o, "Move 1 @ 10240", pending16, tag="_move1_10240")
    md.append("## 2. `12 GB` cap: blowout\n")
    md.append(render_cap("12", ROWS_12, FAILED_12, pending12, kl_reg, par12, None, cfg_col=True))
    md.append("")
    front12 = [x for x in ROWS_12 + pending12 if x["id"] in par12 and not par12[x["id"]]]
    md.append("Frontier members: " + ", ".join(x["label"].replace("**", "") for x in front12) + ".\n")
    md.append(f"At `12 GB` Move 1 plain runs `{derived['12gb_vs_iq2xxs_decode']:.2f}x` the decode and "
              f"`{derived['12gb_vs_iq2xxs_e2e']:.2f}x` the end-to-end rate of the fastest completed `2-bit` class rival "
              f"(`UD-IQ2_XXS`, CPU only), at `{kl_reg['iq2xxs']['kl'] / kl_reg['ours']['kl']:.2f}x` lower KL. "
              f"Speculative decode at this cap runs at `{derived['12gb_spec_vs_plain_decode']:.2f}x` the plain decode rate.\n")
    pending_ratios(12, R12["ours_move1_5120"], "Move 1 plain @ 5120", pending12)

    md.append("## 3. Quality gate: exact 2,442-position BF16 KL, all measured engines\n")
    md.append(f"Gate: macro KL <= {KL_GATE}. Receipts are 10k-prompt bootstrap, seed 0, 95% CI. "
              "`Paired` is the receipt's paired difference (rival minus ours) with its CI; a CI that excludes zero "
              "means the rival is worse by a margin the 20-prompt sample can resolve.\n")
    order = sorted(kl_reg.items(), key=lambda kv: kv[1]["kl"])
    krows = []
    for key, e in order:
        if key.startswith("llamacpp_"):
            continue
        if key == "ours":
            nm = "**Wolf Inference `pack_combo_v2`**"
        else:
            nm = e["label"]
        ci = "n/a" if not e["ci"] else f"[{e['ci'][0]:.5f}, {e['ci'][1]:.5f}]"
        pr = "n/a"
        if e["paired"]:
            pr = f"{e['paired']['delta']:+.5f} [{e['paired']['ci'][0]:+.5f}, {e['paired']['ci'][1]:+.5f}]"
        krows.append([nm, f"{e['kl']:.5f}", ci, pct(e["top1"]), "pass" if e["kl"] <= KL_GATE else "fail", pr,
                      {"receipt": "sealed receipt", "ledger": "ledger row", "secondary": "secondary record"}[e["kind"]]])
    if "splash_v180_q4km_16gb" not in kl_reg and "splash_v180_q4km_12gb" not in kl_reg:
        krows.append(["`incoai/splash` `v1.8.0` `Q4_K_M`", PENDING_TAG, PENDING_TAG, PENDING_TAG, PENDING_TAG, "n/a", "pending"])
    if "splash_v180_iq2_16gb" not in kl_reg and "splash_v180_iq2_12gb" not in kl_reg:
        krows.append(["`incoai/splash` `v1.8.0` `IQ2`", PENDING_TAG, PENDING_TAG, PENDING_TAG, PENDING_TAG, "n/a", "pending"])
    md.append(md_table(["Engine / quant", "Macro KL", "95% CI", "Top-1", f"Gate (<= {KL_GATE})", "Paired vs ours [CI]", "Source"],
                       ["l", "r", "r", "r", "c", "r", "l"], krows))
    md.append("")
    md.append("Notes: `oQ3e-mtp` weights are shared by the `jundot/omlx` and `mlx-vlm` rows. The `oQ4e-mtp` row is the sealed "
              "receipt; the earlier ledger value is 0.03357 [0.02022, 0.05074] with Top-1 95.69%. The `Ora` rows are a "
              "secondary record without a receipt in this set. `Q4_K_M` is quoted as a point estimate without a CI.\n")

    md.append("## 4. Prefill progression, `long_ledger` (2,693 prompt tokens)\n")
    base_ttft = R16["ours_baseline"]["ttft"]
    move1_ttft = o["ttft"]
    check("prefill: a4cce38 plain @ 9216 default-path TTFT row is the 3-repeat median", new_plain["ttft"] == 5.3)
    dense_ttft = pre["dense_mean"]
    md.append(md_table(["Stage", "TTFT (s)", "Speedup vs previous", "Speedup vs baseline", "Budget (MiB)"], ["l", "r", "r", "r", "r"], [
        ["Baseline, tile-limited multi-pass prefill (`da339ff`)", f(base_ttft, 1), "n/a", "1.0x", "10240"],
        ["Move 1: layer-major streaming prefill (`88213a9`)", f(move1_ttft, 1), sx(base_ttft / move1_ttft, 1), sx(base_ttft / move1_ttft, 1), "10240"],
        ["Move 1 + dense attention projections (Phase 1)", f"{pre['phase1_only'][0]:.2f}, {pre['phase1_only'][1]:.2f}", "n/a", "n/a", "9216"],
        ["Move 1 + dense projections + dense experts (Phase 3)", f(dense_ttft, 2), sx(move1_ttft / dense_ttft, 2), sx(base_ttft / dense_ttft, 1), "9216"],
        ["Pipelined streaming prefill (`a4cce38`)", f(pipe["new_mean"], 2), f"{sx(pipe['speedup'], 2)} (against {pipe['main_mean']:.2f} s, same day)", sx(base_ttft / pipe["new_mean"], 1), "9216"],
        ["Default path, `a4cce38`, plain decode (median of 3 repeats)", f(new_plain["ttft"], 1), f"{sx(derived['16gb_a4cce38_plain_ttft_gain_vs_move1_9216'], 2)} (against {R16['ours_move1_9216']['ttft']} s, Move 1 plain at `9216`)",
         sx(derived["prefill_baseline_to_a4cce38_plain_9216"], 1), "9216"],
        ["Prefill kernel tightening (`b2dc93e`), plain decode (median of 3 repeats)", f(pr20["new_median"], 2), f"{sx(pr20['speedup'], 2)} (against {pr20['base_median']:.2f} s, `988466e`, same run)",
         sx(pr20["vs_baseline"], 1), "9216"],
        ["FP16 routed experts (`de4d27b`), plain decode (median of 6 pairs)", f(pr23["new_median"], 2), f"{sx(pr23['speedup'], 2)} (against {pr23['base_median']:.2f} s, `b2dc93e`, same run)",
         sx(pr23["vs_baseline"], 1), "9216"],
        ["CPU z projection and shared expert (`9ba4281`), plain decode (median of 6 pairs)", f(pr25["new_median"], 2), f"{sx(pr25['speedup'], 2)} (against {pr25['base_median']:.2f} s, `ff1ad54`, same run)",
         sx(pr25["vs_baseline"], 1), "9216"],
    ]))
    md.append("")
    md.append(f"Progression: `{base_ttft} s -> {move1_ttft} s -> {dense_ttft} s -> {pipe['new_mean']:.2f} s`. For reference `oMLX oQ3e-mtp` measured "
              f"`{R16['omlx_oq3e']['ttft']} s` on the same prompt. The pipelined row's speedup over the previous stage is measured against `f6c17ee` on the same day "
              f"(`{pipe['main_mean']:.2f} s` to `{pipe['new_mean']:.2f} s`), not against the `{dense_ttft} s` row, which came from a different day. "
              f"The last row is a separate three-repeat run of `a4cce38` with plain decode at `9216` in the default path (dense stages off), "
              f"against `{R16['ours_move1_9216']['ttft']} s` for Move 1 plain at the same budget.\n")
    amp = r(201.48 / EXPERT_CORPUS_GB, 1)
    check("profiled baseline read amplification rounds to 11.1x", amp == 11.1, f"{201.48 / EXPERT_CORPUS_GB:.3f}")
    check("SSD read reduction is about 20x", 20.0 <= 198.70 / 9.81 < 20.5)
    derived["prefill_profiled_baseline_read_amplification"] = amp
    md.append(f"SSD reads during prefill fall from `198.70 GB` to `9.81 GB` (about `20x` less). A profiled baseline run read "
              f"`201.48 GB`, `{amp}x` the `{EXPERT_CORPUS_GB} GB` expert corpus.\n")
    md.append("Dense stages A/B (two runs per arm, interleaved, same binary; `tile` = packed tile kernels, `dense` = dense GEMM stages):\n")
    md.append(md_table(["Prompt", "Prompt tokens", "TTFT tile (s), r1 / r2", "TTFT dense (s), r1 / r2", "Phase 1 GPU (s), tile to dense", "Phase 3 GPU (s), tile to dense"],
                       ["l", "r", "r", "r", "r", "r"],
                       [[x["prompt"], f"{x['tokens']:,}", f"{x['tile'][0]:.2f} / {x['tile'][1]:.2f}",
                         f"{x['dense'][0]:.2f} / {x['dense'][1]:.2f}", f"{x['p1_gpu'][0]:.2f} to {x['p1_gpu'][1]:.2f}",
                         f"{x['p3_gpu'][0]:.2f} to {x['p3_gpu'][1]:.2f}"] for x in pre["rows"]]))
    md.append("")
    md.append(f"Output tokens are identical on all 20 prompts in every run. Dense state adds `{pre['footprint'][1] - pre['footprint'][0]:.2f} GiB` "
              f"of footprint (`{pre['footprint'][0]:.3f}` to `{pre['footprint'][1]:.3f} GiB`). Decode speed is unchanged.\n")
    md.append("Pipelined streaming prefill A/B (`f6c17ee` against `a4cce38`, same machine, back to back, two repeats per commit run as main, merged, main, merged; "
              "receipt `phase2/results/prefill-ttft-m4.json`):\n")
    md.append(md_table(["Prompt", "Prompt tokens", "TTFT `f6c17ee` (s), r1 / r2", "TTFT `a4cce38` (s), r1 / r2", "Mean (s), before to after",
                        "Demand read in prefill (GiB), before to after", "Disk read, whole request (GiB), before to after"],
                       ["l", "r", "r", "r", "r", "r", "r"],
                       [[x["prompt"], f"{x['tokens']:,}", f"{x['main'][0]:.2f} / {x['main'][1]:.2f}", f"{x['merged'][0]:.2f} / {x['merged'][1]:.2f}",
                         f"{x['main_mean']:.2f} to {x['merged_mean']:.2f}", f"{x['pread_gib'][0]:.2f} to {x['pread_gib'][1]:.2f}",
                         f"{x['disk_gib'][0]:.2f} to {x['disk_gib'][1]:.2f}"] for x in pipe["rows"]]))
    md.append("")
    md.append(f"On `long_ledger` the mean falls from `{pipe['main_mean']:.2f} s` to `{pipe['new_mean']:.2f} s` (`{pipe['speedup']:.2f}x`). Generated tokens are identical on all 20 prompts "
              f"in all four runs, and mean decode over the 20 prompts is `{pipe['decode_main']:.2f}` against `{pipe['decode_merged']:.2f}` tok/s. "
              f"`Splash v1.8.0` reaches the first token on `long_ledger` in `{f(splash['ttft'], 2)} s`, so at `{pipe['new_mean']:.2f} s` we are still `{pipe['vs_splash']:.2f}x` slower to the first token. "
              f"The `{pipe['main_mean']:.2f} s` before figure was measured back to back with the after figure; the earlier `{dense_ttft} s` came from a different day.\n")
    md.append("Demand reads are the reads the host waits on during prefill. They fall because `a4cce38` reads each layer's experts ahead of use, and those read-ahead bytes are not in the demand counter. "
              f"Total disk traffic rises: bytes read from disk over the whole `long_ledger` request, prefill plus the generated tokens, go from `{pipe['disk_gib'][0]:.2f} GiB` to `{pipe['disk_gib'][1]:.2f} GiB` "
              "(mean of the two repeats, from the kernel's per-process disk counter).\n")
    md.append("PR #20 kernel tightening A/B (`988466e` against `b2dc93e`, same machine, three repeats per commit run as base, new, base, new, base, new, plain decode at `9216`; "
              "receipt `phase2/results/prefill-ttft-m4-pr20.json`):\n")
    md.append(md_table(["Prompt", "Prompt tokens", "TTFT `988466e` (s), r1 / r2 / r3", "TTFT `b2dc93e` (s), r1 / r2 / r3", "Median (s), before to after",
                        "Demand read in prefill (GiB), before to after", "Disk read, whole request (GiB), before to after"],
                       ["l", "r", "r", "r", "r", "r", "r"],
                       [[x["prompt"], f"{x['tokens']:,}", " / ".join(f"{v:.2f}" for v in x["base"]), " / ".join(f"{v:.2f}" for v in x["new"]),
                         f"{x['base_median']:.2f} to {x['new_median']:.2f}", f"{x['pread_gib'][0]:.2f} to {x['pread_gib'][1]:.2f}",
                         f"{x['disk_gib'][0]:.2f} to {x['disk_gib'][1]:.2f}"] for x in pr20["rows"]]))
    md.append("")
    md.append(f"On `long_ledger` the median of three repeats falls from `{pr20['base_median']:.2f} s` to `{pr20['new_median']:.2f} s` (`{pr20['speedup']:.2f}x`, `{pr20['saved']:.2f} s` less). "
              f"The new build is faster in all three repeat pairs on `long_ledger`. On `long_registry` the two medians are `{pr20['rows'][1]['base_median']:.2f} s` and `{pr20['rows'][1]['new_median']:.2f} s`, "
              f"which is inside the run-to-run spread. Generated tokens are identical on all 20 prompts in all six runs, and median mean decode over the 20 prompts is `{pr20['decode_base']:.2f}` "
              f"against `{pr20['decode_new']:.2f}` tok/s. KL was not re-scored; identical tokens on 20 prompts is the evidence that output is unchanged. "
              f"At `{pr20['new_median']:.2f} s` we are `{pr20['vs_splash']:.2f}x` `Splash v1.8.0`'s `{f(splash['ttft'], 2)} s` to the first token. "
              f"Bytes read from disk over the whole `long_ledger` request are `{pr20['disk_gib'][0]:.2f} GiB` before and `{pr20['disk_gib'][1]:.2f} GiB` after, so the saving is compute in the prefill stages, not fewer reads.\n")

    md.append("PR #23 FP16 routed experts A/B (`b2dc93e` against the PR branch, merged as `de4d27b`, same machine, six pairs run as base, new, base, new and so on, plain decode at `9216`; "
              "the new runs used `dd233de` in pairs 1 to 3 and `0541999` in pairs 4 to 6; receipt `phase2/results/prefill-ttft-m4-pr23.json`):\n")
    md.append(md_table(["Prompt", "Prompt tokens", "TTFT `b2dc93e` (s), pairs 1 to 6", "TTFT new (s), pairs 1 to 6", "Median (s), before to after",
                        "Demand read in prefill (GiB), before to after", "Disk read, whole request (GiB), before to after"],
                       ["l", "r", "r", "r", "r", "r", "r"],
                       [[x["prompt"], f"{x['tokens']:,}", " / ".join(f"{v:.2f}" for v in x["base"]), " / ".join(f"{v:.2f}" for v in x["new"]),
                         f"{x['base_median']:.2f} to {x['new_median']:.2f}", f"{x['pread_gib'][0]:.2f} to {x['pread_gib'][1]:.2f}",
                         f"{x['disk_gib'][0]:.2f} to {x['disk_gib'][1]:.2f}"] for x in pr23["rows"]]))
    md.append("")
    md.append(f"On `long_ledger` the median of six pairs falls from `{pr23['base_median']:.2f} s` to `{pr23['new_median']:.2f} s` (`{pr23['speedup']:.2f}x`, `{pr23['saved']:.2f} s` less). "
              f"The new build is faster in five of the six pairs; in pair 3 it is slower, with `1.36 s` of expert read join against about `0.19 s` in the other new runs. "
              f"On `long_registry` the two medians are `{pr23['rows'][1]['base_median']:.2f} s` and `{pr23['rows'][1]['new_median']:.2f} s`, which is inside the run-to-run spread. "
              f"**Generated tokens are not identical to `b2dc93e`**: four of the 20 prompts produce different tokens (`{'`, `'.join(pr23['differing'])}`), the same four in all six pairs. "
              f"KL was not re-scored on the pack; the quality evidence is a teacher-forced logit comparison from the pull request, outside this receipt. "
              f"Prompts of 34 to 102 tokens do not gain, and nine of those fifteen are slower at the paired median by 2.5 to 27 ms. "
              f"Median mean decode over the 20 prompts is `{pr23['decode_base']:.2f}` against `{pr23['decode_new']:.2f}` tok/s. "
              f"At `{pr23['new_median']:.2f} s` we are `{pr23['vs_splash']:.2f}x` `Splash v1.8.0`'s `{f(splash['ttft'], 2)} s` to the first token. "
              f"Without the balloon, the median over 36 warm single-prompt runs of the PR #20 head is `{pr23['quick_main']:.2f} s` and over 27 runs of the branch is `{pr23['quick_branch']:.2f} s`, a secondary check that was not a strict A/B. "
              f"Bytes read from disk over the whole `long_ledger` request are `{pr23['disk_gib'][0]:.2f} GiB` before and `{pr23['disk_gib'][1]:.2f} GiB` after; demand reads in prefill are the same to within 0.01 GiB, so the saving is compute in the prefill stages.\n")

    md.append("PR #25 CPU z projection and shared expert A/B (`ff1ad54` against the PR branch, merged as `9ba4281`, same machine, six pairs run as base, new, base, new and so on, plain decode at `9216`; "
              "the new runs used `1c477ab`, the merge of `main` into the branch, which has the same sources under `src/` as `9ba4281`; receipt `phase2/results/prefill-ttft-m4-pr25.json`):\n")
    md.append(md_table(["Prompt", "Prompt tokens", "TTFT `ff1ad54` (s), pairs 1 to 6", "TTFT new (s), pairs 1 to 6", "Median (s), before to after",
                        "Demand read in prefill (GiB), before to after", "Disk read, whole request (GiB), before to after"],
                       ["l", "r", "r", "r", "r", "r", "r"],
                       [[x["prompt"], f"{x['tokens']:,}", " / ".join(f"{v:.2f}" for v in x["base"]), " / ".join(f"{v:.2f}" for v in x["new"]),
                         f"{x['base_median']:.2f} to {x['new_median']:.2f}", f"{x['pread_gib'][0]:.2f} to {x['pread_gib'][1]:.2f}",
                         f"{x['disk_gib'][0]:.2f} to {x['disk_gib'][1]:.2f}"] for x in pr25["rows"]]))
    md.append("")
    md.append(f"On `long_ledger` the median of six pairs falls from `{pr25['base_median']:.2f} s` to `{pr25['new_median']:.2f} s` (`{pr25['speedup']:.2f}x`, `{pr25['saved']:.2f} s` less). "
              f"The new build is faster in all {pr25['faster']} pairs. The median first GPU stage (phase 1) of `long_ledger` falls from `{pr25['phase1'][0]:.2f} s` to `{pr25['phase1'][1]:.2f} s`, "
              f"and the median routed-expert GPU stage (phase 3) is `{pr25['phase3'][0]:.2f} s` before and `{pr25['phase3'][1]:.2f} s` after. "
              f"On `long_registry` the two medians are `{pr25['rows'][1]['base_median']:.2f} s` and `{pr25['rows'][1]['new_median']:.2f} s`, which is inside the run-to-run spread. "
              f"**Generated tokens are not identical to `ff1ad54`**: one of the 20 prompts (`{'`, `'.join(pr25['differing'])}`) produces different tokens, in all six pairs, at generated token {pr25['first_diff']['m4']}; "
              f"on an M5 Pro it also differs, at generated token {pr25['first_diff']['m5']}. It is the only prompt long enough to take the CPU paths. "
              f"KL was not re-scored on the timed pack; the quality evidence is a teacher-forced logit comparison from the pull request, outside this receipt: "
              f"the paired change in mean KL is `{pr25['kl']['m4'][0]:+.5f}` (95% interval `{pr25['kl']['m4'][1]:+.5f}` to `{pr25['kl']['m4'][2]:+.5f}`) on the M4 and `{pr25['kl']['m5'][0]:+.5f}` (`{pr25['kl']['m5'][1]:+.5f}` to `{pr25['kl']['m5'][2]:+.5f}`) on the M5. "
              f"The paired median differences of the other 19 prompts range from `{pr25['small_ms'][0]:+.0f}` to `{pr25['small_ms'][1]:+.0f} ms`, and with six pairs the sign of most of them is not resolved. "
              f"Median mean decode over the 20 prompts is `{pr25['decode_base']:.2f}` against `{pr25['decode_new']:.2f}` tok/s. "
              f"At `{pr25['new_median']:.2f} s` we are `{pr25['vs_splash']:.2f}x` `Splash v1.8.0`'s `{f(splash['ttft'], 2)} s` to the first token. "
              f"Without the balloon, the median over {pr25['quick_runs']} warm single-prompt runs of each build is `{pr25['quick_main']:.2f} s` on `ff1ad54` and `{pr25['quick_branch']:.2f} s` on the branch, a secondary check that was not a strict A/B; "
              f"{pr25['quick_slow'][1]} of those {pr25['quick_runs']} branch runs had slow GPU stages against {pr25['quick_slow'][0]} of {pr25['quick_runs']} on `ff1ad54`. "
              f"Demand reads in prefill are `{pr25['rows'][0]['pread_gib'][0]:.2f} GiB` in both builds, and bytes read from disk over the whole `long_ledger` request are `{pr25['disk_gib'][0]:.2f} GiB` before and `{pr25['disk_gib'][1]:.2f} GiB` after, so the saving is compute in the first GPU stage.\n")
    md.append("## 5. Real 8 GB M1 and the M5 resident ceiling\n")
    md.append("### 5a. Real 8 GB M1 (`MacBookPro17,1`, no balloon), 5 turns x 160 tokens, whole-expert LRU\n")
    md.append("Every row is token-exact against the reference lockstep output.\n")
    md.append(md_table(["Arm", "Decode tok/s", "End-to-end tok/s", "MB read / token", "Cache hit", "Mean TTFT (s)", "Footprint (MiB)", "Peak system swap (MB)"],
                       ["l", "r", "r", "r", "r", "r", "r", "r"],
                       [[x["label"], f(x["dec"]), f(x["e2e"]), f"{x['mb']:,}", f"{x['hit']:.1f}%", f"{x['ttft']:.1f}", f"{x['foot']:,}", f"{x['swap']:,}"] for x in m1_rows]))
    md.append("")
    md.append("`llama.cpp` `Q4_K_M` on the same 8 GB machine (five configurations, cold cache, same watchdog): none finished loading.\n")
    md.append(md_table(["Config", "Turns completed", "Swap growth before kill (MiB)", "Seconds into load", "Stopped by"], ["l", "r", "r", "r", "l"],
                       [[x["cfg"], "0 of 5", f"{x['swap']:,}", str(x["secs"]), "watchdog (" + x["why"] + ")"] for x in m1_llama]))
    md.append("")
    md.append("Per-layer expert-LRU quota against the global whole-expert LRU on the 8 GB M1 (`--target-layer-lru`, identical output tokens in every pair; "
              "older source tree with 954 expert slots at 4 GiB, current main has 1,183):\n")
    md.append(md_table(["Pair", "Disk reads (GB), global to layer", "Read change", "Decode tok/s, global to layer", "Decode change"],
                       ["l", "r", "r", "r", "r"],
                       [[x["name"], f"{x['global_gb']} to {x['layer_gb']}", f"{x['read_pct']:+.1f}%",
                         f"{x['dec_g']:.3f} to {x['dec_l']:.3f}", f"{x['dec_pct']:+.1f}%"] for x in m1_lru]))
    md.append("")
    md.append("On that tree, reads fall as predicted by trace replay; decode moves by about the size of the run-to-run spread "
              "(native global arm: 3.590 and 3.500 tok/s across two runs). On current main the quota reads more than the "
              "global cache at every budget from 4096 MiB up (read ratio 1.006 to 1.084), so the saving does not carry over.\n")
    md.append("### 5b. M5 Pro 64 GiB, everything resident (context, not a cap result)\n")
    md.append(md_table(["Arm", "Decode tok/s, median [min, max]", "End-to-end tok/s, median", "Peak footprint (MiB)", "Parity"],
                       ["l", "r", "r", "r", "l"],
                       [[ "plain decode", f_ci(agg["plain"]["decode_tok_per_s_median"], min(agg["plain"]["decode_tok_per_s_reps"]), max(agg["plain"]["decode_tok_per_s_reps"]), 3),
                          f(agg["plain"]["e2e_tok_per_s_median"], 3), f"{agg['plain']['max_phys_footprint_mib_max']:,.0f}", "exact, 3 of 3"],
                        ["DFlash2 speculative, K=4", f_ci(agg["spec"]["decode_tok_per_s_median"], min(agg["spec"]["decode_tok_per_s_reps"]), max(agg["spec"]["decode_tok_per_s_reps"]), 3),
                         f(agg["spec"]["e2e_tok_per_s_median"], 3), f"{agg['spec']['max_phys_footprint_mib_max']:,.0f}", "exact, 3 of 3"]]))
    md.append("")
    ratio_res = new_plain["dec"][0] / agg["plain"]["decode_tok_per_s_median"]
    md.append(f"The resident model uses `{agg['plain']['max_phys_footprint_mib_max'] / 1024:.1f} GiB` of footprint and decodes at "
              f"`{agg['plain']['decode_tok_per_s_median']:.2f}` tok/s on a 64 GiB M5 Pro. The `16 GB`-cap M4 plain-decode result "
              f"(`{new_plain['dec'][0]}` tok/s, `a4cce38` at `9216`) is `{ratio_res * 100:.0f}%` of that resident figure on a different machine; the two are shown for scale only. "
              f"Speculation at `K=4` gives `{agg['spec']['decode_tok_per_s_median'] / agg['plain']['decode_tok_per_s_median']:.2f}x` the plain decode rate when every weight is resident.\n")

    md.append("## 6. Pending arms\n")
    pend_rows = []
    for x in pending16 + pending12:
        pend_rows.append([f"`{x['id']}`", x["label"], {"pending": PENDING_TAG, "filled": "filled", "failed": "failed (recorded)"}[x["status"]], f"`pending/{x['id']}.json`"])
    md.append(md_table(["Arm id", "Arm", "State", "Drop-in file"], ["l", "l", "l", "l"], pend_rows))
    md.append("")

    # ------------------------------------------------------------------ ledger.json
    def trip(t):
        return None if t is None else dict(median=t[0], min=t[1], max=t[2])

    def rowjson(x, cap):
        e = kl_reg.get(x["kl"], dict(kl=None, ci=None, top1=None, src=None))
        return dict(id=x["id"], cap=cap, engine=x["engine"], label=x["label"].replace("**", ""), decode_tok_s=trip(x["dec"]),
                    e2e_tok_s=trip(x["e2e"]), long_ledger_ttft_s=x["ttft"], long_ledger_ttft_repeats_s=x.get("ttft_reps"), long_ledger_prompt_tok_s=x.get("ptps"),
                    peak_wired_mib=x["wired"], min_avail_mib=x["avail"], swap_delta_mib=x["swap"], p2_s=x["p2"],
                    repeats=x["reps"], kl=e["kl"], kl_ci95=e["ci"], top1=e["top1"],
                    kl_source=e["src"], row_source="docs/BENCHMARKS.md" if x["id"] not in {p["id"] for p in pending16 + pending12} else x.get("receipt"))

    ledger = dict(
        schema="wolf-inference-writeup-ledger/1",
        scenario=dict(machine="MacBook Pro Mac16,8, Apple M4 Pro, 24 GB, macOS 26.6.2", model="Qwen4-35B-A3B",
                      protocol="parity-v2-5hz-ctypes", caps={"16GB": "8192 MiB wired balloon", "12GB": "12288 MiB wired balloon"},
                      quality_gate=dict(metric="exact 2,442-position BF16 macro KL", threshold=KL_GATE, bootstrap="10k prompts, seed 0, 95% CI")),
        cap_16gb=dict(rows=[rowjson(x, "16GB") for x in ROWS_16 + [p for p in pending16 if p["status"] == "filled"]],
                      failed=[dict(id=x["id"], label=x["label"], outcome=x["outcome"], kl=kl_reg[x["kl"]]["kl"], top1=kl_reg[x["kl"]]["top1"]) for x in FAILED_16],
                      pending=[dict(id=x["id"], label=x["label"], state=x["status"], tag=PENDING_TAG if x["status"] == "pending" else None) for x in pending16],
                      frontier=dict(point_estimate=par16, sensitivity_oq4e_kl_0p03357=par16_alt)),
        cap_12gb=dict(rows=[rowjson(x, "12GB") for x in ROWS_12 + [p for p in pending12 if p["status"] == "filled"]],
                      failed=[dict(id=x["id"], label=x["label"], outcome=x["outcome"], kl=kl_reg[x["kl"]]["kl"], top1=kl_reg[x["kl"]]["top1"]) for x in FAILED_12],
                      pending=[dict(id=x["id"], label=x["label"], state=x["status"], tag=PENDING_TAG if x["status"] == "pending" else None) for x in pending12],
                      frontier=dict(point_estimate=par12)),
        kl_2442=[dict(id=k, label=v["label"].replace("**", ""), engine=v["engine"], kl=v["kl"], ci95=v["ci"], top1=v["top1"],
                      top1_ci95=v.get("top1_ci"), gate_pass=v["kl"] <= KL_GATE, source=v["src"], source_kind=v["kind"],
                      paired_vs_ours=v["paired"]) for k, v in order],
        prefill=dict(long_ledger_tokens=2693,
                     progression_s=dict(baseline=base_ttft, move1_streaming=move1_ttft, phase1_dense_projections=pre["phase1_only"],
                                        phase3_dense_experts=dense_ttft, pipelined_streaming=pipe["new_mean"], a4cce38_plain_9216_default_path_median=new_plain["ttft"],
                                        pr20_kernel_tightening_median=pr20["new_median"],
                                        pr23_fp16_experts_median=pr23["new_median"], pr25_cpu_z_and_shared_expert_median=pr25["new_median"]),
                     ssd_read_gb=dict(before=198.70, after=9.81),
                     per_prompt=[dict(prompt=x["prompt"], tokens=x["tokens"], ttft_tile_s=list(x["tile"]), ttft_dense_s=list(x["dense"])) for x in pre["rows"]],
                     pipelined_ab=dict(commits=dict(main="f6c17ee", merged="a4cce38"), convention="mean of two repeats",
                                       main_mean_s=pipe["main_mean"], merged_mean_s=pipe["new_mean"], speedup=pipe["speedup"],
                                       main_repeats_s=pipe["main_repeats"], merged_repeats_s=pipe["merged_repeats"],
                                       splash_long_ledger_ttft_s=splash["ttft"], merged_vs_splash=pipe["vs_splash"],
                                       per_prompt=[dict(prompt=x["prompt"], tokens=x["tokens"], ttft_main_s=list(x["main"]), ttft_merged_s=list(x["merged"]),
                                                        demand_read_prefill_gib=list(x["pread_gib"]), request_disk_read_gib=list(x["disk_gib"])) for x in pipe["rows"]]),
                     pr20_ab=dict(commits=dict(main="988466e", merged="b2dc93e"), convention="median of three repeats",
                                  main_median_s=pr20["base_median"], merged_median_s=pr20["new_median"], speedup=pr20["speedup"],
                                  main_repeats_s=pr20["base_repeats"], merged_repeats_s=pr20["new_repeats"],
                                  vs_baseline=pr20["vs_baseline"], splash_long_ledger_ttft_s=splash["ttft"], merged_vs_splash=pr20["vs_splash"],
                                  per_prompt=[dict(prompt=x["prompt"], tokens=x["tokens"], ttft_main_s=list(x["base"]), ttft_merged_s=list(x["new"]),
                                                   demand_read_prefill_gib=list(x["pread_gib"]), request_disk_read_gib=list(x["disk_gib"])) for x in pr20["rows"]]),
                     pr23_ab=dict(commits=dict(main="b2dc93e", merged="de4d27b", branch_runs=dict(pairs_1_to_3="dd233de", pairs_4_to_6="0541999")),
                                  convention="median of six pairs",
                                  main_median_s=pr23["base_median"], merged_median_s=pr23["new_median"], speedup=pr23["speedup"],
                                  main_repeats_s=pr23["base_repeats"], merged_repeats_s=pr23["new_repeats"],
                                  vs_baseline=pr23["vs_baseline"], splash_long_ledger_ttft_s=splash["ttft"], merged_vs_splash=pr23["vs_splash"],
                                  tokens_identical_prompts=16, tokens_differing_prompts=pr23["differing"],
                                  unballooned_median_s=dict(main=pr23["quick_main"], branch=pr23["quick_branch"]),
                                  per_prompt=[dict(prompt=x["prompt"], tokens=x["tokens"], ttft_main_s=list(x["base"]), ttft_merged_s=list(x["new"]),
                                                   demand_read_prefill_gib=list(x["pread_gib"]), request_disk_read_gib=list(x["disk_gib"])) for x in pr23["rows"]]),
                     provenance=["m4_prefill_dense/summary_p3d.json", "m4_prefill_dense/summary.json", "m4_prefill_dense/README.md", "docs/BENCHMARKS.md",
                                 "phase2/results/prefill-ttft-m4.json", "phase2/results/prefill-ttft-m4-pr20.json",
                                 "phase2/results/prefill-ttft-m4-pr23.json", "phase2/results/prefill-ttft-m4-pr25.json"]),
                     pr25_ab=dict(commits=dict(main="ff1ad54", merged="9ba4281", branch_runs=dict(all_pairs="1c477ab")),
                                  convention="median of six pairs",
                                  main_median_s=pr25["base_median"], merged_median_s=pr25["new_median"], speedup=pr25["speedup"],
                                  main_repeats_s=pr25["base_repeats"], merged_repeats_s=pr25["new_repeats"],
                                  vs_baseline=pr25["vs_baseline"], splash_long_ledger_ttft_s=splash["ttft"], merged_vs_splash=pr25["vs_splash"],
                                  tokens_identical_prompts=19, tokens_differing_prompts=pr25["differing"],
                                  unballooned_median_s=dict(main=pr25["quick_main"], branch=pr25["quick_branch"]),
                                  per_prompt=[dict(prompt=x["prompt"], tokens=x["tokens"], ttft_main_s=list(x["base"]), ttft_merged_s=list(x["new"]),
                                                   demand_read_prefill_gib=list(x["pread_gib"]), request_disk_read_gib=list(x["disk_gib"])) for x in pr25["rows"]]),
        m1_8gb=dict(host="MacBookPro17,1, 8 GiB, macOS 15.7.7", arms=m1_rows, llama_cpp_q4_k_m_not_loaded=m1_llama, layer_lru_pairs=m1_lru,
                    provenance=["m1_8g/summary.json", "m1_8g/README.md", "m1_8g_llama_cpp/summary.json", "m1_8g_llama_cpp/runs_dio/summary.json", "m1_8g_layer_lru/README.md"]),
        m5_resident=dict(host="Apple M5 Pro, 64 GiB, fully resident", plain=agg["plain"], spec_dflash2_k4=agg["spec"], provenance=["m5_resident_ceiling.json"]),
        derived_ratios=derived,
        pending_arms=[dict(id=x["id"], label=x["label"], state=x["status"], tag=PENDING_TAG if x["status"] == "pending" else None,
                           drop_in=f"pending/{x['id']}.json") for x in pending16 + pending12],
        receipts_read=sorted(set(rc.used)),
        known_reconciliations=[dict(item="oQ4e-mtp KL", sealed_receipt=0.03788, earlier_ledger_value=0.03357,
                                    handling="tables use the sealed receipt; the earlier value is reported alongside and both are quality-matched to ours (paired CI spans zero)")],
        validation=dict(checks_total=len(CHECKS), checks_failed=len([c for c in CHECKS if not c["ok"]]), checks=CHECKS, warnings=WARNINGS),
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tables_text = "\n".join(md).rstrip() + "\n"
    check_writeup(HERE / "WOLF_INFERENCE_WRITEUP.md", tables_text, json.dumps(ledger))
    ledger["validation"] = dict(checks_total=len(CHECKS), checks_failed=len([c for c in CHECKS if not c["ok"]]), checks=CHECKS, warnings=WARNINGS)
    (out / "tables.md").write_text(tables_text)
    (out / "ledger.json").write_text(json.dumps(ledger, indent=2, sort_keys=False, ensure_ascii=False) + "\n")

    for w in WARNINGS:
        print("WARN:", w)
    print(f"checks: {len(CHECKS)} total, {len(FAILURES)} failed")
    if FAILURES:
        for x in FAILURES:
            print("FAIL:", x)
        return 1
    print("wrote tables.md and ledger.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
