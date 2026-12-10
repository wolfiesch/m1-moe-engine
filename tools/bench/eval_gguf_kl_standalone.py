#!/usr/bin/env python3
"""Pure-NumPy exact 2,442-pos BF16 KL & top-1 evaluator using llama_logit_stream_norepack."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

MAGIC_ROW, MAGIC_DONE = 0x31574F52, 0x454E4F44
HDR = struct.Struct("<IIII")
N_VOCAB = 248320
DEFAULT_BIN = Path("~/m1moe/sprint4-gguf-kl/llama_logit_stream_norepack").expanduser()
LLAMA_REPO = Path("~/m1moe/llama.cpp").expanduser()
LIB_DIR = Path("~/m1moe/llama.cpp/build/bin").expanduser()
PFILE = Path("~/m1moe/udq4-kl.3KSXWU/out/udq4-run/prompts.m1p").expanduser()
GOLDEN_DIR = Path("~/m1moe/sprint4-gguf-kl/golden").expanduser()
COMBO_NPZ = Path("~/m1moe/sprint4-imatrix/out_combo/final.npz").expanduser()


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        ch = stream.read(n - len(buf))
        if not ch:
            raise EOFError(f"short read {len(buf)}/{n}")
        buf += ch
    return bytes(buf)


def read_records(stream, n_vocab: int):
    row_bytes = n_vocab * 4
    n = 0
    while True:
        head = stream.read(8)
        if len(head) < 8:
            raise EOFError("stream ended before DONE")
        magic, second = struct.unpack("<II", head)
        if magic == MAGIC_DONE:
            if second != n:
                raise ValueError(f"DONE says {second}, read {n}")
            return
        if magic != MAGIC_ROW:
            raise ValueError(f"bad magic {head.hex()}")
        hdr = head + read_exact(stream, 8)
        _, pi, pos, nv = HDR.unpack(hdr)
        if nv != n_vocab:
            raise ValueError(f"row width {nv} != {n_vocab}")
        raw = read_exact(stream, row_bytes)
        n += 1
        yield pi, pos, raw


def read_safetensor_bf16(path: Path, key: str) -> np.ndarray:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        info = hdr[key]
        dtype, shape = info["dtype"], tuple(info["shape"])
        start, end = info["data_offsets"]
        f.seek(8 + hdr_len + start)
        raw = f.read(end - start)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).astype(np.float64)
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float64)
    return np.frombuffer(raw, dtype=np.float32).reshape(shape).astype(np.float64)


def log_softmax_1d(x: np.ndarray) -> np.ndarray:
    m = x.max()
    y = x - m
    return y - np.log(np.exp(y).sum())


def bootstrap_ci(arr: np.ndarray, n: int = 10000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n, len(arr)))
    means = arr[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--role", default="same_condition_competitor")
    ap.add_argument("--bin", default=str(DEFAULT_BIN))
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    model, out, bin_p, v = Path(args.model).expanduser(), Path(args.out).expanduser(), Path(args.bin).expanduser(), args.variant
    out.mkdir(parents=True, exist_ok=True)
    lock = json.loads((GOLDEN_DIR / "lock.json").read_text())["prompts"]
    gp = {p["name"]: p for p in json.loads((GOLDEN_DIR / "prompts.json").read_text())["prompts"]}
    entries = [{"name": p["name"], "eval_positions": gp[p["name"]]["eval_positions"]} for p in lock]
    entries.append({"name": entries[0]["name"] + "#repeat", "eval_positions": entries[0]["eval_positions"]})
    golden_path = GOLDEN_DIR / "final.safetensors"

    cache_pi, cache_logp, cache_p, cache_argp = -1, None, None, None
    pos_map = [{pos: j for j, pos in enumerate(e["eval_positions"])} for e in entries]
    kls_by_pi = {i: [] for i in range(len(lock))}
    t1s_by_pi = {i: [] for i in range(len(lock))}
    non_finite = 0
    total_rows = 0

    cmd = [
        str(bin_p), "--mode", "logits", "--model", str(model),
        "--prompts", str(PFILE), "--threads", str(args.threads), "--n-batch", "3072",
    ]
    env = {**os.environ, "LD_LIBRARY_PATH": str(LIB_DIR)}
    t0 = time.time()
    with (out / f"{v}-stream.stderr.log").open("wb") as logf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=logf, env=env, bufsize=1 << 22)
        try:
            for pi, pos, raw in read_records(proc.stdout, N_VOCAB):
                total_rows += 1
                if pi >= len(lock):
                    continue  # determinism repeat row
                if pi != cache_pi:
                    g = read_safetensor_bf16(golden_path, f"{entries[pi]['name']}/logits")
                    gmax = g.max(axis=-1, keepdims=True)
                    cache_logp = (g - gmax) - np.log(np.exp(g - gmax).sum(axis=-1, keepdims=True))
                    cache_p = np.exp(cache_logp)
                    cache_argp = cache_logp.argmax(axis=-1)
                    cache_pi = pi
                j = pos_map[pi][pos]
                q = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
                if not np.isfinite(q).all():
                    non_finite += 1
                log_q = log_softmax_1d(q)
                kl = float(max((cache_p[j] * (cache_logp[j] - log_q)).sum(), 0.0))
                t1 = bool(int(log_q.argmax()) == int(cache_argp[j]))
                kls_by_pi[pi].append(kl)
                t1s_by_pi[pi].append(t1)
                if total_rows % 400 == 0:
                    print(f"[{v}] rows={total_rows} elapsed={time.time()-t0:.0f}s", flush=True)
        finally:
            proc.stdout.close()
            rc = proc.wait()

    elapsed = time.time() - t0
    arrays = {}
    pm_kl, pm_t1 = [], []
    all_kl, all_t1 = [], []
    per_prompt_kl, per_prompt_top1 = {}, {}
    for i, lp in enumerate(lock):
        pname = lp["name"]
        ka = np.asarray(kls_by_pi[i], dtype=np.float64)
        ta = np.asarray(t1s_by_pi[i], dtype=bool)
        arrays[f"kl_g/{v}/{pname}"] = ka
        arrays[f"top1_g/{v}/{pname}"] = ta
        pm_kl.append(float(ka.mean()))
        pm_t1.append(float(ta.mean()))
        per_prompt_kl[pname] = float(ka.mean())
        per_prompt_top1[pname] = float(ta.mean())
        all_kl.append(ka)
        all_t1.append(ta)

    npz_p = out / f"{v}-final.npz"
    np.savez(npz_p, **arrays)
    pm_kl_a = np.asarray(pm_kl, dtype=np.float64)
    pm_t1_a = np.asarray(pm_t1, dtype=np.float64)
    all_kl_cat = np.concatenate(all_kl)
    all_t1_cat = np.concatenate(all_t1)

    paired = None
    if COMBO_NPZ.exists():
        cz = np.load(COMBO_NPZ)
        ck = {k.split("/")[-1]: float(cz[k].mean()) for k in cz.files if k.startswith("kl_g/")}
        ct = {k.split("/")[-1]: float(cz[k].mean()) for k in cz.files if k.startswith("top1_g/")}
        c_kl = np.array([ck[lp["name"]] for lp in lock], dtype=np.float64)
        c_t1 = np.array([ct[lp["name"]] for lp in lock], dtype=np.float64)
        dkl = c_kl - pm_kl_a
        dt1 = (c_t1 - pm_t1_a) * 100.0
        paired = {
            "combo_minus_model_kl": float(dkl.mean()),
            "combo_minus_model_kl_ci95": bootstrap_ci(dkl, 10000, 0),
            "combo_minus_model_top1_pp": float(dt1.mean()),
            "combo_minus_model_top1_pp_ci95": bootstrap_ci(dt1, 10000, 0),
        }

    git_sha = subprocess.check_output(["git", "-C", str(LLAMA_REPO), "rev-parse", "HEAD"], text=True).strip()
    receipt = {
        "variant": v,
        "role": args.role,
        "model": str(model),
        "harness_llama_cpp_commit_sha": git_sha,
        "harness_bin": str(bin_p),
        "harness_bin_sha256": sha_file(bin_p),
        "use_extra_bufts": False,
        "rc": rc,
        "elapsed_s": elapsed,
        "prompts_scored": len(lock),
        "positions_scored": int(len(all_kl_cat)),
        "non_finite_rows": non_finite,
        "macro_kl": float(pm_kl_a.mean()),
        "macro_kl_ci95_seed0_10k": bootstrap_ci(pm_kl_a, 10000, 0),
        "pooled_kl": float(all_kl_cat.mean()),
        "top1_macro": float(pm_t1_a.mean()),
        "top1_macro_ci95_seed0_10k": bootstrap_ci(pm_t1_a, 10000, 0),
        "top1_pooled": float(all_t1_cat.mean()),
        "paired_vs_pack_combo": paired,
        "per_prompt_kl": per_prompt_kl,
        "per_prompt_top1": per_prompt_top1,
        "model_shard_bytes": {p.name: p.stat().st_size for p in sorted(model.parent.glob("*.gguf"))},
        "final_npz_sha256": sha_file(npz_p),
    }
    (out / f"{v}-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[{v}] DONE rc={rc} pos={len(all_kl_cat)} non_finite={non_finite} "
          f"macro_kl={receipt['macro_kl']:.5f} CI95={[round(x,5) for x in receipt['macro_kl_ci95_seed0_10k']]} "
          f"top1={receipt['top1_macro']*100:.2f}% elapsed={elapsed:.1f}s", flush=True)
    return 0 if rc == 0 and len(all_kl_cat) == 2442 and non_finite == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
