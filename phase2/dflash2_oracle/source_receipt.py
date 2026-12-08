#!/usr/bin/env python3
"""Write phase2/results/dflash2-source.json: provenance receipt of the local DFlash2 draft checkpoint.

    uv run --no-project --with numpy python phase2/dflash2_oracle/source_receipt.py [checkpoint_dir]

Everything is recomputed from the local files (no network): file sizes / sha256, the safetensors header and every tensor slice
digest, the git blob ids of the small text files against the hub ``x-linked-etag`` recorded in the saved response headers
(``*.hdr``), and the repo commit from ``x-repo-commit``.  The checkpoint is downloaded and kept LOCAL (``~/m1moe/models``);
nothing here redistributes it.  Upstream pins (SpecForge, gufo PR) are facts recorded at fetch time; their blob ids were
verified against the fetched copies with ``git hash-object`` semantics.
"""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DIR = Path("~/m1moe/models/dflash2-162f0a55").expanduser()
OUT = REPO / "phase2" / "results" / "dflash2-source.json"

HF_REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"
HF_REVISION = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"

SPECFORGE = {
    "repo": "sgl-project/SpecForge", "tree": "9d585d675ad21c83adb2a33b15d74dc0aba17d85",
    "role": "primary semantics: draft layers, masks, rope, conv, candidate selector, objective",
    "blobs": {
        "docs/sections/concepts/DFlash2.md": "12d36853f74dc285b74c408574707ef7445133fe",
        "specforge/algorithms/objectives/protocols/dflash2.py": "4553270da627278c9aadf03151baef228b02446d",
        "specforge/checkpoint/formats/sglang/converters.py": "695eba1fdccd1982ef21dfe7934b1405f729ed11",
        "specforge/config/draft/architecture/block.py": "d46724da8413623451ac42a4773ce3da38a53902",
        "specforge/config/draft/architecture/dflash2.py": "6bccecbc291f5b7e7498227350e435b550044b58",
        "specforge/modeling/draft/backbone.py": "a0b75eb0a5260f6ef4261fe272085e486aa926ed",
        "specforge/modeling/draft/bindings.py": "56f8cd8b85c87e14b009fab2971a662d51bd798b",
        "specforge/modeling/draft/heads/candidate_selector.py": "adcf3534d8084747e6c81d6135a680ee2a179df0",
        "specforge/modeling/draft/layers/attention/backends/eager.py": "24a156a46977096c3acdd88c98f1bc91051a82f2",
        "specforge/modeling/draft/layers/attention/gqa.py": "27d17a9914a0e7ee5387907083080b9b8130e134",
        "specforge/modeling/draft/layers/attention/masks.py": "9697aea0b3154ef890f61e98c2a5fd4da66b6e0b",
        "specforge/modeling/draft/layers/conv/grouped_causal.py": "5085b5843a2c79b5b73fc7ed064be455e2ebf33d",
        "specforge/modeling/draft/layers/decoder.py": "b005d62766c69064e05e7507c97f2ba00b8b1df1",
        "specforge/modeling/draft/layers/inputs.py": "07747f7277c57ef74368209e9bd53365c84124f2",
        "specforge/modeling/draft/layers/norm/rms.py": "127caee4d20f81b51e2d3d1b0cd940a986801226",
        "specforge/modeling/draft/layers/residual/standard.py": "4ab6fc8d959de501fbc0b8df2304664d79d645b4",
        "specforge/modeling/draft/layers/rope/apply.py": "02e3ec7876fc21b2572830e78c9e1e873060a5c8",
        "specforge/modeling/draft/layers/rope/base.py": "176fb5ca741fcf1b5fdc1095f90da453c62e4c6b",
        "specforge/modeling/draft/layers/rope/default.py": "1252c3370bb32c6540d8d71fd871921942b54499",
        "specforge/modeling/draft/models/assembly.py": "aa23902d5c4aef0f57607b5ca7bcb8246dd2dd04",
        "specforge/modeling/draft/models/context.py": "7517bbe512532a351ef81f166ad18dcfc58faa52",
        "specforge/modeling/draft/models/dflash2.py": "ec0fd53ea9e4742034ddb4d077eda8377cf760de"}}
GUFO = {
    "repo": "gufo-org/gufo", "pull": 1660, "head": "962cfde6f307a9651b7aecf1beb4a72bfcf18d33",
    "role": "second implementation, used for the tap convention (target layer id + 1) and engine-side window; NOT the mask authority: "
            "it applies one lower bound anchor-2047 to all block rows where SpecForge is per query row",
    "blobs": {
        "docs/internal/models/qwen4-35b-a3b/README.md": "2d2bcaad32568c5d13cf81d7173439861bf53421",
        "src/families/qwen/qwen4exp_engine/dflash2.cpp": "ed37d5d7e7dfe237fb79996d01766443b1dda02c",
        "src/families/qwen/qwen4exp_engine/dflash2.hpp": "c7013d22b9aa14bd26fefd5ca6ab0e580dc648a8",
        "src/families/qwen/qwen4exp_engine/dflash2_checkpoint.cpp": "612d97cb334f4158fa103404cdee64a77e123355",
        "src/families/qwen/qwen4exp_engine/dflash2_checkpoint.hpp": "b668c20cb1fcee585271204e710807472f191693",
        "tools/models/qwen4_35b_a3b/convert_dflash2.py": "d1d2741776b7b2523ebe1687fbaf1128f11c1f89"}}


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def git_blob_sha1(b):
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def headers(path):
    """Saved ``curl -D`` dump: lowercase header name -> value (quotes stripped; last occurrence wins)."""
    out = {}
    for ln in path.read_text(errors="replace").splitlines():
        if ":" in ln and not ln.startswith("HTTP/"):
            k, v = ln.split(":", 1)
            out[k.strip().lower()] = v.strip().strip('"')
    return out


def main():
    d = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else DEFAULT_DIR
    files = {}
    for name in ("model.safetensors", "config.json", "LICENSE", "README.md"):
        p = d / name
        b = p.read_bytes()
        h = headers(d / ("model.hdr" if name == "model.safetensors" else name + ".hdr"))
        assert h["x-repo-commit"] == HF_REVISION, (name, h["x-repo-commit"])
        rec = {"bytes": len(b), "sha256": sha256(b), "hub_x_repo_commit": h["x-repo-commit"]}
        etag = h.get("x-linked-etag")
        if name == "model.safetensors":
            assert etag == rec["sha256"] and int(h["x-linked-size"]) == len(b), "LFS sha256 / size != hub x-linked-etag/size"
            rec["hub_lfs_sha256_matches"] = True
        else:
            assert etag == git_blob_sha1(b), f"{name}: git blob id != hub etag"
            rec["git_blob_sha1"] = etag
            rec["hub_git_blob_matches"] = True
        files[name] = rec

    raw = (d / "model.safetensors").read_bytes()
    n = int.from_bytes(raw[:8], "little")
    hdr = json.loads(raw[8:8 + n])
    meta = hdr.pop("__metadata__", None)
    base = 8 + n
    tensors = []
    for name, m in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        a, b = m["data_offsets"]
        tensors.append({"name": name, "dtype": m["dtype"], "shape": m["shape"], "offset": base + a, "bytes": b - a,
                        "sha256": sha256(raw[base + a:base + b])})
    assert tensors[-1]["offset"] + tensors[-1]["bytes"] == len(raw), "tensors do not tile the file"
    files["model.safetensors"].update({"header_bytes": n, "header_sha256": sha256(raw[8:8 + n]), "data_offset": base,
                                       "tensors": len(tensors), "metadata": meta})
    cfg = json.loads((d / "config.json").read_text())
    readme = (d / "README.md").read_text()
    lic = re.search(r"^license:\s*(\S+)", readme, re.MULTILINE).group(1)
    receipt = {
        "format": "m1moe-dflash2-source", "version": 1,
        "source": {"repo": HF_REPO, "revision": HF_REVISION, "base_model": "Qwen/Qwen4-35B-A3B", "base_model_relation": "adapter",
                   "access": "hub file downloads of the pinned revision; revision verified from x-repo-commit of every saved response, "
                             "LFS sha256 / git blob ids verified against x-linked-etag"},
        "license": {"readme_front_matter": lic, "license_file": "Apache License 2.0 (LICENSE, sha256 below)",
                    "handling": "checkpoint stays LOCAL under ~/m1moe/models; not copied into the repo, fixtures or any artifact"},
        "checkpoint": files,
        "config": cfg,
        "claims_not_adopted": "the README's acceptance-length / speed figures belong to its own GB300 NVFP4 SGLang setup; nothing in this "
                              "repo measures or asserts them for this engine",
        "upstream": {"specforge": SPECFORGE, "gufo": GUFO},
        "tensors": tensors,
        "dest": {"path": "~/m1moe/models/dflash2-162f0a55", "layout": f"safetensors as published; tensor offsets here are absolute file offsets (header offsets + {base})"},
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": "phase2/dflash2_oracle/source_receipt.py", "script_sha256": sha256(Path(__file__).read_bytes())}
    OUT.write_text(json.dumps(receipt, indent=1) + "\n")
    print(f"{OUT.relative_to(REPO)}: {len(tensors)} tensors, model.safetensors sha256 {files['model.safetensors']['sha256']}")


if __name__ == "__main__":
    main()
