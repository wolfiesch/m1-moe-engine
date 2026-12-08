"""Shared helpers for the m1moe tokenizer/chat/golden tests.

The C binary is built by run.sh (or `make`) into build/m1moe. Oracles are the pinned Python references in the repo
(phase1.reference.tokenizer.Qwen4Tokenizer over tiktoken, and Qwen4ChatEncoder from encoding_qwen4.py); nothing here
reads a locked token id to produce a C input."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BIN = Path(os.environ.get("M1MOE", HERE / "build" / "m1moe"))
sys.path.insert(0, str(ROOT))

TOK_DIR = ROOT / "phase2/fixtures/common/tokenizer"
LOGITS_DIR = ROOT / "phase2/oracle/results/logits"
LOCK = ROOT / "phase1/reference/prompts_v1.lock.json"
PROMPT_INPUTS = HERE / "data/prompts_in.json"

_py_tok = None
_encoder_mod = None


def py_tok():
    global _py_tok
    if _py_tok is None:
        from phase1.reference.tokenizer import Qwen4Tokenizer
        _py_tok = Qwen4Tokenizer(str(TOK_DIR))
    return _py_tok


def encoder_module():
    global _encoder_mod
    if _encoder_mod is None:
        spec = importlib.util.spec_from_file_location("encoding_qwen4", TOK_DIR / "encoding_qwen4.py")
        _encoder_mod = importlib.util.module_from_spec(spec)
        sys.modules["encoding_qwen4"] = _encoder_mod
        spec.loader.exec_module(_encoder_mod)
    return _encoder_mod


def py_encoder():
    return encoder_module().Qwen4ChatEncoder(py_tok())


def run(args, stdin=None, check=False, cwd=ROOT):
    """Run the binary; returns CompletedProcess (text mode, utf-8, surrogates kept out of argv)."""
    p = subprocess.run([str(BIN), *map(str, args)], input=stdin, capture_output=True, cwd=cwd)
    out = p.stdout.decode("utf-8", errors="surrogateescape")
    err = p.stderr.decode("utf-8", errors="replace")
    if check and p.returncode != 0:
        raise RuntimeError(f"m1moe {' '.join(map(str, args))} -> {p.returncode}: {err}")
    return p.returncode, out, err


def batch(cmd, requests):
    """JSONL round trip: list of dict -> list of dict (one reply per request)."""
    data = "".join(json.dumps(r) + "\n" for r in requests).encode("utf-8")
    p = subprocess.run([str(BIN), cmd], input=data, capture_output=True, cwd=ROOT)
    if p.returncode != 0:
        raise RuntimeError(f"m1moe {cmd} -> {p.returncode}: {p.stderr.decode(errors='replace')}")
    lines = p.stdout.decode("utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if len(lines) != len(requests):
        raise RuntimeError(f"{cmd}: {len(requests)} requests but {len(lines)} reply lines")
    return [json.loads(l) for l in lines]


# ---- logit-row helpers (q4-golden-logit-rows-v1) ---------------------------------------------------------------
import hashlib


def load_golden():
    """Return (index dict, payload bytes, {name: float32 ndarray}) of the BF16 golden rows."""
    import numpy as np
    idx = json.loads((LOGITS_DIR / "index.json").read_text())
    payload = (LOGITS_DIR / "payload.bin").read_bytes()
    rows = {}
    for c in idx["cases"]:
        assert c["dtype"] == "BF16"
        raw = np.frombuffer(payload, dtype="<u2", count=c["vocab"], offset=c["offset"]).astype(np.uint32) << 16
        rows[c["name"]] = raw.view(np.float32).copy()
    return idx, payload, rows


def write_rows(dirpath, golden_idx, rows, names=None, pack_id=None, provenance=True, drop_sha=False):
    """Write F32 rows (dict name -> ndarray) in q4-golden-logit-rows-v1 form for the given case names."""
    import numpy as np
    d = Path(dirpath)
    d.mkdir(parents=True, exist_ok=True)
    cases, blob, off = [], bytearray(), 0
    for c in golden_idx["cases"]:
        if names is not None and c["name"] not in names:
            continue
        r = np.ascontiguousarray(rows[c["name"]], dtype="<f4")
        b = r.tobytes()
        nc = {k: c[k] for k in ("name", "eval_position", "prefix_token_count", "vocab")}
        nc.update(dtype="F32", offset=off, bytes=len(b))
        if not drop_sha:
            nc["sha256"] = hashlib.sha256(b).hexdigest()
        cases.append(nc)
        blob += b
        off += len(b)
    idx = {"format": "q4-golden-logit-rows-v1", "pack_id": pack_id or "synthetic-test-candidate", "cases": cases}
    if provenance:
        idx["provenance"] = {"prompt_lock_sha256": golden_idx["provenance"]["prompt_lock_sha256"]}
    (d / "index.json").write_text(json.dumps(idx))
    (d / "payload.bin").write_bytes(bytes(blob))
    return idx
