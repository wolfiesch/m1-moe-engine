#!/usr/bin/env python3
"""Run test_real_logits against the golden oracle logit rows.

The expected argmax of every row is computed here, independently of the C
code: each BF16 value is widened to float32 and the first maximum is taken.
The payload slices are first checked against the per-case sha256 of the index.
Prints SKIP (exit 0) when the oracle payload is not present in this checkout.
"""
import array
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
LOGITS = os.path.normpath(os.path.join(HERE, "../../oracle/results/logits"))


def bf16_row_argmax(raw: bytes) -> int:
    n = len(raw) // 2
    wide = bytearray(4 * n)
    wide[2::4] = raw[0::2]  # little-endian bf16 -> high half of a float32
    wide[3::4] = raw[1::2]
    vals = array.array("f")
    vals.frombytes(bytes(wide))
    if sys.byteorder != "little":
        vals.byteswap()
    if any(math.isnan(v) for v in vals):
        raise SystemExit("NaN in oracle row")
    return vals.index(max(vals))  # list.index returns the first occurrence


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: run_real_logits.py PATH_TO_test_real_logits", file=sys.stderr)
        return 2
    binary = sys.argv[1]
    index_path = os.path.join(LOGITS, "index.json")
    payload_path = os.path.join(LOGITS, "payload.bin")
    if not (os.path.exists(index_path) and os.path.exists(payload_path)):
        print(f"SKIP test_real_logits: oracle payload not present under {os.path.relpath(LOGITS, HERE)}")
        return 0
    with open(index_path) as f:
        index = json.load(f)
    assert index["format"] == "q4-golden-logit-rows-v1", index["format"]
    with open(payload_path, "rb") as f:
        payload = f.read()
    lines = []
    for case in index["cases"]:
        assert case["dtype"] == "BF16"
        raw = payload[case["offset"]: case["offset"] + case["bytes"]]
        assert len(raw) == case["bytes"] == 2 * case["vocab"], case["name"]
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == case["sha256"], f"{case['name']}: payload digest mismatch"
        expected = bf16_row_argmax(raw)
        lines.append(f"{case['name']} {case['offset']} {case['bytes']} {case['vocab']} {expected}")
    print(f"oracle rows: {len(lines)}, digests verified, expected argmax: "
          + " ".join(l.split()[-1] for l in lines))
    with tempfile.TemporaryDirectory(prefix="draft-real-") as tmp:
        expected_path = os.path.join(tmp, "expected.txt")
        with open(expected_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        return subprocess.run([binary, payload_path, expected_path], check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
