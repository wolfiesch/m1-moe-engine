#!/usr/bin/env python3
"""The host packer (src/draft/mtp_weights.c) must reproduce phase1/pack/quant.py bit for bit.

Runs the C driver on the real MTP safetensors and recomputes crc32(q | scale | bias) of the same
matrices with quant.quantize_affine/pack_bits (numpy). Prints SKIP (exit 0) when the model dir,
numpy, or the driver is absent. Usage: test_mtp_quant.py <driver> [<mtp dir>]
"""
import json
import os
import struct
import subprocess
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "../../../phase1/pack")))
DEFAULT_DIR = os.path.expanduser("~/m1moe/models/mtp-e45bb952")


def main() -> int:
    driver = sys.argv[1]
    mtp_dir = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_DIR
    path = os.path.join(mtp_dir, "mtp.safetensors")
    if not os.path.exists(path):
        print("SKIP test_mtp_quant: no", path)
        return 0
    try:
        import numpy as np
        import quant
    except ImportError as e:
        print("SKIP test_mtp_quant: cannot import", e.name, "(use `uv run --no-project --with numpy`)")
        return 0
    out = subprocess.run([driver, mtp_dir], capture_output=True, text=True)
    sys.stderr.write(out.stderr)
    if out.returncode:
        print("FAIL: driver exit", out.returncode)
        return 1
    got = {}
    for ln in out.stdout.splitlines():
        name, crc, bits = ln.split()
        got[name] = (int(crc, 16), int(bits))
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    base = 8 + n

    def tensor(name):
        d = header[name]
        a, b = d["data_offsets"]
        return np.frombuffer(mm[base + a: base + b], dtype=np.uint16).reshape(d["shape"])

    def crc_pack(w16, bits):
        w = quant.bf16_to_f32(w16)
        q, s, b = quant.quantize_affine(w, bits)
        p = quant.pack_bits(q, bits)
        c = zlib.crc32(np.ascontiguousarray(p).tobytes())
        c = zlib.crc32(np.ascontiguousarray(s).tobytes(), c)
        return zlib.crc32(np.ascontiguousarray(b).tobytes(), c)

    failures = 0
    checked = 0
    for name, (crc, bits) in got.items():
        if name.startswith("expert."):
            _, e, kind = name.split(".")
            e = int(e)
            if kind == "gate_up":
                gu = tensor("mtp.layers.0.mlp.experts.gate_up_proj")[e]
                w = np.empty_like(gu)
                w[0::2] = gu[:512]
                w[1::2] = gu[512:]
            else:
                w = tensor("mtp.layers.0.mlp.experts.down_proj")[e]
        else:
            w = tensor(name)
        want = quant.classify(name)
        if not name.startswith("expert."):
            assert want is not None, name
            assert quant.DEFAULT_CLASS_BITS[want] == bits, (name, want, bits)
        else:
            assert bits == quant.EXPERT_BITS
        ref = crc_pack(w, bits)
        checked += 1
        if ref != crc:
            failures += 1
            print(f"FAIL {name}: C {crc:08x} python {ref:08x}")
    print(f"test_mtp_quant: {checked} matrices, {failures} mismatches")
    return 1 if failures or not checked else 0


sys.exit(main())
