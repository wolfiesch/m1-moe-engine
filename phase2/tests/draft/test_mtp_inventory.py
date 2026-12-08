#!/usr/bin/env python3
"""Pin the MTP tensor inventory the pack omits, against the real tensor table.

Source of truth: phase1/pack/tests/data/real_tensors.json.gz (HF name -> [dtype, shape])
and the pack's own class rules (phase1/pack/quant.py). Prints the packed-size estimate
under the provisional default plan; asserts only facts that follow from the table.
"""
import gzip
import hashlib
import importlib.util
import json
import math
import os
import sys
import types

sys.dont_write_bytecode = True  # never write __pycache__ into phase1/pack from this test

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../../.."))


def load_quant():
    """Load the pack's class rules by path; quant.py needs numpy only for its array kernels."""
    try:
        import numpy  # noqa: F401
    except ImportError:
        sys.modules["numpy"] = types.ModuleType("numpy")
    spec = importlib.util.spec_from_file_location("pack_quant", os.path.join(ROOT, "phase1/pack/quant.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


quant = load_quant()

TABLE = os.path.join(ROOT, "phase1/pack/tests/data/real_tensors.json.gz")
GROUP = quant.GROUP


def packed_bytes(params: int, bits: int) -> int:
    # q plane + f16 scale + f16 bias per group of 64 (FORMAT.md section 6)
    return params * bits // 8 + (params // GROUP) * 4


def main() -> int:
    if not os.path.exists(TABLE):
        print("SKIP test_mtp_inventory: real tensor table not present")
        return 0
    with gzip.open(TABLE) as f:
        table = json.load(f)
    names = sorted(k for k in table if k.startswith("mtp."))
    assert len(names) == 31, len(names)
    assert hashlib.sha256("\n".join(names).encode()).hexdigest() == (
        "9321ec639147866d62656c67810e1f147c9dfe2a5ffee6578d5e7f3433376b56")
    assert {table[n][0] for n in names} == {"BF16"}
    bf16 = sum(math.prod(table[n][1]) * 2 for n in names)
    assert bf16 == 1_717_249_536, bf16

    experts = {n for n in names if ".mlp.experts." in n}
    assert experts == {"mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj"}
    assert table["mtp.layers.0.mlp.experts.gate_up_proj"][1] == [256, 1024, 2048]
    assert table["mtp.layers.0.mlp.experts.down_proj"][1] == [256, 2048, 512]

    # exactly one transformer layer, and it is full attention with an indexer (no DeltaNet)
    assert {n.split(".")[2] for n in names if n.startswith("mtp.layers.")} == {"0"}
    assert not any("linear_attn" in n for n in names)
    assert "mtp.layers.0.self_attn.indexer.index_qk_proj.weight" in names

    # the shared embedding and head are NOT part of the MTP group
    assert not any("embed_tokens" in n or "lm_head" in n for n in names)

    groups = {"experts (4b)": 0, "other quantised": 0, "verbatim BF16": 0}
    by_class: dict[str, int] = {}
    for n in names:
        params = math.prod(table[n][1])
        if n in experts:
            groups["experts (4b)"] += packed_bytes(params, quant.EXPERT_BITS)
            continue
        cls = quant.classify(n)
        if cls is None or table[n][1][-1] % GROUP:
            groups["verbatim BF16"] += params * 2
            continue
        by_class[cls] = by_class.get(cls, 0) + params
        groups["other quantised"] += packed_bytes(params, quant.DEFAULT_CLASS_BITS[cls])
    # FORMAT.md: experts/mtp_00.bin is 453,001,216 B like every layer file = 16 KiB header page + payload
    assert groups["experts (4b)"] + 16384 == 453_001_216, groups["experts (4b)"]

    total = sum(groups.values())
    print(f"mtp tensors: {len(names)}, BF16 source bytes: {bf16:,}")
    for k, v in groups.items():
        print(f"  packed {k}: {v:,} B")
    for k, v in sorted(by_class.items()):
        print(f"    class {k}: {v:,} params @ {quant.DEFAULT_CLASS_BITS[k]}b")
    print(f"  packed total (default plan, estimate): {total:,} B = {total / 2**30:.3f} GiB")
    print("test_mtp_inventory: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
