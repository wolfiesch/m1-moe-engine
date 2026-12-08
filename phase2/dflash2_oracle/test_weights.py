#!/usr/bin/env python3
"""Checks dflash2_weights.m against an independent Python parse of the real checkpoint and
rejects mutated headers/configs. CPU only; reads headers plus 8 bytes per tensor of the real file;
negative cases use a sparse same-size file, so nothing large is copied.

  ./build.sh && python3 test_weights.py [model_dir] [--sha256]
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("DFLASH2_TEST_BIN", "/tmp/dflash2_oracle_build/test_weights")
FILE_BYTES = 790326352


def run(d, *extra):
    p = subprocess.run([BIN, d, *extra], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        raw = f.read(n)
    return n, raw, json.loads(raw)


def positive(model_dir, extra):
    rc, out, err = run(model_dir, *extra)
    assert rc == 0, (rc, err)
    n, _, hdr = read_header(os.path.join(model_dir, "model.safetensors"))
    tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
    lines = [l.split() for l in out.strip().splitlines()]
    assert len(lines) == 81 == len(tensors)
    order = sorted(tensors, key=lambda k: tensors[k]["data_offsets"][0])
    with open(os.path.join(model_dir, "model.safetensors"), "rb") as f:
        for got, name in zip(lines, order):
            t = tensors[name]
            b, e = t["data_offsets"]
            rank = len(t["shape"])
            exp_off = 8 + n + b
            assert got[0] == name, (got[0], name)
            assert int(got[1]) == exp_off and int(got[2]) == e - b, name
            assert int(got[3]) == rank and [int(x) for x in got[4 : 4 + rank]] == t["shape"], name
            assert t["dtype"] == "BF16"
            f.seek(exp_off)
            raw = f.read(8)
            words = struct.unpack("<4H", raw)
            assert got[4 + rank] == "".join(f"{w:04x}" for w in words), name
            assert exp_off % 16 == 0
    return len(lines)


def sparse_copy(model_dir, tmp, mutate_header=None, mutate_config=None, size=FILE_BYTES):
    d = tempfile.mkdtemp(dir=tmp)
    n, raw, _ = read_header(os.path.join(model_dir, "model.safetensors"))
    if mutate_header:
        new = mutate_header(raw.decode()).encode()
        assert len(new) == len(raw), "mutation must keep the header length"
        raw = new
    with open(os.path.join(d, "model.safetensors"), "wb") as f:
        f.truncate(size)
        f.write(struct.pack("<Q", n) + raw)
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    if mutate_config:
        mutate_config(cfg)
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
    return d


def expect_reject(d, needle):
    rc, _, err = run(d)
    assert rc == 2 and needle in err, (rc, err, needle)


def negatives(model_dir):
    tmp = tempfile.mkdtemp()
    try:
        # control: an unmutated sparse copy parses (header/config only; tensor bytes are zero)
        rc, _, err = run(sparse_copy(model_dir, tmp))
        assert rc == 0, err
        expect_reject(sparse_copy(model_dir, tmp, size=FILE_BYTES - 16), "pinned file is")
        expect_reject(sparse_copy(model_dir, tmp, lambda h: h.replace('"BF16"', '"F16 "', 1)), "dtype")
        expect_reject(
            sparse_copy(model_dir, tmp, lambda h: h.replace("[2048,10240]", "[2048,10241]", 1)), "shape"
        )
        expect_reject(
            sparse_copy(model_dir, tmp, lambda h: h.replace('"fc.weight"', '"fd.weight"', 1)),
            "tensor missing: fc.weight",
        )
        # shift one tensor's end offset by 16 bytes (still a plausible digit string)
        def bump(h):
            j = json.loads(h)
            b, e = j["norm.weight"]["data_offsets"]
            assert str(e)[-1] != "9"
            return h.replace(f"[{b},{e}]", f"[{b},{e + 1}]", 1)

        expect_reject(sparse_copy(model_dir, tmp, bump), "data_offsets size")
        def swap(h):  # swap two equal-sized tensors' offsets -> offsets disagree with gap-free order
            j = json.loads(h)
            a, c = j["hidden_norm.weight"]["data_offsets"], j["norm.weight"]["data_offsets"]
            assert a[1] - a[0] == c[1] - c[0]
            h = h.replace(f"[{a[0]},{a[1]}]", "[X]", 1).replace(f"[{c[0]},{c[1]}]", f"[{a[0]},{a[1]}]", 1)
            return h.replace("[X]", f"[{c[0]},{c[1]}]", 1)

        # swapped equal-size slots stay gap-free, so this must still PASS the layout check; the
        # provider is name-addressed, so the swap is a legal permutation of equal-size tensors.
        rc, _, err = run(sparse_copy(model_dir, tmp, swap))
        assert rc == 0, err
        expect_reject(sparse_copy(model_dir, tmp, mutate_config=lambda c: c.update(is_causal=False)), "is_causal")
        expect_reject(
            sparse_copy(model_dir, tmp, mutate_config=lambda c: c["dflash_config"].update(target_layer_ids=[19, 23, 27, 31, 36])),
            "target_layer_ids",
        )
        expect_reject(sparse_copy(model_dir, tmp, mutate_config=lambda c: c.update(sliding_window=4096)), "sliding_window")
        expect_reject(
            sparse_copy(model_dir, tmp, mutate_config=lambda c: c["dflash_config"].update(mask_token_id=248070)),
            "mask_token_id",
        )
        shutil.rmtree(os.path.join(tmp, "nonexistent"), ignore_errors=True)
        expect_reject(os.path.join(tmp, "nonexistent"), "cannot open")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    model_dir = os.path.expanduser(args[0] if args else "~/m1moe/models/dflash2-162f0a55")
    extra = [a for a in sys.argv[1:] if a.startswith("--")]
    n = positive(model_dir, extra)
    negatives(model_dir)
    print(f"ok: {n} tensors match the independent parse; 11 mutated cases handled")
