#!/usr/bin/env python3
"""CPU-only validation of real DFlash2 Q4/Q8 weights and negative copies.

Usage: python3 test_pack.py BUILD_DIR SOURCE_DIR Q4_DIR Q8_DIR > report.json
The loader decodes every affine element against the pinned BF16 source; this independent
parser verifies the complete binary catalog, file digests, and physical size breakdown.
"""
import argparse
import ctypes
import hashlib
import json
import math
import mmap
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

HEADER = struct.Struct("<8sIIIIQQ64s24s")
RECORD = struct.Struct("<96sII3Q6Q")
ALIGN = 256
GROUP = 64
DIGEST = 32
SOURCE_SHA256 = b"50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"
DENSE_GLOBAL = {"fc.weight", "candidate_selector.hidden_projection.weight"}
DENSE_LAYER = {
    "attention_conv.kernel_projection.weight", "mlp_conv.kernel_projection.weight",
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
    "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
}


def align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def source_schema(source):
    path = source / "model.safetensors"
    with path.open("rb") as f:
        header_size, = struct.unpack("<Q", f.read(8))
        header = f.read(header_size)
    tensors = json.loads(header)
    assert tensors.pop("__metadata__") == {"format": "pt"}
    return tensors, header, path.stat().st_size


def inspect(path, bits, tensors, source_tensor_bytes):
    classes = {}
    counts = {"retained_bf16_tensors": 0, "affine_tensors": 0, "retained_bf16_bytes": 0,
              "codes_bytes": 0, "scale_bytes": 0, "bias_bytes": 0}
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        magic, version, width, count, group, start, file_bytes, pin, reserved = HEADER.unpack_from(data)
        assert (magic, version, width, count, group) == (b"DF2PACK\0", 1, bits, 81, GROUP)
        assert file_bytes == len(data) and pin == SOURCE_SHA256 and reserved == bytes(24)
        catalog_bytes = HEADER.size + count * RECORD.size
        assert start == align(catalog_bytes) and not any(data[catalog_bytes:start])
        cursor = start
        for i, (name, info) in enumerate(sorted(tensors.items())):
            loc = HEADER.size + i * RECORD.size
            raw_name, rank, width, *numbers = RECORD.unpack_from(data, loc)
            expected_name = name.encode()
            assert raw_name == expected_name.ljust(96, b"\0"), name
            shape, ranges = numbers[:3], numbers[3:]
            dims = info["shape"]
            assert info["dtype"] == "BF16" and rank == len(dims) and shape == dims + [0] * (3 - rank), name
            elements = math.prod(dims)
            layer = name.startswith("layers.")
            kind = name.split(".", 2)[2] if layer else name
            dense = kind in (DENSE_LAYER if layer else DENSE_GLOBAL)
            assert width == (bits if dense else 0), name
            coeff = dims[0] * (dims[1] // GROUP) * 2 if dense else 0
            if dense:
                assert dims[1] % GROUP == 0, name
                classes[kind] = classes.get(kind, 0) + elements
            q = elements * bits // 8 if dense else elements * 2
            expected = []
            for length in (q, coeff, coeff):
                if length:
                    offset = align(cursor)
                    assert not any(data[cursor:offset]), name
                    cursor = offset + length
                    expected.extend((offset, length))
                else:
                    expected.extend((0, 0))
            assert ranges == expected and cursor <= len(data) - DIGEST, name
            counts["affine_tensors" if dense else "retained_bf16_tensors"] += 1
            counts["codes_bytes" if dense else "retained_bf16_bytes"] += q
            counts["scale_bytes"] += coeff
            counts["bias_bytes"] += coeff
        assert cursor == len(data) - DIGEST
        with memoryview(data) as view:
            with view[:cursor] as body:
                digest = hashlib.sha256(body)
            assert digest.digest() == data[cursor:]
            footer = digest.hexdigest()
            digest.update(data[cursor:])
        assert counts["affine_tensors"] == 47 and counts["retained_bf16_tensors"] == 34
        assert sum(classes.values()) * 2 + counts["retained_bf16_bytes"] == source_tensor_bytes
        padding = cursor - catalog_bytes - sum(value for key, value in counts.items() if key.endswith("_bytes"))
        counts.update(file_bytes=file_bytes, catalog_bytes=catalog_bytes, padding_bytes=padding,
                      footer_bytes=DIGEST, sha256=digest.hexdigest(), footer_sha256=footer)
        return counts, classes, data[:start]


def run(*args):
    return subprocess.run(args, capture_output=True, text=True, check=False)


def reject(result, expected):
    assert result.returncode == 2 and expected in result.stderr, (result.returncode, result.stderr, expected)


def changed(prefix, fmt, at, *value):
    buf = bytearray(prefix)
    struct.pack_into(fmt, buf, at, *value)
    return buf


def sparse(path, data, size):
    with path.open("xb") as f:
        f.write(data)
        f.truncate(size)


def payload_clone(source, dest):
    # Copy-on-write on APFS, with a space-guarded ordinary copy on other filesystems.
    if ctypes.CDLL(None).clonefile(os.fsencode(source), os.fsencode(dest), 0):
        assert shutil.disk_usage(dest.parent).free >= (50 << 30) + source.stat().st_size
        shutil.copyfile(source, dest)
    dest.chmod(0o600)


def negative_tests(build, source, q4, q8, prefix, source_header, source_bytes):
    verifier = build / "test_pack"
    converter = build / "pack"
    nbytes = (q4 / "weights.bin").stat().st_size
    expect = {"unsupported_width": (q4, "6", "unsupported packed width"),
              "wrong_width_q4": (q4, "8", "packed width"), "wrong_width_q8": (q8, "4", "packed width")}
    for directory, width, reason in expect.values():
        reject(run(verifier, directory, width), reason)
    # First record is selector hidden (affine); second is predecessor codebook (BF16).
    a0, raw = HEADER.size, HEADER.size + RECORD.size
    scale_start, = struct.unpack_from("<Q", prefix, a0 + 144)
    mutations = {
        "bad_magic": (changed(prefix, "<8s", 0, b"DF3PACK\0"), "magic/version"),
        "bad_version": (changed(prefix, "<I", 8, 2), "magic/version"),
        "wrong_source_pin": (changed(prefix, "<c", 40, b"f"), "source sha256"),
        "catalog_count": (changed(prefix, "<I", 16, 80), "header geometry"),
        "group_width": (changed(prefix, "<I", 20, 32), "header geometry"),
        "catalog_padding": (changed(prefix, "<B", len(prefix) - 1, 1), "catalog padding"),
        "duplicate_identity": (changed(prefix, "<96s", raw, prefix[a0:a0 + 96]), "tensor identity"),
        "shape": (changed(prefix, "<Q", a0 + 112, 2112), "packed shape"),
        "rank": (changed(prefix, "<I", a0 + 96, 1), "packed shape"),
        "mixed_affine_width": (changed(prefix, "<I", a0 + 100, 8), "tensor width"),
        "quantized_codebook": (changed(prefix, "<I", raw + 100, 4), "tensor width"),
        "alias_q_and_scale": (changed(prefix, "<Q", a0 + 128, scale_start), "row/plane ranges"),
        "row_bytes": (changed(prefix, "<Q", a0 + 136, 1), "row/plane ranges"),
        "oob_bias": (changed(prefix, "<Q", a0 + 160, 2**64 - 16), "row/plane ranges"),
    }
    with tempfile.TemporaryDirectory(prefix=".df2-pack-test-", dir=source.parent) as directory:
        tmp = Path(directory)
        reject(run(converter, source, tmp, "4"), "exclusive output directory")
        for name, (header, reason) in mutations.items():
            d = tmp / name
            d.mkdir()
            sparse(d / "weights.bin", header, nbytes)
            reject(run(verifier, d, "4"), reason)
        d = tmp / "truncated"
        d.mkdir()
        sparse(d / "weights.bin", changed(prefix, "<Q", 32, nbytes - 48), nbytes - 48)
        reject(run(verifier, d, "4"), "row/plane ranges")
        d = tmp / "trailing"
        d.mkdir()
        sparse(d / "weights.bin", changed(prefix, "<Q", 32, nbytes + 1), nbytes + 1)
        reject(run(verifier, d, "4"), "payload length")
        for name, offset in (("codes_bit_flip", len(prefix) + 7), ("footer_bit_flip", nbytes - 1)):
            d = tmp / name
            d.mkdir()
            corrupted = d / "weights.bin"
            payload_clone(q4 / "weights.bin", corrupted)
            with corrupted.open("r+b") as f:
                f.seek(offset)
                original, = f.read(1)
                f.seek(offset)
                f.write(bytes([original ^ 1]))
            reject(run(verifier, d, "4"), "payload sha256 mismatch")
            corrupted.unlink()
        fake = tmp / "fake_source"
        fake.mkdir()
        fake_cfg = fake / "config.json"
        fakedst = tmp / "no_artifact"
        fake_cfg.write_bytes((source / "config.json").read_bytes()[:-1] + b" ")
        reject(run(converter, fake, fakedst, "4"), "config.json sha256")
        shutil.copyfile(source / "config.json", fake_cfg)
        fake_model = fake / "model.safetensors"
        # Correct schema, changed data: must fail the upstream pin before writing anything.
        safetensor_prefix = struct.pack("<Q", len(source_header)) + source_header
        sparse(fake_model, safetensor_prefix, source_bytes)
        reject(run(converter, fake, fakedst, "4"), "!= pinned")
        # Wrong schema with correct length: fail the structural check as well.
        with fake_model.open("r+b") as f:
            f.write(safetensor_prefix.replace(b'"fc.weight"', b'"fd.weight"'))
        reject(run(converter, fake, fakedst, "4"), "tensor missing: fc.weight")
        assert not fakedst.exists()
    return [*expect, *mutations, "truncated", "trailing", "codes_bit_flip", "footer_bit_flip",
            "exclusive_output", "source_config_pin", "source_weight_pin", "source_schema"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "source", "q4", "q8"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    source, q4, q8 = (p.resolve() for p in (args.source, args.q4, args.q8))
    tensors, source_header, source_bytes = source_schema(source)
    source_tensor_bytes = source_bytes - len(source_header) - 8
    report = {"source_file_bytes": source_bytes, "source_tensor_bytes": source_tensor_bytes,
              "source_sha256": SOURCE_SHA256.decode(), "packed": {}}
    for bits, path in ((4, q4), (8, q8)):
        sizes, classes, prefix = inspect(path / "weights.bin", bits, tensors, source_tensor_bytes)
        if bits == 4:
            q4_prefix = prefix
        p = run(args.build / "test_pack", path, str(bits), source)
        assert p.returncode == 0, p.stderr
        decode = json.loads(p.stdout)
        for k in ("file_bytes", "sha256", "retained_bf16_bytes", "retained_bf16_tensors"):
            assert sizes[k] == decode[k], (bits, k, sizes[k], decode[k])
        assert {k: v["elements"] for k, v in decode["classes"].items()} == classes
        report["packed"][str(bits)] = {**sizes, "decode": decode["classes"]}
    for name, q8_decode in report["packed"]["8"]["decode"].items():
        assert q8_decode["relative_l2"] < report["packed"]["4"]["decode"][name]["relative_l2"], name
    report["rejected_cases"] = negative_tests(args.build, source, q4, q8, q4_prefix, source_header, source_bytes)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
