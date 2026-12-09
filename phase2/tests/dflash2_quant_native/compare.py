#!/usr/bin/env python3
"""Native packed DFlash2 witness: compare the actual encoded weights, not BF16 draft IDs."""
import argparse
import hashlib
import json
import struct
import sys
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dflash2"))
from compare import FIXDIR, TIE, TOL_ACT, TOL_LOGIT, TOL_SEL, O, cmp, fixture_tensor, fload, open_pack

FIRST, ROWS, TAIL = O.WINDOW - 3, 15, 3
P = O.BLOCK - 1

# src/draft/dflash2_pack_format.h, private weights.bin v1. Parse bytes independently of the C loader.
HEADER = struct.Struct("<8sIIIIQQ64s24s")
RECORD = struct.Struct("<96sII3Q6Q")

TOL_FP32_AB = 2e-6  # default FP32 MMA head vs exact scalar head, normalized max |a-b|; the explicit tile keeps the original 1e-6
KL_MAX = 1e-6


def directional_kl(p_logits, q_logits):
    """max over rows of KL(softmax(p) || softmax(q)) in float64."""
    p = np.asarray(p_logits, dtype=np.float64)
    q = np.asarray(q_logits, dtype=np.float64)
    lp = p - p.max(axis=-1, keepdims=True)
    lp -= np.log(np.exp(lp).sum(axis=-1, keepdims=True))
    lq = q - q.max(axis=-1, keepdims=True)
    lq -= np.log(np.exp(lq).sum(axis=-1, keepdims=True))
    return float((np.exp(lp) * (lp - lq)).sum(axis=-1).max())


class PackedDraft(O.Draft):
    def __init__(self, path, bits):
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        magic, version, b, count, group, begin, end, _, _ = HEADER.unpack_from(self.mm)
        assert (magic, version, b, count, group, begin, end) == (b"DF2PACK\0", 1, bits, 81, 64, 14592, len(self.mm))
        self.records = {}
        for i in range(count):
            name, rank, b, *t = RECORD.unpack_from(self.mm, HEADER.size + i * RECORD.size)
            self.records[name.split(b"\0", 1)[0].decode("ascii")] = b, t[:rank], t[3:]
        assert len(self.records) == count

    def w(self, name, rows=None):
        bits, shape, spans = self.records[name]
        qo, qn, so, sn, bo, bn = spans
        sel = slice(None) if rows is None else rows
        if not bits:
            raw = np.frombuffer(self.mm, dtype="<u2", count=qn // 2, offset=qo).reshape(shape)
            return O.bf16_f64(raw[sel])
        n, k = shape
        q = np.frombuffer(self.mm, dtype="u1", count=qn, offset=qo).reshape(n, k * bits // 8)[sel]
        if bits == 4:
            weights = np.empty((len(q), k), dtype=np.float64)
            np.bitwise_and(q, 15, out=weights[:, ::2])
            np.right_shift(q, 4, out=weights[:, 1::2])
        else:
            assert bits == 8
            weights = q.astype(np.float64)
        groups = weights.reshape(len(q), k // 64, 64)
        for off, size, op in ((so, sn, np.multiply), (bo, bn, np.add)):
            coeff = np.frombuffer(self.mm, dtype="<f2", count=size // 2, offset=off).reshape(n, k // 64)
            op(groups, coeff[sel, :, None], out=groups)
        return weights


def prepare(work):
    work.mkdir(parents=True, exist_ok=True)
    index = json.loads((FIXDIR / "index.json").read_text())
    anchor = int(index["prompt"]["anchor_token"])
    # Real committed HC mixed attention-read taps, rebased so the short tile crosses the K/V ring boundary.
    with (work / "fixture.bin").open("wb") as f:
        f.write(struct.pack("<I", anchor))
        for k in range(O.NTAP):
            fixture_tensor(f"in.tap.{k}")[:ROWS].astype("<f4", copy=False).tofile(f)


def judge_result(report, mode, key, gpu, ref, tol):
    result = report[key] = cmp(gpu, ref)
    assert not result["nonfinite"] and result["norm_max"] <= tol, (mode, key, result, tol)


def verify(work, pack, raw, q4, q8):
    with (work / "fixture.bin").open("rb") as f:
        anchor, = struct.unpack("<I", f.read(4))
        taps = np.fromfile(f, dtype="<f4").reshape(O.NTAP, ROWS, O.H)
    feats = taps.transpose(1, 0, 2).reshape(ROWS, O.NTAP * O.H).astype(np.float64)
    embed, lm, pack_id = open_pack(pack)
    pos = np.arange(FIRST, FIRST + ROWS)
    emb = embed.dequant([anchor] + [O.MASK_TOKEN] * P)
    rep = {"target_pack": pack_id, "fixture_first": FIRST, "fixture_rows": ROWS, "modes": {}}
    shape = {"emb": (O.BLOCK, O.H), "layer_x": (O.NLAYER, O.BLOCK, O.H), "final": (O.BLOCK, O.H),
             "ring_k": (O.NLAYER, ROWS, O.NKV * O.HD), "ring_v": (O.NLAYER, ROWS, O.NKV * O.HD),
             "context_hidden": (TAIL, O.H), "logits": (P, O.VOCAB), "cand_ids": (P, O.TOPK),
             "cand_logits": (P, O.TOPK), "gate": (P, O.RANK), "scores": (P, O.TOPK, O.TOPK),
             "tokens": (P,), "walk": (16,)}
    ints = {"cand_ids", "tokens", "walk"}
    before = None

    # bf16-scalar/q4-scalar are the exact c7d controls (floatMMAHead NO), bf16/q4-fp32 the production default (unflagged FP32 MMA
    # head over 4...7 rows) on the BF16 and packed-Q4 drafts, bf16-head/q4/q8 the explicit pre-existing tile.
    for mode, bits, path in (("bf16-scalar", 0, raw / "model.safetensors"), ("bf16", 0, raw / "model.safetensors"),
                             ("bf16-head", 0, raw / "model.safetensors"),
                             ("q4-scalar", 4, q4 / "weights.bin"), ("q4-fp32", 4, q4 / "weights.bin"),
                             ("q4", 4, q4 / "weights.bin"), ("q8", 8, q8 / "weights.bin")):
        g = {k: fload(work / mode / (k + ".bin"), s, "<u4" if k in ints else "<f4") for k, s in shape.items()}
        ident = json.loads((work / mode / "payload.json").read_text())
        r = rep["modes"][mode] = {"payload": ident}

        judge = partial(judge_result, r, mode)

        if mode == "bf16-head":
            for key in ("emb", "context_hidden", "ring_k", "ring_v", "layer_x", "final", "gate"):
                np.testing.assert_array_equal(g[key].view("<u4"), before[key].view("<u4"), err_msg=f"BF16/head A/B: {key}")
            for key in ("cand_ids", "walk", "tokens"):
                np.testing.assert_array_equal(g[key], before[key], err_msg=f"BF16/head A/B: {key}")
            for key in ("logits", "cand_logits", "scores"):
                judge(key + "_ab", g[key], before[key], 1e-6)
            assert ident["sha256"] == rep["modes"]["bf16-scalar"]["payload"]["sha256"]
            assert ident["bytes"] == path.stat().st_size
        else:
            with path.open("rb") as f:
                assert ident["sha256"] == hashlib.file_digest(f, "sha256").hexdigest(), path
            assert ident["bytes"] == path.stat().st_size
            d = PackedDraft(path, bits) if bits else O.Draft(raw)
            print(f"{mode}: dequantized context + 5 block layers", flush=True)
            trace = []
            ref = d.block(feats, emb, FIRST + ROWS, "specforge", pos, trace)
            judge("embedding", g["emb"], emb, 1e-6)
            judge("context_hidden", g["context_hidden"], trace[-1]["ctx"][-TAIL:], TOL_ACT)
            for i in range(O.NLAYER):
                judge(f"ring_k_{i}", g["ring_k"][i], trace[i]["k_ctx"].reshape(ROWS, -1), TOL_ACT)
                judge(f"ring_v_{i}", g["ring_v"][i], trace[i]["v_ctx"].reshape(ROWS, -1), TOL_ACT)
                judge(f"layer_{i}", g["layer_x"][i], trace[i]["x_out"], TOL_ACT)
            judge("final", g["final"], ref, TOL_ACT)

        # Sample every selected candidate and deterministic additional real vocab rows. Separately
        # scan ALL GPU logits for top-k and use the actual codebooks for the CPU lattice.
        h = g["final"][1:].astype(np.float64)
        probe_ids = np.unique(np.r_[g["cand_ids"].ravel(), [anchor, O.MASK_TOKEN], np.linspace(0, O.VOCAB - 1, 65, dtype=int)])
        judge("head_probe", g["logits"][:, probe_ids], h @ lm.dequant(probe_ids).T, TOL_LOGIT)
        if mode != "bf16-head":
            sel = d.select(h, g["logits"], anchor)
            np.testing.assert_array_equal(g["cand_ids"], sel["ids"], err_msg=mode + " top-16")
            np.testing.assert_array_equal(g["cand_logits"], sel["vals"], err_msg=mode + " candidate logits gather")
            judge("selector_projection", g["gate"], sel["hid"], TOL_SEL)
            judge("selector_anchor_scores", g["scores"][0, 0], sel["lattice"][0, 0], TOL_SEL)
            judge("selector_proposal_scores", g["scores"][1:], sel["lattice"][1:], TOL_SEL)
            assert not np.any(g["scores"][0, 1:]), (mode, "unused anchor predecessor scores")
            prev = 0
            for j, c in enumerate(g["walk"][:P]):
                assert c == np.argmax(g["scores"][j, prev]), (mode, "walk", j)
                expected = sel["lattice"][j, prev]
                # Independently enforce the CPU winner except at a near tie.
                assert expected.max() - expected[c] < TIE, (mode, "CPU selector", j)
                assert g["tokens"][j] == g["walk"][8 + j] == g["cand_ids"][j, c], (mode, "walk id", j)
                prev = c
        if mode in ("bf16", "q4-fp32"):
            # Only the head differs from the scalar control: everything upstream is bit-identical, the top-16 ids and walk are
            # exact, and the logits stay within accumulation-order noise (normalized max, plus directional KL both ways).
            for key in ("emb", "context_hidden", "ring_k", "ring_v", "layer_x", "final", "gate"):
                np.testing.assert_array_equal(g[key].view("<u4"), before[key].view("<u4"), err_msg=f"FP32/scalar A/B: {key}")
            for key in ("cand_ids", "walk", "tokens"):
                np.testing.assert_array_equal(g[key], before[key], err_msg=f"FP32/scalar A/B: {key}")
            for key in ("logits", "cand_logits", "scores"):
                judge(key + "_ab", g[key], before[key], TOL_FP32_AB)
            r["logits_kl_max"] = max(directional_kl(g["logits"], before["logits"]), directional_kl(before["logits"], g["logits"]))
            assert r["logits_kl_max"] <= KL_MAX, (mode, "directional KL vs scalar", r["logits_kl_max"])
            assert ident["sha256"] == rep["modes"]["bf16-scalar" if bits == 0 else "q4-scalar"]["payload"]["sha256"]
        if mode in ("bf16-scalar", "q4-scalar"):
            before = g
        elif mode in ("bf16-head", "q4-fp32"):
            before = None
        print(f"{mode}: payload identity, head, taps, ring, layers and selector passed", flush=True)
    (work / "report.json").write_text(json.dumps(rep, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare").add_argument("work", type=Path)
    v = sub.add_parser("verify")
    for name in ("work", "target_pack", "raw", "q4", "q8"):
        v.add_argument(name, type=Path)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.work)
    else:
        verify(a.work, a.target_pack, a.raw, a.q4, a.q8)


if __name__ == "__main__":
    main()
