#!/usr/bin/env python3
"""Build / verify the DFlash2 real-model oracle fixture ``phase2/fixtures/dflash2/`` (CPU only, no Metal, no GPU).

    uv run --no-project --with numpy python phase2/dflash2_oracle/build_fixture.py build  [--prompt chat_sky] [--ctx 40]
    uv run --no-project --with numpy python phase2/dflash2_oracle/build_fixture.py verify

``build`` reads ONLY bounded byte ranges: (a) ``nice -n 19 ionice -c 3`` over SSH, via phase2/slice_fixtures.Remote, of the Phase 1
golden files (a few MB of BF16 rows) -- never hashes a remote file, writes nothing remotely; (b) HTTP Range reads, straight from
this workstation to the pinned Qwen/Qwen4-35B-A3B revision, of a handful of BF16 source tensors (the five tap HC weights, the final
mixer and one embedding row, ~50 MB; the Phase 1 scratch copy of the source shards no longer exists), used only as the BF16
reference of the packed-error separation.  Packed target data (Q4 embedding / lm_head, Q8 hyper connection weights) is read from
the LOCAL pack ``~/m1moe/models/<pack_id>/resident.bin`` whose sha256 is checked against the Phase 1 manifest.  The draft weights
are the local checkpoint ``~/m1moe/models/dflash2-162f0a55/`` (receipt: phase2/results/dflash2-source.json).

What the fixture is (and is not)
  * inputs  : real goldens of the BF16 target model (hidden states of layers 19/23/27/31/35 and token embeddings) plus the packed
              (Q4/Q8) target tensors the engine will read; the anchor token is TEACHER-FORCED from the prompt text (the token the
              prompt has at position ctx), not a sampled/accepted token; the golden greedy token at ctx-1 is recorded for reference.
  * outputs : ``out.*`` are produced by the independent float64 numpy oracle (phase2/dflash2_oracle/oracle.py) on those inputs.
              They are ideal-arithmetic values, NOT a measured run of the reference serving stack (none exists for this draft here),
              so they are labelled role=oracle_f64 and never golden.
  * quant   : ``checks.packed_quant_error`` measures what the packed target tensors cost against the BF16 originals (embedding rows,
              HC reads, lm_head logits vs golden logits, drafter outputs on BF16-reference inputs vs packed inputs).  That is a
              different effect from an engine kernel's arithmetic error, which is judged against ``out.*`` computed from the
              packed inputs stored here.
Layout: Payload of phase2/slice_fixtures.py (flat payload.bin, 256-byte aligned tensors, name -> dtype/shape/offset/bytes/sha256).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "phase2"))
sys.path.insert(0, str(HERE))
import oracle as O  # noqa: E402
import slice_fixtures as sf  # noqa: E402
import slice_mtp as SM  # noqa: E402

OUT = REPO / "phase2" / "fixtures" / "dflash2"
DRAFT_DIR = Path("~/m1moe/models/dflash2-162f0a55").expanduser()
PACK_DIR = Path("~/m1moe/models").expanduser() / sf.PACK_ID
SOURCE_RECEIPT = REPO / "phase2" / "results" / "dflash2-source.json"
TAPS = (19, 23, 27, 31, 35)          # config target_layer_ids: the state AFTER layer id ...
HC_LAYER = tuple(t + 1 for t in TAPS)  # ... mixed-read by the attention HC of layer id+1 (gufo Qwen4 convention, decoder.h)
HC_PRE = "model.language_model.layers.{}.attn_hyper_connection."
MIXER_PRE = "model.language_model.hyper_connection_mixer."
HC_PARTS = ("hc_norm", "input_mix_weight_down", "input_mix_weight_up")
N_LOGIT_CHECK = 8                    # golden eval positions used for the lm_head / mixer checks
HC_COUNT, HC_EPS = 4, 1e-6


# ---------------------------------------------------------------------------------------------------- math
def rel_l2(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def stats(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return {"rel_l2": rel_l2(a, b), "max_abs": float(np.abs(a - b).max()), "ref_max_abs": float(np.abs(b).max())}


def hc_mixed_read(state, w):
    """Qwen4MoeTextGatedResidual.forward minus the block-inject branch (modeling_qwen4_moe.py:1511-1517), float64.
    state [T, 8192] (4 streams x 2048); w: norm [8192] raw (applied as 1+w), down [256, 8192], up [8192, 256]."""
    t = state.shape[0]
    g = state.reshape(t, HC_COUNT, 2048)
    n = (g / np.sqrt((g * g).mean(-1, keepdims=True) + HC_EPS)).reshape(t, 8192) * (1.0 + w["norm"])
    z = n @ w["down"].T / HC_COUNT
    z = z / (1.0 + np.exp(-z))
    gate = 1.0 / (1.0 + np.exp(-(z @ w["up"].T)))
    return (gate.reshape(t, HC_COUNT, 2048) * n.reshape(t, HC_COUNT, 2048)).mean(1)


# ---------------------------------------------------------------------------------------------------- packed target
class Pack:
    def __init__(self, pm):
        self.t = {t["name"]: t for t in pm["resident"]["tensors"]}
        self.res = np.memmap(PACK_DIR / "resident.bin", dtype=np.uint8, mode="r")
        assert self.res.size == pm["resident"]["bytes"], "local resident.bin size != manifest"

    def planes(self, name):
        t = self.t[name]
        return t, {k: self.res[o:o + n] for k, (o, n) in t["planes"].items()}

    def matrix(self, name):
        """Whole (small) affine matrix -> float64 via the independent FORMAT.md section 3 decode."""
        t, p = self.planes(name)
        rows, cols = t["shape"]
        w, _ = sf.dequant(bytes(p["q"]), bytes(p["scale"]), bytes(p["bias"]), rows, cols, t["bits"])
        return w.astype(np.float64)

    def raw_vector(self, name):
        t, p = self.planes(name)
        assert t["storage"] == "raw" and t["dtype"] == "BF16", name
        return O.bf16_f64(np.frombuffer(bytes(p["data"]), "<u2"))

    def rows(self, name, idx):
        """Gather affine rows -> (float64 [n, cols], raw q, scale, bias bytes of those rows)."""
        t, p = self.planes(name)
        _, cols = t["shape"]
        rq, rs = cols * t["bits"] // 8, cols // sf.GROUP * 2
        q = b"".join(bytes(p["q"][i * rq:(i + 1) * rq]) for i in idx)
        s = b"".join(bytes(p["scale"][i * rs:(i + 1) * rs]) for i in idx)
        b = b"".join(bytes(p["bias"][i * rs:(i + 1) * rs]) for i in idx)
        w, _ = sf.dequant(q, s, b, len(idx), cols, t["bits"])
        return w.astype(np.float64), q, s, b

    def logits(self, hidden, chunk=8192):
        """lm_head (Q4) @ hidden^T for hidden [n, 2048] float64 -> [n, 248320] float64, decoded chunk by chunk."""
        t, p = self.planes("lm_head.weight")
        rows, cols = t["shape"]
        rq, rs = cols // 2, cols // sf.GROUP * 2
        out = np.empty((hidden.shape[0], rows))
        for r0 in range(0, rows, chunk):
            r1 = min(rows, r0 + chunk)
            w, _ = sf.dequant(bytes(p["q"][r0 * rq:r1 * rq]), bytes(p["scale"][r0 * rs:r1 * rs]),
                              bytes(p["bias"][r0 * rs:r1 * rs]), r1 - r0, cols, 4)
            out[:, r0:r1] = hidden @ w.astype(np.float64).T
        return out

    def hc_weights(self, pre):
        return {"norm": self.raw_vector(pre + "hc_norm.weight"),
                "down": self.matrix(pre + "input_mix_weight_down.weight"),
                "up": self.matrix(pre + "input_mix_weight_up.weight")}


def f32(x):
    return np.ascontiguousarray(np.asarray(x, np.float64).astype("<f4"))


class HFSource:
    """Bounded HTTP Range reads (this workstation -> huggingface.co, nothing stored) of BF16 source tensors of the pinned target
    revision.  The Phase 1 scratch copy of the source shards was removed by its own cleanup, so these slices are the BF16
    reference of the packed-error separation.  Identity: shard size + header sha256 are pinned by the Phase 1 pack manifest
    (slice_mtp.shard_header), the index blob id by phase1/results/source-e45bb952.json; every range response must be a 206 with
    the exact Content-Range (slice_mtp.http)."""

    def __init__(self):
        self.pins, _ = SM.load_pins()
        raw, _, _ = SM.http(SM.BASE + "model.safetensors.index.json")
        pinned = json.loads((sf.RESULTS / "source-e45bb952.json").read_text())["files"]["model.safetensors.index.json"]["git_blob_sha1"]
        assert hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() == pinned, "source index blob id != pinned"
        self.wm = json.loads(raw)["weight_map"]
        self.hdr, self.reads = {}, []

    def read(self, name, rows=None):
        """-> (raw BF16 bytes, shape); ``rows`` selects whole rows of a 2-D tensor (one range request per row)."""
        shard = self.wm[name]
        if shard not in self.hdr:
            doc, base, _, _ = SM.shard_header(shard, self.pins)
            self.hdr[shard] = (doc, base)
        doc, base = self.hdr[shard]
        m = doc[name]
        assert m["dtype"] == "BF16", name
        a, b = m["data_offsets"]
        if rows is None:
            spans, shape = [(base + a, b - a)], m["shape"]
        else:
            rb = m["shape"][1] * 2
            spans, shape = [(base + a + r * rb, rb) for r in rows], [len(rows), m["shape"][1]]
        parts = []
        for off, n in spans:
            body, _, _ = SM.http(SM.BASE + shard, off, off + n - 1)
            self.reads.append({"tensor": name, "shard": shard, "offset": off, "bytes": n, "sha256": sf.sha256(body)})
            parts.append(body)
        return b"".join(parts), shape


# ---------------------------------------------------------------------------------------------------- build
def draft_block(dr, feats_by_tap, emb, anchor_pos, mode="specforge", trace=None):
    feats = np.concatenate(feats_by_tap, axis=1)  # [T, 5*2048], tap order 19,23,27,31,35
    return dr.block(feats, emb, anchor_pos, mode, None, trace)


def cmd_build(args):
    t0 = time.time()
    P, prompt = args.ctx, args.prompt
    pm, gm, lock, meta_sha = sf.load_meta()
    lp = sf.lock_prompt(lock, prompt)
    assert P + 1 <= lp["n_tokens"]
    pack = Pack(pm)
    pack_sha = sf.fsha256(PACK_DIR / "resident.bin")
    assert pack_sha == pm["resident"]["sha256"], "local resident.bin sha256 != Phase 1 manifest"
    dr = O.Draft(DRAFT_DIR)
    mask_id = O.MASK_TOKEN

    # ---- bounded remote reads: Phase 1 golden BF16 rows only
    rem = sf.Remote()
    gfiles = {f: sf.Golden(rem, f) for f in ["inputs.safetensors", "final.safetensors", *[f"layers/L{n:02d}.safetensors" for n in (*TAPS, 39)]]}
    paths = {f"golden/{f}": g.path for f, g in gfiles.items()}
    stat_before = rem.stat(paths.values())

    # ---- bounded HTTP Range reads of the BF16 source weights (references for the packed-error separation only)
    hf = HFSource()
    src_names = [HC_PRE.format(n) + part + ".weight" for n in HC_LAYER for part in HC_PARTS]
    src_names += [MIXER_PRE + part + ".weight" for part in HC_PARTS]
    src_raw, src_shape = {}, {}
    for n in src_names:
        src_raw[n], src_shape[n] = hf.read(n)
    mask_bf16_raw, _ = hf.read(sf.PREFIX + "embed_tokens.weight", [mask_id])


    ids_full_span = gfiles["inputs.safetensors"].span(f"{prompt}/input_ids")[0]
    ids_full = np.frombuffer(rem.pread([ids_full_span])[0], "<i8")
    assert sf.sha256(json.dumps(ids_full.tolist(), separators=(",", ":")).encode()) == lp["ids_sha256"], "prompt ids != lock"
    ids = ids_full[:P + 1]
    anchor_tok = int(ids[P])

    ev_span = gfiles["final.safetensors"].span(f"{prompt}/eval_positions")[0]
    ev = np.frombuffer(rem.pread([ev_span])[0], "<i8")
    chk_pos = ev[:N_LOGIT_CHECK]
    assert (P - 1) in chk_pos.tolist(), "golden logits must cover position ctx-1 (pick --ctx in the first eval positions)"
    n_state = int(chk_pos.max()) + 1  # rows of the L39 state / mixer needed for the checks

    plan = []  # (key, file, name, rows)
    plan.append(("inputs.safetensors", f"{prompt}/embeddings", "g.emb", P + 1))
    for n in TAPS:
        plan.append((f"layers/L{n:02d}.safetensors", f"{prompt}/hidden", f"g.state.{n}", P))
    plan += [("layers/L39.safetensors", f"{prompt}/hidden", "g.state.39", n_state),
             ("final.safetensors", f"{prompt}/mixer", "g.mixer", n_state)]
    spans = [gfiles[f].span(k, r) for f, k, _, r in plan]
    reads = [s[0] for s in spans]
    lg_ranges, lg_shape, _ = gfiles["final.safetensors"].row_ranges(f"{prompt}/logits", range(N_LOGIT_CHECK))
    reads += lg_ranges
    data = rem.pread(reads)
    gold = {}
    for (f, k, name, r), (sp, shape, dt), raw in zip(plan, spans, data[:len(plan)]):
        gold[name] = {"raw": raw, "shape": shape, "dtype": dt,
                      "source": {"file": f"reference-output/golden/{f}", "tensor": k, "offset": sp[1], "bytes": sp[2], "slice": f"rows [0:{r}]"}}
    k0 = len(plan)
    g_logits = b"".join(data[k0:k0 + N_LOGIT_CHECK])
    k0 += N_LOGIT_CHECK
    stat_after = rem.stat(paths.values())
    assert stat_before == stat_after, "remote file changed during read"

    def gbf16(name):
        g = gold[name]
        return O.bf16_f64(np.frombuffer(g["raw"], "<u2")).reshape(g["shape"])

    def src_weights(pre):
        def mat(part):
            n = pre + part + ".weight"
            return O.bf16_f64(np.frombuffer(src_raw[n], "<u2")).reshape(src_shape[n])
        return {"norm": mat("hc_norm"), "down": mat("input_mix_weight_down"), "up": mat("input_mix_weight_up")}

    # ---- tap features: packed (engine view) and BF16-weight reference
    feats_packed, feats_ref, tap_err, hc_packed = [], [], [], {}
    for n, hl in zip(TAPS, HC_LAYER):
        pre = HC_PRE.format(hl)
        hc_packed[hl] = pack.hc_weights(pre)
        st = gbf16(f"g.state.{n}")
        feats_packed.append(hc_mixed_read(st, hc_packed[hl]))
        feats_ref.append(hc_mixed_read(st, src_weights(pre)))
        tap_err.append({"tap_layer": n, "hc_layer": hl, **stats(feats_packed[-1], feats_ref[-1])})
    # mixer sanity: formula check against the BF16 reference model's own final mixer output
    mixer_pre = MIXER_PRE
    st39 = gbf16("g.state.39")
    g_mixer = gbf16("g.mixer")
    mx_ref = hc_mixed_read(st39[chk_pos], src_weights(mixer_pre))
    mx_pk = hc_mixed_read(st39[chk_pos], pack.hc_weights(mixer_pre))
    mixer_check = {"positions": chk_pos.tolist(), "oracle_bf16_weights_vs_golden": stats(mx_ref, g_mixer[chk_pos]),
                   "oracle_packed_q8_weights_vs_golden": stats(mx_pk, g_mixer[chk_pos]),
                   "note": "float64 oracle vs the BF16 reference forward (which rounds every intermediate to BF16): the floor of what "
                           "the HC mixed-read formula check can show"}

    # ---- embeddings: packed Q4 (engine view) vs golden BF16 / source BF16
    emb_pk, q_a, s_a, b_a = pack.rows(sf.PREFIX + "embed_tokens.weight", [int(ids[0]), int(ids[1])])  # warm path; real rows below
    del emb_pk, q_a, s_a, b_a
    all_rows, _, _, _ = pack.rows(sf.PREFIX + "embed_tokens.weight", ids.tolist())
    emb_gold = gbf16("g.emb")
    per_row = np.linalg.norm(all_rows - emb_gold, axis=1) / np.linalg.norm(emb_gold, axis=1)
    rows2, q_pk, s_pk, b_pk = pack.rows(sf.PREFIX + "embed_tokens.weight", [anchor_tok, mask_id])
    emb_anchor_pk, emb_mask_pk = rows2[0], rows2[1]
    mask_bf16 = O.bf16_f64(np.frombuffer(mask_bf16_raw, "<u2"))
    emb_err = {"rows_compared": int(len(ids)), "rel_l2_mean": float(per_row.mean()), "rel_l2_max": float(per_row.max()),
               "anchor_row": rel_l2(emb_anchor_pk, emb_gold[P]), "mask_row_vs_source_bf16": rel_l2(emb_mask_pk, mask_bf16)}
    assert np.allclose(emb_anchor_pk, rows2[0])

    # ---- drafter: packed inputs (stored outputs) and BF16-reference inputs (error separation)
    emb_blk = np.vstack([emb_anchor_pk, np.tile(emb_mask_pk, (O.BLOCK - 1, 1))])
    trace = []
    final = draft_block(dr, feats_packed, emb_blk, P, "specforge", trace)
    final_gufo = draft_block(dr, feats_packed, emb_blk, P, "gufo")
    emb_ref = np.vstack([emb_gold[P], np.tile(mask_bf16, (O.BLOCK - 1, 1))])
    final_ref = draft_block(dr, feats_ref, emb_ref, P)

    # ---- one lm_head pass: packed-input draft rows, reference-input draft rows, and golden mixer rows (lm_head check)
    hid_stack = np.vstack([final[1:], final_ref[1:], g_mixer[chk_pos]])
    lg = pack.logits(hid_stack)
    logits, logits_ref, logits_mixer = lg[:7], lg[7:14], lg[14:]
    sel = dr.select(final[1:], logits, anchor_tok)
    sel_ref = dr.select(final_ref[1:], logits_ref, anchor_tok)
    golden_logits = O.bf16_f64(np.frombuffer(g_logits, "<u2")).reshape(N_LOGIT_CHECK, -1)
    top1_pk, top1_gold = logits_mixer.argmax(1), golden_logits.argmax(1)
    top16 = lambda x: [set(np.lexsort((np.arange(x.shape[1]), -x[i]))[:16].tolist()) for i in range(x.shape[0])]  # noqa: E731
    overlap = [len(a & b) for a, b in zip(top16(logits_mixer), top16(golden_logits))]
    lm_check = {"positions": chk_pos.tolist(), **stats(logits_mixer, golden_logits), "top1_agree": int((top1_pk == top1_gold).sum()),
                "top16_overlap_min": int(min(overlap)), "n": N_LOGIT_CHECK,
                "note": "Q4 lm_head @ golden mixer rows vs golden BF16 logits (float64 matmul over decoded Q4 rows)"}
    golden_next = int(top1_gold[chk_pos.tolist().index(P - 1)])
    quant_err = {
        "scope": "cost of the PACKED target tensors measured against the BF16 originals; independent of any engine kernel arithmetic",
        "embedding_rows_q4_vs_bf16": emb_err,
        "hc_tap_reads_q8_vs_bf16_weights": tap_err,
        "lm_head_q4_vs_golden_logits": lm_check,
        "final_mixer_q8_vs_golden": mixer_check,
        "drafter_final_rows_packed_inputs_vs_bf16_reference_inputs": {
            **stats(final, final_ref), "per_row_rel_l2": [rel_l2(final[i], final_ref[i]) for i in range(O.BLOCK)],
            "reference_inputs": "BF16-weight HC reads, golden BF16 anchor embedding, source-BF16 mask embedding (lm_head stays Q4: "
                                "the original 1 GB BF16 head is not read)",
            "cand_ids_equal": bool((sel["ids"] == sel_ref["ids"]).all()), "path_equal": bool((sel["path"] == sel_ref["path"]).all()),
            "path_packed": sel["path"].tolist(), "path_reference": sel_ref["path"].tolist()}}

    # ---- window witness + mode equivalence at this (short) context
    rows, diff = O.witness()
    checks = {
        "window_boundary_witness": {"checked_rows": len(rows), "specforge_vs_gufo_differing_ctx_positions_at_anchor_4096": diff,
                                    "result": "pass (oracle.py witness)"},
        "specforge_equals_gufo_at_this_context": bool(np.array_equal(final, final_gufo)),
        "context_rows": P, "context_shorter_than_window": P + O.BLOCK <= O.WINDOW,
        "anchor_token_is_teacher_forced": True, "anchor_equals_golden_greedy_next": anchor_tok == golden_next,
        "golden_greedy_next_token_at_ctx_minus_1": golden_next,
        "no_reference_run": "no SGLang/gufo run of this draft exists here: out.* are oracle values, not goldens",
        "tap_state_source": "BF16-model goldens (not the packed engine's own hidden states, which drift from them over 20-36 layers)",
    }

    # ---- payload
    OUT.mkdir(parents=True, exist_ok=True)
    pl = sf.Payload(OUT / "payload.bin")
    aff = lambda t: {"base": t["name"], "rows": t["shape"][0], "cols": t["shape"][1], "bits": t["bits"], "group": sf.GROUP}  # noqa: E731

    def add_golden(name, key):
        g = gold[key]
        pl.add(name, g["raw"], "BF16", g["shape"], role="golden_in", source=g["source"])

    pl.add("in.input_ids", ids.astype("<i8").tobytes(), "I64", [P + 1], role="token", upstream=f"{prompt}/input_ids",
           source={"file": "reference-output/golden/inputs.safetensors", "slice": f"[0:{P + 1}]"},
           note=f"ids[0:{P}] are the context positions, ids[{P}] is the (teacher-forced) anchor")
    add_golden("in.embeddings_bf16", "g.emb")
    for i, n in enumerate(TAPS):
        add_golden(f"in.hc_state.L{n:02d}", f"g.state.{n}")
    for i, n in enumerate(TAPS):
        pl.add(f"in.tap.{i}", f32(feats_packed[i]), "F32", [P, 2048], role="derived_input", tap_layer=n, hc_layer=HC_LAYER[i],
               derived="hc_mixed_read(in.hc_state.L%02d, packed Q8 HC weights hc.tap.%d.*) in float64, rounded to F32" % (n, i),
               meaning="q4_dflash2_target_taps.reads[%d]: row j = position j" % i)
    for i, n in enumerate(TAPS):
        pl.add(f"ref.tap.{i}", f32(feats_ref[i]), "F32", [P, 2048], role="reference_input", tap_layer=n,
               derived="same read with the BF16 source weights (error separation only)")
    pl.add("in.embed.block", f32(emb_blk), "F32", [O.BLOCK, 2048], role="derived_input",
           derived="Q4-decoded embed_tokens rows: row 0 = anchor token, rows 1..7 = <|MASK|> (id %d), float64 -> F32" % mask_id,
           upstream=sf.PREFIX + "embed_tokens.weight")
    pl.add("packed.embed_tokens.rows.ids", np.array([anchor_tok, mask_id], "<i8").tobytes(), "I64", [2], role="packed_plane",
           note="row order: anchor token, mask token")
    pl.add("packed.embed_tokens.rows.q", q_pk, "U8", [2, 1024], role="packed_plane", plane="q", affine=aff(pack.t[sf.PREFIX + "embed_tokens.weight"]),
           upstream=sf.PREFIX + "embed_tokens.weight")
    pl.add("packed.embed_tokens.rows.scale", s_pk, "F16", [2, 32], role="packed_plane", plane="scale")
    pl.add("packed.embed_tokens.rows.bias", b_pk, "F16", [2, 32], role="packed_plane", plane="bias")
    pl.add("ref.embed.block", f32(emb_ref), "F32", [O.BLOCK, 2048], role="reference_input",
           derived="golden BF16 anchor embedding row + source-shard BF16 mask row (error separation only)")
    for i, hl in enumerate(HC_LAYER):
        pre = HC_PRE.format(hl)
        t0_, p0 = pack.planes(pre + "hc_norm.weight")
        pl.add(f"hc.tap.{i}.hc_norm", bytes(p0["data"]), "BF16", [8192], role="raw_param", upstream=pre + "hc_norm.weight",
               hc_layer=hl, note="applied as (1 + weight)")
        for part, shape in (("input_mix_weight_down", (256, 8192)), ("input_mix_weight_up", (8192, 256))):
            t_, p_ = pack.planes(pre + part + ".weight")
            for plane, dt, shp in (("q", "U8", [shape[0], shape[1]]), ("scale", "F16", [shape[0], shape[1] // 64]),
                                   ("bias", "F16", [shape[0], shape[1] // 64])):
                pl.add(f"hc.tap.{i}.{part}.{plane}", bytes(p_[plane]), dt, shp, role="packed_plane", plane=plane, hc_layer=hl,
                       upstream=pre + part + ".weight", affine=aff(t_))
    # outputs: independent float64 oracle
    layers = trace[:O.NLAYER]
    ctx_c = trace[O.NLAYER]["ctx"]
    o = dict(role="oracle_f64", precision="float64 -> F32", model="phase2/dflash2_oracle/oracle.py (mode specforge)")
    pl.add("out.ctx", f32(ctx_c), "F32", [P, 2048], **o, stage="hidden_norm(fc @ concat(taps))")
    pl.add("out.ring_k", f32(np.stack([t["k_ctx"].reshape(P, 256) for t in layers])), "F32", [O.NLAYER, P, 256], **o,
           stage="roped context K per layer; engine ring slot = position % 2048 = position here")
    pl.add("out.ring_v", f32(np.stack([t["v_ctx"].reshape(P, 256) for t in layers])), "F32", [O.NLAYER, P, 256], **o,
           stage="context V per layer")
    pl.add("out.layer_x", f32(np.stack([t["x_out"] for t in layers])), "F32", [O.NLAYER, O.BLOCK, 2048], **o, stage="block activations after each layer")
    pl.add("out.final", f32(final), "F32", [O.BLOCK, 2048], **o, stage="final RMSNorm rows; rows 1..7 feed the selector")
    pl.add("out.gate", f32(sel["hid"]), "F32", [7, 256], **o, stage="candidate_selector.hidden_projection(final rows 1..7)")
    pl.add("out.logits", f32(logits), "F32", [7, O.VOCAB], **o, stage="packed Q4 lm_head @ final rows 1..7 (float64 accumulation)")
    pl.add("out.cand_ids", sel["ids"].astype("<u4").tobytes(), "U32", [7, 16], **o, stage="top-16 token ids per slot, desc, ties -> lower id")
    pl.add("out.cand_logits", f32(sel["vals"]), "F32", [7, 16], **o)
    pl.add("out.scores", f32(sel["lattice"]), "F32", [7, 16, 16], **o,
           stage="lattice[slot, pred, cand]; pred = candidate index of the previous slot (slot 0: the anchor token, all rows equal)")
    pl.add("out.walk_choice", sel["sel"].astype("<u4").tobytes(), "U32", [7], **o, stage="greedy path: chosen candidate index per slot")
    pl.add("out.walk_token", sel["path"].astype("<u4").tobytes(), "U32", [7], **o, stage="greedy path: token per slot (positions ctx+1..ctx+7)")
    pl.add("out.conf", f32(sel["conf"]), "F32", [7], **o, stage="softmax over the 16 lattice scores of the chosen row; oracle-defined, not SpecForge")
    pl.add("ref.final", f32(final_ref), "F32", [O.BLOCK, 2048], role="reference_output", stage="oracle on ref.tap.* / ref.embed.block (error separation)")
    pl.add("ref.walk_token", sel_ref["path"].astype("<u4").tobytes(), "U32", [7], role="reference_output")
    pay = pl.close()

    src_receipt = json.loads(SOURCE_RECEIPT.read_text()) if SOURCE_RECEIPT.exists() else {}
    script_sha = sf.sha256(Path(__file__).read_bytes())
    index = {
        "format": "m1moe-fixture", "version": 1, "fixture_id": f"DF2-{prompt}-ctx{P}", "kind": "dflash2-oracle", "pack_id": sf.PACK_ID,
        "draft": {"repo": "RadixArk/Qwen4-35B-A3B-Dflash2", "revision": "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
                  "checkpoint_receipt": "phase2/results/dflash2-source.json",
                  "model_safetensors_sha256": src_receipt.get("checkpoint", {}).get("model.safetensors", {}).get("sha256")},
        "target": {"repo": pm["source"]["repo"], "revision": pm["source"]["revision"], "config_sha256": pm["source"]["config_sha256"],
                   "packed_manifest": "phase1/results/packed-manifest.json.gz", **meta_sha, "resident_sha256": pack_sha,
                   "golden_file_sha256": {f: gm["files"][f]["sha256"] for f in gfiles}},
        "semantics": {
            "block": "8 rows at positions ctx..ctx+7: row 0 = anchor token embedding, rows 1..7 = <|MASK|> embedding (id %d)" % mask_id,
            "taps": "target_layer_ids %s: state AFTER layer id, mixed-read by the attention HC of layer id+1 %s (Qwen4MoeTextGatedResidual "
                    "minus block-inject); feature order for fc.weight = concat over taps" % (list(TAPS), list(HC_LAYER)),
            "window": "SpecForge: per query row causal AND q-k < 2048; gufo: ONE lower bound anchor-2047 for all rows. Identical when "
                      "the context is shorter than the window (this fixture: %d rows); oracle.py witness covers 2047/2048/2049" % P,
            "selector": "top-16 per slot ties->lower id; lattice[j,p,c] = logit + (pred_cb[prev]*hid[j]).succ_cb[cand]; greedy first-argmax",
            "conf": "oracle-defined softmax over the 16 scores of the chosen row (SpecForge defines no confidence)"},
        "prompt": {"id": prompt, "n_tokens_full": lp["n_tokens"], "context_rows": P, "positions": f"0..{P - 1}",
                   "anchor_position": P, "anchor_token": anchor_tok, "anchor_kind": "teacher-forced prompt token (not a sampled token)",
                   "token_ids": ids.tolist(), "ids_sha256_lock": lp["ids_sha256"]},
        "quant": {"rule": pm["quant"]["rule"], "group": sf.GROUP, "decode": "w = q*scale + bias (fp32), 4-bit low nibble first (FORMAT.md section 3)"},
        "payload": pay, "alignment": sf.ALIGN, "quant_error": quant_err, "checks": checks, "tensors": pl.tensors}
    sf.write_index(OUT / "index.json", index)
    receipt = {
        "script": "phase2/dflash2_oracle/build_fixture.py", "script_sha256": script_sha,
        "oracle_sha256": sf.sha256((HERE / "oracle.py").read_bytes()),
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0, 1),
        "remote": {"host": sf.HOST, "run": sf.RUN, "access": "read-only pread, nice -n 19 ionice -c 3, no full-file hashes",
                   "ssh_calls": rem.calls, "bytes_read": rem.bytes, "ranges": rem.ranges, "stat_before_after_identical": True,
                   "stat": {k: {"bytes": v[0], "mtime_ns": v[1], "inode": v[2]} for k, v in ((r, stat_after[p]) for r, p in paths.items())}},
        "local_inputs": {"pack_resident_sha256_verified": pack_sha, "draft_checkpoint": "~/m1moe/models/dflash2-162f0a55"},
        "hf_source": {"repo": SM.HF_REPO, "revision": SM.REVISION, "access": "HTTP Range GET from this workstation, nothing stored; "
                      "shard size + header sha256 verified against the pack manifest, index blob id against source-e45bb952.json",
                      "bytes": sum(r["bytes"] for r in hf.reads), "reads": hf.reads},
        "payload_sha256": pay["sha256"], "index_sha256": sf.sha256((OUT / "index.json").read_bytes())}
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(f"dflash2 fixture: {pay['bytes'] / 2**20:.1f} MiB, {len(pl.tensors)} tensors, remote {rem.bytes / 2**20:.1f} MiB / {rem.calls} ssh "
          f"calls, {time.time() - t0:.0f}s")
    print(json.dumps({"anchor": anchor_tok, "golden_next": golden_next, "path": sel["path"].tolist(), "path_ref": sel_ref["path"].tolist(),
                      "lm_head": {k: lm_check[k] for k in ("rel_l2", "top1_agree", "top16_overlap_min")},
                      "draft_final_packed_vs_ref": quant_err["drafter_final_rows_packed_inputs_vs_bf16_reference_inputs"]["rel_l2"],
                      "mixer_bf16w_vs_golden": mixer_check["oracle_bf16_weights_vs_golden"]["rel_l2"],
                      "mixer_q8_vs_golden": mixer_check["oracle_packed_q8_weights_vs_golden"]["rel_l2"],
                      "hc_taps_q8_vs_bf16": [round(e["rel_l2"], 5) for e in tap_err], "embed": emb_err}, indent=1))


# ---------------------------------------------------------------------------------------------------- verify
def cmd_verify(_args):
    index = json.loads((OUT / "index.json").read_text())
    pay = index["payload"]
    raw = np.memmap(OUT / pay["file"], dtype=np.uint8, mode="r")
    assert raw.size == pay["bytes"]
    h = hashlib.sha256()
    h.update(raw)
    assert h.hexdigest() == pay["sha256"], "payload sha256"
    ts = index["tensors"]
    for n, d in ts.items():
        b = bytes(raw[d["offset"]:d["offset"] + d["bytes"]])
        assert sf.sha256(b) == d["sha256"], n
        assert d["offset"] % pay["alignment"] == 0, n
    print(f"payload + {len(ts)} tensor digests ok")

    def arr(n):
        d = ts[n]
        dt = {"F32": "<f4", "U32": "<u4", "I64": "<i8", "BF16": "<u2", "U8": "u1", "F16": "<f2"}[d["dtype"]]
        return np.frombuffer(bytes(raw[d["offset"]:d["offset"] + d["bytes"]]), dt).reshape(d["shape"])

    P = index["prompt"]["context_rows"]
    pm = json.loads(__import__("gzip").decompress((sf.RESULTS / "packed-manifest.json.gz").read_bytes()))
    pack = Pack(pm)
    dr = O.Draft(DRAFT_DIR)
    feats = [arr(f"in.tap.{i}").astype(np.float64) for i in range(5)]
    emb = arr("in.embed.block").astype(np.float64)
    # the stored embedding block must be the exact decode of the stored raw packed planes
    q, s, b = (bytes(arr(f"packed.embed_tokens.rows.{p}").tobytes()) for p in ("q", "scale", "bias"))
    w, _ = sf.dequant(q, s, b, 2, 2048, 4)
    assert np.array_equal(f32(w[0]), f32(emb[0])) and np.array_equal(f32(w[1]), f32(emb[1])), "embedding rows != decode of raw planes"
    trace = []
    final = draft_block(dr, feats, emb, P, "specforge", trace)
    errs = {"final": rel_l2(final, arr("out.final")), "layer_x": rel_l2(np.stack([t["x_out"] for t in trace[:O.NLAYER]]), arr("out.layer_x"))}
    logits = pack.logits(final[1:])
    sel = dr.select(final[1:], logits, int(index["prompt"]["anchor_token"]))
    errs["logits"] = rel_l2(logits, arr("out.logits"))
    errs["scores"] = rel_l2(sel["lattice"], arr("out.scores"))
    assert np.array_equal(sel["ids"], arr("out.cand_ids")) and np.array_equal(sel["path"], arr("out.walk_token")), "candidate ids / path differ"
    assert max(errs.values()) < 1e-6, errs  # only the F32 rounding of the stored values remains
    print("recomputed oracle matches stored out.* :", {k: f"{v:.2e}" for k, v in errs.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--prompt", default="chat_sky")
    b.add_argument("--ctx", type=int, default=40, help="context rows (positions 0..ctx-1); ctx-1 must be a golden eval position")
    b.set_defaults(fn=cmd_build)
    sub.add_parser("verify").set_defaults(fn=cmd_verify)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
