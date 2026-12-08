#!/usr/bin/env python3
"""DFlash2 device witness, oracle side.

  compare.py gen    DATA_DIR                          write seeded synthetic tap features + scenarios.json for `check`
  compare.py verify DATA_DIR OUT_DIR PACK_DIR MODEL_DIR [--report FILE]
                                                      compare the dumps `check` wrote against independent float64 math

Everything here is independent of src/: the transformer is phase2/dflash2_oracle/oracle.py (float64 numpy over the
checkpoint's BF16 values), and the target's embedding / lm_head are decoded straight from resident.bin with the
pack manifest's plane offsets (group-64 4-bit affine, even k = low nibble, f16 scale/bias, value = q*scale + bias).
The oracle inputs are the exact FP32 tap features and the independently decoded embedding rows, NOT anything the GPU
produced, so GPU-vs-oracle differences are GPU math.  Two selector chains are compared:
  (b) GPU final rows -> independent f64 lm_head logits -> oracle.select   (isolates logits / top-16 / selector / walk)
  (a) oracle final rows -> independent f64 logits -> oracle.select        (end to end; informational near ties)
Window semantics: the GPU is expected to follow SpecForge's per-row rule; the gufo single-bound result is reported
alongside so the margin by which the GPU separates the two is visible (scenario s2_wrap, where they differ).
Numerics are judged with the tolerances below; every raw error is written to the report."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dflash2_oracle"))
import oracle as O  # noqa: E402

H, NTAP, VOCAB, RING, TOPK, MASK = O.H, O.NTAP, O.VOCAB, O.WINDOW, O.TOPK, O.MASK_TOKEN
TOL_ACT = 1e-3     # max|gpu-ref| / max|ref| for ring K/V, per-layer block activations, final rows
TOL_LOGIT = 1e-3   # same, lm_head logits (Q4 decode + FP32 dot vs float64)
TOL_SEL = 1e-3     # same, gate / scores / candidate logits
TIE = 1e-4         # selector disagreement tolerated (and flagged) only when the f64 margin is below this
SEED = 20261207

SCENARIOS = [
    # name, first_token, appends, anchor_token, count
    dict(name="s1_short", first_token=0, appends=[20, 17], anchor_token=760, count=7),
    dict(name="s2_wrap", first_token=0, appends=[1000, 1000, 100], anchor_token=11, count=7),
    dict(name="s3_offset", first_token=5000, appends=[16, 24], anchor_token=248000, count=5),
]

FIXDIR = Path(__file__).resolve().parents[2] / "fixtures" / "dflash2"
_FIX_DT = {"F32": "<f4", "U32": "<u4"}


def fixture_tensor(name):
    """A tensor of the committed real-tap fixture (phase2/fixtures/dflash2): real target taps + stored float64 oracle."""
    ix = json.loads((FIXDIR / "index.json").read_text())
    e = ix["tensors"][name]
    n = int(np.prod(e["shape"]))
    return np.fromfile(FIXDIR / "payload.bin", dtype=_FIX_DT[e["dtype"]], count=n, offset=e["offset"]).reshape(e["shape"])


# ------------------------------------------------------------------------------------------------ gen
def gen(data_dir):
    d = Path(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    scale = np.exp(rng.normal(0.0, 0.6, (NTAP, H)))   # per-channel scale, per tap
    shift = rng.normal(0.0, 0.3, (NTAP, H))
    out = []
    for sc in SCENARIOS:
        T = sum(sc["appends"])
        f = (rng.standard_normal((NTAP, T, H)) * scale[:, None, :] + shift[:, None, :]).astype("<f4")
        name = f"{sc['name']}.feats.f32"
        f.tofile(d / name)
        out.append(dict(sc, total=T, count=sc["count"], feats=name))
    if (FIXDIR / "index.json").exists():
        # real taps (target layers 20..36 mixed reads of one chat prompt, 40 rows) with the stored float64 oracle outputs
        ix = json.loads((FIXDIR / "index.json").read_text())
        taps = np.stack([fixture_tensor(f"in.tap.{k}") for k in range(NTAP)]).astype("<f4")
        taps.tofile(d / "s4_fixture.feats.f32")
        out.append(dict(name="s4_fixture", first_token=0, appends=[24, 16], anchor_token=int(ix["prompt"]["anchor_token"]), count=7,
                        total=taps.shape[1], feats="s4_fixture.feats.f32", fixture=True))
    (d / "scenarios.json").write_text(json.dumps({"seed": SEED, "layout": "feats [tap 5][T][2048] FP32", "scenarios": out}, indent=1))
    print(f"wrote {len(out)} scenarios to {d}")


# ------------------------------------------------------------------------------------------------ resident Q4 decode
class Q4Matrix:
    """4-bit group-64 affine [rows, 2048] straight from resident.bin (no code shared with src/)."""

    def __init__(self, mm, planes, rows=VOCAB, cols=H):
        (qo, qn), (so, sn), (bo, bn) = planes["q"], planes["scale"], planes["bias"]
        assert qn == rows * cols // 2 and sn == bn == rows * (cols // 64) * 2, (qn, sn, bn)
        self.rows, self.cols = rows, cols
        self.q = mm[qo:qo + qn].reshape(rows, cols // 2)
        self.s = mm[so:so + sn].view("<f2").reshape(rows, cols // 64)
        self.b = mm[bo:bo + bn].view("<f2").reshape(rows, cols // 64)

    def dequant(self, idx):
        idx = np.asarray(idx)
        q = np.asarray(self.q[idx])
        v = np.empty((len(q), self.cols), np.float64)
        v[:, 0::2] = q & 0xF
        v[:, 1::2] = q >> 4
        g = v.reshape(len(q), self.cols // 64, 64)
        g = g * np.asarray(self.s[idx], np.float64)[:, :, None] + np.asarray(self.b[idx], np.float64)[:, :, None]
        return g.reshape(len(q), self.cols)

    def project(self, rows_h, chunk=4096):
        """rows_h [n,2048] f64 -> [n, vocab] f64 = rows_h @ dequant(W).T, one pass over the matrix."""
        out = np.empty((len(rows_h), self.rows))
        for a in range(0, self.rows, chunk):
            b = min(a + chunk, self.rows)
            out[:, a:b] = rows_h @ self.dequant(np.arange(a, b)).T
        return out


def open_pack(pack_dir):
    man = json.loads((Path(pack_dir) / "manifest.json").read_text())
    ent = {t["name"]: t for t in man["resident"]["tensors"]}
    mm = np.memmap(Path(pack_dir) / "resident.bin", dtype=np.uint8, mode="r")
    e, l = ent["model.language_model.embed_tokens.weight"], ent["lm_head.weight"]
    for t in (e, l):
        assert t["storage"] == "affine" and t["bits"] == 4 and t["shape"] == [VOCAB, H], t["name"]
    return Q4Matrix(mm, e["planes"]), Q4Matrix(mm, l["planes"]), man["pack_id"]


# ------------------------------------------------------------------------------------------------ comparison helpers
def cmp(gpu, ref):
    gpu, ref = np.asarray(gpu, np.float64), np.asarray(ref, np.float64)
    nf = int((~np.isfinite(gpu)).sum())
    d = np.abs(gpu - ref)
    d = np.where(np.isfinite(d), d, np.inf)
    rmax = float(np.abs(ref).max()) if ref.size else 0.0
    mx = float(d.max()) if d.size else 0.0
    return dict(n=int(ref.size), max_abs=mx, ref_max=rmax, norm_max=mx / rmax if rmax else mx,
                rms_rel=float(np.sqrt((d ** 2).mean()) / max(np.sqrt((ref ** 2).mean()), 1e-300)) if d.size else 0.0,
                argmax=[int(i) for i in np.unravel_index(d.argmax(), d.shape)] if d.size else [], nonfinite=nf)


class CachedDraft(O.Draft):
    """Oracle with the fc/hidden_norm context memoised, so specforge and gufo share one 10240-wide projection."""

    def __init__(self, model_dir):
        super().__init__(model_dir)
        self._ctx = {}

    def context(self, feats):
        if id(feats) not in self._ctx:
            self._ctx[id(feats)] = super().context(feats)
        return self._ctx[id(feats)]


def fload(path, shape, dtype="<f4"):
    a = np.fromfile(path, dtype=dtype)
    assert a.size == int(np.prod(shape)), (path, a.size, shape)
    return a.reshape(shape)


# ------------------------------------------------------------------------------------------------ verify
def verify(data_dir, out_dir, pack_dir, model_dir, report_path):
    data, out = Path(data_dir), Path(out_dir)
    spec = json.loads((data / "scenarios.json").read_text())["scenarios"]
    embed, lm, pack_id = open_pack(pack_dir)
    D = CachedDraft(model_dir)
    failures, rep = [], dict(pack_id=pack_id, tolerances=dict(act=TOL_ACT, logit=TOL_LOGIT, sel=TOL_SEL, tie=TIE), scenarios={})

    def judge(label, c, tol):
        c["tol"] = tol
        c["ok"] = bool(c["nonfinite"] == 0 and c["norm_max"] <= tol)
        if not c["ok"]:
            failures.append(f"{label}: norm_max {c['norm_max']:.3e} > {tol:g} (nonfinite {c['nonfinite']})")
        return c

    pending, fixture_gpu = [], {}
    for sc in spec:
        name, first, T, count = sc["name"], sc["first_token"], sc["total"], sc["count"]
        anchor, anchor_pos = sc["anchor_token"], first + T
        meta = json.loads((out / name / "meta.json").read_text())
        g = lambda f, shape, dt="<f4": fload(out / name / f"{f}.bin", shape, dt)  # noqa: E731
        ring_k, ring_v = g("ring_k", (5, RING, 256)), g("ring_v", (5, RING, 256))
        layer_x, final, logits = g("layer_x", (5, 8, H)), g("final", (8, H)), g("logits", (7, VOCAB))
        cand_ids, cand_logits = g("cand_ids", (7, TOPK), "<u4"), g("cand_logits", (7, TOPK))
        gate, scores, walk = g("gate", (7, 256)), g("scores", (7, TOPK, TOPK)), g("walk", (16,), "<u4")
        status, emb = g("status", (4,), "<u4"), g("emb", (8, H))
        print(f"== {name}: first={first} T={T} anchor_pos={anchor_pos} count={count}", flush=True)
        R = dict(first_token=first, total=T, anchor_pos=anchor_pos, count=count, context_start=meta["context_start"],
                 context_length=meta["context_length"], gpu_tokens=meta["tokens"], status0=int(status[0]))
        if meta["context_start"] != first or meta["context_length"] != anchor_pos:
            failures.append(f"{name}: context [{meta['context_start']},{meta['context_length']}) != [{first},{anchor_pos})")
        if status[0] != 0:
            failures.append(f"{name}: status[0] (non-finite logits) = {status[0]}")

        feats = fload(data / sc["feats"], (NTAP, T, H)).astype(np.float64)
        feats = np.concatenate([feats[k] for k in range(NTAP)], axis=1)               # [T, 10240] tap-major per row
        ctx_pos = np.arange(first, anchor_pos)
        emb_ref = embed.dequant([anchor] + [MASK] * 7)
        R["emb"] = judge(f"{name}/emb", cmp(emb, emb_ref), 1e-6)

        tr_s, tr_g = [], []
        fin_s = D.block(feats, emb_ref, anchor_pos, "specforge", ctx_pos, tr_s)
        fin_g = D.block(feats, emb_ref, anchor_pos, "gufo", ctx_pos, tr_g)

        held = np.arange(max(first, anchor_pos - RING), anchor_pos)
        slots, rows = held % RING, held - first
        R["held_positions"] = [int(held[0]), int(held[-1])]
        R["ring"], R["layer_x"] = [], []
        for l in range(5):
            kr = tr_s[l]["k_ctx"].reshape(T, 256)[rows]
            vr = tr_s[l]["v_ctx"].reshape(T, 256)[rows]
            R["ring"].append(dict(layer=l, k=judge(f"{name}/ring_k[{l}]", cmp(ring_k[l][slots], kr), TOL_ACT),
                                  v=judge(f"{name}/ring_v[{l}]", cmp(ring_v[l][slots], vr), TOL_ACT)))
            R["layer_x"].append(dict(layer=l, specforge=judge(f"{name}/layer_x[{l}]", cmp(layer_x[l], tr_s[l]["x_out"]), TOL_ACT),
                                     gufo_for_reference=cmp(layer_x[l], tr_g[l]["x_out"])))
        R["final"] = judge(f"{name}/final", cmp(final, fin_s), TOL_ACT)
        R["final_vs_gufo"] = cmp(final, fin_g)
        R["specforge_vs_gufo_oracle_final"] = cmp(fin_g, fin_s)
        sg = R["specforge_vs_gufo_oracle_final"]["norm_max"]
        if sg > 1e-4:   # the two rules give measurably different answers here: the GPU must be far closer to SpecForge
            ratio = R["final"]["norm_max"] / max(R["final_vs_gufo"]["norm_max"], 1e-300)
            R["window_discrimination"] = dict(oracle_delta=sg, gpu_vs_specforge=R["final"]["norm_max"],
                                              gpu_vs_gufo=R["final_vs_gufo"]["norm_max"], ratio=ratio)
            if ratio > 0.05:
                failures.append(f"{name}: GPU final is not clearly specforge (err ratio {ratio:.3g})")
        pending.append((sc, R, final, fin_s, logits, cand_ids, cand_logits, gate, scores, walk, meta))
        if sc.get("fixture"):
            fixture_gpu[name] = (ring_k, ring_v, layer_x, slots)
        rep["scenarios"][name] = R

    # ---- one f64 pass over the lm_head for every row the selector chains need
    stack = np.concatenate([np.concatenate([p[2][1:p[0]["count"] + 1], p[3][1:p[0]["count"] + 1]]) for p in pending])
    print(f"== independent float64 lm_head projection of {len(stack)} rows ...", flush=True)
    lg_all = lm.project(stack)
    at = 0
    for sc, R, final, fin_s, logits, cand_ids, cand_logits, gate, scores, walk, meta in pending:
        name, count, anchor = sc["name"], sc["count"], sc["anchor_token"]
        lg_gpu_rows, lg_ref_rows = lg_all[at:at + count], lg_all[at + count:at + 2 * count]
        at += 2 * count
        R["logits_vs_f64_of_gpu_rows"] = judge(f"{name}/logits", cmp(logits[:count], lg_gpu_rows), TOL_LOGIT)
        R["logits_vs_f64_of_oracle_rows"] = cmp(logits[:count], lg_ref_rows)
        for tag, h_rows, lg in (("b_gpu_rows", final[1:count + 1].astype(np.float64), lg_gpu_rows),
                                ("a_oracle_rows", fin_s[1:count + 1], lg_ref_rows)):
            s = D.select(h_rows, lg, anchor)
            C = {}
            srt = -np.sort(-lg, axis=1)[:, :TOPK + 1]
            C["min_adjacent_gap_top17"] = float(np.diff(-srt, axis=1).min())
            ids_eq = [bool((cand_ids[j] == s["ids"][j]).all()) for j in range(count)]
            C["cand_ids_equal"] = ids_eq
            C["cand_logits"] = cmp(cand_logits[:count], s["vals"])
            C["gate"] = cmp(gate[:count], s["hid"])
            sc_ref = s["lattice"]
            C["scores_slot0_pred0"] = cmp(scores[0, 0], sc_ref[0, 0])
            C["scores_slots1plus"] = cmp(scores[1:count], sc_ref[1:count]) if count > 1 else None
            C["walk_sel_gpu"], C["walk_sel_ref"] = [int(x) for x in walk[:count]], [int(x) for x in s["sel"]]
            C["walk_tok_gpu"], C["walk_tok_ref"] = [int(x) for x in walk[8:8 + count]], [int(x) for x in s["path"]]
            C["tokens_gpu_return"] = meta["tokens"]
            margins = []
            for j in range(count):
                z = s["lattice"][j][s["sel"][j - 1] if j else 0]
                zs = np.sort(z)[::-1]
                margins.append(float(zs[0] - zs[1]))
            C["walk_margin_top2"] = margins
            C["path_equal"] = bool(C["walk_tok_gpu"] == C["walk_tok_ref"] and C["walk_sel_gpu"] == C["walk_sel_ref"])
            C["return_equals_walk"] = bool(meta["tokens"] == C["walk_tok_gpu"])
            R["selector_" + tag] = C
            strict = tag == "b_gpu_rows"
            tol_gap = TIE
            if not C["return_equals_walk"]:
                failures.append(f"{name}/{tag}: proposeAnchor tokens {meta['tokens']} != GPU walk {C['walk_tok_gpu']}")
            if not all(ids_eq):
                if C["min_adjacent_gap_top17"] >= (tol_gap if strict else 1e-3):
                    failures.append(f"{name}/{tag}: top-16 ids differ with margin {C['min_adjacent_gap_top17']:.3e}")
                else:
                    C["tie_noise"] = True
            if strict:
                judge(f"{name}/{tag}/cand_logits", C["cand_logits"], TOL_SEL)
                judge(f"{name}/{tag}/gate", C["gate"], TOL_SEL)
                if all(ids_eq):
                    judge(f"{name}/{tag}/scores0", C["scores_slot0_pred0"], TOL_SEL)
                    if C["scores_slots1plus"]:
                        judge(f"{name}/{tag}/scores1+", C["scores_slots1plus"], TOL_SEL)
            if not C["path_equal"]:
                m = min(margins)
                if m >= (tol_gap if strict else 1e-3):
                    failures.append(f"{name}/{tag}: walk differs (gpu {C['walk_tok_gpu']} ref {C['walk_tok_ref']}), min score margin {m:.3e}")
                else:
                    C["tie_noise"] = True

        if name in fixture_gpu:
            # the committed fixture's stored float64 oracle (real target taps), compared tensor by tensor with the GPU dumps
            ring_k, ring_v, layer_x, slots = fixture_gpu[name]
            st = fixture_tensor
            Fx = {"this_script_oracle_vs_stored_final": cmp(fin_s, st("out.final"))}
            Fx["ring_k"] = judge(f"{name}/fixture ring_k", cmp(np.stack([ring_k[l][slots] for l in range(5)]), st("out.ring_k")), TOL_ACT)
            Fx["ring_v"] = judge(f"{name}/fixture ring_v", cmp(np.stack([ring_v[l][slots] for l in range(5)]), st("out.ring_v")), TOL_ACT)
            Fx["layer_x"] = judge(f"{name}/fixture layer_x", cmp(layer_x, st("out.layer_x")), TOL_ACT)
            Fx["final"] = judge(f"{name}/fixture final", cmp(final, st("out.final")), TOL_ACT)
            Fx["gate"] = judge(f"{name}/fixture gate", cmp(gate[:count], st("out.gate")[:count]), TOL_SEL)
            Fx["logits"] = judge(f"{name}/fixture logits", cmp(logits[:count], st("out.logits")[:count]), TOL_LOGIT)
            Fx["cand_logits"] = judge(f"{name}/fixture cand_logits", cmp(cand_logits[:count], st("out.cand_logits")[:count]), TOL_SEL)
            Fx["cand_ids_equal"] = bool((cand_ids[:count] == st("out.cand_ids")[:count]).all())
            Fx["scores_slot0_pred0"] = judge(f"{name}/fixture scores0", cmp(scores[0, 0], st("out.scores")[0, 0]), TOL_SEL)
            Fx["scores_slots1plus"] = judge(f"{name}/fixture scores1+", cmp(scores[1:count], st("out.scores")[1:count]), TOL_SEL)
            Fx["walk_choice_equal"] = bool((walk[:count] == st("out.walk_choice")[:count]).all())
            Fx["walk_token_equal"] = bool((walk[8:8 + count] == st("out.walk_token")[:count]).all())
            Fx["walk_token_stored"], Fx["walk_token_gpu"] = [int(x) for x in st("out.walk_token")[:count]], [int(x) for x in walk[8:8 + count]]
            R["fixture_stored_oracle"] = Fx
            if not (Fx["cand_ids_equal"] and Fx["walk_choice_equal"] and Fx["walk_token_equal"]):
                m = min(R["selector_a_oracle_rows"]["walk_margin_top2"] + [R["selector_a_oracle_rows"]["min_adjacent_gap_top17"]])
                if m >= 1e-3:
                    failures.append(f"{name}: GPU ids/walk differ from the stored oracle (margin {m:.3e})")
                else:
                    Fx["tie_noise"] = True

    rep["failures"] = failures
    rep["verdict"] = "pass" if not failures else "fail"
    if report_path:
        Path(report_path).write_text(json.dumps(rep, indent=1))
    # human summary of the raw numbers
    for name, R in rep["scenarios"].items():
        worst = lambda xs: max(x["norm_max"] for x in xs)  # noqa: E731
        print(f"-- {name}: emb {R['emb']['max_abs']:.2e} | ring_k {worst([r['k'] for r in R['ring']]):.2e} ring_v "
              f"{worst([r['v'] for r in R['ring']]):.2e} layer_x {worst([r['specforge'] for r in R['layer_x']]):.2e} "
              f"final {R['final']['norm_max']:.2e} (vs gufo {R['final_vs_gufo']['norm_max']:.2e}; oracle spec-vs-gufo "
              f"{R['specforge_vs_gufo_oracle_final']['norm_max']:.2e})  [normalised max errors]")
        print(f"   logits vs f64: {R['logits_vs_f64_of_gpu_rows']['norm_max']:.2e}  (abs {R['logits_vs_f64_of_gpu_rows']['max_abs']:.2e}) | "
              f"gpu tokens {R['gpu_tokens']}")
        for tag in ("selector_b_gpu_rows", "selector_a_oracle_rows"):
            C = R[tag]
            print(f"   {tag}: ids_equal {all(C['cand_ids_equal'])} path_equal {C['path_equal']} gap17 {C['min_adjacent_gap_top17']:.2e} "
                  f"min walk margin {min(C['walk_margin_top2']):.2e} gate {C['gate']['norm_max']:.2e} scores0 {C['scores_slot0_pred0']['norm_max']:.2e}")
        if "window_discrimination" in R:
            print(f"   window: {R['window_discrimination']}")
        if "fixture_stored_oracle" in R:
            Fx = R["fixture_stored_oracle"]
            print("   stored fixture oracle: " + " ".join(f"{k} {Fx[k]['norm_max']:.2e}" for k in
                  ("ring_k", "ring_v", "layer_x", "final", "gate", "logits", "cand_logits", "scores_slot0_pred0", "scores_slots1plus"))
                  + f" | ids_equal {Fx['cand_ids_equal']} walk_equal {Fx['walk_token_equal']} tokens gpu {Fx['walk_token_gpu']} stored {Fx['walk_token_stored']}")
    print("verdict:", rep["verdict"])
    for f in failures:
        print("FAIL", f)
    return 0 if not failures else 1


def main():
    a = sys.argv[1:]
    if len(a) >= 2 and a[0] == "gen":
        gen(a[1])
        return 0
    if len(a) >= 5 and a[0] == "verify":
        rp = a[a.index("--report") + 1] if "--report" in a else None
        return verify(a[1], a[2], a[3], a[4], rp)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
