#!/usr/bin/env python3
"""Independent float64 CPU oracle for one DFlash2 draft block (RadixArk/Qwen4-35B-A3B-Dflash2 @ 162f0a55, 5 layers).

Pure numpy, no GPU, no Metal, no code shared with src/draft.  Semantics are transcribed from SpecForge 9d585d67
(draft layers: conv_grouped_causal, decoder, gqa, masks, candidate_selector; models/dflash2) and the pinned config.json.
Weights are the checkpoint's BF16 values, widened exactly to float64.  Intermediate rounding of an engine (BF16 casts,
FP32 accumulation) is NOT modelled: this is ideal-arithmetic math, so engine-vs-oracle differences are kernel math, and the
target-side packed-quantisation error (embedding / lm_head / HC) is measured separately by build_fixture.py.

Attention window.  Pinned cfg: is_causal=true, sliding_window=2048 on every layer.  `mode="specforge"` follows SpecForge's
per-query-row rule  causal(qp>=kp) AND qp-kp < 2048  (and > -2048, vacuous when causal).  `mode="gufo"` is the gufo engine's
rule: ONE lower bound  kp >= anchor_pos-2047  applied to all 8 block rows.  They differ on every row r>=1 once the context
holds positions >= anchor_pos-2047 (ctx length > 2040 positions); witness() makes that explicit.
"""
import json
import sys
from pathlib import Path

import numpy as np

H, NH, NKV, HD, INTER, NLAYER, BLOCK = 2048, 16, 2, 128, 6144, 5, 8
THETA, EPS, WINDOW, CGROUP, CK, RANK, TOPK = 1e7, 1e-6, 2048, 16, 2, 256, 16
MASK_TOKEN, VOCAB, NTAP = 248077, 248320, 5
CONV_COEF = CK * (H // CGROUP)  # per side
MODES = ("specforge", "gufo")


# ------------------------------------------------------------------------------------------------ weights
class Safetensors:
    """Minimal independent safetensors reader (memory-mapped; BF16 widened exactly)."""

    def __init__(self, path):
        path = Path(path)
        with path.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            self.header = json.loads(f.read(n))
        self.header.pop("__metadata__", None)
        self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def span(self, name):
        h = self.header[name]
        a, b = h["data_offsets"]
        return self.base + a, self.base + b, h

    def raw(self, name):
        a, b, _ = self.span(name)
        return self.mm[a:b]

    def f64(self, name, rows=None):
        a, b, h = self.span(name)
        assert h["dtype"] == "BF16", name
        shape = h["shape"]
        if rows is not None:  # gather rows of a [N, C] tensor without touching the rest
            c = shape[1]
            idx = np.asarray(rows, np.int64)
            u = np.stack([np.asarray(self.mm[a + int(i) * c * 2:a + (int(i) + 1) * c * 2]).view("<u2") for i in idx])
            return bf16_f64(u).reshape(len(idx), c)
        return bf16_f64(np.asarray(self.mm[a:b]).view("<u2")).reshape(shape)


def bf16_f64(u16):
    return (np.asarray(u16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def f64_to_bf16(x):
    """Round-to-nearest-even float64 -> float32 -> BF16 bit patterns (uint16), for golden/fixture storage only."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype(np.uint16)


# ------------------------------------------------------------------------------------------------ math
def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope_tables(positions):
    """neox/rotate_half RoPE: angles = pos * theta^(-2i/128), cos/sin tiled twice -> [n, 128]."""
    inv = THETA ** (-(np.arange(0, HD, 2, dtype=np.float64) / HD))
    ang = np.asarray(positions, np.float64)[:, None] * inv[None]
    ang = np.concatenate([ang, ang], -1)
    return np.cos(ang), np.sin(ang)


def rope(x, positions):
    """x [n, heads, 128]; rotate_half pairs (d, d+64)."""
    cos, sin = rope_tables(positions)
    rot = np.concatenate([-x[..., HD // 2:], x[..., :HD // 2]], -1)
    return x * cos[:, None] + rot * sin[:, None]


def dynconv(x, base, proj, side):
    """Block-local grouped dynamic conv (kernel 2, group 16, blocks of 8 rows).

    x [R,2048]; base [2,2,2048]; proj [R,512] = kernel_projection(h) laid [side][tap][128 groups].
    y[t,c] = (base[side,0,c]+d[t,side,0,g(c)])*x[t,c] + (t%8 != 0)*(base[side,1,c]+d[t,side,1,g(c)])*x[t-1,c]."""
    R = x.shape[0]
    assert R % BLOCK == 0
    d = proj.reshape(R, 2, CK, H // CGROUP)[:, side]            # [R, tap, groups]
    coef = base[side][None] + np.repeat(d, CGROUP, axis=-1)    # [R, tap, 2048]
    y = coef[:, 0] * x
    prev = np.zeros_like(x)
    prev[1:] = x[:-1]
    prev[np.arange(R) % BLOCK == 0] = 0.0                       # zero pad at each block start
    return y + coef[:, 1] * prev



# ------------------------------------------------------------------------------------------------ attention mask
def ctx_visible(qpos, kpos, anchor_pos, mode):
    """Boolean [len(qpos), len(kpos)]: may query row (position qpos) read ctx key at kpos?"""
    q = np.asarray(qpos, np.int64)[:, None]
    k = np.asarray(kpos, np.int64)[None, :]
    if mode == "specforge":
        dist = q - k
        return (dist >= 0) & (dist < WINDOW) & (dist > -WINDOW)
    if mode == "gufo":
        return (k >= anchor_pos - (WINDOW - 1)) & (k < anchor_pos) & np.ones_like(q, bool)
    raise ValueError(mode)


def attention_mask(anchor_pos, ctx_pos, mode):
    """[8, T+8]: ctx keys per `mode`; block keys causal within the block (key c visible to row r iff c<=r)."""
    qpos = anchor_pos + np.arange(BLOCK)
    blk = np.tri(BLOCK, dtype=bool)
    return np.concatenate([ctx_visible(qpos, ctx_pos, anchor_pos, mode), blk], axis=1)


def attend(q, k, v, mask):
    """q [8,16,128], k/v [S,2,128], mask [8,S] -> [8,16,128]; GQA head h reads kv head h//8; scale 1/sqrt(128)."""
    g = NH // NKV
    out = np.empty_like(q)
    for h in range(NH):
        s = q[:, h] @ k[:, h // g].T / np.sqrt(HD)
        s = np.where(mask, s, -np.inf)
        s -= s.max(-1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(-1, keepdims=True)
        out[:, h] = p @ v[:, h // g]
    return out


# ------------------------------------------------------------------------------------------------ model
class Draft:
    def __init__(self, model_dir):
        self.st = Safetensors(Path(model_dir) / "model.safetensors")

    def w(self, name, rows=None):
        return self.st.f64(name, rows)

    def context(self, feats):
        """c = hidden_norm(fc @ f);  feats [T, 10240] float64 (5 tap rows of 2048 concatenated, tap order 19,23,27,31,35)."""
        assert feats.shape[1] == NTAP * H
        return rms(feats @ self.w("fc.weight").T, self.w("hidden_norm.weight"))

    def layer(self, i, x, c, anchor_pos, ctx_pos, mode, trace=None):
        p = f"layers.{i}."
        w = self.w
        T = c.shape[0]
        tr = {} if trace is not None else None
        # ---- attention sublayer
        h = rms(x, w(p + "input_layernorm.weight"))
        proj = h @ w(p + "attention_conv.kernel_projection.weight").T
        a = dynconv(h, w(p + "attention_conv.base_kernel"), proj, 0)
        q = (a @ w(p + "self_attn.q_proj.weight").T).reshape(BLOCK, NH, HD)
        kb = (a @ w(p + "self_attn.k_proj.weight").T).reshape(BLOCK, NKV, HD)
        vb = (a @ w(p + "self_attn.v_proj.weight").T).reshape(BLOCK, NKV, HD)
        kc = (c @ w(p + "self_attn.k_proj.weight").T).reshape(T, NKV, HD)
        vc = (c @ w(p + "self_attn.v_proj.weight").T).reshape(T, NKV, HD)
        qn, kn = w(p + "self_attn.q_norm.weight"), w(p + "self_attn.k_norm.weight")
        qpos = anchor_pos + np.arange(BLOCK)
        q = rope(rms(q, qn), qpos)                                  # qk_norm before rope, per head
        k = rope(rms(np.concatenate([kc, kb]), kn), np.concatenate([np.asarray(ctx_pos), qpos]))
        v = np.concatenate([vc, vb])                                # values: no norm, no rope
        mask = attention_mask(anchor_pos, ctx_pos, mode)
        att = attend(q, k, v, mask).reshape(BLOCK, H)
        y = att @ w(p + "self_attn.o_proj.weight").T
        x1 = x + dynconv(y, w(p + "attention_conv.base_kernel"), proj, 1)
        # ---- mlp sublayer
        h2 = rms(x1, w(p + "post_attention_layernorm.weight"))
        proj2 = h2 @ w(p + "mlp_conv.kernel_projection.weight").T
        a2 = dynconv(h2, w(p + "mlp_conv.base_kernel"), proj2, 0)
        m = (silu(a2 @ w(p + "mlp.gate_proj.weight").T) * (a2 @ w(p + "mlp.up_proj.weight").T)) @ w(p + "mlp.down_proj.weight").T
        x2 = x1 + dynconv(m, w(p + "mlp_conv.base_kernel"), proj2, 1)
        if tr is not None:
            tr.update(h=h, a=a, q=q, k_blk=k[T:], v_blk=vb, k_ctx=k[:T], v_ctx=vc, mask=mask, attn=att, o=y, x_mid=x1,
                      h_mlp=h2, a_mlp=a2, mlp=m, x_out=x2)
            trace.append(tr)
        return x2

    def block(self, feats, embeddings, anchor_pos, mode="specforge", ctx_pos=None, trace=None):
        """feats [T,10240]; embeddings [8,2048] (row 0 = anchor token embedding, rows 1..7 = <|MASK|> embedding).
        Returns final normed hidden [8,2048]; rows 1..7 feed the heads."""
        T = feats.shape[0]
        ctx_pos = np.arange(T) if ctx_pos is None else np.asarray(ctx_pos)
        assert len(ctx_pos) == T and (T == 0 or ctx_pos.max() < anchor_pos)
        c = self.context(feats) if T else np.zeros((0, H))
        x = np.asarray(embeddings, np.float64)
        for i in range(NLAYER):
            x = self.layer(i, x, c, anchor_pos, ctx_pos, mode, trace)
        out = rms(x, self.w("norm.weight"))
        if trace is not None:
            trace.append(dict(ctx=c, final=out))
        return out

    # ---- candidate selector (SpecForge CandidateSelector.greedy_path / build_lattice)
    def select(self, h_rows, logits, anchor_token):
        """h_rows [7,2048] (final-normed block rows 1..7), logits [7,V] float64 (target lm_head @ h_rows; output_multiplier 1,
        no softcap).  Candidate set: top-16 per slot, ties -> lower token id.
        lattice[j,p,c] = vals[j,c] + (pred_cb[prev_ids[j,p]] * hid[j]) . succ_cb[ids[j,c]], prev_ids[0,:] = anchor token,
        prev_ids[j>0,:] = ids[j-1,:] (SpecForge build_lattice).  Greedy path: slot j walks row p = candidate chosen at slot j-1
        (any row at j=0), takes the FIRST argmax over c.  conf = softmax over the 16 candidate scores at the chosen row."""
        n = h_rows.shape[0]
        hid = h_rows @ self.w("candidate_selector.hidden_projection.weight").T          # [7,256]
        ids = np.stack([np.lexsort((np.arange(VOCAB), -logits[j]))[:TOPK] for j in range(n)])
        vals = np.take_along_axis(logits, ids, -1)
        prev_ids = np.concatenate([np.full((1, TOPK), anchor_token), ids[:-1]])
        lattice = np.empty((n, TOPK, TOPK))
        for j in range(n):
            pred = self.w("candidate_selector.predecessor_codebook", rows=prev_ids[j])    # [16,256]
            succ = self.w("candidate_selector.successor_codebook", rows=ids[j])           # [16,256]
            lattice[j] = vals[j][None, :] + np.einsum("pr,cr->pc", pred * hid[j][None], succ)
        sel, path, conf = np.zeros(n, np.int64), np.empty(n, np.int64), np.empty(n)
        for j in range(n):
            z = lattice[j][sel[j - 1] if j else 0]
            sel[j] = int(np.argmax(z))
            path[j] = ids[j, sel[j]]
            e = np.exp(z - z.max())
            conf[j] = e[sel[j]] / e.sum()
        return {"ids": ids, "vals": vals, "lattice": lattice, "sel": sel, "path": path, "conf": conf, "hid": hid}


# ------------------------------------------------------------------------------------------------ witness
def witness(verbose=False):
    """Boundary witness for the window/position semantics, exercised on every block row at distance 2047/2048/2049,
    through the real mask builder and attention function (not just the predicate).

    Returns a list of per-row records. Raises AssertionError on any mismatch with the closed-form expectation."""
    P = 4096                                    # anchor position (>= 2048 so the window actually binds)
    # one ctx key per position in [P-2060, P-2036]: spans the boundary of every row (qp-2048 for qp=P..P+7) +-2
    ctx_pos = np.arange(P - 2060, P - 2035)
    rng = np.random.default_rng(7)
    q = rng.standard_normal((BLOCK, NH, HD))
    k = rng.standard_normal((len(ctx_pos) + BLOCK, NKV, HD))
    v = np.zeros_like(k)
    rows = []
    for mode in MODES:
        m = attention_mask(P, ctx_pos, mode)
        for r in range(BLOCK):
            qp = P + r
            for dist in (2047, 2048, 2049):
                kp = qp - dist
                if kp not in ctx_pos:
                    continue
                col = int(np.where(ctx_pos == kp)[0][0])
                want = {"specforge": dist < WINDOW, "gufo": kp >= P - (WINDOW - 1)}[mode]
                assert bool(m[r, col]) == want, (mode, r, dist)
                # behavioural: attention output reacts to that key's value iff the mask says visible
                v1 = v.copy()
                v1[col] = 1.0
                d = np.abs(attend(q, k, v1, m)[r] - attend(q, k, v, m)[r]).max()
                assert (d > 0) == want, (mode, r, dist, d)
                rows.append(dict(mode=mode, block_row=r, qpos=qp, key_pos=kp, distance=dist, visible=want))
    # the two modes differ for rows >= 1 at (and only at) the keys between the two lower bounds
    a, b = attention_mask(P, ctx_pos, "specforge"), attention_mask(P, ctx_pos, "gufo")
    diff = {r: [int(ctx_pos[i]) for i in np.where(a[r] != b[r])[0] if i < len(ctx_pos)] for r in range(BLOCK)}
    assert diff[0] == [] and all(diff[r] == list(range(P - 2047, P - 2047 + r)) for r in range(1, BLOCK)), diff
    # while the context holds at most 2040 positions the two rules are identical on every block row ...
    short = np.arange(P - 2040, P)
    assert (attention_mask(P, short, "specforge") == attention_mask(P, short, "gufo")).all()
    assert (attention_mask(2040, np.arange(2040), "specforge") == attention_mask(2040, np.arange(2040), "gufo")).all()
    # ... one more position (anchor 2041) and block row 7 sees key 0 only under gufo (qp-kp = 2048 for SpecForge)
    a41, b41 = attention_mask(2041, np.arange(2041), "specforge"), attention_mask(2041, np.arange(2041), "gufo")
    assert [(int(r), int(c)) for r, c in zip(*np.where(a41 != b41), strict=True)] == [(7, 0)]
    assert b41[7, 0] and not a41[7, 0]
    # RoPE relative-position witness: scores depend only on qp-kp even at large absolute positions
    x, y = rng.standard_normal((1, 1, HD)), rng.standard_normal((1, 1, HD))
    base = float((rope(x, [3000]) * rope(y, [3000 - 2047])).sum())
    for shift in (0, 1, 2047, 1_000_000):
        s = float((rope(x, [3000 + shift]) * rope(y, [3000 + shift - 2047])).sum())
        assert abs(s - base) <= 1e-7 * max(1.0, abs(base) * 1e3), (shift, s, base)
    if verbose:
        for r in rows:
            print(r)
    return rows, diff


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "witness"
    if cmd == "witness":
        rows, diff = witness()
        print(json.dumps({"checked": len(rows), "specforge_vs_gufo_differing_ctx_positions_at_anchor_4096": diff}))
    else:
        raise SystemExit("usage: oracle.py witness")


if __name__ == "__main__":
    main()
