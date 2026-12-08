#!/usr/bin/env python3
"""Cross-check the numpy float64 oracle against a second, vectorised torch float64 transcription of the SpecForge modules
(grouped-conv `_convolve`, GQA with a position-based `mask_mod`, CandidateSelector.build_lattice/greedy_path) on the REAL
checkpoint weights.  Inputs are seeded random (this checks two implementations of the same maths, it is NOT a golden).

Run from the repo root:
  uv run --no-project --with numpy --with torch python phase2/dflash2_oracle/test_oracle.py [model_dir]
Default model_dir: ~/m1moe/models/dflash2-162f0a55.  Witness (window/position boundaries) needs no weights."""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import oracle as O  # noqa: E402

torch.set_default_dtype(torch.float64)
EPS = 1e-6


def t(Wt, name):
    return torch.from_numpy(Wt.w(name))


def t_rms(x, w):
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS))


def t_convolve(hidden, delta, base, side, bs=8, ks=2, gs=16):
    """Verbatim reshape/pad logic of SpecForge GroupedCausalConv._convolve (eager path)."""
    b, n, w = hidden.shape
    ng = w // gs
    blocks = hidden.reshape(b, n // bs, bs, ng, gs)
    dyn = delta.reshape(b, n // bs, bs, ks, ng)
    coef = base[side].reshape(1, 1, 1, ks, ng, gs) + dyn.unsqueeze(-1)
    out = coef[:, :, :, 0] * blocks
    for tap in range(1, ks):
        shifted = F.pad(blocks[:, :, : bs - tap], (0, 0, 0, 0, tap, 0))
        out = out + coef[:, :, :, tap] * shifted
    return out.reshape(b, n, w)


def t_rope(x, pos):
    inv = 1.0 / (O.THETA ** (torch.arange(0, O.HD, 2, dtype=torch.float64) / O.HD))
    fr = pos.to(torch.float64)[:, None] * inv
    ang = torch.cat((fr, fr), -1)
    cos, sin = ang.cos()[None, None], ang.sin()[None, None]       # [1,1,n,128]
    rot = torch.cat((-x[..., 64:], x[..., :64]), -1)
    return x * cos + rot * sin


def t_mask(qpos, kpos, window):
    """SpecForge AttentionLayout.mask_mod with is_causal=True, sliding_window=window."""
    q, k = qpos[:, None], kpos[None, :]
    dist = q - k
    return (q >= k) & (dist < window) & (dist > -window)


def t_layer(Wt, i, x, ctx, qpos, kpos):
    p = f"layers.{i}."
    lin = lambda a, n: a @ t(Wt, p + n).T
    h = t_rms(x, t(Wt, p + "input_layernorm.weight"))
    coef = lin(h, "attention_conv.kernel_projection.weight").reshape(1, 8, 2, 2, 128)
    base = t(Wt, p + "attention_conv.base_kernel")
    a = t_convolve(h, coef[..., 0, :, :], base, 0)
    q = lin(a, "self_attn.q_proj.weight").view(1, 8, 16, 128).transpose(1, 2)
    k = torch.cat((lin(ctx, "self_attn.k_proj.weight"), lin(a, "self_attn.k_proj.weight")), 1)
    v = torch.cat((lin(ctx, "self_attn.v_proj.weight"), lin(a, "self_attn.v_proj.weight")), 1)
    k = k.view(1, -1, 2, 128).transpose(1, 2)
    v = v.view(1, -1, 2, 128).transpose(1, 2)
    q = t_rope(t_rms(q, t(Wt, p + "self_attn.q_norm.weight")), qpos)
    k = t_rope(t_rms(k, t(Wt, p + "self_attn.k_norm.weight")), kpos)
    m = t_mask(qpos, kpos, 2048)[None, None]
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=m, enable_gqa=True)
    o = lin(o.transpose(1, 2).reshape(1, 8, 2048), "self_attn.o_proj.weight")
    x = x + t_convolve(o, coef[..., 1, :, :], base, 1)
    h = t_rms(x, t(Wt, p + "post_attention_layernorm.weight"))
    coef = lin(h, "mlp_conv.kernel_projection.weight").reshape(1, 8, 2, 2, 128)
    base = t(Wt, p + "mlp_conv.base_kernel")
    a = t_convolve(h, coef[..., 0, :, :], base, 0)
    m = lin(F.silu(lin(a, "mlp.gate_proj.weight")) * lin(a, "mlp.up_proj.weight"), "mlp.down_proj.weight")
    return x + t_convolve(m, coef[..., 1, :, :], base, 1)


def t_block(Wt, feats, emb, anchor, ctx_pos):
    ctx = t_rms(torch.from_numpy(feats)[None] @ t(Wt, "fc.weight").T, t(Wt, "hidden_norm.weight"))
    qpos = anchor + torch.arange(8)
    kpos = torch.cat((torch.as_tensor(ctx_pos), qpos))
    x = torch.from_numpy(emb)[None]
    for i in range(5):
        x = t_layer(Wt, i, x, ctx, qpos, kpos)
    return t_rms(x, t(Wt, "norm.weight"))[0]


def t_selector(Wt, h, logits, anchor_tok):
    """SpecForge CandidateSelector.build_lattice + greedy_path (batch 1)."""
    k = 16
    pred_cb = lambda ids: torch.from_numpy(Wt.w("candidate_selector.predecessor_codebook", rows=ids.reshape(-1).numpy())).reshape(*ids.shape, 256)
    succ_cb = lambda ids: torch.from_numpy(Wt.w("candidate_selector.successor_codebook", rows=ids.reshape(-1).numpy())).reshape(*ids.shape, 256)
    cand = torch.stack([torch.from_numpy(np.lexsort((np.arange(O.VOCAB), -logits[j].numpy()))[:k]) for j in range(7)])[None]
    unary = torch.gather(logits[None], -1, cand)
    hs = h[None]
    proj = hs @ t(Wt, "candidate_selector.hidden_projection.weight").T
    pids = torch.cat([torch.full((1, 1, k), anchor_tok), cand[:, :-1]], 1)
    context = pred_cb(pids) * proj[:, :, None]
    lattice = unary[:, :, None] + torch.einsum("blpr,blcr->blpc", context, succ_cb(cand))
    prev = torch.tensor([anchor_tok])
    path = []
    for pos in range(7):
        sc = unary[:, pos] + torch.einsum("...r,...kr->...k", pred_cb(prev) * proj[:, pos], succ_cb(cand[:, pos]))
        sel = sc.argmax(-1, keepdim=True)
        prev = cand[:, pos].gather(1, sel)[:, 0]
        path.append(int(prev))
    return cand[0], lattice[0], path


def main(model_dir):
    O.witness()
    Wt = O.Draft(model_dir)
    rng = np.random.default_rng(1234)
    # --- tie order of the candidate set: equal logits resolve to the LOWER token id
    lg = np.zeros((1, O.VOCAB))
    lg[0, [900, 5, 70000, 12]] = 3.0
    lg[0, [4, 248319]] = 1.0
    ids = np.lexsort((np.arange(O.VOCAB), -lg[0]))[:6]
    assert list(ids) == [5, 12, 900, 70000, 4, 248319], ids
    # --- context path + 5 layers on real weights; ctx positions straddle the 2048 window of every block row
    anchor = 3003
    ctx_pos = np.concatenate([[100], np.arange(950, 962), np.arange(2990, 3003)])
    T = len(ctx_pos)
    feats = rng.standard_normal((T, O.NTAP * O.H))
    emb = rng.standard_normal((8, O.H)) * 0.5
    got = Wt.block(feats, emb, anchor, "specforge", ctx_pos)
    ref = t_block(Wt, feats, emb, anchor, ctx_pos).numpy()
    err = np.abs(got - ref).max() / np.abs(ref).max()
    print(f"block: numpy-vs-torch rel max err {err:.3e}  (|h|max {np.abs(ref).max():.3f})")
    assert err < 1e-9, err
    # the window must matter here, i.e. gufo's rule changes the result for this ctx (rows >= 1) and not row 0's mask
    gufo = Wt.block(feats, emb, anchor, "gufo", ctx_pos)
    d = np.abs(got - gufo).max(-1)
    print("specforge vs gufo per-row max abs diff (anchor 3003, ctx kp 955..961 inside gufo-only band):", np.round(d, 6))
    assert d[1:].max() > 1e-6
    # --- selector
    h = ref[1:]
    logits = rng.standard_normal((7, O.VOCAB)) * 2.0
    sel = Wt.select(h, logits, 4321)
    cand, lat, path = t_selector(Wt, torch.from_numpy(h), torch.from_numpy(logits), 4321)
    assert (sel["ids"] == cand.numpy()).all()
    e = np.abs(sel["lattice"] - lat.numpy()).max()
    print(f"selector: lattice max abs err {e:.3e}  path {sel['path'].tolist()} == {path}")
    assert e < 1e-9 and sel["path"].tolist() == path
    print("ok")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path.home() / "m1moe/models/dflash2-162f0a55"))
