"""One layer of the calibrated fit, from a recorded stash to the store, without the model forward."""
from __future__ import annotations

import multiprocessing as mp

import numpy as np
import torch

from phase2.bitplane.pack import GROUP
from phase2.subq4 import feedback, store
from phase2.subq4.codes import SHRINK, decode_fit, fit_affine, fit_lut
from phase2.subq4.store import Store

HIDDEN, INTER, EXPERTS, SLOTS = 2 * GROUP, GROUP, 4, 2


def make_layer(tmp_path, tokens=900, seed=0):
    """BF16 experts and a stash whose inputs lie mostly in a few directions; expert 3 is routed only 5 tokens."""
    g = torch.Generator().manual_seed(seed)
    bf16, stash = tmp_path / 'bf16', tmp_path / 'stash'
    bf16.mkdir()
    w = {}
    for proj, shape in (('gate_up', (EXPERTS, 2 * INTER, HIDDEN)), ('down', (EXPERTS, HIDDEN, INTER))):
        t = (torch.randn(shape, generator=g) * 0.05).bfloat16()
        (bf16 / f'layer_00.{proj}.bf16').write_bytes(t.view(torch.int16).numpy().tobytes())
        w[proj] = t.float()
    x = torch.randn(tokens, 6, generator=g) @ torch.randn(6, HIDDEN, generator=g) + 0.05 * torch.randn(tokens, HIDDEN, generator=g)
    index = torch.stack([torch.randperm(3, generator=g)[:SLOTS] for _ in range(tokens)])
    index[:5, 0] = 3
    weight = torch.rand(tokens, SLOTS, generator=g) + 0.1
    feedback.write_stash(stash, 0, x, index, weight)
    return bf16, stash, w, x, index, weight


def test_layer_fit_steers_by_the_recorded_inputs_and_falls_back_for_rare_experts(tmp_path):
    bf16, stash, w, x, index, weight = make_layer(tmp_path)
    tensors = {'gate_up': {'rows': 2 * INTER, 'k': HIDDEN}, 'down': {'rows': HIDDEN, 'k': INTER}}
    codes = [feedback.parse_code(c) for c in ('g3', 'gl3')]
    state = {'bf16': bf16, 'out': tmp_path / 'fits', 'stash': stash, 'experts': EXPERTS, 'tensors': tensors,
             'codes': codes, 'prior_weight': 0.05, 'damp': 0.01, 'min_tokens': 64, 'act': 'silu'}
    metas = {c.name: feedback.code_meta(c, EXPERTS, tensors, {}) for c in codes}
    with mp.get_context('spawn').Pool(2, feedback._init, (state,)) as pool:
        feedback.fit_layer(pool, state, metas, 0, ['g3', 'gl3'])
    st = Store(tmp_path / 'fits' / 'g3')
    assert st.meta['layers'] == [0] and st.meta['plain_fit_experts'] == {'0': 1}

    def plain(wt):
        rows, k = wt.shape
        c, s, b = fit_affine(wt.reshape(rows, k // GROUP, GROUP), 3, shrink=SHRINK)
        return decode_fit(c.reshape(rows, k), s.reshape(rows, -1), b.reshape(rows, -1))

    # expert 0: its own routed tokens, weighted by the routing weight, see less output error than under the plain fit
    tok, slot = (index == 0).nonzero(as_tuple=True)
    xs = x[tok] * weight[tok, slot, None]
    w0 = w['gate_up'][0]
    err = lambda w_hat: float(((xs @ (w0 - w_hat).T) ** 2).sum())
    assert err(st.weight(0, 0, 'gate_up')) < 0.6 * err(plain(w0))
    assert 0 < st.meta['rel_error']['gate_up']['0'] < 0.05 and 0 < st.meta['rel_error']['down']['0'] < 0.05

    # expert 3 has 5 tokens, under min_tokens: exactly the plain per-weight fit
    assert torch.equal(st.weight(0, 3, 'gate_up'), plain(w['gate_up'][3]))
    assert torch.equal(st.weight(0, 3, 'down'), plain(w['down'][3]))

    # gl3: the same through one table of levels per expert projection, 8 fp16 levels more to store
    lt = Store(tmp_path / 'fits' / 'gl3')
    assert lt.kind == store.LUT and lt.code_bytes('gate_up') == st.code_bytes('gate_up') + 16
    assert err(lt.weight(0, 0, 'gate_up')) < 0.6 * err(plain(w0))
    assert 0 < lt.meta['rel_error']['down']['0'] < 0.05 and lt.meta['plain_fit_experts'] == {'0': 1}
    c, s, b, lut = fit_lut(w['down'][3].reshape(1, -1, GROUP), 3)
    assert torch.equal(lt.weight(0, 3, 'down'),
                       decode_fit(c.reshape(HIDDEN, INTER), s.reshape(HIDDEN, -1), b.reshape(HIDDEN, -1), lut))

    # the stash kept the layer's mean second moments per unit of squared routing weight
    mass = (weight.double() ** 2).sum(-1)
    want = (x.double().T * mass) @ x.double() / mass.sum()
    assert np.allclose(np.load(stash / 'layer_00.prior.npy'), want.numpy(), rtol=1e-6)
    feedback.drop_stash(stash, 0)
    assert not list(stash.iterdir())
