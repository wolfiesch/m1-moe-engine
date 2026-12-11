"""Fits from full-precision weights: table codes against affine ones, the candidate store round trip, the fit CLI."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from phase2.bitplane.pack import GROUP
from phase2.subq4 import fit, store
from phase2.subq4.codes import SHRINK, decode_fit, fit_affine, fit_lut, parse_arm
from phase2.subq4.store import Store


def gaussian(rows=8, groups=6, seed=0, tail=0.0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(rows, groups, GROUP, generator=g) * 0.02
    if tail:        # a few weights far outside the bulk, as trained weights have
        w = w + (torch.rand(w.shape, generator=g) < 0.02) * torch.randn(w.shape, generator=g) * tail
    return w


def sq(a, b, h=1.0):
    return float((((a - b) ** 2) * h).sum())


def test_shrunk_starts_beat_the_min_max_start_on_heavy_tailed_groups():
    w = gaussian(tail=0.1)
    one = fit_affine(w, 3)
    many = fit_affine(w, 3, shrink=SHRINK)
    assert sq(many[0].float() * many[1] + many[2], w) < sq(one[0].float() * one[1] + one[2], w)


@pytest.mark.parametrize('per_row', [False, True])
def test_table_code_beats_the_affine_code_and_keeps_its_gauge(per_row):
    w = gaussian()
    rows, groups, _ = w.shape
    h = torch.where(torch.arange(GROUP) % 2 == 0, 4.0, 0.25).expand(1, groups, GROUP)
    c, s, b = fit_affine(w, 3, h=h, shrink=SHRINK)
    affine = c.float() * s + b
    wl, hl = (w, h) if per_row else (w.reshape(1, -1, GROUP), h.expand_as(w).reshape(1, -1, GROUP))
    cl, sl, bl, lut = fit_lut(wl, 3, h=hl)
    assert lut.shape == (rows if per_row else 1, 8)
    assert torch.equal(lut[:, 0], torch.zeros(lut.shape[0])) and torch.equal(lut[:, -1], torch.full((lut.shape[0],), 7.0))
    assert (lut.diff(dim=-1) > 0).all()
    assert torch.equal(lut, lut.half().float()) and torch.equal(sl, sl.half().float())
    table = decode_fit(cl.reshape(rows, -1), sl.reshape(rows, -1), bl.reshape(rows, -1), lut)
    assert sq(table.reshape(w.shape), w, h) < 0.97 * sq(affine, w, h)
    assert int(cl.max()) <= 7


def test_table_fit_of_constant_groups_is_exact():
    w = torch.full((2, 3, GROUP), 0.125)
    c, s, b, lut = fit_lut(w, 3)
    assert torch.equal(decode_fit(c.reshape(2, -1), s.reshape(2, -1), b.reshape(2, -1), lut).reshape(w.shape), w)


def write_bf16(tmp_path, experts=3, hidden=128, inter=64, layers=(0, 1)):
    """Synthetic checkpoint tensors as raw BF16 -> {(layer, projection): float32 [experts, rows, k]}."""
    g, out = torch.Generator().manual_seed(1), {}
    for layer in layers:
        for proj, shape in (('gate_up', (experts, 2 * inter, hidden)), ('down', (experts, hidden, inter))):
            w = (torch.randn(shape, generator=g) * 0.03).bfloat16()
            (tmp_path / f'layer_{layer:02d}.{proj}.bf16').write_bytes(w.view(torch.int16).numpy().tobytes())
            out[layer, proj] = w.float()
    return out


def test_fit_cli_writes_stores_the_harness_reads_back(tmp_path):
    hidden, inter, experts = 128, 64, 3
    ref = write_bf16(tmp_path)
    h = {'H_gu': np.random.default_rng(0).uniform(0.1, 4, (2, experts, hidden)).astype(np.float32),
         'H_dn': np.random.default_rng(1).uniform(0.1, 4, (2, experts, inter)).astype(np.float32)}
    np.savez(tmp_path / 'imatrix.npz', **h)
    argv = ['--bf16', str(tmp_path), '--hidden', str(hidden), '--inter', str(inter), '--out', str(tmp_path / 'fits'),
            '--imatrix', str(tmp_path / 'imatrix.npz'), '--workers', '2']
    assert fit.main(argv + ['--codes', 'b4,b3,l3,lr3', '--layers', '0']) == 0
    stores = {name: Store(tmp_path / 'fits' / name) for name in ('b4', 'b3', 'l3', 'lr3')}
    assert stores['b3'].meta['layers'] == [0]
    with pytest.raises(KeyError):
        stores['b3'].weight(1, 0, 'down')

    # what the store decodes is what the fitter decoded: codes, scale, bias and tables survive the planes
    w = ref[0, 'gate_up'][2]
    hw = torch.from_numpy(h['H_gu'][0, 2])
    for name in ('b3', 'lr3'):
        c, s, b, lut = fit.fit_projection(w, fit.parse_code(name), hw)
        assert torch.equal(stores[name].weight(0, 2, 'gate_up'), decode_fit(c, s, b, lut))

    err = {name: sq(st.weight(0, 1, 'down'), ref[0, 'down'][1], torch.from_numpy(h['H_dn'][0, 1])) for name, st in stores.items()}
    assert err['b4'] < err['lr3'] < err['l3'] < err['b3']
    energy = sq(ref[0, 'down'][1], 0, torch.from_numpy(h['H_dn'][0, 1]))
    assert stores['b3'].meta['rel_error']['down']['0'] == pytest.approx(err['b3'] / energy, rel=0.5)

    # a second run adds the missing layer and leaves the fitted one alone
    before = (tmp_path / 'fits' / 'b3' / 'layer_00.down.q.npy').stat().st_mtime_ns
    assert fit.main(argv + ['--codes', 'b3']) == 0
    done = Store(tmp_path / 'fits' / 'b3')
    assert done.meta['layers'] == [0, 1]
    assert (tmp_path / 'fits' / 'b3' / 'layer_00.down.q.npy').stat().st_mtime_ns == before
    assert sq(done.weight(1, 0, 'gate_up'), ref[1, 'gate_up'][0]) < 0.05 * sq(ref[1, 'gate_up'][0], 0)
    # resuming against a different same-shaped BF16 checkpoint must be rejected
    other = tmp_path / 'other_bf16'
    other.mkdir()
    write_bf16(other)
    p0 = other / 'layer_00.down.bf16'
    buf = bytearray(p0.read_bytes())
    buf[0] ^= 0xff
    p0.write_bytes(bytes(buf))
    with pytest.raises(ValueError, match='different inputs or settings'):
        fit.main(['--bf16', str(other), '--hidden', str(hidden), '--inter', str(inter),
                  '--out', str(tmp_path / 'fits'), '--imatrix', str(tmp_path / 'imatrix.npz'),
                  '--workers', '2', '--codes', 'b3'])

    # editing bytes in-place at the same path (including interior bytes of a large file) must also be rejected
    large = tmp_path / 'large_bf16'
    large.mkdir()
    write_bf16(large, experts=12, hidden=128, inter=64, layers=(0, 1))
    large_argv = ['--bf16', str(large), '--hidden', str(hidden), '--inter', str(inter),
                  '--out', str(tmp_path / 'fits_large'), '--workers', '2', '--codes', 'b3']
    assert fit.main(large_argv + ['--layers', '0']) == 0
    p_large = large / 'layer_00.gate_up.bf16'
    raw = bytearray(p_large.read_bytes())
    assert len(raw) > 256 * 1024
    raw[100_000] ^= 0xff
    p_large.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match='different inputs or settings'):
        fit.main(large_argv)


def test_store_arms_are_sized_at_their_code_width_plus_tables(tmp_path):
    tensors = {'gate_up': {'rows': 1024, 'k': 2048}, 'down': {'rows': 2048, 'k': 512}}
    for code in ('b3', 'l3', 'lr3'):
        (tmp_path / code).mkdir()
        store.finish(tmp_path / code, fit.parse_code(code).meta(256, tensors, {}))
    stores = {code: Store(tmp_path / code) for code in ('b3', 'l3', 'lr3')}
    assert parse_arm('b3', 4, stores).expert_bytes(4) == 1376256
    assert parse_arm('l3', 4, stores).expert_bytes(4) == 1376256 + 2 * 16
    assert parse_arm('lr3', 4, stores).expert_bytes(4) == 1376256 + (1024 + 2048) * 16
    assert parse_arm('b3/dn@0-1', 4, stores).expert_bytes(4) == (1769472 + 1769472 - 131072) / 2
    with pytest.raises(ValueError):
        parse_arm('b3', 4)
