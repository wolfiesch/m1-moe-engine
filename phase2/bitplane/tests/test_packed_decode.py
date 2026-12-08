"""Pack decode: the reader must reproduce the independent Phase 1 verifier's decode, and hi2 must be the stated formula."""
from __future__ import annotations

import zlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from phase1.pack.verify import decode_affine as verify_decode
from phase1.pack.verify import requantize
from phase1.reference.model import _hf
from phase2.bitplane.miss import MissExperts
from phase2.bitplane.pack import HI2, Q4, EngramRows, ExpertFile, decode_plane, unpack_codes

H = I = 64          # one group per row: the smallest legal expert
E = 4


def pack_nibbles(q: np.ndarray) -> np.ndarray:
    """Inverse of unpack_codes for 4 bits: element j at bit 4j, LSB first."""
    return (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)


def planes(w_native: np.ndarray):
    q, s16, b16 = requantize(w_native, 4)
    return pack_nibbles(q).tobytes(), s16.astype('<f2').tobytes(), b16.astype('<f2').tobytes(), q, s16, b16


def make_expert_file(tmp_path, seed=0):
    rng = np.random.default_rng(seed)
    first = 16384
    gu_geo = {'rows': 2 * I, 'k': H}
    dn_geo = {'rows': H, 'k': I}
    off, geo_t = 0, {}
    for name, g in (('gate_up', gu_geo), ('down', dn_geo)):
        n = g['rows'] * g['k']
        geo_t[name] = {**g, 'planes': {'q': [off, n // 2], 'scale': [off + n // 2, n // 32], 'bias': [off + n // 2 + n // 32, n // 32]}}
        off += n // 2 + 2 * (n // 32)
    stride = off
    blobs, hf = [], []
    for _ in range(E):
        w_hf = rng.normal(size=(2 * I, H)).astype(np.float32)          # HF order: [gate; up]
        w_dn = rng.normal(size=(H, I)).astype(np.float32)
        native = np.empty_like(w_hf)
        native[0::2], native[1::2] = w_hf[:I], w_hf[I:]                  # pack order: even = gate, odd = up
        parts = [planes(native), planes(w_dn)]
        blob = b''.join(p[0] + p[1] + p[2] for p in parts)
        assert len(blob) == stride
        blobs.append(blob)
        hf.append(parts)
    path = tmp_path / 'layer_00.bin'
    path.write_bytes(b'\0' * first + b''.join(blobs))
    geo = {'bits': 4, 'group': 64, 'tensors': geo_t, 'blob_bytes': stride, 'stride': stride}
    store = ExpertFile(path, geo, first, [zlib.crc32(b) for b in blobs], 0)
    return store, hf


def dequant(parts, mode):
    q, s16, b16 = parts[3], parts[4], parts[5]
    if mode == Q4:
        return verify_decode(q, s16, b16)
    return verify_decode(((q >> 2) * 4 + 1.5).astype(np.float32), s16, b16)


def test_q4_decode_matches_independent_verifier(tmp_path):
    store, parts = make_expert_file(tmp_path)
    for e in range(E):
        gu, dn = store.decode(e, Q4)
        ref_gu = dequant(parts[e][0], Q4)
        assert torch.equal(gu, torch.from_numpy(np.concatenate([ref_gu[0::2], ref_gu[1::2]])))   # undo the row interleave
        assert torch.equal(dn, torch.from_numpy(dequant(parts[e][1], Q4)))


def test_hi2_is_the_midpoint_of_the_top_two_bits(tmp_path):
    _, parts = make_expert_file(tmp_path)
    q = parts[1][1][3]
    s16, b16 = parts[1][1][4], parts[1][1][5]
    got = decode_plane(pack_nibbles(q), s16, b16, 4, I, HI2)
    mid = (4 * (q >> 2) + 1.5).astype(np.float32)
    expect = mid.reshape(H, 1, 64) * s16.astype(np.float32)[..., None] + b16.astype(np.float32)[..., None]
    np.testing.assert_array_equal(got.numpy(), expect.reshape(H, I))
    codes = unpack_codes(pack_nibbles(q), 4, I)
    assert torch.equal(codes, torch.from_numpy(q))
    # four codes share one hi2 value: 0..3 -> 1.5, 4..7 -> 5.5, 8..11 -> 9.5, 12..15 -> 13.5
    one = decode_plane(pack_nibbles(np.arange(16, dtype=np.uint8).repeat(4)[None]), np.ones((1, 1), '<f2'), np.zeros((1, 1), '<f2'), 4, 64, HI2)
    assert one[0].reshape(16, 4).tolist() == [[v] * 4 for v in (1.5,) * 4 + (5.5,) * 4 + (9.5,) * 4 + (13.5,) * 4]


def test_corrupt_blob_is_refused(tmp_path):
    store, _ = make_expert_file(tmp_path)
    store.crcs[2] ^= 1
    with pytest.raises(ValueError, match='crc32'):
        store.decode(2)


class FixedMask:
    id = 'fixed'

    def __init__(self, mask):
        self.m = mask

    def mask(self, prompt, layer, selected):
        return self.m


def cfg():
    return SimpleNamespace(num_experts=E, hidden_size=H, moe_intermediate_size=I, hidden_act='silu',
                           _experts_implementation='eager')


def hf_experts(weights):
    m = _hf().Qwen4MoeTextExperts(cfg())
    m.gate_up_proj.data = torch.stack([w[0] for w in weights])
    m.down_proj.data = torch.stack([w[1] for w in weights])
    return m


def routed(n=37, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, H, generator=g)
    sel = torch.stack([torch.randperm(E, generator=g)[:2] for _ in range(n)])
    w = torch.softmax(torch.randn(n, 2, generator=g), -1)
    return x, sel, w


def test_missexperts_without_misses_is_the_hf_expert_loop(tmp_path):
    store, _ = make_expert_file(tmp_path)
    x, sel, w = routed()
    ex = MissExperts(cfg(), store)
    ex.call = (FixedMask(None), 0, 0)
    ref = hf_experts([store.decode(e, Q4) for e in range(E)])(x, sel, w)
    torch.testing.assert_close(ex(x, sel, w), ref, rtol=1e-5, atol=1e-5)


def test_missed_slots_use_hi2_and_only_those_slots(tmp_path):
    store, _ = make_expert_file(tmp_path)
    x, sel, w = routed()
    miss = torch.zeros(sel.shape, dtype=torch.bool)
    miss[::3, 1] = True
    miss[5, 0] = True
    ex = MissExperts(cfg(), store)
    ex.call = (FixedMask(miss), 0, 0)
    got = ex(x, sel, w)
    q4 = [store.decode(e, Q4) for e in range(E)]
    hi = [store.decode(e, HI2) for e in range(E)]
    expect = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for s in range(2):
            gu, dn = (hi if miss[t, s] else q4)[int(sel[t, s])]
            g, u = (x[t] @ gu.T).chunk(2)
            expect[t] += (torch.nn.functional.silu(g) * u @ dn.T) * w[t, s]
    torch.testing.assert_close(got, expect, rtol=1e-3, atol=1e-3)           # batched vs per-token fp32 matmul order
    all_miss = MissExperts(cfg(), store)
    all_miss.call = (FixedMask(torch.ones_like(miss)), 0, 0)
    torch.testing.assert_close(all_miss(x, sel, w), hf_experts(hi)(x, sel, w), rtol=1e-5, atol=1e-5)
    assert not torch.allclose(got, hf_experts(q4)(x, sel, w))      # the misses changed the output


def test_engram_rows_roundtrip_through_pages(tmp_path):
    rng = np.random.default_rng(3)
    rows, rpp, rb, page, base = 130, 56, 72, 4096, 8192
    w = rng.normal(size=(rows, 128)).astype(np.float32)
    q, s16, b16 = requantize(w, 4)
    q_b = pack_nibbles(q)
    sections = [{'row_start': 0, 'rows': 100, 'pages': 2, 'offset': base},
                {'row_start': 100, 'rows': 30, 'pages': 1, 'offset': base + 2 * page}]
    buf = np.zeros(base + 3 * page, dtype=np.uint8)
    for s in sections:                                           # every section lays its own rows out from page 0
        for local in range(s['rows']):
            r = s['row_start'] + local
            lo = s['offset'] + (local // rpp) * page + (local % rpp) * rb
            buf[lo:lo + 64] = q_b[r]
            buf[lo + 64:lo + 68] = s16[r].astype('<f2').view(np.uint8)
            buf[lo + 68:lo + 72] = b16[r].astype('<f2').view(np.uint8)
    (tmp_path / 'engram.bin').write_bytes(buf.tobytes())
    entry = {'geometry': {'bits': 4, 'dim': 128, 'row_bytes': rb, 'q_bytes': 64, 'scale_bytes': 4,
                          'rows_per_page': rpp, 'page_bytes': page}, 'sections': sections, 'rows': rows}
    table = EngramRows(tmp_path / 'engram.bin', entry)
    ids = np.array([0, 55, 56, 99, 100, 129, 56])
    np.testing.assert_array_equal(table.decode(ids).numpy(), verify_decode(q[ids], s16[ids], b16[ids]))
    with pytest.raises(IndexError):
        table.decode(np.array([130]))
