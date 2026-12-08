"""The search's fake quantisation is the packer's quantiser bit for bit, and its classes are the packer's classes."""
from __future__ import annotations

import gzip
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from phase1.reference import quant as Q

PACK_QUANT = Path(__file__).resolve().parents[2] / 'pack' / 'quant.py'


def _load_pack_quant():
    if not PACK_QUANT.exists():
        pytest.skip(f'{PACK_QUANT} not present (reference dir deployed alone)')
    spec = importlib.util.spec_from_file_location('m1_pack_quant_under_test', PACK_QUANT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope='module')
def pack():
    return _load_pack_quant()


def _bf16_tensor(rows: int, k: int, seed: int, scale: float = 1.0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(rows, k, generator=g) * scale).to(torch.bfloat16)


def _nasty() -> torch.Tensor:
    """Groups that exercise every branch: ties, constant, zero, max-range, tiny spread, one outlier, subnormal fp16."""
    w = torch.zeros(8, 128)
    w[0, :64] = torch.arange(64) / 4.0                      # exact-quarters ramp
    w[0, 64:] = 3.0                                         # constant non-zero group -> scale 0 -> 1.0
    w[1, :64] = -2.0 ** -20                                 # constant tiny group
    w[1, 64:] = torch.linspace(-65000.0, 65000.0, 64)       # near fp16 max
    w[2, :64] = torch.randn(64) * 1e-6                      # fp16 subnormal scale
    w[2, 64:] = torch.randn(64) * 1e-3
    w[3, :] = torch.randn(128)
    w[3, 5] = 400.0                                         # outlier
    for bits, row in ((4, 4), (5, 5), (6, 6), (8, 7)):
        levels = (1 << bits) - 1                            # min 0, max `levels` -> fp16 scale exactly 1.0, bias 0
        w[row, 0], w[row, 1] = 0.0, float(levels)
        w[row, 2:64] = (torch.arange(62) % levels) + 0.5    # every value is a rounding tie
        w[row, 64:] = -(torch.arange(64) % levels) - 0.5
    return w.to(torch.bfloat16)


@pytest.mark.parametrize('bits', Q.SEARCH_BITS)
@pytest.mark.parametrize('case', ['normal', 'wide', 'nasty'])
def test_codes_scales_biases_and_dequantised_values_match_the_packer_exactly(pack, bits, case):
    w = {'normal': _bf16_tensor(16, 256, 1), 'wide': _bf16_tensor(4, 192, 2, 50.0), 'nasty': _nasty()}[case]
    x = (w.view(torch.int16).numpy().astype(np.uint16))
    ref_f32 = pack.bf16_to_f32(x)
    pq, ps, pb = pack.quantize_affine(ref_f32, bits)
    mq, ms, mb = Q.quantize_affine(w, bits)
    assert np.array_equal(mq.numpy(), pq)
    assert np.array_equal(ms.view(torch.int16).numpy(), ps.view(np.int16))      # bit patterns, so -0 and subnormals count
    assert np.array_equal(mb.view(torch.int16).numpy(), pb.view(np.int16))
    want = pack.dequantize_affine(pq, ps, pb)
    got = Q.fake_quant(w, bits).numpy()
    assert got.dtype == np.float32 and np.array_equal(got.view(np.uint32), want.view(np.uint32))


@pytest.mark.parametrize('bits', Q.SEARCH_BITS)
def test_error_is_within_half_a_step_and_shrinks_with_width(bits):
    w = _bf16_tensor(8, 128, 3).to(torch.float32)
    err = (Q.fake_quant(w, bits) - w).abs().reshape(8, 2, 64)
    g = w.reshape(8, 2, 64)
    step = ((g.amax(-1) - g.amin(-1)) / ((1 << bits) - 1))
    slop = 4 * g.abs().amax(-1) * 2 ** -11                     # fp16 rounding of the stored scale and bias
    assert (err.amax(-1) <= step * 0.5 + slop).all()
    if bits > 4:
        assert (Q.fake_quant(w, bits) - w).abs().mean() < (Q.fake_quant(w, 4) - w).abs().mean()


def test_constant_group_reproduces_its_value_to_fp16_precision():
    w = torch.full((1, 64), 3.0)
    assert torch.equal(Q.fake_quant(w, 4), w)
    w = torch.full((1, 64), 0.1234)
    assert torch.allclose(Q.fake_quant(w, 4), w, atol=1e-3)


def test_chunked_path_equals_the_single_shot_path(monkeypatch):
    w = _bf16_tensor(37, 128, 4)
    whole = Q.fake_quant(w, 5)
    monkeypatch.setattr(Q, '_CHUNK_ELEMS', 5 * 128)           # 5 rows per chunk, a 2-row tail
    assert torch.equal(Q.fake_quant(w, 5), whole)


def test_batched_expert_shaped_tensors_quantise_along_the_last_dim_only():
    w = _bf16_tensor(6, 128, 5).reshape(3, 2, 128)
    assert torch.equal(Q.fake_quant(w, 6), Q.fake_quant(w.reshape(6, 128), 6).reshape(3, 2, 128))


def test_rejects_unsupported_bits_ragged_k_and_overflow():
    w = _bf16_tensor(2, 128, 6)
    for bits in (0, 1, 2, 3, 7, 9):
        with pytest.raises(ValueError, match='bits'):
            Q.fake_quant(w, bits)
    with pytest.raises(ValueError, match='multiple of 64'):
        Q.fake_quant(_bf16_tensor(2, 100, 6), 4)
    huge = torch.zeros(1, 64)
    huge[0, 0], huge[0, 1] = -1e30, 1e30
    with pytest.raises(ValueError, match='non-finite'):
        Q.fake_quant(huge, 4)


def test_packer_and_search_reject_the_same_widths(pack):
    assert tuple(pack.QUANT_BITS) == Q.SEARCH_BITS and pack.GROUP == Q.GROUP
    assert set(Q.CLASSES) == set(pack.CLASSES)


def _names(root):
    from .tiny import make_tiny_checkpoint
    make_tiny_checkpoint(root)
    return list(json.loads((root / 'model.safetensors.index.json').read_text())['weight_map'])


def test_classify_agrees_with_the_packer_on_every_tiny_checkpoint_name(pack, tmp_path):
    shard = re.compile(r'\.ngram_embedding\.shard_\d+\.weight$')
    names = _names(tmp_path)
    classes = set()
    for n in names:
        mine = Q.classify(n)
        if shard.search(n):
            assert mine == 'engram_table', n          # the packer streams these as the `engram` bucket, not by classify
            continue
        assert mine == pack.classify(n), n
        classes.add(mine)
    assert classes - {None} >= {'embedding', 'lm_head', 'router', 'shared_expert', 'hyper_connections',
                                'deltanet_proj', 'deltanet_ab', 'attn_proj', 'indexer', 'engram_fusion', 'mtp_fc'}


def test_classify_agrees_with_the_packer_on_the_real_pinned_headers(pack):
    fixture = PACK_QUANT.parent / 'tests' / 'data' / 'real_tensors.json.gz'
    shard = re.compile(r'\.ngram_embedding\.shard_\d+\.weight$')
    with gzip.open(fixture, 'rt') as f:
        names = list(json.load(f))
    assert len(names) == 1466
    counts: dict[str, int] = {}
    for n in names:
        mine = Q.classify(n)
        if shard.search(n):
            assert mine == 'engram_table', n
        else:
            assert mine == pack.classify(n), n
        if mine:
            counts[mine] = counts.get(mine, 0) + 1
    assert counts == {'attn_proj': 44, 'deltanet_ab': 60, 'deltanet_proj': 90, 'embedding': 1, 'engram_fusion': 2,
                      'engram_table': 128, 'hyper_connections': 250, 'indexer': 11, 'lm_head': 1, 'mtp_fc': 2,
                      'router': 41, 'shared_expert': 164}


def test_default_search_classes_exclude_only_the_mtp_head():
    assert set(Q.CLASSES) - set(Q.SEARCHABLE) == {'mtp_fc'}
