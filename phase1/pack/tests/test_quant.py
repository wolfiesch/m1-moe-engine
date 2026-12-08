"""Quantizer contract: bit layout, error bounds, degenerate groups, plan parsing, tensor classes."""
import json

import numpy as np
import pytest
from synth import real_tensor_table

import quant
import verify


@pytest.mark.parametrize('bits', quant.QUANT_BITS)
def test_error_within_half_step(bits):
    rng = np.random.default_rng(bits)
    x = (rng.standard_normal((16, 256)) * rng.uniform(0.01, 5, (16, 1))).astype(np.float32)
    q, s, b = quant.quantize_affine(x, bits)
    assert q.max() <= (1 << bits) - 1
    err = np.abs(quant.dequantize_affine(q, s, b) - x).reshape(16, -1, 64)
    g = x.reshape(16, -1, 64)
    rng_g = g.max(-1) - g.min(-1)
    # half a code step, plus the effect of rounding scale and bias to fp16 before coding
    bound = s.astype(np.float32) / 2 + (rng_g + np.abs(g.min(-1))) * 2.0 ** -10
    assert (err.max(-1) <= bound).all()


@pytest.mark.parametrize('bits', quant.QUANT_BITS)
def test_pack_roundtrip_and_documented_bit_layout(bits):
    rng = np.random.default_rng(100 + bits)
    q = rng.integers(0, 1 << bits, size=(5, 192), dtype=np.uint8)
    packed = quant.pack_bits(q, bits)
    assert packed.shape == (5, 192 * bits // 8)
    assert (quant.unpack_bits(packed, bits, 192) == q).all()
    # documented layout: element k of a 64-element group sits at bits [k*bits, (k+1)*bits), little endian
    grp_bytes = 64 * bits // 8
    for row in (0, 4):
        for grp in range(3):
            word = int.from_bytes(packed[row, grp * grp_bytes:(grp + 1) * grp_bytes].tobytes(), 'little')
            for k in range(64):
                assert (word >> (k * bits)) & ((1 << bits) - 1) == q[row, grp * 64 + k]


def test_degenerate_group_stores_unit_scale_and_exact_bias():
    x = np.zeros((2, 128), dtype=np.float32)
    x[0, :] = 0.25
    x[1, :64] = -3.0
    x[1, 64:] = np.arange(64, dtype=np.float32)
    q, s, b = quant.quantize_affine(x, 4)
    assert s[0].tolist() == [1.0, 1.0] and (q[0] == 0).all() and b[0].tolist() == [0.25, 0.25]
    assert s[1, 0] == 1.0 and (q[1, :64] == 0).all() and b[1, 0] == -3.0
    assert (quant.dequantize_affine(q, s, b)[0] == 0.25).all()


@pytest.mark.parametrize('bits', quant.QUANT_BITS)
def test_independent_requantizer_in_verifier_agrees_including_degenerate_groups(bits):
    rng = np.random.default_rng(bits)
    x = rng.standard_normal((6, 256)).astype(np.float32)
    x[0, :64] = 3001.0                       # constant group whose fp16 bias is off by one: code must be 1, not 0
    x[1, 64:128] = 0.0
    x[2, 128:192] = -7e-9                    # tiny range, fp16 scale underflows
    x[3, 192:] *= 5e4 / 4
    q, s, b = quant.quantize_affine(x, bits)
    qv, sv, bv = verify.requantize(x, bits)
    assert np.array_equal(q, qv) and np.array_equal(s.view(np.uint16), sv.view(np.uint16))
    assert np.array_equal(b.view(np.uint16), bv.view(np.uint16))
    assert q[0, 0] == 1 and quant.dequantize_affine(q, s, b)[0, 0] == 3001.0


@pytest.mark.parametrize('bad', [np.inf, np.nan, 7e4 * 16])
def test_non_finite_and_fp16_overflow_rejected(bad):
    x = np.zeros((1, 64), dtype=np.float32)
    x[0, 7] = bad
    with pytest.raises(ValueError):
        quant.quantize_affine(x, 4)


def test_rounding_is_ties_to_even_after_fp16_scale():
    # scale 1 (levels 15, range 15), bias 0: x = 2.5 -> 2, 3.5 -> 4, 0.5 -> 0
    x = np.zeros((1, 64), dtype=np.float32)
    x[0, :4] = [0.0, 2.5, 3.5, 0.5]
    x[0, 4] = 15.0
    q, s, b = quant.quantize_affine(x, 4)
    assert s[0, 0] == 1.0 and b[0, 0] == 0.0
    assert q[0, :5].tolist() == [0, 2, 4, 0, 15]


def test_plan_resolution(tmp_path):
    plan = quant.resolve_plan()
    assert plan['provisional'] is True and plan['classes'] == quant.DEFAULT_CLASS_BITS
    p = tmp_path / 'plan.json'
    p.write_text(json.dumps({'version': 1, 'group': 64, 'classes': {'lm_head': 8, 'embedding': 16}}))
    got = quant.resolve_plan(p)
    assert got['classes']['lm_head'] == 8 and got['classes']['embedding'] == quant.RAW_BITS
    assert got['classes']['router'] == quant.DEFAULT_CLASS_BITS['router']
    assert got['provisional'] is False
    for bad in ({'version': 1, 'classes': {'nope': 4}}, {'version': 1, 'classes': {'lm_head': 3}},
                {'version': 2, 'classes': {}}, {'version': 1, 'group': 32, 'classes': {}}):
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            quant.resolve_plan(p)


def test_real_tensor_classes_are_quantizable_matrices():
    table = real_tensor_table()
    counts = {}
    for name, (dtype, shape) in table.items():
        cls = quant.classify(name)
        if cls is None:
            continue
        counts[name.startswith('mtp.'), cls] = counts.get((name.startswith('mtp.'), cls), 0) + 1
        assert dtype == 'BF16' and len(shape) == 2 and shape[1] % quant.GROUP == 0, (name, dtype, shape)
    main = {c: n for (mtp, c), n in counts.items() if not mtp}
    assert main == {'embedding': 1, 'lm_head': 1, 'router': 40, 'shared_expert': 160, 'hyper_connections': 242,
                    'deltanet_proj': 90, 'deltanet_ab': 60, 'attn_proj': 40, 'indexer': 10, 'engram_fusion': 2}
    assert {c: n for (mtp, c), n in counts.items() if mtp} == {
        'mtp_fc': 2, 'router': 1, 'shared_expert': 4, 'hyper_connections': 8, 'attn_proj': 4, 'indexer': 1}
    assert set(quant.CLASSES) - {c for _, c in counts} == {'engram_table'}   # table rows are not a tensor
