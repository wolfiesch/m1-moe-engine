"""Candidate expert codes: exact nested values, refit behaviour on its edge cases, arm specs and stored sizes."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from phase2.bitplane.pack import GROUP, decode_affine
from phase2.subq4.codes import HI2, N3, Q4, R2, R3, W3, decode, parse_arm, refit


def packed(rows=6, groups=4, seed=0):
    """Gaussian weights quantized the way the pack does: 4-bit codes over each group's min/max, fp16 scale and bias."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(rows, groups, GROUP, generator=g) * 0.02
    lo, hi = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
    s16 = ((hi - lo) / 15).half()
    b16 = lo.half()
    codes = ((w - b16.float()) / s16.float()).round().clamp(0, 15).to(torch.uint8).reshape(rows, groups * GROUP)
    return codes, s16.numpy().reshape(rows, groups), b16.numpy().reshape(rows, groups)


def test_q4_matches_pack_decode_and_nested_codes_are_bin_midpoints():
    codes = torch.arange(16, dtype=torch.uint8).repeat(4).reshape(1, GROUP)
    s16, b16 = np.array([[0.5]], dtype='<f2'), np.array([[-2.0]], dtype='<f2')
    assert torch.equal(decode(codes, s16, b16, Q4), decode_affine(codes, s16, b16))
    c = torch.arange(16).float()
    assert torch.equal(decode(codes, s16, b16, N3)[0, :16], (2 * (c // 2) + 0.5) * 0.5 - 2.0)
    assert torch.equal(decode(codes, s16, b16, HI2)[0, :16], (4 * (c // 4) + 1.5) * 0.5 - 2.0)


@pytest.mark.parametrize('mode,nested,levels', [(R3, N3, 8), (R2, HI2, 4)])
def test_refit_beats_the_nested_code_of_the_same_width(mode, nested, levels):
    codes, s16, b16 = packed()
    exact = decode(codes, s16, b16, Q4)
    fit = decode(codes, s16, b16, mode)
    assert ((fit - exact) ** 2).mean() < ((decode(codes, s16, b16, nested) - exact) ** 2).mean()
    per_group = fit.reshape(-1, GROUP)
    assert max(len(torch.unique(row)) for row in per_group) <= levels


def test_refit_of_a_constant_group_and_of_a_two_value_group_is_finite_and_exact():
    const = torch.full((1, 1, GROUP), 0.125)
    assert torch.equal(refit(const, 3), const)
    two = torch.tensor([-0.25, 0.5]).repeat(GROUP // 2).reshape(1, 1, GROUP)
    assert torch.allclose(refit(two, 2), two, atol=1e-6)


def test_arm_specs_select_projection_and_layers_and_size_the_expert():
    arm = parse_arm('r3/gu@2-3', 4)
    assert arm.modes(1) == {'gate_up': Q4, 'down': Q4}
    assert arm.modes(2) == {'gate_up': R3, 'down': Q4}
    assert parse_arm('q4', 4).expert_bytes(4) == 1769472
    assert parse_arm('n3', 4).expert_bytes(4) == 1376256
    assert parse_arm('r2', 4).expert_bytes(4) == 983040
    assert arm.expert_bytes(4) == (1769472 + (1769472 - 262144)) / 2
    mixed = parse_arm('r3+r2@1-3', 4)
    assert mixed.modes(0) == {'gate_up': Q4, 'down': Q4}
    assert mixed.modes(3) == {'gate_up': R3, 'down': R2}
    assert mixed.expert_bytes(4) == (1769472 + 3 * (1769472 - 262144 - 262144)) / 4
    assert parse_arm('r3+q4', 4).expert_bytes(4) == parse_arm('r3/gu', 4).expert_bytes(4)
    for bad in ('q5', 'r3/up', 'r3@3-9', 'r3@2-1', 'r3+q5', 'r3+r3+r3'):
        with pytest.raises(ValueError):
            parse_arm(bad, 4)


def test_weighted_refit_trades_error_on_unimportant_columns_for_the_important_ones():
    codes, s16, b16 = packed()
    exact = decode(codes, s16, b16, Q4)
    h = np.where(np.arange(exact.shape[1]) % 2 == 0, 100.0, 0.01).astype(np.float32)

    def cost(fit):
        return (((fit - exact) ** 2) * torch.from_numpy(h)).sum()

    assert cost(decode(codes, s16, b16, W3, h)) < cost(decode(codes, s16, b16, R3))
    with pytest.raises(ValueError):
        decode(codes, s16, b16, W3)
