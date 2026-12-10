"""Error-feedback fit: lower output error than the per-weight fit when the inputs are correlated."""
from __future__ import annotations

import pytest
import torch

from phase2.bitplane.pack import GROUP
from phase2.subq4.codes import SHRINK, decode_fit, fit_affine, fit_feedback, fit_lut


def correlated(rows=12, k=4 * GROUP, samples=600, rank=24, seed=0):
    """Weights and inputs that live mostly in a `rank`-dimensional subspace -> (w [rows, k], x [samples, k])."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(rows, k, generator=g) * 0.02
    x = torch.randn(samples, rank, generator=g) @ torch.randn(rank, k, generator=g) + 0.1 * torch.randn(samples, k, generator=g)
    return w, x


def output_error(w, w_hat, x):
    return float(((x @ (w - w_hat).T) ** 2).sum())


@pytest.mark.parametrize('bits', [3, 4])
def test_feedback_lowers_output_error_against_the_per_weight_fit(bits):
    w, x = correlated()
    rows, k = w.shape
    hess = x.T @ x
    c, s, b = fit_feedback(w, hess, bits)
    assert c.dtype == torch.uint8 and int(c.max()) <= (1 << bits) - 1
    assert torch.equal(s, s.half().float()) and torch.equal(b, b.half().float())
    pc, ps, pb = fit_affine(w.reshape(rows, -1, GROUP), bits, h=hess.diagonal().reshape(1, -1, GROUP), shrink=SHRINK)
    plain = decode_fit(pc.reshape(rows, k), ps.reshape(rows, -1), pb.reshape(rows, -1))
    assert output_error(w, decode_fit(c, s, b), x) < 0.6 * output_error(w, plain, x)


def test_feedback_with_uncorrelated_inputs_matches_the_per_weight_fit_closely():
    w, _ = correlated()
    rows, k = w.shape
    hess = torch.eye(k)
    c, s, b = fit_feedback(w, hess, 3)
    pc, ps, pb = fit_affine(w.reshape(rows, -1, GROUP), 3, shrink=SHRINK)
    plain = decode_fit(pc.reshape(rows, k), ps.reshape(rows, -1), pb.reshape(rows, -1))
    ours = decode_fit(c, s, b)
    assert float(((ours - w) ** 2).sum()) < 1.05 * float(((plain - w) ** 2).sum())


def test_feedback_of_constant_rows_is_exact():
    w = torch.full((3, 2 * GROUP), 0.125)
    x = torch.randn(50, 2 * GROUP, generator=torch.Generator().manual_seed(2))
    c, s, b = fit_feedback(w, x.T @ x, 3)
    assert torch.equal(decode_fit(c, s, b), w)
    lut = torch.tensor([[0.0, 0.5, 1.5, 3.0, 4.0, 5.5, 6.5, 7.0]])
    c, s, b = fit_feedback(w, x.T @ x, 3, lut=lut)
    assert torch.equal(decode_fit(c, s, b, lut), w)


def test_feedback_through_a_table_fits_heavy_tailed_weights_better_than_through_affine_levels():
    w, x = correlated()
    w = w * w.abs() * 50                    # heavy tails: evenly spaced levels are spent on a few large weights
    rows, k = w.shape
    hess = x.T @ x
    lut = fit_lut(w.reshape(1, -1, GROUP), 3, h=hess.diagonal().reshape(1, -1, GROUP).repeat(1, rows, 1))[3]
    c, s, b = fit_feedback(w, hess, 3, lut=lut)
    assert c.dtype == torch.uint8 and int(c.max()) <= 7
    assert torch.equal(s, s.half().float()) and torch.equal(b, b.half().float())
    affine = decode_fit(*fit_feedback(w, hess, 3))
    assert output_error(w, decode_fit(c, s, b, lut), x) < 0.9 * output_error(w, affine, x)
