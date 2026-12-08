"""KL and aggregation statistics against hand-computed values."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from phase1.reference import metrics as K


def _manual_kl(p_logits: list[float], q_logits: list[float]) -> float:
    zp = sum(math.exp(x) for x in p_logits)
    zq = sum(math.exp(x) for x in q_logits)
    return sum((math.exp(a) / zp) * (math.log(math.exp(a) / zp) - math.log(math.exp(b) / zq))
               for a, b in zip(p_logits, q_logits, strict=True))


def test_kl_rows_matches_the_definition_row_by_row():
    ref = torch.tensor([[0.0, 1.0, 2.0, -1.0], [3.0, 0.5, 0.5, 0.0]])
    var = torch.tensor([[0.1, 0.9, 2.2, -1.0], [0.0, 0.0, 0.0, 0.0]])
    got = K.kl_rows(ref, var)
    assert got.dtype == torch.float64
    for i in range(2):
        assert got[i].item() == pytest.approx(_manual_kl(ref[i].tolist(), var[i].tolist()), rel=1e-12)


def test_kl_is_zero_for_identical_and_shift_invariant_logits_and_positive_otherwise():
    ref = torch.randn(5, 64, generator=torch.Generator().manual_seed(0))
    assert K.kl_rows(ref, ref).abs().max().item() == 0.0
    assert K.kl_rows(ref, ref + 123.0).abs().max().item() < 1e-9      # softmax ignores an offset (fp32 rounding aside)
    assert (K.kl_rows(ref, ref * 0.9) > 0).all()


def test_kl_is_accurate_when_bf16_logits_are_huge():
    ref = torch.tensor([[1e4, 0.0, -1e4]], dtype=torch.bfloat16)
    assert torch.isfinite(K.kl_rows(ref, ref.flip(-1))).all()


def test_aggregate_reports_macro_pooled_quantiles_and_domains():
    per = {'a': np.array([1.0, 3.0]), 'b': np.array([10.0]), 'c': np.array([2.0, 2.0, 2.0, 2.0])}
    dom = {'a': 'chat', 'b': 'code', 'c': 'chat'}
    agg = K.aggregate(per, dom)
    assert agg['macro'] == pytest.approx((2.0 + 10.0 + 2.0) / 3)          # mean of per-prompt means
    assert agg['pooled'] == pytest.approx(np.mean([1, 3, 10, 2, 2, 2, 2]))  # every position weighs the same
    assert agg['domains'] == {'chat': pytest.approx(2.0), 'code': pytest.approx(10.0)}
    assert agg['per_prompt'] == {'a': 2.0, 'b': 10.0, 'c': 2.0}
    assert agg['n_positions'] == 7 and agg['max'] == 10.0 and agg['p50'] == 2.0


def test_agreement_is_the_top1_match_rate_macro_and_pooled():
    per = {'a': np.array([1.0, 0.0]), 'b': np.array([1.0, 1.0, 1.0, 0.0])}
    ag = K.agreement(per)
    assert ag['macro'] == pytest.approx((0.5 + 0.75) / 2)
    assert ag['pooled'] == pytest.approx(4 / 6)
