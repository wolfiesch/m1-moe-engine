"""Miss policies: deterministic, routing-independent for rank, nested across p, exact quota for uniform."""
from __future__ import annotations

import numpy as np
import torch

from phase2.bitplane.miss import (
    RankPolicy,
    UniformPolicy,
    parse_variant,
    position_keys,
    splitmix_int,
    splitmix_vec,
    unit,
)
from phase2.bitplane.run import set_overlap

K, E = 8, 256


def routing(n, seed):
    g = np.random.default_rng(seed)
    return torch.from_numpy(np.stack([g.permutation(E)[:K] for _ in range(n)]))


def test_vector_hash_equals_scalar_hash():
    x = np.array([0, 1, 12345, 2 ** 63 + 5, 2 ** 64 - 1], dtype=np.uint64)
    assert [splitmix_int(int(a)) for a in x] == [int(a) for a in splitmix_vec(x)]
    u = unit(splitmix_vec(np.arange(1 << 16, dtype=np.uint64)))
    assert u.min() >= 0 and u.max() < 1 and abs(u.mean() - 0.5) < 0.01


def test_rank_policy_marks_only_the_lowest_weight_slot_and_ignores_routing():
    n = 5000
    p = RankPolicy(0.25, seed=0, top_k=K)
    a = p.mask(3, 7, routing(n, 1))
    b = p.mask(3, 7, routing(n, 2))
    assert torch.equal(a, b)                                  # same (prompt, layer, position) => same decision
    assert not a[:, :K - 1].any()
    assert (a[:, K - 1].float().mean() - 0.25).abs() < 0.02    # ~3.125% of slots
    assert not torch.equal(a, p.mask(3, 8, routing(n, 1)))     # layer and prompt re-key the decision
    assert not torch.equal(a, p.mask(4, 7, routing(n, 1)))
    assert not torch.equal(a, RankPolicy(0.25, seed=1, top_k=K).mask(3, 7, routing(n, 1)))


def test_rank_policy_sets_are_nested_and_p1_is_every_position():
    sel = routing(4000, 5)
    masks = [RankPolicy(q, seed=0, top_k=K).mask(0, 0, sel) for q in (0.25, 0.96, 1.0)]
    assert (masks[0] <= masks[1]).all() and (masks[1] <= masks[2]).all()
    assert masks[2].sum() == 4000 and masks[2][:, K - 1].all()
    assert abs(masks[1].sum().item() / (4000 * K) - 0.12) < 0.004          # p=0.96 -> ~12.0% of slots
    assert abs(masks[0].sum().item() / (4000 * K) - 0.03125) < 0.003


def test_uniform_policy_has_the_exact_quota_and_is_nested():
    n = 3000
    sel = routing(n, 9)
    lo, hi = UniformPolicy(0.03125, 0, E).mask(2, 5, sel), UniformPolicy(0.12, 0, E).mask(2, 5, sel)
    assert lo.sum() == round(0.03125 * n * K) and hi.sum() == round(0.12 * n * K)
    assert (lo <= hi).all()
    assert torch.equal(hi, UniformPolicy(0.12, 0, E).mask(2, 5, sel))
    assert not torch.equal(hi, UniformPolicy(0.12, 0, E).mask(2, 6, sel))


def test_parse_variant_ids():
    kw = {'seed': 0, 'top_k': K, 'num_experts': E}
    assert parse_variant('q4', **kw).mask(0, 0, routing(3, 0)) is None
    assert [parse_variant(v, **kw).id for v in ('rank:0.25', 'rank:1', 'uniform:0.03125')] == ['rank_0.25', 'rank_1', 'uniform_0.03125']


def test_position_keys_do_not_depend_on_how_many_positions_are_asked():
    full = position_keys(0, 1, 2, np.arange(100))
    assert np.array_equal(full[10:20], position_keys(0, 1, 2, np.arange(10, 20)))


def test_set_overlap():
    a = torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    b = torch.tensor([[2, 1, 0], [3, 4, 9], [10, 11, 12]])
    assert set_overlap(a, b) == (3 + 2 + 0, 1)
