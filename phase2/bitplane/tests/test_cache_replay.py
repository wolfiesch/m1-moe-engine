"""Cache replay: exact LRU semantics, causal prefetch accounting, miss statistics, golden loading, cachesim agreement."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from phase2.bitplane.cache_replay import (
    HIT,
    LOW_PLANE_BYTES,
    MISS,
    PREFETCH_HIT,
    Replay,
    Routing,
    build_report,
    capacity_bounds,
    crosscheck_cachesim,
    kl_gate_policies,
    load_routing,
    render_markdown,
    replay,
    summarize,
)
from phase2.bitplane.miss import RankPolicy

K = 8


def make_routing(lengths, layers=3, universe=20, seed=0) -> Routing:
    g = np.random.default_rng(seed)
    n = sum(lengths)
    ids = np.stack([[g.permutation(universe)[:K] for _ in range(layers)] for _ in range(n)]).astype(np.int16)
    return Routing([f'p{i}' for i in range(len(lengths))], ['d'] * len(lengths), list(lengths), ids,
                   np.full(ids.shape, 1 / K, np.float32), np.zeros(n, bool), {})


def brute_lru(keys, lengths, cap, per_prompt):
    cache, out, base = [], [], 0
    for length in lengths:
        if per_prompt:
            cache.clear()
        for key in keys[base:base + length].reshape(-1):
            if key in cache:
                cache.remove(key)
                out.append(HIT)
            else:
                out.append(MISS)
                if len(cache) == cap:
                    cache.pop(0)
            cache.append(key)
        base += length
    return out


@pytest.mark.parametrize('per_prompt', [False, True])
@pytest.mark.parametrize('cap', [7, 30, 100])
def test_demand_replay_is_exact_lru_in_token_layer_rank_order(cap, per_prompt):
    keys, lengths = make_routing([12, 9, 15]).keys()
    assert replay(keys, lengths, cap, per_prompt=per_prompt).outcome.reshape(-1).tolist() == \
        brute_lru(keys, lengths, cap, per_prompt)


def test_exact_lru_cannot_hit_below_the_other_layers_distinct_keys_and_hits_at_the_floor():
    # expert 1 moves from the last router rank to the first one: only layer 1's two keys separate its two uses
    keys, lengths = np.array([[[0, 1], [2, 3]], [[1, 0], [2, 3]]], np.int32), [2]
    assert (replay(keys, lengths, 2, per_prompt=False).outcome == MISS).all()
    assert replay(keys, lengths, 3, per_prompt=False).outcome.reshape(-1).tolist() == [MISS] * 4 + [HIT] + [MISS] * 3


def test_prefetch_uses_only_the_previous_token_route_and_separates_prefetch_hits():
    # two layers, one rank; both tokens route layer 0 -> A, layer 1 -> B; a single slot can never keep a demand fill
    keys, lengths = np.array([[[10], [11]], [[10], [11]]], np.int32), [2]
    assert (replay(keys, lengths, 1, per_prompt=False).outcome == MISS).all()
    rep = replay(keys, lengths, 1, per_prompt=False, lead=1)
    # token 0 has no previous route; step (0,1) reads layer 0's token-0 expert for (1,0); step (1,0) reads (1,1)'s
    assert rep.outcome.reshape(-1).tolist() == [MISS, MISS, PREFETCH_HIT, PREFETCH_HIT]
    assert rep.prefetch_reads.reshape(-1).tolist() == [0, 1, 1, 0]
    # a prefetch never crosses a prompt boundary: the second prompt's token 0 has no previous token to copy
    rep = replay(keys, [1, 1], 1, per_prompt=False, lead=1)
    assert rep.prefetch_reads.sum() == 0 and (rep.outcome == MISS).all()


def test_summary_splits_misses_by_rank_step_and_admitted_bottom_rank():
    outcome = np.zeros((2, 1, K), np.uint8)
    outcome[0, 0, 7] = MISS             # token 0: only the lowest-ranked slot misses
    outcome[1, 0, [3, 7]] = MISS        # token 1 (eval position): rank 3 and rank 7 miss
    r = Routing(['a'], ['d'], [2], np.zeros((2, 1, K), np.int16), np.full((2, 1, K), 1 / K, np.float32),
                np.array([False, True]), {})
    s = summarize(r, Replay(outcome, np.zeros((2, 1), np.uint8)), {'rank_x': np.array([[True], [True]])}, 0)
    assert [b['miss_slots'] for b in s['by_rank']] == [0, 0, 0, 1, 0, 0, 0, 2]
    assert s['layer_step_miss_histogram'][:3] == [0, 1, 1] and s['layer_steps_with_multiple_misses'] == 1
    assert (s['miss_fraction_context_positions'], s['miss_fraction_eval_positions']) == (1 / K, 2 / K)
    a = s['rank_last_admission']['rank_x']
    assert (a['rank_last_misses_admitted'], a['layer_steps_fully_cleared']) == (2, 1)
    assert a['remaining_read_bytes'] == LOW_PLANE_BYTES and a['layer_steps_fully_cleared_share_of_stalled'] == 0.5
    # prefetch hits are neither demand misses (ready bound) nor resident hits (late bound)
    outcome[0, 0, 0] = PREFETCH_HIT
    p = summarize(r, Replay(outcome, np.ones((2, 1), np.uint8)), {}, 4)['prefetch']
    assert (p['prefetch_hit_fraction'], p['miss_fraction_if_prefetch_ready'], p['miss_fraction_if_prefetch_late']) == \
        (1 / 16, 3 / 16, 4 / 16)
    assert p['prefetch_reads_used'] == 1 and p['prefetch_reads_unused'] == 1


def test_rank_policy_mask_is_positioned_per_prompt():
    r = make_routing([40, 55])
    _, masks = kl_gate_policies(r, seed=0)
    sel = torch.from_numpy(r.ids[40:95, 2].astype(np.int64))
    assert np.array_equal(masks['rank_0.25'][40:95, 2], RankPolicy(0.25, 0, K).mask(1, 2, sel)[:, K - 1].numpy())


def test_capacity_bounds_follow_the_plan_budget_table():
    b = capacity_bounds(40 * 256)
    assert (b['16 GB']['slots'], b['12 GB']['slots'], b['10 GB']['slots']) == (5263, 176, None)


def write_golden(root, topk_for):
    (root / 'layers').mkdir(parents=True)
    prompts = [{'name': 'x', 'domain': 'd', 'ids': list(range(5)), 'eval_positions': [3, 4]},
               {'name': 'y', 'domain': 'e', 'ids': list(range(7)), 'eval_positions': [6]}]
    (root.parent / 'prompts.json').write_text(json.dumps({'prompts': prompts}))
    g = torch.Generator().manual_seed(1)
    for layer in range(2):
        tensors = {}
        for p in prompts:
            logits = torch.randn(len(p['ids']), 256, generator=g).bfloat16()
            tensors[f"{p['name']}/router_logits"] = logits
            tensors[f"{p['name']}/router_topk"] = topk_for(logits)
        save_file(tensors, str(root / 'layers' / f'L{layer:02d}.safetensors'))


def top8(logits):
    return logits.float().softmax(-1).topk(K, dim=-1).indices.to(torch.int16)


def test_load_routing_reads_rank_order_weights_and_eval_positions(tmp_path):
    write_golden(tmp_path / 'golden', top8)
    r = load_routing(tmp_path / 'golden', tmp_path / 'prompts.json')
    assert r.ids.shape == (12, 2, K) and r.lengths == [5, 7] and r.names == ['x', 'y']
    assert r.eval_mask.tolist() == [False] * 3 + [True, True] + [False] * 6 + [True]
    assert np.allclose(r.weights.sum(-1), 1) and (np.diff(r.weights, axis=-1) <= 1e-7).all()
    assert r.checks['rank_order_violations'] == 0


def test_load_routing_rejects_ids_that_are_not_rank_sorted(tmp_path):
    write_golden(tmp_path / 'golden', lambda lg: top8(lg).flip(-1))
    with pytest.raises(ValueError, match='not the descending top-8'):
        load_routing(tmp_path / 'golden', tmp_path / 'prompts.json')


def test_report_from_a_golden_directory_renders_every_replay_and_the_capacity_floor(tmp_path):
    write_golden(tmp_path / 'golden', top8)
    prompts = tmp_path / 'prompts.json'
    r = load_routing(tmp_path / 'golden', prompts)
    rep = build_report(r, tmp_path / 'golden', prompts, [16, 64], [1], 0, [])
    assert len(rep['replays']) == 2 * 2 * 2       # scopes x capacities x (demand-only, lead 1)
    assert rep['capacity_floor']['slots'] == 9 and rep['capacity_floor']['continuous_miss_fraction']['8'] == 1.0
    md = render_markdown(rep)
    assert '| per_prompt | 64 |' in md and 'cannot hit below 9 slots' in md and 'BF16 golden' in md


@pytest.mark.skipif(shutil.which('c++') is None, reason='needs a C++ compiler to build phase0/sim/cachesim.cpp')
def test_replay_agrees_with_cachesim_lru_on_the_same_ids():
    r = make_routing([40, 55, 30, 47])
    res = crosscheck_cachesim(r, r.names, [30, 120])
    assert res['exact'] and len(res['matched_order']) == 2
