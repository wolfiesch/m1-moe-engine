"""The search equals an independent recompute: the unmodified HF module graph with the class weights replaced by their
fake-quantised values, KL against the golden logits file. Covers the layer-major engine (aliasing to the baseline
stream, mixer / lm_head / embedding / engram handling), resume, the frontier and the budget recommendation."""
from __future__ import annotations

import copy
import json
import shutil

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from phase1.reference import cli, golden, search
from phase1.reference import metrics as K
from phase1.reference.common import build_run
from phase1.reference.quant import SEARCHABLE, classify, fake_quant

from .tiny import make_tiny_checkpoint, tiny_argv, tiny_prompts

BITS = (4, 8)


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp('src')
    tc, model, lm_head = make_tiny_checkpoint(root)
    return root, tc, model, lm_head


def make_run(root, out, *extra):
    return build_run(cli.parse_args(tiny_argv(root, out, '--checkpoint-seconds', '0', *extra)), prompts=tiny_prompts())


def search_prompts():
    return [p for p in tiny_prompts() if p['search']]


def golden_logits(out):
    t = load_file(str(out / 'golden' / 'final.safetensors'))
    return {p['name']: t[f'{p["name"]}/logits'] for p in search_prompts()}


def hf_logits(env, assign, expert_bits=0):
    """Eval-position logits per search prompt from an unmodified HF forward over bf16-exact fp32 weights with `assign`
    (class -> bits) fake-quantised by parameter name."""
    _, tc, model, lm_head = env
    m = copy.deepcopy(model).to(torch.bfloat16).to(torch.float32)
    m.rotary_emb = type(model.rotary_emb)(config=tc)
    head = lm_head.to(torch.float32)
    with torch.no_grad():
        for name, p in m.named_parameters():
            c = classify('model.language_model.' + name)
            if c in assign:
                p.copy_(fake_quant(p, assign[c]))
            elif expert_bits and '.mlp.experts.' in name:
                p.copy_(fake_quant(p, expert_bits))
        if 'lm_head' in assign:
            head = fake_quant(head, assign['lm_head'])
        out = {}
        for p in search_prompts():
            last = m(input_ids=torch.tensor([p['ids']])).last_hidden_state[0]
            out[p['name']] = F.linear(last[torch.tensor(p['eval_positions'])], head)
    return out


def independent_kl(env, out, assign, expert_bits=0, against=None):
    """Per-prompt per-position KL(reference || variant); reference = golden logits, or the HF logits of `against`."""
    ref = golden_logits(out) if against is None else hf_logits(env, against, expert_bits)
    got = hf_logits(env, assign, expert_bits)
    return {n: K.kl_rows(ref[n], got[n]).numpy() for n in got}


def stored(out, vid, metric):
    t = load_file(str(out / 'search' / 'positions' / f'{vid}.safetensors'))
    return {p['name']: t[f'{p["name"]}/{metric}'].numpy() for p in search_prompts()}


def doc(out, vid):
    return json.loads((out / 'search' / 'variants' / f'{vid}.json').read_text())


def assert_same(got, want, msg):
    assert got.keys() == want.keys()
    for n in want:
        np.testing.assert_allclose(got[n], want[n], rtol=1e-4, atol=1e-9, err_msg=f'{msg} {n}')


@pytest.fixture(scope='module')
def searched(env, tmp_path_factory):
    out = tmp_path_factory.mktemp('out')
    run = make_run(env[0], out, '--bits', ','.join(map(str, BITS)))
    golden.run_golden(run)
    return out, search.run_search(run)


def test_search_completes_with_all_classes_and_no_joint_budget(searched):
    out, manifest = searched
    assert manifest['complete'] and not manifest['absent_classes'] and not manifest['missing_variants']
    fr = json.loads((out / 'search' / 'frontier.json').read_text())
    assert set(fr['classes']) == set(SEARCHABLE)
    assert 'not a joint budget' in fr['semantics']
    assert not (out / 'search' / 'passes').exists()
    for c, e in fr['classes'].items():
        assert set(e['bits']) == {str(b) for b in BITS}, c
        assert e['params'] > 0 and e['complete']
    assert any(o['what'] == 'mtp_fc' for o in manifest['omissions'])


@pytest.mark.parametrize('cls', SEARCHABLE)
@pytest.mark.parametrize('bits', BITS)
def test_variant_kl_equals_independent_hf_recompute(env, searched, cls, bits):
    out, _ = searched
    want = independent_kl(env, out, {cls: bits})
    assert_same(stored(out, f'{cls}@{bits}', 'kl_golden'), want, f'{cls}@{bits}')
    floor = independent_kl(env, out, {})
    if bits == 4:  # a no-op variant (class not applied) would reproduce the unquantised floor exactly
        assert any(not np.allclose(want[n], floor[n], rtol=1e-3, atol=0) for n in want), cls


def test_baseline_is_the_unquantised_fp32_forward(env, searched):
    out, _ = searched
    want = independent_kl(env, out, {})
    got = load_file(str(out / 'search' / 'baseline' / 'positions.safetensors'))
    assert_same({n: got[f'{n}/kl_golden'].numpy() for n in want}, want, 'baseline')
    base = json.loads((out / 'search' / 'baseline.json').read_text())
    assert 0.5 < base['top1_vs_golden']['macro'] <= 1.0
    assert 'kl_isolated' not in base


@pytest.mark.parametrize('vid,assign', [('router@4', {'router': 4}), ('deltanet_proj@8', {'deltanet_proj': 8}),
                                        ('lm_head@4', {'lm_head': 4})])
def test_isolated_kl_is_measured_against_the_fp32_baseline(env, searched, vid, assign):
    out, _ = searched
    want = independent_kl(env, out, assign, against={})
    assert_same(stored(out, vid, 'kl_isolated'), want, vid)


def test_top1_agreement_matches_independent_argmax(env, searched):
    out, _ = searched
    gold = golden_logits(out)
    got = hf_logits(env, {'router': 4})
    base = hf_logits(env, {})
    stored_g, stored_b = stored(out, 'router@4', 'top1_vs_golden'), stored(out, 'router@4', 'top1_vs_baseline')
    for n in got:
        np.testing.assert_array_equal(stored_g[n], (got[n].argmax(-1) == gold[n].float().argmax(-1)).numpy())
        np.testing.assert_array_equal(stored_b[n], (got[n].argmax(-1) == base[n].argmax(-1)).numpy())


def test_router_overlap_counts_only_layers_the_variant_computed(searched):
    out, manifest = searched
    layers = manifest['class_layers']
    assert layers['indexer'] == [3] and layers['engram_table'] == [1]
    ov = {v: doc(out, v)['router_overlap'] for v in ('indexer@4', 'engram_table@4', 'embedding@4', 'lm_head@4',
                                                      'router@4')}
    assert ov['lm_head@4'] is None                      # never touches a layer
    assert set(ov['indexer@4']['per_layer']) == {'3'}  # first layer holding the class: layers 0-2 alias the baseline
    assert set(ov['engram_table@4']['per_layer']) == {'1', '2', '3'}
    assert set(ov['embedding@4']['per_layer']) == {'0', '1', '2', '3'}
    assert ov['router@4']['mean'] < 1.0
    assert all(0.0 <= x <= 1.0 for o in ov.values() if o for x in o['per_layer'].values())


def test_frontier_rows_and_monotone_flag(searched):
    out, _ = searched
    fr = json.loads((out / 'search' / 'frontier.json').read_text())
    for c, e in fr['classes'].items():
        kls = [e['bits'][str(b)]['kl'] for b in BITS]
        assert e['kl_nonincreasing_in_bits'] == (kls[0] >= kls[1]), c
        for b in BITS:
            r = e['bits'][str(b)]
            assert r['effective_bits_per_weight'] == b + 0.5
            assert r['estimated_bytes'] == int(e['params'] * (b + 0.5) / 8)
            assert r['kl'] == r['kl_golden_macro']
    assert fr['noise_floor']['kl_golden_macro'] > 0
    assert fr['classes']['router']['bits']['4']['kl'] > fr['classes']['router']['bits']['8']['kl']


def test_kl_budget_recommends_the_lowest_passing_width_per_class(env, searched, tmp_path):
    src, _ = searched
    out = tmp_path / 'copy'
    shutil.copytree(src, out)
    fr = json.loads((out / 'search' / 'frontier.json').read_text())
    r4, r8 = (fr['classes']['router']['bits'][str(b)]['kl'] for b in BITS)
    budget = (r4 + r8) / 2                         # 4-bit router fails it, 8-bit router passes
    # finished variants are reused; only the frontier is rebuilt with the recommendation
    search.run_search(make_run(env[0], out, '--bits', ','.join(map(str, BITS)), '--kl-budget', repr(budget)))
    fr2 = json.loads((out / 'search' / 'frontier.json').read_text())
    assert fr2['kl_budget'] == budget
    rec = {c: e['lowest_bits_within_kl_budget'] for c, e in fr2['classes'].items()}
    assert rec['router'] == 8
    for c, e in fr2['classes'].items():
        passing = [b for b in BITS if e['bits'][str(b)]['kl'] <= budget]
        assert rec[c] == (passing[0] if passing else None), c


def test_budget_metric_isolated_switches_the_frontier_figure(env, searched, tmp_path):
    src, _ = searched
    out = tmp_path / 'copy'
    shutil.copytree(src, out)
    search.run_search(make_run(env[0], out, '--bits', ','.join(map(str, BITS)), '--budget-metric', 'isolated'))
    fr = json.loads((out / 'search' / 'frontier.json').read_text())
    row = fr['classes']['router']['bits']['4']
    assert fr['metric']['primary'] == 'isolated' and row['kl'] == row['kl_isolated_macro'] != row['kl_golden_macro']


def test_interrupted_pass_resumes_to_the_uninterrupted_result(env, tmp_path):
    root = env[0]
    args = ('--classes', 'router,indexer,embedding', '--bits', '4,8')
    full, part = tmp_path / 'full', tmp_path / 'part'
    for o in (full, part):
        golden.run_golden(make_run(root, o, *args))
    search.run_search(make_run(root, full, *args))

    real, calls = search.M.load_layer, {'n': 0}

    def dying(*a, **k):
        calls['n'] += 1
        if calls['n'] == 4 + 3:  # 4 baseline layers, then the third layer of the variant pass
            raise KeyboardInterrupt
        return real(*a, **k)

    search.M.load_layer = dying
    try:
        with pytest.raises(KeyboardInterrupt):
            search.run_search(make_run(root, part, *args))
    finally:
        search.M.load_layer = real
    progress = list((part / 'search' / 'passes').glob('*/progress.json'))
    assert len(progress) == 1 and json.loads(progress[0].read_text())['done'] == 2
    resumed = search.run_search(make_run(root, part, *args))
    assert resumed['complete'] and not (part / 'search' / 'passes').exists()
    for v in ('router@4', 'router@8', 'indexer@4', 'indexer@8', 'embedding@4', 'embedding@8'):
        a = load_file(str(full / 'search' / 'positions' / f'{v}.safetensors'))
        b = load_file(str(part / 'search' / 'positions' / f'{v}.safetensors'))
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), v
        da, db = doc(full, v), doc(part, v)
        assert da['kl_golden'] == db['kl_golden'] and da['router_overlap'] == db['router_overlap'], v


def test_completed_search_is_not_recomputed(env, searched, tmp_path):
    src, _ = searched
    out = tmp_path / 'copy'
    shutil.copytree(src, out)
    before = {p: p.stat().st_mtime_ns for p in (out / 'search' / 'variants').glob('*.json')}
    real = search.M.load_layer
    search.M.load_layer = lambda *a, **k: pytest.fail('a finished search must not stream layers again')
    try:
        search.run_search(make_run(env[0], out, '--bits', ','.join(map(str, BITS))))
    finally:
        search.M.load_layer = real
    assert before == {p: p.stat().st_mtime_ns for p in (out / 'search' / 'variants').glob('*.json')}


def test_expert_bits_quantises_routed_experts_in_baseline_and_variants(env, tmp_path):
    root = env[0]
    out = tmp_path / 'o'
    run = make_run(root, out, '--classes', 'router', '--bits', '8', '--expert-bits', '4')
    golden.run_golden(run)
    search.run_search(run)
    assert_same(stored(out, 'router@8', 'kl_golden'), independent_kl(env, out, {'router': 8}, expert_bits=4),
                'router@8 experts@4')
    base = load_file(str(out / 'search' / 'baseline' / 'positions.safetensors'))
    floor = independent_kl(env, out, {}, expert_bits=4)
    assert_same({n: base[f'{n}/kl_golden'].numpy() for n in floor}, floor, 'baseline experts@4')
    assert not np.allclose(floor['p_chat'], independent_kl(env, out, {})['p_chat'], rtol=1e-3, atol=0)
    with pytest.raises(ValueError, match='different configuration'):
        search.run_search(make_run(root, out, '--classes', 'router', '--bits', '8'))


def test_search_requires_a_matching_golden(env, tmp_path):
    with pytest.raises(FileNotFoundError, match='--stage golden'):
        search.run_search(make_run(env[0], tmp_path / 'none', '--classes', 'router', '--bits', '8'))
    out = tmp_path / 'g'
    golden.run_golden(make_run(env[0], out, '--max-prompts', '2'))
    with pytest.raises(ValueError, match='golden'):
        search.run_search(make_run(env[0], out, '--classes', 'router', '--bits', '8', '--search-prompts', 'all'))


def test_cli_rejects_unsearchable_classes_and_widths():
    with pytest.raises(SystemExit):
        cli.parse_args(['--source', 'x', '--out', 'y', '--classes', 'mtp_fc'])
    with pytest.raises(SystemExit):
        cli.parse_args(['--source', 'x', '--out', 'y', '--bits', '4,9'])
