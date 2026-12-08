"""Golden capture: files equal an unmodified HF forward, and an interrupted run resumes to identical bytes."""
from __future__ import annotations

import copy
import hashlib
import json

import pytest
import torch
from safetensors import safe_open

from phase1.reference import cli, golden
from phase1.reference.common import build_run

from .tiny import make_tiny_checkpoint, tiny_argv, tiny_prompts


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp('src')
    tc, model, lm_head = make_tiny_checkpoint(root)
    return root, tc, model, lm_head


def run_for(root, out, *extra, prompts=None):
    return build_run(cli.parse_args(tiny_argv(root, out, *extra)), prompts=prompts or tiny_prompts())


def tensors(path):
    with safe_open(str(path), 'pt') as f:
        return {k: f.get_tensor(k) for k in f.keys()}


def hf_reference(model, tc, prompt):
    m = copy.deepcopy(model).to(torch.bfloat16)
    m.rotary_emb = type(model.rotary_emb)(config=tc)
    outs, gates = [], []
    for layer in m.layers:
        layer.register_forward_hook(lambda mod, a, out: outs.append(out.detach()))
        layer.mlp.gate.register_forward_hook(lambda mod, a, out: gates.append((out[0].detach(), out[2].detach())))
    with torch.no_grad():
        last = m(input_ids=torch.tensor([prompt['ids']])).last_hidden_state
    return outs, gates, last


def test_golden_equals_hf_forward(env, tmp_path):
    root, tc, model, lm_head = env
    run = run_for(root, tmp_path / 'out')
    manifest = golden.run_golden(run)
    gdir = tmp_path / 'out' / 'golden'
    final = tensors(gdir / 'final.safetensors')
    layers = [tensors(gdir / 'layers' / f'L{i:02d}.safetensors') for i in range(tc.num_hidden_layers)]
    for p in tiny_prompts():
        outs, gates, last = hf_reference(model, tc, p)
        for i in range(tc.num_hidden_layers):
            assert torch.equal(layers[i][f'{p["name"]}/hidden'], outs[i][0]), (p['name'], i)
            assert torch.equal(layers[i][f'{p["name"]}/router_topk'].long(), gates[i][1])
            assert torch.equal(layers[i][f'{p["name"]}/router_logits'], gates[i][0])
        assert torch.equal(final[f'{p["name"]}/mixer'], last[0])
        pos = torch.tensor(p['eval_positions'])
        want = torch.nn.functional.linear(last[0][pos], lm_head)
        assert final[f'{p["name"]}/logits'].dtype == torch.bfloat16 and final[f'{p["name"]}/logits'].shape == want.shape
        torch.testing.assert_close(final[f'{p["name"]}/logits'], want, rtol=0, atol=0)
    ple = layers[1]
    assert ple['p_chat/ple_ngram_ids'].shape == (37, 16) and ple['p_chat/ple_ngram_ids'].dtype == torch.int64
    assert 'p_chat/ple_ngram_ids' not in layers[0]
    # manifest: identities, shapes and omissions are recorded, and every file hash is real
    assert manifest['complete'] and manifest['omissions'][0]['tensors'] == 1
    for rel, rec in manifest['files'].items():
        data = (gdir / rel).read_bytes()
        assert rec['sha256'] == hashlib.sha256(data).hexdigest() and rec['bytes'] == len(data)
    assert manifest['files']['layers/L00.safetensors']['tensors']['p_chat/hidden'] == \
        {'shape': [37, 512], 'dtype': 'bfloat16'}
    assert manifest['source']['files']['config.json']['sha256']
    assert not (gdir / 'state').exists()


def test_hidden_positions_eval_keeps_only_eval_rows(env, tmp_path):
    root, *_ = env
    golden.run_golden(run_for(root, tmp_path / 'o', '--hidden-positions', 'eval', '--max-prompts', '2'))
    l0 = tensors(tmp_path / 'o' / 'golden' / 'layers' / 'L00.safetensors')
    assert l0['p_chat/hidden'].shape == (18, 512)
    assert l0['p_chat/router_logits'].shape == (37, 8)


def test_resume_after_interruption_is_byte_identical(env, tmp_path):
    root, tc, *_ = env
    full = tmp_path / 'full'
    golden.run_golden(run_for(root, full, '--max-prompts', '2'))

    part = tmp_path / 'part'
    run = run_for(root, part, '--max-prompts', '2')
    calls = {'n': 0}
    real = golden.M.load_layer

    def dying(*a, **k):
        calls['n'] += 1
        if calls['n'] == 3:
            raise KeyboardInterrupt
        return real(*a, **k)

    golden.M.load_layer = dying
    try:
        with pytest.raises(KeyboardInterrupt):
            golden.run_golden(run)
    finally:
        golden.M.load_layer = real
    assert sorted(json.loads((part / 'golden' / 'progress.json').read_text())['layers']) == ['0', '1']
    m = golden.run_golden(run_for(root, part, '--max-prompts', '2'))
    mf = json.loads((full / 'golden' / 'manifest.json').read_text())
    assert {k: v['sha256'] for k, v in m['files'].items()} == {k: v['sha256'] for k, v in mf['files'].items()}


def test_refuses_to_resume_a_different_prompt_set(env, tmp_path):
    root, *_ = env
    golden.run_golden(run_for(root, tmp_path / 'o', '--max-prompts', '2'))
    with pytest.raises(ValueError, match='different configuration'):
        golden.run_golden(run_for(root, tmp_path / 'o', '--max-prompts', '3'))


def test_rss_guard_aborts(env, tmp_path):
    root, *_ = env
    run = run_for(root, tmp_path / 'o')
    run.guard.limit = 0.001
    with pytest.raises(MemoryError, match='exceeds'):
        golden.run_golden(run)
