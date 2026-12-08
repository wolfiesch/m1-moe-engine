"""The CLI end to end on a tiny checkpoint, against an independent oracle: an unmodified HF `Qwen4MoeTextModel` whose
weights are replaced by the Phase 1 reference quantiser's fake-quant of the BF16 source (bits taken from the pack plan).
Both the exact-q4 variant and a variant that serves the bottom expert slot from hi2 must reproduce the oracle's KL."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from phase1.reference import quant as Q
from phase1.reference.metrics import kl_from_logp, log_softmax64
from phase1.reference.tests.tiny import make_tiny_checkpoint, write_tiny_tokenizer
from phase2.bitplane.run import load_prompts

ROOT = Path(__file__).resolve().parents[3]
NAMES = 'math_quadratic,tool_json_extract,chat_status'


def run(cmd: list[str], cwd: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    env.update(HF_HUB_OFFLINE='1', USE_HUB_KERNELS='NO', OMP_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
    r = subprocess.run([sys.executable, *cmd], cwd=cwd, env=env, capture_output=True, text=True, timeout=900, check=False)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


class OracleExperts(nn.Module):
    """Per-token expert loop; slot `miss_slot` (when not None) is served from the hi2 midpoint decode."""

    def __init__(self, ex, miss_slot):
        super().__init__()
        self.miss_slot = miss_slot
        self.q4 = [(Q.fake_quant(g, 4), Q.fake_quant(d, 4)) for g, d in zip(ex.gate_up_proj, ex.down_proj)]
        self.hi2 = [(self.mid(g), self.mid(d)) for g, d in zip(ex.gate_up_proj, ex.down_proj)]

    @staticmethod
    def mid(w):
        q, s, b = Q.quantize_affine(w, 4)
        v = (4 * (q >> 2).float() + 1.5).reshape(*q.shape[:-1], -1, Q.GROUP)
        return (v * s.float().unsqueeze(-1) + b.float().unsqueeze(-1)).reshape(q.shape)

    def forward(self, x, idx, w):
        out = torch.zeros_like(x)
        for t in range(x.shape[0]):
            for s in range(idx.shape[1]):
                gu, dn = (self.hi2 if s == self.miss_slot else self.q4)[int(idx[t, s])]
                g, u = (x[t] @ gu.T).chunk(2)
                out[t] += (torch.nn.functional.silu(g) * u @ dn.T) * w[t, s]
        return out


def oracle_logits(model, tc, lm_head, bits: dict[str, int], ids: list[int], miss_slot):
    m = copy.deepcopy(model).float()
    with torch.no_grad():
        for name, p in m.named_parameters():
            cls = Q.classify(f'model.language_model.{name}')
            if cls is not None:
                p.copy_(Q.fake_quant(p, bits[cls]))
        for layer in m.layers:
            layer.mlp.experts = OracleExperts(layer.mlp.experts, miss_slot)
        last = m(input_ids=torch.tensor([ids])).last_hidden_state[0]
        return last @ Q.fake_quant(lm_head.float(), bits['lm_head']).T


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    base = tmp_path_factory.mktemp('bitplane')
    src = base / 'src'
    tc, model, lm_head = make_tiny_checkpoint(src)
    write_tiny_tokenizer(src)
    run(['convert.py', '--source', str(src), '--out', str(base / 'packed'), '--jobs', '2', '--min-free-gib', '0'],
        ROOT / 'phase1' / 'pack')
    ref = base / 'reference-output'
    run([str(ROOT / 'phase1' / 'reference' / 'run.py'), '--source', str(src), '--out', str(ref),
         '--allow-unpinned-tokenizer', '--rss-limit-gib', '64', '--prompt-names', NAMES, '--stage', 'golden'], base)
    manifest = json.loads((base / 'packed' / 'manifest.json').read_text())
    _, prompts = load_prompts(ref, [])
    cases = [{'name': p['name'], 'eval_position': p['eval_positions'][0], 'prefix_token_count': p['eval_positions'][0] + 1,
              'vocab': tc.vocab_size} for p in prompts]
    index = base / 'index.json'
    index.write_text(json.dumps({'format': 'q4-golden-logit-rows-v1', 'pack_id': manifest['pack_id'], 'cases': cases}))
    out = base / 'out'
    run(['-m', 'phase2.bitplane.run', '--pack', str(base / 'packed'), '--golden', str(ref), '--config-dir', str(src),
         '--out', str(out), '--variants', 'q4,rank:1', '--min-free-gib', '0', '--rss-limit-gib', '64', '--threads', '4',
         '--bootstrap', '50', '--logit-rows-index', str(index)], ROOT)
    bits = {t['class']: t['bits'] for t in manifest['resident']['tensors'] if t['storage'] == 'affine'}
    bits['engram_table'] = manifest['engram'][0]['geometry']['bits']
    return dict(tc=tc, model=model, lm_head=lm_head, bits=bits, prompts=prompts, ref=ref, out=out, cases=cases)


def golden_rows(ref: Path, name: str) -> torch.Tensor:
    from safetensors import safe_open
    with safe_open(str(ref / 'golden' / 'final.safetensors'), 'pt') as f:
        return f.get_tensor(f'{name}/logits')


@pytest.mark.parametrize('variant,miss_slot', [('q4', None), ('rank_1', 1)])
def test_variant_kl_matches_the_independent_hf_oracle(built, variant, miss_slot):
    z = np.load(built['out'] / 'final.npz')
    for p in built['prompts']:
        lg = oracle_logits(built['model'], built['tc'], built['lm_head'], built['bits'], p['ids'], miss_slot)
        pos = torch.tensor(p['eval_positions'])
        lp_g = log_softmax64(golden_rows(built['ref'], p['name']).float())
        want = kl_from_logp(lp_g, log_softmax64(lg[pos])).numpy()
        np.testing.assert_allclose(z[f'kl_g/{variant}/{p["name"]}'], want, rtol=2e-3, atol=2e-5, err_msg=p['name'])


def test_q4_logit_rows_are_the_exact_q4_logits_of_the_first_eval_positions(built):
    d = built['out'] / 'q4_logit_rows'
    index = json.loads((d / 'index.json').read_text())
    payload = (d / 'payload.bin').read_bytes()
    assert index['format'] == 'q4-cpu-logit-rows-fp32-v1' and [c['name'] for c in index['cases']] == \
        [c['name'] for c in built['cases']]
    assert len(payload) == len(built['cases']) * built['tc'].vocab_size * 4
    import hashlib
    for c, p in zip(index['cases'], built['prompts']):
        row = np.frombuffer(payload[c['offset']:c['offset'] + c['bytes']], dtype='<f4')
        assert hashlib.sha256(row.tobytes()).hexdigest() == c['sha256'] and c['dtype'] == 'FP32'
        lg = oracle_logits(built['model'], built['tc'], built['lm_head'], built['bits'], p['ids'], None)
        np.testing.assert_allclose(row, lg[p['eval_positions'][0]].numpy(), rtol=1e-3, atol=2e-4, err_msg=c['name'])
        assert c['argmax'] == int(row.argmax()) and c['eval_position'] == p['eval_positions'][0]
