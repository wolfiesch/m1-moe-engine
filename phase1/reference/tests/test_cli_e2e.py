"""`run.py` as the worker runs it: a subprocess, a flattened copy of the reference directory (no parent package),
golden then search against a tiny HF-layout checkpoint with its own tokenizer, resumable, nothing written outside --out."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from .tiny import make_tiny_checkpoint, write_tiny_tokenizer

REF = Path(__file__).resolve().parents[1]
NAMES = 'math_quadratic,tool_json_extract,chat_status'          # two flagged for search, one not
CLASSES = 'router,lm_head,attn_proj'


@pytest.fixture(scope='module')
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp('src')
    make_tiny_checkpoint(root)
    write_tiny_tokenizer(root)
    return root


@pytest.fixture(scope='module')
def flat(tmp_path_factory):
    """The deployed shape: only reference/ (modules + prompts lock + run.py), no phase1 package around it."""
    dst = tmp_path_factory.mktemp('worker') / 'reference'
    shutil.copytree(REF, dst, ignore=shutil.ignore_patterns('tests', '__pycache__'))
    return dst


def run(script: Path, source: Path, out: Path, *extra: str, cwd: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    env.update(HF_HUB_OFFLINE='1', USE_HUB_KERNELS='NO', OMP_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
    cmd = [sys.executable, str(script), '--source', str(source), '--out', str(out), '--allow-unpinned-tokenizer',
           '--rss-limit-gib', '64', '--prompt-names', NAMES, *extra]
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=600, check=False)


def tree(root: Path) -> dict[str, tuple[int, int]]:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(root.rglob('*'))
            if p.is_file()}


def test_flat_worker_layout_runs_golden_then_search_and_resumes(source, flat, tmp_path):
    out = tmp_path / 'reference-output'
    cwd = tmp_path / 'elsewhere'
    cwd.mkdir()
    before_src = tree(source)

    g = run(flat / 'run.py', source, out, '--stage', 'golden', cwd=cwd)
    assert g.returncode == 0, g.stdout[-3000:] + g.stderr[-3000:]
    gman = json.loads((out / 'golden' / 'manifest.json').read_text())
    assert gman['complete'] and gman['format'] == 'm1-golden-v1'
    assert gman['prompt_set']['lock_verified'] is False                 # synthetic tokenizer is not the pinned one
    assert {p['name'] for p in gman['prompt_set']['prompts']} == set(NAMES.split(','))
    with safe_open(str(out / 'golden' / 'final.safetensors'), 'pt') as f:
        for n in NAMES.split(','):
            logits, pos = f.get_tensor(f'{n}/logits'), f.get_tensor(f'{n}/eval_positions')
            assert logits.dtype == torch.bfloat16 and logits.shape == (len(pos), 544), (n, logits.shape)
            assert torch.isfinite(logits.float()).all()
    assert (out / 'golden' / 'layers' / 'L00.safetensors').exists()

    s = run(flat / 'run.py', source, out, '--stage', 'search', '--classes', CLASSES, '--bits', '4,8',
            '--checkpoint-seconds', '0', cwd=cwd)
    assert s.returncode == 0, s.stdout[-3000:] + s.stderr[-3000:]
    fr = json.loads((out / 'search' / 'frontier.json').read_text())
    assert set(fr['classes']) == set(CLASSES.split(','))
    for c, rec in fr['classes'].items():
        assert set(rec['bits']) == {'4', '8'}, c
        assert rec['bits']['8']['kl'] <= rec['bits']['4']['kl'], c      # wider is never worse on the same weights
        assert rec['bits']['4']['kl'] > 0, c
    assert 'noise_floor' in fr
    sman = json.loads((out / 'search' / 'manifest.json').read_text())
    assert sman['complete'] and sman['missing_variants'] == []

    # resume: re-running either stage on a finished --out does no work and rewrites nothing
    snap = tree(out)
    g2 = run(flat / 'run.py', source, out, '--stage', 'golden', cwd=cwd)
    s2 = run(flat / 'run.py', source, out, '--stage', 'search', '--classes', CLASSES, '--bits', '4,8', cwd=cwd)
    assert g2.returncode == 0 and s2.returncode == 0, g2.stderr[-2000:] + s2.stderr[-2000:]
    assert tree(out) == snap
    assert tree(source) == before_src                                    # the pinned source is read-only here


def test_the_package_import_path_and_the_flat_path_give_identical_frontiers(source, flat, tmp_path):
    flat_out, pkg_out = tmp_path / 'flat', tmp_path / 'pkg'
    for out, script in ((flat_out, flat / 'run.py'), (pkg_out, REF / 'run.py')):
        r = run(script, source, out, '--stage', 'all', '--classes', 'router', '--bits', '4', '--max-prompts', '2',
                cwd=tmp_path)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    a = json.loads((flat_out / 'search' / 'frontier.json').read_text())
    b = json.loads((pkg_out / 'search' / 'frontier.json').read_text())
    assert a['classes'] == b['classes']


def test_refuses_a_tokenizer_other_than_the_pinned_one(source, flat, tmp_path):
    out = tmp_path / 'o'
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    env.update(HF_HUB_OFFLINE='1', USE_HUB_KERNELS='NO')
    cmd = [sys.executable, str(flat / 'run.py'), '--source', str(source), '--out', str(out), '--stage', 'prompts']
    r = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode != 0 and 'not the tokenizer the prompt lock' in r.stderr
    assert not (out / 'prompts.json').exists()
