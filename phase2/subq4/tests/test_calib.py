"""Calibration windows: balanced over domains, capped, and never sharing text with the eval prompts."""
from __future__ import annotations

import json

import numpy as np
import pytest

from phase2.subq4 import calib


def traces(tmp_path, spec):
    """spec {file stem: token count}; document i holds ids i*100000 + position, so every run is unique to it."""
    for i, (stem, n) in enumerate(sorted(spec.items())):
        (np.arange(n, dtype='<i4') + i * 100_000).tofile(tmp_path / f'{stem}.tok.i32')
    return tmp_path


def test_windows_go_round_robin_over_domains_first_windows_first_and_stop_at_the_cap(tmp_path):
    root = traces(tmp_path, {'chat-0000': 250, 'chat-0001': 120, 'code-0000': 330})
    got = calib.windows(root, window=100, per_doc=3, max_tokens=10_000)
    # code-0000's 30-token tail and chat-0001's 20-token tail are under MIN_WINDOW and dropped
    assert [d['name'] for d in got] == ['chat-0000+0', 'code-0000+0', 'chat-0001+0', 'code-0000+100', 'chat-0000+100',
                                        'code-0000+200']
    assert got[4]['ids'] == list(range(100, 200)) and got[1]['ids'][0] == 200_000
    capped = calib.windows(root, window=100, per_doc=3, max_tokens=250)
    assert [d['name'] for d in capped] == ['chat-0000+0', 'code-0000+0']


def test_a_window_sharing_a_run_with_an_eval_prompt_fails_the_selection(tmp_path):
    root = traces(tmp_path, {'chat-0000': 300, 'code-0000': 300})
    clean = {'prompts': [{'name': 'p0', 'ids': list(range(5000, 5100))},
                         {'name': 'short', 'ids': list(range(0, calib.NGRAM - 1))}]}
    (tmp_path / 'prompts.json').write_text(json.dumps(clean))
    argv = ['--traces', str(root), '--prompts', str(tmp_path / 'prompts.json'), '--out', str(tmp_path / 'w.json'),
            '--window', '100']
    assert calib.main(argv) == 0
    doc = json.loads((tmp_path / 'w.json').read_text())
    assert doc['tokens'] == 600 and doc['domains'] == {'chat': 300, 'code': 300}

    leaked = {'prompts': [{'name': 'p0', 'ids': [7, 7, 7] + list(range(100_150, 100_150 + calib.NGRAM)) + [9]}]}
    (tmp_path / 'prompts.json').write_text(json.dumps(leaked))
    with pytest.raises(SystemExit, match='code-0000\\+100'):
        calib.main(argv)
    assert calib.overlaps(calib.windows(root, window=100), leaked['prompts']) == [('code-0000+100', 'p0')]
