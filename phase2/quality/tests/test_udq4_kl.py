"""UD-Q4_K_XL reducer: vocabulary-table equivalence, record framing, KL/top-1 reduction, coverage, determinism, report."""
from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from phase2.bitplane.quality_gate import row_kl
from phase2.quality import udq4_kl as ud

V = 16


# ---- vocabulary table -------------------------------------------------------------------------------------------------
def gpt2_text(b: bytes) -> bytes:
    b2u = {v: k for k, v in ud.gpt2_unicode_to_byte().items()}
    return ''.join(b2u[x] for x in b).encode()


def test_gpt2_byte_map_is_a_bijection_over_all_bytes():
    m = ud.gpt2_unicode_to_byte()
    assert len(m) == 256 and sorted(m.values()) == list(range(256))
    assert m['Ġ'] == 0x20 and m['Ċ'] == 0x0A


def test_vocab_equivalence_accepts_same_table_and_flags_every_kind_of_difference():
    ranks = {b'a': 0, b' the': 1, b'\xe2\x82': 2}
    added = {3: '<|im_start|>'}
    llama = {0: (b'a', 0), 1: (gpt2_text(b' the'), 0), 2: (gpt2_text(b'\xe2\x82'), 0), 3: (b'<|im_start|>', 8), 4: (b'[PAD4]', 2), 5: (b'[PAD5]', 2)}
    ok = ud.vocab_equivalence(6, llama, ranks, added)
    assert ok['equal'] and (ok['base_equal'], ok['named_special_equal'], ok['padding_labelled_equal']) == (3, 1, 2)
    assert ok['n_assigned_ids'] == 4 and ok['n_padding_slots'] == 2 and ok['padding_attr_counts'] == {'2': 2}
    swapped = dict(llama)
    swapped[0], swapped[1] = llama[1], llama[0]
    bad = ud.vocab_equivalence(6, swapped, ranks, added)
    assert not bad['equal'] and {m['id'] for m in bad['mismatches_first_20']} == {0, 1}
    assert bad['llama_table_sha256'] != ok['llama_table_sha256'] and bad['expected_table_sha256'] == ok['expected_table_sha256']
    renamed = {**llama, 3: (b'<|im_end|>', 8)}
    assert [m['id'] for m in ud.vocab_equivalence(6, renamed, ranks, added)['mismatches_first_20']] == [3]
    # a padding slot that is a real token on the GGUF side (or labelled for another id) is a difference, not padding
    real = {**llama, 5: (b'<|extra|>', 8)}
    assert [m['id'] for m in ud.vocab_equivalence(6, real, ranks, added)['mismatches_first_20']] == [5]
    assert [m['id'] for m in ud.vocab_equivalence(6, {**llama, 4: (b'[PAD5]', 2)}, ranks, added)['mismatches_first_20']] == [4]
    assert not ud.vocab_equivalence(6, {k: v for k, v in llama.items() if k != 4}, ranks, added)['equal']
    assert not ud.vocab_equivalence(3, {k: v for k, v in llama.items() if k < 3}, ranks, added)['equal']   # GGUF narrower than the oracle


# ---- stream framing ----------------------------------------------------------------------------------------------------
def frame(rows, done=None):
    out = io.BytesIO()
    for pi, pos, row in rows:
        out.write(ud.HDR.pack(ud.MAGIC_ROW, pi, pos, len(row)) + np.asarray(row, '<f4').tobytes())
    out.write(struct.pack('<II', ud.MAGIC_DONE, len(rows) if done is None else done))
    out.seek(0)
    return out


def test_read_records_round_trip_and_integrity():
    rows = [(0, 3, np.arange(V)), (1, 5, -np.arange(V))]
    got = list(ud.read_records(frame(rows), V))
    assert [(g[0], g[1]) for g in got] == [(0, 3), (1, 5)]
    assert np.array_equal(np.frombuffer(got[1][2], '<f4'), -np.arange(V, dtype='<f4'))
    with pytest.raises(ValueError, match='DONE says'):
        list(ud.read_records(frame(rows, done=3), V))
    with pytest.raises(ValueError, match='row width'):
        list(ud.read_records(frame(rows), V + 1))
    cut = frame(rows)
    cut = io.BytesIO(cut.getvalue()[:-30])
    with pytest.raises(EOFError):
        list(ud.read_records(cut, V))
    with pytest.raises(EOFError, match='DONE'):
        list(ud.read_records(io.BytesIO(frame(rows).getvalue()[:-8]), V))


# ---- reduction ---------------------------------------------------------------------------------------------------------
def golden_and_candidate(rng, n_eval, noise=0.3):
    g = torch.from_numpy(rng.normal(0, 3, (n_eval, V)).astype(np.float32)).to(torch.bfloat16)
    cand = (g.float().numpy() + rng.normal(0, noise, (n_eval, V))).astype(np.float32)
    return g, cand


def test_reducer_matches_independent_numpy_kl_and_top1_and_marks_nonfinite():
    rng = np.random.default_rng(1)
    g, cand = golden_and_candidate(rng, 6)
    cand[5, 2] = np.nan
    entries = [{'name': 'p', 'eval_positions': [2, 3, 4, 7, 8, 11]}]
    red = ud.Reducer(entries, lambda n: g, V)
    for k, pos in enumerate(entries[0]['eval_positions']):
        raw = cand[k].tobytes()
        red.feed(0, pos, raw, ud.HDR.pack(ud.MAGIC_ROW, 0, pos, V))
    r = red.rows[0]
    for k in range(5):
        assert r['kl'][k] == pytest.approx(row_kl(g[k].float().numpy(), cand[k]), abs=1e-12)
        assert r['top1'][k] == (int(np.argmax(cand[k])) == int(torch.argmax(g[k].float())))
        assert r['row_sha256'][k] == hashlib.sha256(cand[k].tobytes()).hexdigest()
    assert r['finite'] == [True] * 5 + [False] and np.isnan(r['kl'][5])
    lock = [{'name': 'p', 'n_eval_positions': 6}]
    cov = red.coverage(lock)
    assert not cov['complete'] and cov['non_finite_rows'] == 1 and cov['positions_with_rows'] == 6
    with pytest.raises(ValueError, match='unexpected row'):
        red.feed(0, 99, cand[0].tobytes(), b'')


def test_reducer_reports_probability_mass_on_padding_columns_without_masking_them():
    rng = np.random.default_rng(3)
    g, cand = golden_and_candidate(rng, 3)
    entries = [{'name': 'p', 'eval_positions': [0, 1, 2]}]
    red = ud.Reducer(entries, lambda n: g, V, V - 3)
    for k in range(3):
        red.feed(0, k, cand[k].tobytes(), ud.HDR.pack(ud.MAGIC_ROW, 0, k, V))
    r = red.rows[0]
    for k in range(3):
        pg = torch.softmax(g[k].double(), -1)[V - 3:].sum().item()
        pc = torch.softmax(torch.from_numpy(cand[k]).double(), -1)[V - 3:].sum().item()
        assert r['pad_mass_golden'][k] == pytest.approx(pg, rel=1e-9) and r['pad_mass_candidate'][k] == pytest.approx(pc, rel=1e-9)
        assert r['kl'][k] == pytest.approx(row_kl(g[k].float().numpy(), cand[k]), abs=1e-12)   # KL still over all columns


def test_reducer_rejects_out_of_order_position_and_missing_prompt_is_not_complete():
    rng = np.random.default_rng(2)
    g, cand = golden_and_candidate(rng, 2)
    entries = [{'name': 'p', 'eval_positions': [1, 2]}, {'name': 'q', 'eval_positions': [1]}]
    red = ud.Reducer(entries, lambda n: g, V)
    with pytest.raises(ValueError):
        red.feed(0, 2, cand[0].tobytes(), b'')
    red.feed(0, 1, cand[0].tobytes(), ud.HDR.pack(ud.MAGIC_ROW, 0, 1, V))
    red.feed(0, 2, cand[1].tobytes(), ud.HDR.pack(ud.MAGIC_ROW, 0, 2, V))
    cov = red.coverage([{'name': 'p', 'n_eval_positions': 2}, {'name': 'q', 'n_eval_positions': 1}])
    assert cov['prompts_with_rows'] == 1 and not cov['complete']


# ---- end to end through a stub stream binary ----------------------------------------------------------------------------
STUB = '''#!{python}
import json, os, struct, sys
import numpy as np
a = sys.argv
prompts = a[a.index('--prompts') + 1]
rows = np.load(os.environ['STUB_ROWS'])
lines = open(prompts).read().split('\\n')
n = int(lines[1])
out, written = sys.stdout.buffer, 0
for pi in range(n):
    name, nt, ne = lines[2 + 3 * pi].split()
    pos = [int(x) for x in lines[4 + 3 * pi].split()]
    base = rows[name.split('#')[0]].copy()
    if os.environ.get('STUB_JITTER') and name.endswith('#repeat'):
        base += 1e-3
    for k, p in enumerate(pos):
        if os.environ.get('STUB_NAN') and name == os.environ['STUB_NAN'] and k == 1:
            base[k, 0] = np.nan
        out.write(struct.pack('<IIII', 0x31574F52, pi, p, base.shape[1]) + base[k].astype('<f4').tobytes())
        written += 1
    out.flush()
    sys.stderr.write(json.dumps({{'event': 'prompt', 'index': pi, 'name': name, 'n_tokens': int(nt), 'n_eval': int(ne), 'decode_seconds': 0.5}}) + '\\n')
out.write(struct.pack('<II', 0x454E4F44, written))
out.flush()
'''

PROMPTS = [  # name, domain, search, n_tokens, eval positions
    ('chat_status', 'chat', True, 12, [3, 4, 5, 9]),
    ('code_a', 'code', True, 10, [2, 3, 4]),
    ('chat_b', 'chat', False, 9, [1, 2, 6]),
    ('code_b', 'code', False, 11, [4, 5, 6, 7, 8]),
]


@pytest.fixture
def world(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    gdir = tmp_path / 'golden-dir'
    (gdir / 'golden').mkdir(parents=True)
    tensors, cand = {}, {}
    prompts, lock = [], []
    for name, dom, search, nt, ev in PROMPTS:
        g, c = golden_and_candidate(rng, len(ev), 0.5)
        tensors[f'{name}/logits'] = g.contiguous()
        cand[name] = c
        prompts.append({'name': name, 'domain': dom, 'search': search, 'ids': [int(x) for x in rng.integers(0, V, nt)], 'eval_positions': ev})
        lock.append({'name': name, 'domain': dom, 'search': search, 'n_tokens': nt, 'n_eval_positions': len(ev)})
    save_file(tensors, str(gdir / 'golden' / 'final.safetensors'))
    (gdir / 'golden' / 'manifest.json').write_text('{"m": 1}')
    (gdir / 'prompts.json').write_text(json.dumps({'prompts': prompts}))
    lockp = tmp_path / 'lock.json'
    lockp.write_text(json.dumps({'prompts': lock}))
    np.savez(tmp_path / 'stub_rows.npz', **cand)
    monkeypatch.setenv('STUB_ROWS', str(tmp_path / 'stub_rows.npz'))
    monkeypatch.setattr(ud, 'N_VOCAB', V)
    monkeypatch.setattr(ud, 'LOCK', lockp)
    binary = tmp_path / 'stub'
    binary.write_text(STUB.format(python=sys.executable))
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    mdir = tmp_path / 'models'
    mdir.mkdir()
    for n in ud.SHARD_NAMES:
        (mdir / n).write_bytes(b'x' * 8)
    code = {'udq4_kl_py_sha256': ud.sha_file(ud.__file__), 'phase1_metrics_sha256': ud.sha_file(ud.REPO / 'phase1/reference/metrics.py'),
            'quality_gate_sha256': ud.sha_file(ud.REPO / 'phase2/bitplane/quality_gate.py'),
            'gguf_identity_py_sha256': ud.sha_file(Path(ud.__file__).with_name('gguf_identity.py'))}
    pre = {'format': ud.FORMAT, 'status': 'frozen',
           'subject': {'shards': [{'name': n, 'bytes': 8} for n in ud.SHARD_NAMES]},
           'runtime': {'tool_binary_sha256': ud.sha_file(binary), 'invocation': {'threads': 2, 'n_batch': 64}},
           'reference': {'golden_manifest_sha256': ud.sha_file(gdir / 'golden' / 'manifest.json'),
                         'golden_final_sha256': ud.sha_file(gdir / 'golden' / 'final.safetensors'),
                         'prompts_sha256': ud.sha_file(gdir / 'prompts.json'), 'prompt_lock_sha256': ud.sha_file(lockp)},
           'tokenizer_equivalence_receipt': {'table_equal': True, 'table_mismatches': 0, 'retokenisation_identical': 4, 'assigned_ids': V - 2, 'padding_slots': 2},
           'identity_receipt': {'fields_compared': 30, 'all_equal': True, 'hf_config_matches_golden_source': True, 'hf_config_sha256': 'c' * 64,
                                'golden_source_config_sha256': 'c' * 64, 'architecture': 'qwen4exp', 'sha256': 'd' * 64},
           'code': code}
    prep = tmp_path / 'prereg.json'
    ud.write_json(prep, pre)
    base = {}
    for p in lock:
        n = p['n_eval_positions']
        base[f'kl_g/q4/{p["name"]}'] = rng.exponential(0.3, n)
        base[f'top1_g/q4/{p["name"]}'] = rng.random(n) > 0.2
    np.savez(tmp_path / 'base.npz', **base)
    monkeypatch.setattr(ud, 'BASE_FINAL', tmp_path / 'base.npz')
    return dict(g=gdir, lock=lock, cand=cand, tensors=tensors, binary=binary, mdir=mdir, prereg=prep, tmp=tmp_path)


def run_args(w, out):
    return ['run', '--golden', str(w['g']), '--model-dir', str(w['mdir']), '--binary', str(w['binary']), '--lib-dir', str(w['tmp']),
            '--out', str(out), '--prereg', str(w['prereg']), '--threads', '2', '--n-batch', '64', '--min-free-gib', '0']


def test_run_reduces_every_row_and_reports_absolute_and_paired(world, capsys):
    out = world['tmp'] / 'out'
    assert ud.main(run_args(world, out)) == 0
    meta = json.loads((out / 'udq4-run-meta.json').read_text())
    assert meta['coverage']['complete'] and meta['rows_reduced'] == 15 + 4
    assert meta['determinism']['bitwise_identical'] and meta['determinism']['max_abs_delta_logit'] == 0.0
    assert meta['independent_kl_check']['max_abs_diff_numpy_vs_torch_kl'] < 1e-12
    arr = np.load(out / 'udq4-final.npz')
    for p in world['lock']:
        exp = [row_kl(world['tensors'][f'{p["name"]}/logits'].float().numpy()[k], world['cand'][p['name']][k]) for k in range(p['n_eval_positions'])]
        assert np.allclose(arr[f'kl_g/udq4/{p["name"]}'], exp, atol=1e-12)
    pos = json.loads((out / 'udq4-positions.json').read_text())
    assert pos['prompts']['code_b']['position'] == [4, 5, 6, 7, 8]
    assert len(pos['repeat_pass']['rows']) == 4
    rows_dir = out / 'ud_logit_rows'
    idx = json.loads((rows_dir / 'index.json').read_text())
    payload = (rows_dir / 'payload.bin').read_bytes()
    first = world['cand']['chat_b'][0]
    case = next(c for c in idx['cases'] if c['name'] == 'chat_b')
    assert payload[case['offset']:case['offset'] + case['bytes']] == first.astype('<f4').tobytes()
    assert case['sha256'] == hashlib.sha256(first.tobytes()).hexdigest()
    assert ud.main(['report', '--run-dir', str(out), '--prereg', str(world['prereg'])]) == 0
    rec = json.loads((out / 'udq4-receipt.json').read_text())
    assert rec['status'] == 'measured' and rec['gating'].startswith('NONE')
    macro = np.mean([arr[f'kl_g/udq4/{p["name"]}'].mean() for p in world['lock']])
    assert rec['absolute']['kl']['macro'] == pytest.approx(macro)
    assert rec['padding_columns']['slots'] == 2 and 0 <= rec['padding_columns']['golden_mass']['max'] <= 1
    base = np.load(world['tmp'] / 'base.npz')
    assert rec['paired_basepack_minus_ud']['macro']['delta'] == pytest.approx(
        np.mean([base[f'kl_g/q4/{p["name"]}'].mean() for p in world['lock']]) - macro)
    assert 'UD-Q4_K_XL' in (out / 'udq4-receipt.md').read_text()


def test_nonfinite_row_blocks_the_headline_and_is_reported_partial(world):
    out = world['tmp'] / 'out'
    os.environ['STUB_NAN'] = 'code_a'
    try:
        assert ud.main(run_args(world, out)) == 1
    finally:
        del os.environ['STUB_NAN']
    meta = json.loads((out / 'udq4-run-meta.json').read_text())
    assert meta['coverage']['non_finite_rows'] == 1 and not meta['coverage']['complete']
    assert not (out / 'udq4-final.npz').exists() and (out / 'udq4-partial.npz').exists()
    assert ud.main(['report', '--run-dir', str(out), '--prereg', str(world['prereg'])]) == 1
    assert json.loads((out / 'udq4-receipt.json').read_text())['status'] == 'partial'
    assert 'absolute' not in json.loads((out / 'udq4-receipt.json').read_text())


def test_repeat_pass_difference_is_reported_as_noise_not_hidden(world):
    out = world['tmp'] / 'out'
    os.environ['STUB_JITTER'] = '1'
    try:
        assert ud.main(run_args(world, out)) == 0
    finally:
        del os.environ['STUB_JITTER']
    det = json.loads((out / 'udq4-run-meta.json').read_text())['determinism']
    assert not det['bitwise_identical'] and det['max_abs_delta_logit'] == pytest.approx(1e-3, rel=1e-3) and det['max_kl_pass1_vs_pass2'] > 0


def test_run_refuses_changed_inputs(world):
    out = world['tmp'] / 'out'
    (world['g'] / 'golden' / 'manifest.json').write_text('{"m": 2}')
    with pytest.raises(ValueError, match='golden_manifest_sha256'):
        ud.main(run_args(world, out))
    (world['g'] / 'golden' / 'manifest.json').write_text('{"m": 1}')
    world['binary'].write_text(world['binary'].read_text() + '\n# changed\n')
    with pytest.raises(ValueError, match='binary'):
        ud.main(run_args(world, out))
    pre = json.loads(world['prereg'].read_text())
    pre['status'] = 'incompatible'
    ud.write_json(world['prereg'], pre)
    with pytest.raises(ValueError, match='not `frozen`'):
        ud.main(run_args(world, out))


def test_prereg_is_immutable_and_sidecar_is_checked(world):
    side = world['tmp'] / 'p2.json'
    ud.write_json(side, {'format': ud.FORMAT})
    (world['tmp'] / 'p2.json.sha256').write_text('0' * 64 + '  p2.json\n')
    with pytest.raises(ValueError, match='sidecar'):
        ud.check_prereg(side)
    with pytest.raises(ValueError, match='expected'):
        ud.check_prereg(world['prereg'], 'f' * 64)
    ns = ud.build_parser().parse_args(['prereg', '--golden', '.', '--tokenizer-equivalence', '.', '--gguf-sha256', '.', '--gguf-identity', '.', '--model-dir', '.',
                                       '--binary', '.', '--lib-dir', '.', '--cli-version', 'x', '--compile-cmd', 'y', '--out', str(world['prereg'])])
    with pytest.raises(FileExistsError):
        ud.cmd_prereg(ns)
