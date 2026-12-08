"""Joint-quality gate: pack identity, paired criteria, tier verdicts, frozen-tolerance guard, row integrity, identical-pack label."""
from __future__ import annotations

import copy
import gzip
import hashlib
import json

import numpy as np
import pytest

from phase2.bitplane import quality_gate as qg

NAMES = ['a', 'b', 'c', 'd']
LOCK = [{'name': 'a', 'domain': 'chat', 'search': True, 'n_eval_positions': 200},
        {'name': 'b', 'domain': 'code', 'search': True, 'n_eval_positions': 200},
        {'name': 'c', 'domain': 'chat', 'search': False, 'n_eval_positions': 200},
        {'name': 'd', 'domain': 'code', 'search': False, 'n_eval_positions': 200}]


def population(rng, scale=1.0, wrong_rate=0.1):
    kl = {n: rng.exponential(0.08, 200) * scale for n in NAMES}
    top1 = {n: rng.random(200) > wrong_rate for n in NAMES}
    return {'kl': kl, 'top1': top1}


def manifest(pack_id='base', bits=4, expert_crc=7, source_rev='r1', engram_crc=3):
    return {
        'pack_id': pack_id,
        'source': {'repo': 'm/x', 'revision': source_rev, 'config_sha256': 'c', 'index_sha256': 'i', 'index_total_size': 10},
        'quant': {'expert_bits': 4, 'classes': {'attn_proj': bits}},
        'resident': {'sha256': f'res-{bits}', 'bytes': 1000 + 10 * bits,
                     'tensors': [{'name': 'q', 'class': 'attn_proj', 'storage': 'affine', 'bits': bits, 'shape': [4, 4], 'crc32': bits,
                                  'planes': {'q': [0, 8 * bits], 'scale': [64, 4]}},
                                 {'name': 'e', 'class': 'embedding', 'storage': 'affine', 'bits': 4, 'shape': [4, 4], 'crc32': 9,
                                  'planes': {'q': [128, 8]}}]},
        'experts': {'geometry': {'g': 1}, 'first_offset': 4096,
                    'files': [{'layer': 0, 'mtp': False, 'bytes': 100, 'blob_crc32': [expert_crc]},
                              {'layer': 1, 'mtp': False, 'bytes': 100, 'blob_crc32': [5]}]},
        'engram': [{'layer': 1, 'bytes': 50, 'crc32': engram_crc}],
    }


def test_identity_reports_changed_class_and_expert_layers():
    base = manifest()
    same = qg.pack_identity(base, manifest(pack_id='cand'))
    assert same['identical'] and not same['classes_changed']  # pack_id alone does not make a different pack

    cand = qg.pack_identity(base, manifest(pack_id='cand', bits=6, expert_crc=8))
    assert not cand['identical']
    assert set(cand['classes_changed']) == {'attn_proj'}
    assert cand['classes_changed']['attn_proj']['bits_base'] == [4] and cand['classes_changed']['attn_proj']['bits_cand'] == [6]
    assert cand['experts'] == {'identical': False, 'changed_layers': [0]}
    assert cand['same_bf16_source']

    other = qg.pack_identity(base, manifest(pack_id='cand', source_rev='r2'))
    assert not other['same_bf16_source'] and not other['identical']
    assert not qg.pack_identity(base, manifest(engram_crc=4))['identical']


def test_size_report_rounds_lost_slots_up_and_flags_12gb_overflow():
    base, cand = manifest(), manifest(bits=6)
    spec = {'low_plane_bytes': 8, 'plan_table_slots_after_resident': {'16GB': 100, '12GB': 2}}
    s = qg.size_report(base, cand, spec)
    assert s['delta_resident_bytes'] == 20 and s['low_slot_delta'] == -3          # ceil(20 / 8)
    assert s['budget_rows']['12GB'] == {'plan_table_slots_after_resident': 2, 'slots_after_candidate_resident': -1, 'fits': False}
    assert s['budget_rows']['16GB']['slots_after_candidate_resident'] == 97 and s['exceeds_12GB_row']
    smaller = qg.size_report(cand, base, spec)
    assert smaller['low_slot_delta'] == 2 and not smaller['exceeds_12GB_row']      # floor(20 / 8) slots gained


def test_exact_sign_p_matches_binomial():
    assert qg.exact_sign_p(0, 0) == 1.0
    assert qg.exact_sign_p(5, 0) == pytest.approx(2 / 32)
    assert qg.exact_sign_p(3, 3) == 1.0
    assert qg.exact_sign_p(1, 7) == pytest.approx(2 * (1 + 8) / 256)


def verdict(base, cand, data_ok=True):
    p = qg.paired(base, cand, LOCK, 400, 0)
    return p, qg.evaluate(p, qg.CRITERIA, data_ok)


def test_tiers_regress_non_regress_improve():
    rng = np.random.default_rng(1)
    base = population(rng)
    noisy = {'kl': {n: v * (1 + rng.normal(0, 0.01, v.shape)) for n, v in base['kl'].items()}, 'top1': base['top1']}
    p, v = verdict(base, noisy)
    assert v['tier'] == 'non_regressing' and all(v['checks'].values())

    better = {'kl': {n: v * 0.8 for n, v in base['kl'].items()}, 'top1': base['top1']}
    p, v = verdict(base, better)
    assert v['tier'] == 'improves' and p['subsets']['heldout']['macro_delta'] < 0 and p['macro']['delta'] < 0

    # one prompt gets 0.06 worse: macro barely moves but the worst-prompt tolerance (0.05) fails
    worse_one = copy.deepcopy(noisy)
    worse_one['kl']['d'] = base['kl']['d'] + 0.06
    p, v = verdict(base, worse_one)
    assert v['tier'] == 'regresses' and not v['checks']['worst_prompt_added_kl'] and v['worst_prompt'] == 'd'
    assert p['prompt_tails']['prompts_worse_by_gt_0.05'] == 1

    # an uniformly better KL with a top-1 drop of 2 pp is not an improvement and fails the top-1 tolerance
    flipped = {'kl': better['kl'], 'top1': {n: a.copy() for n, a in base['top1'].items()}}
    for n in NAMES:
        flipped['top1'][n][np.flatnonzero(base['top1'][n])[:4]] = False       # 4 / 200 positions each
    p, v = verdict(base, flipped)
    assert not v['checks']['macro_top1_drop_pp'] and v['tier'] == 'regresses'
    assert p['top1']['flips_to_wrong'] == 16 and p['top1']['flips_to_right'] == 0 and p['top1']['exact_sign_p'] < 1e-3

    assert verdict(base, noisy, data_ok=False)[1]['tier'] == 'regresses'


def test_tail_checks_catch_what_the_macro_hides():
    rng = np.random.default_rng(2)
    base = population(rng)
    cand = {'kl': {n: v.copy() for n, v in base['kl'].items()}, 'top1': base['top1']}
    # push the top 3% of positions of every prompt up 40% and compensate the macro by shrinking the rest
    for n in NAMES:
        hi = base['kl'][n] >= np.quantile(base['kl'][n], 0.97)
        cand['kl'][n][hi] *= 1.4
        cand['kl'][n][~hi] *= 0.9
    p, v = verdict(base, cand)
    assert p['macro']['delta'] < 0.0
    assert not v['checks']['position_kl_p99_ratio'] and v['tier'] == 'regresses'


def test_paired_prompt_deltas_use_each_prompts_own_base():
    base = {'kl': {n: np.full(200, 0.1 * (i + 1)) for i, n in enumerate(NAMES)}, 'top1': {n: np.ones(200, bool) for n in NAMES}}
    cand = {'kl': {n: v + 0.01 * (i + 1) for i, (n, v) in enumerate(base['kl'].items())}, 'top1': base['top1']}
    p = qg.paired(base, cand, LOCK, 400, 0)
    assert [r['delta'] for r in p['per_prompt']] == pytest.approx([0.01, 0.02, 0.03, 0.04])
    assert p['macro']['delta'] == pytest.approx(0.025)
    assert p['subsets']['search']['macro_delta'] == pytest.approx(0.015) and p['subsets']['heldout']['macro_delta'] == pytest.approx(0.035)
    assert p['domains']['chat']['delta'] == pytest.approx(0.02)


def test_prereg_guard_refuses_changed_tolerances(tmp_path):
    good = {'format': qg.PREREG_FORMAT, 'criteria': copy.deepcopy(qg.CRITERIA)}
    f = tmp_path / 'p.json'
    f.write_text(json.dumps(good))
    assert qg.check_prereg(f)['format'] == qg.PREREG_FORMAT
    loose = copy.deepcopy(good)
    loose['criteria']['checks']['worst_prompt_added_kl_max'] = 0.5
    f.write_text(json.dumps(loose))
    with pytest.raises(ValueError, match='frozen'):
        qg.check_prereg(f)


def write_rows(d, rows, dtype, extra=None):
    d.mkdir(parents=True)
    payload, cases, off = b'', [], 0
    for n, r in rows.items():
        blob = r.astype('<f4').tobytes() if dtype == 'FP32' else (r.astype('<f4').view('<u4') >> 16).astype('<u2').tobytes()
        cases.append({'name': n, 'offset': off, 'bytes': len(blob), 'sha256': hashlib.sha256(blob).hexdigest(), 'dtype': dtype})
        payload += blob
        off += len(blob)
    (d / 'payload.bin').write_bytes(payload)
    (d / 'index.json').write_text(json.dumps({'cases': cases, **(extra or {})}))


def test_rows_round_trip_and_detect_corruption(tmp_path):
    rng = np.random.default_rng(3)
    rows = {n: rng.normal(size=64).astype(np.float32) for n in NAMES}
    write_rows(tmp_path / 'ok', rows, 'FP32')
    got = qg.read_rows(tmp_path / 'ok', 'FP32')
    assert all(np.array_equal(got[n], rows[n]) for n in NAMES)
    with pytest.raises(ValueError, match='expected BF16'):
        qg.read_rows(tmp_path / 'ok', 'BF16')
    bad = tmp_path / 'ok' / 'payload.bin'
    raw = bytearray(bad.read_bytes())
    raw[5] ^= 0xFF
    bad.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match='sha256'):
        qg.read_rows(tmp_path / 'ok', 'FP32')
    # BF16 rows decode to the float32 with the same top 16 bits
    write_rows(tmp_path / 'bf', {'a': np.array([1.0, -2.5, 0.15625], np.float32)}, 'BF16')
    assert qg.read_rows(tmp_path / 'bf', 'BF16')['a'].tolist() == [1.0, -2.5, 0.15625]


def test_row_kl_is_forward_kl_of_softmaxes():
    g = np.array([2.0, 0.0, -1.0])
    assert qg.row_kl(g, g) == pytest.approx(0.0, abs=1e-15)
    v = np.array([0.0, 0.0, 0.0])
    p = np.exp(g) / np.exp(g).sum()
    assert qg.row_kl(g, v) == pytest.approx(float((p * np.log(p * 3)).sum()))
    assert qg.row_kl(g, v + 100.0) == pytest.approx(qg.row_kl(g, v))    # shift-invariant


def test_run_labels_an_identical_pack_and_does_not_forward(tmp_path, monkeypatch):
    base = manifest()
    base_path = tmp_path / 'base.json.gz'
    base_path.write_bytes(gzip.compress(json.dumps(base).encode()))
    cand_dir = tmp_path / 'cand'
    cand_dir.mkdir()
    (cand_dir / 'manifest.json').write_text(json.dumps({**manifest(pack_id='cand'), 'complete': True}))
    pre = tmp_path / 'prereg.json'
    pre.write_text(json.dumps({'format': qg.PREREG_FORMAT, 'criteria': qg.CRITERIA, 'base': {'pack_id': 'base'}}))

    def no_subprocess(*a, **k):
        raise AssertionError('an identical pack must not be forwarded again')

    monkeypatch.setattr(qg.subprocess, 'run', no_subprocess)
    out = tmp_path / 'out'
    rc = qg.main(['run', '--candidate-pack', str(cand_dir), '--base-manifest', str(base_path), '--prereg', str(pre),
                  '--golden', str(tmp_path), '--config-dir', str(tmp_path), '--out', str(out)])
    meta = json.loads((out / 'quality-run-meta.json').read_text())
    assert rc == 0 and meta['status'] == 'identical_to_base' and meta['identity']['identical']
    assert not (out / 'final.npz').exists()
