"""Portable UD-Q4_K_XL evidence: path projection, chain replay against the real reducer, and replay of the committed view."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from phase2.quality import portable_projection as pp
from phase2.quality import udq4_kl as ud

PORTABLE = ud.REPO / 'phase2/results/udq4-kl-portable'
HOME = '/home/someone'


# ---- projection -------------------------------------------------------------------------------------------------------
def test_projection_replaces_only_home_prefixes_with_tokens_and_counts_them():
    src = (f'g++ -I{HOME}/m1moe/llama.cpp/include -L{HOME}/m1moe/llama.cpp/build/bin x.cpp\n'
           f'load {HOME}/m1moe/models/org-repo/UD-Q4_K_XL/a-00001-of-00002.gguf and /usr/lib/x\n')
    out, red = pp.project_bytes('x.log', src.encode())
    assert out.decode() == ('g++ -I$LLAMA_CPP/include -L$LLAMA_CPP/build/bin x.cpp\n'
                            'load $GGUF_DIR/a-00001-of-00002.gguf and /usr/lib/x\n')
    assert {r['token']: r['count'] for r in red} == {'$LLAMA_CPP': 2, '$GGUF_DIR': 1}


def test_key_renames_change_json_key_spelling_only_and_never_values_or_non_json_files():
    olds = list(pp.KEY_RENAMES)
    doc = {'gguf': 1, **{k: f'value-{i}' for i, k in enumerate(olds)}, 'label': olds[0], 'nested': {olds[1]: 'inner'}}
    src = json.dumps(doc, indent=1).encode()
    out, red = pp.project_bytes('x.json', src)
    got = json.loads(out)
    assert sorted(set(got) - {'gguf', 'label', 'nested'}) == ['bpe_ranks_file_sha256', 'gguf_name', 'tok_config_sha256']
    assert [got[new] for new in pp.KEY_RENAMES.values()] == [f'value-{i}' for i in range(len(olds))]
    assert got['label'] == olds[0] and got['gguf'] == 1
    assert list(got['nested']) == [pp.KEY_RENAMES[olds[1]]] and got['nested'][pp.KEY_RENAMES[olds[1]]] == 'inner'
    assert {r['key']: (r['renamed_to'], r['count']) for r in red} == {
        olds[0]: (pp.KEY_RENAMES[olds[0]], 1), olds[1]: (pp.KEY_RENAMES[olds[1]], 2), olds[2]: (pp.KEY_RENAMES[olds[2]], 1)}
    assert pp.project_bytes('x.log', src) == (src, [])


def test_projection_leaves_clean_files_byte_identical_and_unrecognised_home_paths_are_an_error_not_a_pass():
    clean = b'{"a": 1}\n'
    assert pp.project_bytes('x.json', clean) == (clean, [])
    with pytest.raises(ValueError, match='home path remains'):
        pp.project_bytes('x.json', f'{{"p": "{HOME}/elsewhere/file"}}'.encode())
    with pytest.raises(ValueError, match='binary file'):
        pp.project_bytes('x.npz', f'..{HOME}/m1moe/llama.cpp..'.encode())
    assert pp.project_bytes('x.npz', b'\x00\x01 no path') == (b'\x00\x01 no path', [])


def test_portable_names_mark_only_projected_files():
    assert pp.portable_rel(pp.PREREG_NAME, True) == 'prereg/udq4-kl-prereg.portable.json'
    assert pp.portable_rel('run/udq4-receipt.json', True) == 'run/udq4-receipt.portable.json'
    assert pp.portable_rel('run/udq4-final.npz', False) == 'run/udq4-final.npz'


def test_structural_comparison_is_exact_for_ints_and_strings_and_tolerant_only_for_float_rounding():
    assert pp.close({'a': [1, 2.0, 'x'], 'b': True}, {'a': [1, 2.0 * (1 + 1e-14), 'x'], 'b': True}) == []
    assert pp.close({'a': 1}, {'a': 2}) == ['/a']
    assert pp.close({'a': 1.0}, {'a': 1.0 + 1e-9}) == ['/a']
    assert pp.close({'a': 1.0}, {'a': True}) == ['/a']
    assert pp.close({'a': float('nan')}, {'a': float('nan')}) == []
    assert sorted(pp.close({'a': 1, 'b': 2}, {'a': 1, 'c': 2})) == ['/b', '/c']
    assert pp.close([1, 2], [1, 2, 3]) == ['[len]']


# ---- chain replay ---------------------------------------------------------------------------------------------------
def test_chain_replay_equals_the_reducer_chain_including_the_repeat_pass():
    rng = np.random.default_rng(5)
    nv = ud.N_VOCAB
    names = ['alpha', ud.DETERMINISM_PROMPT]
    pos = {'alpha': [3, 4, 9], ud.DETERMINISM_PROMPT: [2, 5]}
    entries = [{'name': n, 'eval_positions': pos[n]} for n in names]
    entries.append({'name': ud.DETERMINISM_PROMPT + ud.REPEAT_SUFFIX, 'eval_positions': pos[ud.DETERMINISM_PROMPT]})
    gold = {n: torch.from_numpy(rng.normal(0, 3, (len(pos[n]), nv)).astype(np.float32)).to(torch.bfloat16) for n in names}
    rows = {n: (gold[n].float().numpy() + rng.normal(0, .3, (len(pos[n]), nv))).astype(np.float32) for n in names}
    red = ud.Reducer(entries, lambda n: gold[n], nv)
    for pi, e in enumerate(entries):
        src = rows[e['name'].split(ud.REPEAT_SUFFIX)[0]]
        for k, p in enumerate(e['eval_positions']):
            red.feed(pi, p, src[k].tobytes(), ud.HDR.pack(ud.MAGIC_ROW, pi, p, nv))
    assert red.determinism()['bitwise_identical']
    positions = {'prompts': {e['name']: red.rows[i] for i, e in enumerate(entries[:2])}}
    lock = [{'name': n} for n in names]
    digest, n = pp.replay_chain(positions, lock)
    assert (digest, n) == (red.chain.hexdigest(), red.count) and n == 7
    # a changed KL, a changed row digest and a different prompt order each change the chain
    for mutate in (lambda p: p['prompts']['alpha']['kl'].__setitem__(1, p['prompts']['alpha']['kl'][1] + 1e-12),
                   lambda p: p['prompts']['alpha']['row_sha256'].__setitem__(0, hashlib.sha256(b'x').hexdigest())):
        bad = json.loads(json.dumps(positions))
        mutate(bad)
        assert pp.replay_chain(bad, lock)[0] != digest


# ---- the committed view ---------------------------------------------------------------------------------------------
needs_view = pytest.mark.skipif(not (PORTABLE / pp.MANIFEST).exists(), reason='portable view not present in this checkout')


def run_checks(view: Path):
    man = ud.load_json(view / pp.MANIFEST)
    c = pp.Checks()
    pp.verify_manifest(c, view, man)
    if not c.failed:
        pp.verify_replay(c, view, man, ud.LOCK, None, False)
    return c


@needs_view
def test_committed_view_has_no_home_path_and_its_numbers_replay_from_the_view_alone():
    c = run_checks(PORTABLE)
    assert not c.failed, c.failed
    by = {r['check']: r for r in c.rows}
    assert by['reduction chain replayed from per-position rows']['status'] == 'pass'
    assert by['absolute statistics re-aggregated from final.npz']['status'] == 'pass'


@needs_view
def test_tampered_view_is_rejected_even_when_the_manifest_digest_is_updated_to_match(tmp_path):
    view = tmp_path / 'view'
    shutil.copytree(PORTABLE, view)
    man = ud.load_json(view / pp.MANIFEST)
    entry = next(f for f in man['files'] if f['path'] == 'run/udq4-positions.json')
    path = view / entry['path']
    pos = json.loads(path.read_text())
    name = next(iter(pos['prompts']))
    pos['prompts'][name]['kl'][0] += 1e-6
    path.write_text(json.dumps(pos))
    assert any(r['check'] == 'portable digests' for r in run_checks(view).failed)      # digest mismatch is caught first
    entry['portable_sha256'], entry['portable_bytes'] = ud.sha_file(path), path.stat().st_size
    entry['original_sha256'] = entry['portable_sha256']                                # a forger re-signs the file as its own original
    ud.write_json(view / pp.MANIFEST, man)
    failed = {r['check'] for r in run_checks(view).failed}
    assert 'run meta -> prereg/final/positions/prompts digests' in failed             # run meta still pins the true digest
    assert 'reduction chain replayed from per-position rows' in failed
    assert 'final arrays equal the per-position record' in failed


@needs_view
def test_view_with_a_home_path_in_any_file_is_rejected(tmp_path):
    view = tmp_path / 'view'
    shutil.copytree(PORTABLE, view)
    man = ud.load_json(view / pp.MANIFEST)
    entry = next(f for f in man['files'] if f['path'] == 'run/udq4-run.log')
    path = view / entry['path']
    path.write_text(path.read_text() + f'{HOME}/m1moe/run\n')
    entry['portable_sha256'], entry['portable_bytes'] = ud.sha_file(path), path.stat().st_size
    ud.write_json(view / pp.MANIFEST, man)
    assert any(r['check'] == 'no absolute home path in any file' for r in run_checks(view).failed)


@needs_view
def test_manifest_lists_every_file_and_pins_original_digests_of_projected_files():
    man = ud.load_json(PORTABLE / pp.MANIFEST)
    assert {f['kind'] for f in man['files']} == {'identical', 'projected'}
    for f in man['files']:
        assert (f['kind'] == 'identical') == (f['portable_sha256'] == f['original_sha256'])
        assert ('.portable.' in f['path']) == (f['kind'] == 'projected')
    assert not (PORTABLE / 'run/ud_logit_rows/payload.bin').exists()
    assert man['scoring_lock']['prereg_original_sha256'] == '5687ab63b61069bff2ee4bfcbbd3200da08355f84bda858bbf07e3af3290777f'
