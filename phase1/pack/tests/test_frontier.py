"""Frontier candidate (frontier.py): range stage, derived build, byte parity with a full conversion, tamper detection."""
from __future__ import annotations

import filecmp
import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import synth

import convert
import frontier
import packfmt as fmt
import quant
import source as srclib
import verify

CHANGED = {'attn_proj': 8, 'deltanet_proj': 8, 'shared_expert': 8}          # raised from the base's 4
LOWERED = {'indexer': 4}                                                   # lowered from the base's 8
PLAN = {**CHANGED, **LOWERED}
FRONTIER_PLAN = Path(__file__).resolve().parents[2] / 'results' / 'frontier-candidate' / 'plan.json'
PREREG = Path(__file__).resolve().parents[3] / 'phase2' / 'results' / 'quality-prereg.json'


def write_plan(path, **over):
    classes = {**quant.DEFAULT_CLASS_BITS, **PLAN, **over}
    Path(path).write_text(json.dumps({'version': 1, 'group': 64, 'provisional': False, 'classes': classes}))
    return path


def run(*argv):
    return frontier.main([argv[0], *argv[1:], '--min-free-gib', '0'] if argv[0] in ('stage', 'build') else list(argv))


def manifest(root):
    return json.loads((Path(root) / 'manifest.json').read_text())


def flip(path, offset, mask=0x40):
    with open(path, 'r+b') as fh:
        fh.seek(offset)
        b = fh.read(1)
        fh.seek(offset)
        fh.write(bytes([b[0] ^ mask]))


def tree_digest(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob('*')) if p.is_file()}


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp('frontier')
    src = root / 'src'
    synth.build_source(src, with_mtp=True)
    base = root / 'base'
    assert convert.main(['--source', str(src), '--out', str(base), '--jobs', '2', '--min-free-gib', '0']) == 0
    plan = write_plan(root / 'plan.json')
    ref = root / 'ref'
    assert convert.main(['--source', str(src), '--out', str(ref), '--plan', str(plan), '--jobs', '2',
                         '--min-free-gib', '0']) == 0
    before = tree_digest(base)
    stage = root / 'stage'
    assert run('stage', '--base', str(base), '--receipt', str(src / '.source.json'), '--plan', str(plan),
               '--out', str(stage), '--remote', str(src), '--jobs', '2') == 0
    cand = root / 'cand'
    assert run('build', '--base', str(base), '--source', str(stage), '--plan', str(plan), '--out', str(cand),
               '--jobs', '2', '--link-mode', 'copy') == 0
    return SimpleNamespace(root=root, src=src, base=base, plan=plan, ref=ref, stage=stage, cand=cand,
                           base_before=before)


@pytest.fixture
def cand_copy(env, tmp_path):
    dst = tmp_path / 'cand'
    shutil.copytree(env.cand, dst)
    return dst


def changed_names(env):
    return sorted(json.loads((env.stage / frontier.STAGE_DOC).read_text())['tensors'])


def test_committed_frontier_plan_names_every_class_and_changes_exactly_the_intended_ones():
    plan = frontier.load_plan(FRONTIER_PLAN)['classes']
    assert set(plan) == set(quant.CLASSES)
    moved = {c: b for c, b in plan.items() if b != quant.DEFAULT_CLASS_BITS[c]}
    assert moved == PLAN                                    # incl. the owner's indexer=4; nothing else drifts
    assert set(plan.values()) <= {4, 8}


# ------------------------------------------------------------------ correctness of the derived pack

def test_candidate_is_byte_identical_to_a_full_conversion_with_the_same_plan(env):
    mc, mr = manifest(env.cand), manifest(env.ref)
    assert mc['pack_id'] == mr['pack_id'] != manifest(env.base)['pack_id']
    for key in ('quant', 'resident', 'experts', 'engram', 'files', 'source', 'model', 'omitted', 'coverage'):
        got, want = mc[key], mr[key]
        if key == 'quant':
            got, want = {**got, 'plan_source': None}, {**want, 'plan_source': None}
        assert got == want, key
    rels = sorted(p.relative_to(env.ref).as_posix() for p in env.ref.rglob('*.bin'))
    assert rels == sorted(p.relative_to(env.cand).as_posix() for p in env.cand.rglob('*.bin')) and len(rels) > 4
    for rel in rels:
        assert filecmp.cmp(env.cand / rel, env.ref / rel, shallow=False), rel


def test_only_the_named_classes_change_and_everything_else_is_the_base_bytes(env):
    mb, mc = manifest(env.base), manifest(env.cand)
    assert mc['derivation']['changed_classes'] == {c: [quant.DEFAULT_CLASS_BITS[c], b] for c, b in PLAN.items()}
    base_res = {e['name']: e for e in mb['resident']['tensors']}
    rebuilt = {e['name'] for e in mc['resident']['tensors'] if e['class'] in PLAN and e['storage'] == 'affine'}
    assert rebuilt and rebuilt == set(changed_names(env))
    with open(env.base / 'resident.bin', 'rb') as bf, open(env.cand / 'resident.bin', 'rb') as cf:
        for e in mc['resident']['tensors']:
            if e['name'] in rebuilt:
                continue
            for plane, (off, n) in e['planes'].items():
                bf.seek(base_res[e['name']]['planes'][plane][0])
                cf.seek(off)
                assert bf.read(n) == cf.read(n), (e['name'], plane)
    for f, b in zip(mc['experts']['files'], mb['experts']['files']):
        assert f['blob_crc32'] == b['blob_crc32'] and f['sha256'] != b['sha256']      # data same, header page new
    assert mc['engram'] == mb['engram']                    # section digests exclude the header page


def test_every_derived_file_carries_the_candidate_pack_id_not_the_base_one(env):
    new, old = bytes.fromhex(manifest(env.cand)['pack_id']), bytes.fromhex(manifest(env.base)['pack_id'])
    for p in env.cand.rglob('*.bin'):
        head = p.read_bytes()[:fmt.PAGE]
        assert head[16:32] == new and head[16:32] != old, p.name


def test_base_pack_is_untouched_by_the_build(env):
    assert tree_digest(env.base) == env.base_before


def test_independent_verifier_accepts_the_candidate_against_the_full_source(env, tmp_path):
    rep = tmp_path / 'full.json'
    assert verify.main(['--source', str(env.src), '--out', str(env.cand), '--report', str(rep), '--checksums',
                        'sha256', '--experts-per-layer', 'all', '--rows-per-tensor', 'all', '--engram-rows',
                        '1000000']) == 0
    assert json.loads(rep.read_text())['ok'] is True


def test_frontier_verify_passes_and_receipt_reports_byte_deltas(env, tmp_path):
    rep, rcp = tmp_path / 'r.json', tmp_path / 'receipt.json'
    assert run('verify', '--pack', str(env.cand), '--base', str(env.base), '--source', str(env.stage),
               '--report', str(rep), '--receipt', str(rcp), '--prereg', str(PREREG), '--jobs', '2') == 0
    assert json.loads(rep.read_text())['ok'] is True
    r = json.loads(rcp.read_text())
    mb, mc = manifest(env.base), manifest(env.cand)
    assert r['pack_id'] == mc['pack_id'] and r['base']['pack_id'] == mb['pack_id']
    assert r['bytes']['resident_delta'] == mc['resident']['bytes'] - mb['resident']['bytes'] > 0
    assert sum(c['delta_bytes'] for k, c in r['classes'].items() if k != 'engram_table') > 0
    for c, bits in PLAN.items():
        assert r['classes'][c]['base_bits'] == quant.DEFAULT_CLASS_BITS[c] and r['classes'][c]['candidate_bits'] == bits
        assert (r['classes'][c]['delta_bytes'] > 0) == (c in CHANGED) and (r['classes'][c]['delta_bytes'] < 0) == (c in LOWERED)
    assert r['classes']['router']['delta_bytes'] == 0 and r['classes']['engram_table']['delta_bytes'] == 0
    assert {t['name'] for t in r['changed_tensors']} == set(changed_names(env))
    assert all(t['worst_err_over_scale'] <= 0.5 + 1e-3 for t in r['changed_tensors'] if 'worst_err_over_scale' in t)
    row = r['size']['rows']['12GB']
    assert row['low_slots_lost'] == -(-r['bytes']['resident_delta'] // 786432) and row['flagged'] == (row['low_slots_lost'] > 176)
    inv = {x['file']: x for x in r['inventory']}
    assert set(inv) == set(mc['files']) and not any(x['shares_inode_with_base'] for x in inv.values())
    assert inv['resident.bin']['storage'] == 'rebuilt' and {x['storage'] for k, x in inv.items() if k != 'resident.bin'} == {'copy'}


def test_headers_table_proves_each_nonresident_file_is_the_base_plus_a_new_header_page(env, tmp_path):
    rep, hdrs = tmp_path / 'replication.json', tmp_path / 'hdrs'
    assert run('headers', '--pack', str(env.cand), '--base', str(env.base), '--out', str(hdrs), '--report', str(rep)) == 0
    doc = json.loads(rep.read_text())
    mc = manifest(env.cand)
    assert doc['ok'] and doc['header_page_bytes'] == fmt.PAGE and doc['pack_id'] == mc['pack_id']
    assert doc['manifest_sha256'] == hashlib.sha256((env.cand / 'manifest.json').read_bytes()).hexdigest()
    assert {r['file'] for r in doc['files']} == set(mc['files'])
    for r in doc['files']:
        got = (env.cand / r['file']).read_bytes()
        assert r['full_sha256'] == hashlib.sha256(got).hexdigest() and r['bytes'] == len(got)
        assert (hdrs / (r['file'].replace('/', '__') + '.hdr')).read_bytes() == got[:fmt.PAGE]
        if r['file'] == 'resident.bin':
            continue
        assert r['tail_identical_to_base'] and r['header_sha256'] != r['base_header_sha256']
        assert got[fmt.PAGE:] == (env.base / r['file']).read_bytes()[fmt.PAGE:]


def test_headers_table_flags_a_candidate_file_that_differs_from_the_base_past_the_header(env, cand_copy, tmp_path):
    victim = next(p for p in sorted(cand_copy.rglob('*.bin')) if p.name != 'resident.bin')
    flip(victim, fmt.PAGE + 7)
    rep = tmp_path / 'replication.json'
    assert run('headers', '--pack', str(cand_copy), '--base', str(env.base), '--out', str(tmp_path / 'h'),
               '--report', str(rep)) == 1
    doc = json.loads(rep.read_text())
    assert not doc['ok'] and any('differ from the base' in q for q in doc['problems'])


def test_auto_link_mode_gives_the_same_pack_and_leaves_the_base_intact(env, tmp_path):
    out = tmp_path / 'auto'
    assert run('build', '--base', str(env.base), '--source', str(env.stage), '--plan', str(env.plan),
               '--out', str(out), '--jobs', '2', '--link-mode', 'auto') == 0
    assert tree_digest(out).keys() == tree_digest(env.cand).keys()
    for rel in tree_digest(env.cand):
        if rel != 'manifest.json':
            assert filecmp.cmp(out / rel, env.cand / rel, shallow=False), rel
    assert tree_digest(env.base) == env.base_before          # a clone that wrote through would change the base


# ------------------------------------------------------------------ stage

def test_stage_reads_only_the_changed_tensors_and_leaves_the_rest_a_hole(env):
    doc = json.loads((env.stage / frontier.STAGE_DOC).read_text())
    s = srclib.open_source(env.src)
    want = sum(s.tensors[n].nbytes for n in doc['tensors'])
    assert doc['complete'] and doc['bytes'] == want < sum(t.nbytes for t in s.tensors.values()) // 2
    spans = {(v['shard'], v['lo'], v['hi']) for v in doc['tensors'].values()}
    for name, t in s.tensors.items():
        if name in doc['tensors']:
            continue
        got = srclib.pread_exact(str(env.stage / t.shard), t.start, min(t.nbytes, 64)).tobytes()
        assert got == bytes(len(got)), name                  # never fetched
        assert not any(sh == t.shard and lo <= t.start < hi for sh, lo, hi in spans)
    for name in doc['tensors']:
        assert srclib.pread_exact(str(env.stage / s.tensors[name].shard), s.tensors[name].start,
                                  s.tensors[name].nbytes).tobytes() == srclib.pread_exact(
            str(env.src / s.tensors[name].shard), s.tensors[name].start, s.tensors[name].nbytes).tobytes()


def test_stage_is_resumable_and_does_not_refetch(env, capsys):
    before = (env.stage / frontier.STAGE_DOC).read_bytes()
    assert run('stage', '--base', str(env.base), '--receipt', str(env.src / '.source.json'), '--plan', str(env.plan),
               '--out', str(env.stage), '--remote', str(env.src), '--jobs', '2') == 0
    assert json.loads((env.stage / frontier.STAGE_DOC).read_bytes())['segments'] == json.loads(before)['segments']
    assert capsys.readouterr().out.count(' MiB]') == 0


def test_stage_refuses_a_corrupted_remote_tensor(env, tmp_path, capsys):
    remote = tmp_path / 'remote'
    shutil.copytree(env.src, remote)
    name = changed_names(env)[0]
    t = srclib.open_source(env.src).tensors[name]
    flip(remote / t.shard, t.start + t.nbytes // 2)
    assert run('stage', '--base', str(env.base), '--receipt', str(env.src / '.source.json'), '--plan', str(env.plan),
               '--out', str(tmp_path / 's'), '--remote', str(remote)) == 1
    err = capsys.readouterr().err
    assert 'do not reproduce the base pack CRC' in err and name in err


def test_stage_refuses_a_remote_whose_shard_header_differs(env, tmp_path, capsys):
    remote = tmp_path / 'remote'
    shutil.copytree(env.src, remote)
    shard = min(srclib.open_source(env.src).shards)
    flip(remote / shard, 12)                                 # inside the JSON header
    assert run('stage', '--base', str(env.base), '--receipt', str(env.src / '.source.json'), '--plan', str(env.plan),
               '--out', str(tmp_path / 's'), '--remote', str(remote)) == 1
    assert 'header differs' in capsys.readouterr().err


def test_stage_refuses_a_receipt_for_another_revision(env, tmp_path, capsys):
    rcp = json.loads((env.src / '.source.json').read_text())
    rcp['revision'] = '1' * 40
    (tmp_path / 'r.json').write_text(json.dumps(rcp))
    assert run('stage', '--base', str(env.base), '--receipt', str(tmp_path / 'r.json'), '--plan', str(env.plan),
               '--out', str(tmp_path / 's'), '--remote', str(env.src)) == 1
    assert 'differ from the base manifest' in capsys.readouterr().err


def test_stage_directory_cannot_be_reused_for_another_plan(env, tmp_path, capsys):
    other = write_plan(tmp_path / 'p2.json', attn_proj=4, lm_head=8)
    assert run('stage', '--base', str(env.base), '--receipt', str(env.src / '.source.json'), '--plan', str(other),
               '--out', str(env.stage), '--remote', str(env.src)) == 1
    assert 'another base or plan' in capsys.readouterr().err


def test_segments_merge_adjacent_ranges_and_cap_each_request(monkeypatch):
    T = lambda shard, start, n: SimpleNamespace(shard=shard, start=start, nbytes=n)
    monkeypatch.setattr(frontier, 'SEGMENT', 100)
    segs = frontier.segments_for([T('a', 50, 30), T('a', 0, 50), T('a', 200, 10), T('b', 0, 250)])
    assert segs == [('a', 0, 80), ('a', 200, 210), ('b', 0, 100), ('b', 100, 200), ('b', 200, 250)]


# ------------------------------------------------------------------ plan refusals

@pytest.mark.parametrize('name,classes,message', [
    ('partial', {'attn_proj': 8}, 'must name every class'),
    ('same-as-base', dict(quant.DEFAULT_CLASS_BITS), 'reproduces the base pack_id'),
    ('engram-table', {**quant.DEFAULT_CLASS_BITS, **PLAN, 'engram_table': 8}, 'Engram layout differs'),
])
def test_plans_that_are_not_a_resident_reencode_are_refused(env, tmp_path, capsys, name, classes, message):
    plan = tmp_path / f'{name}.json'
    plan.write_text(json.dumps({'version': 1, 'group': 64, 'classes': classes}))
    assert run('stage', '--base', str(env.base), '--receipt', str(env.src / '.source.json'), '--plan', str(plan),
               '--out', str(tmp_path / 's'), '--remote', str(env.src)) == 1
    assert message in capsys.readouterr().err


def test_build_refuses_a_stage_with_a_hole_in_a_changed_tensor(env, tmp_path, capsys):
    stage = tmp_path / 'stage'
    shutil.copytree(env.stage, stage)
    t = srclib.open_source(env.src).tensors[changed_names(env)[0]]
    with open(stage / t.shard, 'r+b') as fh:
        fh.seek(t.start)
        fh.write(bytes(t.nbytes))
    assert run('build', '--base', str(env.base), '--source', str(stage), '--plan', str(env.plan),
               '--out', str(tmp_path / 'o')) == 1
    assert 'do not reproduce the base pack CRC' in capsys.readouterr().err


def test_build_refuses_a_non_empty_output_directory(env, tmp_path, capsys):
    (tmp_path / 'o').mkdir()
    (tmp_path / 'o' / 'keep').write_text('x')
    assert run('build', '--base', str(env.base), '--source', str(env.stage), '--plan', str(env.plan),
               '--out', str(tmp_path / 'o')) == 1
    assert 'must be new' in capsys.readouterr().err and (tmp_path / 'o' / 'keep').read_text() == 'x'


# ------------------------------------------------------------------ verify catches tampering

def fverify(pack, env, *extra):
    return run('verify', '--pack', str(pack), '--base', str(env.base), '--jobs', '2', *extra)


def test_verify_passes_the_untouched_candidate(env):
    assert fverify(env.cand, env) == 0


def test_verify_detects_a_flipped_expert_byte_and_a_base_header(env, cand_copy):
    p = cand_copy / 'experts' / min(os.listdir(cand_copy / 'experts'))
    flip(p, fmt.PAGE + 100)
    assert fverify(cand_copy, env) == 1
    shutil.copyfile(env.cand / p.relative_to(cand_copy), p)
    assert fverify(cand_copy, env) == 0
    base_head = (env.base / p.relative_to(cand_copy)).read_bytes()[:fmt.PAGE]
    with open(p, 'r+b') as fh:
        fh.write(base_head)                                  # rebinding to the base pack_id must not pass
    assert fverify(cand_copy, env) == 1


def test_verify_detects_a_flipped_engram_byte(env, cand_copy):
    p = next((cand_copy / 'engram').iterdir())
    flip(p, fmt.PAGE + 7)
    assert fverify(cand_copy, env) == 1


def test_verify_detects_a_changed_resident_plane(env, cand_copy):
    m = manifest(env.cand)
    e = next(x for x in m['resident']['tensors'] if x['name'] in set(changed_names(env)))
    flip(cand_copy / 'resident.bin', e['planes']['q'][0] + 3)
    assert fverify(cand_copy, env) == 1


def test_verify_decodes_rebuilt_matrices_against_the_staged_source(env, tmp_path):
    stage = tmp_path / 'stage'
    shutil.copytree(env.stage, stage)
    assert fverify(env.cand, env, '--source', str(stage)) == 0
    t = srclib.open_source(env.src).tensors[changed_names(env)[0]]
    flip(stage / t.shard, t.start + 1, 0x40)                 # a bf16 exponent bit: the source no longer matches the pack
    assert fverify(env.cand, env, '--source', str(stage)) == 1


def test_verify_detects_a_forged_pack_id_and_a_wrong_base(env, cand_copy, tmp_path):
    m = manifest(cand_copy)
    m['pack_id'] = '0' * 32
    (cand_copy / 'manifest.json').write_text(json.dumps(m))
    assert fverify(cand_copy, env) == 1
    other = tmp_path / 'other'
    shutil.copytree(env.base, other)
    mo = manifest(other)
    mo['derivation_note'] = 'same content, different manifest bytes'
    (other / 'manifest.json').write_text(json.dumps(mo, indent=3))
    assert run('verify', '--pack', str(env.cand), '--base', str(other)) == 1
