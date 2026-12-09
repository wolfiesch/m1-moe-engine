"""Bit-plane split sidecar (SPLIT.md): codec, layout, scope honesty, tamper detection, C reader parity."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest
import synth

import convert
import packfmt as fmt
import split
from packfmt import PackError

PACK_DIR = Path(__file__).resolve().parent.parent
REPO = PACK_DIR.parent.parent
PAGE = fmt.PAGE


# ------------------------------------------------------------------ fixtures

def pack_main(argv):
    return convert.main([*argv, '--min-free-gib', '0'])


@pytest.fixture(scope='module')
def pack(tmp_path_factory):
    src = tmp_path_factory.mktemp('src')
    synth.build_source(src)
    out = tmp_path_factory.mktemp('pack') / 'packed'
    assert pack_main(['--source', str(src), '--out', str(out), '--jobs', '2', '--with-mtp']) == 0
    return out


@pytest.fixture(scope='module')
def full(pack, tmp_path_factory):
    out = tmp_path_factory.mktemp('full') / 's'
    split.build_split(pack, out, jobs=2, min_free_gib=0)
    return out


@pytest.fixture(scope='module')
def layers_only(pack, tmp_path_factory):
    out = tmp_path_factory.mktemp('layers') / 's'
    split.build_split(pack, out, layers=[1, 3], min_free_gib=0)
    return out


@pytest.fixture(scope='module')
def sparse(pack, tmp_path_factory):
    out = tmp_path_factory.mktemp('sparse') / 's'
    split.build_split(pack, out, layers=[0, 2], mtp=True, experts=[1, 5, 6], min_free_gib=0)
    return out


def clone(src, tmp_path, name='x'):
    dst = tmp_path / name
    shutil.copytree(src, dst)
    return dst


def manifest_of(root):
    return json.loads((Path(root) / split.MANIFEST).read_text())


def write_manifest(root, doc):
    (Path(root) / split.MANIFEST).write_text(json.dumps(doc))


def flip(path, offset, mask=0x40):
    with open(path, 'r+b') as fh:
        fh.seek(offset)
        byte = fh.read(1)
        fh.seek(offset)
        fh.write(bytes([byte[0] ^ mask]))


def failed_checks(rep):
    return {c['name'] for c in rep.checks if c['status'] == 'fail'}


def verify(pack, root, **kw):
    return split.verify_split(pack, root, **kw)


def tree_digest(root):
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob('*')):
        if p.is_file():
            h.update(p.relative_to(root).as_posix().encode())
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


# ------------------------------------------------------------------ codec and geometry

def reference_planes(q: np.ndarray, rows: int, cols: int):
    """Plain element loops over the q4 bytes of one matrix (even element = low nibble)."""
    hi = np.zeros((rows, cols // 4), dtype=np.uint8)
    lo = np.zeros((rows, cols // 4), dtype=np.uint8)
    qm = q.reshape(rows, cols // 2)
    for r in range(rows):
        for k in range(cols):
            code = (int(qm[r, k // 2]) >> (4 * (k % 2))) & 15
            lo[r, k // 4] |= (code & 3) << (2 * (k % 4))
            hi[r, k // 4] |= (code >> 2) << (2 * (k % 4))
    return hi.tobytes(), lo.tobytes()


def q_bytes(kind: str, n: int, rng) -> np.ndarray:
    if kind == 'random':
        return rng.integers(0, 256, n, dtype=np.uint8)
    if kind == 'nibbles':                      # every code 0..15 in both nibble positions
        return np.resize(np.array([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE], np.uint8), n)
    return np.full(n, {'zeros': 0x00, 'ones': 0xFF}[kind], dtype=np.uint8)


def synthetic_blob(geom, kind, seed=0):
    """A base blob whose q planes follow `kind` and whose scale/bias planes are random; padding stays zero."""
    rng = np.random.default_rng(seed)
    blob = np.zeros(geom['base']['stride'], dtype=np.uint8)
    for t in geom['base']['tensors'].values():
        off, n = t['q']
        blob[off:off + n] = q_bytes(kind, n, rng)
        for plane in ('scale', 'bias'):
            so, sn = t[plane]
            blob[so:so + sn] = rng.integers(0, 256, sn, dtype=np.uint8)
    return blob.tobytes()


@pytest.mark.parametrize('kind', ['random', 'zeros', 'ones', 'nibbles'])
def test_split_blob_equals_elementwise_reference_and_merges_back(kind):
    geom = split.split_geometry(128, 64, 8)
    blob = synthetic_blob(geom, kind, seed=len(kind))
    hi_rec, lo_blob = split.split_blob(blob, geom)
    assert (len(hi_rec), len(lo_blob)) == (geom['hi']['record_bytes'], geom['lo']['blob_bytes'])
    arr = np.frombuffer(blob, dtype=np.uint8)
    for name, t in geom['tensors'].items():
        qoff, qn = geom['base']['tensors'][name]['q']
        want_hi, want_lo = reference_planes(arr[qoff:qoff + qn], t['rows'], t['cols'])
        assert hi_rec[t['hi'][0]:t['hi'][0] + t['hi'][1]] == want_hi, name
        assert lo_blob[t['lo'][0]:t['lo'][0] + t['lo'][1]] == want_lo, name
        for plane in ('scale', 'bias'):
            so, sn = geom['base']['tensors'][name][plane]
            assert hi_rec[t[plane][0]:t[plane][0] + sn] == blob[so:so + sn], (name, plane)
    assert split.merge_blob(hi_rec, lo_blob, geom) == blob


def test_geometry_is_the_frozen_layout_for_the_real_model_and_page_aligned_everywhere():
    cfg = synth.real_config()
    t = cfg.get('text_config', cfg)
    g = split.split_geometry(t['hidden_size'], t['moe_intermediate_size'], t['num_experts'])
    assert (g['hi']['record_bytes'], g['hi']['stride'], g['lo']['blob_bytes'], g['lo']['stride']) == (983040, 983040, 786432, 786432)
    assert (g['hi']['first'], g['lo']['first'], g['base']['stride']) == (16384, 16384, 1769472)
    gu, dn = g['tensors']['gate_up'], g['tensors']['down']
    assert (gu['hi'], gu['scale'], gu['bias']) == ([0, 524288], [524288, 65536], [589824, 65536])
    assert (dn['hi'], dn['scale'], dn['bias']) == ([655360, 262144], [917504, 32768], [950272, 32768])
    assert (gu['lo'], dn['lo']) == ([0, 524288], [524288, 262144])
    for gg in (g, split.split_geometry(128, 64, 8)):
        assert gg['hi']['stride'] % PAGE == 0 and gg['lo']['stride'] % PAGE == 0
        for tt in gg['tensors'].values():
            assert all(tt[p][0] % fmt.PLANE_ALIGN == 0 for p in ('hi', 'scale', 'bias', 'lo'))
        assert gg['hi']['file_bytes'] == PAGE + gg['experts'] * gg['hi']['stride']
    with pytest.raises(PackError):
        split.split_geometry(2048, 500, 8)             # 500 columns is not a multiple of the 64-wide group


def test_v2_geometry_matches_official_model_and_small_fallbacks():
    cfg = synth.real_config()['text_config']
    g = split.split_geometry(cfg['hidden_size'], cfg['moe_intermediate_size'], cfg['num_experts'], version=2)
    assert (g['plane_bits'], g['hi_bits'], g['lo_bits'], g['scale_format'], g['expert_align']) == (
        2, 2, 1, 'u8_superscale', 256)
    assert g['hi'] == {'first': PAGE, 'record_bytes': 897024, 'stride': 897024, 'file_bytes': 229654528}
    assert g['lo'] == {'first': PAGE, 'blob_bytes': 393216, 'stride': 393216, 'file_bytes': 100679680}
    assert 40 * (g['hi']['file_bytes'] + g['lo']['file_bytes']) == 13213368320
    keys = ('hi', 'scale', 'bias', 'scale_max', 'bias_max', 'lo')
    gu, dn = g['tensors']['gate_up'], g['tensors']['down']
    assert [gu[k] for k in keys] == [
        [0, 524288], [524288, 32768], [557056, 32768], [589824, 2048], [591872, 2048], [0, 262144]]
    assert [dn[k] for k in keys] == [
        [593920, 262144], [856064, 16384], [872448, 16384], [888832, 4096], [892928, 4096], [262144, 131072]]
    for experts, align, stride in ((1, PAGE, PAGE), (16, 256, 5120)):
        tiny = split.split_geometry(64, 64, experts, version=2)
        assert tiny['hi']['record_bytes'] == 5120
        assert (tiny['expert_align'], tiny['hi']['stride'], tiny['lo']['stride']) == (align, stride, PAGE)
        assert tiny['hi']['file_bytes'] == PAGE + experts * stride
        assert tiny['lo']['blob_bytes'] == 1536 and tiny['tensors']['down']['lo'] == [1024, 512]


def test_v2_codec_packs_lo1_and_signed_metadata_with_ties_and_zero_rows():
    g = split.split_geometry(256, 128, 1, version=2)
    blob = bytearray(g['base']['stride'])
    for name, t in g['tensors'].items():
        src = g['base']['tensors'][name]
        qo, qn = src['q']
        blob[qo:qo + qn] = bytes.fromhex('21 4f 60 9b') * (qn // 4)
        groups = t['cols'] // 64
        for plane, values in (('scale', (1, 3, 6, 0)), ('bias', (1, -3, -6, 0))):
            off, _ = src[plane]
            struct.pack_into(f'<{groups}e', blob, off, *values[:groups])
            struct.pack_into(f'<{groups}e', blob, off + 2 * groups, *([-0.0] * groups))
    with np.errstate(all='raise'):
        hi, lo = split.split_blob(blob, g)
    for name, t in g['tensors'].items():
        groups = t['cols'] // 64
        assert hi[t['hi'][0]:t['hi'][0] + 2] == b'\x70\xa4'
        assert lo[t['lo'][0]:t['lo'][0] + 2] == b'\x66\x66'
        want_scale, want_bias, max_value = ((42, 128, 255, 0), (21, -64, -127, 0), 6) if name == 'gate_up' else (
            (85, 255), (42, -127), 3)
        for plane, want in (('scale', want_scale), ('bias', want_bias)):
            code = 'b' if plane == 'bias' else 'B'
            assert struct.unpack_from(f'<{2 * groups}{code}', hi, t[plane][0]) == want + (0,) * groups
            assert hi[t[f'{plane}_max'][0]:t[f'{plane}_max'][0] + 4] == struct.pack('<2e', max_value, 0.0)
    with pytest.raises(PackError, match='lossy v2'):
        split.merge_blob(hi, lo, g)


@pytest.mark.parametrize('plane, value, error', [
    ('scale', float('nan'), 'non-finite'), ('bias', float('inf'), 'non-finite'),
    ('bias', float('-inf'), 'non-finite'), ('scale', -1.0, 'negative'),
])
def test_v2_refuses_unrepresentable_base_metadata_without_restricting_v1(plane, value, error):
    v1 = split.split_geometry(64, 64, 1)
    v2 = split.split_geometry(64, 64, 1, version=2)
    blob = bytearray(v1['base']['stride'])
    struct.pack_into('<e', blob, v1['base']['tensors']['down'][plane][0], value)
    with pytest.raises(PackError, match=rf'down\.{plane}: {error}'):
        split.split_blob(blob, v2)
    assert split.merge_blob(*split.split_blob(blob, v1), v1) == blob


# ------------------------------------------------------------------ build and verify

def test_full_split_verifies_and_every_expert_rebuilds_the_base_blob(pack, full):
    rep = verify(pack, full)
    assert rep.ok, [c for c in rep.checks if c['status'] != 'pass']
    assert {c['name'] for c in rep.checks} >= {'base pack', 'geometry', 'scope', 'base binding', 'split_id', 'files inventory',
                                               'hi/lo checksums', 'padding and holes zero', 'byte-exact roundtrip'}
    m = manifest_of(full)
    base = split.Base(pack)
    assert m['scope'] == 'all_layers' and m['inventory']['complete_inventory'] is True
    assert m['inventory']['covered_expert_files'] == len(base.files) == 5
    geom = split.split_geometry(base.hidden, base.inter, base.experts)
    for e in m['layers']:
        for kind in ('hi', 'lo'):
            path = full / e[f'{kind}_file']
            assert path.stat().st_size == geom[kind]['file_bytes'] == m['files'][e[f'{kind}_file']]['bytes']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == m['files'][e[f'{kind}_file']]['sha256']
    # one sampled-by-count pass must agree with the exhaustive one
    assert verify(pack, full, experts_per_layer=2, seed=7).ok


def test_planes_in_the_files_decode_to_the_base_codes_independently(pack, full):
    base = split.Base(pack)
    geom = base.geom
    e = next(x for x in manifest_of(full)['layers'] if x['layer'] == 2 and not x['mtp'])
    with open(base.path(False, 2), 'rb') as bf, open(full / e['hi_file'], 'rb') as hf, open(full / e['lo_file'], 'rb') as lf:
        for x in range(base.experts):
            blob = np.frombuffer(os.pread(bf.fileno(), base.base_stride, PAGE + x * base.base_stride), dtype=np.uint8)
            hi = np.frombuffer(os.pread(hf.fileno(), geom['hi']['record_bytes'], PAGE + x * geom['hi']['stride']), dtype=np.uint8)
            lo = np.frombuffer(os.pread(lf.fileno(), geom['lo']['blob_bytes'], PAGE + x * geom['lo']['stride']), dtype=np.uint8)
            for name, t in geom['tensors'].items():
                qoff, qn = geom['base']['tensors'][name]['q']
                q = blob[qoff:qoff + qn]
                codes = np.empty(2 * qn, dtype=np.uint8)
                codes[0::2], codes[1::2] = q & 15, q >> 4
                hp, lp = hi[t['hi'][0]:t['hi'][0] + t['hi'][1]], lo[t['lo'][0]:t['lo'][0] + t['lo'][1]]
                got = np.empty(2 * qn, dtype=np.uint8)
                for j in range(4):
                    got[j::4] = ((lp >> (2 * j)) & 3) | (((hp >> (2 * j)) & 3) << 2)
                assert np.array_equal(got, codes), (x, name)


def test_output_is_independent_of_job_count_and_base_is_never_modified(pack, tmp_path):
    before = tree_digest(pack)
    a, b = tmp_path / 'a', tmp_path / 'b'
    ma = split.build_split(pack, a, jobs=1, min_free_gib=0)
    mb = split.build_split(pack, b, jobs=3, min_free_gib=0)
    assert ma['split_id'] == mb['split_id']
    assert tree_digest(pack) == before
    for rel in ma['files']:
        assert (a / rel).read_bytes() == (b / rel).read_bytes(), rel
    strip = lambda m: {k: v for k, v in m.items() if k != 'build'}
    assert strip(ma) == strip(mb)


def test_scope_is_derived_from_the_inventory_never_from_the_request(pack, full, layers_only, sparse):
    assert manifest_of(full)['scope'] == 'all_layers'
    m = manifest_of(layers_only)
    assert m['scope'] == 'layer_subset' and m['inventory']['complete_inventory'] is False
    assert [(e['layer'], e['mtp']) for e in m['layers']] == [(1, False), (3, False)]
    m = manifest_of(sparse)
    assert m['scope'] == 'expert_subset' and m['inventory']['covered_expert_files'] == 3
    assert [(e['layer'], e['mtp'], e['expert_ids']) for e in m['layers']] == [(0, False, [1, 5, 6]), (2, False, [1, 5, 6]), (0, True, [1, 5, 6])]
    for root in (layers_only, sparse):
        assert verify(pack, root).ok
    # every layer file but only some layers must not become all_layers, nor all experts of every file with a missing mtp
    plan = split.plan_split(split.Base(pack), layers=[0, 1, 2, 3], mtp=False)
    assert plan['scope'] == 'layer_subset'
    assert split.plan_split(split.Base(pack))['scope'] == 'all_layers'


def test_absent_experts_are_zero_holes_and_have_no_checksums(pack, sparse):
    m = manifest_of(sparse)
    g = m['geometry']
    for e in m['layers']:
        assert len(e['hi_crc32']) == len(e['lo_crc32']) == len(e['base_blob_crc32']) == e['experts_present'] == 3
        for kind in ('hi', 'lo'):
            with open(sparse / e[f'{kind}_file'], 'rb') as fh:
                for x in (0, 2, 3, 4, 7):
                    fh.seek(g[kind]['first'] + x * g[kind]['stride'])
                    assert not any(fh.read(g[kind]['stride'])), (kind, x)


def test_verify_checks_the_requested_subset_only_but_detects_damage_inside_it(pack, full, tmp_path):
    bad = clone(full, tmp_path)
    e = manifest_of(bad)['layers'][0]
    g = manifest_of(bad)['geometry']
    flip(bad / e['lo_file'], g['lo']['first'] + 5 * g['lo']['stride'] + 17)
    assert 'hi/lo checksums' in failed_checks(verify(pack, bad))
    assert 'hi/lo checksums' in failed_checks(verify(pack, bad, experts_per_layer='all'))


@pytest.mark.parametrize('tamper, expect', [
    ('hi_payload', 'hi/lo checksums'),
    ('lo_payload', 'hi/lo checksums'),
    ('hi_padding', 'padding and holes zero'),
    ('lo_padding', 'padding and holes zero'),
    ('header_byte', 'split headers'),
    ('header_split_id', 'split headers'),
    ('truncate_lo', 'split headers'),
    ('stray_file', 'files inventory'),
    ('missing_file', 'files inventory'),
    ('partial_file', 'files inventory'),
])
def test_verify_detects_tampered_split_files(pack, layers_only, tmp_path, tamper, expect):
    bad = clone(layers_only, tmp_path)
    m = manifest_of(bad)
    g, e = m['geometry'], m['layers'][1]
    hi, lo = bad / e['hi_file'], bad / e['lo_file']
    if tamper == 'hi_payload':
        flip(hi, g['hi']['first'] + 3 * g['hi']['stride'] + g['tensors']['down']['hi'][0] + 9)
    elif tamper == 'lo_payload':
        flip(lo, g['lo']['first'] + 6 * g['lo']['stride'] + 100)
    elif tamper == 'hi_padding':
        assert g['hi']['stride'] > g['hi']['record_bytes']
        flip(hi, g['hi']['first'] + g['hi']['record_bytes'] + 3, 1)
    elif tamper == 'lo_padding':
        assert g['lo']['stride'] > g['lo']['blob_bytes']
        flip(lo, g['lo']['first'] + 2 * g['lo']['stride'] + g['lo']['blob_bytes'] + 3, 1)
    elif tamper == 'header_byte':
        flip(hi, 200)
    elif tamper == 'header_split_id':
        other = bytearray(hi.read_bytes()[:PAGE])
        other[16:20] = b'\xaa\xbb\xcc\xdd'
        struct.pack_into('<I', other, PAGE - 4, zlib.crc32(bytes(other[:PAGE - 4])))
        with open(hi, 'r+b') as fh:
            fh.write(bytes(other))
    elif tamper == 'truncate_lo':
        os.truncate(lo, lo.stat().st_size - PAGE)
    elif tamper == 'stray_file':
        (bad / 'hi' / 'layer_09.bin').write_bytes(b'x')
    elif tamper == 'missing_file':
        lo.unlink()
    elif tamper == 'partial_file':
        (bad / 'lo' / 'layer_03.bin.partial').write_bytes(b'')
    rep = verify(pack, bad)
    assert not rep.ok and expect in failed_checks(rep), rep.checks


def test_verify_detects_manifest_claims_that_do_not_hold(pack, layers_only, sparse, tmp_path):
    def with_edit(src, edit):
        bad = clone(src, tmp_path, f'm{len(list(tmp_path.iterdir()))}')
        doc = manifest_of(bad)
        edit(doc)
        write_manifest(bad, doc)
        return verify(pack, bad)

    def claim_all(doc):
        doc['scope'] = 'all_layers'
        doc['inventory']['complete_inventory'] = True

    def claim_layers(doc):
        doc['scope'] = 'layer_subset'
        doc['inventory']['complete_inventory'] = False

    def other_pack(doc):
        doc['base']['pack_id'] = 'f' * 32

    def base_digest(doc):
        doc['base']['manifest_sha256'] = '0' * 64

    def geometry(doc):
        doc['geometry']['hi']['stride'] += PAGE

    def drop_expert(doc):
        doc['layers'][0]['expert_ids'] = doc['layers'][0]['expert_ids'][:-1]

    def crc(doc):
        doc['layers'][0]['base_blob_crc32'][0] ^= 1

    assert 'scope' in failed_checks(with_edit(layers_only, claim_all))
    assert 'scope' in failed_checks(with_edit(sparse, claim_layers))
    assert 'base binding' in failed_checks(with_edit(layers_only, other_pack))
    assert 'base binding' in failed_checks(with_edit(layers_only, base_digest))
    assert 'geometry' in failed_checks(with_edit(layers_only, geometry))
    assert 'split_id' in failed_checks(with_edit(sparse, drop_expert))
    assert 'base files' in failed_checks(with_edit(layers_only, crc))


def test_verify_detects_a_base_pack_that_is_not_the_one_the_split_was_derived_from(pack, layers_only, tmp_path):
    other = tmp_path / 'other'
    shutil.copytree(pack, other)
    base = split.Base(other)
    victim = base.path(False, 1)
    flip(victim, PAGE + 2 * base.base_stride + 7)          # base expert blob 2 of layer 1 drifts
    rep = verify(other, layers_only)
    assert not rep.ok and 'byte-exact roundtrip' in failed_checks(rep)
    manifest = other / 'manifest.json'
    manifest.write_bytes(manifest.read_bytes() + b'\n')
    rep = verify(other, layers_only)
    assert 'base binding' in failed_checks(rep)


def test_convert_refuses_unsafe_or_wrong_requests_without_leaving_a_usable_split(pack, tmp_path):
    out = tmp_path / 'o'
    out.mkdir()
    (out / 'keep.txt').write_text('mine')
    with pytest.raises(PackError, match='not empty'):
        split.build_split(pack, out, min_free_gib=0)
    assert (out / 'keep.txt').read_text() == 'mine'
    for kw, pat in (({'layers': [4]}, 'outside'), ({'layers': [-1]}, 'outside'), ({'experts': [8]}, 'experts must lie'),
                    ({'layers': []}, 'no layers')):
        with pytest.raises(PackError, match=pat):
            split.build_split(pack, tmp_path / 'p', min_free_gib=0, **kw)
        assert not (tmp_path / 'p').exists()
    with pytest.raises(PackError, match='disk guard'):
        split.build_split(pack, tmp_path / 'g', min_free_gib=1 << 30)
    assert not any((tmp_path / 'g').rglob('*.bin*'))


def test_convert_rejects_a_base_that_is_incomplete_or_whose_blobs_do_not_match_its_manifest(pack, tmp_path):
    bad = clone(pack, tmp_path, 'incomplete')
    doc = json.loads((bad / 'manifest.json').read_text())
    doc['complete'] = False
    (bad / 'manifest.json').write_text(json.dumps(doc))
    with pytest.raises(PackError, match='complete'):
        split.build_split(bad, tmp_path / 'o1', min_free_gib=0)
    drift = clone(pack, tmp_path, 'drift')
    base = split.Base(drift)
    flip(base.path(False, 0), PAGE + 3 * base.base_stride + 11)
    with pytest.raises(PackError, match='checksum'):
        split.build_split(drift, tmp_path / 'o2', layers=[0], min_free_gib=0)
    assert not (tmp_path / 'o2' / split.MANIFEST).exists()


def test_cli_convert_and_verify_report_exit_codes(pack, tmp_path, capsys):
    out = tmp_path / 'cli'
    assert split.main(['convert', '--pack', str(pack), '--out', str(out), '--layers', '0,2', '--experts', '0,7', '--min-free-gib', '0']) == 0
    assert 'scope=expert_subset' in capsys.readouterr().out
    m = manifest_of(out)
    old_order = ('q4 code c (even element = low nibble, as the base pack); hi2 = c >> 2, lo2 = c & 3; '
                 'both planes 2-bit packed LSB first in element order: element k = bits [2k%8, 2k%8+2) of byte k/4')
    assert m['format_version'] == 1
    assert set(m['geometry']) == {'plane_bits', 'group', 'hidden', 'inter', 'experts', 'hi', 'lo', 'tensors', 'base'}
    identity = {'format': 'm1moe-bitplanes', 'version': 1, 'base_pack_id': m['base']['pack_id'],
                'base_manifest_sha256': m['base']['manifest_sha256'], 'scope': 'expert_subset', 'bit_order': old_order,
                'layers': [[0, False, [0, 7]], [2, False, [0, 7]]], 'geometry': m['geometry']}
    wire_id = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).digest()[:16]
    assert m['split_id'] == wire_id.hex()
    with (out / m['layers'][0]['lo_file']).open('rb') as f:
        assert fmt.PREFIX.unpack_from(f.read(PAGE))[:4] == (b'M1MOEBP\0', 1, 5, wire_id)
    report = tmp_path / 'r.json'
    assert split.main(['verify', '--pack', str(pack), '--split', str(out), '--report', str(report)]) == 0
    assert json.loads(report.read_text())['ok'] is True
    assert split.main(['convert', '--pack', str(pack), '--out', str(out), '--min-free-gib', '0']) == 2      # fresh dir required
    assert split.main(['convert', '--pack', str(pack), '--out', str(tmp_path / 'z'), '--layers', 'x']) == 2


@pytest.fixture(scope='module')
def v2_sparse(pack, tmp_path_factory):
    out = tmp_path_factory.mktemp('v2-sparse') / 's'
    split.build_split(pack, out, layers=[0, 2], mtp=True, experts=[1, 5], min_free_gib=0,
                      scale_format='u8_superscale', lo_bits=1)
    return out


def test_v2_sparse_wire_binding_and_footprints(pack, v2_sparse):
    m = manifest_of(v2_sparse)
    base = split.Base(pack)
    v1 = split.plan_split(base, layers=[0, 2], experts=[1, 5], mtp=True)
    v2 = split.plan_split(base, layers=[0, 2], experts=[1, 5], mtp=True, version=2)
    g = m['geometry']
    assert m['format_version'] == 2 and m['split_id'] != v1['split_id']
    assert m['scope'] == 'expert_subset' and not m['inventory']['complete_inventory']
    assert 'exact' not in m['planes']['decode'] and '0.5' in m['planes']['decode']['refined']
    assert split.planned_bytes(v2) == 245760
    assert sum(f['bytes'] for f in m['files'].values()) == 688128
    for e in m['layers']:
        assert e['expert_ids'] == [1, 5]
        for kind, k in ((4, 'hi'), (5, 'lo')):
            with (v2_sparse / e[f'{k}_file']).open('rb') as f:
                page = f.read(PAGE)
                assert fmt.PREFIX.unpack_from(page)[:3] == (b'M1MOEBP\0', 2, kind)
                meta, ident, size = split.parse_header(page, split.MAGIC, kind, version=2)
                assert (ident, size) == (m['split_id'], g[k]['file_bytes'])
                assert (meta['hi_bits'], meta['lo_bits'], meta['scale_format'], meta['expert_align']) == (
                    2, 1, 'u8_superscale', 256)
                expected_planes = {'hi', 'scale', 'bias', 'scale_max', 'bias_max'} if k == 'hi' else {'lo'}
                assert set(meta['tensors']['down']) == {'rows', 'cols'} | expected_planes
                for x in (0, 2, 3, 4, 6, 7):
                    f.seek(PAGE + x * g[k]['stride'])
                    assert f.read(g[k]['stride']) == bytes(g[k]['stride'])
    rep = verify(pack, v2_sparse)
    assert rep.ok, rep.checks
    checks = {c['name'] for c in rep.checks}
    assert 'source-correct v2 payload' in checks and 'byte-exact roundtrip' not in checks


@pytest.mark.parametrize('field', ['hi', 'lo', 'scale', 'bias', 'scale_max', 'bias_max', 'record_gap'])
def test_v2_rejects_checksum_consistent_payload_changes(pack, v2_sparse, tmp_path, field):
    bad = clone(v2_sparse, tmp_path)
    m = manifest_of(bad)
    e, g = m['layers'][0], m['geometry']
    k = 'lo' if field == 'lo' else 'hi'
    side = g[k]
    file = bad / e[f'{k}_file']
    start = PAGE + e['expert_ids'][0] * side['stride']
    t = g['tensors']['down']
    offset = t[field][0] if field != 'record_gap' else t['scale'][0] + t['scale'][1]
    flip(file, start + offset, 1)
    raw = file.read_bytes()
    size = side['blob_bytes' if k == 'lo' else 'record_bytes']
    e[f'{k}_crc32'][0] = zlib.crc32(raw[start:start + size])
    m['files'][e[f'{k}_file']]['sha256'] = hashlib.sha256(raw).hexdigest()
    write_manifest(bad, m)
    assert failed_checks(verify(pack, bad)) == {
        'padding and holes zero' if field == 'record_gap' else 'source-correct v2 payload'}


@pytest.mark.parametrize('field', ['version', 'lo_bits', 'expert_align', 'bias_max'])
def test_v2_headers_are_bound_even_with_valid_header_crc(pack, v2_sparse, tmp_path, field):
    bad = clone(v2_sparse, tmp_path)
    m = manifest_of(bad)
    side = bad / m['layers'][0]['hi_file']
    with side.open('r+b') as f:
        kind = split.KIND_HI
        meta, ident, size = split.parse_header(f.read(PAGE), split.MAGIC, kind, version=2)
        if field == 'lo_bits':
            meta[field] = 2
        elif field == 'expert_align':
            meta[field] = PAGE
        elif field == 'bias_max':
            meta['tensors']['gate_up'][field][0] += 256
        f.seek(0)
        f.write(split.make_header(kind, ident, size, meta, version=1 if field == 'version' else 2))
    assert 'split headers' in failed_checks(verify(pack, bad))


def test_v2_manifest_cannot_be_relabeled_v1(pack, v2_sparse, tmp_path):
    bad = clone(v2_sparse, tmp_path)
    m = manifest_of(bad)
    m['format_version'] = 1
    write_manifest(bad, m)
    assert {'geometry', 'split_id', 'split headers'} <= failed_checks(verify(pack, bad))


def test_v2_cli_profile_selection_is_explicit_and_verifiable(pack, tmp_path, capsys):
    out = tmp_path / 'v2'
    args = ['convert', '--pack', str(pack), '--out', str(out), '--layers', '0', '--experts', '1', '--min-free-gib', '0']
    assert split.main(args + ['--lo-bits', '1']) == 2
    assert split.main(args + ['--scale-format', 'u8_superscale']) == 2
    assert not out.exists()
    assert split.main(args + ['--scale-format', 'u8_superscale', '--lo-bits', '1']) == 0
    assert split.main(['verify', '--pack', str(pack), '--split', str(out)]) == 0
    assert 'source-correct v2 payload' in capsys.readouterr().out


# ------------------------------------------------------------------ the C reader

@pytest.fixture(scope='session')
def reader(tmp_path_factory):
    cc = shutil.which('clang') or shutil.which('cc')
    if not cc:
        pytest.skip('no C compiler')
    exe = tmp_path_factory.mktemp('creader') / 'test_bitplanes'
    cmd = [cc, '-O1', '-std=c11', '-pedantic', '-Wall', '-Wextra', '-Werror', '-o', str(exe), str(PACK_DIR / 'tests' / 'test_bitplanes.c'),
           str(REPO / 'src' / 'packfmt' / 'bitplanes.c'), str(REPO / 'src' / 'packfmt' / 'internal.c'), '-lz']
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    return exe


def run_reader(exe, split_dir, base_dir=None):
    r = subprocess.run([str(exe), str(split_dir), *([str(base_dir)] if base_dir else [])], capture_output=True, text=True,
                       timeout=120, check=False)
    return r.returncode, r.stdout


def geom_lines(out):
    return [ln for ln in out.splitlines() if ln.startswith('GEOM')]


def expected_geom_lines(g):
    def pair(r):
        return f'{r[0]},{r[1]}'
    head = (f'GEOM experts={g["experts"]} hidden={g["hidden"]} inter={g["inter"]} group={g["group"]} hi_first={g["hi"]["first"]} '
            f'hi_stride={g["hi"]["stride"]} hi_record={g["hi"]["record_bytes"]} lo_first={g["lo"]["first"]} '
            f'lo_stride={g["lo"]["stride"]} lo_blob={g["lo"]["blob_bytes"]} base_stride={g["base"]["stride"]} '
            f'base_blob={g["base"]["blob_bytes"]}')
    lines = [head]
    for name in ('gate_up', 'down'):
        t, b = g['tensors'][name], g['base']['tensors'][name]
        lines.append(f'GEOM {name} rows={t["rows"]} cols={t["cols"]} hi={pair(t["hi"])} scale={pair(t["scale"])} bias={pair(t["bias"])} '
                     f'lo={pair(t["lo"])} base_q={pair(b["q"])} base_scale={pair(b["scale"])} base_bias={pair(b["bias"])}')
    return lines


@pytest.mark.parametrize('which', ['full', 'layers_only', 'sparse'])
def test_c_reader_opens_binds_and_rebuilds_every_expert(reader, pack, request, which):
    root = request.getfixturevalue(which)
    m = manifest_of(root)
    for base in (pack, None):
        rc, out = run_reader(reader, root, base)
        assert rc == 0 and '\nOK ' in '\n' + out, out
        assert geom_lines(out) == expected_geom_lines(m['geometry'])
        scope = {'all_layers': 1, 'layer_subset': 2, 'expert_subset': 3}[m['scope']]
        assert f'OK scope={scope} layers={len(m["layers"])}' in out and f'base_verified={int(base is not None)}' in out


@pytest.mark.parametrize('tamper, rc, text', [
    ('hi_payload', 1, 'verify_expert'),
    ('lo_payload', 1, 'verify_expert'),
    ('header_crc', 2, 'rc=4'),
    ('truncate', 2, 'size'),
    ('missing', 2, 'rc='),
    ('scope_lie', 2, 'scope'),
    ('geometry_lie', 2, 'geometry'),
    ('unsorted_ids', 2, 'expert_ids'),
    ('base_manifest_changed', 2, 'rc=6'),
    ('manifest_pack_id', 2, 'header metadata'),
    ('base_other_pack', 2, 'rc=6'),
    ('base_blob_drift', 1, 'differs from the base file'),
])
def test_c_reader_rejects_what_python_verify_rejects(reader, pack, sparse, tmp_path, tamper, rc, text):
    bad = clone(sparse, tmp_path)
    base = pack
    m = manifest_of(bad)
    g, e = m['geometry'], m['layers'][1]
    if tamper == 'hi_payload':
        flip(bad / e['hi_file'], g['hi']['first'] + 5 * g['hi']['stride'] + 40)
    elif tamper == 'lo_payload':
        flip(bad / e['lo_file'], g['lo']['first'] + 1 * g['lo']['stride'] + 40)
    elif tamper == 'header_crc':
        flip(bad / e['lo_file'], 300)
    elif tamper == 'truncate':
        os.truncate(bad / e['hi_file'], (bad / e['hi_file']).stat().st_size - PAGE)
    elif tamper == 'missing':
        (bad / e['lo_file']).unlink()
    elif tamper == 'scope_lie':
        m['scope'] = 'layer_subset'
        m['inventory']['complete_inventory'] = False
        write_manifest(bad, m)
    elif tamper == 'geometry_lie':
        m['geometry']['lo']['stride'] += PAGE
        write_manifest(bad, m)
    elif tamper == 'unsorted_ids':
        m['layers'][0]['expert_ids'] = [5, 1, 6]
        write_manifest(bad, m)
    elif tamper == 'base_manifest_changed':
        base = clone(pack, tmp_path, 'basecopy')
        (base / 'manifest.json').write_bytes((base / 'manifest.json').read_bytes() + b'\n')
    elif tamper == 'manifest_pack_id':
        m['base']['pack_id'] = 'f' * 32
        write_manifest(bad, m)
    elif tamper == 'base_other_pack':
        base = clone(pack, tmp_path, 'basecopy')
        raw = (base / 'manifest.json').read_bytes()
        pid = split.Base(pack).pack_id.encode()
        assert raw.count(pid) >= 1
        (base / 'manifest.json').write_bytes(raw.replace(pid, b'f' * 32))
    elif tamper == 'base_blob_drift':
        base = clone(pack, tmp_path, 'basecopy')
        sb = split.Base(base)
        flip(sb.path(False, 2), PAGE + 5 * sb.base_stride + 3)
    got, out = run_reader(reader, bad, base)
    assert got == rc and text in out, (got, out)


# ------------------------------------------------------------------ the real model's layer 0 (skipped without the staged pack)

def real_pack():
    explicit = os.environ.get('M1MOE_REAL_PACK')
    for p in ([Path(explicit)] if explicit else []) + sorted((Path.home() / 'm1moe' / 'models').glob('*/manifest.json')):
        root = p if p.is_dir() else p.parent
        try:
            doc = json.loads((root / 'manifest.json').read_text())
        except (OSError, ValueError):
            continue
        if doc.get('complete') is True and doc.get('model', {}).get('experts') == 256 and doc['model'].get('hidden') == 2048:
            return root
    return None


def test_real_model_layer0_sparse_split_roundtrips_and_the_c_reader_agrees(reader, tmp_path):
    root = real_pack()
    if root is None:
        pytest.skip('no staged real base pack (set M1MOE_REAL_PACK)')
    out = tmp_path / 'real'
    ids = [0, 3, 200, 255]
    m = split.build_split(root, out, layers=[0], experts=ids, min_free_gib=0)
    assert m['scope'] == 'expert_subset' and m['geometry']['hi']['record_bytes'] == 983040 and m['geometry']['lo']['blob_bytes'] == 786432
    rep = verify(root, out, base_sha256=False)
    assert rep.ok, [c for c in rep.checks if c['status'] != 'pass']
    rc, text = run_reader(reader, out, root)
    assert rc == 0 and 'OK scope=3 layers=1 experts=256 present=4 base_verified=1' in text, text
    assert geom_lines(text) == expected_geom_lines(m['geometry'])
