"""End-to-end on a scaled synthetic checkpoint with the real layout: convert, independent decode, verify, failure modes."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import synth

import convert
import quant
import source as srclib
import verify

CHECKS = ['--checksums', 'sha256', '--experts-per-layer', 'all', '--rows-per-tensor', 'all',
          '--engram-rows', '1000000']


def run_convert(src, out, *extra, jobs=2):
    return convert.main(['--source', str(src), '--out', str(out), '--jobs', str(jobs), '--min-free-gib', '0', *extra])


def run_verify(src, out, report=None, *extra):
    args = ['--source', str(src), '--out', str(out), *(extra or CHECKS)]
    if report:
        args += ['--report', str(report)]
    return verify.main(args)


def failed(report, part=''):
    """True when some check whose name contains `part` failed (any failure when part is empty)."""
    return any(c['status'] == 'fail' and part in c['name'] for c in json.loads(Path(report).read_text())['checks'])


def manifest(out):
    return json.loads((Path(out) / 'manifest.json').read_text())


def data_files(out):
    return sorted(p.relative_to(out).as_posix() for p in Path(out).rglob('*.bin'))


@pytest.fixture(scope='module')
def src(tmp_path_factory):
    root = tmp_path_factory.mktemp('src')
    synth.build_source(root)
    return root


@pytest.fixture(scope='module')
def packed(src, tmp_path_factory):
    out = tmp_path_factory.mktemp('out') / 'packed'
    assert run_convert(src, out, '--with-mtp') == 0
    return out


@pytest.fixture
def copy_of(packed, tmp_path):
    dst = tmp_path / 'packed'
    shutil.copytree(packed, dst)
    return dst


# ------------------------------------------------------------------ independent decoding helpers

def source_f32(src, name, sel=None):
    s = srclib.open_source(src)
    t = s.tensors[name]
    raw = srclib.pread_exact(s.shards[t.shard].path, t.start, t.nbytes)
    x = quant.bf16_to_f32(raw.view(np.uint16)).reshape(t.shape)
    return x if sel is None else x[sel]


def unpack(buf, bits, k):
    """Little-endian bit packing, element j at bit j*bits (independent of quant.unpack_bits)."""
    n = len(buf) * 8 // bits
    value = int.from_bytes(bytes(buf), 'little')
    return np.array([(value >> (j * bits)) & ((1 << bits) - 1) for j in range(n)], dtype=np.float32).reshape(-1, k)


def decode_rows(q, s, b, bits, k):
    rows = q.shape[0]
    codes = np.stack([unpack(q[r], bits, k)[0] for r in range(rows)])
    sc = s.view(np.float16).astype(np.float32).reshape(rows, k // 64, 1)
    bi = b.view(np.float16).astype(np.float32).reshape(rows, k // 64, 1)
    return (codes.reshape(rows, k // 64, 64) * sc + bi).reshape(rows, k)


def assert_close_to_source(dec, ref, bits):
    g = ref.reshape(ref.shape[0], -1, 64)
    rng, lo = g.max(-1) - g.min(-1), g.min(-1)
    bound = rng / ((1 << bits) - 1) / 2 * (1 + 2.0 ** -9) + (rng + np.abs(lo)) * 2.0 ** -10 + 1e-12
    err = np.abs(dec.reshape(g.shape) - g).max(-1)
    assert (err <= bound).all(), float((err - bound).max())


def read_at(path, off, n):
    with open(path, 'rb') as fh:
        fh.seek(off)
        return np.frombuffer(fh.read(n), dtype=np.uint8)


# ------------------------------------------------------------------ the happy path

def test_convert_then_verify_passes_with_full_checks(src, packed, tmp_path):
    report = tmp_path / 'r.json'
    assert run_verify(src, packed, report) == 0
    rep = json.loads(report.read_text())
    for opts in (['--checksums', 'crc'], ['--checksums', 'none', '--experts-per-layer', '1', '--rows-per-tensor', '2',
                                          '--engram-rows', '16']):
        assert verify.main(['--source', str(src), '--out', str(packed), *opts]) == 0, opts
    assert rep['ok'] is True and rep['plan_provisional'] is True and rep['pack_id'] == manifest(packed)['pack_id']
    names = [c['name'] for c in rep['checks'] if c['status'] == 'pass']
    for part in ('source identity', 'files and headers', 'checksums', 'experts decode', 'resident decode',
                 'engram rows decode'):
        assert any(part in n for n in names), part
    man = manifest(packed)
    assert man['format'] == 'm1moe-pack' and man['format_version'] == 1 and man['complete'] is True
    assert man['coverage']['source_tensors'] == len(synth.spec_tensors(synth.scaled_config()))
    assert [o['group'] for o in man['omitted']] == ['vision'] and man['with_mtp'] is True
    assert not list(packed.rglob('*.partial')) and not (packed / convert.JOURNAL).exists()
    assert data_files(packed) == ['engram/layer_01.bin', 'experts/layer_00.bin', 'experts/layer_01.bin',
                                  'experts/layer_02.bin', 'experts/layer_03.bin', 'experts/mtp_00.bin',
                                  'resident.bin']
    for rel, meta in man['files'].items():
        assert (packed / rel).stat().st_size == meta['bytes']
        assert meta['bytes'] % 16384 == 0 and (packed / rel).read_bytes()[:8] == b'M1MOEPK\0'


def test_expert_blob_decodes_to_source_with_gate_up_interleaved(src, packed):
    man = manifest(packed)
    geom, I, H = man['experts']['geometry'], man['model']['moe_intermediate'], man['model']['hidden']
    assert geom['blob_bytes'] <= geom['stride'] and geom['stride'] % 16384 == 0
    for layer, e in ((2, 5), (0, 0), (3, 7)):
        base = man['experts']['first_offset'] + e * geom['stride']
        path = packed / f'experts/layer_{layer:02d}.bin'
        planes = {}
        for tname in ('gate_up', 'down'):
            p = geom['tensors'][tname]['planes']
            planes[tname] = [read_at(path, base + off, size) for off, size in (p['q'], p['scale'], p['bias'])]
        pre = f'model.language_model.layers.{layer}.mlp.experts'
        gu = decode_rows(planes['gate_up'][0].reshape(2 * I, -1), planes['gate_up'][1], planes['gate_up'][2], 4, H)
        ref = source_f32(src, f'{pre}.gate_up_proj', e)
        assert_close_to_source(gu[0::2], ref[:I], 4)    # gate_i -> row 2i
        assert_close_to_source(gu[1::2], ref[I:], 4)    # up_i   -> row 2i+1
        assert not np.allclose(gu[0::2], gu[1::2])
        dn = decode_rows(planes['down'][0].reshape(H, -1), planes['down'][1], planes['down'][2], 4, I)
        assert_close_to_source(dn, source_f32(src, f'{pre}.down_proj', e), 4)
        assert not read_at(path, base + geom['blob_bytes'], geom['stride'] - geom['blob_bytes']).any()


def test_engram_rows_decode_at_their_global_ids(src, packed):
    (table,) = manifest(packed)['engram']
    geo, secs = table['geometry'], table['sections']
    rpp, rb, dim = geo['rows_per_page'], geo['row_bytes'], geo['dim']
    assert (dim, rb, rpp) == (128, 72, 56) and table['rows'] == sum(s['rows'] for s in secs)
    n = secs[0]['rows']
    picks = [0, rpp - 1, rpp, n - 1, n, n + rpp, 2 * n + 17, table['rows'] - 1]
    for gid in picks:
        sec = next(s for s in secs if s['row_start'] <= gid < s['row_start'] + s['rows'])
        local = gid - sec['row_start']
        off = sec['offset'] + (local // rpp) * 4096 + (local % rpp) * rb
        rec = read_at(packed / table['file'], off, rb)
        dec = decode_rows(rec[None, :dim // 2], rec[None, dim // 2:dim // 2 + 4], rec[None, dim // 2 + 4:], 4, dim)
        ref = source_f32(src, sec['source'], local)[None]
        assert_close_to_source(dec, ref, 4)
    page_tail = read_at(packed / table['file'], secs[0]['offset'] + rpp * rb, 4096 - rpp * rb)
    assert not page_tail.any()
    assert table['head_rows_used'] == sum(table['head_vocab_sizes'])
    assert table['heads_match_reference_primes'] and table['multipliers_match_reference_hash']


def test_resident_planes_raw_verbatim_and_quantized_decode(src, packed):
    man = manifest(packed)
    res = {e['name']: e for e in man['resident']['tensors']}
    f = packed / 'resident.bin'
    verbatim = ('model.language_model.layers.1.ple.ple_embedding.layer_multipliers',
                'model.language_model.layers.0.linear_attn.conv1d.weight', 'mtp.pre_fc_norm_hidden.weight')
    s = srclib.open_source(src)
    for name in verbatim:
        e = res[name]
        assert e['storage'] == 'raw'
        t = s.tensors[name]
        want = srclib.pread_exact(s.shards[t.shard].path, t.start, t.nbytes)
        off, size = e['planes']['data']
        assert size == t.nbytes and bytes(read_at(f, off, size)) == bytes(want)
    for name in ('model.language_model.embed_tokens.weight', 'model.language_model.layers.2.linear_attn.in_proj_qkv.weight',
                 'mtp.fc_hidden.weight'):
        e = res[name]
        assert e['storage'] == 'affine'
        rows, k = e['shape']
        bits = e['bits']
        got = []
        sel = [0, 1, 3, rows - 1]
        for r in sel:
            q = read_at(f, e['planes']['q'][0] + r * k * bits // 8, k * bits // 8)
            sc = read_at(f, e['planes']['scale'][0] + r * (k // 64) * 2, (k // 64) * 2)
            bi = read_at(f, e['planes']['bias'][0] + r * (k // 64) * 2, (k // 64) * 2)
            got.append(decode_rows(q[None], sc, bi, bits, k)[0])
        assert_close_to_source(np.stack(got), source_f32(src, name, sel), bits)


def test_default_plan_is_flagged_provisional_and_custom_plan_is_not(src, tmp_path):
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({'version': 1, 'group': 64, 'classes': {'lm_head': 8, 'embedding': 16, 'attn_proj': 6,
                                                                       'engram_table': 5}}))
    out = tmp_path / 'p'
    assert run_convert(src, out, '--plan', str(plan)) == 0
    man = manifest(out)
    assert man['quant']['plan_provisional'] is False and man['with_mtp'] is False
    assert sorted(o['group'] for o in man['omitted']) == ['mtp', 'vision']
    assert 'experts/mtp_00.bin' not in man['files']
    by = {e['name']: e for e in man['resident']['tensors']}
    assert by['lm_head.weight']['bits'] == 8 and by['model.language_model.embed_tokens.weight']['storage'] == 'raw'
    assert by['model.language_model.layers.3.self_attn.q_proj.weight']['bits'] == 6
    assert man['engram'][0]['geometry']['bits'] == 5 and man['engram'][0]['geometry']['row_bytes'] == 80 + 8
    assert run_verify(src, out, tmp_path / 'rep.json') == 0
    assert json.loads((tmp_path / 'rep.json').read_text())['plan_provisional'] is False


def test_output_is_independent_of_job_count(src, packed, tmp_path):
    out = tmp_path / 'serial'
    assert run_convert(src, out, '--with-mtp', jobs=1) == 0
    assert manifest(out)['pack_id'] == manifest(packed)['pack_id']
    assert data_files(out) == data_files(packed)
    for rel in data_files(out):
        assert (out / rel).read_bytes() == (packed / rel).read_bytes(), rel


# ------------------------------------------------------------------ resume and refusal

def test_interrupted_conversion_resumes_to_identical_bytes(src, packed, tmp_path):
    out = tmp_path / 'resumed'
    assert run_convert(src, out, '--with-mtp', '--fail-after', '3', jobs=1) == 1
    assert not (out / 'manifest.json').exists() and (out / convert.JOURNAL).exists()
    assert run_verify(src, out, tmp_path / 'incomplete.json') == 1
    assert run_convert(src, out, '--with-mtp', jobs=1) == 1                       # refuses to guess without --resume
    assert run_convert(src, out, '--resume', jobs=1) == 1                          # different component selection: other pack id
    assert run_convert(src, out, '--with-mtp', '--resume', jobs=2) == 0
    assert run_verify(src, out, tmp_path / 'resumed.json') == 0
    for rel in data_files(packed):
        assert (out / rel).read_bytes() == (packed / rel).read_bytes(), rel
    assert run_convert(src, out, '--with-mtp', '--resume') == 0                    # already complete: no-op
    assert run_convert(src, out, '--with-mtp') == 1                                # completed pack is never overwritten


def test_disk_guard_refuses_before_writing_data(src, tmp_path):
    out = tmp_path / 'guarded'
    assert convert.main(['--source', str(src), '--out', str(out), '--min-free-gib', '1e9']) == 1
    assert not list(out.rglob('*.partial')) and not (out / 'manifest.json').exists()


def test_convert_rejects_incomplete_or_truncated_sources(src, tmp_path, capsys):
    for kind in ('missing', 'part', 'truncated'):
        bad = tmp_path / kind / 'src'
        shutil.copytree(src, bad)
        shard = sorted(bad.glob('*.safetensors'))[1]
        if kind == 'missing':
            shard.unlink()
        elif kind == 'part':
            shard.rename(str(shard) + '.part')
        else:
            with open(shard, 'r+b') as fh:
                fh.truncate(shard.stat().st_size - 100)
        out = tmp_path / kind / 'out'
        assert run_convert(bad, out) == 1, kind
        assert not (out / 'manifest.json').exists()
    err = capsys.readouterr().err
    assert 'is missing from' in err and 'download has not finished' in err and 'truncated' in err


def test_convert_rejects_source_without_pinned_digests_mismatch(src, tmp_path, capsys):
    bad = tmp_path / 'src'
    shutil.copytree(src, bad)
    receipt = json.loads((bad / '.source.json').read_text())
    name = min(receipt['files'])
    receipt['files'][name]['bytes'] += 1
    (bad / '.source.json').write_text(json.dumps(receipt))
    assert run_convert(bad, tmp_path / 'out') == 1
    assert '.source.json records' in capsys.readouterr().err


# ------------------------------------------------------------------ verification failure modes

def test_verify_detects_truncated_and_missing_pack_files(src, copy_of, tmp_path):
    cases = [('experts/layer_02.bin', 'truncate'), ('engram/layer_01.bin', 'truncate'),
             ('resident.bin', 'truncate'), ('experts/mtp_00.bin', 'delete')]
    for rel, how in cases:
        out = tmp_path / rel.replace('/', '_')
        shutil.copytree(copy_of, out)
        if how == 'delete':
            (out / rel).unlink()
        else:
            with open(out / rel, 'r+b') as fh:
                fh.truncate((out / rel).stat().st_size - 16384)
        assert run_verify(src, out, tmp_path / 'r.json') == 1, rel
        assert failed(tmp_path / 'r.json', 'files'), rel


def test_verify_detects_flipped_bytes_in_payload_and_padding(src, copy_of, tmp_path):
    man = manifest(copy_of)
    geom = man['experts']['geometry']
    first = man['experts']['first_offset']
    targets = {
        'blob': ('experts/layer_03.bin', first + 6 * geom['stride'] + 100),
        'blob_padding': ('experts/layer_01.bin', first + 2 * geom['stride'] + geom['blob_bytes'] + 3),
        'engram': ('engram/layer_01.bin', man['engram'][0]['sections'][1]['offset'] + 4096 + 5),
        'engram_page_tail': ('engram/layer_01.bin', man['engram'][0]['sections'][2]['offset'] + 56 * 72 + 1),
        'resident': ('resident.bin', man['resident']['tensors'][0]['planes'][next(iter(man['resident']['tensors'][0]['planes']))][0] + 7),
    }
    strict = ('--checksums', 'crc', '--experts-per-layer', 'all', '--rows-per-tensor', 'all', '--engram-rows', '1000000')
    assert run_verify(src, copy_of, tmp_path / 'base.json', *strict) == 0
    expect = {'blob': 'checksums', 'blob_padding': 'experts decode', 'engram': 'engram', 'engram_page_tail': 'engram',
              'resident': 'resident'}
    for label, (rel, pos) in targets.items():
        out = tmp_path / label
        shutil.copytree(copy_of, out)
        with open(out / rel, 'r+b') as fh:
            fh.seek(pos)
            byte = fh.read(1)
            fh.seek(pos)
            fh.write(bytes([byte[0] ^ 0x5A]))
        assert run_verify(src, out, tmp_path / f'{label}.json', *strict) == 1, label
        assert failed(tmp_path / f'{label}.json', expect[label]), label


def test_verify_detects_header_and_manifest_tampering(src, copy_of, tmp_path):
    out = tmp_path / 'wrong_id'
    shutil.copytree(copy_of, out)
    with open(out / 'experts/layer_00.bin', 'r+b') as fh:
        fh.seek(16)
        fh.write(b'\xff')                                   # pack_id field of the file header
    assert run_verify(src, out, tmp_path / 'a.json') == 1

    out = tmp_path / 'incomplete'
    shutil.copytree(copy_of, out)
    man = manifest(out)
    man['complete'] = False
    (out / 'manifest.json').write_text(json.dumps(man))
    assert run_verify(src, out, tmp_path / 'b.json') == 1

    out = tmp_path / 'no_manifest'
    shutil.copytree(copy_of, out)
    (out / 'manifest.json').unlink()
    assert run_verify(src, out, tmp_path / 'c.json') == 1

    out = tmp_path / 'version'
    shutil.copytree(copy_of, out)
    man = manifest(out)
    man['format_version'] = 2
    (out / 'manifest.json').write_text(json.dumps(man))
    assert run_verify(src, out, tmp_path / 'd.json') == 1


def test_verify_detects_pack_built_from_a_different_or_changed_source(src, packed, tmp_path):
    other = tmp_path / 'other'
    synth.build_source(other, with_vision=False)
    assert run_verify(other, packed, tmp_path / 'a.json') == 1
    assert failed(tmp_path / 'a.json', 'identity')

    changed = tmp_path / 'changed'
    shutil.copytree(src, changed)
    victim = srclib.open_source(changed).tensors['model.language_model.layers.2.linear_attn.in_proj_qkv.weight']
    with open(changed / victim.shard, 'r+b') as fh:         # same size and header, one weight changed
        fh.seek(victim.start + 4 * 128 * 2 + 6)
        fh.write(b'\x7f\x3f')
    assert run_verify(changed, packed, tmp_path / 'b.json') == 1
    assert failed(tmp_path / 'b.json', 'resident decode') and not failed(tmp_path / 'b.json', 'identity')


def test_verify_detects_truncated_source(src, packed, tmp_path):
    bad = tmp_path / 'src'
    shutil.copytree(src, bad)
    shard = min(bad.glob('*.safetensors'))
    with open(shard, 'r+b') as fh:
        fh.truncate(shard.stat().st_size - 64)
    assert run_verify(bad, packed, tmp_path / 'r.json') == 1


def test_synthetic_source_exercises_all_bucket_kinds(src):
    s = srclib.open_source(src)
    names = list(s.tensors)
    assert any('.ple.ple_embedding.ngram_embedding.shard_3' in n for n in names)
    assert any(n.startswith('model.visual.') for n in names) and any(n.startswith('mtp.layers.0.mlp.experts') for n in names)
    assert len({t.dtype for t in s.tensors.values()}) == 2 and len(s.shards) == 3


def _rewrite_i64(src_dir, name, values):
    t = srclib.open_source(src_dir).tensors[name]
    assert t.nbytes == 8 * len(values)
    with open(src_dir / t.shard, 'r+b') as fh:
        fh.seek(t.start)
        fh.write(np.asarray(values, dtype='<i8').tobytes())
    return t


def test_checkpoint_engram_head_buffers_are_authoritative(src, tmp_path, capsys):
    base = 'model.language_model.layers.1.ple.ple_embedding.'
    # multipliers that differ from the reference derivation: preserved verbatim, flagged, verified with a warning
    mult = tmp_path / 'mult'
    shutil.copytree(src, mult)
    ref = [int(x) for x in np.frombuffer(srclib.pread_exact(
        str(mult / srclib.open_source(mult).tensors[base + 'layer_multipliers'].shard),
        srclib.open_source(mult).tensors[base + 'layer_multipliers'].start, 24), dtype='<i8')]
    changed = [v + 2 for v in ref]
    _rewrite_i64(mult, base + 'layer_multipliers', changed)
    out = tmp_path / 'mult_out'
    assert run_convert(mult, out) == 0
    (tab,) = manifest(out)['engram']
    assert tab['layer_multipliers'] == changed and tab['multipliers_match_reference_hash'] is False
    assert tab['heads_match_reference_primes'] is True
    assert run_verify(mult, out, tmp_path / 'm.json') == 0
    assert any(c['status'] == 'warn' for c in json.loads((tmp_path / 'm.json').read_text())['checks'])

    # head offsets that are not the running sum of the head sizes would corrupt every lookup: refuse to pack
    bad = tmp_path / 'offs'
    shutil.copytree(src, bad)
    offs = srclib.open_source(bad).tensors[base + 'ngram_heads_offsets']
    good = np.frombuffer(srclib.pread_exact(str(bad / offs.shard), offs.start, offs.nbytes), dtype='<i8').tolist()
    _rewrite_i64(bad, base + 'ngram_heads_offsets', [good[0], *[v + 1 for v in good[1:]]])
    assert run_convert(bad, tmp_path / 'offs_out') == 1
    assert 'running sum' in capsys.readouterr().err
