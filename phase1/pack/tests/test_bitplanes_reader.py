"""Drive the C reader against v2, v3 and v4 sidecars, including valid-CRC metadata mutations."""
import json
import struct
import zlib

import packfmt as fmt
import pytest
import split
import synth
import test_split
from test_split import clone, expected_geom_lines, flip, geom_lines, manifest_of, pack_main, run_reader, write_manifest

# Expose the existing pack and harness fixtures to pytest in this module.
pack, reader, sparse = test_split.pack, test_split.reader, test_split.sparse
fit_store, v3_sparse, v4_hybrid = test_split.fit_store, test_split.v3_sparse, test_split.v4_hybrid


@pytest.fixture(scope='module')
def air_split(pack, tmp_path_factory):
    out = tmp_path_factory.mktemp('air-reader') / 'split'
    split.build_split(pack, out, layers=[0], experts=[1, 5], min_free_gib=0,
                      scale_format='u8_superscale', lo_bits=1)
    return out


def rewrite_header(path, *, version=None, edit=None):
    with path.open('r+b') as fh:
        page = bytearray(fh.read(fmt.PAGE))
        prefix = list(fmt.PREFIX.unpack_from(page))
        if version is not None:
            prefix[1] = version
        if edit is not None:
            start = fmt.PREFIX.size
            meta = json.loads(page[start:start + prefix[6]])
            edit(meta)
            data = fmt.canonical(meta)
            prefix[6] = len(data)
            page[start:-4] = data.ljust(fmt.PAGE - start - 4, b'\0')
        fmt.PREFIX.pack_into(page, 0, *prefix)
        struct.pack_into('<I', page, fmt.PAGE - 4, zlib.crc32(page[:-4]))
        fh.seek(0)
        fh.write(page)


def check_air_reader(reader, root, base, align):
    rc, out = run_reader(reader, root, base)
    assert rc == 0 and '\nOK ' in out, out
    g = manifest_of(root)['geometry']
    assert geom_lines(out) == expected_geom_lines(g)
    want = [f'V2 hi_bits=2 lo_bits=1 scale_format=2 expert_align={align}']
    for name in ('gate_up', 'down'):
        s, b = (g['tensors'][name][field] for field in ('scale_max', 'bias_max'))
        want.append(f'V2 {name} scale_max={s[0]},{s[1]} bias_max={b[0]},{b[1]}')
    assert [line for line in out.splitlines() if line.startswith('V2 ')] == want
    assert f'base_verified={int(base is not None)}' in out


@pytest.mark.parametrize('bind', [False, True])
def test_c_reader_v2_compact_hi_views_and_lossy_rebuild(reader, pack, air_split, bind):
    g = manifest_of(air_split)['geometry']
    assert g['hi']['stride'] == g['hi']['record_bytes'] < fmt.PAGE
    check_air_reader(reader, air_split, pack if bind else None, 256)


def test_c_reader_v2_page_aligned_fallback(reader, tmp_path):
    cfg = synth.scaled_config()
    cfg['text_config']['num_experts'] = 7  # the 8192-byte hi record cannot tile one page across seven experts
    source, base, out = (tmp_path / name for name in ('source', 'base', 'split'))
    synth.build_source(source, cfg=cfg, with_mtp=False)
    assert pack_main(['--source', str(source), '--out', str(base), '--jobs', '2']) == 0
    split.build_split(base, out, layers=[0], experts=[1, 5], min_free_gib=0,
                      scale_format='u8_superscale', lo_bits=1)
    g = manifest_of(out)['geometry']
    assert g['hi']['record_bytes'] < g['hi']['stride'] == fmt.PAGE
    check_air_reader(reader, out, base, fmt.PAGE)


@pytest.mark.parametrize('side', ['hi', 'lo'])
def test_c_reader_v2_detects_both_payload_crcs(reader, air_split, tmp_path, side):
    root = clone(air_split, tmp_path)
    m = manifest_of(root)
    g, layer = m['geometry'], m['layers'][0]
    expert = layer['expert_ids'][0]
    record_offset = g['tensors']['down']['bias_max' if side == 'hi' else 'lo'][0]
    flip(root / layer[f'{side}_file'], g[side]['first'] + expert * g[side]['stride'] + record_offset)
    rc, out = run_reader(reader, root)
    assert rc == 1 and f'FAIL verify_expert 0/{expert} rc 4' in out, out


@pytest.mark.parametrize(('field', 'value'), [
    ('hi_bits', 1), ('lo_bits', 2), ('scale_format', 2), ('expert_align', 16384), ('down_lo_bits', 2),
])
def test_c_reader_v2_rejects_bad_manifest_encoding(reader, air_split, tmp_path, field, value):
    root = clone(air_split, tmp_path)
    m = manifest_of(root)
    m['geometry'][field] = value
    write_manifest(root, m)
    rc, out = run_reader(reader, root)
    assert rc == 2 and 'open rc=2:' in out and 'geometry' in out, out


@pytest.mark.parametrize('side', ['hi', 'lo'])
def test_c_reader_v2_rejects_mixed_header_versions(reader, air_split, tmp_path, side):
    root = clone(air_split, tmp_path)
    layer = manifest_of(root)['layers'][0]
    rewrite_header(root / layer[f'{side}_file'], version=1)
    rc, out = run_reader(reader, root)
    assert rc == 2 and 'open rc=2:' in out and 'version' in out, out


@pytest.mark.parametrize('side', ['hi', 'lo'])
def test_c_reader_v2_rejects_bad_header_metadata(reader, air_split, tmp_path, side):
    root = clone(air_split, tmp_path)
    layer = manifest_of(root)['layers'][0]

    def edit(meta):
        if side == 'hi':
            meta['tensors']['down']['scale_max'][0] += 256
        else:
            del meta['lo_bits']

    rewrite_header(root / layer[f'{side}_file'], edit=edit)
    rc, out = run_reader(reader, root)
    assert rc == 2 and 'open rc=2:' in out and 'header metadata' in out, out


def test_c_reader_rejects_v2_base_expert_header(reader, pack, air_split, tmp_path):
    base = clone(pack, tmp_path)
    layer = manifest_of(air_split)['layers'][0]
    rewrite_header(base / layer['base_file'], version=2)
    rc, out = run_reader(reader, air_split, base)
    assert rc == 2 and 'open rc=6:' in out and 'base expert file v1 header' in out, out


def test_c_reader_rejects_v2_fields_under_v1_manifest_version(reader, sparse, tmp_path):
    root = clone(sparse, tmp_path)
    m = manifest_of(root)
    m['geometry'].update(hi_bits=2, lo_bits=1, scale_format='u8_superscale', expert_align=256)
    write_manifest(root, m)
    rc, out = run_reader(reader, root)
    assert rc == 2 and 'open rc=2:' in out and 'geometry' in out, out


@pytest.mark.parametrize('bind', [False, True])
def test_c_reader_v3_mixed_lo_ranges_and_lossy_rebuild(reader, pack, v3_sparse, bind):
    rc, out = run_reader(reader, v3_sparse, pack if bind else None)
    assert rc == 0 and '\nOK ' in out, out
    assert 'V3 hi_bits=2 lo_bits=1 down_lo_bits=2 scale_format=1 expert_align=16384' in out
    assert f'base_verified={int(bind)}' in out
    assert geom_lines(out) == expected_geom_lines(manifest_of(v3_sparse)['geometry'])
    assert 'lo_blob=4096' in out and 'lo=0,2048' in out and 'lo=2048,2048' in out


@pytest.mark.parametrize(('field', 'value'), [('down_lo_bits', None), ('down_lo_bits', 1), ('lo_bits', 2)])
def test_c_reader_v3_rejects_bad_manifest_encoding(reader, v3_sparse, tmp_path, field, value):
    root = clone(v3_sparse, tmp_path)
    m = manifest_of(root)
    if value is None:
        del m['geometry'][field]
    else:
        m['geometry'][field] = value
    write_manifest(root, m)
    rc, out = run_reader(reader, root)
    assert rc == 2 and 'open rc=2:' in out and 'geometry' in out, out


def test_c_reader_v3_requires_fitted_store_binding(reader, v3_sparse, tmp_path):
    root = clone(v3_sparse, tmp_path)
    m = manifest_of(root)
    del m['gate_up_fit']
    write_manifest(root, m)
    rc, out = run_reader(reader, root)
    assert rc == 2 and 'open rc=2:' in out and 'gate_up_fit' in out, out


@pytest.mark.parametrize('side', ['hi', 'lo'])
def test_c_reader_v3_requires_down_lo_bits_in_both_headers(reader, v3_sparse, tmp_path, side):
    root = clone(v3_sparse, tmp_path)
    layer = manifest_of(root)['layers'][0]
    rewrite_header(root / layer[f'{side}_file'], edit=lambda meta: meta.pop('down_lo_bits'))
    rc, out = run_reader(reader, root)
    assert rc == 2 and 'open rc=2:' in out and 'header metadata' in out, out


@pytest.mark.parametrize('bind', [False, True])
def test_c_reader_v4_serves_each_layer_with_its_own_geometry(reader, pack, v4_hybrid, bind):
    rc, out = run_reader(reader, v4_hybrid, pack if bind else None)
    assert rc == 0 and '\nOK ' in out, out
    m = manifest_of(v4_hybrid)
    assert 'V4 fit_layers=3' in out and 'present=6' in out and f'base_verified={int(bind)}' in out
    assert geom_lines(out) == expected_geom_lines(m['geometry'])
    assert [ln for ln in out.splitlines() if ln.startswith('TAIL')] == expected_geom_lines(m['tail_geometry'], 'TAIL')


@pytest.mark.parametrize(('value', 'text'), [
    (None, 'fit_layers'), (0, 'fit_layers'), (4, 'fit_layers'),
    (2, 'header metadata'),  # in range, but layer 2 holds v3 records
])
def test_c_reader_v4_rejects_a_cutoff_that_does_not_match_the_files(reader, v4_hybrid, tmp_path, value, text):
    root = clone(v4_hybrid, tmp_path)
    m = manifest_of(root)
    if value is None:
        del m['fit_layers']
    else:
        m['fit_layers'] = value
    write_manifest(root, m)
    rc, out = run_reader(reader, root)
    assert rc == 2 and 'open rc=2:' in out and text in out, out


def test_c_reader_v4_rejects_a_tail_geometry_that_is_not_v1(reader, v4_hybrid, tmp_path):
    root = clone(v4_hybrid, tmp_path)
    m = manifest_of(root)
    m['tail_geometry'] = m['geometry']
    write_manifest(root, m)
    rc, out = run_reader(reader, root)
    assert rc == 2 and 'open rc=2:' in out and 'tail_geometry' in out, out


@pytest.mark.parametrize(('index', 'version'), [(0, 3), (2, 1)])
def test_c_reader_v4_requires_wire_version_4_in_every_file_header(reader, v4_hybrid, tmp_path, index, version):
    root = clone(v4_hybrid, tmp_path)
    layer = manifest_of(root)['layers'][index]
    rewrite_header(root / layer['hi_file'], version=version)
    rc, out = run_reader(reader, root)
    assert rc == 2 and 'open rc=2:' in out and 'version' in out, out
