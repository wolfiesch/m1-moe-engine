"""Planner on the real 1466-tensor checkpoint table: sizes, alignment, and exact partition (no weights needed)."""
import struct
import zlib
from itertools import pairwise

import pytest
from synth import real_config, real_tensor_table

import packfmt as fmt
import quant


@pytest.fixture(scope='module')
def real():
    table = real_tensor_table()
    tensors = [fmt.T(n, dt, tuple(sh), fmt.ITEMSIZE[dt] * _numel(sh), 'shard', 0) for n, (dt, sh) in table.items()]
    return tensors, fmt.ModelCfg.from_config(real_config())


def _numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def test_real_expert_blob_is_108_pages():
    geom = fmt.expert_geometry(2048, 512)
    assert geom['blob_bytes'] == 1_769_472 == 108 * 16384 and geom['stride'] == 1_769_472
    gu = geom['tensors']['gate_up']['planes']
    dn = geom['tensors']['down']['planes']
    assert gu['q'][1] == 1024 * 2048 // 2 and dn['q'][1] == 2048 * 512 // 2
    assert gu['scale'][1] == gu['bias'][1] == 1024 * 32 * 2
    # gate+up are one contiguous region ahead of down; every plane is 256 B aligned
    assert gu['q'][0] == 0 and dn['q'][0] >= gu['bias'][0] + gu['bias'][1]
    assert all(off % fmt.PLANE_ALIGN == 0 for t in geom['tensors'].values() for off, _ in t['planes'].values())


@pytest.mark.parametrize('with_mtp', [False, True])
def test_real_layout_partitions_every_tensor(real, with_mtp):
    tensors, cfg = real
    plan = quant.resolve_plan()['classes']
    layout = fmt.plan_layout(tensors, cfg, plan, with_mtp)
    cov = layout['coverage']
    assert cov['source_tensors'] == 1466
    assert cov['resident'] + cov['experts'] + cov['engram'] + cov['omitted'] == 1466
    files = layout['experts']['files']
    assert len(files) == (41 if with_mtp else 40) and sum(f['mtp'] for f in files) == int(with_mtp)
    assert {f['file'] for f in files if not f['mtp']} == {f'experts/layer_{i:02d}.bin' for i in range(40)}
    assert all(f['bytes'] == 16384 + 256 * 1_769_472 for f in files)
    omitted = {o['group'] for o in layout['omitted']}
    assert omitted == ({'vision'} if with_mtp else {'vision', 'mtp'})
    seen = [t for t in tensors if fmt.bucket_of(t.name, with_mtp).startswith('omit:')]
    assert sum(o['tensors'] for o in layout['omitted']) == len(seen) == cov['omitted']


def test_real_engram_table_keeps_row_ids_and_pages(real):
    tensors, cfg = real
    layout = fmt.plan_layout(tensors, cfg, quant.resolve_plan()['classes'], False)
    (table,) = layout['engram']
    assert table['file'] == 'engram/layer_01.bin' and table['layer'] == 1 and table['ple_layer_index'] == 0
    assert table['rows'] == 128 * 1_250_028 == 160_003_584
    geo = table['geometry']
    assert (geo['dim'], geo['row_bytes'], geo['rows_per_page']) == (128, 72, 56)
    secs = table['sections']
    assert [s['shard'] for s in secs] == list(range(128))
    assert secs[0]['row_start'] == 0 and secs[5]['row_start'] == 5 * 1_250_028   # global row id = shard*rows + local
    for a, b in pairwise(secs):
        assert b['row_start'] == a['row_start'] + a['rows'] and b['offset'] == a['offset'] + a['bytes']
    assert all(s['offset'] % fmt.PAGE == 0 and s['bytes'] % fmt.PAGE == 0 for s in secs)
    assert secs[0]['pages'] == -(-1_250_028 // 56)
    assert table['bytes'] == secs[-1]['offset'] + secs[-1]['bytes']
    # the 16 heads occupy global rows [offset, offset+size); padding rows fill up to the shard multiple
    sizes, offsets, padded = fmt.expected_engram_heads(cfg, 0)
    assert padded == 160_003_584 and len(sizes) == 16 and offsets[0] == 0
    assert all(o == sum(sizes[:i]) for i, o in enumerate(offsets)) and sum(sizes) <= padded
    assert all(s > 10_000_000 for s in sizes)


def test_real_resident_planes_are_aligned_disjoint_and_in_file(real):
    tensors, cfg = real
    res = fmt.plan_layout(tensors, cfg, quant.resolve_plan()['classes'], True)['resident']
    assert res['bytes'] % fmt.PAGE == 0
    spans = []
    for e in res['tensors']:
        for plane, (off, size) in e['planes'].items():
            assert off % (fmt.PAGE if size >= fmt.BIG_PLANE else fmt.PLANE_ALIGN) == 0, (e['name'], plane)
            spans.append((off, off + size, e['name']))
    spans.sort()
    assert spans[0][0] >= fmt.PAGE and spans[-1][1] <= res['bytes']
    assert all(a[1] <= b[0] for a, b in pairwise(spans))


def test_plan_changes_resident_size_and_pack_id(real):
    tensors, cfg = real
    base = quant.resolve_plan()['classes']
    wide = {**base, 'lm_head': 8, 'embedding': 16}
    a = fmt.plan_layout(tensors, cfg, base, False)['resident']['bytes']
    b = fmt.plan_layout(tensors, cfg, wide, False)['resident']['bytes']
    assert b > a
    ident = {'repo': 'r', 'revision': 'x'}
    ids = {fmt.compute_pack_id(ident, c, m) for c in (base, wide) for m in (False, True)}
    assert len(ids) == 4 and all(len(i) == 32 for i in ids)
    assert fmt.compute_pack_id(ident, base, False) == fmt.compute_pack_id(ident, dict(reversed(list(base.items()))), False)


def test_planner_refuses_unknown_and_incomplete_sources(real):
    tensors, cfg = real
    plan = quant.resolve_plan()['classes']
    with pytest.raises(fmt.PackError, match='no known destination'):
        fmt.plan_layout([*tensors, fmt.T('surprise.weight', 'BF16', (64, 64), 8192)], cfg, plan, False)
    gone = [t for t in tensors if t.name != 'model.language_model.layers.17.mlp.experts.down_proj']
    with pytest.raises(fmt.PackError, match='missing experts.down_proj'):
        fmt.plan_layout(gone, cfg, plan, False)
    short = [t for t in tensors if not t.name.endswith('ngram_embedding.shard_127.weight')]
    with pytest.raises(fmt.PackError, match='Engram shards'):
        fmt.plan_layout(short, cfg, plan, False)
    with pytest.raises(fmt.PackError, match='--with-mtp'):
        fmt.plan_layout([t for t in tensors if not t.name.startswith('mtp.')], cfg, plan, True)


def test_header_page_layout_and_crc():
    page = fmt.make_header(fmt.KIND_EXPERTS, 'ab' * 16, 123456, {'k': 1})
    assert len(page) == fmt.PAGE and page[:8] == fmt.MAGIC
    _, version, kind, _, size, hbytes, mlen, _ = fmt.PREFIX.unpack_from(page)
    assert (version, kind, size, hbytes) == (fmt.VERSION, fmt.KIND_EXPERTS, 123456, fmt.PAGE)
    assert page[fmt.PREFIX.size:fmt.PREFIX.size + mlen] == b'{"k":1}'
    assert struct.unpack_from('<I', page, fmt.PAGE - 4)[0] == zlib.crc32(page[:fmt.PAGE - 4])
    with pytest.raises(fmt.PackError):
        fmt.make_header(fmt.KIND_EXPERTS, 'ab' * 16, 1, {'big': 'x' * fmt.PAGE})
