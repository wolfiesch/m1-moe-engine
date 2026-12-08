#!/usr/bin/env python3
"""Stage the 31 native ``mtp.*`` tensors (BF16, pinned upstream revision) as a local safetensors for the pure-Metal blk.40 MTP head.

Run from the repo root:  python3 phase2/slice_mtp.py {stage|verify} [--dest ~/m1moe/models/mtp-e45bb952] [--threads 4]

The Phase 1 source on the worker was removed after the pack was built, so the tensors are fetched as bounded HTTP byte ranges
(<= 16 MiB per response, never a whole shard) straight from the pinned upstream revision.  Nothing touches the worker.
Identity is tied to the Phase 1 pack manifest: index file sha256, per-shard header sha256 + size (and the hub's LFS sha256/size of
each shard), names_sha256 of the omitted ``mtp`` group, the exact 1,717,249,536 expected bytes, and ``Content-Range`` of every response.

Destination (local only, never committed):
    mtp.safetensors              header + the 31 tensors, dtype/shape preserved, sorted by name, contiguous, no padding
    model.safetensors.index.json weight_map for all 31 names -> mtp.safetensors, metadata.total_size
    config.json                  the pinned upstream config (sha256-checked)
    source.json                  the receipt below
Committed receipt: ``phase2/results/mtp-source.json`` (source pins, tensor table with source/dest offsets and sha256, per-range sha256).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import struct
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RESULTS = REPO / 'phase1' / 'results'
RECEIPT = HERE / 'results' / 'mtp-source.json'

HF_REPO = 'Qwen/Qwen4-35B-A3B'
REVISION = 'e45bb9529f2e6c3f4c2c91984926a3e1619f296d'
BASE = f'https://huggingface.co/{HF_REPO}/resolve/{REVISION}/'
API = f'https://huggingface.co/api/models/{HF_REPO}/revision/{REVISION}?blobs=true'
DEFAULT_DEST = '~/m1moe/models/mtp-e45bb952'
EXPECTED_TENSORS = 31
EXPECTED_BYTES = 1_717_249_536
CHUNK = 16 << 20
DEST_FILE = 'mtp.safetensors'
ITEMSIZE = {'BF16': 2, 'F16': 2, 'F32': 4, 'U8': 1, 'I64': 8, 'I32': 4, 'I16': 2, 'U32': 4}


def sha256(b) -> str:
    return hashlib.sha256(b).hexdigest()


def http(url, lo=None, hi=None, retries=5):
    """GET url (a byte range when lo/hi given); returns (body, headers, total_size_from_Content-Range).  hi is inclusive."""
    last = None
    for attempt in range(retries):
        try:
            headers = {'User-Agent': 'm1moe-slice-mtp'}
            if lo is not None:
                headers['Range'] = f'bytes={lo}-{hi}'
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                body = r.read()
                total = None
                if lo is not None:
                    m = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', r.headers.get('Content-Range', ''))
                    if r.status != 206 or not m or (int(m[1]), int(m[2])) != (lo, hi):
                        raise RuntimeError(f'{url}: bad range response status={r.status} Content-Range={r.headers.get("Content-Range")}')
                    total = int(m[3])
                    if len(body) != hi - lo + 1:
                        raise RuntimeError(f'{url}: short read {len(body)} != {hi - lo + 1}')
                return body, r.headers, total
        except Exception as e:  # noqa: BLE001 - retried, then re-raised below
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f'{url} [{lo}-{hi}] failed after {retries} attempts: {last}')


def load_pins():
    pm = json.loads(gzip.decompress((RESULTS / 'packed-manifest.json.gz').read_bytes()))
    src = pm['source']
    assert src['repo'] == HF_REPO and src['revision'] == REVISION, 'pack manifest pins a different source'
    group = next(g for g in pm['omitted'] if g['group'] == 'mtp')
    assert group['tensors'] == EXPECTED_TENSORS and group['bytes'] == EXPECTED_BYTES, group
    return src, group


def shard_header(name, pins):
    """Strict safetensors header of one remote shard, via two bounded ranges; identity-checked against the pack manifest."""
    b8, _, total = http(BASE + name, 0, 7)
    (n,) = struct.unpack('<Q', b8)
    assert 0 < n <= 16 << 20, (name, n)
    raw, _, _ = http(BASE + name, 8, 8 + n - 1)
    rec = pins['shards'][name]
    assert total == rec['bytes'], f'{name}: remote size {total} != pinned {rec["bytes"]}'
    assert sha256(b8 + raw) == rec['header_sha256'], f'{name}: header sha256 differs from the pinned source'
    doc = json.loads(raw)
    doc.pop('__metadata__', None)
    return doc, 8 + n, total, rec


def hub_lfs(pins, shards):
    """Hub-side LFS identity (sha256 + size of each whole shard) vs the sha256 the pack recorded when it hashed the staged source."""
    body, _, _ = http(API)
    sib = {s['rfilename']: s for s in json.loads(body)['siblings']}
    out = {}
    for s in shards:
        lfs, rec = sib[s]['lfs'], pins['shards'][s]
        assert lfs['size'] == rec['bytes'], (s, lfs['size'], rec['bytes'])
        if rec.get('sha256'):
            assert lfs['sha256'] == rec['sha256'], f'{s}: hub LFS sha256 != the sha256 recorded by the pack build'
        out[s] = {'lfs_sha256': lfs['sha256'], 'bytes': lfs['size']}
    return out


# ---------------------------------------------------------------------------------------------------- stage

def plan_tensors(pins, group):
    idx_raw, _, _ = http(BASE + 'model.safetensors.index.json')
    assert sha256(idx_raw) == pins['index_sha256'], 'index.json differs from the pinned source index'
    wm = json.loads(idx_raw)['weight_map']
    names = sorted(k for k in wm if k.startswith('mtp.'))
    assert len(names) == EXPECTED_TENSORS, len(names)
    assert sha256('\n'.join(names).encode()) == group['names_sha256'], 'mtp tensor names differ from the pack manifest'
    assert names[0] == group['first'] or group['first'] in names
    shards = sorted({wm[k] for k in names})
    heads, tensors, dst = {}, [], 0
    for s in shards:
        heads[s] = shard_header(s, pins)
    for name in names:
        doc, base, _, _ = heads[wm[name]]
        m = doc[name]
        lo, hi = m['data_offsets']
        numel = 1
        for d in m['shape']:
            numel *= d
        assert m['dtype'] in ITEMSIZE and hi - lo == numel * ITEMSIZE[m['dtype']], (name, m)
        tensors.append({'name': name, 'dtype': m['dtype'], 'shape': m['shape'], 'bytes': hi - lo,
                        'source': {'file': wm[name], 'offset': base + lo, 'bytes': hi - lo}, 'dest_rel': dst})
        dst += hi - lo
    assert dst == EXPECTED_BYTES, f'tensors sum to {dst}, expected {EXPECTED_BYTES}'
    return shards, heads, tensors


def dest_header(tensors, pins):
    doc = {'__metadata__': {'format': 'pt', 'source_repo': HF_REPO, 'source_revision': REVISION,
                            'note': 'native mtp.* tensors, byte-identical to the pinned upstream shards'}}
    for t in tensors:
        doc[t['name']] = {'dtype': t['dtype'], 'shape': t['shape'], 'data_offsets': [t['dest_rel'], t['dest_rel'] + t['bytes']]}
    raw = json.dumps(doc, separators=(',', ':')).encode()
    raw += b' ' * (-len(raw) % 8)
    return struct.pack('<Q', len(raw)) + raw


def chunks(tensors, data_base):
    for t in tensors:
        for off in range(0, t['bytes'], CHUNK):
            n = min(CHUNK, t['bytes'] - off)
            yield t, off, n, t['source']['offset'] + off, data_base + t['dest_rel'] + off


def local_pass(path: Path, head: bytes, tensors, recs):
    """Re-read the local file: header bytes, every range sha256, per-tensor sha256, whole-file sha256."""
    whole = hashlib.sha256()
    with open(path, 'rb') as f:
        assert f.read(len(head)) == head, 'local header differs from the expected safetensors header'
        whole.update(head)
        per = {t['name']: hashlib.sha256() for t in tensors}
        for r in recs:
            f.seek(r['dst_offset'])
            data = f.read(r['bytes'])
            assert len(data) == r['bytes'] and sha256(data) == r['sha256'], f'{r["tensor"]} @ {r["src_offset"]}: local range differs'
            per[r['tensor']].update(data)
            whole.update(data)
        assert f.read(1) == b'', 'trailing bytes in the local file'
    return {k: v.hexdigest() for k, v in per.items()}, whole.hexdigest()


def cmd_stage(args):
    os.nice(10)
    dest = Path(args.dest).expanduser()
    tmp = dest.with_name(dest.name + '.partial')
    if dest.exists() or tmp.exists():
        raise SystemExit(f'{dest} (or {tmp}) already exists; refusing to reuse a destination')
    t0 = time.time()
    pins, group = load_pins()
    shards, heads, tensors = plan_tensors(pins, group)
    lfs = hub_lfs(pins, shards)
    cfg, _, _ = http(BASE + 'config.json')
    assert sha256(cfg) == pins['config_sha256'], 'config.json differs from the pinned source config'

    head = dest_header(tensors, pins)
    data_base = len(head)
    tmp.mkdir(parents=True)
    fd = os.open(tmp / DEST_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.ftruncate(fd, data_base + EXPECTED_BYTES)
        os.pwrite(fd, head, 0)

        def work(c):
            t, _, n, src, dst = c
            data, _, total = http(BASE + t['source']['file'], src, src + n - 1)
            assert total == heads[t['source']['file']][2], 'shard size changed mid-run'
            os.pwrite(fd, data, dst)
            return {'tensor': t['name'], 'shard': t['source']['file'], 'src_offset': src, 'dst_offset': dst, 'bytes': n, 'sha256': sha256(data)}

        with ThreadPoolExecutor(max_workers=args.threads) as ex:
            recs = list(ex.map(work, chunks(tensors, data_base)))
        os.fsync(fd)
    finally:
        os.close(fd)
    assert sum(r['bytes'] for r in recs) == EXPECTED_BYTES

    per, whole = local_pass(tmp / DEST_FILE, head, tensors, recs)
    for t in tensors:
        t['sha256'] = per[t['name']]
        t['dest'] = {'file': DEST_FILE, 'offset': data_base + t['dest_rel'], 'bytes': t['bytes']}
        del t['dest_rel']
    index = {'metadata': {'total_size': EXPECTED_BYTES}, 'weight_map': {t['name']: DEST_FILE for t in tensors}}
    (tmp / 'model.safetensors.index.json').write_text(json.dumps(index, indent=1) + '\n')
    (tmp / 'config.json').write_bytes(cfg)
    receipt = {
        'format': 'm1moe-mtp-source', 'version': 1,
        'source': {'repo': HF_REPO, 'revision': REVISION, 'config_sha256': pins['config_sha256'], 'index_sha256': pins['index_sha256'],
                   'mtp_names_sha256': group['names_sha256'], 'pack_manifest': 'phase1/results/packed-manifest.json.gz',
                   'access': f'HTTP byte ranges of the pinned revision, <= {CHUNK >> 20} MiB per response, no whole-shard download; '
                             'phase1 worker source was already removed, worker not touched',
                   'shards': {s: {'bytes': heads[s][2], 'header_sha256': heads[s][3]['header_sha256'], 'data_base': heads[s][1],
                                  'hub_lfs_sha256': lfs[s]['lfs_sha256'], 'pack_recorded_sha256': heads[s][3].get('sha256')}
                             for s in shards}},
        'checks': {'tensors': len(tensors), 'bytes': EXPECTED_BYTES, 'names_sha256_match': True, 'index_sha256_match': True,
                   'header_sha256_match_all_shards': True, 'content_range_every_response': True, 'hub_lfs_size_and_sha_match_pack': True,
                   'local_range_and_tensor_sha256_reread': True, 'ranges': len(recs), 'max_range_bytes': max(r['bytes'] for r in recs)},
        'dest': {'path': args.dest, 'file': DEST_FILE, 'header_bytes': data_base, 'file_bytes': data_base + EXPECTED_BYTES,
                 'file_sha256': whole, 'index_sha256': sha256((tmp / 'model.safetensors.index.json').read_bytes()),
                 'layout': 'sorted by name, contiguous, no padding; offsets are absolute file offsets'},
        'built_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'seconds': round(time.time() - t0, 1),
        'script': 'phase2/slice_mtp.py', 'script_sha256': sha256(Path(__file__).read_bytes()),
        'tensors': tensors, 'ranges': recs,
    }
    text = json.dumps(receipt, indent=1) + '\n'
    (tmp / 'source.json').write_text(text)
    os.replace(tmp, dest)
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(text)
    print(f'staged {len(tensors)} tensors, {EXPECTED_BYTES} bytes in {len(recs)} ranges -> {dest} ({time.time() - t0:.0f}s), '
          f'file sha256 {whole[:16]}')


# ---------------------------------------------------------------------------------------------------- verify

def cmd_verify(args):
    dest = Path(args.dest).expanduser()
    r = json.loads(RECEIPT.read_text())
    pins, group = load_pins()
    assert r['source']['revision'] == REVISION and r['source']['index_sha256'] == pins['index_sha256']
    assert r['source']['config_sha256'] == pins['config_sha256'] and r['source']['mtp_names_sha256'] == group['names_sha256']
    tensors = r['tensors']
    assert len(tensors) == EXPECTED_TENSORS and sum(t['bytes'] for t in tensors) == EXPECTED_BYTES
    assert sha256('\n'.join(sorted(t['name'] for t in tensors)).encode()) == group['names_sha256']
    for s, rec in r['source']['shards'].items():
        assert rec['bytes'] == pins['shards'][s]['bytes'] and rec['header_sha256'] == pins['shards'][s]['header_sha256']
    path = dest / DEST_FILE
    with open(path, 'rb') as f:
        (n,) = struct.unpack('<Q', f.read(8))
        raw = f.read(n)
    doc = json.loads(raw)
    doc.pop('__metadata__')
    assert 8 + n == r['dest']['header_bytes'] and path.stat().st_size == r['dest']['file_bytes']
    for t in tensors:
        m = doc[t['name']]
        assert m['dtype'] == t['dtype'] and m['shape'] == t['shape'], t['name']
        assert 8 + n + m['data_offsets'][0] == t['dest']['offset'] and m['data_offsets'][1] - m['data_offsets'][0] == t['bytes']
    assert set(doc) == {t['name'] for t in tensors}
    idx = json.loads((dest / 'model.safetensors.index.json').read_text())
    assert idx['metadata']['total_size'] == EXPECTED_BYTES and set(idx['weight_map']) == set(doc)
    assert sha256((dest / 'model.safetensors.index.json').read_bytes()) == r['dest']['index_sha256']
    assert sha256((dest / 'config.json').read_bytes()) == pins['config_sha256']
    head = struct.pack('<Q', n) + raw
    per, whole = local_pass(path, head, tensors, r['ranges'])
    assert whole == r['dest']['file_sha256'], 'file sha256 differs from the receipt'
    for t in tensors:
        assert per[t['name']] == t['sha256'], t['name']
    assert all(x['bytes'] <= CHUNK for x in r['ranges'])
    print(f'mtp ok: {len(tensors)} tensors, {EXPECTED_BYTES} bytes, file sha256 {whole[:16]}, {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name, fn in (('stage', cmd_stage), ('verify', cmd_verify)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument('--dest', default=DEFAULT_DEST)
        p.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()
    args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
