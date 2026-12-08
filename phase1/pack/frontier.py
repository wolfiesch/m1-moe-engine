#!/usr/bin/env python3
"""Derive a frontier-candidate m1moe-pack from a verified base pack without a second full download.

    frontier.py stage  --base BASE --receipt .source.json --plan plan.json --out STAGE [--remote URL|DIR]
    frontier.py build  --base BASE --source STAGE --plan plan.json --out NEW [--jobs N] [--link-mode auto|clone|copy]
    frontier.py verify --pack NEW --base BASE [--source STAGE] [--report r.json] [--receipt r.json]

A frontier plan changes the bits of some resident tensor classes; routed experts and Engram tables stay
as they are. `stage` fetches only the pinned BF16 bytes of the tensors whose encoding changes (HTTP range
reads, or a local directory in tests) into a sparse shard tree and proves them: each tensor requantised at
the *base* bits must reproduce the base manifest's tensor CRC. `build` writes a new pack: unchanged resident
planes are copied from the base (CRC-checked), changed ones are quantised from the staged BF16 with the
production quantiser, and every expert/Engram file is a copy-on-write clone (or copy) of its base file with a
freshly written header page, because every header carries the pack_id (a hardlink would keep the base id and
fail every validator). The files are byte-identical to what `convert.py --plan` writes from the complete
source. `verify` re-derives every digest from the finished pack and decodes each rebuilt matrix in full
against the staged BF16.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import fcntl
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import convert
import packfmt as fmt
import quant
import source as srclib
import verify as vfy
from packfmt import PackError

STAGE_DOC = '.range-stage.json'
STAGE_FORMAT = 'm1moe-range-stage-v1'
DERIVATION = 'frontier-repack-v1'
SEGMENT = 256 << 20
HASH_CHUNK = 8 << 20
RANGE_ATTEMPTS = 8
FICLONE = 0x40049409


def log(msg: str):
    print(f'{datetime.now(UTC):%H:%M:%S} frontier: {msg}', flush=True)


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_json_atomic(path: Path, doc, indent=1):
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w') as fh:
        json.dump(doc, fh, indent=indent)
        fh.write('\n')
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def jn(x):
    """JSON round trip, so layout tuples compare equal to the lists read back from a manifest."""
    return json.loads(json.dumps(x))


def pmap(fn, items: list, jobs: int) -> list:
    if jobs <= 1 or len(items) <= 1:
        return [fn(i) for i in items]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(fn, items))


# ---------------------------------------------------------------- base pack and plan

class Base:
    def __init__(self, root):
        self.root = Path(root)
        raw = (self.root / 'manifest.json').read_bytes()
        self.manifest_sha256 = sha256_hex(raw)
        self.m = json.loads(raw)
        if self.m.get('format') != fmt.FORMAT or not self.m.get('complete'):
            raise PackError(f'{root}: not a complete {fmt.FORMAT} pack')
        self.pack_id = self.m['pack_id']
        self.with_mtp = bool(self.m['with_mtp'])
        self.classes = dict(self.m['quant']['classes'])
        self.res = {e['name']: e for e in self.m['resident']['tensors']}


def load_plan(path) -> dict:
    """A frontier plan names every class: a silently defaulted class would change a tensor unnoticed."""
    plan = quant.resolve_plan(path)
    named = json.loads(Path(path).read_text()).get('classes', {})
    missing = [c for c in quant.CLASSES if c not in named]
    if missing:
        raise PackError(f'{path}: a frontier plan must name every class; missing {", ".join(missing)}')
    plan['source'] = Path(path).name
    return plan


def same_encoding(e: dict, b: dict | None) -> bool:
    """True when entry e of the new layout is stored exactly as base entry b (offsets may differ)."""
    if b is None:
        return False
    keys = ('class', 'dtype', 'shape', 'storage', 'bits', 'source_shard')
    return (all(e.get(k) == b.get(k) for k in keys)
            and {k: v[1] for k, v in e['planes'].items()} == {k: v[1] for k, v in b['planes'].items()})


def split_resident(layout: dict, base: Base):
    """(unchanged, changed) resident entries of the new layout against the base manifest."""
    keep, change = [], []
    for e in layout['resident']['tensors']:
        (keep if same_encoding(e, base.res.get(e['name'])) else change).append(e)
    return keep, change


def source_block(src: srclib.Source) -> dict:
    return {'repo': (src.receipt or {}).get('repo'), 'revision': (src.receipt or {}).get('revision'),
            'config_sha256': src.config_sha256, 'index_sha256': src.index_sha256,
            'index_total_size': src.index_total_size,
            'shards': {n: {'bytes': s.bytes, 'header_sha256': s.header_sha256,
                           **({'sha256': s.receipt_sha256} if s.receipt_sha256 else {})}
                       for n, s in sorted(src.shards.items())}}


def plan_new_layout(src: srclib.Source, base: Base, plan: dict):
    """Layout and pack_id of the candidate; refuses anything that is not the base's model and data layout."""
    cfg = fmt.ModelCfg.from_config(src.config)
    tensors = src.tensor_list()
    fmt.check_config_geometry(src.tensors, cfg)
    layout = fmt.plan_layout(tensors, cfg, plan['classes'], base.with_mtp)
    if src.index_total_size is not None and src.index_total_size != sum(t.nbytes for t in tensors):
        raise PackError('index metadata.total_size disagrees with the shard headers')
    if jn(source_block(src)) != base.m['source']:
        raise PackError('this source is not the one the base pack was converted from '
                        '(config, index, shard sizes, header digests or receipt digests differ)')
    if cfg.summary() != base.m['model']:
        raise PackError('model geometry differs from the base manifest')
    pack_id = fmt.compute_pack_id(src.identity(), plan['classes'], base.with_mtp)
    if pack_id == base.pack_id:
        raise PackError('the plan reproduces the base pack_id: the candidate would be the base pack')
    check_data_layout_unchanged(layout, base)
    return cfg, layout, pack_id


def check_data_layout_unchanged(layout: dict, base: Base):
    """Experts and Engram must sit exactly where the base put them, or reusing their bytes is wrong."""
    bx, lx = base.m['experts'], jn(layout['experts'])
    if (lx['geometry'] != bx['geometry'] or lx['first_offset'] != bx['first_offset']
            or lx['experts_per_file'] != bx['experts_per_file'] or len(lx['files']) != len(bx['files'])):
        raise PackError('expert layout differs from the base manifest (a changed expert/Engram class needs a '
                        'full conversion, not a resident re-encode)')
    for f, b in zip(lx['files'], bx['files']):
        if any(b.get(k) != v for k, v in f.items()):
            raise PackError(f'{f["file"]}: layout differs from the base manifest')
    lg = jn(layout['engram'])
    if len(lg) != len(base.m['engram']):
        raise PackError('Engram table count differs from the base manifest')
    for t, b in zip(lg, base.m['engram']):
        if (any(b.get(k) != v for k, v in t.items() if k != 'sections') or len(t['sections']) != len(b['sections'])
                or any(any(bs.get(k) != v for k, v in s.items()) for s, bs in zip(t['sections'], b['sections']))):
            raise PackError(f'{t["file"]}: Engram layout differs from the base manifest (changed engram_table '
                            'bits need a full conversion)')
    for key in ('omitted', 'coverage'):
        if jn(layout[key]) != base.m[key]:
            raise PackError(f'{key} differs from the base manifest')


# ---------------------------------------------------------------- stage: range-read the changed BF16 tensors

class Remote:
    """Byte ranges of the pinned files: an https prefix (curl -r) or a local directory (tests)."""

    def __init__(self, spec: str):
        self.spec = spec.rstrip('/')
        self.http = spec.startswith(('http://', 'https://'))

    def size(self, name: str, receipt: dict) -> int:
        item = receipt['files'].get(name)
        if item is not None:
            return item['bytes']
        if self.http:
            raise PackError(f'{name} is not listed in the source receipt')
        return os.path.getsize(Path(self.spec) / name)

    def read(self, name: str, lo: int, hi: int) -> bytes:
        if hi <= lo:
            return b''
        if not self.http:
            with open(Path(self.spec) / name, 'rb') as fh:
                fh.seek(lo)
                data = fh.read(hi - lo)
        else:
            cmd = ['curl', '-fsSL', '--connect-timeout', '20', '--speed-time', '20', '--speed-limit', '100000',
                   '--max-time', '1800', '-r', f'{lo}-{hi - 1}', f'{self.spec}/{name}']
            for attempt in range(1, RANGE_ATTEMPTS + 1):          # a stalled or reset transfer is retried afresh
                try:
                    data = subprocess.run(cmd, check=True, capture_output=True).stdout
                    break
                except subprocess.CalledProcessError as e:
                    if attempt == RANGE_ATTEMPTS:
                        raise PackError(f'{name} [{lo}, {hi}): curl exit {e.returncode} after {attempt} attempts') from e
                    log(f'{name} [{lo}, {hi}): curl exit {e.returncode}, retry {attempt}/{RANGE_ATTEMPTS - 1}')
                    time.sleep(3 * attempt)
        if len(data) != hi - lo:
            raise PackError(f'{name}: asked for bytes [{lo}, {hi}) and got {len(data)} (range not honoured?)')
        return data


def planes_crc(raw: np.ndarray, dtype: str, shape, bits: int) -> int:
    """CRC32 over q|scale|bias exactly as the pack stores a matrix quantised at `bits` (manifest crc32)."""
    rows, k = shape
    isz = fmt.ITEMSIZE[dtype]
    step = max(1, convert.QUANT_BLOCK // k)
    crc, scales, biases = 0, [], []
    for r in range(0, rows, step):
        r1 = min(rows, r + step)
        q, s, b = convert._planes(convert._f32(raw[r * k * isz:r1 * k * isz], dtype).reshape(r1 - r, k), bits)
        crc = zlib.crc32(q, crc)
        scales.append(s)
        biases.append(b)
    for plane in scales + biases:
        crc = zlib.crc32(plane, crc)
    return crc


def _validate_tensor(t: dict) -> dict:
    raw = srclib.pread_exact(t['path'], t['start'], t['nbytes'])
    crc = zlib.crc32(raw) if t['base_storage'] == 'raw' else planes_crc(raw, t['dtype'], t['shape'], t['base_bits'])
    return {'name': t['name'], 'crc32': crc, 'raw_sha256': hashlib.sha256(raw).hexdigest()}


def validate_tensors(src: srclib.Source, base: Base, change: list, jobs: int) -> dict:
    """Prove the staged bytes are the bytes the base was converted from: every changed tensor, encoded the
    way the base encoded it, must reproduce the base manifest's CRC (a sparse hole or a wrong byte cannot)."""
    tasks = []
    for e in change:
        t, b = src.tensors[e['name']], base.res[e['name']]
        tasks.append({'name': e['name'], 'path': src.shards[t.shard].path, 'start': t.start, 'nbytes': t.nbytes,
                      'dtype': e['dtype'], 'shape': e['shape'], 'base_storage': b['storage'],
                      'base_bits': b.get('bits')})
    out, bad = {}, []
    for t, r in zip(tasks, pmap(_validate_tensor, tasks, jobs)):
        want = base.res[t['name']]['crc32']
        out[t['name']] = {**r, 'base_crc32': want, 'match': r['crc32'] == want}
        if r['crc32'] != want:
            bad.append(t['name'])
    if bad:
        raise PackError(f'{len(bad)} of {len(tasks)} changed tensors do not reproduce the base pack CRC '
                        f'(wrong or missing source bytes?), e.g. {bad[0]}')
    return out


def segments_for(tensors: list) -> list:
    """Merge adjacent tensor ranges of one shard and cap each request at SEGMENT bytes."""
    by_shard: dict[str, list] = {}
    for t in tensors:
        by_shard.setdefault(t.shard, []).append((t.start, t.start + t.nbytes))
    out = []
    for shard, spans in sorted(by_shard.items()):
        spans.sort()
        merged = []
        for lo, hi in spans:
            if merged and merged[-1][1] == lo:
                merged[-1][1] = hi
            else:
                merged.append([lo, hi])
        for lo, hi in merged:
            while lo < hi:
                out.append((shard, lo, min(hi, lo + SEGMENT)))
                lo = out[-1][2]
    return out


def cmd_stage(args) -> int:
    base = Base(args.base)
    plan = load_plan(args.plan)
    receipt = json.loads(Path(args.receipt).read_text())
    msrc = base.m['source']
    if (receipt.get('repo'), receipt.get('revision')) != (msrc['repo'], msrc['revision']):
        raise PackError('receipt repo/revision differ from the base manifest source')
    remote = Remote(args.remote or f'https://huggingface.co/{receipt["repo"]}/resolve/{receipt["revision"]}')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    doc_path = out / STAGE_DOC
    doc = json.loads(doc_path.read_text()) if doc_path.exists() else None
    if doc and (doc.get('base_pack_id') != base.pack_id or doc.get('plan_classes') != plan['classes']):
        raise PackError(f'{out} was staged for another base or plan; choose a fresh --out')
    t0 = time.time()
    for name, want in (('config.json', msrc['config_sha256']), ('model.safetensors.index.json', msrc['index_sha256'])):
        p = out / name
        if not p.exists():
            data = remote.read(name, 0, remote.size(name, receipt))
            if sha256_hex(data) != want:
                raise PackError(f'{name}: digest differs from the base manifest source identity')
            p.write_bytes(data)
    index = json.loads((out / srclib.INDEX_NAME).read_bytes())
    for shard in sorted(set(index['weight_map'].values())):
        size, p = receipt['files'][shard]['bytes'], out / shard
        if msrc['shards'][shard].get('sha256') != receipt['files'][shard].get('sha256'):
            raise PackError(f'{shard}: receipt sha256 differs from the base manifest')
        if p.exists() and p.stat().st_size == size:
            continue
        (n,) = struct.unpack('<Q', remote.read(shard, 0, 8))
        if not 0 < n <= 100 << 20:
            raise PackError(f'{shard}: implausible header length {n}')
        head = struct.pack('<Q', n) + remote.read(shard, 8, 8 + n)
        if sha256_hex(head) != msrc['shards'][shard]['header_sha256']:
            raise PackError(f'{shard}: header differs from the header the base pack was converted from')
        tmp = p.with_name(p.name + '.partial')
        with open(tmp, 'wb') as fh:
            fh.write(head)
            fh.truncate(size)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    (out / srclib.RECEIPT_NAME).write_text(json.dumps(receipt, indent=2) + '\n')
    log(f'{len(index["weight_map"])} tensors indexed; shard headers match the base manifest')

    src = srclib.open_source(out)
    _, layout, pack_id = plan_new_layout(src, base, plan)
    _, change = split_resident(layout, base)
    if not change:
        raise PackError('the plan changes no resident tensor')
    todo = [src.tensors[e['name']] for e in change]
    need = sum(t.nbytes for t in todo)
    log(f'{len(todo)} tensors in {len({t.shard for t in todo})} shards change encoding: '
        f'{need / 2**20:.1f} MiB of BF16')
    convert.check_disk(out, need, args.min_free_gib)
    if doc is None:
        doc = {'format': STAGE_FORMAT, 'complete': False, 'repo': receipt['repo'], 'revision': receipt['revision'],
               'base_pack_id': base.pack_id, 'plan_classes': plan['classes'],
               'remote': 'local-directory' if not remote.http else f'{receipt["repo"]}@{receipt["revision"]}',
               'segments': [], 'tensors': {}}
    done = {tuple(s) for s in doc['segments']}
    for shard, lo, hi in segments_for(todo):
        if (shard, lo, hi) in done:
            continue
        data = remote.read(shard, lo, hi)
        fd = os.open(out / shard, os.O_WRONLY)
        try:
            os.pwrite(fd, data, lo)
            os.fsync(fd)
        finally:
            os.close(fd)
        doc['segments'].append([shard, lo, hi])
        write_json_atomic(doc_path, doc)
        log(f'{shard} [{lo}, {hi}) {(hi - lo) / 2**20:.0f} MiB')
    checked = validate_tensors(src, base, change, args.jobs)
    doc['tensors'] = {e['name']: {
        'shard': src.tensors[e['name']].shard, 'lo': src.tensors[e['name']].start,
        'hi': src.tensors[e['name']].start + src.tensors[e['name']].nbytes, 'dtype': e['dtype'],
        'shape': e['shape'], 'raw_sha256': checked[e['name']]['raw_sha256'],
        'base_crc32': checked[e['name']]['base_crc32'], 'base_storage': base.res[e['name']]['storage'],
        'base_bits': base.res[e['name']].get('bits')} for e in change}
    doc.update(complete=True, bytes=sum(s[2] - s[1] for s in doc['segments']), pack_id_candidate=pack_id,
               created_utc=datetime.now(UTC).isoformat(timespec='seconds'))
    write_json_atomic(doc_path, doc)
    log(f'staged and validated {len(change)} tensors, {doc["bytes"] / 2**20:.1f} MiB in {len(doc["segments"])} '
        f'ranges, {time.time() - t0:.0f}s (candidate pack_id {pack_id})')
    return 0


def stage_evidence(src: srclib.Source, base: Base) -> dict | None:
    p = Path(src.root) / STAGE_DOC
    if not p.exists():
        return None
    doc = json.loads(p.read_text())
    if doc.get('format') != STAGE_FORMAT or not doc.get('complete') or doc.get('base_pack_id') != base.pack_id:
        raise PackError(f'{p}: staging is incomplete or was made for another base pack')
    return {'bytes': doc['bytes'], 'ranges': len(doc['segments']), 'tensors': len(doc['tensors']),
            'doc_sha256': sha256_hex(p.read_bytes())}


# ---------------------------------------------------------------- build

def clone_file(src: str, dst: str):
    """Copy-on-write clone (APFS clonefile / Linux FICLONE). Raises OSError when the filesystem cannot."""
    if sys.platform == 'darwin':
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.clonefile(os.fsencode(src), os.fsencode(dst), 0) != 0:
            e = ctypes.get_errno()
            raise OSError(e, os.strerror(e))
        return
    with open(src, 'rb') as s, open(dst, 'xb') as d:
        try:
            fcntl.ioctl(d.fileno(), FICLONE, s.fileno())
        except OSError:
            d.close()
            os.unlink(dst)
            raise


def _drop(fd: int, off: int, n: int):
    """Release page cache for a range already consumed, so a 30 GiB copy does not evict a neighbour's mmap."""
    if hasattr(os, 'posix_fadvise'):
        os.posix_fadvise(fd, off, n, os.POSIX_FADV_DONTNEED)


def copy_gentle(src: str, dst: str):
    """Chunked copy that syncs and drops its own page cache as it goes (shutil would fill RAM with both files)."""
    sfd = os.open(src, os.O_RDONLY)
    dfd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        off, window = 0, 0
        while True:
            buf = os.pread(sfd, HASH_CHUNK, off)
            if not buf:
                break
            os.pwrite(dfd, buf, off)
            off += len(buf)
            if off - window >= SEGMENT:
                os.fdatasync(dfd)
                _drop(sfd, window, off - window)
                _drop(dfd, window, off - window)
                window = off
        os.fsync(dfd)
        _drop(sfd, window, off - window)
        _drop(dfd, window, off - window)
    finally:
        os.close(sfd)
        os.close(dfd)


def derive_copy(src: str, dst: str, mode: str) -> str:
    if mode == 'clone':
        clone_file(src, dst)
        method = 'clone'
    else:
        copy_gentle(src, dst)
        method = 'copy'
    os.chmod(dst, 0o644)
    return method


def probe_clone(base_root: Path, out: Path) -> str:
    probe = out / '.clone-probe'
    try:
        clone_file(str(base_root / 'manifest.json'), str(probe))
        return 'clone'
    except OSError:
        return 'copy'
    finally:
        if probe.exists():
            probe.unlink()


def _digest_expert(fd: int, size: int, hdr: bytes, first: int, stride: int, n: int) -> dict:
    if first + n * stride != size or first < len(hdr):
        raise PackError(f'expert file is {size} bytes, layout implies {first + n * stride}')
    sha = hashlib.sha256(hdr)
    off = len(hdr)
    while off < first:                       # padding between the header page and the first blob (none in v1)
        buf = os.pread(fd, min(HASH_CHUNK, first - off), off)
        sha.update(buf)
        off += len(buf)
    crcs = []
    for i in range(n):
        buf = os.pread(fd, stride, first + i * stride)
        _drop(fd, first + i * stride, stride)
        if len(buf) != stride:
            raise PackError('short read while hashing an expert file')
        sha.update(buf)
        crcs.append(zlib.crc32(buf))
    return {'sha256': sha.hexdigest(), 'blob_crc32': crcs}


def _digest_section(fd: int, off: int, n: int) -> dict:
    crc, sha, done = 0, hashlib.sha256(), 0
    while done < n:
        buf = os.pread(fd, min(HASH_CHUNK, n - done), off + done)
        _drop(fd, off + done, len(buf))
        if not buf:
            raise PackError('short read while hashing an Engram section')
        crc = zlib.crc32(buf, crc)
        sha.update(buf)
        done += len(buf)
    return {'crc32': crc, 'sha256': sha.hexdigest()}


def _digest_file(fd: int, t: dict, hdr: bytes) -> dict:
    if t['kind'] == 'experts':
        return _digest_expert(fd, os.fstat(fd).st_size, hdr, t['first_offset'], t['stride'], t['n'])
    return {'sections': [_digest_section(fd, s['offset'], s['bytes']) for s in t['sections']]}


def _derive_file(t: dict) -> dict:
    """Worker: clone/copy one base file, rewrite its header page for the new pack_id, digest the result."""
    method = derive_copy(t['src'], t['dst'], t['mode'])
    fd = os.open(t['dst'], os.O_RDWR)
    try:
        old, new = os.pread(fd, fmt.PAGE, 0), t['header']
        if (len(old) != fmt.PAGE or zlib.crc32(old[:-4]) != struct.unpack('<I', old[-4:])[0]
                or old[16:32] != bytes.fromhex(t['base_pack_id']) or new[16:32] != bytes.fromhex(t['pack_id'])
                or old[:16] + old[32:-4] != new[:16] + new[32:-4]):
            raise PackError(f'{t["src"]}: base header page differs from the candidate layout beyond the pack_id')
        os.pwrite(fd, new, 0)
        os.fsync(fd)
        out = _digest_file(fd, t, new)
        if hasattr(os, 'posix_fadvise'):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return {'file': t['file'], 'method': method, **out}


def cmd_build(args) -> int:
    t0 = time.time()
    base = Base(args.base)
    plan = load_plan(args.plan)
    src = srclib.open_source(args.source)
    cfg, layout, pack_id = plan_new_layout(src, base, plan)
    keep, change = split_resident(layout, base)
    if not change:
        raise PackError('the plan changes no resident tensor')
    evidence = stage_evidence(src, base)
    files = convert.build_files(layout, cfg, pack_id, plan)
    res = layout['resident']
    class_delta = {c: [base.classes[c], plan['classes'][c]] for c in quant.CLASSES
                   if base.classes[c] != plan['classes'][c]}
    log(f'pack_id {pack_id}; base {base.pack_id}; changed classes: '
        + ', '.join(f'{c} {a}->{b}' for c, (a, b) in class_delta.items()))
    log(f'resident: {len(keep)} tensors copied from the base, {len(change)} re-encoded from BF16')
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise PackError(f'{out} is not empty; the candidate directory must be new')
    out.mkdir(parents=True, exist_ok=True)
    for sub in ('experts', 'engram'):
        (out / sub).mkdir(exist_ok=True)
    mode = args.link_mode if args.link_mode != 'auto' else probe_clone(base.root, out)
    data_files = [r for r in files if r != res['file']]
    data_bytes = sum(files[r]['size'] for r in data_files)
    convert.check_disk(out, res['bytes'] + (data_bytes if mode == 'copy' else len(data_files) * fmt.PAGE),
                       args.min_free_gib)
    log(f'expert/Engram files via {mode}: {data_bytes / 2**30:.2f} GiB logical in {len(data_files)} files')
    checked = validate_tensors(src, base, change, args.jobs)
    log(f'{len(checked)} source tensors reproduce the base CRCs at the base bits')

    # ---- resident.bin: base planes for unchanged tensors, quantiser output for changed ones
    part = convert.partial_path(out, res['file'])
    fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, files[res['file']]['header'])
        os.ftruncate(fd, res['bytes'])
        base_fd = os.open(base.root / 'resident.bin', os.O_RDONLY)
        try:
            for e in keep:
                b = base.res[e['name']]
                crc = 0
                for plane, (off, n) in e['planes'].items():
                    buf = os.pread(base_fd, n, b['planes'][plane][0])
                    if len(buf) != n:
                        raise PackError(f'{e["name"]}: short read from the base resident file')
                    crc = zlib.crc32(buf, crc)
                    os.pwrite(fd, buf, off)
                if crc != b['crc32']:
                    raise PackError(f'{e["name"]}: base resident planes do not match the base manifest CRC')
        finally:
            os.close(base_fd)
        for e in change:
            if e['storage'] == 'raw':
                t = src.tensors[e['name']]
                off, n = e['planes']['data']
                os.pwrite(fd, srclib.pread_exact(src.shards[t.shard].path, t.start, n), off)
        os.fsync(fd)
    finally:
        os.close(fd)
    quant_offs = {e['planes']['q'][0] for e in change if e['storage'] == 'affine'}
    units = [u for u in convert.build_units(layout, cfg, src, out)
             if u['kind'] == 'quant' and u['q_off'] in quant_offs]
    convert.run_pool(units, args.jobs, lambda u, r: None)
    digests = {}
    parts = [(e['name'], [tuple(p) for p in e['planes'].values()], False) for e in res['tensors']]
    convert.run_pool([{'kind': 'hash', 'id': 'res', 'file': res['file'], 'path': part, 'whole': True,
                       'parts': parts}], 1, lambda u, r: digests.__setitem__(u['id'], r))
    rd = digests['res']
    for e in res['tensors']:
        e['crc32'] = rd['parts'][e['name']]['crc32']
    for e in keep:
        if e['crc32'] != base.res[e['name']]['crc32']:
            raise PackError(f'{e["name"]}: copied planes changed CRC')
    os.rename(part, out / res['file'])
    log(f'resident.bin {res["bytes"] / 2**20:.0f} MiB written and hashed')

    # ---- experts and Engram: clone/copy + new header page + digests
    gx = layout['experts']
    tasks = []
    for f in gx['files']:
        tasks.append({'kind': 'experts', 'file': f['file'], 'first_offset': gx['first_offset'],
                      'stride': gx['geometry']['stride'], 'n': gx['experts_per_file']})
    for t in layout['engram']:
        tasks.append({'kind': 'engram', 'file': t['file'], 'sections': t['sections']})
    for t in tasks:
        t.update(src=str(base.root / t['file']), dst=convert.partial_path(out, t['file']),
                 header=files[t['file']]['header'], mode=mode, pack_id=pack_id, base_pack_id=base.pack_id)
    results = {}
    for r in pmap(_derive_file, tasks, args.jobs):
        results[r['file']] = r
        os.rename(convert.partial_path(out, r['file']), out / r['file'])
        log(f'{r["file"]}: {r["method"]}')
    expert_files = []
    for f, b in zip(gx['files'], base.m['experts']['files']):
        r = results[f['file']]
        if r['blob_crc32'] != b['blob_crc32']:
            raise PackError(f'{f["file"]}: expert blobs differ from the base manifest CRCs')
        expert_files.append({**f, 'blob_crc32': r['blob_crc32'], 'sha256': r['sha256']})
    for t, b in zip(layout['engram'], base.m['engram']):
        for got, want in zip(results[t['file']]['sections'], b['sections']):
            if got != {k: want[k] for k in got}:
                raise PackError(f'{t["file"]}: Engram section differs from the base manifest digests')

    # ---- manifest (written last; it is the completeness marker)
    manifest = {
        'format': fmt.FORMAT, 'format_version': fmt.VERSION, 'pack_id': pack_id, 'complete': True,
        'source': base.m['source'], 'model': base.m['model'],
        'quant': {'rule': fmt.QUANT_RULE, 'group': fmt.GROUP, 'scale_bias_dtype': 'float16',
                  'expert_bits': fmt.EXPERT_BITS, 'classes': plan['classes'],
                  'plan_provisional': plan['provisional'], 'plan_source': plan['source']},
        'alignment': base.m['alignment'], 'with_mtp': base.with_mtp,
        'files': {rel: {'bytes': f['size'], 'kind': fmt.KIND_NAMES[int.from_bytes(f['header'][12:16], 'little')]}
                  for rel, f in sorted(files.items())},
        'resident': {**res, 'sha256': rd['sha256']},
        'experts': {**gx, 'files': expert_files, 'gate_up_source_order': base.m['experts']['gate_up_source_order']},
        'engram': copy.deepcopy(base.m['engram']),
        'omitted': layout['omitted'], 'coverage': layout['coverage'],
        'derivation': {
            'kind': DERIVATION,
            'base': {'pack_id': base.pack_id, 'manifest_sha256': base.manifest_sha256},
            'changed_classes': class_delta,
            'resident': {'copied_tensors': len(keep), 'rebuilt_tensors': len(change),
                         'rebuilt_from': 'pinned BF16 source bytes, not dequantised Q4',
                         'source_check': 'each rebuilt tensor, quantised at the base bits, reproduces the base '
                                         'manifest CRC',
                         'range_stage': evidence},
            'experts_engram': {'data': 'byte-identical to the base (expert blob CRCs and Engram section digests '
                                       're-verified); only the header page is rewritten for this pack_id',
                               'method': sorted({r['method'] for r in results.values()})},
        },
        'build': {'created_utc': datetime.now(UTC).isoformat(timespec='seconds'),
                  'python': sys.version.split()[0], 'numpy': np.__version__, 'jobs': args.jobs,
                  'seconds': round(time.time() - t0, 1), 'tool': 'frontier.py'},
    }
    write_json_atomic(out / 'manifest.json', manifest)
    convert.fsync_dir(out)
    log(f'done: {out}, {sum(f["size"] for f in files.values()) / 2**30:.2f} GiB logical, {time.time() - t0:.0f}s')
    return 0


# ---------------------------------------------------------------- verify

class Report:
    def __init__(self):
        self.checks = []

    def add(self, name: str, problems: list, detail: str = ''):
        ok = not problems
        more = f' (+{len(problems) - 5} more)' if len(problems) > 5 else ''
        self.checks.append({'name': name, 'status': 'pass' if ok else 'fail',
                            'detail': detail if ok else '; '.join(problems[:5]) + more})
        print(f'frontier verify: {"PASS" if ok else "FAIL"} {name} - {self.checks[-1]["detail"]}', flush=True)

    @property
    def ok(self):
        return all(c['status'] == 'pass' for c in self.checks)


def _verify_file(t: dict) -> dict:
    fd = os.open(t['path'], os.O_RDONLY)
    try:
        hdr = os.pread(fd, fmt.PAGE, 0)
        out = {'file': t['file'], 'header': hdr == t['header'], **_digest_file(fd, t, hdr)}
        if hasattr(os, 'posix_fadvise'):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return out


_SOURCES: dict[str, vfy.Source] = {}


def _verify_tensor(t: dict) -> dict:
    """Independent full decode of one rebuilt matrix against the staged BF16: exact requantisation, bounds."""
    src = _SOURCES.get(t['source'])
    if src is None:
        src = _SOURCES[t['source']] = vfy.Source(t['source'])
    e, bits = t['entry'], t['entry']['bits']
    rows, k = e['shape']
    mm = vfy.Mapped(t['pack'])
    try:
        qrow, grow = k * bits // 8, k // vfy.G
        data = mm.u8
        qm = data[e['planes']['q'][0]:][:rows * qrow].reshape(rows, qrow)
        sm = data[e['planes']['scale'][0]:][:rows * grow * 2].view(np.float16).reshape(rows, grow)
        bm = data[e['planes']['bias'][0]:][:rows * grow * 2].view(np.float16).reshape(rows, grow)
        acc = vfy.Acc()
        step = max(1, (1 << 20) // k)
        for lo in range(0, rows, step):
            sel = slice(lo, min(rows, lo + step))
            acc.add(e['name'], vfy.compare_block(src.f32(e['name'], sel), vfy.unpack_codes(qm[sel], bits, k),
                                                 sm[sel], bm[sel], bits))
        problems, summary = acc.problems(), acc.summary()[e['name']]
        raw_sha = hashlib.sha256(memoryview(src.raw(e['name']))).hexdigest()
        del qm, sm, bm, data
    finally:
        mm.close()
    return {'name': e['name'], 'problems': problems, 'raw_sha256': raw_sha, **summary}


def class_bytes(m: dict) -> dict:
    out: dict = {}
    for e in m['resident']['tensors']:
        out[e['class']] = out.get(e['class'], 0) + sum(p[1] for p in e['planes'].values())
    return out


def cmd_verify(args) -> int:
    t0 = time.time()
    pack = Path(args.pack)
    rep = Report()
    m = json.loads((pack / 'manifest.json').read_text())
    problems = []
    if m.get('format') != fmt.FORMAT or m.get('format_version') != fmt.VERSION or m.get('complete') is not True:
        problems.append('not a complete m1moe-pack v1 manifest')
    if m.get('derivation', {}).get('kind') != DERIVATION:
        problems.append('manifest has no frontier derivation block')
    s = m['source']
    ident = {'repo': s['repo'], 'revision': s['revision'], 'config_sha256': s['config_sha256'],
             'index_sha256': s['index_sha256'],
             'shards': {n: [v['bytes'], v['header_sha256'], v.get('sha256')] for n, v in sorted(s['shards'].items())}}
    want = fmt.compute_pack_id(ident, m['quant']['classes'], m['with_mtp'])
    if want != m['pack_id']:
        problems.append(f'pack_id {m["pack_id"]} does not match the identity recomputed from the manifest ({want})')
    rep.add('manifest and pack_id', problems, f'pack_id {m["pack_id"]} reproduced from source identity and classes')

    model = m['model']
    ns = SimpleNamespace(hidden=model['hidden'], inter=model['moe_intermediate'])
    layout = {'resident': m['resident'], 'experts': m['experts'], 'engram': m['engram']}
    want_hdr = convert.build_files(layout, ns, m['pack_id'], {'classes': m['quant']['classes']})
    listed = set(m['files'])
    actual = {p.relative_to(pack).as_posix() for p in pack.rglob('*.bin')}
    problems = []
    if listed != actual or listed != set(want_hdr):
        problems.append(f'file set differs: manifest {len(listed)}, on disk {len(actual)}, layout {len(want_hdr)}')
    for rel in sorted(listed & actual & set(want_hdr)):
        if (pack / rel).stat().st_size != m['files'][rel]['bytes'] or m['files'][rel]['bytes'] != want_hdr[rel]['size']:
            problems.append(f'{rel}: size differs from the manifest/layout')
    rep.add('files', problems, f'{len(listed)} files, sizes agree with manifest and layout')

    res_unit = {'kind': 'hash', 'id': 'res', 'file': 'resident.bin', 'path': str(pack / 'resident.bin'),
                'whole': True, 'parts': [(e['name'], [tuple(p) for p in e['planes'].values()], False)
                                         for e in m['resident']['tensors']]}
    got = {}
    convert.run_pool([res_unit], 1, lambda u, r: got.__setitem__('res', r))
    problems = []
    if got['res']['sha256'] != m['resident']['sha256']:
        problems.append('resident.bin sha256 differs from the manifest')
    bad = [e['name'] for e in m['resident']['tensors'] if got['res']['parts'][e['name']]['crc32'] != e['crc32']]
    if bad:
        problems.append(f'{len(bad)} resident tensor CRCs differ, e.g. {bad[0]}')
    if (pack / 'resident.bin').read_bytes()[:fmt.PAGE] != want_hdr['resident.bin']['header']:
        problems.append('resident.bin header page differs from the layout')
    rep.add('resident digests', problems, f'sha256, header and {len(m["resident"]["tensors"])} tensor CRCs match')

    tasks = []
    for f in m['experts']['files']:
        tasks.append({'kind': 'experts', 'file': f['file'], 'path': str(pack / f['file']),
                      'header': want_hdr[f['file']]['header'], 'first_offset': m['experts']['first_offset'],
                      'stride': m['experts']['geometry']['stride'], 'n': m['experts']['experts_per_file']})
    for t in m['engram']:
        tasks.append({'kind': 'engram', 'file': t['file'], 'path': str(pack / t['file']),
                      'header': want_hdr[t['file']]['header'], 'sections': t['sections']})
    by_file = {r['file']: r for r in pmap(_verify_file, tasks, args.jobs)}
    problems, headers_ok = [], 0
    for f in m['experts']['files']:
        r = by_file[f['file']]
        headers_ok += r['header']
        if not r['header']:
            problems.append(f'{f["file"]}: header page differs from the layout')
        if r['sha256'] != f['sha256']:
            problems.append(f'{f["file"]}: sha256 differs from the manifest')
        if r['blob_crc32'] != f['blob_crc32']:
            problems.append(f'{f["file"]}: expert blob CRCs differ from the manifest')
    for t in m['engram']:
        r = by_file[t['file']]
        headers_ok += r['header']
        if not r['header']:
            problems.append(f'{t["file"]}: header page differs from the layout')
        if any(g != {k: w[k] for k in g} for g, w in zip(r['sections'], t['sections'])):
            problems.append(f'{t["file"]}: section digest differs from the manifest')
    rep.add('expert and Engram digests', problems,
            f'{headers_ok} header pages, {len(m["experts"]["files"])} expert files and {len(m["engram"])} Engram '
            'tables re-hashed')

    base = Base(args.base) if args.base else None
    changed_entries = []
    if base:
        problems = []
        if m['derivation']['base'] != {'pack_id': base.pack_id, 'manifest_sha256': base.manifest_sha256}:
            problems.append('derivation.base does not identify this base pack')
        if m['pack_id'] == base.pack_id:
            problems.append('candidate has the base pack_id')
        if [f['blob_crc32'] for f in m['experts']['files']] != [f['blob_crc32'] for f in base.m['experts']['files']]:
            problems.append('expert blob CRCs differ from the base')
        if m['engram'] != base.m['engram']:
            problems.append('Engram manifest entries differ from the base')
        changed = {c: [base.classes[c], m['quant']['classes'][c]] for c in quant.CLASSES
                   if base.classes[c] != m['quant']['classes'][c]}
        if changed != m['derivation']['changed_classes']:
            problems.append('derivation.changed_classes does not match the class bit difference')
        if m['model'] != base.m['model'] or m['source'] != base.m['source']:
            problems.append('model or source block differs from the base')
        base_fd = os.open(base.root / 'resident.bin', os.O_RDONLY)
        cand_fd = os.open(pack / 'resident.bin', os.O_RDONLY)
        same_n = 0
        try:
            for e in m['resident']['tensors']:
                b = base.res.get(e['name'])
                if not same_encoding(e, b):
                    changed_entries.append(e)
                    if b is not None and m['quant']['classes'].get(e['class']) == b.get('bits'):
                        problems.append(f'{e["name"]}: re-encoded although its class bits did not change')
                    continue
                same_n += 1
                for plane, (off, n) in e['planes'].items():
                    if os.pread(cand_fd, n, off) != os.pread(base_fd, n, b['planes'][plane][0]):
                        problems.append(f'{e["name"]}.{plane}: bytes differ from the base')
        finally:
            os.close(base_fd)
            os.close(cand_fd)
        if set(base.res) != {e['name'] for e in m['resident']['tensors']}:
            problems.append('resident tensor set differs from the base')
        rep.add('base relation', problems,
                f'classes {changed}; {same_n} resident tensors byte-identical to the base, '
                f'{len(changed_entries)} re-encoded; expert and Engram digests equal the base')

    stats = {}
    if args.source:
        if not base:
            raise PackError('--source needs --base (it names the re-encoded tensors)')
        stage = Path(args.source)
        problems = []
        tasks = [{'source': str(stage), 'pack': str(pack / 'resident.bin'), 'entry': e}
                 for e in changed_entries if e['storage'] == 'affine']
        for r in pmap(_verify_tensor, tasks, args.jobs):
            problems += [f'{r["name"]}: {p}' for p in r['problems']]
            stats[r['name']] = {k: r[k] for k in ('elements', 'rel_rmse', 'worst_err_over_scale', 'raw_sha256')}
        s = vfy.Source(str(stage))
        try:
            for e in changed_entries:
                if e['storage'] == 'raw':
                    off, n = e['planes']['data']
                    have = np.fromfile(pack / 'resident.bin', dtype=np.uint8, count=n, offset=off)
                    if not np.array_equal(have, s.raw(e['name'])):
                        problems.append(f'{e["name"]}: verbatim bytes differ from the staged source')
                    stats[e['name']] = {'raw_sha256': hashlib.sha256(memoryview(s.raw(e['name']))).hexdigest()}
        finally:
            s.close()
        rep.add('re-encoded tensors vs pinned BF16', problems,
                f'{len(tasks)} matrices decoded in full: exact requantisation, error within half a step')

    report = {'ok': rep.ok, 'pack': 'candidate pack directory', 'pack_id': m['pack_id'],
              'seconds': round(time.time() - t0, 1), 'checks': rep.checks}
    if args.report:
        write_json_atomic(Path(args.report), report)
    if args.receipt:
        if base is None:
            raise PackError('--receipt needs --base')
        write_json_atomic(Path(args.receipt), make_receipt(m, base, report, stats, pack, args.prereg))
    print(f'frontier verify: {"OK" if rep.ok else "FAILED"} in {time.time() - t0:.0f}s', flush=True)
    return 0 if rep.ok else 1


def inventory(pack: Path, base: Base, m: dict) -> list:
    """Storage of every candidate file next to its base file: size, link count, and whether it IS the base inode
    (it never may be: every header page carries the pack_id)."""
    methods = '+'.join(m['derivation']['experts_engram']['method'])
    rows = []
    for rel in sorted(m['files']):
        st = os.stat(pack / rel)
        bp = base.root / rel
        bst = os.stat(bp) if bp.exists() else None
        rows.append({'file': rel, 'bytes': st.st_size, 'nlink': st.st_nlink,
                     'shares_inode_with_base': bst is not None and (bst.st_dev, bst.st_ino) == (st.st_dev, st.st_ino),
                     'storage': 'rebuilt' if rel == 'resident.bin' else methods})
    return rows


def size_arithmetic(delta: int, prereg: str | None) -> dict | None:
    """Slot arithmetic of the frozen quality prereg: extra resident bytes cost low-plane slots of the plan table."""
    if not prereg:
        return None
    s = json.loads(Path(prereg).read_text())['criteria']['size']
    low = s['low_plane_bytes']
    lost = -(-max(delta, 0) // low)
    rows = {k: {'slots_after_resident': v, 'low_slots_lost': lost, 'flagged': lost > v}
            for k, v in s['plan_table_slots_after_resident'].items()}
    return {'low_plane_bytes': low, 'delta_resident_bytes': delta, 'rows': rows,
            'prereg_sha256': sha256_hex(Path(prereg).read_bytes())}


def make_receipt(m: dict, base: Base, report: dict, stats: dict, pack: Path, prereg: str | None = None) -> dict:
    bb, cb = class_bytes(base.m), class_bytes(m)
    classes = {}
    for c in list(quant.CLASSES) + ['verbatim']:
        if c == 'engram_table':
            row = {'base_bytes': sum(t['bytes'] for t in base.m['engram']),
                   'candidate_bytes': sum(t['bytes'] for t in m['engram'])}
        elif c in bb or c in cb:
            row = {'base_bytes': bb.get(c, 0), 'candidate_bytes': cb.get(c, 0)}
        else:
            continue
        row['delta_bytes'] = row['candidate_bytes'] - row['base_bytes']
        classes[c] = {'base_bits': base.classes.get(c), 'candidate_bits': m['quant']['classes'].get(c), **row}
    changed = []
    for e in m['resident']['tensors']:
        if not same_encoding(e, base.res.get(e['name'])):
            b = base.res[e['name']]
            changed.append({'name': e['name'], 'class': e['class'], 'shape': e['shape'], 'source_shard': e['source_shard'],
                            'base_bits': b.get('bits'), 'bits': e.get('bits'), 'base_crc32': b['crc32'],
                            'crc32': e['crc32'], 'planes': e['planes'],
                            **{k: v for k, v in stats.get(e['name'], {}).items()}})
    res_b, res_c = base.m['resident']['bytes'], m['resident']['bytes']
    return {
        'format': 'm1moe-frontier-candidate-receipt-v1',
        'created_utc': datetime.now(UTC).isoformat(timespec='seconds'),
        'pack_id': m['pack_id'],
        'base': {'pack_id': base.pack_id, 'manifest_sha256': base.manifest_sha256, 'classes': base.classes,
                 'plan_provisional': base.m['quant']['plan_provisional']},
        'candidate': {'classes': m['quant']['classes'], 'plan_provisional': m['quant']['plan_provisional'],
                      'plan_source': m['quant']['plan_source'],
                      'manifest_sha256': sha256_hex((pack / 'manifest.json').read_bytes())},
        'changed_classes': m['derivation']['changed_classes'],
        'bytes': {'resident_base': res_b, 'resident_candidate': res_c, 'resident_delta': res_c - res_b,
                  'experts': sum(f['bytes'] for f in m['experts']['files']),
                  'engram': sum(t['bytes'] for t in m['engram']),
                  'pack_total_candidate': sum(f['bytes'] for f in m['files'].values()),
                  'pack_total_base': sum(f['bytes'] for f in base.m['files'].values())},
        'classes': classes,
        'source': {'repo': m['source']['repo'], 'revision': m['source']['revision'],
                   'rebuilt_from': m['derivation']['resident']['rebuilt_from'],
                   'source_check': m['derivation']['resident']['source_check'],
                   'range_stage': m['derivation']['resident']['range_stage']},
        'storage': m['derivation']['experts_engram'],
        'inventory': inventory(pack, base, m),
        'size': size_arithmetic(res_c - res_b, prereg),
        'digests': {'resident_sha256': m['resident']['sha256'],
                    'expert_sha256': {f['file']: f['sha256'] for f in m['experts']['files']},
                    'engram_section_sha256': {t['file']: [s['sha256'] for s in t['sections']] for t in m['engram']}},
        'files': {rel: f['bytes'] for rel, f in sorted(m['files'].items())},
        'changed_tensors': changed,
        'verification': {'ok': report['ok'], 'checks': report['checks']},
    }


def _stream_compare(cfd: int, bfd: int, start: int, size: int, sha) -> bool:
    """True when candidate and base agree on [start, size); feeds the candidate bytes into `sha` (seeded by the caller
    with the header page) and releases the page cache as it goes."""
    same, off = True, start
    while off < size:
        n = min(HASH_CHUNK, size - off)
        a, b = os.pread(cfd, n, off), os.pread(bfd, n, off)
        if len(a) != n or len(b) != n:
            raise PackError('short read while comparing a candidate file with the base')
        same &= a == b
        sha.update(a)
        _drop(cfd, off, n)
        _drop(bfd, off, n)
        off += n
    return same


def cmd_headers(args) -> int:
    """Replication table for a clone-the-base-then-patch distribution: every non-resident candidate file is the base
    file with only its first header page replaced (proved byte-for-byte here), and the new resident.bin is hashed whole."""
    pack, base = Path(args.pack), Base(args.base)
    m = json.loads((pack / 'manifest.json').read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    rows, problems = [], []
    for rel in sorted(m['files']):
        cp, bp = pack / rel, base.root / rel
        csize = cp.stat().st_size
        cfd = os.open(cp, os.O_RDONLY)
        try:
            chdr = os.pread(cfd, fmt.PAGE, 0)
            full = hashlib.sha256(chdr)
            row = {'file': rel, 'bytes': csize, 'header_bytes': fmt.PAGE, 'header_sha256': sha256_hex(chdr)}
            prefix = fmt.PREFIX.unpack_from(chdr)
            if prefix[3].hex() != m['pack_id'] or prefix[4] != csize or prefix[5] != fmt.PAGE:
                problems.append(f'{rel}: header prefix disagrees with the candidate manifest')
            if rel == 'resident.bin':
                off = fmt.PAGE
                while off < csize:
                    buf = os.pread(cfd, min(HASH_CHUNK, csize - off), off)
                    full.update(buf)
                    _drop(cfd, off, len(buf))
                    off += len(buf)
                row.update(storage='rebuilt', full_sha256=full.hexdigest())
            else:
                bfd = os.open(bp, os.O_RDONLY)
                try:
                    bhdr = os.pread(bfd, fmt.PAGE, 0)
                    row['base_header_sha256'] = sha256_hex(bhdr)
                    if os.fstat(bfd).st_size != csize:
                        problems.append(f'{rel}: size differs from the base file')
                    same = _stream_compare(cfd, bfd, fmt.PAGE, csize, full)
                finally:
                    os.close(bfd)
                if not same:
                    problems.append(f'{rel}: bytes after the header page differ from the base file')
                row.update(storage='base_tail_plus_new_header', tail_bytes=csize - fmt.PAGE,
                           tail_identical_to_base=same, full_sha256=full.hexdigest())
                want = next((f['sha256'] for f in m['experts']['files'] if f['file'] == rel), None)
                if want is not None and want != row['full_sha256']:
                    problems.append(f'{rel}: full sha256 differs from the manifest')
        finally:
            os.close(cfd)
        (out / (rel.replace('/', '__') + '.hdr')).write_bytes(chdr)
        rows.append(row)
        log(f'{rel}: header page {row["header_sha256"][:12]}, full sha256 {row["full_sha256"][:12]}')
    doc = {'format': 'm1moe-frontier-replication-v1', 'pack_id': m['pack_id'], 'base_pack_id': base.pack_id,
           'manifest_sha256': sha256_hex((pack / 'manifest.json').read_bytes()),
           'base_manifest_sha256': base.manifest_sha256, 'header_page_bytes': fmt.PAGE,
           'header_dir': out.name, 'ok': not problems, 'problems': problems, 'files': rows}
    Path(args.report).write_text(json.dumps(doc, indent=1) + '\n')
    for q in problems:
        log('PROBLEM ' + q)
    log(f'{len(rows)} files; non-resident tails identical to the base: {not problems}')
    return 0 if not problems else 1


# ---------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    st = sub.add_parser('stage', help='range-read the changed BF16 tensors into a sparse source tree')
    st.add_argument('--base', required=True, help='verified base pack directory')
    st.add_argument('--receipt', required=True, help='source receipt (.source.json) of the base conversion')
    st.add_argument('--plan', required=True)
    st.add_argument('--out', required=True, help='new staging directory')
    st.add_argument('--remote', help='https prefix .../resolve/<revision> or a local directory (tests)')
    st.add_argument('--jobs', type=int, default=4)
    st.add_argument('--min-free-gib', type=float, default=50.0)
    bd = sub.add_parser('build', help='write the candidate pack')
    bd.add_argument('--base', required=True)
    bd.add_argument('--source', required=True, help='range-staged (or complete) source directory')
    bd.add_argument('--plan', required=True)
    bd.add_argument('--out', required=True)
    bd.add_argument('--jobs', type=int, default=4)
    bd.add_argument('--link-mode', choices=('auto', 'clone', 'copy'), default='auto',
                    help='how expert/Engram bytes reach the new pack: copy-on-write clone when the filesystem '
                         'supports it, else a full copy')
    bd.add_argument('--min-free-gib', type=float, default=50.0)
    vf = sub.add_parser('verify', help='independently verify a candidate pack')
    vf.add_argument('--pack', required=True)
    vf.add_argument('--base')
    vf.add_argument('--source', help='staged source tree: decodes every re-encoded matrix in full')
    vf.add_argument('--report')
    vf.add_argument('--receipt', help='write the candidate receipt JSON here (needs --base)')
    vf.add_argument('--prereg', help='quality prereg JSON: adds its plan-table slot arithmetic to the receipt')
    vf.add_argument('--jobs', type=int, default=4)
    hd = sub.add_parser('headers', help='prove each non-resident file is the base file plus a new header page')
    hd.add_argument('--pack', required=True)
    hd.add_argument('--base', required=True)
    hd.add_argument('--out', required=True, help='new directory receiving every candidate header page (<file>.hdr)')
    hd.add_argument('--report', required=True)
    args = ap.parse_args(argv)
    try:
        return {'stage': cmd_stage, 'build': cmd_build, 'verify': cmd_verify, 'headers': cmd_headers}[args.cmd](args)
    except PackError as e:
        print(f'frontier: ERROR: {e}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
