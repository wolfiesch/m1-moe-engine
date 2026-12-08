#!/usr/bin/env python3
"""Derive the bit-plane split sidecar (SPLIT.md) from an immutable m1moe-pack base pack, and verify it.

    split.py convert --pack <base pack dir> --out <new dir> [--layers all|0,1,..] [--with-mtp]
                     [--experts 3,7,..] [--jobs N] [--min-free-gib G]
    split.py verify  --pack <base pack dir> --split <split dir> [--experts-per-layer N|all]
                     [--seed S] [--base-sha256] [--report report.json]

The base pack is only ever read (bounded `pread`s of one expert blob at a time); a split is a
separate directory holding, per layer, a resident hi2+scale+bias file and a streamed pure lo2 file.
The conversion is deterministic and every expert is proven to rebuild its base blob byte-exactly
(CRC32 against the base manifest) before it is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import struct
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import packfmt as fmt
from packfmt import PackError, canonical, round_up

FORMAT = 'm1moe-bitplanes'
VERSION = 1
MAGIC = b'M1MOEBP\0'
KIND_HI, KIND_LO = 4, 5
KIND_NAMES = {KIND_HI: 'hi', KIND_LO: 'lo'}
PAGE = fmt.PAGE
PLANE_ALIGN = fmt.PLANE_ALIGN
GROUP = fmt.GROUP
MANIFEST = 'split_manifest.json'
SCOPES = ('all_layers', 'layer_subset', 'expert_subset')
BATCH = 8                    # experts per read batch (~14 MiB of base blobs for the real model)
HASH_CHUNK = 8 << 20
BASE_MAGIC = fmt.MAGIC
DECODE_RULES = {
    'exact': 'w = (lo2 | hi2 << 2) * scale + bias   (fp32)',
    'hi_only': 'w = (4 * hi2 + 1.5) * scale + bias   (fp32; midpoint of the 4-code bin)',
}
BIT_ORDER = ('q4 code c (even element = low nibble, as the base pack); hi2 = c >> 2, lo2 = c & 3; '
             'both planes 2-bit packed LSB first in element order: element k = bits [2k%8, 2k%8+2) of byte k/4')


# ---------------------------------------------------------------- bit-plane codec

def _luts():
    """65536-entry tables over a little-endian pair of base q bytes (= four elements)."""
    w = np.arange(65536, dtype=np.uint32)
    code = [((w >> (4 * i)) & 15) for i in range(4)]
    lo = sum((code[i] & 3) << (2 * i) for i in range(4)).astype(np.uint8)
    hi = sum((code[i] >> 2) << (2 * i) for i in range(4)).astype(np.uint8)
    pair = np.arange(65536, dtype=np.uint32)         # index = hi_byte << 8 | lo_byte
    h, lo_b = pair >> 8, pair & 255
    merged = sum((((lo_b >> (2 * i)) & 3) | (((h >> (2 * i)) & 3) << 2)) << (4 * i) for i in range(4))
    return lo, hi, merged.astype('<u2')


LO_LUT, HI_LUT, MERGE_LUT = _luts()


def split_geometry(hidden: int, inter: int, experts: int) -> dict:
    """Byte layout of the hi record and lo blob of one expert; every number is derived, nothing is read."""
    base = fmt.expert_geometry(hidden, inter)
    tensors, hi_off, lo_off = {}, 0, 0
    for name, rows, cols in (('gate_up', 2 * inter, hidden), ('down', hidden, inter)):
        if cols % GROUP or cols % 4:
            raise PackError(f'{name}: {cols} columns is not a multiple of {GROUP}')
        plane = rows * cols // 4
        sb = rows * (cols // GROUP) * 2
        entry = {'rows': rows, 'cols': cols}
        for key, nbytes in (('hi', plane), ('scale', sb), ('bias', sb)):
            hi_off = round_up(hi_off, PLANE_ALIGN)
            entry[key] = [hi_off, nbytes]
            hi_off += nbytes
        entry['lo'] = [lo_off, plane]
        lo_off += plane
        tensors[name] = entry
    hi_record, lo_blob = round_up(hi_off, PLANE_ALIGN), lo_off
    hi_stride, lo_stride = round_up(hi_record, PAGE), round_up(lo_blob, PAGE)
    return {
        'plane_bits': 2, 'group': GROUP, 'hidden': hidden, 'inter': inter, 'experts': experts,
        'hi': {'first': PAGE, 'record_bytes': hi_record, 'stride': hi_stride, 'file_bytes': PAGE + experts * hi_stride},
        'lo': {'first': PAGE, 'blob_bytes': lo_blob, 'stride': lo_stride, 'file_bytes': PAGE + experts * lo_stride},
        'tensors': tensors,
        'base': {'stride': base['stride'], 'blob_bytes': base['blob_bytes'],
                 'tensors': {n: {p: v for p, v in t['planes'].items()} for n, t in base['tensors'].items()}},
    }


def split_blob(blob, geom: dict) -> tuple[bytes, bytes]:
    """One base expert blob -> (hi record of record_bytes, pure lo2 blob of blob_bytes)."""
    buf = np.frombuffer(blob, dtype=np.uint8)
    if buf.size < geom['base']['blob_bytes']:
        raise PackError(f'expert blob is {buf.size} bytes, expected at least {geom["base"]["blob_bytes"]}')
    hi = np.zeros(geom['hi']['record_bytes'], dtype=np.uint8)
    lo = np.zeros(geom['lo']['blob_bytes'], dtype=np.uint8)
    for name, t in geom['tensors'].items():
        qoff, qn = geom['base']['tensors'][name]['q']
        words = buf[qoff:qoff + qn].view('<u2')
        ho, hn = t['hi']
        hi[ho:ho + hn] = HI_LUT[words]
        lo_o, ln = t['lo']
        lo[lo_o:lo_o + ln] = LO_LUT[words]
        for plane in ('scale', 'bias'):
            so, sn = geom['base']['tensors'][name][plane]
            do, _ = t[plane]
            hi[do:do + sn] = buf[so:so + sn]
    return hi.tobytes(), lo.tobytes()


def merge_blob(hi_record, lo_blob, geom: dict) -> bytes:
    """Inverse of split_blob: the exact base blob of `base.stride` bytes (padding zero)."""
    hi = np.frombuffer(hi_record, dtype=np.uint8)
    lo = np.frombuffer(lo_blob, dtype=np.uint8)
    if hi.size < geom['hi']['record_bytes'] or lo.size < geom['lo']['blob_bytes']:
        raise PackError('hi record or lo blob is shorter than the split geometry')
    out = np.zeros(geom['base']['stride'], dtype=np.uint8)
    for name, t in geom['tensors'].items():
        qoff, qn = geom['base']['tensors'][name]['q']
        ho, hn = t['hi']
        lo_o, _ = t['lo']
        index = hi[ho:ho + hn].astype(np.uint32) << 8 | lo[lo_o:lo_o + hn]
        out[qoff:qoff + qn] = MERGE_LUT[index].view(np.uint8)
        for plane in ('scale', 'bias'):
            so, sn = geom['base']['tensors'][name][plane]
            do, _ = t[plane]
            out[so:so + sn] = hi[do:do + sn]
    return out.tobytes()


# ---------------------------------------------------------------- file headers

def make_header(kind: int, split_id: str, file_size: int, meta: dict) -> bytes:
    blob = canonical(meta)
    if fmt.PREFIX.size + len(blob) > PAGE - 4:
        raise PackError('header metadata does not fit in the header page')
    page = bytearray(PAGE)
    fmt.PREFIX.pack_into(page, 0, MAGIC, VERSION, kind, bytes.fromhex(split_id), file_size, PAGE, len(blob), 0)
    page[fmt.PREFIX.size:fmt.PREFIX.size + len(blob)] = blob
    struct.pack_into('<I', page, PAGE - 4, zlib.crc32(bytes(page[:PAGE - 4])))
    return bytes(page)


def parse_header(page: bytes, magic: bytes, kind: int) -> tuple[dict, str, int]:
    """-> (metadata, id hex, declared file size); raises PackError on any inconsistency."""
    if len(page) != PAGE:
        raise PackError('short header page')
    if zlib.crc32(page[:PAGE - 4]) != struct.unpack_from('<I', page, PAGE - 4)[0]:
        raise PackError('header CRC mismatch')
    mg, version, k, ident, size, hbytes, mlen, reserved = fmt.PREFIX.unpack_from(page, 0)
    if mg != magic or version != VERSION or k != kind or hbytes != PAGE or reserved:
        raise PackError('header magic/version/kind mismatch')
    if not 0 < mlen <= PAGE - 4 - fmt.PREFIX.size or any(page[fmt.PREFIX.size + mlen:PAGE - 4]):
        raise PackError('header metadata length or zero fill invalid')
    return json.loads(page[fmt.PREFIX.size:fmt.PREFIX.size + mlen]), ident.hex(), size


# ---------------------------------------------------------------- the immutable base pack

class Base:
    """A validated view of a complete base pack: identity, geometry and per-expert checksums."""

    def __init__(self, pack_dir):
        self.dir = Path(pack_dir)
        raw = (self.dir / 'manifest.json').read_bytes()
        m = json.loads(raw)
        if m.get('format') != fmt.FORMAT or m.get('format_version') != 1 or m.get('complete') is not True:
            raise PackError('base is not a complete m1moe-pack v1 (manifest format/version/complete)')
        self.pack_id = m['pack_id']
        if len(self.pack_id) != 32 or bytes.fromhex(self.pack_id).hex() != self.pack_id:
            raise PackError('base manifest pack_id is not 32 hex digits')
        self.manifest_bytes = len(raw)
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        self.manifest_crc32 = zlib.crc32(raw)
        model, ex = m['model'], m['experts']
        self.hidden, self.inter, self.experts = model['hidden'], model['moe_intermediate'], model['experts']
        self.main_layers = model['layers']
        self.with_mtp = bool(m['with_mtp'])
        if ex['experts_per_file'] != self.experts or ex['first_offset'] != PAGE:
            raise PackError('base manifest expert counts/offsets are inconsistent')
        want = fmt.expert_geometry(self.hidden, self.inter)
        if json.loads(canonical(ex['geometry'])) != json.loads(canonical(want)):
            raise PackError('base manifest expert geometry differs from the one derived from hidden/inter')
        self.base_stride = want['stride']
        self.files = {(bool(f['mtp']), f['layer']): f for f in ex['files']}
        if len(self.files) != len(ex['files']):
            raise PackError('base manifest lists an expert file twice')
        main = sorted(layer for mtp, layer in self.files if not mtp)
        if main != list(range(self.main_layers)):
            raise PackError('base manifest expert files do not cover main layers 0..N-1')
        if self.with_mtp != any(mtp for mtp, _ in self.files):
            raise PackError('base manifest with_mtp disagrees with its expert file list')
        self.geom = split_geometry(self.hidden, self.inter, self.experts)

    def path(self, mtp: bool, layer: int) -> Path:
        return self.dir / self.files[(mtp, layer)]['file']

    def check_file(self, mtp: bool, layer: int) -> dict:
        """Size, header page and CRC of one base expert file against the manifest and pack_id."""
        f = self.files[(mtp, layer)]
        path = self.path(mtp, layer)
        want = fmt.expert_file_bytes(fmt.expert_geometry(self.hidden, self.inter), self.experts)
        if f['bytes'] != want or path.stat().st_size != want:
            raise PackError(f'{f["file"]}: size {path.stat().st_size} != manifest {f["bytes"]} / derived {want}')
        with open(path, 'rb') as fh:
            page = fh.read(PAGE)
        meta, ident, size = parse_header(page, BASE_MAGIC, fmt.KIND_EXPERTS)
        if ident != self.pack_id or size != want or meta.get('layer') != layer or bool(meta.get('mtp')) != mtp:
            raise PackError(f'{f["file"]}: header pack_id/size/layer does not match the base manifest')
        if len(f['blob_crc32']) != self.experts:
            raise PackError(f'{f["file"]}: manifest has {len(f["blob_crc32"])} blob checksums')
        return f


def parse_ints(text: str | None) -> list[int] | None:
    if text is None or text == 'all':
        return None
    try:
        values = sorted({int(x) for x in text.split(',') if x != ''})
    except ValueError:
        raise PackError(f'not a comma-separated integer list: {text!r}') from None
    if not values or values[0] < 0:
        raise PackError(f'empty or negative integer list: {text!r}')
    return values


# ---------------------------------------------------------------- plan

def plan_split(base: Base, layers=None, experts=None, mtp=None) -> dict:
    """Which files and experts a split will hold, its honest scope and identity. Reads nothing."""
    if layers is None:
        main = list(range(base.main_layers))
        mtp = base.with_mtp if mtp is None else mtp
    else:
        main = sorted(set(layers))
        mtp = bool(mtp)
    if main and (main[0] < 0 or main[-1] >= base.main_layers):
        raise PackError(f'layers {main} are outside the base pack layers 0..{base.main_layers - 1}')
    if mtp and not base.with_mtp:
        raise PackError('the base pack has no MTP expert file')
    if not main and not mtp:
        raise PackError('no layers selected')
    ids = list(range(base.experts)) if experts is None else sorted(set(experts))
    if not ids or ids[0] < 0 or ids[-1] >= base.experts:
        raise PackError(f'experts must lie in 0..{base.experts - 1}')
    entries = [{'layer': layer, 'mtp': False} for layer in main] + ([{'layer': 0, 'mtp': True}] if mtp else [])
    for slot, e in enumerate(entries):
        stem = f'{"mtp" if e["mtp"] else "layer"}_{e["layer"]:02d}.bin'
        e.update(slot=slot, hi_file=f'hi/{stem}', lo_file=f'lo/{stem}', base_file=base.files[(e['mtp'], e['layer'])]['file'],
                 expert_ids=ids)
    full_experts = len(ids) == base.experts
    covered_all = len(entries) == len(base.files)
    scope = ('all_layers' if covered_all and full_experts else 'layer_subset' if full_experts else 'expert_subset')
    geom = base.geom
    identity = {'format': FORMAT, 'version': VERSION, 'base_pack_id': base.pack_id,
                'base_manifest_sha256': base.manifest_sha256, 'scope': scope, 'bit_order': BIT_ORDER,
                'layers': [[e['layer'], e['mtp'], e['expert_ids']] for e in entries], 'geometry': geom}
    return {'entries': entries, 'scope': scope, 'geometry': geom,
            'split_id': hashlib.sha256(canonical(identity)).hexdigest()[:32],
            'inventory': {
                'base_main_layers': base.main_layers, 'base_with_mtp': base.with_mtp,
                'base_expert_files': len(base.files), 'covered_expert_files': len(entries),
                'covered_main_layers': main, 'covered_mtp': bool(mtp), 'experts_per_covered_file': len(ids),
                'experts_per_base_file': base.experts, 'complete_inventory': scope == 'all_layers'}}


def planned_bytes(plan: dict) -> int:
    g = plan['geometry']
    per = len(plan['entries']) * len(plan['entries'][0]['expert_ids'])
    return len(plan['entries']) * 2 * PAGE + per * (g['hi']['stride'] + g['lo']['stride'])


# ---------------------------------------------------------------- conversion (one layer per work unit)

def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        while chunk := fh.read(HASH_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _layer_meta(task: dict, kind: int) -> dict:
    g = task['geometry']
    side = g['hi' if kind == KIND_HI else 'lo']
    meta = {'layer': task['layer'], 'mtp': task['mtp'], 'slot': task['slot'], 'experts': g['experts'],
            'expert_ids': task['expert_ids'], 'hidden': g['hidden'], 'inter': g['inter'], 'group': GROUP,
            'plane_bits': 2, 'first_offset': side['first'], 'stride': side['stride'],
            'base_pack_id': task['base_pack_id'], 'base_file': task['base_file'],
            'tensors': {n: {k: v for k, v in t.items() if k in ('rows', 'cols') or k in (
                ('hi', 'scale', 'bias') if kind == KIND_HI else ('lo',))} for n, t in g['tensors'].items()}}
    meta['record_bytes' if kind == KIND_HI else 'blob_bytes'] = side['record_bytes' if kind == KIND_HI else 'blob_bytes']
    return meta


def _convert_layer(task: dict) -> dict:
    """Stream the selected experts of one base layer file into one hi file and one lo file."""
    g = task['geometry']
    stride, first = g['base']['stride'], PAGE
    crc_base = task['base_crc32']
    fds = {}
    base_fd = -1
    try:
        base_fd = os.open(task['base_path'], os.O_RDONLY)
        for key in ('hi', 'lo'):
            fds[key] = os.open(task[f'{key}_partial'], os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
            os.ftruncate(fds[key], g[key]['file_bytes'])
        hi_crc, lo_crc = [], []
        ids = task['expert_ids']
        for start in range(0, len(ids), BATCH):
            for e in ids[start:start + BATCH]:
                blob = os.pread(base_fd, stride, first + e * stride)
                if len(blob) != stride:
                    raise PackError(f'{task["base_file"]}: short read of expert {e}')
                if zlib.crc32(blob) != crc_base[e]:
                    raise PackError(f'{task["base_file"]}: expert {e} blob does not match the base manifest checksum')
                hi, lo = split_blob(blob, g)
                if zlib.crc32(merge_blob(hi, lo, g)) != crc_base[e]:
                    raise PackError(f'{task["base_file"]}: expert {e} does not round-trip byte-exactly')
                os.pwrite(fds['hi'], hi, g['hi']['first'] + e * g['hi']['stride'])
                os.pwrite(fds['lo'], lo, g['lo']['first'] + e * g['lo']['stride'])
                hi_crc.append(zlib.crc32(hi))
                lo_crc.append(zlib.crc32(lo))
        os.close(base_fd)
        base_fd = -1
        for kind, key in ((KIND_HI, 'hi'), (KIND_LO, 'lo')):
            os.pwrite(fds[key], make_header(kind, task['split_id'], g[key]['file_bytes'], _layer_meta(task, kind)), 0)
            os.fsync(fds[key])
            os.close(fds[key])
            fds[key] = -1
            os.rename(task[f'{key}_partial'], task[f'{key}_final'])
        return {'layer': task['layer'], 'mtp': task['mtp'], 'hi_crc32': hi_crc, 'lo_crc32': lo_crc,
                'hi_sha256': _file_sha256(task['hi_final']), 'lo_sha256': _file_sha256(task['lo_final'])}
    finally:
        for fd in (*fds.values(), base_fd):
            if fd >= 0:
                os.close(fd)


def check_disk(out: Path, needed: int, min_free_gib: float) -> None:
    free = shutil.disk_usage(out).free
    if free < needed + int(min_free_gib * (1 << 30)):
        raise PackError(f'disk guard: {free / 2**30:.1f} GiB free on the output volume, need '
                        f'{needed / 2**30:.2f} GiB plus a {min_free_gib:g} GiB reserve; nothing written')


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def build_split(pack_dir, out_dir, layers=None, experts=None, mtp=None, jobs=1, min_free_gib=50.0,
                log=lambda *_: None) -> dict:
    """Write a split sidecar of `pack_dir` into the new directory `out_dir`; returns its manifest."""
    if sys.byteorder != 'little':
        raise PackError('bit-plane split requires a little-endian host')
    base = Base(pack_dir)
    plan = plan_split(base, layers, experts, mtp)
    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise PackError(f'{out} exists and is not empty; a split is written once into a fresh directory')
    for e in plan['entries']:
        base.check_file(e['mtp'], e['layer'])
    out.mkdir(parents=True, exist_ok=True)
    check_disk(out, planned_bytes(plan), min_free_gib)
    for sub in ('hi', 'lo'):
        (out / sub).mkdir()
    t0 = time.time()
    tasks = []
    for e in plan['entries']:
        tasks.append({
            **e, 'geometry': plan['geometry'], 'split_id': plan['split_id'], 'base_pack_id': base.pack_id,
            'base_path': str(base.path(e['mtp'], e['layer'])), 'base_crc32': base.files[(e['mtp'], e['layer'])]['blob_crc32'],
            **{f'{k}_final': str(out / e[f'{k}_file']) for k in ('hi', 'lo')},
            **{f'{k}_partial': str(out / (e[f'{k}_file'] + '.partial')) for k in ('hi', 'lo')}})
    if jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(_convert_layer, tasks))
    else:
        results = [_convert_layer(t) for t in tasks]
    for r in results:
        log(f'layer {"mtp" if r["mtp"] else ""}{r["layer"]} done')
    g = plan['geometry']
    layers_doc, files_doc = [], {}
    for e, r in zip(plan['entries'], results):
        bf = base.files[(e['mtp'], e['layer'])]
        layers_doc.append({
            'layer': e['layer'], 'mtp': e['mtp'], 'slot': e['slot'], 'hi_file': e['hi_file'], 'lo_file': e['lo_file'],
            'expert_ids': e['expert_ids'], 'experts_present': len(e['expert_ids']),
            'hi_crc32': r['hi_crc32'], 'lo_crc32': r['lo_crc32'],
            'base_file': e['base_file'], 'base_file_bytes': bf['bytes'], 'base_file_sha256': bf['sha256'],
            'base_blob_crc32': [bf['blob_crc32'][i] for i in e['expert_ids']]})
        files_doc[e['hi_file']] = {'bytes': g['hi']['file_bytes'], 'kind': 'hi', 'sha256': r['hi_sha256']}
        files_doc[e['lo_file']] = {'bytes': g['lo']['file_bytes'], 'kind': 'lo', 'sha256': r['lo_sha256']}
    manifest = {
        'format': FORMAT, 'format_version': VERSION, 'complete': True, 'split_id': plan['split_id'],
        'scope': plan['scope'], 'inventory': plan['inventory'],
        'base': {'pack_id': base.pack_id, 'manifest_sha256': base.manifest_sha256, 'manifest_crc32': base.manifest_crc32,
                 'manifest_bytes': base.manifest_bytes, 'with_mtp': base.with_mtp, 'main_layers': base.main_layers,
                 'experts_per_file': base.experts},
        'model': {'hidden': base.hidden, 'moe_intermediate': base.inter, 'experts': base.experts},
        'alignment': {'page': PAGE, 'plane': PLANE_ALIGN},
        'planes': {'bits': 2, 'bit_order': BIT_ORDER, 'decode': DECODE_RULES},
        'geometry': g, 'files': files_doc, 'layers': layers_doc,
        'build': {'created': datetime.now(UTC).isoformat(timespec='seconds'), 'jobs': jobs,
                  'python': sys.version.split()[0], 'numpy': np.__version__, 'seconds': round(time.time() - t0, 2)},
    }
    tmp = out / (MANIFEST + '.partial')
    with open(tmp, 'wb') as fh:
        fh.write(canonical(manifest))
        fh.flush()
        os.fsync(fh.fileno())
    os.rename(tmp, out / MANIFEST)
    for sub in ('hi', 'lo'):
        _fsync_dir(out / sub)
    _fsync_dir(out)
    return manifest


# ---------------------------------------------------------------- verification (independent bit arithmetic)

def _ref_merge(hi_plane: bytes, lo_plane: bytes, rows: int, cols: int) -> bytes:
    """hi2/lo2 planes -> base q4 bytes with plain shifts and masks (no tables, shares nothing with merge_blob)."""
    hi = np.frombuffer(hi_plane, dtype=np.uint8).reshape(rows, cols // 4)
    lo = np.frombuffer(lo_plane, dtype=np.uint8).reshape(rows, cols // 4)
    codes = np.empty((rows, cols), dtype=np.uint8)
    for j in range(4):
        codes[:, j::4] = ((lo >> (2 * j)) & 3) | (((hi >> (2 * j)) & 3) << 2)
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8).tobytes()


class Report:
    def __init__(self):
        self.checks = []

    def add(self, name: str, ok: bool, detail: str = '', warn: bool = False) -> bool:
        self.checks.append({'name': name, 'status': 'pass' if ok else 'warn' if warn else 'fail', 'detail': detail})
        return ok

    @property
    def ok(self) -> bool:
        return all(c['status'] != 'fail' for c in self.checks)


def _read_exact(fd: int, n: int, off: int) -> bytes:
    data = os.pread(fd, n, off)
    if len(data) != n:
        raise PackError(f'short read at {off}')
    return data


def verify_split(pack_dir, split_dir, experts_per_layer='all', seed=0, base_sha256=False) -> Report:
    rep = Report()
    split = Path(split_dir)
    try:
        base = Base(pack_dir)
    except (PackError, OSError, KeyError, ValueError) as exc:
        rep.add('base pack', False, str(exc))
        return rep
    rep.add('base pack', True, f'pack_id {base.pack_id}')
    try:
        m = json.loads((split / MANIFEST).read_bytes())
    except (OSError, ValueError) as exc:
        rep.add('manifest', False, str(exc))
        return rep
    problems = []
    if m.get('format') != FORMAT or m.get('format_version') != VERSION or m.get('complete') is not True:
        problems.append('format/version/complete')
    if m.get('scope') not in SCOPES:
        problems.append(f'scope {m.get("scope")!r}')
    if not rep.add('manifest', not problems, ', '.join(problems)):
        return rep
    geom = split_geometry(base.hidden, base.inter, base.experts)
    rep.add('geometry', json.loads(canonical(m['geometry'])) == json.loads(canonical(geom)),
            'manifest geometry equals the one derived from the base pack hidden/inter')
    entries = m['layers']
    ids_by_file = {(e['mtp'], e['layer']): e for e in entries}
    covered = len(ids_by_file) == len(base.files) and set(ids_by_file) == set(base.files)
    full = all(e['expert_ids'] == list(range(base.experts)) for e in entries)
    honest = 'all_layers' if covered and full else 'layer_subset' if full else 'expert_subset'
    inv = m['inventory']
    rep.add('scope', m['scope'] == honest and inv.get('complete_inventory') == (honest == 'all_layers')
            and inv.get('covered_expert_files') == len(entries) and inv.get('base_expert_files') == len(base.files),
            f'claimed {m["scope"]}, derived {honest}; {len(entries)} of {len(base.files)} base expert files')
    b = m['base']
    rep.add('base binding', b['pack_id'] == base.pack_id and b['manifest_sha256'] == base.manifest_sha256
            and b['manifest_crc32'] == base.manifest_crc32 and b['manifest_bytes'] == base.manifest_bytes
            and b['main_layers'] == base.main_layers and b['with_mtp'] == base.with_mtp,
            'pack_id and base manifest sha256/crc32/size')
    ident = hashlib.sha256(canonical({
        'format': FORMAT, 'version': VERSION, 'base_pack_id': base.pack_id, 'base_manifest_sha256': base.manifest_sha256,
        'scope': m['scope'], 'bit_order': BIT_ORDER, 'layers': [[e['layer'], e['mtp'], e['expert_ids']] for e in entries],
        'geometry': geom})).hexdigest()[:32]
    rep.add('split_id', ident == m['split_id'], 'split_id re-derived from base identity, scope, expert ids, geometry')
    expected_files = {f for e in entries for f in (e['hi_file'], e['lo_file'])}
    on_disk = {p.relative_to(split).as_posix() for p in split.rglob('*') if p.is_file()} - {MANIFEST}
    rep.add('files inventory', on_disk == expected_files == set(m['files']),
            f'{len(on_disk)} files on disk, {len(expected_files)} expected; no .partial or stray files')

    rng = random.Random(seed)
    bind_ok = hdr_ok = crc_ok = zero_ok = rt_ok = True
    detail = {'bind': [], 'hdr': [], 'crc': [], 'zero': [], 'rt': []}
    checked = 0
    for e in entries:
        key = (e['mtp'], e['layer'])
        name = f'{"mtp" if e["mtp"] else "layer"} {e["layer"]}'
        try:
            bf = base.check_file(*key)
        except (PackError, OSError) as exc:
            bind_ok = False
            detail['bind'].append(f'{name}: {exc}')
            continue
        want_crc = [bf['blob_crc32'][i] for i in e['expert_ids']]
        if (e['base_blob_crc32'] != want_crc or e['base_file'] != bf['file'] or e['base_file_bytes'] != bf['bytes']
                or e['base_file_sha256'] != bf['sha256']):
            bind_ok = False
            detail['bind'].append(f'{name}: recorded base checksums differ from the base manifest')
        if base_sha256 and _file_sha256(str(base.path(*key))) != bf['sha256']:
            bind_ok = False
            detail['bind'].append(f'{name}: base file sha256 differs from the base manifest')
        fds = {}
        try:
            for kind, k in ((KIND_HI, 'hi'), (KIND_LO, 'lo')):
                rel = e[f'{k}_file']
                path = split / rel
                if path.stat().st_size != geom[k]['file_bytes'] or m['files'][rel]['bytes'] != geom[k]['file_bytes']:
                    raise PackError(f'{rel}: size {path.stat().st_size} != {geom[k]["file_bytes"]}')
                with open(path, 'rb') as fh:
                    page = fh.read(PAGE)
                meta, sid, size = parse_header(page, MAGIC, kind)
                if (sid != m['split_id'] or size != geom[k]['file_bytes'] or meta['base_pack_id'] != base.pack_id
                        or meta['layer'] != e['layer'] or meta['mtp'] != e['mtp'] or meta['expert_ids'] != e['expert_ids']
                        or meta['stride'] != geom[k]['stride'] or meta['first_offset'] != PAGE
                        or meta['experts'] != base.experts or meta['hidden'] != base.hidden or meta['inter'] != base.inter):
                    raise PackError(f'{rel}: header does not match the manifest')
                fds[k] = os.open(path, os.O_RDONLY)
        except (PackError, OSError, KeyError, ValueError) as exc:
            hdr_ok = False
            detail['hdr'].append(f'{name}: {exc}')
            for fd in fds.values():
                os.close(fd)
            continue
        try:
            present = e['expert_ids']
            if experts_per_layer == 'all' or int(experts_per_layer) >= len(present):
                pick = list(range(len(present)))
            else:
                pick = sorted(rng.sample(range(len(present)), int(experts_per_layer)))
            for idx in pick:
                x = present[idx]
                hi = _read_exact(fds['hi'], geom['hi']['record_bytes'], PAGE + x * geom['hi']['stride'])
                lo = _read_exact(fds['lo'], geom['lo']['blob_bytes'], PAGE + x * geom['lo']['stride'])
                checked += 1
                if zlib.crc32(hi) != e['hi_crc32'][idx] or zlib.crc32(lo) != e['lo_crc32'][idx]:
                    crc_ok = False
                    detail['crc'].append(f'{name} expert {x}')
                pads = (_read_exact(fds['hi'], geom['hi']['stride'] - geom['hi']['record_bytes'],
                                    PAGE + x * geom['hi']['stride'] + geom['hi']['record_bytes']),
                        _read_exact(fds['lo'], geom['lo']['stride'] - geom['lo']['blob_bytes'],
                                    PAGE + x * geom['lo']['stride'] + geom['lo']['blob_bytes']))
                if any(any(p) for p in pads):
                    zero_ok = False
                    detail['zero'].append(f'{name} expert {x}: nonzero padding')
                base_blob = _read_exact(_open_once(base, key), base.base_stride, PAGE + x * base.base_stride)
                rebuilt = bytearray(base.base_stride)
                for tname, t in geom['tensors'].items():
                    qoff, qn = geom['base']['tensors'][tname]['q']
                    ho, hn = t['hi']
                    lo_o, ln = t['lo']
                    rebuilt[qoff:qoff + qn] = _ref_merge(hi[ho:ho + hn], lo[lo_o:lo_o + ln], t['rows'], t['cols'])
                    for plane in ('scale', 'bias'):
                        so, sn = geom['base']['tensors'][tname][plane]
                        rebuilt[so:so + sn] = hi[t[plane][0]:t[plane][0] + sn]
                if bytes(rebuilt) != base_blob or zlib.crc32(bytes(rebuilt)) != want_crc[idx]:
                    rt_ok = False
                    detail['rt'].append(f'{name} expert {x}')
            if len(present) < base.experts:
                holes = [x for x in range(base.experts) if x not in set(present)]
                for x in (holes if experts_per_layer == 'all' else rng.sample(holes, min(len(holes), 4))):
                    for k, size in (('hi', geom['hi']['stride']), ('lo', geom['lo']['stride'])):
                        if any(_read_exact(fds[k], size, PAGE + x * size)):
                            zero_ok = False
                            detail['zero'].append(f'{name} absent expert {x}: nonzero {k} hole')
        except (PackError, OSError) as exc:
            crc_ok = False
            detail['crc'].append(f'{name}: {exc}')
        finally:
            for fd in fds.values():
                os.close(fd)
    _close_cache()
    rep.add('base files', bind_ok, '; '.join(detail['bind'][:5]) or 'size, header, pack_id and checksums of every covered base file')
    rep.add('split headers', hdr_ok, '; '.join(detail['hdr'][:5]) or 'size, header CRC, kind, split_id, geometry of every hi/lo file')
    rep.add('hi/lo checksums', crc_ok, '; '.join(detail['crc'][:5]) or f'{checked} expert hi records and lo blobs')
    rep.add('padding and holes zero', zero_ok, '; '.join(detail['zero'][:5]) or 'page padding and absent experts read as zero')
    rep.add('byte-exact roundtrip', rt_ok, '; '.join(detail['rt'][:5]) or
            f'{checked} experts rebuilt with an independent unpacker equal the base blob bytes and manifest crc32')
    return rep


_FD_CACHE: dict = {}


def _open_once(base: Base, key) -> int:
    if key not in _FD_CACHE:
        _FD_CACHE[key] = os.open(str(base.path(*key)), os.O_RDONLY)
    return _FD_CACHE[key]


def _close_cache() -> None:
    for fd in _FD_CACHE.values():
        os.close(fd)
    _FD_CACHE.clear()


# ---------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('convert', help='derive a split sidecar from a base pack')
    c.add_argument('--pack', required=True, help='immutable base pack directory (never modified)')
    c.add_argument('--out', required=True, help='new split directory')
    c.add_argument('--layers', default='all', help='all, or comma-separated main layer indices')
    c.add_argument('--with-mtp', action='store_true', help='with explicit --layers: also split mtp_00')
    c.add_argument('--experts', default='all', help='all, or comma-separated expert ids (sparse files, scope=expert_subset)')
    c.add_argument('--jobs', type=int, default=1, help='layers converted in parallel')
    c.add_argument('--min-free-gib', type=float, default=50.0, help='disk guard reserve beyond the output size')
    v = sub.add_parser('verify', help='verify a split against its base pack')
    v.add_argument('--pack', required=True)
    v.add_argument('--split', required=True)
    v.add_argument('--experts-per-layer', default='all')
    v.add_argument('--seed', type=int, default=0)
    v.add_argument('--base-sha256', action='store_true', help='also re-hash every covered base file (reads it whole)')
    v.add_argument('--report')
    args = ap.parse_args(argv)
    try:
        if args.cmd == 'convert':
            layers = parse_ints(args.layers)
            m = build_split(args.pack, args.out, layers=layers, experts=parse_ints(args.experts),
                            mtp=True if args.with_mtp else None, jobs=args.jobs, min_free_gib=args.min_free_gib,
                            log=lambda *a: print(*a, file=sys.stderr))
            print(f'split {m["split_id"]} scope={m["scope"]} files={len(m["files"])} '
                  f'bytes={sum(f["bytes"] for f in m["files"].values())}')
            return 0
        rep = verify_split(args.pack, args.split, args.experts_per_layer, args.seed, args.base_sha256)
        for chk in rep.checks:
            print(f'[{chk["status"]:4}] {chk["name"]}: {chk["detail"]}')
        if args.report:
            Path(args.report).write_text(json.dumps({'ok': rep.ok, 'checks': rep.checks}, indent=1))
        return 0 if rep.ok else 1
    except (PackError, OSError) as exc:
        print(f'split.py: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
