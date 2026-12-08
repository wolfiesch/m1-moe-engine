#!/usr/bin/env python3
"""Convert a pinned Qwen4 HF safetensors checkpoint into the m1moe-pack v1 layout (FORMAT.md).

    convert.py --source <pinned HF dir> --out <new dir> [--with-mtp] [--plan plan.json] [--jobs N]

Memory is bounded by a few work units per worker (tens of MiB each); no tensor, layer or shard is
ever loaded whole. Output files are written sparse as `*.partial`, filled by disjoint pwrites from a
process pool, fsynced and renamed; manifest.json is written last and is the only completeness marker.
An interrupted run continues with --resume (journal of finished units in `.pack-journal.jsonl`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import zlib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import packfmt as fmt
import quant
import source as srclib
from packfmt import PackError

JOURNAL = '.pack-journal.jsonl'
EXPERT_UNIT = 8                 # experts per work unit (48 MiB of bf16 source)
ROW_UNIT_BYTES = 32 << 20       # source bytes per resident / Engram work unit
QUANT_BLOCK = 1 << 22           # elements quantized per numpy call
HASH_CHUNK = 8 << 20


def log(msg: str):
    print(f'{datetime.now(timezone.utc):%H:%M:%S} convert: {msg}', flush=True)


# ============================================================ worker side

_wfds: dict[str, int] = {}


def _wfd(path: str) -> int:
    fd = _wfds.get(path)
    if fd is None:
        fd = os.open(path, os.O_WRONLY)
        _wfds[path] = fd
    return fd


def _pwrite(path: str, buf, offset: int):
    fd = _wfd(path)
    view = memoryview(np.ascontiguousarray(buf)).cast('B')
    done = 0
    while done < len(view):
        done += os.pwrite(fd, view[done:], offset + done)


def _sync(path: str):
    os.fdatasync(_wfd(path)) if hasattr(os, 'fdatasync') else os.fsync(_wfd(path))


def _f32(raw: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == 'BF16':
        return quant.bf16_to_f32(raw.view(np.uint16))
    if dtype == 'F16':
        return raw.view(np.float16).astype(np.float32)
    if dtype == 'F32':
        return raw.view(np.float32)
    raise PackError(f'cannot quantize dtype {dtype}')


def _planes(w: np.ndarray, bits: int):
    """w f32 [rows, K] -> (q bytes, scale bytes, bias bytes) as flat uint8 arrays."""
    q, s, b = quant.quantize_affine(w, bits)
    return (quant.pack_bits(q, bits).reshape(-1), np.ascontiguousarray(s).view(np.uint8).reshape(-1),
            np.ascontiguousarray(b).view(np.uint8).reshape(-1))


def _unit_expert(u: dict) -> dict:
    geom, hidden, inter = u['geom'], u['hidden'], u['inter']
    e0, e1 = u['e0'], u['e1']
    n = e1 - e0
    gu_each, dn_each = 2 * inter * hidden * 2, hidden * inter * 2
    gu = srclib.pread_exact(u['gu_path'], u['gu_start'] + e0 * gu_each, n * gu_each).view(np.uint16)
    dn = srclib.pread_exact(u['dn_path'], u['dn_start'] + e0 * dn_each, n * dn_each).view(np.uint16)
    gu = gu.reshape(n, 2 * inter, hidden)
    dn = dn.reshape(n, hidden, inter)
    blob = np.zeros((n, geom['stride']), dtype=np.uint8)
    for i in range(n):
        w = np.empty((2 * inter, hidden), dtype=np.float32)
        w[0::2] = quant.bf16_to_f32(gu[i, :inter])    # gate row j -> interleaved row 2j
        w[1::2] = quant.bf16_to_f32(gu[i, inter:])    # up row j   -> interleaved row 2j+1
        for tname, mat in (('gate_up', w), ('down', quant.bf16_to_f32(dn[i]))):
            tg = geom['tensors'][tname]
            for plane, data in zip(('q', 'scale', 'bias'), _planes(mat, geom['bits'])):
                off, size = tg['planes'][plane]
                assert data.size == size
                blob[i, off:off + size] = data
    crcs = [zlib.crc32(blob[i]) for i in range(n)]
    _pwrite(u['dst'], blob, u['dst_off'] + e0 * geom['stride'])
    _sync(u['dst'])
    return {'crc': crcs}


def _unit_quant(u: dict) -> dict:
    k, bits, isz = u['k'], u['bits'], fmt.ITEMSIZE[u['dtype']]
    step = max(1, QUANT_BLOCK // k)
    qrow, grow = k * bits // 8, (k // fmt.GROUP) * 2
    for r in range(u['row0'], u['row1'], step):
        r1 = min(r + step, u['row1'])
        raw = srclib.pread_exact(u['src'], u['src_start'] + r * k * isz, (r1 - r) * k * isz)
        qb, sb, bb = _planes(_f32(raw, u['dtype']).reshape(r1 - r, k), bits)
        _pwrite(u['dst'], qb, u['q_off'] + r * qrow)
        _pwrite(u['dst'], sb, u['s_off'] + r * grow)
        _pwrite(u['dst'], bb, u['b_off'] + r * grow)
    _sync(u['dst'])
    return {}


def _unit_raw(u: dict) -> dict:
    for src, start, n, dst_off in u['items']:
        _pwrite(u['dst'], srclib.pread_exact(src, start, n), dst_off)
    _sync(u['dst'])
    return {}


def _unit_engram(u: dict) -> dict:
    geo, dim, bits = u['geo'], u['dim'], u['geo']['bits']
    rpp, rb = geo['rows_per_page'], geo['row_bytes']
    p0, p1, rows = u['page0'], u['page1'], u['rows']
    r0, r1 = p0 * rpp, min(p1 * rpp, rows)
    raw = srclib.pread_exact(u['src'], u['src_start'] + r0 * dim * 2, (r1 - r0) * dim * 2)
    x = quant.bf16_to_f32(raw.view(np.uint16)).reshape(r1 - r0, dim)
    rec = np.zeros(((p1 - p0) * rpp, rb), dtype=np.uint8)
    if bits == 16:
        rec[:r1 - r0, :] = raw.reshape(r1 - r0, dim * 2)
    else:
        q, s, b = quant.quantize_affine(x, bits)
        qb, sb = geo['q_bytes'], geo['scale_bytes']
        rec[:r1 - r0, :qb] = quant.pack_bits(q, bits)
        rec[:r1 - r0, qb:qb + sb] = np.ascontiguousarray(s).view(np.uint8).reshape(r1 - r0, sb)
        rec[:r1 - r0, qb + sb:qb + 2 * sb] = np.ascontiguousarray(b).view(np.uint8).reshape(r1 - r0, sb)
    pages = np.zeros((p1 - p0, fmt.ENGRAM_PAGE), dtype=np.uint8)
    pages[:, :rpp * rb] = rec.reshape(p1 - p0, rpp * rb)
    _pwrite(u['dst'], pages, u['sec_off'] + p0 * fmt.ENGRAM_PAGE)
    _sync(u['dst'])
    return {}


def _digest(path: str, segments, want_sha: bool):
    crc, sha = 0, hashlib.sha256() if want_sha else None
    fd = os.open(path, os.O_RDONLY)
    try:
        for off, n in segments:
            done = 0
            while done < n:
                chunk = os.pread(fd, min(HASH_CHUNK, n - done), off + done)
                if not chunk:
                    raise PackError(f'{path}: short read while hashing at {off + done}')
                crc = zlib.crc32(chunk, crc)
                if sha:
                    sha.update(chunk)
                done += len(chunk)
        if hasattr(os, 'posix_fadvise'):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return crc, (sha.hexdigest() if sha else None)


def _unit_hash(u: dict) -> dict:
    out = {}
    if u.get('whole'):
        size = os.stat(u['path']).st_size
        out['sha256'] = _digest(u['path'], [(0, size)], True)[1]
    for label, segments, want_sha in u.get('parts', []):
        crc, sha = _digest(u['path'], segments, want_sha)
        out.setdefault('parts', {})[label] = {'crc32': crc, **({'sha256': sha} if sha else {})}
    return out


_UNITS = {'expert': _unit_expert, 'quant': _unit_quant, 'raw': _unit_raw, 'engram': _unit_engram,
          'hash': _unit_hash}


def run_unit(u: dict) -> dict:
    return _UNITS[u['kind']](u)


# ============================================================ planning (main process)

def partial_path(out: Path, rel: str) -> str:
    return str(out / (rel + '.partial'))


def header_for(kind: int, pack_id: str, size: int, meta: dict) -> bytes:
    return fmt.make_header(kind, pack_id, size, meta)


def build_files(layout: dict, cfg: fmt.ModelCfg, pack_id: str, quant_doc: dict) -> dict:
    """rel path -> {size, header bytes} for every output .bin."""
    files = {}
    res = layout['resident']
    files[res['file']] = {'size': res['bytes'], 'header': header_for(fmt.KIND_RESIDENT, pack_id, res['bytes'], {
        'tensors': len(res['tensors']), 'quant_rule': fmt.QUANT_RULE, 'plan': quant_doc['classes'],
        'manifest': 'manifest.json'})}
    ex = layout['experts']
    for f in ex['files']:
        meta = {'layer': f['layer'], 'mtp': f['mtp'], 'experts': ex['experts_per_file'], 'hidden': cfg.hidden,
                'inter': cfg.inter, 'bits': ex['geometry']['bits'], 'group': fmt.GROUP, 'stride': ex['geometry']['stride'],
                'blob_bytes': ex['geometry']['blob_bytes'], 'first_offset': ex['first_offset'],
                'tensors': ex['geometry']['tensors'], 'gate_up_interleave': 'row 2i=gate_i, row 2i+1=up_i'}
        files[f['file']] = {'size': f['bytes'], 'header': header_for(fmt.KIND_EXPERTS, pack_id, f['bytes'], meta)}
    for t in layout['engram']:
        meta = {'layer': t['layer'], 'rows': t['rows'], 'shards': len(t['sections']), **t['geometry'],
                'sections': [[s['row_start'], s['rows'], s['pages'], s['offset'], s['bytes']] for s in t['sections']]}
        files[t['file']] = {'size': t['bytes'], 'header': header_for(fmt.KIND_ENGRAM, pack_id, t['bytes'], meta)}
    return files


def build_units(layout: dict, cfg: fmt.ModelCfg, src: srclib.Source, out: Path) -> list[dict]:
    units = []
    res = layout['resident']
    dst = partial_path(out, res['file'])
    raw_batch, raw_bytes = [], 0

    def flush_raw():
        nonlocal raw_batch, raw_bytes
        if raw_batch:
            units.append({'id': f'res:raw:{len(units)}', 'file': res['file'], 'kind': 'raw', 'dst': dst,
                          'items': raw_batch})
            raw_batch, raw_bytes = [], 0

    for i, e in enumerate(res['tensors']):
        t = src.tensors[e['name']]
        sp = src.shards[t.shard].path
        if e['storage'] == 'raw':
            off, n = e['planes']['data']
            raw_batch.append((sp, t.start, n, off))
            raw_bytes += n
            if raw_bytes >= ROW_UNIT_BYTES:
                flush_raw()
            continue
        rows, k = t.shape
        per = max(1, ROW_UNIT_BYTES // (k * fmt.ITEMSIZE[t.dtype]))
        for r in range(0, rows, per):
            units.append({'id': f'res:{i}:{r}', 'file': res['file'], 'kind': 'quant', 'dst': dst, 'src': sp,
                          'src_start': t.start, 'dtype': t.dtype, 'k': k, 'bits': e['bits'],
                          'row0': r, 'row1': min(rows, r + per), 'q_off': e['planes']['q'][0],
                          's_off': e['planes']['scale'][0], 'b_off': e['planes']['bias'][0]})
    flush_raw()
    ex = layout['experts']
    for f in ex['files']:
        gu, dn = src.tensors[f['source']['gate_up']], src.tensors[f['source']['down']]
        for e0 in range(0, ex['experts_per_file'], EXPERT_UNIT):
            units.append({'id': f'exp:{f["file"]}:{e0}', 'file': f['file'], 'kind': 'expert', 'e0': e0,
                          'e1': min(ex['experts_per_file'], e0 + EXPERT_UNIT), 'geom': ex['geometry'],
                          'hidden': cfg.hidden, 'inter': cfg.inter, 'dst': partial_path(out, f['file']),
                          'dst_off': ex['first_offset'], 'gu_path': src.shards[gu.shard].path,
                          'gu_start': gu.start, 'dn_path': src.shards[dn.shard].path, 'dn_start': dn.start})
    for t in layout['engram']:
        geo = t['geometry']
        per = max(1, ROW_UNIT_BYTES // (geo['page_bytes'] // geo['rows_per_page'] * geo['rows_per_page'] * 4))
        for s in t['sections']:
            st = src.tensors[s['source']]
            for p0 in range(0, s['pages'], per):
                units.append({'id': f'eng:{t["file"]}:{s["shard"]}:{p0}', 'file': t['file'], 'kind': 'engram',
                              'geo': geo, 'dim': geo['dim'], 'rows': s['rows'], 'page0': p0,
                              'page1': min(s['pages'], p0 + per), 'dst': partial_path(out, t['file']),
                              'sec_off': s['offset'], 'src': src.shards[st.shard].path, 'src_start': st.start})
    return units


class Journal:
    def __init__(self, path: Path, pack_id: str, resume: bool):
        self.path = path
        self.done: dict[str, dict] = {}
        self.files_done: set[str] = set()
        if resume and path.exists():
            lines = path.read_text().splitlines()
            head = json.loads(lines[0]) if lines else {}
            if head.get('pack_id') != pack_id:
                raise PackError(f'{path} belongs to pack {head.get("pack_id")}, this run is {pack_id}; '
                                'use a fresh --out')
            for line in lines[1:]:
                try:
                    rec = json.loads(line)
                except ValueError:
                    break  # torn last line from a crash
                if 'file_done' in rec:
                    self.files_done.add(rec['file_done'])
                else:
                    self.done[rec['u']] = rec
            self.fh = open(path, 'a')  # noqa: SIM115 - held open for the whole run, closed in close()
        else:
            self.fh = open(path, 'w')  # noqa: SIM115
            self._write({'journal': 1, 'pack_id': pack_id})

    def _write(self, rec: dict):
        self.fh.write(json.dumps(rec, separators=(',', ':')) + '\n')
        self.fh.flush()
        os.fsync(self.fh.fileno())

    def unit(self, uid: str, result: dict):
        self.done[uid] = {'u': uid, **result}
        self._write(self.done[uid])

    def file_done(self, rel: str):
        self.files_done.add(rel)
        self._write({'file_done': rel})

    def close(self):
        self.fh.close()


def run_pool(units: list[dict], jobs: int, on_result, fail_after: int | None = None):
    if jobs <= 1:
        for n, u in enumerate(units):
            on_result(u, run_unit(u))
            if fail_after is not None and n + 1 >= fail_after:
                raise PackError(f'injected fault after {n + 1} units')
        return
    ex = ProcessPoolExecutor(max_workers=jobs)
    pending = {}
    it = iter(units)
    finished = 0
    try:
        while True:
            while len(pending) < jobs * 2:
                u = next(it, None)
                if u is None:
                    break
                pending[ex.submit(run_unit, u)] = u
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                u = pending.pop(fut)
                on_result(u, fut.result())
                finished += 1
                if fail_after is not None and finished >= fail_after:
                    raise PackError(f'injected fault after {finished} units')
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def fsync_dir(path: Path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_head_buffers(src: srclib.Source, cfg: fmt.ModelCfg, layout: dict) -> dict:
    """Engram head tables from the checkpoint (authoritative), cross-checked against the model code."""
    out = {}
    for t in layout['engram']:
        base = f'model.language_model.layers.{t["layer"]}.ple.ple_embedding.'
        vals = {}
        for key in ('layer_multipliers', 'ngram_heads_vocab_sizes', 'ngram_heads_offsets'):
            ti = src.tensors[base + key]
            if ti.dtype != 'I64':
                raise PackError(f'{ti.name}: expected I64, found {ti.dtype}')
            vals[key] = srclib.pread_exact(src.shards[ti.shard].path, ti.start, ti.nbytes).view(np.int64).tolist()
        sizes, offsets = vals['ngram_heads_vocab_sizes'], vals['ngram_heads_offsets']
        run = 0
        for sz, off in zip(sizes, offsets):
            if sz < 1 or off != run:
                raise PackError(f'{base}: Engram head offsets are not the running sum of head sizes')
            run += sz
        if run > t['rows'] or t['rows'] - run >= cfg.ngram_vocab_divisor:
            raise PackError(f'{base}: head sizes sum to {run} rows but the shards hold {t["rows"]}')
        want_sizes, want_off, _ = fmt.expected_engram_heads(cfg, t['ple_layer_index'])
        out[t['file']] = {
            'head_vocab_sizes': sizes, 'head_offsets': offsets, 'layer_multipliers': vals['layer_multipliers'],
            'head_rows_used': run, 'padding_rows': t['rows'] - run,
            'heads_match_reference_primes': sizes == want_sizes and offsets == want_off,
            'multipliers_match_reference_hash': vals['layer_multipliers'] == fmt.expected_layer_multipliers(
                cfg, t['ple_layer_index'])}
    return out


def check_disk(out: Path, needed: int, min_free_gib: float):
    free = shutil.disk_usage(out).free
    if free < needed + int(min_free_gib * (1 << 30)):
        raise PackError(f'disk guard: {out} has {free / 2**30:.1f} GiB free, conversion needs '
                        f'{needed / 2**30:.1f} GiB plus a {min_free_gib:g} GiB reserve')


def allocated(path: Path) -> int:
    return os.stat(path).st_blocks * 512 if path.exists() else 0


def convert(args) -> int:
    t_start = time.time()
    src = srclib.open_source(args.source)
    cfg = fmt.ModelCfg.from_config(src.config)
    tensors = src.tensor_list()
    fmt.check_config_geometry(src.tensors, cfg)
    plan = quant.resolve_plan(args.plan)
    layout = fmt.plan_layout(tensors, cfg, plan['classes'], args.with_mtp)
    if src.index_total_size is not None and src.index_total_size != sum(t.nbytes for t in tensors):
        raise PackError(f'index metadata.total_size {src.index_total_size} != sum of tensor bytes '
                        f'{sum(t.nbytes for t in tensors)}')
    identity = src.identity()
    pack_id = fmt.compute_pack_id(identity, plan['classes'], args.with_mtp)
    heads = read_head_buffers(src, cfg, layout)
    files = build_files(layout, cfg, pack_id, plan)
    log(f'source ok: {len(tensors)} tensors in {len(src.shards)} shards; pack_id {pack_id}')
    log('plan: ' + ', '.join(f'{k}={v}' for k, v in plan['classes'].items())
        + (' (PROVISIONAL)' if plan['provisional'] else ''))
    log('omitted: ' + (', '.join(f'{o["group"]}={o["tensors"]} tensors/{o["bytes"] / 2**30:.2f} GiB'
                                 for o in layout['omitted']) or 'none'))

    out = Path(args.out)
    manifest_path = out / 'manifest.json'
    if manifest_path.exists():
        have = json.loads(manifest_path.read_text()).get('pack_id')
        if args.resume and have == pack_id:
            log('manifest.json already present for this pack_id; nothing to do')
            return 0
        raise PackError(f'{out} already holds a completed pack ({have}); choose a fresh --out')
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise PackError(f'{out} is not empty; pass --resume to continue an interrupted conversion there '
                        'or choose a fresh --out')
    out.mkdir(parents=True, exist_ok=True)
    for sub in ('experts', 'engram'):
        (out / sub).mkdir(exist_ok=True)
    journal = Journal(out / JOURNAL, pack_id, args.resume)

    # ---- files: reuse finished/partial ones on resume, otherwise create sparse + header
    state = {}
    have_bytes = 0
    for rel, f in files.items():
        final, part = out / rel, Path(partial_path(out, rel))
        if rel in journal.files_done:
            if part.exists() and not final.exists():
                os.rename(part, final)
            if not final.exists() or final.stat().st_size != f['size']:
                raise PackError(f'{rel}: journal says finished but the file is missing or the wrong size')
            state[rel] = 'final'
        elif final.exists():
            raise PackError(f'{final} exists but is not recorded as finished; remove it or use a fresh --out')
        elif part.exists():
            if part.stat().st_size != f['size']:
                raise PackError(f'{part}: {part.stat().st_size} bytes, expected {f["size"]}; use a fresh --out')
            state[rel] = 'partial'
        else:
            state[rel] = 'new'
        have_bytes += allocated(final) + allocated(part)
    planned = sum(f['size'] for f in files.values())
    check_disk(out, planned - have_bytes, args.min_free_gib)
    for rel, f in files.items():
        if state[rel] == 'new':
            fd = os.open(partial_path(out, rel), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            try:
                os.write(fd, f['header'])
                os.ftruncate(fd, f['size'])
                os.fsync(fd)
            finally:
                os.close(fd)
            state[rel] = 'partial'
    log(f'output {planned / 2**30:.2f} GiB in {len(files)} files')

    # ---- conversion
    units = build_units(layout, cfg, src, out)
    todo = [u for u in units if u['id'] not in journal.done and state[u['file']] != 'final']
    remaining = {}
    for u in todo:
        remaining[u['file']] = remaining.get(u['file'], 0) + 1
    log(f'{len(units)} units, {len(units) - len(todo)} already done, {len(todo)} to run (jobs={args.jobs})')
    prog = {'n': 0, 't': time.time()}

    def finish_file(rel: str):
        part = partial_path(out, rel)
        fd = os.open(part, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        journal.file_done(rel)
        os.rename(part, out / rel)
        state[rel] = 'final'

    def on_result(u, result):
        journal.unit(u['id'], result)
        remaining[u['file']] -= 1
        prog['n'] += 1
        if remaining[u['file']] == 0:
            finish_file(u['file'])
        if time.time() - prog['t'] > 20:
            prog['t'] = time.time()
            log(f'{prog["n"]}/{len(todo)} units, {sum(s == "final" for s in state.values())}/{len(files)} files')

    for rel, left in list(remaining.items()):
        if left == 0:
            finish_file(rel)
    for rel, s in state.items():
        if s == 'partial' and rel not in remaining:   # nothing to run for it (no units planned)
            raise PackError(f'internal error: no work units for {rel}')
    run_pool(todo, args.jobs, on_result, args.fail_after)
    log(f'all units finished in {time.time() - t_start:.0f}s; hashing')

    # ---- digests
    hash_units = []
    res = layout['resident']
    parts = [(e['name'], [tuple(p) for p in e['planes'].values()], False) for e in res['tensors']]
    hash_units.append({'kind': 'hash', 'id': 'h:res', 'file': res['file'], 'path': str(out / res['file']),
                       'whole': True, 'parts': parts})
    for f in layout['experts']['files']:
        hash_units.append({'kind': 'hash', 'id': f'h:{f["file"]}', 'file': f['file'], 'path': str(out / f['file']),
                           'whole': True})
    for t in layout['engram']:
        for s in t['sections']:
            hash_units.append({'kind': 'hash', 'id': f'h:{t["file"]}:{s["shard"]}', 'file': t['file'],
                               'path': str(out / t['file']),
                               'parts': [(s['shard'], [(s['offset'], s['bytes'])], True)]})
    digests = {}
    run_pool(hash_units, args.jobs, lambda u, r: digests.__setitem__(u['id'], r))

    # ---- manifest
    sources = {n: {'bytes': s.bytes, 'header_sha256': s.header_sha256, **({'sha256': s.receipt_sha256}
                                                                       if s.receipt_sha256 else {})}
               for n, s in sorted(src.shards.items())}
    for e in res['tensors']:
        e['crc32'] = digests['h:res']['parts'][e['name']]['crc32']
    expert_files = []
    for f in layout['experts']['files']:
        crcs = {}
        for e0 in range(0, layout['experts']['experts_per_file'], EXPERT_UNIT):
            crcs[e0] = journal.done[f'exp:{f["file"]}:{e0}']['crc']
        expert_files.append({**f, 'blob_crc32': [c for e0 in sorted(crcs) for c in crcs[e0]],
                             'sha256': digests[f'h:{f["file"]}']['sha256']})
    engram = []
    for t in layout['engram']:
        sections = [{**s, **digests[f'h:{t["file"]}:{s["shard"]}']['parts'][s['shard']]} for s in t['sections']]
        engram.append({**t, 'sections': sections, **heads[t['file']]})
    manifest = {
        'format': fmt.FORMAT, 'format_version': fmt.VERSION, 'pack_id': pack_id,
        'complete': True,
        'source': {'repo': (src.receipt or {}).get('repo'), 'revision': (src.receipt or {}).get('revision'),
                   'config_sha256': src.config_sha256, 'index_sha256': src.index_sha256,
                   'index_total_size': src.index_total_size, 'shards': sources},
        'model': cfg.summary(),
        'quant': {'rule': fmt.QUANT_RULE, 'group': fmt.GROUP, 'scale_bias_dtype': 'float16',
                  'expert_bits': fmt.EXPERT_BITS, 'classes': plan['classes'],
                  'plan_provisional': plan['provisional'], 'plan_source': plan['source']},
        'alignment': {'page': fmt.PAGE, 'plane': fmt.PLANE_ALIGN, 'big_plane': fmt.BIG_PLANE,
                      'engram_page': fmt.ENGRAM_PAGE},
        'with_mtp': args.with_mtp,
        'files': {rel: {'bytes': f['size'], 'kind': fmt.KIND_NAMES[int.from_bytes(f['header'][12:16], 'little')]}
                  for rel, f in sorted(files.items())},
        'resident': {**res, 'sha256': digests['h:res']['sha256']},
        'experts': {**layout['experts'], 'files': expert_files,
                    'gate_up_source_order': 'rows [0,inter) = gate, rows [inter,2*inter) = up '
                                            '(Transformers 5.27.0 Qwen4MoeExperts.forward); packed rows interleave them'},
        'engram': engram,
        'omitted': layout['omitted'],
        'coverage': layout['coverage'],
        'build': {'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                  'python': sys.version.split()[0], 'numpy': np.__version__, 'jobs': args.jobs,
                  'seconds': round(time.time() - t_start, 1)},
    }
    tmp = out / 'manifest.json.tmp'
    with open(tmp, 'w') as fh:
        json.dump(manifest, fh, indent=1)
        fh.write('\n')
        fh.flush()
        os.fsync(fh.fileno())
    os.rename(tmp, manifest_path)
    fsync_dir(out)
    journal.close()
    os.unlink(out / JOURNAL)
    log(f'done: manifest.json written ({sum(f["size"] for f in files.values()) / 2**30:.2f} GiB packed, '
        f'{time.time() - t_start:.0f}s)')
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--source', required=True, help='pinned local HF directory (weights, index, config.json)')
    ap.add_argument('--out', required=True, help='new output directory (root disk)')
    ap.add_argument('--plan', help='quant plan JSON {"version":1,"group":64,"classes":{class: bits}}')
    ap.add_argument('--with-mtp', action='store_true', help='also pack the multi-token-prediction head')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--min-free-gib', type=float, default=50.0, help='disk guard reserve beyond the output size')
    ap.add_argument('--resume', action='store_true', help='continue an interrupted conversion in --out')
    ap.add_argument('--fail-after', type=int, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    try:
        return convert(args)
    except PackError as e:
        print(f'convert: ERROR: {e}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
