#!/usr/bin/env python3
"""Extract per-layer fixture slices for the Phase 2 kernel workers (layers 0-3, real model data).

Run from the repo root:  uv run --with numpy python phase2/slice_fixtures.py {explore|build|extend|common|verify} ...

Reads only bounded byte ranges (``os.pread``, ``nice -n 19 ionice -c 3``) of the Phase 1 pack and golden files
on the remote worker over SSH; never hashes a giant file and never writes remotely.  Everything model-derived
(payload.bin, common/) is git-ignored; the committed artifacts are index.json / receipt.json / MANIFEST.json.

Layer map (zero based, config ``ple_layer_ids`` is one based):
    L00 linear_attention + MoE | L01 linear_attention + PLE(Engram) + MoE | L02 linear_attention + MoE (plain)
    L03 full_attention (QSA self_attn + indexer) + MoE

Fixture directory ``phase2/fixtures/L0N/``:  ``index.json`` (deterministic) + ``payload.bin`` (flat, every tensor
256-byte aligned, ascending, non-overlapping) + ``receipt.json`` (timestamps, remote stat before/after, ranges read).

index.json:
    format "m1moe-fixture", version 1, fixture_id, pack_id, layer, layer_type, components[], source{}, quant{},
    prompt{id, n_tokens, tokens, token_ids, ids_sha256_lock}, payload{file, bytes, sha256, alignment},
    moe{experts_per_token, union[], selected_by{expert:[[t,k]..]}, gate_up_interleave, expert_stride, blob_crc32{},
        native_union[], supplemental{experts[], blob_crc32{}, reason}},   (supplemental keys only where SUPPLEMENTAL has experts)
    checks{}, tensors{name: descriptor}
descriptor (all paths relative, offsets in bytes within payload.bin):
    dtype  BF16|F16|F32|U8|I64|I32|U32|I16     shape [..]     offset, bytes, sha256 (of the payload slice)
    role   packed_plane | raw_param | engram_row | token | golden_in | golden_out
    upstream  HF tensor name (model.language_model.* for weights)     source{file, offset, bytes, ...}
    packed planes also carry plane (q|scale|bias), affine{base, rows, cols, bits, group, planes{q,scale,bias}}
Names are layer-local: HF name without "model.language_model." (``layers.1.ple.key_proj.weight.q``).  A quantized
(affine) weight W[rows, cols] is three tensors ``<name>.q`` U8 [rows, cols*bits/8], ``.scale`` F16 [rows, cols/64],
``.bias`` F16 [rows, cols/64]; decode ``w = q*scale + bias`` (4-bit: element 2j low nibble).  Verbatim tensors
keep their HF dtype/shape.  Experts: ``layers.N.experts.<e>.{gate_up,down}.{q,scale,bias}`` laid out contiguously in
pack blob order (one 256-aligned blob per expert, gate/up rows interleaved 2i=gate_i 2i+1=up_i).  Sparse row sets
(Engram table, embedding) are ``<base>.rows.{ids,q,scale,bias}`` with ``ids`` I64 sorted unique global row ids.
Goldens are BF16 slices of the full-prompt reference run (prefix of the first T tokens; causal, so the prefix of a
longer run is the run's own value for those positions): ``in.*`` layer inputs, ``ref.*`` layer outputs.
Golden values come from the unquantized BF16 model; they differ from any packed-weight computation by the packing
error, which is a separate effect from kernel arithmetic error (see ``checks`` for the measured bound).
"""
import argparse
import gzip
import hashlib
import json
import os
import shlex
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FIX = HERE / 'fixtures'
RESULTS = REPO / 'phase1' / 'results'
LOCK = REPO / 'phase1' / 'reference' / 'prompts_v1.lock.json'

HOST = 'pc-worker'
RUN = '~/m1moe/phase1-run.HgLBhQoU'
SOURCE = '/mnt/t5-scratch/m1moe-1000/phase1-run.HgLBhQoU/source'
HF_PKG = RUN + '/venv/lib/python3.12/site-packages/transformers/models/qwen4_moe'
LLAMA_CPP = '~/m1moe/llama.cpp'
PACK_ID = '8efc6d133ee4afebcfb5b526ab2cf6c7'
PREFIX = 'model.language_model.'
LAYERS = (0, 1, 2, 3)
ALIGN = 256
GROUP = 64
TOKEN_BUDGET = 1 << 30                  # hard cap per build run on remote bytes read
ITEMSIZE = {'BF16': 2, 'F16': 2, 'F32': 4, 'U8': 1, 'I64': 8, 'I32': 4, 'U32': 4, 'I16': 2}

# Experts added on top of the BF16 golden router selection (moe.union / selected_by stay the golden set).  Keyed by (prompt, tokens)
# -> layer -> expert ids.  The fp32 forward over the packed weights moves some router logits across the top-8 margin, so an
# unforced packed-weight layer test over these tokens needs the native planes of these experts as well.
SUPPLEMENTAL = {('chat_sky', 8): {0: [56, 188], 1: [76], 2: [95], 3: [118]}}
SUPPLEMENTAL_REASON = ('experts outside the BF16 golden router selection: an fp32 forward over the packed (quantized) weights moves '
                       'router logits across the top-8 margin, so an unforced packed-weight layer test over these tokens also selects '
                       'them.  moe.union / selected_by / blob_crc32 remain the BF16 golden selection; planes of these experts carry '
                       'supplemental=true and follow the golden experts in payload order')

_REMOTE_PROG = r'''
import json, os, sys
req = json.loads(sys.stdin.readline())
out = sys.stdout.buffer
def p(x):
    return os.path.expanduser(x)
op = req['op']
if op == 'stat':
    res = {}
    for x in req['paths']:
        st = os.stat(p(x))
        res[x] = [st.st_size, st.st_mtime_ns, st.st_ino]
    out.write(json.dumps(res).encode())
elif op == 'st_header':
    fd = os.open(p(req['path']), os.O_RDONLY)
    n = int.from_bytes(os.pread(fd, 8, 0), 'little')
    if n > (16 << 20):
        sys.exit(3)
    hdr = b''
    while len(hdr) < n:
        b = os.pread(fd, n - len(hdr), 8 + len(hdr))
        if not b:
            sys.exit(5)
        hdr += b
    os.close(fd)
    out.write(n.to_bytes(8, 'little') + hdr)
elif op == 'pread':
    left, fds = req['budget'], {}
    for path, off, n in req['ranges']:
        left -= n
        if left < 0:
            sys.exit(4)
        if path not in fds:
            fds[path] = os.open(p(path), os.O_RDONLY)
        done = 0
        while done < n:
            b = os.pread(fds[path], min(1 << 20, n - done), off + done)
            if not b:
                sys.exit(5)
            out.write(b)
            done += len(b)
else:
    sys.exit(2)
out.flush()
'''


def sha256(b) -> str:
    return hashlib.sha256(b).hexdigest()


def fsha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                return h.hexdigest()
            h.update(b)


def bf16_to_f32(raw) -> np.ndarray:
    return (np.frombuffer(raw, '<u2').astype(np.uint32) << 16).view(np.float32)


def dequant(q, scale, bias, rows, cols, bits):
    """Independent affine decode (FORMAT.md §3).  Returns (w[rows, cols] f32, scale[rows, cols/64] f32)."""
    q = np.frombuffer(q, np.uint8).reshape(rows, cols * bits // 8)
    if bits == 8:
        codes = q
    elif bits == 4:
        codes = np.empty((rows, cols), np.uint8)
        codes[:, 0::2] = q & 15
        codes[:, 1::2] = q >> 4
    else:
        raise ValueError(bits)
    s = np.frombuffer(scale, '<f2').astype(np.float32).reshape(rows, cols // GROUP)
    b = np.frombuffer(bias, '<f2').astype(np.float32).reshape(rows, cols // GROUP)
    w = codes.reshape(rows, cols // GROUP, GROUP).astype(np.float32) * s[..., None] + b[..., None]
    return w.reshape(rows, cols), s


# ====================================================================================== remote

class Remote:
    """Read-only, idle-priority access to the Phase 1 run on the worker.  Counts every byte read."""

    def __init__(self):
        self.ranges = []
        self.calls = 0
        self.bytes = 0

    def _run(self, req) -> bytes:
        cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', HOST,
               'nice -n 19 ionice -c 3 python3 -c ' + shlex.quote(_REMOTE_PROG)]
        r = subprocess.run(cmd, input=(json.dumps(req) + '\n').encode(), capture_output=True, timeout=900, check=False)
        self.calls += 1
        if r.returncode:
            raise RuntimeError(f'remote {req["op"]} failed rc={r.returncode}: {r.stderr.decode()[:400]}')
        return r.stdout

    def stat(self, paths) -> dict:
        return json.loads(self._run({'op': 'stat', 'paths': list(paths)}))

    def header(self, path) -> tuple:
        raw = self._run({'op': 'st_header', 'path': path})
        n = int.from_bytes(raw[:8], 'little')
        hdr = json.loads(raw[8:8 + n])
        hdr.pop('__metadata__', None)
        return hdr, 8 + n

    def pread(self, ranges, batch=64 << 20) -> list:
        """ranges: [(path, offset, nbytes)] -> [bytes]; batches keep memory and ssh payloads bounded."""
        out, i = [], 0
        while i < len(ranges):
            j, tot = i, 0
            while j < len(ranges) and (j == i or tot + ranges[j][2] <= batch):
                tot += ranges[j][2]
                j += 1
            if self.bytes + tot > TOKEN_BUDGET:
                raise RuntimeError('remote read budget exceeded')
            data = self._run({'op': 'pread', 'budget': tot, 'ranges': [list(r) for r in ranges[i:j]]})
            if len(data) != tot:
                raise RuntimeError(f'short remote read: {len(data)} != {tot}')
            pos = 0
            for r in ranges[i:j]:
                out.append(data[pos:pos + r[2]])
                pos += r[2]
            self.bytes += tot
            self.ranges.extend([list(r) for r in ranges[i:j]])
            i = j
        return out

    def read_file(self, path, size_cap=64 << 20) -> bytes:
        size = self.stat([path])[path][0]
        if size > size_cap:
            raise RuntimeError(f'{path} larger than cap')
        return self.pread([(path, 0, size)])[0]


class Golden:
    """One remote safetensors file: header + bounded row-prefix reads."""

    def __init__(self, rem: Remote, rel: str, path: str | None = None):
        self.rem, self.rel = rem, rel
        self.path = path or f'{RUN}/reference-output/golden/{rel}'
        self.header, self.base = rem.header(self.path)

    def span(self, key, rows=None):
        m = self.header[key]
        b0, b1 = m['data_offsets']
        shape = m['shape']
        row_bytes = (b1 - b0) // shape[0] if shape else b1 - b0
        if rows is None:
            rows = shape[0]
        assert rows <= shape[0], (key, rows, shape)
        return (self.path, self.base + b0, rows * row_bytes), [rows, *shape[1:]], m['dtype']

    def row_ranges(self, key, idx):
        """Byte ranges of leading-dimension slabs ``key[i]`` for i in idx (rows of a matrix, experts of a stack)."""
        m = self.header[key]
        b0, b1 = m['data_offsets']
        slab = (b1 - b0) // m['shape'][0]
        return [(self.path, self.base + b0 + i * slab, slab) for i in idx], m['shape'], m['dtype']


# ====================================================================================== payload

class Payload:
    def __init__(self, path: Path, base: Path | None = None, tensors: dict | None = None):
        self.path = path
        self.tmp = path.with_name(path.name + '.partial')
        self.f = open(self.tmp, 'wb')
        self.off = 0
        self.h = hashlib.sha256()
        self.tensors = {}
        if base is not None:                        # extend: stream-copy the existing payload, keep its tensors
            with open(base, 'rb') as src:
                while chunk := src.read(8 << 20):
                    self._write(chunk)
            self.tensors = dict(tensors)

    def _write(self, b):
        self.f.write(b)
        self.h.update(b)
        self.off += len(b)

    def add(self, name, data, dtype, shape, **meta):
        data = bytes(data)
        assert name not in self.tensors, name
        assert dtype in ITEMSIZE, dtype
        assert len(data) == int(np.prod(shape, dtype=np.int64)) * ITEMSIZE[dtype], (name, dtype, shape, len(data))
        pad = -self.off % ALIGN
        if pad:
            self._write(bytes(pad))
        self.tensors[name] = {'dtype': dtype, 'shape': [int(x) for x in shape], 'offset': self.off, 'bytes': len(data),
                              'sha256': sha256(data), **meta}
        self._write(data)

    def close(self):
        self.f.close()
        os.replace(self.tmp, self.path)
        return {'file': self.path.name, 'bytes': self.off, 'sha256': self.h.hexdigest(), 'alignment': ALIGN}


# ====================================================================================== local metadata

def load_meta():
    pm_raw = (RESULTS / 'packed-manifest.json.gz').read_bytes()
    gm_raw = (RESULTS / 'golden-manifest.json.gz').read_bytes()
    pm, gm = json.loads(gzip.decompress(pm_raw)), json.loads(gzip.decompress(gm_raw))
    assert pm['pack_id'] == PACK_ID, pm['pack_id']
    lock = json.loads(LOCK.read_text())
    return pm, gm, lock, {'packed_manifest_sha256': sha256(pm_raw), 'golden_manifest_sha256': sha256(gm_raw),
                          'prompt_lock_sha256': sha256(LOCK.read_bytes())}


def lock_prompt(lock, name):
    for p in lock['prompts']:
        if p['name'] == name:
            return p
    raise KeyError(name)


def local_name(hf: str) -> str:
    assert hf.startswith(PREFIX), hf
    return hf[len(PREFIX):]


def layer_info(pm, n):
    m = pm['model']
    ple = (n + 1) in m['ple_layer_ids']
    return {'layer_type': m['layer_types'][n], 'ple': ple,
            'components': ['hyper_connections', 'linear_attn' if m['layer_types'][n] == 'linear_attention' else 'self_attn+indexer',
                           *(['ple'] if ple else []), 'moe']}


# ====================================================================================== goldens

def golden_plan(n, T, prompt):
    """[(file, key, rows or None, local name, role, extra)] for this layer."""
    p = prompt
    plan = [('inputs.safetensors', f'{p}/input_ids', T, 'in.input_ids', 'token', {'stage': 'tokens'})]
    if n == 0:
        plan.append(('inputs.safetensors', f'{p}/embeddings', T, 'in.embeddings', 'golden_in', {'stage': 'embed_tokens'}))
    else:
        plan.append((f'layers/L{n - 1:02d}.safetensors', f'{p}/hidden', T, 'in.hidden', 'golden_in',
                     {'stage': f'layer{n - 1}.output', 'from_layer': n - 1}))
    L = f'layers/L{n:02d}.safetensors'
    plan += [(L, f'{p}/hidden', T, 'ref.hidden', 'golden_out', {'stage': f'layer{n}.output'}),
             (L, f'{p}/router_logits', T, 'ref.router_logits', 'golden_out', {'stage': 'moe.router_logits'}),
             (L, f'{p}/router_topk', T, 'ref.router_topk', 'golden_out', {'stage': 'moe.router_topk'})]
    if n == 1:
        plan += [(L, f'{p}/ple_ngram_ids', T, 'in.ple_ngram_ids', 'golden_in', {'stage': 'ple.ngram_ids'}),
                 (L, f'{p}/ple_embeddings', T, 'ref.ple_embeddings', 'golden_out', {'stage': 'ple.ngram_embedding'})]
    return plan


def read_goldens(rem, n, T, prompt, files):
    plan = golden_plan(n, T, prompt)
    spans = [files[f].span(k, r) for f, k, r, *_ in plan]
    data = rem.pread([s[0] for s in spans])
    out = {}
    for (f, k, r, name, role, extra), (sp, shape, dtype), raw in zip(plan, spans, data):
        out[name] = {'raw': raw, 'shape': shape, 'dtype': dtype, 'role': role, 'source': {
            'file': f'reference-output/golden/{f}', 'tensor': k, 'offset': sp[1], 'bytes': sp[2],
            'slice': f'rows [0:{shape[0]}]'}, **extra}
    return out


# ====================================================================================== explore

def cmd_explore(args):
    pm, gm, lock, _ = load_meta()
    rem = Remote()
    p = args.prompt
    files = {f'layers/L{n:02d}.safetensors': Golden(rem, f'layers/L{n:02d}.safetensors') for n in LAYERS}
    print(f'prompt {p}: n_tokens={lock_prompt(lock, p)["n_tokens"]}')
    tops = {}
    for n in LAYERS:
        sp, shape, _ = files[f'layers/L{n:02d}.safetensors'].span(f'{p}/router_topk')
        tops[n] = np.frombuffer(rem.pread([sp])[0], '<i2').reshape(shape)
    for T in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
        row = [len(set(tops[n][:T].ravel().tolist())) for n in LAYERS]
        print(f'T={T:3d} union per layer {row}  -> expert MiB per layer {[round(u * 1.6875, 1) for u in row]}')
    print('remote bytes read', rem.bytes)


# ====================================================================================== build

def resident_span(pm, n):
    pre = f'{PREFIX}layers.{n}.'
    ts = [t for t in pm['resident']['tensors'] if t['name'].startswith(pre)]
    assert ts, n
    lo = min(p[0] for t in ts for p in t['planes'].values())
    hi = max(p[0] + p[1] for t in ts for p in t['planes'].values())
    inside = [t for t in pm['resident']['tensors'] if all(lo <= p[0] < hi for p in t['planes'].values())]
    assert len(inside) == len(ts), 'layer tensors are not one contiguous resident span'
    return ts, lo, hi


def add_resident(pl: Payload, pm, n, span_bytes, lo):
    ts, _, _ = resident_span(pm, n)
    base_off = lambda off: off - lo
    for t in ts:
        name, shape = local_name(t['name']), t['shape']
        crc = zlib.crc32(b''.join(span_bytes[base_off(p[0]):base_off(p[0]) + p[1]] for p in t['planes'].values()))
        assert crc == t['crc32'], f'{t["name"]}: plane crc32 {crc} != manifest {t["crc32"]}'
        src = lambda p: {'file': 'packed/resident.bin', 'offset': p[0], 'bytes': p[1], 'tensor_crc32': t['crc32']}
        common = {'upstream': t['name'], 'quant_class': t['class'], 'orig_dtype': t['dtype'], 'orig_shape': shape}
        if t['storage'] == 'raw':
            p = t['planes']['data']
            pl.add(name, span_bytes[base_off(p[0]):base_off(p[0]) + p[1]], t['dtype'], shape, role='raw_param',
                   source=src(p), **common)
            continue
        assert len(shape) == 2 and t['storage'] == 'affine', t
        rows, cols, bits = shape[0], shape[1], t['bits']
        planes = {k: f'{name}.{k}' for k in ('q', 'scale', 'bias')}
        aff = {'base': name, 'rows': rows, 'cols': cols, 'bits': bits, 'group': GROUP, 'planes': planes}
        for k, dt, shp in (('q', 'U8', [rows, cols * bits // 8]), ('scale', 'F16', [rows, cols // GROUP]),
                           ('bias', 'F16', [rows, cols // GROUP])):
            p = t['planes'][k]
            pl.add(f'{name}.{k}', span_bytes[base_off(p[0]):base_off(p[0]) + p[1]], dt, shp, role='packed_plane',
                   plane=k, affine=aff, source=src(p), **common)


def source_index(rem) -> dict:
    return json.loads(rem.read_file(f'{SOURCE}/model.safetensors.index.json'))['weight_map']


def dequant_rows(q, scale, bias, cols, bits, idx):
    rq, rs = cols * bits // 8, cols // GROUP * 2

    def pick(b, w):
        return b''.join(b[i * w:(i + 1) * w] for i in idx)
    return dequant(pick(q, rq), pick(scale, rs), pick(bias, rs), len(idx), cols, bits)


def err_stats(w, s, ref):
    """Packing error of decode(packed) vs the unquantized BF16 source; bound = half a quantization step + rounding slack."""
    err = np.abs(w - ref)
    bound = np.repeat(s, GROUP, axis=1) * 0.5 + np.abs(ref) * 2.0 ** -9 + 1e-7
    return {'rel_rms': float(np.sqrt((err ** 2).sum() / max(float((ref ** 2).sum()), 1e-30))),
            'max_abs_err': float(err.max()), 'max_err_over_halfstep_bound': float((err / bound).max())}


def quant_error(rem, pm, n, span, lo, blobs, union, ex_file, wm, nrows=16, nexperts=3):
    """Packing error (decode(packed) vs BF16 source rows, bounded preads) for sampled rows of every affine resident
    tensor of the layer and for ``nexperts`` whole experts.  This is quantization error only; it is unrelated to kernel
    arithmetic error and is why golden (BF16 model) outputs differ from any packed-weight computation."""
    hdrs = {}

    def src(name, idx):
        shard = wm[name]
        if shard not in hdrs:
            hdrs[shard] = Golden(rem, shard, f'{SOURCE}/{shard}')
        return hdrs[shard].row_ranges(name, idx)
    mv = memoryview(span)
    jobs, ranges = [], []
    for t in resident_span(pm, n)[0]:
        if t['storage'] != 'affine':
            continue
        rows, cols = t['shape']
        idx = sorted(set(np.linspace(0, rows - 1, min(nrows, rows)).astype(int).tolist()))
        rr, shape, _ = src(t['name'], idx)
        assert shape == t['shape'], (t['name'], shape)
        planes = {k: mv[p[0] - lo:p[0] - lo + p[1]] for k, p in t['planes'].items()}
        jobs.append((local_name(t['name']), t['class'], t['bits'], cols, planes, idx, len(rr), 'rows'))
        ranges += rr
    geo = pm['experts']['geometry']
    for e in union[:nexperts]:
        b = memoryview(blobs[union.index(e)])
        for tname, tg in geo['tensors'].items():
            rr, shape, _ = src(ex_file['source'][tname], [e])
            assert shape[1:] == [tg['rows'], tg['k']], (tname, shape)
            planes = {k: b[p[0]:p[0] + p[1]] for k, p in tg['planes'].items()}
            jobs.append((f'layers.{n}.experts.{e}.{tname}', 'expert', geo['bits'], tg['k'], planes,
                         list(range(tg['rows'])), len(rr), tname))
            ranges += rr
    data = rem.pread(ranges)
    out, pos = {}, 0
    for name, cls, bits, cols, planes, idx, nr, kind in jobs:
        ref = bf16_to_f32(b''.join(data[pos:pos + nr])).reshape(-1, cols)
        pos += nr
        w, s = dequant_rows(planes['q'], planes['scale'], planes['bias'], cols, bits, idx)
        if kind == 'gate_up':  # source rows: [0,inter) gate, [inter,2*inter) up; packed rows interleave them
            full = np.empty_like(ref)
            full[0::2], full[1::2] = ref[:len(ref) // 2], ref[len(ref) // 2:]
            ref = full
        st = err_stats(w, s, ref)
        assert st['max_err_over_halfstep_bound'] <= 1.5, f'{name}: packed planes disagree with the BF16 source'
        out[name] = {'class': cls, 'bits': bits, 'rows_compared': len(idx), **st}
    by = {}
    for v in out.values():
        by.setdefault(v['class'], []).append(v['rel_rms'])
    return {'reference': 'unquantized BF16 source checkpoint, rows read by bounded pread',
            'meaning': 'packing error only (decode(packed) - BF16 source); golden outputs come from the BF16 model, so any '
                       'packed-weight result differs from them by this effect, separate from kernel arithmetic error',
            'sampling': f'{nrows} evenly spaced rows per resident affine tensor; {nexperts} whole experts {union[:nexperts]}',
            'rel_rms_by_class': {c: {'n': len(v), 'min': min(v), 'median': float(np.median(v)), 'max': max(v)}
                                 for c, v in sorted(by.items())},
            'tensors': out}


def write_index(path: Path, index: dict):
    """Top-level keys one per line, one tensor descriptor per line (stable, diffable, small)."""
    tensors = index['tensors']
    lines = [f' {json.dumps(k)}: {json.dumps(v, separators=(",", ":"))}' for k, v in index.items() if k != 'tensors']
    body = ',\n'.join(f'  {json.dumps(k)}: {json.dumps(v, separators=(",", ":"))}' for k, v in tensors.items())
    path.write_text('{\n' + ',\n'.join(lines) + ',\n "tensors": {\n' + body + '\n }\n}\n')


def add_sparse_rows(pl, base, upstream, ids, planes, rows_geo, srcs, extra_ids_meta):
    """ids: sorted unique global row ids; planes: dict q/scale/bias -> bytes for all rows in id order."""
    R, dim, bits = len(ids), rows_geo['dim'], rows_geo['bits']
    aff = {'base': base, 'rows': R, 'cols': dim, 'bits': bits, 'group': GROUP,
           'planes': {k: f'{base}.{k}' for k in ('q', 'scale', 'bias')}, 'row_ids': f'{base}.ids'}
    pl.add(f'{base}.ids', np.asarray(ids, '<i8').tobytes(), 'I64', [R], role='engram_row', upstream=upstream,
           source=srcs, **extra_ids_meta)
    for k, dt, shp in (('q', 'U8', [R, dim * bits // 8]), ('scale', 'F16', [R, dim // GROUP]),
                       ('bias', 'F16', [R, dim // GROUP])):
        pl.add(f'{base}.{k}', planes[k], dt, shp, role='packed_plane', plane=k, affine=aff, upstream=upstream,
               source=srcs)


def add_expert_planes(pl, n, e, b, ex, ex_file, **extra):
    """The six planes (gate_up / down x q, scale, bias) of one native expert blob ``b``, in blob order."""
    geo = ex['geometry']
    start = ex['first_offset'] + e * geo['stride']
    for tname, tg in geo['tensors'].items():
        rows, k = tg['rows'], tg['k']
        planes = {pk: f'layers.{n}.experts.{e}.{tname}.{pk}' for pk in ('q', 'scale', 'bias')}
        aff = {'base': f'layers.{n}.experts.{e}.{tname}', 'rows': rows, 'cols': k, 'bits': geo['bits'],
               'group': GROUP, 'planes': planes}
        for pk, dt, shp in (('q', 'U8', [rows, k * geo['bits'] // 8]), ('scale', 'F16', [rows, k // GROUP]),
                            ('bias', 'F16', [rows, k // GROUP])):
            po, ps = tg['planes'][pk]
            pl.add(planes[pk], b[po:po + ps], dt, shp, role='packed_plane', plane=pk, affine=aff, expert=e,
                   upstream=ex_file['source'][tname],
                   source={'file': ex_file['file'], 'offset': start + po, 'bytes': ps, 'blob_offset': start,
                           'blob_crc32': ex_file['blob_crc32'][e]}, **extra)


def moe_supplement(union, sup, ex_file):
    """Extra moe{} keys for supplemental experts ({} when there are none)."""
    if not sup:
        return {}
    return {'native_union': sorted(set(union) | set(sup)),
            'supplemental': {'experts': sup, 'blob_crc32': {str(e): ex_file['blob_crc32'][e] for e in sup},
                             'reason': SUPPLEMENTAL_REASON}}


def cmd_extend(args):
    """Append the SUPPLEMENTAL experts to existing fixtures: reads only those blobs, checks CRC, keeps every existing offset."""
    pm, _, _, _ = load_meta()
    ex = pm['experts']
    stride = ex['geometry']['stride']
    plan = SUPPLEMENTAL.get((args.prompt, args.tokens))
    if not plan:
        raise SystemExit(f'no SUPPLEMENTAL experts for ({args.prompt}, {args.tokens})')
    script_sha = fsha256(Path(__file__))
    for n in args.layers:
        sup = plan.get(n)
        if not sup:
            continue
        t0 = time.time()
        out = FIX / f'L{n:02d}'
        index = json.loads((out / 'index.json').read_text())
        receipt = json.loads((out / 'receipt.json').read_text())
        if index['fixture_id'] != f'L{n:02d}-{args.prompt}-T{args.tokens}':
            raise SystemExit(f'L{n:02d}: fixture is {index["fixture_id"]}')
        if 'supplemental' in index['moe']:
            raise SystemExit(f'L{n:02d}: already extended with {index["moe"]["supplemental"]["experts"]}')
        union = index['moe']['union']
        if set(sup) & set(union):
            raise SystemExit(f'L{n:02d}: supplemental {sup} overlaps golden union')
        ex_file = next(f for f in ex['files'] if f['layer'] == n)
        rel = f'packed/experts/layer_{n:02d}.bin'
        path = f'{RUN}/{rel}'
        rem = Remote()
        before = rem.stat([path])
        blobs = rem.pread([(path, ex['first_offset'] + e * stride, stride) for e in sup])
        after = rem.stat([path])
        assert before == after, f'{rel} changed while reading'
        for e, b in zip(sup, blobs):
            assert zlib.crc32(b) == ex_file['blob_crc32'][e], f'expert {e}: blob crc32 mismatch'
        prior = receipt['remote']['stat'][rel]
        same_as_build = list(after[path]) == [prior['bytes'], prior['mtime_ns'], prior['inode']]

        pl = Payload(out / 'payload.bin', base=out / 'payload.bin', tensors=index['tensors'])
        if pl.off != index['payload']['bytes'] or pl.h.hexdigest() != index['payload']['sha256']:
            pl.f.close()
            pl.tmp.unlink()
            raise SystemExit(f'L{n:02d}: existing payload.bin does not match its index; refusing to extend')
        for e, b in zip(sup, blobs):
            add_expert_planes(pl, n, e, b, ex, ex_file, supplemental=True)
        pay = pl.close()
        prev_bytes = index['payload']['bytes']
        index['payload'] = pay
        index['tensors'] = pl.tensors
        index['moe'].update(moe_supplement(union, sup, ex_file))
        index['checks']['supplemental_blob_crc32_match_manifest'] = True
        write_index(out / 'index.json', index)
        receipt['supplemental'] = {
            'script': 'phase2/slice_fixtures.py extend', 'script_sha256': script_sha, 'experts': sup,
            'built_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'seconds': round(time.time() - t0, 1),
            'previous': {'payload_bytes': prev_bytes, 'payload_sha256': receipt['payload_sha256'],
                         'index_sha256': receipt['index_sha256']},
            'remote': {'host': HOST, 'run': RUN, 'access': 'read-only pread, nice -n 19 ionice -c 3, no full-file hashes',
                       'ssh_calls': rem.calls, 'bytes_read': rem.bytes, 'ranges': rem.ranges,
                       'stat_before_after_identical': before == after, 'stat_identical_to_build_receipt': same_as_build,
                       'stat': {rel: {'bytes': after[path][0], 'mtime_ns': after[path][1], 'inode': after[path][2]}}}}
        receipt['payload_sha256'] = pay['sha256']
        receipt['index_sha256'] = sha256((out / 'index.json').read_bytes())
        (out / 'receipt.json').write_text(json.dumps(receipt, indent=1) + '\n')
        print(f'L{n:02d}: +experts {sup}, payload {pay["bytes"] / 2**20:.1f} MiB, {len(pl.tensors)} tensors, '
              f'remote read {rem.bytes / 2**20:.2f} MiB in {rem.calls} ssh calls, expert file stat unchanged={before == after}, '
              f'same as build receipt={same_as_build}, {time.time() - t0:.0f}s')


def cmd_build(args):
    pm, gm, lock, meta_sha = load_meta()
    T, prompt = args.tokens, args.prompt
    lp = lock_prompt(lock, prompt)
    script_sha = fsha256(Path(__file__))
    for n in args.layers:
        t0 = time.time()
        info = layer_info(pm, n)
        rem = Remote()
        out = FIX / f'L{n:02d}'
        out.mkdir(parents=True, exist_ok=True)
        # ---- files touched on the worker; stat before/after proves nothing moved
        _, lo, hi = resident_span(pm, n)
        golden_files = sorted({f for f, *_ in golden_plan(n, T, prompt)})
        remote_paths = {'packed/resident.bin': f'{RUN}/packed/resident.bin',
                        f'packed/experts/layer_{n:02d}.bin': f'{RUN}/packed/experts/layer_{n:02d}.bin',
                        **{f'reference-output/golden/{f}': f'{RUN}/reference-output/golden/{f}' for f in golden_files}}
        if info['ple']:
            remote_paths[f'packed/engram/layer_{n:02d}.bin'] = f'{RUN}/packed/engram/layer_{n:02d}.bin'
        wm = source_index(rem)
        ex_meta = next(f for f in pm['experts']['files'] if f['layer'] == n)
        src_names = [t['name'] for t in resident_span(pm, n)[0] if t['storage'] == 'affine'] + list(ex_meta['source'].values())
        remote_paths['source/model.safetensors.index.json'] = f'{SOURCE}/model.safetensors.index.json'
        for shard in sorted({wm[s] for s in src_names}):
            remote_paths[f'source/{shard}'] = f'{SOURCE}/{shard}'
        stat_before = rem.stat(remote_paths.values())
        files = {f: Golden(rem, f) for f in golden_files}
        gold = read_goldens(rem, n, T, prompt, files)

        # ---- full-prompt token ids (small) check against the lock
        ids_full_span, _, _ = files['inputs.safetensors'].span(f'{prompt}/input_ids')
        ids_full = np.frombuffer(rem.pread([ids_full_span])[0], '<i8')
        ids_sha = sha256(json.dumps(ids_full.tolist(), separators=(',', ':')).encode())
        assert ids_sha == lp['ids_sha256'] and len(ids_full) == lp['n_tokens'], 'token ids differ from prompts lock'
        ids = np.frombuffer(gold['in.input_ids']['raw'], '<i8')
        assert (ids == ids_full[:T]).all()

        topk = np.frombuffer(gold['ref.router_topk']['raw'], '<i2').reshape(T, 8)
        logits = bf16_to_f32(gold['ref.router_logits']['raw']).reshape(T, -1)
        assert ((topk >= 0) & (topk < 256)).all() and all(len(set(r)) == 8 for r in topk.tolist())
        # topk is the 8 largest router logits (ties allowed): compare value multisets, not index order
        for t in range(T):
            assert np.array_equal(np.sort(logits[t][topk[t]]), np.sort(logits[t])[-8:]), f'router_topk != top-8 logits @t={t}'
        union = sorted(set(topk.ravel().tolist()))
        if len(union) > args.max_experts:
            raise SystemExit(f'L{n:02d}: {len(union)} experts > --max-experts {args.max_experts}')
        selected = {e: [[int(t), int(k)] for t in range(T) for k in range(8) if topk[t, k] == e] for e in union}

        # ---- packed data
        span = rem.pread([(remote_paths['packed/resident.bin'], lo, hi - lo)])[0]
        ex = pm['experts']
        stride = ex['geometry']['stride']
        ex_file = next(f for f in ex['files'] if f['layer'] == n)
        sup = SUPPLEMENTAL.get((prompt, T), {}).get(n, [])
        assert not set(sup) & set(union), f'L{n:02d}: supplemental experts {sup} are already in the golden union'
        blobs = rem.pread([(remote_paths[f'packed/experts/layer_{n:02d}.bin'], ex['first_offset'] + e * stride, stride)
                           for e in union + sup])
        for e, b in zip(union + sup, blobs):
            assert zlib.crc32(b) == ex_file['blob_crc32'][e], f'expert {e}: blob crc32 mismatch'
        blobs, sup_blobs = blobs[:len(union)], blobs[len(union):]

        eng = None
        if info['ple']:
            eg = next(t for t in pm['engram'] if t['layer'] == n)
            g = eg['geometry']
            pids = np.frombuffer(gold['in.ple_ngram_ids']['raw'], '<i8').reshape(T, 16)
            rids = sorted(set(pids.ravel().tolist()))
            secs = eg['sections']
            addrs = []
            for r in rids:
                s = next(s for s in secs if s['row_start'] <= r < s['row_start'] + s['rows'])
                local = r - s['row_start']
                addrs.append((s['shard'], s['offset'] + (local // g['rows_per_page']) * g['page_bytes']
                              + (local % g['rows_per_page']) * g['row_bytes']))
            recs = rem.pread([(remote_paths[f'packed/engram/layer_{n:02d}.bin'], a, g['row_bytes']) for _, a in addrs])
            eng = (eg, g, rids, addrs, recs)

        qerr = quant_error(rem, pm, n, span, lo, blobs, union, ex_file, wm)

        emb = None
        if n == 0:
            et = next(t for t in pm['resident']['tensors'] if t['name'] == PREFIX + 'embed_tokens.weight')
            rows, cols = et['shape']
            bits = et['bits']
            eids = sorted(set(ids.tolist()))
            qrow, grow = cols * bits // 8, cols // GROUP * 2
            rng = []
            for r in eids:
                rng += [(remote_paths['packed/resident.bin'], et['planes']['q'][0] + r * qrow, qrow),
                        (remote_paths['packed/resident.bin'], et['planes']['scale'][0] + r * grow, grow),
                        (remote_paths['packed/resident.bin'], et['planes']['bias'][0] + r * grow, grow)]
            emb = (et, eids, rem.pread(rng))
        stat_after = rem.stat(remote_paths.values())
        assert stat_before == stat_after, 'remote file changed during read'

        # ---- assemble payload
        graw = {k: v['raw'] for k, v in gold.items()}
        pl = Payload(out / 'payload.bin')
        if n == 0:
            hidden = np.tile(np.frombuffer(graw['in.embeddings'], '<u2').reshape(T, 2048), (1, 4))
            gold['in.hidden'] = {'raw': hidden.tobytes(), 'shape': [T, 8192], 'dtype': 'BF16', 'role': 'golden_in',
                                 'stage': 'hc_init', 'derived_from': 'in.embeddings',
                                 'rule': 'hidden_states.repeat(1, 1, hc_count): 4 streams x 2048 contiguous, '
                                         'stream k = features [k*2048:(k+1)*2048]; no reference tensor is stored for this'}
        for name in ('in.input_ids', 'in.embeddings', 'in.hidden', 'in.ple_ngram_ids', 'ref.hidden',
                     'ref.router_logits', 'ref.router_topk', 'ref.ple_embeddings'):
            if name in gold:
                g_ = dict(gold[name])
                raw = g_.pop('raw')
                pl.add(name, raw, g_.pop('dtype'), g_.pop('shape'), **g_)
        add_resident(pl, pm, n, span, lo)

        checks = {'router_topk_is_top8_of_logits': True, 'token_ids_match_lock': True,
                  'resident_plane_crc32_match_manifest': True, 'expert_blob_crc32_match_manifest': True,
                  'remote_files_unchanged_during_build': True}
        if emb:
            et, eids, parts = emb
            base = 'embed_tokens.rows'
            qb, sb, bb = (b''.join(parts[i::3]) for i in range(3))
            add_sparse_rows(pl, base, et['name'], eids, {'q': qb, 'scale': sb, 'bias': bb},
                            {'dim': et['shape'][1], 'bits': et['bits']},
                            {'file': 'packed/resident.bin', 'planes': et['planes'],
                             'row_q_bytes': et['shape'][1] * et['bits'] // 8, 'row_scale_bytes': et['shape'][1] // GROUP * 2},
                            {'rows_from': 'in.input_ids', 'orig_shape': et['shape'], 'quant_class': et['class']})
            w, s = dequant(qb, sb, bb, len(eids), et['shape'][1], et['bits'])
            gold_e = bf16_to_f32(graw['in.embeddings']).reshape(T, -1)
            pos = {r: i for i, r in enumerate(eids)}
            err = np.abs(w[[pos[r] for r in ids.tolist()]] - gold_e)
            bound = np.repeat(s[[pos[r] for r in ids.tolist()]], GROUP, axis=1) / 2 + np.abs(gold_e) * 2.0 ** -8 + 1e-7
            checks['embedding_rows_dequant_vs_bf16_golden'] = {'max_abs_err': float(err.max()), 'max_err_over_bound': float((err / bound).max())}
            assert (err / bound).max() <= 1.05, 'embedding rows dequantize outside the half-step bound'
            pl.add('pref.embeddings', np.ascontiguousarray(w[[pos[r] for r in ids.tolist()]], '<f4').tobytes(), 'F32', [T, et['shape'][1]],
                   role='packed_ref', stage='embed_tokens', derived_from=['embed_tokens.rows.ids', 'embed_tokens.rows.q',
                                                                          'embed_tokens.rows.scale', 'embed_tokens.rows.bias', 'in.input_ids'],
                   rule='independent numpy fp32 decode w = q*scale + bias of the packed rows addressed by in.input_ids; '
                        'differs from in.embeddings (BF16 model) by the packing error only')
        if eng:
            eg, g, rids, addrs, recs = eng
            qb = b''.join(r[:g['q_bytes']] for r in recs)
            sbb = b''.join(r[g['q_bytes']:g['q_bytes'] + g['scale_bytes']] for r in recs)
            bbb = b''.join(r[g['q_bytes'] + g['scale_bytes']:g['q_bytes'] + 2 * g['scale_bytes']] for r in recs)
            base = f'layers.{n}.ple.ple_embedding.ngram_embedding.rows'
            srcs = {'file': f'packed/engram/layer_{n:02d}.bin', 'row_bytes': g['row_bytes'], 'record': 'q[64] | scale f16[2] | bias f16[2]',
                    'row_offsets': [a for _, a in addrs], 'row_shards': [s_ for s_, _ in addrs]}
            add_sparse_rows(pl, base, f'{PREFIX}layers.{n}.ple.ple_embedding.ngram_embedding.weight (shards)', rids,
                            {'q': qb, 'scale': sbb, 'bias': bbb}, {'dim': g['dim'], 'bits': g['bits']}, srcs,
                            {'rows_from': 'in.ple_ngram_ids', 'row_layout': 'global row id = head_offset + hash (padded table)'})
            w, s = dequant(qb, sbb, bbb, len(rids), g['dim'], g['bits'])
            pos = {r: i for i, r in enumerate(rids)}
            gold_p = bf16_to_f32(graw['ref.ple_embeddings']).reshape(T, 16, g['dim'])
            sel = np.array([[pos[r] for r in row] for row in pids.tolist()])
            err = np.abs(w[sel] - gold_p)
            bound = np.repeat(s[sel], GROUP, axis=2) / 2 + np.abs(gold_p) * 2.0 ** -8 + 1e-7
            checks['engram_rows_dequant_vs_bf16_golden'] = {'max_abs_err': float(err.max()), 'max_err_over_bound': float((err / bound).max())}
            assert (err / bound).max() <= 1.05, 'engram rows do not match golden ple_embeddings (address/layout error?)'
            pl.add('pref.ple_embeddings', np.ascontiguousarray(w[sel].reshape(T, 16 * g['dim']), '<f4').tobytes(), 'F32', [T, 16 * g['dim']],
                   role='packed_ref', stage='ple.ngram_embedding', derived_from=[f'{base}.ids', f'{base}.q', f'{base}.scale', f'{base}.bias',
                                                                                  'in.ple_ngram_ids'],
                   rule='independent numpy fp32 decode w = q*scale + bias of the 16 packed rows per token (row order = in.ple_ngram_ids, '
                        'row r contributes features [r*128:(r+1)*128]); same shape as ref.ple_embeddings, differs from it by the packing error only')

        for e, b in zip(union, blobs):
            add_expert_planes(pl, n, e, b, ex, ex_file)
        for e, b in zip(sup, sup_blobs):
            add_expert_planes(pl, n, e, b, ex, ex_file, supplemental=True)
        pay = pl.close()

        if sup:
            checks['supplemental_blob_crc32_match_manifest'] = True
        index = {
            'format': 'm1moe-fixture', 'version': 1, 'fixture_id': f'L{n:02d}-{prompt}-T{T}', 'pack_id': PACK_ID,
            'layer': n, 'layer_type': info['layer_type'], 'components': info['components'],
            'ple_note': 'config ple_layer_ids=[2] is one based: PLE layer is zero-based 1 (layers.1.ple.*, packed engram/layer_01.bin); '
                        'L02 is a plain linear_attention+MoE layer',
            'source': {'repo': pm['source']['repo'], 'revision': pm['source']['revision'],
                       'config_sha256': pm['source']['config_sha256'], 'format_doc': 'phase1/pack/FORMAT.md',
                       'packed_manifest': 'phase1/results/packed-manifest.json.gz',
                       'golden_manifest': 'phase1/results/golden-manifest.json.gz',
                       'prompt_lock': 'phase1/reference/prompts_v1.lock.json', **meta_sha,
                       'golden_file_sha256': {f: gm['files'][f]['sha256'] for f in golden_files}},
            'quant': {'rule': pm['quant']['rule'], 'group': GROUP, 'scale_bias_dtype': 'F16',
                      'decode': 'w = q*scale + bias (fp32); per row, per 64-column group',
                      'nibble_order': '4-bit: element 2j in low nibble, 2j+1 in high nibble',
                      'expert_bits': 4, 'classes': pm['quant']['classes']},
            'prompt': {'id': prompt, 'n_tokens_full': lp['n_tokens'], 'tokens': T, 'positions': list(range(T)),
                       'token_ids': ids.tolist(), 'ids_sha256_lock': lp['ids_sha256'],
                       'golden_scope': 'prefix rows of the full-prompt reference run (causal); QSA indexer_budget 2048 >= T selects every causal key'},
            'hc': {'count': 4, 'hidden': 2048, 'layout': 'hidden[T, 8192] = 4 streams x 2048 contiguous per position'},
            'alignment': ALIGN, 'payload': pay, 'quant_error': qerr,
            'moe': {'experts_per_token': 8, 'num_experts': 256, 'union': union, 'selected_by': {str(e): v for e, v in selected.items()},
                    'gate_up_interleave': ex['gate_up_source_order'], 'expert_stride': stride,
                    'blob_crc32': {str(e): ex_file['blob_crc32'][e] for e in union}, **moe_supplement(union, sup, ex_file)},
            'checks': checks,
            'tensors': pl.tensors,
        }
        write_index(out / 'index.json', index)
        receipt = {
            'script': 'phase2/slice_fixtures.py', 'script_sha256': script_sha,
            'built_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'seconds': round(time.time() - t0, 1),
            'remote': {'host': HOST, 'run': RUN, 'access': 'read-only pread, nice -n 19 ionice -c 3, no full-file hashes',
                       'ssh_calls': rem.calls, 'bytes_read': rem.bytes, 'ranges': rem.ranges,
                       'stat_before_after_identical': stat_before == stat_after,
                       'stat': {k: {'bytes': v[0], 'mtime_ns': v[1], 'inode': v[2]} for k, v in
                                ((rel, stat_after[p]) for rel, p in remote_paths.items())}},
            'payload_sha256': pay['sha256'], 'index_sha256': sha256((out / 'index.json').read_bytes()),
        }
        (out / 'receipt.json').write_text(json.dumps(receipt, indent=1) + '\n')
        print(f'L{n:02d}: {pay["bytes"] / 2**20:.1f} MiB payload, {len(pl.tensors)} tensors, {len(union)} experts, '
              f'remote read {rem.bytes / 2**20:.1f} MiB in {rem.calls} ssh calls, {time.time() - t0:.0f}s')


# ====================================================================================== verify

def cmd_verify(args):
    pm, gm, lock, _ = load_meta()
    bad = 0
    for n in args.layers:
        d = FIX / f'L{n:02d}'
        idx = json.loads((d / 'index.json').read_text())
        pay = d / 'payload.bin'
        size = pay.stat().st_size
        assert size == idx['payload']['bytes'], (size, idx['payload']['bytes'])
        assert fsha256(pay) == idx['payload']['sha256'], f'L{n:02d} payload sha256 mismatch'
        end = 0
        with open(pay, 'rb') as f:
            for name, t in idx['tensors'].items():
                assert t['offset'] % ALIGN == 0 and t['offset'] >= end, f'{name}: bad offset/overlap'
                assert t['bytes'] == int(np.prod(t['shape'], dtype=np.int64)) * ITEMSIZE[t['dtype']], name
                f.seek(t['offset'])
                assert sha256(f.read(t['bytes'])) == t['sha256'], f'{name}: slice sha256 mismatch'
                end = t['offset'] + t['bytes']
            blob_crcs = {**idx['moe']['blob_crc32'], **idx['moe'].get('supplemental', {}).get('blob_crc32', {})}
            for e, crc in blob_crcs.items():
                off = idx['tensors'][f'layers.{n}.experts.{e}.gate_up.q']['offset']
                f.seek(off)
                assert zlib.crc32(f.read(pm['experts']['geometry']['stride'])) == crc, f'expert {e} blob crc'
            native = idx['moe'].get('native_union', idx['moe']['union'])
            assert native == sorted(int(k.split('.')[3]) for k in idx['tensors'] if k.endswith('.gate_up.q') and '.experts.' in k), \
                f'L{n:02d}: expert planes in payload != native_union'
            for t in pm['resident']['tensors']:
                if not t['name'].startswith(f'{PREFIX}layers.{n}.'):
                    continue
                name = local_name(t['name'])
                names = [name] if t['storage'] == 'raw' else [f'{name}.{k}' for k in ('q', 'scale', 'bias')]
                crc = 0
                for nm in names:
                    f.seek(idx['tensors'][nm]['offset'])
                    crc = zlib.crc32(f.read(idx['tensors'][nm]['bytes']), crc)
                assert crc == t['crc32'], f'{name}: crc32 vs manifest'
        print(f'L{n:02d} ok: {len(idx["tensors"])} tensors, payload sha256 {idx["payload"]["sha256"][:12]}')
    return bad


# ====================================================================================== common

def cmd_common(args):
    pm, gm, lock, meta_sha = load_meta()
    rem = Remote()
    out = FIX / 'common'
    out.mkdir(parents=True, exist_ok=True)
    grabs = {
        'config.json': f'{SOURCE}/config.json', 'generation_config.json': f'{SOURCE}/generation_config.json',
        'LICENSE': f'{SOURCE}/LICENSE',
        'tokenizer/tiktoken.model': f'{SOURCE}/tiktoken.model',
        'tokenizer/tokenizer_config.json': f'{SOURCE}/tokenizer_config.json',
        'tokenizer/encoding_qwen4.py': f'{RUN}/oracle-tokenizer/encoding_qwen4.py',
        **{f'tokenizer-compat/{n}': f'{SOURCE}/tokenizer-compat/{n}' for n in
           ('chat_template.jinja', 'merges.txt', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json')},
        'prompts.json': f'{RUN}/reference-output/prompts.json',
        'reference/modeling_qwen4_moe.py': f'{HF_PKG}/modeling_qwen4_moe.py',
        'reference/configuration_qwen4_moe.py': f'{HF_PKG}/configuration_qwen4_moe.py',
        'reference/modular_qwen4_moe.py': f'{HF_PKG}/modular_qwen4_moe.py',
        'reference/qwen4exp.cpp': f'{LLAMA_CPP}/src/models/qwen4exp.cpp',
    }
    before = rem.stat(grabs.values())
    data = rem.pread([(p, 0, before[p][0]) for p in grabs.values()])
    assert rem.stat(grabs.values()) == before
    files = {}
    for (rel, _), raw in zip(grabs.items(), data):
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)
        files[rel] = {'bytes': len(raw), 'sha256': sha256(raw)}
    assert files['config.json']['sha256'] == pm['source']['config_sha256'], 'config.json differs from pack source'
    assert files['tokenizer/tiktoken.model']['sha256'] == lock['tokenizer']['vocab_sha256'], 'tokenizer differs from lock'
    assert files['prompts.json']['sha256'] == gm['files']['../prompts.json']['sha256']

    # token ids / eval positions of all prompts (small bounded preads)
    gi, gf = Golden(rem, 'inputs.safetensors'), Golden(rem, 'final.safetensors')
    names = [p['name'] for p in lock['prompts']]
    spans = [gi.span(f'{p}/input_ids')[0] for p in names] + [gf.span(f'{p}/eval_positions')[0] for p in names]
    raws = rem.pread(spans)
    prompts = {}
    for i, p in enumerate(names):
        ids = np.frombuffer(raws[i], '<i8').tolist()
        ev = np.frombuffer(raws[len(names) + i], '<i8').tolist()
        lp = lock_prompt(lock, p)
        js = lambda o: sha256(json.dumps(o, separators=(',', ':')).encode())
        assert js(ids) == lp['ids_sha256'] and js(ev) == lp['eval_positions_sha256'], p
        prompts[p] = {'domain': lp['domain'], 'n_tokens': len(ids), 'input_ids': ids, 'eval_positions': ev}
    (out / 'prompt_tokens.json').write_text(json.dumps(prompts, separators=(',', ':')) + '\n')
    files['prompt_tokens.json'] = {'bytes': (out / 'prompt_tokens.json').stat().st_size,
                                   'sha256': fsha256(out / 'prompt_tokens.json')}

    line_map = {
        'modeling_qwen4_moe.py (transformers 5.27.0)': {
            'RMSNorm / RMSNormGated': '76-122', 'causal_conv1d helpers': '123-235', 'l2norm': '236-242',
            'torch_chunk_gated_delta_rule': '243-384', 'torch_recurrent_gated_delta_rule': '385-460',
            'GatedDeltaNet': '461-650', 'MLP (shared expert)': '651-667', 'Experts': '668-706', 'TopKRouter': '707-727',
            'SparseMoeBlock': '728-756', 'ngram hash helpers': '757-795', 'NGramEmbedding': '796-911', 'PLELayer': '912-994',
            'RotaryEmbedding': '1041-1104', 'select_topk / compression groups': '1105-1249', 'rotary fns': '1250-1294',
            'QSAIndexer': '1295-1364', 'repeat_kv / eager attention': '1365-1401', 'Attention': '1402-1493',
            'GatedResidual (hyper-connection)': '1494-1524', 'DecoderLayer': '1525-1578', 'TextModel': '1579-1706'},
        'qwen4exp.cpp (llama.cpp aa16847d7c49c1094d076dc8e1cdd2413b485a98)': {
            'hparams / tensor loading': '26-336', 'hc_mix / hc_combine (hyper-connections)': '358-459', 'graph ctor (layer loop)': '460-589',
            'qkvz / gated norm': '685-729', 'QSA k-pool input': '730-822', 'QSA block selection': '823-961', 'QSA attention': '962-1021',
            'build_layer_attn': '1022-1098', 'build_layer_attn_linear (DeltaNet)': '1099-1230', 'build_layer_ffn (MoE)': '1231-1286',
            'PLE ngram hash input': '1287-1387', 'conv state': '1388-1422', 'build_inp_ple / build_ple': '1423-1518'}}
    (out / 'reference' / 'line_map.json').write_text(json.dumps(line_map, indent=1) + '\n')
    files['reference/line_map.json'] = {'bytes': (out / 'reference/line_map.json').stat().st_size,
                                        'sha256': fsha256(out / 'reference/line_map.json')}
    manifest = {
        'format': 'm1moe-fixture-common', 'version': 1, 'pack_id': PACK_ID,
        'source': {'repo': pm['source']['repo'], 'revision': pm['source']['revision'], 'transformers': '5.27.0',
                   'llama_cpp_commit': 'aa16847d7c49c1094d076dc8e1cdd2413b485a98', **meta_sha},
        'note': 'local only (git-ignored); config/tokenizer/reference copies pinned by sha256, no redistribution',
        'remote': {'host': HOST, 'ssh_calls': rem.calls, 'bytes_read': rem.bytes, 'stat_unchanged': True},
        'files': dict(sorted(files.items())),
    }
    (out / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(f'common: {len(files)} files, {sum(f["bytes"] for f in files.values()) / 2**20:.1f} MiB, remote read {rem.bytes / 2**20:.1f} MiB')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name, fn in (('explore', cmd_explore), ('build', cmd_build), ('extend', cmd_extend), ('verify', cmd_verify), ('common', cmd_common)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument('--prompt', default='chat_sky')
        p.add_argument('--tokens', type=int, default=4)
        p.add_argument('--max-experts', type=int, default=96)
        p.add_argument('--layers', type=lambda s: [int(x) for x in s.split(',')], default=list(LAYERS))
    args = ap.parse_args()
    args.fn(args)


if __name__ == '__main__':
    main()
