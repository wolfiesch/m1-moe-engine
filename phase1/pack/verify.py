#!/usr/bin/env python3
"""Independent verifier for m1moe-pack v1 output (FORMAT.md). Shares no code with convert.py.

    verify.py --source <pinned HF dir> --out <pack dir> [--report report.json]
              [--checksums none|crc|sha256] [--experts-per-layer N] [--rows-per-tensor N|all]
              [--engram-rows N] [--seed S] [--jobs N]

Everything is bounded: the source is memory-mapped read-only and only sampled slices are touched;
checksums stream in 8 MiB reads. Sampled data is decoded with its own bit unpacker and checked against
the original BF16 values with a rigorous per-group error bound and against an independent
re-quantization. Exit status 0 only if every check passed (warnings do not fail the run).
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import mmap
import os
import random
import re
import struct
import sys
import time
import traceback
import zlib
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np

PAGE, PLANE, BIG, EPAGE, G = 16384, 256, 1 << 20, 4096, 64
MAGIC = b'M1MOEPK\0'
KINDS = {1: 'resident', 2: 'experts', 3: 'engram'}
ITEM = {'BF16': 2, 'F16': 2, 'F32': 4, 'F64': 8, 'I64': 8, 'I32': 4, 'I16': 2, 'I8': 1, 'U8': 1, 'BOOL': 1}
CHUNK = 8 << 20
FP32_EPS = 2.0 ** -23


# ============================================================ report

class Report:
    def __init__(self):
        self.checks, self.stats = [], {}

    def add(self, name, status, detail=''):
        self.checks.append({'name': name, 'status': status, 'detail': detail})
        tag = {'pass': 'PASS', 'fail': 'FAIL', 'warn': 'WARN', 'skip': 'SKIP'}[status]
        print(f'verify: {tag} {name}' + (f' - {detail}' if detail else ''), flush=True)

    def ok(self, name, detail=''):
        self.add(name, 'pass', detail)

    def fail(self, name, detail):
        self.add(name, 'fail', detail)

    def warn(self, name, detail):
        self.add(name, 'warn', detail)

    def expect(self, name, problems, detail=''):
        if problems:
            more = f' (+{len(problems) - 5} more)' if len(problems) > 5 else ''
            self.fail(name, '; '.join(problems[:5]) + more)
        else:
            self.ok(name, detail)

    @property
    def passed(self):
        return all(c['status'] != 'fail' for c in self.checks)


def stage(rep: Report, name: str):
    """Decorator-free helper: run fn, turning exceptions into a failed check."""
    def run(fn, *a):
        try:
            return fn(*a)
        except Exception as e:  # noqa: BLE001 - a verifier must report, not crash
            rep.fail(name, f'{type(e).__name__}: {e}')
            if os.environ.get('VERIFY_TRACEBACK'):
                traceback.print_exc()
    return run


# ============================================================ numeric primitives (own implementation)

def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def unpack_codes(rows: np.ndarray, bits: int, k: int) -> np.ndarray:
    """rows uint8 [n, k*bits/8] -> codes uint8 [n, k]. Element j sits at bit j*bits (LSB first)."""
    n = rows.shape[0]
    ext = np.concatenate([rows, np.zeros((n, 1), np.uint8)], axis=1)
    pos = np.arange(k, dtype=np.int64) * bits
    idx, sh = pos >> 3, (pos & 7).astype(np.uint16)
    word = ext[:, idx].astype(np.uint16) | (ext[:, idx + 1].astype(np.uint16) << 8)
    return ((word >> sh) & ((1 << bits) - 1)).astype(np.uint8)


def decode_affine(q: np.ndarray, s16: np.ndarray, b16: np.ndarray) -> np.ndarray:
    n, k = q.shape
    out = q.reshape(n, k // G, G).astype(np.float32) * s16.astype(np.float32)[..., None] + b16.astype(np.float32)[..., None]
    return out.reshape(n, k)


def requantize(x: np.ndarray, bits: int):
    n, k = x.shape
    levels = float((1 << bits) - 1)
    g = x.reshape(n, k // G, G)
    mn, mx = g.min(axis=2), g.max(axis=2)
    s16 = ((mx - mn) / np.float32(levels)).astype(np.float16)
    b16 = mn.astype(np.float16)
    s16 = np.where(s16 == 0, np.float16(1.0), s16)   # degenerate group: unit scale, codes from the same formula
    v = (g - b16.astype(np.float32)[..., None]) / s16.astype(np.float32)[..., None]
    q = np.clip(np.rint(v), 0, levels).astype(np.uint8)
    return q.reshape(n, k), s16, b16


def compare_block(x: np.ndarray, q: np.ndarray, s16: np.ndarray, b16: np.ndarray, bits: int) -> dict:
    """Bound check + exact requant equality for one decoded block of rows."""
    levels = (1 << bits) - 1
    out = {'elements': int(x.size), 'bound_violations': 0, 'code_overflow': 0, 'worst_err_over_scale': 0.0,
           'sum_sq_err': 0.0, 'sum_sq_ref': 0.0, 'requant_mismatch': 0, 'scalebias_mismatch': 0}
    if not np.isfinite(x).all():
        out['nonfinite_source'] = True
        return out
    out['code_overflow'] = int((q > levels).sum())
    qc = np.minimum(q, levels)
    w = decode_affine(qc, s16, b16)
    s = np.repeat(s16.astype(np.float64), G, axis=1)
    b = np.repeat(b16.astype(np.float64), G, axis=1)
    x64, w64 = x.astype(np.float64), w.astype(np.float64)
    err = np.abs(x64 - w64)
    lo, hi = b, b + levels * s
    dist = np.maximum(np.maximum(lo - x64, x64 - hi), 0.0)
    slack = 8.0 * FP32_EPS * (np.abs(x64) + np.abs(b) + levels * s)
    out['bound_violations'] = int((err > 0.5 * s + dist + slack).sum())
    out['worst_err_over_scale'] = float((err / s).max()) if err.size else 0.0
    out['sum_sq_err'] = float((err ** 2).sum())
    out['sum_sq_ref'] = float((x64 ** 2).sum())
    q_ref, s_ref, b_ref = requantize(x, bits)
    out['requant_mismatch'] = int((q_ref != q).sum())
    out['scalebias_mismatch'] = int((s_ref.view(np.uint16) != s16.view(np.uint16)).sum()
                                    + (b_ref.view(np.uint16) != b16.view(np.uint16)).sum())
    return out


class Acc:
    """Aggregate compare_block results per label."""
    def __init__(self):
        self.d = {}

    def add(self, label: str, r: dict):
        a = self.d.setdefault(label, {'elements': 0, 'bound_violations': 0, 'code_overflow': 0,
                                      'requant_mismatch': 0, 'scalebias_mismatch': 0, 'sum_sq_err': 0.0,
                                      'sum_sq_ref': 0.0, 'worst_err_over_scale': 0.0, 'nonfinite_source': False})
        for key in ('elements', 'bound_violations', 'code_overflow', 'requant_mismatch', 'scalebias_mismatch',
                    'sum_sq_err', 'sum_sq_ref'):
            a[key] += r.get(key, 0)
        a['worst_err_over_scale'] = max(a['worst_err_over_scale'], r.get('worst_err_over_scale', 0.0))
        a['nonfinite_source'] |= bool(r.get('nonfinite_source'))

    def problems(self) -> list[str]:
        out = []
        for label, a in sorted(self.d.items()):
            bad = [f'{key}={a[key]}' for key in ('bound_violations', 'code_overflow', 'requant_mismatch',
                                                  'scalebias_mismatch') if a[key]]
            if a['nonfinite_source']:
                bad.append('source has non-finite values')
            if bad:
                out.append(f'{label}: ' + ', '.join(bad))
        return out

    def summary(self) -> dict:
        return {label: {'elements': a['elements'],
                        'rel_rmse': (a['sum_sq_err'] / a['sum_sq_ref']) ** 0.5 if a['sum_sq_ref'] else 0.0,
                        'worst_err_over_scale': a['worst_err_over_scale']}
                for label, a in sorted(self.d.items())}


# ============================================================ source (own safetensors reader)

class Mapped:
    def __init__(self, path):
        self.path = path
        self.fd = os.open(path, os.O_RDONLY)
        self.size = os.fstat(self.fd).st_size
        self.mm = mmap.mmap(self.fd, 0, access=mmap.ACCESS_READ) if self.size else None
        self.u8 = np.frombuffer(self.mm, dtype=np.uint8) if self.mm else np.zeros(0, np.uint8)

    def close(self):
        self.u8 = np.zeros(0, np.uint8)
        try:
            if self.mm:
                self.mm.close()
        except BufferError:   # a caller still holds a view; the process is about to exit anyway
            pass
        os.close(self.fd)


class Source:
    def __init__(self, root: str):
        self.root = root
        self.problems: list[str] = []
        self.config_raw = Path(root, 'config.json').read_bytes()
        self.index_raw = Path(root, 'model.safetensors.index.json').read_bytes()
        self.config = json.loads(self.config_raw)
        index = json.loads(self.index_raw)
        self.index_meta = index.get('metadata', {})
        self.weight_map = index['weight_map']
        receipt_path = os.path.join(root, '.source.json')
        self.receipt = json.loads(Path(receipt_path).read_text()) if os.path.exists(receipt_path) else None
        self.shards, self.tensors, self.maps = {}, {}, {}
        for shard in sorted(set(self.weight_map.values())):
            self._open_shard(shard)
        if not self.problems:
            missing = sorted(set(self.weight_map) - set(self.tensors))
            stray = sorted(set(self.tensors) - set(self.weight_map))
            if missing or stray:
                self.problems.append(f'index and shard headers disagree: {len(missing)} indexed tensors absent, '
                                     f'{len(stray)} unindexed')

    def _open_shard(self, shard):
        path = os.path.join(self.root, shard)
        if not os.path.exists(path):
            hint = ' (only a .part file exists: download unfinished)' if os.path.exists(path + '.part') else ''
            self.problems.append(f'source shard {shard} missing{hint}')
            return
        size = os.path.getsize(path)
        with open(path, 'rb') as fh:
            head = fh.read(8)
            if len(head) < 8:
                self.problems.append(f'source shard {shard}: {size} bytes, truncated')
                return
            (n,) = struct.unpack('<Q', head)
            if 8 + n > size:
                self.problems.append(f'source shard {shard}: header claims {n} bytes in a {size}-byte file (truncated)')
                return
            raw = fh.read(n)
        doc = json.loads(raw)
        end = 0
        for name, meta in doc.items():
            if name == '__metadata__':
                continue
            lo, hi = meta['data_offsets']
            end = max(end, hi)
            numel = 1
            for d in meta['shape']:
                numel *= d
            if meta['dtype'] not in ITEM or hi - lo != numel * ITEM[meta['dtype']]:
                self.problems.append(f'source tensor {name}: byte range disagrees with {meta["dtype"]} {meta["shape"]}')
            self.tensors[name] = (shard, meta['dtype'], tuple(meta['shape']), 8 + n + lo, hi - lo)
        if 8 + n + end != size:
            self.problems.append(f'source shard {shard}: file is {size} bytes, header implies {8 + n + end}'
                                 + (' (truncated)' if 8 + n + end > size else ' (trailing bytes)'))
        self.shards[shard] = {'bytes': size, 'header_sha256': hashlib.sha256(head + raw).hexdigest()}
        if self.receipt:
            self.shards[shard]['receipt_sha256'] = self.receipt.get('files', {}).get(shard, {}).get('sha256')

    def u8(self, shard):
        m = self.maps.get(shard)
        if m is None:
            m = self.maps[shard] = Mapped(os.path.join(self.root, shard))
        return m.u8

    def raw(self, name, lo=0, hi=None) -> np.ndarray:
        shard, _, _, start, nbytes = self.tensors[name]
        return self.u8(shard)[start + lo:start + (nbytes if hi is None else hi)]

    def f32(self, name, sel) -> np.ndarray:
        """float32 rows of a tensor viewed as [rows, last_dim]; sel is a slice or an index array."""
        _, dtype, shape, _, _ = self.tensors[name]
        kind = {'BF16': np.uint16, 'F16': np.float16, 'F32': np.float32}.get(dtype)
        if kind is None:
            raise ValueError(f'{name}: cannot decode {dtype}')
        part = self.raw(name).view(kind).reshape(-1, shape[-1])[sel]
        return bf16_to_f32(part) if dtype == 'BF16' else part.astype(np.float32)

    def rows(self, name, r0, r1) -> np.ndarray:
        return self.f32(name, slice(r0, r1))

    def close(self):
        for m in self.maps.values():
            m.close()


# ============================================================ format rules (FORMAT.md), re-implemented

LAYERED = re.compile(r'^(?:model\.language_model\.layers|mtp\.layers)\.\d+\.(.+)$')
EXPERT_RE = re.compile(r'^(model\.language_model|mtp)\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$')
ENGRAM_RE = re.compile(r'^model\.language_model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$')
SUFFIX_CLASS = {
    'mlp.gate.weight': 'router', 'mlp.shared_expert.gate_proj.weight': 'shared_expert',
    'mlp.shared_expert.up_proj.weight': 'shared_expert', 'mlp.shared_expert.down_proj.weight': 'shared_expert',
    'mlp.shared_expert_gate.weight': 'shared_expert', 'linear_attn.in_proj_qkv.weight': 'deltanet_proj',
    'linear_attn.in_proj_z.weight': 'deltanet_proj', 'linear_attn.out_proj.weight': 'deltanet_proj',
    'linear_attn.in_proj_a.weight': 'deltanet_ab', 'linear_attn.in_proj_b.weight': 'deltanet_ab',
    'self_attn.q_proj.weight': 'attn_proj', 'self_attn.k_proj.weight': 'attn_proj',
    'self_attn.v_proj.weight': 'attn_proj', 'self_attn.o_proj.weight': 'attn_proj',
    'self_attn.indexer.index_qk_proj.weight': 'indexer', 'ple.key_proj.weight': 'engram_fusion',
    'ple.value_proj.weight': 'engram_fusion',
}
for _hc in ('attn_hyper_connection', 'mlp_hyper_connection'):
    for _t in ('input_mix_weight_down', 'input_mix_weight_up', 'block_inject_weight'):
        SUFFIX_CLASS[f'{_hc}.{_t}.weight'] = 'hyper_connections'
KNOWN_CLASSES = {'embedding', 'lm_head', 'router', 'shared_expert', 'hyper_connections', 'deltanet_proj',
                 'deltanet_ab', 'attn_proj', 'indexer', 'engram_fusion', 'engram_table', 'mtp_fc'}


def plan_class(name: str):
    if name == 'model.language_model.embed_tokens.weight':
        return 'embedding'
    if name == 'lm_head.weight':
        return 'lm_head'
    if name in ('mtp.fc_embedding.weight', 'mtp.fc_hidden.weight'):
        return 'mtp_fc'
    if re.match(r'^(model\.language_model|mtp)\.hyper_connection_mixer\.input_mix_weight_(down|up)\.weight$', name):
        return 'hyper_connections'
    m = LAYERED.match(name)
    return SUFFIX_CLASS.get(m.group(1)) if m else None


def bucket(name: str, with_mtp: bool) -> str:
    if name.startswith('model.visual.'):
        return 'omit:vision'
    if name.startswith('mtp.') and not with_mtp:
        return 'omit:mtp'
    if EXPERT_RE.match(name):
        return 'expert'
    if ENGRAM_RE.match(name):
        return 'engram'
    if name.startswith(('model.language_model.', 'lm_head.', 'mtp.')):
        return 'resident'
    return 'unknown'


def round_up(n, a):
    return -(-n // a) * a


def expert_offsets(hidden: int, inter: int, bits: int = 4):
    off, planes = 0, {}
    for name, rows, k in (('gate_up', 2 * inter, hidden), ('down', hidden, inter)):
        sizes = {'q': rows * k * bits // 8, 'scale': rows * (k // G) * 2, 'bias': rows * (k // G) * 2}
        for p in ('q', 'scale', 'bias'):
            off = round_up(off, PLANE)
            planes[(name, p)] = (off, sizes[p])
            off += sizes[p]
    blob = round_up(off, PLANE)
    return planes, blob, round_up(blob, PAGE)


def is_prime(v):
    if v < 2 or v % 2 == 0:
        return v == 2
    d = 3
    while d * d <= v:
        if v % d == 0:
            return False
        d += 2
    return True


def head_tables(t: dict, ple_index: int):
    heads = (t['ngram_size'] - 1) * t['heads_per_ngram']
    sizes, offsets, total = [], [], 0
    for h in range(heads):
        p, left = t['ngram_vocab_size_base'] - 1, ple_index * heads + h + 1
        while left:
            p += 1
            while not is_prime(p):
                p += 1
            left -= 1
        sizes.append(p)
        offsets.append(total)
        total += p
    div = t['make_ngram_vocab_size_divisible_by']
    return sizes, offsets, -(-total // div) * div


def splitmix(v):
    m = (1 << 64) - 1
    v = (v + 0x9E3779B97F4A7C15) & m
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & m
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & m
    return (v ^ (v >> 31)) & m


def multipliers(t: dict, ple_index: int):
    half = max(1, ((1 << 63) - 1) // max(t['vocab_size'], 1) // 2)
    base = t.get('seed', 1234) + 10007 * ple_index
    return [2 * (splitmix((base + 0x9E3779B97F4A7C15 * (i + 1)) & ((1 << 64) - 1)) % half) + 1
            for i in range(t['ngram_size'])]


def canonical(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(',', ':')).encode()


# ============================================================ output files

def parse_header(buf: np.ndarray):
    raw = bytes(buf[:PAGE])
    magic, ver, kind, pid, fsize, hbytes, mlen, _ = struct.unpack_from('<8sII16sQQII', raw, 0)
    crc_stored = struct.unpack_from('<I', raw, PAGE - 4)[0]
    info = {'magic_ok': magic == MAGIC, 'version': ver, 'kind': kind, 'pack_id': pid.hex(), 'file_size': fsize,
            'header_bytes': hbytes, 'crc_ok': zlib.crc32(raw[:PAGE - 4]) == crc_stored}
    try:
        info['meta'] = json.loads(raw[56:56 + mlen])
    except ValueError:
        info['meta'] = None
    return info


def digest(path: str, segments, want_sha: bool):
    crc, sha = 0, hashlib.sha256() if want_sha else None
    fd = os.open(path, os.O_RDONLY)
    try:
        for off, n in segments:
            done = 0
            while done < n:
                chunk = os.pread(fd, min(CHUNK, n - done), off + done)
                if not chunk:
                    raise OSError(f'{path}: unexpected EOF at {off + done}')
                crc = zlib.crc32(chunk, crc)
                if sha:
                    sha.update(chunk)
                done += len(chunk)
        if hasattr(os, 'posix_fadvise'):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return crc, (sha.hexdigest() if sha else None)


# ============================================================ verification stages

class Verifier:
    def __init__(self, args, rep: Report):
        self.a, self.rep = args, rep
        self.rng = random.Random(args.seed)
        self.out = args.out
        self.maps: dict[str, Mapped] = {}
        self.acc = Acc()

    def mapped(self, rel) -> Mapped:
        m = self.maps.get(rel)
        if m is None:
            m = self.maps[rel] = Mapped(os.path.join(self.out, rel))
        return m

    # ---- manifest + identity ---------------------------------------------------------
    def load_manifest(self):
        path = os.path.join(self.out, 'manifest.json')
        if not os.path.exists(path):
            leftovers = [f for d, _, fs in os.walk(self.out) for f in fs if f.endswith('.partial') or f.startswith('.pack-journal')]
            self.rep.fail('manifest', 'manifest.json is missing' + (
                f'; unfinished conversion ({len(leftovers)} partial/journal files)' if leftovers else ''))
            return None
        try:
            man = json.loads(Path(path).read_text())
        except ValueError as e:
            self.rep.fail('manifest', f'manifest.json is not valid JSON: {e}')
            return None
        bad = []
        if man.get('format') != 'm1moe-pack':
            bad.append(f'format={man.get("format")!r}')
        if man.get('format_version') != 1:
            bad.append(f'format_version={man.get("format_version")!r} (this verifier understands 1)')
        if man.get('complete') is not True:
            bad.append('complete flag missing')
        if not re.fullmatch(r'[0-9a-f]{32}', str(man.get('pack_id'))):
            bad.append('pack_id is not 32 hex digits')
        self.rep.expect('manifest', bad, f'm1moe-pack v1, pack_id {man.get("pack_id")}')
        return None if bad else man

    def check_identity(self, man, src: Source):
        problems = list(src.problems)
        ms = man['source']
        if ms['config_sha256'] != hashlib.sha256(src.config_raw).hexdigest():
            problems.append('config.json differs from the one the pack was built from')
        if ms['index_sha256'] != hashlib.sha256(src.index_raw).hexdigest():
            problems.append('safetensors index differs from the one the pack was built from')
        identity_shards = {}
        for name, rec in ms['shards'].items():
            have = src.shards.get(name)
            if have is None:
                problems.append(f'manifest source shard {name} is not present in --source')
                continue
            if have['bytes'] != rec['bytes']:
                problems.append(f'{name}: {have["bytes"]} bytes now, pack was built from {rec["bytes"]}')
            if have['header_sha256'] != rec['header_sha256']:
                problems.append(f'{name}: tensor header changed since conversion')
            if rec.get('sha256') and have.get('receipt_sha256') and rec['sha256'] != have['receipt_sha256']:
                problems.append(f'{name}: receipt sha256 differs')
            identity_shards[name] = [rec['bytes'], rec['header_sha256'], rec.get('sha256')]
        if set(ms['shards']) != set(src.shards):
            problems.append('shard set differs between manifest and --source')
        if (src.receipt or {}).get('revision') != ms.get('revision'):
            problems.append(f'revision {ms.get("revision")} in manifest vs {(src.receipt or {}).get("revision")} in source')
        doc = {'format': 'm1moe-pack', 'version': 1, 'rule': man['quant']['rule'], 'page': PAGE, 'plane_align': PLANE,
               'big_plane': BIG, 'engram_page': EPAGE, 'group': G, 'expert_bits': man['quant']['expert_bits'],
               'classes': man['quant']['classes'], 'with_mtp': man['with_mtp'],
               'source': {'repo': ms.get('repo'), 'revision': ms.get('revision'),
                          'config_sha256': ms['config_sha256'], 'index_sha256': ms['index_sha256'],
                          'shards': dict(sorted(identity_shards.items()))}}
        pid = hashlib.sha256(canonical(doc)).hexdigest()[:32]
        if pid != man['pack_id']:
            problems.append(f'pack_id {man["pack_id"]} does not match recomputed identity {pid}')
        if man['quant']['rule'] != 'affine-u-g64-f16sb-rne-v1' or man['quant']['group'] != G:
            problems.append(f'unknown quantization rule {man["quant"]["rule"]!r}/group {man["quant"]["group"]}')
        self.rep.expect('source identity', problems, f'{len(src.shards)} shards, pack_id reproduced')

    # ---- files, headers, truncation -----------------------------------------------------
    def check_files(self, man):
        problems = []
        listed = man['files']
        on_disk = set()
        for d, _, fs in os.walk(self.out):
            for f in fs:
                on_disk.add(os.path.relpath(os.path.join(d, f), self.out))
        for rel in sorted(on_disk):
            if rel.endswith('.partial') or rel.startswith('.pack-journal'):
                problems.append(f'{rel}: unfinished conversion leftover')
            elif rel not in listed and rel != 'manifest.json' and rel != 'manifest.json.tmp':
                problems.append(f'{rel}: not listed in manifest')
        for rel, rec in listed.items():
            path = os.path.join(self.out, rel)
            if not os.path.exists(path):
                problems.append(f'{rel}: missing')
                continue
            size = os.path.getsize(path)
            if size != rec['bytes']:
                problems.append(f'{rel}: {size} bytes on disk, manifest says {rec["bytes"]} '
                                + ('(truncated)' if size < rec['bytes'] else '(trailing bytes)'))
                continue
            h = parse_header(self.mapped(rel).u8)
            if not (h['magic_ok'] and h['crc_ok']):
                problems.append(f'{rel}: header page corrupt (magic/crc)')
            elif h['version'] != 1 or KINDS.get(h['kind']) != rec['kind']:
                problems.append(f'{rel}: header version/kind {h["version"]}/{KINDS.get(h["kind"])} != manifest')
            elif h['pack_id'] != man['pack_id']:
                problems.append(f'{rel}: header pack_id {h["pack_id"]} belongs to another conversion')
            elif h['file_size'] != size or h['header_bytes'] != PAGE:
                problems.append(f'{rel}: header says {h["file_size"]} bytes, file is {size}')
            rec['_hdr'] = h
        self.rep.expect('files and headers', problems, f'{len(listed)} files, sizes+header crc+pack_id agree')
        return not problems

    # ---- partition + geometry --------------------------------------------------------------
    def check_partition(self, man, src: Source):
        problems = []
        names = set(src.tensors)
        groups = {'resident': set(), 'expert': set(), 'engram': set(), 'omit:vision': set(), 'omit:mtp': set()}
        for n in names:
            b = bucket(n, man['with_mtp'])
            if b == 'unknown':
                problems.append(f'source tensor {n} has no destination')
            else:
                groups[b].add(n)
        res_names = [e['name'] for e in man['resident']['tensors']]
        if len(res_names) != len(set(res_names)) or set(res_names) != groups['resident']:
            problems.append(f'resident tensor set differs from the source partition '
                            f'({len(set(res_names) ^ groups["resident"])} names)')
        exp_names = {n for f in man['experts']['files'] for n in f['source'].values()}
        if exp_names != groups['expert']:
            problems.append('expert source tensor set differs from the source partition')
        eng_names = {s['source'] for t in man['engram'] for s in t['sections']}
        if eng_names != groups['engram']:
            problems.append('Engram shard set differs from the source partition')
        omitted = {o['group']: o for o in man['omitted']}
        for g in ('vision', 'mtp'):
            want = groups[f'omit:{g}']
            have = omitted.get(g)
            if not want:
                if have:
                    problems.append(f'manifest omits {g} but the source has none')
                continue
            if not have:
                problems.append(f'{g} tensors are neither packed nor listed as omitted')
                continue
            if have['tensors'] != len(want) or have['bytes'] != sum(src.tensors[n][4] for n in want) \
                    or have['names_sha256'] != hashlib.sha256('\n'.join(sorted(want)).encode()).hexdigest():
                problems.append(f'omitted {g} record disagrees with the source ({have["tensors"]} vs {len(want)} tensors)')
        if man['with_mtp'] and 'mtp' in omitted:
            problems.append('with_mtp is set but mtp is listed as omitted')
        total = sum(len(v) for v in groups.values())
        cov = man['coverage']
        if cov['source_tensors'] != len(names) or total != len(names):
            problems.append(f'coverage says {cov["source_tensors"]} tensors, source has {len(names)}')
        self.rep.expect('partition coverage', problems,
                        f'{len(names)} source tensors: ' + ', '.join(f'{k}={len(v)}' for k, v in groups.items()))

    def check_geometry(self, man, src: Source):
        problems = []
        t = src.config.get('text_config', src.config)
        m = man['model']
        pairs = [('hidden', t['hidden_size']), ('moe_intermediate', t['moe_intermediate_size']),
                 ('experts', t['num_experts']), ('layers', t['num_hidden_layers']), ('vocab', t['vocab_size']),
                 ('split_ngram_parts', t['split_ngram_parts'])]
        problems += [f'model.{k}={m[k]} but config says {v}' for k, v in pairs if m[k] != v]
        H, I, E, L = t['hidden_size'], t['moe_intermediate_size'], t['num_experts'], t['num_hidden_layers']
        planes, blob, stride = expert_offsets(H, I)
        mex = man['experts']
        if mex['geometry']['blob_bytes'] != blob or mex['geometry']['stride'] != stride or stride % PAGE:
            problems.append(f'expert blob/stride {mex["geometry"]["blob_bytes"]}/{mex["geometry"]["stride"]} != '
                            f'derived {blob}/{stride}')
        for (tn, p), (off, n) in planes.items():
            if mex['geometry']['tensors'][tn]['planes'][p] != [off, n]:
                problems.append(f'expert plane {tn}.{p} at {mex["geometry"]["tensors"][tn]["planes"][p]} != derived {[off, n]}')
        if mex['experts_per_file'] != E or mex['first_offset'] != PAGE:
            problems.append('expert file shape differs from config')
        layers = sorted(f['layer'] for f in mex['files'] if not f['mtp'])
        if layers != list(range(L)):
            problems.append(f'expert files cover layers {layers[:3]}..{layers[-3:]}, expected 0..{L - 1}')
        for f in mex['files']:
            if f['bytes'] != PAGE + E * stride:
                problems.append(f'{f["file"]}: {f["bytes"]} bytes, expected {PAGE + E * stride}')
            if len(f['blob_crc32']) != E:
                problems.append(f'{f["file"]}: {len(f["blob_crc32"])} blob crcs for {E} experts')
            hdr = man['files'][f['file']].get('_hdr', {}).get('meta') or {}
            if hdr and (hdr.get('stride') != stride or hdr.get('layer') != f['layer'] or hdr.get('experts') != E):
                problems.append(f'{f["file"]}: header metadata disagrees with manifest')
        self.rep.expect('geometry vs config', problems,
                        f'experts {E}x{L} layers, blob {blob} B, stride {stride} B ({stride // PAGE} pages)')
        return stride

    def check_resident_layout(self, man, src: Source):
        problems = []
        classes = man['quant']['classes']
        unknown = set(classes) - KNOWN_CLASSES
        if unknown:
            problems.append(f'unknown quantization classes {sorted(unknown)}')
        res = man['resident']
        size = man['files'][res['file']]['bytes']
        spans = []
        for e in res['tensors']:
            name = e['name']
            _, dtype, shape, _, nbytes = src.tensors[name]
            if e['dtype'] != dtype or tuple(e['shape']) != shape:
                problems.append(f'{name}: dtype/shape differ from source')
                continue
            cls = plan_class(name)
            want_bits = classes.get(cls, 16) if cls else 16
            if e['class'] != (cls or 'verbatim'):
                problems.append(f'{name}: class {e["class"]} != {cls or "verbatim"}')
            if want_bits == 16:
                if e['storage'] != 'raw' or e['planes']['data'][1] != nbytes:
                    problems.append(f'{name}: should be stored verbatim ({nbytes} bytes)')
                    continue
                planes = [('data', e['planes']['data'])]
            else:
                rows, k = shape
                want = {'q': rows * k * want_bits // 8, 'scale': rows * (k // G) * 2, 'bias': rows * (k // G) * 2}
                if e['storage'] != 'affine' or e.get('bits') != want_bits or len(shape) != 2 or k % G:
                    problems.append(f'{name}: should be affine {want_bits}-bit, manifest says '
                                    f'{e["storage"]}/{e.get("bits")}')
                    continue
                planes = [(p, e['planes'][p]) for p in ('q', 'scale', 'bias')]
                for p, (off, n) in planes:
                    if n != want[p]:
                        problems.append(f'{name}.{p}: {n} bytes, expected {want[p]}')
            for p, (off, n) in planes:
                align = PAGE if n >= BIG else PLANE
                if off % align or off < PAGE or off + n > size:
                    problems.append(f'{name}.{p}: offset {off} violates alignment {align}/bounds')
                spans.append((off, off + n, f'{name}.{p}'))
        spans.sort()
        for (_, a1, an), (b0, _, bn) in pairwise(spans):
            if b0 < a1:
                problems.append(f'planes overlap: {an} and {bn}')
        self.rep.expect('resident layout', problems, f'{len(res["tensors"])} tensors, planes aligned and disjoint')

    def check_engram_layout(self, man, src: Source):
        problems, warns = [], []
        t = src.config.get('text_config', src.config)
        for tab in man['engram']:
            layer = tab['layer']
            if layer + 1 not in t['ple_layer_ids']:
                problems.append(f'{tab["file"]}: layer {layer} is not in ple_layer_ids')
                continue
            ple_index = t['ple_layer_ids'].index(layer + 1)
            heads = (t['ngram_size'] - 1) * t['heads_per_ngram']
            dim = t['ple_embed_dim'] // heads
            bits = tab['geometry']['bits']
            rb = dim * 2 if bits == 16 else dim * bits // 8 + 2 * (dim // G * 2)
            rpp = EPAGE // rb
            g = tab['geometry']
            if (g['dim'], g['row_bytes'], g['rows_per_page'], g['page_bytes']) != (dim, rb, rpp, EPAGE):
                problems.append(f'{tab["file"]}: row geometry {g} != derived dim={dim} row={rb} rpp={rpp}')
                continue
            sizes, offsets, padded = head_tables(t, ple_index)
            if tab['rows'] != padded:
                problems.append(f'{tab["file"]}: {tab["rows"]} rows, config/primes imply {padded}')
            secs = tab['sections']
            if [s['shard'] for s in secs] != list(range(t['split_ngram_parts'])):
                problems.append(f'{tab["file"]}: shards are not 0..{t["split_ngram_parts"] - 1} in order')
            row, off = 0, PAGE
            for s in secs:
                shape = src.tensors[s['source']][2]
                pages = -(-s['rows'] // rpp)
                if shape != (s['rows'], dim) or s['row_start'] != row or s['pages'] != pages or s['offset'] != off \
                        or s['bytes'] != round_up(pages * EPAGE, PAGE):
                    problems.append(f'{tab["file"]} shard {s["shard"]}: section record inconsistent '
                                    f'(rows {s["rows"]} vs source {shape}, start {s["row_start"]} vs {row})')
                    break
                row += s['rows']
                off += s['bytes']
            if row != tab['rows'] or off != tab['bytes']:
                problems.append(f'{tab["file"]}: sections end at row {row}/byte {off}, expected {tab["rows"]}/{tab["bytes"]}')
            base = f'model.language_model.layers.{layer}.ple.ple_embedding.'
            got = {k: np.frombuffer(src.raw(base + k), dtype=np.int64).tolist()
                   for k in ('ngram_heads_vocab_sizes', 'ngram_heads_offsets', 'layer_multipliers')}
            if got['ngram_heads_vocab_sizes'] != tab['head_vocab_sizes'] or got['ngram_heads_offsets'] != tab['head_offsets'] \
                    or got['layer_multipliers'] != tab['layer_multipliers']:
                problems.append(f'{tab["file"]}: head tables in manifest differ from the checkpoint buffers')
            run = 0
            for sz, o in zip(got['ngram_heads_vocab_sizes'], got['ngram_heads_offsets']):
                if o != run or sz < 1:
                    problems.append(f'{tab["file"]}: head offsets are not cumulative')
                    break
                run += sz
            if run > tab['rows'] or tab['rows'] - run >= t['make_ngram_vocab_size_divisible_by']:
                problems.append(f'{tab["file"]}: head rows {run} vs table rows {tab["rows"]}')
            if (got['ngram_heads_vocab_sizes'], got['ngram_heads_offsets']) != (sizes, offsets):
                warns.append('checkpoint head sizes differ from the reference prime sequence')
                if tab['heads_match_reference_primes']:
                    problems.append('manifest claims reference-prime agreement that does not hold')
            elif not tab['heads_match_reference_primes']:
                problems.append('manifest denies reference-prime agreement that holds')
            if got['layer_multipliers'] != multipliers(t, ple_index):
                warns.append('checkpoint layer_multipliers differ from the reference splitmix derivation')
        self.rep.expect('engram layout', problems,
                        ', '.join(f'{tab["rows"]} rows / {len(tab["sections"])} shards / {tab["geometry"]["row_bytes"]} B rows'
                                  for tab in man['engram']))
        for w in warns:
            self.rep.warn('engram reference', w)

    # ---- checksums ---------------------------------------------------------------------------
    def check_checksums(self, man, stride: int):
        level = self.a.checksums
        if level == 'none':
            self.rep.add('checksums', 'skip', 'disabled (--checksums none); only headers and sampled data checked')
            return
        sha = level == 'sha256'
        jobs, problems = [], []
        res = man['resident']
        rpath = os.path.join(self.out, res['file'])
        jobs.append(('resident', lambda: (
            {e['name']: digest(rpath, [tuple(e['planes'][p]) for p in (('data',) if e['storage'] == 'raw' else ('q', 'scale', 'bias'))], False)[0]
             for e in res['tensors']},
            digest(rpath, [(0, os.path.getsize(rpath))], True)[1] if sha else None)))
        for f in man['experts']['files']:
            p = os.path.join(self.out, f['file'])
            jobs.append((f['file'], lambda p=p: (
                [digest(p, [(PAGE + e * stride, stride)], False)[0] for e in range(man['experts']['experts_per_file'])],
                digest(p, [(0, os.path.getsize(p))], True)[1] if sha else None)))
        for tab in man['engram']:
            p = os.path.join(self.out, tab['file'])
            for s in tab['sections']:
                jobs.append((f'{tab["file"]}#{s["shard"]}', lambda p=p, s=s: digest(p, [(s['offset'], s['bytes'])], sha)))
        t0 = time.time()
        with ThreadPoolExecutor(self.a.jobs) as ex:
            futs = [(label, ex.submit(fn)) for label, fn in jobs]
            results = {label: fut.result() for label, fut in futs}
        crc, whole = results['resident']
        for e in res['tensors']:
            if crc[e['name']] != e['crc32']:
                problems.append(f'resident tensor {e["name"]}: crc32 mismatch')
        if sha and whole != res['sha256']:
            problems.append('resident.bin: sha256 mismatch')
        for f in man['experts']['files']:
            crcs, whole = results[f['file']]
            bad = [i for i, (a, b) in enumerate(zip(crcs, f['blob_crc32'])) if a != b]
            if bad:
                problems.append(f'{f["file"]}: crc mismatch in experts {bad[:8]}')
            if sha and whole != f['sha256']:
                problems.append(f'{f["file"]}: sha256 mismatch')
        for tab in man['engram']:
            for s in tab['sections']:
                c, h = results[f'{tab["file"]}#{s["shard"]}']
                if c != s['crc32'] or (sha and h != s['sha256']):
                    problems.append(f'{tab["file"]} shard {s["shard"]}: checksum mismatch')
        self.rep.expect(f'checksums ({level})', problems,
                        f'{len(jobs)} units in {time.time() - t0:.0f}s: per-expert/tensor/section '
                        + ('crc32 + sha256' if sha else 'crc32'))

    # ---- sampled decode against the source -----------------------------------------------------
    def check_experts(self, man, src: Source, stride: int):
        t = src.config.get('text_config', src.config)
        H, I, E = t['hidden_size'], t['moe_intermediate_size'], t['num_experts']
        planes, _, _ = expert_offsets(H, I)
        covered = sorted((off, off + n) for off, n in planes.values())
        gaps = [(a1, b0) for (_, a1), (b0, _) in pairwise(covered) if b0 > a1] + [(covered[-1][1], stride)]
        count = E if self.a.experts_per_layer == 'all' else min(E, int(self.a.experts_per_layer))
        problems, checked = [], 0
        for f in man['experts']['files']:
            data = self.mapped(f['file']).u8
            if count >= E:
                chosen = list(range(E))
            else:
                picks = set([0, E - 1][:count])
                while len(picks) < count:
                    picks.add(self.rng.randrange(E))
                chosen = sorted(picks)
            gu_name, dn_name = f['source']['gate_up'], f['source']['down']
            for e in chosen:
                base = PAGE + e * stride
                blk = data[base:base + stride]
                if any(blk[lo:hi].any() for lo, hi in gaps):
                    problems.append(f'{f["file"]} expert {e}: nonzero alignment padding')
                for tn, src_name, rows, k in (('gate_up', gu_name, 2 * I, H), ('down', dn_name, H, I)):
                    (qo, qn), (so, sn), (bo, bn) = planes[(tn, 'q')], planes[(tn, 'scale')], planes[(tn, 'bias')]
                    q = unpack_codes(blk[qo:qo + qn].reshape(rows, k // 2), 4, k)
                    s16 = blk[so:so + sn].view(np.float16).reshape(rows, k // G)
                    b16 = blk[bo:bo + bn].view(np.float16).reshape(rows, k // G)
                    x = src.rows(src_name, e * rows, (e + 1) * rows)
                    if tn == 'gate_up':   # stored order is interleaved: row 2i = gate_i, 2i+1 = up_i
                        x = np.stack([x[:I], x[I:]], axis=1).reshape(2 * I, k)
                    self.acc.add(f'experts.{tn}', compare_block(x, q, s16, b16, 4))
                checked += 1
        self.rep.expect('experts decode vs source', problems + self.acc.problems(),
                        f'{checked} expert blobs decoded; gate/up interleave, padding and Q4 bounds hold')

    def sample_rows(self, rows: int) -> np.ndarray:
        want = self.a.rows_per_tensor
        if want == 'all' or int(want) >= rows:
            return np.arange(rows)
        picks = {0, rows - 1}
        while len(picks) < int(want):
            picks.add(self.rng.randrange(rows))
        return np.array(sorted(picks))

    def check_resident(self, man, src: Source):
        problems, raw_n, aff_n = [], 0, 0
        data = self.mapped(man['resident']['file']).u8
        for e in man['resident']['tensors']:
            name = e['name']
            if e['storage'] == 'raw':
                off, n = e['planes']['data']
                if not np.array_equal(data[off:off + n], src.raw(name)):
                    problems.append(f'{name}: verbatim bytes differ from source')
                raw_n += 1
                continue
            rows, k = e['shape']
            bits = e['bits']
            qrow, grow = k * bits // 8, k // G
            qm = data[e['planes']['q'][0]:][:rows * qrow].reshape(rows, qrow)
            sm = data[e['planes']['scale'][0]:][:rows * grow * 2].view(np.float16).reshape(rows, grow)
            bm = data[e['planes']['bias'][0]:][:rows * grow * 2].view(np.float16).reshape(rows, grow)
            all_rows = self.a.rows_per_tensor == 'all'
            step = max(1, (1 << 20) // k)
            chunks = [np.arange(lo, min(rows, lo + step)) for lo in range(0, rows, step)] if all_rows \
                else [self.sample_rows(rows)]
            for idx in chunks:
                sel = slice(int(idx[0]), int(idx[-1]) + 1) if all_rows else idx
                self.acc.add(f'resident.{e["class"]}.q{bits}',
                             compare_block(src.f32(name, sel), unpack_codes(qm[sel], bits, k), sm[sel], bm[sel], bits))
            aff_n += 1
        self.rep.expect('resident decode vs source', problems + [p for p in self.acc.problems() if p.startswith('resident')],
                        f'{raw_n} verbatim tensors byte-exact, {aff_n} affine tensors sampled')

    def check_engram(self, man, src: Source):
        problems = []
        n_checked = 0
        for tab in man['engram']:
            geo, secs = tab['geometry'], tab['sections']
            dim, bits, rb, rpp = geo['dim'], geo['bits'], geo['row_bytes'], geo['rows_per_page']
            starts = [s['row_start'] for s in secs]
            used = tab['head_rows_used']
            rows = {0, tab['rows'] - 1}
            for s in secs:
                rows |= {s['row_start'], s['row_start'] + s['rows'] - 1, s['row_start'] + min(s['rows'] - 1, rpp - 1),
                         s['row_start'] + s['rows'] - 1 - ((s['rows'] - 1) % rpp)}
            for o, sz in zip(tab['head_offsets'], tab['head_vocab_sizes']):
                rows |= {o, o + sz - 1}
            rows |= {used - 1, min(used, tab['rows'] - 1)}
            rows = {r for r in rows if 0 <= r < tab['rows']}
            want = min(self.a.engram_rows, tab['rows'])
            if want >= tab['rows']:
                rows = set(range(tab['rows']))
            while len(rows) < want:
                rows.add(self.rng.randrange(tab['rows']))
            rows = sorted(r for r in rows if 0 <= r < tab['rows'])
            data = self.mapped(tab['file']).u8
            by_shard = {}
            for r in rows:
                by_shard.setdefault(bisect.bisect_right(starts, r) - 1, []).append(r)
            for sh, rlist in by_shard.items():
                s = secs[sh]
                local = np.array(rlist) - s['row_start']
                page, slot = local // rpp, local % rpp
                base = s['offset'] + page * EPAGE + slot * rb
                rec = np.stack([data[b:b + rb] for b in base])
                for pg in sorted(set(page.tolist())):   # pad area and unused tail slots must be zero
                    pbase = s['offset'] + pg * EPAGE
                    pad = data[pbase + rpp * rb:pbase + EPAGE]
                    if pad.any():
                        problems.append(f'{tab["file"]} shard {sh} page {pg}: nonzero padding')
                    if pg == s['pages'] - 1:
                        used_in_last = s['rows'] - pg * rpp
                        if data[pbase + used_in_last * rb:pbase + rpp * rb].any():
                            problems.append(f'{tab["file"]} shard {sh}: nonzero unused rows in the last page')
                x = np.stack([src.rows(s['source'], int(r), int(r) + 1)[0] for r in local])
                if bits == 16:
                    if not np.array_equal(rec.view(np.uint16), np.stack([src.raw(s['source'], int(r) * dim * 2, (int(r) + 1) * dim * 2).view(np.uint16) for r in local])):
                        problems.append(f'{tab["file"]} shard {sh}: raw rows differ from source')
                else:
                    qn, sn = geo['q_bytes'], geo['scale_bytes']
                    q = unpack_codes(rec[:, :qn], bits, dim)
                    s16 = np.ascontiguousarray(rec[:, qn:qn + sn]).view(np.float16)
                    b16 = np.ascontiguousarray(rec[:, qn + sn:qn + 2 * sn]).view(np.float16)
                    self.acc.add(f'engram.q{bits}', compare_block(x, q, s16, b16, bits))
            n_checked += len(rows)
        self.rep.expect('engram rows decode vs source', problems + [p for p in self.acc.problems() if p.startswith('engram')],
                        f'{n_checked} rows (shard edges, head edges, padding boundary, random) decoded; page padding zero')

    def close(self):
        for m in self.maps.values():
            m.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--source', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--report', help='write a JSON report here')
    ap.add_argument('--checksums', choices=('none', 'crc', 'sha256'), default='crc')
    ap.add_argument('--experts-per-layer', default='3', help='sampled experts per layer, or "all"')
    ap.add_argument('--rows-per-tensor', default='24', help='sampled rows per resident matrix, or "all"')
    ap.add_argument('--engram-rows', type=int, default=2048, help='minimum sampled Engram rows per table')
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--jobs', type=int, default=4)
    args = ap.parse_args(argv)
    t0 = time.time()
    rep = Report()
    v = Verifier(args, rep)
    src = None
    man = None
    try:
        man = v.load_manifest()
        if man:
            try:
                src = Source(args.source)
            except (OSError, ValueError, KeyError) as e:
                rep.fail('source', f'cannot open --source: {e}')
        if man and src:
            stage(rep, 'identity')(v.check_identity, man, src)
            files_ok = stage(rep, 'files')(v.check_files, man)
            if src.problems:
                rep.warn('source', 'source incomplete; data checks skipped')
            elif files_ok:
                stage(rep, 'partition')(v.check_partition, man, src)
                stride = stage(rep, 'geometry')(v.check_geometry, man, src)
                stage(rep, 'resident layout')(v.check_resident_layout, man, src)
                stage(rep, 'engram layout')(v.check_engram_layout, man, src)
                if stride:
                    stage(rep, 'checksums')(v.check_checksums, man, stride)
                    stage(rep, 'experts')(v.check_experts, man, src, stride)
                stage(rep, 'resident')(v.check_resident, man, src)
                stage(rep, 'engram')(v.check_engram, man, src)
            else:
                rep.warn('data', 'file-level failures; sampled decode skipped')
    finally:
        v.close()
        if src:
            src.close()
    ok = rep.passed and man is not None
    report = {'verifier': 'm1moe-pack verify.py', 'format_version': 1, 'ok': ok, 'pack_id': (man or {}).get('pack_id'),
              'source': os.path.abspath(args.source), 'out': os.path.abspath(args.out),
              'options': {k: getattr(args, k) for k in ('checksums', 'experts_per_layer', 'rows_per_tensor', 'engram_rows', 'seed')},
              'checks': rep.checks, 'quantization': v.acc.summary(),
              'plan_provisional': (man or {}).get('quant', {}).get('plan_provisional'),
              'elapsed_s': round(time.time() - t0, 1)}
    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        tmp = args.report + '.tmp'
        with open(tmp, 'w') as fh:
            json.dump(report, fh, indent=1)
            fh.write('\n')
        os.replace(tmp, args.report)
    print(f'verify: {"OK" if ok else "FAILED"} ({sum(c["status"] == "pass" for c in rep.checks)} passed, '
          f'{sum(c["status"] == "fail" for c in rep.checks)} failed, {sum(c["status"] == "warn" for c in rep.checks)} warnings,'
          f' {report["elapsed_s"]}s)', flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
