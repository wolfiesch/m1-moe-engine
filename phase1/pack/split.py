#!/usr/bin/env python3
"""Derive the bit-plane split sidecar (SPLIT.md) from an immutable m1moe-pack base pack, and verify it.

    split.py convert --pack <base pack dir> --out <new dir> [--layers all|0,1,..] [--with-mtp]
                     [--experts 3,7,..] [--jobs N] [--min-free-gib G]
                     [--scale-format f16|u8_superscale] [--lo-bits 2|1] [--gate-up-fit DIR [--fit-layers K]]
    split.py verify  --pack <base pack dir> --split <split dir> [--experts-per-layer N|all]
                     [--seed S] [--base-sha256] [--gate-up-fit DIR] [--report report.json]

The base pack is only ever read (bounded `pread`s of one expert blob at a time); a split is a
separate directory holding one hi2 + affine metadata file and one refinement file per layer.
The default v1 stores exact lo2 and F16 metadata. Opt-in v2 stores lossy lo1 and row-scaled
8-bit metadata. Opt-in v3 replaces gate_up with a fitted 3-bit code and keeps v1 down. Opt-in v4
holds v3 records in the main layers below --fit-layers and v1 records in the others.
All versions are deterministic and bound to the source base pack.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
DEFAULT_VERSION, V2, VERSION, HYBRID = 1, 2, 3, 4
F16, U8_SUPERSCALE = 'f16', 'u8_superscale'
PROFILES = {DEFAULT_VERSION: (F16, 2), V2: (U8_SUPERSCALE, 1), VERSION: (F16, 1)}
WIRE_VERSIONS = (*PROFILES, HYBRID)   # v4 has no profile of its own: each layer holds v3 or v1 records
FIT_FORMAT, FIT_KIND, FIT_BITS = 'm1-subq4-store-v1', 'affine', 3
FIT_PLANES = ('q', 's', 'b')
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

V2_BIT_ORDER = ('q4 code c (even element = low nibble, as the base pack); hi2 = c >> 2, lo1 = (c >> 1) & 1; '
                'each plane packed LSB first in element order (four hi2 or eight lo1 elements per byte)')
V2_DECODE_RULES = {
    'refined': 'w = (4 * hi2 + 2 * lo1 + 0.5) * scale + bias   (fp32; midpoint of the 2-code bin)',
    'hi_only': DECODE_RULES['hi_only'],
}
V3_BIT_ORDER = ('gate_up fitted code c3: hi2 = c3 >> 1, lo1 = c3 & 1; down uses base q4: hi2 = c >> 2, '
                'lo2 = c & 3; planes packed LSB first in element order (four 2-bit or eight 1-bit elements per byte)')
V3_DECODE_RULES = {
    'refined': 'gate_up: w = (4 * hi2 + 2 * lo1 + 0.5) * scale + bias   (fp32)',
    'exact': 'down: ' + DECODE_RULES['exact'],
    'hi_only': DECODE_RULES['hi_only'],
}
V4_BIT_ORDER = f'main layers below fit_layers: {V3_BIT_ORDER}; other layers: {BIT_ORDER}'
V4_DECODE_RULES = {
    'refined': 'gate_up of main layers below fit_layers: w = (4 * hi2 + 2 * lo1 + 0.5) * scale + bias   (fp32)',
    'exact': 'down, and gate_up of the other layers: ' + DECODE_RULES['exact'],
    'hi_only': DECODE_RULES['hi_only'],
}


def _profile(version: int) -> tuple[str, int]:
    if type(version) is not int or version not in PROFILES:
        raise PackError(f'unsupported split format version: {version!r}')
    return PROFILES[version]


def _planes(version: int) -> dict:
    bit_order, decode = {
        DEFAULT_VERSION: (BIT_ORDER, DECODE_RULES),
        V2: (V2_BIT_ORDER, V2_DECODE_RULES),
        VERSION: (V3_BIT_ORDER, V3_DECODE_RULES),
        HYBRID: (V4_BIT_ORDER, V4_DECODE_RULES),
    }[version]
    return {'bits': 2, 'bit_order': bit_order, 'decode': decode}


def _head_version(version):
    """The uniform wire version of a split's only record kind, or of the fitted layers of a v4 split."""
    return VERSION if type(version) is int and version == HYBRID else version


def layer_geometry(layer: int, geom: dict, tail: dict | None, fit_layers: int | None) -> dict:
    """Geometry of one main layer's records: v4 keeps v1 records (`tail`) at and past `fit_layers`."""
    return tail if fit_layers and layer >= fit_layers else geom

# ---------------------------------------------------------------- bit-plane codec

def _luts():
    """65536-entry tables over a little-endian pair of base q bytes (= four elements)."""
    w = np.arange(65536, dtype=np.uint32)
    code = [((w >> (4 * i)) & 15) for i in range(4)]
    lo = sum((code[i] & 3) << (2 * i) for i in range(4)).astype(np.uint8)
    hi = sum((code[i] >> 2) << (2 * i) for i in range(4)).astype(np.uint8)
    lo1 = sum(((code[i] >> 1) & 1) << i for i in range(4)).astype(np.uint8)
    pair = np.arange(65536, dtype=np.uint32)         # index = hi_byte << 8 | lo_byte
    h, lo_b = pair >> 8, pair & 255
    merged = sum((((lo_b >> (2 * i)) & 3) | (((h >> (2 * i)) & 3) << 2)) << (4 * i) for i in range(4))
    return lo, hi, lo1, merged.astype('<u2')

LO_LUT, HI_LUT, LO1_LUT, MERGE_LUT = _luts()

def split_geometry(hidden: int, inter: int, experts: int, *, version: int = DEFAULT_VERSION) -> dict:
    """Derive the hi record and lo blob layout of one expert for the wire version."""
    scale_format, lo_bits = _profile(version)
    if any(type(n) is not int or n <= 0 for n in (hidden, inter, experts)):
        raise PackError('hidden, inter and experts must be positive integers')
    base = fmt.expert_geometry(hidden, inter)
    tensors, hi_off, lo_off = {}, 0, 0
    for name, rows, cols in (('gate_up', 2 * inter, hidden), ('down', hidden, inter)):
        if cols % GROUP or cols % 4:
            raise PackError(f'{name}: {cols} columns is not a multiple of {GROUP}')
        plane = rows * cols // 4
        groups = rows * (cols // GROUP)
        entry = {'rows': rows, 'cols': cols}
        sb = groups * (2 if scale_format == F16 else 1)
        ranges = [('hi', plane), ('scale', sb), ('bias', sb)]
        if scale_format == U8_SUPERSCALE:
            ranges += [('scale_max', rows * 2), ('bias_max', rows * 2)]
        for key, nbytes in ranges:
            hi_off = round_up(hi_off, PLANE_ALIGN)
            entry[key] = [hi_off, nbytes]
            hi_off += nbytes
        lo_bytes = rows * cols * (2 if version == VERSION and name == 'down' else lo_bits) // 8
        entry['lo'] = [lo_off, lo_bytes]
        lo_off += lo_bytes
        tensors[name] = entry
    hi_record, lo_blob = round_up(hi_off, PLANE_ALIGN), lo_off
    expert_align = PLANE_ALIGN if version == V2 and experts * hi_record % PAGE == 0 else PAGE
    hi_stride, lo_stride = round_up(hi_record, expert_align), round_up(lo_blob, PAGE)
    geom = {
        'plane_bits': 2, 'group': GROUP, 'hidden': hidden, 'inter': inter, 'experts': experts,
        'hi': {'first': PAGE, 'record_bytes': hi_record, 'stride': hi_stride, 'file_bytes': PAGE + experts * hi_stride},
        'lo': {'first': PAGE, 'blob_bytes': lo_blob, 'stride': lo_stride, 'file_bytes': PAGE + experts * lo_stride},
        'tensors': tensors,
        'base': {'stride': base['stride'], 'blob_bytes': base['blob_bytes'],
                 'tensors': {n: {p: v for p, v in t['planes'].items()} for n, t in base['tensors'].items()}},
    }
    if version != DEFAULT_VERSION:
        geom.update(hi_bits=2, lo_bits=lo_bits, scale_format=scale_format, expert_align=expert_align)
    if version == VERSION:
        geom['down_lo_bits'] = 2
    return geom


def _compact_affine(source, rows: int, signed: bool, label: str) -> tuple[np.ndarray, np.ndarray]:
    """F16 groups -> unsigned/signed byte groups plus positive F16 row maxima."""
    groups = np.frombuffer(source, dtype='<f2').reshape(rows, -1)
    if not np.isfinite(groups).all():
        raise PackError(f'{label}: non-finite F16 metadata')
    if not signed and np.any(groups < 0):
        raise PackError(f'{label}: negative F16 scale')
    maxima = np.abs(groups).max(axis=1)  # also canonicalizes an all-negative-zero row
    divisor = maxima[:, None]
    limit = 127 if signed else 255
    # F64 preserves round-to-nearest-even for the ratios of binary16 inputs.
    codes = groups.astype(np.float64) * limit
    np.divide(codes, divisor, out=codes, where=divisor != 0)
    np.rint(codes, out=codes)
    np.clip(codes, -limit if signed else 0, limit, out=codes)
    return codes.astype(np.int8 if signed else np.uint8).ravel().view(np.uint8), maxima.astype('<f2', copy=False).view(np.uint8)


def _write_fit_gate_up(hi, lo, t, fit) -> None:
    q, s, b = fit
    if np.any(q & 0x88):
        raise PackError('gate_up fit contains a code above 7')
    if not np.isfinite(s).all() or not np.isfinite(b).all():
        raise PackError('gate_up fit contains non-finite F16 metadata')

    def write_interleaved(buf, plane, values):
        off, size = t[plane]
        rows = buf[off:off + size].view(values.dtype).reshape(values.shape)
        half = len(rows) // 2
        rows[0::2], rows[1::2] = values[:half], values[half:]

    # Doubling each nibble maps the fitted code to the inputs of the existing hi2 and lo1 tables.
    words = np.ascontiguousarray(q).view('<u2') << 1
    write_interleaved(hi, 'hi', HI_LUT[words])
    nibbles = LO1_LUT[words]
    write_interleaved(lo, 'lo', nibbles[:, ::2] | (nibbles[:, 1::2] << 4))

    # Binary64 represents both operations on binary16 inputs exactly before the single F16 cast.
    scale = s.astype(np.float64) * 0.5
    with np.errstate(over='ignore'):
        bias16 = (b - scale * 0.5).astype('<f2')
    if not np.isfinite(bias16).all():
        raise PackError('gate_up fit produces non-finite F16 bias')
    write_interleaved(hi, 'scale', scale.astype('<f2'))
    write_interleaved(hi, 'bias', bias16)


def split_blob(blob, geom: dict, *, gate_up_fit=None) -> tuple[bytes, bytes]:
    """One base expert blob and optional fitted gate_up planes -> (hi record, lo refinement blob)."""
    buf = np.frombuffer(blob, dtype=np.uint8)
    compact = geom.get('scale_format', F16) == U8_SUPERSCALE
    fitted = geom.get('down_lo_bits') == 2
    if fitted != (gate_up_fit is not None):
        raise PackError('a fitted gate_up payload is required for v3 and not allowed for v1 or v2')
    if buf.size < geom['base']['blob_bytes']:
        raise PackError(f'expert blob is {buf.size} bytes, expected at least {geom["base"]["blob_bytes"]}')
    hi = np.zeros(geom['hi']['record_bytes'], dtype=np.uint8)
    lo = np.zeros(geom['lo']['blob_bytes'], dtype=np.uint8)
    for name, t in geom['tensors'].items():
        if fitted and name == 'gate_up':
            _write_fit_gate_up(hi, lo, t, gate_up_fit)
            continue
        qoff, qn = geom['base']['tensors'][name]['q']
        words = buf[qoff:qoff + qn].view('<u2')
        ho, hn = t['hi']
        hi[ho:ho + hn] = HI_LUT[words]
        lo_o, ln = t['lo']
        if compact:
            nibbles = LO1_LUT[words]
            lo[lo_o:lo_o + ln] = nibbles[::2] | (nibbles[1::2] << 4)
        else:
            lo[lo_o:lo_o + ln] = LO_LUT[words]
        for plane in ('scale', 'bias'):
            so, sn = geom['base']['tensors'][name][plane]
            do, dn = t[plane]
            source = buf[so:so + sn]
            if compact:
                codes, maxima = _compact_affine(source, t['rows'], plane == 'bias', f'{name}.{plane}')
                hi[do:do + dn] = codes
                mo, mn = t[f'{plane}_max']
                hi[mo:mo + mn] = maxima
            else:
                hi[do:do + dn] = source
    return hi.tobytes(), lo.tobytes()


def merge_blob(hi_record, lo_blob, geom: dict) -> bytes:
    """Rebuild the exact base blob (padding zero); only supported by lossless v1."""
    if geom.get('lo_bits', 2) != 2:
        version = VERSION if geom.get('down_lo_bits') else V2
        raise PackError(f'cannot rebuild an exact base blob from the lossy v{version} split')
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

def make_header(kind: int, split_id: str, file_size: int, meta: dict, *, version: int = DEFAULT_VERSION) -> bytes:
    if type(version) is not int or version not in WIRE_VERSIONS:
        raise PackError(f'unsupported split format version: {version!r}')
    blob = canonical(meta)
    if fmt.PREFIX.size + len(blob) > PAGE - 4:
        raise PackError('header metadata does not fit in the header page')
    page = bytearray(PAGE)
    fmt.PREFIX.pack_into(page, 0, MAGIC, version, kind, bytes.fromhex(split_id), file_size, PAGE, len(blob), 0)
    page[fmt.PREFIX.size:fmt.PREFIX.size + len(blob)] = blob
    struct.pack_into('<I', page, PAGE - 4, zlib.crc32(page[:PAGE - 4]))
    return bytes(page)


def parse_header(page: bytes, magic: bytes, kind: int, *, version: int = DEFAULT_VERSION) -> tuple[dict, str, int]:
    """-> (metadata, id hex, declared file size); raises PackError on any inconsistency."""
    if len(page) != PAGE:
        raise PackError('short header page')
    if zlib.crc32(page[:PAGE - 4]) != struct.unpack_from('<I', page, PAGE - 4)[0]:
        raise PackError('header CRC mismatch')
    mg, wire_version, k, ident, size, hbytes, mlen, reserved = fmt.PREFIX.unpack_from(page, 0)
    if mg != magic or wire_version != version or k != kind or hbytes != PAGE or reserved:
        raise PackError('header magic/version/kind mismatch')
    if not 0 < mlen <= PAGE - 4 - fmt.PREFIX.size or any(page[fmt.PREFIX.size + mlen:PAGE - 4]):
        raise PackError('header metadata length or zero fill invalid')
    meta = _load_json(page[fmt.PREFIX.size:fmt.PREFIX.size + mlen])
    if not isinstance(meta, dict):
        raise PackError('header metadata must be a JSON object')
    return meta, ident.hex(), size


def _load_json(raw: bytes):
    def reject(token):
        raise PackError(f'non-finite JSON value {token}')

    def finite_float(token):
        value = float(token)
        if not math.isfinite(value):
            reject(token)
        return value

    return json.loads(raw, parse_constant=reject, parse_float=finite_float)


# ---------------------------------------------------------------- the immutable base pack


class Base:
    """A validated view of a complete base pack: identity, geometry and per-expert checksums."""

    def __init__(self, pack_dir):
        self.dir = Path(pack_dir)
        raw = (self.dir / 'manifest.json').read_bytes()
        m = _load_json(raw)
        if m.get('format') != fmt.FORMAT or m.get('format_version') != 1 or m.get('complete') is not True:
            raise PackError('base is not a complete m1moe-pack v1 (manifest format/version/complete)')
        self.pack_id = m['pack_id']
        if not isinstance(self.pack_id, str) or len(self.pack_id) != 32 or bytes.fromhex(self.pack_id).hex() != self.pack_id:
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

def plan_split(base: Base, layers=None, experts=None, mtp=None, *, version: int = DEFAULT_VERSION,
               gate_up_fit=None, fit_layers=None) -> dict:
    """Which files and experts a split will hold, its honest scope and identity."""
    fitted = version in (VERSION, HYBRID)
    if layers is None:
        main = list(range(base.main_layers))
        mtp = base.with_mtp if mtp is None else mtp
    else:
        main = sorted(set(layers))
        mtp = bool(mtp)
    if fitted and mtp:
        raise PackError('--gate-up-fit does not support MTP coverage; select main layers explicitly')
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
    scope, inventory = _scope_inventory(base, entries)
    geom = base.geom if type(version) is int and version == DEFAULT_VERSION else split_geometry(
        base.hidden, base.inter, base.experts, version=_head_version(version))
    plan = {'entries': entries, 'scope': scope, 'geometry': geom, 'version': version, 'inventory': inventory}
    fit_binding = tail = None
    if version == HYBRID:
        if type(fit_layers) is not int or not 0 < fit_layers < base.main_layers:
            raise PackError(f'--fit-layers must lie in 1..{base.main_layers - 1}; omit it to fit every layer (v3)')
        tail = base.geom
        plan.update(fit_layers=fit_layers, tail_geometry=tail)
    elif fit_layers is not None:
        raise PackError('--fit-layers requires --gate-up-fit')
    if fitted:
        if gate_up_fit is None:
            raise PackError('v3 and v4 require --gate-up-fit')
        store = FitStore(gate_up_fit, geom, [layer for layer in main if not tail or layer < fit_layers])
        fit_binding, plan['fit_files'] = store.binding()
        plan['gate_up_fit'] = fit_binding
    plan['split_id'] = _split_id(base, version, scope, entries, geom, fit_binding, fit_layers, tail)
    return plan


def _scope_inventory(base: Base, entries: list[dict]) -> tuple[str, dict]:
    present = len(entries[0]['expert_ids'])
    full = all(len(e['expert_ids']) == base.experts for e in entries)
    scope = 'all_layers' if full and len(entries) == len(base.files) else 'layer_subset' if full else 'expert_subset'
    return scope, {
        'base_main_layers': base.main_layers, 'base_with_mtp': base.with_mtp,
        'base_expert_files': len(base.files), 'covered_expert_files': len(entries),
        'covered_main_layers': [e['layer'] for e in entries if not e['mtp']],
        'covered_mtp': any(e['mtp'] for e in entries), 'experts_per_covered_file': present,
        'experts_per_base_file': base.experts, 'complete_inventory': scope == 'all_layers'}


def _split_id(base: Base, version: int, scope: str, entries: list[dict], geom: dict, fit_binding=None,
              fit_layers=None, tail=None) -> str:
    identity = {'format': FORMAT, 'version': version, 'base_pack_id': base.pack_id,
                'base_manifest_sha256': base.manifest_sha256, 'scope': scope, 'bit_order': _planes(version)['bit_order'],
                'layers': [[e['layer'], e['mtp'], e['expert_ids']] for e in entries], 'geometry': geom}
    if version in (VERSION, HYBRID):
        identity['gate_up_fit'] = fit_binding
    if version == HYBRID:
        identity.update(fit_layers=fit_layers, tail_geometry=tail)
    return hashlib.sha256(canonical(identity)).hexdigest()[:32]


def _plan_geometries(plan: dict) -> list[dict]:
    """The record geometry of each planned entry, in entry order."""
    return [layer_geometry(e['layer'], plan['geometry'], plan.get('tail_geometry'), plan.get('fit_layers'))
            for e in plan['entries']]


def planned_bytes(plan: dict) -> int:
    """Conservative disk guard: header pages plus present slot strides, without sparse holes."""
    return sum(2 * PAGE + len(e['expert_ids']) * (g['hi']['stride'] + g['lo']['stride'])
               for e, g in zip(plan['entries'], _plan_geometries(plan)))


# ---------------------------------------------------------------- conversion (one layer per work unit)

def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        while chunk := fh.read(HASH_CHUNK):
            h.update(chunk)
    return h.hexdigest()


class FitStore:
    """The phase2 store's on-disk contract, without a phase2 or torch dependency."""

    def __init__(self, root, geom: dict, layers: list[int]):
        self.root, self.layers = Path(root), layers
        try:
            meta = _load_json((self.root / 'meta.json').read_bytes())
        except (PackError, OSError, ValueError) as exc:
            raise PackError(f'--gate-up-fit {root}: cannot read meta.json: {exc}') from exc
        if not isinstance(meta, dict) or meta.get('format') != FIT_FORMAT:
            raise PackError(f'--gate-up-fit {root}: expected {FIT_FORMAT}')
        if meta.get('kind') != FIT_KIND or type(meta.get('bits')) is not int or meta['bits'] != FIT_BITS:
            raise PackError(f'--gate-up-fit {root}: expected kind affine and bits 3')
        tensors = meta.get('tensors')
        t = tensors.get('gate_up') if isinstance(tensors, dict) else None
        gate_up = geom['tensors']['gate_up']
        if (not isinstance(t, dict) or type(meta.get('experts')) is not int or meta['experts'] != geom['experts']
                or type(t.get('rows')) is not int or t['rows'] != gate_up['rows']
                or type(t.get('k')) is not int or t['k'] != gate_up['cols']):
            raise PackError(f'--gate-up-fit {root}: gate_up shape or expert count differs from the base pack')
        complete = meta.get('layers')
        if not isinstance(complete, list) or any(type(layer) is not int for layer in complete):
            raise PackError(f'--gate-up-fit {root}: meta.json layers must list completed layer indices')
        missing = sorted(set(layers) - set(complete))
        if missing:
            raise PackError(f'--gate-up-fit {root}: missing completed layers {missing}')

    def binding(self) -> tuple[dict, dict]:
        """Bind the complete .npy files. Keep identities to ensure workers map those same files."""
        binding = {'format': FIT_FORMAT, 'kind': FIT_KIND, 'bits': FIT_BITS, 'layers': {}}
        layers = {}
        for layer in self.layers:
            paths = [self.root / f'layer_{layer:02d}.gate_up.{key}.npy' for key in FIT_PLANES]
            try:
                files = [(path, _fit_snapshot(path)) for path in paths]
                binding['layers'][str(layer)] = {key: _file_sha256(path) for key, path in zip(FIT_PLANES, paths)}
                _check_fit_files(files)
            except OSError as exc:
                raise PackError(f'--gate-up-fit layer {layer}: {exc}') from exc
            layers[layer] = files
        return binding, layers


def _fit_snapshot(path: Path) -> tuple:
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _check_fit_files(files) -> None:
    for path, snapshot in files:
        if _fit_snapshot(path) != snapshot:
            raise PackError(f'--gate-up-fit {path}: changed while in use')


def _load_fit_planes(files, geom: dict) -> tuple:
    _check_fit_files(files)
    t = geom['tensors']['gate_up']
    prefix = (geom['experts'], t['rows'])
    planes = []
    for (path, _), width, dtype in zip(files, (t['cols'] // 2, t['cols'] // GROUP, t['cols'] // GROUP),
                                      (np.dtype('u1'), np.dtype('<f2'), np.dtype('<f2'))):
        try:
            plane = np.load(path, mmap_mode='r', allow_pickle=False)
        except (OSError, ValueError, EOFError) as exc:
            raise PackError(f'--gate-up-fit {path}: cannot map plane: {exc}') from exc
        if not isinstance(plane, np.memmap) or plane.shape != (*prefix, width) or plane.dtype != dtype:
            raise PackError(f'--gate-up-fit {path}: expected shape {(*prefix, width)} and dtype {dtype}')
        planes.append(plane)
    _check_fit_files(files)
    return tuple(planes)


def _layer_meta(task: dict, kind: int) -> dict:
    g = task['geometry']
    side = g['hi' if kind == KIND_HI else 'lo']
    hi_keys = ('hi', 'scale', 'bias', 'scale_max', 'bias_max')
    meta = {'layer': task['layer'], 'mtp': task['mtp'], 'slot': task['slot'], 'experts': g['experts'],
            'expert_ids': task['expert_ids'], 'hidden': g['hidden'], 'inter': g['inter'], 'group': GROUP,
            'plane_bits': 2, 'first_offset': side['first'], 'stride': side['stride'],
            'base_pack_id': task['base_pack_id'], 'base_file': task['base_file'],
            'tensors': {n: {k: v for k, v in t.items() if k in ('rows', 'cols') or k in (
                hi_keys if kind == KIND_HI else ('lo',))} for n, t in g['tensors'].items()}}
    nbytes_key = 'record_bytes' if kind == KIND_HI else 'blob_bytes'
    meta[nbytes_key] = side[nbytes_key]
    meta.update({k: g[k] for k in ('hi_bits', 'lo_bits', 'down_lo_bits', 'scale_format', 'expert_align') if k in g})
    return meta


def _write_exact(fd: int, data: bytes, off: int) -> None:
    if os.pwrite(fd, data, off) != len(data):
        raise PackError(f'short write at {off}')


def _convert_layer(task: dict) -> dict:
    """Stream the selected experts of one base layer file into one hi file and one lo file."""
    g, version = task['geometry'], task['version']
    stride, first = g['base']['stride'], PAGE
    crc_base = task['base_crc32']
    fds = {}
    base_fd = -1
    try:
        fit_files = task.get('fit_files')
        fit = _load_fit_planes(fit_files, g) if fit_files is not None else None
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
                try:
                    hi, lo = split_blob(blob, g, gate_up_fit=None if fit is None else tuple(p[e] for p in fit))
                except PackError as exc:
                    raise PackError(f'{task["base_file"]}: expert {e}: {exc}') from exc
                if g.get('lo_bits', 2) == 2 and zlib.crc32(merge_blob(hi, lo, g)) != crc_base[e]:
                    raise PackError(f'{task["base_file"]}: expert {e} does not round-trip byte-exactly')
                _write_exact(fds['hi'], hi, g['hi']['first'] + e * g['hi']['stride'])
                _write_exact(fds['lo'], lo, g['lo']['first'] + e * g['lo']['stride'])
                hi_crc.append(zlib.crc32(hi))
                lo_crc.append(zlib.crc32(lo))
        os.close(base_fd)
        base_fd = -1
        if fit_files is not None:
            _check_fit_files(fit_files)
        for kind, key in ((KIND_HI, 'hi'), (KIND_LO, 'lo')):
            header = make_header(kind, task['split_id'], g[key]['file_bytes'], _layer_meta(task, kind), version=version)
            _write_exact(fds[key], header, 0)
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
    if free - needed < min_free_gib * (1 << 30):
        raise PackError(f'disk guard: {free / 2**30:.1f} GiB free on the output volume, need '
                        f'{needed / 2**30:.2f} GiB plus a {min_free_gib:g} GiB reserve; nothing written')


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def build_split(pack_dir, out_dir, layers=None, experts=None, mtp=None, jobs=1, min_free_gib=50.0,
                log=lambda *_: None, *, scale_format=F16, lo_bits=2, gate_up_fit=None, fit_layers=None) -> dict:
    """Write a split sidecar of `pack_dir` into the new directory `out_dir`; returns its manifest."""
    if sys.byteorder != 'little':
        raise PackError('bit-plane split requires a little-endian host')
    if gate_up_fit is not None:
        if (scale_format, lo_bits) != (F16, 2) or type(lo_bits) is not int:
            raise PackError('--gate-up-fit requires the default --scale-format f16 --lo-bits 2')
        version = VERSION if fit_layers is None else HYBRID
    else:
        version = next((v for v in (DEFAULT_VERSION, V2) if PROFILES[v] == (scale_format, lo_bits)), None)
        if version is None or type(lo_bits) is not int:
            raise PackError('supported split profiles are --scale-format f16 --lo-bits 2 (v1) or '
                            '--scale-format u8_superscale --lo-bits 1 (v2)')
    if type(jobs) is not int or jobs < 1 or not math.isfinite(min_free_gib) or min_free_gib < 0:
        raise PackError('jobs must be positive and min-free-gib must be finite and nonnegative')
    base = Base(pack_dir)
    plan = plan_split(base, layers, experts, mtp, version=version, gate_up_fit=gate_up_fit, fit_layers=fit_layers)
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
    tasks, geoms = [], _plan_geometries(plan)
    for e, g in zip(plan['entries'], geoms):
        tasks.append({
            **e, 'geometry': g, 'version': version, 'split_id': plan['split_id'], 'base_pack_id': base.pack_id,
            'base_path': str(base.path(e['mtp'], e['layer'])), 'base_crc32': base.files[(e['mtp'], e['layer'])]['blob_crc32'],
            **{f'{k}_final': str(out / e[f'{k}_file']) for k in ('hi', 'lo')},
            **{f'{k}_partial': str(out / (e[f'{k}_file'] + '.partial')) for k in ('hi', 'lo')}})
        if g.get('down_lo_bits'):
            tasks[-1]['fit_files'] = plan['fit_files'][e['layer']]
    if jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(_convert_layer, tasks))
    else:
        results = [_convert_layer(t) for t in tasks]
    for r in results:
        log(f'layer {"mtp" if r["mtp"] else ""}{r["layer"]} done')
    layers_doc, files_doc = [], {}
    for e, g, r in zip(plan['entries'], geoms, results):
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
        'format': FORMAT, 'format_version': version, 'complete': True, 'split_id': plan['split_id'],
        'scope': plan['scope'], 'inventory': plan['inventory'],
        'base': {'pack_id': base.pack_id, 'manifest_sha256': base.manifest_sha256, 'manifest_crc32': base.manifest_crc32,
                 'manifest_bytes': base.manifest_bytes, 'with_mtp': base.with_mtp, 'main_layers': base.main_layers,
                 'experts_per_file': base.experts},
        'model': {'hidden': base.hidden, 'moe_intermediate': base.inter, 'experts': base.experts},
        'alignment': {'page': PAGE, 'plane': PLANE_ALIGN},
        'planes': _planes(version),
        'geometry': plan['geometry'], 'files': files_doc, 'layers': layers_doc,
        'build': {'created': datetime.now(UTC).isoformat(timespec='seconds'), 'jobs': jobs,
                  'python': sys.version.split()[0], 'numpy': np.__version__, 'seconds': round(time.time() - t0, 2)},
    }
    manifest.update({k: plan[k] for k in ('gate_up_fit', 'fit_layers', 'tail_geometry') if k in plan})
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

def _ref_v2_payload(hi: bytes, lo: bytes, base_blob: bytes, geom: dict) -> None:
    """Validate wire values directly against the base, without the encoder's LUTs or rounding."""
    for name, t in geom['tensors'].items():
        source = geom['base']['tensors'][name]
        q = np.frombuffer(base_blob, dtype=np.uint8, count=source['q'][1], offset=source['q'][0])
        high = np.frombuffer(hi, dtype=np.uint8, count=t['hi'][1], offset=t['hi'][0])
        low = np.frombuffer(lo, dtype=np.uint8, count=t['lo'][1], offset=t['lo'][0])
        for j in range(8):
            code = q[j // 2::4] >> (4 * (j % 2))
            if not np.array_equal((high[j // 4::2] >> (2 * (j % 4))) & 3, (code >> 2) & 3):
                raise PackError(f'{name}.hi2 differs from base codes')
            if not np.array_equal((low >> j) & 1, (code >> 1) & 1):
                raise PackError(f'{name}.lo1 differs from base codes')
        for plane, limit, dtype in (('scale', 255, np.uint8), ('bias', 127, np.int8)):
            off, size = source[plane]
            half = np.frombuffer(base_blob, dtype='<f2', count=size // 2, offset=off).reshape(t['rows'], -1)
            if not np.isfinite(half).all() or (plane == 'scale' and np.any(half < 0)):
                raise PackError(f'{name}.{plane}: invalid base F16 metadata')
            # Every finite binary16 value is an integer multiple of 2^-24.
            # Compute ties-to-even with integer quotient/remainder rather than floating rounding.
            units = (half.astype(np.float64) * (1 << 24)).astype(np.int64)
            mags = np.abs(units)
            want_max = mags.max(axis=1)
            max_off, max_size = t[f'{plane}_max']
            got_max = np.frombuffer(hi, dtype='<f2', count=max_size // 2, offset=max_off)
            if np.any(np.signbit(got_max)) or not np.array_equal(got_max.astype(np.float64) * (1 << 24), want_max):
                raise PackError(f'{name}.{plane}_max differs from base row maximum')
            divisor = np.maximum(want_max, 1)[:, None]
            whole, rest = np.divmod(mags * limit, divisor)
            twice = rest * 2
            whole += (twice > divisor) | ((twice == divisor) & ((whole & 1) != 0))
            if plane == 'bias':
                whole[units < 0] *= -1
            off, size = t[plane]
            got = np.frombuffer(hi, dtype=dtype, count=size, offset=off)
            if not np.array_equal(got, whole.ravel()):
                raise PackError(f'{name}.{plane} codes differ from base metadata')


def _ref_v3_down(hi: bytes, lo: bytes, base_blob: bytes, geom: dict) -> None:
    t, base = geom['tensors']['down'], geom['base']['tensors']['down']
    ho, hn = t['hi']
    lo_o, ln = t['lo']
    off, size = base['q']
    if _ref_merge(hi[ho:ho + hn], lo[lo_o:lo_o + ln], t['rows'], t['cols']) != base_blob[off:off + size]:
        raise PackError('down.q differs from base codes')
    for name in ('scale', 'bias'):
        off, size = base[name]
        start, length = t[name]
        if hi[start:start + length] != base_blob[off:off + size]:
            raise PackError(f'down.{name} differs from base metadata')


def _ref_v3_gate_up(hi: bytes, lo: bytes, geom: dict, fit) -> None:
    q, s, b = fit
    t = geom['tensors']['gate_up']
    rows, cols = t['rows'], t['cols']
    if np.any(q & 0x88):
        raise PackError('gate_up fit contains a code above 7')
    if not np.isfinite(s).all() or not np.isfinite(b).all():
        raise PackError('gate_up fit contains non-finite F16 metadata')
    # Map each checkpoint row back to the wire row with the inverse of the writer's interleave.
    source_rows = np.arange(rows)
    wire_rows = source_rows * 2 % rows + (source_rows >= rows // 2)
    ho, hn = t['hi']
    lo_o, ln = t['lo']
    high = np.frombuffer(hi, dtype='u1', count=hn, offset=ho).reshape(rows, cols // 4)[wire_rows]
    low = np.frombuffer(lo, dtype='u1', count=ln, offset=lo_o).reshape(rows, cols // 8)[wire_rows]
    for j in range(8):
        code = (q[:, j // 2::4] >> (4 * (j % 2))) & 7
        if not np.array_equal((high[:, j // 4::2] >> (2 * (j % 4))) & 3, code >> 1):
            raise PackError('gate_up.hi2 differs from fitted codes')
        if not np.array_equal((low >> j) & 1, code & 1):
            raise PackError('gate_up.lo1 differs from fitted codes')

    # Inputs are integer multiples of 2^-24. Use 2^-26 units for the exact transformed values.
    su, bu = ((a.astype(np.float64) * (1 << 24)).astype(np.int64) for a in (s, b))
    for name, units, neg_zero in (('scale', 2 * su, np.signbit(s)),
                                  ('bias', 4 * bu - su, np.signbit(b) & ~np.signbit(s))):
        mag = np.abs(units)
        # frexp gives the binade exactly; integer quotient/remainder rounds to its F16 spacing,
        # floored at the subnormal spacing (4 of our units).
        step = 1 << np.maximum(2, np.frexp(mag)[1] - 11).astype(np.int64)
        whole, rest = np.divmod(mag, step)
        whole += (2 * rest > step) | ((2 * rest == step) & ((whole & 1) != 0))
        rounded = whole * step
        if np.any(rounded > 65504 * (1 << 26)):
            raise PackError(f'gate_up fit produces non-finite F16 {name}')
        off, size = t[name]
        got = np.frombuffer(hi, dtype='<f2', count=size // 2, offset=off).reshape(rows, -1)[wire_rows]
        if (not np.array_equal(np.abs(got.astype(np.float64)) * (1 << 26), rounded)
                or not np.array_equal(np.signbit(got), (units < 0) | ((units == 0) & neg_zero))):
            raise PackError(f'gate_up.{name} differs from fitted metadata')


def _fit_binding_matches(binding, entries: list[dict]) -> bool:
    if (not isinstance(binding, dict) or set(binding) != {'format', 'kind', 'bits', 'layers'}
            or binding['format'] != FIT_FORMAT or binding['kind'] != FIT_KIND
            or type(binding['bits']) is not int or binding['bits'] != FIT_BITS):
        return False
    layers = binding['layers']
    if not isinstance(layers, dict) or set(layers) != {str(e['layer']) for e in entries}:
        return False
    return all(isinstance(digests, dict) and set(digests) == set(FIT_PLANES)
               and all(isinstance(digest, str) and len(digest) == 64
                       and all(c in '0123456789abcdef' for c in digest) for digest in digests.values())
               for digests in layers.values())

def _hi_padding(geom: dict) -> list[slice]:
    ranges = sorted(v for t in geom['tensors'].values() for k, v in t.items() if k not in ('rows', 'cols', 'lo'))
    start, gaps = 0, []
    for off, size in ranges + [[geom['hi']['record_bytes'], 0]]:
        if off > start:
            gaps.append(slice(start, off))
        start = off + size
    return gaps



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


def verify_split(pack_dir, split_dir, experts_per_layer='all', seed=0, base_sha256=False, *, gate_up_fit=None) -> Report:
    try:
        sample = None if experts_per_layer == 'all' else int(experts_per_layer)
        if sample is not None and sample < 1:
            raise ValueError
    except (TypeError, ValueError):
        raise PackError('experts-per-layer must be all or a positive integer') from None
    rep = Report()
    split = Path(split_dir)
    try:
        base = Base(pack_dir)
    except (PackError, OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        rep.add('base pack', False, str(exc))
        return rep
    rep.add('base pack', True, f'pack_id {base.pack_id}')
    try:
        m = _load_json((split / MANIFEST).read_bytes())
        if not isinstance(m, dict):
            raise PackError('split manifest must be a JSON object')
    except (PackError, OSError, ValueError) as exc:
        rep.add('manifest', False, str(exc))
        return rep
    problems = []
    version = m.get('format_version')
    if m.get('format') != FORMAT or type(version) is not int or version not in WIRE_VERSIONS or m.get('complete') is not True:
        problems.append('format/version/complete')
    if m.get('scope') not in SCOPES:
        problems.append(f'scope {m.get("scope")!r}')
    fit_layers = m.get('fit_layers') if version == HYBRID else None
    if version == HYBRID and (type(fit_layers) is not int or not 0 < fit_layers < base.main_layers):
        problems.append(f'fit_layers {fit_layers!r}')
    if not rep.add('manifest', not problems, ', '.join(problems)):
        return rep
    fitted = version in (VERSION, HYBRID)
    if gate_up_fit is not None and not fitted:
        raise PackError('--gate-up-fit is only valid when verifying a v3 or v4 split')
    geom = base.geom if version == DEFAULT_VERSION else split_geometry(
        base.hidden, base.inter, base.experts, version=_head_version(version))
    tail = base.geom if version == HYBRID else None
    model = {'hidden': base.hidden, 'moe_intermediate': base.inter, 'experts': base.experts}
    rep.add('geometry', canonical(m.get('geometry')) == canonical(geom) and canonical(m.get('model')) == canonical(model)
            and canonical(m.get('tail_geometry')) == canonical(tail)
            and canonical(m.get('alignment')) == canonical({'page': PAGE, 'plane': PLANE_ALIGN})
            and canonical(m.get('planes')) == canonical(_planes(version)),
            'geometry, model, alignment and decode profile derived from the version and base pack')
    entries = m.get('layers')
    if not isinstance(entries, list) or not entries:
        rep.add('manifest layers', False, 'expected at least one layer')
        return rep
    keys = []
    for slot, e in enumerate(entries):
        if not isinstance(e, dict) or type(e.get('mtp')) is not bool or type(e.get('layer')) is not int:
            rep.add('manifest layers', False, f'invalid layer or mtp at slot {slot}')
            return rep
        key = (e['mtp'], e['layer'])
        if fitted and e['mtp']:
            rep.add('manifest layers', False, 'a fitted gate_up does not support MTP coverage')
            return rep
        ids = e.get('expert_ids')
        stem = f'{"mtp" if key[0] else "layer"}_{key[1]:02d}.bin'
        if (key not in base.files or (keys and key <= keys[-1])
                or type(e.get('slot')) is not int or e['slot'] != slot
                or e.get('hi_file') != f'hi/{stem}' or e.get('lo_file') != f'lo/{stem}'
                or not isinstance(ids, list) or not ids or any(type(x) is not int or not 0 <= x < base.experts for x in ids)
                or ids != sorted(set(ids))):
            rep.add('manifest layers', False, f'invalid layer order, paths or expert IDs at slot {slot}')
            return rep
        keys.append(key)
    honest, inventory = _scope_inventory(base, entries)
    rep.add('scope', m['scope'] == honest and canonical(m.get('inventory')) == canonical(inventory)
            and all(len(e['expert_ids']) == inventory['experts_per_covered_file'] for e in entries),
            f'claimed {m["scope"]}, derived {honest}; {len(entries)} of {len(base.files)} base expert files')
    b = {'pack_id': base.pack_id, 'manifest_sha256': base.manifest_sha256, 'manifest_crc32': base.manifest_crc32,
         'manifest_bytes': base.manifest_bytes, 'with_mtp': base.with_mtp, 'main_layers': base.main_layers,
         'experts_per_file': base.experts}
    rep.add('base binding', canonical(m.get('base')) == canonical(b), 'pack_id and base manifest sha256/crc32/size')
    fit_binding = m.get('gate_up_fit')
    fit_files = {}
    head = [e for e in entries if not tail or e['layer'] < fit_layers]
    if fitted:
        if not rep.add('fitted store binding', _fit_binding_matches(fit_binding, head),
                       'manifest must bind each covered fitted layer to the three gate_up plane SHA-256 digests'):
            return rep
        if gate_up_fit is not None:
            try:
                store = FitStore(gate_up_fit, geom, [e['layer'] for e in head])
                actual_binding, source_files = store.binding()
                for layer, planes in actual_binding['layers'].items():
                    for plane, digest in planes.items():
                        if digest != fit_binding['layers'][layer][plane]:
                            raise PackError(f'layer {layer} gate_up.{plane} SHA-256 differs from the manifest binding')
                fit_files = source_files
                rep.add('fitted store files', True, 'all covered gate_up plane files match the bound SHA-256 digests')
            except (PackError, OSError) as exc:
                rep.add('fitted store files', False, str(exc))
    ident = _split_id(base, version, m['scope'], entries, geom, fit_binding, fit_layers, tail)
    rep.add('split_id', ident == m.get('split_id'), 'split_id re-derived from base identity, scope, expert ids, geometry'
            + (' and fitted store binding' if fitted else ''))
    expected_files = {f for e in entries for f in (e['hi_file'], e['lo_file'])}
    on_disk = {p.relative_to(split).as_posix() for p in split.rglob('*') if p.is_file()} - {MANIFEST}
    files = m.get('files')
    rep.add('files inventory', isinstance(files, dict) and on_disk == expected_files == set(files),
            f'{len(on_disk)} files on disk, {len(expected_files)} expected; no .partial or stray files')
    if not isinstance(files, dict):
        return rep

    rng = random.Random(seed)
    bind_ok = hdr_ok = crc_ok = zero_ok = rt_ok = src_ok = True
    fit_problems = []
    checked = exact_checked = fit_checked = 0
    detail = {'bind': [], 'hdr': [], 'crc': [], 'zero': [], 'rt': [], 'src': []}
    for e in entries:
        key = (e['mtp'], e['layer'])
        name = f'{"mtp" if e["mtp"] else "layer"} {e["layer"]}'
        g = layer_geometry(e['layer'], geom, tail, fit_layers)
        exact = g.get('lo_bits', 2) == 2
        hi_gaps = _hi_padding(g)
        try:
            bf = base.check_file(*key)
        except (PackError, OSError) as exc:
            bind_ok = False
            detail['bind'].append(f'{name}: {exc}')
            continue
        want_crc = [bf['blob_crc32'][i] for i in e['expert_ids']]
        if (e.get('base_blob_crc32') != want_crc or e.get('base_file') != bf['file']
                or e.get('base_file_bytes') != bf['bytes'] or e.get('base_file_sha256') != bf['sha256']):
            bind_ok = False
            detail['bind'].append(f'{name}: recorded base checksums differ from the base manifest')
        if base_sha256 and _file_sha256(str(base.path(*key))) != bf['sha256']:
            bind_ok = False
            detail['bind'].append(f'{name}: base file sha256 differs from the base manifest')
        fds = {}
        try:
            for kind, k in ((KIND_HI, 'hi'), (KIND_LO, 'lo')):
                rel = e[f'{k}_file']
                fd = fds[k] = os.open(split / rel, os.O_RDONLY)
                size_on_disk = os.fstat(fd).st_size
                if size_on_disk != g[k]['file_bytes'] or files[rel]['bytes'] != g[k]['file_bytes']:
                    raise PackError(f'{rel}: size {size_on_disk} != {g[k]["file_bytes"]}')
                if files[rel].get('kind') != k:
                    raise PackError(f'{rel}: wrong kind in the manifest')
                meta, sid, size = parse_header(_read_exact(fd, PAGE, 0), MAGIC, kind, version=version)
                task = {**e, 'geometry': g, 'base_pack_id': base.pack_id, 'base_file': bf['file']}
                if sid != ident or size != g[k]['file_bytes'] or canonical(meta) != canonical(_layer_meta(task, kind)):
                    raise PackError(f'{rel}: header does not match the manifest')
        except (PackError, OSError, KeyError, TypeError, ValueError) as exc:
            hdr_ok = False
            detail['hdr'].append(f'{name}: {exc}')
            for fd in fds.values():
                os.close(fd)
            continue
        layer_fit_files = fit_files.get(e['layer'])
        fit = None
        if layer_fit_files is not None:
            try:
                fit = _load_fit_planes(layer_fit_files, g)
            except (PackError, OSError) as exc:
                fit_problems.append(f'{name}: {exc}')
        try:
            present = e['expert_ids']
            if type(e.get('experts_present')) is not int or e['experts_present'] != len(present):
                raise PackError('experts_present differs from expert_ids')
            for k in ('hi_crc32', 'lo_crc32'):
                crcs = e.get(k)
                if not isinstance(crcs, list) or len(crcs) != len(present) or any(
                        type(c) is not int or not 0 <= c <= 0xffffffff for c in crcs):
                    raise PackError(f'invalid {k} list')
            fds['base'] = os.open(base.path(*key), os.O_RDONLY)
            pick = range(len(present)) if sample is None or sample >= len(present) else sorted(
                rng.sample(range(len(present)), sample))
            for idx in pick:
                x = present[idx]
                hi = _read_exact(fds['hi'], g['hi']['record_bytes'], PAGE + x * g['hi']['stride'])
                lo = _read_exact(fds['lo'], g['lo']['blob_bytes'], PAGE + x * g['lo']['stride'])
                checked += 1
                if zlib.crc32(hi) != e['hi_crc32'][idx] or zlib.crc32(lo) != e['lo_crc32'][idx]:
                    crc_ok = False
                    detail['crc'].append(f'{name} expert {x}')
                pads = (_read_exact(fds['hi'], g['hi']['stride'] - g['hi']['record_bytes'],
                                    PAGE + x * g['hi']['stride'] + g['hi']['record_bytes']),
                        _read_exact(fds['lo'], g['lo']['stride'] - g['lo']['blob_bytes'],
                                    PAGE + x * g['lo']['stride'] + g['lo']['blob_bytes']))
                if any(any(p) for p in pads) or any(any(hi[gap]) for gap in hi_gaps):
                    zero_ok = False
                    detail['zero'].append(f'{name} expert {x}: nonzero padding')
                base_blob = _read_exact(fds['base'], base.base_stride, PAGE + x * base.base_stride)
                if not exact:
                    try:
                        if zlib.crc32(base_blob) != want_crc[idx]:
                            raise PackError('base blob does not match its manifest CRC32')
                        if g['scale_format'] == U8_SUPERSCALE:
                            _ref_v2_payload(hi, lo, base_blob, g)
                        else:
                            _ref_v3_down(hi, lo, base_blob, g)
                    except PackError as exc:
                        src_ok = False
                        detail['src'].append(f'{name} expert {x}: {exc}')
                    if fit is not None:
                        try:
                            _ref_v3_gate_up(hi, lo, g, tuple(p[x] for p in fit))
                            fit_checked += 1
                        except PackError as exc:
                            fit_problems.append(f'{name} expert {x}: {exc}')
                    continue
                exact_checked += 1
                rebuilt = bytearray(base.base_stride)
                for tname, t in g['tensors'].items():
                    qoff, qn = g['base']['tensors'][tname]['q']
                    ho, hn = t['hi']
                    lo_o, ln = t['lo']
                    rebuilt[qoff:qoff + qn] = _ref_merge(hi[ho:ho + hn], lo[lo_o:lo_o + ln], t['rows'], t['cols'])
                    for plane in ('scale', 'bias'):
                        so, sn = g['base']['tensors'][tname][plane]
                        rebuilt[so:so + sn] = hi[t[plane][0]:t[plane][0] + sn]
                if rebuilt != base_blob or zlib.crc32(rebuilt) != want_crc[idx]:
                    rt_ok = False
                    detail['rt'].append(f'{name} expert {x}')
            if len(present) < base.experts:
                present_set = set(present)
                holes = [x for x in range(base.experts) if x not in present_set]
                for x in (holes if sample is None else rng.sample(holes, min(len(holes), 4))):
                    for k, size in (('hi', g['hi']['stride']), ('lo', g['lo']['stride'])):
                        if any(_read_exact(fds[k], size, PAGE + x * size)):
                            zero_ok = False
                            detail['zero'].append(f'{name} absent expert {x}: nonzero {k} hole')
        except (PackError, OSError) as exc:
            crc_ok = False
            detail['crc'].append(f'{name}: {exc}')
        finally:
            for fd in fds.values():
                os.close(fd)
        if fit is not None:
            try:
                _check_fit_files(layer_fit_files)
            except (PackError, OSError) as exc:
                fit_problems.append(f'{name}: {exc}')
    lossy_checked = checked - exact_checked
    rep.add('base files', bind_ok, '; '.join(detail['bind'][:5]) or 'size, header, pack_id and checksums of every covered base file')
    rep.add('split headers', hdr_ok, '; '.join(detail['hdr'][:5]) or 'size, header CRC, kind, split_id, geometry of every hi/lo file')
    rep.add('hi/lo checksums', crc_ok, '; '.join(detail['crc'][:5]) or f'{checked} expert hi records and lo blobs')
    rep.add('padding and holes zero', zero_ok, '; '.join(detail['zero'][:5]) or 'record gaps, slot padding and holes read as zero')
    if version in (DEFAULT_VERSION, HYBRID):
        rep.add('byte-exact roundtrip', rt_ok, '; '.join(detail['rt'][:5]) or
                f'{exact_checked} experts rebuilt with an independent unpacker equal the base blob bytes and manifest crc32')
    if version == V2:
        rep.add('source-correct v2 payload', src_ok, '; '.join(detail['src'][:5]) or
                f'{checked} experts: hi2/lo1 bits, row maxima and quantized metadata verified against the base')
    elif fitted:
        rep.add('source-correct v3 down payload', src_ok, '; '.join(detail['src'][:5]) or
                f'{lossy_checked} experts: down q, scale and bias bytes rebuilt and verified against the base')
        if gate_up_fit is None:
            rep.add('v3 gate_up source not checked', False,
                    'gate_up payload was checked against its CRC32 only, not against its source; use --gate-up-fit',
                    warn=True)
        elif fit_files:
            rep.add('source-correct v3 gate_up payload', not fit_problems and fit_checked == lossy_checked,
                    '; '.join(fit_problems[:5]) or
                    f'{fit_checked} of {lossy_checked} experts: gate_up planes verified against the fitted store')
    return rep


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
    c.add_argument('--scale-format', choices=(F16, U8_SUPERSCALE), default=F16,
                   help='F16 v1 (default), or u8_superscale with --lo-bits 1 for lossy v2')
    c.add_argument('--lo-bits', type=int, choices=(2, 1), default=2,
                   help='2 for exact v1 (default), 1 for lossy v2')
    c.add_argument('--gate-up-fit', metavar='DIR', help='use the affine 3-bit fitted store for v3 gate_up (no MTP)')
    c.add_argument('--fit-layers', type=int, metavar='K',
                   help='with --gate-up-fit: fit gate_up only on main layers below K and keep the others exact (v4)')
    v = sub.add_parser('verify', help='verify a split against its base pack')
    v.add_argument('--pack', required=True)
    v.add_argument('--split', required=True)
    v.add_argument('--experts-per-layer', default='all')
    v.add_argument('--seed', type=int, default=0)
    v.add_argument('--base-sha256', action='store_true', help='also re-hash every covered base file (reads it whole)')
    v.add_argument('--gate-up-fit', metavar='DIR', help='check fitted gate_up payload (v3, v4) against its bound store')
    v.add_argument('--report')
    args = ap.parse_args(argv)
    try:
        if args.cmd == 'convert':
            layers = parse_ints(args.layers)
            m = build_split(args.pack, args.out, layers=layers, experts=parse_ints(args.experts),
                            mtp=True if args.with_mtp else None, jobs=args.jobs, min_free_gib=args.min_free_gib,
                            log=lambda *a: print(*a, file=sys.stderr), scale_format=args.scale_format,
                            lo_bits=args.lo_bits, gate_up_fit=args.gate_up_fit, fit_layers=args.fit_layers)
            print(f'split {m["split_id"]} scope={m["scope"]} files={len(m["files"])} '
                  f'bytes={sum(f["bytes"] for f in m["files"].values())}')
            return 0
        rep = verify_split(args.pack, args.split, args.experts_per_layer, args.seed, args.base_sha256,
                           gate_up_fit=args.gate_up_fit)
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
