"""m1moe-pack v1: constants, file headers and the pure layout planner used by convert.py.

The planner takes only tensor *metadata* (name, dtype, shape) and a quantization plan, so the full
real layout (1466 tensors, 40 expert files, 160M-row Engram table) is computed without any weights.
FORMAT.md is the normative description; verify.py re-derives the same geometry independently.
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
import sys
import zlib
from dataclasses import dataclass

import quant

if sys.byteorder != 'little':  # planes are written with native numpy dtypes
    raise ImportError('m1moe-pack requires a little-endian host')

FORMAT = 'm1moe-pack'
VERSION = 1
MAGIC = b'M1MOEPK\0'
PAGE = 16384            # file header size and payload alignment
PLANE_ALIGN = 256       # alignment of planes inside blobs / small resident planes
BIG_PLANE = 1 << 20     # resident planes at least this large start on a PAGE boundary
ENGRAM_PAGE = 4096      # Engram rows never straddle a 4 KiB page
GROUP = quant.GROUP
EXPERT_BITS = quant.EXPERT_BITS
QUANT_RULE = 'affine-u-g64-f16sb-rne-v1'
KIND_RESIDENT, KIND_EXPERTS, KIND_ENGRAM = 1, 2, 3
KIND_NAMES = {KIND_RESIDENT: 'resident', KIND_EXPERTS: 'experts', KIND_ENGRAM: 'engram'}
PREFIX = struct.Struct('<8sII16sQQII')  # magic version kind pack_id file_size header_bytes meta_len reserved
ITEMSIZE = {'BF16': 2, 'F16': 2, 'F32': 4, 'F64': 8, 'I64': 8, 'I32': 4, 'I16': 2, 'I8': 1, 'U8': 1, 'BOOL': 1}
QUANTIZABLE_DTYPES = ('BF16', 'F16', 'F32')


class PackError(RuntimeError):
    pass


def round_up(n: int, a: int) -> int:
    return -(-n // a) * a


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()


# ---------------------------------------------------------------- file header page

def make_header(kind: int, pack_id: str, file_size: int, meta: dict) -> bytes:
    blob = canonical(meta)
    if PREFIX.size + len(blob) > PAGE - 4:
        raise PackError('header metadata does not fit in the header page')
    page = bytearray(PAGE)
    PREFIX.pack_into(page, 0, MAGIC, VERSION, kind, bytes.fromhex(pack_id), file_size, PAGE, len(blob), 0)
    page[PREFIX.size:PREFIX.size + len(blob)] = blob
    struct.pack_into('<I', page, PAGE - 4, zlib.crc32(bytes(page[:PAGE - 4])))
    return bytes(page)


# ---------------------------------------------------------------- model config

@dataclass(frozen=True)
class ModelCfg:
    hidden: int
    inter: int
    experts: int
    topk: int
    layers: int
    vocab: int
    hc_count: int
    hc_lowrank: int
    ple_layer_ids: tuple
    ple_embed_dim: int
    ngram_size: int
    heads_per_ngram: int
    split_ngram_parts: int
    ngram_vocab_base: int
    ngram_vocab_divisor: int
    seed: int
    mtp_layers: int
    layer_types: tuple

    @classmethod
    def from_config(cls, cfg: dict) -> ModelCfg:
        t = cfg.get('text_config', cfg)
        try:
            return cls(
                hidden=t['hidden_size'], inter=t['moe_intermediate_size'], experts=t['num_experts'],
                topk=t['num_experts_per_tok'], layers=t['num_hidden_layers'], vocab=t['vocab_size'],
                hc_count=t['hc_count'], hc_lowrank=t['hc_lowrank'], ple_layer_ids=tuple(t['ple_layer_ids']),
                ple_embed_dim=t['ple_embed_dim'], ngram_size=t['ngram_size'],
                heads_per_ngram=t['heads_per_ngram'], split_ngram_parts=t['split_ngram_parts'],
                ngram_vocab_base=t['ngram_vocab_size_base'],
                ngram_vocab_divisor=t['make_ngram_vocab_size_divisible_by'], seed=t.get('seed', 1234),
                mtp_layers=t.get('mtp_num_hidden_layers', 0), layer_types=tuple(t['layer_types']))
        except KeyError as e:
            raise PackError(f'config.json is missing text_config key {e}') from None

    def summary(self) -> dict:
        return {
            'hidden': self.hidden, 'moe_intermediate': self.inter, 'experts': self.experts,
            'experts_per_token': self.topk, 'layers': self.layers, 'vocab': self.vocab,
            'hc_count': self.hc_count, 'hc_lowrank': self.hc_lowrank,
            'ple_layer_ids': list(self.ple_layer_ids), 'ngram_size': self.ngram_size,
            'heads_per_ngram': self.heads_per_ngram, 'split_ngram_parts': self.split_ngram_parts,
            'ple_embed_dim': self.ple_embed_dim, 'mtp_layers': self.mtp_layers,
            'layer_types': list(self.layer_types),
        }


# ---------------------------------------------------------------- geometry

def quant_plane_sizes(rows: int, k: int, bits: int) -> dict:
    if k % GROUP:
        raise PackError(f'row length {k} is not a multiple of {GROUP}')
    return {'q': rows * k * bits // 8, 'scale': rows * (k // GROUP) * 2, 'bias': rows * (k // GROUP) * 2}


def expert_geometry(hidden: int, inter: int, bits: int = EXPERT_BITS) -> dict:
    """Byte layout of one expert blob. gate_up rows are interleaved (even=gate, odd=up)."""
    off = 0
    out = {}
    for name, rows, k in (('gate_up', 2 * inter, hidden), ('down', hidden, inter)):
        sizes = quant_plane_sizes(rows, k, bits)
        planes = {}
        for plane in ('q', 'scale', 'bias'):
            off = round_up(off, PLANE_ALIGN)
            planes[plane] = [off, sizes[plane]]
            off += sizes[plane]
        out[name] = {'rows': rows, 'k': k, 'planes': planes}
    blob = round_up(off, PLANE_ALIGN)
    return {'bits': bits, 'group': GROUP, 'tensors': out, 'blob_bytes': blob, 'stride': round_up(blob, PAGE)}


def expert_file_bytes(geom: dict, experts: int) -> int:
    return PAGE + experts * geom['stride']


def engram_geometry(dim: int, bits: int) -> dict:
    """Row record = q | scale f16 | bias f16 (raw BF16 when bits == 16), rows never cross a 4 KiB page."""
    if bits == 16:
        q, s = dim * 2, 0
    else:
        sizes = quant_plane_sizes(1, dim, bits)
        q, s = sizes['q'], sizes['scale']
    row_bytes = q + 2 * s
    if row_bytes > ENGRAM_PAGE:
        raise PackError('Engram row does not fit in a page')
    return {'bits': bits, 'dim': dim, 'row_bytes': row_bytes, 'q_bytes': q, 'scale_bytes': s,
            'rows_per_page': ENGRAM_PAGE // row_bytes, 'page_bytes': ENGRAM_PAGE}


def plane_align(nbytes: int) -> int:
    return PAGE if nbytes >= BIG_PLANE else PLANE_ALIGN


# ---------------------------------------------------------------- bucket classification

EXPERT_RE = re.compile(r'^(model\.language_model|mtp)\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$')
ENGRAM_RE = re.compile(r'^model\.language_model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$')
LAYER_RE = re.compile(r'^(?:model\.language_model\.layers|mtp\.layers)\.(\d+)\.')

OMIT_REASONS = {
    'vision': 'text-only engine: the vision tower (model.visual.*) is never loaded; always omitted',
    'mtp': 'multi-token-prediction head not used by the baseline engine; omitted unless --with-mtp',
}


def bucket_of(name: str, with_mtp: bool) -> str:
    """Exactly one bucket per tensor: omit:vision, omit:mtp, expert, engram or resident."""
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
    raise PackError(f'tensor {name!r} has no known destination; refusing to drop or guess')


def resident_order_key(name: str):
    if name == 'model.language_model.embed_tokens.weight':
        return (0, 0, name)
    m = LAYER_RE.match(name)
    if m and name.startswith('model.'):
        return (1, int(m.group(1)), name)
    if name.startswith('mtp.'):
        return (3, int(m.group(1)) if m else -1, name)
    return (2, 0, name)


def expert_file_name(prefix: str, layer: int) -> str:
    return f'experts/mtp_{layer:02d}.bin' if prefix == 'mtp' else f'experts/layer_{layer:02d}.bin'


# ---------------------------------------------------------------- layout planner

@dataclass(frozen=True)
class T:
    """Tensor metadata as found in a safetensors header."""
    name: str
    dtype: str
    shape: tuple
    nbytes: int
    shard: str = ''
    start: int = 0

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


def _is_prime(v: int) -> bool:
    if v < 2 or v % 2 == 0:
        return v == 2
    d = 3
    while d * d <= v:
        if v % d == 0:
            return False
        d += 2
    return True


def nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


def expected_engram_heads(cfg: ModelCfg, ple_layer_index: int = 0):
    """(head_vocab_sizes, head_offsets, padded_total_rows) as derived by the reference model code."""
    n_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
    sizes, offsets, total = [], [], 0
    for h in range(n_heads):
        size = nth_prime_after(cfg.ngram_vocab_base - 1, ple_layer_index * n_heads + h + 1)
        sizes.append(size)
        offsets.append(total)
        total += size
    padded = -(-total // cfg.ngram_vocab_divisor) * cfg.ngram_vocab_divisor
    return sizes, offsets, padded


_MASK64 = (1 << 64) - 1


def _splitmix64(v: int) -> int:
    v = (v + 0x9E3779B97F4A7C15) & _MASK64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def expected_layer_multipliers(cfg: ModelCfg, ple_layer_index: int = 0) -> list[int]:
    half = max(1, ((1 << 63) - 1) // max(cfg.vocab, 1) // 2)
    base = cfg.seed + 10007 * ple_layer_index
    return [2 * (_splitmix64((base + 0x9E3779B97F4A7C15 * (i + 1)) & _MASK64) % half) + 1
            for i in range(cfg.ngram_size)]


def check_config_geometry(by_name: dict, cfg: ModelCfg) -> None:
    """Cheap config-vs-header agreement checks on the tensors the format sizes itself from."""
    def want(name, dtype, shape):
        t = by_name.get(name)
        if t is None:
            raise PackError(f'source has no tensor {name}')
        if t.dtype != dtype or t.shape != shape:
            raise PackError(f'{name}: config implies {dtype} {list(shape)}, header says {t.dtype} {list(t.shape)}')
    want('model.language_model.embed_tokens.weight', 'BF16', (cfg.vocab, cfg.hidden))
    want('lm_head.weight', 'BF16', (cfg.vocab, cfg.hidden))
    if len(cfg.layer_types) != cfg.layers:
        raise PackError(f'config layer_types has {len(cfg.layer_types)} entries for {cfg.layers} layers')
    for layer in range(cfg.layers):
        want(f'model.language_model.layers.{layer}.mlp.gate.weight', 'BF16', (cfg.experts, cfg.hidden))
    want('model.language_model.hyper_connection_mixer.input_mix_weight_down.weight', 'BF16',
         (cfg.hc_lowrank, cfg.hc_count * cfg.hidden))


def _plan_resident(tensors: list[T], bits_by_class: dict) -> dict:
    off = PAGE
    entries = []
    for t in sorted(tensors, key=lambda t: resident_order_key(t.name)):
        cls = quant.classify(t.name)
        bits = bits_by_class.get(cls, quant.RAW_BITS) if cls else quant.RAW_BITS
        e = {'name': t.name, 'class': cls or 'verbatim', 'dtype': t.dtype, 'shape': list(t.shape),
             'source_shard': t.shard}
        if bits == quant.RAW_BITS:
            n = t.nbytes
            off = round_up(off, plane_align(n))
            e.update(storage='raw', planes={'data': [off, n]})
            off += n
        else:
            if t.dtype not in QUANTIZABLE_DTYPES or len(t.shape) != 2:
                raise PackError(f'{t.name}: cannot quantize dtype {t.dtype} shape {list(t.shape)}')
            sizes = quant_plane_sizes(t.shape[0], t.shape[1], bits)
            planes = {}
            for plane in ('q', 'scale', 'bias'):
                off = round_up(off, plane_align(sizes[plane]))
                planes[plane] = [off, sizes[plane]]
                off += sizes[plane]
            e.update(storage='affine', bits=bits, planes=planes)
        entries.append(e)
    return {'file': 'resident.bin', 'tensors': entries, 'bytes': round_up(off, PAGE)}


def _plan_experts(cfg: ModelCfg, by_file: dict) -> dict:
    geom = expert_geometry(cfg.hidden, cfg.inter)
    files = []
    for fname in sorted(by_file):
        prefix, layer, gu, dn = by_file[fname]
        want = {'gate_up_proj': (cfg.experts, 2 * cfg.inter, cfg.hidden), 'down_proj': (cfg.experts, cfg.hidden, cfg.inter)}
        for t, key in ((gu, 'gate_up_proj'), (dn, 'down_proj')):
            if t is None:
                raise PackError(f'{prefix} layer {layer}: missing experts.{key}')
            if t.dtype != 'BF16' or t.shape != want[key]:
                raise PackError(f'{t.name}: expected BF16 {list(want[key])}, found {t.dtype} {list(t.shape)}')
        files.append({'file': fname, 'layer': layer, 'mtp': prefix == 'mtp',
                      'source': {'gate_up': gu.name, 'down': dn.name}, 'bytes': expert_file_bytes(geom, cfg.experts)})
    return {'geometry': geom, 'experts_per_file': cfg.experts, 'first_offset': PAGE, 'files': files}


def _plan_engram(cfg: ModelCfg, shards: dict, engram_bits: int) -> list:
    tables = []
    for layer in sorted(shards):
        if layer + 1 not in cfg.ple_layer_ids:
            raise PackError(f'Engram tensors found in layer {layer} but ple_layer_ids={list(cfg.ple_layer_ids)}')
        by_idx = shards[layer]
        n = len(by_idx)
        if sorted(by_idx) != list(range(n)) or n != cfg.split_ngram_parts:
            raise PackError(f'layer {layer}: Engram shards {sorted(by_idx)[:3]}..: expected contiguous 0..'
                            f'{cfg.split_ngram_parts - 1}, found {n}')
        n_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
        dim = cfg.ple_embed_dim // n_heads
        geo = engram_geometry(dim, engram_bits)
        rpp = geo['rows_per_page']
        sections, row_start, off = [], 0, PAGE
        for i in range(n):
            t = by_idx[i]
            if t.dtype != 'BF16' or len(t.shape) != 2 or t.shape[1] != dim:
                raise PackError(f'{t.name}: expected BF16 [rows, {dim}], found {t.dtype} {list(t.shape)}')
            rows = t.shape[0]
            pages = -(-rows // rpp)
            nbytes = round_up(pages * ENGRAM_PAGE, PAGE)
            sections.append({'shard': i, 'source': t.name, 'source_shard': t.shard, 'row_start': row_start,
                             'rows': rows, 'pages': pages, 'offset': off, 'bytes': nbytes})
            row_start += rows
            off += nbytes
        ple_index = list(cfg.ple_layer_ids).index(layer + 1)
        _, _, padded = expected_engram_heads(cfg, ple_index)
        if row_start != padded:
            raise PackError(f'layer {layer}: Engram shards hold {row_start} rows, config implies {padded}')
        tables.append({'file': f'engram/layer_{layer:02d}.bin', 'layer': layer, 'ple_layer_index': ple_index,
                       'geometry': geo, 'rows': row_start, 'sections': sections, 'bytes': off})
    return tables


def plan_layout(tensors: list[T], cfg: ModelCfg, bits_by_class: dict, with_mtp: bool) -> dict:
    """Assign every source tensor to exactly one destination; compute all offsets and sizes."""
    resident, omitted = [], {}
    expert_src, engram_src = {}, {}
    seen = set()
    for t in tensors:
        if t.name in seen:
            raise PackError(f'duplicate tensor {t.name}')
        seen.add(t.name)
        b = bucket_of(t.name, with_mtp)
        if b.startswith('omit:'):
            omitted.setdefault(b[5:], []).append(t)
        elif b == 'expert':
            m = EXPERT_RE.match(t.name)
            prefix, layer, kind = m.group(1), int(m.group(2)), m.group(3)
            slot = expert_src.setdefault(expert_file_name(prefix, layer), [prefix, layer, None, None])
            slot[2 if kind == 'gate_up_proj' else 3] = t
        elif b == 'engram':
            m = ENGRAM_RE.match(t.name)
            engram_src.setdefault(int(m.group(1)), {})[int(m.group(2))] = t
        else:
            resident.append(t)
    main_layers = sorted(v[1] for v in expert_src.values() if v[0] != 'mtp')
    if main_layers != list(range(cfg.layers)):
        raise PackError(f'expert tensors cover layers {main_layers[:3]}..{main_layers[-3:]}, '
                        f'expected 0..{cfg.layers - 1}')
    if with_mtp and not any(v[0] == 'mtp' for v in expert_src.values()):
        raise PackError('--with-mtp given but the source has no mtp expert tensors')
    layout = {
        'resident': _plan_resident(resident, bits_by_class),
        'experts': _plan_experts(cfg, expert_src),
        'engram': _plan_engram(cfg, engram_src, bits_by_class['engram_table']),
        'omitted': [{
            'group': g, 'reason': OMIT_REASONS[g], 'tensors': len(ts), 'bytes': sum(t.nbytes for t in ts),
            'names_sha256': hashlib.sha256('\n'.join(sorted(t.name for t in ts)).encode()).hexdigest(),
            'first': min(t.name for t in ts),
        } for g, ts in sorted(omitted.items())],
    }
    n_exp = sum(2 for _ in expert_src.values())
    n_eng = sum(len(s) for s in engram_src.values())
    layout['coverage'] = {
        'source_tensors': len(tensors), 'resident': len(resident), 'experts': n_exp, 'engram': n_eng,
        'omitted': sum(len(v) for v in omitted.values()),
    }
    if sum(layout['coverage'][k] for k in ('resident', 'experts', 'engram', 'omitted')) != len(tensors):
        raise PackError('internal error: tensor partition does not cover the source exactly')
    return layout


def compute_pack_id(identity: dict, bits_by_class: dict, with_mtp: bool) -> str:
    """16-byte (32 hex) identity of format + source + quantization plan + component selection."""
    doc = {'format': FORMAT, 'version': VERSION, 'rule': QUANT_RULE, 'page': PAGE, 'plane_align': PLANE_ALIGN,
           'big_plane': BIG_PLANE, 'engram_page': ENGRAM_PAGE, 'group': GROUP, 'expert_bits': EXPERT_BITS,
           'classes': bits_by_class, 'with_mtp': with_mtp, 'source': identity}
    return hashlib.sha256(canonical(doc)).hexdigest()[:32]
