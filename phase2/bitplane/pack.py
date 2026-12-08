"""Read-only reader and decoder for the verified Phase 1 packed target.

Everything is decoded to float32 straight from the packed planes (`resident.bin`, `experts/layer_NN.bin`,
`engram/layer_NN.bin`) with the manifest geometry; no BF16 source weights are involved. Two decodes exist for the
4-bit affine planes:

    q4   value = q * scale + bias                       (exact, the pack's own decode)
    hi2  value = (4 * (q >> 2) + 1.5) * scale + bias    (high two bits only, midpoint of each 4-code bin)

`hi2` is the fallback a missed expert would be served with when only its upper two bit planes are resident.
"""
from __future__ import annotations

import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import torch

from phase1.reference.st_reader import DTYPES

LM_PREFIX = 'model.language_model.'
GROUP = 64
Q4, HI2 = 'q4', 'hi2'


def sha256_file(path: Path, chunk: int = 64 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def unpack_codes(q: np.ndarray, bits: int, k: int) -> torch.Tensor:
    """uint8 [rows, k*bits/8] -> uint8 codes [rows, k]; element j sits at bit j*bits, LSB first."""
    t = torch.from_numpy(np.array(q, dtype=np.uint8))
    if bits == 8:
        return t
    if bits != 4:
        raise ValueError(f'unsupported bit width {bits}')
    rows = t.shape[0]
    out = torch.empty((rows, k), dtype=torch.uint8)
    out[:, 0::2] = t & 15
    out[:, 1::2] = t >> 4
    return out


def decode_affine(codes: torch.Tensor, s16: np.ndarray, b16: np.ndarray, mode: str = Q4) -> torch.Tensor:
    """codes uint8 [rows, k], f16 scale/bias [rows, k/64] -> float32 [rows, k]."""
    rows, k = codes.shape
    s = torch.from_numpy(np.array(s16, dtype='<f2')).float().reshape(rows, k // GROUP, 1)
    b = torch.from_numpy(np.array(b16, dtype='<f2')).float().reshape(rows, k // GROUP, 1)
    c = codes.reshape(rows, k // GROUP, GROUP)
    if mode == Q4:
        v = c.float()
    elif mode == HI2:
        v = (c >> 2).float() * 4 + 1.5
    else:
        raise ValueError(mode)
    return (v * s + b).reshape(rows, k)


def decode_plane(q: np.ndarray, s16: np.ndarray, b16: np.ndarray, bits: int, k: int, mode: str = Q4) -> torch.Tensor:
    if mode == HI2 and bits != 4:
        raise ValueError('hi2 is defined for 4-bit planes only')
    return decode_affine(unpack_codes(q, bits, k), s16, b16, mode)


class ExpertFile:
    """One layer's expert blobs, mapped read-only. Blobs are crc32-checked against the manifest on first touch."""

    def __init__(self, path: Path, geometry: dict, first_offset: int, crcs: list[int], layer: int):
        self.layer = layer
        self.data = np.memmap(path, dtype=np.uint8, mode='r')
        self.geo = geometry
        self.first, self.stride = first_offset, geometry['stride']
        self.crcs = crcs
        self.verified: set[int] = set()
        if self.data.size != first_offset + len(crcs) * self.stride:
            raise ValueError(f'{path}: size {self.data.size} != header + {len(crcs)} blobs of {self.stride}')

    def blob(self, e: int) -> np.ndarray:
        lo = self.first + e * self.stride
        b = self.data[lo:lo + self.stride]
        if e not in self.verified:
            if zlib.crc32(b) != self.crcs[e]:
                raise ValueError(f'layer {self.layer} expert {e}: blob crc32 mismatch')
            self.verified.add(e)
        return b

    def decode(self, e: int, mode: str = Q4) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (gate_up [2*inter, hidden] in HF order [gate; up], down [hidden, inter]) float32."""
        b, g = self.blob(e), self.geo['tensors']

        def plane(t, name):
            lo, n = t['planes'][name]
            return b[lo:lo + n]

        out = []
        for key in ('gate_up', 'down'):
            t = g[key]
            rows, k = t['rows'], t['k']
            w = decode_plane(plane(t, 'q').reshape(rows, k // 2), plane(t, 'scale').view('<f2').reshape(rows, k // GROUP),
                             plane(t, 'bias').view('<f2').reshape(rows, k // GROUP), self.geo['bits'], k, mode)
            out.append(w)
        gu = out[0]
        return torch.cat((gu[0::2], gu[1::2])), out[1]


class EngramRows:
    """Hashed n-gram table rows (4-bit, dim 128, 72-byte rows in 4 KiB pages), decoded on demand."""

    def __init__(self, path: Path, entry: dict):
        self.data = np.memmap(path, dtype=np.uint8, mode='r')
        self.geo = g = entry['geometry']
        if g['bits'] != 4:
            raise ValueError('only the 4-bit engram table is supported')
        self.starts = np.array([s['row_start'] for s in entry['sections']], dtype=np.int64)
        self.sizes = np.array([s['rows'] for s in entry['sections']], dtype=np.int64)
        self.offsets = np.array([s['offset'] for s in entry['sections']], dtype=np.int64)
        self.rows = entry['rows']

    def address(self, rows: np.ndarray) -> np.ndarray:
        g = self.geo
        sec = np.searchsorted(self.starts, rows, side='right') - 1
        local = rows - self.starts[sec]
        if (sec < 0).any() or (local >= self.sizes[sec]).any():
            raise IndexError('engram row outside the table')
        return self.offsets[sec] + (local // g['rows_per_page']) * g['page_bytes'] + (local % g['rows_per_page']) * g['row_bytes']

    def decode(self, rows: np.ndarray) -> torch.Tensor:
        """int64 row ids [n] -> float32 [n, dim]."""
        g = self.geo
        rb, qn, sn, dim = g['row_bytes'], g['q_bytes'], g['scale_bytes'], g['dim']
        rec = self.data[self.address(rows)[:, None] + np.arange(rb)]
        s16 = np.ascontiguousarray(rec[:, qn:qn + sn]).view('<f2')
        b16 = np.ascontiguousarray(rec[:, qn + sn:qn + 2 * sn]).view('<f2')
        return decode_plane(rec[:, :qn], s16, b16, g['bits'], dim)


class Pack:
    def __init__(self, root, *, verify_resident: bool = True):
        self.root = Path(root)
        self.manifest = json.loads((self.root / 'manifest.json').read_text())
        m = self.manifest
        if not m.get('complete'):
            raise ValueError('pack manifest is not complete')
        res = m['resident']
        path = self.root / res['file']
        if path.stat().st_size != res['bytes']:
            raise ValueError(f'{path}: size {path.stat().st_size} != manifest {res["bytes"]}')
        self.resident_sha256 = sha256_file(path) if verify_resident else None
        if verify_resident and self.resident_sha256 != res['sha256']:
            raise ValueError(f'{path}: sha256 does not match the manifest')
        self.res = np.memmap(path, dtype=np.uint8, mode='r')
        self.tensors = {t['name']: t for t in res['tensors']}
        self._experts: dict[int, ExpertFile] = {}
        self._engram: dict[int, EngramRows] = {}

    # ---- resident tensors ---------------------------------------------------------------------------------------
    def _plane(self, t: dict, name: str) -> np.ndarray:
        lo, n = t['planes'][name]
        return self.res[lo:lo + n]

    def _affine_shape(self, t: dict) -> tuple[int, int]:
        rows, k = t['shape']
        return rows, k

    def tensor(self, name: str, mode: str = Q4) -> torch.Tensor:
        """Whole tensor as float32 (floating raw tensors converted; integer raw tensors keep their dtype)."""
        t = self.tensors[name]
        if t['storage'] == 'raw':
            data = bytearray(self._plane(t, 'data').tobytes())
            x = torch.frombuffer(data, dtype=DTYPES[t['dtype']]).reshape(t['shape'])
            return x.float() if x.is_floating_point() else x
        rows, k = self._affine_shape(t)
        bits = t['bits']
        q = self._plane(t, 'q').reshape(rows, k * bits // 8)
        s = self._plane(t, 'scale').view('<f2').reshape(rows, k // GROUP)
        b = self._plane(t, 'bias').view('<f2').reshape(rows, k // GROUP)
        out = torch.empty((rows, k), dtype=torch.float32)
        for lo in range(0, rows, 4096):
            sl = slice(lo, min(rows, lo + 4096))
            out[sl] = decode_plane(q[sl], s[sl], b[sl], bits, k, mode)
        return out

    def rows(self, name: str, ids: torch.Tensor) -> torch.Tensor:
        """Selected rows of an affine tensor [n, k] float32 (ids int64, duplicates allowed)."""
        t = self.tensors[name]
        rows, k = self._affine_shape(t)
        bits = t['bits']
        idx = ids.reshape(-1).numpy()
        if idx.size and (idx.min() < 0 or idx.max() >= rows):
            raise IndexError(f'{name}: row id outside [0, {rows})')
        uniq, inv = np.unique(idx, return_inverse=True)
        q = self._plane(t, 'q').reshape(rows, k * bits // 8)[uniq]
        s = self._plane(t, 'scale').view('<f2').reshape(rows, k // GROUP)[uniq]
        b = self._plane(t, 'bias').view('<f2').reshape(rows, k // GROUP)[uniq]
        w = decode_plane(q, s, b, bits, k)
        return w[torch.from_numpy(inv.astype(np.int64))].reshape(*ids.shape, k)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.rows(LM_PREFIX + 'embed_tokens.weight', ids)

    def lm_head(self) -> torch.Tensor:
        return self.tensor('lm_head.weight')

    def layer_tensors(self, idx: int) -> dict[str, torch.Tensor]:
        """Local-name -> float32 tensor for every resident tensor of decoder layer `idx` (PLE table not included)."""
        pre = f'{LM_PREFIX}layers.{idx}.'
        return {n[len(pre):]: self.tensor(n) for n in self.tensors if n.startswith(pre)}

    def mixer_tensors(self) -> dict[str, torch.Tensor]:
        pre = LM_PREFIX + 'hyper_connection_mixer.'
        return {n[len(pre):]: self.tensor(n) for n in self.tensors if n.startswith(pre)}

    # ---- experts and engram -------------------------------------------------------------------------------------
    def experts(self, layer: int) -> ExpertFile:
        if layer not in self._experts:
            ex = self.manifest['experts']
            rec = next(f for f in ex['files'] if f['layer'] == layer and not f.get('mtp'))
            self._experts[layer] = ExpertFile(self.root / rec['file'], ex['geometry'], ex['first_offset'],
                                              rec['blob_crc32'], layer)
        return self._experts[layer]

    def engram(self, layer: int) -> EngramRows:
        if layer not in self._engram:
            ent = next(e for e in self.manifest['engram'] if e['layer'] == layer)
            self._engram[layer] = EngramRows(self.root / ent['file'], ent)
        return self._engram[layer]

    def drop_layer(self, layer: int):
        self._experts.pop(layer, None)
