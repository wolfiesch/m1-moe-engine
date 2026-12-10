"""Candidate expert codes fitted from the BF16 weights, kept beside the pack as one directory of .npy planes.

    meta.json                      format, kind, bits, experts, tensor geometry, the layers present, fit provenance
    layer_NN.PROJ.q.npy            uint8 [experts, rows, k/2]       codes, two per byte, element j at bit 4 * (j % 2)
    layer_NN.PROJ.s.npy, .b.npy    fp16  [experts, rows, k/GROUP]   scale and bias of each group of 64 along a row
    layer_NN.PROJ.lut.npy          fp16  [experts, luts, 2^bits]    kind `lut` only: luts is 1 (one table for the expert
                                                                    projection) or rows (one table per row)

A weight with code c decodes to `c * s + b` (kind `affine`) or `lut[c] * s + b` (kind `lut`). gate_up rows are in
checkpoint order [gate; up]. A code narrower than 4 bits still occupies a nibble here; `Store.code_bytes` counts it at
`bits` per weight, the size a pack would store.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from numpy.lib.format import open_memmap

from phase2.bitplane.pack import GROUP, unpack_codes

from .codes import PROJECTIONS, decode_fit

FORMAT = 'm1-subq4-store-v1'
AFFINE, LUT = 'affine', 'lut'


def _path(root, layer: int, proj: str, plane: str) -> Path:
    return Path(root) / f'layer_{layer:02d}.{proj}.{plane}.npy'


def plane_shapes(meta: dict, proj: str) -> dict[str, tuple[tuple[int, ...], str]]:
    t, n = meta['tensors'][proj], meta['experts']
    shapes = {'q': ((n, t['rows'], t['k'] // 2), 'u1'), 's': ((n, t['rows'], t['k'] // GROUP), '<f2'),
              'b': ((n, t['rows'], t['k'] // GROUP), '<f2')}
    if meta['kind'] == LUT:
        shapes['lut'] = ((n, t['luts'], 1 << meta['bits']), '<f2')
    return shapes


def create(root, meta: dict, layer: int):
    """Allocate one layer's planes, zero-filled; `put` fills them one expert projection at a time."""
    Path(root).mkdir(parents=True, exist_ok=True)
    for proj in PROJECTIONS:
        for plane, (shape, dtype) in plane_shapes(meta, proj).items():
            open_memmap(_path(root, layer, proj, plane), mode='w+', dtype=dtype, shape=shape).flush()


def put(root, layer: int, e: int, proj: str, codes: torch.Tensor, s: torch.Tensor, b: torch.Tensor,
        lut: torch.Tensor | None = None):
    """Store one expert projection: codes uint8 [rows, k], scale/bias [rows, k/GROUP], table [luts, 2^bits] or None."""
    planes = {'q': codes[:, 0::2] | codes[:, 1::2] << 4, 's': s, 'b': b}
    if lut is not None:
        planes['lut'] = lut
    for plane, value in planes.items():
        m = np.load(_path(root, layer, proj, plane), mmap_mode='r+')
        m[e] = value.numpy()
        m.flush()


def finish(root, meta: dict):
    """Publish the store: `meta['layers']` names the layers whose planes are complete."""
    tmp = Path(root) / 'meta.json.tmp'
    tmp.write_text(json.dumps({'format': FORMAT, **meta}, indent=1))
    tmp.replace(Path(root) / 'meta.json')


def read_meta(root) -> dict | None:
    path = Path(root) / 'meta.json'
    if not path.exists():
        return None
    meta = json.loads(path.read_text())
    if meta.get('format') != FORMAT:
        raise ValueError(f'{path}: not a {FORMAT} store')
    return meta


class Store:
    def __init__(self, root):
        self.root, self.meta = Path(root), read_meta(root)
        if self.meta is None:
            raise FileNotFoundError(f'{root}: no meta.json, the fit did not publish a store here')
        self.kind, self.bits = self.meta['kind'], self.meta['bits']
        self._layer, self._planes = None, {}

    def code_bytes(self, proj: str) -> int:
        """Bytes one expert stores for this projection's code: `bits` per weight plus its fp16 tables."""
        t = self.meta['tensors'][proj]
        return t['rows'] * t['k'] * self.bits // 8 + (t['luts'] * (2 << self.bits) if self.kind == LUT else 0)

    def weight(self, layer: int, e: int, proj: str) -> torch.Tensor:
        """float32 [rows, k] of one expert projection; gate_up in checkpoint order [gate; up]."""
        if layer not in self.meta['layers']:
            raise KeyError(f'{self.root}: layer {layer} is not fitted (has {self.meta["layers"]})')
        if self._layer != layer:
            self._layer, self._planes = layer, {}

        def plane(name: str) -> np.ndarray:
            if (proj, name) not in self._planes:
                self._planes[proj, name] = np.load(_path(self.root, layer, proj, name), mmap_mode='r')
            return self._planes[proj, name][e]

        def f32(name: str) -> torch.Tensor:
            return torch.from_numpy(np.array(plane(name))).float()

        codes = unpack_codes(plane('q'), 4, self.meta['tensors'][proj]['k'])
        return decode_fit(codes, f32('s'), f32('b'), f32('lut') if self.kind == LUT else None)


def split_gate_up(hi: np.ndarray, lo: np.ndarray, geom: dict) -> torch.Tensor:
    """gate_up float32 [2*inter, hidden] in checkpoint order [gate; up] from one expert's v3 split hi record and lo blob.

    The kernel's low-hit arithmetic, read from the wire bytes alone: `(4 * hi2 + 2 * lo1 + 0.5) * scale + bias`, with
    element j of a row at bit 2 * (j % 4) of hi byte j // 4 and bit j % 8 of lo byte j // 8, fp16 scale and bias per
    group of 64, and packed rows interleaving gate and up.
    """
    t = geom['tensors']['gate_up']
    rows, k = t['rows'], t['cols']

    def plane(buf, name, dtype):
        off, n = t[name]
        return np.frombuffer(buf, dtype=dtype, count=n // np.dtype(dtype).itemsize, offset=off).reshape(rows, -1)

    hi2 = (plane(hi, 'hi', 'u1')[:, :, None] >> np.arange(0, 8, 2, dtype=np.uint8) & 3).reshape(rows, k)
    lo1 = np.unpackbits(plane(lo, 'lo', 'u1'), axis=1, bitorder='little')
    v = torch.from_numpy((4 * hi2 + 2 * lo1).astype(np.float32) + 0.5).reshape(rows, k // GROUP, GROUP)
    s, b = (torch.from_numpy(plane(hi, name, '<f2').astype(np.float32))[:, :, None] for name in ('scale', 'bias'))
    w = (v * s + b).reshape(rows, k)
    return torch.cat((w[0::2], w[1::2]))


class SplitStore:
    """A fitted split sidecar (`phase1/pack/split.py convert --gate-up-fit`, wire v3 or v4) as a gate_up code.

    What the engine decodes. A v4 split holds the fitted gate_up only in the main layers below its `fit_layers`.
    """

    def __init__(self, root):
        self.root = Path(root)
        m = json.loads((self.root / 'split_manifest.json').read_text())
        if m.get('format_version') not in (3, 4) or not m.get('complete'):
            raise ValueError(f'{root}: not a complete v3 or v4 split')
        self.fit_layers = m.get('fit_layers')
        self.geom = m['geometry']
        self.files = {e['layer']: e for e in m['layers'] if not e['mtp']}
        self._layer, self._maps = None, None

    def code_bytes(self, proj: str) -> int:
        if proj != 'gate_up':
            raise KeyError(f'{self.root}: a fitted split codes gate_up only; down is the base pack')
        t = self.geom['tensors'][proj]
        return t['hi'][1] + t['lo'][1]

    def weight(self, layer: int, e: int, proj: str) -> torch.Tensor:
        self.code_bytes(proj)
        if self.fit_layers is not None and layer >= self.fit_layers:
            last = self.fit_layers - 1
            raise KeyError(f'{self.root}: layer {layer} keeps the base gate_up (fit_layers {self.fit_layers}); '
                           f'limit the arm to the fitted layers, e.g. NAME/gu@0-{last}')
        entry = self.files.get(layer)
        if entry is None or e not in entry['expert_ids']:
            raise KeyError(f'{self.root}: layer {layer} expert {e} is not in the split')
        if self._layer != layer:
            self._layer = layer
            self._maps = tuple(np.memmap(self.root / entry[f'{kind}_file'], dtype=np.uint8, mode='r') for kind in ('hi', 'lo'))
        records = (m[g['first'] + e * g['stride']:][:g[size]] for m, g, size in zip(
            self._maps, (self.geom['hi'], self.geom['lo']), ('record_bytes', 'blob_bytes')))
        return split_gate_up(*records, self.geom)
