"""Fit candidate expert codes from the BF16 routed-expert weights; writes one candidate store (`store.py`) per code.

    python -m phase2.subq4.fit --bf16 DIR --hidden 2048 --inter 512 --out DIR --codes b4,b3,l3,lr3 [--imatrix NPZ]

`--bf16` holds the checkpoint's expert tensors as raw little-endian BF16: `layer_NN.gate_up.bf16` [experts, 2*inter,
hidden] with rows [gate; up], and `layer_NN.down.bf16` [experts, hidden, inter]. Codes, all with one fp16 scale and bias
per group of 64 weights along a row:

    bN    N-bit affine code                                              c * s + b
    lN    N-bit code through one table of levels per expert projection   table[c] * s + b
    lrN   the same with one table per row

With `--imatrix` (H_gu [layers, experts, hidden], H_dn [layers, experts, inter]) each weight's squared error is weighted
by its input column's importance. Layers a store already holds are skipped, so a stopped run resumes.
"""
from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from phase2.bitplane.pack import GROUP

from . import store
from .codes import PROJECTIONS, SHRINK, decode_fit, fit_affine, fit_lut

IMPORTANCE = {'gate_up': 'H_gu', 'down': 'H_dn'}
# an input column's importance is floored at this fraction of the expert's mean, as the pack's own solver does
IMPORTANCE_FLOOR = 1e-8


@dataclass(frozen=True)
class Code:
    name: str
    kind: str
    bits: int
    per_row: bool

    def meta(self, experts: int, tensors: dict, fit: dict) -> dict:
        t = {p: {**g, **({'luts': g['rows'] if self.per_row else 1} if self.kind == store.LUT else {})}
             for p, g in tensors.items()}
        return {'kind': self.kind, 'bits': self.bits, 'group': GROUP, 'experts': experts, 'tensors': t, 'fit': fit,
                'layers': [], 'rel_error': {p: {} for p in PROJECTIONS}}


def parse_code(spec: str) -> Code:
    m = re.fullmatch(r'(b|l|lr)([2-4])', spec)
    if not m:
        raise ValueError(f'{spec!r}: expected bN, lN or lrN with N in 2-4')
    return Code(spec, store.AFFINE if m[1] == 'b' else store.LUT, int(m[2]), m[1] == 'lr')


def bf16_f32(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy((a.astype(np.uint32) << 16).view(np.float32))


def fit_projection(w: torch.Tensor, code: Code, h: torch.Tensor | None):
    """float32 [rows, k], importance [k] or None -> (codes uint8 [rows, k], scale, bias [rows, k/GROUP], table or None)."""
    rows, k = w.shape
    g = w.reshape(rows, k // GROUP, GROUP)
    hg = None if h is None else h.reshape(1, k // GROUP, GROUP)
    if code.kind == store.AFFINE:
        c, s, b = fit_affine(g, code.bits, h=hg, shrink=SHRINK)
        lut = None
    elif code.per_row:
        c, s, b, lut = fit_lut(g, code.bits, h=hg)
    else:
        c, s, b, lut = fit_lut(g.reshape(1, -1, GROUP), code.bits,
                               h=None if hg is None else hg.expand_as(g).reshape(1, -1, GROUP))
    return c.reshape(rows, k), s.reshape(rows, -1), b.reshape(rows, -1), lut


_STATE: dict = {}


def _init(state: dict):
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    _STATE.update(state)


def _fit_expert(job) -> dict:
    """Fit the named codes on one expert and store them -> {(code, projection): (weighted squared error, energy)}."""
    layer, e, names, importance = job
    out = {}
    for proj in PROJECTIONS:
        t = _STATE['tensors'][proj]
        raw = np.memmap(_STATE['bf16'] / f'layer_{layer:02d}.{proj}.bf16', dtype='<u2', mode='r',
                        shape=(_STATE['experts'], t['rows'], t['k']))
        w = bf16_f32(np.array(raw[e]))
        h = None if importance is None else torch.from_numpy(importance[proj])
        hw = 1.0 if h is None else h
        energy = float((w * w * hw).sum(dtype=torch.float64))
        for code in (c for c in _STATE['codes'] if c.name in names):
            c, s, b, lut = fit_projection(w, code, h)
            store.put(_STATE['out'] / code.name, layer, e, proj, c, s, b, lut)
            err = (decode_fit(c, s, b, lut) - w) ** 2 * hw
            out[code.name, proj] = (float(err.sum(dtype=torch.float64)), energy)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--bf16', required=True, help='directory of layer_NN.{gate_up,down}.bf16')
    p.add_argument('--hidden', type=int, required=True)
    p.add_argument('--inter', type=int, required=True)
    p.add_argument('--out', required=True, help='one store per code is written to OUT/CODE')
    p.add_argument('--codes', required=True, help='comma list of bN, lN, lrN')
    p.add_argument('--imatrix', help='npz with H_gu and H_dn: per-input-column importance')
    p.add_argument('--layers', help='FIRST-LAST; default every layer --bf16 holds')
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args(argv)
    bf16, out = Path(args.bf16), Path(args.out)
    codes = [parse_code(s) for s in args.codes.split(',') if s]
    tensors = {'gate_up': {'rows': 2 * args.inter, 'k': args.hidden}, 'down': {'rows': args.hidden, 'k': args.inter}}
    if args.layers:
        first, _, last = args.layers.partition('-')
        layers = list(range(int(first), int(last or first) + 1))
    else:
        layers = sorted(int(f.name[6:8]) for f in bf16.glob('layer_??.down.bf16')
                        if (bf16 / f.name.replace('down', 'gate_up')).exists())
    per_expert = 2 * tensors['down']['rows'] * tensors['down']['k']
    experts, rem = divmod((bf16 / f'layer_{layers[0]:02d}.down.bf16').stat().st_size, per_expert)
    if rem:
        raise ValueError(f'{bf16}: down tensor is not a whole number of [{args.hidden}, {args.inter}] experts')
    importance = None
    if args.imatrix:
        with np.load(args.imatrix) as z:
            importance = {proj: z[key].astype(np.float32) for proj, key in IMPORTANCE.items()}
        for a in importance.values():
            np.maximum(a, IMPORTANCE_FLOOR * a.mean(-1, keepdims=True), out=a)
    imatrix_sha = hashlib.sha256(Path(args.imatrix).read_bytes()).hexdigest() if args.imatrix else None
    fit = {'source': str(bf16.resolve()), 'source_fingerprint': store.bf16_fingerprint(bf16),
           'imatrix': args.imatrix, 'imatrix_sha256': imatrix_sha, 'shrink': list(SHRINK),
           'argv': sys.argv[1:] if argv is None else list(argv)}
    check_keys = ('source', 'source_fingerprint', 'imatrix', 'imatrix_sha256', 'shrink')
    metas = {}
    for c in codes:
        expected = c.meta(experts, tensors, fit)
        metas[c.name] = store.read_meta(out / c.name) or expected
        existing = metas[c.name]
        if (existing.get('experts') != expected['experts'] or existing.get('tensors') != expected['tensors'] or
                any(existing['fit'].get(k) != fit.get(k) for k in check_keys)):
            raise ValueError(f'{out / c.name}: already fitted with different inputs or settings')
    state = {'bf16': bf16, 'out': out, 'experts': experts, 'tensors': tensors, 'codes': codes}
    with mp.get_context('spawn').Pool(args.workers, _init, (state,)) as pool:
        for layer in layers:
            todo = [c for c in codes if layer not in metas[c.name]['layers']]
            if not todo:
                continue
            t0 = time.time()
            for c in todo:
                store.create(out / c.name, metas[c.name], layer)
            names = [c.name for c in todo]
            jobs = [(layer, e, names, importance and {proj: a[layer, e] for proj, a in importance.items()})
                    for e in range(experts)]
            sums: dict = {}
            for res in pool.imap_unordered(_fit_expert, jobs, chunksize=2):
                for key, (err, energy) in res.items():
                    acc = sums.setdefault(key, [0.0, 0.0])
                    acc[0] += err
                    acc[1] += energy
            line = []
            for c in todo:
                meta = metas[c.name]
                for proj in PROJECTIONS:
                    err, energy = sums[c.name, proj]
                    meta['rel_error'][proj][str(layer)] = err / energy
                meta['layers'] = sorted(meta['layers'] + [layer])
                store.finish(out / c.name, meta)
                rel = meta['rel_error']
                line.append(f"{c.name} {rel['gate_up'][str(layer)]:.5f}/{rel['down'][str(layer)]:.5f}")
            print(f'[{time.strftime("%H:%M:%S")}] layer {layer:02d} in {time.time() - t0:.0f}s; '
                  f'relative error gate_up/down: ' + ', '.join(line), flush=True)
    print('FIT_DONE', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
