"""Error-feedback fits of expert codes from the BF16 weights, on what the experts actually see in calibration text.

    python -m phase2.subq4.feedback --pack PACK --config-dir DIR --windows windows.json --bf16 DIR --out DIR \
        --stash DIR --codes g3,g4 [--workers 8]

One forward of the packed model (its own 4-bit experts) over the calibration windows of `phase2.subq4.calib`. In each
layer the inputs of the routed experts are recorded: hidden state x, the experts chosen and their routing weights r.
Then, per expert, with the tokens routed to it:

    gate_up   second moments  sum r^2 x x^T      plus `--prior` times the layer's mean second moments per unit r^2
    down      second moments  sum r^2 h h^T      h = act(gate x) * (up x) from the BF16 gate_up

and `codes.fit_feedback` codes the BF16 weights against them, with scale and bias per group of 64:

    gN    N-bit affine code                                               c * s + b
    glN   N-bit code through one table of levels per expert projection    table[c] * s + b

A `glN` table is `codes.fit_lut`'s for the expert projection, each column weighted by its input second moment, and is
held as fitted while the feedback codes against it.
An expert routed fewer than `--min-tokens` tokens gets the plain per-weight fit instead: too little evidence to steer
by. Stores are written like `phase2.subq4.fit`'s and a stopped run resumes at the first layer a store lacks, but the
forward restarts from layer 0 (streams are not kept).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from transformers.activations import ACT2FN
from phase2.bitplane.pack import GROUP

from . import store
from .codes import FEEDBACK_DAMP, PROJECTIONS, SHRINK, decode_fit, fit_affine, fit_feedback, fit_lut
from .fit import bf16_f32

STASH = ('x', 'index', 'weight', 'prior')


def log(msg: str):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


@dataclass(frozen=True)
class Code:
    name: str
    bits: int
    table: bool         # decode through one table of levels per expert projection


def parse_code(spec: str) -> Code:
    m = re.fullmatch(r'g(l?)([2-4])', spec)
    if not m:
        raise ValueError(f'{spec!r}: expected gN or glN with N in 2-4')
    return Code(spec, int(m[2]), bool(m[1]))


def code_meta(code: Code, experts: int, tensors: dict, fit: dict) -> dict:
    t = {p: {**g, **({'luts': 1} if code.table else {})} for p, g in tensors.items()}
    return {'kind': store.LUT if code.table else store.AFFINE, 'bits': code.bits, 'group': GROUP, 'experts': experts,
            'tensors': t, 'fit': fit, 'layers': [], 'rel_error': {p: {} for p in PROJECTIONS}, 'plain_fit_experts': {}}


def write_stash(stash: Path, layer: int, x: torch.Tensor, index: torch.Tensor, weight: torch.Tensor):
    """Keep one layer's expert inputs for the fit workers: x [T, hidden], experts [T, slots], routing weights."""
    stash.mkdir(parents=True, exist_ok=True)
    mass = (weight.double() ** 2).sum(-1)
    # the layer's mean second moments of x per unit of squared routing weight, in float64 without a float64 copy of x
    prior = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64)
    for i in range(0, x.shape[0], 8192):
        xs = x[i:i + 8192].double() * mass[i:i + 8192].sqrt()[:, None]
        prior += xs.T @ xs
    prior /= mass.sum().clamp_min(1e-30)
    arrays = {'x': x.numpy().astype(np.float32, copy=False), 'index': index.numpy().astype(np.int32, copy=False),
              'weight': weight.numpy().astype(np.float32, copy=False), 'prior': prior.numpy()}
    for name, a in arrays.items():
        np.save(stash / f'layer_{layer:02d}.{name}.npy', a)


def drop_stash(stash: Path, layer: int):
    for name in STASH:
        (stash / f'layer_{layer:02d}.{name}.npy').unlink(missing_ok=True)


_STATE: dict = {}


def _init(state: dict):
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    _STATE.update(state)


def _plain(w: torch.Tensor, code: Code):
    """The per-weight fit -> (codes uint8 [rows, k], scale, bias [rows, k/GROUP], table [1, 2^bits] or None)."""
    rows, k = w.shape
    if code.table:
        c, s, b, lut = fit_lut(w.reshape(1, -1, GROUP), code.bits)
    else:
        (c, s, b), lut = fit_affine(w.reshape(rows, k // GROUP, GROUP), code.bits, shrink=SHRINK), None
    return c.reshape(rows, k), s.reshape(rows, -1), b.reshape(rows, -1), lut


def _steered(w: torch.Tensor, hess: torch.Tensor, code: Code, damp: float):
    """The feedback fit against the input second moments `hess` [k, k] -> the same as `_plain`."""
    rows, k = w.shape
    lut = None
    if code.table:
        col = hess.diagonal().float().clamp_min(1e-30).reshape(1, k // GROUP, GROUP).repeat(1, rows, 1)
        lut = fit_lut(w.reshape(1, -1, GROUP), code.bits, h=col)[3]
    return *fit_feedback(w, hess, code.bits, damp, lut=lut), lut


def _output_error(w: torch.Tensor, w_hat: torch.Tensor, xs: torch.Tensor) -> tuple[float, float]:
    """-> (sum of squared output error, sum of squared output) over the weighted inputs `xs` [n, k]."""
    if xs.shape[0] == 0:
        return 0.0, 0.0
    return (float(((xs @ (w - w_hat).T) ** 2).sum(dtype=torch.float64)),
            float(((xs @ w.T) ** 2).sum(dtype=torch.float64)))


def _fit_expert(job) -> dict:
    """Fit the named codes on one expert -> {(code, projection): (output error, output energy)} and 'plain': bool."""
    layer, e, names = job
    st = _STATE
    stash = {n: np.load(st['stash'] / f'layer_{layer:02d}.{n}.npy', mmap_mode='r') for n in STASH}
    # nonzero scans row by row, so `tok` is ascending and an expert takes at most one slot of a token
    tok, slot = np.nonzero(np.array(stash['index']) == e)
    r = torch.from_numpy(np.array(stash['weight'][tok, slot], dtype=np.float32))
    x = torch.from_numpy(np.array(stash['x'][tok], dtype=np.float32).reshape(-1, st['tensors']['gate_up']['k']))
    plain = tok.size < st['min_tokens']
    w = {}
    for proj in PROJECTIONS:
        t = st['tensors'][proj]
        raw = np.memmap(st['bf16'] / f'layer_{layer:02d}.{proj}.bf16', dtype='<u2', mode='r',
                        shape=(st['experts'], t['rows'], t['k']))
        w[proj] = bf16_f32(np.array(raw[e]))
    xs = x * r[:, None]
    gate, up = F.linear(x, w['gate_up']).chunk(2, dim=-1)
    hs = ACT2FN[st['act']](gate) * up * r[:, None]
    inputs = {'gate_up': xs, 'down': hs}
    hess = {}
    if not plain:
        mass = float((r.double() ** 2).sum())
        hess['gate_up'] = xs.T.double() @ xs.double() + st['prior_weight'] * mass * torch.from_numpy(np.array(stash['prior']))
        hess['down'] = hs.T.double() @ hs.double()
    out: dict = {'plain': plain}
    for code in st['codes']:
        if code.name not in names:
            continue
        for proj in PROJECTIONS:
            fitted = _plain(w[proj], code) if plain else _steered(w[proj], hess[proj], code, st['damp'])
            store.put(st['out'] / code.name, layer, e, proj, *fitted)
            out[code.name, proj] = _output_error(w[proj], decode_fit(*fitted), inputs[proj])
    return out


def fit_layer(pool, state: dict, metas: dict, layer: int, todo: list[str]):
    """Fit one layer's experts from its stash into the stores named `todo` and publish the layer in each."""
    t0 = time.time()
    for name in todo:
        store.create(state['out'] / name, metas[name], layer)
    sums, plain = {}, 0
    for res in pool.imap_unordered(_fit_expert, [(layer, e, todo) for e in range(state['experts'])], chunksize=1):
        plain += res.pop('plain')
        for key, (err, energy) in res.items():
            acc = sums.setdefault(key, [0.0, 0.0])
            acc[0] += err
            acc[1] += energy
    line = []
    for name in todo:
        meta = metas[name]
        for proj in PROJECTIONS:
            err, energy = sums[name, proj]
            meta['rel_error'][proj][str(layer)] = err / energy if energy else 0.0
        meta['plain_fit_experts'][str(layer)] = plain
        meta['layers'] = sorted(meta['layers'] + [layer])
        store.finish(state['out'] / name, meta)
        rel = meta['rel_error']
        line.append(f"{name} {rel['gate_up'][str(layer)]:.5f}/{rel['down'][str(layer)]:.5f}")
    log(f'layer {layer:02d} fitted in {time.time() - t0:.0f}s; {plain} experts by the plain fit; relative output error '
        f'gate_up/down: ' + ', '.join(line))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pack', required=True)
    p.add_argument('--config-dir', required=True)
    p.add_argument('--windows', required=True, help='selection written by phase2.subq4.calib')
    p.add_argument('--bf16', required=True, help='directory of layer_NN.{gate_up,down}.bf16')
    p.add_argument('--out', required=True, help='one store per code is written to OUT/CODE')
    p.add_argument('--stash', required=True, help='scratch directory for one layer of recorded expert inputs at a time')
    p.add_argument('--codes', required=True, help='comma list of gN or glN')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--threads', type=int, default=None, help='torch threads of the forward')
    p.add_argument('--prior', type=float, default=0.05, help="weight of the layer's mean second moments in an expert's")
    p.add_argument('--damp', type=float, default=FEEDBACK_DAMP)
    p.add_argument('--min-tokens', type=int, default=64)
    p.add_argument('--last-layer', type=int, default=None, help='development: stop after this layer')
    p.add_argument('--keep-stash', action='store_true', help="development: leave each layer's recorded inputs in --stash")
    p.add_argument('--cache-gib', type=float, default=3.5, help="decoded 4-bit experts kept during a layer's forward")
    p.add_argument('--anon-limit-gib', type=float, default=7.0, help='stop when the forward process itself holds more')
    args = p.parse_args(argv)

    from phase1.reference import model as ref
    from phase2.bitplane.model import PackedRows, build_layer
    from phase2.bitplane.pack import Pack

    from .kl import CodedExperts, anon_gib, release_heap

    class CheckedRows(PackedRows):
        """The packed engram rows, refusing a row the table file does not hold.

        A pack copied with a sparse engram file reads zeros where a row was not copied, which would decode to a silent
        zero embedding; a stored row is never all zero.
        """

        def forward(self, ids):
            rows = np.unique(ids.reshape(-1).cpu().numpy().astype(np.int64))
            rec = self.table.data[self.table.address(rows)[:, None] + np.arange(self.table.geo['row_bytes'])]
            missing = int((~rec.any(axis=1)).sum())
            if missing:
                raise ValueError(f'engram table lacks {missing} of the {rows.size} rows these windows read')
            return super().forward(ids)

    class Recorder(CodedExperts):
        """The pack's own experts, keeping what each call was given for `tokens` tokens in all."""

        def __init__(self, tokens: int, *a, **k):
            super().__init__(*a, **k)
            self.tokens, self.n, self.seen = tokens, 0, None        # seen: (x, expert index, routing weight)

        def forward(self, hidden_states, top_k_index, top_k_weights):
            if self.seen is None:
                self.seen = (torch.empty(self.tokens, hidden_states.shape[-1]),
                             torch.empty(self.tokens, top_k_index.shape[-1], dtype=torch.int32),
                             torch.empty(self.tokens, top_k_weights.shape[-1]))
            rows = slice(self.n, self.n + hidden_states.shape[0])
            for kept, given in zip(self.seen, (hidden_states, top_k_index, top_k_weights)):
                kept[rows] = given
            self.n = rows.stop
            return super().forward(hidden_states, top_k_index, top_k_weights)

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    cfg = ref.load_text_config(args.config_dir)
    pack = Pack(args.pack)
    doc = json.loads(Path(args.windows).read_text())
    wins = doc['windows']
    bf16, out, stash = Path(args.bf16), Path(args.out), Path(args.stash)
    codes = [parse_code(s) for s in args.codes.split(',') if s]
    hidden, inter = cfg.hidden_size, cfg.moe_intermediate_size
    tensors = {'gate_up': {'rows': 2 * inter, 'k': hidden}, 'down': {'rows': hidden, 'k': inter}}
    last = cfg.num_hidden_layers - 1 if args.last_layer is None else args.last_layer
    fit = {'source': str(bf16.resolve()), 'source_fingerprint': store.bf16_fingerprint(bf16),
           'pack_id': pack.manifest.get('pack_id'), 'windows': str(args.windows),
           'windows_sha256': hashlib.sha256(Path(args.windows).read_bytes()).hexdigest(),
           'tokens': doc['tokens'], 'prior': args.prior, 'damp': args.damp,
           'min_tokens': args.min_tokens, 'shrink': list(SHRINK),
           'argv': sys.argv[1:] if argv is None else list(argv)}
    check_keys = ('source', 'source_fingerprint', 'pack_id', 'windows', 'windows_sha256',
                  'tokens', 'prior', 'damp', 'min_tokens', 'shrink')
    metas = {}
    for code in codes:
        name = code.name
        expected = code_meta(code, cfg.num_experts, tensors, fit)
        metas[name] = store.read_meta(out / name) or expected
        existing = metas[name]
        if (existing.get('experts') != expected['experts'] or existing.get('tensors') != expected['tensors'] or
                any(existing['fit'].get(k) != fit.get(k) for k in check_keys)):
            raise ValueError(f'{out / name}: already fitted with other inputs or settings')

    ids = {w['name']: torch.tensor([w['ids']]) for w in wins}
    embeds = {n: pack.embed(i) for n, i in ids.items()}
    rotary = ref.make_rotary(cfg)
    ctx = {n: ref.build_context(cfg, rotary, ids[n], embeds[n]) for n in ids}
    # the streams of all windows (hc_count hidden states per token) live in files, so they cost page cache, not anon
    stash.mkdir(parents=True, exist_ok=True)
    streams = {}
    stream_paths = []
    for i, n in enumerate(ids):
        h = ref.initial_stream(embeds[n], cfg.hc_count)
        path = stash / f'stream_{os.getpid()}_{i:03d}.npy'
        stream_paths.append(path)
        streams[n] = torch.from_numpy(np.lib.format.open_memmap(path, mode='w+',
                                                                 dtype=np.float32, shape=tuple(h.shape)))
        streams[n].copy_(h)
    del embeds, h
    log(f'{len(wins)} windows, {doc["tokens"]} tokens, codes {[c.name for c in codes]}, layers 0-{last}')
    state = {'bf16': bf16, 'out': out, 'stash': stash, 'experts': cfg.num_experts, 'tensors': tensors, 'codes': codes,
             'prior_weight': args.prior, 'damp': args.damp, 'min_tokens': args.min_tokens, 'act': cfg.hidden_act}
    with mp.get_context('spawn').Pool(args.workers, _init, (state,)) as pool:
        for idx in range(last + 1):
            t0 = time.time()
            layer = build_layer(cfg, pack, idx)
            rec = layer.mlp.experts = Recorder(doc['tokens'], cfg, layer.mlp.experts.store,
                                               int(args.cache_gib * 2 ** 30))
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding = CheckedRows(layer.ple.ple_embedding.ngram_embedding.table)
            for n in ids:
                h = ref.run_layer(layer, streams[n], ctx[n])
                if not torch.isfinite(h).all():
                    raise FloatingPointError(f'non-finite stream: layer {idx} window {n}')
                streams[n].copy_(h)
            if rec.n != doc['tokens']:
                raise RuntimeError(f'layer {idx}: the experts saw {rec.n} tokens of {doc["tokens"]}')
            todo = [c.name for c in codes if idx not in metas[c.name]['layers']]
            x, index, weight = rec.seen
            del layer, rec, h                           # the decoded 4-bit experts go before the fit workers start
            pack.drop_layer(idx)
            if todo:
                write_stash(stash, idx, x, index, weight)
            del x, index, weight
            release_heap()
            anon = anon_gib()
            log(f'layer {idx:02d} forward in {time.time() - t0:.0f}s, anon {anon:.1f} GiB')
            if anon > args.anon_limit_gib:
                raise MemoryError(f'anonymous memory {anon:.1f} GiB over --anon-limit-gib {args.anon_limit_gib}')
            if todo:
                fit_layer(pool, state, metas, idx, todo)
                if not args.keep_stash:
                    drop_stash(stash, idx)
    streams.clear()
    for path in stream_paths:
        path.unlink(missing_ok=True)
    print('FEEDBACK_DONE', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
