"""KL of candidate sub-4-bit expert codes on the packed 40-layer target, against the BF16 golden logits.

Each arm runs the whole CPU fp32 forward of `phase2.bitplane` with every routed expert decoded under that arm's code
(`codes.py`); routing is the arm's own, resident tensors are the pack's. Needs only the golden's `final.safetensors`
(logits at the eval positions) and `prompts.json`, not the per-layer golden.

    python -m phase2.subq4.kl --pack PACK --golden-final final.safetensors --prompts prompts.json \
        --config-dir DIR --out OUT --arms q4,n3,r3,r3/gu,r3/dn,r3@0-19,r3@20-39,r2

`--store NAME=DIR` (repeatable) adds a candidate store written by `phase2.subq4.fit`; NAME is then a code an arm can
name, e.g. `--store b3=fits/b3 --arms q4,b3,b3/gu`. `--split NAME=DIR` adds a v3 split sidecar of this pack the same
way, decoded from its bytes as the engine does; it codes gate_up only, so name it as `NAME/gu`.

Scores per arm: macro KL(golden || arm) (mean over prompts of the per-prompt mean), the added KL against the q4 arm with
a paired prompt bootstrap, top-1 agreement with the golden, and the PLAN P2 tolerances of `phase2.bitplane.report`.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn
from transformers.activations import ACT2FN

from phase1.reference import model as ref
from phase1.reference.metrics import kl_from_logp, log_softmax64
from phase2.bitplane.model import build_layer, build_mixer
from phase2.bitplane.pack import GROUP, ExpertFile, Pack, unpack_codes
from phase2.bitplane.report import GATE, _bootstrap

from .codes import BITS, PROJECTIONS, Q4, WEIGHTED, Arm, decode, parse_arm
from .store import SplitStore, Store

FORMAT = 'm1-subq4-kl-v1'
LOGIT_CHUNK = 64


def log(msg: str):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def anon_gib() -> float:
    """Anonymous resident memory of this process; mapped pack, store and stream files are page cache and not counted.

    Where /proc is missing (macOS) this is the peak RSS instead.
    """
    try:
        status = Path('/proc/self/status').read_text()
    except OSError:
        return ref.rss_gib()
    return int(re.search(r'RssAnon:\s+(\d+)', status)[1]) / 2 ** 20


def release_heap():
    """Hand freed heap back to the OS: glibc otherwise keeps a dropped layer's decoded experts and anon never falls."""
    trim = getattr(ctypes.CDLL(None), 'malloc_trim', None)       # glibc only
    if trim:
        trim(0)


class CodedExperts(nn.Module):
    """Eager routed-expert loop (same arithmetic as `MissExperts`) with one code per expert projection.

    Decoded weights of every code used in the layer stay cached up to `cache_bytes`; past it, the codes the current
    `modes` do not name are dropped.
    """

    def __init__(self, cfg, store: ExpertFile, cache_bytes: int, importance: dict[str, np.ndarray] | None = None,
                 fitted: dict[str, Store] | None = None, layer: int = 0):
        super().__init__()
        if store.geo['bits'] != 4:
            raise ValueError('candidate codes are defined on 4-bit expert planes')
        self.store, self.num_experts, self.act_fn = store, cfg.num_experts, ACT2FN[cfg.hidden_act]
        self.cache_bytes, self.used = cache_bytes, 0
        self.cache: dict[tuple[str, str], dict[int, torch.Tensor]] = {}
        self.modes = {p: Q4 for p in PROJECTIONS}
        self.importance = importance        # per projection: [experts, input columns], for the weighted refits
        self.fitted, self.layer = fitted or {}, layer       # candidate stores by code name; this module's layer index

    def weight(self, e: int, proj: str) -> torch.Tensor:
        """gate_up [2*inter, hidden] in HF order [gate; up], or down [hidden, inter], float32."""
        mode = self.modes[proj]
        c = self.cache.setdefault((proj, mode), {})
        if e not in c:
            if mode in self.fitted:
                w = self.fitted[mode].weight(self.layer, e, proj)
            else:
                b, t = self.store.blob(e), self.store.geo['tensors'][proj]
                rows, k = t['rows'], t['k']
                q, s, bias = (b[lo:lo + n] for lo, n in (t['planes'][name] for name in ('q', 'scale', 'bias')))
                w = decode(unpack_codes(q.reshape(rows, k // 2), 4, k), s.view('<f2').reshape(rows, k // GROUP),
                           bias.view('<f2').reshape(rows, k // GROUP), mode,
                           None if self.importance is None else self.importance[proj][e])
                w = torch.cat((w[0::2], w[1::2])) if proj == 'gate_up' else w
            if self.used + w.numel() * 4 > self.cache_bytes:
                for key in [key for key in self.cache if key not in set(self.modes.items())]:
                    self.used -= sum(x.numel() * 4 for x in self.cache.pop(key).values())
            c[e] = w
            self.used += w.numel() * 4
        return c[e]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        k = top_k_index.shape[1]
        out = torch.zeros_like(hidden_states)
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.num_experts)
        ends = counts.cumsum(0)
        for e in counts.nonzero().flatten().tolist():
            sel = order[int(ends[e] - counts[e]):int(ends[e])]
            tok, pos = sel // k, sel % k
            gate, up = F.linear(hidden_states[tok], self.weight(e, 'gate_up')).chunk(2, dim=-1)
            cur = F.linear(self.act_fn(gate) * up, self.weight(e, 'down')) * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, cur.to(out.dtype))
        return out


def run_layers(args, cfg, pack: Pack, prompts: list[dict], arms: list[Arm], importance: dict | None,
               stores: dict[str, Store]) -> dict:
    names = [p['name'] for p in prompts]
    ids = {p['name']: torch.tensor([p['ids']]) for p in prompts}
    embeds = {n: pack.embed(ids[n]) for n in names}
    ctx = {n: ref.build_context(cfg, ref.make_rotary(cfg), ids[n], embeds[n]) for n in names}
    streams = {a.id: {n: ref.initial_stream(embeds[n], cfg.hc_count) for n in names} for a in arms}
    del embeds
    log(f'{len(names)} prompts, {sum(len(p["ids"]) for p in prompts)} tokens, {len(arms)} arms')
    for idx in range(cfg.num_hidden_layers):
        t0 = time.time()
        layer = build_layer(cfg, pack, idx)
        ex = layer.mlp.experts = CodedExperts(cfg, layer.mlp.experts.store, int(args.cache_gib * 2 ** 30),
                                              importance and {p: importance[p][idx] for p in PROJECTIONS}, stores, idx)
        for a in arms:
            ex.modes = a.modes(idx)
            for n in names:
                h = ref.run_layer(layer, streams[a.id][n], ctx[n])
                if not torch.isfinite(h).all():
                    raise FloatingPointError(f'non-finite stream: arm {a.id} layer {idx} prompt {n}')
                streams[a.id][n] = h
        del layer, ex
        pack.drop_layer(idx)
        release_heap()
        anon = anon_gib()
        log(f'layer {idx} done in {time.time() - t0:.1f}s, anon {anon:.1f} GiB')
        if anon > args.anon_limit_gib:
            raise MemoryError(f'anonymous memory {anon:.1f} GiB over --anon-limit-gib {args.anon_limit_gib}')
    return streams


def score(args, cfg, pack: Pack, prompts: list[dict], arms: list[Arm], streams: dict) -> dict[str, np.ndarray]:
    """-> per-position arrays `kl/ARM/PROMPT` and `top1/ARM/PROMPT` at the eval positions."""
    mixer, head = build_mixer(cfg, pack), pack.lm_head()
    arrays: dict[str, np.ndarray] = {}
    with safe_open(args.golden_final, 'pt') as gold:
        for p in prompts:
            n, pos = p['name'], torch.tensor(p['eval_positions'], dtype=torch.long)
            if gold.get_tensor(f'{n}/eval_positions').tolist() != p['eval_positions']:
                raise ValueError(f'{n}: golden eval positions differ from the prompts file')
            glog = gold.get_tensor(f'{n}/logits')
            mix = {a.id: mixer(streams[a.id][n])[0] for a in arms}
            kl = {a.id: np.empty(pos.numel()) for a in arms}
            top1 = {a.id: np.empty(pos.numel(), dtype=bool) for a in arms}
            for lo in range(0, pos.numel(), LOGIT_CHUNK):
                sl = slice(lo, lo + LOGIT_CHUNK)
                lp_g = log_softmax64(glog[sl].float())
                for a in arms:
                    lp = log_softmax64(F.linear(mix[a.id][pos[sl]], head))
                    kl[a.id][sl] = kl_from_logp(lp_g, lp).numpy()
                    top1[a.id][sl] = (lp.argmax(-1) == lp_g.argmax(-1)).numpy()
            for a in arms:
                arrays[f'kl/{a.id}/{n}'], arrays[f'top1/{a.id}/{n}'] = kl[a.id], top1[a.id]
            log(f'scored {n} ({pos.numel()} eval positions)')
    return arrays


def summarize(arrays: dict[str, np.ndarray], prompts: list[dict], arms: list[Arm], layers: int, n_boot: int) -> dict:
    names = [p['name'] for p in prompts]
    per = {a.id: {k: np.array([arrays[f'{k}/{a.id}/{n}'].mean() for n in names]) for k in ('kl', 'top1')} for a in arms}
    base, rows = per[arms[0].id], []
    for a in arms:
        delta = per[a.id]['kl'] - base['kl']
        boot = _bootstrap(delta, n_boot) if a is not arms[0] else {}
        worst = int(delta.argmax())
        drop = 100 * float(base['top1'].mean() - per[a.id]['top1'].mean())
        row = {'arm': a.id, 'expert_bytes': a.expert_bytes(layers), 'macro_kl': float(per[a.id]['kl'].mean()),
               'pooled_kl': float(np.concatenate([arrays[f'kl/{a.id}/{n}'] for n in names]).mean()),
               'macro_top1': float(per[a.id]['top1'].mean()), 'added_kl_macro': float(delta.mean()),
               'added_kl_ci95': boot.get('ci95'), 'worst_prompt': names[worst], 'worst_prompt_added_kl': float(delta[worst]),
               'macro_top1_drop_pp': drop, 'per_prompt_kl': dict(zip(names, per[a.id]['kl'].tolist()))}
        if boot:
            row['p2_checks'] = {'added_kl_ci95_upper': boot['ci95'][1] <= GATE['added_kl_ci95_upper_max'],
                                'worst_prompt_added_kl': row['worst_prompt_added_kl'] <= GATE['worst_prompt_added_kl_max'],
                                'macro_top1_drop_pp': drop <= GATE['macro_top1_drop_pp_max']}
        rows.append(row)
    return {'format': FORMAT, 'p2_tolerances': GATE, 'bootstrap_resamples': n_boot, 'eval_positions':
            int(sum(arrays[f'kl/{arms[0].id}/{n}'].size for n in names)), 'prompts': len(names), 'arms': rows}


def render_md(rep: dict) -> str:
    out = [f"# Sub-4-bit expert codes: KL against the BF16 golden\n\nPack `{rep['pack_id']}`, {rep['prompts']} prompts, "
           f"{rep['eval_positions']} eval positions, torch {rep['torch']}, {rep['elapsed_s']} s.\n",
           '| arm | MB/expert | macro KL | added KL vs q4 | added CI95 | worst prompt added | top-1 vs golden | top-1 drop (pp) | P2 tolerances |',
           '|---|---:|---:|---:|---|---:|---:|---:|---|']
    for r in rep['arms']:
        ci = '-' if not r['added_kl_ci95'] else f"[{r['added_kl_ci95'][0]:.4f}, {r['added_kl_ci95'][1]:.4f}]"
        p2 = '-' if 'p2_checks' not in r else 'pass' if all(r['p2_checks'].values()) else 'fail'
        out.append(f"| {r['arm']} | {r['expert_bytes'] / 1e6:.3f} | {r['macro_kl']:.5f} | {r['added_kl_macro']:+.5f} | {ci} | "
                   f"{r['worst_prompt_added_kl']:+.4f} ({r['worst_prompt']}) | {r['macro_top1']:.4f} | "
                   f"{r['macro_top1_drop_pp']:+.2f} | {p2} |")
    return '\n'.join(out) + '\n'


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pack', required=True, help='pack directory (manifest.json, resident.bin, experts/, engram/)')
    p.add_argument('--golden-final', required=True, help="the golden's final.safetensors")
    p.add_argument('--prompts', required=True, help="the golden's prompts.json")
    p.add_argument('--config-dir', required=True, help='directory holding the pinned config.json')
    p.add_argument('--out', required=True)
    p.add_argument('--arms', required=True, help='comma list of MODE[/gu|/dn][@FIRST-LAST], q4 first')
    p.add_argument('--threads', type=int, default=None)
    p.add_argument('--anon-limit-gib', type=float, default=10.5)
    p.add_argument('--cache-gib', type=float, default=6.5, help='decoded-expert cache kept across arms within a layer')
    p.add_argument('--imatrix', help='npz with H_gu [layers, experts, hidden] and H_dn [layers, experts, inter]: the '
                                     'per-input-column importance the w3 and w2 arms need')
    p.add_argument('--store', action='append', default=[], metavar='NAME=DIR',
                   help='candidate store of phase2.subq4.fit, usable as the code NAME in --arms; repeatable')
    p.add_argument('--split', action='append', default=[], metavar='NAME=DIR',
                   help='v3 split sidecar of --pack, usable as the gate_up code NAME/gu in --arms; repeatable')
    p.add_argument('--bootstrap', type=int, default=10000)
    p.add_argument('--prompt-names', default='', help='development: comma list of prompt names to keep')
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    cfg = ref.load_text_config(args.config_dir)
    pack = Pack(args.pack)
    keep = [n for n in args.prompt_names.split(',') if n]
    prompts = [q for q in json.loads(Path(args.prompts).read_text())['prompts'] if not keep or q['name'] in keep]
    stores = {name: Store(root) for name, _, root in (s.partition('=') for s in args.store)}
    for name, _, root in (s.partition('=') for s in args.split):
        stores[name] = SplitStore(root)
        base = {f['layer']: f['sha256'] for f in pack.manifest['experts']['files'] if not f['mtp']}
        if any(base.get(layer) != e['base_file_sha256'] for layer, e in stores[name].files.items()):
            raise ValueError(f"--split {name}: its down planes are not this pack's expert files")
    if set(stores) & set(BITS):
        raise ValueError(f'--store names must not be built-in codes: {sorted(set(stores) & set(BITS))}')
    arms = [parse_arm(s.strip(), cfg.num_hidden_layers, stores) for s in args.arms.split(',') if s.strip()]
    if arms[0].id != Q4 or len({a.id for a in arms}) != len(arms):
        raise ValueError('--arms must start with q4 and not repeat')
    if any(m in WEIGHTED for a in arms for m in a.coded) and not args.imatrix:
        raise ValueError('w3 and w2 arms need --imatrix')
    importance = None
    if args.imatrix:
        with np.load(args.imatrix) as z:
            importance = {'gate_up': z['H_gu'], 'down': z['H_dn']}
    t0 = time.time()
    arrays = score(args, cfg, pack, prompts, arms, run_layers(args, cfg, pack, prompts, arms, importance, stores))
    np.savez(out / 'final.npz', **arrays)
    rep = summarize(arrays, prompts, arms, cfg.num_hidden_layers, args.bootstrap)
    rep.update(pack_id=pack.manifest['pack_id'], torch=torch.__version__, threads=torch.get_num_threads(),
               elapsed_s=round(time.time() - t0, 1), argv=sys.argv[1:] if argv is None else list(argv))
    (out / 'results.json').write_text(json.dumps(rep, indent=1))
    (out / 'results.md').write_text(render_md(rep))
    log(f'complete; results in {out}/results.md')
    return 0


if __name__ == '__main__':
    sys.exit(main())
