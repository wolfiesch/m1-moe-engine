"""Bit-plane miss experiment: the 40-layer packed target, exact q4 versus served-from-hi2 misses, against the BF16 golden.

    python -m phase2.bitplane.run --pack PACK --golden REFERENCE_OUT --out OUT --config-dir DIR
        [--variants q4,rank:0.25,rank:0.96,rank:1,uniform:0.03125,uniform:0.12] [--seed 0]

Every variant is a complete, independent forward of the packed target in float32 (own routing, own residual stream, all
40 layers); the only thing that differs between variants is which selected expert slots are served from the `hi2`
decode instead of the exact `q4` decode (`miss.py`). The first variant must be `q4`, the exact baseline for the whole
pack plan (4-bit attention/DeltaNet/shared/embedding/lm_head/experts/Engram, 8-bit router and hyper-connections).
Layers run layer-major across all prompts and variants so each layer's experts are decoded once. Nothing from the BF16
golden is ever an input; its layer streams and router top-k are read back only to measure divergence.

Outputs in --out: `progress.json` + `state/` (resumable every `--checkpoint-every` layers), `final.npz` (per-position
KL and top-1 arrays), `results.json` and `results.md` (see `report.py`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from phase1.reference import model as ref
from phase1.reference.common import file_record, save_tensors, write_json
from phase1.reference.metrics import kl_from_logp, log_softmax64

from .miss import parse_variant
from .model import build_layer, build_mixer
from .pack import Pack, sha256_file

FORMAT = 'm1-bitplane-run-v1'
DEFAULT_VARIANTS = 'q4,rank:0.25,rank:0.96,rank:1,uniform:0.03125,uniform:0.12'
LOGIT_CHUNK = 32


def log(msg: str):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='run.py', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pack', required=True, help='Phase 1 pack directory (manifest.json, resident.bin, experts/, engram/)')
    p.add_argument('--golden', required=True, help='Phase 1 reference output directory (prompts.json, golden/)')
    p.add_argument('--config-dir', required=True, help='directory holding the pinned config.json')
    p.add_argument('--out', required=True, help='output directory (resumable)')
    p.add_argument('--variants', default=DEFAULT_VARIANTS, help='comma list: q4 (first), rank:P, uniform:P')
    p.add_argument('--seed', type=int, default=0, help='miss-policy hash seed')
    p.add_argument('--threads', type=int, default=None)
    p.add_argument('--rss-limit-gib', type=float, default=15.0)
    p.add_argument('--min-free-gib', type=float, default=50.0, help='refuse to checkpoint below this free space on --out')
    p.add_argument('--checkpoint-every', type=int, default=4)
    p.add_argument('--prompt-names', default='', help='development: comma list of prompt names to keep')
    p.add_argument('--max-layers', type=int, default=None, help='development: stop after this many layers (no final stage)')
    p.add_argument('--bootstrap', type=int, default=10000, help='paired prompt-bootstrap resamples in the report')
    p.add_argument('--logit-rows-index', default=None,
                   help='oracle q4-golden-logit-rows-v1 index.json: also write the exact-q4 fp32 logits of those positions '
                        '(q4_logit_rows/); every run prompt must have a case, at its first eval position')
    p.add_argument('--report-only', action='store_true', help='rebuild results.json/md from a finished --out')
    return p


# ---- measurements ------------------------------------------------------------------------------------------------
def sumsq(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    """(sum (a-b)^2, sum b^2) in float64 accumulation; a and b float32 of one shape."""
    return float(torch.sum((a - b) ** 2, dtype=torch.float64)), float(torch.sum(b * b, dtype=torch.float64))


def divergence(a: torch.Tensor, b: torch.Tensor, pos: torch.Tensor, tag: str) -> dict:
    """a, b [T, D]: squared-error and reference energy over all positions and over the eval positions."""
    d_all, r_all = sumsq(a, b)
    d_ev, r_ev = sumsq(a[pos], b[pos])
    return {f'ssd_{tag}_all': d_all, f'ssr_{tag}_all': r_all, f'ssd_{tag}_eval': d_ev, f'ssr_{tag}_eval': r_ev}


def set_overlap(a: torch.Tensor, b: torch.Tensor) -> tuple[int, int]:
    """a, b [T, k] expert ids (distinct within a row): (sum of |A cap B|, positions whose sets are identical)."""
    shared = (a[:, :, None] == b[:, None, :]).any(-1).sum(-1)
    return int(shared.sum()), int((shared == a.shape[1]).sum())


def measure(h, gold, pos, sel, miss, q_h, q_sel, gold_topk) -> dict:
    s = {'n_pos': int(h.shape[0]), 'n_eval': int(pos.numel()),
         'miss_slots': 0 if miss is None else int(miss.sum()),
         'miss_slots_eval': 0 if miss is None else int(miss[pos].sum()),
         'miss_positions': 0 if miss is None else int(miss.any(-1).sum())}
    if gold is not None:
        s.update(divergence(h, gold, pos, 'g'))
    if q_h is not None:
        s.update(divergence(h, q_h, pos, 'q'))
        s['q_overlap'], s['q_same_set'] = set_overlap(sel, q_sel)
    s['g_overlap'], s['g_same_set'] = set_overlap(sel, gold_topk)
    return s


# ---- run state -----------------------------------------------------------------------------------------------------
class State:
    def __init__(self, args, pack: Pack, names: list[str], variants: list[str]):
        self.out = Path(args.out)
        self.key = {'format': FORMAT, 'variants': variants, 'seed': args.seed, 'prompts': names,
                    'pack_id': pack.manifest['pack_id'], 'resident_sha256': pack.manifest['resident']['sha256'],
                    'golden_manifest_sha256': sha256_file(Path(args.golden) / 'golden' / 'manifest.json'),
                    'prompts_sha256': sha256_file(Path(args.golden) / 'prompts.json')}
        self.path = self.out / 'progress.json'
        self.prog = {'key': self.key, 'done_layers': 0, 'state': None, 'stats': {v: {} for v in variants}, 'layer_seconds': {}}
        if self.path.exists():
            old = json.loads(self.path.read_text())
            if old['key'] != self.key:
                raise ValueError(f'{self.path} was written for a different configuration; use a fresh --out')
            self.prog = old

    def load_streams(self, names, variants):
        st = self.prog['state']
        if st is None:
            return None
        p = self.out / 'state' / st['file']
        if not p.exists() or file_record(p)['sha256'] != st['sha256']:
            raise ValueError(f'resume: {p} missing or does not match progress.json')
        t = load_file(str(p))
        return {v: {n: t[f'{v}/{n}'].unsqueeze(0) for n in names} for v in variants}

    def save(self, done: int, streams, args):
        vfs = os.statvfs(self.out)
        free = vfs.f_bavail * vfs.f_frsize / 2 ** 30
        if free < args.min_free_gib:
            raise RuntimeError(f'only {free:.1f} GiB free on {self.out}; below --min-free-gib {args.min_free_gib}')
        name = f'stream.L{done - 1:02d}.safetensors'
        rec = save_tensors(self.out / 'state' / name,
                           {f'{v}/{n}': h[0] for v, d in streams.items() for n, h in d.items()},
                           {'format': FORMAT, 'after_layer': str(done - 1)})
        old = self.prog['state']
        self.prog.update(done_layers=done, state={'file': name, 'sha256': rec['sha256'], 'bytes': rec['bytes']})
        write_json(self.path, self.prog)
        if old and old['file'] != name:
            (self.out / 'state' / old['file']).unlink(missing_ok=True)


def load_prompts(golden: Path, keep: list[str]):
    doc = json.loads((golden / 'prompts.json').read_text())
    prompts = [p for p in doc['prompts'] if not keep or p['name'] in keep]
    missing = set(keep) - {p['name'] for p in prompts}
    if missing:
        raise ValueError(f'unknown prompt names {sorted(missing)}')
    return doc, prompts


def check_golden(golden: Path, prompts) -> dict:
    gm = json.loads((golden / 'golden' / 'manifest.json').read_text())
    if not gm.get('complete') or gm['compute']['hidden_positions'] != 'all':
        raise ValueError('golden manifest is not complete with hidden_positions=all')
    with safe_open(str(golden / 'golden' / 'final.safetensors'), 'pt') as f:
        for p in prompts:
            if f.get_tensor(f'{p["name"]}/eval_positions').tolist() != p['eval_positions']:
                raise ValueError(f'{p["name"]}: golden eval positions differ from prompts.json')
    return gm


# ---- layer-major forward ---------------------------------------------------------------------------------------------
def run_layers(args, cfg, pack, prompts, policies, variants, state: State):
    names = [p['name'] for p in prompts]
    ids = {p['name']: torch.tensor([p['ids']]) for p in prompts}
    pos = {p['name']: torch.tensor(p['eval_positions'], dtype=torch.long) for p in prompts}
    golden = Path(args.golden) / 'golden'
    n_layers = cfg.num_hidden_layers
    stop = n_layers if args.max_layers is None else min(n_layers, args.max_layers)

    embeds = {n: pack.embed(ids[n]) for n in names}
    with safe_open(str(golden / 'inputs.safetensors'), 'pt') as f:
        emb_diag = {n: sumsq(embeds[n][0], f.get_tensor(f'{n}/embeddings').float()) for n in names}
    state.prog['embedding_rel_l2_vs_golden'] = {n: (a / b) ** 0.5 for n, (a, b) in emb_diag.items()}
    ctx = {n: ref.build_context(cfg, ref.make_rotary(cfg), ids[n], embeds[n]) for n in names}

    streams = state.load_streams(names, variants)
    if streams is None:
        streams = {v: {n: ref.initial_stream(embeds[n], cfg.hc_count) for n in names} for v in variants}
    del embeds
    start = state.prog['done_layers']
    log(f'{len(names)} prompts, {sum(len(p["ids"]) for p in prompts)} tokens, {len(variants)} variants, '
        f'layers {start}..{stop - 1}')

    for idx in range(start, stop):
        t0 = time.time()
        layer = build_layer(cfg, pack, idx)
        ex = layer.mlp.experts
        with safe_open(str(golden / 'layers' / f'L{idx:02d}.safetensors'), 'pt') as f:
            gold_h = {n: f.get_tensor(f'{n}/hidden').float() for n in names}
            gold_k = {n: f.get_tensor(f'{n}/router_topk').long() for n in names}
        for pi, n in enumerate(names):
            if gold_h[n].shape[0] != ids[n].shape[1]:
                raise ValueError(f'golden hidden of {n} does not cover every position')
            q_h = q_sel = None
            for v in variants:
                ex.call = (policies[v], pi, idx)
                h = ref.run_layer(layer, streams[v][n], ctx[n])
                if not torch.isfinite(h).all():
                    raise FloatingPointError(f'non-finite stream: variant {v} layer {idx} prompt {n}')
                streams[v][n] = h
                sel, miss = ex.last['selected'], ex.last['miss']
                if v == variants[0]:
                    q_h, q_sel = h[0], sel
                s = measure(h[0], gold_h[n], pos[n], sel, miss, None if v == variants[0] else q_h,
                            q_sel, gold_k[n])
                state.prog['stats'][v].setdefault(str(idx), {})[n] = s
        del layer, ex, gold_h, gold_k
        pack.drop_layer(idx)
        rss = ref.rss_gib()
        if rss > args.rss_limit_gib:
            raise MemoryError(f'RSS {rss:.1f} GiB over --rss-limit-gib {args.rss_limit_gib}')
        state.prog['layer_seconds'][str(idx)] = round(time.time() - t0, 2)
        state.prog['peak_rss_gib'] = max(state.prog.get('peak_rss_gib', 0.0), rss)
        done = idx + 1
        if done % args.checkpoint_every == 0 or done == n_layers:
            state.save(done, streams, args)
        log(f'layer {idx} done in {time.time() - t0:.1f}s, rss {rss:.1f} GiB')
    return streams if stop == n_layers else None


# ---- q4 logit rows: one full-vocab fp32 row per prompt, kept for arithmetic comparison across backends -------------
def load_row_cases(path: str | None, pack: Pack, prompts: list[dict]) -> dict[str, dict]:
    """Cases of an oracle `q4-golden-logit-rows-v1` index for the prompts being run: name -> case. Each case must be the
    prompt's first recorded eval position (row 0 of the first logit chunk) and the index must be for this pack."""
    if not path:
        return {}
    idx = json.loads(Path(path).read_text())
    if idx.get('pack_id') != pack.manifest['pack_id']:
        raise ValueError(f'{path} is for pack {idx.get("pack_id")}, this pack is {pack.manifest["pack_id"]}')
    by_name = {c['name']: c for c in idx['cases']}
    out = {}
    for p in prompts:
        c = by_name.get(p['name'])
        if c is None:
            raise ValueError(f'{path} has no case for prompt {p["name"]}')
        if c['eval_position'] != p['eval_positions'][0] or c['prefix_token_count'] != c['eval_position'] + 1:
            raise ValueError(f'{p["name"]}: index position {c["eval_position"]} is not the first eval position '
                             f'{p["eval_positions"][0]}')
        out[p['name']] = c
    return out


def write_logit_rows(out: Path, pack: Pack, rows: dict[str, torch.Tensor], cases: dict[str, dict]) -> dict:
    """`q4_logit_rows/{payload.bin,index.json}`: contiguous little-endian float32 rows in index order, exact-q4 CPU."""
    d = out / 'q4_logit_rows'
    d.mkdir(exist_ok=True)
    entries, off = [], 0
    with open(d / 'payload.bin.tmp', 'wb') as f:
        for n, c in cases.items():
            row = rows[n].to('cpu', torch.float32).contiguous()
            if row.shape != (c['vocab'],):
                raise ValueError(f'{n}: row {tuple(row.shape)} != vocab {c["vocab"]}')
            raw = row.numpy().astype('<f4').tobytes()
            f.write(raw)
            entries.append({'name': n, 'eval_position': c['eval_position'], 'prefix_token_count': c['prefix_token_count'],
                            'vocab': c['vocab'], 'dtype': 'FP32', 'offset': off, 'bytes': len(raw),
                            'sha256': hashlib.sha256(raw).hexdigest(), 'argmax': int(row.argmax()),
                            'max_logit': float(row.max())})
            off += len(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(d / 'payload.bin.tmp', d / 'payload.bin')
    index = {'format': 'q4-cpu-logit-rows-fp32-v1', 'pack_id': pack.manifest['pack_id'],
             'variant': 'q4 (exact whole-pack-plan decode, fp32 forward, torch cpu)',
             'selection': 'first recorded logit position per prompt, every vocabulary entry; same positions as the BF16 '
                          'oracle index', 'torch': torch.__version__, 'payload_sha256': sha256_file(d / 'payload.bin'),
                          'cases': entries}
    write_json(d / 'index.json', index)
    return {'dir': 'q4_logit_rows', 'payload_sha256': index['payload_sha256'], 'rows': len(entries)}


# ---- final stage: mixer, logits, KL -----------------------------------------------------------------------------------
def final_stage(args, cfg, pack, prompts, variants, streams, out: Path, row_cases: dict[str, dict] | None = None):
    row_cases = row_cases or {}
    rows: dict[str, torch.Tensor] = {}
    golden = Path(args.golden) / 'golden'
    mixer = build_mixer(cfg, pack)
    head = pack.lm_head()
    base = variants[0]
    arrays: dict[str, np.ndarray] = {}
    mixer_rel: dict[str, dict] = {v: {} for v in variants}
    gold = safe_open(str(golden / 'final.safetensors'), 'pt')
    for p in prompts:
        n = p['name']
        pos = torch.tensor(p['eval_positions'], dtype=torch.long)
        with torch.no_grad():
            mix = {v: mixer(streams[v][n])[0] for v in variants}
        gm = gold.get_tensor(f'{n}/mixer').float()
        for v in variants:
            d, r = sumsq(mix[v], gm)
            mixer_rel[v][n] = {'ssd': d, 'ssr': r}
        glog = gold.get_tensor(f'{n}/logits')
        m = pos.numel()
        acc = {k: {v: np.empty(m) for v in variants} for k in ('kl_g', 'kl_q')}
        acc.update({k: {v: np.empty(m, dtype=bool) for v in variants} for k in ('top1_g', 'top1_q')})
        for lo in range(0, m, LOGIT_CHUNK):
            sl = slice(lo, min(m, lo + LOGIT_CHUNK))
            lp_g = log_softmax64(glog[sl].float())
            g_top = lp_g.argmax(-1)
            lp_q, q_top = None, None
            for v in variants:
                with torch.no_grad():
                    lg = F.linear(mix[v][pos[sl]], head)
                    lp = log_softmax64(lg)
                top = lp.argmax(-1)
                if v == base:
                    lp_q, q_top = lp, top
                    if lo == 0 and n in row_cases:
                        rows[n] = lg[0].clone()          # eval_positions[0] is row 0 of the first chunk
                acc['kl_g'][v][sl] = kl_from_logp(lp_g, lp).numpy()
                acc['kl_q'][v][sl] = kl_from_logp(lp_q, lp).numpy()
                acc['top1_g'][v][sl] = (top == g_top).numpy()
                acc['top1_q'][v][sl] = (top == q_top).numpy()
        for k, per_v in acc.items():
            for v, a in per_v.items():
                arrays[f'{k}/{v}/{n}'] = a
        log(f'final: {n} done ({m} eval positions)')
    tmp = out / 'final.npz.tmp.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, out / 'final.npz')
    return {'mixer_rel': mixer_rel, 'logit_rows': write_logit_rows(out, pack, rows, row_cases) if row_cases else None}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.threads:
        torch.set_num_threads(args.threads)
    from . import report
    if args.report_only:
        report.write(out, args.golden, args.bootstrap)
        return 0
    torch.set_grad_enabled(False)
    cfg = ref.load_text_config(args.config_dir)
    pack = Pack(args.pack)
    keep = [n for n in args.prompt_names.split(',') if n]
    _, prompts = load_prompts(Path(args.golden), keep)
    check_golden(Path(args.golden), prompts)
    variants = [v.strip() for v in args.variants.split(',') if v.strip()]
    if variants[0] != 'q4' or len(set(variants)) != len(variants):
        raise ValueError('--variants must start with q4 and not repeat')
    parsed = [parse_variant(v, seed=args.seed, top_k=cfg.num_experts_per_tok, num_experts=cfg.num_experts)
              for v in variants]
    policies = {p.id: p for p in parsed}
    variants = [p.id for p in parsed]
    names = [p['name'] for p in prompts]
    row_cases = load_row_cases(args.logit_rows_index, pack, prompts)
    state = State(args, pack, names, variants)
    state.prog['policies'] = {v: policies[v].describe() for v in variants}
    state.prog['config_sha256'] = sha256_file(Path(args.config_dir) / 'config.json')
    state.prog['model'] = {'layers': cfg.num_hidden_layers, 'top_k': cfg.num_experts_per_tok,
                           'experts': cfg.num_experts, 'hidden': cfg.hidden_size, 'hc_count': cfg.hc_count}
    state.prog['torch'] = torch.__version__
    state.prog['threads'] = torch.get_num_threads()
    t0 = time.time()
    streams = run_layers(args, cfg, pack, prompts, policies, variants, state)
    if streams is None:
        log('stopped before the final stage (--max-layers)')
        write_json(state.path, state.prog)
        return 0
    extra = final_stage(args, cfg, pack, prompts, variants, streams, out, row_cases)
    state.prog['final'] = extra
    state.prog['complete'] = True
    state.prog['elapsed_s'] = round(time.time() - t0, 1)
    write_json(state.path, state.prog)
    report.write(out, args.golden, args.bootstrap)
    log(f'complete; results in {out}/results.json')
    return 0


if __name__ == '__main__':
    sys.exit(main())
