"""Per-resident-class quantisation search: KL of group-64 fake-quantised classes against the BF16 golden logits.

What is measured. Every searchable resident class (`quant.SEARCHABLE`) is fake-quantised to each width in `--bits`
(the packer's rule, `quant.py`), ONE CLASS AT A TIME with every other weight exact, in a float32 forward of the same
HF code the golden ran in BF16. The result is a frontier per class, `bits -> KL`; classes are never combined and no
joint budget is chosen here (errors of different classes interact and do not simply add).

    baseline    fp32 forward, nothing quantised (routed experts exact unless `--expert-bits N`)
    variant     baseline with class C quantised to B bits everywhere it occurs
    KL          forward KL(P || Q), P = softmax(reference logits), Q = softmax(variant logits), in float64, at the eval
                positions of the search prompts. Reference = the BF16 golden logits (`kl_golden`, primary: includes the
                BF16-vs-fp32 noise floor, reported as `baseline.kl_golden`) or the fp32 baseline (`kl_isolated`).
                Aggregation is explicit (`metrics.aggregate`): macro over prompts (primary), pooled, domains, tails.

Layer-major streaming keeps memory at one fp32 layer plus the activations of the variants of one pass. A variant's
stream is the baseline stream until the first layer that holds its class, so early layers are computed once. The
`lm_head` class never touches the layers (only the final projection of the baseline mixer output differs).

Resumable at every level: baseline, each pass (rolling state), each variant result. Layout under `<out>/search/`:

    baseline.json, baseline/final.safetensors, baseline/topk/LXX.safetensors, baseline/positions.safetensors
    variants/<class>@<bits>.json, positions/<class>@<bits>.safetensors
    frontier.json, manifest.json
    passes/<id>/{progress.json,state.safetensors}      transient; removed on completion
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from . import metrics as K
from . import model as M
from .common import (
    Run,
    class_inventory,
    file_record,
    identity_key,
    prompts_digest,
    save_tensors,
    select_search_prompts,
    sha256_file,
    versions,
    write_json,
)
from .quant import GROUP, SEARCHABLE, classify, fake_quant

FORMAT = 'm1-search-v1'
SCORE_CHUNK = 32
DT = torch.float32
EXPERT_PARAMS = ('mlp.experts.gate_up_proj', 'mlp.experts.down_proj')
# fp16 scale + fp16 bias per 64 weights
OVERHEAD_BITS = 32 / GROUP


@dataclass(frozen=True)
class Variant:
    """A set of (class -> bits) assignments applied together; the baseline is the empty assignment."""
    assign: tuple = ()

    @property
    def id(self) -> str:
        return '+'.join(f'{c}@{b}' for c, b in self.assign) or 'baseline'

    @property
    def classes(self) -> dict:
        return dict(self.assign)


def single(cls: str, bits: int) -> Variant:
    return Variant(((cls, bits),))


@dataclass
class Search:
    run: Run
    prompts: list
    names: list
    ids: dict
    pos: dict
    domains: dict
    key: dict
    sdir: Path
    gdir: Path
    class_layers: dict
    inventory: dict
    ctx: dict = field(default_factory=dict)
    embeds: dict = field(default_factory=dict)

    @property
    def cfg(self):
        return self.run.cfg

    @property
    def width(self) -> int:
        return self.cfg.hc_count * self.cfg.hidden_size


# ---- setup -------------------------------------------------------------------------------------------------------
def _golden(run: Run, prompts: list):
    gdir = run.out / 'golden'
    mp = gdir / 'manifest.json'
    if not mp.exists():
        raise FileNotFoundError(f'{mp} is missing: run --stage golden on this --out first')
    man = json.loads(mp.read_text())
    if not man.get('complete'):
        raise ValueError(f'{mp} is not complete')
    if man['key']['source'] != json.loads(json.dumps(identity_key(run.identity))):
        raise ValueError('the golden was captured from a different source than --source')
    have = {p['name']: p for p in man['prompt_set']['prompts']}
    for want in prompts_digest(prompts):
        if have.get(want['name']) != want:
            raise ValueError(f'prompt {want["name"]} differs from the golden manifest (ids or eval positions)')
    final = gdir / 'final.safetensors'
    if final.stat().st_size != man['files']['final.safetensors']['bytes']:
        raise ValueError(f'{final} does not match the golden manifest')
    return gdir, sha256_file(mp)


def class_layer_map(cfg) -> dict:
    out: dict[str, list[int]] = {}
    for idx in range(cfg.num_hidden_layers):
        for c in M.layer_class_params(M.build_meta_layer(cfg, idx)):
            out.setdefault(c, []).append(idx)
    return out


def open_search(run: Run) -> Search:
    args = run.args
    prompts = select_search_prompts(run)
    if not prompts:
        raise ValueError('no search prompts selected (none flagged `search`; use --search-prompts all)')
    gdir, golden_sha = _golden(run, prompts)
    key = {'format': FORMAT, 'golden_manifest_sha256': golden_sha, 'prompts': prompts_digest(prompts),
           'expert_bits': int(args.expert_bits), 'compute': 'float32',
           'source': json.loads(json.dumps(identity_key(run.identity))), 'tokenizer_sha256': run.tokenizer_sha256}
    sc = Search(run=run, prompts=prompts, names=[p['name'] for p in prompts],
                ids={p['name']: torch.tensor([p['ids']]) for p in prompts},
                pos={p['name']: torch.tensor(p['eval_positions'], dtype=torch.long) for p in prompts},
                domains={p['name']: p['domain'] for p in prompts}, key=key, sdir=run.out / 'search', gdir=gdir,
                class_layers=class_layer_map(run.cfg), inventory=class_inventory(run.src))
    rotary = M.make_rotary(run.cfg)
    for n in sc.names:
        sc.embeds[n] = M.embed_tokens(run.src, sc.ids[n], DT)
        sc.ctx[n] = M.build_context(run.cfg, rotary, sc.ids[n], sc.embeds[n])
    return sc


def preflight(sc: Search):
    """Fail before hours of compute if a searched tensor cannot take the group-64 rule."""
    bad = []
    for name in sc.run.src.weight_map:
        c = classify(name)
        if c is not None and c in sc.run.args.class_list:
            k = sc.run.src.info(name).shape[-1]
            if k % GROUP:
                bad.append((name, k))
    if bad:
        raise ValueError(f'{len(bad)} tensors in the searched classes have a last dimension that is not a multiple '
                         f'of {GROUP}, e.g. {bad[:3]}')
    for c in sc.run.args.class_list:
        if c not in ('embedding', 'lm_head') and c not in sc.class_layers:
            sc.run.log(f'search: class {c} has no tensors in this model; it is recorded as absent')


# ---- applying a variant ------------------------------------------------------------------------------------------
@contextmanager
def applied(module, by_class: dict, assign: dict):
    """Swap the class parameters of `module` for their fake-quantised values (and the engram table's row quantiser)."""
    saved = []
    ngram = None
    try:
        for c, bits in assign.items():
            if c == 'engram_table':
                ple = getattr(module, 'ple', None)
                if ple is not None:
                    ngram = ple.ple_embedding.ngram_embedding
                    ngram.fake_bits = bits
                continue
            for n in by_class.get(c, ()):
                p = module.get_parameter(n)
                saved.append((p, p.data))
                p.data = fake_quant(p.data, bits)
        yield
    finally:
        for p, d in saved:
            p.data = d
        if ngram is not None:
            ngram.fake_bits = None


def quantise_experts(layer, bits: int):
    for n in EXPERT_PARAMS:
        p = layer.get_parameter(n)
        p.data = fake_quant(p.data, bits)


def mixer_class_params(mixer) -> dict:
    out: dict[str, list[str]] = {}
    for k in mixer.state_dict():
        c = classify(f'{M.LM_PREFIX}hyper_connection_mixer.{k}')
        if c is not None:
            out.setdefault(c, []).append(k)
    return out


def topk_overlap(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-position fraction of `a`'s experts that are also in `b` ([T, k] expert ids each)."""
    a, b = a.long(), b.long()
    return (a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1).float().mean(-1)


# ---- layer-major engine ------------------------------------------------------------------------------------------
def first_layer(sc: Search, v: Variant):
    """First layer whose output differs from the baseline's: -1 (embedding), a layer index, or None (no layer effect)."""
    f = []
    for c in v.classes:
        if c == 'embedding':
            f.append(-1)
        elif c != 'lm_head':
            f.append(sc.class_layers[c][0])
    return min(f) if f else None


def run_layers(sc: Search, variants: list, tag: str, *, record_topk: bool = False, overlap_ref: bool = False):
    """Run the variants through all layers, resumable. Returns (streams {vid: {prompt: [1,T,W]}}, overlap, seconds).

    `record_topk` writes the router top-k of every layer to `baseline/topk` (baseline pass); `overlap_ref` compares each
    variant's router top-k with it.
    """
    run, cfg, src, args = sc.run, sc.run.cfg, sc.run.src, sc.run.args
    n_layers = cfg.num_hidden_layers
    pdir = sc.sdir / 'passes' / tag
    ppath, spath = pdir / 'progress.json', pdir / 'state.safetensors'
    key = {'search': sc.key, 'variants': [v.id for v in variants], 'record_topk': record_topk}
    prog = {'key': key, 'done': 0, 'state': None, 'diverged': [], 'has_base': False, 'overlap': {},
            'layer_seconds': {}}
    if ppath.exists():
        prog = json.loads(ppath.read_text())
        if prog['key'] != json.loads(json.dumps(key)):
            raise ValueError(f'{ppath} belongs to a different search configuration; delete {pdir} to restart the pass')
    streams: dict[str, dict | None] = {v.id: None for v in variants}
    base = None
    if prog['done'] == 0:
        clean = {n: M.initial_stream(sc.embeds[n], cfg.hc_count) for n in sc.names}
        for v in variants:
            if not v.assign:
                streams[v.id] = clean
            elif 'embedding' in v.classes:
                streams[v.id] = {n: M.initial_stream(M.embed_tokens(src, sc.ids[n], DT, v.classes['embedding']),
                                                     cfg.hc_count) for n in sc.names}
        if any(s is None for s in streams.values()):
            base = clean
    else:
        if not spath.exists() or sha256_file(spath) != prog['state']['sha256']:
            raise ValueError(f'{spath} does not match progress.json; delete {pdir} to restart the pass')
        loaded = load_file(str(spath))
        for vid in prog['diverged']:
            streams[vid] = {n: loaded[f'{vid}/{n}'].unsqueeze(0) for n in sc.names}
        if prog['has_base']:
            base = {n: loaded[f'base/{n}'].unsqueeze(0) for n in sc.names}
        del loaded
        run.log(f'{tag}: resuming after layer {prog["done"] - 1}')

    overlap = {vid: {int(k): v for k, v in d.items()} for vid, d in prog['overlap'].items()}
    last_ckpt = time.time()
    t_pass = time.time()

    def checkpoint(done: int):
        tensors = {}
        for vid, st in streams.items():
            if st is not None:
                for n in sc.names:
                    tensors[f'{vid}/{n}'] = st[n][0]
        if base is not None:
            for n in sc.names:
                tensors[f'base/{n}'] = base[n][0]
        rec = save_tensors(spath, tensors, {'format': FORMAT, 'done': done})
        prog.update(done=done, state={'sha256': rec['sha256'], 'bytes': rec['bytes']},
                    diverged=[vid for vid, st in streams.items() if st is not None], has_base=base is not None,
                    overlap={vid: {str(k): v for k, v in d.items()} for vid, d in overlap.items()})
        write_json(ppath, prog)

    for idx in range(prog['done'], n_layers):
        t0 = time.time()
        ll = M.load_layer(src, cfg, idx, DT)
        layer = ll.layer
        if args.expert_bits:
            quantise_experts(layer, args.expert_bits)
        by_class = M.layer_class_params(layer)
        caps: dict = {}
        hook = layer.mlp.gate.register_forward_hook(lambda m, a, o: caps.update(topk=o[2].detach()))  # noqa: B023
        ref = load_file(str(sc.sdir / 'baseline' / 'topk' / f'L{idx:02d}.safetensors')) if overlap_ref else None
        recorded = {}
        for v in variants:
            st = streams[v.id]
            present = any(c in by_class for c in v.classes)
            if st is None and not present:
                continue
            h_in = st if st is not None else base
            out = {}
            acc = overlap.setdefault(v.id, {}).setdefault(idx, [0.0, 0])
            with applied(layer, by_class, v.classes):
                for n in sc.names:
                    out[n] = M.run_layer(layer, h_in[n], sc.ctx[n])
                    topk = caps['topk'].reshape(-1, cfg.num_experts_per_tok)
                    if record_topk:
                        recorded[f'{n}/router_topk'] = topk.to(torch.int16)
                    if ref is not None:
                        ov = topk_overlap(topk, ref[f'{n}/router_topk'])
                        acc[0] += float(ov.sum())
                        acc[1] += ov.numel()
                    run.guard.check(f'{tag} layer {idx} {v.id} {n}')
            streams[v.id] = out
        if any(st is None for st in streams.values()):
            base = {n: M.run_layer(layer, base[n], sc.ctx[n]) for n in sc.names}
        else:
            base = None
        hook.remove()
        if record_topk:
            rec = save_tensors(sc.sdir / 'baseline' / 'topk' / f'L{idx:02d}.safetensors', recorded, {'format': FORMAT})
            prog.setdefault('topk', {})[str(idx)] = {k: rec[k] for k in ('bytes', 'sha256')}
        del layer, ll, ref
        prog['layer_seconds'][str(idx)] = round(time.time() - t0, 3)
        if idx == n_layers - 1 or time.time() - last_ckpt >= args.checkpoint_seconds:
            checkpoint(idx + 1)
            last_ckpt = time.time()
        run.log(f'{tag}: layer {idx} done in {time.time() - t0:.1f}s ({len(variants)} variants)')
    seconds = time.time() - t_pass
    return streams, overlap, prog, seconds


def overlap_summary(overlap: dict, n_layers: int):
    """`{per_layer: {layer: mean}, mean, min}` over layers the variant actually computed; None when it has none."""
    per = {str(i): s / n for i, (s, n) in sorted(overlap.items()) if n}
    if not per:
        return None
    vals = list(per.values())
    return {'per_layer': per, 'mean': float(np.mean(vals)), 'min': float(min(vals)),
            'layers_computed': len(vals), 'layers_total': n_layers,
            'note': 'fraction of the baseline router top-k experts the variant also selects, per layer, over all '
                    'search-prompt positions; layers a variant shares verbatim with the baseline count as 1.0 and '
                    'are left out'}


# ---- scoring -----------------------------------------------------------------------------------------------------
def mixer_rows(sc: Search, mixer, by_class: dict, v: Variant, streams: dict) -> dict:
    out = {}
    with applied(mixer, by_class, v.classes):
        for n in sc.names:
            out[n] = M.run_mixer(mixer, streams[n])[0][sc.pos[n]].contiguous()
    return out


def score_rows(sc: Search, rows: dict, head: torch.Tensor, base_rows=None, base_head=None) -> dict:
    """Per-position metrics of `rows @ head` against the golden (and the baseline): {metric: {prompt: np.ndarray}}."""
    out: dict[str, dict] = {'kl_golden': {}, 'top1_vs_golden': {}}
    if base_rows is not None:
        out['kl_isolated'], out['top1_vs_baseline'] = {}, {}
    with safe_open(str(sc.gdir / 'final.safetensors'), 'pt') as gf:
        for n in sc.names:
            g = gf.get_tensor(f'{n}/logits')
            r = rows[n]
            m = r.shape[0]
            kl_g, t1g = np.empty(m), np.empty(m)
            if base_rows is not None:
                kl_i, t1b = np.empty(m), np.empty(m)
            for lo in range(0, m, SCORE_CHUNK):
                hi = min(lo + SCORE_CHUNK, m)
                v = F.linear(r[lo:hi], head)
                if not torch.isfinite(v).all():
                    raise FloatingPointError(f'non-finite logits for prompt {n}')
                lv = K.log_softmax64(v)
                gc_ = g[lo:hi]
                kl_g[lo:hi] = K.kl_from_logp(K.log_softmax64(gc_), lv).numpy()
                t1g[lo:hi] = (v.argmax(-1) == gc_.float().argmax(-1)).numpy()
                if base_rows is not None:
                    b = F.linear(base_rows[n][lo:hi], base_head)
                    kl_i[lo:hi] = K.kl_from_logp(K.log_softmax64(b), lv).numpy()
                    t1b[lo:hi] = (v.argmax(-1) == b.argmax(-1)).numpy()
                sc.run.guard.check(f'score {n}')
            out['kl_golden'][n], out['top1_vs_golden'][n] = kl_g, t1g
            if base_rows is not None:
                out['kl_isolated'][n], out['top1_vs_baseline'][n] = kl_i, t1b
    return out


def summarise(sc: Search, per: dict) -> dict:
    doc = {'kl_golden': K.aggregate(per['kl_golden'], sc.domains),
           'top1_vs_golden': K.agreement(per['top1_vs_golden'])}
    if 'kl_isolated' in per:
        doc['kl_isolated'] = K.aggregate(per['kl_isolated'], sc.domains)
        doc['top1_vs_baseline'] = K.agreement(per['top1_vs_baseline'])
    return doc


def positions_tensors(per: dict) -> dict:
    return {f'{n}/{metric}': torch.from_numpy(np.ascontiguousarray(arrs[n])) for metric, arrs in per.items()
            for n in arrs}


# ---- baseline ----------------------------------------------------------------------------------------------------
def ensure_baseline(sc: Search) -> dict:
    run = sc.run
    bdir = sc.sdir / 'baseline'
    path = sc.sdir / 'baseline.json'
    if path.exists():
        doc = json.loads(path.read_text())
        if doc['key'] != sc.key:
            raise ValueError(f'{path} was computed for a different configuration (prompts, golden, source or '
                             f'--expert-bits); use a fresh --out')
        return doc
    streams, _, prog, seconds = run_layers(sc, [Variant()], 'baseline', record_topk=True)
    mixer = M.load_mixer(run.src, run.cfg, DT)
    rows = mixer_rows(sc, mixer, {}, Variant(), streams['baseline'])
    head = M.load_lm_head(run.src, DT)
    final = save_tensors(bdir / 'final.safetensors', {f'{n}/mixer_rows': rows[n] for n in sc.names},
                         {'format': FORMAT, 'what': 'fp32 baseline mixer output at the eval positions'})
    per = score_rows(sc, rows, head)
    pos = save_tensors(bdir / 'positions.safetensors', positions_tensors(per), {'format': FORMAT})
    topk_files = {f'baseline/topk/L{int(k):02d}.safetensors': v for k, v in prog['topk'].items()}
    doc = {'format': FORMAT, 'key': sc.key, **summarise(sc, per),
           'meaning': 'noise floor: the fp32 forward with nothing quantised measured against the BF16 golden',
           'files': {'baseline/final.safetensors': {k: final[k] for k in ('bytes', 'sha256')},
                     'baseline/positions.safetensors': {k: pos[k] for k in ('bytes', 'sha256')}, **topk_files},
           'layer_seconds': prog['layer_seconds'], 'seconds': round(seconds, 1),
           'peak_rss_gib': round(run.guard.peak, 3)}
    write_json(path, doc)
    shutil.rmtree(sc.sdir / 'passes' / 'baseline', ignore_errors=True)
    run.log(f'baseline: kl_golden macro {doc["kl_golden"]["macro"]:.3e}, top1 vs golden '
            f'{doc["top1_vs_golden"]["macro"]:.4f}')
    return doc


def load_baseline_rows(sc: Search) -> dict:
    with safe_open(str(sc.sdir / 'baseline' / 'final.safetensors'), 'pt') as f:
        return {n: f.get_tensor(f'{n}/mixer_rows') for n in sc.names}


# ---- variants ----------------------------------------------------------------------------------------------------
def variant_paths(sc: Search, v: Variant):
    return sc.sdir / 'variants' / f'{v.id}.json', sc.sdir / 'positions' / f'{v.id}.safetensors'


def variant_done(sc: Search, v: Variant) -> bool:
    jp, pp = variant_paths(sc, v)
    if not jp.exists():
        return False
    doc = json.loads(jp.read_text())
    if doc['key'] != sc.key:
        raise ValueError(f'{jp} was computed for a different configuration; use a fresh --out')
    return pp.exists() and pp.stat().st_size == doc['positions']['bytes']


def write_variant(sc: Search, v: Variant, per: dict, summary: dict, ov, seconds: float):
    jp, pp = variant_paths(sc, v)
    rec = save_tensors(pp, positions_tensors(per), {'format': FORMAT, 'variant': v.id})
    doc = {'format': FORMAT, 'key': sc.key, 'variant': v.id, 'assign': v.classes,
           'effective_bits_per_weight': {c: b + OVERHEAD_BITS for c, b in v.classes.items()}, **summary,
           'router_overlap': ov, 'positions': {'file': f'positions/{v.id}.safetensors', 'bytes': rec['bytes'],
                                               'sha256': rec['sha256']},
           'pass_seconds_shared': round(seconds, 1)}
    write_json(jp, doc)
    return doc


def evaluate_variants(sc: Search, variants: list, streams: dict, overlap: dict, seconds: float, base_rows: dict):
    """Score every variant of a finished pass and write its result."""
    run, cfg = sc.run, sc.run.cfg
    mixer = M.load_mixer(run.src, cfg, DT)
    mix_classes = mixer_class_params(mixer)
    head = M.load_lm_head(run.src, DT)
    for v in variants:
        t0 = time.time()
        st = streams[v.id]
        if st is None:  # class without layer effect (lm_head): the baseline mixer output
            rows = base_rows
        else:
            rows = mixer_rows(sc, mixer, mix_classes, v, st)
        bits_head = v.classes.get('lm_head')
        h = fake_quant(head, bits_head) if bits_head else head
        per = score_rows(sc, rows, h, base_rows, head)
        summary = summarise(sc, per)
        ov = overlap_summary(overlap.get(v.id, {}), cfg.num_hidden_layers)
        write_variant(sc, v, per, summary, ov, seconds)
        run.log(f'{v.id}: kl_golden macro {summary["kl_golden"]["macro"]:.3e}, kl_isolated macro '
                f'{summary["kl_isolated"]["macro"]:.3e}, top1 vs baseline {summary["top1_vs_baseline"]["macro"]:.4f} '
                f'({time.time() - t0:.1f}s scoring)')
        del h
    del mixer, head


def pass_tag(variants: list) -> str:
    return hashlib.sha1('|'.join(sorted(v.id for v in variants)).encode()).hexdigest()[:10]


def plan_passes(sc: Search) -> tuple[list, list, list]:
    """-> (head variants, layerwise-pass variant lists, absent classes) for what is not yet done."""
    args = sc.run.args
    absent = [c for c in args.class_list
              if c not in ('embedding', 'lm_head') and c not in sc.class_layers]
    todo: dict[str, list[Variant]] = {}
    for c in args.class_list:
        if c in absent:
            continue
        vs = [single(c, b) for b in args.bits if not variant_done(sc, single(c, b))]
        if vs:
            todo[c] = vs
    head = todo.pop('lm_head', [])
    classes = list(todo)
    n = max(1, args.classes_per_pass)
    passes = [[v for c in classes[i:i + n] for v in todo[c]] for i in range(0, len(classes), n)]
    return head, passes, absent


def run_search(run: Run) -> dict:
    with torch.no_grad():
        return _run_search(run)


def _run_search(run: Run) -> dict:
    t_start = time.time()
    sc = open_search(run)
    preflight(sc)
    run.log(f'search: {len(sc.names)} prompts, {sum(len(sc.ids[n][0]) for n in sc.names)} tokens, classes '
            f'{run.args.class_list}, bits {list(run.args.bits)}, expert_bits {run.args.expert_bits}')
    baseline = ensure_baseline(sc)
    head_vs, passes, absent = plan_passes(sc)
    if not head_vs and not passes and (done := complete_manifest(sc)) is not None:
        run.log('search: complete manifest present, nothing to do')
        return done
    base_rows = load_baseline_rows(sc)
    if head_vs:
        t0 = time.time()
        evaluate_variants(sc, head_vs, {v.id: None for v in head_vs}, {}, time.time() - t0, base_rows)
    for i, vs in enumerate(passes):
        tag = pass_tag(vs)
        run.log(f'pass {i + 1}/{len(passes)}: {[v.id for v in vs]}')
        streams, overlap, _, seconds = run_layers(sc, vs, tag, overlap_ref=True)
        evaluate_variants(sc, vs, streams, overlap, seconds, base_rows)
        del streams
        shutil.rmtree(sc.sdir / 'passes' / tag, ignore_errors=True)
    return finish(sc, baseline, absent, time.time() - t_start)


# ---- frontier ----------------------------------------------------------------------------------------------------
def load_variant_docs(sc: Search) -> dict:
    out: dict[str, dict[int, dict]] = {}
    for c in SEARCHABLE:
        for b in sorted(set(sc.run.args.bits)):
            v = single(c, b)
            if variant_paths(sc, v)[0].exists() and variant_done(sc, v):
                out.setdefault(c, {})[b] = json.loads(variant_paths(sc, v)[0].read_text())
    return out


def primary(doc: dict, metric: str) -> float:
    return doc['kl_golden' if metric == 'golden' else 'kl_isolated']['macro']


def build_frontier(sc: Search, baseline: dict, docs: dict, absent: list) -> dict:
    args = sc.run.args
    classes = {}
    for c in args.class_list:
        if c in absent:
            classes[c] = {'absent': True, 'why': 'no tensors of this class in this model'}
            continue
        d = docs.get(c, {})
        inv = sc.inventory.get(c, {'tensors': 0, 'params': 0})
        rows = {}
        for b in sorted(d):
            doc = d[b]
            ov = doc['router_overlap']
            rows[str(b)] = {
                'kl': primary(doc, args.budget_metric),
                'kl_golden_macro': doc['kl_golden']['macro'], 'kl_isolated_macro': doc['kl_isolated']['macro'],
                'kl_golden_pooled': doc['kl_golden']['pooled'], 'kl_golden_p99': doc['kl_golden']['p99'],
                'kl_golden_max': doc['kl_golden']['max'], 'kl_isolated_p99': doc['kl_isolated']['p99'],
                'kl_golden_domains': doc['kl_golden']['domains'],
                'top1_vs_golden': doc['top1_vs_golden']['macro'], 'top1_vs_baseline': doc['top1_vs_baseline']['macro'],
                'router_overlap_mean': ov['mean'] if ov else None, 'router_overlap_min_layer': ov['min'] if ov else None,
                'effective_bits_per_weight': b + OVERHEAD_BITS,
                'estimated_bytes': int(inv['params'] * (b + OVERHEAD_BITS) / 8),
                'result': f'variants/{c}@{b}.json'}
        kls = [rows[str(b)]['kl'] for b in sorted(d)]
        entry = {'tensors': inv['tensors'], 'params': inv['params'],
                 'layers': len(sc.class_layers.get(c, [])) if c not in ('embedding', 'lm_head') else None,
                 'bits': rows, 'complete': all(b in d for b in args.bits),
                 'kl_nonincreasing_in_bits': all(x >= y for x, y in pairwise(kls))}
        if args.kl_budget is not None:
            ok = [b for b in sorted(d) if rows[str(b)]['kl'] <= args.kl_budget]
            entry['lowest_bits_within_kl_budget'] = ok[0] if ok else None
        classes[c] = entry
    return {
        'format': FORMAT, 'key': sc.key,
        'metric': {'primary': args.budget_metric,
                   'definition': 'macro mean over search prompts of the per-prompt mean forward KL(reference || '
                                 'variant) at the eval positions, nats; reference = BF16 golden logits (golden) or '
                                 'the fp32 baseline logits (isolated)'},
        'kl_budget': args.kl_budget,
        'semantics': 'Each class is quantised alone, all other weights exact. These are per-class frontiers, not a '
                     'joint budget: KL does not add across classes, so a combined plan must be validated as a whole.',
        'noise_floor': {'kl_golden_macro': baseline['kl_golden']['macro'],
                        'top1_vs_golden': baseline['top1_vs_golden']['macro'],
                        'note': 'fp32 baseline (nothing quantised) vs BF16 golden; included in every kl_golden figure'},
        'expert_bits': int(args.expert_bits),
        'search_prompts': [p['name'] for p in sc.prompts],
        'classes': classes}


def request_doc(args) -> dict:
    return {'classes': list(args.class_list), 'bits': list(args.bits), 'search_prompts': args.search_prompts,
            'expert_bits': int(args.expert_bits), 'kl_budget': args.kl_budget, 'budget_metric': args.budget_metric}


def complete_manifest(sc: Search) -> dict | None:
    """The finished manifest of this exact request, if one is already on disk (nothing is then recomputed or rewritten)."""
    path = sc.sdir / 'manifest.json'
    if not path.exists():
        return None
    old = json.loads(path.read_text())
    same = lambda a, b: json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    if old.get('complete') and same(old.get('key'), sc.key) and same(old.get('request'), request_doc(sc.run.args)):
        return old
    return None


def finish(sc: Search, baseline: dict, absent: list, elapsed: float) -> dict:
    run, args = sc.run, sc.run.args
    docs = load_variant_docs(sc)
    frontier = build_frontier(sc, baseline, docs, absent)
    fsha = write_json(sc.sdir / 'frontier.json', frontier)
    files = {'baseline.json': file_record(sc.sdir / 'baseline.json'), 'frontier.json': {'sha256': fsha}}
    for c, d in docs.items():
        for b, doc in d.items():
            files[f'variants/{c}@{b}.json'] = file_record(sc.sdir / 'variants' / f'{c}@{b}.json')
            files[doc['positions']['file']] = {k: doc['positions'][k] for k in ('bytes', 'sha256')}
    missing = [f'{c}@{b}' for c in args.class_list if c not in absent for b in args.bits if b not in docs.get(c, {})]
    manifest = {
        'format': FORMAT, 'complete': not missing, 'missing_variants': missing, 'key': sc.key,
        'request': request_doc(args),
        'prompt_set': {'prompts': prompts_digest(sc.prompts), 'eval_positions': sum(len(sc.pos[n]) for n in sc.names)},
        'compute': {'dtype': 'float32', 'forward': 'unmodified HF Qwen4MoeText* modules, layer-major, single sequence, '
                                                  'no cache, attention_mask=None, exact HF router',
                    'quantisation': 'group 64 along the last dimension, per-group min / (max-min)/(2^b-1) rounded to '
                                    'fp16, q=rint((w-b)/s) clamped, dequant q*s+b in fp32 (phase1/pack/quant.py)',
                    'weights_in_fp32': 'bf16 checkpoint values widened exactly',
                    'routed_experts': 'exact' if not args.expert_bits else f'fake-quantised to {args.expert_bits} bits '
                                                                          f'in baseline and every variant',
                    'logits': 'fp32 F.linear(mixer rows, lm_head) at the eval positions; KL in float64'},
        'source': run.identity, 'class_inventory': sc.inventory, 'class_layers': {k: v for k, v in sc.class_layers.items()},
        'omissions': [
            {'what': 'mtp_fc', 'why': 'multi-token-prediction head is not on the HF text forward path; no golden '
                                       'logits exist to measure it against'},
            {'what': 'routed experts', 'why': 'not a resident class; exact in every variant unless --expert-bits'},
            {'what': 'norms, convolutions, recurrence constants, biases', 'why': 'never quantised by the packer'},
            {'what': 'joint (multi-class) plans', 'why': 'per-class frontiers only, by design'}],
        'absent_classes': absent,
        'files': files, 'peak_rss_gib': round(run.guard.peak, 3), 'elapsed_s': round(elapsed, 1),
        'versions': versions()}
    write_json(sc.sdir / 'manifest.json', manifest)
    shutil.rmtree(sc.sdir / 'passes', ignore_errors=True)
    run.log(f'search: {"complete" if not missing else "INCOMPLETE, missing " + str(missing)}; frontier at '
            f'{sc.sdir / "frontier.json"}')
    return manifest
