"""Offline replay of the frozen golden routing against a pure-LRU slab of low-plane (`lo2`) expert slots.

No model runs here. The bit-plane design keeps every expert's high planes (`hi2` + scale/bias) resident and streams each
expert's 786,432-byte low plane through a global LRU slab; an access whose low plane is not resident is a *miss*. This
script measures how often that happens on the 20 locked prompts, token by token, so the tested bottom-1 / random miss
policies (`miss.py`) can be compared with a miss pattern a finite slab actually produces.

Source: the BF16 golden reference forward (`golden/layers/L??.safetensors`: `router_topk`, `router_logits`), not the exact-Q4
routing of the bit-plane run (which saved only aggregate statistics). Stream order is token-major, then layer 0..39, then
router rank 0..7, over the teacher-forced prompt+response tokens of `prompts.json` order; the access key is
`layer * 256 + expert`. No pruning, no prefill batching, cold cache at the start of every scope.

    continuous   one slab carried across the 20 prompts in order
    per_prompt   the slab is emptied before every prompt

Replacement is exact LRU on a unified slab: a hit moves the entry to the MRU end, a miss reads the low plane, inserts it
and evicts the LRU entry when full (the same semantics as `phase0/sim/cachesim.cpp::run_lru`; `--crosscheck` runs that
binary on the same IDs). Every miss is demand-filled, so the miss stream is what the engine would read if it always waited.

Prefetch variants add one causal predictor: after the demand accesses of layer step (t, l), the previous token's routed
experts of layer `l + lead` (taken modulo the layer count into the next token) that are not resident are read into the slab,
flagged as prefetched. Their first demand access is counted as a `prefetch hit`, separately from a `resident hit`. Whether
the read finishes within `lead` layer steps is not observable offline, so both bounds are reported: prefetch hits counted as
hits (ideal readiness) and as misses (late).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from .miss import parse_variant

TOP_K, EXPERTS = 8, 256
LOW_PLANE_BYTES = 786_432          # one expert's lo2 plane: the bytes read per miss
HIGH_BYTES_PER_EXPERT = 983_040    # hi2 plane 786,432 + group-64 fp16 scale and bias 196,608
RESIDENT_BYTES = 1_794_572_288     # resident.bin of the native pack (phase1/results/packed-manifest.json.gz)
BUDGETS_GB = (16, 12, 10)          # decimal bytes, as in PLAN.md
TESTED = ('rank:0.25', 'rank:0.96', 'rank:1', 'uniform:0.03125', 'uniform:0.12')
SCOPES = ('continuous', 'per_prompt')
HIT, PREFETCH_HIT, MISS = 0, 1, 2
CACHESIM = Path(__file__).resolve().parents[2] / 'phase0' / 'sim' / 'cachesim.cpp'


# ---- capacity ---------------------------------------------------------------------------------------------------------
def capacity_bounds(n_experts: int) -> dict[str, dict]:
    """Low-plane slots left after all high planes and resident.bin; negative `free_bytes` means the high planes do not fit."""
    out = {}
    for gb in BUDGETS_GB:
        free = gb * 10 ** 9 - n_experts * HIGH_BYTES_PER_EXPERT - RESIDENT_BYTES
        out[f'{gb} GB'] = {'budget_bytes': gb * 10 ** 9, 'free_bytes': free,
                           'slots': free // LOW_PLANE_BYTES if free >= 0 else None}
    return out


# ---- golden routing -------------------------------------------------------------------------------------------------
@dataclass
class Routing:
    names: list[str]
    domains: list[str]
    lengths: list[int]
    ids: np.ndarray        # int16 [tokens, layers, top_k], rank order (slot 0 = highest routing weight)
    weights: np.ndarray    # float32 [tokens, layers, top_k], top-k softmax probabilities renormalised (norm_topk_prob)
    eval_mask: np.ndarray  # bool [tokens]: response positions of prompts.json `eval_positions`
    checks: dict

    def spans(self) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(self.lengths)])

    def keys(self, which: list[int] | None = None) -> tuple[np.ndarray, list[int]]:
        which = list(range(len(self.names))) if which is None else which
        sp = self.spans()
        ids = np.concatenate([self.ids[sp[i]:sp[i + 1]] for i in which])
        layer = np.arange(ids.shape[1], dtype=np.int32)[None, :, None]
        return ids.astype(np.int32) + layer * EXPERTS, [self.lengths[i] for i in which]


def load_routing(golden: Path, prompts_path: Path) -> Routing:
    """Read router_topk / router_logits of every layer file; the IDs must already be in descending-probability order."""
    prompts = json.loads(prompts_path.read_text())['prompts']
    files = sorted((golden / 'layers').glob('L??.safetensors'))
    if [f.stem for f in files] != [f'L{i:02d}' for i in range(len(files))]:
        raise ValueError(f'{golden}/layers: layer files are not a contiguous L00..L{len(files) - 1:02d} run')
    lengths = [len(p['ids']) for p in prompts]
    sp = np.concatenate([[0], np.cumsum(lengths)])
    ids = np.empty((sp[-1], len(files), TOP_K), np.int16)
    weights = np.empty(ids.shape, np.float32)
    checks = {'rank_order_violations': 0, 'selected_set_violations': 0, 'duplicate_ids': 0,
              'adjacent_equal_logits_slot_pairs': 0, 'equal_logits_slot6_slot7': 0}
    for l, path in enumerate(files):
        with safe_open(str(path), framework='pt') as f:
            for p, a, b in zip(prompts, sp[:-1], sp[1:]):
                topk = f.get_tensor(f"{p['name']}/router_topk").long()
                logits = f.get_tensor(f"{p['name']}/router_logits").float()
                if topk.shape != (b - a, TOP_K) or logits.shape != (b - a, EXPERTS):
                    raise ValueError(f"{path.name}: {p['name']} routing shapes {tuple(topk.shape)}, {tuple(logits.shape)}")
                chosen = logits.gather(1, topk)
                rest = logits.scatter(1, topk, -torch.inf)
                checks['rank_order_violations'] += int((chosen[:, :-1] < chosen[:, 1:]).sum())
                checks['selected_set_violations'] += int((chosen[:, -1] < rest.max(1).values).sum())
                checks['duplicate_ids'] += int((topk.sort(1).values[:, 1:] == topk.sort(1).values[:, :-1]).sum())
                checks['adjacent_equal_logits_slot_pairs'] += int((chosen[:, :-1] == chosen[:, 1:]).sum())
                checks['equal_logits_slot6_slot7'] += int((chosen[:, -2] == chosen[:, -1]).sum())
                prob = logits.softmax(-1).gather(1, topk)
                ids[a:b, l] = topk.numpy()
                weights[a:b, l] = (prob / prob.sum(1, keepdim=True)).numpy()
    if checks['rank_order_violations'] or checks['selected_set_violations'] or checks['duplicate_ids']:
        raise ValueError(f'golden router_topk is not the descending top-{TOP_K} of router_logits: {checks}')
    eval_mask = np.zeros(sp[-1], bool)
    for p, a in zip(prompts, sp[:-1]):
        eval_mask[a + np.asarray(p['eval_positions'], dtype=np.int64)] = True
    return Routing([p['name'] for p in prompts], [p['domain'] for p in prompts], lengths, ids, weights, eval_mask, checks)


# ---- replay ---------------------------------------------------------------------------------------------------------
@dataclass
class Replay:
    outcome: np.ndarray      # uint8 [tokens, layers, top_k]: HIT, PREFETCH_HIT or MISS per access
    prefetch_reads: np.ndarray  # uint8 [tokens, layers]: low planes read by prefetch issued at that layer step


def replay(keys: np.ndarray, lengths: list[int], cap: int, *, per_prompt: bool, lead: int = 0) -> Replay:
    """Exact LRU over `keys` [tokens, layers, top_k] in token-major / layer / rank order, cold at the start."""
    n, layers, k = keys.shape
    if cap < 1:
        raise ValueError('capacity must be at least one slot')
    if not 0 <= lead <= layers:
        raise ValueError(f'prefetch lead must be in [0, {layers}] layer steps')
    out, pf = bytearray(n * layers * k), bytearray(n * layers)
    cache: OrderedDict[int, bool] = OrderedDict()   # key -> read by prefetch and not yet used by a demand access
    o = step = base = 0
    for length in lengths:
        if per_prompt:
            cache.clear()
        route = keys[base:base + length].tolist()
        for t in range(length):
            for l in range(layers):
                for key in route[t][l]:
                    flag = cache.get(key)
                    if flag is None:
                        out[o] = MISS
                        if len(cache) >= cap:
                            cache.popitem(last=False)
                        cache[key] = False
                    else:
                        cache.move_to_end(key)
                        if flag:
                            out[o] = PREFETCH_HIT
                            cache[key] = False
                    o += 1
                if lead:
                    tt, ll = divmod(t * layers + l + lead, layers)
                    if 1 <= tt < length:
                        for key in route[tt - 1][ll]:
                            if key not in cache:
                                if len(cache) >= cap:
                                    cache.popitem(last=False)
                                cache[key] = True
                                pf[step] += 1
                step += 1
        base += length
    return Replay(np.frombuffer(out, np.uint8).reshape(n, layers, k), np.frombuffer(pf, np.uint8).reshape(n, layers))


# ---- statistics -----------------------------------------------------------------------------------------------------
def quantile(sorted_values: np.ndarray, q: float) -> int:
    return int(sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))])


def summarize(r: Routing, rep: Replay, rank_masks: dict[str, np.ndarray], lead: int) -> dict:
    """Statistics of one replay. `rank_masks[name]` is the bool [tokens, layers] set of positions where the rank policy
    `name` would serve its bottom-ranked slot from hi2; it is intersected with the replay's rank-(K-1) misses."""
    out = rep.outcome
    n, layers, k = out.shape
    miss = out == MISS
    accesses, steps = out.size, n * layers
    per_step = miss.sum(2)
    per_token = np.sort(per_step.sum(1))
    sp = r.spans()
    ev = r.eval_mask
    res = {
        'accesses': accesses,
        'miss_slots': int(miss.sum()),
        'miss_fraction': float(miss.mean()),
        'miss_fraction_eval_positions': float(miss[ev].mean()),
        'miss_fraction_context_positions': float(miss[~ev].mean()),
        'weight_mass_missed': float(r.weights[miss].sum() / r.weights.sum()),
        'by_rank': [{'rank': i, 'miss_slots': int(miss[:, :, i].sum()), 'miss_fraction': float(miss[:, :, i].mean()),
                     'share_of_misses': float(miss[:, :, i].sum() / max(1, miss.sum()))} for i in range(k)],
        'layer_steps': steps,
        'layer_step_miss_histogram': np.bincount(per_step.ravel(), minlength=k + 1).tolist(),
        'layer_steps_with_miss': int((per_step > 0).sum()),
        'layer_steps_with_multiple_misses': int((per_step > 1).sum()),
        'misses_per_token': {'mean': float(per_token.mean()), 'p50': quantile(per_token, .5),
                             'p90': quantile(per_token, .9), 'p99': quantile(per_token, .99), 'max': int(per_token[-1])},
        'demand_read_bytes': int(miss.sum()) * LOW_PLANE_BYTES,
        'demand_read_bytes_per_token_mean': float(miss.sum() * LOW_PLANE_BYTES / n),
        'max_demand_reads_per_layer_step': int(per_step.max()),
        'per_layer_miss_fraction': miss.mean((0, 2)).tolist(),
        'per_prompt': [{'name': nm, 'tokens': int(b - a), 'miss_fraction': float(miss[a:b].mean())}
                       for nm, a, b in zip(r.names, sp[:-1], sp[1:])],
    }
    if lead:
        late = out != HIT
        issued, used = int(rep.prefetch_reads.sum()), int((out == PREFETCH_HIT).sum())
        reads = per_step + rep.prefetch_reads
        res['prefetch'] = {
            'lead_layer_steps': lead,
            'resident_hit_fraction': float((out == HIT).mean()),
            'prefetch_hit_fraction': float((out == PREFETCH_HIT).mean()),
            'miss_fraction_if_prefetch_ready': res['miss_fraction'],
            'miss_fraction_if_prefetch_late': float(late.mean()),
            'prefetch_reads': issued,
            'prefetch_reads_used': used,
            'prefetch_reads_unused': issued - used,
            'prefetch_read_bytes': issued * LOW_PLANE_BYTES,
            'total_read_bytes': (issued + int(miss.sum())) * LOW_PLANE_BYTES,
            'max_reads_per_layer_step': int(reads.max()),
            'layer_steps_over_8_reads': int((reads > k).sum()),
        }
        return res
    top = miss[:, :, k - 1]
    others = miss[:, :, :k - 1].any(2)
    stalled = int((per_step > 0).sum())
    res['rank_last_admission'] = {}
    for name, admit in rank_masks.items():
        both = top & admit
        res['rank_last_admission'][name] = {
            'admitted_positions': int(admit.sum()),
            'rank_last_misses': int(top.sum()),
            'rank_last_misses_admitted': int(both.sum()),
            'admitted_share_of_miss_slots': float(both.sum() / max(1, miss.sum())),
            'admitted_fraction_of_accesses': float(both.sum() / accesses),
            'layer_steps_fully_cleared': int((both & ~others).sum()),
            'layer_steps_fully_cleared_share_of_stalled': float((both & ~others).sum() / max(1, stalled)),
            'remaining_miss_slots': int(miss.sum() - both.sum()),
            'remaining_read_bytes': int(miss.sum() - both.sum()) * LOW_PLANE_BYTES,
        }
    return res


def kl_gate_policies(r: Routing, seed: int) -> tuple[dict, dict[str, np.ndarray]]:
    """Slot fraction, routing-weight mass and rank composition of the miss policies the KL gate tested, evaluated on the
    golden routing (the KL run used each variant's own routing, so uniform-policy figures are close but not identical)."""
    layers, k = r.ids.shape[1:]
    sp = r.spans()
    desc, rank_masks = {}, {}
    for spec in TESTED:
        pol = parse_variant(spec, seed=seed, top_k=k, num_experts=EXPERTS)
        mask = np.zeros(r.ids.shape, bool)
        for pi, (a, b) in enumerate(zip(sp[:-1], sp[1:])):
            for l in range(layers):
                mask[a:b, l] = pol.mask(pi, l, torch.from_numpy(r.ids[a:b, l].astype(np.int64))).numpy()
        desc[pol.id] = {'kind': spec.partition(':')[0], 'slot_fraction': float(mask.mean()),
                        'weight_mass_missed': float(r.weights[mask].sum() / r.weights.sum()),
                        'share_by_rank': (mask.sum((0, 1)) / max(1, mask.sum())).tolist()}
        if spec.startswith('rank:'):
            rank_masks[pol.id] = mask[:, :, k - 1]
    return desc, rank_masks


# ---- cachesim cross-check -------------------------------------------------------------------------------------------
def export_cachesim_trace(r: Routing, which: list[int], out: Path) -> None:
    """Write the selected prompts in the trace_router layout `phase0/sim/cachesim.cpp` reads."""
    out.mkdir(parents=True, exist_ok=True)
    sp = r.spans()
    (out / 'meta.json').write_text(json.dumps({'n_layer': r.ids.shape[1], 'k': TOP_K, 'n_expert': EXPERTS}))
    rows = []
    for i in which:
        (out / f'{r.names[i]}.topk.u8').write_bytes(r.ids[sp[i]:sp[i + 1]].astype(np.uint8).tobytes())
        (out / f'{r.names[i]}.w.f16').write_bytes(r.weights[sp[i]:sp[i + 1]].astype('<f2').tobytes())
        rows.append(f'{r.names[i]}\t{r.domains[i]}\t{r.lengths[i]}')
    (out / 'index.tsv').write_text('\n'.join(rows) + '\n')


def crosscheck_cachesim(r: Routing, names: list[str], caps: list[int], seed: int = 7) -> dict:
    """Run cachesim's `lru` on four prompts (its test half is the two documents at odd positions of a seeded shuffle,
    concatenated) and require our continuous replay of the same two documents to give identical per-step miss histograms."""
    which = [r.names.index(n) for n in names]
    with tempfile.TemporaryDirectory() as tmp:
        exe, trace = Path(tmp) / 'cachesim', Path(tmp) / 'trace'
        export_cachesim_trace(r, which, trace)
        subprocess.run(['c++', '-O2', '-std=c++17', '-o', str(exe), str(CACHESIM)], check=True)
        res = json.loads(subprocess.run([str(exe), '--trace', str(trace), '--caps', ','.join(map(str, caps)),
                                         '--seed', str(seed), '--pinned-caps', '1', '--prefill-chunks', '16'],
                                        check=True, capture_output=True, text=True).stdout)
    theirs = {run['capacity']: run['layer_miss_hist'] for run in res['runs'] if run['policy'] == 'lru'}
    out = {'cachesim': str(CACHESIM.relative_to(CACHESIM.parents[2])), 'prompts': names, 'seed': seed,
           'test_tokens': res['test_tokens'], 'caps': {}, 'matched_order': None}
    for order in itertools.permutations(which, res['test_docs']):
        if sum(r.lengths[i] for i in order) != res['test_tokens']:
            continue
        keys, lengths = r.keys(list(order))
        mine = {c: np.bincount((replay(keys, lengths, c, per_prompt=False).outcome == MISS).sum(2).ravel(),
                               minlength=TOP_K + 1).tolist() for c in caps}
        if all(mine[c] == theirs[c] for c in caps):
            out['matched_order'] = [r.names[i] for i in order]
            out['caps'] = {str(c): {'layer_step_miss_histogram': mine[c], 'cachesim_layer_miss_hist': theirs[c]} for c in caps}
            break
    out['exact'] = out['matched_order'] is not None
    return out


# ---- report ---------------------------------------------------------------------------------------------------------
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_report(r: Routing, golden: Path, prompts_path: Path, caps: list[int], leads: list[int], seed: int,
                 crosscheck: list[str]) -> dict:
    n, layers, k = r.ids.shape
    bounds = capacity_bounds(layers * EXPERTS)
    label = {b['slots']: name for name, b in bounds.items() if b['slots'] is not None}
    policies, rank_masks = kl_gate_policies(r, seed)
    keys, lengths = r.keys()
    runs = []
    for scope in SCOPES:
        for cap in caps:
            for lead in [0, *leads]:
                rep = replay(keys, lengths, cap, per_prompt=scope == 'per_prompt', lead=lead)
                runs.append({'scope': scope, 'capacity': cap, 'budget': label.get(cap), 'prefetch_lead': lead,
                             **summarize(r, rep, rank_masks, lead)})
    floor = (layers - 1) * k + 1   # a reuse always has the other layers' (layers-1)*k distinct keys in between
    floor_miss = {str(c): float((replay(keys, lengths, c, per_prompt=False).outcome == MISS).mean()) for c in (floor - 1, floor)}
    manifest = golden / 'manifest.json'
    return {
        'format': 'm1-bitplane-cache-replay-v1',
        'source': {
            'routing': 'BF16 golden reference forward: router_topk of golden/layers/L*.safetensors; NOT the exact-Q4 routing '
                       'of the bit-plane run (that run saved aggregate statistics only)',
            'golden_manifest_sha256': sha256(manifest) if manifest.exists() else None,
            'prompts_sha256': sha256(prompts_path), 'seed': seed,
            'prompts': [{'name': nm, 'domain': d, 'tokens': t} for nm, d, t in zip(r.names, r.domains, r.lengths)],
            'tokens': n, 'layers': layers, 'top_k': k, 'accesses': n * layers * k,
            'eval_position_tokens': int(r.eval_mask.sum()),
            'rank_order_checks': r.checks,
        },
        'stream': 'teacher-forced golden prompt+response tokens, token-major, layers 0..L-1, router ranks 0..K-1; one access '
                  'per (token, layer, selected expert); no pruning; no batched prefill',
        'assumptions': [
            'Slot = one expert low plane (786,432 B); a hit means the low plane is resident, so the expert computes exactly '
            'at Q4; every miss reads the plane (demand fill) and evicts the LRU slot when full.',
            'Capacity bounds are decimal-byte arithmetic after all 10,240 high planes (983,040 B each) and resident.bin '
            '(1,794,572,288 B); KV state, activations and OS headroom would lower them further.',
            'At a 10 GB budget the high planes alone do not fit, so no slot count exists there; zero slots is not a feasible '
            'configuration at 10 GB and is not reported.',
            'Whether a miss stalls the engine, and for how long, is not observable offline; only miss counts and read bytes are.',
            'Counterfactual only: the replay does not make misses cheaper, and it gives no basis for choosing a miss rate.',
        ],
        'capacity_bounds': bounds,
        'capacity_floor': {'slots': floor, 'continuous_miss_fraction': floor_miss},
        'tested_policies': policies,
        'replays': runs,
        'crosscheck': crosscheck_cachesim(r, crosscheck, sorted({*caps, floor - 1, floor})) if crosscheck else None,
    }


def pct(x: float, digits: int = 2) -> str:
    return f'{100 * x:.{digits}f}%'


def render_markdown(rep: dict) -> str:
    src, runs = rep['source'], rep['replays']
    demand = [x for x in runs if not x['prefetch_lead']]
    ln = ['# Bit-plane low-plane cache replay (offline)', '',
          f"Source: {src['routing']}.", '',
          f"{src['tokens']} tokens x {src['layers']} layers x {src['top_k']} ranks = {src['accesses']:,} accesses over "
          f"{len(src['prompts'])} prompts (prompts.json order, seed {src['seed']} for the hash policies). Stream: {rep['stream']}. "
          f"Golden manifest sha256 `{src['golden_manifest_sha256']}`, prompts sha256 `{src['prompts_sha256']}`.", '',
          f"Router IDs are rank-sorted: {src['rank_order_checks']['rank_order_violations']} order and "
          f"{src['rank_order_checks']['selected_set_violations']} top-k-set violations against `router_logits` in every layer "
          f"and prompt; {src['rank_order_checks']['equal_logits_slot6_slot7']} (token, layer) pairs have equal logits in slots 6 and 7.",
          '', '## Assumptions and capacity bounds', '']
    ln += [f'- {a}' for a in rep['assumptions']]
    ln += ['', '| Engine budget | Free bytes after hi2 + resident.bin | Low-plane slots |', '|---|---:|---:|']
    for name, b in rep['capacity_bounds'].items():
        ln.append(f"| {name} | {b['free_bytes']:,} | {b['slots'] if b['slots'] is not None else 'high planes do not fit'} |")
    ln += ['', '## Demand-only exact LRU', '',
           '| Scope | Slots | Budget | Miss slots | Miss fraction | Eval positions | Context positions | Weight mass missed | '
           'Steps with a miss | Steps with 2+ misses | Misses/token mean, p50, p99 | Read GB | Read MB/token |',
           '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|']
    for x in demand:
        t = x['misses_per_token']
        ln.append(f"| {x['scope']} | {x['capacity']} | {x['budget'] or ''} | {x['miss_slots']:,} | {pct(x['miss_fraction'])} | "
                  f"{pct(x['miss_fraction_eval_positions'])} | {pct(x['miss_fraction_context_positions'])} | "
                  f"{pct(x['weight_mass_missed'])} | {pct(x['layer_steps_with_miss'] / x['layer_steps'])} | "
                  f"{pct(x['layer_steps_with_multiple_misses'] / x['layer_steps'])} | {t['mean']:.1f}, {t['p50']}, {t['p99']} | "
                  f"{x['demand_read_bytes'] / 1e9:.2f} | {x['demand_read_bytes_per_token_mean'] / 1e6:.1f} |")
    ln += ['', 'Miss fraction by router rank (fraction of that rank\'s accesses; rank 0 = highest routing weight):', '',
           '| Scope | Slots | ' + ' | '.join(f'r{i}' for i in range(src['top_k'])) + ' |',
           '|---|---:|' + '---:|' * src['top_k']]
    for x in demand:
        ln.append(f"| {x['scope']} | {x['capacity']} | " + ' | '.join(pct(b['miss_fraction']) for b in x['by_rank']) + ' |')
    ln += ['', 'Layer steps by number of misses (0..8):', '', '| Scope | Slots | ' + ' | '.join(str(i) for i in range(src['top_k'] + 1)) + ' |',
           '|---|---:|' + '---:|' * (src['top_k'] + 1)]
    for x in demand:
        ln.append(f"| {x['scope']} | {x['capacity']} | " + ' | '.join(f'{v:,}' for v in x['layer_step_miss_histogram']) + ' |')
    fl = rep['capacity_floor']
    lo, hi = (str(fl['slots'] - 1), str(fl['slots']))
    ln += ['', f"Between two uses of one expert the stream touches at least {fl['slots'] - 1} distinct keys of the other layers "
           f"(layers - 1 times K), so exact LRU cannot hit below {fl['slots']} slots: continuous miss fraction "
           f"{pct(fl['continuous_miss_fraction'][lo])} at {lo} slots, {pct(fl['continuous_miss_fraction'][hi])} at {hi}. "
           'A capacity under the floor misses every access whatever the routing locality.']
    ln += ['', '## Rank-7 misses a bottom-1 hash policy could admit', '',
           'Upper bound: a rank-7 (lowest-weight) miss is counted as hideable when the tested rank policy\'s hash selects '
           'that (prompt, layer, position) for hi2; every other miss would still need its read. A layer step is cleared only '
           'when all of its misses are admitted rank-7 slots.', '',
           '| Scope | Slots | Policy | Rank-7 misses | Admitted | Admitted / all misses | Admitted / all accesses | '
           'Stalled steps cleared | Remaining read GB |', '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for x in demand:
        for name, a in x['rank_last_admission'].items():
            ln.append(f"| {x['scope']} | {x['capacity']} | {name} | {a['rank_last_misses']:,} | {a['rank_last_misses_admitted']:,} | "
                      f"{pct(a['admitted_share_of_miss_slots'])} | {pct(a['admitted_fraction_of_accesses'])} | "
                      f"{pct(a['layer_steps_fully_cleared_share_of_stalled'])} | {a['remaining_read_bytes'] / 1e9:.2f} |")
    ln += ['', '## Tested policies on the same golden routing', '',
           '| Policy | Slot fraction | Weight mass | Rank composition r0..r7 |', '|---|---:|---:|---|']
    for name, p in rep['tested_policies'].items():
        ln.append(f"| {name} | {pct(p['slot_fraction'], 3)} | {pct(p['weight_mass_missed'])} | "
                  + ', '.join(f'{100 * v:.0f}%' for v in p['share_by_rank']) + ' |')
    ln += ['', 'The KL gate perturbed only the slots in these sets. An LRU miss stream spreads over all ranks (table above), so its '
           'weight mass per missed slot is higher than the bottom-1 policies\' at the same slot fraction.']
    pf = [x for x in runs if x['prefetch_lead']]
    if pf:
        ln += ['', '## Prefetch from the previous token\'s route', '',
               'After layer step (t, l) the previous token\'s experts of layer l+lead that are not resident are read in. Hits on '
               'those entries are `prefetch hits`; the read may not have finished in `lead` layer steps, so the miss fraction is '
               'bounded between "ready" (prefetch hits count as hits) and "late" (they count as misses). The demand-only miss '
               'fraction is the row with lead 0 above. A read is issued only for a candidate that is no longer resident, so '
               'prefetch adds reads only where the demand-only LRU already lost the previous token\'s experts.', '',
               '| Scope | Slots | Lead | Resident hit | Prefetch hit | Miss, ready | Miss, late | Demand-only miss | Prefetch reads | '
               'Prefetch reads used | Total read GB | Demand-only read GB | Max reads/step |',
               '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        base = {(x['scope'], x['capacity']): x for x in demand}
        for x in pf:
            p, b = x['prefetch'], base[(x['scope'], x['capacity'])]
            ln.append(f"| {x['scope']} | {x['capacity']} | {p['lead_layer_steps']} | {pct(p['resident_hit_fraction'])} | "
                      f"{pct(p['prefetch_hit_fraction'])} | {pct(p['miss_fraction_if_prefetch_ready'])} | "
                      f"{pct(p['miss_fraction_if_prefetch_late'])} | {pct(b['miss_fraction'])} | {p['prefetch_reads']:,} | "
                      f"{pct(p['prefetch_reads_used'] / max(1, p['prefetch_reads']))} | {p['total_read_bytes'] / 1e9:.2f} | "
                      f"{b['demand_read_bytes'] / 1e9:.2f} | {p['max_reads_per_layer_step']} |")
    cc = rep['crosscheck']
    if cc:
        ln += ['', '## Cross-check against `phase0/sim/cachesim.cpp`', '',
               f"Prompts {', '.join(cc['prompts'])}; cachesim `lru` (seed {cc['seed']}, test half = {cc['test_tokens']} tokens) vs "
               f"this replay of {cc['matched_order']}: per-step miss histograms {'identical' if cc['exact'] else 'DIFFER'} at "
               f"capacities {', '.join(cc['caps']) if cc['exact'] else 'n/a'}."]
    ln += ['', 'No default miss rate or slot count follows from this counterfactual: the tested policies change which slot is '
           'approximated, while this replay only counts which accesses a finite slab would miss.']
    return '\n'.join(ln) + '\n'


def main() -> None:
    root = Path(__file__).resolve().parents[1] / 'results'
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--golden', type=Path, required=True, help='reference-output/golden (layers/L??.safetensors, manifest.json)')
    ap.add_argument('--prompts', type=Path, help='prompts.json (default: ../prompts.json beside --golden)')
    ap.add_argument('--caps', default='', help='slot capacities; default: the 16 GB and 12 GB bounds')
    ap.add_argument('--prefetch-leads', default='1,4,8', help='layer steps between prefetch issue and use; empty disables')
    ap.add_argument('--seed', type=int, default=0, help='miss-policy seed of the bit-plane run')
    ap.add_argument('--crosscheck', default='', help='four prompt names to compare against cachesim.cpp')
    ap.add_argument('--out-json', type=Path, default=root / 'bitplane-cache-replay.json')
    ap.add_argument('--out-md', type=Path, default=root / 'bitplane-cache-replay.md')
    a = ap.parse_args()
    prompts = a.prompts or a.golden.parent / 'prompts.json'
    r = load_routing(a.golden, prompts)
    bounds = capacity_bounds(r.ids.shape[1] * EXPERTS)
    caps = [int(c) for c in a.caps.split(',') if c] or sorted(b['slots'] for b in bounds.values() if b['slots'] is not None)
    report = build_report(r, a.golden, prompts, caps, [int(x) for x in a.prefetch_leads.split(',') if x], a.seed,
                          [n for n in a.crosscheck.split(',') if n])
    a.out_json.write_text(json.dumps(report, indent=1) + '\n')
    a.out_md.write_text(render_markdown(report))
    print(f'wrote {a.out_json} and {a.out_md}')


if __name__ == '__main__':
    main()
