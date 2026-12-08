"""Joint-quality gate: one candidate Phase 1 pack against the routed-Q4 base pack, paired per prompt and per position.

    prereg    freeze the evidence list, tolerances and base identity BEFORE any candidate score exists (refuses to overwrite)
    identity  manifest-level diff of a candidate pack against the base pack (which classes/layers changed, bytes)
    run       identity gate, then ONE exact-q4 CPU forward of the candidate (`phase2.bitplane.run --variants q4`) that
              also writes the first-position fp32 logit rows; an identical pack is labelled and never re-run
    compare   paired evaluation of a finished candidate run against the base `final.npz` under the frozen criteria

The base is the verified Phase 1 pack plan (routed experts Q4); its per-position KL/top-1 arrays are the already
measured `final.npz` of the 40-layer run. Scores are KL(BF16 golden || pack) at the 2442 locked eval positions of the
20 locked prompts. Nothing here is an absolute quality claim: the receipt states what absolute evidence is missing.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from phase1.reference.common import write_json
from phase1.reference.metrics import aggregate, agreement

from .pack import sha256_file
from .report import BASE as VARIANT, _bootstrap, _mean

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'phase2' / 'results'
DEFAULTS = {
    'base_manifest': ROOT / 'phase1' / 'results' / 'packed-manifest.json.gz',
    'base_final': RESULTS / 'quality-gate' / 'base-q4-final.npz',
    'base_results': RESULTS / 'bitplane-kl.json',
    'base_rows': RESULTS / 'bitplane-q4-logit-rows',
    'oracle_rows': ROOT / 'phase2' / 'oracle' / 'results' / 'logits',
    'prompt_lock': ROOT / 'phase1' / 'reference' / 'prompts_v1.lock.json',
    'frontier': ROOT / 'phase1' / 'results' / 'kl-20261208' / 'summary.json',
    'prereg': RESULTS / 'quality-prereg.json',
}
PREREG_FORMAT = 'm1-quality-prereg-v1'
RECEIPT_FORMAT = 'm1-quality-receipt-v1'

# Frozen with the prereg file. The first three tolerances are the PLAN.md Phase 2 engineering tolerances already used by
# `report.GATE` (relative to the base pack); the ratios and the improvement tier are fixed here, before any candidate
# score exists. `evaluate` refuses a prereg whose criteria differ from this literal.
CRITERIA = {
    'population': {'prompts': 20, 'eval_positions': 2442, 'search_prompts': 12, 'heldout_prompts': 8},
    'metric': 'forward KL(BF16 golden || candidate) in nats at the locked eval positions; macro = mean over prompts of '
              'per-prompt means; prompts weigh equally; top-1 = arg-max agreement with the BF16 golden',
    'pairing': 'every candidate position is paired with the base pack at the same prompt and eval position',
    'bootstrap': {'resamples': 10000, 'seed': 0, 'interval': 'percentile 95, prompts resampled with their own base values'},
    'checks': {
        'added_kl_ci95_upper_max': 0.01,
        'worst_prompt_added_kl_max': 0.05,
        'macro_top1_drop_pp_max': 1.0,
        'position_kl_p99_ratio_max': 1.10,
        'worst_prompt_kl_ratio_max': 1.10,
        'data_complete_finite': 'population matches, finite arrays, 40 layers done, same golden/prompts/config hashes as '
                                'base, same BF16 source, first-position rows consistent with the arrays',
    },
    'tier': {
        'regresses': 'any check fails',
        'non_regressing': 'every check passes',
        'improves': 'every check passes, upper bound of the macro added-KL interval < 0, held-out (non-search) prompts '
                    'macro added KL < 0, and macro top-1 drop <= 0 pp',
    },
    'report_only': ['search-prompt vs held-out split', 'domains', 'paired top-1 flips with exact sign test',
                    'position-level tails and worst positions', 'first-position logits vs golden and base',
                    'routing agreement with golden', 'size and plan-table slot arithmetic'],
    'absolute': 'unproven by construction: see ABSOLUTE_GAPS; the receipt prints reference points, never a pass/fail',
    'size': {'low_plane_bytes': 786432, 'plan_table_slots_after_resident': {'16GB': 5263, '12GB': 176},
             'rule': 'report only: delta resident bytes, low slots lost = ceil(delta / low_plane_bytes); a candidate whose '
                     'extra resident bytes exceed the 12GB row slots*low_plane_bytes is flagged'},
}
ABSOLUTE_GAPS = [
    'PLAN.md Phase 0 gate: top-1 and KL against llama.cpp UD-Q4_K_XL needs matched full-vocabulary baseline logits; the '
    'M4 baseline receipt holds throughput only, and the pinned worker llama.cpp build has no llama-perplexity binary '
    '(build/bin: llama-cli, llama-server only)',
    'PLAN.md Phase 2 gate: greedy decoding matches the reference for 256 tokens on all 20 prompts; no 256-token CPU '
    'candidate decode exists (the native 40-layer receipt records 3 sampled first-position top-1 mismatches only)',
    'PLAN.md Phase 2 gate: KL within the Phase 1 budget; the frontier summary has kl_budget = null (no configured budget)',
    'PLAN.md Phase 2 gate: the tool-call suite parses; no suite or JSON-validity artifact exists (the four tool_* prompts '
    'are scored by KL only)',
]
NOTES = [
    'Scores are exact-Q4 decode, fp32 CPU forward, KL(BF16 golden || pack) at the 2442 locked eval positions of the 20 locked prompts; '
    'the candidate and the base share prompts, golden, config and positions, so every difference is the pack.',
    'The earlier CPU-vs-Metal agreement (20/20 first-position top-1, 9.91e-9 KL) is a dated reference for the base pack only; it is '
    'not BF16 parity and says nothing about this candidate. A candidate Metal comparison needs its own run against the exported '
    'first-position rows (q4_logit_rows).',
    'No throughput, speedup, CI or publication claim follows from this receipt.',
]


# ---- helpers -------------------------------------------------------------------------------------------------------
def load_json(path: Path):
    path = Path(path)
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)


def canon_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def bf16_to_f32(raw: bytes) -> np.ndarray:
    return (np.frombuffer(raw, '<u2').astype(np.uint32) << 16).view(np.float32)


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max()
    return x - (m + np.log(np.exp(x - m).sum()))


def row_kl(ref: np.ndarray, var: np.ndarray) -> float:
    lp = log_softmax(ref)
    return float((np.exp(lp) * (lp - log_softmax(var))).sum())


def exact_sign_p(b: int, c: int) -> float:
    """Two-sided exact binomial (p = 1/2) over the discordant pairs b, c."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def tensor_bytes(t: dict) -> int:
    return sum(n for _, n in t['planes'].values())


def sha_of(path: Path) -> str:
    return sha256_file(Path(path))


# ---- pack identity ---------------------------------------------------------------------------------------------------
def pack_identity(base: dict, cand: dict) -> dict:
    """Manifest-level comparison. Tensor crc32 values are the converter's own checks of the packed planes."""
    src_keys = ('repo', 'revision', 'config_sha256', 'index_sha256', 'index_total_size')
    same_source = all(base['source'].get(k) == cand['source'].get(k) for k in src_keys)
    bt = {t['name']: t for t in base['resident']['tensors']}
    ct = {t['name']: t for t in cand['resident']['tensors']}

    def sig(t):
        return (t['class'], t['storage'], t.get('bits'), tuple(t['shape']), t['crc32'])

    changed = sorted(n for n in bt.keys() & ct.keys() if sig(bt[n]) != sig(ct[n]))
    classes: dict[str, dict] = {}
    for n in changed:
        c = classes.setdefault(bt[n]['class'], {'tensors': 0, 'bits_base': set(), 'bits_cand': set(),
                                               'bytes_base': 0, 'bytes_cand': 0})
        c['tensors'] += 1
        c['bits_base'].add(bt[n].get('bits'))
        c['bits_cand'].add(ct[n].get('bits'))
        c['bytes_base'] += tensor_bytes(bt[n])
        c['bytes_cand'] += tensor_bytes(ct[n])
    for c in classes.values():
        c['bits_base'], c['bits_cand'] = sorted(c['bits_base']), sorted(c['bits_cand'])
    bx = {(f['layer'], bool(f.get('mtp'))): (f['bytes'], f['blob_crc32']) for f in base['experts']['files']}
    cx = {(f['layer'], bool(f.get('mtp'))): (f['bytes'], f['blob_crc32']) for f in cand['experts']['files']}
    experts_changed = sorted(k[0] for k in bx.keys() & cx.keys() if bx[k] != cx[k])
    experts_same = (bx.keys() == cx.keys() and not experts_changed and base['experts']['geometry'] == cand['experts']['geometry']
                    and base['experts']['first_offset'] == cand['experts']['first_offset'])
    be = {e['layer']: {k: v for k, v in e.items()} for e in base['engram']}
    ce = {e['layer']: {k: v for k, v in e.items()} for e in cand['engram']}
    engram_changed = sorted(k for k in be.keys() & ce.keys() if be[k] != ce[k])
    engram_same = be.keys() == ce.keys() and not engram_changed
    resident_same = base['resident']['sha256'] == cand['resident']['sha256']
    return {
        'base_pack_id': base['pack_id'], 'candidate_pack_id': cand['pack_id'],
        'same_bf16_source': same_source,
        'resident_sha256': {'base': base['resident']['sha256'], 'candidate': cand['resident']['sha256']},
        'quant': {'base': base['quant'], 'candidate': cand['quant']},
        'tensors': {'changed': len(changed), 'only_base': sorted(bt.keys() - ct.keys()),
                    'only_candidate': sorted(ct.keys() - bt.keys())},
        'classes_changed': classes,
        'experts': {'identical': experts_same, 'changed_layers': experts_changed},
        'engram': {'identical': engram_same, 'changed_layers': engram_changed},
        'identical': bool(same_source and resident_same and not changed and experts_same and engram_same
                          and bt.keys() == ct.keys()),
    }


def size_report(base: dict, cand: dict, spec: dict) -> dict:
    def sizes(m):
        return {'resident': m['resident']['bytes'], 'experts': sum(f['bytes'] for f in m['experts']['files']),
                'engram': sum(e['bytes'] for e in m['engram'])}

    b, c = sizes(base), sizes(cand)
    d = c['resident'] - b['resident']
    low = spec['low_plane_bytes']
    slots_delta = -math.ceil(d / low) if d > 0 else (-d) // low
    rows = {k: {'plan_table_slots_after_resident': s, 'slots_after_candidate_resident': s + slots_delta,
                'fits': s + slots_delta >= 0} for k, s in spec['plan_table_slots_after_resident'].items()}
    return {'base': b, 'candidate': c, 'delta_resident_bytes': d, 'delta_experts_bytes': c['experts'] - b['experts'],
            'delta_engram_bytes': c['engram'] - b['engram'], 'low_slot_delta': slots_delta, 'budget_rows': rows,
            'exceeds_12GB_row': d > spec['plan_table_slots_after_resident']['12GB'] * low,
            'basis': 'PLAN.md Phase 2 memory table; the slot counts are the plan arithmetic for resident bytes only (expert-file '
                     'byte changes are listed but not converted to slots), not a measured fit'}


# ---- reading per-position arrays ---------------------------------------------------------------------------------------
def load_population(npz: Path, lock: list[dict]) -> dict:
    a = np.load(npz)
    kl, top1 = {}, {}
    for p in lock:
        kl[p['name']] = np.asarray(a[f'kl_g/{VARIANT}/{p["name"]}'], dtype=np.float64)
        top1[p['name']] = np.asarray(a[f'top1_g/{VARIANT}/{p["name"]}'], dtype=bool)
        if len(kl[p['name']]) != p['n_eval_positions'] or len(top1[p['name']]) != p['n_eval_positions']:
            raise ValueError(f'{npz}: {p["name"]} has {len(kl[p["name"]])} positions, lock says {p["n_eval_positions"]}')
    return {'kl': kl, 'top1': top1}


def population_ok(pop: dict) -> bool:
    return bool(all(np.isfinite(a).all() for a in pop['kl'].values()))


def read_rows(d: Path, dtype: str) -> dict[str, np.ndarray]:
    """name -> float32 logits row; every row is checked against the sha256 the index records."""
    d = Path(d)
    idx = json.loads((d / 'index.json').read_text())
    raw = (d / 'payload.bin').read_bytes()
    out = {}
    for c in idx['cases']:
        blob = raw[c['offset']:c['offset'] + c['bytes']]
        if hashlib.sha256(blob).hexdigest() != c['sha256']:
            raise ValueError(f'{d}: row {c["name"]} does not match its sha256')
        if c['dtype'] != dtype:
            raise ValueError(f'{d}: row {c["name"]} is {c["dtype"]}, expected {dtype}')
        out[c['name']] = bf16_to_f32(blob) if dtype == 'BF16' else np.frombuffer(blob, '<f4')
    return out


# ---- paired comparison ------------------------------------------------------------------------------------------------
def _stats(pp: dict[str, np.ndarray], domains: dict[str, str]) -> dict:
    a = aggregate(pp, domains)
    return {k: a[k] for k in ('macro', 'pooled', 'p50', 'p90', 'p99', 'max', 'domains', 'per_prompt', 'n_positions')}


def _subset(names, base_pp, cand_pp, n_boot, seed):
    d = np.array([cand_pp[n] - base_pp[n] for n in names])
    return {'prompts': len(names), 'base_macro': float(np.mean([base_pp[n] for n in names])),
            'candidate_macro': float(np.mean([cand_pp[n] for n in names])), 'macro_delta': float(d.mean()),
            'bootstrap': _bootstrap(d, n_boot, seed)}


def paired(base: dict, cand: dict, lock: list[dict], n_boot: int, seed: int) -> dict:
    names = [p['name'] for p in lock]
    domains = {p['name']: p['domain'] for p in lock}
    search = [p['name'] for p in lock if p['search']]
    held = [p['name'] for p in lock if not p['search']]
    bk, ck = base['kl'], cand['kl']
    bpp = {n: float(bk[n].mean()) for n in names}
    cpp = {n: float(ck[n].mean()) for n in names}
    dpp = {n: cpp[n] - bpp[n] for n in names}
    top_b = {n: base['top1'][n].mean() for n in names}
    top_c = {n: cand['top1'][n].mean() for n in names}
    base_stats, cand_stats = _stats(bk, domains), _stats(ck, domains)
    delta_pos = {n: ck[n] - bk[n] for n in names}
    pooled_d = np.concatenate([delta_pos[n] for n in names])
    flips_bad = sum(int((base['top1'][n] & ~cand['top1'][n]).sum()) for n in names)    # base right, candidate wrong
    flips_good = sum(int((~base['top1'][n] & cand['top1'][n]).sum()) for n in names)   # base wrong, candidate right
    order = sorted(names, key=lambda n: dpp[n])
    pos = [(n, i) for n in names for i in range(len(delta_pos[n]))]
    flat = pooled_d
    worst = np.argsort(-flat)[:10]
    best = np.argsort(flat)[:10]
    top1_macro_b, top1_macro_c = agreement(base['top1']), agreement(cand['top1'])
    ids = lambda sel: [{'prompt': pos[int(i)][0], 'index': pos[int(i)][1], 'base_kl': float(bk[pos[int(i)][0]][pos[int(i)][1]]),
                        'candidate_kl': float(ck[pos[int(i)][0]][pos[int(i)][1]])} for i in sel]
    return {
        'base': base_stats, 'candidate': cand_stats,
        'macro': {'base': base_stats['macro'], 'candidate': cand_stats['macro'], 'delta': cand_stats['macro'] - base_stats['macro'],
                  'bootstrap': _bootstrap(np.array([dpp[n] for n in names]), n_boot, seed)},
        'pooled_delta': float(pooled_d.mean()),
        'subsets': {'all': _subset(names, bpp, cpp, n_boot, seed), 'search': _subset(search, bpp, cpp, n_boot, seed),
                    'heldout': _subset(held, bpp, cpp, n_boot, seed)},
        'domains': {d: {'base': base_stats['domains'][d], 'candidate': cand_stats['domains'][d],
                        'delta': cand_stats['domains'][d] - base_stats['domains'][d]} for d in base_stats['domains']},
        'per_prompt': [{'prompt': n, 'domain': domains[n], 'search': n in search, 'n': len(bk[n]), 'base_kl': bpp[n],
                        'candidate_kl': cpp[n], 'delta': dpp[n], 'base_top1': float(top_b[n]), 'candidate_top1': float(top_c[n]),
                        'flips_to_wrong': int((base['top1'][n] & ~cand['top1'][n]).sum()),
                        'flips_to_right': int((~base['top1'][n] & cand['top1'][n]).sum())} for n in names],
        'prompt_tails': {'worst_regressions': [{'prompt': n, 'delta': dpp[n]} for n in order[::-1][:3]],
                         'best_improvements': [{'prompt': n, 'delta': dpp[n]} for n in order[:3]],
                         'prompts_worse': sum(dpp[n] > 0 for n in names), 'prompts_worse_by_gt_0.01': sum(dpp[n] > 0.01 for n in names),
                         'prompts_worse_by_gt_0.05': sum(dpp[n] > 0.05 for n in names),
                         'max_prompt_kl': {'base': max(bpp.values()), 'candidate': max(cpp.values())}},
        'position_tails': {'base': {q: base_stats[q] for q in ('p50', 'p90', 'p99', 'max')},
                           'candidate': {q: cand_stats[q] for q in ('p50', 'p90', 'p99', 'max')},
                           'positions_worse': int((pooled_d > 0).sum()), 'positions_better': int((pooled_d < 0).sum()),
                           'worst_regressions': ids(worst), 'best_improvements': ids(best)},
        'top1': {'base': top1_macro_b, 'candidate': top1_macro_c, 'macro_drop_pp': 100 * (top1_macro_b['macro'] - top1_macro_c['macro']),
                 'flips_to_wrong': flips_bad, 'flips_to_right': flips_good, 'exact_sign_p': exact_sign_p(flips_bad, flips_good)},
    }


def evaluate(p: dict, crit: dict, data_ok: bool) -> dict:
    c = crit['checks']
    upper = p['macro']['bootstrap']['ci95'][1] if p['macro']['bootstrap'] else None
    worst_d = max(r['delta'] for r in p['per_prompt'])
    checks = {
        'added_kl_ci95_upper': upper is not None and bool(upper <= c['added_kl_ci95_upper_max']),
        'worst_prompt_added_kl': bool(worst_d <= c['worst_prompt_added_kl_max']),
        'macro_top1_drop_pp': bool(p['top1']['macro_drop_pp'] <= c['macro_top1_drop_pp_max']),
        'position_kl_p99_ratio': bool(p['candidate']['p99'] <= c['position_kl_p99_ratio_max'] * p['base']['p99']),
        'worst_prompt_kl_ratio': bool(p['prompt_tails']['max_prompt_kl']['candidate']
                                      <= c['worst_prompt_kl_ratio_max'] * p['prompt_tails']['max_prompt_kl']['base']),
        'data_complete_finite': bool(data_ok),
    }
    improves = bool(upper is not None and upper < 0 and p['subsets']['heldout']['macro_delta'] < 0
                    and p['top1']['macro_drop_pp'] <= 0)
    tier = 'regresses' if not all(checks.values()) else ('improves' if improves else 'non_regressing')
    return {'checks': checks, 'tier': tier, 'macro_added_kl_ci95_upper': upper, 'worst_prompt': max(p['per_prompt'], key=lambda r: r['delta'])['prompt'],
            'worst_prompt_added_kl': worst_d, 'improves_conditions': {
                'ci95_upper_below_zero': bool(upper is not None and upper < 0),
                'heldout_macro_delta_below_zero': bool(p['subsets']['heldout']['macro_delta'] < 0),
                'macro_top1_not_lower': bool(p['top1']['macro_drop_pp'] <= 0)}}


# ---- prereg ----------------------------------------------------------------------------------------------------------
def frontier_context(frontier: dict, plan: dict, base_search_macro: float) -> dict:
    """Descriptive only: per-class frontier excess at the base pack's own bits against the search-prompt base macro."""
    floor = frontier['noise_floor']['kl_golden_macro']
    rows, total = {}, 0.0
    for cls, bits in plan['classes'].items():
        rec = frontier['classes'].get(cls, {}).get('bits', {}).get(str(bits))
        if rec is None:
            continue
        rows[cls] = {'bits': bits, 'kl_golden_macro': rec['kl_golden_macro'], 'excess_over_floor': rec['kl_golden_macro'] - floor}
        total += rows[cls]['excess_over_floor']
    return {'basis': 'frontier = 12 search prompts, one class quantised alone with every other weight exact (incl. routed '
                     'experts); not additive, so the residual is an unidentified mix of routed-expert Q4 and interaction',
            'fp32_noise_floor_macro': floor, 'fp32_noise_floor_top1': frontier['noise_floor']['top1_vs_golden'],
            'base_search_macro': base_search_macro, 'base_search_excess_over_floor': base_search_macro - floor,
            'sum_class_excess_at_base_bits': total, 'residual_experts_and_interaction': base_search_macro - floor - total,
            'classes': rows}


def build_prereg(args) -> dict:
    lock_doc = load_json(args.prompt_lock)
    lock = lock_doc['prompts']
    pop = load_population(args.base_final, lock)
    base_manifest = load_json(args.base_manifest)
    results = load_json(args.base_results)
    key = results['identity']['key']
    if key['pack_id'] != base_manifest['pack_id'] or key['resident_sha256'] != base_manifest['resident']['sha256']:
        raise ValueError('base results and base manifest describe different packs')
    if key['prompts'] != [p['name'] for p in lock]:
        raise ValueError('base results prompt order differs from the prompt lock')
    n_pos = sum(len(a) for a in pop['kl'].values())
    cp = CRITERIA['population']
    if (len(lock), n_pos, sum(p['search'] for p in lock), sum(not p['search'] for p in lock)) != \
            (cp['prompts'], cp['eval_positions'], cp['search_prompts'], cp['heldout_prompts']):
        raise ValueError('base population differs from CRITERIA.population')
    domains = {p['name']: p['domain'] for p in lock}
    stats = _stats(pop['kl'], domains)
    search = [p['name'] for p in lock if p['search']]
    base_search = float(np.mean([stats['per_prompt'][n] for n in search]))
    # self-check of the first-position reading used by `compare`: base rows reproduce base arrays
    base_rows, gold_rows = read_rows(args.base_rows, 'FP32'), read_rows(args.oracle_rows, 'BF16')
    err = max(abs(row_kl(gold_rows[n], base_rows[n]) - pop['kl'][n][0]) for n in pop['kl'])
    if err > 1e-6:
        raise ValueError(f'base first-position rows disagree with base final.npz by {err:.3g}')
    top = agreement(pop['top1'])
    return {
        'format': PREREG_FORMAT,
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'statement': 'Frozen before any candidate score exists. A pass licenses only: the candidate pack scores no worse '
                     '(or better) than the base pack in paired KL/top-1 against the BF16 golden on these 20 prompts. It does '
                     'not license an absolute quality claim, 256-token greedy parity, JSON/tool validity, or throughput.',
        'criteria': CRITERIA,
        'absolute_gaps': ABSOLUTE_GAPS,
        'base': {
            'pack_id': base_manifest['pack_id'], 'resident_sha256': base_manifest['resident']['sha256'],
            'manifest_file_sha256': sha_of(args.base_manifest), 'quant': base_manifest['quant'],
            'source': {k: base_manifest['source'][k] for k in ('repo', 'revision', 'config_sha256', 'index_sha256', 'index_total_size')},
            'final_npz_sha256': sha_of(args.base_final), 'results_sha256': sha_of(args.base_results),
            'run_key': key, 'config_sha256': results['identity']['config_sha256'],
            'prompt_lock_sha256': sha_of(args.prompt_lock), 'oracle_rows_index_sha256': sha_of(Path(args.oracle_rows) / 'index.json'),
            'base_rows_index_sha256': sha_of(Path(args.base_rows) / 'index.json'),
            'population': {'prompts': len(lock), 'eval_positions': n_pos, 'search': len(search)},
            'measured': {'macro_kl': stats['macro'], 'pooled_kl': stats['pooled'], 'p99': stats['p99'], 'max': stats['max'],
                         'macro_top1': top['macro'], 'pooled_top1': top['pooled'], 'search_macro_kl': base_search,
                         'heldout_macro_kl': float(np.mean([stats['per_prompt'][p['name']] for p in lock if not p['search']]))},
            'first_position_rows_max_abs_kl_error': err,
        },
        'frontier_context': frontier_context(load_json(args.frontier), base_manifest['quant'], base_search),
        'frontier_summary_sha256': sha_of(args.frontier),
    }


def check_prereg(path: Path) -> dict:
    pre = json.loads(Path(path).read_text())
    if pre.get('format') != PREREG_FORMAT:
        raise ValueError(f'{path}: not a {PREREG_FORMAT} file')
    if pre['criteria'] != CRITERIA:
        raise ValueError(f'{path}: criteria differ from CRITERIA in quality_gate.py; the tolerances are frozen')
    return pre


# ---- candidate run ---------------------------------------------------------------------------------------------------
def derive_rows_index(oracle: dict, pack_id: str, src: Path) -> dict:
    """The BF16 oracle row index re-addressed to the candidate pack id (same prompts, same first eval positions)."""
    return {**oracle, 'pack_id': pack_id, 'derived_from': {'path': 'oracle logit-row index', 'sha256': sha_of(src),
                                                          'pack_id': oracle['pack_id']}}


def cmd_run(args) -> int:
    pre = check_prereg(args.prereg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = load_json(args.base_manifest)
    cand = json.loads((Path(args.candidate_pack) / 'manifest.json').read_text())
    if not cand.get('complete'):
        raise ValueError('candidate manifest is not complete')
    if base['pack_id'] != pre['base']['pack_id']:
        raise ValueError('--base-manifest is not the preregistered base pack')
    ident = pack_identity(base, cand)
    if not ident['same_bf16_source']:
        raise ValueError('candidate pack was built from a different BF16 source; not comparable')
    meta = {'format': RECEIPT_FORMAT + '-run', 'prereg_sha256': sha_of(args.prereg), 'identity': ident,
            'candidate_manifest_sha256': sha_of(Path(args.candidate_pack) / 'manifest.json')}
    if ident['identical']:
        meta['status'] = 'identical_to_base'
        write_json(out / 'quality-run-meta.json', meta)
        print('candidate pack is identical to the base pack; no forward run (labelled in quality-run-meta.json)')
        return 0
    golden = Path(args.golden)
    if sha_of(golden / 'golden' / 'manifest.json') != pre['base']['run_key']['golden_manifest_sha256'] or \
            sha_of(golden / 'prompts.json') != pre['base']['run_key']['prompts_sha256']:
        raise ValueError('--golden is not the preregistered golden reference')
    if sha_of(Path(args.config_dir) / 'config.json') != pre['base']['config_sha256']:
        raise ValueError('--config-dir config.json is not the preregistered model config')
    oracle_src = Path(args.oracle_rows) / 'index.json'
    index = derive_rows_index(json.loads(oracle_src.read_text()), cand['pack_id'], oracle_src)
    write_json(out / 'rows-index.derived.json', index)
    cmd = [sys.executable, '-m', 'phase2.bitplane.run', '--pack', str(args.candidate_pack), '--golden', str(golden),
           '--config-dir', str(args.config_dir), '--out', str(out), '--variants', VARIANT, '--bootstrap', '0',
           '--logit-rows-index', str(out / 'rows-index.derived.json'), '--rss-limit-gib', str(args.rss_limit_gib),
           '--min-free-gib', str(args.min_free_gib)]
    if args.threads:
        cmd += ['--threads', str(args.threads)]
    meta['status'] = 'forward_run'
    meta['command'] = cmd[2:]
    write_json(out / 'quality-run-meta.json', meta)
    subprocess.run(cmd, cwd=ROOT, check=True)
    return 0


# ---- receipt ---------------------------------------------------------------------------------------------------------
def first_position(cand_out: Path, args, lock, base_pop, cand_pop) -> dict:
    cand_rows = read_rows(Path(cand_out) / 'q4_logit_rows', 'FP32')
    gold_rows, base_rows = read_rows(args.oracle_rows, 'BF16'), read_rows(args.base_rows, 'FP32')
    names = [p['name'] for p in lock]
    rows, err = [], 0.0
    for n in names:
        g, b, c = gold_rows[n], base_rows[n], cand_rows[n]
        kc, kb = row_kl(g, c), row_kl(g, b)
        err = max(err, abs(kc - cand_pop['kl'][n][0]), abs(kb - base_pop['kl'][n][0]))
        rows.append({'prompt': n, 'golden_argmax': int(g.argmax()), 'base_argmax': int(b.argmax()), 'candidate_argmax': int(c.argmax()),
                     'kl_golden_base': kb, 'kl_golden_candidate': kc, 'kl_base_candidate': row_kl(b, c),
                     'max_abs_logit_diff_vs_base': float(np.abs(c.astype(np.float64) - b).max())})
    idx = json.loads((Path(cand_out) / 'q4_logit_rows' / 'index.json').read_text())
    return {'payload_sha256': idx['payload_sha256'], 'format': idx['format'], 'pack_id': idx['pack_id'],
            'max_abs_kl_error_vs_arrays': err, 'consistent': bool(err <= 1e-6),
            'top1_vs_golden': {'base': sum(r['base_argmax'] == r['golden_argmax'] for r in rows),
                               'candidate': sum(r['candidate_argmax'] == r['golden_argmax'] for r in rows), 'of': len(rows)},
            'candidate_matches_base_argmax': sum(r['base_argmax'] == r['candidate_argmax'] for r in rows),
            'rows': rows}


def routing_summary(path: Path | None) -> dict | None:
    if path is None or not Path(path).exists():
        return None
    layers = load_json(path)['layers'][VARIANT]
    return {k: _mean(layers, k) for k in ('routing_slot_overlap_vs_golden', 'routing_same_set_vs_golden')} | \
        {'final_layer_rel_l2_vs_golden': layers[-1].get('rel_l2_vs_golden_all')}


def cmd_compare(args) -> int:
    pre = check_prereg(args.prereg)
    cand_out = Path(args.candidate_out)
    meta = json.loads((cand_out / 'quality-run-meta.json').read_text())
    prereg_sha = sha_of(args.prereg)
    if args.expect_prereg_sha256 and args.expect_prereg_sha256 != prereg_sha:
        raise ValueError(f'prereg sha256 {prereg_sha} != expected {args.expect_prereg_sha256}')
    if meta['prereg_sha256'] != prereg_sha:
        raise ValueError('the candidate run was made under a different prereg file')
    cand_manifest = json.loads(Path(args.candidate_manifest).read_text())
    if cand_manifest['pack_id'] != meta['identity']['candidate_pack_id']:
        raise ValueError('--candidate-manifest is not the pack the run used')
    base_manifest = load_json(args.base_manifest)
    size = size_report(base_manifest, cand_manifest, CRITERIA['size'])
    receipt = {'format': RECEIPT_FORMAT, 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               'prereg': {'file': str(Path(args.prereg).name), 'sha256': prereg_sha, 'criteria_match_code': True},
               'base': {'pack_id': pre['base']['pack_id'], 'final_npz_sha256': pre['base']['final_npz_sha256']},
               'candidate': {'pack_id': cand_manifest['pack_id'], 'resident_sha256': cand_manifest['resident']['sha256'],
                             'manifest_sha256': meta['candidate_manifest_sha256']},
               'identity': meta['identity'], 'size': size, 'absolute': {'verdict': 'unproven', 'gaps': ABSOLUTE_GAPS}, 'notes': NOTES}
    if meta['status'] == 'identical_to_base':
        receipt['status'] = 'identical_to_base'
        receipt['note'] = 'candidate pack content equals the base pack; the base measurement is the candidate measurement, ' \
                          'no forward was re-run and no improvement is claimed'
        receipt['reference_points'] = pre['base']['measured']
    else:
        prog = json.loads((cand_out / 'progress.json').read_text())
        k, bk = prog['key'], pre['base']['run_key']
        data_ok = bool(prog.get('complete') and prog['done_layers'] == prog['model']['layers'] == 40
                       and k['golden_manifest_sha256'] == bk['golden_manifest_sha256'] and k['prompts_sha256'] == bk['prompts_sha256']
                       and k['prompts'] == bk['prompts'] and prog['config_sha256'] == pre['base']['config_sha256']
                       and k['pack_id'] == cand_manifest['pack_id'] and k['resident_sha256'] == cand_manifest['resident']['sha256']
                       and k['variants'] == [VARIANT] and meta['identity']['same_bf16_source'])
        lock = load_json(args.prompt_lock)['prompts']
        if sha_of(args.prompt_lock) != pre['base']['prompt_lock_sha256'] or sha_of(args.base_final) != pre['base']['final_npz_sha256']:
            raise ValueError('prompt lock or base final.npz differ from the preregistered files')
        base_pop, cand_pop = load_population(args.base_final, lock), load_population(cand_out / 'final.npz', lock)
        data_ok = data_ok and population_ok(cand_pop)
        fp = first_position(cand_out, args, lock, base_pop, cand_pop)
        data_ok = data_ok and fp['consistent'] and fp['pack_id'] == cand_manifest['pack_id']
        crit = CRITERIA
        p = paired(base_pop, cand_pop, lock, crit['bootstrap']['resamples'], crit['bootstrap']['seed'])
        receipt.update({'status': 'evaluated', 'forward': {'elapsed_s': prog.get('elapsed_s'), 'peak_rss_gib': prog.get('peak_rss_gib'),
                                                           'threads': prog.get('threads'), 'torch': prog.get('torch'),
                                                           'final_npz_sha256': sha_of(cand_out / 'final.npz')},
                        'verdict': evaluate(p, crit, data_ok), 'paired': p, 'first_position': fp,
                        'routing': {'base': routing_summary(args.base_results), 'candidate': routing_summary(cand_out / 'results.json')}})
        floor = pre['frontier_context']['fp32_noise_floor_macro']
        s = p['subsets']['search']
        gap = s['base_macro'] - floor
        receipt['reference_points'] = {
            'fp32_vs_bf16_noise_floor_macro_search12': floor, 'base_macro_search12': s['base_macro'],
            'candidate_macro_search12': s['candidate_macro'], 'candidate_over_floor_search12': s['candidate_macro'] - floor,
            'fraction_of_base_excess_over_floor_recovered_search12': (s['base_macro'] - s['candidate_macro']) / gap if gap > 0 else None,
            'frontier_context': pre['frontier_context'],
            'note': 'floor is the unquantised fp32 forward against the BF16 golden on the 12 search prompts only; no pack can '
                    'score below it, and it is not a pass/fail line'}
    write_json(cand_out / 'quality-receipt.json', receipt)
    (cand_out / 'quality-receipt.md').write_text(render_md(receipt))
    print(f'receipt: {cand_out}/quality-receipt.json status={receipt["status"]} tier={receipt.get("verdict", {}).get("tier")}')
    return 0


def _f(x, n=4) -> str:
    return '-' if x is None else f'{x:.{n}g}'


def render_md(r: dict) -> str:
    L = ['# Candidate pack joint-quality receipt', '',
         f'Candidate `{r["candidate"]["pack_id"]}` vs base `{r["base"]["pack_id"]}`; prereg sha256 `{r["prereg"]["sha256"]}`; '
         f'status **{r["status"]}**.', '']
    ch = r['identity']['classes_changed']
    L += ['## What changed', '', '| class | tensors | bits base -> candidate | bytes base | bytes candidate |', '|---|---:|---|---:|---:|']
    L += [f'| {c} | {v["tensors"]} | {v["bits_base"]} -> {v["bits_cand"]} | {v["bytes_base"]} | {v["bytes_cand"]} |' for c, v in ch.items()] or ['| none | 0 | | | |']
    L += ['', f'Experts identical: {r["identity"]["experts"]["identical"]}; Engram identical: {r["identity"]["engram"]["identical"]}.', '']
    s = r['size']
    L += ['## Size', '', f'Resident {s["base"]["resident"]} -> {s["candidate"]["resident"]} bytes ({s["delta_resident_bytes"]:+d}); '
          f'low-plane slot change {s["low_slot_delta"]:+d}; exceeds the 12 GB plan row: {s["exceeds_12GB_row"]}.', '',
          '| row | plan slots after resident | after candidate | fits |', '|---|---:|---:|---|']
    L += [f'| {k} | {v["plan_table_slots_after_resident"]} | {v["slots_after_candidate_resident"]} | {v["fits"]} |' for k, v in s['budget_rows'].items()]
    L += ['', f'Basis: {s["basis"]}.', '']
    if r['status'] != 'evaluated':
        L += [r['note'], '']
    else:
        p, v = r['paired'], r['verdict']
        L += ['## Verdict under the frozen criteria', '', f'**{v["tier"]}**', '', '| check | pass |', '|---|---|']
        L += [f'| {k} | {ok} |' for k, ok in v['checks'].items()]
        L += ['', f'Improvement conditions: {v["improves_conditions"]}.', '', '## Paired KL(golden || pack)', '',
              '| subset | prompts | base macro | candidate macro | macro delta | CI95 |', '|---|---:|---:|---:|---:|---|']
        for k, q in p['subsets'].items():
            b = q['bootstrap']
            L.append(f'| {k} | {q["prompts"]} | {_f(q["base_macro"])} | {_f(q["candidate_macro"])} | {_f(q["macro_delta"])} | '
                     f'{"[" + _f(b["ci95"][0]) + ", " + _f(b["ci95"][1]) + "]" if b else "-"} |')
        t = p['position_tails']
        L += ['', f'Pooled position KL tails (base -> candidate): p90 {_f(t["base"]["p90"])} -> {_f(t["candidate"]["p90"])}, '
              f'p99 {_f(t["base"]["p99"])} -> {_f(t["candidate"]["p99"])}, max {_f(t["base"]["max"])} -> {_f(t["candidate"]["max"])}; '
              f'positions worse {t["positions_worse"]}, better {t["positions_better"]}.', '',
              f'Top-1 vs golden macro {p["top1"]["base"]["macro"]:.4f} -> {p["top1"]["candidate"]["macro"]:.4f} '
              f'(drop {p["top1"]["macro_drop_pp"]:.3f} pp); paired flips to wrong {p["top1"]["flips_to_wrong"]}, to right '
              f'{p["top1"]["flips_to_right"]}, exact sign p {p["top1"]["exact_sign_p"]:.3g}.', '',
              '## Per prompt', '', '| prompt | domain | search | base KL | candidate KL | delta | flips wrong/right |', '|---|---|---|---:|---:|---:|---|']
        L += [f'| {q["prompt"]} | {q["domain"]} | {q["search"]} | {_f(q["base_kl"])} | {_f(q["candidate_kl"])} | {_f(q["delta"])} | '
              f'{q["flips_to_wrong"]}/{q["flips_to_right"]} |' for q in p['per_prompt']]
        pt = p['prompt_tails']
        L += ['', f'Prompts worse than base: {pt["prompts_worse"]} (by > 0.01: {pt["prompts_worse_by_gt_0.01"]}, by > 0.05: '
              f'{pt["prompts_worse_by_gt_0.05"]}); worst regressions {pt["worst_regressions"]}.', '',
              '## Worst positions', '', '| prompt | index | base KL | candidate KL |', '|---|---:|---:|---:|']
        L += [f'| {q["prompt"]} | {q["index"]} | {_f(q["base_kl"])} | {_f(q["candidate_kl"])} |' for q in t['worst_regressions']]
        fp = r['first_position']
        L += ['', '## First-position logits (CPU fp32, exact q4 decode)', '',
              f'Payload `{fp["payload_sha256"]}`; top-1 vs golden base {fp["top1_vs_golden"]["base"]}/{fp["top1_vs_golden"]["of"]}, '
              f'candidate {fp["top1_vs_golden"]["candidate"]}/{fp["top1_vs_golden"]["of"]}; candidate = base argmax on '
              f'{fp["candidate_matches_base_argmax"]}/{fp["top1_vs_golden"]["of"]}; rows reproduce the array KL to '
              f'{fp["max_abs_kl_error_vs_arrays"]:.2g}.', '']
    L += ['## Scope notes', '', *[f'- {n}' for n in r['notes']], '', '## Absolute quality: unproven', '', *[f'- {g}' for g in r['absolute']['gaps']], '',
          f'Reference points (not gates): {json.dumps({k: v for k, v in r["reference_points"].items() if k != "frontier_context"}, sort_keys=True)}', '']
    return '\n'.join(L) + '\n'


# ---- CLI -------------------------------------------------------------------------------------------------------------
def cmd_prereg(args) -> int:
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; the prereg is immutable')
    doc = build_prereg(args)
    sha = write_json(out, doc)
    print(f'prereg written: {out}\nsha256 {sha}')
    return 0


def cmd_identity(args) -> int:
    base = load_json(args.base_manifest)
    cand = json.loads((Path(args.candidate_pack) / 'manifest.json').read_text())
    print(json.dumps({'identity': pack_identity(base, cand), 'size': size_report(base, cand, CRITERIA['size'])}, indent=1, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='quality_gate.py', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    def common(s, *names):
        for n in names:
            s.add_argument('--' + n.replace('_', '-'), type=Path, default=DEFAULTS[n])

    s = sub.add_parser('prereg', help='write the frozen prereg (once)')
    common(s, 'base_manifest', 'base_final', 'base_results', 'base_rows', 'oracle_rows', 'prompt_lock', 'frontier')
    s.add_argument('--out', type=Path, default=DEFAULTS['prereg'])
    s.set_defaults(fn=cmd_prereg)
    s = sub.add_parser('identity', help='manifest diff of a candidate pack against the base')
    common(s, 'base_manifest')
    s.add_argument('--candidate-pack', type=Path, required=True)
    s.set_defaults(fn=cmd_identity)
    s = sub.add_parser('run', help='identity gate and one exact-q4 CPU forward of the candidate')
    common(s, 'base_manifest', 'prereg', 'oracle_rows')
    s.add_argument('--candidate-pack', type=Path, required=True)
    s.add_argument('--golden', type=Path, required=True)
    s.add_argument('--config-dir', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--threads', type=int, default=None)
    s.add_argument('--rss-limit-gib', type=float, default=15.0)
    s.add_argument('--min-free-gib', type=float, default=50.0)
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser('compare', help='paired evaluation of a finished candidate run under the frozen criteria')
    common(s, 'base_manifest', 'base_final', 'base_results', 'base_rows', 'oracle_rows', 'prompt_lock', 'prereg')
    s.add_argument('--candidate-out', type=Path, required=True)
    s.add_argument('--candidate-manifest', type=Path, required=True)
    s.add_argument('--expect-prereg-sha256', default=None)
    s.set_defaults(fn=cmd_compare)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
