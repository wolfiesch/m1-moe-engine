"""Build `results.json` / `results.md` from a finished run directory (`progress.json`, `final.npz`, prompts)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from phase1.reference.common import write_json
from phase1.reference.metrics import agreement, aggregate

BASE = 'q4'
LAYER_KEYS = ('miss_slots', 'miss_slots_eval', 'miss_positions', 'n_pos', 'n_eval', 'q_overlap', 'q_same_set',
              'g_overlap', 'g_same_set', 'ssd_g_all', 'ssr_g_all', 'ssd_g_eval', 'ssr_g_eval', 'ssd_q_all', 'ssr_q_all',
              'ssd_q_eval', 'ssr_q_eval')


def _rel(d: float, r: float):
    return float(np.sqrt(d / r)) if r else None


def _bootstrap(per_prompt_delta: np.ndarray, n: int, seed: int = 0) -> dict:
    """Paired prompt bootstrap of the macro mean delta (every prompt resampled with its own baseline)."""
    if n <= 0:
        return {}
    idx = np.random.default_rng(seed).integers(0, len(per_prompt_delta), (n, len(per_prompt_delta)))
    means = per_prompt_delta[idx].mean(1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {'resamples': n, 'seed': seed, 'ci95': [float(lo), float(hi)], 'p_delta_le_0': float((means <= 0).mean())}


# PLAN.md P2 engineering tolerances, fixed before the full-run scores were inspected; applied separately per miss policy.
GATE = {'added_kl_ci95_upper_max': 0.01, 'worst_prompt_added_kl_max': 0.05, 'macro_top1_drop_pp_max': 1.0}


def _gate(kl: dict, v: str, data_ok: bool) -> dict:
    d = kl[v]['delta_vs_q4']
    upper = d['bootstrap_macro']['ci95'][1] if d['bootstrap_macro'] else None
    worst = max(d['per_prompt'], key=d['per_prompt'].get)
    top1_q4, top1_v = kl[BASE]['top1_vs_golden']['macro'], kl[v]['top1_vs_golden']['macro']
    drop = 100 * (top1_q4 - top1_v)
    checks = {'added_kl_ci95_upper': upper is not None and bool(upper <= GATE['added_kl_ci95_upper_max']),
              'worst_prompt_added_kl': bool(d['per_prompt'][worst] <= GATE['worst_prompt_added_kl_max']),
              'macro_top1_drop_pp': bool(drop <= GATE['macro_top1_drop_pp_max']),
              'data_complete_finite': data_ok}
    return {'added_kl_macro': d['macro'], 'added_kl_ci95_upper': upper, 'worst_prompt': worst,
            'worst_prompt_added_kl': d['per_prompt'][worst], 'macro_top1_q4': top1_q4, 'macro_top1_variant': top1_v,
            'macro_top1_drop_pp': drop, 'checks': checks, 'pass': all(checks.values())}


def achieved(prog: dict, v: str) -> dict:
    k = prog['model']['top_k']
    layers = prog['stats'][v]
    rows = []
    for li in sorted(layers, key=int):
        agg = {key: sum(s[key] for s in layers[li].values()) for key in ('n_pos', 'n_eval', 'miss_slots', 'miss_slots_eval',
                                                                       'miss_positions')}
        rows.append((int(li), agg))
    tot = {key: sum(a[key] for _, a in rows) for key in rows[0][1]}
    rate = [a['miss_slots'] / (a['n_pos'] * k) for _, a in rows]
    return {'layers': len(rows), 'token_layer_positions': tot['n_pos'], 'slots': tot['n_pos'] * k,
            'miss_slots': tot['miss_slots'], 'slot_miss_rate': tot['miss_slots'] / (tot['n_pos'] * k),
            'miss_positions': tot['miss_positions'], 'position_miss_rate': tot['miss_positions'] / tot['n_pos'],
            'eval_slots': tot['n_eval'] * k, 'eval_miss_slots': tot['miss_slots_eval'],
            'eval_slot_miss_rate': tot['miss_slots_eval'] / (tot['n_eval'] * k),
            'layer_slot_miss_rate_min': min(rate), 'layer_slot_miss_rate_max': max(rate)}


def layer_table(prog: dict, v: str) -> list[dict]:
    k = prog['model']['top_k']
    out = []
    for li in sorted(prog['stats'][v], key=int):
        s = {key: sum(p.get(key, 0) for p in prog['stats'][v][li].values()) for key in LAYER_KEYS}
        n = s['n_pos']
        out.append({'layer': int(li), 'miss_slot_rate': s['miss_slots'] / (n * k),
                    'rel_l2_vs_golden_all': _rel(s['ssd_g_all'], s['ssr_g_all']),
                    'rel_l2_vs_golden_eval': _rel(s['ssd_g_eval'], s['ssr_g_eval']),
                    'rel_l2_vs_q4_all': _rel(s['ssd_q_all'], s['ssr_q_all']) if v != BASE else None,
                    'rel_l2_vs_q4_eval': _rel(s['ssd_q_eval'], s['ssr_q_eval']) if v != BASE else None,
                    'routing_slot_overlap_vs_golden': s['g_overlap'] / (n * k),
                    'routing_same_set_vs_golden': s['g_same_set'] / n,
                    'routing_slot_overlap_vs_q4': s['q_overlap'] / (n * k) if v != BASE else None,
                    'routing_same_set_vs_q4': s['q_same_set'] / n if v != BASE else None})
    return out


def build(out: Path, golden: Path, n_boot: int) -> dict:
    out, golden = Path(out), Path(golden)
    prog = json.loads((out / 'progress.json').read_text())
    if not prog.get('complete'):
        raise ValueError(f'{out}: run is not complete')
    arrays = np.load(out / 'final.npz')
    prompts = json.loads((golden / 'prompts.json').read_text())
    keep = prog['key']['prompts']
    domains = {p['name']: p['domain'] for p in prompts['prompts'] if p['name'] in keep}
    variants = prog['key']['variants']

    def per_prompt(kind, v):
        return {n: arrays[f'{kind}/{v}/{n}'] for n in keep}

    kl: dict[str, dict] = {}
    base_g = per_prompt('kl_g', BASE)
    for v in variants:
        g, q = per_prompt('kl_g', v), per_prompt('kl_q', v)
        delta = {n: g[n] - base_g[n] for n in keep}
        agg_delta = aggregate(delta, domains)
        pp = np.array([delta[n].mean() for n in keep])
        kl[v] = {'kl_golden_to_variant': aggregate(g, domains), 'kl_q4_to_variant': aggregate(q, domains),
                 'delta_vs_q4': {**agg_delta, 'bootstrap_macro': _bootstrap(pp, n_boot) if v != BASE else {}},
                 'top1_vs_golden': agreement(per_prompt('top1_g', v)), 'top1_vs_q4': agreement(per_prompt('top1_q', v))}
    data_ok = bool(prog['done_layers'] == prog['model']['layers'] and all(len(base_g[n]) > 0 for n in keep)
                   and all(np.isfinite(arrays[k]).all() for k in arrays.files if arrays[k].dtype.kind == 'f'))
    gate = {v: _gate(kl, v, data_ok) for v in variants if v != BASE}
    mix = prog['final']['mixer_rel']
    mixer_rel = {v: {'pooled': float(np.sqrt(sum(r['ssd'] for r in mix[v].values()) / sum(r['ssr'] for r in mix[v].values()))),
                     'per_prompt': {n: float(np.sqrt(r['ssd'] / r['ssr'])) for n, r in mix[v].items()}} for v in variants}
    return {
        'format': 'm1-bitplane-kl-v1',
        'identity': {'key': prog['key'], 'config_sha256': prog['config_sha256'], 'torch': prog['torch'],
                     'threads': prog['threads'], 'elapsed_s': prog.get('elapsed_s'), 'peak_rss_gib': prog.get('peak_rss_gib'),
                     'layer_seconds': prog['layer_seconds'], 'model': prog['model']},
        'method': {
            'compute': 'float32 CPU; unmodified HF Qwen4MoeText* modules; every tensor decoded from the Phase 1 pack',
            'baseline': 'q4 = whole pack plan, exact decode q*s+b everywhere',
            'miss_decode': 'hi2: (4*(q>>2)+1.5)*s+b on the missed expert slot (gate_up and down), routing and weights unchanged',
            'independence': 'each variant routes, mixes and carries its own residual stream through all layers',
            'eval_positions': 'prompts.json eval positions, identical for every variant and equal to the golden positions',
            'kl': 'KL(P||Q)=sum P(log P-log Q) in float64 at the eval positions; golden = BF16 reference logits'},
        'policies': {v: prog['policies'][v] for v in variants},
        'achieved': {v: achieved(prog, v) for v in variants},
        'q4_logit_rows': prog['final'].get('logit_rows'),
        'gate_spec': GATE,
        'gate': gate,
        'kl': kl,
        'mixer_rel_l2_vs_golden': mixer_rel,
        'embedding_rel_l2_vs_golden': prog['embedding_rel_l2_vs_golden'],
        'layers': {v: layer_table(prog, v) for v in variants},
        'prompts': {n: {'domain': domains[n], 'n_eval': len(arrays[f'kl_g/{BASE}/{n}'])} for n in keep},
    }


def _e(x) -> str:
    return '-' if x is None else f'{x:.4g}'


def _ci(b: dict) -> str:
    return f'[{b["ci95"][0]:.3g}, {b["ci95"][1]:.3g}]' if b else '-'


def render_md(rep: dict) -> str:
    variants = list(rep['kl'])
    L = ['# Bit-plane miss KL: packed 40-layer target, q4 vs hi2 misses', '']
    key = rep['identity']['key']
    L += [f'Pack `{key["pack_id"]}`, {len(key["prompts"])} prompts, seed {key["seed"]}, '
          f'{rep["identity"]["model"]["layers"]} layers, torch {rep["identity"]["torch"]}, '
          f'{rep["identity"]["elapsed_s"]} s.', '', rep['method']['baseline'] + '. ' + rep['method']['miss_decode'] + '.', '']
    rows = rep.get('q4_logit_rows')
    if rows:
        L += [f'Exact-q4 fp32 CPU logits of the first eval position of every prompt: `{rows["dir"]}/` '
              f'({rows["rows"]} rows, payload sha256 `{rows["payload_sha256"]}`).', '']
    L += ['## Miss policies and achieved counts', '',
          '| variant | rule | slots | miss slots | slot rate | position rate | eval slot rate | per-layer rate min/max |',
          '|---|---|---:|---:|---:|---:|---:|---|']
    for v in variants:
        a, p = rep['achieved'][v], rep['policies'][v]
        rule = 'exact' if p['kind'] == 'exact' else f'{p["kind"]} p={p["p"]:g}'
        L.append(f'| {v} | {rule} | {a["slots"]} | {a["miss_slots"]} | {a["slot_miss_rate"]:.4%} | '
                 f'{a["position_miss_rate"]:.2%} | {a["eval_slot_miss_rate"]:.4%} | '
                 f'{a["layer_slot_miss_rate_min"]:.3%} / {a["layer_slot_miss_rate_max"]:.3%} |')
    L += ['', '## KL at eval positions', '',
          'KL(golden||variant) macro over prompts (primary), pooled, tail quantiles of the pooled per-position KL; '
          'delta = KL(golden||variant) - KL(golden||q4) per position, with a paired prompt-bootstrap 95% CI on its macro.', '',
          '| variant | macro KL(g||v) | pooled | p50 | p90 | p99 | max | macro delta | delta CI95 | pooled delta | '
          'macro KL(q4||v) | top1 vs golden | top1 vs q4 |', '|---|' + '---:|' * 11 + '---:|']
    for v in variants:
        k = rep['kl'][v]
        g, d, q = k['kl_golden_to_variant'], k['delta_vs_q4'], k['kl_q4_to_variant']
        L.append(f'| {v} | {_e(g["macro"])} | {_e(g["pooled"])} | {_e(g["p50"])} | {_e(g["p90"])} | {_e(g["p99"])} | '
                 f'{_e(g["max"])} | {_e(d["macro"])} | {_ci(d["bootstrap_macro"])} | {_e(d["pooled"])} | {_e(q["macro"])} | '
                 f'{k["top1_vs_golden"]["pooled"]:.4f} | {k["top1_vs_q4"]["pooled"]:.4f} |')
    L += ['', '## PLAN P2 engineering tolerances (separately per miss policy)', '',
          f'Fixed before the scores were inspected: upper paired prompt-bootstrap 95% bound on the macro added KL <= '
          f'{GATE["added_kl_ci95_upper_max"]:g} nat; no prompt mean added KL > {GATE["worst_prompt_added_kl_max"]:g} nat; '
          f'macro top-1 agreement with golden at most {GATE["macro_top1_drop_pp_max"]:g} pp below q4; complete finite data. '
          'Prompts are weighted equally. A pass permits scoped opt-in for that tested policy only.', '',
          '| variant | macro added KL | CI95 upper | worst prompt | worst added KL | macro top1 q4 | macro top1 variant | drop (pp) | verdict |',
          '|---|---:|---:|---|---:|---:|---:|---:|---|']
    for v, g in rep['gate'].items():
        bad = [c for c, ok in g['checks'].items() if not ok]
        L.append(f'| {v} | {_e(g["added_kl_macro"])} | {_e(g["added_kl_ci95_upper"])} | {g["worst_prompt"]} | '
                 f'{_e(g["worst_prompt_added_kl"])} | {g["macro_top1_q4"]:.4f} | {g["macro_top1_variant"]:.4f} | '
                 f'{g["macro_top1_drop_pp"]:.3f} | {"PASS" if g["pass"] else "FAIL (" + ", ".join(bad) + ")"} |')
    L += ['', '## Per-prompt KL(golden||variant) delta vs q4', '', '| prompt | domain | n_eval | q4 KL | '
          + ' | '.join(f'{v} delta' for v in variants[1:]) + ' |', '|---|---|---:|---:|' + '---:|' * (len(variants) - 1)]
    for n, pr in rep['prompts'].items():
        base = rep['kl'][BASE]['kl_golden_to_variant']['per_prompt'][n]
        L.append(f'| {n} | {pr["domain"]} | {pr["n_eval"]} | {_e(base)} | '
                 + ' | '.join(_e(rep['kl'][v]['delta_vs_q4']['per_prompt'][n]) for v in variants[1:]) + ' |')
    L += ['', '## Domains (macro KL(golden||variant))', '', '| domain | ' + ' | '.join(variants) + ' |',
          '|---|' + '---:|' * len(variants)]
    for dom in rep['kl'][BASE]['kl_golden_to_variant']['domains']:
        L.append(f'| {dom} | ' + ' | '.join(_e(rep['kl'][v]['kl_golden_to_variant']['domains'][dom]) for v in variants) + ' |')
    L += ['', '## Stream divergence per layer (pooled over all positions of all prompts)', '',
          'Relative L2 of the 8192-wide residual stream. First block vs golden, second vs the exact q4 stream.', '',
          '| layer | ' + ' | '.join(f'{v} vs golden' for v in variants) + ' | ' + ' | '.join(f'{v} vs q4' for v in variants[1:]) + ' |',
          '|---|' + '---:|' * (2 * len(variants) - 1)]
    for i in range(len(rep['layers'][BASE])):
        L.append(f'| {i} | ' + ' | '.join(_e(rep['layers'][v][i]['rel_l2_vs_golden_all']) for v in variants) + ' | '
                 + ' | '.join(_e(rep['layers'][v][i]['rel_l2_vs_q4_all']) for v in variants[1:]) + ' |')
    L += ['', '## Routing agreement (fraction of the 8 selected slots shared, all layers pooled)', '',
          '| variant | vs golden slots | vs golden identical sets | vs q4 slots | vs q4 identical sets |', '|---|---:|---:|---:|---:|']
    for v in variants:
        t = rep['layers'][v]
        L.append(f'| {v} | {_e(_mean(t, "routing_slot_overlap_vs_golden"))} | '
                 f'{_e(_mean(t, "routing_same_set_vs_golden"))} | {_e(_mean(t, "routing_slot_overlap_vs_q4"))} | '
                 f'{_e(_mean(t, "routing_same_set_vs_q4"))} |')
    L += ['', '## Mixer output relative L2 vs golden', '', '| variant | pooled |', '|---|---:|']
    for v in variants:
        L.append(f'| {v} | {_e(rep["mixer_rel_l2_vs_golden"][v]["pooled"])} |')
    return '\n'.join(L) + '\n'


def write(out: Path, golden, n_boot: int) -> dict:
    out = Path(out)
    rep = build(out, golden, n_boot)
    write_json(out / 'results.json', rep)
    (out / 'results.md').write_text(render_md(rep))
    return rep


def _mean(rows: list[dict], key: str):
    return None if rows[0][key] is None else float(np.mean([r[key] for r in rows]))
