"""Render the M4 component receipt; missing or unsupported measurements stay blank."""
import hashlib
import json
import math
from pathlib import Path

from worker import SHAPES, TOKENS

ROOT = Path(__file__).resolve().parents[1] / 'probe' / 'results'

def number(x):
    return f'{x:.4g}' if isinstance(x, (int,float)) and math.isfinite(x) else 'n/a'


def table(head, rows):
    return ['| '+' | '.join(head)+' |', '|'+'---|'*len(head),
            *['| '+' | '.join(str(x).replace('|','\\|').replace('\n',' ') for x in row)+' |' for row in rows], '']


def gate(x):
    """Apply the prefill gate per shape; missing or numerically invalid rows cannot pass."""
    metal = x.get('metal', {})
    if x['status'] != 'pass' or metal.get('status') != 'pass':
        return False
    replacement = x.get('numerical', {}).get('weight_update', {}).get('per_layer_replacement', {})
    if x['mode'] != 'dynamic' or replacement.get('each_iteration_output_verified_vs_ref1') is not True:
        return False
    speed = x.get('tflops')
    handoff = metal.get('handoff', {}).get('paired_transport_us')
    if not speed or not speed >= 6 or handoff is None or not 0 <= handoff < 150:
        return False
    for name in ('gemm','q4_matvec'):
        load = metal.get('workloads', {}).get(name, {})
        if load.get('status') != 'pass':
            return False
        if load.get('summary', {}).get('overlap', {}).get('proven') is not True:
            return False
        for field in ('gpu_slowdown', 'ane_slowdown'):
            value = load.get('summary', {}).get(field)
            if value is None or not 0 < value < 1.15:
                return False
    return True


def render(raw):
    r = json.loads(raw)
    if r['model'] != 'Mac16,8' or r['os'] != '26.6.2' or r['ssh_workspace_removed'] is not True:
        raise ValueError('hardware, OS or cleanup evidence mismatch')
    cases = {(x['in_c'], x['out_c'], x['s'], x['mode']):x for x in r['cases']}
    keys = [(i,o,s,m) for i,o in SHAPES for s in TOKENS for m in ['baked','dynamic']]
    if len(r['cases']) != len(keys) or set(keys) != cases.keys():
        raise ValueError('missing, duplicated or unexpected case')
    rows = [cases[k] for k in keys]
    prefill = [x for x in rows if x['s'] >= 256 and x['mode'] == 'dynamic']
    ngreen = sum(gate(x) for x in prefill)
    decision = ('Proceed with ANEBackend.' if ngreen == len(prefill) else
                'Keep Phase 2 Metal-first; do not start a general-purpose ANEBackend.')
    text = ['# Phase 0.5: ANE + Metal on M4 Pro','',
            f"{r['chip']} ({r['model']}), macOS {r['os']} ({r['os_build']}). Headless SSH; no checkpoint loaded.", '',
            f'**Gate 1: {ngreen}/{len(prefill)} dynamic prefill shape/chunk pairs passed. {decision}**','',
            'For each pair require correct output after replacing weights without recompiling, ≥6 useful TFLOPS (8 target), '
            '<150 µs measured transport outside ANE evaluation, and <1.15× slowdown for both devices under both GPU workloads. '
            'Small-S rows characterize decode and MTP separately.','',
            '## Resident projection microbenchmarks','',
            'FP16 projections, dimensions input × output. TFLOPS count useful tokens (two operations per multiply-add). '
            'Pointwise relative error can be large when the signed reference is close to zero; interpret it alongside the absolute and norm errors in the receipt.','']
    text += table(['In × out','S','Weights','Status','Compile ms','Load ms','Eval µs','Useful TFLOPS','Max relative error'],
        [[f"{x['in_c']}×{x['out_c']}", x['s'],x['mode'],x['status'],*[number(x.get(k)) for k in ('compile_ms','load_ms','eval_us','tflops','max_rel_err')]] for x in rows])
    text += ['## Shared-surface handoff','',
             'Per-trip transport subtracts the ANE host call from the same trip. The cold total includes encode, submit and completion waits. '
             'The armed total starts after both submissions and a 150 µs settle; it ends before final completion waits. It is not the full dispatch cost.','']
    io_rows, co_rows = [], []
    for x in rows:
        case = [f"{x['in_c']}×{x['out_c']}",x['s'],x['mode']]
        metal = x.get('metal') or {}
        handoff = metal.get('handoff') or {}
        cold, armed = (handoff.get(s,{}) for s in ('cold','armed'))
        io_rows.append([*case,handoff.get('status','not measured'), *[
            field for path in (cold,armed) for field in
            (path.get('status','not measured'),number(path.get('paired_transport_us')),number(path.get('end_to_end_us')))]])
        if x['s'] >= 256:
            for name in ('gemm','q4_matvec'):
                workload = metal.get('workloads',{}).get(name,{})
                summary = workload.get('summary', {})
                gp = 'gpu_tflops' if name == 'gemm' else 'gpu_logical_gb_per_s'
                rates = [summary.get(k,{}).get('p50') for k in
                         (gp+'_alone',gp+'_concurrent','ane_tflops_alone','ane_tflops_concurrent')]
                co_rows.append([*case,name,workload.get('status','not measured'),*map(number,rates),
                                number(summary.get('gpu_slowdown')), number(summary.get('ane_slowdown'))])
    text += table(['In × out','S','Weights','Handoff','Cold path','Cold transport µs','Cold end-to-end µs',
                   'Armed path','Armed transport µs','Armed end-to-end µs'],io_rows)
    text += ['Cold means submit and wait for command-buffer completion. Armed means pre-submit and synchronize via a shared event. '
             'A failing path has no valid timing; the other path retains its own status.','',
             '## Dynamic weight replacement','',
             'The resident table holds weights fixed after warmup. These alternating A/B trials rewrite weights before each call on the same compiled model. '
             'Swap-inclusive throughput uses useful operations and the median paired write-plus-evaluate interval.','']
    swaps = []
    for x in (r for r in rows if r['mode'] == 'dynamic'):
        d = x.get('numerical',{}).get('weight_update',{}).get('per_layer_replacement',{})
        total = d.get('total_us',{}).get('p50')
        rate = 2*x['s']*x['in_c']*x['out_c']/(total*1e6) if total else None
        swaps.append([f"{x['in_c']}×{x['out_c']}", x['s'],d.get('iterations','n/a'),d.get('each_iteration_output_verified_vs_ref1','n/a'),
                      number(d.get('write_us',{}).get('p50')),number(total),number(rate)])
    text += table(['In × out','S','Swaps','Each output verified','Write µs','Write + eval µs','Swap-inclusive TFLOPS'],swaps)
    text += ['## Simultaneous throughput','',
             'GPU units: TFLOPS for GEMM; logical GB/s for Q4 matvec. ANE units: useful TFLOPS. '
             'Slowdown is the ratio of median solo and concurrent rates; each rate uses the interval from the first counted unit to the last. '
             'Overlap uses GPU timestamps and ANE host-call intervals, not ANE hardware occupancy. Logical Q4 traffic is not a DRAM bandwidth measurement.','']
    text += table(['In × out','S','Weights','GPU job','Status','GPU idle','GPU concurrent','ANE idle','ANE concurrent','GPU slowdown','ANE slowdown'],co_rows)
    failures = [x for x in rows if x['status'] != 'pass']
    if failures:
        text += ['### Cases without a passing result',''] + table(['In × out','S','Mode','Reason'],
            [[f"{x['in_c']}×{x['out_c']}",x['s'],x['mode'],
              ({-6:'SIGABRT: IOGPUDeviceShmem allocation assertion',-11:'SIGSEGV during metal_handoff; no finer cause recorded'}.get(x.get('exit_code'), x.get('error','See raw diagnostic')))]
             for x in failures])
    text += ['## Reproduction and scope','',f"[Raw measurements](m4-ane-probe.json), SHA-256 `{hashlib.sha256(raw).hexdigest()}`. "
             f"Fresh `-O2` executable `{r['binary_sha256']}`. Compiler: {r['compiler']}. Source digests, flags, case order, warmups and samples are in the JSON.", '',
             'For an exact-source repeat use the [recorded metal.m](m4-ane-measured-metal.m.gz) in an isolated checkout. '
             'The later working-tree Metal revision differs in its armed synchronization experiment. '
             'Run `python3 phase0/ane_probe/run.py` after baseline cleanup, then `python3 phase0/ane_probe/report.py`. '
             f"Per-case timeout {r['case_timeout_s']} s; controller timeout {r['controller_timeout_s']} s. OS and ANE compiler caches were not purged. "
             f"Temporary workspace removal verified; {r['disk_free_after_cleanup']/2**30:.1f} GiB free after cleanup.", '',
             'Private API and MIL conventions: [ANE](https://github.com/maderix/ANE/tree/d91c9845c0784dec7753048954fc6d0e8411fe29), '
             '[Orion](https://github.com/mechramc/Orion/tree/4dcc1c2a626c9ee1f35576bd0b290d489db17d08), '
             '[ane-infer](https://github.com/thebasedcapital/ane-infer/tree/7d93fddf6ef05598cc29a4ec132d1922540b1b9b).', '',
             'These are isolated projection and handoff measurements. End-to-end prefill, MTP acceptance, K=8 routing quality, '
             'SSD throughput and performance relative to Splash require separate model-level runs.', '']
    return '\n'.join(text)


if __name__ == '__main__':
    (ROOT/'m4-ane-probe.md').write_text(render((ROOT/'m4-ane-probe.json').read_bytes()))
