"""Render the baked shared-expert ANE sidecar receipt (JSON) as markdown.

  python3 report.py [RECEIPT.json] [OUT.md]
Defaults: phase0/probe/results/m4-baked-swiglu.{json,md}.  Reads only the receipt; no measurement happens here.
Every number is copied from the receipt; derived ratios are labelled and computed from the receipt's p50 values.
"""
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / 'probe' / 'results'


def f(x, d=1):
    if x is None:
        return 'n/a'
    if isinstance(x, bool):
        return str(x).lower()
    if isinstance(x, int):
        return f'{x:,}'
    if isinstance(x, float):
        return f'{x:.{d}f}' if abs(x) >= 0.01 or x == 0 else f'{x:.2e}'
    return str(x)


def row(*cells):
    return '| ' + ' | '.join(str(c) for c in cells) + ' |'


def table(head, rows):
    return [row(*head), row(*['---'] * len(head)), *[row(*r) for r in rows]]


def p(dist, key, d=1):
    return f(dist.get(key), d) if dist else 'n/a'


def dist_cells(dist, d=1):
    return [p(dist, 'p50', d), p(dist, 'mean', d), p(dist, 'min', d), p(dist, 'p90', d), p(dist, 'p99', d), p(dist, 'max', d), f(dist.get('n')) if dist else 'n/a']


def ratio(a, b):
    return f(a / b, 2) if a and b else 'n/a'


def render(r):
    cases = r['cases']
    out = ['# Baked whole-block ANE shared-expert SwiGLU sidecar (M4)', '']
    out += [f"Receipt: `m4-baked-swiglu.json` (schema {r.get('schema')}, kind `{r.get('kind')}`); started {r.get('started')}, finished {r.get('finished')}.",
            f"Host: {r.get('chip')} ({r.get('model')}), macOS {r.get('os')} ({r.get('os_build')}); compiler: {r.get('compiler')}.",
            f"Executable sha256 `{r.get('binary_sha256')}`; staged source tarball sha256 `{r.get('source_tar_sha256')}`; run id `{r.get('run_id')}`.",
            f"Execution: {r.get('execution')}. Cache: {r.get('cache')}", '']
    fx = r.get('fixture', {})
    out += ['## What was measured', '',
            'One shared-expert block of layer 0 as ONE fused ANE evaluation with all weights baked as static blobs: '
            'gate and up convolutions 2048→512, SiLU(gate)×up, down convolution 512→2048, and (variant `gate`) the scalar sigmoid shared gate '
            '(a 2048→1 projection of the same input, sigmoid, broadcast multiply). Variant `nogate` omits the scalar gate. '
            'No weight is written per call and no intermediate leaves the ANE.', '',
            f"Fixture `{fx.get('fixture_id')}` (layer {fx.get('layer')}), payload sha256 `{fx.get('payload_sha256')}`; "
            f"config hidden_size={fx.get('config', {}).get('hidden_size')}, shared_expert_intermediate_size={fx.get('config', {}).get('shared_expert_intermediate_size')}, "
            f"hidden_act={fx.get('config', {}).get('hidden_act')}. Weights: {fx.get('quant_decode')}. Receipts hold hashes only.",
            f"Activations: {fx.get('activations', {}).get('source')}", '',
            'Reference: fp64 CPU (cblas_dgemm + libm exp) from the same fp16 weights and the same fp16 inputs; cross-checked against a naive loop and an independent pure-python evaluation of the first tokens (fields `ref_cblas_vs_naive_loops_max_rel`, `ref_vs_python_golden_max_rel`).', '']
    out += ['## Limitations carried by this receipt', ''] + [f'- {x}' for x in r.get('limitations', [])] + ['']
    bad = [c for c in cases if c['status'] != 'pass']
    out += ['## Case summary', '']
    rows = []
    for c in cases:
        n = c.get('numerical', {})
        rows.append([c['s'], c['mode'], c['status'], f(c.get('compile_ms')), f(c.get('load_ms')), p(c.get('eval_us'), 'p50'), p(c.get('eval_us'), 'min'),
                     f(c.get('tflops'), 2), f(n.get('rel_l2_err'), 4), f(n.get('max_abs_err'), 4), f(n.get('ref_rms'), 4), f(n.get('tolerance_violations')), f(n.get('max_rel_err'), 3)])
    out += table(['S', 'mode', 'status', 'compile ms', 'load ms', 'eval p50 µs', 'eval min µs', 'TFLOPS@p50', 'rel L2', 'max abs err', 'ref rms', 'tol. violations', 'max rel err (floored, info)'], rows)
    out += ['', 'TFLOPS = 2·MACs per evaluation (flops_per_eval) / p50 evaluate wall time. `status` is the numerical verdict from the stated a-priori rule; '
            'a `failed` case still carries its timing when the output was finite (flagged: not a validated result).', '']
    if bad:
        out += ['### Non-passing cases (preserved)', '']
        for c in bad:
            out += [f"- S={c['s']} `{c['mode']}`: **{c['status']}** — {c.get('error')}" + (f" (stderr tail: `{c.get('stderr_tail')}`)" if c.get('stderr_tail') else '')]
        out += ['']
    tol = next((c['numerical']['tolerance'] for c in cases if 'tolerance' in c.get('numerical', {})), None)
    if tol:
        out += ['### Numerical rule', '', f"{tol['rule']}. l2_tol={tol['l2_tol']}, atol_frac={tol['atol_frac']}, rtol={tol['rtol']}. {tol['basis']}.", '']
    out += ['### Error distribution per case', '']
    rows = []
    for c in cases:
        n = c.get('numerical', {})
        rows.append([c['s'], c['mode'], f(n.get('abs_err_p50'), 5), f(n.get('abs_err_p99'), 5), f(n.get('abs_err_p999'), 5), f(n.get('max_abs_err'), 4), f(n.get('ref_max_abs'), 3),
                     f(n.get('worst_abs_err_ref'), 3), f(n.get('worst_abs_err_ane'), 3), f(n.get('repeat_eval_bit_identical'))])
    out += table(['S', 'mode', 'abs err p50', 'p99', 'p99.9', 'max', 'ref max |y|', 'ref at max-err elem', 'ANE at max-err elem', 'repeat bit-identical'], rows) + ['']
    out += ['### Evaluate time (ANE, one fused eval, wall µs, steady state)', '']
    rows = [[c['s'], c['mode'], *dist_cells(c.get('eval_us'))] for c in cases if c.get('eval_us')]
    out += table(['S', 'mode', 'p50', 'mean', 'min', 'p90', 'p99', 'max', 'n'], rows) + ['']
    out += ['### ANE function size and identity', '']
    rows = [[c['s'], c['mode'], f(c.get('ane_info', {}).get('weight_bytes')), f(c.get('ane_info', {}).get('model_dir_bytes')), f(c.get('ane_info', {}).get('row_bytes')),
             f(c.get('ane_info', {}).get('live_functions')), c.get('ane_info', {}).get('mil_sha256', 'n/a')[:16]] for c in cases]
    out += table(['S', 'mode', 'weight blob bytes', 'model dir bytes', 'IOSurface row bytes', 'live functions', 'MIL sha256[:16]'], rows) + ['']

    paired = [c for c in cases if c.get('metal', {}).get('timing')]
    out += ['## Paired same-block Metal-only baseline and real producer/consumer handoff', '']
    if paired:
        m0 = paired[0]['metal']
        out += [f"Device {m0.get('device')}. Metal-only weights: {m0.get('metal_only_weights')}.", f"Handoff: {m0.get('handoff_mode')}.",
                f"Timing order: {m0['timing'].get('order')}.", '']
        out += ['All values are p50 over each case\'s samples (µs). `Metal-only block` = three fp16 matmuls + SwiGLU/gate kernels on the GPU for the same S tokens '
                'with the activation already on the GPU; `Metal-only pipeline` = GPU producer kernel → block → GPU consumer kernel in one command buffer; '
                '`sidecar total` = producer command buffer (waited) → ANE evaluate → consumer command buffer (waited), i.e. the real two-sided handoff cost '
                'through the shared IOSurface. `sync floor` = an empty command-buffer commit+wait round trip.', '']
        rows = []
        for c in paired:
            t = c['metal']['timing']
            rows.append([c['s'], c['mode'], c['status'], p(t['metal_only_block_gpu_us'], 'p50'), p(t['metal_only_block_wall_us'], 'p50'), p(t['metal_only_pipeline_gpu_us'], 'p50'),
                         p(t['metal_only_pipeline_wall_us'], 'p50'), p(t['sidecar_producer_cb_wall_us'], 'p50'), p(t['sidecar_ane_eval_wall_us'], 'p50'),
                         p(t['sidecar_consumer_cb_wall_us'], 'p50'), p(t['sidecar_total_wall_us'], 'p50'), p(c['metal'].get('sync_floor_us'), 'p50'),
                         ratio(t['sidecar_ane_eval_wall_us']['p50'], t['metal_only_block_wall_us']['p50']), ratio(t['sidecar_total_wall_us']['p50'], t['metal_only_pipeline_wall_us']['p50'])])
        out += table(['S', 'mode', 'verdict', 'Metal block GPU', 'Metal block wall', 'Metal pipeline GPU', 'Metal pipeline wall', 'producer cb wall', 'ANE eval wall', 'consumer cb wall',
                      'sidecar total wall', 'sync floor', 'ANE eval / Metal block wall', 'sidecar total / Metal pipeline wall'], rows)
        out += ['', 'The last two columns are ratios of p50s of solo runs of the same block; they are not a per-layer or end-to-end speedup claim.', '']
        out += ['### Spread of the paired measurements (min / p50 / p90 / p99 / max µs)', '']
        rows = []
        for c in paired:
            t = c['metal']['timing']
            for k in ['metal_only_block_wall_us', 'metal_only_pipeline_wall_us', 'sidecar_producer_cb_wall_us', 'sidecar_ane_eval_wall_us', 'sidecar_consumer_cb_wall_us', 'sidecar_total_wall_us',
                      'metal_only_block_gpu_us', 'metal_only_pipeline_gpu_us']:
                d = t[k]
                rows.append([c['s'], c['mode'], k, p(d, 'min'), p(d, 'p50'), p(d, 'p90'), p(d, 'p99'), p(d, 'max'), f(d.get('n'))])
        out += table(['S', 'mode', 'series', 'min', 'p50', 'p90', 'p99', 'max', 'n'], rows) + ['']
        nm = ['### Handoff numerics (sidecar pipeline vs Metal-only pipeline vs fp64 reference)', '']
        rows = []
        for c in paired:
            n = c['metal']['numerical']
            rows.append([c['s'], c['mode'], f(n['sidecar_pipeline_vs_ref']['rel_l2_err'], 4), f(n['sidecar_pipeline_vs_ref']['max_abs_err'], 4), f(n['metal_only_pipeline_vs_ref']['rel_l2_err'], 5),
                         f(n['metal_only_pipeline_vs_ref']['max_abs_err'], 4), f(n.get('sidecar_vs_metal_only_rms_rel_of_ref'), 4), f(c['metal'].get('numerics_within_tolerance'))])
        out += nm + table(['S', 'mode', 'sidecar rel L2', 'sidecar max abs', 'Metal-only rel L2', 'Metal-only max abs', 'sidecar vs Metal-only rms/ref rms', 'both in tolerance'], rows) + ['']
        out += ['## Contention windows', '', f"GPU load: {m0['contention']['gpu_load']}. ANE load: {m0['contention']['ane_load']}. "
                'Each repetition runs three windows (ANE alone, GPU alone, both concurrently) in the listed order; completed counts are per window of the stated length. '
                'No unloaded-vs-loaded claim is made beyond these windows.', '']
        rows = []
        for c in paired:
            for i, rep in enumerate(c['metal']['contention']['repetitions']):
                a, g, k = rep['ane_alone'], rep['gpu_alone'], rep['concurrent']
                rows.append([c['s'], c['mode'], i + 1, ' → '.join(rep['order']), a['window_ms'], f(a['ane']['completed']), p(a['ane'], 'p50'), f(g['gpu']['completed']), p(g['gpu'], 'p50'),
                             f(k['ane']['completed']), p(k['ane'], 'p50'), f(k['gpu']['completed']), p(k['gpu'], 'p50'), f(k.get('ane_busy_overlapped_by_gpu_busy'), 3),
                             f(k.get('gpu_busy_overlapped_by_ane_busy'), 3)])
        out += table(['S', 'mode', 'rep', 'order', 'window ms', 'ANE alone n', 'ANE alone p50 µs', 'GPU alone n', 'GPU alone p50 µs', 'ANE conc. n', 'ANE conc. p50 µs', 'GPU conc. n',
                      'GPU conc. p50 µs', 'ANE busy overlapped by GPU', 'GPU busy overlapped by ANE'], rows) + ['']
        out += ['### Median over repetitions: concurrent versus alone', '']
        rows = []
        for c in paired:
            reps = c['metal']['contention']['repetitions']

            def med(vals):
                vals = sorted(v for v in vals if v is not None)
                return vals[len(vals) // 2] if vals else None
            ana = med([x['ane_alone']['ane']['completed'] for x in reps])
            gpa = med([x['gpu_alone']['gpu']['completed'] for x in reps])
            anc = med([x['concurrent']['ane']['completed'] for x in reps])
            gpc = med([x['concurrent']['gpu']['completed'] for x in reps])
            rows.append([c['s'], c['mode'], f(ana), f(anc), ratio(anc, ana), f(gpa), f(gpc), ratio(gpc, gpa)])
        out += table(['S', 'mode', 'ANE completed alone', 'ANE completed concurrent', 'concurrent/alone', 'GPU completed alone', 'GPU completed concurrent', 'concurrent/alone'], rows) + ['']
    else:
        out += ['No case produced Metal timing.', '']
    co = [c for c in cases if c.get('coexistence')]
    out += ['## Function coexistence (this case only)', '']
    for c in co:
        cx = c['coexistence']
        out += [f"S={c['s']}: status **{c['status']}**. {cx.get('caveat')}"]
        if 'second_function' in cx:
            sf = cx['second_function']
            out += [f"- second function: compile {f(sf.get('compile_ms'))} ms, load {f(sf.get('load_ms'))} ms, live functions after load {sf.get('live_functions')}, weight bytes {f(sf.get('weight_bytes'))}, "
                    f"model dir bytes {f(sf.get('model_dir_bytes'))}, directory removed after use: {cx.get('second_function_dir_removed')}",
                    f"- first function after second loaded vs fp64 reference rel L2 {f(cx.get('first_function_after_second_loaded_vs_ref', {}).get('rel_l2_err'), 4)}; "
                    f"second function rel L2 {f(cx.get('second_function_vs_ref', {}).get('rel_l2_err'), 4)}"]
            if 'alternating_eval_first_us' in cx:
                out += [f"- alternating evaluate wall µs, first function p50 {p(cx['alternating_eval_first_us'], 'p50')} (min {p(cx['alternating_eval_first_us'], 'min')}), "
                        f"second function p50 {p(cx['alternating_eval_second_us'], 'p50')} (min {p(cx['alternating_eval_second_us'], 'min')}), n={f(cx['alternating_eval_first_us'].get('n'))}"]
        if 'second_function_error' in cx:
            out += [f"- second function: {cx.get('second_function_status')} — {cx['second_function_error']}"]
        if c.get('error'):
            out += [f"- error: {c['error']}"]
    out += ['']
    out += ['## Cleanup and host state', '',
            f"- workspace removal verified from a fresh connection: {r.get('ssh_workspace_removed')}; disk free after cleanup {f(r.get('disk_free_after_cleanup'))} bytes (before {f(r.get('disk_free_before'))}).",
            f"- stray ANE compiler model directories left in the user temp dir after the run: {r.get('stray_model_dirs_left')}; removed per case: {[c.get('stray_model_dirs_removed') for c in cases]}.",
            f"- per-case model directory removal reported by the adapter: {[c.get('cleanup', {}).get('model_dir_removed') for c in cases]}.",
            f"- host before: load average {r.get('host_state_before', {}).get('load_avg')}, memory pressure level {r.get('host_state_before', {}).get('pressure_level')}, thermal: {r.get('host_state_before', {}).get('thermal_status')}",
            f"- host after: load average {r.get('host_state_after', {}).get('load_avg')}, memory pressure level {r.get('host_state_after', {}).get('pressure_level')}, thermal: {r.get('host_state_after', {}).get('thermal_status')}",
            f"- build: {' '.join(r.get('build_command', []))} (executable built in the workspace for this run; build reused: {r.get('build_reused')})", '']
    return '\n'.join(out) + '\n'


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS / 'm4-baked-swiglu.json'
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else RESULTS / 'm4-baked-swiglu.md'
    dst.write_text(render(json.loads(src.read_text())))
    print(dst)


if __name__ == '__main__':
    main()
