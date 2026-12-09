#!/usr/bin/env python3
"""Isolate the tiled head and five-layer weight quantization from target changes on genuine ChatML.

One binary. All arms use the B1-optimized target, batched target verify, deferred Engram and prefix commit.
Each process warms plain and speculative generation separately. Diagnostic processes collect traces and work
counts; timed processes do neither. An overloaded host can establish correctness, never a speed claim.
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[3]
TEST = Path('phase2/tests/dflash2_decode/chat_case/prompt_tokens.json')
REFERENCE = Path('phase2/results/dflash2-m5-prefix-correctness/chat-eos.json')
LOAD_LIMIT = 2.0
TIMEOUT = 180
OVERALL = 3600
# Balanced four-period crossover. Each ordered pair of distinct arms occurs once as neighbors.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
ARMS = ('bf16', 'bf16-head', 'q8-head', 'q4-head')


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(p, obj):
    with p.open('x') as f:
        json.dump(obj, f, indent=1, allow_nan=False)
        f.write('\n')


def read(p):
    return json.loads(p.read_bytes())


def verify_build(path):
    receipt = path / 'build-receipt.json'
    b = read(receipt)
    if b['exit_code'] or b['schema'] != 'native-build/1' or b['target'] != 'dflash2':
        raise ValueError('not a successful DFlash2 build')
    for rows, root in [(b['sources'], ROOT), (b['products'], path)]:
        for r in rows:
            if sha(root / r['path']) != r['sha256']:
                raise ValueError(f'stale build: {r["path"]}')
    return sha(receipt)


def facts(raw, name, diagnostic, ref, payload):
    p, s = raw['runs']
    a, st = raw['draft_options'], s['stats']
    bits = {'bf16': 16, 'bf16-head': 16, 'q8-head': 8, 'q4-head': 4}[name]
    head = name != 'bf16'
    t = raw['target_options']
    if not (raw['complete'] and all(t[k] for k in ('b1_affine', 'batched_affine', 'deferred_engram', 'prefix_commit'))
            and p['mode'] == 'plain' and s['mode'] == 'spec' and s['k'] == 7
            and p['tokens'] == s['tokens'] == ref['runs'][0]['tokens'] and s['identical_to_plain']
            and s['stats']['stop'] == p['stats']['stop'] == 1 and not st['target_replay_rounds']
            and a['bits'] == bits and bool(a['batched_head']) == head and a['payload_bytes'] > 0
            and not a['float_mma_head_active']
            and bool(s['draft_dispatches']['batched_head']) == head
            and not s['draft_dispatches']['float_mma_head']
            and bool(s['draft_dispatches']['packed_projections']) == (bits != 16)
            and bool(s['draft_dispatches']['tiled_packed_projections']) == (bits != 16)
            and raw['pack_id'] == ref['pack_id'] and raw['options']['max_new'] == 32
            and raw['options']['eos'] == 'config' and p['prompt_tokens'] == s['prompt_tokens'] == 35
            and bool(t['step_profile']) == bool(raw['options']['trace']) == diagnostic):
        raise ValueError(f'{name}: target output, EOS, replay, options or actual dispatch mismatch')
    if (a['payload_sha256'] != raw['dflash2_artifact_sha256'] or
            (a['payload_sha256'], a['payload_bytes']) != payload or
            raw['dflash2_source_sha256'] != ref['dflash2_artifact_sha256']):
        raise ValueError(f'{name}: source or mapped payload differs from the pinned inputs')
    if diagnostic and (s['target_profile']['prefix_replay_tiles'] or not s.get('rounds_trace')):
        raise ValueError('diagnostic replay or missing trace')
    k7 = st['propose_by_width']['7']
    b8 = st['verify_by_width'].get('8')  # a proposed EOS can shorten verify without shortening propose
    gpu = s['draft_gpu']
    if (b8 and k7['calls'] < b8['calls']) or gpu['sampled_calls'] > st['propose_calls']:
        raise ValueError('full-width or GPU timing counts disagree')
    # Acceptance is an outcome, not an invariant across quantizations. A faster round can emit fewer tokens.
    return {
        'bits': bits, 'payload_sha256': a['payload_sha256'], 'weight_bytes': a['payload_bytes'],
        'rounds': st['rounds'], 'matched': st['matched'], 'drafted': st['drafted'], 'emitted': st['emitted'],
        'propose_calls': st['propose_calls'], 'propose_ms_per_call': 1000 * st['propose_s'] / st['propose_calls'],
        'k7_propose_ms': 1000 * k7['wall_s'] / k7['calls'], 'k7_calls': k7['calls'],
        'b8_verify_ms': 1000 * b8['wall_s'] / b8['calls'] if b8 else None, 'b8_calls': b8['calls'] if b8 else 0,
        'propose_gpu_ms_per_call': 1000 * gpu['sampled_s'] / st['propose_calls'] if gpu['all_calls_timed'] else None,
        'verify_ms_per_round': 1000 * st['target_verify_s'] / st['rounds'], 'decode_s': st['decode_s'],
        'plain_decode_s': p['stats']['decode_s'], 'prefill_s': st['prefill_s'], 'plain_prefill_s': p['stats']['prefill_s'],
        'peak_rss_bytes': raw['memory'][-1]['rss_peak_bytes'], 'draft_dispatches': s['draft_dispatches'],
        'emitted_decode_tps': st['emitted'] / st['decode_s'], 'max_in_run_load': max(p['loadavg1'], s['loadavg1']),
        'metal_end_bytes': raw['memory'][-1]['metal_allocated_bytes'],
        'phys_footprint_end_bytes': raw['memory'][-1]['phys_footprint_bytes'],
    }


def thermal():
    p = subprocess.run(['pmset', '-g', 'therm'], capture_output=True, text=True, check=True)
    return p.stdout.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('build', 'pack', 'draft', 'q8', 'q4', 'out'):
        ap.add_argument('--'+name, type=Path, required=True)
    ap.add_argument('--gpu-lease', required=True)
    ap.add_argument('--timed', action='store_true', help='also request four timed process blocks, subject to load ceiling')
    a = ap.parse_args()
    if not a.gpu_lease.strip():
        ap.error('exclusive GPU lease required')
    build, out = a.build.resolve(), a.out.resolve()
    bh = verify_build(build)
    out.mkdir(parents=True, exist_ok=False)
    ref = read(ROOT/REFERENCE)
    # Stable relative argv in raw receipts. We hash all direct inputs below or in the pinned native loaders.
    for name in ('pack', 'draft', 'q8', 'q4'):
        (out/name).symlink_to(getattr(a, name).resolve(strict=True), target_is_directory=True)
    (out/'chat.json').write_bytes((ROOT/TEST).read_bytes())
    (out/'draft-metadata').mkdir()
    (out/'draft-metadata'/'README.md').write_bytes((out/'draft'/'README.md').read_bytes())
    files = [out/'draft'/'model.safetensors', out/'q8'/'weights.bin', out/'q4'/'weights.bin']
    payloads = [(sha(path), path.stat().st_size) for path in files]
    if payloads[0][0] != ref['dflash2_artifact_sha256']:
        raise ValueError('wrong BF16 source')
    save(out/'scenario.json', dict(build_receipt_sha256=bh, reference_sha256=sha(ROOT/REFERENCE),
         payloads=dict(zip(('bf16','q8','q4'), payloads, strict=True)),
         pack_manifest_sha256=sha(out/'pack/manifest.json'), prompt_sha256=sha(out/'chat.json'),
         script_sha256=sha(Path(__file__)), cache='discarded per-process plain and speculative 8-token warmups; OS cache not flushed',
         timed_blocks=4 if a.timed else 0, order=ORDERS, process_timeout_s=TIMEOUT, overall_timeout_s=OVERALL,
         target='B1 affine + dense verify + deferred Engram + retained prefixes', max_loadavg1=LOAD_LIMIT))
    env = {k:v for k,v in os.environ.items() if k in ('HOME', 'PATH', 'TMPDIR', 'DEVELOPER_DIR')}
    binary = str(build/'dflash2_run')
    flags = ['--prompts','chat_templated_capital','--prompt-file','chat.json','--max-new','32','--eos','config',
             '--k','7','--repeats','1','--target-dense','--target-deferred','--target-b1-affine','--prefix-commit']
    start = time.monotonic()
    runs, invalid = [], []
    blocks = [('diag', (0,1,2,3))] + ([(str(i), order) for i, order in enumerate(ORDERS)] if a.timed else [])
    for block, order in blocks:
        diag = block == 'diag'
        if not diag and (os.getloadavg()[0] > LOAD_LIMIT or invalid):
            invalid.append('timing not admitted at block '+block)
            break
        for i in order:
            name = ARMS[i]
            label = f'{block}-{name}'
            args = [binary, 'pack', 'draft' if i < 2 else 'draft-metadata', label+'.json', *flags]
            if diag:
                args += ['--trace','--profile-target']
            args.append('--draft-batch-head' if i else '--draft-scalar-head')
            if i >= 2:
                bits = '8' if i == 2 else '4'
                args += ['--draft-packed', 'q'+bits, '--draft-bits', bits]
            before, tb = os.getloadavg()[0], thermal()
            remaining = OVERALL-(time.monotonic()-start)
            if remaining <= 0:
                raise TimeoutError('overall deadline exceeded')
            with (out/(label+'.stderr')).open('xb') as stderr:
                r = subprocess.run(args, cwd=out, env={**env, **({'MTL_DEBUG_LAYER':'1'} if diag else {})},
                                   stdout=stderr, stderr=stderr, timeout=min(TIMEOUT,remaining), check=False)
            after, ta = os.getloadavg()[0], thermal()
            if r.returncode:
                raise RuntimeError(f'{label} exit {r.returncode}; inspect {label}.stderr')
            raw = out/(label+'.json')
            f = facts(read(raw), name, diag, ref, payloads[max(0, i-1)])
            rec = dict(stage=block, arm=name, sha256=sha(raw), stderr_sha256=sha(out/(label+'.stderr')),
                       argv=['dflash2_run', *args[1:]], debug_layer=diag,
                       load_before=before, load_after=after, thermal_before=tb, thermal_after=ta, facts=f)
            runs.append(rec)
            save(out/(label+'.receipt.json'), rec)
            if not diag and (max(before, after, f['max_in_run_load'])>LOAD_LIMIT or
                             any('No thermal warning' not in status or 'No performance warning' not in status for status in (tb, ta))):
                invalid.append('thermal/load gate: '+label)
    timed = [r for r in runs if r['stage'] != 'diag']
    # Do not infer speed from a partial block, validation traces, or a model-file size ratio.
    valid = len(timed)==len(ARMS)*len(ORDERS) and not invalid
    paired = {}
    if valid:
        for arm in ARMS:
            fs = [r['facts'] for r in timed if r['arm']==arm]
            base = [r['facts'] for r in timed if r['arm']=='bf16']
            paired[arm] = dict(spec_minus_bf16_decode_ms=[1000*(f['decode_s']-b['decode_s']) for f,b in zip(fs,base)],
                               spec_minus_plain_decode_ms=[1000*(f['decode_s']-f['plain_decode_s']) for f in fs],
                               median_k7_propose_ms=median(f['k7_propose_ms'] for f in fs),
                               median_b8_verify_ms=(median(f['b8_verify_ms'] for f in fs) if all(f['b8_calls'] for f in fs) else None))
    save(out/'summary.json', dict(correctness='passed', timing_valid=bool(valid), reasons=invalid,
         scope='one genuine 35-input, 24-output chat through EOS; no fleet or tail-latency claim',
         runs=runs, paired=paired))
    print(f'correctness=passed timing_valid={valid} processes={len(runs)}; {out}/summary.json')


if __name__ == '__main__':
    main()
