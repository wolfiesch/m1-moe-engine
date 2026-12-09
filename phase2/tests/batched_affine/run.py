#!/usr/bin/env python3
"""Build fresh; run correctness by default or benchmark into a new receipt directory."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
TEST = 'phase2/tests/batched_affine'
FIXTURES = ('phase2/fixtures/L00', 'phase2/oracle/results/L00', 'phase2/fixtures/L03', 'phase2/oracle/results/L03')
HOST = ('src/kernels/affine.m', 'phase2/diff/fixture.c', 'src/packfmt/internal.c', f'{TEST}/check.m')
SOURCE = (*HOST, 'include/q4_contract.h', 'src/kernels/affine.h', 'src/kernels/affine.metal',
          'src/kernels/hc_b1_fused.inc', 'src/kernels/hc_engram.h',
          'phase2/diff/fixture.h', 'src/packfmt/internal.h', f'{TEST}/run.py')
METAL = ('xcrun', '-sdk', 'macosx', 'metal', '-std=metal3.2', '-O3', '-fno-fast-math', '-Wall', '-Wextra', '-Werror')
LINK = ('xcrun', '-sdk', 'macosx', 'metallib')
CLANG = ('xcrun', '-sdk', 'macosx', 'clang', '-std=c11', '-O2', '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
         '-framework', 'Foundation', '-framework', 'Metal')
LIMIT = 65


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sources():
    by_path = {name: sha(ROOT / name) for name in SOURCE}
    return {'files': by_path, 'sha256': hashlib.sha256(json.dumps(by_path, sort_keys=True).encode()).hexdigest()}


def record(path):
    st = path.stat()
    return {'sha256': sha(path), 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns}


def fixtures():
    out = {}
    for root in FIXTURES:
        path = ROOT / root / 'index.json'
        index = json.loads(path.read_text())
        out[root] = {'index': record(path), 'pack_id': index['pack_id'], 'payload': index['payload']}
    return out


def execute(*args, **kwargs):
    return subprocess.run(args, cwd=ROOT, check=True, timeout=LIMIT, **kwargs)


def output(*args):
    return execute(*args, text=True, stdout=subprocess.PIPE).stdout.strip()


def build(out):
    air, lib, exe = (out / name for name in ('affine.air', 'affine.metallib', 'affine-check'))
    execute(*METAL, '-c', 'src/kernels/affine.metal', '-o', air)
    execute(*LINK, air, '-o', lib)
    execute(*CLANG, *HOST, '-o', exe)
    return exe, lib, {p.name: record(p) for p in (air, lib, exe)}


def summarize(raw):
    samples = {}
    with raw.open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            if row['gpu_seconds']:
                key = row['case'], int(row['tokens']), row['path'], row['phase']
                samples.setdefault(key, []).append(float(row['gpu_seconds']))
    result = []
    for case, n in sorted({key[:2] for key in samples}):
        s = {'case': case, 'tokens': n}
        for mode in ('gemv', 'batched'):
            first = samples.get((case, n, mode, 'first'), [])
            warmup = samples.get((case, n, mode, 'warmup'), [])
            measured = samples.get((case, n, mode, 'measured'), [])
            if (len(first), len(warmup), len(measured)) != (1, 2, 5):
                raise RuntimeError(f'incomplete GPU samples: {case} T{n} {mode}')
            median = statistics.median(measured)
            s[mode] = {'first_gpu_seconds': first[0], 'median_gpu_seconds': median}
        s['warm_gemv_over_batched'] = s['gemv']['median_gpu_seconds'] / s['batched']['median_gpu_seconds']
        result.append(s)
    if len(result) != 12:
        raise RuntimeError('missing benchmark cases')
    return result


def bench(out):
    if any(os.environ.get(k, '0') != '0' for k in ('MTL_DEBUG_LAYER', 'MTL_SHADER_VALIDATION')):
        raise RuntimeError('disable Metal validation before timing; run correctness separately with validation')
    out.mkdir(exist_ok=False)
    meta = {
        'format': 'm1moe-batched-affine-receipt-v1', 'build_started_utc': now(), 'build_reuse': False,
        'build_mode': 'local optimized clang -O2 / Metal -O3 precise math',
        'build_flags': {'metal': METAL, 'link': LINK, 'clang': CLANG},
        'git_head_before_build': output('git', 'rev-parse', 'HEAD'), 'source': sources(), 'fixtures': fixtures(),
        'host': {'machine_model': output('sysctl', '-n', 'hw.model'), 'arch': output('uname', '-m'),
                 'macOS': output('sw_vers', '-productVersion'), 'os_build': output('sw_vers', '-buildVersion'),
                 'toolchain': output('xcrun', '-sdk', 'macosx', 'metal', '--version')},
        'scenario': 'one isolated projection command buffer per timed dispatch; same immutable resident L00 Q4 Delta QKV or L03 Q8 index QK matrix; FP32 IO and repeated real eight-row activations for T>8',
        'scope': 'GPU command-buffer interval only; not model throughput or startup latency',
        'baseline': 'same binary and metallib, forced q4_affine_encode GEMV for all widths',
        'candidate': 'q4_affine_encode_batched; unchanged GEMV at B1, grouped FP32 kernel at B>=4',
        'cache_state': 'resident buffers with correctness checks before timing; alternating path order between pairs; no OS/GPU purge or cold-cache claim',
        'warmup_pairs': 2, 'measured_pairs': 5, 'additional_shape_first_pair': 1,
        'per_dispatch_timeout_seconds': 10, 'overall_workload_timeout_seconds': LIMIT,
        'raw': 'gpu.tsv', 'log': 'run.log',
    }
    receipt = out / 'receipt.json'
    try:
        exe, lib, meta['built'] = build(out)
        if sources() != meta['source'] or fixtures() != meta['fixtures']:
            raise RuntimeError('sources or fixture indices changed while building')
        raw = out / meta['raw']
        meta['run_started_utc'] = now()
        with (out / meta['log']).open('xb') as log:
            execute(exe, lib, *FIXTURES, '--bench', raw, stdout=log, stderr=subprocess.STDOUT)
        if sources() != meta['source'] or any(record(out / k) != v for k, v in meta['built'].items()):
            raise RuntimeError('sources or build artifacts changed during the run')
        if fixtures() != meta['fixtures']:
            raise RuntimeError('fixture indices changed during the run')
        meta['raw_identity'] = record(raw)
        meta['log_identity'] = record(out / meta['log'])
        meta['summary'] = summarize(raw)
        meta['status'] = 'completed'
    except (RuntimeError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        meta['status'] = 'incomplete'
        meta['failure_type'] = type(exc).__name__
        print((out / meta['log']).read_text(errors='replace') if (out / meta['log']).exists() else '', end='')
        raise
    finally:
        meta['finished_utc'] = now()
        receipt.write_text(json.dumps(meta, indent=2) + '\n')
    print((out / meta['log']).read_text(), end='')
    print(f'Receipt: {out.relative_to(ROOT)}/receipt.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--build-only', action='store_true')
    mode.add_argument('--bench', type=Path, metavar='NEW_RECEIPT_DIR')
    args = parser.parse_args()
    if args.bench:
        out = args.bench.resolve()
        owned = ROOT / TEST
        if owned not in out.parents:
            parser.error(f'benchmark receipt must be a new subdirectory of {TEST}')
        bench(out)
    else:
        with tempfile.TemporaryDirectory(prefix='q4-batched-affine-') as out:
            exe, lib, _ = build(Path(out))
            if not args.build_only:
                execute(exe, lib, *FIXTURES)


if __name__ == '__main__':
    main()
