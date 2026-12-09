#!/usr/bin/env python3
"""Build a focused B1 Metal witness; --bench creates a fresh receipt and raw TSV."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent.relative_to(ROOT)
ORACLE = tuple(Path('phase2/oracle/results') / layer for layer in ('L00', 'L03'))
HOST = ('src/kernels/affine.m', 'src/packfmt/packfmt.c', 'src/packfmt/internal.c', 'phase2/diff/fixture.c',
        str(HERE / 'check.m'))
KERNEL = 'src/kernels/affine.metal'
SOURCE = (*HOST, KERNEL, 'src/kernels/affine.h', 'include/q4_contract.h', 'phase2/diff/fixture.h',
          'src/kernels/hc_b1_fused.inc', 'src/kernels/hc_engram.h',
          'src/packfmt/internal.h', str(HERE / 'run.py'))
METAL = ('xcrun', '-sdk', 'macosx', 'metal', '-std=metal3.2', '-O3', '-fno-fast-math', '-Wall', '-Wextra', '-Werror')
LINK = ('xcrun', '-sdk', 'macosx', 'metallib')
CLANG = ('xcrun', '-sdk', 'macosx', 'clang', '-std=c11', '-O2', '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
         '-framework', 'Foundation', '-framework', 'Metal', '-lz')
BUILD_TIMEOUT = 20
RUN_TIMEOUT = 25
WARMUPS, PAIRS = 3, 12
MATRICES = {
    'L00-router-Q8': ('model.language_model.layers.0.mlp.gate.weight', 256, 2048, 8, 'L00:moe.router.in[0]'),
    'L03-indexer-Q8': ('model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight', 640, 2048, 8, 'L03:attn.in[0]'),
    'L00-delta-qkv-Q4': ('model.language_model.layers.0.linear_attn.in_proj_qkv.weight', 8192, 2048, 4, 'L00:attn.in[0]'),
    'full-lm-head-Q4': ('lm_head.weight', 248320, 2048, 4, 'L00:attn.in[0] (not final-normalized)'),
}


def now():
    return datetime.now(timezone.utc).isoformat()


def run(*args, limit=BUILD_TIMEOUT, **kwargs):
    return subprocess.run(args, cwd=ROOT, timeout=limit, check=True, **kwargs)


def text(*args):
    return run(*args, stdout=subprocess.PIPE, text=True).stdout.strip()


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def identity(path):
    st = path.stat()
    return {'sha256': sha(path), 'size_bytes': st.st_size, 'mtime_ns': st.st_mtime_ns}


def sources():
    files = {name: sha(ROOT / name) for name in SOURCE}
    return {'files': files, 'sha256': hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def inputs(pack):
    path = pack / 'manifest.json'
    manifest = json.loads(path.read_text())
    by_name = {t['name']: t for t in manifest['resident']['tensors']}
    projection = {}
    for label, (name, rows, cols, bits, activation) in MATRICES.items():
        t = by_name[name]
        if (t['shape'], t['bits'], t['storage']) != ([rows, cols], bits, 'affine'):
            raise RuntimeError(f'Wrong native packed shape: {name}')
        projection[label] = {'tensor': name, 'shape': t['shape'], 'bits': bits, 'logical_dtype': t['dtype'],
                             'activation': activation, 'planes': t['planes'], 'crc32_hex': f'{t["crc32"]:08x}'}
    fixtures = {}
    for root in ORACLE:
        index_path = ROOT / root / 'index.json'
        index = json.loads(index_path.read_text())
        fixtures[str(root)] = {'index': identity(index_path), 'payload': index['payload'], 'pack_id': index['pack_id']}
    return {'pack_id': manifest['pack_id'], 'manifest': identity(path), 'projections': projection, 'fixtures': fixtures}


def build(out):
    air, lib, exe = (out / name for name in ('b1.air', 'b1.metallib', 'b1-check'))
    run(*METAL, '-c', KERNEL, '-o', air)
    run(*LINK, air, '-o', lib)
    run(*CLANG, *HOST, '-o', exe)
    return exe, lib, {p.name: identity(p) for p in (air, lib, exe)}


def summarize(raw):
    ordered = [(case, pair, slot) for case in MATRICES for pair in range(1 + WARMUPS + PAIRS) for slot in range(2)]
    samples = {}
    with raw.open() as f:
        reader = iter(csv.DictReader(f, delimiter='\t'))
        for case, pair, slot in ordered:
            phase = 'first-post-check' if pair == 0 else ('warmup' if pair <= WARMUPS else 'measured')
            mode = 'candidate' if (pair + slot) & 1 else 'baseline'
            expected = {'case': case, 'phase': phase, 'pair': str(pair), 'slot': str(slot), 'mode': mode}
            start, complete = next(reader, {}), next(reader, {})
            if (start != {**expected, 'event': 'start', 'gpu_seconds': ''} or
                {k: v for k, v in complete.items() if k != 'gpu_seconds'} != {**expected, 'event': 'complete'} or
                not re.fullmatch(r'\d+\.\d{9}', complete['gpu_seconds']) or float(complete['gpu_seconds']) <= 0):
                raise RuntimeError(f'Missing, invalid or out-of-order GPU sample: {expected}')
            samples.setdefault((case, phase, mode), []).append(float(complete['gpu_seconds']))
        if next(reader, None) is not None:
            raise RuntimeError('Unexpected extra GPU samples')
    results = {}
    for case in MATRICES:
        row = {mode: {'first_post_check_gpu_seconds': samples[case, 'first-post-check', mode][0],
                      'median_warm_gpu_seconds': statistics.median(samples[case, 'measured', mode])}
               for mode in ('baseline', 'candidate')}
        row['warm_baseline_over_candidate'] = row['baseline']['median_warm_gpu_seconds'] / row['candidate']['median_warm_gpu_seconds']
        results[case] = row
    return results


def benchmark(out, pack):
    if out.exists():
        raise FileExistsError('Benchmark output directory must be new')
    if os.environ.get('MTL_DEBUG_LAYER') or os.environ.get('MTL_SHADER_VALIDATION'):
        raise RuntimeError('Disable Metal validation before timing; use the default mode for instrumented correctness')
    out.mkdir()
    meta = {
        'format': 'm1moe-b1-affine-receipt-v1', 'build_started_utc': now(), 'build_reuse': False,
        'base_head': text('git', 'rev-parse', 'HEAD'), 'source': sources(), 'inputs': inputs(pack),
        'machine': {'model': text('sysctl', '-n', 'hw.model'), 'chip': text('sysctl', '-n', 'machdep.cpu.brand_string'),
                    'arch': text('uname', '-m'), 'os_build': text('sw_vers', '-buildVersion')},
        'toolchain': {cmd[3]: '\n'.join(line for line in text(*cmd[:4], '--version').splitlines()
                                      if not line.startswith('InstalledDir:')) for cmd in (METAL, CLANG)},
        'build_mode': 'local optimized host O2 / Metal O3 precise math',
        'build_commands': [list(METAL) + ['-c', KERNEL, '-o', 'b1.air'], list(LINK) + ['b1.air', '-o', 'b1.metallib'],
                           list(CLANG) + list(HOST) + ['-o', 'b1-check']],
        'scenario': 'One F32 token in/out. Isolated native group-64 projection; preloaded shared storage, one matrix at a time. No model decode.',
        'baseline': 'q4_affine_encode: one SIMD32 and one output row per threadgroup',
        'candidate': 'q4_affine_encode_b1_f32: four SIMD32 for four rows, specialized Q4/Q8 and hoisted group metadata',
        'measurement': 'one projection per completed command buffer, Metal GPUEndTime - GPUStartTime; same executable/metallib and reused matrix/input bytes; alternate AB and BA pairs',
        'warmup_pairs': WARMUPS, 'measured_pairs': PAIRS, 'first_post_check_pairs': 1,
        'cache_state': 'No cold claim. Bitwise comparison touches both paths before timing each shape; first post-check pair reported separately. No global cache flush.',
        'per_dispatch_timeout_seconds': 5, 'per_build_command_timeout_seconds': BUILD_TIMEOUT,
        'overall_workload_timeout_seconds': RUN_TIMEOUT, 'metal_validation': False,
        'raw': 'gpu.tsv', 'log': 'run.log',
    }
    raw, log = out / meta['raw'], out / meta['log']
    try:
        exe, lib, meta['built'] = build(out)
        if sources() != meta['source'] or inputs(pack) != meta['inputs']:
            raise RuntimeError('Source or input identity changed during build')
        meta['run_started_utc'] = now()
        with log.open('xb') as f:
            run(exe, lib, pack, *ORACLE, raw, limit=RUN_TIMEOUT, stdout=f, stderr=subprocess.STDOUT)
        if sources() != meta['source'] or inputs(pack) != meta['inputs'] or any(
            identity(out / name) != record for name, record in meta['built'].items()
        ):
            raise RuntimeError('Source, input or build identity changed during execution')
        meta['summary'] = summarize(raw)
        meta['status'] = 'passed'
    except (subprocess.SubprocessError, OSError, RuntimeError) as e:
        meta['status'] = 'failed'
        meta['failure_type'] = type(e).__name__
        raise
    finally:
        meta['finished_utc'] = now()
        for p in (raw, log):
            if p.is_file():
                meta[p.stem + '_identity'] = identity(p)
        (out / 'receipt.json').write_text(json.dumps(meta, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pack', type=Path, default=Path.home() / 'm1moe/models/8efc6d133ee4afebcfb5b526ab2cf6c7')
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--build-only', action='store_true')
    modes.add_argument('--bench', type=Path, metavar='NEW_DIR')
    args = p.parse_args()
    if args.bench:
        out = args.bench.resolve()
        if ROOT / HERE not in out.parents:
            p.error(f'--bench needs a new subdirectory of {HERE}')
        benchmark(out, args.pack.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix='m1moe-b1-') as d:
            exe, lib, _ = build(Path(d))
            if not args.build_only:
                run(exe, lib, args.pack.resolve(), *ORACLE, limit=RUN_TIMEOUT)


if __name__ == '__main__':
    main()
