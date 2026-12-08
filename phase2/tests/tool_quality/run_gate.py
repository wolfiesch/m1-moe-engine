#!/usr/bin/env python3
"""Run the locked tool-quality gate on the real generator (GPU, M5 only) and score it. Stdlib only.

    python3 phase2/tests/tool_quality/run_gate.py --pack PACK_DIR --out NEW_OUT_DIR --gpu-lease "TEXT" [--label base|candidate]
                                                  [--build-dir EXISTING_FRESH_BUILD] [--skip-pack-payload-hash]

NEEDS the GPU: it loads the pack once per cell (8 cells: think/nothink x tool_weather, tool_event, tool_roundtrip,
tool_json_extract), one process at a time, ~20 GB Metal each. It REFUSES to start without --gpu-lease, which must carry the
lease Main granted (recorded verbatim in the result); nothing in this directory ever starts a GPU process otherwise.

Sequence (any failure before the first generate aborts with no GPU use):
  1. gate.verify_lock(): locked inputs/scripts/hard sources hash exactly as recorded;
  2. build the target with phase2/tests/runtime/fresh_build.py (or validate --build-dir against its receipt): m1moe + generate +
     decoder.metallib + config.json from private source copies, products re-hashed against build-receipt.json;
  3. re-render every cell with THAT build's m1moe and require ids identical to the locked inputs/<mode>/<case>.ids.json;
  4. pack identity: manifest.json digest, pack_id, on-disk inventory == manifest inventory, per-file payload digests (default on);
  5. `generate PACK 256 < inputs/<mode>/<case>.ids.json` per cell -> OUT/raw/<mode>__<case>.json (stdout verbatim) + .stderr.txt;
  6. gate.score_cells (parse-batch with the build's m1moe) -> OUT/result.json. `result.json` is comparable with
     `gate.py compare BASE.json CANDIDATE.json`.
Exit 0 = the run completed and was scored (cell failures are in the result, not the exit code); 2 = refused/aborted.
"""
import argparse
import fcntl
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import gate
import make_inputs

TARGET_PRODUCTS = ('m1moe', 'generate', 'decoder.metallib', 'config.json')


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def scrub(text):
    return text.replace(str(Path.home()), '$HOME')


def sha256_uncached(path):
    """sha256 of a (possibly huge) file without filling the page cache that the generator's pack mapping needs."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        try:
            fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
        except (AttributeError, OSError):
            pass
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_build(build_dir):
    """A fresh_build.py target directory is usable only if its receipt says success and every product still hashes as recorded."""
    d = Path(build_dir).resolve()
    receipt = gate.read_json(d / 'build-receipt.json')
    if receipt.get('schema') != 'native-build/1' or receipt.get('target') != 'target' or receipt.get('exit_code') != 0:
        raise SystemExit(f'{d.name}: build-receipt.json is not a successful native-build/1 target receipt')
    products = {p['path']: p['sha256'] for p in receipt.get('products', [])}
    if not set(TARGET_PRODUCTS) <= set(products):
        raise SystemExit(f'build receipt lacks products {sorted(set(TARGET_PRODUCTS) - set(products))}')
    for name in TARGET_PRODUCTS:
        if gate.sha256_file(d / name) != products[name]:
            raise SystemExit(f'build product {name} no longer matches build-receipt.json')
    snapshot = {s['path']: s['sha256'] for s in receipt['sources']}
    lock = gate.read_json(gate.LOCK_PATH)
    drift = [r['path'] for r in lock['build_sources'] if snapshot.get(r['path']) != r['sha256']]
    return {'build_receipt': {'path': 'build/build-receipt.json', 'sha256': gate.sha256_file(d / 'build-receipt.json')},
            'products': [{'path': n, 'sha256': products[n]} for n in TARGET_PRODUCTS],
            'source_head_at_snapshot': receipt['source_head_at_snapshot'], 'snapshot_sources': len(snapshot),
            'snapshot_vs_lock_build_sources_drift': drift}


def rerender(m1moe, inputs, cases):
    """Re-render each cell with the run's own m1moe; return per-cell equality with the locked ids (all must be true)."""
    by_name = {c['name']: c for c in cases['cases']}
    out = []
    for cell in inputs['cells']:
        argv = make_inputs.chat_argv(str(HERE), by_name[cell['case']], make_inputs.MODES[cell['mode']])
        run = subprocess.run([str(m1moe), *argv, '--tokenizer', str(gate.TOKENIZER_DIR)], capture_output=True, cwd=ROOT, check=False)
        if run.returncode:
            raise SystemExit(f'{cell["mode"]}/{cell["case"]}: the built m1moe chat failed: {run.stderr.decode(errors="replace")[:300]}')
        ids = json.loads(run.stdout)['ids']
        locked = json.loads((ROOT / cell['ids_file']['path']).read_text())
        out.append({'mode': cell['mode'], 'case': cell['case'], 'ids_equal_locked': ids == locked, 'n': len(ids)})
    bad = [f'{r["mode"]}/{r["case"]}' for r in out if not r['ids_equal_locked']]
    if bad:
        raise SystemExit(f'the built m1moe renders different ids than the locked inputs for {bad}; refusing to generate')
    return out


def pack_identity(pack, hash_payload):
    pack = Path(pack).resolve()
    manifest = gate.read_json(pack / 'manifest.json')
    if manifest.get('complete') is not True or manifest.get('format') != 'm1moe-pack':
        raise SystemExit(f'{pack.name}: manifest.json does not describe a complete m1moe-pack')
    listed = manifest['files']
    on_disk = {str(p.relative_to(pack)) for p in pack.rglob('*') if p.is_file()} - {'manifest.json'}
    if on_disk != set(listed):
        raise SystemExit(f'{pack.name}: files on disk differ from the manifest inventory: '
                         f'{sorted(on_disk ^ set(listed))[:5]}')
    files = []
    for rel in sorted(listed):
        size = (pack / rel).stat().st_size
        if size != listed[rel]['bytes']:
            raise SystemExit(f'{pack.name}/{rel}: {size} bytes on disk, manifest says {listed[rel]["bytes"]}')
        row = {'path': rel, 'bytes': size, 'kind': listed[rel]['kind']}
        if hash_payload:
            row['sha256'] = sha256_uncached(pack / rel)
        files.append(row)
    return {'pack_id': manifest['pack_id'], 'dir_name': pack.name, 'format_version': manifest['format_version'],
            'with_mtp': manifest.get('with_mtp'), 'manifest': {'path': 'manifest.json', 'sha256': gate.sha256_file(pack / 'manifest.json')},
            'payload_hashed': hash_payload, 'total_bytes': sum(f['bytes'] for f in files), 'files': files}


def generate_cell(generate_bin, pack, ids_bytes, cap, timeout):
    """One `generate PACK cap < ids` process; returns its stdout and stderr bytes. Raises on non-zero exit or timeout."""
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'TMPDIR') if k in os.environ}
    try:
        run = subprocess.run([str(generate_bin), str(pack), str(cap)], input=ids_bytes, capture_output=True, env=env,
                             timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f'generate timed out after {timeout}s') from exc
    if run.returncode:
        raise RuntimeError(f'generate exited {run.returncode}: {scrub(run.stderr.decode(errors="replace"))[:500]}')
    return run.stdout, run.stderr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pack', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True, help='must not exist')
    ap.add_argument('--gpu-lease', default='', help='the GPU lease text granted by Main; required, recorded verbatim')
    ap.add_argument('--label', default='run')
    ap.add_argument('--build-dir', type=Path, help='an existing fresh_build.py target directory to reuse (validated against its receipt)')
    ap.add_argument('--cell-timeout', type=int, default=3600)
    ap.add_argument('--skip-pack-payload-hash', action='store_true')
    args = ap.parse_args()
    if not args.gpu_lease.strip():
        print('refusing to run: --gpu-lease TEXT (the lease granted by Main) is required; this script uses the GPU', file=sys.stderr)
        return 2
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        print('refusing to run: the Metal generator needs an Apple silicon Mac', file=sys.stderr)
        return 2
    if args.out.exists():
        print(f'refusing to run: {args.out} already exists', file=sys.stderr)
        return 2
    started = now()
    drift = gate.verify_lock()
    cases, inputs = gate.read_json(HERE / 'cases.json'), gate.read_json(HERE / 'inputs.json')
    out = args.out.resolve()
    out.mkdir(parents=True)
    build_dir = args.build_dir.resolve() if args.build_dir else out / 'build'
    if not args.build_dir:
        with (out / 'fresh_build.log').open('xb') as log:
            built = subprocess.run([sys.executable, str(ROOT / 'phase2/tests/runtime/fresh_build.py'), 'target', str(build_dir)],
                                   cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        if built.returncode:
            print(f'fresh_build target failed ({built.returncode}); see fresh_build.log', file=sys.stderr)
            return 2
    build = verify_build(build_dir)
    renders = rerender(build_dir / 'm1moe', inputs, cases)
    pack = pack_identity(args.pack, not args.skip_pack_payload_hash)
    (out / 'raw').mkdir()
    for cell in inputs['cells']:
        name = f'{cell["mode"]}__{cell["case"]}'
        stdout, stderr = generate_cell(build_dir / 'generate', args.pack.resolve(), (ROOT / cell['ids_file']['path']).read_bytes(),
                                       inputs['cap'], args.cell_timeout)
        (out / 'raw' / f'{name}.json').write_bytes(stdout)
        (out / 'raw' / f'{name}.stderr.txt').write_text(scrub(stderr.decode(errors='replace')))
    generated = gate.load_raw(out / 'raw', inputs)
    cells = gate.score_cells(cases, cases['tools'], inputs, generated, gate.M1moe(build_dir / 'm1moe'))
    raw_files = [{'path': f'raw/{c["mode"]}__{c["case"]}.json', 'sha256': gate.sha256_file(out / 'raw' / f'{c["mode"]}__{c["case"]}.json')}
                 for c in inputs['cells']]
    generator = {'kind': 'generate', 'label': 'phase2/tests/runtime/generate.m fixed-count greedy, 256 new ids, fresh-build target',
                 'generate': next(p for p in build['products'] if p['path'] == 'generate')}
    run = {'label': args.label, 'gpu_lease': args.gpu_lease, 'started_utc': started, 'finished_utc': now(),
           'host': {'machine': platform.machine(), 'macos': platform.mac_ver()[0]}, 'build': build,
           'rerender_vs_locked_ids': renders, 'pack': pack, 'build_source_drift_working_tree_vs_lock': drift,
           'argv': scrub(' '.join(sys.argv))}
    doc = gate.result_document(cases, inputs, cells, generator, {'raw_files': raw_files, 'run': run})
    (out / 'result.json').write_text(json.dumps(doc, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps(doc['summary'], indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
