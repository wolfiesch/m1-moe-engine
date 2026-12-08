#!/usr/bin/env python3
"""Build a native witness from private source copies; seal inputs and products before use."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TARGETS = {
    'target': ('runtime', 'build.sh', 'generate.m', ('m1moe', 'generate')),
    'mtp': ('mtp_decode', 'build_full.sh', 'mtp_run.m', ('mtp_run',)),
    'dflash2': ('dflash2_decode', 'build_full.sh', 'dflash2_run.m', ('dflash2_run',)),
}


def digest(path, data):
    return {'path': str(path), 'sha256': hashlib.sha256(data).hexdigest()}


def build(target, out):
    started = datetime.now(timezone.utc).isoformat()
    suite, script, driver, executables = TARGETS[target]
    suite_dir = Path('phase2/tests') / suite
    script = suite_dir / script
    configs = ['config.json'] + ([] if target == 'target' else ['prompt_tokens.json', 'generation_config.json'])
    inputs = {script, suite_dir / driver, Path(__file__).resolve().relative_to(ROOT)}
    inputs.update(p.relative_to(ROOT) for p in (ROOT / suite_dir).glob('*.h'))
    inputs.update(Path('phase2/fixtures/common') / name for name in configs)
    for tree in ('src', 'include'):
        inputs.update(p.relative_to(ROOT) for p in (ROOT / tree).rglob('*')
                      if p.suffix in {'.h', '.inc', '.m', '.c', '.metal'} and p.is_file())
    out.mkdir(parents=True, exist_ok=False)
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'TMPDIR', 'DEVELOPER_DIR') if k in os.environ}
    versions = {}
    for key, command in [('xcode', ['xcodebuild', '-version']), ('sdk', ['xcrun', '-sdk', 'macosx', '--show-sdk-build-version']),
                         ('clang', ['xcrun', '-sdk', 'macosx', 'clang', '--version']), ('metal', ['xcrun', '-sdk', 'macosx', 'metal', '--version'])]:
        versions[key] = subprocess.check_output(command, text=True, env=env).strip().replace(str(Path.home()), '$HOME')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    sources = []
    with tempfile.TemporaryDirectory(prefix='m1moe-build-') as tmp:
        frozen = Path(tmp)
        for rel in sorted(inputs):
            data = (ROOT / rel).read_bytes()
            dst = frozen / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            sources.append(digest(rel, data))
        receipt = {'schema': 'native-build/1', 'target': target, 'source_head_at_snapshot': head,
                   'source_scope': 'Staged input superset; hashes identify private copies used for the build. HEAD alone does not.',
                   'script': str(script), 'started_utc': started, 'tools': versions, 'sources': sources}
        stage = frozen / 'products'
        with (out / 'build.log').open('xb') as log:
            run = subprocess.run(['/bin/bash', str(script), str(stage)], cwd=frozen, env=env,
                                 stdout=log, stderr=subprocess.STDOUT, check=False)
        receipt['exit_code'] = run.returncode
        receipt['finished_utc'] = datetime.now(timezone.utc).isoformat()
        if run.returncode == 0:
            products = []
            for name in (*executables, 'decoder.metallib', *configs):
                src = stage / name
                data = src.read_bytes()
                dst = out / name
                with dst.open('xb') as file:
                    file.write(data)
                dst.chmod(src.stat().st_mode & 0o777)
                products.append(digest(name, data))
            receipt['products'] = products
        with (out / 'build-receipt.json').open('x') as file:
            json.dump(receipt, file, indent=1)
            file.write('\n')
        if run.returncode:
            raise SystemExit(f'{target} build failed ({run.returncode}); see {out}/build.log')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('target', choices=TARGETS)
    ap.add_argument('new_output_directory', type=Path)
    args = ap.parse_args()
    build(args.target, args.new_output_directory.resolve())
