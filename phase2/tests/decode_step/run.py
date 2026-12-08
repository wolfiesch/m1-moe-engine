#!/usr/bin/env python3
"""Run one explicit target scenario and preserve raw samples, failures and timeout."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def now():
    return datetime.now(UTC).isoformat(timespec='seconds')


def emit(stream, value):
    stream.write((json.dumps(value, separators=(',', ':'), sort_keys=True) + '\n').encode())
    stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('receipt', type=Path)
    parser.add_argument('timeout', type=int)
    parser.add_argument('pack', type=Path)
    parser.add_argument('mode')
    parser.add_argument('tile', type=int)
    parser.add_argument('scenario')
    parser.add_argument('prompts', type=Path)
    parser.add_argument('key')
    parser.add_argument('repeats', type=int)
    parser.add_argument('warmups', type=int)
    parser.add_argument('ranges', type=int, choices=(0, 1))
    parser.add_argument('split', type=Path, nargs='?')
    parser.add_argument('budget_mib', type=int, nargs='?')
    parser.add_argument('state_mib', type=int, nargs='?')
    parser.add_argument('--legacy-midpoint-gain', action='store_true',
                        help='force 1.0 instead of the verified Qwen4 per-layer gains (split-research only)')
    a = parser.parse_args()
    if a.timeout < 1 or (a.split is None) != (a.budget_mib is None) or (a.split is None) != (a.state_mib is None):
        parser.error('Use a positive timeout and provide all three split arguments or none')
    a.build = a.build.resolve(strict=True)
    names = ('decode_step', 'decoder.metallib', 'source-files.sha256', 'config.json')
    observed = {name: digest(a.build / name) for name in names}
    recorded = dict(line.split()[::-1] for line in (a.build / 'artifact.sha256').read_text().splitlines())
    if observed != recorded:
        parser.error('Built artifact content changed; use a fresh build')
    build = json.loads((a.build / 'build.json').read_text())
    if ((build['binary_sha256'], build['metallib_sha256'], build['source_sha256']) !=
            tuple(observed[name] for name in names[:3])):
        parser.error('Build identity mismatch')
    base_manifest = a.pack / 'manifest.json'
    args = [str(a.build / 'decode_step'), str(a.pack), a.mode, str(a.tile), a.scenario, str(a.prompts), a.key,
            str(a.repeats), str(a.warmups), str(a.ranges)]
    if a.split is not None:
        args += [str(a.split), str(a.budget_mib), str(a.state_mib)]
    if a.legacy_midpoint_gain:
        args.append('--legacy-midpoint-gain')
    machine = subprocess.check_output(['sysctl', '-n', 'hw.model'], text=True).strip()
    with a.receipt.open('xb') as out:
        emit(out, {'kind': 'run', 'started_utc': now(), 'artifacts': observed, 'build': build,
                   'machine': machine, 'architecture': platform.machine(), 'os_version': platform.mac_ver()[0],
                   'base_manifest_sha256': digest(base_manifest),
                   'split_manifest_sha256': digest(a.split / 'split_manifest.json') if a.split is not None else None,
                   'prompt_file_sha256': digest(a.prompts), 'mode': a.mode, 'scenario': a.scenario,
                   'legacy_midpoint_gain': a.legacy_midpoint_gain,
                   'requested_tile': a.tile, 'prompt_key': a.key, 'warmups': a.warmups, 'repeats': a.repeats,
                   'ranges': bool(a.ranges), 'timeout_seconds': a.timeout,
                   'metal_validation': {key: os.environ.get(key, '0') for key in ('MTL_DEBUG_LAYER', 'MTL_SHADER_VALIDATION')},
                   'artifact': a.receipt.name})
        try:
            result = subprocess.run(args, stdout=out, timeout=a.timeout, check=False)
            status = result.returncode
        except subprocess.TimeoutExpired:
            status = 124
        emit(out, {'kind': 'exit', 'status': status, 'ended_utc': now()})
    return status


if __name__ == '__main__':
    raise SystemExit(main())
