#!/usr/bin/env python3
"""Capture one cold full-target row or compare hash-sealed FP32 rows (no timings gate correctness)."""
import argparse
import hashlib
import json
import math
import os
import platform
import struct
import subprocess
from datetime import UTC, datetime
from pathlib import Path

LOGITS = 'logits.f32le'
MANIFEST = 'receipt.json'
SCHEMA = 'full-target-logits-v2'
PREREG = 'prereg.json'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def preregistered():
    data = Path(__file__).with_name(PREREG).read_bytes()
    gate = json.loads(data)
    if gate['schema'] != 'full-target-split-prereg-v1':
        raise ValueError('unsupported split-target preregistration')
    return gate, hashlib.sha256(data).hexdigest()


def write_new(path, data):
    with path.open('xb') as stream:
        stream.write(data)


def seal(path, data):
    encoded = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    checksum = path.with_name(path.name + '.sha256')
    if checksum.exists() or checksum.is_symlink():
        raise FileExistsError(checksum)
    write_new(path, encoded)
    write_new(checksum, f'{hashlib.sha256(encoded).hexdigest()}  {path.name}\n'.encode())


def identity(pack, config, row):
    if read_json(config)['text_config']['vocab_size'] != row['vocab']:
        raise ValueError('expected the preregistered full target vocabulary')
    return {'base_manifest_sha256': digest(pack / 'manifest.json'), 'config_sha256': digest(config), **row}


def decode_logits(data, vocab):
    if len(data) != vocab * 4:
        raise ValueError(f'expected exactly {vocab} little-endian FP32 logits')
    values = struct.unpack(f'<{vocab}f', data)
    if not all(map(math.isfinite, values)):
        raise ValueError('logits contain non-finite values')
    return values


def top1(values):
    return max(range(len(values)), key=values.__getitem__)


def capture(a):
    if a.split is None:
        if a.mode != 'resident' or a.budget_mib or a.state_mib:
            raise ValueError('split path and budget arguments are only valid for split captures')
    elif a.mode == 'resident' or not 0 < a.budget_mib or not 0 <= a.state_mib < a.budget_mib:
        raise ValueError('split capture requires a split path and 0 <= state reserve < budget')
    if a.legacy_midpoint_gain and a.mode != 'split-research':
        raise ValueError('--legacy-midpoint-gain requires split-research')
    if a.timeout <= 0:
        raise ValueError('timeout must be positive')
    build = a.build.resolve(strict=True)
    names = ('decode_step', 'decoder.metallib', 'source-files.sha256', 'config.json', PREREG)
    observed = {name: digest(build / name) for name in names}
    recorded = dict(line.split()[::-1] for line in (build / 'artifact.sha256').read_text().splitlines())
    if recorded != observed:
        raise ValueError('build artifact hash mismatch')
    if observed[PREREG] != a.prereg_sha256:
        raise ValueError('build preregistration differs from runner preregistration; rebuild')
    config = build / 'config.json'
    pack = a.pack.resolve(strict=True)
    split = a.split.resolve(strict=True) if a.split else None
    split_manifest = split / 'split_manifest.json' if split else None
    row = a.gate['row']
    model = identity(pack, config, row)
    split_sha256 = digest(split_manifest) if split_manifest else None
    args = [str(build / 'decode_step'), a.mode, str(pack), str(a.output.resolve()), str(split) if split else '-',
            str(a.budget_mib), str(a.state_mib)]
    if a.legacy_midpoint_gain:
        args.append('--legacy-midpoint-gain')
    a.output.mkdir()
    started = datetime.now(UTC).isoformat(timespec='seconds')
    with (a.output / 'stdout.log').open('xb') as stdout, (a.output / 'stderr.log').open('xb') as stderr:
        try:
            status = subprocess.run(args, timeout=a.timeout, stdout=stdout, stderr=stderr, check=False).returncode
        except subprocess.TimeoutExpired:
            status = 124
    if model != identity(pack, config, row) or (split_manifest and split_sha256 != digest(split_manifest)):
        raise ValueError('model manifest or config changed during capture')
    if observed != {name: digest(build / name) for name in names}:
        raise ValueError('runtime artifacts changed during capture')
    files = ['stdout.log', 'stderr.log']
    native = None
    if status == 0:
        native = read_json(a.output / 'native.json')
        files += ['native.json', LOGITS]
        if split:
            files.append('routes.u32le')
        if (native['mode'] != a.mode or any(native[k] != value for k, value in row.items())
                or native['deferred_engram'] != a.gate['transport']['deferred_engram']
                or native['legacy_midpoint_gain'] is not a.legacy_midpoint_gain
                or native['counts']['physical_tiles'] != a.gate['transport']['physical_tiles']
                or native['top1'] != top1(decode_logits((a.output / LOGITS).read_bytes(), row['vocab']))):
            raise ValueError('native receipt disagrees with preregistered row, transport or logits')
    seal(a.output / MANIFEST, {
        'schema': SCHEMA, 'origin': a.mode, 'model': model, 'split_manifest_sha256': split_sha256,
        'prereg_sha256': a.prereg_sha256,
        'budget_mib': a.budget_mib, 'state_reserve_mib': a.state_mib, 'timeout_seconds': a.timeout,
        'started_utc': started, 'status': status, 'runtime_build': observed,
        'runtime_build_metadata': read_json(build / 'build.json'),
        'runner_sha256': digest(Path(__file__)), 'os_version': platform.mac_ver()[0], 'architecture': platform.machine(),
        'metal_validation': {key: os.environ.get(key, '0') for key in ('MTL_DEBUG_LAYER', 'MTL_SHADER_VALIDATION')},
        'native': native, 'files': {name: digest(a.output / name) for name in files},
    })
    if status:
        print(f'native capture failed ({status}); see {a.output / "stderr.log"}')
    return status if status >= 0 else 128 - status


def reference(a):
    model = identity(a.pack, a.config, a.gate['row'])
    payload = a.logits.read_bytes()
    greedy = top1(decode_logits(payload, model['vocab']))
    provenance = a.provenance.read_bytes()
    if not provenance.strip():
        raise ValueError('provide nonempty external producer/build/model provenance')
    a.output.mkdir()
    write_new(a.output / LOGITS, payload)
    write_new(a.output / 'producer.txt', provenance)
    seal(a.output / MANIFEST, {
        'schema': SCHEMA, 'status': 0, 'origin': a.origin, 'model': model,
        'prereg_sha256': a.prereg_sha256,
        'top1': greedy, 'files': {name: digest(a.output / name) for name in (LOGITS, 'producer.txt')},
    })
    return 0


def load(directory, row, prereg_sha256):
    manifest = directory / MANIFEST
    encoded = manifest.read_bytes()
    manifest_sha = hashlib.sha256(encoded).hexdigest()
    if manifest.with_name(MANIFEST + '.sha256').read_text().split() != [manifest_sha, MANIFEST]:
        raise ValueError(f'corrupt receipt: {directory}')
    record = json.loads(encoded)
    model = record['model']
    if (record['schema'] != SCHEMA or record['status'] != 0 or record['prereg_sha256'] != prereg_sha256
            or any(model[k] != value for k, value in row.items()) or LOGITS not in record['files']):
        raise ValueError(f'receipt has a different preregistration or row, or failed capture: {directory}')
    payload = None
    for name, expected in record['files'].items():
        if name not in (LOGITS, 'native.json', 'routes.u32le', 'producer.txt', 'stdout.log', 'stderr.log'):
            raise ValueError(f'unexpected artifact name: {name}')
        data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'artifact hash mismatch: {directory / name}')
        if name == LOGITS:
            payload = data
    return record, manifest_sha, decode_logits(payload, row['vocab'])


def metrics(ref, candidate):
    ref_max, candidate_max = max(ref), max(candidate)
    ref_z = math.fsum(math.exp(x - ref_max) for x in ref)
    candidate_z = math.fsum(math.exp(y - candidate_max) for y in candidate)
    term = math.fsum(math.exp(x - ref_max) * ((x - ref_max) - (y - candidate_max)) for x, y in zip(ref, candidate))
    return {'kl_reference_to_candidate': max(0.0, term / ref_z + math.log(candidate_z) - math.log(ref_z)),
            'max_abs': max(abs(x - y) for x, y in zip(ref, candidate)),
            'reference_top1': top1(ref), 'candidate_top1': top1(candidate)}


def compare(a):
    row = a.gate['row']
    ref, ref_sha, x = load(a.reference, row, a.prereg_sha256)
    candidate, candidate_sha, y = load(a.candidate, row, a.prereg_sha256)
    if ref['origin'] not in ('resident', 'resident-metal', 'cpu'):
        raise ValueError('reference must be resident or externally sourced CPU/resident Metal')
    if candidate['origin'] not in ('split-exact', 'split-research') or candidate['model'] != ref['model']:
        raise ValueError('expected a split candidate and the same base manifest/config/input/logit position')
    result = metrics(x, y)
    top1_equal = result['reference_top1'] == result['candidate_top1']
    gates = a.gate['split_exact'] if candidate['origin'] == 'split-exact' else None
    passed = ((top1_equal or not gates['require_top1'])
              and result['max_abs'] <= gates['max_abs']
              and result['kl_reference_to_candidate'] <= gates['max_kl_reference_to_candidate']) if gates else None
    seal(a.output, {'schema': 'full-target-logit-diff-v1', 'model': ref['model'], 'reference_origin': ref['origin'],
                    'candidate_origin': candidate['origin'], 'reference_receipt_sha256': ref_sha,
                    'candidate_receipt_sha256': candidate_sha, 'split_manifest_sha256': candidate['split_manifest_sha256'],
                    'prereg_sha256': a.prereg_sha256,
                    'metrics': result, 'top1_equal': top1_equal, 'gates': gates, 'passed': passed,
                    'comparison_script_sha256': digest(Path(__file__)), 'candidate_native': candidate['native']})
    print(json.dumps({'passed': passed, 'top1_equal': top1_equal, **result}, sort_keys=True))
    return 1 if passed is False else 0


def compare_midpoint_ab(a):
    row = a.gate['row']
    default, default_sha, x = load(a.default, row, a.prereg_sha256)
    legacy, legacy_sha, y = load(a.legacy, row, a.prereg_sha256)
    if (default['origin'] != 'split-research' or legacy['origin'] != 'split-research'
            or default['native']['legacy_midpoint_gain'] is not False
            or legacy['native']['legacy_midpoint_gain'] is not True):
        raise ValueError('expected default and --legacy-midpoint-gain split-research captures, in that order')
    if any(default[key] != legacy[key] for key in (
            'model', 'split_manifest_sha256', 'runtime_build', 'budget_mib', 'state_reserve_mib',
            'architecture', 'os_version', 'metal_validation')):
        raise ValueError('A/B requires matched model, sidecar, build, budgets and Metal environment')
    dx, dy = default['native'], legacy['native']
    if (dx['device'] != dy['device'] or not sum(dx['counts']['rank_midpoints'])
            or dx['counts']['rank_midpoints'] != dy['counts']['rank_midpoints']):
        raise ValueError('A/B requires the same Metal device and realized cold midpoints in both arms')
    result = metrics(x, y)
    if not result['max_abs']:
        raise ValueError('default and legacy logits did not differ; use the calibrated Qwen4 pack')
    print(json.dumps({'default_receipt_sha256': default_sha, 'legacy_receipt_sha256': legacy_sha,
                      **result}, sort_keys=True))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    cap = sub.add_parser('capture', help='fresh process; one four-token tile and one complete final-position row')
    cap.add_argument('build', type=Path)
    cap.add_argument('pack', type=Path)
    cap.add_argument('mode', choices=('resident', 'split-exact', 'split-research'))
    cap.add_argument('output', type=Path, help='new receipt directory')
    cap.add_argument('--split', type=Path)
    cap.add_argument('--budget-mib', type=int, default=0)
    cap.add_argument('--state-mib', type=int, default=0)
    cap.add_argument('--legacy-midpoint-gain', action='store_true',
                     help='force 1.0 instead of the verified Qwen4 per-layer gains (split-research only)')
    cap.add_argument('--timeout', type=int, default=120)
    cap.set_defaults(run=capture)
    imp = sub.add_parser('reference', help='seal external raw FP32 after the same four-token input; identity is caller-attested')
    imp.add_argument('origin', choices=('cpu', 'resident-metal'))
    imp.add_argument('pack', type=Path)
    imp.add_argument('config', type=Path)
    imp.add_argument('logits', type=Path)
    imp.add_argument('provenance', type=Path, help='file with external producer, build, model, exact input IDs and position')
    imp.add_argument('output', type=Path, help='new receipt directory')
    imp.set_defaults(run=reference)
    cmp = sub.add_parser('compare', help='verify identities and compare every vocabulary position')
    cmp.add_argument('reference', type=Path)
    cmp.add_argument('candidate', type=Path)
    cmp.add_argument('output', type=Path, help='new comparison JSON; writes a sibling .sha256')
    cmp.set_defaults(run=compare)
    ab = sub.add_parser('compare-midpoint-ab', help='check that default and legacy cold Qwen4 midpoint logits differ')
    ab.add_argument('default', type=Path, help='split-research capture directory')
    ab.add_argument('legacy', type=Path, help='split-research capture directory with --legacy-midpoint-gain')
    ab.set_defaults(run=compare_midpoint_ab)
    args = parser.parse_args()
    try:
        args.gate, args.prereg_sha256 = preregistered()
        return args.run(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f'split-target: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
