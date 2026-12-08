#!/usr/bin/env python3
"""Replay-free prefix retention (decoder option prefixCommit): independent regression and paired live driver.

  run.py build OUT_DIR                                   build prefix_check from an isolated copy of the source tree (no GPU)
  run.py selftest BUILD_DIR                              host-only check of the comparison/expectation code (no GPU, no model)
  run.py analyze                                         host-only self-check of the live analysis (partial-round keeps, counters)
  run.py regress BUILD_DIR PACK OUT_DIR --gpu-lease      GPU: legacy process dumps its states, commit process compares to them
  run.py live OUT_DIR --gpu-lease                        GPU: matched ChatML control/optimized processes against a verified build

`live` runs, sequentially (one resident ~30 GB decoder per process, never concurrent):
  warm-in   one untimed control process that pages the pack in (recorded, excluded from every statistic);
  diagnostic  one control+optimized pair per stratum with --trace --profile-target: discrete counters, round traces, token
            identity, zero replay. These are NOT timing evidence;
  timed     N pairs per stratum with NO trace and NO step profile and Metal validation env stripped: the only wall-clock evidence.
Strata: dense = --target-dense --target-deferred; b1 = the same plus --target-b1-affine in BOTH arms of the stratum. Within a
stratum the arms differ only in --prefix-commit. Pair starts alternate C,O | O,C | C,O. Every process is preserved raw
(argv, stdout, stderr, /usr/bin/time -l, JSON, load, thermals); nothing is dropped or selectively rerun. The build is a
fresh integrated one whose products and every hashed source are verified against the live tree before anything runs.
Exit: 0 every correctness check passed, 3 a check failed, 2 usage/preflight, 124 a child timed out.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

_PARENTS = Path(__file__).resolve().parents
REPO = _PARENTS[3] if len(_PARENTS) > 3 else Path.cwd()  # only used for defaults; verify needs none of it
HOME = Path.home()
DEFAULT_PACK = HOME / 'm1moe/models/8efc6d133ee4afebcfb5b526ab2cf6c7'
DEFAULT_DRAFT = HOME / 'm1moe/models/dflash2-162f0a55'
DEFAULT_BUILD = HOME / 'm1moe/receipts/prefix-main.E96n6fzr/final'
DEFAULT_REFERENCE = HOME / 'm1moe/receipts/prefix-main.E96n6fzr/validated-chat-eos.json'
CHAT_PROMPTS = REPO / 'phase2/tests/dflash2_decode/chat_case/prompt_tokens.json'
CHAT_KEY = 'chat_templated_capital'
CONTENDERS = ('dflash2_run', 'prefix_check', 'decode_step', 'tool_quality', 'mtp_run', 'tool_check', 'metal_run')
METAL_ENV = ('METAL_DEVICE_WRAPPER_TYPE', 'MTL_DEBUG_LAYER', 'MTL_SHADER_VALIDATION', 'MTL_CAPTURE_ENABLED')

BASE_FLAGS = ('--target-dense', '--target-deferred')
DIAG_FLAGS = ('--trace', '--profile-target')
# arm -> (stratum, extra flags). Both arms of a stratum differ ONLY in --prefix-commit.
ARMS = {
    'control': ('dense', ()),
    'optimized': ('dense', ('--prefix-commit',)),
    'control-b1': ('b1', ('--target-b1-affine',)),
    'optimized-b1': ('b1', ('--target-b1-affine', '--prefix-commit')),
}
PAIRS = {'dense': ('control', 'optimized'), 'b1': ('control-b1', 'optimized-b1')}
DISCRETE_PROFILE_KEYS = ('tile_rows', 'command_buffers', 'gpu_completion_host_waits', 'rollback_buffers',
                         'prefix_restore_buffers', 'prefix_replay_tiles', 'deferred_forward_buffers')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def sha_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def now():
    return datetime.now(UTC).isoformat(timespec='seconds')


def emit(stream, value):
    stream.write((json.dumps(value, separators=(',', ':'), sort_keys=True) + '\n').encode())
    stream.flush()


def die(message, code=2):
    print(f'prefix-commit: {message}', file=sys.stderr)
    raise SystemExit(code)


def sysctl(key):
    try:
        return subprocess.check_output(['sysctl', '-n', key], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def therm():
    try:
        return subprocess.run(['pmset', '-g', 'therm'], capture_output=True, text=True, timeout=10, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def machine_context():
    return {'model': sysctl('hw.model'), 'cpu': sysctl('machdep.cpu.brand_string'), 'architecture': platform.machine(),
            'os_version': platform.mac_ver()[0], 'physical_memory_bytes': int(sysctl('hw.memsize') or 0),
            'loadavg': os.getloadavg(), 'pmset_therm': therm(),
            'metal_env': {key: os.environ.get(key) for key in METAL_ENV}}


def contenders():
    """Other model processes that would share the GPU or the 64 GB; the lease holder should have none."""
    found = []
    out = subprocess.run(['ps', '-axo', 'pid=,pcpu=,comm='], capture_output=True, text=True, check=False).stdout
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and Path(parts[2]).name in CONTENDERS and int(parts[0]) != os.getpid():
            found.append({'pid': int(parts[0]), 'pcpu': float(parts[1]), 'name': Path(parts[2]).name})
    return found


def require_lease(args):
    if not args.gpu_lease:
        die('GPU run refused: pass --gpu-lease only when the M5 GPU is yours to use')
    busy = contenders()
    if busy and not args.allow_busy:
        die(f'GPU run refused: other model processes are running: {busy}')
    return busy


def run_child(argv, stdout_path, stderr_path, timeout, env=None, time_path=None):
    """Runs argv (optionally under /usr/bin/time -l) in its own process group; returns (status, wall_s)."""
    command = ['/usr/bin/time', '-l', '-o', str(time_path), *argv] if time_path else argv
    started = time.monotonic()
    with open(stdout_path, 'xb') as out, open(stderr_path, 'xb') as err:
        proc = subprocess.Popen(command, stdout=out, stderr=err, env=env, start_new_session=True)
        try:
            status = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            status = 124
    return status, time.monotonic() - started


def parse_time_l(path):
    """macOS /usr/bin/time -l: peak footprint and max RSS are the memory facts a harness can state for the whole process."""
    text = Path(path).read_text() if Path(path).exists() else ''
    out = {}
    for key, name in (('maximum resident set size', 'max_rss_bytes'), ('peak memory footprint', 'peak_memory_footprint_bytes')):
        match = re.search(rf'^\s*([0-9]+)\s+{key}\b', text, re.MULTILINE)
        if match:
            out[name] = int(match.group(1))
    match = re.search(r'^\s*([0-9.]+)\s+real', text, re.MULTILINE)
    if match:
        out['time_real_s'] = float(match.group(1))
    return out


# ---------------------------------------------------------------- build / selftest / regress

def verify_prefix_build(build):
    build = Path(build).resolve(strict=True)
    names = ('prefix_check', 'decoder.metallib', 'source-files.sha256', 'config.json')
    observed = {name: digest(build / name) for name in names}
    recorded = dict(line.split()[::-1] for line in (build / 'artifact.sha256').read_text().splitlines())
    if observed != recorded:
        die('built artifact content changed; use a fresh build')
    info = json.loads((build / 'build.json').read_text())
    if (info['binary_sha256'], info['metallib_sha256'], info['source_sha256']) != tuple(observed[n] for n in names[:3]):
        die('build identity mismatch')
    return build, observed, info


def cmd_build(args):
    out = Path(args.out)
    if out.exists():
        die(f'{out} already exists')
    return subprocess.call(['bash', str(REPO / 'phase2/tests/prefix_commit/build.sh'), str(out)])


def cmd_selftest(args):
    build, _observed, _info = verify_prefix_build(args.build)
    result = subprocess.run([str(build / 'prefix_check'), 'selftest'], capture_output=True, text=True, timeout=120, check=False)
    print(result.stdout, end='')
    sys.stderr.write(result.stderr)
    return result.returncode


def summary_of(path):
    for line in reversed(Path(path).read_text().splitlines()):
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if record.get('kind') in ('summary', 'error'):
            return record
    return None


def cmd_regress(args):
    busy = require_lease(args)
    build, observed, info = verify_prefix_build(args.build)
    pack = Path(args.pack).resolve(strict=True)
    out = Path(args.out)
    out.mkdir(parents=True)
    dump = out / 'legacy-dump'
    common = ['--tiers', args.tiers]
    if args.quick:
        common.append('--quick')
    for flag, value in (('--tol', args.tol), ('--tol-legacy', args.tol_legacy), ('--chain-tol', args.chain_tol)):
        if value is not None:
            common += [flag, str(value)]
    if args.deadline_s:
        common += ['--deadline-s', str(args.deadline_s)]
    if args.b1_affine:
        common.append('--b1-affine')
    prompts = Path(args.prompts).resolve(strict=True)
    binary = str(build / 'prefix_check')
    plan = [('legacy', ['--dump', str(dump)]), ('commit', ['--compare', str(dump)])]
    statuses, summaries = {}, {}
    with (out / 'receipt.jsonl').open('xb') as receipt:
        emit(receipt, {'kind': 'run', 'started_utc': now(), 'artifacts': observed, 'build': info, 'machine': machine_context(),
                       'pack_manifest_sha256': digest(pack / 'manifest.json'), 'prompt_file_sha256': digest(prompts),
                       'argv_common': common, 'contenders_at_start': busy, 'timeout_seconds': args.timeout,
                       'note': 'two processes (legacy then commit): one resident decoder each; commit compares to the legacy dump'})
        for mode, extra in plan:
            argv = [binary, mode, str(pack), str(prompts), *common, *extra]
            status, wall = run_child(argv, out / f'{mode}.jsonl', out / f'{mode}.stderr', args.timeout)
            statuses[mode] = status
            summaries[mode] = summary_of(out / f'{mode}.jsonl')
            emit(receipt, {'kind': 'exit', 'mode': mode, 'status': status, 'wall_s': wall, 'ended_utc': now(), 'argv': argv,
                           'jsonl_sha256': digest(out / f'{mode}.jsonl'), 'summary': summaries[mode]})
            if status != 0:
                break  # the commit run is meaningless without a complete legacy dump
        files = [p for p in dump.rglob('*') if p.is_file()] if dump.exists() else []
        verdict = {'kind': 'verdict', 'statuses': statuses, 'dump_files': len(files), 'dump_bytes': sum(p.stat().st_size for p in files),
                   'pass': all(statuses.get(m) == 0 and (summaries[m] or {}).get('pass') for m in ('legacy', 'commit')),
                   'ended_utc': now()}
        emit(receipt, verdict)
    if args.delete_dump and dump.exists():
        for p in sorted(dump.rglob('*'), reverse=True):
            p.unlink() if p.is_file() else p.rmdir()
        dump.rmdir()
    print(json.dumps(verdict, sort_keys=True))
    return 0 if verdict['pass'] else (124 if 124 in statuses.values() else 3)


# ---------------------------------------------------------------- live paired ChatML driver

def verify_integrated_build(build, receipt_path, repo):
    """A build is usable only if its products match its own receipt AND every source it hashed still matches the tree."""
    build = Path(build).resolve(strict=True)
    receipt_path = Path(receipt_path) if receipt_path else build / 'build-receipt.json'
    receipt = json.loads(receipt_path.read_text())
    products = {}
    for row in receipt['products']:
        products[row['path']] = {'recorded': row['sha256'], 'observed': digest(build / row['path'])}
    product_bad = [name for name, v in products.items() if v['recorded'] != v['observed']]
    sources_bad = []
    for row in receipt['sources']:
        path = repo / row['path']
        observed = digest(path) if path.exists() else None
        if observed != row['sha256']:
            sources_bad.append({'path': row['path'], 'recorded': row['sha256'], 'observed': observed})
    identity = {'build_dir': str(build), 'receipt': str(receipt_path), 'receipt_sha256': digest(receipt_path),
                'target': receipt.get('target'), 'script': receipt.get('script'), 'finished_utc': receipt.get('finished_utc'),
                'source_head_at_snapshot': receipt.get('source_head_at_snapshot'), 'exit_code': receipt.get('exit_code'),
                'reuse': True, 'rebuilt': False, 'products': products, 'source_rows': len(receipt['sources']),
                'sources_not_matching_current_tree': sources_bad, 'products_not_matching_receipt': product_bad}
    if receipt.get('exit_code') != 0 or product_bad:
        die(f'build is not usable: exit_code={receipt.get("exit_code")} products differing from receipt: {product_bad}')
    if sources_bad:
        die('build is stale against the current tree, rebuild it: ' + ', '.join(row['path'] for row in sources_bad))
    return build, identity


def read_eos(build):
    eos = json.loads((build / 'generation_config.json').read_text())['eos_token_id']
    return {eos} if isinstance(eos, int) else set(eos)


def tiles_of(profile):
    return sum(profile['tile_rows'].values())


def round_keeps(trace, eos):
    """(verified inputs n, committed keep) per round. A round verifies 1+len(drafts) inputs; its emitted tokens are
    target[0..matched] and stop at the first EOS even when every draft matched, so keep = min(matched+1, first EOS index+1).
    A round is partial when 0 < keep < n."""
    out = []
    for entry in trace:
        n = 1 + len(entry['drafts'])
        keep = entry['matched'] + 1
        for index, token in enumerate(entry['target'][:keep]):
            if token in eos:
                keep = index + 1
                break
        out.append((n, keep))
    return out


def discrete(profile):
    return {key: profile.get(key) for key in DISCRETE_PROFILE_KEYS}


def run_record(arm, stage, pair_index, ordinal, out_dir, args, build):
    """Runs one dflash2_run process. stage: warm | diag | timed. Only diag carries --trace/--profile-target."""
    stratum, extra = ARMS[arm]
    stem = f'{ordinal:02d}-{stage}-{arm}-p{pair_index}'
    runs = out_dir / 'runs'
    result_json = runs / f'{stem}.json'
    flags = [*BASE_FLAGS, *extra, *(DIAG_FLAGS if stage == 'diag' else ())]
    argv = [str(build / 'dflash2_run'), str(args.pack), str(args.dflash2), str(result_json), '--prompt-file', str(args.prompts),
            '--prompts', args.key, '--k', str(args.k), '--max-new', str(args.max_new), '--eos', 'config', '--repeats', '1', *flags]
    env = dict(os.environ)
    if not args.keep_metal_validation:
        for key in METAL_ENV:
            env.pop(key, None)
    before, therm_before, contend = os.getloadavg(), therm(), contenders()
    status, wall = run_child(argv, runs / f'{stem}.stdout', runs / f'{stem}.stderr', args.timeout, env=env, time_path=runs / f'{stem}.time')
    after, therm_after = os.getloadavg(), therm()
    stderr_text = (runs / f'{stem}.stderr').read_text(errors='replace')
    record = {'kind': 'process', 'stage': stage, 'ordinal': ordinal, 'arm': arm, 'stratum': stratum, 'pair': pair_index, 'argv': argv,
              'flags': flags, 'status': status, 'wall_s': wall, 'started_loadavg': before, 'ended_loadavg': after,
              'pmset_therm_before': therm_before, 'pmset_therm_after': therm_after, 'contenders_at_start': contend,
              'os_time': parse_time_l(runs / f'{stem}.time'), 'metal_validation_banner': 'Metal API Validation' in stderr_text,
              'metal_env_in_child': {key: env.get(key) for key in METAL_ENV}, 'started_utc': now(),
              'stdout_file': str(runs / f'{stem}.stdout'), 'stderr_file': str(runs / f'{stem}.stderr'),
              'stderr_sha256': digest(runs / f'{stem}.stderr'), 'result_file': str(result_json),
              'result_sha256': digest(result_json) if result_json.exists() else None, 'problems': []}
    if status != 0 or not result_json.exists():
        record['problems'].append(f'process exit status {status}')
        return record, None
    return record, json.loads(result_json.read_text())


def digest_run(record, result, arm, stage, args, eos, reference):
    """Correctness facts and counters from one dflash2_run JSON; correctness failures go to record['problems']."""
    problems = record['problems']
    _stratum, extra = ARMS[arm]
    commit, b1 = '--prefix-commit' in extra, '--target-b1-affine' in extra
    diag = stage == 'diag'
    options = result.get('target_options', {})
    echo = {'batched_affine': True, 'deferred_engram': True, 'prefix_commit': commit, 'b1_affine': b1, 'step_profile': diag}
    for key, want in echo.items():
        if options.get(key) != want:
            problems.append(f'target_options.{key} is {options.get(key)!r}, arm requires {want!r}')
    if result.get('options', {}).get('trace') is not diag:
        problems.append(f'trace option is {result.get("options", {}).get("trace")!r}, stage requires {diag!r}')
    if result.get('complete') is not True or result.get('exit_code') not in (0, None):
        problems.append(f'dflash2_run did not finish cleanly (complete={result.get("complete")}, exit_code={result.get("exit_code")})')
    if record['metal_validation_banner']:
        problems.append('Metal API validation was enabled in the child')
    runs = result.get('runs', [])
    plain = [r for r in runs if r['mode'] == 'plain']
    spec = [r for r in runs if r['mode'] == 'spec' and r['k'] == args.k]
    if len(plain) != 1 or len(spec) != 1 or len(runs) != 2:
        problems.append(f'expected one plain and one spec k={args.k} run, got {[(r["mode"], r["k"]) for r in runs]}')
        return None
    plain, spec = plain[0], spec[0]
    tokens = plain['tokens']
    sstats = spec['stats']
    facts = {'tokens': tokens, 'tokens_sha256': sha_json(tokens), 'n_tokens': len(tokens), 'prompt_tokens': plain['prompt_tokens'],
             'max_new': args.max_new, 'plain_stop': plain['stats']['stop'], 'spec_stop': sstats['stop']}
    if spec['tokens'] != tokens or not spec.get('identical_to_plain') or spec.get('first_divergence', -1) != -1:
        problems.append('speculative sequence differs from plain greedy')
    if not plain.get('plain_repeatable', True) or spec.get('counters_changed_vs_repeat0'):
        problems.append('repeat flagged non-deterministic')
    ends = bool(tokens) and tokens[-1] in eos and len(tokens) < args.max_new and not any(t in eos for t in tokens[:-1])
    facts['ends_at_configured_eos_before_cap'] = ends
    if not ends:
        problems.append(f'sequence does not end at a genuine configured EOS before the cap (n={len(tokens)}, last={tokens[-1:]}, cap={args.max_new})')
    facts['spec_stats'] = {k: sstats[k] for k in ('rounds', 'drafted', 'matched', 'emitted', 'verified_inputs', 'matched_hist',
                                                   'no_draft_rounds', 'target_replay_rounds', 'target_prefill_passes', 'target_decode_passes')}
    facts['timing_s'] = {'plain_decode_s': plain['stats']['decode_s'], 'plain_prefill_s': plain['stats']['prefill_s'],
                         'spec_decode_s': sstats['decode_s'], 'spec_prefill_s': sstats['prefill_s'],
                         'spec_target_verify_s': sstats['target_verify_s'], 'spec_target_resolve_s': sstats['target_resolve_s'],
                         'spec_context_s': sstats['context_s'], 'spec_propose_s': sstats['propose_s'],
                         'loadavg1_plain': plain.get('loadavg1'), 'loadavg1_spec': spec.get('loadavg1')}
    if commit and sstats['target_replay_rounds'] != 0:
        problems.append(f'optimized arm reports {sstats["target_replay_rounds"]} target replay rounds')
    if diag:
        for label, run in (('plain', plain), ('spec', spec)):
            profile = run.get('target_profile')
            if not isinstance(profile, dict) or 'prefix_replay_tiles' not in profile or 'prefix_restore_buffers' not in profile:
                problems.append(f'{label} run lacks a target_profile with the prefix counters')
                continue
            facts[f'{label}_profile'] = {**profile, 'tiles': tiles_of(profile)}
        keeps = round_keeps(spec.get('rounds_trace') or [], eos)
        partial = sum(1 for n, keep in keeps if 0 < keep < n)
        facts['round_keeps'] = keeps
        facts['trace_partial_rounds'] = partial
        facts['trace_sha256'] = sha_json(spec.get('rounds_trace'))
        if len(keeps) != sstats['rounds']:
            problems.append(f'trace has {len(keeps)} rounds, stats say {sstats["rounds"]}')
        sprofile = facts.get('spec_profile')
        if sprofile:
            if commit:
                if sprofile['prefix_replay_tiles'] != 0:
                    problems.append(f'optimized arm replayed {sprofile["prefix_replay_tiles"]} prefix tiles')
                if sprofile['prefix_restore_buffers'] != partial:
                    problems.append(f'restore buffers {sprofile["prefix_restore_buffers"]} != {partial} partial rounds in the trace')
                if sprofile['prefix_checkpoint_bytes'] <= 0:
                    problems.append('optimized arm reports no prefix checkpoint memory')
            else:
                if sprofile['prefix_restore_buffers'] or sprofile['prefix_checkpoint_bytes']:
                    problems.append('control arm used a prefix checkpoint')
                if sprofile['prefix_replay_tiles'] != partial or sstats['target_replay_rounds'] != partial:
                    problems.append(f'control replay tiles {sprofile["prefix_replay_tiles"]} / rounds {sstats["target_replay_rounds"]} != {partial} partial rounds')
    if reference is not None:
        for key in ('rounds', 'drafted', 'matched', 'matched_hist'):
            if reference['spec_stats'].get(key) != sstats[key]:
                facts.setdefault('differs_from_reference', []).append(key)
        if reference['tokens'] != tokens:
            facts.setdefault('differs_from_reference', []).append('tokens')
    memory = result.get('memory') or []
    facts['memory_snapshots'] = memory
    facts['peak_phys_footprint_bytes_json'] = max((m['phys_footprint_bytes'] for m in memory), default=None)
    facts['peak_metal_allocated_bytes_json'] = max((m['metal_allocated_bytes'] for m in memory), default=None)
    facts['load_s'] = result.get('load_s')
    facts['hardware'] = result.get('hardware')
    facts['identities'] = {k: result.get(k) for k in ('pack_id', 'target_identity', 'draft_identity', 'dflash2_artifact_sha256')}
    return facts


def pair_checks(control, optimized):
    """Counter accounting between the control (legacy replay) and optimized (prefix commit) diagnostic processes of one
    stratum. One partial resolve is 2 buffers / 1 rollback / 1 replay tile in control and 1 restore buffer in optimized, so
    each saving below must equal the control's replay-tile count."""
    cs, os_ = control['spec_profile'], optimized['spec_profile']
    replay = cs['prefix_replay_tiles']
    checks = {
        'control_replay_tiles': replay, 'control_replay_rounds': control['spec_stats']['target_replay_rounds'],
        'optimized_restore_buffers': os_['prefix_restore_buffers'],
        'command_buffers': [cs['command_buffers'], os_['command_buffers']],
        'gpu_completion_host_waits': [cs['gpu_completion_host_waits'], os_['gpu_completion_host_waits']],
        'rollback_buffers': [cs['rollback_buffers'], os_['rollback_buffers']],
        'forward_tiles': [cs['tiles'], os_['tiles']],
        'tile_rows': [cs['tile_rows'], os_['tile_rows']],
        'prefix_checkpoint_bytes': [cs['prefix_checkpoint_bytes'], os_['prefix_checkpoint_bytes']],
        'command_buffers_saved': cs['command_buffers'] - os_['command_buffers'],
        'gpu_host_waits_saved': cs['gpu_completion_host_waits'] - os_['gpu_completion_host_waits'],
        'rollback_buffers_saved': cs['rollback_buffers'] - os_['rollback_buffers'],
        'forward_tiles_saved': cs['tiles'] - os_['tiles'],
    }
    identities = {
        'restore_buffers_equal_control_replay_tiles': checks['optimized_restore_buffers'] == replay,
        'command_buffers_saved_equal_replay_tiles': checks['command_buffers_saved'] == replay,
        'gpu_host_waits_saved_equal_replay_tiles': checks['gpu_host_waits_saved'] == replay,
        'rollback_buffers_saved_equal_replay_tiles': checks['rollback_buffers_saved'] == replay,
        'forward_tiles_saved_equal_replay_tiles': checks['forward_tiles_saved'] == replay,
        'plain_discrete_counters_equal': discrete(control['plain_profile']) == discrete(optimized['plain_profile']),
        'control_has_replay_to_save': replay > 0,
        'acceptance_identical': all(control['spec_stats'][k] == optimized['spec_stats'][k] for k in ('rounds', 'drafted', 'matched', 'matched_hist')),
        'round_keeps_identical': control['round_keeps'] == optimized['round_keeps'],
        'tokens_identical': control['tokens_sha256'] == optimized['tokens_sha256'],
    }
    return checks, identities


def median_or_none(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def cmd_analyze(_args):
    """Host-only checks of the pure analysis helpers: EOS-clipped keeps and discrete-counter comparison."""
    eos = {248046, 248044}
    trace = [{'drafts': [0] * 7, 'matched': 1, 'target': [5, 6, 7, 8, 9, 10, 11, 12]},
             {'drafts': [0] * 7, 'matched': 7, 'target': [1, 2, 3, 4, 5, 6, 7, 8]},
             {'drafts': [0] * 4, 'matched': 4, 'target': [1, 2, 3, 248046, 9]},
             {'drafts': [0] * 7, 'matched': 3, 'target': [248044, 2, 3, 4, 5, 6, 7, 8]}]
    keeps = round_keeps(trace, eos)
    want = [(8, 2), (8, 8), (5, 4), (8, 1)]
    ok = keeps == want
    a = {'tile_rows': {'1': 23}, 'command_buffers': 25, 'gpu_completion_host_waits': 25, 'rollback_buffers': 0, 'prefix_restore_buffers': 0,
         'prefix_replay_tiles': 0, 'deferred_forward_buffers': 25, 'cpu_ple_join_ns': 1, 'encoded_to_rows_ready_ns': 2}
    b = {**a, 'cpu_ple_join_ns': 9, 'encoded_to_rows_ready_ns': 7, 'prefix_checkpoint_bytes': 5}
    ok = ok and discrete(a) == discrete(b) and discrete(a) != discrete({**b, 'command_buffers': 26})
    partial = sum(1 for n, keep in keeps if 0 < keep < n)
    ok = ok and partial == 3
    print(json.dumps({'kind': 'analyze-selftest', 'keeps': keeps, 'partial': partial, 'pass': ok}))
    return 0 if ok else 3


def build_schedule(args):
    """Ordered (stage, arm, pair). warm-in; one diagnostic pair per stratum; N timed pairs with alternating start order."""
    strata = [s for s in ('dense', 'b1') if args.strata in ('both', s)]
    schedule = [('warm', PAIRS[strata[0]][0], 0)]
    for stratum in strata:
        control, optimized = PAIRS[stratum]
        schedule += [('diag', control, 0), ('diag', optimized, 0)]
    for pair in range(args.pairs):
        for stratum in strata:
            control, optimized = PAIRS[stratum]
            order = (control, optimized) if pair % 2 == 0 else (optimized, control)
            schedule += [('timed', order[0], pair), ('timed', order[1], pair)]
    return schedule


def load_reference(path, key, k):
    """Plain tokens and spec stats of the validated chat case, for an informational drift check; None when unavailable."""
    if not path or not Path(path).exists():
        return None
    ref = json.loads(Path(path).read_text())
    plain = [r for r in ref['runs'] if r['mode'] == 'plain' and r['prompt'] == key]
    spec = [r for r in ref['runs'] if r['mode'] == 'spec' and r['prompt'] == key and r['k'] == k]
    if not (plain and spec):
        return None
    return {'tokens': plain[0]['tokens'], 'spec_stats': spec[0]['stats'], 'file': str(path), 'sha256': digest(path),
            'ref_max_new': ref['options']['max_new']}


def paired_report(results, args):
    """Within-pair statistics from the timed processes. No claim is derived from them: loadavg1 was far above the frozen
    ceiling when this was written, so these are observations on a contended workstation."""
    timed = {(r['arm'], r['pair']): r['facts'] for r in results if r['stage'] == 'timed' and r['facts']}
    ordinals = {(r['arm'], r['pair']): r['ordinal'] for r in results if r['stage'] == 'timed'}
    starts = {(r['arm'], r['pair']): r['started_loadavg'][0] for r in results if r['stage'] == 'timed'}
    pairs = range(args.pairs)
    report = {'statement': (
        'Each paired saving is control minus optimized inside one pair (two sequential processes). The median of those paired '
        'savings is not the difference of the two arm medians, because the medians can come from different pairs, and it is not '
        'the difference of the target_resolve_s medians: resolve time is only one component of the speculative decode time '
        '(verify, context and draft time are separate components that also move with load), so a resolve saving does not equal a '
        'decode saving. Pair order alternates and loadavg1 differs between processes. The numbers are descriptive and carry no '
        'audited speed claim.'), 'strata': {}, 'b1_vs_dense': []}
    for stratum, (control, optimized) in PAIRS.items():
        rows = []
        for pair in pairs:
            c, o = timed.get((control, pair)), timed.get((optimized, pair))
            if not (c and o):
                continue
            ct, ot = c['timing_s'], o['timing_s']
            rows.append({'pair': pair, 'ordinals_control_optimized': [ordinals[(control, pair)], ordinals[(optimized, pair)]],
                         'start_loadavg1_control_optimized': [starts[(control, pair)], starts[(optimized, pair)]],
                         'spec_decode_s_control_optimized': [ct['spec_decode_s'], ot['spec_decode_s']],
                         'spec_decode_saving_s': ct['spec_decode_s'] - ot['spec_decode_s'],
                         'resolve_s_control_optimized': [ct['spec_target_resolve_s'], ot['spec_target_resolve_s']],
                         'resolve_saving_s': ct['spec_target_resolve_s'] - ot['spec_target_resolve_s'],
                         'other_components_saving_s': (ct['spec_decode_s'] - ot['spec_decode_s']) - (ct['spec_target_resolve_s'] - ot['spec_target_resolve_s']),
                         'plain_decode_s_control_optimized': [ct['plain_decode_s'], ot['plain_decode_s']],
                         'plain_decode_difference_s': ct['plain_decode_s'] - ot['plain_decode_s']})
        if rows:
            med = statistics.median
            report['strata'][stratum] = {
                'pairs': rows,
                'median_of_paired_spec_decode_savings_s': med(r['spec_decode_saving_s'] for r in rows),
                'difference_of_median_spec_decode_s': med(r['spec_decode_s_control_optimized'][0] for r in rows) - med(r['spec_decode_s_control_optimized'][1] for r in rows),
                'median_of_paired_resolve_savings_s': med(r['resolve_saving_s'] for r in rows),
                'difference_of_median_resolve_s': med(r['resolve_s_control_optimized'][0] for r in rows) - med(r['resolve_s_control_optimized'][1] for r in rows),
                'median_of_paired_other_component_savings_s': med(r['other_components_saving_s'] for r in rows),
                'median_of_paired_plain_decode_differences_s': med(r['plain_decode_difference_s'] for r in rows)}
    for pair in pairs:
        for kind, dense_arm, b1_arm in (('control', 'control', 'control-b1'), ('optimized', 'optimized', 'optimized-b1')):
            d, b = timed.get((dense_arm, pair)), timed.get((b1_arm, pair))
            if not (d and b):
                continue
            dt, bt = d['timing_s'], b['timing_s']
            report['b1_vs_dense'].append({
                'pair': pair, 'arm': kind, 'ordinals_dense_b1': [ordinals[(dense_arm, pair)], ordinals[(b1_arm, pair)]],
                'start_loadavg1_dense_b1': [starts[(dense_arm, pair)], starts[(b1_arm, pair)]],
                'plain_decode_s_dense_b1': [dt['plain_decode_s'], bt['plain_decode_s']],
                'plain_decode_b1_minus_dense_s': bt['plain_decode_s'] - dt['plain_decode_s'],
                'plain_decode_b1_over_dense': bt['plain_decode_s'] / dt['plain_decode_s'],
                'spec_decode_s_dense_b1': [dt['spec_decode_s'], bt['spec_decode_s']],
                'spec_decode_b1_minus_dense_s': bt['spec_decode_s'] - dt['spec_decode_s'],
                'spec_decode_b1_over_dense': bt['spec_decode_s'] / dt['spec_decode_s'],
                'spec_over_plain_dense_b1': [dt['spec_decode_s'] / dt['plain_decode_s'], bt['spec_decode_s'] / bt['plain_decode_s']]})
    return report


def cmd_live(args):
    out = Path(args.out)
    busy = require_lease(args)
    repo = Path(args.repo).resolve(strict=True)
    build, identity = verify_integrated_build(args.build, args.build_receipt, repo)
    for name in ('dflash2_run', 'decoder.metallib', 'generation_config.json'):
        if not (build / name).exists():
            die(f'{build} lacks {name}')
    binary = (build / 'dflash2_run').read_bytes()
    needed = ('--prefix-commit', '--target-b1-affine', '--target-dense', '--target-deferred', '--profile-target', '--trace')
    supported = {flag: flag.encode() in binary for flag in needed}
    if not all(supported.values()):
        die(f'binary does not implement {[f for f, ok in supported.items() if not ok]}; rebuild with the integrated source')
    args.pack = Path(args.pack).resolve(strict=True)
    args.dflash2 = Path(args.dflash2).resolve(strict=True)
    args.prompts = Path(args.prompts).resolve(strict=True)
    eos = read_eos(build)
    if args.key not in json.loads(args.prompts.read_text()):
        die(f'{args.prompts} has no prompt {args.key}')
    reference = load_reference(args.reference, args.key, args.k)
    schedule = build_schedule(args)
    out.mkdir(parents=True)
    (out / 'runs').mkdir()
    results = []
    with (out / 'receipt.jsonl').open('xb') as receipt:
        emit(receipt, {'kind': 'preflight', 'started_utc': now(), 'tool': 'phase2/tests/prefix_commit/run.py live',
                       'build': identity, 'binary_flags_supported': supported,
                       'arms': {n: [*BASE_FLAGS, *s[1]] for n, s in ARMS.items()}, 'diag_extra_flags': list(DIAG_FLAGS),
                       'strata_differ_only_in': ['--prefix-commit'], 'prompt_file': str(args.prompts),
                       'prompt_file_sha256': digest(args.prompts), 'prompt_key': args.key, 'k': args.k, 'max_new': args.max_new,
                       'eos_ids': sorted(eos), 'eos_source': 'generation_config.json beside the binary', 'timed_pairs': args.pairs,
                       'schedule': schedule, 'timeout_seconds': args.timeout, 'max_load_for_timing': args.max_load,
                       'reference_artifact': {k: v for k, v in (reference or {}).items() if k in ('file', 'sha256', 'ref_max_new')},
                       'machine': machine_context(), 'contenders_at_start': busy,
                       'pack_manifest_sha256': digest(args.pack / 'manifest.json'),
                       'note': 'sequential processes, one resident decoder each; every process runs plain then speculative k inside it'})
        for ordinal, (stage, arm, pair) in enumerate(schedule):
            record, result = run_record(arm, stage, pair, ordinal, out, args, build)
            record['facts'] = digest_run(record, result, arm, stage, args, eos, reference) if result is not None and stage != 'warm' else None
            emit(receipt, {**record, 'facts': {k: v for k, v in (record['facts'] or {}).items() if k != 'tokens'} or None})
            results.append(record)
            if record['status'] == 124:
                break
        verdict = {**analyze(results, schedule, args, busy), 'paired_report': paired_report(results, args)}
        emit(receipt, verdict)
    print(json.dumps({k: verdict[k] for k in ('correctness_pass', 'correctness_failures', 'timing_valid', 'timing_invalid_reasons',
                                               'max_loadavg_seen', 'processes')}, sort_keys=True))
    if any(r['status'] == 124 for r in results):
        return 124
    return 0 if verdict['correctness_pass'] else 3


def analyze(results, schedule, args, busy):
    failures = []
    for rec in results:
        failures += [f'{rec["stage"]} {rec["arm"]} p{rec["pair"]}: {p}' for p in rec['problems']]
    if len(results) != len(schedule):
        failures.append(f'only {len(results)} of {len(schedule)} processes ran')
    measured = [r for r in results if r['facts'] and r['stage'] != 'warm']
    # one token sequence per stratum across arms and stages; acceptance counters identical across the whole stratum
    for stratum in ('dense', 'b1'):
        rows = [r for r in measured if r['stratum'] == stratum]
        if len({r['facts']['tokens_sha256'] for r in rows}) > 1:
            failures.append(f'stratum {stratum}: token sequences differ across arms/stages')
        if len({sha_json({k: r['facts']['spec_stats'][k] for k in ('rounds', 'drafted', 'matched', 'matched_hist', 'emitted', 'verified_inputs')})
                for r in rows}) > 1:
            failures.append(f'stratum {stratum}: acceptance counters differ across arms/stages')
    all_tokens = {r['facts']['tokens_sha256'] for r in measured}
    # diagnostic pairs: discrete counters and trace
    diag_report, accounting = {}, []
    for stratum, (control, optimized) in PAIRS.items():
        c = [r for r in measured if r['stage'] == 'diag' and r['arm'] == control]
        o = [r for r in measured if r['stage'] == 'diag' and r['arm'] == optimized]
        if not c or not o:
            if args.strata in ('both', stratum):
                failures.append(f'diagnostic pair for {stratum} incomplete')
            continue
        checks, identities = pair_checks(c[0]['facts'], o[0]['facts'])
        for name, ok in identities.items():
            if ok or name == 'control_has_replay_to_save':
                continue
            (failures if name in ('tokens_identical', 'acceptance_identical', 'round_keeps_identical') else accounting).append(
                f'diagnostic {stratum}: {name}')
        diag_report[stratum] = {'checks': checks, 'identities': identities,
                                'control_spec_profile': c[0]['facts']['spec_profile'], 'optimized_spec_profile': o[0]['facts']['spec_profile'],
                                'control_plain_profile': c[0]['facts']['plain_profile'], 'optimized_plain_profile': o[0]['facts']['plain_profile'],
                                'round_keeps': o[0]['facts']['round_keeps'], 'trace_partial_rounds': o[0]['facts']['trace_partial_rounds']}
    # timed pairs
    loads = [x for r in results if r['stage'] == 'timed' for x in (r['started_loadavg'][0], r['ended_loadavg'][0])]
    loads += [x for r in measured if r['stage'] == 'timed' for x in (r['facts']['timing_s']['loadavg1_plain'], r['facts']['timing_s']['loadavg1_spec'])]
    timed = [r for r in results if r['stage'] == 'timed']
    reasons = []
    if not loads or max(loads) > args.max_load:
        reasons.append(f'loadavg1 up to {max(loads) if loads else None} exceeds {args.max_load}')
    if any(r['contenders_at_start'] for r in timed) or busy:
        reasons.append('other model processes were running')
    if args.keep_metal_validation or any(r['metal_validation_banner'] for r in timed):
        reasons.append('Metal validation active')
    if any(('Normal' not in (r['pmset_therm_before'] or 'Normal') and 'No thermal' not in (r['pmset_therm_before'] or '')) for r in timed):
        reasons.append('thermal state not nominal at a start')
    timed_report = {}
    for stratum, (control, optimized) in PAIRS.items():
        rows = []
        for pair in range(args.pairs):
            c = [r for r in measured if r['stage'] == 'timed' and r['arm'] == control and r['pair'] == pair]
            o = [r for r in measured if r['stage'] == 'timed' and r['arm'] == optimized and r['pair'] == pair]
            if not c or not o:
                if args.strata in ('both', stratum):
                    failures.append(f'timed {stratum} pair {pair} incomplete')
                continue
            ct, ot = c[0]['facts']['timing_s'], o[0]['facts']['timing_s']
            rows.append({'pair': pair, 'start_order': [c[0]['ordinal'], o[0]['ordinal']],
                         'control': {**ct, 'ordinal': c[0]['ordinal'], 'peak_memory_footprint_bytes': c[0]['os_time'].get('peak_memory_footprint_bytes'),
                                     'max_rss_bytes': c[0]['os_time'].get('max_rss_bytes')},
                         'optimized': {**ot, 'ordinal': o[0]['ordinal'], 'peak_memory_footprint_bytes': o[0]['os_time'].get('peak_memory_footprint_bytes'),
                                       'max_rss_bytes': o[0]['os_time'].get('max_rss_bytes')},
                         'spec_decode_s_optimized_over_control': ot['spec_decode_s'] / ct['spec_decode_s'],
                         'resolve_s_optimized_over_control': ot['spec_target_resolve_s'] / ct['spec_target_resolve_s'] if ct['spec_target_resolve_s'] else None,
                         'control_spec_over_plain': ct['spec_decode_s'] / ct['plain_decode_s'],
                         'optimized_spec_over_plain': ot['spec_decode_s'] / ot['plain_decode_s']})
        if rows:
            timed_report[stratum] = {'pairs': rows,
                                     'median_spec_decode_s': {'control': median_or_none(r['control']['spec_decode_s'] for r in rows),
                                                              'optimized': median_or_none(r['optimized']['spec_decode_s'] for r in rows)},
                                     'median_plain_decode_s': {'control': median_or_none(r['control']['plain_decode_s'] for r in rows),
                                                               'optimized': median_or_none(r['optimized']['plain_decode_s'] for r in rows)},
                                     'median_resolve_s': {'control': median_or_none(r['control']['spec_target_resolve_s'] for r in rows),
                                                          'optimized': median_or_none(r['optimized']['spec_target_resolve_s'] for r in rows)},
                                     'median_spec_decode_s_optimized_over_control': median_or_none(r['spec_decode_s_optimized_over_control'] for r in rows),
                                     'optimized_faster_in_pairs': sum(1 for r in rows if r['spec_decode_s_optimized_over_control'] < 1.0),
                                     'pairs_total': len(rows)}
    return {'kind': 'verdict', 'correctness_failures': failures, 'correctness_pass': not failures, 'accounting_identity_failures': accounting,
            'processes': len(results), 'tokens_distinct_sequences_across_strata': len(all_tokens),
            'tokens_equal_across_dense_and_b1': len(all_tokens) == 1, 'timing_valid': not reasons, 'timing_invalid_reasons': reasons,
            'max_loadavg_seen': max(loads) if loads else None,
            'timing_note': 'descriptive only unless timing_valid is true; one prompt, one workstation, three pair starts per stratum',
            'diagnostic': diag_report, 'timed': timed_report, 'ended_utc': now()}


# ---------------------------------------------------------------- verify / export of a finished live run

def read_live(directory):
    d = Path(directory).resolve(strict=True)
    rows = [json.loads(line) for line in (d / 'receipt.jsonl').read_text().splitlines() if line.strip()]
    if len(rows) < 3 or rows[0].get('kind') != 'preflight' or rows[-1].get('kind') != 'verdict':
        die(f'{d}/receipt.jsonl is not a finished live receipt')
    return d, rows[0], [r for r in rows if r.get('kind') == 'process'], rows[-1]


def norm(value):
    return json.loads(json.dumps(value))


def raw_names(record):
    stem = Path(record['stdout_file']).name.removesuffix('.stdout')
    return {'stdout': f'{stem}.stdout', 'stderr': f'{stem}.stderr', 'time': f'{stem}.time', 'result': Path(record['result_file']).name}


def portable(text):
    return re.sub(r'^/(?:Users|home)/[^/]+', '$HOME', text)


def verify_live(directory):
    """Re-derives every fact, the verdict and the paired report from the raw per-process files of a finished live run and
    compares them with what the receipt recorded. Host-only: no GPU, no model, no build."""
    d, pre, procs, verdict = read_live(directory)
    problems = []
    runs = d / 'runs'
    arms_in_schedule = {ARMS[arm][0] for _stage, arm, _pair in pre['schedule']}
    ns = SimpleNamespace(k=pre['k'], max_new=pre['max_new'], key=pre['prompt_key'], pairs=pre['timed_pairs'], max_load=pre['max_load_for_timing'],
                         strata='both' if len(arms_in_schedule) == 2 else next(iter(arms_in_schedule)),
                         keep_metal_validation=any(v for p in procs for v in p['metal_env_in_child'].values()))
    eos = set(pre['eos_ids'])
    recorded_reference = pre.get('reference_artifact') or {}
    reference_path = d / 'reference-artifact.json'
    if not reference_path.exists() and recorded_reference.get('file'):
        reference_path = Path(recorded_reference['file'])
    reference = None
    if recorded_reference:
        if not reference_path.exists():
            problems.append('reference artifact unavailable; informational drift field not re-derived')
        elif digest(reference_path) != recorded_reference['sha256']:
            problems.append('reference artifact content differs from the recorded sha256')
        else:
            reference = load_reference(reference_path, ns.key, ns.k)
    if len(procs) != len(pre['schedule']):
        problems.append(f'{len(procs)} process records for {len(pre["schedule"])} scheduled processes')
    results, facts_mismatch, argv_by_group = [], [], {}
    for rec in procs:
        label = f'{rec["ordinal"]:02d} {rec["stage"]} {rec["arm"]} p{rec["pair"]}'
        if [rec['stage'], rec['arm'], rec['pair']] != list(pre['schedule'][rec['ordinal']]):
            problems.append(f'{label}: record does not match the schedule slot')
        names = raw_names(rec)
        missing = [n for n in names.values() if not (runs / n).exists()]
        if missing:
            problems.append(f'{label}: raw files missing {missing}')
            continue
        if digest(runs / names['stderr']) != rec['stderr_sha256']:
            problems.append(f'{label}: stderr sha256 differs from the receipt')
        if rec['result_sha256'] != (digest(runs / names['result']) if (runs / names['result']).exists() else None):
            problems.append(f'{label}: result json sha256 differs from the receipt')
        os_time = parse_time_l(runs / names['time'])
        if os_time != rec['os_time']:
            problems.append(f'{label}: /usr/bin/time facts differ from the receipt')
        stderr_text = (runs / names['stderr']).read_text(errors='replace')
        fresh = {'metal_validation_banner': 'Metal API Validation' in stderr_text, 'problems': []}
        if fresh['metal_validation_banner'] != rec['metal_validation_banner']:
            problems.append(f'{label}: Metal validation banner differs from the receipt')
        if rec['status'] != 0 or not (runs / names['result']).exists():
            fresh['problems'].append(f'process exit status {rec["status"]}')
            result = None
        else:
            result = json.loads((runs / names['result']).read_text())
        facts = digest_run(fresh, result, rec['arm'], rec['stage'], ns, eos, reference) if result is not None and rec['stage'] != 'warm' else None
        derived = norm({k: v for k, v in (facts or {}).items() if k != 'tokens'} or None)
        if derived != rec['facts']:
            facts_mismatch.append(label)
        if norm(fresh['problems']) != rec['problems']:
            facts_mismatch.append(f'{label} (problems)')
        flags = [*BASE_FLAGS, *ARMS[rec['arm']][1], *(DIAG_FLAGS if rec['stage'] == 'diag' else ())]
        argv = rec['argv']
        if rec['flags'] != flags or argv[argv.index('--repeats') + 2:] != flags:
            problems.append(f'{label}: argv flags differ from the arm definition')
        if any(rec['metal_env_in_child'].values()) or rec['metal_validation_banner']:
            problems.append(f'{label}: Metal validation environment present')
        if rec['stage'] == 'timed' and ('--trace' in argv or '--profile-target' in argv):
            problems.append(f'{label}: timed process carries trace/profile flags')
        key = (ARMS[rec['arm']][0], rec['stage'])
        shape = [a for i, a in enumerate(argv) if i != 3 and a != '--prefix-commit']
        if argv_by_group.setdefault(key, shape) != shape:
            problems.append(f'{label}: argv differs from its stratum other than --prefix-commit')
        results.append({**rec, 'facts': facts, 'problems': fresh['problems'], 'os_time': os_time, 'metal_validation_banner': fresh['metal_validation_banner']})
    if len(results) != len(procs):
        return {'kind': 'verify', 'pass': False, 'problems': problems}
    recomputed = analyze(results, pre['schedule'], ns, pre['contenders_at_start'])
    verdict_mismatch = [k for k in recomputed if k in verdict and k not in ('ended_utc', 'kind') and norm(recomputed[k]) != verdict[k]]
    verdict_missing = [k for k in recomputed if k not in verdict]
    paired = paired_report(results, ns)
    if 'paired_report' in verdict and norm(paired) != verdict['paired_report']:
        verdict_mismatch.append('paired_report')
    manifest = d / 'MANIFEST.sha256'
    manifest_files = None
    if manifest.exists():
        listed = {}
        for line in manifest.read_text().splitlines():
            sha, _, rel = line.partition('  ')
            listed[rel] = sha
        present = {p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file() and p.name != 'MANIFEST.sha256' and '__pycache__' not in p.parts}
        for rel in sorted(listed.keys() | present):
            if rel not in listed:
                problems.append(f'{rel}: present but not in MANIFEST.sha256')
            elif rel not in present or digest(d / rel) != listed[rel]:
                problems.append(f'{rel}: missing or differs from MANIFEST.sha256')
        manifest_files = len(listed)
    med = statistics.median
    per_arm = {}
    for arm in ARMS:
        timed = sorted((r for r in results if r['stage'] == 'timed' and r['arm'] == arm), key=lambda r: r['pair'])
        diag = [r for r in results if r['stage'] == 'diag' and r['arm'] == arm]
        def series(f, rows=timed):
            return [f(r) for r in rows]
        sp = [f['spec_profile'] for f in (r['facts'] for r in diag) if f]
        per_arm[arm] = {
            'timed_pairs': [r['pair'] for r in timed], 'ordinals': [r['ordinal'] for r in timed],
            'spec_decode_s': series(lambda r: r['facts']['timing_s']['spec_decode_s']),
            'plain_decode_s': series(lambda r: r['facts']['timing_s']['plain_decode_s']),
            'spec_target_resolve_s': series(lambda r: r['facts']['timing_s']['spec_target_resolve_s']),
            'median_spec_decode_s': med(series(lambda r: r['facts']['timing_s']['spec_decode_s'])) if timed else None,
            'median_plain_decode_s': med(series(lambda r: r['facts']['timing_s']['plain_decode_s'])) if timed else None,
            'median_spec_target_resolve_s': med(series(lambda r: r['facts']['timing_s']['spec_target_resolve_s'])) if timed else None,
            'peak_memory_footprint_bytes_time_l': series(lambda r: r['os_time'].get('peak_memory_footprint_bytes')),
            'peak_phys_footprint_bytes_in_process': series(lambda r: r['facts']['peak_phys_footprint_bytes_json']),
            'tokens_sha256': sorted({r['facts']['tokens_sha256'] for r in timed + diag}),
            'n_tokens': sorted({r['facts']['n_tokens'] for r in timed + diag}),
            'diag_spec_profile': {k: sp[0][k] for k in (*DISCRETE_PROFILE_KEYS, 'prefix_checkpoint_bytes')} if sp else None,
            'diag_trace_partial_rounds': diag[0]['facts']['trace_partial_rounds'] if diag and diag[0]['facts'] else None,
            'diag_round_keeps': diag[0]['facts']['round_keeps'] if diag and diag[0]['facts'] else None}
    per_process = [{'ordinal': r['ordinal'], 'stage': r['stage'], 'arm': r['arm'], 'pair': r['pair'], 'status': r['status'], 'wall_s': r['wall_s'],
                    'started_loadavg1': r['started_loadavg'][0], 'ended_loadavg1': r['ended_loadavg'][0], 'pmset_therm_before': r['pmset_therm_before'],
                    'os_time': r['os_time'], 'n_tokens': (r['facts'] or {}).get('n_tokens'), 'tokens_sha256': (r['facts'] or {}).get('tokens_sha256'),
                    'stdout_sha256': digest(runs / raw_names(r)['stdout']), 'stderr_sha256': r['stderr_sha256'], 'result_sha256': r['result_sha256'],
                    'argv_portable': [portable(a) for a in r['argv']]} for r in results]
    summary = {'kind': 'verify', 'receipt_sha256': digest(d / 'receipt.jsonl'), 'processes': len(results),
               'raw_files_checked': 4 * len(results), 'schedule': pre['schedule'],
               'recorded_verdict': {k: verdict[k] for k in ('correctness_pass', 'correctness_failures', 'timing_valid', 'timing_invalid_reasons',
                                                             'max_loadavg_seen', 'tokens_equal_across_dense_and_b1')},
               'facts_rederived_from_raw_equal_receipt': not facts_mismatch, 'facts_mismatch': facts_mismatch,
               'verdict_keys_rederived_equal': sorted(k for k in verdict if k in recomputed and k not in verdict_mismatch and k not in ('ended_utc', 'kind')),
               'verdict_key_mismatches': verdict_mismatch, 'derived_after_the_fact_not_in_recorded_verdict': sorted(verdict_missing) + (['paired_report'] if 'paired_report' not in verdict else []),
               'per_arm': per_arm, 'paired_report': paired, 'per_process': per_process,
               'replay': {'verify': 'python3 run.py verify .   (inside an exported directory; host-only: no GPU, no model, no build)',
                          'rerun_live': 'python3 phase2/tests/prefix_commit/run.py live OUT --gpu-lease [--pairs N --k K --max-new M]   (needs the same integrated build, pack and draft; per-process argv are in per_process.argv_portable)'}}
    summary['problems'] = problems + [f'facts differ from the receipt: {facts_mismatch}'] * bool(facts_mismatch) \
        + [f'verdict keys differ from the receipt: {verdict_mismatch}'] * bool(verdict_mismatch)
    summary['pass'] = not summary['problems']
    written = d / 'summary.json'
    if written.exists():
        stored = json.loads(written.read_text())
        volatile = ('problems', 'pass', 'manifest_files_checked')
        if {k: v for k, v in stored.items() if k not in volatile} != norm({k: v for k, v in summary.items() if k not in volatile}):
            summary['problems'].append('summary.json differs from the summary re-derived from raw')
            summary['pass'] = False
    summary['manifest_files_checked'] = manifest_files
    return norm(summary)


def cmd_verify(args):
    summary = verify_live(args.dir)
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('per_process', 'per_arm', 'paired_report', 'schedule')}, sort_keys=True))
    return 0 if summary['pass'] else 3


def cmd_export(args):
    src, pre, procs, _verdict = read_live(args.live_dir)
    out = Path(args.out)
    if out.exists():
        die(f'{out} already exists')
    summary = verify_live(src)
    if not summary['pass']:
        print(json.dumps({k: summary.get(k) for k in ('pass', 'problems')}))
        return 3
    expected = {n for p in procs for n in raw_names(p).values()}
    actual = {p.name for p in (src / 'runs').iterdir()}
    if expected != actual:
        die(f'runs/ differs from the receipt: extra {sorted(actual - expected)}, missing {sorted(expected - actual)}')
    out.mkdir(parents=True)
    (out / 'runs').mkdir()
    shutil.copyfile(src / 'receipt.jsonl', out / 'receipt.jsonl')
    for name in sorted(expected):
        shutil.copyfile(src / 'runs' / name, out / 'runs' / name)
    extras = []
    ref = pre.get('reference_artifact') or {}
    if ref.get('file') and Path(ref['file']).exists() and digest(ref['file']) == ref['sha256']:
        shutil.copyfile(ref['file'], out / 'reference-artifact.json')
        extras.append('reference-artifact.json')
    build = pre['build']
    if Path(build['receipt']).exists() and digest(build['receipt']) == build['receipt_sha256']:
        shutil.copyfile(build['receipt'], out / 'build-receipt.json')
        extras.append('build-receipt.json')
    shutil.copyfile(Path(__file__).resolve(), out / 'run.py')
    exported = verify_live(out)
    def comparable(s):
        return {k: v for k, v in s.items() if k not in ('problems', 'pass')}
    if not exported['pass'] or comparable(exported) != comparable(summary):
        print(json.dumps({'pass': False, 'problems': exported['problems'], 'summary_equal_to_source': comparable(exported) == comparable(summary)}))
        return 3
    (out / 'summary.json').write_text(json.dumps(exported, indent=1, sort_keys=True) + '\n')
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file())
    (out / 'MANIFEST.sha256').write_text(''.join(f'{digest(out / rel)}  {rel}\n' for rel in files))
    final = verify_live(out)
    if not final['pass']:
        print(json.dumps({'pass': False, 'problems': final['problems']}))
        return 3
    tarball = out.with_name(out.name + '.tar.gz')
    with tarfile.open(tarball, 'w:gz') as tar:
        def scrub(info):
            info.uid = info.gid = 0
            info.uname = info.gname = ''
            info.mtime = 0
            return info
        tar.add(out, arcname=out.name, filter=scrub)
    local_home = str(Path.home())
    holders = sorted(rel for rel in files if local_home.encode() in (out / rel).read_bytes())
    print(json.dumps({'pass': True, 'dir': out.name, 'files': len(files) + 1, 'optional_files_included': extras, 'tarball_sha256': digest(tarball),
                      'files_containing_the_local_home_path': holders,
                      'processes': final['processes'], 'raw_files_checked': final['raw_files_checked'],
                      'timing_valid': final['recorded_verdict']['timing_valid']}, sort_keys=True))
    return 0



def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('build')
    p.add_argument('out')
    p = sub.add_parser('selftest')
    p.add_argument('build')
    sub.add_parser('analyze')
    p = sub.add_parser('verify', help='host-only: re-derive a finished live receipt from its raw per-process files')
    p.add_argument('dir')
    p.add_argument('--out')
    p = sub.add_parser('export', help='host-only: verify a finished live run and write a portable, hash-manifested copy plus a tarball')
    p.add_argument('live_dir')
    p.add_argument('out')

    p = sub.add_parser('regress')
    p.add_argument('build')
    p.add_argument('pack')
    p.add_argument('out')
    p.add_argument('--prompts', default=str(REPO / 'phase2/fixtures/common/prompt_tokens.json'))
    p.add_argument('--tiers', default='matrix,chain,long')
    p.add_argument('--quick', action='store_true')
    p.add_argument('--tol', type=float)
    p.add_argument('--tol-legacy', type=float)
    p.add_argument('--chain-tol', type=float)
    p.add_argument('--deadline-s', type=int, default=0)
    p.add_argument('--b1-affine', action='store_true')
    p.add_argument('--timeout', type=int, default=5400)
    p.add_argument('--delete-dump', action='store_true')
    p.add_argument('--gpu-lease', action='store_true')
    p.add_argument('--allow-busy', action='store_true')

    p = sub.add_parser('live')
    p.add_argument('out')
    p.add_argument('--build', default=str(DEFAULT_BUILD))
    p.add_argument('--build-receipt')
    p.add_argument('--repo', default=str(REPO))
    p.add_argument('--pack', default=str(DEFAULT_PACK))
    p.add_argument('--dflash2', default=str(DEFAULT_DRAFT))
    p.add_argument('--prompts', default=str(CHAT_PROMPTS))
    p.add_argument('--key', default=CHAT_KEY)
    p.add_argument('--k', type=int, default=7)
    p.add_argument('--max-new', type=int, default=32)
    p.add_argument('--pairs', type=int, default=3)
    p.add_argument('--strata', choices=('both', 'dense', 'b1'), default='both')
    p.add_argument('--timeout', type=int, default=900)
    p.add_argument('--max-load', type=float, default=2.0)
    p.add_argument('--reference', default=str(DEFAULT_REFERENCE))
    p.add_argument('--keep-metal-validation', action='store_true')
    p.add_argument('--gpu-lease', action='store_true')
    p.add_argument('--allow-busy', action='store_true')

    args = parser.parse_args()
    if args.command == 'live' and (args.pairs < 1 or args.max_new < 2 or args.k < 1):
        parser.error('pairs, k and max-new must be positive')
    return {'build': cmd_build, 'selftest': cmd_selftest, 'analyze': cmd_analyze, 'regress': cmd_regress, 'live': cmd_live,
            'verify': cmd_verify, 'export': cmd_export}[args.command](args)


if __name__ == '__main__':
    raise SystemExit(main())
