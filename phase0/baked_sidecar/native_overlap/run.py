"""Native Metal MoE block vs split (GPU routed experts || ANE shared expert) on the real L00 packed fixture.

  python3 run.py --local [--out PATH] [--cases 256 512 ...] [--iters N] [--warmup N]   this machine, private temp workspace
  python3 run.py --m4                                                               one serialized ssh session on 'm4'
  python3 run.py --worker [--expect-model Mac16,8]                                  internal: runs inside the staged workspace

Staged data (only what the case needs): the L00 MoE tensors layers.0.mlp.* and the routed-expert planes of every
expert the fixture carries (its routed union plus supplemental experts), copied byte for byte from phase2/fixtures/L00 with each tensor's sha256
checked, plus the independent packed oracle tensors moe.* from phase2/oracle/results/L00.  The metallib is built
here (the controller) and shipped; the probe executable is compiled in the workspace.  Standard library only.
Remote workspace: $HOME/<unique>, mode 0700, removed by an exit trap with an identity check.
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import stat
import subprocess as sp
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FIXTURE = REPO / 'phase2' / 'fixtures' / 'L00'
ORACLE = REPO / 'phase2' / 'oracle' / 'results' / 'L00'
RESULTS = REPO / 'phase0' / 'probe' / 'results'
SSH = ['ssh', '-oBatchMode=yes', '-oConnectTimeout=15', '-oServerAliveInterval=20', '-oServerAliveCountMax=3', 'm4']
DEFAULT_CASES = [256, 512, 512, 256]          # ABBA across process boundaries; one fresh process (and ANE compile) per entry
ITERS, WARMUP = 90, 12
CASE_TIMEOUT = 420
PAIR_DOWN, PAIR_GATE_UP = 0, 0                # must equal the moe.h defaults the repo currently ships
ORACLE_TENSORS = ['moe.in', 'moe.out', 'moe.routed.out', 'moe.shared.out', 'moe.shared_gate.out']
# remote-relative path -> repository path; the include chain overlap.h -> ../kernels/moe.h -> ../../include needs this tree.
SOURCES = {
    'src/kernels/moe.h': REPO / 'src/kernels/moe.h',
    'src/kernels/moe.m': REPO / 'src/kernels/moe.m',
    'src/kernels/moe.metal': REPO / 'src/kernels/moe.metal',
    'src/ane_baked/overlap.h': REPO / 'src/ane_baked/overlap.h',
    'src/ane_baked/overlap.m': REPO / 'src/ane_baked/overlap.m',
    'src/ane_baked/overlap.metal': REPO / 'src/ane_baked/overlap.metal',
    'src/ane_baked/swiglu.h': REPO / 'src/ane_baked/swiglu.h',
    'src/ane_baked/swiglu.m': REPO / 'src/ane_baked/swiglu.m',
    'include/q4_contract.h': REPO / 'include/q4_contract.h',
    'phase0/baked_sidecar/native_overlap/overlap_probe.m': HERE / 'overlap_probe.m',
    'run.py': HERE / 'run.py',
}
FRAMEWORKS = ['Foundation', 'Metal', 'IOSurface', 'Accelerate', 'MetalPerformanceShaders', 'CoreFoundation']

REMOTE = r'''set -euo pipefail
umask 077
cd "$HOME"
for b in m4baseline.??????; do [ ! -d "$b" ] || { echo 'M4 baseline still owns its workspace' >&2; exit 75; }; done
d="$HOME/$1"; mkdir -m 700 "$d"; cd "$d"; identity=$(stat -f '%d:%i' .)
clean() {
  cd "$HOME"
  if [ -d "$d" ] && [ ! -L "$d" ] && [ "$(stat -f '%d:%i' "$d")" = "$identity" ]; then rm -rf -- "$d"; fi
}
trap clean EXIT
trap 'exit 130' HUP INT TERM
tar -xf -
python3 run.py --worker --expect-model Mac16,8 >&2
cat receipt.json'''


def sha(b):
    return hashlib.sha256(b).hexdigest()


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


# ----------------------------------------------------------------------------------------- controller: staging
def stage_data():
    fx = json.loads((FIXTURE / 'index.json').read_bytes())
    ox = json.loads((ORACLE / 'index.json').read_bytes())
    fpay = (FIXTURE / 'payload.bin').read_bytes()
    opay = (ORACLE / 'payload.bin').read_bytes()
    if sha(fpay) != fx['payload']['sha256'] or sha(opay) != ox['payload']['sha256']:
        raise SystemExit('fixture or oracle payload does not match its recorded sha256')
    names = [n for n in fx['tensors'] if n.startswith('layers.0.mlp.') or n.startswith('layers.0.experts.')]
    union = sorted({int(n.split('.')[3]) for n in names if n.startswith('layers.0.experts.')})
    chunks, tensors, cursor = [], {}, 0

    def put(name, raw, expect_sha, role):
        nonlocal cursor
        if sha(raw) != expect_sha:
            raise SystemExit(f'{name} fails its recorded sha256')
        pad = (-cursor) % 256
        chunks.append(bytes(pad))
        cursor += pad
        tensors[name] = dict(offset=cursor, bytes=len(raw), sha256=expect_sha, role=role)
        chunks.append(raw)
        cursor += len(raw)

    for n in names:
        t = fx['tensors'][n]
        put(n, fpay[t['offset']:t['offset'] + t['bytes']], t['sha256'], 'fixture')
    for n in ORACLE_TENSORS:
        t = ox['tensors'][n]
        put(n, opay[t['offset']:t['offset'] + t['bytes']], t['sha256'], 'oracle')
    payload = b''.join(chunks)
    manifest = dict(format='native-overlap-stage/1', payload_bytes=len(payload), payload_sha256=sha(payload),
                    source_fixture_payload_sha256=fx['payload']['sha256'], source_oracle_payload_sha256=ox['payload']['sha256'],
                    experts=union, tensors=tensors)
    prov = dict(fixture=str(FIXTURE.relative_to(REPO)), fixture_id=fx.get('fixture_id'), pack_id=fx.get('pack_id'),
                oracle=str(ORACLE.relative_to(REPO)), staged_tensors=len(tensors), staged_payload_bytes=len(payload),
                experts_staged=len(union), oracle_tensors=ORACLE_TENSORS)
    return {'data/manifest.json': json.dumps(manifest, sort_keys=True).encode(), 'data/payload.bin': payload}, prov


def build_metallib(workdir):
    """moe.metal + overlap.metal -> one metallib, compiled here with the macros moe.m's geometry assumes."""
    flags = ['-std=metal3.2', '-O3', '-fno-fast-math', f'-DM1MOE_MOE_PAIR_DOWN={PAIR_DOWN}', f'-DM1MOE_MOE_PAIR_GATE_UP={PAIR_GATE_UP}']
    airs = []
    for src in ('src/kernels/moe.metal', 'src/ane_baked/overlap.metal'):
        air = workdir / (Path(src).stem + '.air')
        sp.run(['xcrun', '-sdk', 'macosx', 'metal', *flags, '-c', str(REPO / src), '-o', str(air)], check=True, timeout=240)
        airs.append(air)
    lib = workdir / 'ovl.metallib'
    sp.run(['xcrun', '-sdk', 'macosx', 'metallib', *map(str, airs), '-o', str(lib)], check=True, timeout=120)
    return lib.read_bytes(), flags


def bundle(files, config):
    sources = {name: path.read_bytes() for name, path in SOURCES.items()}
    manifest = {name: sha(b) for name, b in sources.items()}
    manifest.update({n: sha(b) for n, b in files.items()})
    cfg = json.dumps(config, sort_keys=True).encode()
    manifest['config.json'] = sha(cfg)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:') as tar:
        def add(name, data):
            ti = tarfile.TarInfo(name)
            ti.size, ti.mode, ti.mtime = len(data), 0o600, 0
            tar.addfile(ti, io.BytesIO(data))
        for name, b in sources.items():
            add(name, b)
        for n, b in files.items():
            add(n, b)
        add('config.json', cfg)
        add('sources.json', json.dumps(manifest, sort_keys=True).encode())
    return manifest, buf.getvalue()


# ----------------------------------------------------------------------------------------- worker (inside the workspace)
def text(*cmd):
    return sp.check_output(cmd, text=True).strip()


def scrub(s):
    return re.sub(r'/Users/[^/\s"]+', '~', s.replace(str(Path.cwd()), '<work>').replace(str(Path.home()), '~'))


def disk_free():
    v = os.statvfs('.')
    return v.f_bavail * v.f_frsize


def host_state():
    thermal = sp.run(['pmset', '-g', 'therm'], capture_output=True, text=True, timeout=8, check=False)
    top = sp.run('ps -Ao pcpu=,comm= -r | head -6', shell=True, capture_output=True, text=True, timeout=8, check=False)
    return dict(load_avg=os.getloadavg(), thermal_status=thermal.stdout.strip() or None,
                pressure_level=int(text('sysctl', '-n', 'kern.memorystatus_vm_pressure_level')),
                top_cpu_processes=scrub(top.stdout.strip()))


def user_tmp():
    return text('getconf', 'DARWIN_USER_TEMP_DIR')


def stray_models(tmpdir, before):
    found = []
    for n in os.listdir(tmpdir):
        if n in before:
            continue
        p = os.path.join(tmpdir, n)
        try:
            st = os.lstat(p)
        except OSError:
            continue
        if stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and re.fullmatch(r'[0-9A-Fa-f_]{16,}', n) \
                and os.path.isfile(os.path.join(p, 'model.mil')):
            found.append((p, (st.st_dev, st.st_ino)))
    return found


def remove_strays(found):
    n = 0
    for p, ident in found:
        st = os.lstat(p)
        if stat.S_ISDIR(st.st_mode) and (st.st_dev, st.st_ino) == ident:
            shutil.rmtree(p)
            n += 1
    return n


def worker(expect_model):
    manifest = json.loads(Path('sources.json').read_text())
    for name, h in manifest.items():
        if sha(Path(name).read_bytes()) != h:
            raise ValueError(f'workspace file {name} does not match the staged manifest')
    config = json.loads(Path('config.json').read_text())
    hw, os_ver = text('sysctl', '-n', 'hw.model'), text('sw_vers', '-productVersion')
    if expect_model and hw != expect_model:
        raise ValueError(f'unexpected hardware {hw} (expected {expect_model})')
    cc = ['clang', '-std=gnu11', '-O2', '-fobjc-arc', '-fblocks', '-Wno-deprecated-declarations',
          f'-DM1MOE_MOE_PAIR_DOWN={config["pair_down"]}', f'-DM1MOE_MOE_PAIR_GATE_UP={config["pair_gate_up"]}',
          'src/kernels/moe.m', 'src/ane_baked/swiglu.m', 'src/ane_baked/overlap.m',
          'phase0/baked_sidecar/native_overlap/overlap_probe.m']
    for f in FRAMEWORKS:
        cc += ['-framework', f]
    cc += ['-o', 'probe']
    tmp = user_tmp()
    tmp_before = set(os.listdir(tmp))
    run = dict(schema=1, kind='native-overlap-vs-split', started=stamp(), model=hw,
               chip=text('sysctl', '-n', 'machdep.cpu.brand_string'), os=os_ver, os_build=text('sw_vers', '-buildVersion'),
               memory_bytes=int(text('sysctl', '-n', 'hw.memsize')), compiler=text('clang', '--version').splitlines()[0],
               python=sys.version.split()[0], build_command=cc, config=config,
               source_sha256={k: v for k, v in manifest.items() if not k.startswith('data/')},
               data_sha256={k[5:]: v for k, v in manifest.items() if k.startswith('data/')},
               case_timeout_s=CASE_TIMEOUT,
               execution='noninteractive process per case; every case compiles its own ANE function once',
               cache='fresh executable; OS/ANE compiler/driver caches not purged',
               disk_free_before=disk_free(), host_state_before=host_state(), cases=[])
    t0 = time.monotonic()
    sp.run(cc, check=True, timeout=240)
    run.update(build_seconds=time.monotonic() - t0, binary_sha256=sha(Path('probe').read_bytes()))
    for index, s in enumerate(config['cases']):
        if list(Path.home().glob('m4baseline.??????')):
            raise RuntimeError('baseline workspace appeared during the run; no more cases started')
        before = set(os.listdir(tmp))
        started, t = stamp(), time.monotonic()
        print('case', index, s, flush=True)
        stdout, proc = '', None
        try:
            proc = sp.run(['./probe', 'data/ovl.metallib', 'data', str(s), str(config['iters']), str(config['warmup'])],
                          capture_output=True, text=True, errors='replace', timeout=CASE_TIMEOUT)
            stdout = proc.stdout
            row = json.loads(proc.stdout)
            if row.get('s') != s or row.get('status') not in ('pass', 'unsupported', 'failed'):
                raise ValueError('unexpected process result')
            row['exit_code'] = proc.returncode
            if proc.stderr and row['status'] != 'pass':
                row['stderr_tail'] = scrub(proc.stderr[-1800:])
        except (ValueError, KeyError, sp.TimeoutExpired) as exc:
            row = dict(s=s, status='failed', error=f'{type(exc).__name__}: {exc}')
            if isinstance(exc, sp.TimeoutExpired):
                err = exc.stderr
                row['stderr_tail'] = scrub((err.decode(errors='replace') if isinstance(err, bytes) else str(err or ''))[-1800:])
            elif proc is not None:
                row.update(exit_code=proc.returncode, stderr_tail=scrub(proc.stderr[-1800:]), stdout_tail=scrub(stdout[-1000:]))
        strays = stray_models(tmp, before)
        row.update(index=index, started=started, wall_s=time.monotonic() - t, stray_model_dirs_removed=remove_strays(strays),
                   host_state_after_case=host_state())
        run['cases'].append(row)
        run.update(last_updated=stamp(), disk_free_after_cases=disk_free())
        Path('receipt.tmp').write_text(scrub(json.dumps(run, allow_nan=False)) + '\n')
        Path('receipt.tmp').replace('receipt.json')
    run['stray_model_dirs_left'] = len(stray_models(tmp, tmp_before))
    run['host_state_after'] = host_state()
    run['finished'] = stamp()
    Path('receipt.json').write_text(scrub(json.dumps(run, allow_nan=False)) + '\n')
    print('completed', len(run['cases']), 'cases', flush=True)


# ----------------------------------------------------------------------------------------- controller: execution
def run_local(payload, ncases):
    work = Path(tempfile.mkdtemp(prefix='novl.'))
    try:
        os.chmod(work, 0o700)
        with tarfile.open(fileobj=io.BytesIO(payload), mode='r:') as tar:
            tar.extractall(work, filter='data')
        p = sp.run([sys.executable, 'run.py', '--worker'], cwd=work, timeout=CASE_TIMEOUT * ncases + 600, check=False)
        if p.returncode:
            raise SystemExit(f'local worker failed ({p.returncode})')
        return json.loads((work / 'receipt.json').read_text())
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_m4(payload, ncases):
    token = uuid.uuid4().hex
    name = 'm4novl.' + token
    cap = 600 + CASE_TIMEOUT * ncases
    cmd = 'bash -c ' + shlex.quote(REMOTE) + ' bash ' + name
    p = sp.run([*SSH, cmd], input=payload, stdout=sp.PIPE, timeout=cap, check=False)
    # The exit trap has run before ssh returns; verify from a fresh connection, outside the target.
    space = sp.check_output([*SSH, f'test ! -e "$HOME/{name}" && df -k /System/Volumes/Data | tail -1'], timeout=25, text=True)
    if p.returncode:
        raise SystemExit(f'M4 execution failed ({p.returncode}); ssh workspace removal verified')
    result = json.loads(p.stdout)
    result.update(run_id=token, ssh_workspace_removed=True, disk_free_after_cleanup=int(space.split()[3]) * 1024, controller_timeout_s=cap)
    return result


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--worker', action='store_true')
    g.add_argument('--local', action='store_true')
    g.add_argument('--m4', action='store_true')
    ap.add_argument('--expect-model', default='')
    ap.add_argument('--out')
    ap.add_argument('--cases', nargs='*', type=int, help='S values, one process each, in the given order')
    ap.add_argument('--iters', type=int, default=ITERS)
    ap.add_argument('--warmup', type=int, default=WARMUP)
    a = ap.parse_args()
    if a.worker:
        worker(a.expect_model)
        return
    cases = a.cases or DEFAULT_CASES
    if a.m4 and (set(cases) - {256, 512} or a.iters != ITERS or a.warmup != WARMUP or a.cases):
        raise SystemExit('the M4 run is fixed: S 256/512 only, default iterations')
    files, prov = stage_data()
    scratch = Path(tempfile.mkdtemp(prefix='novlbuild.'))
    try:
        lib, metal_flags = build_metallib(scratch)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    files['data/ovl.metallib'] = lib
    config = dict(cases=cases, iters=a.iters, warmup=a.warmup, pair_down=PAIR_DOWN, pair_gate_up=PAIR_GATE_UP, metal_flags=metal_flags)
    manifest, payload = bundle(files, config)
    git = sp.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False).stdout.strip()
    if a.local:
        result = run_local(payload, len(cases))
        out = Path(a.out or Path(tempfile.gettempdir()) / 'native-overlap-local.json')
    else:
        result = run_m4(payload, len(cases))
        out = RESULTS / 'm4-native-overlap.json'
    result.update(source_tar_sha256=sha(payload), staged=prov, staged_manifest=manifest, repo_head=git,
                  limitations=['L00 block only; no per-layer or end-to-end speedup is claimed',
                               'S>8 inputs tile the 8 real oracle rows: real activations, but only 8 distinct rows (expert reuse is higher than real prefill)',
                               'the native and split kernels are the repository MoE kernels (token-parallel grid); the ANE shared path is fp16',
                               'wall time includes command-buffer encoding and synchronisation; one L00 block per iteration'])
    tmp = out.with_name(f'.{out.name}.{uuid.uuid4().hex}.tmp')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, out)
    print(out)


if __name__ == '__main__':
    main()
