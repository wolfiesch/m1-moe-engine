"""Baked shared-expert SwiGLU ANE sidecar: fixture staging, serialized M4 session, and the in-workspace worker.

  python3 run.py --local [--out PATH] [--only 256:gate ...]   run every case on this machine (private temp workspace)
  python3 run.py --m4                                         one serialized ssh session on 'm4'; writes
                                                              phase0/probe/results/m4-baked-swiglu.json
  python3 run.py --worker [--expect-model Mac16,8]            internal: runs inside the staged workspace

The weights come from the decoded L00 fixture (phase2/fixtures/L00), are rounded to fp16 and exist only in the
private workspace (remote: $HOME/<unique>, mode 0700, removed by an exit trap with an identity check) and in
memory here.  Receipts carry hashes, never weight values.  Standard library only.
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import math
import os
import random
import re
import shlex
import shutil
import stat
import struct
import subprocess as sp
import sys
import tarfile
import tempfile
import time
import uuid
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIXTURE = REPO / 'phase2' / 'fixtures' / 'L00'
CONFIG = REPO / 'phase2' / 'fixtures' / 'common' / 'config.json'
RESULTS = REPO / 'phase0' / 'probe' / 'results'
SSH = ['ssh', '-oBatchMode=yes', '-oConnectTimeout=15', '-oServerAliveInterval=20', '-oServerAliveCountMax=3', 'm4']
CASES = [(256, 'gate'), (256, 'nogate'), (512, 'gate'), (512, 'nogate'), (256, 'coexist')]
SMAX = 512
CASE_TIMEOUT = 300
GOLDEN_TOKENS = 2
SOURCES = [('swiglu.m', HERE / 'swiglu.m'), ('ane_baked/swiglu.h', REPO / 'src' / 'ane_baked' / 'swiglu.h'),
           ('ane_baked/swiglu.m', REPO / 'src' / 'ane_baked' / 'swiglu.m'), ('run.py', HERE / 'run.py')]
FRAMEWORKS = ['Foundation', 'Metal', 'IOSurface', 'Accelerate', 'MetalPerformanceShaders']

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
tar -xzf -
python3 run.py --worker --expect-model Mac16,8 >&2
cat receipt.json'''


def sha(b):
    return hashlib.sha256(b).hexdigest()


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


# ----------------------------------------------------------------------------------------- fixture decode (controller)
def half_bits(x):
    return struct.unpack('<H', struct.pack('<e', x))[0]


def f32round(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


class Fixture:
    def __init__(self):
        self.index = json.loads((FIXTURE / 'index.json').read_bytes())
        self.payload = (FIXTURE / 'payload.bin').read_bytes()
        self.tensors = self.index['tensors']
        self.used = {}

    def raw(self, name):
        t = self.tensors[name]
        b = self.payload[t['offset']:t['offset'] + t['bytes']]
        if len(b) != t['bytes'] or sha(b) != t['sha256']:
            raise ValueError(f'fixture tensor {name} fails its recorded sha256')
        self.used[name] = t['sha256']
        return b, t

    def affine_fp16(self, base, rows, cols):
        """w = q*scale + bias in fp32 per row and 64-column group, rounded to fp16 (RNE); returns array('H')."""
        q, tq = self.raw(base + '.q')
        s, ts = self.raw(base + '.scale')
        bi, tb = self.raw(base + '.bias')
        aff = tq['affine']
        if (aff['rows'], aff['cols'], aff['bits'], aff['group']) != (rows, cols, 4, 64) or tq['shape'] != [rows, cols // 2]:
            raise ValueError(f'{base}: unexpected quant geometry {aff}')
        groups = cols // 64
        out = array('H', bytes(rows * cols * 2))
        sv = struct.unpack('<%de' % (rows * groups), s)
        bv = struct.unpack('<%de' % (rows * groups), bi)
        for r in range(rows):
            qrow = q[r * cols // 2:(r + 1) * cols // 2]
            base_off = r * cols
            for g in range(groups):
                sc, bs = sv[r * groups + g], bv[r * groups + g]
                tbl = [half_bits(f32round(f32round(k * sc) + bs)) for k in range(16)]
                chunk = qrow[g * 32:(g + 1) * 32]
                o = base_off + g * 64
                out[o:o + 64:2] = array('H', [tbl[x & 15] for x in chunk])
                out[o + 1:o + 64:2] = array('H', [tbl[x >> 4] for x in chunk])
        return out

    def activations(self, hidden):
        raw, t = self.raw('pref.embeddings')
        emb = struct.unpack('<%df' % (t['shape'][0] * hidden), raw)
        real = []
        for r in range(t['shape'][0]):
            row = emb[r * hidden:(r + 1) * hidden]
            rms = math.sqrt(sum(x * x for x in row) / hidden)
            real.append([x / rms for x in row])
        rows = []
        for tok in range(SMAX):
            if tok < len(real):
                rows.append(real[tok])
                continue
            rng = random.Random(1000 + tok)
            src, shift = real[tok % len(real)], (tok // len(real)) * 37 % hidden
            v = [src[(c + shift) % hidden] * (0.5 + rng.random()) for c in range(hidden)]
            rms = math.sqrt(sum(x * x for x in v) / hidden)
            rows.append([x / rms for x in v])
        return rows, t['shape'][0]


def fp16_bytes(vals):
    return struct.pack('<%de' % len(vals), *vals)


def golden_tokens(gate, up, down, sg, act_rows_h, hidden, inter, n):
    """Independent pure-python fp64-ish evaluation (math.sumprod/fsum) of the gated block for the first n tokens."""
    dot = getattr(math, 'sumprod', None) or (lambda a, b: math.fsum(x * y for x, y in zip(a, b)))
    wg = struct.unpack('<%de' % (inter * hidden), gate.tobytes())
    wu = struct.unpack('<%de' % (inter * hidden), up.tobytes())
    wd = struct.unpack('<%de' % (hidden * inter), down.tobytes())
    ws = struct.unpack('<%de' % hidden, sg.tobytes())
    out = []
    for t in range(n):
        x = act_rows_h[t]
        h = []
        for i in range(inter):
            g = dot(wg[i * hidden:(i + 1) * hidden], x)
            u = dot(wu[i * hidden:(i + 1) * hidden], x)
            h.append(g / (1.0 + math.exp(-g)) * u)
        gate_v = 1.0 / (1.0 + math.exp(-dot(ws, x)))
        out.extend(dot(wd[o * inter:(o + 1) * inter], h) * gate_v for o in range(hidden))
    return struct.pack('<%dd' % len(out), *out)


def stage_data():
    fx = Fixture()
    cfg = json.loads(CONFIG.read_bytes())
    tc = cfg.get('text_config', cfg)
    hidden, inter = int(tc['hidden_size']), int(tc['shared_expert_intermediate_size'])
    if tc.get('hidden_act') != 'silu':
        raise ValueError('hidden_act is not silu; this block implements silu only')
    p = 'layers.0.mlp.shared_expert.'
    gate = fx.affine_fp16(p + 'gate_proj.weight', inter, hidden)
    up = fx.affine_fp16(p + 'up_proj.weight', inter, hidden)
    down = fx.affine_fp16(p + 'down_proj.weight', hidden, inter)
    sg = fx.affine_fp16('layers.0.mlp.shared_expert_gate.weight', 1, hidden)
    rows, n_real = fx.activations(hidden)
    act_h = [struct.unpack('<%de' % hidden, fp16_bytes(r)) for r in rows[:GOLDEN_TOKENS]]
    files = {
        'meta.json': json.dumps({'hidden': hidden, 'inter': inter, 'smax': SMAX}).encode(),
        'gate.f16': gate.tobytes(), 'up.f16': up.tobytes(), 'down.f16': down.tobytes(), 'sgate.f16': sg.tobytes(),
        'act.f16': b''.join(fp16_bytes(r) for r in rows),
        'golden.f64': golden_tokens(gate, up, down, sg, act_h, hidden, inter, GOLDEN_TOKENS),
    }
    prov = dict(
        fixture_id=fx.index['fixture_id'], pack_id=fx.index['pack_id'], layer=fx.index['layer'], source=fx.index['source'],
        index_sha256=sha((FIXTURE / 'index.json').read_bytes()), payload_sha256=sha(fx.payload),
        config=dict(path='phase2/fixtures/common/config.json', hidden_size=hidden, shared_expert_intermediate_size=inter,
                    hidden_act=tc['hidden_act'], config_sha256=sha(CONFIG.read_bytes())),
        tensor_sha256=fx.used, quant_decode=fx.index['quant']['decode'] + '; rounded to fp16 (RNE) before the ANE/CPU reference/Metal baseline',
        activations=dict(source='pref.embeddings rows 0-%d (fp32 decode of the packed embedding rows), each token scaled to unit RMS as a stand-in for the '
                         'post-norm MoE input (the fixture does not hold the real MoE input); tokens %d..%d are deterministic synthetic variants '
                         '(real rows channel-rolled and per-element scaled by uniform(0.5,1.5), re-normalised to unit RMS, seeded by token index)'
                         % (n_real - 1, n_real, SMAX - 1), real_tokens=n_real, smax=SMAX),
        golden=f'pure-python math.sumprod evaluation of the gated block for tokens 0..{GOLDEN_TOKENS - 1}')
    return files, prov


# ----------------------------------------------------------------------------------------- bundle
def bundle(files):
    sources = {name: path.read_bytes() for name, path in SOURCES}
    manifest = {name: sha(b) for name, b in sources.items()}
    manifest.update({'data/' + n: sha(b) for n, b in files.items()})
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        def add(name, data, mode):
            ti = tarfile.TarInfo(name)
            ti.size, ti.mode, ti.mtime = len(data), mode, 0
            tar.addfile(ti, io.BytesIO(data))
        for name, b in sources.items():
            add(name, b, 0o600)
        for n, b in files.items():
            add('data/' + n, b, 0o600)
        add('sources.json', json.dumps(manifest).encode(), 0o600)
    return manifest, buf.getvalue()


# ----------------------------------------------------------------------------------------- worker (runs in the workspace)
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
    hw, os_ver = text('sysctl', '-n', 'hw.model'), text('sw_vers', '-productVersion')
    if expect_model and hw != expect_model:
        raise ValueError(f'unexpected hardware {hw} (expected {expect_model})')
    only = os.environ.get('BAKED_ONLY')
    cases = [c for c in CASES if not only or f'{c[0]}:{c[1]}' in only.split(',')]
    cc = ['clang', '-O2', '-fobjc-arc', '-fblocks', '-Wno-deprecated-declarations', '-I', '.', 'swiglu.m', 'ane_baked/swiglu.m']
    for f in FRAMEWORKS:
        cc += ['-framework', f]
    cc += ['-o', 'probe']
    tmp = user_tmp()
    tmp_before = set(os.listdir(tmp))
    run = dict(schema=1, kind='baked-swiglu-ane-sidecar', started=stamp(), model=hw, chip=text('sysctl', '-n', 'machdep.cpu.brand_string'), os=os_ver,
               os_build=text('sw_vers', '-buildVersion'), memory_bytes=int(text('sysctl', '-n', 'hw.memsize')),
               compiler=text('clang', '--version').splitlines()[0], python=sys.version.split()[0], build_command=cc, build_reused=False,
               source_sha256={k: v for k, v in manifest.items() if not k.startswith('data/')},
               data_sha256={k[5:]: v for k, v in manifest.items() if k.startswith('data/')},
               case_timeout_s=CASE_TIMEOUT, execution='noninteractive process, one process per case, cases in shuffled order',
               cache='fresh executable; OS/ANE compiler/driver caches not purged; steady-state calls after warmup; each case compiles its own '
                     'function once (compile_ms is that single compile, not a cold-cache claim)',
               disk_free_before=disk_free(), host_state_before=host_state(), cases=[])
    t0 = time.monotonic()
    sp.run(cc, check=True, timeout=120)
    run.update(build_seconds=time.monotonic() - t0, binary_sha256=sha(Path('probe').read_bytes()))
    cases = list(cases)
    random.Random(77).shuffle(cases)
    for s, mode in cases:
        if list(Path.home().glob('m4baseline.??????')):
            raise RuntimeError('baseline workspace appeared during the run; no more cases started')
        before = set(os.listdir(tmp))
        started, t = stamp(), time.monotonic()
        print('case', s, mode, flush=True)
        stdout = ''
        try:
            proc = sp.run(['./probe', 'data', str(s), mode], capture_output=True, text=True, errors='replace', timeout=CASE_TIMEOUT)
            stdout = proc.stdout
            row = json.loads(proc.stdout)
            if [row.get('s'), row.get('mode')] != [s, mode] or row.get('status') not in ('pass', 'unsupported', 'failed'):
                raise ValueError('unexpected process result')
            row['exit_code'] = proc.returncode
            if proc.stderr and row['status'] != 'pass':
                row['stderr_tail'] = scrub(proc.stderr[-1800:])
        except (ValueError, KeyError, sp.TimeoutExpired) as exc:
            row = dict(in_c=2048, out_c=2048, s=s, mode=mode, status='failed', error=f'{type(exc).__name__}: {exc}')
            if isinstance(exc, sp.TimeoutExpired):
                row['stderr_tail'] = scrub((exc.stderr or b'')[-1800:].decode(errors='replace') if isinstance(exc.stderr, bytes) else str(exc.stderr or '')[-1800:])
            else:
                row.update(exit_code=proc.returncode, stderr_tail=scrub(proc.stderr[-1800:]), stdout_tail=scrub(stdout[-1000:]))
        strays = stray_models(tmp, before)
        row.update(started=started, wall_s=time.monotonic() - t, stray_model_dirs_removed=remove_strays(strays))
        run['cases'].append(row)
        run.update(last_updated=stamp(), disk_free_after_cases=disk_free())
        Path('receipt.tmp').write_text(scrub(json.dumps(run, allow_nan=False)) + '\n')
        Path('receipt.tmp').replace('receipt.json')
    run['stray_model_dirs_left'] = len(stray_models(tmp, tmp_before))
    run['host_state_after'] = host_state()
    run['finished'] = stamp()
    Path('receipt.json').write_text(scrub(json.dumps(run, allow_nan=False)) + '\n')
    print('completed', len(run['cases']), 'cases', flush=True)


# ----------------------------------------------------------------------------------------- controller
def run_local(payload, only):
    work = Path(tempfile.mkdtemp(prefix='bakedsc.'))
    try:
        os.chmod(work, 0o700)
        with tarfile.open(fileobj=io.BytesIO(payload), mode='r:gz') as tar:
            tar.extractall(work, filter='data')
        env = dict(os.environ)
        if only:
            env['BAKED_ONLY'] = ','.join(only)
        p = sp.run([sys.executable, 'run.py', '--worker'], cwd=work, env=env, timeout=CASE_TIMEOUT * len(CASES) + 300, check=False)
        if p.returncode:
            raise SystemExit(f'local worker failed ({p.returncode})')
        return json.loads((work / 'receipt.json').read_text()), True
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_m4(payload):
    token = uuid.uuid4().hex
    name = 'm4bakedsc.' + token
    cap = 300 + CASE_TIMEOUT * len(CASES)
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
    ap.add_argument('--only', nargs='*', help='S:mode filters (local only), e.g. 256:gate')
    a = ap.parse_args()
    if a.worker:
        worker(a.expect_model)
        return
    files, prov = stage_data()
    manifest, payload = bundle(files)
    if a.local:
        result, _ = run_local(payload, a.only)
        out = Path(a.out or Path(tempfile.gettempdir()) / 'baked-swiglu-local.json')
    else:
        if Path(a.out or '').parent.resolve() == RESULTS and a.out:
            raise SystemExit('use the default output for the M4 run')
        result = run_m4(payload)
        out = RESULTS / 'm4-baked-swiglu.json'
    result.update(source_tar_sha256=sha(payload), fixture=prov, staged_manifest=manifest,
                  limitations=['fp16 dense Metal baseline (MPS); the production Metal path may use q4 weights and is not measured',
                               'activations derive from embedding rows, not the real MoE input; numerics are fp16-vs-fp64 on the same fp16 values',
                               'single block (L00); no per-layer or end-to-end speedup is claimed; 40 distinct functions were not compiled'])
    tmp = out.with_name(f'.{out.name}.{uuid.uuid4().hex}.tmp')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, out)
    print(out)


if __name__ == '__main__':
    main()
