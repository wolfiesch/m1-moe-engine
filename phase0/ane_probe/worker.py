"""Build once in a fresh SSH workspace; capture every requested case in a separate process."""
import datetime as dt
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import re
import subprocess as sp
import time

SHAPES = [(2048, 2048), (2048, 512), (512, 2048)]  # input, output
TOKENS = [1, 4, 256, 512]
TIMEOUT = 120


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def text(*cmd):
    return sp.check_output(cmd, text=True).strip()


def disk_free():
    v = os.statvfs('.')
    return v.f_bavail * v.f_frsize


def scrub(s):
    return re.sub(r'/Users/[^/\s\"]+', '~', s.replace(str(Path.cwd()), '<work>').replace(str(Path.home()), '~'))


def host_state():
    thermal = sp.run(['pmset', '-g', 'therm'], capture_output=True, text=True, timeout=8, check=False)
    return dict(load_avg=os.getloadavg(), thermal_status=thermal.stdout.strip() or None,
                pressure_level=int(text('sysctl', '-n', 'kern.memorystatus_vm_pressure_level')))


def main():
    src = json.loads(Path('sources.json').read_text())
    if not all(digest(Path(f)) == h for f, h in src.items()):
        raise ValueError('source manifest mismatch')
    hw = text('sysctl', '-n', 'hw.model')
    os_ver = text('sw_vers', '-productVersion')
    if (hw, os_ver) != ('Mac16,8', '26.6.2'):
        raise ValueError(f'unexpected hardware/OS: {hw}, {os_ver}')
    if list(Path.home().glob('m4baseline.??????')):
        raise RuntimeError('baseline workspace still present; declining build')
    flags = ['clang', '-O2', '-fobjc-arc', '-fblocks', *sorted(f for f in src if f.endswith('.m'))]
    for framework in ['Foundation', 'Metal', 'IOSurface', 'Accelerate', 'MetalPerformanceShaders']:
        flags.extend(['-framework', framework])
    flags.extend(['-o', 'probe'])
    pre = host_state()
    run = dict(schema=1, started=stamp(), model=hw, chip=text('sysctl', '-n', 'machdep.cpu.brand_string'), os=os_ver,
               os_build=text('sw_vers', '-buildVersion'), memory_bytes=int(text('sysctl', '-n', 'hw.memsize')),
               compiler=text('clang', '--version').splitlines()[0], build_command=flags, build_reused=False,
               source_sha256=src, build_timeout_s=90, case_timeout_s=TIMEOUT, execution='noninteractive SSH, one process per case',
               cache='fresh executable; OS/compiler/driver caches not purged; warmed steady-state calls',
               disk_free_before=disk_free(), host_state_before=pre, cases=[])
    Path('tmp').mkdir(mode=0o700)
    os.environ['TMPDIR'] = str(Path('tmp').resolve()) + '/'
    t0 = time.monotonic()
    sp.run(flags, check=True, timeout=90)
    run.update(build_seconds=time.monotonic() - t0, binary_sha256=digest(Path('probe')), binary_mtime_ns=Path('probe').stat().st_mtime_ns)
    cases = list(itertools.product(SHAPES, TOKENS, ['baked', 'dynamic']))
    random.Random(2048).shuffle(cases)
    for (i, o), s, mode in cases:
        cmd = ['./probe', str(i), str(o), str(s), mode]
        if list(Path.home().glob('m4baseline.??????')):
            raise RuntimeError('baseline appeared during run; no more cases started')
        started, t = stamp(), time.monotonic()
        print('case', i, o, s, mode, flush=True)
        try:
            proc = sp.run(cmd, capture_output=True, text=True, errors='replace', timeout=TIMEOUT)
            row = json.loads(proc.stdout)
            if [row[k] for k in ('in_c','out_c','s','mode')] != [i,o,s,mode] or row['status'] not in ('pass','unsupported','failed'):
                raise ValueError('unexpected process result')
            if proc.returncode and row['status'] == 'pass':
                raise ValueError(f'process exit {proc.returncode} after success record')
            row['exit_code'] = proc.returncode
            if proc.stderr and row['status'] != 'pass':
                row['stderr_tail'] = scrub(proc.stderr[-1800:])
        except (ValueError, KeyError, sp.TimeoutExpired) as exc:
            row = dict(in_c=i, out_c=o, s=s, mode=mode, status='failed', error=str(exc))
            if not isinstance(exc, sp.TimeoutExpired):
                row.update(exit_code=proc.returncode, stderr_tail=scrub(proc.stderr[-1800:]), stdout_tail=scrub(proc.stdout[-1000:]))
        row.update(started=started, wall_s=time.monotonic()-t)
        run['cases'].append(row)
        run.update(last_updated=stamp(),disk_free_after_cases=disk_free())
        Path('receipt.tmp').write_text(scrub(json.dumps(run, allow_nan=False))+'\n')
        Path('receipt.tmp').replace('receipt.json')
    run['host_state_after'] = host_state()
    run['finished'] = stamp()
    Path('receipt.json').write_text(scrub(json.dumps(run, allow_nan=False))+'\n')
    print('completed',len(run['cases']),'cases',flush=True)


if __name__ == '__main__':
    main()
