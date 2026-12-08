#!/usr/bin/env python3
"""Supervise one private Phase 1 run. Persist output on root; remove only this run's T5 inputs."""
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

from cleanup import cleanup
from stage_source import GIB, PRIVATE, T5


def main(run):
    scratch = PRIVATE / run.name
    if (run.parent != Path.home() / 'm1moe' or run.resolve() != run or not re.fullmatch(r'phase1-run\.[A-Za-z0-9]{8}', run.name)
            or not T5.is_mount() or scratch.resolve() != scratch or not scratch.is_dir()
            or PRIVATE.stat().st_uid != os.getuid() or not os.access(PRIVATE, os.W_OK)
            or run.stat().st_uid != os.getuid() or scratch.stat().st_uid != os.getuid()
            or any(p.name != 'source' for p in scratch.iterdir())):
        raise RuntimeError('expected a private T5 run and matching local output directory')
    if '/m1moe.slice/' not in Path('/proc/self/cgroup').read_text():
        raise RuntimeError('expected m1moe.slice')
    identity = (scratch.stat().st_dev, scratch.stat().st_ino)
    state = {'status': 'starting', 'run': run.name, 'min_free_bytes': {}, 'stages': [], 'started_unix': time.time()}
    def save():
        tmp = run / '.status.tmp'; tmp.write_text(json.dumps(state, indent=2) + '\n'); tmp.replace(run / 'status.json')
    def guard():
        for vol, floor in [(Path('/'), 50), (T5, 30)]:
            free = shutil.disk_usage(vol).free
            state['min_free_bytes'][str(vol)] = min(state['min_free_bytes'].get(str(vol), free), free)
            if free <= (floor + 2) * GIB:
                raise RuntimeError(f'{vol}: stopping at {free} bytes to protect {floor} GiB floor')
    def interrupted(signum, _frame):
        raise InterruptedError(f'signal {signum}')
    signal.signal(signal.SIGTERM, interrupted); signal.signal(signal.SIGINT, interrupted)
    def execute(name, argv):
        state['status'] = name; guard(); save()
        with (run / f'{name}.log').open('xb') as log:
            child = subprocess.Popen(argv, cwd=run, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while child.poll() is None:
                    guard(); time.sleep(1)
                if child.returncode:
                    raise RuntimeError(f'{name}: exit {child.returncode}; see {name}.log')
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try: child.wait(10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL); child.wait()
        state['stages'].append(name); save()
    try:
        source = scratch / 'source'
        execute('stage_source', [sys.executable, str(run / 'stage_source.py'), str(source)])
        shutil.copyfile(source / '.source.json', run / 'source.json')
        state['status'] = 'waiting_for_verified_program'; save()
        deadline = time.monotonic() + 6 * 3600
        while not (run / 'armed').is_file():
            guard()
            if time.monotonic() > deadline:
                raise TimeoutError('no verified consumer within six hours')
            time.sleep(2)
        execute('phase1', ['bash', str(run / 'execute.sh'), str(source), str(run)])
        state['status'] = 'complete'
    except BaseException as exc:
        state.update(status='failed', error=str(exc)); raise
    finally:
        cleanup(run.name, *identity)
        state.update(scratch_removed=not scratch.exists(), ended_unix=time.time()); save()


if __name__ == '__main__':
    main(Path(sys.argv[1]))
