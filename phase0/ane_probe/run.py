"""Run the microprobe after the M4 baseline releases its workspace. No weights or installs."""
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess as sp
import tarfile
import uuid

from worker import SHAPES, TOKENS, TIMEOUT, digest

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / 'probe' / 'results'
BASE = HERE.parent / 'results' / 'm4-baseline'
SSH = ['ssh', '-oBatchMode=yes', '-oConnectTimeout=15', '-oServerAliveInterval=20', '-oServerAliveCountMax=3', 'm4']
# Foreground ssh session owns its exclusive directory and cleans it on HUP as well as normal exit.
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
python3 worker.py >&2
cat receipt.json'''


def bundle():
    sources = sorted([*HERE.glob('*.m'), *HERE.glob('*.h'), HERE/'worker.py'])
    hashes = {f.name: digest(f) for f in sources}
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode='w:gz') as tar:
        for f in sources:
            tar.add(f, arcname=f.name)
        h = json.dumps(hashes).encode()
        member = tarfile.TarInfo('sources.json')
        member.size = len(h)
        tar.addfile(member, io.BytesIO(h))
    return hashes, data.getvalue()


def baseline_gate():
    summary = BASE/'summary.json'
    if (BASE/'.state').exists() or not summary.is_file():
        raise SystemExit('M4 baseline has not released its lease and published summary.json')
    cleanup = json.loads(summary.read_bytes())['cleanup']
    if cleanup['work_dir_removed'] is not True or any(cleanup[k] != 0 for k in ('leftover_m4baseline_processes','reaper_alive_after')):
        raise SystemExit('M4 baseline cleanup has not been verified')
    return digest(summary)


def main():
    base_sha = baseline_gate()
    hashes, payload = bundle()
    token = uuid.uuid4().hex
    name = 'm4ane.' + token
    cap = 180 + TIMEOUT * len(SHAPES) * len(TOKENS) * 2
    cmd = 'bash -c ' + shlex.quote(REMOTE) + ' bash ' + name
    p = sp.run([*SSH, cmd], input=payload, stdout=sp.PIPE, timeout=cap, check=False)
    # The exit trap runs before SSH returns. Verify using a fresh connection, outside the target.
    space = sp.check_output([*SSH, f'test ! -e "$HOME/{name}" && df -k /System/Volumes/Data | tail -1'], timeout=25, text=True)
    if p.returncode:
        raise SystemExit(f'M4 execution failed ({p.returncode}); SSH workspace removal verified')
    result = json.loads(p.stdout)
    if result['source_sha256'] != hashes or len(result['cases']) != 24:
        raise ValueError('remote source or matrix mismatch')
    result.update(run_id=token, baseline_summary_sha256=base_sha, source_tar_sha256=hashlib.sha256(payload).hexdigest(),
                  ssh_workspace_removed=True, disk_free_after_cleanup=int(space.split()[3])*1024, controller_timeout_s=cap)
    path = RESULTS/'m4-ane-probe.json'
    temp = RESULTS/f'.m4-ane-{token}.json'
    temp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    os.replace(temp, path)
    print(path)


if __name__ == '__main__':
    main()
