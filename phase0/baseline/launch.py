#!/usr/bin/env python3
"""Detach one driver stage on the M4: launch.py DIR STAGE. Parent returns at once; the stage runs in its
own session, its exit code lands in DIR/run/STAGE.rc. Exits only after the stage ends (wrapper pid = pgid)."""
import os
import subprocess
import sys

d, stage = sys.argv[1], sys.argv[2]
os.makedirs(f"{d}/run", exist_ok=True)
os.makedirs(f"{d}/raw", exist_ok=True)
if os.fork():
    sys.exit(0)
os.setsid()
with open(f"{d}/run/{stage}.pid", "w") as f:
    f.write(str(os.getpid()))
for p in (f"{d}/run/{stage}.rc",):
    if os.path.exists(p):
        os.unlink(p)
log = open(f"{d}/raw/stage_{stage}.log", "ab")
rc = subprocess.call(["bash", f"{d}/driver.sh", stage], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
with open(f"{d}/run/{stage}.rc", "w") as f:
    f.write(str(rc))
