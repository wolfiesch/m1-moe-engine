#!/usr/bin/env python3
"""Remove a run's temporary checkpoint on service exit, including an OOM kill."""
import argparse
import os
import re
import shutil

from stage_source import PRIVATE, T5


def cleanup(tag, dev, ino):
    if not re.fullmatch(r'phase1-run\.[A-Za-z0-9]{8}', tag) or not T5.is_mount():
        raise ValueError('refusing unexpected tag or unmounted scratch')
    if PRIVATE.resolve() != PRIVATE or PRIVATE.stat().st_uid != os.getuid():
        raise ValueError('unexpected scratch parent')
    path = PRIVATE / tag
    try:
        st = path.lstat()
    except FileNotFoundError:
        return
    if path.resolve() != path or (st.st_dev, st.st_ino, st.st_uid) != (dev, ino, os.getuid()):
        raise ValueError('refusing to remove a replaced run directory')
    shutil.rmtree(path)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag'); p.add_argument('dev', type=int); p.add_argument('ino', type=int)
    a = p.parse_args(); cleanup(a.tag, a.dev, a.ino)
