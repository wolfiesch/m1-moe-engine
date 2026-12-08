"""Command line: golden capture and per-class quantisation search (`run.py --source PATH --out PATH --stage ...`)."""
from __future__ import annotations

import argparse
import json
import sys

from .quant import SEARCH_BITS, SEARCHABLE


def _csv_ints(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split(',') if x)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='run.py', description=__doc__)
    p.add_argument('--source', required=True, help='pinned local HF directory (config, tokenizer, safetensors)')
    p.add_argument('--out', required=True, help='output directory (resumable; reuse it across stages)')
    p.add_argument('--stage', choices=('prompts', 'golden', 'search', 'all'), default='all')
    p.add_argument('--classes', default=','.join(SEARCHABLE), help='comma list of resident classes to search')
    p.add_argument('--bits', type=_csv_ints, default=SEARCH_BITS, help='comma list of bit widths to search')
    p.add_argument('--kl-budget', type=float, default=None,
                   help='optional: report, per class, the lowest searched bit width whose KL is <= this value '
                        '(a per-class recommendation only; classes are never combined into a joint budget)')
    p.add_argument('--budget-metric', choices=('golden', 'isolated'), default='golden',
                   help='golden: macro KL(BF16 golden || variant); isolated: macro KL(FP32 baseline || variant)')
    p.add_argument('--rss-limit-gib', type=float, default=18.0, help='abort when process RSS exceeds this')
    p.add_argument('--threads', type=int, default=None, help='torch intra-op threads (default OMP_NUM_THREADS)')
    p.add_argument('--max-prompts', type=int, default=None, help='development: keep only the first N prompts')
    p.add_argument('--prompt-names', default='', help='development: comma list of prompt names to keep')
    p.add_argument('--search-prompts', choices=('subset', 'all'), default='subset',
                   help='prompts the search runs on (subset = the 12 flagged `search` in the lock)')
    p.add_argument('--hidden-positions', choices=('all', 'eval'), default='all',
                   help='golden per-layer hidden: every position, or only the eval positions')
    p.add_argument('--hash-tensors', action='store_true', help='record sha256 of every source tensor streamed')
    p.add_argument('--allow-unpinned-tokenizer', action='store_true',
                   help='synthetic test sources only: accept a tokenizer other than the one the prompt lock pins')
    p.add_argument('--expert-bits', type=int, default=0,
                   help='also fake-quantise the routed experts to this width in every search variant (0 = keep them '
                        'exact so each class is measured in isolation)')
    p.add_argument('--classes-per-pass', type=int, default=4,
                   help='classes streamed together per search pass (each holds one fp32 stream per bit width)')
    p.add_argument('--checkpoint-seconds', type=float, default=300.0,
                   help='minimum seconds between rolling-state checkpoints of a search pass (0 = every layer)')
    p.add_argument('--write-lock', action='store_true', help='with --stage prompts: (re)write prompts_v1.lock.json')
    return p


def parse_args(argv=None):
    a = build_parser().parse_args(argv)
    a.class_list = [c for c in a.classes.split(',') if c]
    bad = [c for c in a.class_list if c not in SEARCHABLE]
    if bad:
        raise SystemExit(f'unknown or unsearchable classes {bad}; choose from {list(SEARCHABLE)}')
    if not a.bits or any(b not in (2, 3, 4, 5, 6, 7, 8) for b in a.bits):
        raise SystemExit('--bits must be integers in 2..8')
    a.bits = tuple(sorted(set(a.bits)))
    return a


def main(argv=None, *, prompts=None) -> int:
    args = parse_args(argv)
    from .common import build_run
    if args.stage == 'prompts' and args.write_lock:
        from .prompts import LOCK_PATH, build_prompts, make_lock
        from .tokenizer import Qwen4Tokenizer
        tok = Qwen4Tokenizer(args.source)
        LOCK_PATH.write_text(json.dumps(make_lock(tok, build_prompts(tok)), indent=1) + '\n')
        print(f'wrote {LOCK_PATH}')
    run = build_run(args, prompts=prompts)
    try:
        if args.stage == 'prompts':
            from .golden import write_prompts
            write_prompts(run)
            run.log(f'prompts: {len(run.prompts)} prompts, lock verified={run.prompt_lock_verified}')
        if args.stage in ('golden', 'all'):
            from .golden import run_golden
            run_golden(run)
        if args.stage in ('search', 'all'):
            from .search import run_search
            run_search(run)
    finally:
        run.src.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
