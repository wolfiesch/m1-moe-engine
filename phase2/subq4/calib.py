"""Calibration text for the error-feedback fits: token windows cut from trace documents, disjoint from the eval prompts.

A trace directory holds `DOMAIN-NNNN.tok.i32` files (int32 token ids of one document). Windows are the leading
`window` tokens of a document, then the next `window`, up to `per_doc` of them; documents are taken round-robin over
the domains so no domain crowds the others out, until `max_tokens` are selected.

    python -m phase2.subq4.calib --traces DIR --prompts prompts.json --out windows.json

writes the selection (name, source file, offset, ids) and fails if any window shares a run of `NGRAM` tokens with an
eval prompt: the KL harness scores those prompts, so fitting on them would flatter every candidate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

NGRAM = 32          # a window sharing this many consecutive tokens with an eval prompt is rejected
MIN_WINDOW = 64     # a document's tail shorter than this is not worth a forward pass


def windows(traces, window: int = 1024, per_doc: int = 3, max_tokens: int = 100_000) -> list[dict]:
    """-> [{'name', 'file', 'offset', 'ids'}], round-robin over domains, deterministic."""
    by_domain: dict[str, list[Path]] = {}
    for f in sorted(Path(traces).glob('*-*.tok.i32')):
        by_domain.setdefault(f.name.split('-')[0], []).append(f)
    if not by_domain:
        raise FileNotFoundError(f'{traces}: no DOMAIN-NNNN.tok.i32 files')
    queues = {}
    for domain, files in by_domain.items():
        q = []
        for f in files:
            ids = np.fromfile(f, dtype='<i4')
            for w in range(per_doc):
                part = ids[w * window:(w + 1) * window]
                if part.size >= MIN_WINDOW:
                    q.append({'name': f"{f.name.split('.')[0]}+{w * window}", 'file': f.name, 'offset': w * window,
                              'ids': part.tolist()})
        # every document's first window before any document's second, so a domain is covered broadly first
        queues[domain] = sorted(q, key=lambda d: (d['offset'], d['file']))
    out, total = [], 0
    while any(queues.values()):
        for domain in sorted(queues):
            if queues[domain]:
                d = queues[domain].pop(0)
                if total + len(d['ids']) > max_tokens:
                    return out
                out.append(d)
                total += len(d['ids'])
    return out


def shared_run(a: list[int], b: list[int], n: int = NGRAM) -> bool:
    """True when `a` and `b` share `n` consecutive tokens."""
    if len(a) < n or len(b) < n:
        return False
    grams = {tuple(a[i:i + n]) for i in range(len(a) - n + 1)}
    return any(tuple(b[i:i + n]) in grams for i in range(len(b) - n + 1))


def overlaps(selected: list[dict], prompts: list[dict], n: int = NGRAM) -> list[tuple[str, str]]:
    """-> (window name, prompt name) for every pair sharing a run of `n` tokens."""
    return [(d['name'], p['name']) for d in selected for p in prompts if shared_run(p['ids'], d['ids'], n)]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--traces', required=True)
    p.add_argument('--prompts', required=True, help="the golden's prompts.json: the eval prompts to stay disjoint from")
    p.add_argument('--out', required=True)
    p.add_argument('--window', type=int, default=1024)
    p.add_argument('--per-doc', type=int, default=3)
    p.add_argument('--max-tokens', type=int, default=100_000)
    args = p.parse_args(argv)
    selected = windows(args.traces, args.window, args.per_doc, args.max_tokens)
    prompts = json.loads(Path(args.prompts).read_text())['prompts']
    hits = overlaps(selected, prompts)
    if hits:
        raise SystemExit(f'{len(hits)} calibration windows share {NGRAM} tokens with an eval prompt: {hits[:8]}')
    domains: dict[str, int] = {}
    for d in selected:
        domains[d['file'].split('-')[0]] = domains.get(d['file'].split('-')[0], 0) + len(d['ids'])
    Path(args.out).write_text(json.dumps({'format': 'm1-subq4-calib-v1', 'window': args.window, 'per_doc': args.per_doc,
                                          'ngram': NGRAM, 'tokens': sum(domains.values()), 'domains': domains,
                                          'prompts_checked': len(prompts), 'windows': selected}))
    print(f'{len(selected)} windows, {sum(domains.values())} tokens, by domain {domains}; '
          f'disjoint from {len(prompts)} eval prompts at {NGRAM} tokens')
    return 0


if __name__ == '__main__':
    sys.exit(main())
