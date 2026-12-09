"""Replay lo1 slot capacities measured by the native planner on frozen BF16 routes.

Use `python -m phase2.bitplane.air_replay --help`. This simulates demand-fill LRU;
no native asynchronous I/O, speculative decoding, or model forward is timed here.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, OrderedDict
from pathlib import Path

from .lo2_prewarm import Prompt, load_golden, rank


def misses(prompt: Prompt, slots: int, ranked: list[int]) -> int:
    # The frequency-ranked seed starts with the most popular key most recently used.
    cache = OrderedDict.fromkeys(reversed(ranked[:slots]))
    count = 0
    for key in prompt.keys:
        if key in cache:
            cache.move_to_end(key)
        else:
            count += 1
            if len(cache) == slots:
                cache.popitem(last=False)
            cache[key] = None
    return count


def replay(corpus: list[Prompt], capacities: dict[int, int]) -> list[dict]:
    counts = [Counter(p.keys) for p in corpus]
    total = Counter()
    for c in counts:
        total.update(c)
    holdouts = [rank(total - c) for c in counts]
    result = []
    for budget, slots in capacities.items():
        if not 0 < slots <= 10240:
            raise ValueError('expected a native capacity between 1 and 10240 slots')
        for seeded in (False, True):
            folds = []
            for prompt, order in zip(corpus, holdouts):
                n = len(prompt.keys)
                m = misses(prompt, slots, order if seeded else [])
                folds.append({'prompt': prompt.name, 'routes': n, 'misses': m})
            n = sum(fold['routes'] for fold in folds)
            m = sum(fold['misses'] for fold in folds)
            result.append({'budget_bytes': budget, 'native_lo1_slots': slots,
                           'seed': 'other-prompts-ranked' if seeded else 'cold',
                           'routes': n, 'hits': n - m, 'hit_fraction': (n - m) / n, 'folds': folds})
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--golden-topk', type=Path, required=True)
    ap.add_argument('--prompts', type=Path, required=True)
    ap.add_argument('--slots-12gb', type=int, required=True, help='observed native planner slots, 12.0 decimal GB')
    ap.add_argument('--slots-12p5gb', type=int, required=True, help='observed native planner slots, 12.5 decimal GB')
    args = ap.parse_args()
    corpus, _, source = load_golden(args.golden_topk, args.prompts)
    result = replay(corpus, {12_000_000_000: args.slots_12gb, 12_500_000_000: args.slots_12p5gb})
    print(json.dumps({'policy': 'per-prompt demand-fill LRU, token/layer/rank order', 'source': source,
                      'results': result}, indent=2))


if __name__ == '__main__':
    main()
