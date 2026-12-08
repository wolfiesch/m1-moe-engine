"""Rank cold lo2 prewarm keys and replay leave-one-prompt-out against frozen BF16 routing (CPU only)."""
from __future__ import annotations

import argparse
import hashlib
import json
from array import array
from collections import Counter, OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Self

EXPERTS, TOP_K, HEAVY = 256, 8, 3
COLD_TOKENS = 24
ACTUAL_SLOTS, REFERENCE_SLOTS = 3135, (4096, 5263)
GOLDEN_SHA256 = '928f85860bcad723011eb5ac590943d06a55f3e9707cc34416f86b8c8525c12a'
PROMPTS_SHA256 = 'f325294622f6142b5e4f56d00ef06828a26a4c88e790bd0e47f619735f2660a9'


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def compact(value) -> bytes:
    return (json.dumps(value, separators=(',', ':')) + '\n').encode()


@dataclass
class Prompt:
    name: str
    domain: str
    keys: Sequence[int]  # [token, layer, rank], already layer * 256 + expert
    layers: int

    @property
    def tokens(self) -> int:
        return len(self.keys) // (self.layers * TOP_K)


def load_golden(directory: Path, prompts_file: Path) -> tuple[list[Prompt], dict, dict]:
    """Read the cache_replay.export_cachesim_trace ID layout, without logits or model dependencies."""
    meta, index, manifest = ((directory / n).read_bytes() for n in ('meta.json', 'index.tsv', 'manifest.json'))
    prompts = prompts_file.read_bytes()
    if digest(manifest) != GOLDEN_SHA256 or digest(prompts) != PROMPTS_SHA256:
        raise ValueError('not the frozen manifest and prompts from phase2/results/bitplane-cache-replay.json')
    if json.loads(meta) != {'n_layer': 40, 'k': TOP_K, 'n_expert': EXPERTS}:
        raise ValueError('unexpected golden routing dimensions')
    source = json.loads(prompts)['prompts']
    rows = [(p['name'], p['domain'], str(len(p['ids']))) for p in source]
    if [tuple(line.split('\t')) for line in index.decode().splitlines()] != rows:
        raise ValueError('trace index does not match frozen prompt membership/order/lengths')
    layers = 40
    corpus, hashes = [], {}
    for name, domain, n in rows:
        filename = f'{name}.topk.u8'
        data = (directory / filename).read_bytes()
        if len(data) != int(n) * layers * TOP_K:
            raise ValueError(f'{filename}: byte count does not match frozen route shape')
        keys = array('H')
        for off in range(0, len(data), TOP_K):
            row = data[off:off + TOP_K]
            if len(set(row)) != TOP_K:
                raise ValueError(f'{filename}: duplicate expert in route row {off // TOP_K}')
            base = (off // TOP_K % layers) * EXPERTS
            keys.extend(base + expert for expert in row)
        corpus.append(Prompt(name, domain, keys, layers))
        hashes[filename] = digest(data)
    return corpus, {p['name']: p['ids'] for p in source}, {
        'routing': 'frozen golden BF16 router_topk; teacher-forced context + response',
        'golden_manifest_sha256': digest(manifest), 'golden_prompts_sha256': digest(prompts),
        'meta_sha256': digest(meta), 'index_sha256': digest(index), 'topk_u8_sha256': hashes,
    }


def exclusions(golden_ids: dict, native: dict, semantic: dict[str, str]) -> dict[str, list[str]]:
    """Find exact contiguous matches (including prompt prefixes) and retain reviewed semantic exclusions."""
    if not semantic.keys() <= golden_ids.keys():
        raise ValueError('semantic exclusion names must be frozen golden prompt names')
    reasons = {name: [reason] for name, reason in semantic.items()}
    for native_name, p in native.items():
        ids = p['input_ids']
        if not ids or any(type(token) is not int or token < 0 for token in ids):
            raise ValueError(f'{native_name}: expected nonempty native input_ids')
        for name, golden in golden_ids.items():
            if name == native_name:
                reasons.setdefault(name, []).append(f'identical prompt name: {native_name}')
            if any(golden[i:i + len(ids)] == ids for i in range(len(golden) - len(ids) + 1) if golden[i] == ids[0]):
                reasons.setdefault(name, []).append(f'full native input token span: {native_name}')
    return reasons


def rank(counts: Counter[int]) -> list[int]:
    return sorted((key for key, count in counts.items() if count > 0), key=lambda key: (-counts[key], key))


@dataclass
class Sidecar:
    lo_files: tuple[str, ...]
    first: int
    stride: int
    blob_bytes: int

    def order_key(self, key: int) -> tuple[int, int]:
        layer, expert = divmod(key, EXPERTS)
        return layer, self.first + expert * self.stride

    def physical(self, selected: Sequence[int]) -> list[int]:
        # q4bp_expert and prewarm_lo2: target-layer file, then actual offset within that file.
        return sorted(selected, key=self.order_key)

    def order_stats(self, order: Sequence[int]) -> dict:
        switches = contiguous = 0
        for a, b in pairwise(map(self.order_key, order)):
            switches += a[0] != b[0]
            contiguous += a[0] == b[0] and a[1] + self.blob_bytes == b[1]
        return {
            'key_order_sha256': digest(compact(order)),
            'file_switches': switches,
            'forward_contiguous_extent_pairs': contiguous,
        }


def load_sidecar(path: Path, layers: int) -> tuple[Sidecar, dict]:
    raw = path.read_bytes()
    m = json.loads(raw)
    expected = {'first': 16384, 'stride': 786432, 'blob_bytes': 786432, 'file_bytes': 201342976}
    if (m['format'], m['format_version'], m['complete'], m['scope'], m['geometry']['experts'], m['geometry']['lo']) != (
        'm1moe-bitplanes', 1, True, 'all_layers', EXPERTS, expected
    ):
        raise ValueError('expected the dense native real-model lo2 split geometry from phase1/pack/SPLIT.md')
    files = []
    target = [row for row in m['layers'] if not row['mtp']]
    if len(target) != layers:
        raise ValueError('sidecar target-layer count does not match routing')
    for l, row in enumerate(target):
        name = f'lo/layer_{l:02d}.bin'
        if (row['layer'], row['slot'], row['lo_file'], row['experts_present'], row['expert_ids']) != (
            l, l, name, EXPERTS, list(range(EXPERTS))
        ) or m['files'][name]['bytes'] != expected['file_bytes'] or m['files'][name]['kind'] != 'lo':
            raise ValueError(f'sidecar target layer {l} does not have native dense lo2 extents')
        files.append(name)
    return Sidecar(tuple(files), expected['first'], expected['stride'], expected['blob_bytes']), {
        'split_manifest_sha256': digest(raw), 'split_id': m['split_id'], 'base_pack_manifest_sha256': m['base']['manifest_sha256'],
        'target_layer_files': files, 'lo_geometry': expected, 'prewarm_order': 'target layer ascending, then offset ascending',
    }


@dataclass
class Counts:
    tokens: int = 0
    misses: int = 0
    heavy_rows: int = 0
    any_heavy_tokens: int = 0
    tiles: int = 0
    heavy_tile_layers: int = 0
    any_heavy_tiles: int = 0
    tokens_in_heavy_tiles: int = 0
    committed_midpoint_slots: int = 0
    exact_reads: int = 0

    def add_tile(self, misses: list[int], heavy_rows: list[int], reads: list[int], heavy_tile_layers: int,
                 *, demand_fill: bool) -> None:
        n = len(misses)
        if not n:
            return
        self.tokens += n
        self.tiles += 1
        self.misses += sum(misses)
        self.heavy_rows += sum(heavy_rows)
        self.any_heavy_tokens += sum(bool(v) for v in heavy_rows)
        self.heavy_tile_layers += heavy_tile_layers
        self.any_heavy_tiles += bool(heavy_tile_layers)
        if heavy_tile_layers:
            self.tokens_in_heavy_tiles += n
        elif not demand_fill:
            self.committed_midpoint_slots += sum(misses)
        self.exact_reads += sum(reads)

    def __iadd__(self, other: Counts) -> Self:
        for key in vars(self):
            setattr(self, key, getattr(self, key) + getattr(other, key))
        return self

    def report(self, layers: int, blob_bytes: int) -> dict:
        def rate(numerator: int, denominator: int) -> float:
            return numerator / denominator if denominator else 0.0

        steps, tile_steps = self.tokens * layers, self.tiles * layers
        return {
            **vars(self), 'route_slots': steps * TOP_K, 'token_layer_steps': steps, 'tile_layer_steps': tile_steps,
            'miss_slot_rate': rate(self.misses, steps * TOP_K), 'heavy_token_layer_rate': rate(self.heavy_rows, steps),
            'any_heavy_token_rate': rate(self.any_heavy_tokens, self.tokens),
            'heavy_tile_layer_rate': rate(self.heavy_tile_layers, tile_steps),
            'any_heavy_tile_rate': rate(self.any_heavy_tiles, self.tiles),
            'token_exposure_to_heavy_tiles_rate': rate(self.tokens_in_heavy_tiles, self.tokens),
            'exact_read_bytes': self.exact_reads * blob_bytes,
        }


@dataclass
class Replay:
    overall: Counts
    first_24: Counts
    by_position: list[Counts]
    layer_misses: list[int]
    layer_heavy: list[int]
    layer_heavy_tiles: list[int]


def replay(prompt: Prompt, cap: int, physical_seed: Sequence[int], width: int, *, demand_fill: bool = False) -> Replay:
    """Freeze membership for each physical tile; any >=3/8 row triggers exact recovery of the whole tile."""
    if cap < width * TOP_K or len(physical_seed) > cap or not 1 <= width <= 8 or (demand_fill and width != 1):
        raise ValueError('invalid tile width, seed or capacity for exact tile recovery')
    cache = OrderedDict.fromkeys(physical_seed)
    layers = prompt.layers
    total, first_24 = Counts(), Counts()
    positions = [Counts() for _ in range(min(COLD_TOKENS, prompt.tokens))]
    layer_misses, layer_heavy, layer_heavy_tiles = ([0] * layers for _ in range(3))
    token_stride = layers * TOP_K

    for start in range(0, prompt.tokens, width):
        n = min(width, prompt.tokens - start)
        misses, heavy_rows, reads = [0] * n, [0] * n, [0] * n
        heavy_tile_layers = 0
        for l in range(layers):
            heavy_layer = False
            for t in range(n):
                off = (start + t) * token_stride + l * TOP_K
                missing = 0
                for key in prompt.keys[off:off + TOP_K]:
                    if key in cache:
                        cache.move_to_end(key)
                    else:
                        missing += 1
                        if demand_fill:
                            if len(cache) == cap:
                                cache.popitem(last=False)
                            cache[key] = None
                misses[t] += missing
                layer_misses[l] += missing
                if missing >= HEAVY:
                    heavy_rows[t] += 1
                    layer_heavy[l] += 1
                    heavy_layer = True
            layer_heavy_tiles[l] += heavy_layer
            heavy_tile_layers += heavy_layer

        if demand_fill:
            reads = misses
        elif heavy_tile_layers:
            for l in range(layers):
                # freeze_exact acquires the first occurrence once per layer. Already acquired keys
                # are pinned and, since the unique set fits, cannot become the oldest live entry.
                acquired = set()
                for t in range(n):
                    off = (start + t) * token_stride + l * TOP_K
                    for key in prompt.keys[off:off + TOP_K]:
                        if key in acquired:
                            continue
                        acquired.add(key)
                        if key in cache:
                            cache.move_to_end(key)
                        else:
                            reads[t] += 1
                            if len(cache) == cap:
                                cache.popitem(last=False)
                            cache[key] = None

        total.add_tile(misses, heavy_rows, reads, heavy_tile_layers, demand_fill=demand_fill)
        prefix = min(n, COLD_TOKENS - start)
        if prefix > 0:
            first_24.add_tile(misses[:prefix], heavy_rows[:prefix], reads[:prefix], heavy_tile_layers, demand_fill=demand_fill)
            for t in range(prefix):
                positions[start + t].add_tile(misses[t:t + 1], heavy_rows[t:t + 1], reads[t:t + 1], heavy_tile_layers,
                                              demand_fill=demand_fill)
    return Replay(total, first_24, positions, layer_misses, layer_heavy, layer_heavy_tiles)


def seed_summary(ranked: list[int], cap: int, sidecar: Sidecar) -> tuple[list[int], dict]:
    selected = ranked[:cap]
    physical = sidecar.physical(selected)
    return physical, {
        'selected_slots': len(selected), 'bytes': len(selected) * sidecar.blob_bytes,
        'selected_prefix_rank_order': sidecar.order_stats(selected),
        'actual_physical_order': sidecar.order_stats(physical),
    }


def holdout(corpus: list[Prompt], counts: dict[str, Counter], sidecar: Sidecar) -> tuple[list[dict], list[dict]]:
    total_counts = Counter()
    for counts_by_prompt in counts.values():
        total_counts.update(counts_by_prompt)
    total_accesses = total_counts.total()
    folds = []
    for prompt in corpus:
        training = [p.name for p in corpus if p.name != prompt.name]
        ranked = rank(total_counts - counts[prompt.name])
        folds.append((prompt, ranked, {
            'held_out': prompt.name, 'held_out_tokens': prompt.tokens, 'training_prompts': training,
            'training_route_slots': total_accesses - len(prompt.keys),
            'ranked_keys': len(ranked), 'rank_sha256': digest(compact(ranked)),
        }))

    layers = corpus[0].layers
    blob_bytes = sidecar.blob_bytes
    scenarios = []
    for cap in (ACTUAL_SLOTS, *REFERENCE_SLOTS):
        selections = {p.name: seed_summary(ranked, cap, sidecar) for p, ranked, _ in folds}
        for policy, width, demand in [('demand-fill-lru', 1, True), ('heavy-exact', 1, False), ('heavy-exact', 8, False)]:
            for seeded in (False, True):
                overall, first_24 = Counts(), Counts()
                positions = [Counts() for _ in range(COLD_TOKENS)]
                by_layer = [[0] * layers for _ in range(3)]
                per_prompt = []
                seed_bytes = 0
                for prompt, _, _ in folds:
                    physical, seed = selections[prompt.name] if seeded else ((), {'bytes': 0, 'selected_slots': 0})
                    seed_bytes += seed['bytes']
                    result = replay(prompt, cap, physical, width, demand_fill=demand)
                    overall += result.overall
                    first_24 += result.first_24
                    for t, count in enumerate(result.by_position):
                        positions[t] += count
                    for aggregate, individual in zip(by_layer, (result.layer_misses, result.layer_heavy, result.layer_heavy_tiles)):
                        for l, value in enumerate(individual):
                            aggregate[l] += value
                    per_prompt.append({
                        'held_out': prompt.name, 'seed': seed, 'overall': result.overall.report(layers, blob_bytes),
                        'first_token': result.by_position[0].report(layers, blob_bytes),
                        'first_24_tokens': result.first_24.report(layers, blob_bytes),
                        'first_24_miss_slots_by_position': [c.misses for c in result.by_position],
                    })
                scenarios.append({
                    'slots': cap, 'capacity_scope': 'admitted native slot count' if cap == ACTUAL_SLOTS else 'offline reference only',
                    'policy': policy, 'tile_width': width, 'seeded': seeded, 'seed_bytes_across_cold_folds': seed_bytes,
                    'seed_plus_exact_read_bytes_overall': seed_bytes + overall.exact_reads * blob_bytes,
                    'seed_plus_exact_read_bytes_first_24': seed_bytes + first_24.exact_reads * blob_bytes,
                    'overall': overall.report(layers, blob_bytes), 'first_token': positions[0].report(layers, blob_bytes),
                    'first_24_tokens': first_24.report(layers, blob_bytes),
                    'by_position': [{'token': t, **c.report(layers, blob_bytes)} for t, c in enumerate(positions)],
                    'overall_per_layer': [
                        {'layer': l, 'miss_slots': miss, 'heavy_rows': heavy, 'heavy_tiles': tiles,
                         'token_layer_steps': overall.tokens, 'tile_layer_steps': overall.tiles}
                        for l, (miss, heavy, tiles) in enumerate(zip(*by_layer))
                    ],
                    'per_prompt': per_prompt,
                })
    return [descriptor for _, _, descriptor in folds], scenarios


def write_receipt(path: Path, data: bytes) -> None:
    """Only create new output or reuse an exactly matching receipt (including the sealed seed)."""
    try:
        with path.open('xb') as f:
            f.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for opt in ('golden-topk', 'golden-prompts', 'native-prompts', 'split-manifest', 'seed-out', 'report-out'):
        ap.add_argument(f'--{opt}', type=Path, required=True)
    ap.add_argument('--exclude', action='append', default=[], metavar='GOLDEN_NAME=REASON',
                    help='semantic overlap or native holdout even when tokenization differs; repeatable')
    args = ap.parse_args()
    semantic = {}
    for argument in args.exclude:
        name, sep, reason = argument.partition('=')
        if not sep or not reason.strip() or name in semantic:
            ap.error('--exclude requires one reason per distinct golden name')
        semantic[name] = reason
    corpus, golden_ids, provenance = load_golden(args.golden_topk, args.golden_prompts)
    sidecar, sidecar_identity = load_sidecar(args.split_manifest, corpus[0].layers)
    native_raw = args.native_prompts.read_bytes()
    native = json.loads(native_raw)
    excluded = exclusions(golden_ids, native, semantic)
    training = [p for p in corpus if p.name not in excluded]
    if not training:
        ap.error('all training prompts have been excluded from the native seed')
    counts = {p.name: Counter(p.keys) for p in corpus}
    native_counts = Counter()
    for p in training:
        native_counts.update(counts[p.name])
    ranked = rank(native_counts)
    seed = compact(ranked)
    write_receipt(args.seed_out, seed)
    folds, scenarios = holdout(corpus, counts, sidecar)
    report = {
        'format': 'm1-lo2-cold-holdout-v1', 'source': {**provenance, 'replay_module_sha256': digest(Path(__file__).read_bytes())},
        'sidecar': sidecar_identity,
        'native_seed': {
            'filename': args.seed_out.name, 'sha256': digest(seed), 'ranked_keys': len(ranked),
            'native_prompt_file_sha256': digest(native_raw), 'native_prompts': list(native),
            'excluded_golden_prompts_and_reasons': excluded, 'training_prompts': [p.name for p in training],
            'training_tokens': sum(p.tokens for p in training), 'training_route_slots': native_counts.total(),
            'selections': {cap: seed_summary(ranked, cap, sidecar)[1] for cap in (ACTUAL_SLOTS, *REFERENCE_SLOTS)},
        },
        'protocol': {
            'initial_state': 'independent empty slab per prompt; seeded variants read once in sidecar order before t0',
            'rank': 'descending observed route frequency over training prompts, ascending key on ties; take capacity prefix first',
            'keys': 'layer * 256 + expert; demand accesses keep original router rank order',
            'tile_partition': 'fixed contiguous B1 or B8 within each teacher-forced trace, final tile may be short',
            'heavy': '>=3 of 8 routed experts missing at a token-layer row; a tile-layer is heavy if any row there is heavy; '
                     'a tile is heavy if any tile-layer is heavy; a token is heavy if any of its own layer rows is heavy',
            'heavy_exact': 'frozen tile membership; touch ready routes in layer/token/rank order; any heavy tile replays '
                           'all layers exactly; resolve each distinct layer key in first-occurrence token/rank order; '
                           'no fills in light tiles; exact recovery uses the same fixed routes',
            'matched_baseline': 'same fold, capacity, tiling, and cache policy with an empty seed',
            'demand_fill_lru': 'token/layer/rank exact demand fill on every miss, matching the original per_prompt reference',
            'windows': 't0 is the first context token, not the first generated token; t0..23 are context-start positions. '
                       'Tile and tile-layer denominators include the physical tile intersecting the token slice; '
                       'exact reads are attributed to the first requesting token of the recovery layer.',
            'limitations': 'No timed I/O, causal prefetch/readiness, Q4 route drift, speculation, OS page cache, or model runs. '
                           'B8 is a fixed-tiling counterfactual, not an observed native schedule. Seed bytes are '
                           'one full lo2 blob per selected key, not filesystem device bytes.',
        },
        'folds': folds, 'scenarios': scenarios,
    }
    write_receipt(args.report_out, (json.dumps(report, indent=1) + '\n').encode())


if __name__ == '__main__':
    main()
