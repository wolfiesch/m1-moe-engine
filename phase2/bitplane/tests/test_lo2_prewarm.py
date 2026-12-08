"""Offline cold-cache tests: no model files or third-party dependencies required."""
from collections import Counter
from unittest import TestCase

from phase2.bitplane.lo2_prewarm import Prompt, Sidecar, compact, digest, exclusions, holdout, rank, replay, seed_summary


class ColdReplayTests(TestCase):
    def test_rank_prefix_is_selected_before_physical_order(self):
        sidecar = Sidecar(('lo/layer_00.bin', 'lo/layer_01.bin'), 16, 8, 8)
        ranked = rank(Counter({257: 8, 5: 7, 4: 7, 0: 1, 2: 0}))
        self.assertEqual(ranked, [257, 4, 5, 0])
        physical, counts = seed_summary(ranked, 3, sidecar)
        self.assertEqual(physical, [4, 5, 257])
        self.assertEqual(counts['bytes'], 24)
        self.assertEqual(counts['selected_prefix_rank_order']['forward_contiguous_extent_pairs'], 1)
        self.assertEqual(counts['actual_physical_order']['key_order_sha256'], digest(compact([4, 5, 257])))
        self.assertNotEqual(counts['selected_prefix_rank_order']['key_order_sha256'],
                            counts['actual_physical_order']['key_order_sha256'])

    def test_native_overlap_matches_full_prompt_span_not_just_template_tokens(self):
        cases = {'sky': [1, 2, 3, 4], 'capital': [0, 6, 7, 8], 'other': [6, 1, 7]}
        native = {'chat_a': {'input_ids': [6, 7]}, 'chat_b': {'input_ids': [1, 8]}}
        self.assertEqual(exclusions(cases, native, {'sky': 'semantic match'}), {
            'sky': ['semantic match'], 'capital': ['full native input token span: chat_a'],
        })

    def test_frozen_tile_replays_on_one_heavy_row_but_counts_only_its_token_as_heavy(self):
        second_layer = list(range(256, 264))
        route = list(range(8)) + second_layer + [0, 1, 2, 3, 4, 5, 6, 8] + second_layer
        prompt = Prompt('held-out', 'test', route, layers=2)
        seeded = [0, 1, 2, 3, 4, 8, *second_layer]
        result = replay(prompt, 32, seeded, 2)
        counts = result.overall.report(2, 8)
        self.assertEqual((counts['misses'], counts['heavy_rows'], counts['token_layer_steps']), (5, 1, 4))
        self.assertEqual((counts['any_heavy_token_rate'], counts['any_heavy_tile_rate']), (.5, 1.0))
        self.assertEqual((counts['heavy_tile_layers'], counts['tokens_in_heavy_tiles']), (1, 2))
        self.assertEqual((counts['exact_read_bytes'], counts['committed_midpoint_slots']), (24, 0))
        self.assertEqual([(c.misses, c.exact_reads) for c in result.by_position], [(3, 3), (2, 0)])
        self.assertEqual(result.layer_heavy, [1, 0])

    def test_light_tile_misses_do_not_fill_and_b1_demand_baseline_does(self):
        prompt = Prompt('held-out', 'test', list(range(8)) * 2, layers=1)
        seed = list(range(6))
        heavy = replay(prompt, 8, seed, 1)
        self.assertEqual((heavy.overall.misses, heavy.overall.exact_reads, heavy.overall.committed_midpoint_slots),
                         (4, 0, 4))
        baseline = replay(prompt, 8, seed, 1, demand_fill=True)
        self.assertEqual([(c.misses, c.exact_reads) for c in baseline.by_position], [(2, 2), (0, 0)])
        self.assertEqual(baseline.overall.committed_midpoint_slots, 0)

    def test_holdout_trains_on_the_other_prompt_and_resets_the_baseline(self):
        prompts = [Prompt('a', 'test', list(range(8)), 1), Prompt('b', 'test', list(range(8, 16)), 1)]
        sidecar = Sidecar(('lo/layer_00.bin',), 16, 8, 8)
        folds, scenarios = holdout(prompts, {p.name: Counter(p.keys) for p in prompts}, sidecar)
        self.assertEqual([(f['held_out'], f['training_prompts'], f['rank_sha256']) for f in folds], [
            ('a', ['b'], digest(compact(list(range(8, 16))))),
            ('b', ['a'], digest(compact(list(range(8))))),
        ])
        baseline, seeded = scenarios[:2]
        self.assertEqual((baseline['first_token']['misses'], seeded['first_token']['misses']), (16, 16))
        self.assertEqual((baseline['first_token']['tokens'], baseline['by_position'][1]['tokens']), (2, 0))
