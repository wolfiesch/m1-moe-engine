"""Unit tests for tools/expert_trace: policy_sim.py (simulator), xtrace_reader.py and the C writer.

Run: python3 -m unittest discover -s tools/expert_trace/tests   (numpy required; the C round trip needs cc + zlib).
Every expected number marked "by hand" was worked out on paper, not produced by the code under test.
"""
import contextlib
import gzip
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(TOOLS))
sys.path.insert(0, TOOLS)
import policy_sim as ps  # noqa: E402
import xtrace_reader as xr  # noqa: E402

K, E, L = 4, 64, 6   # synthetic engine geometry: router_k, experts per layer, layers
A, B, C, D = 0, 1, 2, 3


def opt(seq, cap, bypass=False):
    return list(ps.opt_core(seq, ps.next_use(np.array(seq)), cap, bypass))


def brute_force_opt(seq, cap, bypass):
    """Minimum misses over every eviction schedule, by DP over cache contents."""
    states = {frozenset(): 0}
    for key in seq:
        nxt = {}

        def relax(state, cost):
            if nxt.get(state, 1 << 30) > cost:
                nxt[state] = cost
        for state, cost in states.items():
            if key in state:
                relax(state, cost)
                continue
            if len(state) < cap:
                relax(state | {key}, cost + 1)
            else:
                for v in state:
                    relax((state - {v}) | {key}, cost + 1)
            if bypass:
                relax(state, cost + 1)
        states = nxt
    return min(states.values())


class Hand(unittest.TestCase):
    def test_lru_miss_sequence_by_hand(self):
        # a b c a d b, 3 slots: a b c fill; a hits (order b c a); d evicts b; b evicts c.
        seq = [A, B, C, A, D, B]
        miss, victims, dead = ps.lru_core(seq, 3, want_victims=True)
        self.assertEqual(list(miss), [1, 1, 1, 0, 1, 1])
        self.assertEqual(victims, [-1, -1, -1, -1, B, C])
        # by hand: a reused; first b evicted unused; c evicted unused; d and the second b still resident, unused
        # at the end of the run: 4 fills that never saw a second use.
        self.assertEqual(dead, 4)

    def test_opt_by_hand(self):
        seq = [A, B, C, A, D, B]
        self.assertEqual(opt(seq, 3), [1, 1, 1, 0, 1, 0])   # at d evict a or c (never used again); b stays for its hit
        self.assertEqual(sum(ps.lru_core(seq, 3)[0]), 5)

    def test_opt_bypass_by_hand(self):
        self.assertEqual(sum(opt([A, B, A], 1, bypass=False)), 3)   # b must displace a
        self.assertEqual(sum(opt([A, B, A], 1, bypass=True)), 2)    # b is computed and dropped; a stays

    def test_pinning_by_hand(self):
        seq = [A, B, C, A, B]
        self.assertEqual(sum(ps.lru_core(seq, 2)[0]), 5)
        miss, _, _ = ps.lru_core(seq, 2, pinned=frozenset([A]))   # a preloaded: b c b share the one LRU slot
        self.assertEqual(list(miss), [0, 1, 1, 0, 1])
        with self.assertRaises(ValueError):
            ps.lru_core(seq, 1, pinned=frozenset([A]))

    def test_lru2_resists_a_scan_that_lru_does_not(self):
        seq = [A, B, A, C, D, A]   # cap 2
        self.assertEqual(list(ps.lru_core(seq, 2)[0]), [1, 1, 0, 1, 1, 1])
        # LRU-2: c evicts b (never seen twice), d evicts c, so a, referenced twice, is still resident at the end
        self.assertEqual(list(ps.lru2_core(seq, 2, 4)), [1, 1, 0, 1, 1, 0])

    def test_lfu_keeps_the_frequent_key(self):
        seq = [A, A, B, C, B]   # cap 2: c evicts b (count 1) not a (count 2); b then evicts c
        self.assertEqual(list(ps.lfu_aging_core(seq, 2, 3, 1000)), [1, 0, 1, 1, 1])
        self.assertEqual(list(ps.lru_core(seq, 2)[0]), [1, 0, 1, 1, 0])

    def test_lfu_aging_forgets_a_stale_hot_key(self):
        # a is hot early and then dead. Without aging it squats on a slot forever and b/c thrash through the other one.
        seq = [A, A, A, A, B, C, B, C, B, C]   # cap 2
        self.assertEqual(list(ps.lfu_aging_core(seq, 2, 3, 10**9)), [1, 0, 0, 0, 1, 1, 1, 1, 1, 1])
        # period 2: a's count 4 -> 1 (at i=2) -> 2 -> 3 -> 1 (i=4); c at i=5 evicts a (tie on count, older); b c then hit
        self.assertEqual(list(ps.lfu_aging_core(seq, 2, 3, 2)), [1, 0, 0, 0, 1, 1, 0, 0, 0, 0])

    def test_arc_on_a_scan_and_a_loop(self):
        self.assertEqual(sum(ps.arc_core(list(range(50)), 10)), 50)
        self.assertEqual(sum(ps.arc_core([A, B, C, D] * 10, 4)), 4)

    def test_dead_fill_count_with_reuse(self):
        miss, _, dead = ps.lru_core([A, A, B], 2)
        self.assertEqual((list(miss), dead), ([1, 0, 1], 1))   # a reused, b loaded and never used again


class Properties(unittest.TestCase):
    def test_opt_matches_brute_force(self):
        rng = random.Random(7)
        for _ in range(80):
            n, universe, cap = rng.randint(1, 11), rng.randint(1, 5), rng.randint(1, 3)
            seq = [rng.randrange(universe) for _ in range(n)]
            self.assertEqual(sum(opt(seq, cap, False)), brute_force_opt(seq, cap, False), (seq, cap))
            self.assertEqual(sum(opt(seq, cap, True)), brute_force_opt(seq, cap, True), (seq, cap))

    def test_every_policy_is_bounded_below_by_opt_and_the_floor(self):
        rng = random.Random(11)
        U = 20
        for _ in range(30):
            seq = [min(int(rng.expovariate(0.3)), U - 1) for _ in range(300)]
            cap = rng.randint(1, 8)
            floor = len(set(seq))
            ob, on = sum(opt(seq, cap, True)), sum(opt(seq, cap, False))
            self.assertLessEqual(floor, ob)
            self.assertLessEqual(ob, on)
            for name, m in (("lru", sum(ps.lru_core(seq, cap)[0])), ("lfu", sum(ps.lfu_aging_core(seq, cap, U, cap))),
                            ("lru2", sum(ps.lru2_core(seq, cap, U))), ("arc", sum(ps.arc_core(seq, cap)))):
                self.assertLessEqual(on, m, (name, cap, seq))

    def test_partition_sizes(self):
        np.testing.assert_array_equal(ps.partition_sizes([1, 1, 2], 8, 100), [2, 2, 4])
        sizes = ps.partition_sizes([1, 1, 10], 40, 16)       # by hand: layer 3 caps at 16, the other two split 24
        np.testing.assert_array_equal(sizes, [12, 12, 16])
        np.testing.assert_array_equal(ps.partition_sizes([0, 5], 20, 12), [0, 12])
        np.testing.assert_array_equal(ps.partition_sizes([0, 0, 0], 6, 12), [2, 2, 2])
        rng = random.Random(3)
        for _ in range(60):
            d = [rng.randint(1, 50) for _ in range(rng.randint(1, 9))]
            total = rng.randint(0, 120)
            s = ps.partition_sizes(d, total, 12)
            self.assertLessEqual(int(s.max()), 12)
            self.assertEqual(int(s.sum()), min(total, 12 * len(d)), (d, total))

    def test_budget_to_slots_matches_engine_samples(self):
        want = {"plain": {8: 3381, 10: 4595, 12: 5808, 16: 8235},    # low_slot_capacity in the W1 sample JSONs
                "spec": {8: 3232, 10: 4446, 12: 5659, 16: 8086}}
        for arm, table in want.items():
            for gib, slots in table.items():
                self.assertEqual(ps.slots_for(arm, gib * ps.GIB), slots, (arm, gib))
        self.assertEqual(ps.slots_for("plain", 4 * ps.GIB), 954)
        self.assertEqual(ps.slots_for("plain", 6 * ps.GIB), 2167)
        self.assertEqual(ps.slots_for("spec", 4 * ps.GIB), 805)
        self.assertEqual(ps.slots_for("spec", 6 * ps.GIB), 2019)
        self.assertEqual(ps.slots_for("plain", 1 * ps.GIB), 0)


class WithTempDir(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="xtrace_test_")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def path(self, name):
        return os.path.join(self.dir, name)

    def stream_from_keys(self, keys, universe=8, turn_lengths=None):
        """One request per tile (router_k 1). turn_lengths splits keys into turns of those lengths (prompt = 1 token)."""
        w = xr.TraceWriter(self.path("keys.xtrace.gz"), {"router_k": 1, "experts_per_layer": universe, "layers": 1,
                                                         "arm": "plain", "slots": 4})
        lengths = turn_lengths or [len(keys)]
        assert sum(lengths) == len(keys)
        i = 0
        for turn, ln in enumerate(lengths):
            w.turn(turn, 1)
            for cursor in range(ln):
                w.tile(False, cursor, 1)
                w.layer(0, [keys[i]], [xr.MISS])
                i += 1
        w.close()
        return ps.Stream(xr.read_trace(self.path("keys.xtrace.gz")))


class Drivers(WithTempDir):
    def test_infinite_capacity_collapses_every_policy_to_the_floor(self):
        S = self.stream_from_keys([3, 1, 3, 2, 1, 5])
        floor, _ = ps.run_policy(S, "floor", 0, {})
        self.assertEqual(floor.tolist(), [True, True, False, True, False, True])   # by hand: first touches
        for name in ("lru", "lfu_aging", "lru2", "arc", "opt", "opt_bypass"):
            m, _ = ps.run_policy(S, name, 10, {})
            np.testing.assert_array_equal(m, floor, err_msg=name)

    def test_drivers_agree_with_the_cores(self):
        seq = [A, B, C, A, D, B]
        S = self.stream_from_keys(seq)
        lru, extra = ps.run_policy(S, "lru", 3, {})
        self.assertEqual(lru.astype(int).tolist(), [1, 1, 1, 0, 1, 1])
        self.assertEqual(extra["dead_fills"], 4)
        o, _ = ps.run_policy(S, "opt", 3, {})
        self.assertEqual(int(o.sum()), 4)


# ---------------------------------------------------------------------------------------------------------------
# Synthetic engine: an LRU slab run exactly as the engine does, recorded through the Python writer.
# ---------------------------------------------------------------------------------------------------------------
def synth_trace(path, slots, *, spec=False, prompts=(0, 1, 2, 0), decode=12, seed=5, header_slots=None, tamper=False):
    """Same prompt id => identical prefill routing. Returns the engine-side ground truth."""
    header = {"format": "M1XTRC01", "arm": "spec" if spec else "plain", "k": 4 if spec else 0, "layers": L,
              "experts_per_layer": E, "router_k": K, "slots": header_slots or slots, "whole_expert_lru": True}
    w = xr.TraceWriter(path, header)
    od = OrderedDict()
    rng_decode = np.random.default_rng(seed)
    weights = {}
    P = 14
    exp = {"fills": 0, "hits": 0, "rejected_fills": 0, "accepted": 0, "fills_by_turn": [], "hits_by_turn": [],
           "evictions": 0, "verify_tiles": 0}
    tile_limit = 5 if spec else 4

    def route(rng, layer):
        if layer not in weights:
            base = np.random.default_rng(layer).permutation(E).astype(float) + 1
            weights[layer] = 1.0 / base ** 1.1
            weights[layer] /= weights[layer].sum()
        return rng.choice(E, K, replace=False, p=weights[layer])

    def run_tile(rng, verify, cursor, n, keep=None):
        w.tile(verify, cursor, n)
        for layer in range(L):
            ids = np.concatenate([route(rng, layer) for _ in range(n)])
            flags, victims, seen = [], [], set()
            for i, e in enumerate(ids.tolist()):
                key = layer * E + e
                if key in seen:
                    flags.append(xr.DUP)
                    continue
                seen.add(key)
                if key in od:
                    od.move_to_end(key)
                    flags.append(xr.HIT)
                    exp["hits"] += 1
                    continue
                exp["fills"] += 1
                if keep is not None and i // K >= keep:
                    exp["rejected_fills"] += 1
                f = xr.MISS
                if len(od) >= slots:
                    v, _ = od.popitem(last=False)
                    f |= 8
                    victims.append((v // E, v % E))
                    exp["evictions"] += 1
                od[key] = None
                flags.append(f)
            if tamper:   # claim every miss was a hit
                flags = [xr.HIT if (f & 7) == xr.MISS else (f & 7) for f in flags]
                victims = []
            w.layer(layer, ids, flags, victims)

    for turn, prompt in enumerate(prompts):
        w.turn(turn, P)
        fills0, hits0 = exp["fills"], exp["hits"]
        prng = np.random.default_rng(1000 + prompt)
        cursor = 0
        while cursor < P:
            n = min(tile_limit, P - cursor)
            run_tile(prng, False, cursor, n)
            cursor += n
        emitted = 0
        while emitted < decode:
            if spec:
                keep = int(rng_decode.integers(1, 4))
                run_tile(rng_decode, True, cursor, 3, keep=keep)
                w.resolve(3, keep)
                cursor += keep
                emitted += keep
                exp["accepted"] += keep
                exp["verify_tiles"] += 1
            else:
                run_tile(rng_decode, False, cursor, 1)
                cursor += 1
                emitted += 1
        exp["fills_by_turn"].append(exp["fills"] - fills0)
        exp["hits_by_turn"].append(exp["hits"] - hits0)
    w.close()
    return exp


def run_json_for(exp, slots):
    return {"runs": [{"turn": i, "stats": {"n_tokens": 13},
                      "target_profile": {"exact_demand_fills": f, "exact_ready_hits": h, "exact_promoted": 0}}
                     for i, (f, h) in enumerate(zip(exp["fills_by_turn"], exp["hits_by_turn"]))],
            "target_startup": {"low_slot_capacity": slots}}


class Reader(WithTempDir):
    def test_round_trip_and_decode_mask(self):
        p = self.path("a.xtrace.gz")
        exp = synth_trace(p, 40)
        t = xr.read_trace(p)
        self.assertFalse(t.truncated)
        self.assertEqual(t.anomalies, {"tile_before_turn": 0, "layer_before_tile": 0, "unmatched_resolve": 0,
                                       "victim_count_mismatch": 0})
        self.assertEqual(list(t.turn_id), [0, 1, 2, 3])
        acc = t.access
        self.assertEqual(int((acc == xr.MISS).sum()), exp["fills"])
        self.assertEqual(int((acc == xr.HIT).sum()), exp["hits"])
        self.assertEqual(int(t.evicted.sum()), exp["evictions"])
        self.assertEqual(int((acc == xr.DUP).sum()), int(t.dup.sum()))
        mask = t.decode_tile_mask()
        self.assertTrue(np.all(mask == (t.tile_cursor >= 14)))
        self.assertEqual(int(mask.sum()), 4 * 12)         # plain: one decode tile per generated token
        self.assertEqual(int((~mask).sum()), 4 * 4)       # 14 prompt tokens in tiles of 4: 4 tiles per turn

    def test_dup_pos_and_victim_columns(self):
        p = self.path("b.xtrace.gz")
        w = xr.TraceWriter(p, {"router_k": 2, "experts_per_layer": 16, "layers": 2})
        w.turn(0, 4)
        w.tile(False, 0, 2)
        w.layer(1, [3, 4, 3, 5], [xr.MISS | 8, xr.HIT, xr.DUP, xr.MISS], [(0, 9)])
        w.close()
        t = xr.read_trace(p)
        self.assertEqual(list(t.key), [19, 20, 19, 21])
        self.assertEqual(list(t.dup), [False, False, True, False])
        self.assertEqual(list(t.victim), [9, -1, -1, -1])
        self.assertEqual(list(t.pos), [0, 0, 1, 1])

    def test_resolve_spreads_keep_over_grouped_tiles(self):
        p = self.path("c.xtrace.gz")
        w = xr.TraceWriter(p, {"router_k": 1, "experts_per_layer": 8, "layers": 1})
        w.turn(0, 2)
        for n, cursor in ((3, 2), (2, 5)):
            w.tile(True, cursor, n)
            w.layer(0, list(range(n)), [xr.HIT] * n)
        w.resolve(5, 4)          # 5 pending tokens over two tiles, 4 accepted: 3 + 1
        w.tile(True, 7, 1)
        w.layer(0, [0], [xr.HIT])
        w.resolve(1, 0)
        w.close()
        t = xr.read_trace(p)
        self.assertEqual(list(t.tile_keep), [3, 1, 0])
        self.assertEqual(t.anomalies["unmatched_resolve"], 0)

    def test_truncated_stream_keeps_finished_turns(self):
        p = self.path("d.xtrace.gz")
        w = xr.TraceWriter(p, {"router_k": 1, "experts_per_layer": 8, "layers": 1})
        sizes = []
        for turn in range(3):
            w.turn(turn, 1)               # flushes: a killed run is readable up to here
            sizes.append(os.path.getsize(p))
            w.tile(False, 0, 1)
            w.layer(0, [turn], [xr.MISS])
        w.close()
        cut = self.path("cut.xtrace.gz")
        with open(p, "rb") as f, open(cut, "wb") as g:
            g.write(f.read()[:sizes[2]])
        t = xr.read_trace(cut)
        self.assertTrue(t.truncated)
        self.assertEqual(list(t.turn_id), [0, 1, 2])
        self.assertEqual(list(t.key), [0, 1])

    def test_rejects_foreign_files(self):
        p = self.path("junk.gz")
        with gzip.open(p, "wb") as f:
            f.write(b"not a trace at all")
        with self.assertRaises(ValueError):
            xr.read_trace(p)


class Calibration(WithTempDir):
    def test_lru_replay_reproduces_the_engine(self):
        p = self.path("cal.xtrace.gz")
        exp = synth_trace(p, 50)
        t = xr.read_trace(p)
        cal = ps.calibrate(t, ps.Stream(t), run_json_for(exp, 50), 0.005)
        self.assertTrue(cal["pass_"], cal)
        self.assertEqual(cal["recorded_fills"], exp["fills"])
        self.assertEqual(cal["sim_fills"], exp["fills"])
        self.assertEqual(cal["key_disagreements"], 0)
        self.assertEqual(cal["victim_disagreements"], 0)
        self.assertEqual(cal["victim_compared"], exp["evictions"])
        self.assertEqual(cal["json_worst_rel_diff"], 0.0)
        self.assertEqual([cal["by_turn"][i]["sim_fills"] for i in range(4)], exp["fills_by_turn"])

    def test_gate_fails_when_the_engine_was_not_lru_at_the_stated_capacity(self):
        p = self.path("neg.xtrace.gz")
        synth_trace(p, 50, header_slots=90)   # engine ran 50 slots; header claims 90 -> replay must disagree
        t = xr.read_trace(p)
        cal = ps.calibrate(t, ps.Stream(t), None, 0.005)
        self.assertFalse(cal["pass_"])
        self.assertGreater(cal["key_disagreements"], 0)
        self.assertIn("first_disagreement", cal)

    def test_gate_fails_on_tampered_flags(self):
        p = self.path("tam.xtrace.gz")
        synth_trace(p, 50, tamper=True)
        t = xr.read_trace(p)
        self.assertFalse(ps.calibrate(t, ps.Stream(t), None, 0.005)["pass_"])

    def test_gate_is_not_applicable_when_the_trace_was_recorded_with_prefetch(self):
        p = self.path("pf.xtrace.gz")
        exp = synth_trace(p, 50)
        t = xr.read_trace(p)
        t.header["whole_prefetch"] = "off"
        self.assertTrue(ps.calibrate(t, ps.Stream(t), run_json_for(exp, 50), 0.005)["pass_"])
        t.header["whole_prefetch"] = "lookahead"   # an LRU-exact stream, but the header says the engine was not plain LRU
        cal = ps.calibrate(t, ps.Stream(t), run_json_for(exp, 50), 0.005)
        self.assertFalse(cal["pass_"])
        self.assertEqual(cal["prefetch_active"], "lookahead")

    def test_gate_is_not_applicable_when_the_trace_was_recorded_with_pressure_adaptation(self):
        p = self.path("pa.xtrace.gz")
        exp = synth_trace(p, 50)
        t = xr.read_trace(p)
        t.header["pressure_adapt"] = False
        self.assertTrue(ps.calibrate(t, ps.Stream(t), run_json_for(exp, 50), 0.005)["pass_"])
        t.header["pressure_adapt"] = True
        cal = ps.calibrate(t, ps.Stream(t), run_json_for(exp, 50), 0.005)
        self.assertFalse(cal["pass_"])
        self.assertTrue(cal["pressure_adapt"])

    def test_gate_checks_the_json_counters_and_slot_capacity(self):
        p = self.path("j.xtrace.gz")
        exp = synth_trace(p, 50)
        t = xr.read_trace(p)
        S = ps.Stream(t)
        rj = run_json_for(exp, 50)
        self.assertTrue(ps.calibrate(t, S, rj, 0.005)["pass_"])
        rj["runs"][1]["target_profile"]["exact_demand_fills"] *= 2
        bad = ps.calibrate(t, S, rj, 0.005)
        self.assertFalse(bad["pass_"])
        self.assertGreater(bad["json_worst_rel_diff"], 0.4)
        rj = run_json_for(exp, 51)
        bad = ps.calibrate(t, S, rj, 0.005)
        self.assertFalse(bad["pass_"])
        self.assertTrue(bad["json_slots_mismatch"])

    def test_truncated_trace_cannot_pass(self):
        p = self.path("full.xtrace.gz")
        synth_trace(p, 50)
        cut = self.path("cut.xtrace.gz")
        with open(p, "rb") as f, open(cut, "wb") as g:
            g.write(f.read()[:-40])
        t = xr.read_trace(cut)
        self.assertTrue(t.truncated)
        self.assertFalse(ps.calibrate(t, ps.Stream(t), None, 0.005)["pass_"])


class HeldOut(WithTempDir):
    def test_same_prompt_turns_are_not_training_data(self):
        p = self.path("h.xtrace.gz")
        synth_trace(p, 50)
        S = ps.Stream(xr.read_trace(p))
        self.assertEqual(S.signatures[0], S.signatures[3])      # turn 3 repeats turn 0's prompt
        self.assertNotEqual(S.signatures[0], S.signatures[1])
        self.assertEqual(S.training_turns(0), [1, 2])
        self.assertEqual(S.training_turns(3), [1, 2])
        self.assertEqual(S.training_turns(1), [0, 2, 3])

    def test_pinned_hotness_never_comes_from_the_evaluated_prompt(self):
        # Turns: 0 = A A A..., 1 = B B B..., 2 repeats turn 0's prompt. Capacity 8, pin5 -> 3 pinned, 5 LRU slots.
        a_keys, b_keys = [0, 1, 2, 3], [10, 11, 12, 13]
        keys = a_keys * 6 + b_keys * 6 + a_keys * 6
        S = self.stream_from_keys(keys, universe=64, turn_lengths=[24, 24, 24])
        self.assertEqual(S.signatures[0], S.signatures[2])
        miss, extra = ps.run_policy(S, "pin5", 8, {})
        by_turn = {t: int(miss[S.bounds[t][0]:S.bounds[t][1]].sum()) for t in S.turns}
        # Turn 0 trains on turn 1 only (turn 2 is the same prompt): pinned {10,11,12}, so a's four keys cost 4 misses.
        # An oracle that peeked at turn 2 would pin a's keys and pay 1. Turn 1 trains on 0 and 2 (pins 0,1,2): 4 misses.
        # Turn 2: a's keys are still resident from turn 0 and 13 only displaced nothing: 0 misses.
        self.assertEqual(by_turn, {0: 4, 1: 4, 2: 0})
        self.assertTrue(extra["held_out"])
        self.assertEqual(extra["preload_fills_once"], 3)

    def test_turn_without_training_data_falls_back_to_lru(self):
        S = self.stream_from_keys([A, B, C, A], universe=8, turn_lengths=[4])
        m, extra = ps.run_policy(S, "pin1", 3, {})
        self.assertEqual(extra["untrained_turns"], [0])
        self.assertEqual(m.astype(int).tolist(), [1, 1, 1, 0])

    def test_pin_and_partition_smoke_on_an_engine_shaped_trace(self):
        p = self.path("pp.xtrace.gz")
        synth_trace(p, 50)
        S = ps.Stream(xr.read_trace(p))
        for name in ("pin1", "pin5", "partition"):
            m, extra = ps.run_policy(S, name, 50, {})
            self.assertEqual(len(m), S.n)
            self.assertTrue(extra["held_out"])
            self.assertGreater(int(m.sum()), 0)
        extra = ps.run_policy(S, "pin5", 50, {})[1]
        self.assertLessEqual(extra["preload_fills_once"], 19)      # round(5% of 384 keys)
        for turn, sizes in ps.run_policy(S, "partition", 50, {})[1]["layer_slots"].items():
            self.assertEqual(sum(sizes), 50, turn)
            self.assertEqual(len(sizes), L)


class Spec(WithTempDir):
    def test_accepted_tokens_and_rejected_fills(self):
        p = self.path("spec.xtrace.gz")
        exp = synth_trace(p, 60, spec=True)
        r = ps.evaluate(p, [], ("lru", "opt", "floor"), 1, 0.005, None, extra_slots=[60])
        self.assertEqual(r["accepted_tokens"], exp["accepted"])
        self.assertEqual(r["verify_tiles"], exp["verify_tiles"])
        lru = r["results"]["lru"][60]
        self.assertEqual(lru["fills"], exp["fills"])
        self.assertEqual(lru["fills_rejected"], exp["rejected_fills"])
        self.assertGreater(exp["rejected_fills"], 0)
        self.assertLess(lru["fills_decode"], lru["fills"])      # prefill fills are separated from decode fills
        self.assertTrue(r["calibration"]["pass_"])
        self.assertLessEqual(r["results"]["opt"][60]["fills"], lru["fills"])
        md = ps.render_markdown([r], 0.005)
        self.assertIn("Speculative accounting", md)
        self.assertIn("PASS", md)


class EndToEnd(WithTempDir):
    def test_cli_writes_json_and_markdown(self):
        p = self.path("run.xtrace.gz")
        exp = synth_trace(p, 50)
        with open(self.path("run.json"), "w") as f:
            json.dump(run_json_for(exp, 50), f)
        out_json, out_md = self.path("o.json"), self.path("o.md")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = ps.main([p, "--slots", "30,50,120", "--budgets", "", "--jobs", "1", "--out-json", out_json,
                          "--out-md", out_md, "--require-calibration"])
        self.assertEqual(rc, 0)
        with open(out_json) as f:
            res = json.load(f)[0]
        self.assertEqual(res["denominators"]["tokens"], 52)
        self.assertEqual(res["denominators"]["token_source"], "json stats.n_tokens")
        lru, opt_ = res["results"]["lru"], res["results"]["opt"]
        self.assertEqual(lru["50"]["fills"], exp["fills"])
        self.assertGreaterEqual(lru["30"]["fills"], lru["50"]["fills"])
        self.assertGreaterEqual(lru["50"]["fills"], lru["120"]["fills"])
        for cap in ("30", "50", "120"):
            self.assertGreaterEqual(opt_[cap]["fills"], res["results"]["floor"]["0"]["fills"])
            self.assertGreaterEqual(lru[cap]["fills"], opt_[cap]["fills"])
        with open(out_md) as f:
            md = f.read()
        self.assertIn("LRU excess over the optimum", md)
        self.assertIn("Calibration gate", md)

    def test_cli_exit_code_reports_failed_calibration(self):
        p = self.path("bad.xtrace.gz")
        synth_trace(p, 50, header_slots=90)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = ps.main([p, "--budgets", "", "--slots", "50", "--policies", "lru", "--jobs", "1",
                          "--require-calibration"])
        self.assertEqual(rc, 3)


@unittest.skipUnless(shutil.which("cc"), "no C compiler")
class CWriter(WithTempDir):
    def test_engine_writer_round_trip(self):
        exe = self.path("xtrace_roundtrip")
        cmd = ["cc", "-O1", "-Wall", "-Wextra", "-Werror", "-I", os.path.join(ROOT, "src", "cache"),
               os.path.join(HERE, "xtrace_roundtrip.c"), os.path.join(ROOT, "src", "cache", "xtrace.c"), "-lz",
               "-o", exe]
        built = subprocess.run(cmd, capture_output=True, text=True)
        if built.returncode:
            self.skipTest("cannot build the C writer here: " + built.stderr[-300:])
        p = self.path("c.xtrace.gz")
        out = subprocess.run([exe, p], capture_output=True, text=True, check=True)
        stats = json.loads(out.stdout)
        self.assertEqual((stats["error"], stats["close"]), (0, 0))
        t = xr.read_trace(p)
        self.assertFalse(t.truncated)
        self.assertEqual(t.anomalies["victim_count_mismatch"], 0)
        with gzip.open(p) as f:
            self.assertEqual(len(f.read()), stats["raw_bytes"])
        self.assertEqual(t.header["slots"], 100)
        self.assertEqual(list(t.turn_id), [0, 1])
        self.assertEqual(list(t.turn_prompt_tokens), [12, 7])
        self.assertEqual(list(t.tile_kind), [0, 1, 0])
        self.assertEqual(list(t.tile_n), [3, 5, 2])
        self.assertEqual(list(t.tile_cursor), [0, 12, 0])
        self.assertEqual(list(t.tile_seq), [0, 1, 2])
        self.assertEqual(list(t.tile_keep), [-1, 3, -1])
        self.assertEqual(list(t.tile_turn), [0, 0, 1])
        calls = [(0, 3, 0), (1, 3, 0), (2, 3, 0), (3, 3, 0), (0, 5, 0), (1, 5, 0), (2, 5, 0), (3, 5, 0), (39, 2, 1)]
        keys, flags, victims = [], [], []
        for layer, n, turn in calls:
            for i in range(n * 8):
                keys.append(layer * 256 + (layer * 37 + i * 13 + turn * 5) % 256)
                access = (i * 3 + layer) % 5
                ev = access == xr.MISS and i % 2 == 0
                flags.append(access | (8 if ev else 0))
                victims.append(((layer + i) % 40) * 256 + (i * 7) % 256 if ev else -1)
        self.assertEqual(list(t.key), keys)
        self.assertEqual(list(t.flag), flags)
        self.assertEqual(list(t.victim), victims)
        acc = t.access
        for name, code in (("hits", xr.HIT), ("pending", xr.PENDING), ("misses", xr.MISS),
                           ("promoted", xr.PROMOTED), ("dups", xr.DUP)):
            self.assertEqual(stats[name], int((acc == code).sum()), name)
        self.assertEqual(stats["keys"], len(keys))
        self.assertEqual(stats["evictions"], int(t.evicted.sum()))
        self.assertEqual((stats["turns"], stats["tiles"], stats["layer_records"], stats["resolves"]), (2, 3, 9, 1))


if __name__ == "__main__":
    unittest.main()
