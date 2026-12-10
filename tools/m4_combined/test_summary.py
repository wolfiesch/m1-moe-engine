"""Dry run of the combined-matrix summary on synthetic run JSONs.

Run: python3 -m unittest discover -s tools/m4_combined   (stdlib only)
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SUMMARY = os.path.join(HERE, "summary.py")
TURNS = [{"tokens": [1, 2, 3, 4]}, {"tokens": [5, 6, 7]}]


def run_json(tps, *, tokens=None, complete=True, trace=None, wp=False, fills=100, ready=900, join_ns=2e9):
    n = [len(t["tokens"]) for t in TURNS]
    runs = []
    for i, t in enumerate(TURNS):
        tp = {"low_io_join_ns": join_ns, "exact_demand_fills": fills, "exact_ready_hits": ready}
        if wp:
            tp["whole_prefetch"] = {"prefetch_issued": 50, "prefetch_useful": 30, "prefetch_useful_late": 5, "prefetch_wasted": 10,
                                    "demand_misses_avoided": 35, "skipped_cap": 1, "skipped_nospace": 2, "priority_preemptions": 3,
                                    "demand_wait_ns": 5e8, "live_peak": 12, "issue_errors": 0,
                                    "prediction": [{"predicted_hits": 40, "actual_keys": 80, "predicted_keys": 60}]}
        runs.append({"tokens": (tokens or TURNS)[i]["tokens"],
                     "stats": {"n_tokens": n[i] + 1, "decode_s": n[i] / tps, "prefill_s": 1.0}, "target_profile": tp})
    d = {"complete": complete, "runs": runs}
    if trace is not None:
        d["expert_trace"] = trace
    return d


class SummaryDryRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = self.tmp.name
        os.makedirs(os.path.join(self.out, "contaminated"))
        self.ref = os.path.join(self.out, "ref.json")
        with open(self.ref, "w") as f:
            json.dump({"turns": TURNS}, f)

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, tag, d):
        with open(os.path.join(self.out, tag + ".json"), "w") as f:
            if isinstance(d, str):
                f.write(d)
            else:
                json.dump(d, f)

    def summary(self, *extra):
        return subprocess.run([sys.executable, SUMMARY, "summary", self.out, self.ref, *extra], check=True,
                              capture_output=True, text=True).stdout

    def best(self):
        return subprocess.run([sys.executable, SUMMARY, "best", self.out, self.ref], check=True,
                              capture_output=True, text=True).stdout.strip()

    def full_grid(self):
        good = {"misses": 100 * len(TURNS), "hits": 900 * len(TURNS), "keys": 2000, "file_bytes": 5000, "raw_bytes": 9000,
                "closed": True, "write_error": 0}
        for arm, base in (("plain", 10.0), ("spec", 20.0)):
            for b in (8192, 12288):
                self.put("%s_%d__off__r1" % (arm, b), run_json(base))
                self.put("%s_%d__trace__r1" % (arm, b), run_json(base * 0.99, trace=good, fills=100 * len(TURNS) // 2,
                                                                  ready=900 * len(TURNS) // 2))
                self.put("%s_%d__la1__r1" % (arm, b), run_json(base * (1.12 if arm == "spec" else 1.10), wp=True))
                self.put("%s_%d__lr1__r1" % (arm, b), run_json(base * (1.30 if arm == "spec" else 1.05), wp=True))

    def test_full_grid_tables_and_ratios(self):
        self.full_grid()
        md = self.summary()
        self.assertIn("| spec | 8 | lr1 | 1 | 26.00 | 1.300x | ok |", md)
        self.assertIn("| plain | 12 | la1 | 1 | 11.00 | 1.100x | ok |", md)
        self.assertIn("| plain | 8 | trace | 1 | 9.90 | 0.990x | ok |", md)
        self.assertIn("| plain | 8 | 1 | 10.00 | 9.90 | +1.0% slower |", md)
        self.assertIn("| plain | 8 | la1 | 1 | 100 | 60 | 10 | 20 | 20% | 0.50 | 0.67 |", md)   # prefetch counters, per-run sums
        self.assertNotIn("MISMATCH", md)
        self.assertIn("parity/complete: all 16 runs ok", md)
        self.assertIn("policy_sim not run", md)

    def test_best_prefetch_arm_is_judged_against_its_own_baseline(self):
        self.full_grid()
        # spec lr1 1.30x beats plain la1 1.10x even though plain tok/s differ in absolute terms
        self.assertEqual(self.best(), "spec lr1")
        self.put("spec_8192__lr1__r1", run_json(26.0, tokens=[{"tokens": [9, 9, 9, 9]}, TURNS[1]]))   # diverges -> excluded
        self.assertEqual(self.best(), "spec la1")

    def test_divergence_incomplete_and_unreadable_are_flagged(self):
        self.full_grid()
        self.put("plain_8192__la1__r1", run_json(11.0, tokens=[{"tokens": [0]}, TURNS[1]]))
        self.put("spec_8192__off__r1", run_json(20.0, complete=False))
        self.put("spec_8192__la1__r1", '{"complete": tru')
        md = self.summary()
        self.assertIn("| plain | 8 | la1 | 1 | 11.00 | 1.100x | DIVERGE |", md)
        self.assertIn("| spec | 8 | off | 1 | 20.00 | - | INCOMPLETE |", md)
        self.assertIn("unreadable JSON", md)
        self.assertIn("FAILED or no runs: plain_8192__la1__r1, spec_8192__la1__r1, spec_8192__off__r1", md)

    def test_trace_counter_mismatch_is_reported(self):
        self.put("plain_8192__off__r1", run_json(10.0))
        self.put("plain_8192__trace__r1", run_json(9.0, trace={"misses": 1, "hits": 2, "closed": True, "write_error": 0},
                                                    fills=5, ready=6))
        md = self.summary()
        self.assertIn("(MISMATCH)", md)
        self.assertIn("counter MISMATCH in plain_8192__trace__r1", md)

    def test_second_rep_and_sim_section(self):
        self.put("plain_8192__off__r1", run_json(10.0))
        self.put("plain_8192__off__r2", run_json(12.0))
        self.put("plain_8192__la1__r1", run_json(11.0, wp=True))
        self.put("plain_8192__la1__r2", run_json(15.0, wp=True))
        with open(os.path.join(self.out, "policy_sim.md"), "w") as f:
            f.write("### sim body\n")
        md = self.summary("--have-sim")
        self.assertIn("| plain | 8 | la1 | 2 | 15.00 | 1.250x | ok |", md)   # rep 2 is compared with the rep-2 baseline
        self.assertIn("- plain/8GiB/off: 10.00 / 12.00 (mean 11.00)", md)
        self.assertIn("### sim body", md)

    def test_pressure_arms_use_their_own_baselines_and_report_os_state(self):
        def pj(tps):
            d = run_json(tps)
            for r in d["runs"]:
                r["turn_wall_s"] = 10.0
                r["p99_ready_batch_gap_ms"] = 7.0
            d["pressure"] = {"mode": "script", "script": "6:warn,14:normal", "os_level_at_start": 1, "os_level_at_end": 1,
                             "events_dropped": 0, "timeline_dropped": 0,
                             "events": [{"kind": "resize", "t_s": 6.1, "tile": 3, "direction": "shrink", "level": "warn",
                                         "from_slots": 100, "to_slots": 50, "evicted_slots": 7, "relocated_mib": 4.0, "resize_ms": 9.0,
                                         "phys_footprint_mib_before": 9000.0, "phys_footprint_mib_after": 6000.0},
                                        {"kind": "reclaim", "t_s": 6.2, "tile": 3, "level": "warn", "range_mib": 100.0,
                                         "dirty_mib_left": 0.0, "ms": 30.0, "verified": True, "attempts": 1, "phys_footprint_mib": 6000.0}],
                             "totals": {"shrinks": 1, "grows": 1, "resizes_refused": 0, "min_active_slots": 50, "capacity_slots": 100,
                                        "evicted_slots": 7, "relocated_mib": 4.0, "bytes_released_mib": 100.0, "bytes_restored_mib": 100.0,
                                        "resize_max_ms": 9.0, "reclaim_max_ms": 30.0, "reclaim_passes": 1, "seconds_normal": 3.0,
                                        "seconds_warn": 2.0, "seconds_critical": 0.0, "phys_footprint_mib": 8000.0}}
            return d
        for mode, tps in (("off", 20.0), ("la1", 22.0), ("pwarn", 19.0), ("la1pw", 22.0), ("bloff", 16.0), ("blon", 18.0)):
            self.put("spec_12288__%s__r1" % mode, pj(tps) if mode in ("pwarn", "la1pw", "blon") else run_json(tps))
        with open(os.path.join(self.out, "spec_12288__blon__r1.sys"), "w") as f:   # level 4 for two seconds, swap grows
            f.write("100 1 0 1000 5 0 0\n101 4 50 2000 9 3 0\n102 4 80 3000 20 8 1\n103 1 80 3000 20 8 1\n")
        md = self.summary()
        self.assertIn("| pwarn | 19.00 | 0.950x |", md)    # against the shared no-flag baseline
        self.assertIn("| blon | 18.00 | 1.125x |", md)     # against the balloon-without-adapt run, not against off
        self.assertIn("| la1pw | 22.00 | 1.000x |", md)    # against prefetch alone
        self.assertIn("| bloff | 16.00 | - |", md)
        self.assertIn("| 4 | 0/2 | 0→80 (80) | 15 / 8 / 1 |", md)   # OS level max, s warn/crit, swap, pageout/swapout/swapin deltas
        self.assertIn("| pwarn | 1 | 1 | 0 | 50/100 | 7 |", md)
        self.assertIn("### Transitions: spec_12288__pwarn__r1", md)
        self.assertIn("| 6.10 | 3 | shrink | warn | 100→50 | 7 |", md)

    def test_empty_directory_does_not_claim_success(self):
        md = self.summary()
        self.assertIn("FAILED or no runs", md)


if __name__ == "__main__":
    unittest.main()
