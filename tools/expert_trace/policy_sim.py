#!/usr/bin/env python3
"""Replay dflash2_run --expert-trace files through cache policies, including the Belady optimum.

The trace is the exact sequence of (layer, expert) requests the whole-expert slab cache saw, token-major then rank,
tile after tile, five turns in one process. Every policy replays that sequence against `slots` whole-expert slots.

Conventions (shared by all policies):
  * A request repeated inside one layer call is a no-op in the engine and is dropped before replay (flag DUP).
  * Every miss is loaded into a slot before compute, so the primary optimum is OPT without bypass: it must insert the
    missed expert and evict the resident one used farthest in the future. OPT with bypass (a miss may be computed from a
    scratch buffer and not kept) is a looser secondary bound; this engine cannot do it.
  * Both optima ignore the "all keys of one layer call resident together" pin constraint; at hundreds of slots against
    at most 40 keys per call this cannot change a decision that matters.
  * Pinning and partition policies learn hotness from the other turns only. Turns whose prompt equals the evaluated
    turn's prompt (identical prefill routing signature; turn 4 repeats turn 0) are excluded too, so there is no oracle
    leak. Each held-out turn is replayed from the start of the trace with the cache carried across turns.
  * Per-token figures divide by the generated tokens of the run (JSON stats.n_tokens, prefill fills included), the same
    convention as the engine's MB/token. Decode-only columns divide decode-phase fills by decode tokens.
Calibration gate: LRU replay at the trace's own slot count must reproduce the engine's recorded hit/miss decisions.
"""
import argparse
import hashlib
import heapq
import json
import multiprocessing
import os
import sys
import time
from collections import OrderedDict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xtrace_reader as xr  # noqa: E402

GIB = 1 << 30
SLOT_BYTES = 1769592        # one whole-expert slot (hi2 + lo2 record plus alignment), from startup accounting
FILL_BYTES = 1769472        # bytes one miss reads (exact_pread_bytes / exact_demand_fills in every sample)
# Fixed engine reservation per arm at 384 MiB state: slots = floor((budget - C) / SLOT_BYTES).
# Verified against low_slot_capacity of the W1 samples: plain 8/10/12/16 GiB -> 3381/4595/5808/8235, spec -> 3232/4446/5659/8086.
RESERVED_BYTES = {"plain": 2606058976, "spec": 2869513696}
DEFAULT_BUDGETS_GIB = (4, 6, 8, 10, 12, 16)
POLICIES = ("floor", "lru", "lfu_aging", "lru2", "arc", "partition", "pin1", "pin5", "opt", "opt_bypass")
POLICY_LABEL = {
    "floor": "compulsory floor (infinite cache)", "lru": "LRU (engine)", "lfu_aging": "LFU + aging",
    "lru2": "LRU-2", "arc": "ARC", "partition": "static per-layer partition",
    "pin1": "LRU + pin hottest 1%", "pin5": "LRU + pin hottest 5%",
    "opt": "OPT (Belady, no bypass)", "opt_bypass": "OPT with bypass",
}


def slots_for(arm, budget_bytes):
    return max(0, (int(budget_bytes) - RESERVED_BYTES[arm]) // SLOT_BYTES)


# --------------------------------------------------------------------------------------------------------------------
# Stream: the deduplicated request sequence plus the labels every metric needs.
# --------------------------------------------------------------------------------------------------------------------
class Stream:
    def __init__(self, trace):
        self.trace = trace
        keep = ~trace.dup
        self.idx = np.nonzero(keep)[0]
        self.key = trace.key[keep]
        self.tile = trace.tile[keep]
        self.pos = trace.pos[keep]
        self.turn = trace.tile_turn[self.tile] if len(self.tile) else np.zeros(0, dtype=np.int32)
        decode_tile = trace.decode_tile_mask() if len(trace.tile_turn) else np.zeros(0, dtype=bool)
        self.decode = decode_tile[self.tile] if len(self.tile) else np.zeros(0, dtype=bool)
        tkeep = trace.tile_keep[self.tile] if len(self.tile) else np.zeros(0, dtype=np.int32)
        self.rejected = (tkeep >= 0) & (self.pos >= tkeep)
        self.n = len(self.key)
        self.E = trace.experts_per_layer
        self.U = trace.universe
        self.layer = self.key // self.E
        self.turns = [int(t) for t in np.unique(self.turn)]
        self.bounds = {}
        for t in self.turns:
            where = np.nonzero(self.turn == t)[0]
            if where[-1] - where[0] + 1 != len(where):
                raise ValueError("turn %d is not contiguous in the trace" % t)
            self.bounds[t] = (int(where[0]), int(where[-1]) + 1)
        self.klist = self.key.tolist()
        self.signatures = self._signatures()

    def _signatures(self):
        sig = {}
        for t in self.turns:
            s, e = self.bounds[t]
            pre = ~self.decode[s:e]
            sig[t] = hashlib.sha1(self.key[s:e][pre].tobytes()).hexdigest()
        return sig

    def training_turns(self, held_out):
        return [t for t in self.turns if t != held_out and self.signatures[t] != self.signatures[held_out]]

    def per_turn_counts(self):
        counts = {}
        for t in self.turns:
            s, e = self.bounds[t]
            counts[t] = np.bincount(self.key[s:e], minlength=self.U)
        return counts


# --------------------------------------------------------------------------------------------------------------------
# Policies. Each takes the key list and a capacity and returns a bytearray of per-request miss flags.
# --------------------------------------------------------------------------------------------------------------------
def lru_core(klist, cap, pinned=frozenset(), want_victims=False):
    """Engine LRU: a hit moves to MRU, a miss evicts the LRU tail and enters at MRU. Pinned keys never leave."""
    n = len(klist)
    miss = bytearray(n)
    victims = [-1] * n if want_victims else None
    reused = {}
    dead = 0
    od = OrderedDict()
    pcap = cap - len(pinned)
    if pcap < 1:
        raise ValueError("capacity %d cannot hold %d pinned keys" % (cap, len(pinned)))
    for i, key in enumerate(klist):
        if key in pinned:
            continue
        if key in od:
            od.move_to_end(key)
            reused[key] = True
            continue
        miss[i] = 1
        if len(od) >= pcap:
            v, _ = od.popitem(last=False)
            if not reused.pop(v, False):
                dead += 1
            if victims is not None:
                victims[i] = v
        od[key] = None
        reused[key] = False
    dead += sum(1 for r in reused.values() if not r)
    return miss, victims, dead


def lfu_aging_core(klist, cap, U, age_period):
    """Counts halve every age_period requests. Evict the resident key with the lowest count, ties least recent.
    A key re-enters with count 1: history is kept only while resident."""
    SC = 1 << 24
    INF = np.iinfo(np.int64).max
    n = len(klist)
    miss = bytearray(n)
    cnt = [0] * U
    last = [0] * U
    res = [False] * U
    prio = np.full(U, INF, dtype=np.int64)
    resident = 0
    for i, key in enumerate(klist):
        if i and i % age_period == 0:
            for k in range(U):
                cnt[k] >>= 1
            live = np.nonzero(prio != INF)[0]
            for k in live.tolist():
                prio[k] = cnt[k] * SC + last[k]
        if res[key]:
            cnt[key] += 1
        else:
            miss[i] = 1
            if resident >= cap:
                v = int(prio.argmin())
                res[v] = False
                prio[v] = INF
                resident -= 1
            res[key] = True
            resident += 1
            cnt[key] = 1
        last[key] = i
        prio[key] = cnt[key] * SC + i
    return miss


def lru2_core(klist, cap, U):
    """LRU-2: evict the resident key whose second-most-recent reference is oldest; fewer than two references counts
    as infinitely old, ties least recent. Reference history survives eviction (infinite retained information)."""
    n = len(klist)
    miss = bytearray(n)
    INF = np.iinfo(np.int64).max
    last1 = [-1] * U
    last2 = [-1] * U
    res = [False] * U
    prio = np.full(U, INF, dtype=np.int64)
    resident = 0
    W = n + 1
    for i, key in enumerate(klist):
        if not res[key]:
            miss[i] = 1
            if resident >= cap:
                v = int(prio.argmin())
                res[v] = False
                prio[v] = INF
                resident -= 1
            res[key] = True
            resident += 1
        last2[key] = last1[key]
        last1[key] = i
        prio[key] = (last2[key] + 1) * W + last1[key] + 1
    return miss


def arc_core(klist, c):
    """Adaptive Replacement Cache (Megiddo & Modha 2003); every miss is inserted."""
    n = len(klist)
    miss = bytearray(n)
    T1, T2, B1, B2 = OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict()
    p = 0.0

    def replace(in_b2):
        if (T1 and ((in_b2 and len(T1) == int(p)) or len(T1) > int(p))) or not T2:
            k, _ = T1.popitem(last=False)
            B1[k] = None
        else:
            k, _ = T2.popitem(last=False)
            B2[k] = None

    for i, x in enumerate(klist):
        if x in T1:
            del T1[x]
            T2[x] = None
        elif x in T2:
            T2.move_to_end(x)
        elif x in B1:
            miss[i] = 1
            p = min(float(c), p + max(len(B2) / len(B1), 1.0))
            replace(False)
            del B1[x]
            T2[x] = None
        elif x in B2:
            miss[i] = 1
            p = max(0.0, p - max(len(B1) / len(B2), 1.0))
            replace(True)
            del B2[x]
            T2[x] = None
        else:
            miss[i] = 1
            l1 = len(T1) + len(B1)
            if l1 == c:
                if len(T1) < c:
                    B1.popitem(last=False)
                    replace(False)
                else:
                    T1.popitem(last=False)
            elif l1 < c and l1 + len(T2) + len(B2) >= c:
                if l1 + len(T2) + len(B2) == 2 * c:
                    B2.popitem(last=False)
                replace(False)
            T1[x] = None
    return miss


def next_use(key):
    """Index of the next request for the same key, len(key) if none."""
    n = len(key)
    nxt = np.full(n, n, dtype=np.int64)
    if n:
        order = np.argsort(key, kind="stable")
        sk = key[order]
        same = sk[1:] == sk[:-1]
        nxt[order[:-1][same]] = order[1:][same]
    return nxt


def opt_core(klist, nxt, cap, bypass):
    """Belady: on a miss with a full cache evict the resident key used farthest ahead. With bypass the missed key is
    not inserted when it is itself used farther ahead than every resident key."""
    n = len(klist)
    miss = bytearray(n)
    nxt = nxt.tolist()
    resident = {}
    heap = []
    for i, key in enumerate(klist):
        nu = nxt[i]
        if key in resident:
            resident[key] = nu
            heapq.heappush(heap, (-nu, key))
            continue
        miss[i] = 1
        if len(resident) >= cap:
            while True:
                negnu, v = heap[0]
                if resident.get(v) == -negnu:
                    break
                heapq.heappop(heap)
            if bypass and nu >= -negnu:
                continue
            heapq.heappop(heap)
            del resident[v]
        resident[key] = nu
        heapq.heappush(heap, (-nu, key))
    return miss


def partition_sizes(demand, total, per_layer_cap):
    """Split `total` slots across layers proportionally to demand (largest remainder), no layer above per_layer_cap."""
    demand = np.asarray(demand, dtype=float)
    L = len(demand)
    alloc = np.zeros(L, dtype=np.int64)
    if demand.sum() <= 0:
        demand = np.ones(L)
    active = np.ones(L, dtype=bool)
    remaining = int(total)
    while True:
        w = demand * active
        if w.sum() <= 0:  # only zero-demand layers are left: they get nothing, the rest stays unallocated
            return alloc
        share = remaining * w / w.sum()
        over = active & (share >= per_layer_cap)
        if not over.any():
            break
        alloc[over] = per_layer_cap
        remaining -= per_layer_cap * int(over.sum())
        active &= ~over
        if not active.any():
            return alloc
    base = np.floor(share).astype(np.int64) * active
    alloc[active] = base[active]
    extra = remaining - int(base.sum())
    frac = np.where(active, share - np.floor(share), -1.0)
    for j in np.argsort(-frac, kind="stable")[:extra]:
        if alloc[j] < per_layer_cap and active[j]:
            alloc[j] += 1
    return alloc


def partition_core(klist, layer_of, sizes):
    n = len(klist)
    miss = bytearray(n)
    ods = [OrderedDict() for _ in range(len(sizes))]
    caps = [int(s) for s in sizes]
    for i, key in enumerate(klist):
        l = layer_of[i]
        od = ods[l]
        if key in od:
            od.move_to_end(key)
            continue
        miss[i] = 1
        if caps[l] == 0:
            continue
        if len(od) >= caps[l]:
            od.popitem(last=False)
        od[key] = None
    return miss


# --------------------------------------------------------------------------------------------------------------------
# Policy drivers: stream + capacity -> per-request miss array (+ extras).
# --------------------------------------------------------------------------------------------------------------------
def run_policy(S, name, cap, opts):
    n = S.n
    extra = {}
    if name == "floor":
        miss = np.zeros(n, dtype=bool)
        if n:
            miss[np.unique(S.key, return_index=True)[1]] = True
        return miss, extra
    if name == "lru":
        m, _, dead = lru_core(S.klist, cap)
        extra["dead_fills"] = dead
        return np.frombuffer(m, dtype=np.uint8).astype(bool), extra
    if name == "lfu_aging":
        period = opts.get("age_period") or max(cap, 1)
        extra["age_period"] = period
        return np.frombuffer(lfu_aging_core(S.klist, cap, S.U, period), dtype=np.uint8).astype(bool), extra
    if name == "lru2":
        return np.frombuffer(lru2_core(S.klist, cap, S.U), dtype=np.uint8).astype(bool), extra
    if name == "arc":
        return np.frombuffer(arc_core(S.klist, cap), dtype=np.uint8).astype(bool), extra
    if name in ("opt", "opt_bypass"):
        m = opt_core(S.klist, next_use(S.key), cap, name == "opt_bypass")
        return np.frombuffer(m, dtype=np.uint8).astype(bool), extra
    if name in ("pin1", "pin5", "partition"):
        return held_out_policy(S, name, cap, opts)
    raise ValueError(name)


def held_out_policy(S, name, cap, opts):
    counts = S.per_turn_counts()
    miss = np.zeros(S.n, dtype=bool)
    extra = {"held_out": True, "untrained_turns": []}
    layer_of = S.layer.tolist()
    preload = 0
    for t in S.turns:
        s, e = S.bounds[t]
        train = S.training_turns(t)
        if not train:
            extra["untrained_turns"].append(t)
            m, _, _ = lru_core(S.klist[:e], cap)
            miss[s:e] = np.frombuffer(m, dtype=np.uint8).astype(bool)[s:e]
            continue
        hot = np.sum([counts[u] for u in train], axis=0)
        if name == "partition":
            demand = (np.stack([counts[u] > 0 for u in train]).any(axis=0)).reshape(-1, S.E).sum(axis=1)
            sizes = partition_sizes(demand, cap, S.E)
            m = partition_core(S.klist[:e], layer_of[:e], sizes)
            extra.setdefault("layer_slots", {})[t] = [int(x) for x in sizes]
        else:
            frac = 0.01 if name == "pin1" else 0.05
            npin = min(int(round(frac * S.U)), cap - 1)
            order = np.argsort(-hot, kind="stable")[:npin]
            pinned = frozenset(int(k) for k in order if hot[k] > 0)
            preload = max(preload, len(pinned))
            m, _, _ = lru_core(S.klist[:e], cap, pinned)
        miss[s:e] = np.frombuffer(m, dtype=np.uint8).astype(bool)[s:e]
    if name != "partition":
        extra["preload_fills_once"] = preload
    return miss, extra


# --------------------------------------------------------------------------------------------------------------------
# Metrics.
# --------------------------------------------------------------------------------------------------------------------
def summarize(S, miss):
    out = {"fills": int(miss.sum()), "requests": int(S.n)}
    out["fills_prefill"] = int(miss[~S.decode].sum())
    out["fills_decode"] = int(miss[S.decode].sum())
    out["fills_rejected"] = int(miss[S.rejected].sum())
    out["fills_by_turn"] = {int(t): int(miss[S.bounds[t][0]:S.bounds[t][1]].sum()) for t in S.turns}
    return out


def denominators(trace, S, run_json):
    """Tokens each run generated. JSON stats.n_tokens when available; else decode tokens + one per turn."""
    tile_decode = trace.decode_tile_mask() if len(trace.tile_turn) else np.zeros(0, dtype=bool)
    decode_tokens = {}
    for t in S.turns:
        sel = tile_decode & (trace.tile_turn == t)
        decode_tokens[t] = int(np.where(trace.tile_keep[sel] >= 0, trace.tile_keep[sel], trace.tile_n[sel]).sum())
    out = {"decode_tokens_by_turn": decode_tokens, "decode_tokens": sum(decode_tokens.values())}
    if run_json and run_json.get("runs"):
        n_tok = {}
        for r in run_json["runs"]:
            n_tok[int(r.get("turn", len(n_tok)))] = int(r["stats"]["n_tokens"])
        out["tokens_by_turn"] = {t: n_tok.get(t, decode_tokens[t] + 1) for t in S.turns}
        out["token_source"] = "json stats.n_tokens"
    else:
        out["tokens_by_turn"] = {t: decode_tokens[t] + 1 for t in S.turns}
        out["token_source"] = "decode tokens + 1 per turn (no run JSON)"
    out["tokens"] = sum(out["tokens_by_turn"].values())
    return out


def calibrate(trace, S, run_json, tolerance):
    """LRU replay at the trace's native slot count against the recorded engine decisions (and the run JSON)."""
    slots = int(trace.header.get("slots", 0))
    cal = {"slots": slots, "tolerance": tolerance}
    pf = trace.header.get("whole_prefetch", "off")
    if pf != "off":
        # Prefetch fills and LRU-promotes slots outside the demand stream and its evictions are not in the trace, so a
        # plain-LRU replay is not expected to reproduce the recorded hit/miss decisions; HIT/PENDING here include prefetched slots.
        cal.update(pass_=False, prefetch_active=pf,
                   reason="trace recorded with --target-whole-prefetch %s: not a plain-LRU trace, calibration not applicable" % pf)
        return cal
    if trace.header.get("pressure_adapt"):
        # The cache is resized between tiles and the LRU evictions of a shrink are not recorded: a fixed-capacity replay cannot match.
        cal.update(pass_=False, pressure_adapt=True,
                   reason="trace recorded with --target-pressure-adapt: capacity varied during the run, calibration not applicable")
        return cal
    if slots <= 0 or S.n == 0:
        cal.update(pass_=False, reason="no slots in header or empty trace")
        return cal
    m, victims, _ = lru_core(S.klist, slots, want_victims=True)
    sim_miss = np.frombuffer(m, dtype=np.uint8).astype(bool)
    acc = trace.access[S.idx]
    rec_miss = (acc == xr.MISS) | (acc == xr.PROMOTED)
    disagree = sim_miss != rec_miss
    cal["requests"] = int(S.n)
    cal["recorded_fills"] = int(rec_miss.sum())
    cal["sim_fills"] = int(sim_miss.sum())
    cal["fills_rel_diff"] = abs(cal["sim_fills"] - cal["recorded_fills"]) / max(cal["recorded_fills"], 1)
    cal["key_disagreements"] = int(disagree.sum())
    cal["key_disagreement_rate"] = cal["key_disagreements"] / S.n
    first = np.nonzero(disagree)[0]
    if len(first):
        i = int(first[0])
        cal["first_disagreement"] = {"stream_index": i, "turn": int(S.turn[i]), "tile": int(S.tile[i]),
                                     "key": int(S.key[i]), "recorded": xr.ACCESS_NAMES[int(acc[i])],
                                     "sim": "miss" if sim_miss[i] else "hit"}
    rec_vic = trace.victim[S.idx]
    both = rec_miss & sim_miss & (rec_vic >= 0)
    sv = np.array(victims, dtype=np.int64)
    cal["victim_compared"] = int(both.sum())
    cal["victim_disagreements"] = int((sv[both] != rec_vic[both]).sum())
    cal["dup_flag_disagreements"] = int(((trace.access == xr.DUP) != trace.dup).sum())
    cal["by_turn"] = {int(t): {"recorded_fills": int(rec_miss[S.bounds[t][0]:S.bounds[t][1]].sum()),
                               "sim_fills": int(sim_miss[S.bounds[t][0]:S.bounds[t][1]].sum()),
                               "recorded_hits": int((acc[S.bounds[t][0]:S.bounds[t][1]] == xr.HIT).sum())}
                       for t in S.turns}
    ok = cal["fills_rel_diff"] <= tolerance and cal["key_disagreement_rate"] <= tolerance
    if run_json:
        jd = {}
        for r in run_json.get("runs", []):
            tp = r.get("target_profile") or {}
            jd[int(r.get("turn", len(jd)))] = {k: tp.get(k) for k in ("exact_demand_fills", "exact_ready_hits", "exact_promoted")}
        cal["json_by_turn"] = jd
        slots_json = (run_json.get("target_startup") or {}).get("low_slot_capacity")
        cal["json_slots"] = slots_json
        if slots_json is not None and int(slots_json) != slots:
            ok = False
            cal["json_slots_mismatch"] = True
        worst = 0.0
        for t, row in cal["by_turn"].items():
            j = jd.get(t, {})
            if j.get("exact_demand_fills") is not None:
                worst = max(worst, abs(row["recorded_fills"] - j["exact_demand_fills"]) / max(j["exact_demand_fills"], 1),
                            abs(row["sim_fills"] - j["exact_demand_fills"]) / max(j["exact_demand_fills"], 1))
            if j.get("exact_ready_hits") is not None:
                worst = max(worst, abs(row["recorded_hits"] - j["exact_ready_hits"]) / max(j["exact_ready_hits"], 1))
        cal["json_worst_rel_diff"] = worst
        ok = ok and worst <= tolerance
    if trace.truncated:
        cal["truncated"] = True
        ok = False
    cal["pass_"] = bool(ok)
    return cal


# --------------------------------------------------------------------------------------------------------------------
# Sweep + report.
# --------------------------------------------------------------------------------------------------------------------
_G = {}


def _job(args):
    name, cap = args
    t0 = time.time()
    miss, extra = run_policy(_G["S"], name, cap, _G["opts"])
    res = summarize(_G["S"], miss)
    res.update(extra=extra, seconds=round(time.time() - t0, 2))
    return (name, cap), res


def find_run_json(trace_path, json_dir):
    base = os.path.basename(trace_path)
    for suffix in (".xtrace.gz", ".trace.gz", ".gz"):
        if base.endswith(suffix):
            base = base[:-len(suffix)]
            break
    for d in ([json_dir] if json_dir else []) + [os.path.dirname(os.path.abspath(trace_path))]:
        cand = os.path.join(d, base + ".json")
        if os.path.exists(cand):
            return cand
    return None


def evaluate(trace_path, budgets_gib, policies, jobs, tolerance, run_json_path=None, extra_slots=(), opts=None):
    opts = opts or {}
    trace = xr.read_trace(trace_path)
    S = Stream(trace)
    run_json = json.load(open(run_json_path)) if run_json_path else None
    arm = trace.header.get("arm", "plain")
    den = denominators(trace, S, run_json)
    native = int(trace.header.get("slots", 0))
    caps = []
    for b in budgets_gib:
        caps.append({"label": "%g GiB" % b, "slots": slots_for(arm, b * GIB)})
    for sl in extra_slots:
        caps.append({"label": "%d slots" % sl, "slots": int(sl)})
    result = {"trace": trace_path, "run_json": run_json_path, "arm": arm, "header": trace.header,
              "truncated": trace.truncated, "anomalies": trace.anomalies, "requests": int(S.n),
              "keys_with_dups": int(len(trace.key)), "turns": S.turns, "denominators": den,
              "signatures_equal": {str(t): [u for u in S.turns if S.signatures[u] == S.signatures[t] and u != t] for t in S.turns},
              "calibration": calibrate(trace, S, run_json, tolerance), "capacities": caps, "results": {}}
    hb = trace.header.get("budget_bytes")
    if hb:
        result["budget_slot_check"] = {"header_slots": native, "formula_slots": slots_for(arm, hb),
                                       "match": native == slots_for(arm, hb)}
    # accepted tokens (spec): sum of kept tokens over decode tiles
    tile_decode = trace.decode_tile_mask() if len(trace.tile_turn) else np.zeros(0, dtype=bool)
    resolved = tile_decode & (trace.tile_keep >= 0)
    result["accepted_tokens"] = int(trace.tile_keep[resolved].sum()) if resolved.any() else None
    result["verify_tiles"] = int(resolved.sum())
    _G["S"], _G["opts"] = S, opts
    work = [("floor", 0)] if "floor" in policies else []
    for c in caps:
        for p in policies:
            if p != "floor" and c["slots"] > 0:
                work.append((p, c["slots"]))
    if jobs > 1:
        with multiprocessing.get_context("fork").Pool(jobs) as pool:
            done = pool.map(_job, work, chunksize=1)
    else:
        done = [_job(w) for w in work]
    for (p, cap), r in done:
        result["results"].setdefault(p, {})[cap] = r
    return result


def _fmt(x, nd=2):
    return "n/a" if x is None else ("%.*f" % (nd, x))


def render_markdown(results, tolerance):
    mb = FILL_BYTES / 1e6
    lines = []
    for r in results:
        h, cal, den = r["header"], r["calibration"], r["denominators"]
        name = os.path.basename(r["trace"])
        lines.append("### %s" % name)
        lines.append("arm `%s`, k=%s, native slots %s (budget %.2f GiB), turns %s, %d requests after dedupe, tokens %d (%s)%s" % (
            r["arm"], h.get("k"), h.get("slots"), h.get("budget_bytes", 0) / GIB, r["turns"], r["requests"], den["tokens"],
            den["token_source"], ", TRUNCATED trace" if r["truncated"] else ""))
        chk = r.get("budget_slot_check")
        if chk and not chk["match"]:
            lines.append("WARNING: header slots %d != budget formula %d (sweep slot mapping may be off)" % (
                chk["header_slots"], chk["formula_slots"]))
        lines.append("")
        lines.append("**Calibration gate (LRU replay at native %s slots vs engine, tolerance %.2f%%): %s**" % (
            cal.get("slots"), 100 * tolerance, "PASS" if cal.get("pass_") else "FAIL"))
        if "recorded_fills" in cal:
            lines.append("- fills: engine %d, replay %d (rel diff %.4f%%); per-request disagreements %d of %d (%.4f%%); "
                         "victims differing %d of %d; DUP-flag disagreements %d" % (
                             cal["recorded_fills"], cal["sim_fills"], 100 * cal["fills_rel_diff"], cal["key_disagreements"],
                             cal["requests"], 100 * cal["key_disagreement_rate"], cal["victim_disagreements"],
                             cal["victim_compared"], cal["dup_flag_disagreements"]))
            if "first_disagreement" in cal:
                lines.append("- first disagreement: %s" % json.dumps(cal["first_disagreement"]))
            if "json_worst_rel_diff" in cal:
                lines.append("- vs run JSON counters (per turn exact_demand_fills / exact_ready_hits): worst rel diff %.4f%%" %
                             (100 * cal["json_worst_rel_diff"]))
            if cal.get("json_slots_mismatch"):
                lines.append("- JSON low_slot_capacity %s != header slots %s" % (cal.get("json_slots"), cal["slots"]))
        else:
            lines.append("- %s" % cal.get("reason"))
        lines.append("")
        caps = [c for c in r["capacities"] if c["slots"] > 0]
        res = r["results"]
        floor = res.get("floor", {}).get(0)
        toks, dtoks = den["tokens"], den["decode_tokens"]
        lines.append("**Fills per generated token (MB per token in parentheses; 1 fill = %.3f MB)**" % mb)
        lines.append("")
        lines.append("| policy | " + " | ".join("%s (%d slots)" % (c["label"], c["slots"]) for c in caps) + " |")
        lines.append("|---|" + "---|" * len(caps))
        if floor:
            v = floor["fills"] / toks
            lines.append("| %s | " % POLICY_LABEL["floor"] + " | ".join("%.2f (%.1f)" % (v, v * mb) for _ in caps) + " |")
        for p in POLICIES:
            if p == "floor" or p not in res:
                continue
            cells = []
            for c in caps:
                x = res[p].get(c["slots"])
                if not x:
                    cells.append("n/a")
                    continue
                v = x["fills"] / toks
                extra = ""
                pre = x["extra"].get("preload_fills_once")
                if pre:
                    extra = " +%d once" % pre
                cells.append("%.2f (%.1f)%s" % (v, v * mb, extra))
            lines.append("| %s | " % POLICY_LABEL[p] + " | ".join(cells) + " |")
        lines.append("")
        if "lru" in res and "opt" in res:
            lines.append("**LRU excess over the optimum** (fills, whole run)")
            lines.append("")
            lines.append("| capacity | LRU fills | OPT fills | LRU within | OPT-bypass fills | LRU within (bypass) | floor fills |")
            lines.append("|---|---|---|---|---|---|---|")
            for c in caps:
                l = res["lru"].get(c["slots"]); o = res["opt"].get(c["slots"]); ob = res.get("opt_bypass", {}).get(c["slots"])
                if not l or not o:
                    continue
                lines.append("| %s | %d | %d | +%.1f%% | %s | %s | %d |" % (
                    c["label"], l["fills"], o["fills"], 100 * (l["fills"] / o["fills"] - 1),
                    ob["fills"] if ob else "n/a", ("+%.1f%%" % (100 * (l["fills"] / ob["fills"] - 1))) if ob else "n/a",
                    floor["fills"] if floor else 0))
            lines.append("")
            lines.append("Decode phase only (decode-phase fills / %d decode tokens): " % dtoks +
                         ", ".join("%s LRU %.2f OPT %.2f" % (c["label"], res["lru"][c["slots"]]["fills_decode"] / max(dtoks, 1),
                                                           res["opt"][c["slots"]]["fills_decode"] / max(dtoks, 1))
                                   for c in caps if c["slots"] in res["lru"] and c["slots"] in res["opt"]))
            lines.append("")
        if r.get("accepted_tokens"):
            acc = r["accepted_tokens"]
            lines.append("**Speculative accounting** (%d verify tiles, %d accepted tokens)" % (r["verify_tiles"], acc))
            lines.append("")
            lines.append("| capacity | LRU decode fills / accepted token | of which fills at rejected positions | OPT decode fills / accepted token |"
                         " OPT fills at rejected positions |")
            lines.append("|---|---|---|---|---|")
            for c in caps:
                l = res.get("lru", {}).get(c["slots"]); o = res.get("opt", {}).get(c["slots"])
                if not l:
                    continue
                lines.append("| %s | %.2f | %d (%.1f%%) | %s | %s |" % (
                    c["label"], l["fills_decode"] / acc, l["fills_rejected"], 100 * l["fills_rejected"] / max(l["fills_decode"], 1),
                    "%.2f" % (o["fills_decode"] / acc) if o else "n/a", ("%d" % o["fills_rejected"]) if o else "n/a"))
            lines.append("")
        dead = [(c["label"], res["lru"][c["slots"]]["extra"].get("dead_fills")) for c in caps if c["slots"] in res.get("lru", {})]
        if dead:
            lines.append("LRU dead fills (loaded, evicted or run end without a second use): " +
                         ", ".join("%s %d" % (a, b) for a, b in dead))
            lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--budgets", default=",".join(str(b) for b in DEFAULT_BUDGETS_GIB), help="GiB, comma separated")
    ap.add_argument("--slots", default="", help="extra explicit slot counts, comma separated")
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--json-dir", help="where the run JSON (<trace stem>.json) lives; default next to the trace")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--tolerance", type=float, default=0.005, help="calibration tolerance (fraction)")
    ap.add_argument("--age-period", type=int, default=0, help="LFU aging period in requests; 0 = capacity")
    ap.add_argument("--out-json")
    ap.add_argument("--out-md")
    ap.add_argument("--require-calibration", action="store_true", help="exit 3 if any calibration gate fails")
    a = ap.parse_args(argv)
    budgets = [float(x) for x in a.budgets.split(",") if x]
    extra_slots = [int(x) for x in a.slots.split(",") if x]
    policies = [p for p in a.policies.split(",") if p]
    for p in policies:
        if p not in POLICIES:
            ap.error("unknown policy %s" % p)
    results = []
    for path in a.traces:
        rj = find_run_json(path, a.json_dir)
        t0 = time.time()
        results.append(evaluate(path, budgets, policies, a.jobs, a.tolerance, rj, extra_slots, {"age_period": a.age_period}))
        print("# %s: %.1f s" % (os.path.basename(path), time.time() - t0), file=sys.stderr)
    md = render_markdown(results, a.tolerance)
    print(md)
    if a.out_md:
        open(a.out_md, "w").write(md + "\n")
    if a.out_json:
        json.dump(results, open(a.out_json, "w"), indent=1, default=lambda o: int(o) if isinstance(o, np.integer) else str(o))
    if a.require_calibration and not all(r["calibration"].get("pass_") for r in results):
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
