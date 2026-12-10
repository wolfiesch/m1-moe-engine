#!/usr/bin/env python3
"""Summary and best-arm picker for the combined M4 matrix (m4_combined.sh).

Run directories hold <arm>_<MiB>__<mode>__r<rep>.json with mode one of
  off (no feature flag) | trace (--expert-trace) | la<d> / lr<d> (--target-whole-prefetch lookahead / lookahead-remix, depth d).
Decode tok/s = (sum n_tokens-1) / (sum decode_s) over the native turns, as in whole_workers.sh. Parity = every turn's tokens
equal the lockstep reference and the run is complete.

  summary.py summary OUT REF [--have-sim]   markdown on stdout
  summary.py best OUT REF                   "ARM MODE" of the best parity-clean 8 GiB prefetch arm (speedup vs its off run)
"""
import argparse
import glob
import json
import os
import statistics as st
import sys

PREFETCH_PREFIXES = ("la", "lr")
# PressureAdaptive arms (spec, 12 GiB, rep 1). Their no-flag baseline is the shared `off` run, except where a different one is
# named here: blon (balloon + adapt) is judged against bloff (balloon, no flag), la1pw (prefetch + adapt) against la1.
BASE_OF = {"blon": "bloff", "la1pw": "la1"}
PA_MODES = ("pidle", "pwarn", "pcrit", "bloff", "blon", "la1pw")
PAGE = 16384


def is_prefetch(mode):
    return mode[:2] in PREFETCH_PREFIXES and mode[2:].isdigit()


def load_sys(path):
    """<tag>.sys rows: epoch, OS pressure level, swap MiB, compressor pages, pageouts, swapouts, swapins (1 Hz)."""
    rows = []
    try:
        with open(path) as fh:
            for line in fh:
                p = line.split()
                if len(p) == 7:
                    try:
                        rows.append([float(x) for x in p])
                    except ValueError:
                        pass
    except OSError:
        pass
    return rows


def load_events(path):
    ev = {}
    try:
        with open(path) as fh:
            for line in fh:
                k, _, v = line.strip().partition("=")
                ev[k] = float(v) if v.replace(".", "", 1).isdigit() else v
    except OSError:
        pass
    return ev


def _f(x, p=2):
    return "-" if x is None else "%.*f" % (p, x)


def pressure_sections(out, good, P):
    """PressureAdaptive tables (ported from its m4_run.sh summary): spec 12 GiB arms, plus the shared baseline and la1 for reference."""
    pa = [o for o in good if o["mode"] in PA_MODES or (o.get("pressure") and o["mode"] != "off")]
    if not pa:
        return
    shown = [o for o in good if o["arm"] == "spec" and o["budget"] == 12288 and (o["mode"] in PA_MODES or o["mode"] in ("off", "la1"))]
    shown.sort(key=lambda o: ((("off", "pidle", "pwarn", "pcrit", "bloff", "blon", "la1", "la1pw").index(o["mode"])
                               if o["mode"] in PA_MODES + ("off", "la1") else 99), o["rep"]))
    P("\n## Pressure-adaptive cache (spec k=4, 12 GiB; `off` and `la1` are the shared baseline / prefetch-only runs)\n")
    P("Modes: pidle = adapt, OS source, nothing else running; pwarn = adapt + script warn@30% / normal@70% of the baseline wall; "
      "pcrit = adapt + script warn@30%, critical@50%, normal@70% (floor 25% of slots); bloff / blon = 9216 MiB balloon started after "
      "turn 1 without / with adapt (OS source); la1pw = lookahead prefetch + the pwarn script.\n")
    try:
        with open(os.path.join(out, "derived.txt")) as fh:
            P("derived: " + fh.read().strip() + "\n")
    except OSError:
        pass
    P("| mode | tok/s | vs base | per-turn tok/s | wall s | p99 gap ms (max / mean of turns) | parity | OS level max | s warn/crit | "
      "swap MiB start→end (max) | pageouts / swapouts / swapins | compressor MiB max |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = {(o["arm"], o["budget"], o["mode"], o["rep"]): o for o in good}
    for o in shown:
        sy = o["sysrows"]
        s = {}
        if sy:
            s = dict(lvl=max(x[1] for x in sy), warn=sum(1 for x in sy if x[1] == 2), crit=sum(1 for x in sy if x[1] == 4),
                     s0=sy[0][2], s1=sy[-1][2], smax=max(x[2] for x in sy), comp=max(x[3] for x in sy) * PAGE / 2**20,
                     po=sy[-1][4] - sy[0][4], so=sy[-1][5] - sy[0][5], si=sy[-1][6] - sy[0][6])
        turns = " / ".join("%.1f" % t for t in o.get("turn_tps", []))
        p99 = o["p99"] or [0.0]
        P("| %s | %.2f | %s | %s | %.1f | %.0f / %.0f | %s | %s | %s/%s | %s→%s (%s) | %s / %s / %s | %s |" % (
            o["mode"], o["tps"], fmt_rel(o, baseline(rows, o)), turns, o["wall"], max(p99), st.mean(p99),
            "ok" if o["par"] else ("INCOMPLETE" if not o["complete"] else "DIVERGE"), _f(s.get("lvl"), 0),
            _f(s.get("warn"), 0), _f(s.get("crit"), 0), _f(s.get("s0"), 0), _f(s.get("s1"), 0), _f(s.get("smax"), 0),
            _f(s.get("po"), 0), _f(s.get("so"), 0), _f(s.get("si"), 0), _f(s.get("comp"), 0)))
    P("\nOS level: 1 normal, 2 warn, 4 critical (kern.memorystatus_vm_pressure_level, 1 Hz). Balloon runs with level max 1 saw no OS "
      "pressure: adapt cannot differ from baseline there.\n")

    adapt = [o for o in shown if o.get("pressure")]
    if adapt:
        P("### Adaptive layer\n")
        P("| mode | shrinks | grows | refused | min active slots | evicted | relocated MiB | released MiB | restored MiB | resize max ms | "
          "reclaim max ms | reclaim verified/passes | s normal/warn/crit | os level start→end | footprint MiB end |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for o in adapt:
            p = o["pressure"]
            t = p["totals"]
            ver = sum(1 for e in p["events"] if e.get("kind") == "reclaim" and e.get("verified"))
            P("| %s | %s | %s | %s | %s/%s | %s | %s | %s | %s | %s | %s | %s/%s | %s/%s/%s | %s→%s | %s |" % (
                o["mode"], t["shrinks"], t["grows"], t["resizes_refused"], t["min_active_slots"], t["capacity_slots"],
                t["evicted_slots"], _f(t["relocated_mib"], 0), _f(t["bytes_released_mib"], 0), _f(t["bytes_restored_mib"], 0),
                _f(t["resize_max_ms"], 1), _f(t["reclaim_max_ms"], 0), ver, t["reclaim_passes"], _f(t["seconds_normal"], 1),
                _f(t["seconds_warn"], 1), _f(t["seconds_critical"], 1), p["os_level_at_start"], p["os_level_at_end"],
                _f(t["phys_footprint_mib"], 0)))

    for o in adapt:
        if o["mode"] not in ("pwarn", "pcrit", "blon", "la1pw"):
            continue
        p = o["pressure"]
        P("\n### Transitions: %s (mode %s, script %s)\n" % (o["tag"], p["mode"], p["script"]))
        P("| t s | tile | event | level | slots | evicted | relocated MiB | resize ms | footprint MiB before→after |")
        P("|---|---|---|---|---|---|---|---|---|")
        for e in p["events"]:
            k = e.get("kind")
            if k == "resize":
                P("| %s | %s | %s | %s | %s→%s | %s | %s | %s | %s→%s |" % (
                    _f(e.get("t_s"), 2), e.get("tile", ""), e["direction"], e["level"], e["from_slots"], e["to_slots"],
                    e["evicted_slots"], _f(e["relocated_mib"], 0), _f(e["resize_ms"], 1),
                    _f(e["phys_footprint_mib_before"], 0), _f(e["phys_footprint_mib_after"], 0)))
            elif k == "level":
                P("| %s | %s | LEVEL %s→%s (%s, os %s) | %s | active %s | | | | footprint %s |" % (
                    _f(e.get("t_s"), 2), e.get("tile", ""), e["from"], e["to"], e["source"], e["os_level"], e["to"],
                    e["active_slots"], _f(e["phys_footprint_mib"], 0)))
            elif k == "reclaim":
                P("| %s | %s | reclaim%s | %s | range %s MiB, dirty left %s | | | %s | verified=%s attempts=%s footprint %s |" % (
                    _f(e.get("t_s"), 2), e.get("tile", ""), " (flush)" if e.get("flush") else "", e["level"],
                    _f(e["range_mib"], 0), _f(e["dirty_mib_left"], 1), _f(e["ms"], 0), e["verified"], e["attempts"],
                    _f(e["phys_footprint_mib"], 0)))
            elif k == "resize_refused":
                P("| %s | %s | REFUSED %s | %s | %s→%s | | | | |" % (_f(e.get("t_s"), 2), e.get("tile", ""), e["error"], e["level"],
                                                                 e["from_slots"], e["to_slots"]))
        if p.get("events_dropped") or p.get("timeline_dropped"):
            P("\n(events dropped %s, timeline dropped %s)" % (p.get("events_dropped"), p.get("timeline_dropped")))

    bl = [o for o in shown if o["mode"] in ("bloff", "blon") and o["ev"].get("engine_start") is not None]
    if bl:
        P("\n### Balloon timing (seconds after engine start)\n")
        P("| run | balloon started | ready | stopped | engine end | note |")
        P("|---|---|---|---|---|---|")
        for o in bl:
            ev = o["ev"]
            b = lambda k: _f(ev[k] - ev["engine_start"], 0) if k in ev else "-"
            note = ("balloon never started" if "balloon_never_started" in ev else
                    "balloon died early (mlock failed?)" if "balloon_exit_early" in ev else "")
            P("| %s | %s | %s | %s | %s | %s |" % (o["tag"], b("balloon_start"), b("balloon_ready"), b("balloon_stopped"),
                                                  b("engine_end"), note))


def parse_tag(path):
    tag = os.path.basename(path)[:-5]
    cfg, mode, rep = tag.split("__")
    arm, budget = cfg.split("_")
    return tag, arm, int(budget), mode, int(rep[1:])


def load_run(path, ref):
    """One run JSON -> dict, or {'bad': reason} when it cannot be read."""
    tag, arm, budget, mode, rep = parse_tag(path)
    o = {"tag": tag, "arm": arm, "budget": budget, "mode": mode, "rep": rep}
    try:
        with open(path) as f:
            d = json.load(f)
        r = d["runs"]
        dt = sum(x["stats"]["n_tokens"] - 1 for x in r)
        ds = sum(x["stats"]["decode_s"] for x in r)
        ps = sum(x["stats"].get("prefill_s", 0.0) for x in r)
    except Exception as e:  # truncated / missing keys: the run did not finish
        o["bad"] = "%s: %s" % (type(e).__name__, e)
        return o
    tp = [x.get("target_profile") or {} for x in r]
    complete = bool(d.get("complete"))
    o.update(complete=complete, tps=dt / ds if ds else 0.0, decode_s=ds, tokens=dt,
             par=complete and len(r) == len(ref) and all(x["tokens"] == t["tokens"] for x, t in zip(r, ref)),
             join_share=sum(p.get("low_io_join_ns", 0) for p in tp) / 1e9 / (ds + ps) if ds + ps else 0.0,
             fills=sum(p.get("exact_demand_fills", 0) for p in tp), ready=sum(p.get("exact_ready_hits", 0) for p in tp),
             trace=d.get("expert_trace") or {})
    o.update(wall=sum(x.get("turn_wall_s", 0.0) for x in r), p99=[x.get("p99_ready_batch_gap_ms", 0.0) for x in r],
             turn_tps=[(x["stats"]["n_tokens"] - 1) / x["stats"]["decode_s"] for x in r if x["stats"].get("decode_s")],
             pressure=d.get("pressure"), sysrows=load_sys(path[:-5] + ".sys"), ev=load_events(path[:-5] + ".events"))
    if o["sysrows"]:   # restrict the 1 Hz system samples to the engine's lifetime
        t0, t1 = o["ev"].get("engine_start", 0), o["ev"].get("engine_end", 1e18)
        o["sysrows"] = [x for x in o["sysrows"] if t0 <= x[0] <= t1] or o["sysrows"]
    wp = [p.get("whole_prefetch") for p in tp]
    if wp and all(wp):
        S = lambda k: sum(w[k] for w in wp)
        o["wp"] = dict(issued=S("prefetch_issued"), useful=S("prefetch_useful"), late=S("prefetch_useful_late"),
                       wasted=S("prefetch_wasted"), avoided=S("demand_misses_avoided"), skipcap=S("skipped_cap"),
                       skipsp=S("skipped_nospace"), pre=S("priority_preemptions"), dwait=S("demand_wait_ns") / 1e9,
                       peak=max(w["live_peak"] for w in wp), errs=S("issue_errors"))
        ph = sum(w["prediction"][0]["predicted_hits"] for w in wp)
        ak = sum(w["prediction"][0]["actual_keys"] for w in wp)
        pk = sum(w["prediction"][0]["predicted_keys"] for w in wp)
        o["wp"].update(recall=ph / ak if ak else 0.0, prec=ph / pk if pk else 0.0)
    return o


def load_all(out, ref):
    return [load_run(f, ref) for f in sorted(glob.glob(os.path.join(out, "*__r[0-9].json")))]


def baseline(rows, o):
    """The no-flag run of the same arm/budget (or the mode's own baseline, BASE_OF): same rep when present, else rep 1."""
    for rep in (o["rep"], 1):
        b = rows.get((o["arm"], o["budget"], BASE_OF.get(o["mode"], "off"), rep))
        if b and "bad" not in b:
            return b
    return None


def best_prefetch_8g(runs):
    best = None
    rows = {(o["arm"], o["budget"], o["mode"], o["rep"]): o for o in runs}
    for o in runs:
        if o["budget"] != 8192 or o["rep"] != 1 or not is_prefetch(o["mode"]) or "bad" in o or not o["par"]:
            continue
        b = rows.get((o["arm"], 8192, "off", 1))
        score = o["tps"] / b["tps"] if b and "bad" not in b and b["tps"] else o["tps"]
        if best is None or score > best[0]:
            best = (score, o["arm"], o["mode"])
    return best


def fmt_rel(o, b):
    return "%.3fx" % (o["tps"] / b["tps"]) if b and b["tps"] and o["mode"] != "off" and o["mode"] != "bloff" else "-"


def render(out, ref, have_sim):
    runs = load_all(out, ref)
    good = [o for o in runs if "bad" not in o]
    rows = {(o["arm"], o["budget"], o["mode"], o["rep"]): o for o in good}
    order = lambda o: (o["arm"], o["budget"], o["rep"], o["mode"] != "off", o["mode"])
    L = []
    P = L.append
    P("# Combined M4 matrix: baseline vs prefetch vs expert-trace (whole-expert LRU, 8 IO workers, %d native turns)\n" % len(ref))
    P("Decode tok/s = (sum n_tokens-1)/(sum decode_s). `vs off` = speedup over the no-flag run of the same arm/budget/rep "
      "(rep 1 if absent). Parity = all turn tokens equal the lockstep reference and the run is complete. join% = "
      "low_io_join_ns / (decode_s + prefill_s).\n")
    P("## All runs\n")
    P("| arm | GiB | mode | rep | tok/s | vs off | parity | join% |")
    P("|---|---|---|---|---|---|---|---|")
    for o in sorted(runs, key=order):
        if "bad" in o:
            P("| %s | %d | %s | %d | unreadable JSON (%s) | | | |" % (o["arm"], o["budget"] // 1024, o["mode"], o["rep"], o["bad"]))
            continue
        par = "ok" if o["par"] else ("INCOMPLETE" if not o["complete"] else "DIVERGE")
        P("| %s | %d | %s | %d | %.2f | %s | %s | %.1f%% |" % (o["arm"], o["budget"] // 1024, o["mode"], o["rep"], o["tps"],
                                                           fmt_rel(o, baseline(rows, o)), par, 100 * o["join_share"]))

    pf = sorted([o for o in good if "wp" in o], key=order)
    P("\n## Prefetch counters (sum over turns; recall/prec are lookahead distance 1)\n")
    if pf:
        P("| arm | GiB | mode | rep | issued | useful | late | wasted | wasted% | recall d1 | prec d1 | dwait s | preempt | skip cap/space | peak live |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for o in pf:
            w = o["wp"]
            P("| %s | %d | %s | %d | %d | %d | %d | %d | %.0f%% | %.2f | %.2f | %.2f | %d | %d/%d | %d |" % (
                o["arm"], o["budget"] // 1024, o["mode"], o["rep"], w["issued"], w["useful"], w["late"], w["wasted"],
                100 * w["wasted"] / max(w["issued"], 1), w["recall"], w["prec"], w["dwait"], w["pre"], w["skipcap"],
                w["skipsp"], w["peak"]))
    else:
        P("no prefetch runs")

    tr = sorted([o for o in good if o["trace"]], key=order)
    P("\n## Expert trace writer (trace counts must equal the engine's own counters)\n")
    if tr:
        P("| run | trace bytes (gz) | raw bytes | keys | trace misses / engine fills | trace hits / engine ready hits | closed | write_error |")
        P("|---|---|---|---|---|---|---|---|")
        for o in tr:
            et = o["trace"]
            ok = "ok" if (et.get("misses") == o["fills"] and et.get("hits") == o["ready"]) else "MISMATCH"
            P("| %s | %s | %s | %s | %s / %s | %s / %s (%s) | %s | %s |" % (
                o["tag"], et.get("file_bytes"), et.get("raw_bytes"), et.get("keys"), et.get("misses"), o["fills"],
                et.get("hits"), o["ready"], ok, et.get("closed"), et.get("write_error")))
    else:
        P("no trace runs")

    P("\n## Trace overhead (same binary; trace run vs no-flag run of the same arm/budget/rep)\n")
    P("| arm | GiB | rep | no-flag tok/s | trace tok/s | overhead |")
    P("|---|---|---|---|---|---|")
    any_pair = False
    for o in sorted([o for o in good if o["mode"] == "trace"], key=order):
        b = rows.get((o["arm"], o["budget"], "off", o["rep"]))
        if b and b["tps"]:
            any_pair = True
            P("| %s | %d | %d | %.2f | %.2f | %+.1f%% slower |" % (o["arm"], o["budget"] // 1024, o["rep"], b["tps"], o["tps"],
                                                                  100 * (b["tps"] - o["tps"]) / b["tps"]))
    if not any_pair:
        P("| no matched pair | | | | | |")
    P("\nOverhead is run-to-run noise when it flips sign across arms; the writer does ~1 MB raw per run through zlib level 1 on the decoder thread.")

    pressure_sections(out, good, P)

    reps = {}
    for o in good:
        reps.setdefault((o["arm"], o["budget"], o["mode"]), []).append((o["rep"], o["tps"]))
    multi = {k: v for k, v in reps.items() if len(v) > 1}
    if multi:
        P("\n## Repeat runs (tok/s per rep)\n")
        for k, v in sorted(multi.items()):
            v.sort()
            P("- %s/%dGiB/%s: %s (mean %.2f)" % (k[0], k[1] // 1024, k[2], " / ".join("%.2f" % x for _, x in v),
                                                st.mean(x for _, x in v)))

    P("\n## Verdict flags\n")
    bad = [o["tag"] for o in runs if "bad" in o or not o["par"] or not o["complete"]]
    P("- parity/complete: " + ("all %d runs ok" % len(runs) if runs and not bad else "FAILED or no runs: " + (", ".join(bad) or "none ran")))
    errs = [o["tag"] for o in good if o.get("wp", {}).get("errs")]
    P("- prefetch issue errors: " + ("none" if not errs else ", ".join(errs)))
    badtr = [o["tag"] for o in tr if o["trace"].get("write_error") or not o["trace"].get("closed")]
    mism = [o["tag"] for o in tr if o["trace"].get("misses") != o["fills"] or o["trace"].get("hits") != o["ready"]]
    P("- trace writer: " + ("all closed, no write error" if not badtr else "PROBLEM in " + ", ".join(badtr)) +
      ("" if not mism else "; counter MISMATCH in " + ", ".join(mism)))
    P("- contaminated attempts moved aside: %d" % len(glob.glob(os.path.join(out, "contaminated", "*.json"))))
    P("- runs with a fetcher child in state T (stopped) at start are recorded in <tag>.fetch; check them before trusting a tok/s outlier")

    P("")
    if have_sim:
        P("# policy_sim (calibration gate, then policy sweep; traces recorded without prefetch)\n")
        with open(os.path.join(out, "policy_sim.md")) as f:
            P(f.read())
    else:
        P("# policy_sim not run on the M4 (python3 has no numpy, no trace, or it failed; see policy_sim.err)\n")
        P("Copy back and run locally (artifacts are about 0.3-0.8 MB per trace):\n\n"
          "    scp m4:%s/artifacts.tgz . && tar xzf artifacts.tgz\n"
          "    uv run --with numpy python3 tools/expert_trace/policy_sim.py *__trace__*.xtrace.gz --json-dir .\n" % out)
    return "\n".join(L) + "\n"


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("summary", "best"):
        p = sub.add_parser(name)
        p.add_argument("out")
        p.add_argument("ref")
        if name == "summary":
            p.add_argument("--have-sim", action="store_true")
    a = ap.parse_args(argv)
    with open(a.ref) as f:
        ref = json.load(f)["turns"]
    if a.cmd == "best":
        runs = [o for o in load_all(a.out, ref) if "bad" not in o]
        best = best_prefetch_8g(runs)
        if best:
            print(best[1], best[2])
    else:
        sys.stdout.write(render(a.out, ref, a.have_sim))


if __name__ == "__main__":
    main(sys.argv[1:])
