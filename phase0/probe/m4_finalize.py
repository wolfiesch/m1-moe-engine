#!/usr/bin/env python3
"""Assemble results/m4-probe.json and results/m4-cohorts.json from the raw M4 run outputs + receipts, and verify arithmetic.

usage: m4_finalize.py RESULTS_DIR FILE_BYTES PROBE_TIMEOUT_S COHORT_TIMEOUT_S SEED COHORTS WARMUPS
Inputs (written by run_m4.sh): results/m4-probe.raw.json, results/m4-cohorts.raw.json, results/m4-receipts/*.
Nothing here is hardcoded about the host: cores come from system_profiler (cross-checked with IORegistry), the peak GPU clock
from the IORegistry pmgr DVFS table; either is None if not observable.
"""
import json, os, re, struct, sys

R, FILE_BYTES, PTO, CTO, SEED, COH, WARM = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
RR = f"{R}/m4-receipts"


def rd(n): return open(f"{RR}/{n}").read()


# ---------- host facts
sysct = dict(l.split(": ", 1) for l in rd("host_sysctl.txt").splitlines() if re.match(r"^[a-z0-9_.]+: ", l))
sp = json.loads(rd("system_profiler_gpu.json"))[0]
gpu_cores_sp = int(sp["sppci_cores"])
m = re.search(r'"gpu-core-count" = (\d+)', rd("ioreg_agx.txt"))
gpu_cores_io = int(m.group(1)) if m else None
assert gpu_cores_io in (None, gpu_cores_sp), (gpu_cores_sp, gpu_cores_io)

gpu_table, gpu_max_mhz, gpu_src = None, None, None
for l in rd("ioreg_pmgr_voltage_states.txt").splitlines():
    mm = re.search(r'"voltage-states9" = <([0-9a-f]+)>', l)
    if mm:
        b = bytes.fromhex(mm.group(1))
        ents = [struct.unpack("<II", b[i:i + 8]) for i in range(0, len(b), 8)]  # (freq Hz, voltage mV)
        gpu_table = [(f / 1e6, v) for f, v in ents]
        gpu_max_mhz = int(round(max(f for f, _ in ents) / 1e6))
        gpu_src = "IORegistry AppleARMIODevice pmgr 'voltage-states9' (16 DVFS entries, freq Hz + voltage mV; table identity = GPU per community tools asitop/macmon convention, not confirmed via powermetrics); max OPP, not instantaneous"
fam = json.loads(rd("metal_family.json"))

# ---------- file-size sampler / cleanup evidence
def sizes(name):
    rows = [tuple(map(int, l.split())) for l in rd(f"{name}_sizes.txt").splitlines() if l.strip()]
    return {"samples": len(rows), "max_observed_bytes": max((s for _, s, _ in rows), default=0),
            "min_free_kib_observed": min((f for _, _, f in rows), default=None)}


def rc(name): return dict(re.findall(r"(\w+)=(\d+)", rd(f"{name}_rc.txt")))


post = rd("post_state.txt").splitlines()
assert "REMOVED" in post, post
pre_df = rd("pre_state.txt").splitlines()[0]
sha = {l.split()[1]: l.split()[0] for l in rd("build_remote_sha256.txt").splitlines() if re.match(r"^[0-9a-f]{64}  ", l)}
cc = rd("build_remote_sha256.txt").splitlines()[0]
remote_dir = rd("remote_dir.txt").strip()


def avail_kib(df): return int(df.split()[3])


common = {
    "label": "m4-mac", "ssh_alias": "m4", "hostname": sysct.get("hostname", rd("host_sysctl.txt").splitlines()[1]),
    "chip": sysct["machdep.cpu.brand_string"], "hw_model": sysct["hw.model"], "macos": sysct["kern.osproductversion"], "macos_build": sysct["kern.osversion"],
    "ram_bytes": int(sysct["hw.memsize"]), "ncpu": int(sysct["hw.ncpu"]), "perf_cores": int(sysct["hw.perflevel0.logicalcpu"]), "eff_cores": int(sysct["hw.perflevel1.logicalcpu"]),
    "gpu_cores": gpu_cores_sp, "gpu_cores_source": "system_profiler SPDisplaysDataType sppci_cores" + (" (matches IORegistry AGXAccelerator gpu-core-count)" if gpu_cores_io else ""),
    "gpu_max_clock_mhz": gpu_max_mhz, "gpu_max_clock_source": gpu_src,
    "gpu_dvfs_table_mhz_mv": gpu_table,
    "metal": {"system_profiler_metal_support": sp.get("spdisplays_mtlgpufamilysupport"), **fam},
    "compiler": cc, "source_sha256": {k: v for k, v in sha.items() if k.endswith((".m", ".c"))}, "binary_sha256": {k: v for k, v in sha.items() if not k.endswith((".m", ".c"))},
    "remote_temp_dir": remote_dir.replace(os.path.expanduser("~"), "~"),
}

# ---------- probe
p = json.load(open(f"{R}/m4-probe.raw.json"))
assert p["host"] == "m4-mac" and p["chip"] == common["chip"]
ps, pf = sizes("probe"), None
probe_receipt = {
    **common, "protocol": "m1probe.m unchanged measurement code; same args as M1: scratch_dir out.json 1500000000",
    "file_bytes_requested": FILE_BYTES, "file_bytes_max_observed_on_disk": ps["max_observed_bytes"], "file_size_sampler": ps,
    "iterations": {"pread": "per QD: >=3.0 s and >=400 reads (expert QD1,2,4,8,16; 4 KiB QD1,4,8)", "matvec": "10 warmups + 40 timed reps per variant (A,B)",
                   "sync": "2000 timed iterations after 200 warmups, 4 methods", "gpu_under_io": "3 alternating rounds x 60 matvec reps (idle / 8 pread threads)", "cold_check": "300 offsets read twice QD1 F_NOCACHE"},
    "cold_warm": "Timed reads used F_NOCACHE; the buffered reread was a control. GPU tests had warmups. Serial sync iterations do not establish a cold GPU state.",
    "timeout_s": PTO, "exit": rc("probe"), "run_log": "m4-receipts/probe_run.log",
    "temp_file_removed_by_program": "probe.bin removed" in rd("probe_file_removed.txt"),
    "load": {"start_file": "m4-receipts/probe_start.txt", "end_file": "m4-receipts/probe_end.txt", "load_avg_at_start": p["load_avg_at_start"]},
    "note_shared_host": "M4 is the owner's shared MacBook Pro (Mac16,8) with other user activity; a user cache cleanup was running concurrently during these runs (not touched by this work); see m4-receipts/power_load_pre.txt for processes/battery/thermal state",
}
out = {k: p[k] for k in ("host", "date", "macos", "chip", "ram_gb", "load_avg_at_start", "notes")}
out["gpu_cores"] = common["gpu_cores"]
out["gpu_max_clock_mhz"] = common["gpu_max_clock_mhz"]
for k in ("pread_expert", "pread_4k", "metal_q4_matvec", "gpu_cpu_sync", "gpu_under_io"): out[k] = p[k]
# The raw benchmark's timing label omits command-buffer construction and encoding.
out["metal_q4_matvec"]["method"] = out["metal_q4_matvec"]["method"].replace("commit+waitUntilCompleted", "command-buffer creation through waitUntilCompleted")
out["notes"] = [n.replace("commit->waitUntilCompleted", "command-buffer creation through waitUntilCompleted") for n in out["notes"]]
out["receipt"] = probe_receipt
json.dump(out, open(f"{R}/m4-probe.json", "w"), indent=1)

# ---------- cohorts
c = json.load(open(f"{R}/m4-cohorts.raw.json"))
cs = sizes("cohort")
rcpt = c["receipt"]
assert rcpt["host"] == "m4-mac" and rcpt["file_bytes"] == FILE_BYTES, (rcpt["host"], rcpt["file_bytes"])
post_all = "\n".join(post)
rcpt.update({k: common[k] for k in ("gpu_cores", "gpu_max_clock_mhz", "gpu_max_clock_source", "metal", "macos_build")})
rcpt["cleanup"].update({
    "remote_dir": common["remote_temp_dir"], "temp_file_max_observed_bytes": cs["max_observed_bytes"], "file_size_sampler": cs,
    "data_file_removed_by_program_verified": "cohort.bin removed" in rd("cohort_file_removed.txt"),
    "disk_before_probe_df_line": pre_df, "disk_before_cohort_df_line": rd("cohort_pre_state.txt").splitlines()[0],
    "remote_dir_removed": "REMOVED" in post, "disk_after_df_line": post[2], "avail_kib_before_probe": avail_kib(pre_df), "avail_kib_after": avail_kib(post[2]),
    "note": "free-space deltas include a concurrent user cache cleanup on the host (not performed by this work); see m4-receipts/post_state.txt",
})
rcpt.update({"timeout_s": CTO, "exit": rc("cohort"), "run_log": "m4-receipts/cohort_run.log", "source_sha256_note": "COHORT_*_SHA env from run_m4.sh; binary built with -DFILE_BYTES=%dull" % FILE_BYTES,
             "cold_warm": "F_NOCACHE writes/reads; 30 warmup cohorts per row discarded then 300 measured; file re-created after buffered control",
             "protocol": "cohort.c same args as M1: seed 20261208, 300 cohorts/row, 30 warmups; ONLY difference: file 1,500,000,000 B (M1 cohorts used 1,073,741,824 B)"})
json.dump(c, open(f"{R}/m4-cohorts.json", "w"))

# ---------- arithmetic verification
chk = []
def ok(name, cond, detail=""):
    chk.append((name, bool(cond), detail)); assert cond, (name, detail)

ok("gpu cores cross-check", gpu_cores_io in (None, gpu_cores_sp), f"{gpu_cores_sp} vs {gpu_cores_io}")
ok("probe file size on disk == requested", ps["max_observed_bytes"] == FILE_BYTES, ps)
ok("cohort file size on disk == requested", cs["max_observed_bytes"] == FILE_BYTES, cs)
ok("cohort counts", rcpt["measured_cohorts"] == {"expert": 8 * COH, "k4": 3 * COH, "serial8": COH} and rcpt["warmup_cohorts_total"] == 11 * WARM, rcpt["measured_cohorts"])
for grp in ("expert", "k4"):
    for row in c[grp]:
        s = row["samples_us"]; srt = sorted(s)
        ok(f"{grp} qd{row['qd']} n", len(s) == COH)
        ok(f"{grp} qd{row['qd']} mean", abs(sum(s) / len(s) - row["batch_us_mean"]) <= 0.06, (sum(s) / len(s), row["batch_us_mean"]))
        ok(f"{grp} qd{row['qd']} p90", srt[int(0.9 * (len(s) - 1) + 0.5)] == row["batch_us_p90"])
ser = c["serial8"]["samples_us"]; ok("serial8 n/mean", len(ser) == COH and abs(sum(ser) / COH - c["serial8"]["batch_us_mean"]) <= 0.06)
for grp, b in (("pread_expert", p["pread_expert"]["bytes"]), ("pread_4k", p["pread_4k"]["bytes"])):
    for r in p[grp]["rows"]:
        ok(f"{grp} qd{r['qd']} lat order", r["lat_us_p50"] <= r["lat_us_p90"] <= r["lat_us_p99"] and r["reads"] >= 400)
        # Little's law: throughput ~= qd * bytes / mean latency (probe measures wall-time latency per read)
        est = r["qd"] * b / (r["lat_us_mean"] * 1e-6) / 1e9
        ok(f"{grp} qd{r['qd']} gbps ~ qd*bytes/mean_lat", abs(est - r["gbps"]) / r["gbps"] < 0.15, (round(est, 4), r["gbps"]))
mv = p["metal_q4_matvec"]; mA, mB = re.search(r"variant A ([\d.]+) GB/s, variant B ([\d.]+) GB/s", mv["method"]).groups()
ok("matvec best = max(A,B)", abs(max(float(mA), float(mB)) - mv["gbps_effective"]) <= 0.06, (mA, mB, mv["gbps_effective"]))
ok("matvec bytes", 640 * mv["matrix_bytes"] == 377487360)
g = p["gpu_under_io"]; ok("slowdown = idle/loaded", abs(g["matvec_gbps_idle"] / g["matvec_gbps_with_pread_qd8"] - g["slowdown_ratio"]) < 0.01, g)
sy = p["gpu_cpu_sync"]; ok("sync percentile order", sy["us_p50"] <= sy["us_p90"] <= sy["us_p99"] and sy["empty_cb"]["us_p50"] <= sy["empty_cb"]["us_p99"])
ok("gpu clock table max", gpu_max_mhz == max(f for f, _ in gpu_table) if gpu_table else True)
json.dump([{"check": n, "pass": o, "detail": d} for n, o, d in chk], open(f"{RR}/arithmetic_checks.json", "w"), indent=1, default=str)
print(f"{len(chk)} arithmetic checks passed; gpu_cores={gpu_cores_sp} gpu_max_clock_mhz={gpu_max_mhz}")

# ---------- publish hygiene: no identity-revealing absolute home paths in committed artifacts
home_prefix = re.compile(r"/Users/[^/\s]+")
for root, _, files in os.walk(RR):
    for fn in files:
        pth = os.path.join(root, fn)
        with open(pth) as fh:
            t = fh.read()
        text = home_prefix.sub("~", t)
        if fn == "power_load_pre.txt":
            text = re.sub(r"(?i)\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b", "<redacted>", text)
        if text != t:
            with open(pth, "w") as fh:
                fh.write(text)
for fn in ("m4-probe.json", "m4-cohorts.json", "m4-probe.raw.json", "m4-cohorts.raw.json"):
    with open(f"{R}/{fn}") as fh:
        t = fh.read()
    if home_prefix.search(t):
        with open(f"{R}/{fn}", "w") as fh:
            fh.write(home_prefix.sub("~", t))
