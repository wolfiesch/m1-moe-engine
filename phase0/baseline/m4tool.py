#!/usr/bin/env python3
"""M4 baseline helper (runs ON the M4; stdlib only).

  m4tool.py envsnap --out FILE
  m4tool.py watch   --name N --outdir DIR [guards] -- CMD...      guarded, sampled process runner
  m4tool.py sha256  --out FILE [--expect NAME=HEX ...] PATH...    F_NOCACHE streaming hash

`watch` never touches any process it did not start: the child gets its own session/process
group and only that group is ever signalled.
"""
import argparse
import ctypes
import ctypes.util
import datetime
import fcntl
import hashlib
import json
import os
import re
import signal
import struct
import subprocess
import sys
import time

LIBC = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
F_NOCACHE = 48


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sysctl_raw(name, size=512):
    buf = ctypes.create_string_buffer(size)
    n = ctypes.c_size_t(size)
    if LIBC.sysctlbyname(name.encode(), buf, ctypes.byref(n), None, 0) != 0:
        return None
    return buf.raw[: n.value]


def sysctl_text(name):
    raw = sysctl_raw(name)
    if raw is None:
        return None
    return raw.split(b"\0")[0].decode(errors="replace")


def sysctl_int(name):
    raw = sysctl_raw(name, 8)
    if raw is None:
        return None
    return int.from_bytes(raw[:8] if len(raw) >= 8 else raw, "little", signed=True)


def swap_usage():
    raw = sysctl_raw("vm.swapusage", 64)
    total, avail, used = struct.unpack_from("QQQ", raw, 0)  # xsw_usage
    return {"total_mib": total / 2**20, "free_mib": avail / 2**20, "used_mib": used / 2**20}


def pressure_level():
    raw = sysctl_raw("kern.memorystatus_vm_pressure_level", 4)
    return struct.unpack("i", raw[:4])[0] if raw else None  # 1 normal, 2 warn, 4 critical


def vm_stat():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    m = re.search(r"page size of (\d+) bytes", out)
    d = {"page_size": int(m.group(1)) if m else 16384}
    for line in out.splitlines()[1:]:
        k, _, v = line.partition(":")
        v = v.strip().rstrip(".")
        if v.isdigit():
            d[k.strip().strip('"')] = int(v)
    return d


def free_disk_kib(path):
    s = os.statvfs(path)
    return s.f_bavail * s.f_frsize // 1024


def ps_table():
    out = subprocess.run(["ps", "-Ao", "pid=,pgid=,rss=,command="], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) >= 3 and parts[0].isdigit():
            rows.append((int(parts[0]), int(parts[1]), int(parts[2]), parts[3] if len(parts) > 3 else ""))
    return rows


def vz_rss_kib(rows):
    return sum(r[2] for r in rows if "Virtualization.VirtualMachine" in r[3])


def snapshot(disk_path):
    rows = ps_table()
    return {
        "t": utc(),
        "swap": swap_usage(),
        "pressure_level": pressure_level(),
        "vm_stat": vm_stat(),
        "loadavg": list(os.getloadavg()),
        "disk_avail_kib": free_disk_kib(disk_path),
        "vz_rss_kib": vz_rss_kib(rows),
    }


def sh(cmd, timeout=30, env=None):
    try:
        r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout, env=env)
        return (r.stdout + (("\n[stderr] " + r.stderr) if r.stderr.strip() else "")).strip()
    except Exception as e:  # noqa: BLE001
        return f"[error] {e!r}"


# ---------------------------------------------------------------- envsnap
def lima_homes():
    homes = {os.path.expanduser("~/.lima")}
    for _, _, _, cmd in ps_table():
        m = re.search(r"limactl hostagent --pidfile (\S+)/ha\.pid", cmd)
        if m:
            homes.add(os.path.dirname(m.group(1)))
    return sorted(homes)


def envsnap(a):
    keys = ["machdep.cpu.brand_string", "hw.model", "hw.memsize", "hw.ncpu", "hw.physicalcpu", "hw.logicalcpu",
            "hw.perflevel0.logicalcpu", "hw.perflevel1.logicalcpu", "hw.pagesize", "kern.osproductversion",
            "kern.osversion", "vm.swapusage", "kern.memorystatus_vm_pressure_level", "vm.page_pageable_internal_count",
            "vm.page_pageable_external_count", "iogpu.wired_limit_mb", "vm.global_user_wire_limit"]
    d = {"t": utc(), "host_label": "m4"}
    d["sysctl"] = {k: sh(["sysctl", "-n", k]) for k in keys}
    d["sw_vers"] = sh(["sw_vers"])
    d["uptime"] = sh(["uptime"])
    d["snapshot"] = snapshot("/System/Volumes/Data")
    d["df_data"] = sh(["df", "-h", "/System/Volumes/Data"])
    d["memory_pressure"] = sh("memory_pressure | tail -n 25")
    d["pmset_therm"] = sh("pmset -g therm")
    d["pmset_batt"] = sh("pmset -g batt")
    d["top_by_rss"] = sh("ps -Ao pid,pcpu,pmem,rss,etime,comm -m | head -n 16")
    d["top_by_cpu"] = sh("ps -Ao pid,pcpu,pmem,rss,etime,comm -r | head -n 12")
    rows = ps_table()
    d["virtualization_procs"] = [{"pid": p, "rss_kib": r, "cmd": c.split()[0].rsplit("/", 1)[-1]}
                                  for p, _, r, c in rows if "Virtualization.VirtualMachine" in c]
    d["lima"] = []
    for h in lima_homes():
        env = dict(os.environ, LIMA_HOME=h)
        out = sh(["limactl", "list", "--json"], env=env)
        vms = []
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    j = json.loads(line)
                    vms.append({k: j.get(k) for k in ("name", "status", "vmType", "arch", "cpus", "memory", "disk", "dir")})
                except json.JSONDecodeError:
                    pass
        d["lima"].append({"lima_home": h, "instances": vms, "raw_ok": bool(vms) or out == ""})
    d["docker_procs"] = len([1 for _, _, _, c in rows if "com.docker" in c])
    with open(a.out, "w") as f:
        json.dump(d, f, indent=1)
    print(f"envsnap -> {a.out}")


# ---------------------------------------------------------------- watch
def parse_time_l(text):
    """Parse BSD /usr/bin/time -l output (appended to stderr)."""
    out = {}
    pats = {
        "maximum_resident_set_size_bytes": r"(\d+)\s+maximum resident set size",
        "peak_memory_footprint_bytes": r"(\d+)\s+peak memory footprint",
        "page_reclaims": r"(\d+)\s+page reclaims",
        "page_faults": r"(\d+)\s+page faults",
        "swaps": r"(\d+)\s+swaps",
        "block_input_operations": r"(\d+)\s+block input operations",
        "block_output_operations": r"(\d+)\s+block output operations",
        "voluntary_context_switches": r"(\d+)\s+voluntary context switches",
        "involuntary_context_switches": r"(\d+)\s+involuntary context switches",
    }
    for k, p in pats.items():
        m = re.search(p, text)
        if m:
            out[k] = int(m.group(1))
    m = re.search(r"([\d.]+)\s+real\s+([\d.]+)\s+user\s+([\d.]+)\s+sys", text)
    if m:
        out["real_s"], out["user_s"], out["sys_s"] = (float(x) for x in m.groups())
    return out


VM_COUNTERS = ["Pageins", "Pageouts", "Swapins", "Swapouts", "Compressions", "Decompressions", "Translation faults"]
VM_GAUGES = ["Pages free", "File-backed pages", "Anonymous pages", "Pages stored in compressor",
             "Pages occupied by compressor", "Pages wired down"]


def kill_group(p, grace=15):
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        p.wait(grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()


def watch(a):
    os.makedirs(a.outdir, exist_ok=True)
    base = os.path.join(a.outdir, a.name)
    cmd = list(a.cmd)
    if a.time_l:
        cmd = ["/usr/bin/time", "-l"] + cmd
    pre = snapshot(a.disk_path)
    base_swap = pre["swap"]["used_mib"]
    base_level = pre["pressure_level"] or 1
    out_f = open(base + ".out", "wb")
    err_f = out_f if a.merge else open(base + ".err", "wb")
    t0 = time.time()
    start_utc = utc()
    p = subprocess.Popen(cmd, stdout=out_f, stderr=err_f, stdin=subprocess.DEVNULL, start_new_session=True, cwd=a.cwd)
    state = {"abort": None}

    def on_term(signum, _frame):
        state["abort"] = f"watch received signal {signum}"
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGHUP, on_term)

    samples = open(base + ".samples.jsonl", "w")
    peak_group_rss = 0
    peak_proc_rss = 0
    peak_swap = base_swap
    max_level = base_level
    min_disk = pre["disk_avail_kib"]
    warn_run = crit_run = 0
    timed_out = False
    vm_series = []
    n = 0
    next_tick = time.time()
    last_vm = pre["vm_stat"]
    while p.poll() is None:
        n += 1
        rows = ps_table()
        grp = [r for r in rows if r[1] == p.pid]
        grp_rss = sum(r[2] for r in grp)
        proc_rss = max((r[2] for r in grp), default=0)
        peak_group_rss = max(peak_group_rss, grp_rss)
        peak_proc_rss = max(peak_proc_rss, proc_rss)
        sw = swap_usage()["used_mib"]
        peak_swap = max(peak_swap, sw)
        lvl = pressure_level() or 1
        max_level = max(max_level, lvl)
        disk = free_disk_kib(a.disk_path)
        min_disk = min(min_disk, disk)
        rec = {"t": round(time.time() - t0, 2), "group_rss_kib": grp_rss, "swap_used_mib": round(sw, 1),
               "pressure_level": lvl, "disk_avail_kib": disk, "vz_rss_kib": vz_rss_kib(rows),
               "load1": round(os.getloadavg()[0], 2)}
        if n % 5 == 1:
            vm = vm_stat()
            last_vm = vm
            rec["vm"] = {k: vm.get(k) for k in VM_GAUGES + ["Pageins", "Pageouts", "Swapins", "Swapouts"]}
            vm_series.append(rec["vm"])
        samples.write(json.dumps(rec) + "\n")
        samples.flush()
        crit_run = crit_run + 1 if lvl >= 4 else 0
        warn_run = warn_run + 1 if (lvl >= 2 and base_level < 2) else 0
        reason = None
        if state["abort"]:
            reason = state["abort"]
        elif a.abort_file and os.path.exists(a.abort_file):
            reason = "abort file present (cleanup requested)"
        elif sw - base_swap > a.swap_growth_mib:
            reason = f"swap used grew {sw - base_swap:.0f} MiB > {a.swap_growth_mib} MiB (baseline {base_swap:.0f})"
        elif sw > a.swap_used_max_mib:
            reason = f"swap used {sw:.0f} MiB > absolute cap {a.swap_used_max_mib} MiB"
        elif crit_run >= 2:
            reason = "memory pressure level critical (4) on 2 consecutive samples"
        elif warn_run >= a.warn_samples and sw - base_swap >= a.warn_swap_growth_mib:
            reason = (f"memory pressure level >= warn (2) for {warn_run} consecutive samples with swap +{sw - base_swap:.0f} MiB "
                      f"(baseline level {base_level}, swap {base_swap:.0f} MiB)")
        elif disk / 1048576 < a.min_free_gib:
            reason = f"free disk {disk / 1048576:.1f} GiB < {a.min_free_gib} GiB"
        elif a.timeout and time.time() - t0 > a.timeout:
            timed_out = True
            reason = f"timeout {a.timeout}s"
        if reason:
            state["abort"] = reason
            kill_group(p)
            break
        next_tick += a.interval
        delay = next_tick - time.time()
        if delay > 0:
            try:
                p.wait(delay)
            except subprocess.TimeoutExpired:
                pass
        else:
            next_tick = time.time()
    rc = p.wait()
    wall = time.time() - t0
    samples.close()
    out_f.close()
    if err_f is not out_f:
        err_f.close()
    post = snapshot(a.disk_path)
    time_text = ""
    try:
        time_text = open(base + (".out" if a.merge else ".err"), errors="replace").read()[-6000:]
    except OSError:
        pass
    deltas = {k: post["vm_stat"].get(k, 0) - pre["vm_stat"].get(k, 0) for k in VM_COUNTERS}
    gauges = {}
    for k in VM_GAUGES:
        vals = [v.get(k) for v in vm_series if v.get(k) is not None] + [pre["vm_stat"].get(k), post["vm_stat"].get(k)]
        vals = [v for v in vals if v is not None]
        if vals:
            gauges[k] = {"pre": pre["vm_stat"].get(k), "post": post["vm_stat"].get(k), "min": min(vals), "max": max(vals)}
    ps = pre["vm_stat"]["page_size"]
    receipt = {
        "name": a.name, "argv": cmd, "cwd": a.cwd, "start_utc": start_utc, "end_utc": utc(),
        "wall_s": round(wall, 2), "returncode": rc, "aborted": bool(state["abort"]),
        "abort_reason": state["abort"], "timed_out": timed_out, "samples": n, "interval_s": a.interval,
        "guard": {"swap_growth_mib": a.swap_growth_mib, "swap_used_max_mib": a.swap_used_max_mib,
                  "pressure": f"abort if level>=4 on 2 consecutive samples, or level>=2 on {a.warn_samples} consecutive samples while swap used is up >= {a.warn_swap_growth_mib} MiB over baseline (baseline<2 only)",
                  "min_free_disk_gib": a.min_free_gib, "timeout_s": a.timeout},
        "peak_group_rss_mib": round(peak_group_rss / 1024, 1), "peak_single_proc_rss_mib": round(peak_proc_rss / 1024, 1),
        "swap_used_mib": {"pre": round(base_swap, 1), "peak": round(peak_swap, 1), "post": round(post["swap"]["used_mib"], 1),
                          "total_post": round(post["swap"]["total_mib"], 1)},
        "pressure_level": {"pre": pre["pressure_level"], "max_sampled": max_level, "post": post["pressure_level"]},
        "disk_avail_gib": {"pre": round(pre["disk_avail_kib"] / 1048576, 2), "min": round(min_disk / 1048576, 2),
                           "post": round(post["disk_avail_kib"] / 1048576, 2)},
        "loadavg": {"pre": pre["loadavg"], "post": post["loadavg"]},
        "vz_rss_mib": {"pre": round(pre["vz_rss_kib"] / 1024, 1), "post": round(post["vz_rss_kib"] / 1024, 1)},
        "vm_stat_page_size": ps, "vm_counter_deltas": deltas, "vm_gauges_pages": gauges,
        "time_l": parse_time_l(time_text) if a.time_l else None,
    }
    with open(base + ".receipt.json", "w") as f:
        json.dump(receipt, f, indent=1)
    print(f"[watch:{a.name}] rc={rc} aborted={receipt['aborted']} reason={state['abort']} wall={wall:.1f}s "
          f"peakRSS={receipt['peak_group_rss_mib']}MiB swap {receipt['swap_used_mib']}", flush=True)
    return 99 if state["abort"] else rc


# ---------------------------------------------------------------- sha256
def sha256_files(a):
    expect = dict(e.split("=", 1) for e in a.expect)
    results, bad = [], 0
    for path in a.paths:
        t0 = time.time()
        h = hashlib.sha256()
        size = 0
        fd = os.open(path, os.O_RDONLY)
        try:
            fcntl.fcntl(fd, F_NOCACHE, 1)
            while True:
                b = os.read(fd, 8 << 20)
                if not b:
                    break
                h.update(b)
                size += len(b)
        finally:
            os.close(fd)
        name = os.path.basename(path)
        hx = h.hexdigest()
        r = {"file": name, "bytes": size, "sha256": hx, "seconds": round(time.time() - t0, 1)}
        if name in expect:
            r["expected"] = expect[name]
            r["match"] = expect[name] == hx
            bad += 0 if r["match"] else 1
        results.append(r)
        print(json.dumps(r), flush=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=1)
    return 3 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd_name", required=True)
    e = sub.add_parser("envsnap")
    e.add_argument("--out", required=True)
    w = sub.add_parser("watch")
    w.add_argument("--name", required=True)
    w.add_argument("--outdir", required=True)
    w.add_argument("--cwd", default=None)
    w.add_argument("--timeout", type=float, default=0)
    w.add_argument("--interval", type=float, default=1.0)
    w.add_argument("--disk-path", default="/System/Volumes/Data")
    w.add_argument("--swap-growth-mib", type=float, default=1024)
    w.add_argument("--warn-samples", type=int, default=120)
    w.add_argument("--warn-swap-growth-mib", type=float, default=256)
    w.add_argument("--swap-used-max-mib", type=float, default=8192)
    w.add_argument("--min-free-gib", type=float, default=8)
    w.add_argument("--abort-file", default=None)
    w.add_argument("--time-l", action="store_true")
    w.add_argument("--merge", action="store_true", help="stderr into the .out file")
    w.add_argument("cmd", nargs=argparse.REMAINDER)
    s = sub.add_parser("sha256")
    s.add_argument("--out", required=True)
    s.add_argument("--expect", action="append", default=[])
    s.add_argument("paths", nargs="+")
    a = ap.parse_args()
    if a.cmd_name == "envsnap":
        envsnap(a)
        return 0
    if a.cmd_name == "watch":
        if a.cmd and a.cmd[0] == "--":
            a.cmd = a.cmd[1:]
        return watch(a)
    return sha256_files(a)


if __name__ == "__main__":
    sys.exit(main())
