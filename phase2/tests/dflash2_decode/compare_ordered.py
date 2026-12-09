#!/usr/bin/env python3
"""Admit matched Sprint3D ordered token/B1 receipts and optional logits/LRU proof."""
import argparse
import json
import math
import struct
from pathlib import Path

TURNS = ("00_chat_tcp_udp", "01_code_py_lru", "02_math_combinatorics", "03_sql_window", "04_chat_tcp_udp_repeat")
PROMPT_SHA = "81a41147b16aed55ba9ab8b10d010ceb304d8a33908810fddcea80d99aeb01fa"
EOS = [248046, 248044]
CAP = 160
MAX_KL = 1e-6


def need(ok, why):
    if not ok:
        raise ValueError(why)


def flag_is(value, expected):
    # NSNumber can encode Objective-C boolean expressions as integers.
    return value is expected or (type(value) is int and value == int(expected))


def check_arm(root, mode, variant, proof):
    need(flag_is(root["complete"], True) and root["exit_code"] == 0, f"{mode}: incomplete receipt")
    need(flag_is(root.get("checkpoint_proof", {}).get("diagnostic_only", False), proof), f"{mode}: unexpected proof mode")
    arm = root["arm"]
    need((arm["mode"], arm["processes"], arm["warmup_runs"], arm["max_decode_batch"]) == (mode, 1, 0, 1)
         and flag_is(arm["ordered_replay"], True), f"{mode}: not ordered canonical B1")
    sprint = root["sprint3d"]
    need(flag_is(sprint["commit_only_lo2"], True) and sprint["target_decode"] == "canonical B1 append"
         and flag_is(root["target_startup"]["heavy_exact"], True), f"{mode}: commit-only/heavy-exact not admitted")
    need(flag_is(root["target_startup"]["seeded"], False) and root["target_options"]["midpoint_gain_mode"] == "calibrated",
         f"{mode}: not the unseeded calibrated target")
    opts = root["options"]
    need((opts["prompt_file_sha256"], opts["max_new"], opts["stop_ids"], opts["repeats"], opts["k"])
         == (PROMPT_SHA, CAP, EOS, 1, [4] if mode == "spec" and variant == "forced" else [0])
         and flag_is(opts["trace"], False),
         f"{mode}: not the pinned ordered options")
    if mode == "spec":
        need(all(flag_is(sprint[key], variant == "adaptive") for key in ("adaptive_k", "adaptive_plain")),
             "spec: wrong adaptive/forced path")
        need((root["draft_identity"] is None) == (variant == "adaptive"), "spec: unexpected draft load")
    runs = root["runs"]
    need(tuple(turn["prompt"] for turn in runs) == TURNS, f"{mode}: wrong prompt order")
    for i, turn in enumerate(runs):
        name = f"{mode} turn {i}"
        ids = turn["tokens"]
        stop = turn["stats"]["stop"]
        n = len(ids)
        token_passes = n - 1
        need((turn["turn"], turn["mode"], turn["prompt_cached_tokens"]) == (i, mode, 0), f"{name}: invalid request state")
        need(n > 0 and n == turn["stats"]["n_tokens"] and turn["stats"]["target_decode_passes"] == token_passes,
             f"{name}: expected one physical append per subsequent ID")
        if not proof:
            need(turn["decode_cycles"] == token_passes
                 and [e["end_count"] for e in turn["ready_events"]] == list(range(1, n + 1)), f"{name}: non-B1 availability")
        expected_stop_ids = [{"index": j, "id": token} for j, token in enumerate(ids) if token in EOS]
        if not proof:
            need(turn["observed_target_stop_ids"] == expected_stop_ids, f"{name}: wrong recorded EOS indices")
        if stop == 1:
            need(1 <= n <= CAP and expected_stop_ids == [{"index": n - 1, "id": ids[-1]}]
                 and turn["finish_reason"] == "stop" and turn["eos_token_id"] == ids[-1], f"{name}: invalid natural EOS")
        else:
            need(stop == 2 and n == CAP and not expected_stop_ids and turn["finish_reason"] == "length"
                 and turn["eos_token_id"] is None, f"{name}: invalid fixed cap stop")
    return runs


def exact_payload(directory, filename, size):
    need(Path(filename).name == filename, "checkpoint artifact must be a relative file name")
    path = directory / filename
    need(path.stat().st_size == size, f"{filename}: wrong payload size")
    return path.read_bytes()


def max_directional_kl(p_raw, q_raw, n):
    p = struct.unpack(f"<{n}f", p_raw)
    q = struct.unpack(f"<{n}f", q_raw)
    need(n > 0 and all(map(math.isfinite, p)) and all(map(math.isfinite, q)), "nonfinite checkpoint logits")
    if p_raw == q_raw:
        return 0.0

    def normalize(xs):
        top = max(xs)
        log_z = math.log(math.fsum(math.exp(x - top) for x in xs))
        return [x - top - log_z for x in xs]

    lp, lq = normalize(p), normalize(q)
    return max(0.0, math.fsum(math.exp(x) * (x - y) for x, y in zip(lp, lq)),
               math.fsum(math.exp(y) * (y - x) for x, y in zip(lp, lq)))


def compare_rows(p, s, dirs, low_slots):
    rows_a, rows_b = p["checkpoint_rows"], s["checkpoint_rows"]
    expected = [i for i in range(len(p["tokens"])) if i <= 16 or i % 32 == 0]
    need([r["decode"] for r in rows_a] == [r["decode"] for r in rows_b] == expected,
         f'{p["prompt"]}: missing or misaligned checkpoints')
    worst = 0.0
    for a, b in zip(rows_a, rows_b):
        i = a["decode"]
        label = f'{p["prompt"]} row {i}'
        for field in ("consumed", "next_id", "vocab", "low_keys", "exact_pread_bytes"):
            need(a[field] == b[field], f"{label}: mismatched {field}")
        need(a["consumed"] == len(p["input_ids"]) + i and a["next_id"] == p["tokens"][i],
             f"{label}: mismatched semantic position or next ID")
        need(0 <= a["low_keys"] <= low_slots, f"{label}: low keys exceed capacity")
        lr_size = a["low_keys"] * 4
        lru = exact_payload(dirs[0], a["low_lru"], lr_size)
        need(lru == exact_payload(dirs[1], b["low_lru"], lr_size), f"{label}: MRU-first keys differ")
        keys = struct.unpack(f'<{a["low_keys"]}I', lru)
        need(len(set(keys)) == len(keys) and all(key < 40 * 256 for key in keys), f"{label}: invalid low key set")
        vocab = a["vocab"]
        need(1 <= vocab <= 1_000_000, f"{label}: invalid vocabulary size")
        kl = max_directional_kl(exact_payload(dirs[0], a["logits"], vocab * 4),
                                exact_payload(dirs[1], b["logits"], vocab * 4), vocab)
        need(kl <= MAX_KL, f"{label}: KL {kl:.9g} exceeds {MAX_KL:g}")
        worst = max(worst, kl)
    return {"checkpoints": len(expected), "max_directional_kl": worst, "committed_lru_identical": True}


def compare(plain, spec, variant, dirs):
    pr, sr = check_arm(plain, "plain", variant, bool(dirs)), check_arm(spec, "spec", variant, bool(dirs))
    if variant == "forced":
        matched = sum(turn["stats"]["matched"] for turn in sr)
        drafted = sum(turn["stats"]["drafted"] for turn in sr)
        need(0 < matched < drafted, "forced spec did not exercise both acceptance and rejection")
    for field in ("pack_id", "target_identity", "hardware", "target_options", "dflash2_source_sha256"):
        need(plain[field] == spec[field], f"arms disagree on {field}")
    need(plain["draft_options"]["budget_reserved_bytes"] == spec["draft_options"]["budget_reserved_bytes"],
         "arms disagree on the draft payload charge")
    need(plain["target_startup"]["low_slot_capacity"] == spec["target_startup"]["low_slot_capacity"],
         "arms disagree on low slab capacity")
    results = []
    for p, s in zip(pr, sr):
        name = p["prompt"]
        need(p["input_ids"] == s["input_ids"], f"{name}: mismatched prompt inputs")
        need(p["tokens"] == s["tokens"] and p["stats"]["stop"] == s["stats"]["stop"],
             f"{name}: mismatched natural output or stop reason")
        if p["target_profile"] is not None or s["target_profile"] is not None:
            for field in ("exact_pread_bytes", "split_low_slots", "split_charged_bytes", "heavy_replay_tiles"):
                need(p["target_profile"][field] == s["target_profile"][field], f"{name}: mismatched {field}")
        result = {"turn": p["turn"], "prompt": name, "n_tokens": len(p["tokens"]), "stop": p["finish_reason"]}
        if dirs:
            result.update(compare_rows(p, s, dirs, plain["target_startup"]["low_slot_capacity"]))
        results.append(result)
    return {"parity": True, "variant": variant, "turns": results,
            "logit_kl_checked": bool(dirs), "latency_nonregression_checked": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plain", type=Path)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--variant", choices=("forced", "adaptive"), default="forced")
    parser.add_argument("--checkpoints", nargs=2, type=Path, metavar=("PLAIN_DIR", "SPEC_DIR"))
    args = parser.parse_args()
    try:
        report = compare(json.loads(args.plain.read_text()), json.loads(args.spec.read_text()),
                         args.variant, args.checkpoints)
    except (OSError, ValueError, KeyError, TypeError) as err:
        parser.exit(1, f"ordered parity not admitted: {err}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
