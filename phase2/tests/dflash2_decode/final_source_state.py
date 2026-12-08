#!/usr/bin/env python3
"""Add/refresh `build.final_source_state` in a smoke receipt: compares the sha256 of every source named in the receipt's
`build` block (the TESTED snapshot, hashed when the binary was built) with the files as they are now (FINAL), and records
whether each is tracked and whether the work tree differs from HEAD. Re-run after the tree moves:
    python3 phase2/tests/dflash2_decode/final_source_state.py phase2/results/mtp-m5-smoke.json
    python3 phase2/tests/dflash2_decode/final_source_state.py phase2/results/dflash2-m5-smoke.json
Stdlib only; the receipt's formatting (indent 1, trailing newline or not) is preserved."""
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[3]


def git(*a, text=True):
    return subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=text)


def main(path):
    p = Path(path)
    raw = p.read_text()
    j = json.loads(raw)
    b = j["build"]
    tested = b.get("source_sha256") or b["sources_sha256"]
    head = git("rev-parse", "HEAD").stdout.strip()
    files, counts = {}, {"same_as_tested": 0, "changed_since_tested": 0, "missing": 0, "tracked": 0, "untracked": 0, "worktree_differs_from_head": 0}
    for rel in sorted(tested):
        f = root / rel
        cur = hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None
        tracked = git("ls-files", "--error-unmatch", "--", rel).returncode == 0
        e = {"tested_sha256": tested[rel], "current_sha256": cur, "git": "tracked" if tracked else "untracked"}
        if cur is None:
            e["state"] = "missing"
        else:
            e["state"] = "same_as_tested" if cur == tested[rel] else "changed_since_tested"
        if tracked and cur is not None:
            e["worktree_vs_head"] = "modified" if git("diff", "--quiet", "HEAD", "--", rel).returncode else "clean"
            blob = git("show", f"HEAD:{rel}", text=False)
            e["head_blob_equals_tested"] = blob.returncode == 0 and hashlib.sha256(blob.stdout).hexdigest() == tested[rel]
            counts["worktree_differs_from_head"] += e["worktree_vs_head"] == "modified"
        counts["missing" if cur is None else e["state"]] += 1
        counts["tracked" if tracked else "untracked"] += 1
        files[rel] = e
    b["final_source_state"] = {
        "tool": "phase2/tests/dflash2_decode/final_source_state.py",
        "checked_on": datetime.date.today().isoformat(),
        "checked_at_git_head": head,
        "tested_snapshot": {"git_head": b.get("git_head"), "dirty_list_at_build": b.get("git_status_of_listed_sources", "not recorded; see build.note")},
        "meaning": "tested_sha256 = bytes compiled into the tested binary (identity of the TESTED snapshot, a dirty tree on tested_snapshot.git_head); current_sha256 = the file now; "
                   "head_blob_equals_tested = the committed blob at checked_at_git_head is byte-identical to the tested file. The receipt's results apply to the tested bytes only.",
        "counts": counts, "files": files,
    }
    out = json.dumps(j, indent=1, ensure_ascii=False) + ("\n" if raw.endswith("\n") else "")
    p.write_text(out)
    print(path, head[:7], counts)
    for rel, e in files.items():
        if e["state"] != "same_as_tested" or e["git"] != "tracked" or e.get("worktree_vs_head") == "modified":
            print("  ", rel, e["state"], e["git"], e.get("worktree_vs_head", ""))


main(sys.argv[1])
