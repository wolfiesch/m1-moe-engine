#!/usr/bin/env python3
"""Wrap the raw dflash2_run artifact for the chat case into the committed receipt: adds the chat-case input identity, the
tested-binary and source hashes (file digests are {path, sha256} records, never token-named keys: secret scanners flag those), and the generated text decoded by the C tokenizer (m1moe decode). Stdlib only.
    python3 wrap_receipt.py RAW.json BUILD_DIR M1MOE_BIN OUT.json --tested-head SHA
Absolute home prefixes in the raw artifact are replaced by $HOME."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("raw"); ap.add_argument("build_dir"); ap.add_argument("m1moe"); ap.add_argument("out")
ap.add_argument("--tested-head", required=True, help="git HEAD at build/run time")
a = ap.parse_args()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
home = str(Path.home())


def scrub(x):
    if isinstance(x, str):
        return x.replace(home, "$HOME")
    if isinstance(x, list):
        return [scrub(v) for v in x]
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items()}
    return x


raw = scrub(json.loads(Path(a.raw).read_text()))
plain, spec = raw["runs"][0], raw["runs"][1]
rc = json.loads((here / "receipt.json").read_text())
text = subprocess.run([a.m1moe, "decode", "--ids", ",".join(map(str, plain["tokens"]))], capture_output=True, check=True, cwd=root).stdout.decode()

sources = []
for pat in ["src/kernels/*.[hm]", "src/kernels/*.metal", "src/runtime/*.[hm]", "src/runtime/*.metal", "src/draft/dflash2*", "src/draft/spec_*", "src/packfmt/*.[ch]",
            "src/cache/budget.[ch]", "src/layer.m", "src/layer.h", "src/engram.[ch]", "include/*.h", "phase2/tests/dflash2_decode/dflash2_run.m", "phase2/tests/dflash2_decode/build_full.sh"]:
    for f in sorted(root.glob(pat)):
        sources.append({"path": str(f.relative_to(root)), "sha256": sha(f)})
b = Path(a.build_dir)
out = {
    "title": "DFlash2 K=7 vs plain greedy on one genuinely ChatML-templated prompt (M5, EOS from generation_config.json)",
    "command": "bash phase2/tests/dflash2_decode/chat_case/run.sh NEW_BUILD_DIR PACK_DIR DFLASH2_DIR OUT.json   # = dflash2_run PACK DFLASH2_DIR OUT.json --prompt-file phase2/tests/dflash2_decode/chat_case/prompt_tokens.json --prompts chat_templated_capital --k 7 --max-new 32 --eos config --repeats 1 --trace",
    "input_receipt": {
        "dir": "phase2/tests/dflash2_decode/chat_case", "receipt": {"path": "phase2/tests/dflash2_decode/chat_case/receipt.json", "sha256": sha(here / "receipt.json")},
        "messages": rc["messages"], "messages_sha256": rc["messages_sha256"], "rendered_text": rc["rendered_text"],
        "n_tokens": rc["n_tokens"], "input_ids": rc["input_ids"], "prompt_file": {"path": "phase2/tests/dflash2_decode/chat_case/prompt_tokens.json", "sha256": sha(here / "prompt_tokens.json")},
        "renderer": "m1moe chat --gen-prompt (src/tok/chat.c ChatML renderer + C tokenizer); ids cross-checked equal to the pinned Python Qwen4ChatEncoder (receipt.json reference_check)",
        "note": "the prompt file was staged under phase2/fixtures/common/chat_case at run time and moved to this directory afterwards; the bytes are identical (same sha256, see options.prompt_file in the raw artifact below)",
    },
    "result": {
        "plain_generated_ids": plain["tokens"], "generated_text": text, "n_generated": plain["stats"]["n_tokens"],
        "stop": "EOS 248046 (<|im_end|>) in both plain and K=7 spec (stats.stop == 1 == SD_STOP_EOS); max-new 32 not reached",
        "first_token_is_eos": plain["tokens"][0] in (248046, 248044),
        "k7_identical_to_plain": bool(spec["identical_to_plain"]), "first_divergence": spec["first_divergence"],
        "accept": {"rounds": spec["stats"]["rounds"], "drafted": spec["stats"]["drafted"], "matched": spec["stats"]["matched"], "matched_hist_0_to_7": spec["stats"]["matched_hist"],
                   "no_draft_rounds": spec["stats"]["no_draft_rounds"], "target_replay_rounds": spec["stats"]["target_replay_rounds"]},
        "wall_s": {"plain_prefill": plain["stats"]["prefill_s"], "plain_decode": plain["stats"]["decode_s"], "spec_prefill": spec["stats"]["prefill_s"], "spec_decode": spec["stats"]["decode_s"],
                   "note": "single run, 24 tokens, loadavg1 %.2f; spec wall includes target tap capture, drafter context ingest (context_s) and propose (propose_s); no speed claim" % spec["loadavg1"]},
    },
    "build": {
        "git_head_at_run": a.tested_head,
        "dflash2_run_sha256": sha(b / "dflash2_run"), "decoder_metallib_sha256": sha(b / "decoder.metallib"), "m1moe_sha256": sha(a.m1moe),
        "sources": sources,
        "note": "binary built from the working tree at git_head_at_run (dirty: dflash2_run.m gained --prompt-file; no listed source was edited after the binary was built)",
    },
    "raw_artifact": raw,
}
Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
print("wrote", a.out)
