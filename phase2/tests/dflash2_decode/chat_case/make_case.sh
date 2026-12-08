#!/bin/bash
# Re-runnable: render the one canonical chat case with the C tokenizer/ChatML renderer (m1moe chat --gen-prompt) and write
#   prompt_tokens.json  (same shape as phase2/fixtures/common/prompt_tokens.json, one entry) and receipt.json (inputs, outputs, hashes).
# Then, if `uv` is available, cross-check the ids against the pinned Python Qwen4ChatEncoder (reference_check.py).
#   bash phase2/tests/dflash2_decode/chat_case/make_case.sh [OUT_DIR]     (default OUT_DIR: this directory; give a scratch directory to verify without overwriting)
# The message list is messages.json; nothing here reads or edits a token id by hand. File digests are emitted as plain
# {path, sha256} records (never as path-named or token-named digest keys, which secret scanners mistake for credentials).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../../../.." && pwd); cd "$root"
mkdir -p "${1:-$here}"; dst=$(cd "${1:-$here}" && pwd)
d=$(mktemp -d); trap 'rm -rf -- "$d"' EXIT
make -s -C phase2/tests/tok BUILD="$d" all
"$d/m1moe" chat --messages "$here/messages.json" --gen-prompt --format json > "$d/chat.json"
python3 - "$here" "$d" "$dst" <<'PY'
import hashlib, json, subprocess, sys
here, d, dst = sys.argv[1:4]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
c = json.loads(open(d + "/chat.json").read())
name = "chat_templated_capital"
json.dump({name: {"domain": "chat", "n_tokens": len(c["ids"]), "input_ids": c["ids"]}}, open(dst + "/prompt_tokens.json", "w"), indent=1)
srcs = ["src/main.c", "src/tok/chat.c", "src/tok/chat.h", "src/tok/bpe.c", "src/tok/bpe.h", "src/tok/json.c", "src/tok/util.c", "src/tok/utf8.c", "src/tok/ucd.c",
        "phase2/fixtures/common/tokenizer/tiktoken.model", "phase2/fixtures/common/tokenizer/tokenizer_config.json", "phase2/fixtures/common/tokenizer/encoding_qwen4.py"]
rec = {
    "case": name,
    "purpose": "one genuinely chat-templated prompt: ChatML rendering of one short user message with the assistant generation prefix",
    "command": "m1moe chat --messages phase2/tests/dflash2_decode/chat_case/messages.json --gen-prompt --format json (options not given = renderer defaults: thinking None, effort None -> 'high', preserve None)",
    "messages_sha256": sha(here + "/messages.json"),
    "messages": json.load(open(here + "/messages.json")),
    "rendered_text": c["text"],
    "n_tokens": len(c["ids"]), "input_ids": c["ids"], "trainable": c["trainable"],
    "generation_prefix": "ends with <|im_start|>assistant\\n<think> (token 248068 is the last id); the model's first generated token is the first token of its thinking text",
    "eos_for_run": "generation_config.json eos_token_id [248046, 248044] (--eos config)",
    "m1moe_sha256": sha(d + "/m1moe"),
    "source_files": [{"path": s, "sha256": sha(s)} for s in srcs],
    "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
}
json.dump(rec, open(dst + "/receipt.json", "w"), indent=1, ensure_ascii=False)
print("wrote", dst + "/prompt_tokens.json", "and receipt.json:", len(c["ids"]), "ids")
PY
if command -v uv >/dev/null; then
    uv run --quiet --with tiktoken,numpy,tokenizers,jinja2 python3 "$here/reference_check.py" "$dst"
else
    printf 'uv not found: Python reference cross-check skipped (receipt.json has no reference_check)\n' >&2
fi
