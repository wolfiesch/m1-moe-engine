#!/bin/bash
# Re-runnable M5 entrypoint: build the DFlash2 + target driver into a NEW directory and run the one chat-templated case,
# DFlash2 K=7 speculative vs plain greedy, max 32 new tokens, stop ids from generation_config.json, one repeat, trace on.
# Needs the staged pack and DFlash2 directories; holds one trunk (~20 GB Metal): run ONE GPU process at a time.
#   bash phase2/tests/dflash2_decode/chat_case/run.sh NEW_BUILD_DIR PACK_DIR DFLASH2_DIR OUT.json
# OUT.json is the raw driver artifact; wrap_receipt.py turns it into the committed receipt (adds identity + decoded text).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
if [[ $# != 4 ]]; then printf 'usage: bash %s NEW_BUILD_DIR PACK_DIR DFLASH2_DIR OUT.json\n' "$0" >&2; exit 2; fi
bash phase2/tests/dflash2_decode/build_full.sh "$1"
"$1/dflash2_run" "$2" "$3" "$4" --prompt-file phase2/tests/dflash2_decode/chat_case/prompt_tokens.json --prompts chat_templated_capital \
    --k 7 --max-new 32 --eos config --repeats 1 --trace
