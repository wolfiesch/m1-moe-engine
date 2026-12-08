# DFlash2 on a genuinely chat-templated prompt (M5, EOS from config)

Receipt: `dflash2-m5-chat-case.json`. One process, one trunk plus the DFlash2 drafter, one prompt, K=7 vs plain greedy, max 32 new tokens, stop ids from `generation_config.json` (`--eos config`: 248046 `<|im_end|>`, 248044), one repeat, trace on. No sweeps, no prompt shopping: the single user message below was chosen once. Workstation GPU correctness only; no speed claim.

## Input (reproducible)

- Message (`phase2/tests/dflash2_decode/chat_case/messages.json`): user, `What is the capital of France? Answer in one short sentence.`
- Rendered by the canonical C ChatML renderer (`m1moe chat --gen-prompt`, defaults: thinking unset, reasoning effort `high`) with the assistant generation prefix; 35 ids, the last is `<think>` (248068):

  `<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n<think>`

- ids `248045,8678,198,24342,286,4879,369,716,310,1496,13,248046,198,248045,846,198,3710,369,279,6511,314,9338,30,21134,303,799,2716,11316,13,248046,198,248045,74455,198,248068` were produced by the renderer, not typed in; the pinned Python `Qwen4ChatEncoder` gives identical text and ids (`chat_case/receipt.json` `reference_check`). Receipt, renderer/tokenizer file sha256 and the command: `chat_case/receipt.json`; regenerate with `bash phase2/tests/dflash2_decode/chat_case/make_case.sh`.
- Re-run on M5: `bash phase2/tests/dflash2_decode/chat_case/run.sh NEW_BUILD_DIR PACK_DIR DFLASH2_DIR OUT.json`, then `chat_case/wrap_receipt.py` for the committed receipt.
- File digests in `chat_case/receipt.json` and in the JSON `input_receipt` / `build` blocks are plain `{path, sha256}` records (the generators emit this form; a secret scanner mistakes path- or token-named digest keys for credentials). The values are the originals; the `build.sources` digests are those of the tree when the tested binary was built, not of today's tree. `input_receipt.receipt.sha256` is the digest of the `receipt.json` in this form.

## Result

- The model did **not** emit EOS first. Plain greedy produced 24 tokens and stopped on `<|im_end|>` (248046), well under max-new 32:
  `The user asks a simple factual question and wants a one-sentence answer.</think>The capital of France is Paris.<|im_end|>`
  (ids in the JSON `result.plain_generated_ids`; text decoded by `m1moe decode`).
- K=7 DFlash2 speculative output is **identical** to plain greedy (24 tokens, same stop, `first_divergence` -1). Nothing is compared against the BF16 source model here; this is spec-vs-plain on the same packed arithmetic.
- 5 verification rounds: 32 drafted, 19 matched (0.59); accepted-per-round histogram (0..7) `0,1,0,1,2,0,0,1`; 0 zero-draft rounds (no tails without a draft); 4 target replay rounds.
- Wall (single run, 24 tokens, load average 3.0, tap capture and drafter ingest included in the spec run): plain 0.85 s prefill + 1.26 s decode; K=7 spec 0.76 s prefill + 1.76 s decode (target verify 1.13 s, propose 0.24 s, resolve 0.40 s, context ingest 0.02 s). 24 tokens do not support a speed claim; the spec run was slower here.
- Memory at the end of the process: Metal allocated 20.9 GB, physical footprint 20.2 GB, peak RSS 15.1 GB (trunk load 19.9 GB, +0.8 GB for DFlash2).

## Identity

- Same pack, DFlash2 checkpoint and draft identity as `dflash2-m5-smoke.md`. Binary `dflash2_run` sha256 and metallib sha256, per-source sha256 and the tested git HEAD (`f2d832bb9...`, working tree dirty: `dflash2_run.m` gained `--prompt-file`, no source edited after the build) are in the JSON `build` block. The target config is the staged `config.json`; the prompt came only from `--prompt-file`.
- MTP was not run on this case. The exact-capacity MTP receipt (`mtp-m5-smoke.json` `capacity_edge_verification_receipt`) used raw, not chat-templated, ids.
