# MTP + target speculative decode: M5 workstation smoke

Scope: correctness witness on the M5 Pro workstation (Mac17,9, 64 GiB = 68719476736 bytes, macOS 26.5.1). The `decode_s` figures are single, noisy, shared-workstation wall times
with no repeats; they are **not** a speed claim and nothing here was run on M4. Machine-readable receipts: `mtp-m5-smoke.json`.

## What ran

Real GPU work: target trunk prefill (32-token tiles), single-token plain greedy, and speculative greedy where the MTP head (Metal, real MTP weights) proposes up to K drafts
(chain steps + tile ingest of committed target hidden states) and the target verifies them in one multi-token pass with state rollback / replay. Greedy, fixed 32 new tokens, no EOS stop.
Pass criterion: speculative token sequence is bit-identical to plain greedy on the same decoder.

Driver: `phase2/tests/mtp_decode/mtp_run.m`; build `bash phase2/tests/mtp_decode/build_full.sh NEW_DIR`; run
`NEW_DIR/mtp_run PACK MTP_DIR OUT.json --prompts chat_status,math_quadratic,code_debounce --k 1,3 --max-new 32` (exit 0 identical, 3 divergence, 1 error).
Host-only logic tests: `bash phase2/tests/mtp_decode/build.sh NEW_DIR && NEW_DIR/test_runner` (2940 cases, 41762 checks, 0 failures at the final source state).

## Identity

- **Tested snapshot** (what the numbers apply to): git HEAD `ab3a3f9161cb0a47ac40e12b16163b353b672b42` plus a dirty working tree. At build time the MTP/spec sources were untracked or modified on top of that HEAD; the exact list is `build.git_status_of_listed_sources` and the compiled bytes are `build.source_sha256` (per-file sha256) in the JSON.
- **Final source state** (not what was tested): `build.final_source_state` in the JSON compares each tested hash with the file now, plus its tracked/untracked state and whether the work tree differs from HEAD, at the `checked_at_git_head` recorded there (`python3 phase2/tests/dflash2_decode/final_source_state.py phase2/results/mtp-m5-smoke.json` refreshes it). As of that check every listed source is tracked and committed (work tree equals HEAD); 5 of them differ from the tested bytes: `phase2/tests/mtp_decode/mtp_run.m`, `src/draft/mtp.h`, `src/draft/mtp.m`, `src/kernels/moe.h`, `src/runtime/edges.m`
  (including the `Q4MTP` constructor `initWithDecoder:mtpDirectory:library:config:error:` no longer taking `packDirectory`, with `mtp_run.m` updated to match). Those later edits were not re-run on the GPU for this receipt; the results above apply to the tested bytes only.
- Toolchain: Apple clang 21.0.0 (clang-2100.1.1.101), Apple metal 32023.883, `-std=c11 -fobjc-arc -O2 -Wall -Wextra -Werror`, `metal -std=metal3.0 -O3 -fno-fast-math`.
- Pack `8efc6d133ee4afebcfb5b526ab2cf6c7`, MTP dir `mtp-e45bb952` (draft revision `e45bb952...`); `mtp.safetensors` sha256 `75fe392e...` (full value in JSON `mtp_artifact_sha256`).
- Smoke binary `mtp_run` sha256 `6b0ec448...ac14`, metallib `395e86ce...151b`. **Pre-fix note:** it was built before the `Q4MTP` chain-speculation-window fix
  (`mtp.m` `MIN(8, capacity - length)`) and with a runner-side draft-capacity slack of +8 that was later removed. Its exact sources are not recoverable; the hash is its identity.
- Verification binary (final sources: no draft-capacity slack, chain-window fix included) `mtp_run` sha256 `6cfaa9c5...28ee`, metallib `ad889650...a24af`; full values and per-source sha256 in the JSON `build` block.

## Smoke results (32 new tokens, prompt 147/161/175 tokens)

All 6 speculative sequences identical to plain greedy (`first_divergence = -1`).

| prompt | K | drafted | matched | verify passes (rounds) | target replay rounds | prefill / decode passes | decode_s (plain) |
|---|---|---|---|---|---|---|---|
| chat_status | 1 | 19 | 11 | 20 | 8 | 5 / 20 | 2.14 (1.70) |
| chat_status | 3 | 35 | 19 | 12 | 7 | 5 / 12 | 2.33 (1.70) |
| math_quadratic | 1 | 16 | 15 | 16 | 1 | 6 / 16 | 1.50 (1.72) |
| math_quadratic | 3 | 28 | 21 | 10 | 4 | 6 / 10 | 1.91 (1.72) |
| code_debounce | 1 | 22 | 9 | 22 | 13 | 6 / 22 | 2.72 (1.82) |
| code_debounce | 3 | 53 | 12 | 19 | 17 | 6 / 19 | 3.97 (1.82) |

Plain baseline: 31 single-token decode passes per prompt. Totals: K1 matched 35 / drafted 57 (rounds 58); K3 matched 52 / drafted 116 (rounds 41).

K1 verify passes (58) exceed drafted tokens (57) by one: `chat_status` K1 has 20 rounds but 19 drafts because the final round has no draft (the last token is produced by a
verify pass of the pending token alone). `matched_hist` counts draft-carrying rounds only (K1: 22 zero-match + 35 one-match = 57), so `rounds = sum(matched_hist) + no_draft_rounds`.
The `no_draft_rounds` counter was added after the smoke binary was built; it appears in the verification receipt below, not in the smoke JSON.

Memory (Metal allocated bytes): after trunk load 19916587008 (18.55 GiB); after MTP load 20424065024 (19.02 GiB); MTP increment 507478016 bytes (0.47 GiB).
Load: trunk 4.48 s, MTP 1.12 s (warm page cache; the first cold run of the 18.55 GiB pack took about 12 minutes of expert page-in).

Speculation was slower than plain on all K3 prompts and on K1 chat/code in this run; only math K1 was faster, with high draft acceptance. This is one unrepeated sample on a shared machine and says nothing
about expected speed on other hardware.

## Capacity-edge verification (final source build)

`mtp_run ... --prompts ml_ar --k 1,3,7 --max-new 8 --trace` on the shortest prompt (134 tokens, target capacity = prompt + new tokens exactly, so the speculation window runs into the capacity limit).
Exit 0; K1/K3/K7 all identical to plain greedy (`first_divergence = -1`); rounds 5/4/4, each with one no-draft final round (`no_draft_rounds = 1`; K1 drafted 4 so 5 = 4 + 1). Both target and draft capacity equal prompt length + 8 new
tokens exactly, so the last rounds' speculation windows end at the capacity limit; draft-state chain rows were dropped after rejection (chain steps 0/6/11). Full per-round trace in `capacity_edge_verification_receipt.runs[].rounds_trace`.

## Caveats

- Correctness witness for three prompts + one capacity-edge prompt at greedy, 8-32 tokens; no long-horizon, sampling, or EOS coverage.
- Divergence versus the source BF16 model is not measured here: both plain and speculative paths use the same packed 4-bit target arithmetic, so this proves speculation preserves the packed-target greedy sequence, not source fidelity.
- Plain vs speculative `decode_s` ratios are not comparable across machines or loads (`loadavg1` per run is recorded).
