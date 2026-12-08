# DFlash2 + target speculative decode: M5 workstation smoke

Scope: correctness witness on the M5 Pro workstation (Mac17,9, 64 GiB, macOS 26.5.1), one trunk process, one run each, shared machine (load average 2.9-3.5). `decode_s` figures are single noisy wall times
with no repeats: **not a speed claim**, nothing was run on M4, and nothing here comes from the checkpoint card. Machine-readable receipt: `dflash2-m5-smoke.json` (every token, every round, build hashes).

## What ran

Real GPU work in one process: the packed Q4 trunk (`Q4Decoder`), the DFlash2 block drafter (`Q4DFlash2`, Metal, real BF16 checkpoint) sharing the decoder's queue, embedding and lm_head, plain single-token greedy, and DFlash2-speculative greedy.
The runner (`Q4DFlash2Runner`, `src/runtime/dflash2_decode.{h,m}`) turns target tap capture on, ingests the committed taps of every 32-token prefill tile into the drafter (context starts at position 0, `context_start = 0`),
and before each round ingests the committed taps the previous round's resolve published (keep-all: the verify tile; partial keep: the replayed rows). The drafter proposes from the pending token over that committed context; the target verifies `[pending, d_0..d_{k-1}]` in one pass and emits only its own argmax.
Pass criterion: speculative token sequence bit-identical to plain greedy on the same decoder. Greedy, fixed 32 new tokens (first token included), K = 7, repeats = 1, target capacity = prompt + 32 exactly.

Driver `phase2/tests/dflash2_decode/dflash2_run.m`; build `bash phase2/tests/dflash2_decode/build_full.sh NEW_DIR`; run
`NEW_DIR/dflash2_run PACK DFLASH2_DIR OUT.json --prompts chat_status,math_quadratic --k 7 --max-new 32 --repeats 1 --trace` (exit 0 = identical, 3 = diverged, 1 = setup/engine error).

## Identity

- Target (pack manifest `source`): `Qwen/Qwen4-35B-A3B@e45bb9529f2e6c3f4c2c91984926a3e1619f296d#14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba`, pack `8efc6d133ee4afebcfb5b526ab2cf6c7`.
- Draft: RadixArk/Qwen4-35B-A3B-Dflash2 @ `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`, `model.safetensors` sha256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` (790,326,352 bytes). The driver hashed the file (0.29 s) and refused any value other than the pinned one; `Q4DFlash2` hashes it again at load.
- The checkpoint names its base only by repository (`base_model: Qwen/Qwen4-35B-A3B`). It is accepted as drafting for this pack only because that equals the pack's `source.repo`; the draft identity passed to the runner is then the pack's full target identity. This is a repository-level match, not a revision/config match: the checkpoint carries no revision or config hash of the target it was trained against.
- Binary `dflash2_run` sha256 `3994fd1e03fb...`, `decoder.metallib` `2a92b93cd005...`. **Tested snapshot:** built from the working tree on HEAD `2f9a2f8` with uncommitted edits; `build.sources_sha256` in the JSON lists the per-file sha256 of 17 compiled sources (including the constructor that takes target-resident views). **Final source state:** `build.final_source_state` compares those hashes with the files now and records tracked/untracked state at its `checked_at_git_head` (refresh with `python3 phase2/tests/dflash2_decode/final_source_state.py phase2/results/dflash2-m5-smoke.json`); as of that check all 17 are tracked and equal to HEAD, and only `phase2/tests/dflash2_decode/dflash2_run.m` differs from the tested bytes (it gained a `--prompt-file` option used by `dflash2-m5-chat-case.json`; the smoke runs here did not use it). Some trunk kernels and staged prompt/config inputs are not in the build manifest; this is a smoke receipt.

## Plain greedy ids (identical in the spec runs)

| prompt | tokens | ids |
|---|---|---|
| chat_status (147) | 32 | 248044 14162 25 3437 557 279 2781 364 279 7652 314 279 1330 72216 6672 30 198 15666 25 357 7167 1857 13 248046 198 248044 14162 29 3710 557 279 2781 |
| math_quadratic (161) | 32 | 248044 14162 25 3437 369 279 2542 314 279 30308 314 279 19101 314 279 22868 220 18 87 61 17 471 220 16 17 87 478 220 24 283 220 15 |

The prompts are raw token lists with no chat template, so the first generated token is 248044 (an EOS id of `generation_config.json`). A first run with `--eos config` therefore stopped after one token on all four runs (plain and spec, 2 prompts), all identical, drafter never engaged: kept as `dflash2-m5-eos-first-token.json` (EOS stop path, not the witness). The witness above is the fixed-count run with no stop set; 248046 / 248044 also appear mid-sequence there and generation continues past them by design.

## Speculative runs (K = 7)

| prompt | rounds | drafted | matched | accept | emitted/round | matched histogram m=0..7 | no-draft rounds | replay rounds |
|---|---|---|---|---|---|---|---|---|
| chat_status | 13 | 77 | 18 | 0.234 | 2.38 | 8,1,2,0,0,0,1,1 | 0 | 11 |
| math_quadratic | 8 | 55 | 23 | 0.418 | 3.88 | 2,2,1,0,0,0,2,1 | 0 | 6 |
| total | 21 | 132 | 41 | 0.311 | 2.95 | 10,3,3,0,0,0,3,2 | 0 | 17 |

- Zero-draft tails: none (`no_draft_rounds = 0`). The last rounds are shortened by the remaining token budget instead: chat_status final rounds drafted 5, 4, 3, 2 proposals, math_quadratic's last drafted 6 (rounds equal sum of the histogram). The 4 pure-reject rounds at the start of chat_status (m = 0) show the drafter's weakest region; no claim is made about why.
- Replay rounds = partial-keep rounds where the target rolled back and replayed its accepted rows into the committed bank (the committed taps then come from the replayed rows).
- Before the final proposal, the drafter had ingested 175 rows for `chat_status` and 185 for `math_quadratic`. The last resolve committed another 3 and 7 rows respectively. No further proposal needed those rows, so they were not ingested.

## Wall clock (single run, seconds, includes committed-tap ingest and propose)

| prompt | plain prefill | plain decode (31 appends) | spec prefill (incl. tap ingest) | spec decode | of which verify | resolve/replay | tap ingest (prefill + rounds) | propose |
|---|---|---|---|---|---|---|---|---|
| chat_status | 3.167 | 1.747 | 3.216 | 3.965 | 2.766 | 0.700 | 0.037 | 0.490 |
| math_quadratic | 3.688 | 1.789 | 3.512 | 2.618 | 1.816 | 0.463 | 0.037 | 0.333 |

In this single shared-machine run, speculative decode took longer than plain greedy. The proposal, target verification of up to eight inputs, and partial-acceptance replays cost more than the saved target passes. Context ingest took 0.037 s per prompt across prefill and decode together. There is no separate tap-capture timer.

## Memory (this process)

Trunk load 2.91 s, DFlash2 load 0.34 s (SHA included). Metal allocated 19.92 GB after trunk, 20.74 GB after DFlash2 (+0.82 GB), 20.91 GB at the end; phys footprint 20.23 GB at the end; resident 9.41 GB at the end; peak RSS 14.49 GB.

## Verification

- Host-model unit test `bash phase2/tests/dflash2_decode/build.sh NEW_DIR && NEW_DIR/test_runner`: 3,920 cases, 88,422 checks, 0 failures (fake hash-chain target with decoder-like tap banks, perfect / always-wrong / partial drafters, faults, tap-ordering bugs, refusals).
- Real GPU: both prompts identical to plain greedy at K = 7 (`identical_to_plain = true`, `first_divergence = -1`), exit 0.

## Limits

- Two prompts of 147/161 tokens, 32 greedy tokens, K = 7 only, one repeat: no long-context (drafter ring 2,048 slots / `context_start` > 0 not exercised), no sampling, no EOS-mid-generation, no K sweep, no timing claim, no M4.
- Identical output witnesses the verifier and ledger, not the drafter's quality; the drafter's numerics are judged separately by its independent oracle (`phase2/tests/dflash2/`).
