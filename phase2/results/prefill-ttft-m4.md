# Streaming prefill time to first token on the M4 Pro: `f6c17ee` against `a4cce38`

**Result.** On the 2,693-token `long_ledger` prompt, time to first token fell from 7.68 s to 5.49 s (1.40x, 28.5% less) on an Apple M4 Pro (24 GB) under the 16 GB cap emulation. The 913-token `long_registry` prompt went from 3.03 s to 2.39 s (1.26x). Generated tokens are identical between the two commits on all 20 prompts in every run. Decode speed did not change beyond run-to-run spread. Each figure is the mean of two repeats; see Limits.

Machine-readable receipt: [`prefill-ttft-m4.json`](prefill-ttft-m4.json). It holds every prompt of every run, the per-run machine conditions, and the generated-token digests.

The commits are `f6c17ee` (`main`, before) and `a4cce38` (`merged`, after: pipelined expert batches, read-ahead of the next layer's experts, and a deferred layer tail in the streaming prefill).

## Long prompts, both repeats

Times in seconds, expert bytes in GiB. Phase 1 is the GPU time of the streaming prefill's attention, router and shared-expert stage. Phase 3 is the GPU time of the routed expert batches; the `main` build does not record it. I/O join is the time the host waited for the low-tier expert reads. Demand read is the bytes read during prefill for demand fills, the reads the host waits on. Disk read is every byte the process read from disk over the whole request (prefill plus the generated tokens), from the kernel's per-process counter; it includes the `merged` build's read-ahead, which the demand counter does not.

| Prompt | Commit | Repeat | TTFT | Phase 1 GPU | Phase 3 GPU | I/O join | Demand read | Demand fills | Disk read, whole request |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `long_ledger` (2,693 tokens) | `main` | 1 | 7.983 | 4.715 | n/a | 1.603 | 8.83 | 5,361 | 16.89 |
| `long_ledger` (2,693 tokens) | `main` | 2 | 7.383 | 4.138 | n/a | 1.871 | 8.83 | 5,361 | 16.83 |
| `long_ledger` | `main` | mean | **7.683** | | | | | | |
| `long_ledger` (2,693 tokens) | `merged` | 1 | 5.738 | 2.979 | 2.185 | 0.203 | 1.01 | 610 | 19.63 |
| `long_ledger` (2,693 tokens) | `merged` | 2 | 5.247 | 2.727 | 2.026 | 0.199 | 1.01 | 610 | 19.59 |
| `long_ledger` | `merged` | mean | **5.492** | | | | | | |
| `long_registry` (913 tokens) | `main` | 1 | 3.055 | 1.270 | n/a | 1.266 | 7.53 | 4,568 | 14.85 |
| `long_registry` (913 tokens) | `main` | 2 | 2.998 | 1.243 | n/a | 1.271 | 7.53 | 4,568 | 14.85 |
| `long_registry` | `main` | mean | **3.027** | | | | | | |
| `long_registry` (913 tokens) | `merged` | 1 | 2.408 | 0.916 | 0.965 | 0.696 | 0.95 | 576 | 19.69 |
| `long_registry` (913 tokens) | `merged` | 2 | 2.379 | 0.910 | 0.958 | 0.701 | 0.95 | 576 | 19.69 |
| `long_registry` | `merged` | mean | **2.393** | | | | | | |

Per repeat, `long_ledger` is 1.39x faster in repeat 1 and 1.41x in repeat 2; `long_registry` is 1.27x and 1.26x. The change shows up as less waiting on reads (demand reads 8.83 GiB down to 1.01 GiB on `long_ledger`, I/O join 1.60 s down to 0.20 s in repeat 1) and less GPU time in phase 1.

Total disk traffic went the other way. `merged` reads each layer's experts ahead of use while the GPU works, so the host waits on fewer reads but the process reads more: bytes read from disk over the whole `long_ledger` request rose from 16.86 GiB to 19.61 GiB, and on `long_registry` from 14.85 GiB to 19.69 GiB (means of the two repeats).

## All 20 prompts

Mean of the two repeats, seconds. Prompts of about 100 tokens or fewer move within run-to-run noise (one outlier: `main` repeat 1 of `math_quadratic` took 1.847 s against 0.750 s in repeat 2). The three tool-call prompts (424 to 454 tokens) improve by 1.10x to 1.13x.

| Prompt | Prompt tokens | `main` r1 / r2 | `merged` r1 / r2 | `main` mean | `merged` mean |
|---|---:|---:|---:|---:|---:|
| `chat_sky` | 39 | 1.738 / 1.565 | 1.471 / 1.441 | 1.651 | 1.456 |
| `chat_kyoto` | 37 | 0.664 / 0.644 | 0.638 / 0.645 | 0.654 | 0.641 |
| `chat_status` | 97 | 1.276 / 1.244 | 1.199 / 1.304 | 1.260 | 1.252 |
| `code_merge` | 44 | 0.816 / 0.794 | 0.827 / 0.797 | 0.805 | 0.812 |
| `code_sql` | 66 | 1.100 / 1.050 | 1.110 / 1.037 | 1.075 | 1.074 |
| `code_lru` | 39 | 0.762 / 0.773 | 0.744 / 0.743 | 0.768 | 0.744 |
| `code_debounce` | 82 | 1.176 / 1.082 | 1.125 / 1.066 | 1.129 | 1.095 |
| `tool_weather` | 424 | 2.497 / 2.347 | 2.156 / 2.147 | 2.422 | 2.151 |
| `tool_event` | 454 | 2.480 / 2.241 | 2.157 / 2.142 | 2.361 | 2.149 |
| `tool_roundtrip` | 437 | 2.454 / 2.199 | 2.138 / 2.075 | 2.327 | 2.107 |
| `tool_json_extract` | 102 | 1.210 / 1.218 | 1.167 / 1.142 | 1.214 | 1.155 |
| `math_trains` | 78 | 1.098 / 1.032 | 1.015 / 1.001 | 1.065 | 1.008 |
| `math_quadratic` | 51 | 1.847 / 0.750 | 0.753 / 0.752 | 1.298 | 0.752 |
| `math_arrangements` | 48 | 0.719 / 0.719 | 0.721 / 0.724 | 0.719 | 0.722 |
| `ml_zh` | 34 | 0.726 / 0.737 | 0.735 / 0.728 | 0.732 | 0.732 |
| `ml_es` | 41 | 0.689 / 0.690 | 0.701 / 0.672 | 0.690 | 0.686 |
| `ml_ja` | 41 | 0.801 / 0.760 | 0.848 / 0.740 | 0.780 | 0.794 |
| `ml_ar` | 34 | 0.642 / 0.682 | 0.672 / 0.637 | 0.662 | 0.655 |
| `long_ledger` | 2,693 | 7.983 / 7.383 | 5.738 / 5.247 | 7.683 | 5.492 |
| `long_registry` | 913 | 3.055 / 2.998 | 2.408 / 2.379 | 3.027 | 2.393 |

## Output identity

The generated token ids match between `main` and `merged` on all 20 prompts, in all four runs (two repeats of each commit, 2,428 generated tokens per run). Identity is checked on a digest: the first 16 hex digits of the sha256 of the token ids as a compact JSON list. The digests are in the JSON. The quick run below produced the same 16-token output on `long_ledger` for both commits (599c9532dade9c92).

## Decode speed

Mean decode rate over the 20 prompts, tokens per second.

| Commit | Repeat 1 | Repeat 2 | Mean |
|---|---:|---:|---:|
| `main` | 23.15 | 24.16 | 23.66 |
| `merged` | 24.07 | 23.60 | 23.84 |

The repeats of one commit differ by 1.01 (`main`) and 0.47 (`merged`) tok/s, and the difference between commits is 0.18 tok/s, so this run shows no decode change. The change targets prefill.

## Method

- Hardware: Apple M4 Pro, 24 GB (25,769,803,776 bytes), `Mac16,8`, macOS 26.6.2 (Build 25G83).
- Cap emulation: a wired-memory balloon of 8192 MiB (the writeup's 16 GB cap), expert cache budget 9216 MiB, base state 384 MiB, plain arm. The page cache is evicted before each arm.
- Prompts: the `gen20` set (20 prompts, up to 128 new tokens each), run as one pass per arm.
- Time to first token: elapsed time from the start of the request to the moment the first generated token id is ready, so it covers the whole prefill up to the first generated token.
- Builds: `main` is `f6c17ee` (binary `a6512ac30d67`), `merged` is `a4cce38` (binary `2bb2c6313e34`); the binary ids are the first 12 hex digits of each `dflash2_run` sha256. The quick run and the full run used the same two binaries.
- Repeats and order: two repeats of each commit, run as `main`, `merged`, `main`, `merged`. The headline figure for each commit is the mean of its two repeats.

Conditions of each run:

| Run | Load average at start (1, 5, 15 min) | Seconds at memory pressure level 2 | Swap growth (MiB) |
|---|---|---:|---:|
| `main` repeat 1 | 3.29, 4.22, 4.13 | 132.0 | 349 |
| `merged` repeat 1 | 2.76, 3.65, 3.91 | 29.6 | 106 |
| `main` repeat 2 | 3.84, 3.83, 3.94 | 0.2 | 0 |
| `merged` repeat 2 | 1.97, 3.13, 3.64 | 6.0 | 0 |

## Quick run on `long_ledger`

A separate check with no balloon: one warm-up run, then three timed runs per commit back to back (`main` first), 16 new tokens, one request per run. Seconds.

| Commit | Run 1 | Run 2 | Run 3 | Mean | Phase 1 GPU (mean) | I/O join (mean) | Demand read |
|---|---:|---:|---:|---:|---:|---:|---:|
| `main` | 7.662 | 7.819 | 7.597 | 7.693 | 4.157 | 2.457 | 14.05 GiB |
| `merged` | 5.055 | 5.512 | 5.354 | 5.307 | 2.826 | 0.194 | 1.03 GiB |

The quick run agrees with the full run in direction and size (1.45x). It is not used for the headline.

## Limits

- Two repeats per arm. The headline is the mean of the two, and the two repeats differ by 0.49 s (merged) and 0.60 s (main) on long_ledger, so the second decimal of a mean is not resolved.
- Machine load varied between repeats. Repeat 1 of both arms ran with more memory pressure and swap growth than repeat 2 (see conditions). The speedup is nearly the same in both repeats.
- One machine, one model, one pack, one cap emulation (16 GB).
- Arms ran in a fixed order (main, then merged, within each repeat) and the order was not randomized, so a drift in machine state across a repeat would affect the two commits unequally.
- No rival engine was run in this receipt. Comparisons with other engines use their own sealed receipts.
- The writeup's earlier figure for the dense-stage build (7.35 s) came from a different day. The main commit measured here reads 7.68 s, so this receipt compares the two commits only against each other, measured back to back.
- The quick run is a separate check: no balloon, warm page cache after one warm-up run, 16 new tokens. It is not used for the headline.
- Disk traffic did not fall. Demand reads during prefill fell because the merged commit reads each layer's experts ahead of use, and those read-ahead bytes are not in the demand counter. Bytes read from disk over the whole long_ledger request (prefill plus the generated tokens) rose from 16.86 GiB to 19.61 GiB. The receipt has no prefill-only disk total.
