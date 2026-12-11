# Streaming prefill time to first token on the M4 Pro: PR #20 (`b2dc93e`) against its parent (`988466e`)

**Result.** On the 2,693-token `long_ledger` prompt, time to first token fell from 5.23 s to 4.95 s (1.06x, 5.5% less, 0.29 s saved) on an Apple M4 Pro (24 GB) under the 16 GB cap emulation, plain decode. Each figure is the median of three interleaved repeats; see Limits. The new build was faster in every repeat pair (1.06x, 1.05x, 1.06x). The 913-token `long_registry` prompt moved from 2.38 s to 2.35 s (1.01x), which is inside the run-to-run spread. Generated tokens are identical between the two builds on all 20 prompts in all six runs. KL was not re-scored.

Machine-readable receipt: [`prefill-ttft-m4-pr20.json`](prefill-ttft-m4-pr20.json). It holds every prompt of every run, the per-run machine conditions, and the generated-token digests.

The builds are the parent of PR #20 on `main` (`988466e`, binary `2bb2c6313e34`, the same binary the earlier receipt calls `a4cce38`) and PR #20 (`b2dc93e`, binary `8845b5f994c1`: tightened kernels in the streaming prefill's DeltaNet, dense-expert and dense-projection stages, and the staged Engram reads). This receipt follows [`prefill-ttft-m4.md`](prefill-ttft-m4.md), the `f6c17ee` against `a4cce38` receipt.

## Long prompts, all three repeats

Times in seconds, expert bytes in GiB. Phase 1 is the GPU time of the streaming prefill's attention, router and shared-expert stage. Phase 3 is the GPU time of the routed expert batches. I/O join is the time the host waited for the low-tier expert reads. Demand read is the bytes read during prefill for demand fills, the reads the host waits on. Disk read is every byte the process read from disk over the whole request (prefill plus the generated tokens), from the kernel's per-process counter.

| Prompt | Build | Repeat | TTFT | Phase 1 GPU | Phase 3 GPU | I/O join | Demand read | Demand fills | Disk read, whole request |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `long_ledger` (2,693 tokens) | `988466e` | 1 | 5.234 | 2.745 | 2.034 | 0.200 | 1.01 | 610 | 19.58 |
| `long_ledger` (2,693 tokens) | `988466e` | 2 | 5.215 | 2.740 | 2.037 | 0.188 | 1.01 | 610 | 19.59 |
| `long_ledger` (2,693 tokens) | `988466e` | 3 | 5.232 | 2.754 | 2.034 | 0.191 | 1.01 | 610 | 19.58 |
| `long_ledger` | `988466e` | median | **5.232** | | | | | | |
| `long_ledger` (2,693 tokens) | `b2dc93e` | 1 | 4.938 | 2.626 | 1.982 | 0.187 | 1.01 | 610 | 19.58 |
| `long_ledger` (2,693 tokens) | `b2dc93e` | 2 | 4.988 | 2.676 | 2.018 | 0.191 | 1.01 | 610 | 19.57 |
| `long_ledger` (2,693 tokens) | `b2dc93e` | 3 | 4.945 | 2.633 | 1.983 | 0.189 | 1.01 | 610 | 19.59 |
| `long_ledger` | `b2dc93e` | median | **4.945** | | | | | | |
| `long_registry` (913 tokens) | `988466e` | 1 | 2.452 | 0.905 | 0.962 | 0.800 | 0.95 | 576 | 19.69 |
| `long_registry` (913 tokens) | `988466e` | 2 | 2.335 | 0.911 | 0.966 | 0.623 | 0.95 | 576 | 19.69 |
| `long_registry` (913 tokens) | `988466e` | 3 | 2.376 | 0.909 | 0.961 | 0.688 | 0.95 | 576 | 19.68 |
| `long_registry` | `988466e` | median | **2.376** | | | | | | |
| `long_registry` (913 tokens) | `b2dc93e` | 1 | 2.355 | 0.880 | 0.953 | 0.810 | 0.95 | 576 | 19.70 |
| `long_registry` (913 tokens) | `b2dc93e` | 2 | 2.424 | 0.916 | 1.001 | 0.764 | 0.95 | 576 | 19.69 |
| `long_registry` (913 tokens) | `b2dc93e` | 3 | 2.274 | 0.874 | 0.929 | 0.723 | 0.95 | 576 | 19.68 |
| `long_registry` | `b2dc93e` | median | **2.355** | | | | | | |

Per repeat pair, `long_ledger` is 1.06x, 1.05x and 1.06x faster; `long_registry` is 1.04x, 0.96x and 1.04x, so on that prompt the second repeat pair points the other way. On `long_ledger` the saving is in the GPU stages: the median phase 1 GPU time went from 2.75 s to 2.63 s and the median phase 3 GPU time from 2.03 s to 1.98 s, and the median phase 1 host time from 3.11 s to 2.88 s. Demand reads (1.01 GiB), demand fills (610) and I/O join (about 0.19 s) did not change.

Total disk traffic did not change either: bytes read from disk over the whole `long_ledger` request were 19.58 GiB for both builds at the median. The change is compute in the prefill stages, not fewer reads.

## All 20 prompts

Seconds. Each build's three repeats in run order, then the median. Prompts of about 100 tokens or fewer move by a few hundredths of a second to about 0.1 s; `tool_roundtrip` shows two slow base repeats (3.832 s and 3.517 s against 1.976 s in repeat 2), so its median difference is mostly those two base outliers. `tool_weather` and `tool_event` (424 and 454 tokens) are 0.11 s and 0.13 s faster at the median.

| Prompt | Prompt tokens | `988466e` r1 / r2 / r3 | `b2dc93e` r1 / r2 / r3 | `988466e` median | `b2dc93e` median |
|---|---:|---|---|---:|---:|
| `chat_sky` | 39 | 1.736 / 1.549 / 1.537 | 1.435 / 1.420 / 1.420 | 1.549 | 1.420 |
| `chat_kyoto` | 37 | 0.647 / 0.659 / 0.663 | 0.632 / 0.626 / 0.625 | 0.659 | 0.626 |
| `chat_status` | 97 | 1.291 / 1.198 / 1.262 | 1.144 / 1.127 / 1.149 | 1.262 | 1.144 |
| `code_merge` | 44 | 0.785 / 0.789 / 0.815 | 0.787 / 0.782 / 0.769 | 0.789 | 0.782 |
| `code_sql` | 66 | 1.050 / 1.106 / 1.054 | 1.012 / 1.011 / 1.021 | 1.054 | 1.012 |
| `code_lru` | 39 | 0.765 / 0.758 / 0.776 | 0.724 / 0.728 / 0.723 | 0.765 | 0.724 |
| `code_debounce` | 82 | 1.115 / 1.060 / 1.072 | 1.104 / 1.019 / 1.027 | 1.072 | 1.027 |
| `tool_weather` | 424 | 2.174 / 2.140 / 2.127 | 2.034 / 2.034 / 2.034 | 2.140 | 2.034 |
| `tool_event` | 454 | 2.136 / 2.135 / 2.105 | 2.002 / 2.001 / 1.995 | 2.135 | 2.001 |
| `tool_roundtrip` | 437 | 3.832 / 1.976 / 3.517 | 1.859 / 1.974 / 1.857 | 3.517 | 1.859 |
| `tool_json_extract` | 102 | 1.169 / 1.126 / 1.120 | 1.088 / 1.095 / 1.092 | 1.126 | 1.092 |
| `math_trains` | 78 | 0.996 / 0.977 / 0.978 | 0.946 / 0.948 / 0.944 | 0.978 | 0.946 |
| `math_quadratic` | 51 | 0.755 / 0.725 / 0.721 | 0.722 / 0.701 / 0.704 | 0.725 | 0.704 |
| `math_arrangements` | 48 | 0.736 / 0.709 / 0.698 | 0.687 / 0.727 / 0.684 | 0.709 | 0.687 |
| `ml_zh` | 34 | 0.757 / 0.710 / 0.750 | 0.725 / 0.696 / 0.705 | 0.750 | 0.705 |
| `ml_es` | 41 | 0.683 / 0.656 / 0.654 | 0.647 / 0.649 / 0.646 | 0.656 | 0.647 |
| `ml_ja` | 41 | 0.747 / 0.739 / 0.737 | 0.719 / 0.727 / 0.718 | 0.739 | 0.719 |
| `ml_ar` | 34 | 0.637 / 0.668 / 0.663 | 0.622 / 0.648 / 0.622 | 0.663 | 0.622 |
| `long_ledger` | 2,693 | 5.234 / 5.215 / 5.232 | 4.938 / 4.988 / 4.945 | 5.232 | 4.945 |
| `long_registry` | 913 | 2.452 / 2.335 / 2.376 | 2.355 / 2.424 / 2.274 | 2.376 | 2.355 |

## Output identity

The generated token ids match between the two builds on all 20 prompts, in all six runs (three repeats of each build, 2,428 generated tokens per run). Identity is checked on a digest: the first 16 hex digits of the sha256 of the token ids as a compact JSON list. The digests are in the JSON. This is the evidence that the change leaves output unchanged; KL was not re-scored.

## Decode speed

Mean decode rate over the 20 prompts, tokens per second.

| Build | Repeat 1 | Repeat 2 | Repeat 3 | Median |
|---|---:|---:|---:|---:|
| `988466e` | 23.63 | 24.34 | 24.02 | 24.02 |
| `b2dc93e` | 24.56 | 24.31 | 24.52 | 24.52 |

The repeats of one build differ by 0.71 (`988466e`) and 0.25 (`b2dc93e`) tok/s and the difference between the medians is 0.50 tok/s. The change targets prefill, and this run is not a decode measurement.

## Method

- Hardware: Apple M4 Pro, 24 GB (25,769,803,776 bytes), `Mac16,8`, macOS 26.6.2 (Build 25G83).
- Cap emulation: a wired-memory balloon of 8192 MiB (the writeup's 16 GB cap), expert cache budget 9216 MiB, plain arm, one process per run. The page cache is evicted before each run.
- Prompts: the `gen20` set (20 prompts, up to 128 new tokens each), run as one pass per run. `long_ledger` is the prompt with 2,693 input token ids and `long_registry` the one with 913.
- Time to first token: elapsed time from the start of the request to the moment the first generated token id is ready, so it covers the whole prefill up to the first generated token.
- Builds: `988466e` (`main` before PR #20) is binary `2bb2c6313e34` and `b2dc93e` (PR #20) is binary `8845b5f994c1`; the binary ids are the first 12 hex digits of each `dflash2_run` sha256. The new binary was built from the head of the pull request branch, whose engine sources and engine tests match `b2dc93e`.
- Repeats and order: three repeats of each build, run as base, new, base, new, base, new. The headline figure for each build is the median of its three repeats.

Conditions of each run:

| Run | Load average at start (1, 5, 15 min) | Seconds at memory pressure level 2 | Swap change (MiB) | Peak footprint (GiB) |
|---|---|---:|---:|---:|
| `988466e` repeat 1 | 2.25, 3.32, 3.11 | 5.6 | +0 | 9.69 |
| `b2dc93e` repeat 1 | 2.48, 2.99, 3.00 | 5.4 | +32 | 9.78 |
| `988466e` repeat 2 | 1.80, 2.52, 2.80 | 3.4 | -8 | 9.69 |
| `b2dc93e` repeat 2 | 1.86, 2.29, 2.67 | 8.6 | +0 | 9.78 |
| `988466e` repeat 3 | 2.90, 2.44, 2.66 | 8.6 | +0 | 9.69 |
| `b2dc93e` repeat 3 | 1.84, 2.19, 2.53 | 7.2 | +0 | 9.78 |

All six runs completed. The highest memory pressure level reached was 2 in each, and none of them grew swap by more than 33 MiB.

## Limits

- Three repeats per arm, run as interleaved pairs (base, new, base, new, base, new). The headline is the median of the three repeats of each arm. The new arm's repeats span 0.05 s and the base arm's span 0.02 s on long_ledger, so the second decimal of a median is not resolved and the gain is a few percent, not a large step.
- One machine, one model, one pack, one cap emulation (16 GB: 8192 MiB balloon, 9216 MiB expert cache budget), plain decode only. The speculative arm was not run.
- The pairs were interleaved but the order inside each pair was fixed (base first), so a drift in machine state across a pair would affect the two builds unequally. The machine was idle apart from the harness, and the one-minute load average at the start of each run was between 1.8 and 2.9.
- The base and new builds are two binaries made from the same pack and prompt set. The base binary is the build the earlier receipts call a4cce38; the new binary was built from the head of the pull request that became b2dc93e, and the engine source files and engine tests of that head are identical to b2dc93e.
- KL was not re-scored. The evidence that the change does not alter output is that the generated token ids are identical on all 20 prompts in all six runs. That is a 20-prompt check, not a distribution-level comparison. The pack KL of 0.03703 is carried over from the earlier scoring.
- No rival engine was run in this receipt. Comparisons with other engines use their own sealed receipts.
- This is a time-to-first-token A/B on long_ledger. It does not replace the a4cce38 gen20 rows in the writeup, whose decode and end-to-end figures were measured in a separate three-repeat run.
- Disk traffic did not fall. Bytes read from disk over the whole long_ledger request (prefill plus the generated tokens) were within 0.1 GiB between the two builds; the receipt has no prefill-only disk total.
- Two earlier runs of the same comparison, taken while another job was copying files on the same machine, are not used here.
