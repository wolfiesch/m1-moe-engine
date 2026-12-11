# Streaming prefill time to first token on the M4 Pro: PR #23 (`de4d27b`) against `main` (`b2dc93e`)

**Result.** On the 2,693-token `long_ledger` prompt, time to first token fell from 5.01 s to 4.46 s (1.12x, 11.0% less, 0.55 s saved) on an Apple M4 Pro (24 GB) under the 16 GB cap emulation, plain decode. Each figure is the median of six interleaved pairs; see Limits. The new build was faster in 5 of the 6 pairs (1.07x, 1.13x, 0.94x, 1.18x, 1.11x, 1.11x); in pair 3 the new run took 5.336 s against 5.022 s, with 1.36 s of expert read join. The 913-token `long_registry` prompt moved from 2.32 s to 2.29 s (1.02x), which is inside the run-to-run spread. **Generated tokens are not identical to `main`.** Four of the 20 prompts produce different tokens (`tool_weather`, `long_ledger`, `math_trains`, `long_registry`), the same four in all six pairs. KL was not re-scored on the published pack. The quality evidence is the logit comparison quoted under Output identity, which was measured outside this receipt.

Machine-readable receipt: [`prefill-ttft-m4-pr23.json`](prefill-ttft-m4-pr23.json). It holds every prompt of every run, the per-run machine conditions, and the generated-token digests.

The base build is `main` at `b2dc93e` (PR #20). The new build is PR #23 (squash commit `de4d27b`): a blocked router projection, wider attention tiles that stack the 8 query heads of a KV head into one matrix, and FP16 matrix products for routed experts with at least 32 tokens in a batch in the streaming prefill. The new runs used two builds of the PR branch, `dd233de` (binary `b4e2acde03a2`, pairs 1 to 3) and `0541999` (binary `23e09d49e5ba`, pairs 4 to 6). The head of the pull request has one more code commit (`5793bba`, the harness's state-reserve estimate only) and a merge of `main` that touches documentation only; the `src/` sources of the merged commit equal those of `0541999`. This receipt follows [`prefill-ttft-m4-pr20.md`](prefill-ttft-m4-pr20.md), the `988466e` against `b2dc93e` receipt.

## Long prompts, all six pairs

Times in seconds, expert bytes in GiB. Phase 1 is the GPU time of the streaming prefill's attention, router and shared-expert stage. Phase 3 is the GPU time of the routed expert batches. I/O join is the time the host waited for the low-tier expert reads. Demand read is the bytes read during prefill for demand fills, the reads the host waits on. Disk read is every byte the process read from disk over the whole request (prefill plus the generated tokens), from the kernel's per-process counter.

| Prompt | Build | Pair | TTFT | Phase 1 GPU | Phase 3 GPU | I/O join | Demand read | Demand fills | Disk read, whole request |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `long_ledger` (2,693 tokens) | `b2dc93e` | 1 | 4.998 | 2.642 | 1.971 | 0.209 | 1.01 | 610 | 19.58 |
| `long_ledger` (2,693 tokens) | `b2dc93e` | 2 | 5.016 | 2.638 | 1.978 | 0.191 | 1.01 | 610 | 19.62 |
| `long_ledger` (2,693 tokens) | `b2dc93e` | 3 | 5.022 | 2.653 | 1.989 | 0.188 | 1.01 | 610 | 19.59 |
| `long_ledger` (2,693 tokens) | `b2dc93e` | 4 | 5.203 | 2.641 | 1.989 | 0.551 | 1.01 | 610 | 19.62 |
| `long_ledger` (2,693 tokens) | `b2dc93e` | 5 | 4.926 | 2.629 | 1.984 | 0.191 | 1.01 | 610 | 19.56 |
| `long_ledger` (2,693 tokens) | `b2dc93e` | 6 | 4.969 | 2.648 | 1.978 | 0.189 | 1.01 | 610 | 19.58 |
| `long_ledger` | base | median | **5.007** |  |  |  |  |  |  |
| `long_ledger` (2,693 tokens) | `dd233de` | 1 | 4.673 | 2.481 | 1.880 | 0.188 | 1.01 | 611 | 18.96 |
| `long_ledger` (2,693 tokens) | `dd233de` | 2 | 4.426 | 2.335 | 1.751 | 0.190 | 1.01 | 611 | 18.96 |
| `long_ledger` (2,693 tokens) | `dd233de` | 3 | 5.336 | 2.336 | 1.767 | 1.355 | 1.01 | 611 | 18.97 |
| `long_ledger` (2,693 tokens) | `0541999` | 4 | 4.394 | 2.342 | 1.765 | 0.189 | 1.01 | 611 | 18.93 |
| `long_ledger` (2,693 tokens) | `0541999` | 5 | 4.429 | 2.339 | 1.765 | 0.188 | 1.01 | 611 | 18.96 |
| `long_ledger` (2,693 tokens) | `0541999` | 6 | 4.481 | 2.369 | 1.801 | 0.194 | 1.01 | 611 | 18.95 |
| `long_ledger` | new | median | **4.455** |  |  |  |  |  |  |
| `long_registry` (913 tokens) | `b2dc93e` | 1 | 2.332 | 0.880 | 0.927 | 0.800 | 0.95 | 576 | 19.69 |
| `long_registry` (913 tokens) | `b2dc93e` | 2 | 2.270 | 0.869 | 0.937 | 0.706 | 0.95 | 576 | 19.69 |
| `long_registry` (913 tokens) | `b2dc93e` | 3 | 2.306 | 0.875 | 0.935 | 0.727 | 0.95 | 576 | 19.69 |
| `long_registry` (913 tokens) | `b2dc93e` | 4 | 2.370 | 0.912 | 0.937 | 0.788 | 0.95 | 576 | 19.71 |
| `long_registry` (913 tokens) | `b2dc93e` | 5 | 2.316 | 0.875 | 0.933 | 0.759 | 0.95 | 576 | 19.69 |
| `long_registry` (913 tokens) | `b2dc93e` | 6 | 2.381 | 0.959 | 1.059 | 0.444 | 0.95 | 576 | 19.70 |
| `long_registry` | base | median | **2.324** |  |  |  |  |  |  |
| `long_registry` (913 tokens) | `dd233de` | 1 | 2.282 | 0.814 | 0.813 | 0.896 | 0.95 | 577 | 19.69 |
| `long_registry` (913 tokens) | `dd233de` | 2 | 2.290 | 0.810 | 0.825 | 0.906 | 0.95 | 577 | 19.69 |
| `long_registry` (913 tokens) | `dd233de` | 3 | 2.429 | 0.840 | 0.820 | 1.009 | 0.95 | 577 | 19.71 |
| `long_registry` (913 tokens) | `0541999` | 4 | 2.279 | 0.801 | 0.822 | 0.908 | 0.95 | 577 | 19.68 |
| `long_registry` (913 tokens) | `0541999` | 5 | 2.375 | 0.808 | 0.811 | 0.999 | 0.95 | 577 | 19.69 |
| `long_registry` (913 tokens) | `0541999` | 6 | 2.271 | 0.804 | 0.820 | 0.906 | 0.95 | 577 | 19.69 |
| `long_registry` | new | median | **2.286** |  |  |  |  |  |  |

Per pair, `long_ledger` is 1.07x, 1.13x, 0.94x, 1.18x, 1.11x, 1.11x faster, so the five pairs other than pair 3 are 1.07x to 1.18x and pair 3 points the other way. `long_registry` is 1.02x, 0.99x, 0.95x, 1.04x, 0.98x, 1.05x. On `long_ledger` the saving is in the GPU stages: the median phase 1 GPU time went from 2.64 s to 2.34 s and the median phase 3 GPU time from 1.98 s to 1.77 s. Whole-prefill GPU time was 4.62 to 4.65 s on the base build and 4.09 to 4.37 s on the new build. The slow new run in pair 3 waited 1.36 s on expert reads, against 0.188 to 0.194 s in the other five new runs and 0.188 to 0.551 s in the base runs (the base maximum is pair 4, the run under the longest memory pressure); its GPU time (4.11 s) is inside the new arm's range, so the extra time is the read wait. Demand reads and fills are nearly the same in both arms: 1.01 GiB and 610 fills on the base build, 1.01 GiB and 611 fills on the new build, in every run of each arm.

Disk traffic over the whole `long_ledger` request (prefill plus the generated tokens) was 19.59 GiB (base) and 18.96 GiB (new) at the median, a difference of 0.63 GiB. The prefill's own demand reads are the same to within 0.01 GiB, so the time saved is compute in the prefill stages, not fewer reads; the receipt has no prefill-only disk total.

Sensitivity: leaving out pair 3 (the slow new run) and pair 4 (the slowest base run, which ran under the longest memory pressure) leaves four pairs with medians of 4.983 s and 4.455 s. The headline above keeps all six pairs.

## All 20 prompts

Seconds, median of the six runs of each arm. The change column is the median over the six pairs of the new run minus the base run of the same pair, in milliseconds (negative is faster). The last column counts the pairs in which the new run was faster. The per-run values are in the JSON.

| Prompt | Prompt tokens | `b2dc93e` median | `de4d27b` arm median | Paired median change (ms) | New faster in | Tokens against `main` |
|---|---:|---:|---:|---:|---:|---|
| `chat_sky` | 39 | 1.445 | 1.416 | -64.2 | 4 of 6 | identical |
| `chat_kyoto` | 37 | 0.645 | 0.633 | -13.3 | 4 of 6 | identical |
| `chat_status` | 97 | 1.153 | 1.147 | -1.7 | 3 of 6 | identical |
| `code_merge` | 44 | 0.788 | 0.802 | +5.6 | 3 of 6 | identical |
| `code_sql` | 66 | 1.025 | 1.076 | +27.0 | 2 of 6 | identical |
| `code_lru` | 39 | 0.741 | 0.728 | +2.5 | 3 of 6 | identical |
| `code_debounce` | 82 | 1.058 | 1.038 | -13.5 | 4 of 6 | identical |
| `tool_weather` | 424 | 2.121 | 2.005 | -98.0 | 6 of 6 | differs from new token 1 |
| `tool_event` | 454 | 2.007 | 1.992 | -40.5 | 3 of 6 | identical |
| `tool_roundtrip` | 437 | 1.946 | 1.897 | -40.3 | 4 of 6 | identical |
| `tool_json_extract` | 102 | 1.112 | 1.117 | +6.6 | 2 of 6 | identical |
| `math_trains` | 78 | 0.977 | 0.999 | +7.7 | 2 of 6 | differs from new token 55 |
| `math_quadratic` | 51 | 0.714 | 0.740 | +23.3 | 1 of 6 | identical |
| `math_arrangements` | 48 | 0.692 | 0.707 | +6.3 | 2 of 6 | identical |
| `ml_zh` | 34 | 0.700 | 0.701 | -1.7 | 4 of 6 | identical |
| `ml_es` | 41 | 0.672 | 0.664 | -14.4 | 3 of 6 | identical |
| `ml_ja` | 41 | 0.714 | 0.729 | +4.6 | 3 of 6 | identical |
| `ml_ar` | 34 | 0.624 | 0.627 | +3.8 | 2 of 6 | identical |
| `long_ledger` | 2,693 | 5.007 | 4.455 | -492.3 | 5 of 6 | differs from new token 2 |
| `long_registry` | 913 | 2.324 | 2.286 | -14.9 | 3 of 6 | differs from new token 78 |

The prompts of 424 to 454 tokens and the two long prompts are faster at the paired median (`tool_weather` -98 ms, `tool_event` -40 ms, `tool_roundtrip` -40 ms, `long_registry` -15 ms, `long_ledger` -492 ms). **Short prompts do not gain.** Of the 15 prompts of 34 to 102 tokens, 9 are slower at the paired median, by 2.5 to 27.0 ms (`code_sql`, `math_quadratic`, `math_trains`, `tool_json_extract`, `math_arrangements`, `code_merge`, `ml_ja`, `ml_ar`, `code_lru`), and the others move by -64 to -2 ms. With six pairs and a few tens of milliseconds of run-to-run noise on prompts of about a second, the sign for most of these prompts is not resolved; the largest slowdown is `code_sql` and the largest short-prompt gain is `chat_sky`. The 32-token threshold for the FP16 path is the same on every device and was not tuned for the M4.

## Output identity

Output tokens are not identical to `main`. The generated token ids match between the two builds on 16 of 20 prompts and differ on 4. Each arm produced one token sequence per prompt in all six of its runs (the six base runs agree with each other and the six new runs agree with each other), so the difference is a property of the build, not run-to-run noise. Identity is checked on a digest: the first 16 hex digits of the sha256 of the token ids as a compact JSON list. All digests are in the JSON.

| Prompt | Prompt tokens | First differing new token (0-based) | Base tokens generated | New tokens generated | `b2dc93e` digest | New digest |
|---|---:|---:|---:|---:|---|---|
| `tool_weather` | 424 | 1 | 45 | 48 | `7984f0253060c608` | `0119c7f84e50862b` |
| `long_ledger` | 2,693 | 2 | 128 | 128 | `3ff962910d7b7826` | `1a7893ef7f1738a3` |
| `math_trains` | 78 | 55 | 128 | 128 | `ab4bb94781a1e857` | `5788abe7f783089b` |
| `long_registry` | 913 | 78 | 128 | 128 | `03646f36ba5405ab` | `a0cd1f79d18bc1a7` |

The base build generates 2,428 tokens per run over the 20 prompts and the new build 2,431, because one of the differing prompts ends at a different length. This is the change the pull request describes: the FP16 routed experts round their inputs and activations to FP16, so a near-tie in the logits can flip. The router and attention changes alone keep the output bit-identical to `main`; the pull request checked that on the M5, not in this receipt.

Quality evidence. KL was not re-scored on the published pack, so the pack KL receipt in the writeup does not cover this build. The evidence is a teacher-forced logit comparison from the pull request, run outside these timing runs: 2,442 positions over the 20 prompts, against the reference model, paired with the same code running FP32 experts. On the M4 it moves the mean KL divergence by -0.00012 (95% interval -0.00096 to +0.00058); the largest move of a single prompt is 0.0059 and no position is non-finite. On the M5 the same comparison moves the mean by -0.00018 (-0.00143 to +0.00079). With every routed expert forced through the FP16 path the mean moves by +0.00005 (-0.00151 to +0.00171) on the M4. The M4 comparison was measured at the FP16 commit of the pull request, not at the commits timed here. A paired difference against the FP32 path of the same code is not a comparison against `main`'s output, and the interval spans zero rather than proving the two paths equal.

## Decode speed

Mean decode rate over the 20 prompts, tokens per second.

| Build | Pair 1 | Pair 2 | Pair 3 | Pair 4 | Pair 5 | Pair 6 | Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| `b2dc93e` | 23.86 | 24.42 | 23.54 | 24.01 | 24.06 | 23.53 | 23.94 |
| new build | 24.01 | 24.22 | 24.05 | 24.12 | 23.98 | 24.48 | 24.08 |

The six runs of one build differ by 0.88 (base) and 0.50 (new) tok/s and the difference between the medians is 0.15 tok/s. The 20-prompt mean includes the four prompts whose outputs differ, which end at different positions, so it is not a like-for-like decode comparison. The change targets prefill, and this run is not a decode measurement.

## Without the balloon: warm single-prompt sessions

A secondary check with no balloon, expert cache budget 9216 MiB and the same fixed 384 MiB state reserve. Each session is an untimed warm-up process followed by three timed processes that run `long_ledger` alone; times are in seconds. Main sessions 1 to 6 were taken earlier the same day, before the first branch session; main sessions 7 to 12 and all nine branch sessions were taken in one stretch, with the two builds alternating in no fixed pattern.

| Session | Build | Timed runs 1 / 2 / 3 | Session median |
|---|---|---:|---:|
| main 1 | `247792a` | 4.732 / 4.734 / 4.862 | 4.734 |
| main 2 | `247792a` | 4.852 / 4.843 / 4.848 | 4.848 |
| main 3 | `247792a` | 4.716 / 4.735 / 4.739 | 4.735 |
| main 4 | `247792a` | 4.800 / 4.993 / 4.881 | 4.881 |
| main 5 | `247792a` | 4.738 / 4.724 / 4.718 | 4.724 |
| main 6 | `247792a` | 4.762 / 4.740 / 4.727 | 4.740 |
| main 7 | `247792a` | 4.720 / 4.724 / 4.739 | 4.724 |
| main 8 | `247792a` | 4.809 / 4.785 / 4.855 | 4.809 |
| main 9 | `247792a` | 4.919 / 4.999 / 5.001 | 4.999 |
| main 10 | `247792a` | 4.810 / 4.902 / 5.027 | 4.902 |
| main 11 | `247792a` | 4.727 / 4.941 / 4.897 | 4.897 |
| main 12 | `247792a` | 4.797 / 4.786 / 4.787 | 4.787 |
| branch 1 | `dd233de` | 4.226 / 4.704 / 4.216 | 4.226 |
| branch 2 | `dd233de` | 4.354 / 4.364 / 4.363 | 4.363 |
| branch 3 | `dd233de` | 4.236 / 4.242 / 4.422 | 4.242 |
| branch 4 | `dd233de` | 4.229 / 4.223 / 4.236 | 4.229 |
| branch 5 | `dd233de` | 4.632 / 4.232 / 4.226 | 4.232 |
| branch 6 | `dd233de` | 4.228 / 4.229 / 4.446 | 4.229 |
| branch 7 | `0541999` | 4.219 / 4.221 / 4.224 | 4.221 |
| branch 8 | `0541999` | 4.282 / 4.263 / 4.258 | 4.263 |
| branch 9 | `0541999` | 4.394 / 4.384 / 4.364 | 4.384 |

Over all 36 main runs (12 sessions) the median is 4.792 s (range 4.716 to 5.027 s) and over all 27 branch runs (9 sessions) it is 4.242 s (range 4.216 to 4.704 s). Peak footprint was 10,010 to 10,012 MiB on main and 9,799 to 9,800 MiB on the branch. The main sessions were built from the head of PR #20 (`247792a`), whose `src/` and `phase2/` trees equal `b2dc93e`.

## Method

- Hardware: Apple M4 Pro, 24 GB (25,769,803,776 bytes), `Mac16,8`, macOS 26.6.2 (Build 25G83).
- Cap emulation: a wired-memory balloon of 8192 MiB (the writeup's 16 GB cap), expert cache budget 9216 MiB, fixed 384 MiB state reserve on both arms, plain arm, one process per run. The page cache is evicted before each run.
- Prompts: the `gen20` set (20 prompts, up to 128 new tokens each), run as one pass per run. `long_ledger` is the prompt with 2,693 input token ids and `long_registry` the one with 913.
- Time to first token: elapsed time from the start of the request to the moment the first generated token id is ready, so it covers the whole prefill up to the first generated token.
- Builds: base is `main` at `b2dc93e`. The new runs used `dd233de` (binary `b4e2acde03a2`) in pairs 1 to 3 and `0541999` (binary `23e09d49e5ba`) in pairs 4 to 6; the binary ids are the first 12 hex digits of each `dflash2_run` sha256. PR #23 merged as `de4d27b`.
- Pairs and order: two sets of three pairs. Within each set the runs went base, new, base, new, base, new. The headline figure for each arm is the median of its six runs (the mean of the middle two).

Conditions of each run (memory pressure level and swap change are as seen by the harness's monitor; peak footprint is the process's maximum physical footprint):

| Run | Load average at start (1, 5, 15 min) | Seconds at memory pressure level 2 | Swap change (MiB) | Peak footprint (MiB) |
|---|---:|---:|---:|---:|
| `b2dc93e` pair 1 | 2.75, 2.36, 2.11 | 38.6 | +145 | 10,015 |
| `dd233de` pair 1 | 1.57, 2.09, 2.04 | 15.0 | -40 | 9,803 |
| `b2dc93e` pair 2 | 2.01, 2.15, 2.07 | 9.6 | +24 | 10,015 |
| `dd233de` pair 2 | 2.13, 2.03, 2.02 | 11.2 | -32 | 9,804 |
| `b2dc93e` pair 3 | 2.37, 2.18, 2.08 | 10.2 | -13 | 10,015 |
| `dd233de` pair 3 | 2.55, 2.38, 2.18 | 49.2 | -94 | 9,804 |
| `b2dc93e` pair 4 | 1.60, 2.07, 2.14 | 102.6 | +230 | 10,008 |
| `0541999` pair 4 | 1.94, 2.06, 2.12 | 0.0 | -24 | 9,803 |
| `b2dc93e` pair 5 | 1.84, 2.02, 2.10 | 7.4 | -23 | 10,015 |
| `0541999` pair 5 | 1.99, 2.05, 2.10 | 14.8 | -16 | 9,804 |
| `b2dc93e` pair 6 | 2.76, 2.16, 2.12 | 17.0 | +33 | 10,015 |
| `0541999` pair 6 | 1.85, 2.07, 2.09 | 3.8 | +0 | 9,804 |

All twelve runs completed and were marked stable. The highest memory pressure level reached was 2 in eleven runs and 1 in one (pair 4's new run), and the largest swap growth was 230 MiB (pair 4, base). The state-reserve warning printed by every new run reads: the fixed 384 MiB is below the 989 MiB (pairs 1 to 3) or 990 MiB (pairs 4 to 6) the run is estimated to need, and the peak footprint can exceed the budget by about 605 or 606 MiB.

## Limits

- Six pairs per arm, run as two sets of three interleaved pairs, with the new build differing between the sets (dd233de in pairs 1 to 3, 0541999 in pairs 4 to 6). The headline is the median of the six runs of each arm. The base arm's runs span 0.28 s and the new arm's span 0.94 s on long_ledger, and most of the new arm's spread comes from one slow run, so the second decimal of a median is not resolved.
- One machine, one model, one pack, one cap emulation (16 GB: 8192 MiB balloon, 9216 MiB expert cache budget), plain decode only. The speculative arm was not run, and the automatic state reserve of PR #23 was not used here.
- Both arms use the fixed 384 MiB state reserve. The new build's estimate for this prompt is 989 MiB (pairs 1 to 3) and 990 MiB (pairs 4 to 6), so the run prints a warning that the reserve is 605 and 606 MiB short and that the peak footprint can exceed the budget by that much. The peak footprint was 10,015 MiB on the base build and 9,804 MiB on the new build at a 9216 MiB budget, so both arms ran above the budget, the new arm by less.
- The pairs were interleaved but the order inside each pair was fixed (base first), so a drift in machine state across a pair would affect the two builds unequally. Memory pressure was not flat: the slowest base run (pair 4) spent 102.6 s at pressure level 2 and grew swap by 230 MiB, and the slow new run (pair 3) spent 49.2 s at level 2. See the conditions table.
- The new build in this receipt is not the merged commit. The runs used dd233de and 0541999; the head of PR #23 has one more code commit (5793bba, the harness's state-reserve estimate only) and a merge of main that touches documentation only, and de4d27b is the squash of that head. The engine sources under src/ of 0541999 equal those of de4d27b; dd233de differs from them only in a buffer-size computation that 0541999 moved into a helper in src/kernels/sparse_attn.h and sparse_attn.m, and in the harness's state estimate, which is not used when the reserve is fixed.
- Output tokens are not identical to main: 4 of 20 prompts differ (see Output identity). KL was not re-scored on the published pack. The quality evidence is the teacher-forced logit comparison quoted under Output identity, which the pull request measured at the FP16 commit, not the pack KL receipt.
- The paired medians of the prompts of 34 to 102 tokens range from -64 to +27 ms; with six pairs and run-to-run noise of a few tens of milliseconds the sign of most of them is not resolved, and the receipt reports them as measured.
- No rival engine was run in this receipt, and the base build's binary id was not recorded in the raw run files, so the base arm is identified by its source commit only.
- The unballooned sessions come from a different build of main (the head of PR #20, whose src and phase2 trees equal b2dc93e) and from a branch build that changed from dd233de to 0541999 partway through. They are a secondary check, not an A/B: six of the twelve main sessions were taken before any branch session existed.
