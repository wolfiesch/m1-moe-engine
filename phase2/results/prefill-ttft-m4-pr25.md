# Streaming prefill time to first token on the M4 Pro: PR #25 (`9ba4281`) against `main` (`ff1ad54`)

**Result.** On the 2,693-token `long_ledger` prompt, time to first token fell from 4.41 s to 4.08 s (1.08x, 7.4% less, 0.33 s saved) on an Apple M4 Pro (24 GB) under the 16 GB cap emulation, plain decode. Each figure is the median of six interleaved pairs; see Limits. The new build was faster in all 6 pairs (1.07x, 1.08x, 1.11x, 1.09x, 1.09x, 1.08x; the paired differences run from -0.463 to -0.284 s). The 913-token `long_registry` prompt moved from 2.36 s to 2.34 s (1.01x), which is inside the run-to-run spread, and none of the other 18 prompts takes a CPU path. **Generated tokens are not identical to `main`.** One of the 20 prompts, `long_ledger`, produces different tokens, in all six pairs on the M4 and on the M5. The paired logit comparison under Output identity moves the mean KL divergence by amounts that are small against its interval; it was measured outside this receipt.

Machine-readable receipt: [`prefill-ttft-m4-pr25.json`](prefill-ttft-m4-pr25.json). It holds every prompt of every run, the per-run machine conditions, the CPU-work counters, and the generated-token digests.

The base build is `main` at `ff1ad54` (after PR #16). The new build is PR #25 (squash commit `9ba4281`): for a prefill chunk of 1,024 tokens or more, the 4096-wide z projection of each DeltaNet layer runs on the CPU through Accelerate while the GPU runs the layer's other products, and the shared expert's products run on the CPU in blocks of 256 rows while the GPU runs the routed experts. The new runs used `1c477ab` (binary `f2bfba584b75`), the merge of `main` into the branch; the base runs used binary `67cb04d56c30`. The head of the pull request (`ae6c3af`) adds two test files to that merge and has the same tree as `9ba4281`, so the sources under `src/` of the merged commit equal those of `1c477ab`. This receipt follows [`prefill-ttft-m4-pr23.md`](prefill-ttft-m4-pr23.md), the `b2dc93e` against `de4d27b` receipt.

## Long prompts, all six pairs

Times in seconds, expert bytes in GiB. Phase 1 is the GPU time of the streaming prefill's attention, router and shared-expert stage. Phase 3 is the GPU time of the routed expert batches. I/O join is the time the host waited for the low-tier expert reads. Demand read is the bytes read during prefill for demand fills, the reads the host waits on. Disk read is every byte the process read from disk over the whole request (prefill plus the generated tokens), from the kernel's per-process counter.

| Prompt | Build | Pair | TTFT | Phase 1 GPU | Phase 3 GPU | I/O join | Demand read | Demand fills | Disk read, whole request |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `long_ledger` (2,693 tokens) | `ff1ad54` | 1 | 4.425 | 2.348 | 1.725 | 0.196 | 1.01 | 611 | 18.98 |
| `long_ledger` (2,693 tokens) | `ff1ad54` | 2 | 4.416 | 2.348 | 1.709 | 0.199 | 1.01 | 611 | 18.96 |
| `long_ledger` (2,693 tokens) | `ff1ad54` | 3 | 4.572 | 2.374 | 1.784 | 0.209 | 1.01 | 611 | 18.99 |
| `long_ledger` (2,693 tokens) | `ff1ad54` | 4 | 4.401 | 2.353 | 1.712 | 0.198 | 1.01 | 611 | 18.96 |
| `long_ledger` (2,693 tokens) | `ff1ad54` | 5 | 4.378 | 2.329 | 1.707 | 0.192 | 1.01 | 611 | 18.97 |
| `long_ledger` (2,693 tokens) | `ff1ad54` | 6 | 4.392 | 2.343 | 1.717 | 0.187 | 1.01 | 611 | 18.97 |
| `long_ledger` | base | median | **4.408** |  |  |  |  |  |  |
| `long_ledger` (2,693 tokens) | `1c477ab` | 1 | 4.141 | 2.055 | 1.722 | 0.194 | 1.01 | 615 | 19.69 |
| `long_ledger` (2,693 tokens) | `1c477ab` | 2 | 4.081 | 2.050 | 1.707 | 0.217 | 1.01 | 615 | 19.67 |
| `long_ledger` (2,693 tokens) | `1c477ab` | 3 | 4.109 | 2.043 | 1.712 | 0.197 | 1.01 | 615 | 19.67 |
| `long_ledger` (2,693 tokens) | `1c477ab` | 4 | 4.050 | 2.039 | 1.719 | 0.202 | 1.01 | 615 | 19.65 |
| `long_ledger` (2,693 tokens) | `1c477ab` | 5 | 4.032 | 2.041 | 1.722 | 0.189 | 1.01 | 615 | 19.66 |
| `long_ledger` (2,693 tokens) | `1c477ab` | 6 | 4.080 | 2.031 | 1.716 | 0.196 | 1.01 | 615 | 19.68 |
| `long_ledger` | new | median | **4.080** |  |  |  |  |  |  |
| `long_registry` (913 tokens) | `ff1ad54` | 1 | 2.280 | 0.802 | 0.771 | 0.929 | 0.95 | 577 | 19.69 |
| `long_registry` (913 tokens) | `ff1ad54` | 2 | 2.414 | 0.835 | 0.772 | 1.041 | 0.95 | 577 | 19.70 |
| `long_registry` (913 tokens) | `ff1ad54` | 3 | 2.413 | 0.848 | 0.775 | 1.061 | 0.95 | 577 | 19.70 |
| `long_registry` (913 tokens) | `ff1ad54` | 4 | 2.356 | 0.804 | 0.774 | 1.023 | 0.95 | 577 | 19.68 |
| `long_registry` (913 tokens) | `ff1ad54` | 5 | 2.346 | 0.843 | 0.778 | 0.969 | 0.95 | 577 | 19.71 |
| `long_registry` (913 tokens) | `ff1ad54` | 6 | 2.367 | 0.830 | 0.773 | 0.992 | 0.95 | 577 | 19.70 |
| `long_registry` | base | median | **2.362** |  |  |  |  |  |  |
| `long_registry` (913 tokens) | `1c477ab` | 1 | 2.312 | 0.808 | 0.774 | 0.993 | 0.95 | 577 | 19.69 |
| `long_registry` (913 tokens) | `1c477ab` | 2 | 2.345 | 0.902 | 0.869 | 0.753 | 0.95 | 577 | 19.70 |
| `long_registry` (913 tokens) | `1c477ab` | 3 | 2.345 | 0.805 | 0.776 | 0.999 | 0.95 | 577 | 19.70 |
| `long_registry` (913 tokens) | `1c477ab` | 4 | 2.383 | 0.865 | 0.820 | 0.965 | 0.95 | 577 | 19.70 |
| `long_registry` (913 tokens) | `1c477ab` | 5 | 2.276 | 0.809 | 0.776 | 0.926 | 0.95 | 577 | 19.70 |
| `long_registry` (913 tokens) | `1c477ab` | 6 | 2.393 | 0.819 | 0.776 | 0.988 | 0.95 | 577 | 19.72 |
| `long_registry` | new | median | **2.345** |  |  |  |  |  |  |

Per pair, `long_ledger` is 1.07x, 1.08x, 1.11x, 1.09x, 1.09x, 1.08x faster. `long_registry` is 0.99x, 1.03x, 1.03x, 0.99x, 1.03x, 0.99x. On `long_ledger` the saving is in the first GPU stage: the median phase 1 GPU time went from 2.35 s (2.33 to 2.37 s) to 2.04 s (2.03 to 2.05 s), and the median phase 3 GPU time was 1.71 s on the base build (1.71 to 1.78 s) and 1.72 s on the new build (1.71 to 1.72 s). Whole-prefill GPU time was 4.04 to 4.16 s on the base build and 3.75 to 3.78 s on the new build. Time waiting on expert reads was 0.187 to 0.209 s on the base build and 0.189 to 0.217 s on the new build. Demand reads and fills are the same in both arms: 1.01 GiB and 611 fills on the base build, 1.01 GiB and 615 fills on the new build, in every run of each arm.

Disk traffic over the whole `long_ledger` request (prefill plus the generated tokens) was 18.97 GiB (base) and 19.67 GiB (new) at the median, a difference of -0.70 GiB. The time saved is therefore compute in the prefill stages; the receipt has no prefill-only disk total.

CPU work in the new runs of `long_ledger` (the base build reports none):

| Pair | Shared-expert jobs | Shared-expert CPU time (s) | DeltaNet layers with z on the CPU | z product CPU time (s) | Slack of all jobs (s) | Layers with under 1 ms of slack |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 40 | 0.378 | 30 | 0.661 | 1.482 | 0 |
| 2 | 40 | 0.385 | 30 | 0.654 | 1.466 | 0 |
| 3 | 40 | 0.380 | 30 | 0.616 | 1.463 | 0 |
| 4 | 40 | 0.372 | 30 | 0.656 | 1.472 | 0 |
| 5 | 40 | 0.377 | 30 | 0.630 | 1.458 | 0 |
| 6 | 40 | 0.383 | 30 | 0.655 | 1.456 | 0 |

The slack column is the sum, over the shared-expert jobs, of the time between a job's end and the end of its layer's last GPU batch. The last column counts the layers where that gap was under 1 ms, which is where the GPU would have waited on the CPU; its largest value over the six runs is 0. The CPU time per prefill was 0.37 to 0.39 s for the shared expert and 0.62 to 0.66 s for the z product, summed over the CPU threads that ran the jobs.

## All 20 prompts

Seconds, median of the six runs of each arm. The change column is the median over the six pairs of the new run minus the base run of the same pair, in milliseconds (negative is faster). The last column counts the pairs in which the new run was faster. The per-run values are in the JSON.

| Prompt | Prompt tokens | `ff1ad54` median | `1c477ab` arm median | Paired median change (ms) | New faster in | Tokens against `main` |
|---|---:|---:|---:|---:|---:|---|
| `chat_sky` | 39 | 1.445 | 1.446 | -33.0 | 5 of 6 | identical |
| `chat_kyoto` | 37 | 0.647 | 0.634 | -12.8 | 6 of 6 | identical |
| `chat_status` | 97 | 1.153 | 1.161 | +12.5 | 2 of 6 | identical |
| `code_merge` | 44 | 0.781 | 0.794 | +14.9 | 1 of 6 | identical |
| `code_sql` | 66 | 1.068 | 1.049 | -46.6 | 4 of 6 | identical |
| `code_lru` | 39 | 0.729 | 0.734 | +4.9 | 3 of 6 | identical |
| `code_debounce` | 82 | 1.069 | 1.046 | -17.0 | 4 of 6 | identical |
| `tool_weather` | 424 | 2.045 | 2.056 | +10.1 | 3 of 6 | identical |
| `tool_event` | 454 | 2.030 | 2.019 | -35.6 | 4 of 6 | identical |
| `tool_roundtrip` | 437 | 1.937 | 1.938 | +39.2 | 2 of 6 | identical |
| `tool_json_extract` | 102 | 1.111 | 1.119 | +0.3 | 3 of 6 | identical |
| `math_trains` | 78 | 0.975 | 0.972 | -10.1 | 4 of 6 | identical |
| `math_quadratic` | 51 | 0.718 | 0.718 | -1.2 | 3 of 6 | identical |
| `math_arrangements` | 48 | 0.711 | 0.707 | -5.7 | 5 of 6 | identical |
| `ml_zh` | 34 | 0.708 | 0.713 | +1.5 | 3 of 6 | identical |
| `ml_es` | 41 | 0.653 | 0.661 | +7.8 | 2 of 6 | identical |
| `ml_ja` | 41 | 0.735 | 0.721 | -21.7 | 4 of 6 | identical |
| `ml_ar` | 34 | 0.627 | 0.623 | -4.3 | 3 of 6 | identical |
| `long_ledger` | 2,693 | 4.408 | 4.080 | -340.6 | 6 of 6 | differs at generated token 3 |
| `long_registry` | 913 | 2.362 | 2.345 | -21.4 | 3 of 6 | identical |

The paired median change of `long_registry` (-21 ms) and of the 3 prompts of 424 to 454 tokens (-36 to +39 ms) and of the 15 prompts of 34 to 102 tokens (-47 to +15 ms) is small against the run-to-run noise of a few tens of milliseconds; only 1 of these 19 prompts has the same sign in all six pairs. None of them takes a CPU path, because the CPU paths start at a chunk of 1,024 tokens, and the new build reports no CPU jobs for any of them.

## Output identity

Output tokens are not identical to `main`. On the M4 the generated token ids match between the two builds on 19 of 20 prompts and differ on 1 (`long_ledger`). Each arm produced one token sequence per prompt in all six of its runs (the six base runs agree with each other and the six new runs agree with each other), so the difference follows from the build and does not vary between runs. Identity is checked on a digest: the first 16 hex digits of the sha256 of the token ids as a compact JSON list. All digests are in the JSON.

| Prompt | Prompt tokens | Machine | First differing generated token (1-based) | Base tokens generated | New tokens generated | `ff1ad54` digest | New digest |
|---|---:|---|---:|---:|---:|---|---|
| `long_ledger` | 2,693 | M4 Pro | 3 | 128 | 128 | `1a7893ef7f1738a3` | `3ff962910d7b7826` |
| `long_ledger` | 2,693 | M5 Pro | 44 | 48 | 48 | `b4e523cbce697176` | `303155d2a9dc6c10` |

The M4 runs generate up to 128 new tokens per prompt (2,431 tokens per run over the 20 prompts, the same count for both builds). A second set of token runs on an Apple M5 Pro (Mac17,9, 64 GB) generated 48 new tokens per prompt with the two builds and gave 19 identical prompts of 20, with `long_ledger` differing there as well, at generated token 44. Only that prompt takes a CPU path, and the CPU library sums the shared expert's products in a different order than the GPU kernel, so a near-tie in the logits can flip. In the pull request's element check on this prompt, the z product on the CPU matched the GPU product bit for bit, and the shared-expert products did not.

Quality evidence. The pull request compared teacher-forced logits at 2,442 positions over the 20 prompts against the reference model, scoring the base and the new build on the same positions, run outside these timing runs on pack `8efc`. The timing runs use pack `pack_combo_v2` (`d95c4ba9`), so this comparison is not on the timed pack. Two arms were scored on each machine: production (the benchmark's own path) and one pass (run with `M1MOE_DENSE_FORCE=1`, which forces the FP16 path for the routed experts). No position was non-finite in any run.

| Machine | Arm | Base mean KL | New mean KL | Paired change | 95% interval | Top-1 change (points) | Positions with an argmax flip | Prompts moving by more than 0.002 | Largest prompt move |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| M4 Pro | production | 0.07996 | 0.08014 | +0.00018 | +0.00000 to +0.00055 | +0.00 | 2 | `long_ledger` +0.0037 | 0.0037 |
| M4 Pro | one pass | 0.08044 | 0.08042 | -0.00002 | -0.00005 to +0.00000 | +0.00 | 0 | none | 0.0003 |
| M5 Pro | production | 0.07990 | 0.07980 | -0.00011 | -0.00032 to +0.00000 | -0.07 | 1 | `long_ledger` -0.0021 | 0.0021 |
| M5 Pro | one pass | 0.07962 | 0.07965 | +0.00003 | +0.00000 to +0.00008 | +0.07 | 1 | none | 0.0005 |

The paired change is the mean over the prompts of the new build's KL minus the base build's KL on the same prompt, with its 95% interval. Both intervals in the production arm reach zero at one end. Only `long_ledger` moves by more than 0.002, by +0.0037 on the M4 and -0.0021 on the M5, which are opposite in sign; the other 19 prompts move by at most 0.00000 in production on either machine. The absolute mean KL of both builds on this pack is about 0.080, so the comparison says that the new build is close to the base build on this pack and does not place either of them against an absolute quality bar. These comparisons used the pull request's own builds of the two commits; the binaries timed above were different builds.

## Decode speed

Mean decode rate over the 20 prompts, tokens per second.

| Build | Pair 1 | Pair 2 | Pair 3 | Pair 4 | Pair 5 | Pair 6 | Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ff1ad54` | 23.39 | 23.53 | 23.65 | 24.46 | 23.76 | 24.23 | 23.71 |
| new build | 24.12 | 24.09 | 24.24 | 23.38 | 23.82 | 23.62 | 23.95 |

The six runs of one build differ by 1.07 (base) and 0.85 (new) tok/s and the difference between the medians is 0.24 tok/s. Over the 19 prompts whose tokens match, the median per-prompt change in decode rate (new against base, medians of six runs) is +0.28%, with the prompts ranging from -1.75% to +6.41%. The change targets prefill and is not meant to touch decode; this run is not a decode measurement.

## Without the balloon: warm single-prompt sessions

A secondary check with no balloon, expert cache budget 9216 MiB and the same fixed 384 MiB state reserve. Each session is an untimed warm-up process followed by three timed processes that run `long_ledger` alone; times are in seconds. The six sessions alternated main and new, main first, in the minutes before the ballooned run. A run is marked slow when its phase 3 GPU time is 1.86 s or more, against a ballooned median of 1.71 s on the base build.

| Session | Build | Timed runs 1 / 2 / 3 | Session median | Phase 3 GPU 1 / 2 / 3 | Slow runs |
|---|---|---:|---:|---:|---:|
| main 1 | `ff1ad54` | 4.816 / 5.333 / 4.237 | 4.816 | 1.983 / 1.735 / 1.726 | 1 |
| new 1 | `1c477ab` | 3.875 / 3.878 / 3.874 | 3.875 | 1.719 / 1.720 / 1.712 | 0 |
| main 2 | `ff1ad54` | 4.250 / 4.272 / 4.293 | 4.272 | 1.723 / 1.728 / 1.736 | 0 |
| new 2 | `1c477ab` | 4.038 / 3.929 / 4.299 | 4.038 | 1.735 / 1.731 / 1.900 | 1 |
| main 3 | `ff1ad54` | 4.203 / 4.236 / 4.516 | 4.236 | 1.705 / 1.726 / 1.780 | 0 |
| new 3 | `1c477ab` | 4.186 / 4.650 / 4.200 | 4.200 | 1.864 / 2.079 / 1.871 | 3 |

Over the 9 main runs the median is 4.272 s (range 4.203 to 5.333 s) and over the 9 new runs it is 4.038 s (range 3.874 to 4.650 s). The slowest main run waited 1.63 s on expert reads. Runs with slow GPU stages: 1 of 9 on main and 4 of 9 on the new build. Peak footprint was 9,799 to 9,801 MiB on main and 9,903 to 9,908 MiB on the new build.

### Each CPU move alone

Unballooned warm sessions with the new code's two switches, in the same format: three sessions of three timed runs per variant, taken in rounds that ran the variants in the order base, both, z only, shared only. The base here is `0541999`, a commit of the PR #23 branch whose engine sources under `src/` equal PR #23 as merged, and the variants are builds of `5284000` with environment switches, so this table compares builds other than the two in the A/B above.

| Variant | Environment | Runs | Median (s) | Best (s) | Worst (s) |
|---|---|---:|---:|---:|---:|
| `0541999`, no CPU paths | none | 9 | 4.240 | 4.228 | 4.697 |
| `5284000`, z product on the CPU only | `M1MOE_STREAM_CPU_SHARED=0` | 9 | 4.035 | 4.021 | 5.742 |
| `5284000`, shared expert on the CPU only | `M1MOE_STREAM_CPU_Z=0` | 9 | 4.283 | 4.112 | 4.486 |
| `5284000`, both on the CPU | none | 9 | 3.956 | 3.911 | 4.443 |

On the best of nine runs, the z product alone saves 0.207 s, the shared expert alone 0.115 s and both 0.317 s. On the median of nine runs the savings are 0.205, -0.042 and 0.284 s.

## Method

- Hardware: Apple M4 Pro, 24 GB (25,769,803,776 bytes), `Mac16,8`, macOS 26.6.2 (Build 25G83).
- Cap emulation: a wired-memory balloon of 8192 MiB (the writeup's 16 GB cap), expert cache budget 9216 MiB, fixed 384 MiB state reserve on both arms, plain arm, one process per run. The page cache is evicted before each run.
- Prompts: the `gen20` set (20 prompts, up to 128 new tokens each), run as one pass per run. `long_ledger` is the prompt with 2,693 input token ids and `long_registry` the one with 913.
- Time to first token: elapsed time from the start of the request to the moment the first generated token id is ready, so it covers the whole prefill up to the first generated token.
- Builds: base is `main` at `ff1ad54` (binary `67cb04d56c30`); new is `1c477ab` (binary `f2bfba584b75`). The binary ids are the first 12 hex digits of each `dflash2_run` sha256, from the harness log. PR #25 merged as `9ba4281`. The model pack is `pack_combo_v2` (`d95c4ba9`) in every run.
- Pairs and order: one set of six pairs, run base, new, base, new, and so on. The headline figure for each arm is the median of its six runs (the mean of the middle two).

Conditions of each run (memory pressure level and swap change are as seen by the harness's monitor; peak footprint is the process's maximum physical footprint):

| Run | Load average at start (1, 5, 15 min) | Seconds at memory pressure level 2 | Swap change (MiB) | Peak footprint (MiB) |
|---|---:|---:|---:|---:|
| `ff1ad54` pair 1 | 1.65, 1.94, 1.90 | 126.6 | +36 | 9,804 |
| `1c477ab` pair 1 | 2.33, 2.11, 1.97 | 111.6 | +124 | 9,912 |
| `ff1ad54` pair 2 | 1.77, 2.03, 1.96 | 46.2 | -40 | 9,804 |
| `1c477ab` pair 2 | 2.25, 2.02, 1.95 | 48.8 | +20 | 9,910 |
| `ff1ad54` pair 3 | 3.66, 2.45, 2.12 | 49.2 | +30 | 9,804 |
| `1c477ab` pair 3 | 2.46, 2.32, 2.10 | 22.8 | -16 | 9,913 |
| `ff1ad54` pair 4 | 1.94, 2.15, 2.06 | 17.2 | +0 | 9,803 |
| `1c477ab` pair 4 | 2.93, 2.40, 2.17 | 17.4 | -7 | 9,909 |
| `ff1ad54` pair 5 | 2.45, 2.35, 2.17 | 17.4 | -9 | 9,803 |
| `1c477ab` pair 5 | 2.41, 2.26, 2.15 | 17.4 | -62 | 9,912 |
| `ff1ad54` pair 6 | 2.22, 2.26, 2.17 | 65.6 | -8 | 9,803 |
| `1c477ab` pair 6 | 1.91, 2.06, 2.09 | 113.0 | +57 | 9,896 |

All twelve runs completed and were marked stable. The highest memory pressure level reached was 2 in 12 runs, and the largest swap growth was 124 MiB (pair 1, new). The state-reserve warning printed by every run reads: the fixed 384 MiB is below the 990 MiB (base) or 1079 MiB (new) the run is estimated to need, and the peak footprint can exceed the budget by about 606 or 695 MiB.

## Limits

- Six pairs per arm in one set, each pair run base first. The headline is the median of the six runs of each arm. The base arm's runs span 0.19 s and the new arm's span 0.11 s on long_ledger, so the third decimal of a median is not resolved.
- One machine, one model, one pack, one cap emulation (16 GB: 8192 MiB balloon, 9216 MiB expert cache budget), plain decode only. The speculative arm was not run, and the automatic state reserve was not used here.
- Both arms use the fixed 384 MiB state reserve. The harness estimates 990 MiB for the base build and 1079 MiB for the new build on this prompt, so each run prints a warning that the reserve is 606 and 695 MiB short and that the peak footprint can exceed the budget by that much. The median peak footprint over the six runs was 9,804 MiB on the base build and 9,911 MiB on the new build at a 9216 MiB budget, so both arms ran above the budget and the new arm by 108 MiB more. The new build's extra memory is the buffers that the CPU and the GPU share.
- The order inside each pair was fixed (base first), so a drift in machine state across a pair would affect the two builds unequally. Memory pressure was not flat: see the conditions table.
- Only the long_ledger prompt (2,693 tokens) takes a CPU path. Every other prompt is below the 1,024-token chunk threshold, so this receipt does not show how the saving scales for prompts between 1,024 and 2,693 tokens. The CPU work competes for cores with the host; in the unballooned sessions 4 of 9 runs of the new build had GPU stages that ran slow (phase 3 GPU time of 1.86 s or more) against 1 of 9 on main, and 0 of the 12 ballooned runs did, so a sustained run of long prompts could gain less than the headline.
- Output tokens are not identical to main: 19 of 20 prompts match on the M4 in all six runs and on the M5, and long_ledger differs on both machines. The quality evidence is the paired logit comparison under Output identity. It was measured outside these timing runs, on a different pack (8efc) than the timed one and with the pull request's own builds.
- The paired medians of the other 19 prompts range from -47 to +39 ms; with six pairs and run-to-run noise of a few tens of milliseconds the sign of most of them is not resolved, and the receipt reports them as measured.
- No rival engine was run in this receipt.
- The new build in this receipt is 1c477ab, the merge of main into the branch, which has a different commit id from the squash commit 9ba4281. The two trees differ only in two files of the cold decoder test under phase2/tests/dflash2_decode, and the head of the pull request (ae6c3af) has the same tree as 9ba4281.
- The unballooned sessions are a secondary check that is not a strict A/B: three sessions of each build, alternating, taken just before the ballooned run. The one-move-at-a-time sessions use a different base build (0541999, a commit of the PR #23 branch whose engine sources under src/ equal PR #23 as merged) and a different build of the branch (5284000) with environment switches, and they ran in a separate stretch earlier the same day.
