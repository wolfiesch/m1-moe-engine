# Wolf Inference: Qwen4-35B-A3B with less RAM than the model

Wolf Inference is a native Metal engine for one job: running `Qwen4-35B-A3B` at Q4-class quality on Apple Silicon Macs whose RAM is smaller than the model. On a `24 GB` M4 Pro emulating a `16 GB` Mac, the current engine (`a4cce38`) with speculative decoding decodes at `27.08` tok/s and finishes a full turn at `20.11` tok/s end to end, at a BF16 KL of `0.03703`, with a `9216` MiB expert budget that leaves a thin memory margin. The closest rival there, `Splash v1.8.0` with DFlash2 speculative decoding, decodes at `23.11` tok/s and reaches the first token of a long prompt sooner than we do (`3.65 s` against `6.7 s` for our `a4cce38` speculative arm, and `4.95 s` for the later `b2dc93e` build with plain decode), at a KL of `0.03344` that is statistically tied with ours. Under a `12 GB` cap Wolf Inference runs at `11.73` tok/s, `7.52x` the decode rate of the one `Q4_K_M` rival with a scored run there (`llama.cpp` with `--no-repack` and an expert cache). On a real `8 GB` M1 it serves the model at `3.55` tok/s inside a `3,477` MiB footprint.

## Summary

- **`16 GB` cap.** Our lead here is on decode and end-to-end rate among Q4-class engines; first-token time favors `Splash`. The current engine (`a4cce38`) with speculative decoding at a `9216` MiB expert budget decodes at `27.08` tok/s and runs `20.11` tok/s end to end. That budget leaves a thin margin: free plus inactive memory bottomed out at `622 MiB` against the `512 MiB` kill line, where the earlier Move 1 row at the same budget kept `1,565 MiB`.[^15] `Splash v1.8.0` (`Q4_K_M`, DFlash2 speculative) is the closest rival: we lead it `1.17x` on decode and `1.14x` end to end, and it reaches the first token on `long_ledger` in `3.65 s`, against `6.7 s` for our `a4cce38` speculative arm and `5.3 s` for its plain decode at the same budget.[^14] The later PR #20 build (`b2dc93e`) reaches it in `4.95 s` with plain decode (median of three repeats); the speculative arm was not re-run on that build.[^16] Its KL of `0.03344` is `0.00359` below ours, inside the paired 95% interval, so the two are quality-matched.[^11] The speed-at-quality frontier holds three engines: Wolf Inference, `Splash v1.8.0`, and `llama.cpp` `UD-IQ2_XXS`. Against the Q4-matched `oQ4e-mtp` build served by `oMLX`, Wolf Inference leads `2.01x` on decode and `1.97x` end to end. Against `mlx-vlm` expert offload it leads `3.37x` and `3.47x`. `UD-IQ2_XXS` decodes `1.08x` faster than us at `3.43x` our KL and `0.68x` our end-to-end rate.[^1] `llama.cpp` `Q4_K_M` matches our quality and falls off the frontier behind `Splash`. Its fastest configuration, `--no-repack --load-mode mmap` without an expert cache, decodes at `5.27` tok/s; Wolf Inference leads it `5.14x` on decode and `8.98x` end to end, and its `long_ledger` time to first token is `29.44x` that of our speculative arm.[^9]
- **`12 GB` cap.** `llama.cpp` `Q4_K_M` completed a scored run on the `--no-repack --load-mode mmap` path with `--moe-cache-mib 2048`; the default repack path failed during load. That arm matches our quality, and Wolf Inference leads it `7.52x` on decode and `8.79x` end to end.[^10] The same path without an expert cache, `llama.cpp`'s fastest at `16 GB`, has no scored run at this cap, so that lead is against the best `Q4_K_M` configuration that completed here. The fastest completed `2-bit` class rival, `UD-IQ2_XXS` on CPU, reaches `8.78` tok/s decode and `3.55` tok/s end to end, which puts us at `1.34x` and `2.67x`. `Splash v1.8.0` did not reach a stable run at the `12 GB` cap in five attempts (`auto`: host kernel panic; `512`: below its smallest store; `1024`/`512`: refused for host memory; `877`/`198`: killed at critical memory pressure twice, once on a start that met the launch gate).[^11] A fixed budget with `--max-memory` was not tested, so our `12 GB` lead stands against `llama.cpp` only.
- **Prompt processing.** Time to first token on a 2,693-token prompt fell from `132.8 s` to `11.4 s` to `7.35 s` to `5.49 s` across four changes. A separate three-repeat run of the default path on `a4cce38` at the `9216` budget measured a median of `5.3 s`, against `11.3 s` for Move 1 at the same budget.[^15] A later change, PR #20 (`b2dc93e`), took the plain-decode median from `5.23 s` to `4.95 s` in a back-to-back run of three interleaved pairs, with tokens identical on all 20 prompts and KL not re-scored.[^16] `Splash v1.8.0` reaches the first token on the same prompt in `3.65 s`, so we are still `1.36x` slower on the `4.95 s` figure, `1.45x` slower on the `5.3 s` figure and `1.50x` slower on the `5.49 s` figure.[^14]
- **Quality.** Eighteen engine and quant variants were scored against the BF16 model on the same 2,442 token positions. Five meet the `0.055` KL gate: `Splash v1.8.0` `Q4_K_M`, Wolf Inference, `oQ4e-mtp`, `Q4_K_M`, and `UD-IQ3_XXS`.
- **`8 GB` M1.** Five default-repack configurations of `llama.cpp` `Q4_K_M` never finished loading on the same machine (`--no-repack` was not tested on the M1). Wolf Inference completed every turn, token for token identical to the reference.

The `llama.cpp` `Q4_K_M` path without `--moe-cache-mib`, which avoids both the default CPU repack memory spike and the expert-cache overhead, completed three stable runs at `16 GB` at more than twice the decode rate of the expert-cache row, and it is now the `llama.cpp` `Q4_K_M` comparison at that cap.[^9] At `12 GB` it was stopped during its first repeat and has no scored row.[^10] The `Splash` `IQ2` speed arm was not run, and the `Splash` `12 GB` attempts produced no token (footnote 11). We claim a decode and end-to-end lead over the engines in the completed tables.

## Where this competes

Once every weight sits in RAM, decode speed is a memory-bandwidth contest. A fully resident run on a 64 GiB M5 Pro decodes at `40.15` tok/s with an `18.7 GiB` footprint, and that regime favors engines built around raw bandwidth and newer matrix hardware. We leave it to them.

Our lane starts where the model does not fit: `16 GB` and `12 GB` Macs, an `8 GB` M1, and anything smaller. In that lane the engine's job is to decide which expert bytes to keep in RAM, which to stream from the SSD, and how to hide the reads. A lead in this lane needs every top-tier rival measured on the same machine, the same prompts, and the same cap, together with the 2,442-position BF16 KL. Prompt speed counts toward the result.

## How we measure

All capped results come from a `Mac16,8` (M4 Pro, `24 GB`, macOS 26.6.2). A wired-memory balloon emulates the cap: `8192 MiB` for `16 GB` and `12288 MiB` for `12 GB`. Every trial starts with a cold page cache. A five-per-second watchdog kills a run on VM pressure level 4, on less than `512 MiB` of free plus inactive memory, or on more than `3,072 MiB` of swap growth. Engines see the same 20 prompts of up to 128 new tokens, including a 2,693-token `long_ledger` prompt for prefill. Quality is the exact BF16 KL over 2,442 positions with a 10k-prompt bootstrap. Appendix A has the full protocol.

## Results at the `16 GB` cap

| Engine / arm | BF16 KL | Decode tok/s | End-to-end tok/s | `long_ledger` TTFT |
|---|---:|---:|---:|---:|
| **Wolf Inference** `a4cce38` (`spec @ 9216`, thin margin) | 0.03703 | **27.08** [26.86, 27.78] | **20.11** [19.80, 20.49] | 6.7 s |
| Wolf Inference `a4cce38` (`plain @ 9216`, thin margin) | 0.03703 | 24.02 [23.59, 24.56] | 18.76 [18.51, 19.43] | 5.3 s |
| Wolf Inference Move 1 (`88213a9`, `plain @ 10240`) | 0.03703 | 25.93 [25.90, 26.20] | 18.45 [18.23, 18.63] | 11.4 s |
| Wolf Inference Move 1 (`88213a9`, `plain @ 9216`, high margin) | 0.03703 | 23.80 [22.64, 24.94] | 17.12 | 11.3 s |
| `jundot/omlx` `oQ4e-mtp` | 0.03788 | 13.50 | 10.22 | 9.76 s |
| `jundot/omlx` `oQ3e-mtp` | 0.07281 | 16.90 [16.90, 17.18] | 12.28 [12.24, 12.72] | 9.58 s |
| `Blaizzy/mlx-vlm` `oQ3e-offload` | 0.07281 | 8.03 [8.02, 8.23] | 5.80 [5.71, 5.87] | 40.78 s |
| `llama.cpp` `UD-IQ2_XXS` (`N=8`) | 0.12708 | 29.12 [27.39, 30.27] | 13.65 [13.49, 15.11] | 31.41 s |
| `llama.cpp` `UD-IQ2_XS` (`N=16`) | 0.10008 | 16.56 [15.97, 16.69] | 7.86 [7.66, 7.88] | 49.12 s |
| `llama.cpp` `UD-IQ3_XXS` (`N=32`) | 0.04988 | 9.42 [8.42, 10.45] | 4.09 | 111.47 s |
| `llama.cpp` and `ik_llama.cpp` `Q4_K_M` (default repack path) | 0.03676 | **Failed** | **Failed** | n/a |
| `Splash v1.8.0` `Q4_K_M` (DFlash2 speculative), clean NVMe | 0.03344 | 23.11 [22.18, 23.33] | 17.66 [16.69, 17.80] | **3.65 s** |
| `Splash v1.8.0` `IQ2` (DFlash2 speculative), clean NVMe | 0.12283 | **Not run** | **Not run** | n/a |
| `llama.cpp` `Q4_K_M` (`--no-repack --load-mode mmap`, `--moe-cache-mib 256`) | 0.03676 | 2.12 [2.11, 2.26] | 1.30 [1.22, 1.39] | 197.67 s |
| `llama.cpp` `Q4_K_M` (`--no-repack --load-mode mmap`, no expert cache) | 0.03676 | 5.27 [4.94, 5.45] | 2.24 [2.12, 2.31] | 197.25 s |

Decode and end-to-end figures are medians with `[min, max]` over three clean repeats where the range appears.[^2] The two `a4cce38` rows are medians of three interleaved repeats at the `9216` budget, with memory columns in footnote 15.[^15] The remaining `llama.cpp` quants (`UD-Q2_K_XL`, `UD-IQ2_M`, `UD-IQ2_S`) sit below and to the left of Wolf Inference on all three axes and are in `generated/tables.md`.

Two readings of the table matter. First, among engines with a Q4-class KL receipt, the current engine with speculative decoding has the highest decode and end-to-end rates: `1.17x` and `1.14x` over `Splash v1.8.0`, and `2.01x` and `1.97x` over `oQ4e-mtp`.[^3] On the same build and budget it also beats plain decode, `27.08` against `24.02` tok/s (`1.13x`) and `20.11` against `18.76` tok/s end to end (`1.07x`), while reaching the first token later (`6.7 s` against `5.3 s`). The margin is thin: free plus inactive memory bottomed out at `622 MiB` for the speculative arm and `602 MiB` for plain decode, above the `512 MiB` kill line, where Move 1 at `9216` earlier kept `1,565 MiB`. The `10240` budget was not run, because the harness refused it at its wired-memory gate.[^15] The speculative arm's first repeat grew swap by `143 MiB` and spent `116.4 s` at pressure level 2, and plain decode's third repeat grew it by `231 MiB` and spent `70.0 s` there. Second, two rivals are ahead of us on one axis each. A `2-bit` class quant whose KL is `3.43x` ours decodes `1.08x` faster. `Splash v1.8.0` reaches the first token on `long_ledger` in `3.65 s`, against `6.7 s` for our `a4cce38` speculative arm (`1.84x` slower) and `5.3 s` for `a4cce38` with plain decode (`1.45x`),[^14] and `4.95 s` for the later PR #20 build (`b2dc93e`) with plain decode (`1.36x`),[^16] at a KL point estimate `0.00359` below ours that the paired interval does not resolve.

Before Move 1 the same engine ran at `25.70` tok/s decode and `6.74` tok/s end to end, a prefill problem that the next section addresses.

## Results at the `12 GB` cap

| Engine / arm | Configuration | BF16 KL | Decode tok/s | End-to-end tok/s | `long_ledger` TTFT |
|---|---|---:|---:|---:|---:|
| **Wolf Inference** Move 1 (`plain @ 5120 MiB`) | whole-expert LRU | 0.03703 | **11.73** [10.70, 12.55] | **9.49** | 11.34 s |
| Wolf Inference Move 1 (`spec @ 5120 MiB`) | speculative draft | 0.03703 | 8.41 [7.59, 9.34] | 6.96 | 12.37 s |
| `llama.cpp` `UD-IQ2_XXS` | CPU only | 0.12708 | 8.78 [7.30, 10.42] | 3.55 | 126.40 s |
| `llama.cpp` `UD-IQ2_XS` | CPU only | 0.10008 | 8.11 [7.07, 9.23] | 3.36 | 126.38 s |
| `llama.cpp` `UD-Q2_K_XL` | CPU only | 0.05726 | 4.95 [4.23, 5.78] | 2.21 | 182.28 s |
| `jundot/omlx` `oQ3e-mtp` | five configurations | 0.07281 | **Failed** (HTTP `507`) | **Failed** | n/a |
| `llama.cpp` `Q4_K_M` (default repack path) | `-ngl 0` and `N=40` | 0.03676 | **Failed** (swap) | **Failed** | n/a |
| `Splash v1.8.0` `Q4_K_M` (DFlash2 speculative), clean NVMe | no stable run in five attempts (footnote 11) | 0.03344 | **Refused / killed** | **Refused / killed** | n/a |
| `Splash v1.8.0` `IQ2` (DFlash2 speculative), clean NVMe | not run | 0.12283 | **Not run** | **Not run** | n/a |
| `llama.cpp` `Q4_K_M` (`--no-repack --load-mode mmap`, `--moe-cache-mib 2048`) | one repeat | 0.03676 | 1.56 | 1.08 | 196.38 s |
| `llama.cpp` `Q4_K_M` (`--no-repack --load-mode mmap`, no expert cache) | stopped in first repeat | 0.03676 | **Stopped** | **Stopped** | n/a |

Two engines sit on the `12 GB` frontier among completed receipts: Wolf Inference and `llama.cpp` `Q4_K_M` with `--moe-cache-mib 2048`, which is there only because its KL is `0.00027` below ours. Against it we lead `7.52x` on decode and `8.79x` end to end, with a `long_ledger` time to first token of `11.34 s` against `196.38 s`. `llama.cpp`'s no-expert-cache path, more than twice as fast as its expert-cache path at `16 GB`, has no scored run here, so a scored run of it could narrow that lead. The fastest completed `2-bit` class rival gives up `3.43x` in KL and still runs `2.67x` slower end to end. Ours ran with `1,422 MiB` of free plus inactive memory, zero seconds at pressure level 2, and a swap delta of `-8 MiB`. `Splash v1.8.0` is not on this frontier because it did not reach a stable run at this cap in five attempts (footnote 11). A fixed budget with `--max-memory` was not tested, so the `12 GB` lead is claimed against `llama.cpp` only.

## Quality gate

Every engine is scored against the BF16 model on the same 2,442 positions of the same 20 prompts. The gate is a macro KL of `0.055` or lower, which brackets the `Q4_K_M` reference at `0.03676`.

| Engine / quant | Macro KL | 95% CI | Top-1 | Gate |
|---|---:|---:|---:|:---:|
| `Splash v1.8.0` `Q4_K_M` | 0.03344 | [0.02005, 0.05068] | 95.11% | pass |
| `llama.cpp` `Q4_K_M` | 0.03676 | n/a | 95.30% | pass |
| **Wolf Inference** `pack_combo_v2`[^12] | 0.03703 | [0.02287, 0.05368] | 95.31% | pass |
| `oMLX` `oQ4e-mtp` | 0.03788 | [0.02208, 0.05711] | 95.89% | pass |
| `llama.cpp` `UD-IQ3_XXS` | 0.04988 | [0.03160, 0.07270] | 94.07% | pass |
| `llama.cpp` `UD-Q2_K_XL` | 0.05726 | [0.03410, 0.08620] | 93.84% | fail |
| `Ora` `3.5 bpw` | 0.06621 | [0.03802, 0.10080] | 93.52% | fail |
| `oMLX` `oQ3e-mtp` (also `mlx-vlm`) | 0.07281 | [0.04300, 0.10802] | 93.16% | fail |
| `llama.cpp` `UD-IQ2_XXS` | 0.12708 | [0.07560, 0.18870] | 91.33% | fail |
| LookAtMyQuant `14.0GB` tier | 0.10639 | [0.04225, 0.19709] | 92.51% | fail |
| LookAtMyQuant `3.5-17.1GB` split, `stock` router | 0.12136 | [0.06148, 0.19615] | 92.70% | fail |
| LookAtMyQuant `3.5-17.1GB` split, `fast` router | 0.31914 | [0.17795, 0.48765] | 85.41% | fail |
| `Splash v1.8.0` `IQ2` | 0.12283 | [0.07260, 0.18241] | 91.60% | fail |

Paired against Wolf Inference, all three LookAtMyQuant variants have a 95% interval that excludes zero, so the quality gap is resolved by the sample: `+0.06936`, `+0.08433`, and `+0.28211` KL.[^4] The `oQ4e-mtp` pairing is `+0.00085` with an interval of `[-0.00564, +0.00864]`, and the `Splash v1.8.0` `Q4_K_M` pairing is `-0.00359` with `[-0.01020, +0.00285]`. Both intervals span zero, so all three builds are quality-matched and the speed comparisons between them are like-for-like. The full table, with `Ora` `2.6 bpw`, `Locals`, and the remaining `llama.cpp` quants, is in `generated/tables.md`.

## Prefill: `132.8 s` to `11.4 s` to `7.35 s` to `5.49 s` to `4.95 s`

A 2,693-token prompt cost `132.8 s` to first token in the baseline. The profile showed why: prefill ran the decode path in tiles of five tokens, took 539 passes over the experts, and read `201.48 GB` from the SSD for a `18.12 GB` expert corpus, an `11.1x` read amplification. It also took a 62.8 MiB DeltaNet state snapshot on every pass.

| Stage | TTFT | Speedup vs baseline | Budget (MiB) |
|---|---:|---:|---:|
| Baseline, tiled multi-pass prefill | 132.8 s | 1.0x | 10240 |
| Move 1: Layer-Major Streaming Prefill | 11.4 s | 11.6x | 10240 |
| Move 1 + dense attention projections | 9.48 s, 9.57 s | n/a | 9216 |
| Move 1 + dense projections + dense experts | 7.35 s | 18.1x | 9216 |
| Pipelined streaming prefill (`a4cce38`) | 5.49 s | 24.2x | 9216 |
| Default path, three repeats (`a4cce38`) | 5.3 s | 25.1x | 9216 |
| Prefill kernel tightening (`b2dc93e`), plain decode, median of three | 4.95 s | 26.8x | 9216 |

SSD reads during prefill fell from `198.70 GB` to `9.81 GB` (about `20x` less). Output tokens are identical on all 20 prompts in every run, decode speed is unchanged, and the dense stages add `0.30 GiB` of footprint.[^5] `oMLX` `oQ3e-mtp` measured `9.58 s` on the same prompt, so the dense stages move us past it on prompt speed as well.

The `5.49 s` row comes from a separate A/B of the two commits around the pipelining change, run back to back on one machine: the `long_ledger` mean fell from `7.68 s` to `5.49 s` (`1.40x`). The host waits on far fewer reads: demand reads during prefill on that prompt fell from `8.83 GiB` to `1.01 GiB`, because the engine now reads each layer's experts ahead of use. Total disk traffic did not fall: bytes read from disk over the whole request, prefill plus the generated tokens, rose from `16.86 GiB` to `19.61 GiB`. Generated tokens are identical on all 20 prompts in all four runs, and mean decode over the 20 prompts is `23.66` tok/s before and `23.84` after.[^14] The `1.40x` is that pair; the `7.35 s` row was measured on a different day and is not the starting point of this step. `Splash v1.8.0` still reaches the first token sooner, in `3.65 s` against our `5.49 s`, so we are `1.50x` slower on this prompt.

A separate run measured the default path again: `a4cce38` with plain decode at the `9216` budget, three repeats on a cold page cache, gives a median `long_ledger` time to first token of `5.3 s`, against `11.3 s` for Move 1 at the same budget (`2.13x` less) and `132.8 s` for the baseline (`25.1x`).[^15] This is the default path with the dense stages off, so it is a different configuration from the `7.35 s` row, and it falls inside the spread of the A/B's two repeats (`5.74 s` and `5.25 s`). The speculative arm took `6.7 s` at the median on the same prompt. `Splash v1.8.0` is still ahead at `3.65 s`, so we are `1.45x` slower on the `5.3 s` figure.

PR #20 (`b2dc93e`) then tightened the kernels in the streaming prefill's DeltaNet, dense-expert and dense-projection stages and the staged expert reads. A back-to-back A/B of its parent (`988466e`) against `b2dc93e`, three interleaved pairs with plain decode at the `9216` budget on an idle machine, gives a median `long_ledger` time to first token of `5.23 s` before and `4.95 s` after (`1.06x`, `0.29 s` less), and the new build was faster in each of the three pairs.[^16] The change is compute, not I/O: demand reads (`1.01 GiB`) and whole-request disk traffic (`19.58 GiB`) are the same for both builds. Generated tokens are identical on all 20 prompts in all six runs; KL was not re-scored, so that identity is the evidence that output is unchanged. The `913`-token `long_registry` prompt moved from `2.38 s` to `2.36 s`, which is inside the run-to-run spread. This is one machine, one cap emulation and plain decode only; the speculative arm was not re-run on `b2dc93e`, so the `6.7 s` figure above is still that of `a4cce38`. `Splash v1.8.0` still reaches the first token sooner, in `3.65 s` against our `4.95 s`, so we are `1.36x` slower on the newest figure.

## `8 GB` M1

On a real `MacBookPro17,1` with 8 GiB and no balloon, the engine completed every turn of a five-turn, 160-token test and matched the reference output token for token in every arm.

| Cache budget | Decode tok/s | End-to-end tok/s | MB read per token | Cache hit | Footprint (MiB) |
|---|---:|---:|---:|---:|---:|
| 3 GiB | 2.79 | 2.34 | 429 | 34.5% | 2,453 |
| 4 GiB | 3.55 | 2.88 | 302 | 54.0% | 3,477 |
| 5 GiB | 4.00 | 3.33 | 195 | 70.2% | 4,501 |
| 5.5 GiB | 4.32 | 3.56 | 172 | 73.8% | 5,014 |

Decode speed tracks the cache hit rate. Doubling the hit rate from `34.5%` to `73.8%` cuts reads per token from `429` to `172` MB and lifts decode from `2.79` to `4.32` tok/s. `llama.cpp` `Q4_K_M` was tried in five default-repack configurations on the same machine (`--cpu-moe` and CPU-only, each with `mmap`, plus direct I/O and lazy-load variants). The watchdog ended all five during model load, on swap growth of `8,221` to `8,336` MiB or on critical memory pressure.[^6]

## What worked

**Whole-expert LRU over a bitplane-split pack.** `pack_combo_v2` stores each Q4 expert as split planes on the SSD and caches whole experts in RAM under an LRU policy, with eight I/O workers hiding read latency. The split is exact: outputs match the unsplit reference on every test prompt, and KL is the same `0.03703` before and after every change reported here. This is the decode engine behind the `16 GB`, `12 GB`, and `8 GB` results.

**Layer-Major Streaming Prefill.** Multi-token prefill leaves the five-token tile loop. Each layer runs its attention, router, and shared expert over the whole prompt in sub-tiles, groups tokens by routed expert in ascending expert-ID order (sequential on the SSD layout), and streams each active expert once through double-buffered batches. It also removes the redundant DeltaNet snapshots and keeps hot experts warm for decode. It fits inside the existing reserve, so peak wired memory does not rise. A synthetic four-layer test measured `14.44x` less `pread`, and the full prompt measured `20.2x` less.

**Dense prefill GEMMs.** With a prompt in hand, the work is large enough for dense matrix multiplies. Attention projections run as FP32 GEMMs, and any routed expert that serves at least 32 tokens in a streaming batch runs as expand, gather, gate-up GEMM, activate, down GEMM. On `long_ledger`, `74%` of expert assignments land on experts with 129 or more tokens. Experts below the threshold keep the packed tile kernels. Phase 3 GPU time fell from `4.84 s` to `2.10 s`, Phase 1 from `5.98 s` to `4.20 s`.

## What has not paid off yet

**Speculative decode at `12 GB` and on the `8 GB` M1.** With DFlash2 drafting, throughput is lower than plain decode in the `12 GB` arm, `8.41` against `11.73` tok/s, and on the `8 GB` M1, `2.33` or `2.22` against `3.55` tok/s, where the cache hit rate fell to `2.9%` because draft verification evicts useful experts. With every weight resident on the M5 Pro, `K=4` reaches `0.99x` the plain rate (`39.71` against `40.15` tok/s). With a small cache, verification competes with decode for the same few cached experts, and the memory it needs for draft state raises pressure. At `16 GB` on `a4cce38` the result reverses, `27.08` against `24.02` tok/s at a `9216` budget, so the sign of the effect changes with the cap and the budget. The engine's speculative arm stays available and is off by default.[^7]

**Narrow affine 3-bit expert packs.** Smaller experts would cut bytes per miss, which is the dominant cost under a cap. No receipt in this set clears the `0.055` KL gate with a 3-bit pack, so we publish no number for it and count nothing from it in the results above.

**Per-layer expert quota on the M1.** On an older source tree (954 expert slots at a 4 GiB cache), giving each layer a fixed share of the cache cut disk reads by `7.5%` on native prompts and `12.3%` on held-out prompts at 4 GiB, with identical output tokens. Decode moved by `+0.6%` to `+3.6%`, which is the size of the run-to-run spread (`3.590` and `3.500` tok/s on repeats of one arm). At 3 GiB the read saving was `0.5%` to `1.1%`. The saving does not hold on current main, which fits 1,183 slots at 4 GiB: there the quota reads more from disk than the global cache at every budget from 4096 MiB up (read ratio `1.006` to `1.084`). The global cache stays the default.

## Scope and open arms

- **Machine.** Capped results are from an M4 Pro with an emulated cap. The real `8 GB` result is an M1. The M5 Pro result is the fully resident ceiling and is a context number for scale. Engines that depend on the M5 matrix units are outside the M4 comparison.
- **Open arms.** `llama.cpp` `Q4_K_M` with `--no-repack --load-mode mmap` and no expert cache has a scored `16 GB` row; its `12 GB` run was stopped in the first repeat to free the M4 and has no scored row. The `Splash` `IQ2` speed arm was not run. `Splash` `Q4_K_M` did not reach a stable run at `12 GB` in five attempts (footnote 11), and a fixed budget with `--max-memory` was not tested.
- **Quality-only rivals.** LookAtMyQuant and `Ora` are scored for KL, and all but `Ora` `3.5 bpw` have receipts in this set (the `Ora` figures are a secondary record). The LookAtMyQuant `14.0GB` tier fails on a 24 GB M4: with no balloon, the watchdog stopped its gen20 run at critical memory pressure after 19 of 20 prompts, so it has no completed speed result.[^13] The other speed arms are not reported here.[^8]

## Appendix A: methodology

**Hardware and software.** `Mac16,8` (Apple M4 Pro, `24 GB`, `273 GB/s`), macOS 26.6.2. `iogpu.wired_limit_mb=0`. Internal NVMe holds every model. The pack reads at a device ceiling of about `6.5 GB/s`, and the engine uses about `2.1 GB/s` of it.

**Cap emulation.** A wired-memory balloon holds `8192 MiB` (`16 GB`) or `12288 MiB` (`12 GB`) so the OS and the engine share the remainder. The harness refuses to launch above a wired pre-launch ceiling of `21,504 MiB`.

**Watchdog (`parity-v2-5hz-ctypes`).** Five polls per second with no forked processes. Kill on VM pressure level 4, free plus inactive plus speculative memory under `512 MiB`, or swap growth over `3,072 MiB`. Time at pressure level 2 is recorded as `p2` and does not fail a run. Before each arm the harness waits for VM pressure level 1 and settled compressor and swap, identically for every arm, and evicts the page cache.

**Workload.** Twenty prompts (`gen20`) with up to 128 new tokens each, including `long_ledger` (2,693 prompt tokens), `long_registry` (913), and three tool-call prompts of 424 to 454 tokens. Decode is the generation rate, end-to-end is generated tokens over total turn wall time, and TTFT is time to first token. Repeat arms alternate order.

**Quality.** Macro KL of each engine's next-token distribution against the BF16 model, in FP64, over 2,442 positions of the 20 prompts, with a 10k-prompt bootstrap (seed 0) for the 95% CI. Top-1 is the macro agreement of the argmax. Paired differences use the same bootstrap.

**Token parity.** Wolf Inference outputs match the pre-change binary token for token on all 20 prompts (2,428 of 2,428 tokens) after Move 1, and on all 20 prompts after each dense stage. Parity is token-exact. It is not route-exact: dense sums are reassociated, and demand fills differ on three prompts by 1 to 19 experts.

**Reproduction.** `python3 build_tables.py` loads the sealed receipts, checks every transcribed figure against them and against the benchmark ledger, and writes `generated/tables.md` and `generated/ledger.json`. Drop a receipt summary into `pending/` and re-run to fill a pending row.

## Footnotes

[^1]: `UD-IQ2_XXS` is on the frontier because decode and KL trade off against each other: it is `1.08x` faster in decode and the engines tie on nothing else. Its end-to-end rate is `13.65` tok/s against our `20.11`, and its KL is `0.12708` against `0.03703`.

[^2]: `oQ4e-mtp` completed the full `long_ledger` prompt on only one of three runs (the other two stopped on the engine's own `8.7` to `8.8 GB` memory watermark), so its row is the best run, which favors it. `llama.cpp` `UD-IQ3_XXS`, `UD-Q2_K_XL`, `UD-IQ2_M`, and `UD-IQ2_S` are single runs. Every `llama.cpp` quant uses its best stable `--n-cpu-moe` value (`N`) under the cap. The `UD-IQ2_XS` three-repeat median includes a repeat that ran after unusually heavy VM carryover, and an earlier single run at `19.83` tok/s decode is excluded from the table as an outlier.

[^3]: The sealed `oQ4e-mtp` receipt gives a KL of `0.03788` with a 95% interval of `[0.02208, 0.05711]` and Top-1 of `95.89%`. An earlier measurement recorded `0.03357` (`[0.02022, 0.05074]`, `95.69%`). Even with that lower value, `oQ4e-mtp` stays off the frontier, because `Splash v1.8.0` `Q4_K_M` beats it on KL, decode, and end-to-end rate. The paired difference against Wolf Inference is `+0.00085` `[-0.00564, +0.00864]` on the sealed receipt, so the two builds sit at the same quality either way and the speed lead stands in both cases.

[^4]: The 14.0 GB tier is the LookAtMyQuant resident-tier checkpoint, scored on an M5 Pro with the same BF16 reference and prompts. Its on-disk size is `21.94 GB`. The split variants are the `3.5-17.1GB` checkpoint with the `stock` and `fast` router modes, with `fast` collapsing on multilingual prompts (`ml_ja`, `ml_ar`, `chat_kyoto`). The 14.0 GB tier's speed result on the M4 is in footnote 13; the split variants' speed arms are not reported here.

[^5]: The dense stages were measured at a `9216 MiB` budget because the harness refused `10240 MiB` that day by `11` to `66 MiB` at its wired-memory gate. Both arms of each pair used the same binary, interleaved, with two runs per arm. The `9.58 s` figure for `oMLX` is from an earlier measurement. The machine carried a background load of `2.4` to `4.1` during the Phase 3 pair. Dense stages are off by default and should stay off on the `8 GB` M1.

[^6]: The watchdog limits are ours: critical pressure, `8 GiB` of swap growth, or under `6 GiB` of free disk. None of the five M1 `llama.cpp` runs passed `--no-repack`; whether `llama.cpp` loads on this machine with `--no-repack` or with more swap allowed was not tested. Two arms of our own did not run: the `2 GiB` cache arm stopped at open with a disk-space error, and the speculative arm with the matrix kernel was unavailable on the M1, so the no-MMA variant stands in for it. The 3, 5, and 5.5 GiB arms have one repeat each.

[^7]: An earlier, separate 16 GiB self-draft experiment (`K=4`) decoded at `25.11` against `23.05` tok/s for its plain comparator, with end-to-end `21.07` against `20.21` tok/s and mean TTFT rising from `1.02 s` to `1.26 s`. It is a separate experiment from the DFlash2 arms in the tables above, and none of its numbers appear in them.

[^8]: The `Ora` `2.6` and `3.5 bpw` KL figures come from a secondary record without a receipt in this set. Their KL already places both outside Q4-class quality, so a speed result could add a point to the lower-quality part of the frontier and cannot change the Q4-class ranking.

[^9]: `llama.cpp` `Q4_K_M` has a KL (`0.03676`) `0.00027` below ours (`0.03703`), well inside our 95% interval of `[0.02287, 0.05368]`; at `16 GB` `Splash v1.8.0` `Q4_K_M` beats it on KL and every speed axis, so it is off the frontier there. Without `--moe-cache-mib` (`--n-cpu-moe 40`), its decode (`5.27` tok/s), end-to-end rate (`2.24`), and `long_ledger` time to first token (`197.25 s` against `6.7 s` for our speculative arm) are each the median of three stable runs, with zero swap growth, a `14,855 MiB` wired peak, `2,410 MiB` of free plus inactive memory at the low point, and up to `105.6 s` of a run at VM pressure level 2. With `--moe-cache-mib 256` it is slower: `2.12` tok/s decode, `1.30` end to end, and `197.67 s` to the first token, also the median of three stable runs, with up to `1534.4 s` of a run at VM pressure level 2. Neither configuration was killed by the watchdog.

[^10]: The `12 GB` `--moe-cache-mib 2048` row is a single stable run; repeats were cut to free the M4 for other work. It spent `1996.8 s` at VM pressure level 2, grew swap by `1,893 MiB` against the `3,072 MiB` watchdog limit, and bottomed out at `564 MiB` of free plus inactive memory against the `512 MiB` kill line. The `--moe-cache-mib 4096` point at this cap was killed by the watchdog at pressure level 4. The no-expert-cache run at this cap was stopped seven minutes into its first repeat to free the M4, before any repeat completed, so it has no scored row.

[^11]: `Splash v1.8.0` has no plain decode mode for the Qwen4 family, so every `Splash` row uses its DFlash2 speculative draft. The `16 GB` row is the median of three stable runs at `--expert-memory 3072 --ple-memory 512`, chosen by a probe sweep in which `--expert-memory auto` was killed by the watchdog and `4096` refused to start. The first `Q4_K_M` KL pass was killed by the memory watchdog; the rerun on an idle machine, at the same `--expert-memory 3G --ple-memory 512M` budget as the speed row, scored all 2,442 positions with no non-finite rows (KL `0.03344`, top-1 `95.11%`). DFlash2 is not in the logits path. At `12 GB` we made four attempts under the `12288 MiB` balloon, and none reached a stable run. The first, `--expert-memory auto`, hung the host into a kernel panic. Three fixed budgets followed, without `auto` and without `--max-memory`: `--expert-memory 512` was refused as a configuration error, below its smallest store (`877 MiB`); `--expert-memory 1024 --ple-memory 512` loaded to a `5.10 GiB` peak and then refused to start for lack of free memory (`1,617 MiB` reclaimable against the `2,048 MiB` it protects for macOS, failure kind `host_memory`), with no tokens and no swap; and `--expert-memory 877 --ple-memory 198`, the smallest stores, loaded and was then killed by our watchdog at VM pressure level 4 before any token, at a `5.68 GiB` (`6.10 GB`) peak footprint and `561 MiB` of minimum free plus inactive memory. That attempt started with a one-minute load average of `3.47`, above our launch gate of `3.0`. A repeat that met the gate (load average `1.69`, `18,761 MiB` available after settling, about `2.5 GiB` less than the `1024` attempt) was killed the same way before any token, at a `6.63 GiB` (`7.12 GB`) peak footprint and `409 MiB` of minimum free plus inactive memory. The host stayed up. A fixed budget with `--max-memory` was not tested, and the `12 GB` lead is claimed against `llama.cpp` only. The `IQ2` KL is `0.12283`, outside the gate.

[^12]: The `0.03703` KL was scored on pack `a39c756a` (`pack_combo`). `pack_combo_v2` (`d95c4ba9`) shares its expert blobs, resident weights, and engram base byte for byte; the two packs differ only in a 20-byte `pack_id` and header CRC in `resident.bin` and the matching manifest fields, so the KL applies unchanged. The `a4cce38` rows use the same pack (footnote 15).

[^13]: This is a single repeat, not retried. On the 24 GB M4 Pro with no balloon, a two-prompt probe completed with a `14,568 MiB` peak footprint at VM pressure level 2. The first gen20 repeat then completed 19 of 20 prompts, the last being `long_ledger`, before the watchdog stopped it at VM pressure level 4 (critical). Over that repeat the peak footprint reached `17,686 MiB`, the compressor `12,197 MiB`, and swap grew by `2,888 MiB`. The machine had `16,249 MiB` free when the repeat started.

[^14]: Receipt: `phase2/results/prefill-ttft-m4.md`, with every run in `phase2/results/prefill-ttft-m4.json`. Commits `f6c17ee` and `a4cce38` ran twice each on the `24 GB` M4 Pro, in the order main, merged, main, merged, under the `8192 MiB` balloon with a `9216` expert budget. The `long_ledger` figure for each commit is the mean of its two repeats, the same reduction as the `7.35 s` row: `7.98 s` and `7.38 s` before, `5.74 s` and `5.25 s` after. Machine load and memory pressure varied between the repeats, so the second decimal of a mean is not resolved. The `Splash v1.8.0` figure is a separate sealed measurement (footnote 11), not part of this A/B.

[^15]: The two `a4cce38` rows are three interleaved repeats, speculative arm then plain, on the `24 GB` M4 Pro under the `8192 MiB` balloon: build `a4cce38` (which includes the pipelined prefill change), pack `pack_combo_v2`, a `9216` MiB expert budget, cold page cache, the same harness and gen20 workload as the Move 1 rows, and all six runs stable. Receipts are `cap16_bal8192_b9216_r{1,2,3}/pack_combo_v2_balloon-sweep_bal8192_receipt.json`. Time to first token is the median of three: `6.7`, `6.5`, `8.0 s` for the speculative arm and `5.3`, `5.2`, `5.4 s` for plain decode, in run order. Memory columns are the worst of three. The `10240` budget was not run: the harness's pre-launch wired gate refused it (`11,372 MiB` wired before launch plus `10240 MiB` exceeds the `21,504 MiB` ceiling), because wired memory outside the balloon was about `3.2 GB`. In that machine state, free plus inactive memory bottomed out at `602` to `730 MiB` at `9216`, against `1,565 MiB` in the earlier `88213a9` row at the same budget. The margin is above the `512 MiB` kill line and thin, and the earlier "high margin" label does not carry over. The KL of `0.03703` was measured on the pack. The pull request that introduced the `a4cce38` prefill change (#15) reorders FP32 sums in prefill and, per that pull request, produced identical token IDs to the previous main on 20 prompts, and DFlash2 speculative verification is exact, so the pack KL applies; no new KL was scored on this build.

[^16]: Receipt: `phase2/results/prefill-ttft-m4-pr20.md`, with every run in `phase2/results/prefill-ttft-m4-pr20.json`. Commit `988466e` (`main` before PR #20) and commit `b2dc93e` (PR #20) ran three times each on the `24 GB` M4 Pro, in the order base, new, base, new, base, new, under the `8192 MiB` balloon with a `9216` expert budget, plain decode, cold page cache, on an idle machine, all six runs stable. The `long_ledger` figure for each commit is the median of its three repeats; the repeats were `5.23`, `5.21`, `5.23 s` before and `4.94`, `4.99`, `4.95 s` after. The `988466e` binary is the one the `a4cce38` rows ran, and the `b2dc93e` binary was built from the head of the pull request branch, whose engine sources match `b2dc93e`. The speculative arm was not run, KL was not re-scored, and the run order inside each pair was fixed (base first). The `Splash v1.8.0` figure is a separate sealed measurement (footnote 11), not part of this A/B. Two earlier runs of the same comparison, taken while another job was copying files on the same machine, are not used.
