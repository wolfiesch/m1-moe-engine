# Wolf Inference — Verified Benchmark Ledger (`Qwen4-35B-A3B`)

*Last updated: `2026-12-11 01:32 PST` — Sealed from live `Mac16,8` (`Apple M4 Pro`, `24 GB`, `273 GB/s`, macOS `26.6.2 (25G83)`) receipts. Hold on `main` merge / public writeup / `git push` remains active.*

## Protocol (`parity-v2-5hz-ctypes`)
- **Emulated caps:** `16 GB` = `8192 MiB` wired `mem_balloon`; `12 GB` = `12288 MiB` wired `mem_balloon_12g`; `iogpu.wired_limit_mb=0`; cold page-cache eviction before every trial; `load1 < 3.0`; symmetric pre-arm VM settle gate; background scheduled jobs unloaded (`20:32:48 PST`).
- **Watchdog:** 5 Hz zero-fork `ctypes`; kill on `vm_pressure_level >= 4`, `free+inactive+speculative < 512 MiB`, or `swap_delta > 3072 MiB`; `vm_pressure_level == 2` recorded as `p2_s`; wired pre-launch ceiling `21,504 MiB`.
- **Quality:** Exact `2,442`-pos BF16 KL & Top-1 vs `final.safetensors` (`FP64` log-softmax, 10k prompt bootstrap 95% CIs, `seed=0`).

## `16 GB` Emulated Cap (`8192 MiB` Balloon, M4 Internal NVMe)

| Engine / Arm | Decode `tok/s` (3× Med `[Min, Max]` or Mean `[CI95]`) | End-to-End `tok/s` | `long_ledger` TTFT (`ptps`) | Peak Wired / Min Avail | Swap Δ / `p2` s | BF16 KL `[95% CI]` (Top-1) |
|---|---:|---:|---:|---:|---:|---:|
| **Ours (`a4cce38`, `spec @ 9216`, 3× clean, thin margin)** | **`27.08`** `[26.86, 27.78]` | **`20.11`** `[19.80, 20.49]` | `6.7s` (`401`) | `21,061M` / `622M` | `143M` / `116.4s` | `0.03703` (`95.31%`, pack KL) |
| Ours (`a4cce38`, `plain @ 9216`, 3× clean, thin margin) | `24.02` `[23.59, 24.56]` | `18.76` `[18.51, 19.43]` | `5.3s` (`512`) | `20,993M` / `602M` | `231M` / `70.0s` | `0.03703` (`95.31%`, pack KL) |
| **Ours Move 1 (`88213a9`, `plain @ 10240`, 3× clean)** | **`25.93`** `[25.90, 26.20]` | **`18.45`** `[18.23, 18.63]` | **`11.4s`** (`236`) | `20,798M` / **`1,006M`** | **`-8M`** / **`0.0s`** | **`0.03703`** `[0.0229, 0.0537]` (`95.31%`, 20/20 exact) |
| **Ours Move 1 (`88213a9`, `plain @ 9216`, high margin)** | **`23.80`** `[22.64, 24.94]` | **`17.12`** | **`11.3s`** (`239`) | `19,806M` / **`1,565M`** | **`0M`** / **`0.0s`** | **`0.03703`** (`95.31%`, 20/20 exact) |
| Ours Baseline (`da339ff`, `plain @ 10240`, 3× clean) | `25.70` `[25.34, 25.71]` | `6.74` `[6.59, 6.78]` | `132.8s` (`20`) | `20,765M` / `1,004M` | `-128M` / `0.0s` | `0.03703` (`95.31%`) |
| `jundot/omlx` `oQ4e-mtp` (`0.15`, `mtp=0`, `agg`, 3× clean) | `13.50` *(r1 best)*; 19-p med `13.32` | `10.22` *(r1)* *(r2/r3 aborted `long_ledger`)* | `9.76s` (`276`, r1) | `19,738M` / `1,334M` | `934M` / `0.0s` | **`0.03357`** `[0.0202, 0.0507]` (`95.69%`) |
| `jundot/omlx` `oQ3e-mtp` (`0.15`, `mtp=1`, `agg`, 3× clean) | `16.90` `[16.90, 17.18]` | `12.28` `[12.24, 12.72]` | **`9.58s`** (`281`) | `19,964M` / `1,338M` | `0M` / `0.0s` | `0.07281` `[0.0430, 0.1080]` (`93.16%`) |
| `Blaizzy/mlx-vlm` `oQ3e-offload` (`5.0 GB` max stable, 3× clean) | `8.03` `[8.02, 8.23]` | `5.80` `[5.71, 5.87]` | `40.78s` (`66`) | `20,944M` / `780M` | `0M` / `0.0s` | `0.07281` (`93.16%`) |
| `llama.cpp` `UD-IQ3_XXS` (`N=32`, background jobs on) | `9.42` `[8.42, 10.45]` | `4.09` | `111.47s` | `16,509M` / `1,566M` | `152M` / `328.8s` | `0.04988` `[0.0316, 0.0727]` (`94.07%`) |
| `llama.cpp` `UD-Q2_K_XL` (`N=32`, clean) | `12.79` `[11.56, 14.03]` | `5.19` | `95.32s` | `16,169M` / `2,093M` | `0M` / `0.0s` | `0.05726` `[0.0341, 0.0862]` (`93.84%`) |
| `llama.cpp` `UD-IQ2_M` (`N=24`, background jobs on) | `13.26` `[11.67, 14.90]` | `5.82` | `72.29s` | `18,168M` / `1,258M` | `128M` / `191.6s` | `0.06716` `[0.0398, 0.1012]` (`93.37%`) |
| `llama.cpp` `UD-IQ2_S` (`N=24`, background jobs on) | `19.21` `[17.08, 21.36]` | `7.89` | `64.17s` | `17,810M` / `1,372M` | `0M` / `108.4s` | `0.08736` `[0.0530, 0.1297]` (`92.27%`) |
| `llama.cpp` `UD-IQ2_XS` (`N=16`, 3× clean) | `16.56` `[15.97, 16.69]` *(outlier `19.83`)* | `7.86` `[7.66, 7.88]` | `49.12s` (`55`) | `19,450M` / `902M` | `1,395M` / `270.8s` | `0.10008` `[0.0596, 0.1499]` (`91.86%`) |
| `llama.cpp` `UD-IQ2_XXS` (`N=8`, 3× clean) | `29.12` `[27.39, 30.27]` | `13.65` `[13.49, 15.11]` | `31.41s` (`84`) | `20,504M` / `688M` | `1,685M` / `150.4s` | `0.12708` `[0.0756, 0.1887]` (`91.33%`) |
| `llama.cpp` & `ik_llama.cpp` (`0af42f7c`) `Q4_K_M` | Watchdog-killed at `5 GiB` (`~19 GB`) | Failed | — | — | — | `0.03676` (`95.3%`) |

*`a4cce38` rows: M4 Pro `Mac16,8`, `8192 MiB` balloon, `parity-v2-5hz-ctypes`, `gen20` x 128 new tokens, cold page cache, `pack_combo_v2`, `9216` MiB budget, 3 interleaved repeats (spec, then plain), all 6 stable, 2026-12-11. TTFT is the median of three; memory columns are the worst of three. `10240` was not run: the pre-launch wired gate refused it (`11,372M` wired before launch + `10,240M` > `21,504M` ceiling). Min Avail `602`-`730M` at `9216` is above the `512M` kill line but thin, so the `88213a9` "high margin" label does not carry over. KL `0.03703` is the pack's measured value; the prefill change in `a4cce38` produced identical token IDs on 20 prompts and DFlash2 verification accepts a drafted token only when it is the target model's own greedy choice, so it applies to the speculative row too. Speculative and plain outputs are not guaranteed to be token-identical, because batched verification sums in a different order.*

*Later TTFT A/B, not a replacement row: PR #20 (`b2dc93e`) against its parent (`988466e`, the `a4cce38` binary), plain decode at `9216`, 3 interleaved pairs on an idle machine: `long_ledger` TTFT median `5.23 s` to `4.95 s` (`1.06x`), tokens identical on 20 prompts, KL not re-scored, speculative arm not run. Receipt: `phase2/results/prefill-ttft-m4-pr20.md`.*

*Later TTFT A/B, not a replacement row: PR #23 (`de4d27b`) against `b2dc93e`, plain decode at `9216`, 6 interleaved pairs on the `8192 MiB` balloon: `long_ledger` TTFT median `5.01 s` to `4.46 s` (`1.12x`), faster in 5 of 6 pairs. Generated tokens are not identical to `b2dc93e`: 4 of 20 prompts differ, and KL was not re-scored on the pack, so the `0.03703` above does not cover this build. Speculative arm not run. Receipt: `phase2/results/prefill-ttft-m4-pr23.md`.*

*Later TTFT A/B, not a replacement row: PR #25 (`9ba4281`) against `ff1ad54`, plain decode at `9216`, 6 interleaved pairs on the `8192 MiB` balloon: `long_ledger` TTFT median `4.41 s` to `4.08 s` (`1.08x`), faster in 6 of 6 pairs. Generated tokens are not identical to `ff1ad54`: 1 of 20 prompts (`long_ledger`) differs, and KL was not re-scored on the timed pack, so the `0.03703` above does not cover this build. Speculative arm not run. Receipt: `phase2/results/prefill-ttft-m4-pr25.md`.*

## `12 GB` Emulated Cap (`12288 MiB` Balloon, Move 2)

| Engine / Arm | Best Stable Config / Outcome | Decode `tok/s` `[CI95]` | End-to-End `tok/s` | `long_ledger` TTFT | Peak Wired / Min Avail | Swap Δ / `p2` s | BF16 KL |
|---|---|---:|---:|---:|---:|---:|---:|
| **Ours Move 1 (`88213a9`, `plain @ 5120 MiB`)** | Min load `4096`; `3072` `ENOSPC`; `6144` wired-refused | **`11.73`** `[10.70, 12.55]` | **`9.49`** | **`11.34s`** (`238`) | `19,805M` / **`1,422M`** | **`-8M`** / **`0.0s`** | **`0.03703`** *(20/20 exact)* |
| **Ours Move 1 (`88213a9`, `spec @ 5120 MiB`)** | `spec @ 5120` | `8.41` `[7.59, 9.34]` | `6.96` | `12.37s` (`218`) | `20,668M` / `785M` | `-48M` / `74.2s` | `0.03703` *(20/20 exact)* |
| `jundot/omlx` `oQ3e-mtp` | Failed all 5 configs (HTTP `507`) | **Failed** | **Failed** | — | `15,478M` / `7,165M` | — | `0.07281` |
| `llama.cpp` `Q4_K_M` | Watchdog-killed (`-ngl 0` & `N=40`, `swap > 3072M`) | **Failed** | **Failed** | — | `17,989M` | `>3,072M` | `0.03676` |
| `llama.cpp` `UD-Q2_K_XL` | CPU-only `-ngl 0` (`N=24` killed) | `4.95` `[4.23, 5.78]` | `2.21` | `182.28s` | `15,896M` / `1,681M` | `879M` / `449.6s` | `0.05726` |
| `llama.cpp` `UD-IQ2_XS` | CPU-only `-ngl 0` (`N=24` killed) | `8.11` `[7.07, 9.23]` | `3.36` | `126.38s` | `15,785M` / `1,724M` | `603M` / `293.2s` | `0.10008` |
| `llama.cpp` `UD-IQ2_XXS` | CPU-only `-ngl 0` (`N=24` killed) | `8.78` `[7.30, 10.42]` | `3.55` | `126.40s` | `15,802M` / `1,713M` | `538M` / `305.4s` | `0.12708` |
