# Wolf Inference — Optimization Roadmap & Verified Blueprints

## Move 1: Layer-Major Streaming Prefill (`perf/move1-streaming-prefill` @ `8d737e4`)
**Status:** Implemented & synthetically verified (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`, `-Wall -Wextra -Werror`). Queued for `m4` validation right after Move 2.

### Root Cause (Observed in `gen20_plain_b10240_bal8192.json` on `m4`)
- `long_ledger` (`2,693` prompt tokens) took **`144.10 s` TTFT** (`18.7 prompt tok/s`), reading **`201.48 GB`** (`113,864` demand fills = **`11.1×`** the `18.12 GB` expert corpus!) across **`539` prefill passes** (`--target-tile-limit 5`, `Q4_NATIVE_TRANSACTION_MAX = 8`), **`22,099` serial Metal CBs**, and **538 wasted 62.8 MiB DeltaNet snapshot blits (`~33.8 GB`)**.

### Solution Implemented (`8d737e4`)
- Keeps decode/verify `--target-tile-limit 5` untouched; switches canonical multi-token split-exact prefill to **layer-major** (`M_max = 3072` plain / `1536` spec taps, fitting inside the `~196 MiB` free headroom of the existing `384 MiB` `baseReserve` with **zero wired peak increase**).
- Phase 1: Attention + L1 PLE + HC mix + router + shared expert in `B = 32` sub-tiles using one shared ~2 MiB transient `Q4SparseAttentionScratch`.
- Phase 2: CPU CSR route grouping in ascending expert-ID order (sequential SSD layout) with `K_keep` hot-expert promotion and cold-expert `demote` bit (`slab.m`) to preserve decode warmth.
- Phase 3: Double-buffered streaming MoE (`q4_bitcache_enqueue_exact` + `q4_bitcache_seal_enqueued`, `G <= 32`, `A_max = 1536`), reusing `SplitExperts`/`group_block` kernels + zero-atomic `moe_stream_scatter_add`.
- Synthetic 4-layer proof (`phase2/tests/moe/stream_prefill_run.sh`): **`14.44×` less `pread`** (`1.00×` unique touched), `res_max_abs_diff = 1.38e-07`, `5/5` greedy tokens matched.

### `m4` Acceptance Plan (After Move 2)
- **Move 1a (smallest proof first, unmodified `da339ff` binary):** `long_ledger` alone under `8192 MiB` balloon at `b=10240` with larger `--target-tile-limit` (confirming the `Q4_NATIVE_TRANSACTION_MAX = 8` clamp and reporting prefill s / pread bytes / wired peak).
- **Move 1b–d (`8d737e4` binary):** `long_ledger` pread near 1–2 passes (`~18–36 GB` vs `201 GB`), prefill `>= 3×` faster on prompts `> 400` tok (projected `~12×–20×`, `144s → ~7–12s`), wired peak `<=` baseline, decode not regressed, full `gen20` under `8192 MiB` balloon, `20/20` token parity (or full top-1 + `2,442`-pos BF16 KL report if any ULP flip occurs).

---

## Follow-On Pass (After Move 1): Speculative Decode `-486 MiB` Wired RAM + Event-CB + Adaptive `K`
**Status:** Byte-accurate blueprint complete (`703.66 MB` predicted vs `703.58 MB` empirical `spec − plain` Metal delta = `0.01%` residual). Held cleanly separate from Move 1 so Move 1 attribution stays pure.

### Exact Savings & Speedups (`budget = 10240 MiB`, `8192 MiB` balloon)
1. **Tier 0 (Zero-code CLI):**
   - Enable `--target-exact-event-cb` on `--arm spec` (`Q4_DECODER_EXACT_EVENT_WIDTH_MASK = 0x1FEu` already covers B1–B8): cuts verify from **`41 CBs → 1 CB/round`** (~6–12 ms/round saved).
   - Drop `--draft-batch-head` on M4 Pro so `Q4DFlash2` uses Apple9 `df2_head_mma_q4`.
2. **Tier 1 (`-486.2 MiB` bit-identical wired Metal RAM):**
   - **Move `df2_scores` to CPU (`-242.50 MiB` wired):** Stop Metal-mapping the two BF16 vocab codebooks (`242.50 MiB` = 62.8% of `weights.bin`, `dflash2_weights.m:376`); run the 113-row gather + 200k FMAs on NEON CPU in ~35 µs right before `q4_dflash2_greedy_walk`.
   - **DeltaNet prefix-commit input-log replay (`-243.72 MiB` wired Private RAM + `-240 MiB` DRAM writes/verify pass):** Replace `4 × 30 × 2.09 MiB = 251.25 MiB` `_txn._prefix[]` state snapshots (`txn.m:90-116`) with `7.53 MiB` `(raw_qkv, Convolved, Gates)` input log replayed on partial restore (~0.45 ms, bit-identical).
3. **Tier 2 (Budget accounting & low-residency `spec` stability):**
   - Reuse `_txn` across turns (`decoder.m:688-689`) to eliminate cross-turn double-allocation churn.
   - Fix `dflash2_run.m:730-744` so `draftReserve` charges only wired Metal draft bytes and only when `loadDraft == YES` (stopping `plain` from losing `638 MiB` of cache budget and stopping `spec` from exceeding budget by `33.5 MiB`).
   - Miss-rate + acceptance-aware adaptive `K` (`spec_loop.c:163-175`): step `K: 4 → 2 → 0` when SSD miss ratio `>= 35%` and acceptance `< 0.55` (eliminating `code_merge`-style `-31%` regressions).
4. **Projected `16 GB` (`10240 MiB`) `spec` outcome:** `max_wired` `21,223 → ~20,600 MiB` (`p2 ≈ 0s`, `~900–1,000 MiB` free+inactive), decode **`24.89 → ~30–34 tok/s`**.

---

## Move 2: `12 GB` Emulated Cap (`12288 MiB` Balloon on `24 GB` `m4`)
- Honest test of whether `pack_combo_v2` is the only engine running at `Q4_K_M`-class quality on a `12 GB` Mac.
- Driver (host-specific, not published): smallest loadable `pack_combo_v2` probe `3072..4096`, ascending sweep `4096..8192` + `gen20` `plain`/`spec`, vs `Q4_K_M` + all 6 Unsloth quants each given both CPU-only `-ngl 0` and ascending GPU `--n-cpu-moe 40..0`.
