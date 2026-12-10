# Primary-Source Competitor Benchmark Runbook (`Qwen4-35B-A3B` on `m4`)

*Primary-source audit verified `2026-12-10` against GitHub `main` source code and HuggingFace Hub metadata (`config.json`, `model.safetensors.index.json`, file sizes).*

## Executive Summary (`m4` `Mac16,8`, `24 GB`, `8192 MiB` = 16 GB cap & `12288 MiB` = 12 GB cap)

| Engine | Repo State (`2026-12-10`) | `Qwen4-35B-A3B` SSD MoE + PLE @ 16/12 GB? | Shared Checkpoint (Disk GiB) | Key Verified Finding / Gotcha |
|---|---|---|---|---|
| **1. `jundot/omlx`** | `v0.8.6rc1` / `main` | **YES** — native `pread` MoE offload + SSD PLE offload + Lightning MTP | `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` (`28.74 GiB`; `16.8 GiB` w/o PLE) or `oQ4e-mtp` (`32.80 GiB`) | `4bit-text`/`3bit-text` **fail** `moe_offload_compat.py` (missing `language_model.` prefix). Must use `oQ3e-mtp` / `oQ4e-mtp`. Pass explicit `--memory-guard-gb` or `--memory-guard off` under balloon. |
| **2. `Blaizzy/mlx-vlm`** | `v0.8.4` / `main` (`#2890`, `#2897`, `#2901`, `#2909`, `#2911`) | **YES** — requires 2-step prep (`prepare_external_ple_model` + `moe_offload --build`) | Same `oQ3e-mtp` (`28.74 GiB`) + `~17 GiB` repacked copy | Raw `moe_offload --build` keeps 11.92 GiB quantized PLE resident; must strip via `prepare_external_ple_model` first (`shards.*` + `group_size=32` required → `oQ3e`/`oQ4e-mtp` work; `4bit-text`/`3bit-text` fail). No `/v1/completions` endpoint; use Python `stream_generate`. |
| **3. `ikawrakow/ik_llama.cpp`** | `main` (`#3083`, `#3103`) | **PARTIAL** — `-dple` streams PLE from disk; experts use OS `mmap` (no LRU expert streamer) | Reuse existing Unsloth GGUFs + `ji-farthing` `DFlash2-Q8_0.gguf` (`0.40 GiB`) | **Major Metal gap (`ggml-metal.m:1142-1282`):** `GATED_DELTA_NET`, `SSM_CONV`, `FUSED_GROUPED_RMS_NORM`, `MULTI_ADD_UNARY_SCALE`, `FMA`, `INDEXER_TOPK`, `IQ1_KT`/`IQ4_KT`/`FP8` all return `false` on Metal → CPU fallback + graph splits every layer! Open CPU QSA crash `#3105` past ctx 2048. |
| **4. `srcterm/streamlx`** | `v0.3.0` (`9e1af0a`) | **NO (blocked stock)** — `qwen4_exp` (`Qwen3.8-Flash-Next`) only | N/A stock | Hardcodes `model_type == "qwen4_exp"` in `integrate.py:1050` & `pipeline_adapters.py`; all `Qwen4-35B-A3B` HF repos have `"model_type": "qwen4_moe"` → immediate load error. Document as N/A stock. |

---

## 1. `jundot/omlx` (Priority #1 Direct Equivalent)

- **Install:** `git clone https://github.com/jundot/omlx.git && cd omlx && make install` (macOS 15+, Python 3.11–3.13, pinned `mlx==0.32.5`, `nanobind==3.1.0`, builds custom Metal kernels).
- **Serve:**
  ```bash
  omlx serve --model-dir /path/to/models --host 127.0.0.1 --port 8000 \
    --max-concurrent-requests 1 --no-cache --memory-guard off
  ```
- **Configure via Admin API (triggers reload with SSD PLE + MoE offload):**
  ```bash
  curl -X PUT http://127.0.0.1:8000/admin/api/models/Qwen4-35B-A3B-oQ3e-mtp/settings \
    -H 'Content-Type: application/json' \
    -d '{"trust_remote_code":true,"qwen4_ple_ssd_offload":true,"moe_expert_offload_enabled":true,"moe_expert_offload_resident_fraction":0.35,"mtp_enabled":false}'
  ```
  - Sweep `moe_expert_offload_resident_fraction` ascending under `8192 MiB` (`16 GB` cap) and `12288 MiB` (`12 GB` cap) balloons with `parity-v2-5hz-ctypes` watchdog; test both `mtp_enabled: false` and `mtp_enabled: true` (Lightning MTP).
  - Query `/v1/completions` (`temperature: 0.0`, `max_tokens: 128`, `stream: true` for exact TTFT); verify exact token IDs match `prompt_tokens_gen20.json` via `POST /v1/tokenize`.

## 2. `Blaizzy/mlx-vlm` (`OffloadedSwitchGLU` + `#2890` Sorted Prefill — Priority #2)

- **Install:** `pip install "mlx>=0.32.5" git+https://github.com/Blaizzy/mlx-vlm@main`
- **2-step prep on the SAME `oQ3e-mtp` (or `oQ4e-mtp`) checkpoint:**
  1. `prepare_external_ple_model(src, extple_dir, cache_rows=0)` (zero-copy hardlinks, strips `shards.*` PLE into mmap `ple-store.json`).
  2. `python3 -m mlx_vlm.moe_offload --build extple_dir --out offload_dir` (verify `ple-store.json` is present & points to source PLE shards).
- **Run:** Python driver calling `mlx_vlm.load(offload_dir, expert_cache_gb=...)` + `stream_generate` with exact `prompt_tokens_gen20.json` token IDs, `temperature=0.0`, `prefill_step_size=512`, sweeping `--expert-cache-gb` ascending under `8192 MiB` & `12288 MiB` balloons + `parity-v2` watchdog. Delete repacked `offload_dir` after receipts land.

## 3. Shared `2,442`-Pos BF16 KL Receipt for `oQ3e-mtp` / `oQ4e-mtp`
- Both `omlx` and `mlx-vlm` run the exact same `oQ3e-mtp` (and/or `oQ4e-mtp`) weights (and both confirm offloaded routing is bit-identical to resident).
- Extract FP32 teacher-forced logits on the exact 2,442 positions using `mlx_vlm.load` with `prepare_external_ple_model` (`qwen4_ple_ssd_offload`), cast `logits.astype(mx.float32)`, and score against our BF16 golden `final.safetensors`.

## 4. `ikawrakow/ik_llama.cpp` (`qwen4exp` + `#3103` `DFlash2` — Priority #3)
- **Build:** `cmake -B build -DGGML_NATIVE=ON -DGGML_METAL=ON && cmake --build build --config Release -j`
- **Run:** Reuse existing Unsloth GGUF (`-dple -ngl 99 -fa on -c 8192 -np 1 -t 10`) + optional `Qwen4-35B-A3B-ik_llama-DFlash2-Q8_0.gguf` (`0.40 GiB`, `-md ... -ngld 99 --spec-type dflash --spec-ckpt-mode per-step`). Reuses our existing Unsloth BF16 KL receipt (`-dple` delta `0.000001`). Watch for `#3105` CPU QSA abort on `long_ledger` (> 2048 ctx).

## 5. `srcterm/streamlx` v0.3.0 (`9e1af0a`)
- Documented as **N/A stock for `Qwen4-35B-A3B` (`qwen4_moe`)** — hardcodes `model_type == "qwen4_exp"` (`Qwen3.8-Flash-Next` only). Do not silently fork/patch a competitor without explicit labeling.
