# m1-moe-engine: Qwen4-35B-A3B on M1 and M4 Pro

Evaluate a C/Objective-C + Metal engine for **Qwen4-35B-A3B and its 20B n-gram
table** on M1 (8 GB and 16 GB) and M4 Pro (24 GB). Keep hot experts in RAM
and read missing experts from SSD.

## Status and targets

| Item | State |
|---|---|
| ⏳ Plan | This document, 2026-12-07 |
| 🔄 Phase 0 feasibility receipts | [120-document trace, simulation, and four-target projections](phase0/RESULTS.md) complete. The 16 GB M1 clears the modeled 12 tok/s gate. llama.cpp and oMLX baselines remain unrun. |
| Hardware | Direct probe hosts: 8 GB M1 and 24 GB M4 Pro (`Mac16,8`). The 16 GB M1 projection uses the 8 GB M1 probe. |
| ⚠️ Disk | Workstation 15 GB free, `m1-worker` 8.9 GB free (observed 2026-12-07). The packed model needs about 31 GB |

| Metric (16 GB M1) | Best known today | Target | Stretch |
|---|---|---|---|
| Runs at all | No: smallest Mac build (oMLX oQ3e, Engram on SSD) keeps 18.1 GB in memory; "24 GB not realistic" [1] | Yes, full model, K=8 | Also on 8 GB M1 |
| Decode, short context | Qwen3.5-35B-A3B (prior generation) on 16 GB **M4**: 6.6 tok/s with experts pruned to K=4 [2] | 12 tok/s at K=8 | 20 tok/s |
| Prefill, long prompt | 8.6 tok/s (same engine) [2] | 150 tok/s | 400 tok/s (ANE assist) |
| Engine memory | 18.1 GB [1] | ≤ 10 GB, budget flag | ≤ 4.5 GB on 8 GB M1 |
| Quality | n/a | Top-1 match and KL vs reference no worse than llama.cpp UD-Q4_K_XL; 100% valid JSON on tool-call suite | Same at 3-bit cold experts |

Phase 0 combines hardware-specific component measurements with a common routing
trace. On M4 Pro, compare a 16 GB engine budget (clean) with 12 GB (shared
with Lima). These are memory-budget scenarios; neither measures VM contention
or end-to-end engine throughput.

## Why this is possible

Qwen4-35B-A3B [3]: 40 layers laid out as 10 × (3 Gated DeltaNet + 1 Qwen Sparse
Attention), each followed by MoE with 256 experts, 8 routed + 1 shared,
expert width 512, hidden 2048, four hyper-connected 2048-wide residual streams
(8192 total, mixer rank 256), a one-layer MTP head, and a 20B n-gram table
(`per_layer_token_embd`, 128 × 160,003,584). Gather the PLE rows once at input
for fusion at layer 2 [4].

| Component | Params | 4-bit size | Read per token | Where it lives |
|---|---|---|---|---|
| Routed experts | 32.2B (10,240 × 3.15M) | 18.1 GB (1.77 MB each) | 320 experts = 566 MB | SSD + RAM cache |
| Attention, DeltaNet, shared expert, router | ~1.4B | ~0.8 GB | all | RAM |
| lm_head | 0.51B | 0.29 GB | all | RAM |
| Token embedding | 0.51B | mmap | 1 row | mmap |
| Engram table | 20.5B | 11.5 GB (IQ4_NL) | a few rows, ~KB | SSD only |
| MTP block (excluded from Phase 0 decode) | 0.859B | 0.594 GB in the two measured GGUF shards | if enabled | Optional |

Three facts make 16 GB work:

1. **Experts are the bulk, and only 8 of 256 run per layer.** Routing is
   skewed, so a cache holding ~37% of experts should serve most lookups.
   Flash-MoE saw a 71% hit rate caching only 17% of a 209 GB model [5].
2. **The Engram table needs no RAM.** Its addresses depend only on token IDs,
   so its rows can be fetched from SSD as soon as a token exists, long before
   layer 2 needs them [6].
3. **Linear attention keeps state tiny.** 30 of 40 layers carry a fixed
   ~32 MB DeltaNet state; the 10 sparse-attention layers hold 20 KB/token of
   KV (fp16) and read at most 2,048 selected tokens.

### RAM budget (16 GB M1)

| Use | Size |
|---|---|
| macOS + light apps | ~6 GB (left alone) |
| Resident non-expert weights | ~1.1 GB |
| KV 32K ctx + indexer keys + DeltaNet state | ~0.8 GB |
| Scratch, command buffers | ~0.3 GB |
| **Expert cache** | **~6.5 GB = ~37% of experts** |
| MTP block (only if Phase 6 proves it pays) | Excluded here; budget separately for the chosen packing |

### Decode speed model

`tok/s ≈ 1 / (t_compute + t_io)`

- `t_compute` = 1.66 GB resident bytes per token ÷ (0.7 × 68.25 GB/s) ≈ **35 ms**
- `t_io` = misses × 1.77 MB ÷ SSD rate. 2.8 GB/s assumed until measured.
- Serial, no overlap: Flash-MoE found SSD DMA and GPU work contend on the
  shared memory controller [5]. Phase 0 re-measures that on M1.

| Expert hit rate | Misses/token | I/O | Total | tok/s |
|---|---|---|---|---|
| 90% | 32 | 20 ms | 55 ms | 18 |
| 80% | 64 | 40 ms | 75 ms | 13 |
| 70% | 96 | 61 ms | 95 ms | 10 |
| 50% | 160 | 101 ms | 136 ms | 7 |

**The whole project hinges on hit rate at a ~37% cache.** Phase 0 measures it
from real routing traces before engine code is written.

### Prefill speed model

Chunks of ≥256 tokens touch essentially every expert in each layer, so
prefill runs layer-major. Each layer streams its uncached experts once per
chunk in sequential order (~11.6 GB ≈ 4.1 s per chunk), then GEMMs the whole
chunk. Compute is ~7.6 GFLOP/token against ~1.3 TFLOPS effective fp16, about
5.8 ms/token. A 4,096-token chunk comes to ~146 tok/s serial and ~170 tok/s
with overlap. Short prompts stay I/O-bound: a cold 500-token prompt takes
~3–5 s to first token.

## Architecture

```mermaid
flowchart LR
  T[token id] --> H[n-gram hash]
  H --> EP[Engram pread pool<br/>F_NOCACHE, QD 8]
  T --> EMB[embed row mmap]
  EMB --> L0[layers 0-1]
  EP --> L2[layer 2 engram fuse]
  L0 --> L2 --> LN[layer n: mixer<br/>DeltaNet or sparse attn]
  LN --> R[router top-8 on GPU]
  R --> ST{slot table<br/>hit?}
  ST -->|hit| EH[expert kernels on cached slots]
  ST -->|miss list| IO[pread misses into free slots]
  IO --> EM[expert kernels on fresh slots]
  EH --> C[combine + hyper-connection update]
  EM --> C
  C --> LN
  C --> OUT[lm_head + sampler on GPU]
```

### Fixed design choices

| Choice | Decision | Evidence or reason |
|---|---|---|
| Language | C + Objective-C + Metal; Python only in the offline converter | Flash-MoE's ~7K-line `infer.m` [5]; no framework dispatch overhead |
| Specialization | Every shape (2048, 512, 256, 128, 16/2 heads) is a Metal function constant; kernels tuned for Apple7 (M1): 32-wide SIMD, 32 KB threadgroup memory, `simdgroup_matrix` for GEMM | "One model, one chip" |
| Number formats | fp16 activations, fp32 accumulators and DeltaNet state; no bf16 (not native on M1) | Apple7 GPU family |
| Expert weights | One contiguous, 16 KB-aligned blob per expert (gate+up interleaved, then down), 4-bit affine, group 64 | One `pread` per expert, fused gate+up matvec |
| Expert reads | `pread` with `F_NOCACHE` straight into page-aligned slab slots wrapped by `newBufferWithBytesNoCopy` | Avoids storing each expert twice (page cache plus our buffer), which a 16 GB machine cannot afford |
| Cache | Engine-owned slab with an explicit byte budget; policy chosen in Phase 0 by simulation | Flash-MoE's "trust the OS page cache" won at 48 GB [5] but caused memory-compressor thrash at 16 GB [2]. Both get benchmarked |
| Hit path | GPU reads an expert→slot table and runs hits without a CPU round trip; misses go to a request list the CPU serves, gated by `MTLSharedEvent` | Removes most of the 40 CPU syncs per token |
| Engram | Hash on CPU when the token is sampled, rows prefetched by a dedicated I/O thread, fused at layer 2 | Deterministic addressing [6] |
| DeltaNet | GPU kernel fusing conv1d + gates + delta-rule update (decode); chunkwise parallel form (prefill) | Flash-MoE used CPU BLAS [5]; on M1 the GPU avoids a sync |
| Sparse attention | Indexer (MQA, 4 heads × 128) + top-2,048 selection; plain attention below 2,048 tokens; partial RoPE (64 dims) | Model card [3] |
| Never | 2-bit experts, mmap of expert files, LZ4 expert compression, temporal expert prediction | Flash-MoE: 2-bit breaks JSON; mmap 5× slower; LZ4 −13%; temporal prediction −18% [5] |
| Out of scope for v1 | Vision encoder, batching multiple users | Text chat and tool calls first |

## Phases

Each phase ends with a measured gate. A phase that misses its gate goes back
to the experiment backlog; it does not quietly lower the target.

### Phase 0: feasibility receipts (no engine code)

1. **M1 hardware probe** (`m1-worker`): F_NOCACHE `pread` of 1.77 MB at queue
   depth 1/2/4/8/16, 4 KB random reads (Engram), achievable 4-bit matvec
   bandwidth (sets the 0.7 factor), command-buffer round-trip latency, and
   GPU slowdown while SSD DMA runs (the contention claim).
2. **Routing traces** (pc-worker, 32 GB, 1.7 TB disk): llama.cpp
   (Qwen4 support, PR #33626 [7]) at UD-Q4_K_XL with an eval callback for
   per-layer top-8 experts and weights. Save selected router inputs and router
   matrices to score raw and norm-rescaled next-layer predictions offline.
   Corpus domains: chat, code, tool calls, long documents, multilingual text,
   and the model's own generated responses.
3. **Cache simulator**: replay traces and plot hit rate against cache size for
   LRU, aged LFU, static-hot + LRU, per-layer quotas, and Belady (the upper
   bound). Feed the result into the speed model.
4. **Baselines**: llama.cpp and oMLX on the workstation (kernel reference) and
   on `m1-worker` (records where they fail).

**Gate:** the model predicts ≥12 tok/s at the 16 GB budget using measured
numbers. Otherwise, rank the fallback levers (adaptive K, 3-bit cold experts,
pre-gated prefetch) by simulated gain before Phase 1.

### Phase 1: converter, reference, quantization

- Converter runs on pc-worker: reads HF safetensors and emits
  `resident.bin` + manifest, 40 per-layer expert files, and the Engram table
  in row layout.
- Golden activations: per-layer hidden states and logits for 20 fixed prompts
  from HF transformers in bf16, streaming layers on CPU (pc-worker), with
  llama.cpp Q8_0 cross-checking a subset.
- Quantization search: per-tensor-class bit widths for the resident weights
  (4/5/6/8), measured by KL against the bf16 reference.

**Gate:** packed files round-trip; every quant choice has a recorded KL.

### Phase 2: correct engine, everything resident

Built on the workstation (M5 Pro, 64 GB), where the packed model fits in RAM.
Every kernel is diff-tested against golden activations layer by layer:
embedding, Engram hash + fuse, four-stream hyper-connection mixer, RMSNorm, DeltaNet,
indexer + sparse attention, router, fused expert SwiGLU, shared expert,
lm_head, sampler. C BPE tokenizer and chat template.

**Gate:** greedy decoding matches the reference for 256 tokens on all 20
prompts; KL is within the Phase 1 budget; the tool-call suite parses.

### Phase 3: streaming on M1

Expert store, slab cache, pread pool, Engram on SSD, `--mem-budget` flag,
dynamic shrink when macOS reports memory pressure. Runs on `m1-worker` at a
4.5 GB budget (the 8 GB case); the 16 GB case runs there too with the
budget emulated, cross-checked by the simulator.

**Gate:** output bit-identical to Phase 2 (streaming must not change the
math); measured tok/s and hit rate within 15% of the Phase 0 model.

### Phase 4: M1 kernel and pipeline tuning

Fused gate+up matvec with FMA dequant (`fma(q, s·x, b·x)`, +12% in [5]),
fused down + weighted combine + residual + norm, one command encoder per
layer, GPU-side hit dispatch, hits computed while misses load (only if the
Phase 0 contention probe allows it), GPU sampler.

**Gate:** ≥12 tok/s decode at the 16 GB budget, cold start and warm runs both
recorded.

### Phase 5: prefill

Layer-major chunked prefill, `simdgroup_matrix` GEMMs, chunkwise DeltaNet,
sequential union streaming per layer, batched Engram prefetch for the whole
prompt.

**Gate:** ≥150 tok/s on a 4,096-token prompt; TTFT recorded for 500 and
4,096 tokens.

### Phase 6: decode multipliers

Each one ships only if it improves tok/s and stays inside the KL budget.

| Lever | Expected effect | Risk |
|---|---|---|
| Pre-gated prefetch (route layer l+1 from layer l's residual) | Hides misses | Flash-MoE's early routing lost 38%; retest with confidence-gated top-2 only |
| Adaptive K (drop routed experts under a weight threshold) | −20–30% expert bytes [INFERENCE] | Quality; measure KL per threshold |
| 3-bit cold experts, 4-bit hot | ~25% more experts fit | Quality; never 2-bit |
| MTP self-speculation (verify 2–3 tokens per pass) | Amortizes resident reads | Extra weights reduce cache capacity; Flash-MoE broke even [5]; may win at high hit rates |
| Static hot set pinned from corpus traces | Better warm start | Workload drift |

**Gate:** 20 tok/s stretch, or a documented ceiling explaining what blocks it.

### Phase 7: moonshots

- **8 GB M1**: full model at a 4.5 GB budget, ≥5 tok/s.
- **ANE-assisted prefill**: dense projections and the shared expert on the
  Neural Engine via CoreML (Anemll route [8]), experts on the GPU; aim 400 tok/s.
- **1M context on 16 GB**: KV blocks on SSD, indexer keys (fp8, ~1.3 GB at 1M)
  in RAM; sparse attention reads only the 2,048 selected tokens' KV per layer.
- **OpenAI-compatible server** with tool calling, usable as an omp model route.
- **Vision encoder**.

## Benchmark protocol

Every number cites: machine and model ID, macOS build, engine commit, packed
model hash, memory budget, prompt set ID, tokens generated, cache state (cold
after `sudo purge`, or warm), thermal state, 3 runs with the median reported.
Raw JSON goes to `bench/results/`, with a row in `bench/results.tsv` per
experiment (Flash-MoE's 90-experiment log is the model [5]). Fanless Airs
throttle, so sustained 5-minute runs are recorded separately.

## Risks

| Risk | Effect | Response |
|---|---|---|
| 🔴 Routing too uniform; hit rate < 70% at 37% cache | Decode < 10 tok/s | Phase 0 finds out first; then adaptive K + 3-bit cold experts |
| 🟡 SSD and GPU contention worse on M1 | No overlap; serial pipeline | Already modeled as serial |
| 🟡 Architecture details missing from the model card (Engram hashing, hyper-connections, indexer) | Wrong output | HF modeling code is the spec; llama.cpp PR [7] is the second opinion; golden activations catch drift |
| 🟡 macOS memory compressor fights the cache | Stalls | Explicit budget, `F_NOCACHE`, shrink on pressure |
| 🟡 Tuning on M5 does not transfer | Wasted work | All tuning runs on the M1; the M5 is only for correctness |
| 🟢 SSD wear | None: the engine only reads, never swaps | n/a |

## Prerequisites

1. 👉 A 16 GB M1 for final numbers (or confirm the 8 GB `m1-worker` plus an
   emulated budget is enough).
2. ⚠️ Disk: ~31 GB packed model on each machine that runs it. Workstation has
   15 GB free and `m1-worker` 8.9 GB free. Options: free space, or a
   Thunderbolt NVMe enclosure on the M1 (needs its own speed measurement).
   Downloads (~70 GB bf16 + 41 GB Engram bf16) and conversion stay on pc-worker.
3. Private Git repo for this directory once Phase 0 code exists.

## Sources

1. UnifiedMem, "Qwen4-35B-A3B on Mac", 2026-12-04: https://unifiedmem.dev/blog/qwen4-35b-a3b-mac/
2. flash-moe-35b (Qwen3.5-35B-A3B, M4 16 GB): https://github.com/kylelinger/flash-moe-35b
3. Qwen4-35B-A3B model card: https://huggingface.co/Qwen/Qwen4-35B-A3B
4. Unsloth Engram table notes: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/engram/README.md
5. Flash-MoE (397B on M3 Max, 58+ experiments): https://github.com/danveloper/flash-moe
6. Engram paper and code: https://github.com/deepseek-ai/Engram
7. llama.cpp Qwen4 support: https://github.com/ggml-org/llama.cpp/pull/33626
8. Anemll flash llama.cpp: https://github.com/Anemll/anemll-flash-llama.cpp
9. Architecture arithmetic for the sibling Qwen3.6-35B-A3B: https://github.com/T0mSIlver/working-set/blob/main/research/model_35ba3b.md
