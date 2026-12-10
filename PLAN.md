# Qwen4-35B-A3B expert streaming on 24 GB M4 Pro

Build a single-user text engine for Qwen4-35B-A3B and its 20B n-gram table.
Target `m4` first: Mac16,8, Apple9 GPU family, Metal 4, 20 GPU cores,
273 GB/s nominal DRAM bandwidth. The [M4 probe](phase0/probe/results/m4-probe.md)
measured 6.51 GB/s reading expert-sized blocks at QD16. Secondary targets
are the 16 GB and 8 GB M1, using the same model and a smaller `--mem-budget`.

## Status and targets

**Lane decision (2026-12-10):** compete only where the model does not fit in
RAM: the 16 GB and 12 GB caps, the 8 GB M1, and smaller footprints. Leave
the fits-in-RAM race, where every weight is resident, to bandwidth-bound
engines. A claimed lead in a lane needs every top-tier rival measured on
the same machine, prompts and cap, plus the 2,442-position BF16 KL; prompt
speed counts as part of the lane.

| Target | Engine budget | Cached experts | Projected decode, tok/s |
|---|---:|---:|---:|
| M4 Pro 24 GB, clean | 16 GB | 7,602 | 82.8 |
| M4 Pro 24 GB, shared with Lima | 12 GB | 5,341 | 63.9 |
| M1 16 GB | 10 GB | 4,211 | 17.6 |
| M1 8 GB | 4.5 GB | 1,103 | 7.8 |

The [Phase 0 report](phase0/RESULTS.md) uses K=8, η=0.7 and mean measured
read costs on self-generated tokens in the held-out replay. These are budget
projections, not running-engine numbers or measurements of Lima contention.
The 16 GB M1 projection uses the 8 GB machine's SSD and GPU probe.

The [llama.cpp baseline](phase0/results/m4-baseline/summary.json) on this
24 GB M4 used the original 33.75 GiB UD-Q4_K_XL GGUF and an unpurged page
cache. With routed experts on CPU, pp512 / pp2048 / tg128 averaged
**16.3 / 17.7 / 3.7 tok/s**; CPU-only averaged **14.2 / 14.7 / 4.9**.
The memory guard stopped partial expert offload before a complete series.
Full offload, MLX inference and Splash were not measured.

Keep the quality gate: compare top-1 and KL to the reference using llama.cpp
UD-Q4_K_XL as a baseline, and require valid JSON on the tool-call suite.

### Systems-paper proof order

1. **Speed and quality unlock.** Preserve the [MTP](phase2/results/mtp-m5-smoke.md)
   and [DFlash2](phase2/results/dflash2-m5-smoke.md) live M5 witnesses. Measure
   the full target, including Engram I/O, routing, dense projections, state,
   and the vocabulary head. Resident decode already submits one command buffer
   and waits once per tile; the 3.57 ms chained MoE result excludes the rest of
   the model. Record submit, GPU, CPU join, and replay time separately. Compare
   grouped Q4 projections at B=4/8/16 and whole prefill at S=256/512 with the
   same routes and outputs. The pinned DFlash2 block contains one anchor and
   seven proposals; a single-block verify has at most eight inputs. B=16 is a
   distinct target benchmark. Test the **joint** frontier-informed pack against
   BF16, the existing pack, and an independent CPU decode; an isolated class
   frontier does not select or validate a whole-model plan.
2. **M4 Pro, 24 GB, 16 GB engine budget.** Measure llama.cpp, exact Q4 LRU,
   asynchronous split-plane, split-plane plus DFlash2, and Splash under the
   same prompt IDs, template, stops, generation limits and memory conditions.
   Record peak footprint and swap deltas, TTFT, prefill rate, decode tok/s,
   p99 inter-token gaps, actual reads, replay counts, and KL. For speculative
   bursts also retain time between visible bursts; never spread one completion
   timestamp evenly across its accepted tokens. Separate cold and warm cases.
   Only describe the I/O tail as eliminated if the end-to-end measurements
   support that conclusion at acceptable quality.
3. **M1, 16 GB.** Verify installed memory and competitor support on the
   measurement machine. Sweep compact high-plane metadata before proposing a
   default. Group 128 plus one-byte scales **and biases** costs about 8.56 GB
   for expert high planes alone; adding the current 1.79 GB resident file
   exceeds the 10 GB engine budget even before any low planes, KV or scratch.
   Revisit baked ANE prefill only after the batched Metal baseline is frozen:
   require numerical parity and compare the complete overlapped path, preserving
   the existing L00 numerical failures and all unsuccessful shapes.

## Why this is possible

Qwen4-35B-A3B [3]: 40 layers laid out as 10 × (3 Gated DeltaNet + 1 Qwen Sparse
Attention), each followed by MoE with 256 experts, 8 routed + 1 shared,
expert width 512, hidden 2048, DSV4-style hyper-connections (`hc_count=4`,
four 2048-wide residual streams, mixer rank 256), a one-layer MTP head, and a 20B n-gram table
(`per_layer_token_embd`, 128 × 160,003,584). Gather the PLE rows once at input
for fusion at the second decoder layer (zero-based `L01`, not `L02`) [4].

| Component | Params | 4-bit size | Read per token | Where it lives |
|---|---|---|---|---|
| Routed experts | 32.2B (10,240 × 3.15M) | 18.1 GB (1.77 MB each) | 320 experts = 566 MB | SSD + RAM cache |
| Attention, DeltaNet, shared expert, router | ~1.4B | ~0.8 GB | all | RAM |
| lm_head | 0.51B | 0.29 GB | all | RAM |
| Token embedding | 0.51B | mmap | 1 row | mmap |
| Engram table | 20.5B | 11.52 GB in reference GGUF (IQ4_NL); native v1 uses page-packed affine Q4 | 16 indexed rows | SSD only |
| MTP block (excluded from Phase 0 decode) | 0.859B | 0.594 GB in the two measured GGUF shards | if enabled | Optional |

Three properties motivate SSD streaming:

1. **Sparse, clustered expert access.** Only 8 of 256 experts run per layer.
   Global LRU at 74% cache serves 99.2% of self-token lookups in the replay.
2. **The Engram table needs no RAM.** Its addresses depend only on token IDs,
   so its rows can be fetched from SSD as soon as a token exists, long before
   layer 2 needs them [6].
3. **Linear attention keeps state tiny.** 30 of 40 layers carry a fixed
   ~32 MB DeltaNet state; the 10 sparse-attention layers hold 20 KB/token of
   KV (fp16) and read at most 2,048 selected tokens.

### Memory and throughput model

Subtract 1.448 GB of modeled resident weights, 0.8 GB of state and 0.3 GB
of scratch from the engine budget. At 1,769,472 bytes per expert, the clean
M4 budget has room for 7,602 of 10,240 experts. Exclude MTP from v1.
Check these reservations against actual packed sizes and RSS in Phase 3.

On the clean M4, the on-demand model spends 10.5 ms/token on compute and
1.5 ms on I/O. Ideal pre-gating raises 82.8 to 88.2 tok/s: only +5.4 even
before prediction errors. Defer pre-gating beyond v1. Keep exact router K=8:
`min_weight=0.05` moved average K from 8.00 to 7.94 on all held-out tokens
(7.96 on self tokens). Drop adaptive K.

Prefill is layer-major: stream the union of selected experts once per chunk.
At 2,048 tokens the M4 model projects **316–394 tok/s**, from zero to 3,600
already-resident experts; 1,500 gives 345 tok/s. These are prefill reuse
scenarios, not a pinned decode cache or a measured 394+ lower bound. Measure
short-prompt TTFT and long-prompt prefill separately.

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
| Specialization | Tune the Metal kernels for Apple9 on M4 Pro first; keep the Apple7 path for M1 | Compare outputs on both families |
| Number formats | fp16 activations, fp32 accumulators and DeltaNet state; BF16 offline reference | Share the engine formats with Apple7 |
| Expert weights | One contiguous, 16 KB-aligned blob per expert (gate+up interleaved, then down), 4-bit affine, group 64 | One `pread` per expert, fused gate+up matvec |
| Expert reads | `pread` with `F_NOCACHE` straight into page-aligned slab slots wrapped by `newBufferWithBytesNoCopy` | Avoids storing each expert twice (page cache plus our buffer), which a 16 GB machine cannot afford |
| Cache | Plain global LRU in an explicitly budgeted slab | Higher held-out hit rate than static, decayed LFU and both static+LRU splits at every swept capacity (512 through 8,192 slots) |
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

1. **Component probes**: expert and 4 KiB reads, fixed-cohort misses, effective
   Q4 matvec bandwidth, sync and concurrent I/O on both M4 Pro and M1.
2. **Routing traces** (pc-worker, 32 GB, 1.7 TB disk): llama.cpp
   (Qwen4 support, PR #33626 [7]) at UD-Q4_K_XL with an eval callback for
   per-layer top-8 experts and weights. Save selected router inputs and router
   matrices to score raw and norm-rescaled next-layer predictions offline.
   Corpus domains: chat, code, tool calls, long documents, multilingual text,
   and the model's own generated responses.
3. **Cache simulator**: replay traces and plot hit rate against cache size for
   LRU, aged LFU, static-hot + LRU, per-layer quotas, and Belady (the upper
   bound). Feed the result into the speed model.
4. **Baselines**: run Metal llama.cpp on `m4`; check the oMLX / mlx-lm
   architecture and quant fit before staging additional weights. Record
   prefill and decode separately, RSS, swap deltas, pressure and Lima state.

**Projection gate passed:** M1 16 GB exceeds 12 tok/s; M4 Pro exceeds 20
tok/s at both budgets. Real engine fit, throughput and quality are separate gates.

### Phase 0.5: ANE + Metal on M4 Pro

[Splash already splits dense FFNs between ANE and GPU during prefill](https://github.com/incoai/splash/blob/fff7d4e0e6ad34ffb47ed743f824c5727e7915dd/docs/internals.md#neural-engine-prefill).
**Decision: Metal-first core; no dynamic-weight ANE backend.** In the
[M4 hardware gate](phase0/probe/results/m4-ane-probe.md), none of six dynamic
prefill cases met the handoff budget. With a weight rewrite on each call,
useful throughput was 1.48–3.13 TFLOPS. The isolated Q4 Metal logical byte rate
is not full-model decode bandwidth.

Test an optional strictly baked sidecar independently. First compare one fused
shared-expert block with Metal, including activation exchange and final combine
latency. Its routed siblings can run in parallel once the MoE input is ready;
the attention that produces that input is a dependency. Expand to 40 resident
blocks only after correctness, overlap, load footprint and end-to-end benefit
are measured. At this geometry the three FP16 matrices alone total 240 MiB
across 40 blocks; compiled programs, extra chunk shapes and surfaces are extra.
No device program-count limit or multi-model load budget has been established.

Use Metal for speculative decode. Start with the bundled `blk.40` MTP weights;
then evaluate the separate [DFlash2 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8).
Require target verification, correct rollback and measured end-to-end benefit
over greedy Metal decode at the same memory budget. Reserve ANE for prefill.

### Phase 1: converter, reference, quantization

[Worker launch receipt](phase1/results/launch-20261207.json) ·
[Packed format](phase1/pack/FORMAT.md) ·
[Frozen prompt identities](phase1/reference/prompts_v1.lock.json).
The [33-shard source](phase1/results/source-e45bb952.json) produced
[42 native files](phase1/results/packed-manifest.json.gz), **31,618,842,624
bytes (29.45 GiB)**. [Verification passed](phase1/results/pack-verification.json):
full file-section CRC coverage and source-decode checks on 120 experts,
all verbatim resident tensors, sampled quantized matrices and 2,048 Engram rows.
The [BF16 golden manifest](phase1/results/golden-manifest.json.gz) covers
40 layers and all 20 prompts. The search uses 12 of those prompts (5,696
tokens) and evaluates each class at 4/5/6/8 bits against BF16 logits.
The packed bit plan remains provisional pending a joint evaluation.

The [completed search frontier](phase1/results/kl-20261208/summary.json)
includes 11 resident classes at all four widths, with no configured KL budget.
Routed experts were unquantized during this sweep. It cannot establish a joint
packed-model plan or the quality of approximate expert misses.

- Read the pinned `Qwen/Qwen4-35B-A3B` BF16 checkpoint, revision
  `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`. Keep the 33 shards on T5
  until both consumers finish. Validate each file against its pinned hash.
- Pack `resident.bin`, 40 layer files of 256 individually 16 KiB-aligned
  experts, and a row-addressable Engram file. Use 4-bit affine groups of 64,
  interleaved gate/up rows and contiguous down rows for each expert. Record
  offsets, types, scales, source identities and exclusions in the manifest.
  Verify packed bytes against independently decoded source slices.
- Capture per-layer BF16 reference activations and logits for the 20 fixed
  prompts, loading only the active layer and required Engram rows. Keep the
  prompt IDs, token IDs and evaluation positions with each capture. A Q8_0
  cross-check is separate from the BF16 golden oracle.
- Evaluate 4/5/6/8-bit resident tensor classes against full-vocabulary BF16
  output probabilities. Compare the same positions and record KL and size
  for each candidate. An independent class sweep does not validate a joint
  mixed-precision plan; evaluate the selected combination before release.

**Gate:** packed files round-trip; every quant choice has a recorded KL.

### Phase 2: correct engine, everything resident

On the 64 GB M5 Pro, [four one-layer GPU checks](phase2/results/m5-layer-diff.json)
passed against the independent packed FP32 oracle. Each starts from its own
real BF16 layer-entry state and token IDs. `q4_layer_encode` composes Engram
where present, both four-stream mixers, DeltaNet or sparse attention, strict
top-8 MoE and both residuals. No intermediate golden is fed back into the GPU.
Run `bash phase2/tests/layer/run.sh` with the local [fixtures](phase2/fixtures/)
and [packed targets](phase2/oracle/results/) present.

The [native 40-layer runner](phase2/results/m5-native-40layer.json) generated
greedily from real token IDs and compared one full-vocabulary logit row for
each of 20 locked prompts. All rows were finite; 17 greedy IDs matched BF16.
Mean forward KL was 0.3974 nats, worst 2.7622 (`tool_json_extract`). This is
total error versus BF16. On the [same 20 rows against independent packed-Q4
CPU logits](phase2/results/m5-native-vs-cpu-q4.json), all greedy IDs matched;
mean KL(CPU‖Metal) was 9.91e-9 nats and worst was 1.96e-7 (`long_ledger`).
The three BF16 greedy mismatches were already present in the CPU Q4 run.
This isolates the observed greedy differences, not whole-sequence parity.
For width-four target verification, every accepted-prefix length from zero
through four gave bit-identical subsequent logits to a clean chain.

**Execution order**

1. **P0: 40-layer Metal baseline.** Start from token IDs, prefetch Engram before
   layer 0, route on GPU and submit all 40 layers without host synchronization
   between layers. Check full-vocabulary logits. Separately tune the M4 native
   MoE toward 175–250 logical weight GB/s, measured over the complete MoE
   dispatch. The [first run](phase2/results/m4-moe-full.json) measured 38.53.
   In the [counterbalanced comparison](phase2/results/m4-moe-tune-summary.json)
   the single-row control reached 146.22 and paired-down reached 157.64.
   In the [half2 test](phase2/results/m4-moe-tune-q4-decision.md), 40 complete
   resident MoE invocations with one host wait reached 184.89 logical GB/s on
   GPU time and 174.25 on host wall time. The 175 floor remains unmet for an
   isolated invocation. These are synthetic logical weight rates; none is a
   physical DRAM measurement or a whole-model decode result.
2. **P1: Metal speculation.** Verify bundled MTP first, then DFlash2 with its
   own draft state and target taps. Compare identical target output, committed
   tokens per verification, wall time and resident bytes. No ANE decode rollout.
3. **P2: exact hi2+lo2 on hit, midpoint hi2 on miss.** Against the same Q4
   weights, test 3% and 12% misses across all 40 layers and 20 locked prompts.
   Compare against BF16 and exact Q4; report achieved rates, selection policy,
   per-prompt tails and top-1 changes. Before inspecting the full-run scores,
   use these engineering tolerances separately for each tested miss policy:
   upper paired prompt-bootstrap 95% bound on the mean added BF16→candidate
   KL ≤0.01 nat, no prompt's mean added KL >0.05 nat, and macro top-1
   agreement with BF16 no more than one percentage point below exact Q4.
   Weight prompts equally across their locked evaluation positions. Incomplete
   or nonfinite data do not pass. These margins are rollout choices, not
   cross-model standards. A pass permits opt-in integration for that tested
   regime only: a bottom-ranked miss experiment does not validate arbitrary
   LRU misses. Replay the actual cache policy and test stalls and SSD bytes
   separately before enabling midpoint fallback by default.
   [Full-model result](phase2/results/bitplane-kl.md): both 3.1% policies
   passed; all three 12–12.5% policies failed. Leave unrestricted midpoint
   disabled. The [opt-in integration check](phase2/tests/bitplane_io/run.sh)
   exercised eight real L00 experts through sidecar conversion, async cache
   and Metal. A cold refill read 786,432 bytes for the missing expert;
   warm reuse needed no reads. Exact replay after a rejected rank-0 miss
   reproduced all-hit output bit-for-bit. This is not a zero-stall result.
   In an [offline BF16 route replay](phase2/results/bitplane-cache-replay.md),
   even the optimistic 16 GB capacity (5,263 slots) missed 4.69% with cache
   state carried between prompts and 6.49% with a cold cache per prompt.
   The 12 GB bound (176 slots) missed every access: returning to the same
   layer requires passing 39 other layers with eight distinct keys each.
   These are simulated cache misses, not wall time, Q4 routes, or measured
   SSD throughput. Keep these regimes separate from the 3.1% quality gate.
4. **P3: baked prefill only, expansion stopped.** The [integrated L00
   gate](phase0/probe/results/m4-native-overlap.json) failed the preset
   elementwise tolerance in all four runs. Native Metal passed. The split
   had two failing elements among eight distinct rows tiled to 256/512.
   Faster diagnostic medians are not a validated speedup. Do not stage 40
   programs or expand to dense projections on this evidence.

**Bit-plane evidence supplied by the experimenter (L00–L03 only).** All
525,336,576 expert codes reconstructed exactly. At 100% misses, midpoint
centers `[1.5, 5.5, 9.5, 13.5]` gave layer relative L2 0.1070 versus 0.1308
for empirical centers `[1.877, 5.732, 9.267, 13.122]`.

| Miss case | Relative L2 vs Q4 | Cosine vs Q4 | Relative L2 vs BF16 |
|---|---:|---:|---:|
| Exact Q4 | 0 | 1 | 0.0429 |
| ~3.1% | 0.0085 | 0.999956 | 0.0440 |
| 12.5%, bottom one of eight | 0.0103 | 0.999950 | 0.0434 |

Budget arithmetic in decimal bytes: 10,240 × 983,040 = 10,066,329,600 for
all high planes and their group-64 FP16 scale+bias. Each low plane is 786,432
bytes versus 1,769,472 bytes for the original full expert. The 2.25× ratio is
a payload ratio, not measured SSD bandwidth or stall time.

| Engine budget | Low slots, experts only | After also reserving `resident.bin` |
|---|---:|---:|
| 16 GB | 7,545 | 5,263 |
| 12 GB | 2,458 | 176 |
| 10 GB | 0 (high planes do not fit) | 0 |

The [native pack manifest](phase1/results/packed-manifest.json.gz) records
1,794,572,288 bytes for `resident.bin`. Even the right column excludes KV,
recurrent state, scratch, descriptors and I/O buffers. Cache capacity does
not predict hit rate without a routing trace. Test fit under pressure before
choosing a default; changes to group size or metadata need a new quality gate.

**Gate:** greedy decoding matches the reference for 256 tokens on all 20
prompts; KL is within the Phase 1 budget; the tool-call suite parses.

### Phase 3: streaming on M4 Pro, with M1 compatibility

Expert store, global LRU slab, pread pool and Engram on SSD. Run `--mem-budget`
at 16 GB and 12 GB on `m4`; shrink under macOS pressure. Test the 4.5 GB
budget on `m1-worker`. The 10 GB M1 budget needs a 16 GB host for real fit.

**Gate:** output bit-identical to Phase 2 (streaming must not change the
math); measured tok/s and hit rate within 15% of the Phase 0 model.

### Phase 4: M4 Pro kernel and pipeline tuning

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
| 3-bit cold experts, 4-bit hot | ~25% more experts fit | Quality; never 2-bit |
| MTP self-speculation (verify 2–3 tokens per pass) | Amortizes resident reads | Extra weights reduce cache capacity; Flash-MoE broke even [5]; may win at high hit rates |

**Gate:** 20 tok/s stretch, or a documented ceiling explaining what blocks it.

### Phase 7: moonshots

- **8 GB M1**: full model at a 4.5 GB budget, ≥5 tok/s.
- **ANE-assisted prefill**: prefer the native macOS [maderix/ANE](https://github.com/maderix/ANE)
  route: `_ANEClient` / `_ANEInMemoryModelDescriptor`, MIL programs and
  zero-copy `IOSurface` buffers. Offload dense projections and the shared
  expert; keep routed experts on Metal. Test parity, transfer cost and OS
  compatibility before claiming 400 tok/s. Keep CoreML as a fallback;
  Asahi Linux is not the deployment target.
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
| Routing changes outside the replay | Lower hit rate and slower decode | Measure unseen cold and warm conversations at both M4 budgets |
| 🟡 SSD and GPU contention worse on M1 | No overlap; serial pipeline | Already modeled as serial |
| 🟡 Architecture details missing from the model card (Engram hashing, hyper-connections, indexer) | Wrong output | HF modeling code is the spec; llama.cpp PR [7] is the second opinion; golden activations catch drift |
| 🟡 macOS memory compressor fights the cache | Stalls | Explicit budget, `F_NOCACHE`, shrink on pressure |
| Kernel tuning does not transfer | Missed throughput targets | Tune on M4 Pro and measure the Apple7 path separately |
| 🟢 SSD wear | None: the engine only reads, never swaps | n/a |

## Prerequisites

1. Baselines and engine runs on M4 must leave shared processes, including Lima, intact.
2. Keep temporary BF16 shards on the mounted T5, never in the root HF cache.
   Maintain at least 50 GB free on `/` and 30 GB on `/mnt/t5-scratch`.
   Remove the run-owned source after conversion, reference capture and quant search.
3. Measure secondary 16 GB M1 fit on actual hardware before claiming it.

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
