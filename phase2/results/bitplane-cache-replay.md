# Bit-plane low-plane cache replay (offline)

Source: BF16 golden reference forward: router_topk of golden/layers/L*.safetensors; NOT the exact-Q4 routing of the bit-plane run (that run saved aggregate statistics only).

8411 tokens x 40 layers x 8 ranks = 2,691,520 accesses over 20 prompts (prompts.json order, seed 0 for the hash policies). Stream: teacher-forced golden prompt+response tokens, token-major, layers 0..L-1, router ranks 0..K-1; one access per (token, layer, selected expert); no pruning; no batched prefill. Golden manifest sha256 `928f85860bcad723011eb5ac590943d06a55f3e9707cc34416f86b8c8525c12a`, prompts sha256 `f325294622f6142b5e4f56d00ef06828a26a4c88e790bd0e47f619735f2660a9`.

Router IDs are rank-sorted: 0 order and 0 top-k-set violations against `router_logits` in every layer and prompt; 115631 (token, layer) pairs have equal logits in slots 6 and 7.

## Assumptions and capacity bounds

- Slot = one expert low plane (786,432 B); a hit means the low plane is resident, so the expert computes exactly at Q4; every miss reads the plane (demand fill) and evicts the LRU slot when full.
- Capacity bounds are decimal-byte arithmetic after all 10,240 high planes (983,040 B each) and resident.bin (1,794,572,288 B); KV state, activations and OS headroom would lower them further.
- At a 10 GB budget the high planes alone do not fit, so no slot count exists there; zero slots is not a feasible configuration at 10 GB and is not reported.
- Whether a miss stalls the engine, and for how long, is not observable offline; only miss counts and read bytes are.
- Counterfactual only: the replay does not make misses cheaper, and it gives no basis for choosing a miss rate.

| Engine budget | Free bytes after hi2 + resident.bin | Low-plane slots |
|---|---:|---:|
| 16 GB | 4,139,098,112 | 5263 |
| 12 GB | 139,098,112 | 176 |
| 10 GB | -1,860,901,888 | high planes do not fit |

## Demand-only exact LRU

| Scope | Slots | Budget | Miss slots | Miss fraction | Eval positions | Context positions | Weight mass missed | Steps with a miss | Steps with 2+ misses | Misses/token mean, p50, p99 | Read GB | Read MB/token |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| continuous | 176 | 12 GB | 2,691,520 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 320.0, 320, 320 | 2116.70 | 251.7 |
| continuous | 5263 | 16 GB | 126,224 | 4.69% | 4.18% | 4.90% | 3.98% | 27.41% | 7.10% | 15.0, 11, 72 | 99.27 | 11.8 |
| per_prompt | 176 | 12 GB | 2,691,520 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 320.0, 320, 320 | 2116.70 | 251.7 |
| per_prompt | 5263 | 16 GB | 174,590 | 6.49% | 4.84% | 7.16% | 5.54% | 31.74% | 11.00% | 20.8, 12, 144 | 137.30 | 16.3 |

Miss fraction by router rank (fraction of that rank's accesses; rank 0 = highest routing weight):

| Scope | Slots | r0 | r1 | r2 | r3 | r4 | r5 | r6 | r7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| continuous | 176 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| continuous | 5263 | 1.45% | 2.19% | 3.02% | 3.87% | 4.82% | 6.06% | 7.34% | 8.75% |
| per_prompt | 176 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| per_prompt | 5263 | 2.42% | 3.40% | 4.49% | 5.60% | 6.66% | 8.26% | 9.72% | 11.34% |

Layer steps by number of misses (0..8):

| Scope | Slots | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| continuous | 176 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 336,440 |
| continuous | 5263 | 244,222 | 68,325 | 17,073 | 4,638 | 1,472 | 449 | 171 | 40 | 50 |
| per_prompt | 176 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 336,440 |
| per_prompt | 5263 | 229,664 | 69,768 | 21,456 | 8,192 | 3,672 | 1,654 | 730 | 436 | 868 |

Between two uses of one expert the stream touches at least 312 distinct keys of the other layers (layers - 1 times K), so exact LRU cannot hit below 313 slots: continuous miss fraction 100.00% at 312 slots, 99.81% at 313. A capacity under the floor misses every access whatever the routing locality.

## Rank-7 misses a bottom-1 hash policy could admit

Upper bound: a rank-7 (lowest-weight) miss is counted as hideable when the tested rank policy's hash selects that (prompt, layer, position) for hi2; every other miss would still need its read. A layer step is cleared only when all of its misses are admitted rank-7 slots.

| Scope | Slots | Policy | Rank-7 misses | Admitted | Admitted / all misses | Admitted / all accesses | Stalled steps cleared | Remaining read GB |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| continuous | 176 | rank_0.25 | 336,440 | 84,075 | 3.12% | 3.12% | 0.00% | 2050.58 |
| continuous | 176 | rank_0.96 | 336,440 | 322,985 | 12.00% | 12.00% | 0.00% | 1862.69 |
| continuous | 176 | rank_1 | 336,440 | 336,440 | 12.50% | 12.50% | 0.00% | 1852.11 |
| continuous | 5263 | rank_0.25 | 29,436 | 7,254 | 5.75% | 0.27% | 4.97% | 93.56 |
| continuous | 5263 | rank_0.96 | 29,436 | 28,268 | 22.40% | 1.05% | 19.58% | 77.04 |
| continuous | 5263 | rank_1 | 29,436 | 29,436 | 23.32% | 1.09% | 20.39% | 76.12 |
| per_prompt | 176 | rank_0.25 | 336,440 | 84,075 | 3.12% | 3.12% | 0.00% | 2050.58 |
| per_prompt | 176 | rank_0.96 | 336,440 | 322,985 | 12.00% | 12.00% | 0.00% | 1862.69 |
| per_prompt | 176 | rank_1 | 336,440 | 336,440 | 12.50% | 12.50% | 0.00% | 1852.11 |
| per_prompt | 5263 | rank_0.25 | 38,163 | 9,448 | 5.41% | 0.35% | 4.47% | 129.87 |
| per_prompt | 5263 | rank_0.96 | 38,163 | 36,664 | 21.00% | 1.36% | 17.46% | 108.47 |
| per_prompt | 5263 | rank_1 | 38,163 | 38,163 | 21.86% | 1.42% | 18.17% | 107.29 |

## Tested policies on the same golden routing

| Policy | Slot fraction | Weight mass | Rank composition r0..r7 |
|---|---:|---:|---|
| rank_0.25 | 3.124% | 2.29% | 0%, 0%, 0%, 0%, 0%, 0%, 0%, 100% |
| rank_0.96 | 12.000% | 8.81% | 0%, 0%, 0%, 0%, 0%, 0%, 0%, 100% |
| rank_1 | 12.500% | 9.17% | 0%, 0%, 0%, 0%, 0%, 0%, 0%, 100% |
| uniform_0.03125 | 3.127% | 3.13% | 13%, 13%, 13%, 12%, 12%, 13%, 12%, 12% |
| uniform_0.12 | 11.999% | 12.00% | 13%, 12%, 13%, 13%, 12%, 12%, 12%, 12% |

The KL gate perturbed only the slots in these sets. An LRU miss stream spreads over all ranks (table above), so its weight mass per missed slot is higher than the bottom-1 policies' at the same slot fraction.

## Prefetch from the previous token's route

After layer step (t, l) the previous token's experts of layer l+lead that are not resident are read in. Hits on those entries are `prefetch hits`; the read may not have finished in `lead` layer steps, so the miss fraction is bounded between "ready" (prefetch hits count as hits) and "late" (they count as misses). The demand-only miss fraction is the row with lead 0 above. A read is issued only for a candidate that is no longer resident, so prefetch adds reads only where the demand-only LRU already lost the previous token's experts.

| Scope | Slots | Lead | Resident hit | Prefetch hit | Miss, ready | Miss, late | Demand-only miss | Prefetch reads | Prefetch reads used | Total read GB | Demand-only read GB | Max reads/step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| continuous | 176 | 1 | 0.00% | 34.20% | 65.80% | 100.00% | 100.00% | 2,685,120 | 34.29% | 3504.36 | 2116.70 | 16 |
| continuous | 176 | 4 | 0.00% | 34.20% | 65.80% | 100.00% | 100.00% | 2,685,120 | 34.29% | 3504.36 | 2116.70 | 16 |
| continuous | 176 | 8 | 0.00% | 34.20% | 65.80% | 100.00% | 100.00% | 2,685,120 | 34.29% | 3504.36 | 2116.70 | 16 |
| continuous | 5263 | 1 | 95.31% | 0.00% | 4.69% | 4.69% | 4.69% | 0 | 0.00% | 99.27 | 99.27 | 8 |
| continuous | 5263 | 4 | 95.31% | 0.00% | 4.69% | 4.69% | 4.69% | 0 | 0.00% | 99.27 | 99.27 | 8 |
| continuous | 5263 | 8 | 95.31% | 0.00% | 4.69% | 4.69% | 4.69% | 0 | 0.00% | 99.27 | 99.27 | 8 |
| per_prompt | 176 | 1 | 0.00% | 34.20% | 65.80% | 100.00% | 100.00% | 2,685,120 | 34.29% | 3504.36 | 2116.70 | 16 |
| per_prompt | 176 | 4 | 0.00% | 34.20% | 65.80% | 100.00% | 100.00% | 2,685,120 | 34.29% | 3504.36 | 2116.70 | 16 |
| per_prompt | 176 | 8 | 0.00% | 34.20% | 65.80% | 100.00% | 100.00% | 2,685,120 | 34.29% | 3504.36 | 2116.70 | 16 |
| per_prompt | 5263 | 1 | 93.51% | 0.00% | 6.49% | 6.49% | 6.49% | 0 | 0.00% | 137.30 | 137.30 | 8 |
| per_prompt | 5263 | 4 | 93.51% | 0.00% | 6.49% | 6.49% | 6.49% | 0 | 0.00% | 137.30 | 137.30 | 8 |
| per_prompt | 5263 | 8 | 93.51% | 0.00% | 6.49% | 6.49% | 6.49% | 0 | 0.00% | 137.30 | 137.30 | 8 |

## Cross-check against `phase0/sim/cachesim.cpp`

Prompts tool_weather, tool_event, tool_roundtrip, long_registry; cachesim `lru` (seed 7, test half = 1044 tokens) vs this replay of ['tool_weather', 'tool_event']: per-step miss histograms identical at capacities 176, 312, 313, 5263.

No default miss rate or slot count follows from this counterfactual: the tested policies change which slot is approximated, while this replay only counts which accesses a finite slab would miss.
