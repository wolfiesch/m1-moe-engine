# Bit-plane miss KL: packed 40-layer target, q4 vs hi2 misses

Pack `3260c91aa768d3951a5575ac23521b88`, 20 prompts, seed 0, 40 layers, torch 2.15.0+cpu, 690.9 s.

q4 = whole pack plan, exact decode q*s+b everywhere. hi2: (4*(q>>2)+1.5)*s+b on the missed expert slot (gate_up and down), routing and weights unchanged.

Exact-q4 fp32 CPU logits of the first eval position of every prompt: `q4_logit_rows/` (20 rows, payload sha256 `5d97e4d8c5968eabe6177e854871ffbdcc16d7ca38abb866349f812609b98b63`).

## Miss policies and achieved counts

| variant | rule | slots | miss slots | slot rate | position rate | eval slot rate | per-layer rate min/max |
|---|---|---:|---:|---:|---:|---:|---|
| q4 | exact | 2691520 | 0 | 0.0000% | 0.00% | 0.0000% | 0.000% / 0.000% |

## KL at eval positions

KL(golden||variant) macro over prompts (primary), pooled, tail quantiles of the pooled per-position KL; delta = KL(golden||variant) - KL(golden||q4) per position, with a paired prompt-bootstrap 95% CI on its macro.

| variant | macro KL(g||v) | pooled | p50 | p90 | p99 | max | macro delta | delta CI95 | pooled delta | macro KL(q4||v) | top1 vs golden | top1 vs q4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q4 | 0.04939 | 0.04911 | 0.0007051 | 0.1267 | 0.6302 | 4.277 | 0 | - | 0 | 0 | 0.9398 | 1.0000 |

## PLAN P2 engineering tolerances (separately per miss policy)

Fixed before the scores were inspected: upper paired prompt-bootstrap 95% bound on the macro added KL <= 0.01 nat; no prompt mean added KL > 0.05 nat; macro top-1 agreement with golden at most 1 pp below q4; complete finite data. Prompts are weighted equally. A pass permits scoped opt-in for that tested policy only.

| variant | macro added KL | CI95 upper | worst prompt | worst added KL | macro top1 q4 | macro top1 variant | drop (pp) | verdict |
|---|---:|---:|---|---:|---:|---:|---:|---|

## Per-prompt KL(golden||variant) delta vs q4

| prompt | domain | n_eval | q4 KL |  |
|---|---|---:|---:|
| chat_sky | chat | 158 | 0.06284 |  |
| chat_kyoto | chat | 189 | 0.1349 |  |
| chat_status | chat | 49 | 0.01878 |  |
| code_merge | code | 155 | 0.01667 |  |
| code_sql | code | 161 | 0.01449 |  |
| code_lru | code | 192 | 0.01979 |  |
| code_debounce | code | 92 | 0.01463 |  |
| tool_weather | tool | 55 | 0.04184 |  |
| tool_event | tool | 109 | 0.0009452 |  |
| tool_roundtrip | tool | 181 | 0.01888 |  |
| tool_json_extract | tool | 50 | 0.09446 |  |
| math_trains | math | 167 | 0.01264 |  |
| math_quadratic | math | 109 | 0.02512 |  |
| math_arrangements | math | 135 | 0.02606 |  |
| ml_zh | multilingual | 138 | 0.04763 |  |
| ml_es | multilingual | 125 | 0.08308 |  |
| ml_ja | multilingual | 122 | 0.1834 |  |
| ml_ar | multilingual | 99 | 0.0938 |  |
| long_ledger | long | 71 | 0.04563 |  |
| long_registry | long | 85 | 0.03224 |  |

## Domains (macro KL(golden||variant))

| domain | q4 |
|---|---:|
| chat | 0.07217 |
| code | 0.01639 |
| long | 0.03894 |
| math | 0.02128 |
| multilingual | 0.102 |
| tool | 0.03903 |

## Stream divergence per layer (pooled over all positions of all prompts)

Relative L2 of the 8192-wide residual stream. First block vs golden, second vs the exact q4 stream.

| layer | q4 vs golden |  |
|---|---:|
| 0 | 0.046 |  |
| 1 | 0.04937 |  |
| 2 | 0.05577 |  |
| 3 | 0.06129 |  |
| 4 | 0.06447 |  |
| 5 | 0.06681 |  |
| 6 | 0.06861 |  |
| 7 | 0.0704 |  |
| 8 | 0.07352 |  |
| 9 | 0.07819 |  |
| 10 | 0.08165 |  |
| 11 | 0.08919 |  |
| 12 | 0.1019 |  |
| 13 | 0.126 |  |
| 14 | 0.1038 |  |
| 15 | 0.1168 |  |
| 16 | 0.1368 |  |
| 17 | 0.1854 |  |
| 18 | 0.1917 |  |
| 19 | 0.2026 |  |
| 20 | 0.2222 |  |
| 21 | 0.2686 |  |
| 22 | 0.3061 |  |
| 23 | 0.3559 |  |
| 24 | 0.3599 |  |
| 25 | 0.3278 |  |
| 26 | 0.3826 |  |
| 27 | 0.3836 |  |
| 28 | 0.3845 |  |
| 29 | 0.3677 |  |
| 30 | 0.3704 |  |
| 31 | 0.3777 |  |
| 32 | 0.3817 |  |
| 33 | 0.3271 |  |
| 34 | 0.3351 |  |
| 35 | 0.3403 |  |
| 36 | 0.3503 |  |
| 37 | 0.3477 |  |
| 38 | 0.3418 |  |
| 39 | 0.3612 |  |

## Routing agreement (fraction of the 8 selected slots shared, all layers pooled)

| variant | vs golden slots | vs golden identical sets | vs q4 slots | vs q4 identical sets |
|---|---:|---:|---:|---:|
| q4 | 0.8369 | 0.3204 | - | - |

## Mixer output relative L2 vs golden

| variant | pooled |
|---|---:|
| q4 | 0.4703 |
