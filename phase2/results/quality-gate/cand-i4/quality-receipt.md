# Candidate pack joint-quality receipt

Candidate `3260c91aa768d3951a5575ac23521b88` vs base `8efc6d133ee4afebcfb5b526ab2cf6c7`; prereg sha256 `753f0bd35d271a0f855ccb3f7a3dfd26b8e3514c8d3400e1ca59fdf825934864`; status **evaluated**.

## What changed

| class | tensors | bits base -> candidate | bytes base | bytes candidate |
|---|---:|---|---:|---:|
| attn_proj | 40 | [4] -> [8] | 153354240 | 289669120 |
| deltanet_proj | 90 | [4] -> [8] | 566231040 | 1069547520 |
| indexer | 10 | [8] -> [4] | 13926400 | 7372800 |
| shared_expert | 160 | [4] -> [8] | 70824960 | 133780480 |

Experts identical: True; Engram identical: True.

## Size

Resident 1794572288 -> 2490564608 bytes (+695992320); low-plane slot change -885; exceeds the 12 GB plan row: True.

| row | plan slots after resident | after candidate | fits |
|---|---:|---:|---|
| 16GB | 5263 | 4378 | True |
| 12GB | 176 | -709 | False |

Basis: PLAN.md Phase 2 memory table; the slot counts are the plan arithmetic for resident bytes only (expert-file byte changes are listed but not converted to slots), not a measured fit.

## Verdict under the frozen criteria

**improves**

| check | pass |
|---|---|
| added_kl_ci95_upper | True |
| worst_prompt_added_kl | True |
| macro_top1_drop_pp | True |
| position_kl_p99_ratio | True |
| worst_prompt_kl_ratio | True |
| data_complete_finite | True |

Improvement conditions: {'ci95_upper_below_zero': True, 'heldout_macro_delta_below_zero': True, 'macro_top1_not_lower': True}.

## Paired KL(golden || pack)

| subset | prompts | base macro | candidate macro | macro delta | CI95 |
|---|---:|---:|---:|---:|---|
| all | 20 | 0.08005 | 0.04939 | -0.03066 | [-0.04566, -0.01739] |
| search | 12 | 0.06939 | 0.04056 | -0.02883 | [-0.04053, -0.01821] |
| heldout | 8 | 0.09604 | 0.06264 | -0.0334 | [-0.06704, -0.004119] |

Pooled position KL tails (base -> candidate): p90 0.2441 -> 0.1267, p99 1.032 -> 0.6302, max 4.65 -> 4.277; positions worse 722, better 1720.

Top-1 vs golden macro 0.9244 -> 0.9429 (drop -1.853 pp); paired flips to wrong 45, to right 88, exact sign p 0.000242.

## Per prompt

| prompt | domain | search | base KL | candidate KL | delta | flips wrong/right |
|---|---|---|---:|---:|---:|---|
| chat_sky | chat | True | 0.122 | 0.06284 | -0.05912 | 5/7 |
| chat_kyoto | chat | False | 0.2306 | 0.1349 | -0.09572 | 7/14 |
| chat_status | chat | True | 0.03267 | 0.01878 | -0.01389 | 0/0 |
| code_merge | code | True | 0.04277 | 0.01667 | -0.02609 | 1/4 |
| code_sql | code | False | 0.02843 | 0.01449 | -0.01394 | 1/4 |
| code_lru | code | True | 0.0355 | 0.01979 | -0.01572 | 0/4 |
| code_debounce | code | False | 0.03609 | 0.01463 | -0.02145 | 2/2 |
| tool_weather | tool | True | 0.08254 | 0.04184 | -0.0407 | 0/4 |
| tool_event | tool | False | 0.002692 | 0.0009452 | -0.001747 | 0/0 |
| tool_roundtrip | tool | True | 0.02769 | 0.01888 | -0.008804 | 1/1 |
| tool_json_extract | tool | False | 0.07714 | 0.09446 | 0.01732 | 0/0 |
| math_trains | math | True | 0.02154 | 0.01264 | -0.008891 | 2/4 |
| math_quadratic | math | True | 0.03155 | 0.02512 | -0.006428 | 0/3 |
| math_arrangements | math | False | 0.06131 | 0.02606 | -0.03525 | 3/6 |
| ml_zh | multilingual | True | 0.07993 | 0.04763 | -0.0323 | 4/6 |
| ml_es | multilingual | True | 0.1019 | 0.08308 | -0.01883 | 2/5 |
| ml_ja | multilingual | False | 0.3011 | 0.1834 | -0.1177 | 11/13 |
| ml_ar | multilingual | True | 0.147 | 0.0938 | -0.0532 | 3/3 |
| long_ledger | long | True | 0.1076 | 0.04563 | -0.06195 | 1/7 |
| long_registry | long | False | 0.03096 | 0.03224 | 0.001281 | 2/1 |

Prompts worse than base: 2 (by > 0.01: 1, by > 0.05: 0); worst regressions [{'prompt': 'tool_json_extract', 'delta': 0.017316208125194646}, {'prompt': 'long_registry', 'delta': 0.001280965575736745}, {'prompt': 'tool_event', 'delta': -0.001747153556220712}].

## Worst positions

| prompt | index | base KL | candidate KL |
|---|---:|---:|---:|
| ml_es | 29 | 1.064 | 2.814 |
| ml_es | 0 | 0.1005 | 1.821 |
| tool_json_extract | 0 | 2.762 | 4.277 |
| ml_ar | 95 | 0.3914 | 1.891 |
| ml_ar | 78 | 0.1976 | 0.982 |
| ml_ja | 12 | 0.07308 | 0.8571 |
| chat_kyoto | 177 | 1.122 | 1.892 |
| ml_ja | 14 | 0.1709 | 0.9127 |
| long_registry | 72 | 0.2854 | 1.022 |
| math_quadratic | 0 | 0.6887 | 1.405 |

## First-position logits (CPU fp32, exact q4 decode)

Payload `5d97e4d8c5968eabe6177e854871ffbdcc16d7ca38abb866349f812609b98b63`; top-1 vs golden base 17/20, candidate 17/20; candidate = base argmax on 18/20; rows reproduce the array KL to 2.2e-13.

## Scope notes

- Scores are exact-Q4 decode, fp32 CPU forward, KL(BF16 golden || pack) at the 2442 locked eval positions of the 20 locked prompts; the candidate and the base share prompts, golden, config and positions, so every difference is the pack.
- The earlier CPU-vs-Metal agreement (20/20 first-position top-1, 9.91e-9 KL) is a dated reference for the base pack only; it is not BF16 parity and says nothing about this candidate. A candidate Metal comparison needs its own run against the exported first-position rows (q4_logit_rows).
- No throughput, speedup, CI or publication claim follows from this receipt.

## Absolute quality: unproven

- PLAN.md Phase 0 gate: top-1 and KL against llama.cpp UD-Q4_K_XL needs matched full-vocabulary baseline logits; the M4 baseline receipt holds throughput only, and the pinned worker llama.cpp build has no llama-perplexity binary (build/bin: llama-cli, llama-server only)
- PLAN.md Phase 2 gate: greedy decoding matches the reference for 256 tokens on all 20 prompts; no 256-token CPU candidate decode exists (the native 40-layer receipt records 3 sampled first-position top-1 mismatches only)
- PLAN.md Phase 2 gate: KL within the Phase 1 budget; the frontier summary has kl_budget = null (no configured budget)
- PLAN.md Phase 2 gate: the tool-call suite parses; no suite or JSON-validity artifact exists (the four tool_* prompts are scored by KL only)

Reference points (not gates): {"base_macro_search12": 0.06938658775306111, "candidate_macro_search12": 0.040559377814338826, "candidate_over_floor_search12": 0.02822405122441351, "fp32_vs_bf16_noise_floor_macro_search12": 0.012335326589925318, "fraction_of_base_excess_over_floor_recovered_search12": 0.5052861120158595, "note": "floor is the unquantised fp32 forward against the BF16 golden on the 12 search prompts only; no pack can score below it, and it is not a pass/fail line"}

