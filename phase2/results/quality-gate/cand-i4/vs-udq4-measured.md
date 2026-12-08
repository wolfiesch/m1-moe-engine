# UD-Q4_K_XL (llama.cpp, CPU) against the BF16 golden

Status **measured**. Prereg `5687ab63b61069bff2ee4bfcbbd3200da08355f84bda858bbf07e3af3290777f`. NONE. The UD-Q4_K_XL numbers are an absolute reference for the pack frontier and carry no pass/fail line. The candidate-vs-base pack gate is `quality_gate.py` and is evaluated independently.

## Basis

- Reference: BF16 golden logits (`golden/final.safetensors`, `{prompt}/logits`, bf16 -> fp32) at the locked eval positions of the 20 locked prompts (2442 positions).
- Candidate: UD-Q4_K_XL GGUF (2 shards, sha256 pinned) run by the pinned llama.cpp CPU backend through the libllama C API: the locked token ids of one prompt are decoded as ONE batch (single ubatch, positions 0..T-1, sequence 0, memory cleared per prompt, no retokenisation, no sampling); logits are requested only at the locked eval positions; fp32 rows are taken as returned. KV cache type and flash-attention mode are the libllama defaults (recorded in the run meta).
- Metric: forward KL(P_golden || Q_gguf) in nats = sum_v P(v) (log P(v) - log Q(v)); both log-softmaxes in float64 over the FULL vocabulary row (no top-k truncation, no token masking, no renormalisation); top-1 = argmax of the GGUF row equals argmax of the golden row (torch argmax of the float64 log-probabilities, as the base-pack arrays use); aggregation = phase1.reference.metrics.aggregate / agreement (macro over prompts primary, pooled, domains, p50/p90/p99/max).

Model identity: GGUF header equals the pinned HF config on 31 mapped fields = True (config sha256 matches golden source: True); weight provenance is not checkable (not recoverable from a GGUF: the file records the Unsloth quantiser and imatrix, not the HF snapshot read. The result is therefore reported as "UD-Q4_K_XL GGUF vs the pinned BF16 golden" and any residual is quantisation plus any upstream weight difference; it is never attributed to quantisation alone).

Tokenizer table equal on all 248320 ids: True (0 mismatches); locked ids injected; retokenisation diagnostic identical on 20/20 prompts.

Padding slots (ids >= 248077, 243 columns, unmasked in the softmax): probability mass golden max 5.556e-05 / mean 5.69e-07, GGUF max 4.664e-05 / mean 5.754e-07.

Coverage: 20/20 prompts, 2442/2442 positions, 0 non-finite rows. Determinism repeat (chat_status): bitwise identical = True, max |dlogit| = 0.

## Absolute (KL(golden || model), nats; top-1 vs golden)

| | UD-Q4_K_XL | routed-Q4 base pack |
|---|---:|---:|
| macro KL | 0.025711 | 0.080049 |
| search-12 macro KL | 0.020065 | 0.069387 |
| held-out-8 macro KL | 0.034179 | 0.096042 |
| pooled KL | 0.026478 | 0.081957 |
| p50 / p90 / p99 / max | 0.0003309 / 0.06071 / 0.3937 / 2.655 | 0.001365 / 0.2441 / 1.032 / 4.65 |
| top-1 macro | 0.96212 | 0.92436 |
| top-1 pooled | 0.96069 | 0.92219 |

| domain | UD-Q4_K_XL KL | base pack KL |
|---|---:|---:|
| chat | 0.04334 | 0.1284 |
| code | 0.009864 | 0.0357 |
| long | 0.02129 | 0.06927 |
| math | 0.007955 | 0.03813 |
| multilingual | 0.05012 | 0.1575 |
| tool | 0.01945 | 0.04752 |

## Per prompt

| prompt | UD KL | base-pack KL | UD top-1 | base top-1 |
|---|---:|---:|---:|---:|
| chat_sky | 0.04143 | 0.122 | 0.9177 | 0.8671 |
| chat_kyoto | 0.08026 | 0.2306 | 0.8889 | 0.7989 |
| chat_status | 0.008332 | 0.03267 | 0.9796 | 0.9592 |
| code_merge | 0.009502 | 0.04277 | 0.9935 | 0.9613 |
| code_sql | 0.008835 | 0.02843 | 0.9876 | 0.9627 |
| code_lru | 0.008028 | 0.0355 | 1 | 0.974 |
| code_debounce | 0.01309 | 0.03609 | 0.9891 | 0.9674 |
| tool_weather | 0.02937 | 0.08254 | 0.9818 | 0.9273 |
| tool_event | 0.002599 | 0.002692 | 1 | 1 |
| tool_roundtrip | 0.01809 | 0.02769 | 0.989 | 0.9834 |
| tool_json_extract | 0.02775 | 0.07714 | 0.98 | 0.96 |
| math_trains | 0.008476 | 0.02154 | 0.976 | 0.9641 |
| math_quadratic | 0.004575 | 0.03155 | 0.9908 | 0.945 |
| math_arrangements | 0.01081 | 0.06131 | 0.9704 | 0.9259 |
| ml_zh | 0.01487 | 0.07993 | 0.971 | 0.8986 |
| ml_es | 0.02569 | 0.1019 | 0.96 | 0.896 |
| ml_ja | 0.1133 | 0.3011 | 0.8361 | 0.7541 |
| ml_ar | 0.04658 | 0.147 | 0.899 | 0.9091 |
| long_ledger | 0.02583 | 0.1076 | 0.9437 | 0.8451 |
| long_registry | 0.01675 | 0.03096 | 0.9882 | 0.9882 |

## Informational: base pack - UD-Q4_K_XL (paired per prompt)

Macro KL delta 0.05434 (CI95 0.03566 .. 0.07668; positive = the pack is farther from BF16). Top-1 macro drop 3.78 pp. the GGUF forward (llama.cpp: quantised activations in dot products, f16 KV cache, its own kernels, imatrix-calibrated mixed quant plan) and the pack forward (fp32 torch on dequantised weights) differ in many ways beyond weight bits; the comparison is a reference point, not an attribution.

## Informational: candidate - UD-Q4_K_XL

Macro KL delta 0.02368 (CI95 0.0145 .. 0.03393); candidate macro KL 0.049391, top-1 0.94289.

## Reduction receipt

Rows reduced 2491; chain digest `cb40788fb245c3bea7b01a4ec84179c918b04a171564f669ffccb84a2b64238a`; final arrays `9a0c70ea08b04cc940ad5741fbdd74199a72800889e991163ac7aa7db8682eca`; per-position records `60133b3d38df687842a139a0775940047dd675cc417b9becaf9533269494db4e`; independent numpy KL check max |diff| 1.389e-13.

