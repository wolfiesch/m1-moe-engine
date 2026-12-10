# m1-moe-engine

A mixture-of-experts inference engine for Apple Silicon. It runs Qwen4-35B-A3B, a 35-billion-parameter model whose 4-bit weights (about 34 GiB) are larger than the memory of the Macs it targets, by keeping frequently used experts in memory and streaming the rest from the SSD.

Status: research prototype. The engine builds and runs on Apple Silicon, but there is no packaged installer yet, and running it needs a staged weight pack.

## Targets

| Machine | Engine memory budget | Projected decode, tok/s |
|---|---:|---:|
| M4 Pro, 24 GB | 16 GB | 82.8 |
| M4 Pro, 24 GB, shared | 12 GB | 63.9 |
| M1, 16 GB | 10 GB | 17.6 |
| M1, 8 GB | 4.5 GB | 7.8 |

These are projections from the [Phase 0 replay](phase0/RESULTS.md), built from measured SSD and GPU costs on each machine. They are not end-to-end engine measurements. For reference, llama.cpp on the same 24 GB M4 Pro measured 3.7 tok/s (tg128) with routed experts on the CPU.

Quality is gated against the reference model: top-1 agreement, KL divergence, and valid JSON on a tool-call suite.

## How it works

- **Expert cache:** routed experts live in a memory-budgeted cache; misses are read from the SSD in expert-sized blocks.
- **Speculative decoding:** MTP and DFlash2 drafts are verified by the target model, and the greedy output is checked against plain decoding for exact agreement.
- **Metal kernels:** affine and bit-plane quantized projections, DeltaNet and sparse attention, and batched MoE.

## Layout

| Path | Contents |
|---|---|
| `src/` | Engine: `cache/`, `draft/`, `kernels/`, `runtime/`, `tok/`, `packfmt/` |
| `phase0/` | Hardware probes, the routing replay, and baselines ([results](phase0/RESULTS.md)) |
| `phase1/`, `phase2/` | Correctness tests, fixtures, and measurement results with raw receipts |
| `PLAN.md` | Roadmap and current targets |

## Build

Requires macOS on Apple Silicon with the Xcode command-line tools.

```sh
bash build_unified_p1.sh NEW_OUTPUT_DIRECTORY
```

This builds the `dflash2_run` driver and its Metal library. Running it needs the packed target weights and DFlash2 draft weights.

## License

[Apache License 2.0](LICENSE).
