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

## Local coding session

Use a staged Qwen4 target pack, its matching split sidecar, the DFlash2 draft and its packed group-64 Q4 weights. Set `PACK`, `SPLIT`, `DRAFT`, `Q4DRAFT` and `FIXTURES` to their absolute directories. Under `FIXTURES`, supply the matching `config.json` and `tokenizer/{tiktoken.model,tokenizer_config.json}`. Use Python 3.10+ and a new build directory. From the checkout root in bash or zsh:

```sh
bash phase2/tests/dflash2_decode/build_full.sh build-wolf --worker --packed-affine --fixtures "$FIXTURES"
python3 tools/wolf/wolf.py chat -- ./build-wolf/wolf_worker "$PACK" "$SPLIT" "$DRAFT" "$Q4DRAFT" "$FIXTURES/tokenizer"
```

Enter `/reset` for a new conversation or `/quit` to exit. Keep the full prompt and output within the context limit. Send the complete history on follow-ups. For an exact extension, reuse all committed token IDs. After an edit, reuse the leading system instructions and tools only when their token IDs match exactly. Cancellation clears both forms of reuse.

By default, use **fixed16 routing with prefix checkpoints and selective prefill off**. For eligible chat prompts, keep one checkpoint for at least 64 shared system and tool tokens when the remaining prompt fits in unused prefill memory. With fixed16, use the same precision for each routed expert in the prefix and the edit, switching to dense computation at 16 prefix rows. For direct JSON requests, send `"reuse": true` to reuse state on follow-ups.

**Quality tradeoff:** In held-out checks, cached and fresh fixed16 answers matched, but fixed16 failed the no-regression comparison against legacy routing. Some replies changed format, returned incorrect results or reached the output limit. Use legacy routing when you need the previous behavior.

Append these options after the tokenizer directory in either `chat` or `serve`:

| Goal | Worker options |
|---|---|
| Explicit defaults | `--routing fixed16 --prefix-checkpoint --no-selective-prefill` |
| Previous worker defaults | `--routing legacy --selective-prefill` |
| Legacy routing without either optimization | `--routing legacy --no-prefix-checkpoint --no-selective-prefill` |
| Disable shared-prefix checkpoints only | `--no-prefix-checkpoint` |
| Read upcoming experts during short prefills | `--selective-prefill` |

Use `--routing` to override `M1MOE_STABLE_PREFIX` (`1` for fixed16, `0` for legacy). With checkpoints disabled, you can still reuse an exact continuation. Send `"reuse": false` for a fresh request.

By default, allow 4,096 tokens and budget 6,750 MiB for the split cache and state reserves. This is not a process memory limit. For a smaller session, append `--budget-mib 4096 --context 1024`. If you see `Opening complete split cache: No space left on device`, increase the memory budget to leave room for expert slots after state, draft and resident weights.

For a single-user loopback server, set a private `WOLF_API_KEY` in the server and client environments. Run these commands in separate terminals:

```sh
python3 tools/wolf/wolf.py serve --port 8765 -- ./build-wolf/wolf_worker "$PACK" "$SPLIT" "$DRAFT" "$Q4DRAFT" "$FIXTURES/tokenizer"
python3 tools/wolf/coding_demo.py --port 8765
```

Send bearer-authenticated `POST /v1/chat/completions` requests to `127.0.0.1:8765` with `model: "wolf"`, `messages`, and optionally `tools`, `max_tokens`, `temperature: 0`, `stream` and `stream_options.include_usage`. Expect serialized greedy requests and one retained history per process. Keep this endpoint private. Clients execute tool calls. In the demo, review the two proposed edits, the change in test requirements and `reuse_observed` separately. Only a restricted integer expression in a temporary fixture can be edited.

For an end-to-end check without a separate server, use the default worker features and at least 1,024 tokens of context. Set `GEN20` to the path to `prompt_tokens_gen20.json` with the tokenized `chat_sky` prompt. Compare retained and fresh decoding, edit a shared tool schema, interrupt a generation, stream an answer, run the coding exercise and replay the last of ten chat turns:

```sh
python3 tools/wolf/check_session.py "$GEN20" -- ./build-wolf/wolf_worker "$PACK" "$SPLIT" "$DRAFT" "$Q4DRAFT" "$FIXTURES/tokenizer" --budget-mib 4096 --context 1024
python3 tools/wolf/check_defaults.py -- ./build-wolf/wolf_worker "$PACK" "$SPLIT" "$DRAFT" "$Q4DRAFT" "$FIXTURES/tokenizer"
```

## License

[Apache License 2.0](LICENSE).
