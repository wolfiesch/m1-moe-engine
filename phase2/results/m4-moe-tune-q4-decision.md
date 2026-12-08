# Q4 MoE tuning decision

Keep the exact half2 nibble decode in the paired-down shader. Both comparisons used the same Apple M4 Pro, two Q4 variants in one process and queue, and the same sixteen independent seeded weight banks. The Q8 router and FP32 dot, accumulation, and routing are unchanged. The tests cover one token with hidden size 2048, routed and shared intermediate sizes 512, 256 experts, and top-8 selection.

| Warm scenario | Scalar GPU p50 | Half2 GPU p50 | Scalar host p50 / p99 | Half2 host p50 / p99 | Scalar → half2 median logical GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| One full invocation and wait per command buffer (96 pairs) | 218.062 µs | 182.979 µs | 359.084 / 555.077 µs | 336.167 / 569.168 µs | 75.591 → 90.086 |
| Forty full invocations and one wait per command buffer (32 pairs), durations divided by 40 | 94.911 µs | 89.151 µs | 100.171 / 103.114 µs | 94.599 / 97.973 µs | 173.672 → 184.894 |

- **Isolated invocation: 175 logical GB/s not reached.** Half2 won 90/96 GPU pairs (44/48 scalar-first and 46/48 half2-first) and all sixteen bank medians. No warm sample from either variant reached 175; half2 peaked at 153.812 logical GB/s. Half2 improved the host median but regressed p99 and max. Both variants changed timing regimes during the run, and the second dispatch won host time in all sixteen first-use pairs. There was no cold-cache comparison.
- **Submission chain: half2 cleared 175 in all 32 measured buffers.** Scalar cleared it in 6/32, with its median below 175. Half2 won GPU span and host wall time in all 32 pairs, including all sixteen in each execution order. The per-invocation columns divide the entire buffer's span or encode/submit/wait wall time by 40, not forty independent latency measurements. The numerator is fixed at 40 × 16,483,456 = 659,338,240 logical packed weight bytes per buffer; it is not measured DRAM traffic.

The chain tests submission cadence only. Its 40 serial MoE calls share scratch behind barriers and write separate ranges of one output buffer; every call reads the same immutable input. It has no intermediate host waits and does not feed one layer output into the next. Proof captures checked every step's expected normalized top-8 routes, zero misses, and finite nonzero output for both variants. Each timed output slice was poisoned before launch and checked bitwise against its bank reference after the one wait. This does not measure real 40-layer decode or whole-model throughput. The chain's result does not erase the isolated invocation's missed target; do not compound gains across these scenarios.

The isolated M4 run also passed independent scalar projection checks plus bitwise native/half2 workspace and output parity on two seeded banks. The selected shader built locally to the same Metal library as its pre-cutover candidate. The parent M5 verification passed both seeded banks, the L00 split/fused/cache-miss and exact K8 checks, and all four integrated packed-oracle layers: relative L2 was 4.94e-7–1.42e-6, with all top-8 sets matching.

| Scenario | Raw log | Controller receipt | Reproducible source patch | Run from reconstructed source |
| --- | --- | --- | --- | --- |
| Isolated | [log](m4-moe-tune-q4.log) | [receipt](m4-moe-tune-q4.json) | [patch](m4-moe-tune-q4-source.patch) | `bash phase2/tests/moe/run.sh tune-q4` |
| Chain | [log](m4-moe-tune-chain.log) | [receipt](m4-moe-tune-chain.json) | [patch](m4-moe-tune-chain-source.patch) | `bash phase2/tests/moe/run.sh chain` |

Apply each patch independently at `8234e56cf3587789b0e1c624f2239e4863b6ae83`; each replay matched the nine source hashes recorded by its controller. [Machine-readable decision](m4-moe-tune-q4-decision.json) includes exact build and artifact hashes, phase/timeout metadata, first-use and warm distributions, and the separate target outcomes.
