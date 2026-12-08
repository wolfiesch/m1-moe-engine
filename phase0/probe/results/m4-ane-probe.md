# Phase 0.5: ANE + Metal on M4 Pro

Apple M4 Pro (Mac16,8), macOS 26.6.2 (25G83). Headless SSH; no checkpoint loaded.

**Gate 1: 0/6 dynamic prefill shape/chunk pairs passed. Keep Phase 2 Metal-first; do not start a general-purpose ANEBackend.**

For each pair require correct output after replacing weights without recompiling, ≥6 useful TFLOPS (8 target), <150 µs measured transport outside ANE evaluation, and <1.15× slowdown for both devices under both GPU workloads. Small-S rows characterize decode and MTP separately.

## Resident projection microbenchmarks

FP16 projections, dimensions input × output. TFLOPS count useful tokens (two operations per multiply-add). Pointwise relative error can be large when the signed reference is close to zero; interpret it alongside the absolute and norm errors in the receipt.

| In × out | S | Weights | Status | Compile ms | Load ms | Eval µs | Useful TFLOPS | Max relative error |
|---|---|---|---|---|---|---|---|---|
| 2048×2048 | 1 | baked | pass | 34.47 | 1.904 | 130.9 | 0.0641 | 1 |
| 2048×2048 | 1 | dynamic | pass | 13.75 | 2.237 | 287.5 | 0.02918 | 1 |
| 2048×2048 | 4 | baked | pass | 29.39 | 1.999 | 128.8 | 0.2605 | 2.849 |
| 2048×2048 | 4 | dynamic | pass | 12.88 | 2.191 | 295.3 | 0.1136 | 2.849 |
| 2048×2048 | 256 | baked | pass | 30.39 | 1.908 | 190.3 | 11.29 | 110.8 |
| 2048×2048 | 256 | dynamic | pass | 25.13 | 2.713 | 346.2 | 6.202 | 110.8 |
| 2048×2048 | 512 | baked | pass | 31.01 | 2.022 | 395.4 | 10.86 | 366.1 |
| 2048×2048 | 512 | dynamic | pass | 21.62 | 2.211 | 611.2 | 7.027 | 366.1 |
| 2048×512 | 1 | baked | pass | 17.42 | 1.916 | 82.29 | 0.02548 | 0.3305 |
| 2048×512 | 1 | dynamic | pass | 13.21 | 2.207 | 131.5 | 0.01595 | 0.08147 |
| 2048×512 | 4 | baked | pass | 15.68 | 2.299 | 86.12 | 0.0974 | 0.2781 |
| 2048×512 | 4 | dynamic | pass | 13.44 | 1.993 | 125.9 | 0.06662 | 0.2781 |
| 2048×512 | 256 | baked | pass | 20.36 | 1.956 | 103.1 | 5.206 | 92.22 |
| 2048×512 | 256 | dynamic | pass | 14.77 | 2.231 | 146.2 | 3.671 | 92.22 |
| 2048×512 | 512 | baked | pass | 13.54 | 1.902 | 148.2 | 7.247 | 81.48 |
| 2048×512 | 512 | dynamic | pass | 15.2 | 2.072 | 205.2 | 5.231 | 81.48 |
| 512×2048 | 1 | baked | failed | n/a | n/a | n/a | n/a | n/a |
| 512×2048 | 1 | dynamic | pass | 12.3 | 1.821 | 109.2 | 0.0192 | 0.1299 |
| 512×2048 | 4 | baked | failed | n/a | n/a | n/a | n/a | n/a |
| 512×2048 | 4 | dynamic | pass | 14.8 | 2.986 | 129.2 | 0.06492 | 3.731 |
| 512×2048 | 256 | baked | pass | 14.39 | 2.056 | 93.38 | 5.75 | 28.97 |
| 512×2048 | 256 | dynamic | pass | 16.16 | 2.117 | 134.1 | 4.003 | 28.97 |
| 512×2048 | 512 | baked | pass | 13.93 | 2.021 | 128.4 | 8.364 | 247.3 |
| 512×2048 | 512 | dynamic | pass | 15.99 | 2.795 | 167.8 | 6.401 | 247.3 |

## Shared-surface handoff

Per-trip transport subtracts the ANE host call from the same trip. The cold total includes encode, submit and completion waits. The armed total starts after both submissions and a 150 µs settle; it ends before final completion waits. It is not the full dispatch cost.

| In × out | S | Weights | Handoff | Cold path | Cold transport µs | Cold end-to-end µs | Armed path | Armed transport µs | Armed end-to-end µs |
|---|---|---|---|---|---|---|---|---|---|
| 2048×2048 | 1 | baked | pass | pass | 226.5 | 356 | pass | 288.2 | 440.2 |
| 2048×2048 | 1 | dynamic | pass | pass | 259.6 | 542.6 | pass | 363.6 | 805 |
| 2048×2048 | 4 | baked | pass | pass | 226.4 | 355.6 | pass | 289.6 | 439.5 |
| 2048×2048 | 4 | dynamic | pass | pass | 257.9 | 542 | pass | 354.3 | 765.9 |
| 2048×2048 | 256 | baked | pass | pass | 408.8 | 637.8 | pass | 308.7 | 562.4 |
| 2048×2048 | 256 | dynamic | pass | pass | 412.7 | 798.9 | pass | 306.8 | 689.4 |
| 2048×2048 | 512 | baked | pass | pass | 442.4 | 855.1 | pass | 320.2 | 758.4 |
| 2048×2048 | 512 | dynamic | pass | pass | 473.4 | 1093 | pass | 332.6 | 1001 |
| 2048×512 | 1 | baked | pass | pass | 208.5 | 290.4 | pass | 232.6 | 313.7 |
| 2048×512 | 1 | dynamic | pass | pass | 208 | 333.8 | pass | 230.8 | 355.9 |
| 2048×512 | 4 | baked | pass | pass | 205.6 | 289.5 | pass | 230.7 | 313 |
| 2048×512 | 4 | dynamic | pass | pass | 206 | 330.3 | pass | 232.5 | 356.6 |
| 2048×512 | 256 | baked | pass | pass | 282.3 | 395.4 | pass | 248.6 | 387.8 |
| 2048×512 | 256 | dynamic | pass | pass | 214.2 | 361.1 | pass | 247.7 | 394.5 |
| 2048×512 | 512 | baked | pass | pass | 338.9 | 489.8 | pass | 250 | 403.2 |
| 2048×512 | 512 | dynamic | pass | pass | 334.7 | 540.6 | pass | 249.8 | 461.5 |
| 512×2048 | 1 | baked | not measured | not measured | n/a | n/a | not measured | n/a | n/a |
| 512×2048 | 1 | dynamic | pass | pass | 200.7 | 314.6 | pass | 230.3 | 378.1 |
| 512×2048 | 4 | baked | not measured | not measured | n/a | n/a | not measured | n/a | n/a |
| 512×2048 | 4 | dynamic | pass | pass | 202.2 | 320.7 | pass | 230.4 | 349.2 |
| 512×2048 | 256 | baked | pass | pass | 332.8 | 436.9 | pass | 248 | 403 |
| 512×2048 | 256 | dynamic | pass | pass | 356.2 | 542.2 | pass | 249.1 | 442.1 |
| 512×2048 | 512 | baked | pass | pass | 251.1 | 384.9 | pass | 256.9 | 476.1 |
| 512×2048 | 512 | dynamic | pass | pass | 280.4 | 459.6 | pass | 256.5 | 430.5 |

Cold means submit and wait for command-buffer completion. Armed means pre-submit and synchronize via a shared event. A failing path has no valid timing; the other path retains its own status.

## Dynamic weight replacement

The resident table holds weights fixed after warmup. These alternating A/B trials rewrite weights before each call on the same compiled model. Swap-inclusive throughput uses useful operations and the median paired write-plus-evaluate interval.

| In × out | S | Swaps | Each output verified | Write µs | Write + eval µs | Swap-inclusive TFLOPS |
|---|---|---|---|---|---|---|
| 2048×2048 | 1 | 60 | True | 310.5 | 602.4 | 0.01392 |
| 2048×2048 | 4 | 60 | True | 322.9 | 607.2 | 0.05526 |
| 2048×2048 | 256 | 60 | True | 407.2 | 835.2 | 2.571 |
| 2048×2048 | 512 | 60 | True | 586.7 | 1584 | 2.711 |
| 2048×512 | 1 | 60 | True | 50.79 | 179 | 0.01172 |
| 2048×512 | 4 | 60 | True | 50.08 | 177.3 | 0.04732 |
| 2048×512 | 256 | 60 | True | 97.08 | 242.5 | 2.214 |
| 2048×512 | 512 | 60 | True | 136.9 | 345.9 | 3.104 |
| 512×2048 | 1 | 60 | True | 49.92 | 162.9 | 0.01288 |
| 512×2048 | 4 | 60 | True | 56.67 | 182.3 | 0.04602 |
| 512×2048 | 256 | 60 | True | 94.29 | 363 | 1.479 |
| 512×2048 | 512 | 60 | True | 104.4 | 343.3 | 3.128 |

## Simultaneous throughput

GPU units: TFLOPS for GEMM; logical GB/s for Q4 matvec. ANE units: useful TFLOPS. Slowdown is the ratio of median solo and concurrent rates; each rate uses the interval from the first counted unit to the last. Overlap uses GPU timestamps and ANE host-call intervals, not ANE hardware occupancy. Logical Q4 traffic is not a DRAM bandwidth measurement.

| In × out | S | Weights | GPU job | Status | GPU idle | GPU concurrent | ANE idle | ANE concurrent | GPU slowdown | ANE slowdown |
|---|---|---|---|---|---|---|---|---|---|---|
| 2048×2048 | 256 | baked | gemm | pass | 6.724 | 6.712 | 10.51 | 11.24 | 1.002 | 0.9348 |
| 2048×2048 | 256 | baked | q4_matvec | pass | 250.9 | 243.5 | 10.97 | 11.17 | 1.03 | 0.9816 |
| 2048×2048 | 256 | dynamic | gemm | pass | 6.733 | 6.701 | 5.557 | 5.914 | 1.005 | 0.9396 |
| 2048×2048 | 256 | dynamic | q4_matvec | pass | 250.9 | 247.2 | 5.594 | 5.682 | 1.015 | 0.9845 |
| 2048×2048 | 512 | baked | gemm | pass | 7.012 | 6.994 | 10.27 | 10.41 | 1.003 | 0.9868 |
| 2048×2048 | 512 | baked | q4_matvec | pass | 252.4 | 251.4 | 10.42 | 10.33 | 1.004 | 1.009 |
| 2048×2048 | 512 | dynamic | gemm | pass | 6.99 | 7.001 | 6.621 | 6.677 | 0.9985 | 0.9916 |
| 2048×2048 | 512 | dynamic | q4_matvec | pass | 252.2 | 251.2 | 6.611 | 6.825 | 1.004 | 0.9685 |
| 2048×512 | 256 | baked | gemm | pass | 6.718 | 6.731 | 3.564 | 4.02 | 0.9981 | 0.8868 |
| 2048×512 | 256 | baked | q4_matvec | pass | 251.1 | 246.6 | 4.554 | 4.285 | 1.018 | 1.063 |
| 2048×512 | 256 | dynamic | gemm | pass | 6.713 | 6.729 | 3.495 | 3.714 | 0.9977 | 0.941 |
| 2048×512 | 256 | dynamic | q4_matvec | pass | 250.8 | 248.2 | 3.621 | 3.743 | 1.011 | 0.9676 |
| 2048×512 | 512 | baked | gemm | pass | 7.003 | 6.979 | 7.183 | 7.409 | 1.003 | 0.9696 |
| 2048×512 | 512 | baked | q4_matvec | pass | 252.2 | 252 | 7.075 | 7.329 | 1.001 | 0.9654 |
| 2048×512 | 512 | dynamic | gemm | pass | 7.003 | 6.999 | 5.177 | 5.273 | 1.001 | 0.9818 |
| 2048×512 | 512 | dynamic | q4_matvec | pass | 252.4 | 251.2 | 5.234 | 5.248 | 1.005 | 0.9973 |
| 512×2048 | 256 | baked | gemm | pass | 6.712 | 6.695 | 3.966 | 4.14 | 1.003 | 0.958 |
| 512×2048 | 256 | baked | q4_matvec | pass | 250.7 | 247.1 | 2.112 | 4.071 | 1.015 | 0.5189 |
| 512×2048 | 256 | dynamic | gemm | pass | 6.711 | 6.721 | 3.764 | 3.972 | 0.9984 | 0.9476 |
| 512×2048 | 256 | dynamic | q4_matvec | pass | 250.3 | 248 | 3.878 | 3.957 | 1.01 | 0.9801 |
| 512×2048 | 512 | baked | gemm | pass | 7.003 | 6.985 | 7.62 | 8.089 | 1.003 | 0.9421 |
| 512×2048 | 512 | baked | q4_matvec | pass | 252 | 250.7 | 7.629 | 7.865 | 1.005 | 0.9699 |
| 512×2048 | 512 | dynamic | gemm | pass | 6.985 | 7.002 | 6.087 | 6.416 | 0.9976 | 0.9488 |
| 512×2048 | 512 | dynamic | q4_matvec | pass | 253 | 250.9 | 6.367 | 6.377 | 1.008 | 0.9984 |

### Cases without a passing result

| In × out | S | Mode | Reason |
|---|---|---|---|
| 512×2048 | 1 | baked | SIGABRT: IOGPUDeviceShmem allocation assertion |
| 512×2048 | 4 | baked | SIGSEGV during metal_handoff; no finer cause recorded |

## Reproduction and scope

[Raw measurements](m4-ane-probe.json), SHA-256 `cc7a4c91cefcc5a39d2bfe95d5f10bb9e193cf760fc4b174ece69d56a182abd6`. Fresh `-O2` executable `b0d456ced3922d651ae6dc3d91c4228d268adc2cf0d4bf53c9016f5d3a5a8db9`. Compiler: Apple clang version 21.0.0 (clang-2100.3.34.2). Source digests, flags, case order, warmups and samples are in the JSON.

For an exact-source repeat use the [recorded metal.m](m4-ane-measured-metal.m.gz) in an isolated checkout. The later working-tree Metal revision differs in its armed synchronization experiment. Run `python3 phase0/ane_probe/run.py` after baseline cleanup, then `python3 phase0/ane_probe/report.py`. Per-case timeout 120 s; controller timeout 3060 s. OS and ANE compiler caches were not purged. Temporary workspace removal verified; 65.1 GiB free after cleanup.

Private API and MIL conventions: [ANE](https://github.com/maderix/ANE/tree/d91c9845c0784dec7753048954fc6d0e8411fe29), [Orion](https://github.com/mechramc/Orion/tree/4dcc1c2a626c9ee1f35576bd0b290d489db17d08), [ane-infer](https://github.com/thebasedcapital/ane-infer/tree/7d93fddf6ef05598cc29a4ec132d1922540b1b9b).

These are isolated projection and handoff measurements. End-to-end prefill, MTP acceptance, K=8 routing quality, SSD throughput and performance relative to Splash require separate model-level runs.
