# Baked whole-block ANE shared-expert SwiGLU sidecar (M4)

Receipt: `m4-baked-swiglu.json` (schema 1, kind `baked-swiglu-ane-sidecar`); started 2026-12-08T08:12:03.649035+00:00, finished 2026-12-08T08:12:46.798309+00:00.
Host: Apple M4 Pro (Mac16,8), macOS 26.6.2 (25G83); compiler: Apple clang version 21.0.0 (clang-2100.3.34.2).
Executable sha256 `c7b2b4b3442defcca5e0e39172a1adcad4eae4c77e0f9a02865206bcc04025c8`; staged source tarball sha256 `506be2b4101491576fde717d93458e42a49b10915f846327e932ce597ddc3b48`; run id `ec812fcea57a44e2a6825d5f8aff71e3`.
Execution: noninteractive process, one process per case, cases in shuffled order. Cache: fresh executable; OS/ANE compiler/driver caches not purged; steady-state calls after warmup; each case compiles its own function once (compile_ms is that single compile, not a cold-cache claim)

## What was measured

One shared-expert block of layer 0 as ONE fused ANE evaluation with all weights baked as static blobs: gate and up convolutions 2048→512, SiLU(gate)×up, down convolution 512→2048, and (variant `gate`) the scalar sigmoid shared gate (a 2048→1 projection of the same input, sigmoid, broadcast multiply). Variant `nogate` omits the scalar gate. No weight is written per call and no intermediate leaves the ANE.

Fixture `L00-chat_sky-T8` (layer 0), payload sha256 `e034f13f904233e421e07cabc73c854aac797a8c7fbe11e8a87fee5ea11ec700`; config hidden_size=2048, shared_expert_intermediate_size=512, hidden_act=silu. Weights: w = q*scale + bias (fp32); per row, per 64-column group; rounded to fp16 (RNE) before the ANE/CPU reference/Metal baseline. Receipts hold hashes only.
Activations: pref.embeddings rows 0-7 (fp32 decode of the packed embedding rows), each token scaled to unit RMS as a stand-in for the post-norm MoE input (the fixture does not hold the real MoE input); tokens 8..511 are deterministic synthetic variants (real rows channel-rolled and per-element scaled by uniform(0.5,1.5), re-normalised to unit RMS, seeded by token index)

Reference: fp64 CPU (cblas_dgemm + libm exp) from the same fp16 weights and the same fp16 inputs; cross-checked against a naive loop and an independent pure-python evaluation of the first tokens (fields `ref_cblas_vs_naive_loops_max_rel`, `ref_vs_python_golden_max_rel`).

## Limitations carried by this receipt

- fp16 dense Metal baseline (MPS); the production Metal path may use q4 weights and is not measured
- activations derive from embedding rows, not the real MoE input; numerics are fp16-vs-fp64 on the same fp16 values
- single block (L00); no per-layer or end-to-end speedup is claimed; 40 distinct functions were not compiled

## Case summary

| S | mode | status | compile ms | load ms | eval p50 µs | eval min µs | TFLOPS@p50 | rel L2 | max abs err | ref rms | tol. violations | max rel err (floored, info) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | nogate | failed | 95.4 | 25.4 | 164.7 | 157.1 | 9.78 | 5.73e-03 | 0.0434 | 0.2942 | 1 | 7.845 |
| 512 | nogate | pass | 55.3 | 2.5 | 345.9 | 313.9 | 9.31 | 4.11e-03 | 0.0658 | 0.4114 | 0 | 5.610 |
| 256 | gate | pass | 35.0 | 2.3 | 181 | 171.8 | 8.90 | 5.78e-03 | 0.0783 | 0.1557 | 0 | 8.194 |
| 256 | coexist | pass | 37.1 | 7.3 | n/a | n/a | n/a | 5.78e-03 | 0.0783 | 0.1557 | 0 | 8.194 |
| 512 | gate | pass | 55.8 | 3.5 | 410.9 | 384 | 7.84 | 4.91e-03 | 0.1068 | 0.1900 | 0 | 6.935 |

TFLOPS = 2·MACs per evaluation (flops_per_eval) / p50 evaluate wall time. `status` is the numerical verdict from the stated a-priori rule; a `failed` case still carries its timing when the output was finite (flagged: not a validated result).

### Non-passing cases (preserved)

- S=256 `nogate`: **failed** — numerical tolerance exceeded (see numerical; timing was still collected and is not a validated result)

### Numerical rule

pass iff no non-finite output, rel_l2_err <= l2_tol, and every element satisfies |ane - ref| <= atol_frac*rms(ref) + rtol*|ref|. l2_tol=0.01, atol_frac=0.1, rtol=0.02. chosen a priori from bf16 per-op precision of the model path (~5 roundings in the block), not fitted to the observed ANE error; max_rel_err is |err| / max(|ref|, 0.01*rms(ref)) and is informational.

### Error distribution per case

| S | mode | abs err p50 | p99 | p99.9 | max | ref max |y| | ref at max-err elem | ANE at max-err elem | repeat bit-identical |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | nogate | 9.62e-04 | 4.98e-03 | 0.01140 | 0.0434 | 38.743 | 1.422 | 1.466 | true |
| 512 | nogate | 9.62e-04 | 4.99e-03 | 0.01144 | 0.0658 | 118.764 | -70.378 | -70.312 | true |
| 256 | gate | 4.74e-04 | 2.73e-03 | 6.29e-03 | 0.0783 | 25.813 | 25.813 | 25.734 | true |
| 256 | coexist | 4.74e-04 | 2.73e-03 | 6.29e-03 | 0.0783 | 25.813 | 25.813 | 25.734 | true |
| 512 | gate | 4.82e-04 | 2.82e-03 | 6.70e-03 | 0.1068 | 48.081 | -48.081 | -48.188 | true |

### Evaluate time (ANE, one fused eval, wall µs, steady state)

| S | mode | p50 | mean | min | p90 | p99 | max | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | nogate | 164.7 | 166 | 157.1 | 172.6 | 183.9 | 187.6 | 300 |
| 512 | nogate | 345.9 | 343.1 | 313.9 | 355.5 | 374.8 | 387.1 | 300 |
| 256 | gate | 181 | 182.3 | 171.8 | 190.5 | 202.7 | 252.3 | 300 |
| 512 | gate | 410.9 | 412.3 | 384 | 426.4 | 454.8 | 484.3 | 300 |

### ANE function size and identity

| S | mode | weight blob bytes | model dir bytes | IOSurface row bytes | live functions | MIL sha256[:16] |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | nogate | 6,291,456 | 8,392,828 | 512 | 1 | c32e76e3982aa73f |
| 512 | nogate | 6,291,456 | 8,392,828 | 1,024 | 1 | 8a3f12895365ef89 |
| 256 | gate | 6,295,552 | 6,304,924 | 512 | 1 | 155becab28e748df |
| 256 | coexist | 6,295,552 | 6,304,924 | 512 | 1 | 155becab28e748df |
| 512 | gate | 6,295,552 | 6,304,924 | 1,024 | 1 | e75a693ffe2d4c87 |

## Paired same-block Metal-only baseline and real producer/consumer handoff

Device Apple M4 Pro. Metal-only weights: fp16 dense, MPSMatrixMultiplication; production q4 Metal path not measured.
Handoff: IOSurface memory aliased as shared MTLBuffer (no copy); producer/consumer are GPU kernels, command buffers waited before/after the ANE evaluate.
Timing order: 5 rounds x 40 iterations of each of three loops, loop order rotated per round.

All values are p50 over each case's samples (µs). `Metal-only block` = three fp16 matmuls + SwiGLU/gate kernels on the GPU for the same S tokens with the activation already on the GPU; `Metal-only pipeline` = GPU producer kernel → block → GPU consumer kernel in one command buffer; `sidecar total` = producer command buffer (waited) → ANE evaluate → consumer command buffer (waited), i.e. the real two-sided handoff cost through the shared IOSurface. `sync floor` = an empty command-buffer commit+wait round trip.

| S | mode | verdict | Metal block GPU | Metal block wall | Metal pipeline GPU | Metal pipeline wall | producer cb wall | ANE eval wall | consumer cb wall | sidecar total wall | sync floor | ANE eval / Metal block wall | sidecar total / Metal pipeline wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | nogate | failed | 279.7 | 415.8 | 299.3 | 442.1 | 100.6 | 166.3 | 106.5 | 375.3 | 112.5 | 0.40 | 0.85 |
| 512 | nogate | pass | 507.4 | 711.3 | 549.9 | 765.3 | 136.5 | 329.8 | 145.9 | 616.6 | 107.8 | 0.46 | 0.81 |
| 256 | gate | pass | 285.4 | 431.7 | 308.7 | 457.9 | 90.4 | 183.9 | 102.9 | 380.8 | 108.4 | 0.43 | 0.83 |
| 512 | gate | pass | 515.1 | 726.3 | 560.9 | 772.4 | 139.6 | 398.2 | 149 | 689.8 | 110.9 | 0.55 | 0.89 |

The last two columns are ratios of p50s of solo runs of the same block; they are not a per-layer or end-to-end speedup claim.

### Spread of the paired measurements (min / p50 / p90 / p99 / max µs)

| S | mode | series | min | p50 | p90 | p99 | max | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | nogate | metal_only_block_wall_us | 404.1 | 415.8 | 427 | 483.1 | 499.3 | 200 |
| 256 | nogate | metal_only_pipeline_wall_us | 425.6 | 442.1 | 474.1 | 551.8 | 559.8 | 200 |
| 256 | nogate | sidecar_producer_cb_wall_us | 82.3 | 100.6 | 119.5 | 168.2 | 193.8 | 200 |
| 256 | nogate | sidecar_ane_eval_wall_us | 153 | 166.3 | 172.3 | 267.1 | 279.3 | 200 |
| 256 | nogate | sidecar_consumer_cb_wall_us | 95.3 | 106.5 | 126.1 | 133.1 | 183.3 | 200 |
| 256 | nogate | sidecar_total_wall_us | 341 | 375.3 | 412 | 495.5 | 522.3 | 200 |
| 256 | nogate | metal_only_block_gpu_us | 277.2 | 279.7 | 284.8 | 289.4 | 291.6 | 200 |
| 256 | nogate | metal_only_pipeline_gpu_us | 297.1 | 299.3 | 304.5 | 309.6 | 315 | 200 |
| 512 | nogate | metal_only_block_wall_us | 663.6 | 711.3 | 801.1 | 822 | 894.8 | 200 |
| 512 | nogate | metal_only_pipeline_wall_us | 686.1 | 765.3 | 849.7 | 859.5 | 870.2 | 200 |
| 512 | nogate | sidecar_producer_cb_wall_us | 116.9 | 136.5 | 144.5 | 192.2 | 212.5 | 200 |
| 512 | nogate | sidecar_ane_eval_wall_us | 314.1 | 329.8 | 377 | 638.5 | 723.8 | 200 |
| 512 | nogate | sidecar_consumer_cb_wall_us | 124.5 | 145.9 | 153.5 | 182 | 210 | 200 |
| 512 | nogate | sidecar_total_wall_us | 571 | 616.6 | 674.2 | 942.6 | 1074.6 | 200 |
| 512 | nogate | metal_only_block_gpu_us | 505 | 507.4 | 515.5 | 519.7 | 522.4 | 200 |
| 512 | nogate | metal_only_pipeline_gpu_us | 544.3 | 549.9 | 558.6 | 564.2 | 566.8 | 200 |
| 256 | gate | metal_only_block_wall_us | 421.4 | 431.7 | 440.3 | 501.9 | 504 | 200 |
| 256 | gate | metal_only_pipeline_wall_us | 447.1 | 457.9 | 479.1 | 544 | 582.4 | 200 |
| 256 | gate | sidecar_producer_cb_wall_us | 80.8 | 90.4 | 100.1 | 162.9 | 215.5 | 200 |
| 256 | gate | sidecar_ane_eval_wall_us | 174.7 | 183.9 | 301.8 | 420.7 | 428.5 | 200 |
| 256 | gate | sidecar_consumer_cb_wall_us | 95.6 | 102.9 | 109.8 | 180.3 | 233.2 | 200 |
| 256 | gate | sidecar_total_wall_us | 358.4 | 380.8 | 527.6 | 673.5 | 687.1 | 200 |
| 256 | gate | metal_only_block_gpu_us | 283.2 | 285.4 | 289.6 | 294.2 | 296 | 200 |
| 256 | gate | metal_only_pipeline_gpu_us | 304.8 | 308.7 | 313.8 | 316.9 | 319.1 | 200 |
| 512 | gate | metal_only_block_wall_us | 686.7 | 726.3 | 818.8 | 831.4 | 874 | 200 |
| 512 | gate | metal_only_pipeline_wall_us | 709.2 | 772.4 | 845.4 | 881.5 | 1039.1 | 200 |
| 512 | gate | sidecar_producer_cb_wall_us | 122.3 | 139.6 | 144.8 | 178.8 | 218.9 | 200 |
| 512 | gate | sidecar_ane_eval_wall_us | 381 | 398.2 | 405.3 | 488.9 | 505.1 | 200 |
| 512 | gate | sidecar_consumer_cb_wall_us | 131.3 | 149 | 153.5 | 165.1 | 210.6 | 200 |
| 512 | gate | sidecar_total_wall_us | 642.8 | 689.8 | 702.4 | 777.1 | 834.2 | 200 |
| 512 | gate | metal_only_block_gpu_us | 512.5 | 515.1 | 524.9 | 530.4 | 531.7 | 200 |
| 512 | gate | metal_only_pipeline_gpu_us | 555 | 560.9 | 570.1 | 576.4 | 581.3 | 200 |

### Handoff numerics (sidecar pipeline vs Metal-only pipeline vs fp64 reference)

| S | mode | sidecar rel L2 | sidecar max abs | Metal-only rel L2 | Metal-only max abs | sidecar vs Metal-only rms/ref rms | both in tolerance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | nogate | 5.73e-03 | 0.0434 | 4.15e-04 | 0.0132 | 5.74e-03 | 0 |
| 512 | nogate | 4.11e-03 | 0.0658 | 3.59e-04 | 0.0196 | 4.11e-03 | 1 |
| 256 | gate | 5.78e-03 | 0.0783 | 4.63e-04 | 9.70e-03 | 5.81e-03 | 1 |
| 512 | gate | 4.91e-03 | 0.1068 | 4.23e-04 | 0.0182 | 4.97e-03 | 1 |

## Contention windows

GPU load: Metal-only pipeline (producer + MPS block + consumer) in a loop on its own command queue thread. ANE load: ANE evaluate of the same block in a loop on a second thread. Each repetition runs three windows (ANE alone, GPU alone, both concurrently) in the listed order; completed counts are per window of the stated length. No unloaded-vs-loaded claim is made beyond these windows.

| S | mode | rep | order | window ms | ANE alone n | ANE alone p50 µs | GPU alone n | GPU alone p50 µs | ANE conc. n | ANE conc. p50 µs | GPU conc. n | GPU conc. p50 µs | ANE busy overlapped by GPU | GPU busy overlapped by ANE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | nogate | 1 | ane_alone → gpu_alone → concurrent | 1000 | 6,196 | 161.5 | 2,104 | 473 | 6,130 | 163.6 | 2,233 | 444.5 | 1.000 | 0.999 |
| 256 | nogate | 2 | gpu_alone → concurrent → ane_alone | 1000 | 6,131 | 163.7 | 2,149 | 465.6 | 6,054 | 164.8 | 2,229 | 445.8 | 1.000 | 0.999 |
| 256 | nogate | 3 | concurrent → ane_alone → gpu_alone | 1000 | 6,052 | 165.3 | 2,110 | 473.2 | 6,143 | 162.9 | 2,231 | 441.7 | 1.000 | 0.999 |
| 512 | nogate | 1 | ane_alone → gpu_alone → concurrent | 1000 | 3,072 | 321.2 | 1,275 | 763.4 | 2,918 | 344.1 | 1,355 | 735.3 | 1 | 1.000 |
| 512 | nogate | 2 | gpu_alone → concurrent → ane_alone | 1000 | 3,058 | 322 | 1,274 | 771.8 | 2,901 | 344.5 | 1,353 | 736.2 | 1.000 | 1.000 |
| 512 | nogate | 3 | concurrent → ane_alone → gpu_alone | 1000 | 3,073 | 321 | 1,262 | 767.2 | 3,084 | 321 | 1,357 | 722.3 | 1 | 0.999 |
| 256 | gate | 1 | ane_alone → gpu_alone → concurrent | 1000 | 5,601 | 177.2 | 2,044 | 486.2 | 5,583 | 177.3 | 2,138 | 465.6 | 1.000 | 1.000 |
| 256 | gate | 2 | gpu_alone → concurrent → ane_alone | 1000 | 5,343 | 187.8 | 2,031 | 495.3 | 5,311 | 187.7 | 2,070 | 471.1 | 1.000 | 1.000 |
| 256 | gate | 3 | concurrent → ane_alone → gpu_alone | 1000 | 5,334 | 187.2 | 2,026 | 492.4 | 5,397 | 185 | 2,070 | 466.5 | 1 | 0.999 |
| 512 | gate | 1 | ane_alone → gpu_alone → concurrent | 1000 | 2,416 | 412.5 | 1,235 | 786.5 | 2,455 | 409.5 | 1,317 | 757.3 | 1 | 1.000 |
| 512 | gate | 2 | gpu_alone → concurrent → ane_alone | 1000 | 2,522 | 390.1 | 1,246 | 786.1 | 2,351 | 417 | 1,316 | 757.3 | 1 | 1.000 |
| 512 | gate | 3 | concurrent → ane_alone → gpu_alone | 1000 | 2,504 | 391.9 | 1,239 | 784 | 2,447 | 401 | 1,309 | 748.3 | 1.000 | 1.000 |

### Median over repetitions: concurrent versus alone

| S | mode | ANE completed alone | ANE completed concurrent | concurrent/alone | GPU completed alone | GPU completed concurrent | concurrent/alone |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | nogate | 6,131 | 6,130 | 1.00 | 2,110 | 2,231 | 1.06 |
| 512 | nogate | 3,072 | 2,918 | 0.95 | 1,274 | 1,355 | 1.06 |
| 256 | gate | 5,343 | 5,397 | 1.01 | 2,031 | 2,070 | 1.02 |
| 512 | gate | 2,504 | 2,447 | 0.98 | 1,239 | 1,316 | 1.06 |

## Function coexistence (this case only)

S=256: status **pass**. only two coexisting functions were tried; no device limit, size cap or headroom is inferred from this
- second function: compile 51.6 ms, load 4.1 ms, live functions after load 2, weight bytes 6,295,552, model dir bytes 6,304,918, directory removed after use: True
- first function after second loaded vs fp64 reference rel L2 5.78e-03; second function rel L2 5.74e-03
- alternating evaluate wall µs, first function p50 190.8 (min 171.3), second function p50 189.1 (min 172.8), n=200

## Cleanup and host state

- workspace removal verified from a fresh connection: True; disk free after cleanup 69,867,028,480 bytes (before 69,860,605,952).
- stray ANE compiler model directories left in the user temp dir after the run: 0; removed per case: [0, 0, 0, 0, 0].
- per-case model directory removal reported by the adapter: [1, 1, 1, 1, 1].
- host before: load average [3.8896484375, 3.4345703125, 2.99560546875], memory pressure level 1, thermal: Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
Note: No CPU power status has been recorded
- host after: load average [3.31396484375, 3.34619140625, 2.98388671875], memory pressure level 1, thermal: Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
Note: No CPU power status has been recorded
- build: clang -O2 -fobjc-arc -fblocks -Wno-deprecated-declarations -I . swiglu.m ane_baked/swiglu.m -framework Foundation -framework Metal -framework IOSurface -framework Accelerate -framework MetalPerformanceShaders -o probe (executable built in the workspace for this run; build reused: False)

