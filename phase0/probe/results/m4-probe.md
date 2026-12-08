# M4 Pro hardware probe (Phase 0)

Host `m4-mac` (ssh `m4`): Apple M4 Pro, Mac16,8, 24 GiB, macOS 26.6.2 (25G83), 10 P + 4 E cores, **20 GPU cores**, Metal 4. Run 2026-12-08T04:09-04:10Z on AC power by `run_m4.sh` (unchanged measurement code of `m1probe.m` and `cohort.c`, same arguments as the M1 runs). Machine-readable: `m4-probe.json`, `m4-cohorts.json`; raw outputs and receipts in `m4-receipts/`. M1 files are untouched.

## Hardware identity (observed)

| Item | Value | Source |
|---|---|---|
| GPU cores | 20 | `system_profiler SPDisplaysDataType` = IORegistry `AGXAccelerator gpu-core-count` |
| Peak GPU clock | 1578 MHz (`gpu_max_clock_mhz`) | max entry of IORegistry `pmgr` `voltage-states9` (16 entries, 338-1578 MHz, full table in JSON). Peak OPP, not instantaneous. That this table is the GPU's follows the asitop/macmon convention; not cross-checked with `powermetrics` (needs sudo) |
| Metal | families Apple1-9, Common1-3, Metal3, Metal4; unified memory; recommended working set 19,069,665,280 B | `metalfamily.m` (`supportsFamily`) |
| Theoretical FP32 at that clock | 8.08 TFLOPS = 20 cores x 128 lanes x 2 FLOP x 1.578 GHz | arithmetic only; 128 lanes/core is an assumption, not observed. FP16 = FP32 rate is [INFERENCE] |

## Results (m4-probe.json)

| Measurement | Result |
|---|---|
| Expert pread (1,855,979 B), QD1 | p50 520.5 us, p90 594, p99 14,468 (outlier tail), 2.50 GB/s |
| QD2 / QD4 / QD8 / QD16 | p50 758 / 1219 / 2284 / 4478 us; 4.63 / 5.85 / 6.22 / 6.51 GB/s |
| 4 KiB pread QD1 / QD4 / QD8 | p50 79.9 / 84.7 / 84.9 us; 0.048 / 0.184 / 0.360 GB/s |
| Metal Q4 matvec (377.5 MB of weights) | 175.6 GB/s effective (variant B; A = 92.4) |
| GPU->CPU sync, MTLSharedEvent (spin) | p50 75.9 us, p90 85.3, p99 119.0 |
| GPU->CPU sync, empty command buffer | p50 12.5 us, p90 14.8, p99 27.9 |
| GPU matvec idle vs 8-thread expert pread | 178.8 vs 179.5 GB/s, observed idle/loaded ratio 0.996; concurrent pread 6.51 GB/s |

Cohorts (m4-cohorts.json; batch time dispatch to last read, 300 measured cohorts per row after 30 warmups, mean us): expert m=1..8 = 570.8, 916.1, 1242.0, 1989.0, 1812.3, 2098.7, 2600.0, 2825.5; 4 KiB k=1/4/8 = 137.3, 164.6, 170.2; serial 8 reads back to back 4581.7 (p90 4706.3).

## Protocol and receipts

- **Data file.** Real random data, exactly 1,500,000,000 B for each run (probe, then cohort, sequential), written with `F_NOCACHE` + `F_FULLFSYNC`. A 1 s sampler on the host saw `stat` size 1,500,000,000 B for both (`*_sizes.txt`). Probe reads stay in the 16 KiB-aligned first 1,499,987,968 B.
- **Cold/warm.** All timed preads are `F_NOCACHE` on a fresh fd (cold-check: same 300 / 100 offsets twice, pass1 vs pass2 p50 527 vs 539 us probe, 510 vs 514 us cohort; buffered control pass2 is faster, 101 / 95 us, proving cache bypass). Cohorts: 30 warmup cohorts per row discarded. GPU: 10 warmups + 40 reps per matvec variant; sync 2000 iterations after 200 warmups; GPU-under-IO 3 rounds x 60 reps. Probe per-QD reads: at least 3.0 s and 400 reads (4040 to 263,623).
- **Timeouts.** probe: in-host `alarm` 900 s (ran 30 s wall incl. ssh); cohort: `alarm` 300 s plus program-internal 240 s bound (ran 9 s wall). Both exit 0.
- **Identity.** Compiler Apple clang 21.0.0 (clang-2100.3.34.2). Source SHA-256 (verified equal local vs host): `m1probe.m` 3115c22e75ad7d50..., `cohort.c` 7a8dc0b43184e109..., `metalfamily.m` e6e4b72ecc9e51857d.... Binaries: `m1probe` 3c3e9d8e0a20f5d7..., `cohort` ad6bddb5a0e8b4b6... (built with `-DFILE_BYTES=1500000000ull`), `metalfamily` 74a032ca1a1f68ad.... Full hashes in `m4-receipts/build_remote_sha256.txt`.
- **Cleanup.** Unique `mktemp -d ~/m4probe.XXXXXX`, removed by the runner (also on EXIT/error), program unlinked both data files; `m4-receipts/post_state.txt` = `REMOVED`; a later `ls` of `~/m4probe.*` found nothing.
- **Label hygiene.** `m1probe.m`/`cohort.c` now take the JSON host label from `PROBE_HOST` (default: real hostname); `run_m1.sh`/`run_cohort.sh` pin `m1-worker`. `cohort.c` takes `FILE_BYTES` at build time (default 1 GiB as before).
- **Arithmetic.** `finalize` re-derived and asserted 59 checks (`m4-receipts/arithmetic_checks.json`): cohort means/p90 from samples, sample/cohort counts, file sizes, Little's-law consistency of pread GB/s (within 15%), matvec best = max(A,B), matvec bytes = 640 x 589,824 = 377,487,360, slowdown = idle/loaded, percentile ordering.

## Caveats

- **Shared host.** Cache cleanup and other work were active. The last nine `m=4` samples were 16.81–17.74 ms; including them gives a 1.989 ms mean despite a 1.618 ms p90. The receipt establishes the burst, not its cause. All samples are retained.
- **Single run each**, no repeats; round-to-round GPU variation was about 1% (177.5-179.7 GB/s across idle and loaded rounds).
- **Not M1-identical.** Cohort file is 1,500,000,000 B here vs 1,073,741,824 B in `m1-cohorts.json`. The M1 probe file was 1,499,987,968 B (size aligned down); here it is exactly 1.5 GB.
- **Matvec timing.** The better of the two variants was B on M4. Effective throughput includes command-buffer creation, encoding, submission and completion; the raw binary's short timing label omits the first two.
- **Sync timing.** These are serial iterations after warmup. GPU power state was not measured.
- **Source identity.** `local_source_sha256.txt` records the orchestration scripts used for the run. Subsequent changes to path validation and receipt wording did not change the measured binaries.
