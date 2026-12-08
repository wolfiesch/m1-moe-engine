# M1 hardware probe (Phase 0)

Host `m1-worker` (Apple M1, 8 GB, macOS 15.7.7), run 2026-12-08T01:21Z via `run_m1.sh` (`m1-exec`/ssh). Load average at start 1.01 / 1.40 / 1.71 (about 1 busy core of baseline daemons, no CI job in the process list). Raw data: `m1-probe.json`; stderr log: `run.log`.

## Summary

| Measurement | Result |
|---|---|
| Expert pread (1,855,979 B), QD1 | p50 810 us, p90 917, p99 1269, 2.23 GB/s |
| QD2 | p50 1380 us, p99 2090, 2.66 GB/s |
| QD4 | p50 2530 us, p99 4127, 2.87 GB/s |
| QD8 | p50 4999 us, p99 6995, 2.92 GB/s |
| QD16 | p50 10128 us, p99 12432, 2.90 GB/s |
| 4 KiB pread QD1 | p50 56.9 us, p99 78.3, 0.069 GB/s |
| 4 KiB pread QD4 | p50 64.4 us, p99 137.9, 0.236 GB/s |
| 4 KiB pread QD8 | p50 73.0 us, p99 133.0, 0.430 GB/s |
| Metal Q4 matvec (377 MB of weights) | 58.9 GB/s effective (variant A; B = 55.3) |
| GPU->CPU sync, MTLSharedEvent (spin) | p50 138 us, p90 179, p99 219 |
| GPU->CPU sync, empty command buffer | p50 11.8 us, p90 16.5, p99 20.9 |
| GPU matvec idle vs 8-thread expert pread | 57.5 vs 56.2 GB/s, slowdown ratio (idle/loaded) 1.02; concurrent pread 2.80 GB/s |

Reading the table: the SSD saturates at about 2.9 GB/s from QD4 up (about 1650 experts/s), and latency then grows linearly with QD (queueing, not parallelism). QD1 reaches 77% of peak, so a single in-flight expert read costs about 0.8 ms. Reading 8 experts in parallel takes about 5 ms, the same as reading them back to back.

## How each number was measured

- **File / cold reads.** 1,499,987,968 B file of random data, written with `F_NOCACHE` and `F_FULLFSYNC`. All timed reads use a fresh fd with `F_NOCACHE`, page-aligned buffers, random 16 KiB-aligned offsets (xorshift64, per-thread seeds). Check: the same 300 offsets read twice at QD1 gave p50 828 us then 806 us (no speedup, so no page cache hits). Control without `F_NOCACHE`: 822 us first pass, 108 us second pass, so the cache effect would be visible if present.
- **pread latency/throughput.** QD threads each loop on blocking `pread`; per-read wall time from `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)`. Each QD ran at least 3 s and at least 400 reads (3.6k to 4.7k expert reads, 50k to 315k 4 KiB reads). GB/s = total bytes / wall time of the QD run. Percentiles are nearest-rank over all reads.
- **Matvec.** Runtime-compiled Metal source (`newLibraryWithSource`). 640 matrices of 2048x512, Q4 with 32-weight blocks (16 B of nibbles + fp16 scale = 4.5 bit/weight, 589,824 B/matrix; three of these = one 1.77 MB expert), 377.5 MB total, so far above the SLC. One simdgroup per row, fp16 x vector, fp32 accumulate, `simd_sum`. Output checked against an fp64 CPU reference on 6 rows (max relative error 1.8e-7). Time = wall clock of `commit` + `waitUntilCompleted` for one dispatch over all matrices; 10 warmups, median of 40. GB/s = weight bytes (nibbles + scales) / time. Two kernel variants (A: 8 B per lane; B: uint4 per lane); A is reported as the headline since it was faster.
- **Sync.** 2000 serial iterations after 200 warmups, wall time from before the command buffer is created. `shared_event` = trivial 1-thread kernel, then `encodeSignalEvent`, `commit`, CPU spins on `signaledValue`. `empty_cb` = empty command buffer `commit` + `waitUntilCompleted`. Extras (in `notes`): blocking `waitUntilSignaledValue` p50 171 us, p99 258 us; trivial-kernel command buffer + `waitUntilCompleted` p50 147 us, p99 223 us.
- **GPU under IO.** 3 alternating rounds of (60 matvec reps alone) and (8 `F_NOCACHE` pread threads of 1.77 MB running continuously, 0.5 s ramp, then 60 matvec reps); reported numbers are medians over the rounds. Per-round idle 55.8/57.5/60.0 GB/s, loaded 55.8/56.2/56.7 GB/s. `slowdown_ratio` = idle / loaded (above 1 means the GPU is slower under IO). The 2% effect is inside the idle round-to-round spread (about 7%), so it is not distinguishable from no slowdown. Concurrent pread throughput (2.62 to 2.94 GB/s) is close to the pread-alone QD8 figure (2.92), so the matvec load costs the SSD little too.

## Caveats

- **Shared CI runner.** Load was low at the start but other daemons (Tailscale, runner agents) were present, and nothing guarantees an idle box for the whole run. Round-to-round variation in the GPU numbers is about 5 to 7%. The SSD numbers were stable within a run (p99/p50 about 1.5x at QD1).
- **8 GB vs 16 GB target.** The SSD of this 8 GB M1 may differ from the 16 GB target machine's. [INFERENCE] Apple SSD speed depends on NAND capacity/channel count, so the target's SSD may be faster or slower; this machine has a 228 GB volume. Do not assume the 2.9 GB/s ceiling transfers. The GPU and memory subsystem (8-core GPU, about 68 GB/s DRAM) are the same on both. The matvec figure is 86% of that peak. The 16 GB machine has more page-cache headroom, which F_NOCACHE deliberately ignores here.
- **Sync latency is a cold-GPU figure.** Each iteration submits one tiny kernel after the GPU had been idle for the CPU-side turnaround, so it includes GPU wake-up and scheduling (about 140 us). The empty command buffer finishes in 12 us because no GPU work is submitted, so it is not representative of the miss path. In a decode loop where the GPU is already busy, the real per-sync cost could be lower. It should be re-measured inside the engine. Use the shared_event or trivial-kernel number (about 140 to 150 us) per miss sync for the model.
- **4 KiB reads at QD1** (57 us) are from a 1.5 GB file; the real Engram table is larger and its rows could land in colder flash regions with slightly higher latency. The 4 KiB reads are 16 KiB-aligned (the probe's offset granularity), so they never straddle a 16 KiB page.
- Reads are of random data at random offsets inside one 1.5 GB file. The engine's reads will come from a much larger file, so FTL locality may differ.
- Matvec timing is wall clock including command-buffer submit/wait (about 100 to 150 us of fixed cost against about 6.4 ms of kernel time), so the number is conservative by about 2%.

## Files

`m1probe.m` (source; build with `clang -O2 -fobjc-arc -framework Metal -framework Foundation`), `run_m1.sh` (build, run, fetch, clean up on m1-worker), `results/`.
Disk on m1-worker, before and after (`results/pre_state.txt`, `results/post_state.txt`): 9.7 GiB free in both; the 1.5 GB temp file and binary were removed (`~/m1moe-probe` deleted).
