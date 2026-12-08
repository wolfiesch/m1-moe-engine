# Phase 0 results: Qwen4-35B-A3B expert streaming on M4 Pro and M1

Projected decode at K=8, η=0.7, mean read latency where measured (target 12, stretch 20 tok/s). Projections combine routing traces, cache simulation and hardware inputs; no engine exists yet.

| Target | Engine budget | Tokens | Cached experts | Projected tok/s |
|---|---|---|---|---|
| ✅ M4 Pro 24 GB (clean) | 16 GB | self | 7,602 | **82.8** |
| ✅ M4 Pro 24 GB (shared) | 12 GB | self | 5,341 | **63.9** |
| ✅ M1 16 GB | 10 GB | self | 4,211 | **17.6** |
| ❌ M1 8 GB | 4.5 GB | self | 1,103 | **7.8** |

**M4 Pro clean/shared are memory-budget scenarios.** Both use the same M4 Pro component and I/O inputs. Their different projections reflect the cache budget, not a measured VM slowdown, paging effect, or change in GPU/SSD performance.

## Decode projection

| Machine | Tokens | Min weight | Avg K | Cache | Policy | Hit | Belady | Miss layers/tok | Compute ms | I/O ms | of which sync ms | η | I/O model | tok/s | Ideal pre-gate tok/s | Bandwidth-only tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ✅ M4 Pro 24 GB (clean) | self | 0 | 8.00 | 7602 (74%) | lru | 0.992 | 0.997 | 2.2 | 10.5 | 1.5 | 0.2 | 0.7 | m4-probe/mean | **82.8** | 88.2 | 89.1 |
| ✅ M4 Pro 24 GB (clean) | self | 0 | 8.00 | 7602 (74%) | lru | 0.992 | 0.997 | 2.2 | 10.5 | 1.5 | 0.2 | 0.7 | m4-probe/p90 | **82.2** | 87.5 | 89.1 |
| ✅ M4 Pro 24 GB (clean) | self | 0 | 8.00 | 7602 (74%) | lru | 0.992 | 0.997 | 2.2 | 11.5 | 1.5 | 0.2 | 0.643 | m4-probe/mean | **77.0** | 82.0 | 82.3 |
| ✅ M4 Pro 24 GB (clean) | all | 0 | 8.00 | 7602 (74%) | lru | 0.990 | 0.996 | 2.6 | 10.5 | 1.8 | 0.2 | 0.7 | m4-probe/mean | **80.7** | 87.0 | 87.9 |
| ✅ M4 Pro 24 GB (clean) | all | 0 | 8.00 | 7602 (74%) | lru | 0.990 | 0.996 | 2.6 | 10.5 | 1.8 | 0.2 | 0.7 | m4-probe/p90 | **80.2** | 86.3 | 87.9 |
| ✅ M4 Pro 24 GB (clean) | all | 0 | 8.00 | 7602 (74%) | lru | 0.990 | 0.996 | 2.6 | 11.5 | 1.8 | 0.2 | 0.643 | m4-probe/mean | **75.2** | 81.0 | 81.3 |
| ✅ M4 Pro 24 GB (clean) | self | 0.02 | 8.00 | 7602 (74%) | lru | 0.992 | 0.997 | 2.2 | 10.5 | 1.5 | 0.2 | 0.7 | m4-probe/mean | **82.8** | 88.2 | 89.1 |
| ✅ M4 Pro 24 GB (clean) | self | 0.02 | 8.00 | 7602 (74%) | lru | 0.992 | 0.997 | 2.2 | 10.5 | 1.5 | 0.2 | 0.7 | m4-probe/p90 | **82.2** | 87.5 | 89.1 |
| ✅ M4 Pro 24 GB (clean) | self | 0.02 | 8.00 | 7602 (74%) | lru | 0.992 | 0.997 | 2.2 | 11.5 | 1.5 | 0.2 | 0.643 | m4-probe/mean | **77.0** | 82.0 | 82.3 |
| ✅ M4 Pro 24 GB (clean) | all | 0.02 | 8.00 | 7602 (74%) | lru | 0.990 | 0.996 | 2.6 | 10.5 | 1.8 | 0.2 | 0.7 | m4-probe/mean | **80.8** | 87.0 | 87.9 |
| ✅ M4 Pro 24 GB (clean) | all | 0.02 | 8.00 | 7602 (74%) | lru | 0.990 | 0.996 | 2.6 | 10.5 | 1.8 | 0.2 | 0.7 | m4-probe/p90 | **80.2** | 86.3 | 87.9 |
| ✅ M4 Pro 24 GB (clean) | all | 0.02 | 8.00 | 7602 (74%) | lru | 0.990 | 0.996 | 2.6 | 11.5 | 1.8 | 0.2 | 0.643 | m4-probe/mean | **75.2** | 81.0 | 81.3 |
| ✅ M4 Pro 24 GB (clean) | self | 0.05 | 7.96 | 7602 (74%) | lru | 0.992 | 0.997 | 2.1 | 10.5 | 1.4 | 0.2 | 0.7 | m4-probe/mean | **83.1** | 88.4 | 89.3 |
| ✅ M4 Pro 24 GB (clean) | self | 0.05 | 7.96 | 7602 (74%) | lru | 0.992 | 0.997 | 2.1 | 10.5 | 1.5 | 0.2 | 0.7 | m4-probe/p90 | **82.5** | 87.8 | 89.3 |
| ✅ M4 Pro 24 GB (clean) | self | 0.05 | 7.96 | 7602 (74%) | lru | 0.992 | 0.997 | 2.1 | 11.5 | 1.4 | 0.2 | 0.643 | m4-probe/mean | **77.2** | 82.1 | 82.4 |
| ✅ M4 Pro 24 GB (clean) | all | 0.05 | 7.94 | 7602 (74%) | lru | 0.990 | 0.996 | 2.6 | 10.5 | 1.8 | 0.2 | 0.7 | m4-probe/mean | **81.0** | 87.2 | 88.2 |
| ✅ M4 Pro 24 GB (clean) | all | 0.05 | 7.94 | 7602 (74%) | lru | 0.990 | 0.996 | 2.6 | 10.5 | 1.8 | 0.2 | 0.7 | m4-probe/p90 | **80.4** | 86.5 | 88.2 |
| ✅ M4 Pro 24 GB (clean) | all | 0.05 | 7.94 | 7602 (74%) | lru | 0.990 | 0.996 | 2.6 | 11.5 | 1.8 | 0.2 | 0.643 | m4-probe/mean | **75.4** | 81.2 | 81.5 |
| ✅ M4 Pro 24 GB (shared) | self | 0 | 8.00 | 5341 (52%) | lru | 0.972 | 0.989 | 7.1 | 10.5 | 5.0 | 0.5 | 0.7 | m4-probe/mean | **63.9** | 75.5 | 77.0 |
| ✅ M4 Pro 24 GB (shared) | self | 0 | 8.00 | 5341 (52%) | lru | 0.972 | 0.989 | 7.1 | 10.5 | 5.2 | 0.5 | 0.7 | m4-probe/p90 | **63.1** | 74.4 | 77.0 |
| ✅ M4 Pro 24 GB (shared) | self | 0 | 8.00 | 5341 (52%) | lru | 0.972 | 0.989 | 7.1 | 11.5 | 5.0 | 0.5 | 0.643 | m4-probe/mean | **60.4** | 71.4 | 71.8 |
| ✅ M4 Pro 24 GB (shared) | all | 0 | 8.00 | 5341 (52%) | lru | 0.963 | 0.986 | 9.1 | 10.5 | 6.6 | 0.7 | 0.7 | m4-probe/mean | **58.2** | 70.9 | 72.6 |
| ✅ M4 Pro 24 GB (shared) | all | 0 | 8.00 | 5341 (52%) | lru | 0.963 | 0.986 | 9.1 | 10.5 | 6.8 | 0.7 | 0.7 | m4-probe/p90 | **57.4** | 69.7 | 72.6 |
| ✅ M4 Pro 24 GB (shared) | all | 0 | 8.00 | 5341 (52%) | lru | 0.963 | 0.986 | 9.1 | 11.5 | 6.6 | 0.7 | 0.643 | m4-probe/mean | **55.3** | 67.5 | 68.0 |
| ✅ M4 Pro 24 GB (shared) | self | 0.02 | 8.00 | 5341 (52%) | lru | 0.972 | 0.989 | 7.1 | 10.5 | 5.0 | 0.5 | 0.7 | m4-probe/mean | **63.9** | 75.5 | 77.0 |
| ✅ M4 Pro 24 GB (shared) | self | 0.02 | 8.00 | 5341 (52%) | lru | 0.972 | 0.989 | 7.1 | 10.5 | 5.2 | 0.5 | 0.7 | m4-probe/p90 | **63.1** | 74.4 | 77.0 |
| ✅ M4 Pro 24 GB (shared) | self | 0.02 | 8.00 | 5341 (52%) | lru | 0.972 | 0.989 | 7.1 | 11.5 | 5.0 | 0.5 | 0.643 | m4-probe/mean | **60.4** | 71.4 | 71.8 |
| ✅ M4 Pro 24 GB (shared) | all | 0.02 | 8.00 | 5341 (52%) | lru | 0.963 | 0.986 | 9.1 | 10.5 | 6.6 | 0.7 | 0.7 | m4-probe/mean | **58.2** | 70.9 | 72.6 |
| ✅ M4 Pro 24 GB (shared) | all | 0.02 | 8.00 | 5341 (52%) | lru | 0.963 | 0.986 | 9.1 | 10.5 | 6.8 | 0.7 | 0.7 | m4-probe/p90 | **57.4** | 69.7 | 72.6 |
| ✅ M4 Pro 24 GB (shared) | all | 0.02 | 8.00 | 5341 (52%) | lru | 0.963 | 0.986 | 9.1 | 11.5 | 6.6 | 0.7 | 0.643 | m4-probe/mean | **55.3** | 67.5 | 68.0 |
| ✅ M4 Pro 24 GB (shared) | self | 0.05 | 7.96 | 5341 (52%) | lru | 0.972 | 0.989 | 7.0 | 10.5 | 4.9 | 0.5 | 0.7 | m4-probe/mean | **64.3** | 75.8 | 77.4 |
| ✅ M4 Pro 24 GB (shared) | self | 0.05 | 7.96 | 5341 (52%) | lru | 0.972 | 0.989 | 7.0 | 10.5 | 5.1 | 0.5 | 0.7 | m4-probe/p90 | **63.6** | 74.8 | 77.4 |
| ✅ M4 Pro 24 GB (shared) | self | 0.05 | 7.96 | 5341 (52%) | lru | 0.972 | 0.989 | 7.0 | 11.5 | 4.9 | 0.5 | 0.643 | m4-probe/mean | **60.8** | 71.8 | 72.2 |
| ✅ M4 Pro 24 GB (shared) | all | 0.05 | 7.94 | 5341 (52%) | lru | 0.963 | 0.986 | 9.0 | 10.5 | 6.5 | 0.7 | 0.7 | m4-probe/mean | **58.5** | 71.1 | 72.9 |
| ✅ M4 Pro 24 GB (shared) | all | 0.05 | 7.94 | 5341 (52%) | lru | 0.963 | 0.986 | 9.0 | 10.5 | 6.7 | 0.7 | 0.7 | m4-probe/p90 | **57.7** | 70.0 | 72.9 |
| ✅ M4 Pro 24 GB (shared) | all | 0.05 | 7.94 | 5341 (52%) | lru | 0.963 | 0.986 | 9.0 | 11.5 | 6.5 | 0.7 | 0.643 | m4-probe/mean | **55.5** | 67.8 | 68.3 |
| ✅ M1 16 GB | self | 0 | 8.00 | 4211 (41%) | lru | 0.947 | 0.978 | 12.0 | 42.2 | 14.8 | 1.7 | 0.7 | m1-probe/mean | **17.6** | 22.1 | 19.1 |
| ✅ M1 16 GB | self | 0 | 8.00 | 4211 (41%) | lru | 0.947 | 0.978 | 12.0 | 42.2 | 15.9 | 1.7 | 0.7 | m1-probe/p90 | **17.2** | 21.8 | 19.1 |
| ✅ M1 16 GB | self | 0 | 8.00 | 4211 (41%) | lru | 0.947 | 0.978 | 12.0 | 34.2 | 14.8 | 1.7 | 0.863 | m1-probe/mean | **20.4** | 26.4 | 22.5 |
| ✅ M1 16 GB | all | 0 | 8.00 | 4211 (41%) | lru | 0.930 | 0.972 | 15.0 | 42.2 | 19.3 | 2.1 | 0.7 | m1-probe/mean | **16.3** | 21.5 | 18.0 |
| ✅ M1 16 GB | all | 0 | 8.00 | 4211 (41%) | lru | 0.930 | 0.972 | 15.0 | 42.2 | 20.7 | 2.1 | 0.7 | m1-probe/p90 | **15.9** | 21.1 | 18.0 |
| ✅ M1 16 GB | all | 0 | 8.00 | 4211 (41%) | lru | 0.930 | 0.972 | 15.0 | 34.2 | 19.3 | 2.1 | 0.863 | m1-probe/mean | **18.7** | 25.3 | 21.0 |
| ✅ M1 16 GB | self | 0.02 | 8.00 | 4211 (41%) | lru | 0.947 | 0.978 | 12.0 | 42.2 | 14.8 | 1.7 | 0.7 | m1-probe/mean | **17.6** | 22.1 | 19.1 |
| ✅ M1 16 GB | self | 0.02 | 8.00 | 4211 (41%) | lru | 0.947 | 0.978 | 12.0 | 42.2 | 15.9 | 1.7 | 0.7 | m1-probe/p90 | **17.2** | 21.8 | 19.1 |
| ✅ M1 16 GB | self | 0.02 | 8.00 | 4211 (41%) | lru | 0.947 | 0.978 | 12.0 | 34.2 | 14.8 | 1.7 | 0.863 | m1-probe/mean | **20.4** | 26.4 | 22.5 |
| ✅ M1 16 GB | all | 0.02 | 8.00 | 4211 (41%) | lru | 0.930 | 0.972 | 15.0 | 42.2 | 19.3 | 2.1 | 0.7 | m1-probe/mean | **16.3** | 21.5 | 18.0 |
| ✅ M1 16 GB | all | 0.02 | 8.00 | 4211 (41%) | lru | 0.930 | 0.972 | 15.0 | 42.2 | 20.7 | 2.1 | 0.7 | m1-probe/p90 | **15.9** | 21.1 | 18.0 |
| ✅ M1 16 GB | all | 0.02 | 8.00 | 4211 (41%) | lru | 0.930 | 0.972 | 15.0 | 34.2 | 19.3 | 2.1 | 0.863 | m1-probe/mean | **18.7** | 25.3 | 21.0 |
| ✅ M1 16 GB | self | 0.05 | 7.96 | 4211 (41%) | lru | 0.948 | 0.979 | 11.8 | 42.1 | 14.5 | 1.6 | 0.7 | m1-probe/mean | **17.7** | 22.2 | 19.1 |
| ✅ M1 16 GB | self | 0.05 | 7.96 | 4211 (41%) | lru | 0.948 | 0.979 | 11.8 | 42.1 | 15.6 | 1.6 | 0.7 | m1-probe/p90 | **17.3** | 21.9 | 19.1 |
| ✅ M1 16 GB | self | 0.05 | 7.96 | 4211 (41%) | lru | 0.948 | 0.979 | 11.8 | 34.1 | 14.5 | 1.6 | 0.863 | m1-probe/mean | **20.5** | 26.5 | 22.6 |
| ✅ M1 16 GB | all | 0.05 | 7.94 | 4211 (41%) | lru | 0.931 | 0.972 | 14.8 | 42.1 | 19.1 | 2.0 | 0.7 | m1-probe/mean | **16.4** | 21.6 | 18.0 |
| ✅ M1 16 GB | all | 0.05 | 7.94 | 4211 (41%) | lru | 0.931 | 0.972 | 14.8 | 42.1 | 20.5 | 2.0 | 0.7 | m1-probe/p90 | **16.0** | 21.2 | 18.0 |
| ✅ M1 16 GB | all | 0.05 | 7.94 | 4211 (41%) | lru | 0.931 | 0.972 | 14.8 | 34.1 | 19.1 | 2.0 | 0.863 | m1-probe/mean | **18.8** | 25.4 | 21.1 |
| ❌ M1 8 GB | self | 0 | 8.00 | 1103 (11%) | lru | 0.664 | 0.826 | 35.7 | 42.2 | 86.7 | 4.9 | 0.7 | m1-probe/mean | **7.8** | 11.3 | 9.3 |
| ❌ M1 8 GB | self | 0 | 8.00 | 1103 (11%) | lru | 0.664 | 0.826 | 35.7 | 42.2 | 92.9 | 4.9 | 0.7 | m1-probe/p90 | **7.4** | 10.6 | 9.3 |
| ❌ M1 8 GB | self | 0 | 8.00 | 1103 (11%) | lru | 0.664 | 0.826 | 35.7 | 34.2 | 86.7 | 4.9 | 0.863 | m1-probe/mean | **8.3** | 11.6 | 10.1 |
| ❌ M1 8 GB | all | 0 | 8.00 | 1103 (11%) | lru | 0.627 | 0.805 | 36.4 | 42.2 | 95.7 | 5.0 | 0.7 | m1-probe/mean | **7.3** | 10.4 | 8.7 |
| ❌ M1 8 GB | all | 0 | 8.00 | 1103 (11%) | lru | 0.627 | 0.805 | 36.4 | 42.2 | 102.4 | 5.0 | 0.7 | m1-probe/p90 | **6.9** | 9.7 | 8.7 |
| ❌ M1 8 GB | all | 0 | 8.00 | 1103 (11%) | lru | 0.627 | 0.805 | 36.4 | 34.2 | 95.7 | 5.0 | 0.863 | m1-probe/mean | **7.7** | 10.6 | 9.4 |
| ❌ M1 8 GB | self | 0.02 | 8.00 | 1103 (11%) | lru | 0.664 | 0.826 | 35.7 | 42.2 | 86.6 | 4.9 | 0.7 | m1-probe/mean | **7.8** | 11.3 | 9.3 |
| ❌ M1 8 GB | self | 0.02 | 8.00 | 1103 (11%) | lru | 0.664 | 0.826 | 35.7 | 42.2 | 92.9 | 4.9 | 0.7 | m1-probe/p90 | **7.4** | 10.6 | 9.3 |
| ❌ M1 8 GB | self | 0.02 | 8.00 | 1103 (11%) | lru | 0.664 | 0.826 | 35.7 | 34.2 | 86.6 | 4.9 | 0.863 | m1-probe/mean | **8.3** | 11.6 | 10.1 |
| ❌ M1 8 GB | all | 0.02 | 8.00 | 1103 (11%) | lru | 0.627 | 0.805 | 36.4 | 42.2 | 95.6 | 5.0 | 0.7 | m1-probe/mean | **7.3** | 10.4 | 8.7 |
| ❌ M1 8 GB | all | 0.02 | 8.00 | 1103 (11%) | lru | 0.627 | 0.805 | 36.4 | 42.2 | 102.3 | 5.0 | 0.7 | m1-probe/p90 | **6.9** | 9.7 | 8.7 |
| ❌ M1 8 GB | all | 0.02 | 8.00 | 1103 (11%) | lru | 0.627 | 0.805 | 36.4 | 34.2 | 95.6 | 5.0 | 0.863 | m1-probe/mean | **7.7** | 10.6 | 9.4 |
| ❌ M1 8 GB | self | 0.05 | 7.96 | 1103 (11%) | lru | 0.666 | 0.827 | 35.5 | 42.1 | 85.7 | 4.9 | 0.7 | m1-probe/mean | **7.8** | 11.4 | 9.4 |
| ❌ M1 8 GB | self | 0.05 | 7.96 | 1103 (11%) | lru | 0.666 | 0.827 | 35.5 | 42.1 | 91.9 | 4.9 | 0.7 | m1-probe/p90 | **7.5** | 10.7 | 9.4 |
| ❌ M1 8 GB | self | 0.05 | 7.96 | 1103 (11%) | lru | 0.666 | 0.827 | 35.5 | 34.1 | 85.7 | 4.9 | 0.863 | m1-probe/mean | **8.3** | 11.7 | 10.1 |
| ❌ M1 8 GB | all | 0.05 | 7.94 | 1103 (11%) | lru | 0.628 | 0.806 | 36.1 | 42.1 | 94.8 | 5.0 | 0.7 | m1-probe/mean | **7.3** | 10.4 | 8.8 |
| ❌ M1 8 GB | all | 0.05 | 7.94 | 1103 (11%) | lru | 0.628 | 0.806 | 36.1 | 42.1 | 101.4 | 5.0 | 0.7 | m1-probe/p90 | **7.0** | 9.8 | 8.8 |
| ❌ M1 8 GB | all | 0.05 | 7.94 | 1103 (11%) | lru | 0.628 | 0.806 | 36.1 | 34.1 | 94.8 | 5.0 | 0.863 | m1-probe/mean | **7.8** | 10.7 | 9.4 |

- **Tokens:** `self` is text the model generated itself (decode-like); `all` blends every test document, most of which is prompt text.
- **Min weight:** experts whose normalized router weight is below it are skipped (adaptive K); the top expert is always kept.
- **η:** fraction of each hardware profile's unified-memory bandwidth. 0.7 is assumed; the other value, where shown, uses that profile's measured 4-bit matvec as an optimistic reference.
- **Ideal pre-gate:** every miss for layer l+1 is fetched during layer l compute, with no sync stall.
- Mean and p90 are read-cost scenarios; neither is an end-to-end throughput percentile.
- **Bandwidth-only:** the earlier model (misses x bytes / peak SSD rate) for comparison; it ignores queue-depth latency and sync.

## Cache hit rate by policy (min weight 0, test stream)

| Experts cached | Share | lru | lru_per_layer | lfu_decay | static | static_lru_0.5 | static_lru_0.75 | belady |
|---|---|---|---|---|---|---|---|---|
| 512 | 5% | 0.419 | 0.418 | 0.289 | 0.151 | 0.124 | 0.122 | 0.669 |
| 1024 | 10% | 0.611 | 0.605 | 0.429 | 0.251 | 0.518 | 0.317 | 0.795 |
| 1536 | 15% | 0.711 | 0.704 | 0.530 | 0.333 | 0.632 | 0.545 | 0.860 |
| 2048 | 20% | 0.781 | 0.773 | 0.612 | 0.407 | 0.709 | 0.640 | 0.900 |
| 2560 | 25% | 0.834 | 0.824 | 0.679 | 0.472 | 0.770 | 0.709 | 0.927 |
| 3072 | 30% | 0.874 | 0.861 | 0.736 | 0.531 | 0.819 | 0.768 | 0.947 |
| 3584 | 35% | 0.904 | 0.893 | 0.784 | 0.587 | 0.860 | 0.815 | 0.960 |
| 4096 | 40% | 0.927 | 0.918 | 0.825 | 0.640 | 0.893 | 0.855 | 0.971 |
| 5120 | 50% | 0.959 | 0.953 | 0.890 | 0.737 | 0.940 | 0.916 | 0.984 |
| 6144 | 60% | 0.978 | 0.974 | 0.936 | 0.821 | 0.968 | 0.955 | 0.992 |
| 8192 | 80% | 0.995 | 0.994 | 0.987 | 0.945 | 0.994 | 0.993 | 0.998 |

Train 60 docs / 108,479 tokens (ranks experts for the static policies); test 60 docs / 134,798 tokens, replayed as one stream.

## By-domain cache miss distributions

### 8192 cached experts (lru)

Closest simulated capacity for: M4 Pro 24 GB (clean).

| Domain | Hit | P(0 misses) | P(1 misses) | P(2 misses) | P(3 misses) | P(4 misses) | P(5 misses) | P(6 misses) | P(7 misses) | P(8 misses) |
|---|---|---|---|---|---|---|---|---|---|---|
| chat | 0.997 | 0.976 | 0.022 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| code | 0.993 | 0.950 | 0.046 | 0.003 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| long | 0.999 | 0.993 | 0.007 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| multi | 0.995 | 0.966 | 0.030 | 0.003 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| self | 0.996 | 0.969 | 0.028 | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| tools | 0.995 | 0.962 | 0.035 | 0.003 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| **all** | 0.995 | 0.967 | 0.030 | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

### 5120 cached experts (lru)

Closest simulated capacity for: M4 Pro 24 GB (shared).

| Domain | Hit | P(0 misses) | P(1 misses) | P(2 misses) | P(3 misses) | P(4 misses) | P(5 misses) | P(6 misses) | P(7 misses) | P(8 misses) |
|---|---|---|---|---|---|---|---|---|---|---|
| chat | 0.970 | 0.806 | 0.157 | 0.028 | 0.006 | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 |
| code | 0.929 | 0.595 | 0.283 | 0.090 | 0.024 | 0.006 | 0.001 | 0.000 | 0.000 | 0.000 |
| long | 0.973 | 0.820 | 0.152 | 0.023 | 0.004 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| multi | 0.977 | 0.854 | 0.118 | 0.021 | 0.005 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| self | 0.969 | 0.805 | 0.154 | 0.030 | 0.007 | 0.002 | 0.001 | 0.000 | 0.000 | 0.000 |
| tools | 0.949 | 0.689 | 0.235 | 0.058 | 0.014 | 0.003 | 0.001 | 0.000 | 0.000 | 0.000 |
| **all** | 0.959 | 0.751 | 0.189 | 0.045 | 0.011 | 0.003 | 0.001 | 0.000 | 0.000 | 0.000 |

### 4096 cached experts (lru)

Closest simulated capacity for: M1 16 GB.

| Domain | Hit | P(0 misses) | P(1 misses) | P(2 misses) | P(3 misses) | P(4 misses) | P(5 misses) | P(6 misses) | P(7 misses) | P(8 misses) |
|---|---|---|---|---|---|---|---|---|---|---|
| chat | 0.942 | 0.665 | 0.243 | 0.066 | 0.018 | 0.005 | 0.002 | 0.001 | 0.000 | 0.000 |
| code | 0.879 | 0.417 | 0.330 | 0.162 | 0.062 | 0.021 | 0.006 | 0.002 | 0.000 | 0.000 |
| long | 0.942 | 0.654 | 0.256 | 0.067 | 0.017 | 0.004 | 0.001 | 0.000 | 0.000 | 0.000 |
| multi | 0.963 | 0.777 | 0.171 | 0.038 | 0.010 | 0.003 | 0.001 | 0.000 | 0.000 | 0.000 |
| self | 0.944 | 0.686 | 0.223 | 0.063 | 0.019 | 0.006 | 0.002 | 0.001 | 0.000 | 0.000 |
| tools | 0.908 | 0.515 | 0.310 | 0.120 | 0.039 | 0.012 | 0.004 | 0.001 | 0.000 | 0.000 |
| **all** | 0.927 | 0.610 | 0.257 | 0.090 | 0.030 | 0.009 | 0.003 | 0.001 | 0.000 | 0.000 |

### 1024 cached experts (lru)

Closest simulated capacity for: M1 8 GB.

| Domain | Hit | P(0 misses) | P(1 misses) | P(2 misses) | P(3 misses) | P(4 misses) | P(5 misses) | P(6 misses) | P(7 misses) | P(8 misses) |
|---|---|---|---|---|---|---|---|---|---|---|
| chat | 0.632 | 0.075 | 0.168 | 0.210 | 0.195 | 0.149 | 0.101 | 0.061 | 0.031 | 0.011 |
| code | 0.479 | 0.019 | 0.065 | 0.123 | 0.169 | 0.188 | 0.175 | 0.137 | 0.086 | 0.038 |
| long | 0.618 | 0.062 | 0.152 | 0.205 | 0.202 | 0.164 | 0.112 | 0.064 | 0.030 | 0.010 |
| multi | 0.775 | 0.192 | 0.298 | 0.242 | 0.143 | 0.070 | 0.032 | 0.015 | 0.006 | 0.002 |
| self | 0.648 | 0.093 | 0.189 | 0.212 | 0.181 | 0.133 | 0.089 | 0.055 | 0.032 | 0.016 |
| tools | 0.544 | 0.031 | 0.097 | 0.165 | 0.196 | 0.188 | 0.151 | 0.099 | 0.054 | 0.020 |
| **all** | 0.611 | 0.079 | 0.160 | 0.189 | 0.178 | 0.148 | 0.112 | 0.075 | 0.043 | 0.018 |

P(m misses) is the share of (token, layer) steps with exactly m expert misses; every m ≥ 1 pays a GPU sync.

## Routing structure

| Min weight | Avg experts kept per layer |
|---|---|
| 0 | 8.00 |
| 0.02 | 8.00 |
| 0.05 | 7.94 |

- Weight mass by rank (top-8, normalized): 0.214, 0.155, 0.130, 0.115, 0.105, 0.099, 0.093, 0.090
- Share of a token's experts also used by the previous token in the same layer: 0.380

## Pre-gating (layer l router input → layer l+1 experts)

| Predictor | Recall |
|---|---|
| Same layer, top 8 (trace self-check) | 0.9998 |
| Next layer, top 8 | 0.499 |
| Next layer, top 16 | 0.663 |
| Next layer, top 8, hc_ffn_norm rescaled | 0.500 |
| Next layer, top 16, hc_ffn_norm rescaled | 0.663 |

30,951 tokens from 10 documents with captured router inputs.

## Prefill (chunk-size sweep, bulk reads at modeled SSD rate)

Pinned counts are independent simulation inputs, not a claim that each count fits every target budget. Compute and bulk-read rates are hardware-specific, not budget-specific.

| Hardware | I/O model | Chunk | Pinned | Experts/chunk | Loads/token | I/O ms/token | Compute ms/token | tok/s |
|---|---|---|---|---|---|---|---|---|
| Apple M4 Pro | m4-probe/mean | 16 | 0 | 1984 | 124.40 | 33.82 | 1.65 | 28 |
| Apple M4 Pro | m4-probe/mean | 16 | 1500 | 1984 | 93.83 | 25.51 | 1.65 | 37 |
| Apple M4 Pro | m4-probe/mean | 16 | 3600 | 1984 | 57.97 | 15.76 | 1.65 | 57 |
| Apple M4 Pro | m4-probe/mean | 64 | 0 | 3842 | 60.85 | 16.54 | 1.65 | 55 |
| Apple M4 Pro | m4-probe/mean | 64 | 1500 | 3842 | 48.00 | 13.05 | 1.65 | 68 |
| Apple M4 Pro | m4-probe/mean | 64 | 3600 | 3842 | 30.85 | 8.39 | 1.65 | 100 |
| Apple M4 Pro | m4-probe/mean | 256 | 0 | 5846 | 24.25 | 6.59 | 1.65 | 121 |
| Apple M4 Pro | m4-probe/mean | 256 | 1500 | 5846 | 19.67 | 5.35 | 1.65 | 143 |
| Apple M4 Pro | m4-probe/mean | 256 | 3600 | 5846 | 13.34 | 3.63 | 1.65 | 190 |
| Apple M4 Pro | m4-probe/mean | 1024 | 0 | 7196 | 8.86 | 2.41 | 1.65 | 247 |
| Apple M4 Pro | m4-probe/mean | 1024 | 1500 | 7196 | 7.30 | 1.98 | 1.65 | 275 |
| Apple M4 Pro | m4-probe/mean | 1024 | 3600 | 7196 | 5.14 | 1.40 | 1.65 | 329 |
| Apple M4 Pro | m4-probe/mean | 2048 | 0 | 7584 | 5.57 | 1.51 | 1.65 | 316 |
| Apple M4 Pro | m4-probe/mean | 2048 | 1500 | 7584 | 4.61 | 1.25 | 1.65 | 345 |
| Apple M4 Pro | m4-probe/mean | 2048 | 3600 | 7584 | 3.29 | 0.89 | 1.65 | 394 |
| Apple M1 | m1-probe/mean | 16 | 0 | 1984 | 124.40 | 75.47 | 5.11 | 12 |
| Apple M1 | m1-probe/mean | 16 | 1500 | 1984 | 93.83 | 56.93 | 5.11 | 16 |
| Apple M1 | m1-probe/mean | 16 | 3600 | 1984 | 57.97 | 35.17 | 5.11 | 25 |
| Apple M1 | m1-probe/mean | 64 | 0 | 3842 | 60.85 | 36.92 | 5.11 | 24 |
| Apple M1 | m1-probe/mean | 64 | 1500 | 3842 | 48.00 | 29.12 | 5.11 | 29 |
| Apple M1 | m1-probe/mean | 64 | 3600 | 3842 | 30.85 | 18.72 | 5.11 | 42 |
| Apple M1 | m1-probe/mean | 256 | 0 | 5846 | 24.25 | 14.71 | 5.11 | 50 |
| Apple M1 | m1-probe/mean | 256 | 1500 | 5846 | 19.67 | 11.93 | 5.11 | 59 |
| Apple M1 | m1-probe/mean | 256 | 3600 | 5846 | 13.34 | 8.09 | 5.11 | 76 |
| Apple M1 | m1-probe/mean | 1024 | 0 | 7196 | 8.86 | 5.38 | 5.11 | 95 |
| Apple M1 | m1-probe/mean | 1024 | 1500 | 7196 | 7.30 | 4.43 | 5.11 | 105 |
| Apple M1 | m1-probe/mean | 1024 | 3600 | 7196 | 5.14 | 3.12 | 5.11 | 121 |
| Apple M1 | m1-probe/mean | 2048 | 0 | 7584 | 5.57 | 3.38 | 5.11 | 118 |
| Apple M1 | m1-probe/mean | 2048 | 1500 | 7584 | 4.61 | 2.80 | 5.11 | 126 |
| Apple M1 | m1-probe/mean | 2048 | 3600 | 7584 | 3.29 | 1.99 | 5.11 | 141 |

## Model bytes (UD-Q4_K_XL GGUF)

| Class | Params | GGUF bytes | Tensors |
|---|---|---|---|
| routed_experts | 32.212B | 21.39 GB | 120 |
| engram_table | 20.480B | 11.52 GB | 1 |
| mixer_and_norms | 1.297B | 1.39 GB | 310 |
| mtp | 0.859B | 0.59 GB | 30 |
| lm_head | 0.509B | 0.42 GB | 1 |
| embedding | 0.509B | 0.29 GB | 1 |
| hyper_connections | 0.339B | 0.36 GB | 240 |
| shared_expert | 0.126B | 0.13 GB | 160 |
| engram_fusion | 0.021B | 0.04 GB | 6 |
| router | 0.021B | 0.08 GB | 40 |
| other | 0.004B | 0.00 GB | 3 |

Engine assumptions: expert 1.77 MB at 4.5 bits, resident set 1.45 GB at 5 bits, 0.8 GB KV/state at 32K context, and 0.3 GB scratch. The remainder of the engine budget is available for the expert cache. 16 Engram rows are gathered per token (once, first use at layer 1).

## Hardware measurements and assumptions

### Apple M4 Pro

- Unified-memory bandwidth ceiling: **273 GB/s** ([Apple specification](https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/)).
- Modeled GPU peak: **8.08 TFLOPS** (Apple9 SIMD FP16); prefill assumes 50% of peak.
  20 observed GPU cores × 128 lanes/core × 2 FLOPs/FMA × 1.578 GHz ÷ 1000 ([Apple9 SIMD arithmetic](https://stonesjtu.github.io/2026/09/09/apple-gpu-evolution/#gpu-evolution)); clock: host GPU OPP table maximum (not a runtime clock measurement). This is not a measured GEMM rate.
- Assumed decode memory efficiency (η): 0.6, 0.7.
- Component probe: 24 GB RAM, macOS 26.6.2, 2026-12-08T04:09:29Z.
- Component probe starting load averages: 5.22, 4.1, 3.56.
- Metal 4-bit matvec: 175.6 GB/s (probe η = 0.643).
- GPU→CPU sync (MTLSharedEvent): p50 76 µs, p99 119 µs.
- Matvec under 8 concurrent expert reads: 179.5 vs 178.8 GB/s idle (ratio 0.996); reads sustained 6.51 GB/s.
- Bulk SSD assumption: highest observed expert pread throughput, 6.51 GB/s.

| pread F_NOCACHE, QD | Reads | Mean µs | p50 µs | p90 µs | p99 µs | GB/s |
|---|---|---|---|---|---|---|
| expert 1 | 4040 | 743 | 520 | 594 | 14468 | 2.499 |
| expert 2 | 7489 | 802 | 758 | 1057 | 2006 | 4.630 |
| expert 4 | 9452 | 1270 | 1219 | 1586 | 2985 | 5.847 |
| expert 8 | 10054 | 2388 | 2284 | 2984 | 6194 | 6.217 |
| expert 16 | 10531 | 4561 | 4478 | 5798 | 7008 | 6.508 |
| 4 KiB 1 | 34970 | 86 | 80 | 89 | 130 | 0.048 |
| 4 KiB 4 | 134835 | 89 | 85 | 101 | 137 | 0.184 |
| 4 KiB 8 | 263623 | 91 | 85 | 98 | 142 | 0.360 |

Miss timing uses dispatch through last completed read from fixed cohorts. The 1,855,979-byte expert timings are scaled by modeled expert size; the streaming probe supplies bulk throughput.
Cohort run: 2026-12-08T04:10:01Z to 2026-12-08T04:10:09Z.
Each queue depth used 300 measured cohorts after 30 warmups.

| Fixed-cohort read, QD | Mean µs | p90 µs |
|---|---|---|
| expert 1 | 571 | 592 |
| expert 2 | 916 | 967 |
| expert 3 | 1242 | 1287 |
| expert 4 | 1989 | 1618 |
| expert 5 | 1812 | 1890 |
| expert 6 | 2099 | 2192 |
| expert 7 | 2600 | 2855 |
| expert 8 | 2826 | 2836 |
| 4 KiB 1 | 137 | 137 |
| 4 KiB 4 | 165 | 165 |
| 4 KiB 8 | 170 | 188 |

### Apple M1

- Unified-memory bandwidth ceiling: **68.25 GB/s** (LPDDR4X-4266, 128-bit).
- Modeled GPU peak: **2.60 TFLOPS** (FP16/FP32); prefill assumes 50% of peak.
  Legacy 8-core nominal assumption, not a measured GEMM rate.
- Assumed decode memory efficiency (η): 0.6, 0.7.
- Component probe: 8 GB RAM, macOS 15.7.7, 2026-12-08T01:21:28Z.
- Component probe starting load averages: 1.01, 1.4, 1.71.
- Metal 4-bit matvec: 58.9 GB/s (probe η = 0.863).
- GPU→CPU sync (MTLSharedEvent): p50 138 µs, p99 219 µs.
- Matvec under 8 concurrent expert reads: 56.2 vs 57.5 GB/s idle (ratio 1.022); reads sustained 2.80 GB/s.
- Bulk SSD assumption: highest observed expert pread throughput, 2.92 GB/s.

| pread F_NOCACHE, QD | Reads | Mean µs | p50 µs | p90 µs | p99 µs | GB/s |
|---|---|---|---|---|---|---|
| expert 1 | 3598 | 834 | 810 | 917 | 1269 | 2.226 |
| expert 2 | 4294 | 1398 | 1380 | 1536 | 2090 | 2.655 |
| expert 4 | 4639 | 2588 | 2530 | 3231 | 4127 | 2.869 |
| expert 8 | 4719 | 5089 | 4999 | 5835 | 6995 | 2.917 |
| expert 16 | 4698 | 10226 | 10128 | 11100 | 12432 | 2.902 |
| 4 KiB 1 | 50701 | 59 | 57 | 64 | 78 | 0.069 |
| 4 KiB 4 | 173108 | 69 | 64 | 86 | 138 | 0.236 |
| 4 KiB 8 | 314892 | 76 | 73 | 98 | 133 | 0.430 |

Miss timing uses dispatch through last completed read from fixed cohorts. The 1,855,979-byte expert timings are scaled by modeled expert size; the streaming probe supplies bulk throughput.
Cohort run: 2026-12-08T03:36:31Z to 2026-12-08T03:36:44Z.
Each queue depth used 300 measured cohorts after 30 warmups.

| Fixed-cohort read, QD | Mean µs | p90 µs |
|---|---|---|
| expert 1 | 823 | 880 |
| expert 2 | 1589 | 1777 |
| expert 3 | 2420 | 2616 |
| expert 4 | 3214 | 3441 |
| expert 5 | 3976 | 4236 |
| expert 6 | 4706 | 5002 |
| expert 7 | 5445 | 5737 |
| expert 8 | 6096 | 6366 |
| 4 KiB 1 | 72 | 76 |
| 4 KiB 4 | 104 | 127 |
| 4 KiB 8 | 130 | 161 |

## M4 Pro runtime baselines

M4 baseline (Apple M4 Pro, 24 GB, macOS 26.6.2): llama.cpp `aa16847d` (clean tree, Release, Metal, Accelerate/BLAS), Metal working set 17.8 GiB. Built in the fresh work dir (no skip-build path; ccache hits unrecorded); only llama-bench and llama-completion are hashed, not the dylibs they load.
Scope: a descriptive record of the completed R1 and R0 llama-bench runs on one 24 GB host, run back to back (R1_experts_cpu_mmap -> C1_greedy_sanity -> R3_partial_gpu_experts -> R0_cpu_only_mmap) under different host swap states with default warmup and no cache purge; not an isolated CPU-vs-Metal speedup, not a cold-cache result, not a full-GPU result (R2 not attempted), and not a whole-model RAM requirement.
Model: Qwen4-35B-A3B UD-Q4_K_XL GGUF, 36,239,364,384 B (33.75 GiB, 2 shards); sha256 matches the digests pinned in the run config and the pc-worker copies (HF LFS provenance is not attested by these receipts). Header: GGUF v3, `qwen4exp`, 256 experts, expert_used_count 8 (native model metadata, not a route trace). llama-bench reports 36,228,357,632 B of tensors and 56,376,690,560 parameters; its type label `Q4_K - Medium` is llama.cpp's generic name, the verified variant is UD-Q4_K_XL.
Guard policies (versioned per receipt; the pressure rule was relaxed after the first R1 attempt): v1 = level >= 2 for 5 consecutive samples, baseline level < 2 only; applied to 8 receipts (models_rsync, src_rsync, cmake_configure, cmake_build, mlx_qwen4_exp_probe, models_rsync_shard2_par, models_sha256, attempt1_bench_R1_experts_cpu_mmap); v2 = level >= 2 for 120 consecutive samples and swap >= 256 MiB over the receipt's own baseline, baseline level < 2 only; applied to 4 receipts (bench_R1_experts_cpu_mmap, completion_C1_greedy_sanity, bench_R3_partial_gpu_experts, bench_R0_cpu_only_mmap). Both versions also abort at level >= 4 twice in a row, swap growth > 1024 MiB, swap used > 8192 MiB, free disk < 8 GiB, or a timeout (3000 s per bench case).
Earlier attempt (attempt1) of R1_experts_cpu_mmap was stopped by guard v1 after 20 s: memory pressure level >= warn (2) for 5 consecutive samples (baseline level 1) (swap unchanged at 5469.9 MiB, max pressure level 2); the policy was then relaxed and the suite re-run, so earlier receipts used the stricter rule.
R1_experts_cpu_mmap (`-ngl 99 -ot exps=CPU --repack 0`): pp512 16.3 ± 0.1, pp2048 17.7 ± 0.2, tg128 3.7 ± 0.1 t/s (mean ± SD of 3 timed samples; tg128 is a separate generation-only test, not decode after prefill). Process: `time -l` max RSS 6573 MiB, sampled process-group peak 6421 MiB. Host (whole-machine vm_stat deltas over the 709 s run, other workloads included): page-ins 268.39 GiB, swap-outs 0 pages.
C1_greedy_sanity: single greedy sanity run (n=1, R1 placement, -n 64; not a fourth benchmark repetition and not a quality result): prompt eval 2.43 t/s over 15 tokens, decode 3.14 t/s over 63 runs (load 15.3 s, total 26.2 s); output sane: `Explain in two sentences what a mixture-of-experts language model is.  A mixture-of-experts (MoE) language model is an architecture that use`
R3_partial_gpu_experts (`-ngl 99 -ncmoe 36`): no complete series - stopped by the guard after 134 s (memory pressure level >= warn (2) for 120 consecutive samples with swap +774 MiB (baseline level 1, swap 5470 MiB)). The raw .out is an unfinished JSON array holding one pp512 row (3 samples 17.84/17.38/17.38 t/s) and no pp2048 or tg128; it is not a result and is not comparable with the completed series. Placement estimate: 5 expert layers (36-40, 2.71 GiB) from the GGUF file layout; C1's loader log ignores every blk.40 tensor, so likely 4 layers (36-39, 2.2 GiB) [INFERENCE]; the R3 log has no offload lines, so actual GPU expert residency is not established.
R2_full_gpu: not attempted - suite stopped: guard tripped in R3_partial_gpu_experts: memory pressure level >= warn (2) for 120 consecutive samples with swap +774 MiB (baseline level 1, swap 5470 MiB). Arithmetic only (the gate was not evaluated): ~36,086 MiB needed (tensors 34,550 MiB + 1,536 MiB headroom) vs 18,186 MiB Metal total, so it would not have fit.
R0_cpu_only_mmap (`-ngl 0 --repack 0`): pp512 14.2 ± 0.2, pp2048 14.7 ± 0.2, tg128 4.9 ± 0.4 t/s (mean ± SD of 3 timed samples; tg128 is a separate generation-only test, not decode after prefill). Process: `time -l` max RSS 7862 MiB, sampled process-group peak 7853 MiB. Host (whole-machine vm_stat deltas over the 799 s run, other workloads included): page-ins 297.77 GiB, swap-outs 0 pages.
Placement notes: R1 `-ot exps=CPU --repack 0` keeps routed-expert tensors in CPU buffers (mmap'd) but the receipts do not prove nothing was copied to anonymous memory; R0 `-ngl 0` still initialises the Metal backend, which is not offload evidence; llama-bench warmup was left at its default (not recorded), so the first timed sample is not cold.
MLX/oMLX: unavailable - mlx-lm 0.31.3 and PyPI latest 0.32.2 reject `qwen4_moe`; GitHub main has a `qwen4_exp` module but loader dispatch by the HF `qwen4_moe` model_type still fails (and a ~29.09 GiB 4-bit quant exceeds the 17.8 GiB Metal working set); oMLX not installed.
Host memory pressure (whole-host, 1 s samples): kernel level max 2 (baseline 1). Swap used 5493.9 MiB in the pre-slice snapshot, 5469.9 MiB at the start of R1/C1/R3; peak 6259.9 MiB in bench_R3_partial_gpu_experts = +766 MiB vs the pre-slice snapshot and +790 MiB vs that receipt's own start; the R3 guard tripped at +774 MiB over its start; R0 started at 6243.9 MiB (R3's end state) and peaked there; min free disk 31.1 GiB. Guard trips: 2 (attempt1_bench_R1_experts_cpu_mmap [v1]: memory pressure level >= warn (2) for 5 consecutive samples (baseline level 1); bench_R3_partial_gpu_experts [v2]: memory pressure level >= warn (2) for 120 consecutive samples with swap +774 MiB (baseline level 1, swap 5470 MiB)). Page cache not purged (no sudo).
Counter scope: `process_*` fields are the benchmarked process (`time -l` max RSS; sampled process-group peak RSS) and are not a unified-memory footprint; `host_*` fields (swap, pressure level, free disk, vm_stat page-in/out deltas) are whole-machine counters that include other workloads - host page-ins are not model bytes read from SSD, and zero swap-out pages does not show swap was unused (R3 recorded 52608 swap-out pages = 0.80 GiB).
Cleanup: work dir confirmed removed at the post-cleanup check, 0 leftover benchmark processes and 0 reaper processes then, weights deleted (free disk 31.1 -> 64.8 GiB), disk free 65.3 GiB before the slice vs 65.2 GiB at that check; reaper log/script sidecars were still listed at that check and their removal was requested afterwards without a readback; Lima names and statuses matched between the pre-staging and post-weights-deletion snapshots only (no post-teardown Lima check); host swap was not restored (6211.9 MiB used after vs 5493.9 MiB before).
Splash (incoai) strict K=8 4-bit bar-check: skipped, not tested - no install, `model-check` or inference ran on the M4; it needs a new draft model (DFlash2, 790,326,352 B) and a runtime install; at the decision minute (2026-12-08T07:10Z) all 60 host samples were pressure level 1 with swap 6211.9 of 7168 MiB used (~87%), after level-2 samples earlier during R3 (120 samples). The skip is conservative host-state/effort judgement, not a Splash measurement: the target model's native K=8 comes from its metadata, Splash's own routing was not measured, and DFlash2 speculative decoding is a different protocol that would need a matched end-to-end comparison.
Receipt: `phase0/results/m4-baseline/summary.json` (redacted raw logs in `phase0/results/m4-baseline/raw/`, tools in `phase0/baseline/`; the tools were edited after the run only for path/identity handling and wording, not measurement logic).

[Baseline receipt and raw logs](results/m4-baseline/summary.json)

## Receipts

- Model: Qwen4-35B-A3B UD-Q4_K_XL, two GGUF shards
- Trace runtime: llama.cpp aa16847, CPU, no repack
- Model and simulation outputs: `results/*.json`
- [Apple M4 Pro component probe](probe/results/m4-probe.json) (SHA-256 `83e8bbe855b692699a523d7e9f78fd64ab62bc2b9822dd0d1fd056ff12948e79`)
- [Apple M4 Pro fixed cohorts](probe/results/m4-cohorts.json) (SHA-256 `8d40f0849f6d4e439de0e792fbce67550b680d18e90a590a593a49793dc26263`)
- Apple M4 Pro cohort source SHA-256: `7a8dc0b43184e1097c024d958db5ea79eac785d79346bb555ab864efaf0ad97c`
- Apple M4 Pro cohort binary SHA-256: `ad6bddb5a0e8b4b6c3319c2129001c2c6faf2dcf430a8befefe95a144f76b15d`
- [Apple M1 component probe](probe/results/m1-probe.json) (SHA-256 `c79b86c1639b51e2287d46a7823bc6f2e8d7a13195c49bfb03e372876d4fceab`)
- [Apple M1 fixed cohorts](probe/results/m1-cohorts.json) (SHA-256 `1de196c8cb482aca1712997ef86d8155ee4413eef27399645fe7bdeab4a31a95`)
- Apple M1 cohort source SHA-256: `8f33ea64b7bc816c2a1540deb5abbe952598b1fc45bbc1b622fcec49e0bb6476`
- Apple M1 cohort binary SHA-256: `418b7e5ab31aae24a4697f25fee6a2dc119d27402f0fcfe6cd6e79f90a885cd5`

## Caveats

- Decode and prefill model tables are projections. Any measured runtime baseline is labeled separately.
- The M1 component probe used the 8 GB M1; the 16 GB machine's SSD may differ.
- Sync timing covers serial probe iterations. GPU power state was not measured; a decode loop may differ.
- Routing was traced with llama.cpp CPU inference of UD-Q4_K_XL; a 4.5-bit MLX-style quantization may route slightly differently.
- The test stream concatenates conversations; real use alternates long idle gaps and app memory pressure.
