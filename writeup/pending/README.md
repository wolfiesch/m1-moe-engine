# Pending arm drop-ins

Rival results measured on M4 after the main tables were sealed. Their rows render as `[PENDING M4 RECEIPT]` until a file named after the arm id lands in this directory. Then one command refreshes every table and the ledger:

    python3 build_tables.py

Arm ids:

| File | Arm |
|---|---|
| `splash_v180_q4km_16gb.json` | `incoai/splash` v1.8.0 `Q4_K_M`, clean NVMe, `16 GB` cap (needs `kl`, `kl_ci95`, `top1`) |
| `splash_v180_iq2_16gb.json` | `incoai/splash` v1.8.0 `IQ2`, clean NVMe, `16 GB` cap (needs `kl`, `kl_ci95`, `top1`) |
| `llamacpp_q4km_moecache_16gb.json` | `llama.cpp` `Q4_K_M` (`--no-repack --load-mode mmap`, `--moe-cache-mib`), `16 GB` cap |
| `splash_v180_q4km_12gb.json` | `incoai/splash` v1.8.0 `Q4_K_M`, clean NVMe, `12 GB` cap (needs `kl`, `kl_ci95`, `top1`) |
| `splash_v180_iq2_12gb.json` | `incoai/splash` v1.8.0 `IQ2`, clean NVMe, `12 GB` cap (needs `kl`, `kl_ci95`, `top1`) |
| `llamacpp_q4km_moecache_12gb.json` | `llama.cpp` `Q4_K_M` (`--no-repack --load-mode mmap`, `--moe-cache-mib`), `12 GB` cap |
| `llamacpp_q4km_norepack_16gb.json` | `llama.cpp` `Q4_K_M` (`--no-repack --load-mode mmap`, no expert cache), `16 GB` cap |
| `llamacpp_q4km_norepack_12gb.json` | `llama.cpp` `Q4_K_M` (`--no-repack --load-mode mmap`, no expert cache), `12 GB` cap |

Copy `TEMPLATE.json`, fill every field from the sealed receipt, and set `receipt` to the receipt's repo-relative file name. A run that did not finish takes the short form:

    {"outcome": "failed", "reason": "watchdog kill, swap growth above 3072 MiB", "receipt": "<receipt file name>"}

A failed arm may also set `cell` (the text shown in the speed columns) and `config` (shown in the `12 GB` table's configuration column).

The `llama.cpp` `Q4_K_M` arms reuse the measured `Q4_K_M` KL (0.03676) unless `kl` is given. The generator recomputes the Pareto frontier, the Q4-class table, and the ledger, and exits non-zero if a required field is missing.
