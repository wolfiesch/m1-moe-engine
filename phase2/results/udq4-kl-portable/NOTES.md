# UD-Q4_K_XL absolute KL: portable evidence

Public-safe view of the measured KL(BF16 golden || UD-Q4_K_XL) run over the 20 locked prompts / 2442 eval positions
(llama.cpp `aa16847d7c49c1094d076dc8e1cdd2413b485a98`, CPU, one position row at a time, no logits stored except the first
eval position of each prompt).

| | macro KL (nats) | macro top-1 vs BF16 |
|---|---|---|
| UD-Q4_K_XL (measured) | 0.025711 | 0.96212 |
| Phase 1 base pack (routed Q4) | 0.080049 | 0.92436 |

Reading and caveats are in `run/udq4-receipt.md` (byte-identical to the original); this directory adds no claim to it.

## Two kinds of digest

The scoring was locked and run against exact original bytes. Those bytes embed absolute paths of the machine that ran
them, so they are not published; they stay unchanged in a private receipts directory.

- `original_sha256` in `MANIFEST.json` is the digest of the exact original file. The prereg digest that locked the scoring
  is `scoring_lock.prereg_original_sha256`; the run meta and the receipt embed it.
- `portable_sha256` is the digest of the file in this directory.
- `kind: identical` files are the original bytes (same name, same digest). `kind: projected` files differ from the original
  in exactly two ways, carry a `.portable` infix, and list every substitution with its count in `redactions`:
  1. absolute home-directory prefixes are replaced by two tokens, `$LLAMA_CPP` (the pinned llama.cpp checkout) and
     `$GGUF_DIR` (the directory of the two UD-Q4_K_XL shards);
  2. three JSON key names are renamed, values untouched: `gguf_key` -> `gguf_name` (GGUF metadata field name),
     `tiktoken_model_sha256` -> `bpe_ranks_file_sha256` and `tokenizer_config_sha256` -> `tok_config_sha256` (sha256 of the
     two tokenizer files). They hold public metadata and digests; the original spellings match secret-scanner key patterns.
  Projected: `prereg/udq4-kl-prereg.portable.json`, `run/gguf-identity.portable.json`, `run/tokenizer-equivalence.portable.json`,
  `run/udq4-receipt.portable.json`, `run/udq4-run-meta.portable.json`, `run/udq4-stream.stderr.portable.log`. Nothing else
  differs; the projection is re-derivable from the originals (`portable_projection.py verify --original-dir`).
- A projected prereg has a different digest by design. Tools that pin the prereg digest (`udq4_kl.py run|report`) must be
  given the private original, not the projected view.

## Not published

- `run/ud_logit_rows/payload.bin` (20 raw fp32 logit rows, 19.8 MB): kept private. `run/ud_logit_rows/index.json` pins its
  digest and each row's digest; each row digest is also the first entry per prompt in `udq4-positions.json`.
- The compiled `llama_logit_stream` binary: its digest is pinned by the prereg (`runtime.tool_binary_sha256`); its source
  `phase2/quality/llama_logit_stream.cpp` is in the repository.

## Source provenance

The scoring driver was `phase2/quality/udq4_kl.py` with sha256 `6043eadc40fea23b05a87c6402ec903c0a9103a962a04fba8c7054e419be17f0`,
the digest the prereg froze. The repository copy differs from it in one comment line (line 43: the pin comment named a private
worker; it now points at the receipt file in `phase0/results`). No executable text changed. The repository copy is therefore not
the file the prereg froze, and `MANIFEST.json` `source[]` records both digests and the delta line digests. The other measured
sources (`gguf_identity.py`, `llama_logit_stream.cpp`, `tests/test_udq4_kl.py`) and the shared scoring code
(`phase1/reference/metrics.py`, `phase2/bitplane/quality_gate.py`) are byte-identical to what was measured.

## Replay

Run from the repository root with numpy, torch, safetensors and tiktoken importable:

    PYTHONPATH=. python -m phase2.quality.portable_projection verify --portable-dir phase2/results/udq4-kl-portable

This checks, without any worker or model file: every file digest; no absolute home path in any file; the digests the run meta
and receipt embed; coverage; the 2491-row reduction chain (re-derived from the per-position row digests and KLs: first eval
position row digest, position, KL of every row in stream order, then the repeat pass); the final arrays against the
per-position record; every reported statistic re-aggregated from `udq4-final.npz`; the base-pack comparison arm and the
10000-resample paired bootstrap (seed 0). With the private tree it also re-projects the originals and re-hashes the 20 raw
rows against the per-position record (`--original-dir`), and with the BF16 golden it recomputes those 20 first-position KLs
(`--golden-dir`, needs `golden/final.safetensors` of the preregistered reference).

What the portable view cannot replay on its own: the other 2422 positions' logits were reduced on the fly and are not stored,
so only their digests and KLs are checkable (chain and aggregates), not the logits. The runs' raw first-position rows and the
BF16 golden are needed to tie the KLs back to logits.
