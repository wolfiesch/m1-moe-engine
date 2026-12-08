# m1moe-pack v1: native page-packed weight format

Normative specification for the files written by `convert.py` and checked by `verify.py`
(`phase1/pack/`). Source model: `Qwen/Qwen4-35B-A3B` (HF safetensors, BF16). Target: an M1-class Mac
streaming MoE experts from SSD, so the layout is built around three access patterns:

* **one expert = one contiguous 16 KiB-aligned blob** (one `pread`, no gather), 256 experts per layer file;
* **resident weights = one file** that is mapped or read once at start-up;
* **Engram rows = a 4 KiB-page-addressed table** for random single-row lookups (a lookup touches one page).

> **This is not GGUF and not IQ4_NL.** The llama.cpp baseline on the PC worker uses GGUF `IQ4_NL`
> (non-linear 4-bit grid, 32-element blocks, interleaved block structs). m1moe-pack is a *proposed native
> page-packed format*: a uniform affine grid (`q*s + b`), group size 64, separate q/scale/bias planes.
> No code or constant of one format is valid for the other. Quality/size comparisons between them are
> comparisons of two different quantizers.

Status: format `m1moe-pack` **version 1**. The default per-class bit plan is **PROVISIONAL** (see §4);
the Phase 1 KL search replaces it through `--plan`, and every manifest and report records whether the
plan in force was the provisional default.

All integers are little endian; `convert.py` refuses to run on a big-endian host.
`PAGE` = 16384 bytes.

## 1. Directory

```
<out>/
  manifest.json            written last; the only completeness marker (atomic rename)
  resident.bin             everything that is not an expert or an Engram row
  experts/layer_00.bin ... layer_39.bin      40 files x 256 experts  (main stack)
  experts/mtp_00.bin                          only with --with-mtp
  engram/layer_01.bin      one file per Engram layer (Qwen4-35B-A3B: ple_layer_ids=[2] -> layer 1)
```

During conversion `*.partial` files and `.pack-journal.jsonl` exist; a directory containing either is an
unfinished conversion and fails verification (`files and headers`). `convert.py` deletes the journal and
renames every `.partial` before writing `manifest.json`.

## 2. Common file header (every `.bin`, exactly one `PAGE`)

| offset | size | field |
|---|---|---|
| 0 | 8 | magic `M1MOEPK\0` |
| 8 | 4 | format version (`1`) |
| 12 | 4 | kind: 1 resident, 2 experts, 3 engram |
| 16 | 16 | `pack_id` (binary of the 32-hex id) |
| 32 | 8 | total file size in bytes |
| 40 | 8 | header bytes (`16384`) |
| 48 | 4 | length of the metadata JSON |
| 52 | 4 | reserved, zero |
| 56 | n | metadata JSON (canonical: sorted keys, no spaces) |
| ... | | zero fill |
| 16380 | 4 | CRC32 of bytes `[0, 16380)` |

The metadata repeats the geometry of that file (e.g. for expert files: layer, experts, hidden, inter,
bits, group, `stride`, `blob_bytes`, `first_offset`, per-plane offsets), so a file is self-describing
without the manifest. A reader MUST check magic, version, kind, `pack_id` against the manifest, file
size, and the CRC before trusting any offset.

## 3. Quantization rule `affine-u-g64-f16sb-rne-v1`

Defined once in `quant.py`, used for experts, resident matrices and Engram rows.

* Groups of **64** consecutive elements along the contiguous (input) dimension of a `[rows, K]` matrix.
  `K` must be a multiple of 64 (the converter refuses otherwise).
* Per group: `b = min`, `s = (max - min) / (2^bits - 1)`, both **rounded to fp16 first**; the codes are
  computed from the rounded values, so the decoder sees exactly what the encoder used.
* `q = clip(rint((w - b) / s), 0, 2^bits - 1)` evaluated in fp32 (true division, ties to even).
* Degenerate group (`fp16(s) == 0`): store `s = 1.0` and take the codes from the same formula (the bias
  already holds the group minimum; a constant group therefore decodes to its fp16 bias). A group whose statistics overflow
  fp16 or are non-finite aborts the conversion; nothing is silently clamped.
* Decode: `w' = q * s + b` in fp32. Error per element is at most `s/2` (plus fp16 rounding of `s`, `b`).
* Source values are BF16 (or F16/F32 for a few resident tensors), converted exactly to fp32 first.
* Supported bit widths: **4, 5, 6, 8**; `16` in a plan means "store the source bytes verbatim".
* Code packing is little endian inside each group: element `k` occupies bits `[k*bits, (k+1)*bits)` of the
  group's `8*bits` bytes (4-bit: element `2j` in the low nibble, `2j+1` in the high nibble). A row of `K`
  elements is `K*bits/8` bytes, which is why 64-groups keep every width byte aligned.

A quantized matrix `[rows, K]` is stored as three planes:

| plane | dtype | shape | bytes |
|---|---|---|---|
| `q` | packed codes | `[rows, K*bits/8]` | `rows*K*bits/8` |
| `scale` | fp16 | `[rows, K/64]` | `rows*(K/64)*2` |
| `bias` | fp16 | `[rows, K/64]` | `rows*(K/64)*2` |

Experts are always 4 bit. Resident classes and the Engram table follow the quantization plan.

## 4. Quantization plan (provisional default) and class keys

`--plan plan.json`: `{"version": 1, "group": 64, "provisional": false, "classes": {"<class>": <bits>}}`.
Unknown class keys or bit widths outside `{4,5,6,8,16}` are rejected; classes the file omits keep the
default. `resolve_plan()` in `quant.py` is the single definition shared with the Phase 1 search
(`phase1/reference`).

| class | tensors (main stack) | default bits (PROVISIONAL) | default size |
|---|---|---|---|
| `embedding` | `embed_tokens.weight` (1) | 4 | 272.8 MiB |
| `lm_head` | `lm_head.weight` (1) | 4 | 272.8 MiB |
| `router` | `mlp.gate.weight` (40) | 8 | 21.2 MiB |
| `shared_expert` | shared expert gate/up/down + `shared_expert_gate` (160) | 4 | 67.5 MiB |
| `hyper_connections` | attn/mlp hyper-connection mixers and mixer weights (242) | 8 | 346.9 MiB |
| `deltanet_proj` | `linear_attn.in_proj_qkv/in_proj_z/out_proj` (90) | 4 | 540.0 MiB |
| `deltanet_ab` | `linear_attn.in_proj_a/in_proj_b` (60) | 8 | 4.0 MiB |
| `attn_proj` | `self_attn.q/k/v/o_proj` (40) | 4 | 146.2 MiB |
| `indexer` | `self_attn.indexer.index_qk_proj` (10) | 8 | 13.3 MiB |
| `engram_fusion` | `ple.key_proj`, `ple.value_proj` (2) | 8 | 21.2 MiB |
| `engram_table` | Engram `ngram_embedding.shard_*` rows (128 shards) | 4 | in `engram/` |
| `mtp_fc` | MTP fusion projection (only with `--with-mtp`) | 8 | n/a |
| (unclassified) | norms, biases, `A_log`, `dt_bias`, conv1d, scalars, Engram head buffers: **always verbatim** | raw | 3.3 MiB |

Sizes are payload bytes for the real checkpoint under the default plan (planes only, before alignment
padding). The default keeps the small recurrent/routing classes at 8 bit and the large matrices at 4 bit
(PLAN's resident budget); it is a starting point for the Phase 1 KL search, not a result. The pack
identity changes with the plan, so packs built with different plans never share a `pack_id`.

## 5. `resident.bin`

Header page, then tensors in a deterministic order: `embed_tokens`, then `model.language_model.layers.N.*`
by layer, then the remaining `model.language_model.*` and `lm_head`, then (if packed) `mtp.*`; ties by name.

* `raw` tensors: the source bytes verbatim (any dtype: BF16, F32, I64 ...), plane `data`.
* `affine` tensors: planes `q`, `scale`, `bias` as in §3, each stored contiguously.
* Plane alignment: planes of at least 1 MiB start on a `PAGE` boundary (mmap- and DMA-friendly); smaller
  planes start on 256-byte boundaries. File size is rounded up to `PAGE`. Padding bytes are zero.
* The manifest `resident.tensors[]` lists, per tensor: source name, class, dtype, shape, source shard,
  storage (`raw`/`affine`), bits, plane `[offset, bytes]`, and CRC32 of its plane bytes.

Engram head buffers (`layer_multipliers`, `ngram_heads_vocab_sizes`, `ngram_heads_offsets`, I64) are
stored verbatim here and duplicated into the manifest `engram[]` entry (see §7).

## 6. `experts/layer_NN.bin`

```
[ header page 16384 ][ expert 0 ][ expert 1 ] ... [ expert 255 ]      file = 16384 + 256 * stride
```

`expert e` starts at `16384 + e * stride`. For the real model `stride = blob_bytes = 1,769,472 = 108 * PAGE`
(no padding waste), so every expert is page aligned and one `pread(stride)` reads one complete expert.

Blob layout (hidden `H`=2048, moe_intermediate `I`=512, 4-bit, offsets inside the blob, planes 256-byte aligned):

| tensor | rows x K | plane | offset | bytes |
|---|---|---|---|---|
| `gate_up` | `2I x H` (1024 x 2048) | q | 0 | 1,048,576 |
| | | scale (fp16 `[1024, 32]`) | 1,048,576 | 65,536 |
| | | bias (fp16 `[1024, 32]`) | 1,114,112 | 65,536 |
| `down` | `H x I` (2048 x 512) | q | 1,179,648 | 524,288 |
| | | scale (fp16 `[2048, 8]`) | 1,703,936 | 32,768 |
| | | bias (fp16 `[2048, 8]`) | 1,736,704 | 32,768 |

`blob_bytes = 1,769,472`; `stride = round_up(blob_bytes, PAGE)`. Padding inside a blob is zero.

**Gate/up interleave.** Packed `gate_up` row `2i` is gate row `i` and row `2i+1` is up row `i`, so a fused
gate+up matvec produces `(g_i, u_i)` adjacent in registers and the activation needs no second pass. The
source tensor `mlp.experts.gate_up_proj` is `[256, 2I, H]`; the converter assumes the HF fused-experts
convention (rows `[0, I)` = gate, `[I, 2I)` = up; recorded as `experts.gate_up_source_order` in the
manifest). `down` rows are `H` output rows of length `I`, same quantization.

Per-expert CRC32 (`experts.files[].blob_crc32[e]`, over the full `stride` bytes) and a whole-file SHA-256
are in the manifest.

MTP: with `--with-mtp`, `mtp.layers.0.mlp.experts.*` is packed as `experts/mtp_00.bin` in the same layout.

## 7. `engram/layer_NN.bin` and the row table

The Engram embedding table of a layer is 128 source shards (`ngram_embedding.shard_0..127`), each
`[1,250,028, 128]` BF16 for the real model; concatenated they form one global table of
**160,003,584 rows** (the head vocabularies padded to a multiple of `make_ngram_vocab_size_divisible_by=512`).
Global row ids are the ids the model produces (`head_offset[h] + hash mod head_vocab_size[h]`); the packed
format **preserves them unchanged** and never renumbers, reorders or deduplicates rows.

Row record (`dim` = 128): `q (dim*bits/8 bytes) | scale fp16 | bias fp16`, where scale and bias are the
`dim/64` group values of that row (`bits=4`: 64 + 4 + 4 = **72 bytes**; `bits=16` stores raw BF16, 256 bytes).
A row never crosses a 4096-byte page; `rows_per_page = 4096 // row_bytes` (4-bit: **56**, 64 bytes of
zero padding per page).

Each source shard is a *section*; section starts are `PAGE` aligned and the file is

```
[ header page ][ section 0 ][ section 1 ] ... [ section 127 ]
```

Row addressing for global row `r`:

```
sec   = last section with row_start <= r            (manifest engram[].sections[], sorted by row_start)
local = r - sec.row_start
byte  = sec.offset + (local // rows_per_page) * 4096 + (local %  rows_per_page) * row_bytes
```

Real model, default plan: every section has 1,250,028 rows = 22,322 pages (the last page has 52 of 56
slots used; unused slots and page padding are zero), `bytes = 91,439,104`; section `s` has
`row_start = s * 1,250,028` and `offset = 16384 + s * 91,439,104` (section 127 starts at row 158,753,556,
file offset 11,612,782,592); the file is 11,704,221,696 bytes (10.90 GiB; raw BF16 would be 38.1 GiB).

The manifest `engram[]` entry records, besides geometry and sections (with per-section CRC32 and SHA-256):

* `head_vocab_sizes`, `head_offsets`, `layer_multipliers` (I64), copied from the **checkpoint buffers**
  (authoritative), `head_rows_used` (sum of head sizes; 160,003,086 for the real model) and
  `padding_rows` (498; the padded tail rows are stored like any other row);
* `heads_match_reference_primes` / `multipliers_match_reference_hash`: whether the checkpoint buffers equal
  the values re-derived from `config.json` (next-prime head sizes after `ngram_vocab_size_base`,
  splitmix64-derived odd multipliers). A mismatch is recorded and warned, not silently "fixed". Head
  offsets that are not the running sum of the head sizes abort the conversion.

## 8. Omitted components

Every source tensor lands in exactly one destination; there is no silent drop. Omissions are explicit:

| group | tensors | bytes | rule |
|---|---|---|---|
| `vision` | 333 (`model.visual.*`) | 0.83 GiB | always omitted: the engine is text-only |
| `mtp` | 31 (`mtp.*`: fusion fc, norms, router, shared expert, hyper-connections, attention, indexer, experts) | 1.60 GiB | omitted unless `--with-mtp` (the baseline engine does not use multi-token prediction) |

`manifest.omitted[]` records group, reason, tensor count, bytes, the first name and a SHA-256 over the
sorted names, and `manifest.coverage` records `source_tensors = resident + experts + engram + omitted`
(real checkpoint, no MTP: 1466 = 894 + 80 + 128 + 364). A tensor name that matches no rule aborts the
conversion ("no known destination") instead of being guessed.

## 9. Real-scale size (default plan, no MTP)

| file(s) | count | bytes | GiB |
|---|---|---|---|
| `resident.bin` | 1 | 1,794,572,288 | 1.67 |
| `experts/layer_*.bin` | 40 | 453,001,216 each | 16.88 |
| `engram/layer_01.bin` | 1 | 11,704,221,696 | 10.90 |
| total | 42 | | 29.45 |

`--with-mtp` adds `experts/mtp_00.bin` (0.42 GiB) and 0.04 GiB of resident MTP weights.

## 10. `manifest.json`

Canonical JSON, written atomically as the last step. Top-level keys:
`format` (`m1moe-pack`), `format_version` (1), `pack_id`, `complete` (true), `source`, `model`, `quant`,
`alignment`, `with_mtp`, `files` (`rel -> {bytes, kind}`), `resident`, `experts`, `engram`, `omitted`,
`coverage`, `build` (timestamp, Python/numpy versions, job count, seconds).

* `source`: repo and revision from the `.source.json` receipt written by `stage_source.py` (if present),
  SHA-256 of `config.json` and of `model.safetensors.index.json`, `index_total_size`, and per shard
  `{bytes, header_sha256, sha256}` (`sha256` is the full-file digest the staging receipt recorded; null
  when the source had no receipt).
* `model`: the config values the layout depends on (hidden, moe_intermediate, experts, layers, vocab,
  hyper-connection and Engram parameters, `layer_types`).
* `quant`: `rule`, `group`, `expert_bits`, effective `classes` (bits per class), `plan_provisional`,
  `plan_source` (`default` or the plan path).
* `resident`, `experts`, `engram`: the geometry and offsets above, plus checksums
  (`resident.sha256`, per-tensor `crc32`; per-expert `blob_crc32`; per-file `sha256`; per-Engram-section
  `crc32`/`sha256`).

**Identity.** `pack_id` = first 32 hex of SHA-256 over canonical JSON of {format, version, quant rule, page
and alignment constants, group, expert bits, per-class plan, `with_mtp`, source identity}. Different
source revision/bytes, plan, MTP choice or format constants give a different id. It is stamped in every file header and
in the manifest; consumers MUST compare it between manifest and headers and with any run record.

## 11. Conversion (`convert.py`)

```
convert.py --source <pinned HF dir> --out <new dir> [--with-mtp] [--plan plan.json]
           [--jobs N] [--min-free-gib G] [--resume]
```

* **Source handling / truncation.** The source must be a complete pinned directory: `config.json`,
  `model.safetensors.index.json`, every shard named by the index. Each shard header is validated
  strictly: the header length fits the file, tensor byte ranges are contiguous, match `dtype x shape`, and
  end **exactly** at end of file. A truncated or `.part` shard, trailing garbage, an index entry absent
  from the shard header or mapped to another shard, or (when `.source.json` exists) a size that differs
  from the receipt all abort before any output is written. Config/header disagreement for the tensors the
  layout is sized from (embedding, lm_head, routers, hyper-connection mixer, expert and Engram shapes)
  aborts too. Nothing is ever downloaded or modified; the source is read with bounded `pread`s.
* **Bounded memory.** Work units are tens of MiB (a few experts, a slab of matrix rows, a slab of
  Engram rows); no tensor, layer or shard is loaded whole.
* **Disk guard.** Before writing, free space on `--out` must cover the planned size plus
  `--min-free-gib` (default 50); otherwise the conversion aborts with no output.
* **Crash safety.** Output files are created sparse as `*.partial` with a valid header page, filled by
  disjoint `pwrite`s from a process pool (jobs write non-overlapping ranges, results are independent of
  `--jobs`), `fsync`ed and renamed; every finished unit is appended to `.pack-journal.jsonl`.
  `--resume` replays the journal (same `pack_id` required) and runs only the missing units; output is
  byte-identical to an uninterrupted run. A non-empty `--out` without `--resume` is refused.
* Output is deterministic: same source and plan produce identical bytes (the manifest `build` block
  carries the only non-deterministic fields).

## 12. Verification (`verify.py`)

```
verify.py --source <pinned HF dir> --out <pack dir> [--report report.json]
          [--checksums none|crc|sha256] [--experts-per-layer N|all] [--rows-per-tensor N|all]
          [--engram-rows N] [--seed S] [--jobs N]
```

`verify.py` shares no code with `convert.py`: it re-derives the geometry from `config.json` and the
source headers, and decodes with its own bit unpacker. Exit status 0 only if every check passes
(warnings do not fail). Checks, in order:

| check | what it establishes |
|---|---|
| `manifest` | format/version, `complete`, internal consistency |
| `source identity` | `--source` reproduces the manifest source identity and `pack_id` |
| `files and headers` | exactly the listed files exist (no `.partial`/journal leftovers, no strays), sizes, header CRC, magic/kind/`pack_id` |
| `partition coverage` | every source tensor is in exactly one destination or an explicit omission; omitted-name digest |
| `geometry vs config` | expert/Engram/resident shapes follow from `config.json`; strides, offsets and sizes re-derived independently |
| `resident layout`, `engram layout` | planes aligned, disjoint, inside the file; sections contiguous; head buffers well formed |
| `checksums (crc)` / `checksums (sha256)` | every expert blob, resident tensor and Engram section re-hashed (streamed in 8 MiB reads) against the manifest; `sha256` also checks whole files |
| `experts decode vs source` | sampled experts (first, last, random; or all) decoded and compared to the **source** BF16 values: per-element error within the rigorous bound `s/2 + fp16 slack`, codes in range, **exact equality with an independent re-quantization**, interleave order, zero padding |
| `resident decode vs source` | every raw tensor byte-equal to the source; every quantized tensor: sampled rows (first, last, random; or all) under the same bound and re-quantization checks |
| `engram rows decode vs source` | sampled global rows (section edges, head-offset edges, page boundaries, padding rows, random) located by the addressing formula of §7 and decoded against the source; page padding zero |

Bounded by construction: the source is memory-mapped read-only and only sampled slices are touched;
defaults are `--checksums crc`, 3 experts per layer, 24 rows per matrix and 2048 Engram rows per table;
`--checksums sha256 --experts-per-layer all --rows-per-tensor all` is the exhaustive mode. Wall time on the
real pack has not been measured yet (no weights in this workspace). The report (`--report`) is JSON: `ok`, `pack_id`, `plan_provisional`, `options`,
`checks[{name, status, detail}]` (status `pass|fail|warn|skip`), `quantization` (per label: elements,
relative RMSE, worst error over scale, mismatch counters) and timing.

## 13. Reader contract (what the Phase 1/2 engine may rely on)

1. Check `manifest.complete`, the header of each opened file, and `pack_id` equality across files.
2. Expert `(layer, e)`: `pread(stride)` at `16384 + e*stride` from `experts/layer_LL.bin`; planes at the
   blob offsets of §6; gate/up interleaved.
3. Resident tensors: plane offsets from `resident.tensors[]`; `PAGE`-aligned for planes >= 1 MiB.
4. Engram row `r`: §7 addressing, one 4 KiB page per row.
5. Anything in `omitted` is absent by design; requesting it is an error, not a fallback.

## 14. Known assumptions and open items

* Default plan is provisional; the manifest and verify report say so until a measured plan is supplied
  via `--plan` with `"provisional": false`.
* Transformers 5.27.0, `modeling_qwen4_moe.py:698-699`, assigns
  `gate, up = linear(...).chunk(2, dim=-1)` and applies `act_fn(gate) * up`.
  This establishes the source row order independently of the pack verifier.
* Real-source conversion and exhaustive verification have not been run in this workspace (no weights);
  planner/geometry numbers above come from the real 1466-tensor header table in `tests/data`, and the
  conversion + verification paths run end to end on a scaled-down synthetic checkpoint with the same
  tensor families (`tests/synth.py`).
