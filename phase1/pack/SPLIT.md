# m1moe-bitplanes v1: split storage for the P2 bit-plane opt-in

A **split** is a sidecar derived from one immutable `m1moe-pack` base pack (`FORMAT.md`). It stores every
expert's 4-bit weight codes as two 2-bit planes in two different files, so a hot path can keep the **hi2**
plane resident (plus scales and biases) and stream the **lo2** plane only when it needs the exact weight.
The base pack is never modified, rewritten or moved; a split is a separate directory that can be deleted
and rebuilt at any time. Nothing here changes the base pack's identity or its readers.

Writer and verifier: `phase1/pack/split.py`. C reader: `src/packfmt/bitplanes.c` behind
`include/q4_bitplanes.h` (frozen ABI v1, `q4bp_*`).

## Encoding

Per element, the base pack stores one q4 code `c` (0..15; even element = low nibble). The split writes
`hi2 = c >> 2` and `lo2 = c & 3`. Each plane is 2-bit packed, least significant bits first, in element
order: element `k` of a row sits in bits `[2k % 8, 2k % 8 + 2)` of byte `k / 4`. A matrix of `rows x cols`
has one `rows x cols/4` byte hi plane and one lo plane of the same size. Scales and biases (F16,
`rows x cols/64`) are not split: they are byte-identical copies of the base planes and live in the hi file.

| rule         | formula (fp32)                                  |
|--------------|--------------------------------------------------|
| `exact`      | `w = (lo2 \| hi2 << 2) * scale + bias`           |
| `hi_only`    | `w = (4 * hi2 + 1.5) * scale + bias` (bin midpoint) |

`exact` reproduces the base pack's dequantized weight bit for bit. `hi_only` is an approximation owned by the
consumer; the split only provides the planes.

## Files

```
<split>/split_manifest.json
<split>/hi/layer_LL.bin   <split>/hi/mtp_00.bin      resident side: hi2 + scale + bias, per expert
<split>/lo/layer_LL.bin   <split>/lo/mtp_00.bin      streamed side: pure lo2, per expert
```

One hi and one lo file per covered base expert file (`layer_LL` main layers, `mtp_00` the MTP block). Both
use the base pack's file discipline: a 16384-byte header page (magic `M1MOEBP\0`, version 1, `kind` 4 = hi /
5 = lo, `split_id` in the id slot, declared file size, JSON metadata, zero fill, trailing CRC32 of the page),
then `experts` page-aligned slots starting at byte 16384. Expert `e` of a file lives at
`16384 + e * stride`, so any expert is one `pread` (`stride` is a multiple of 16384 for mmap and direct I/O).
Bytes between a record and the end of its slot are zero. In a sparse split the slots of absent experts stay
zero (file holes) and have no checksums.

Per-expert layout, derived from `hidden`, `moe_intermediate` and `experts` (nothing is read from disk to
derive it; the manifest repeats it and readers refuse a mismatch). Real model (`hidden` 2048, `inter` 512,
256 experts):

| item                            | hi record (`record_bytes` 983040, stride 983040)       | lo blob (`blob_bytes` 786432, stride 786432) |
|---------------------------------|---------------------------------------------------------|-----------------------------------------------|
| gate_up (1024 x 2048)           | hi 0 / 524288, scale 524288 / 65536, bias 589824 / 65536 | lo 0 / 524288                                 |
| down (2048 x 512)               | hi 655360 / 262144, scale 917504 / 32768, bias 950272 / 32768 | lo 524288 / 262144                      |

(`offset / bytes`, relative to the slot start.) Planes start on 256-byte boundaries. A full real-model split
is `40 * (251674624 + 201342976)` = 18120704000 bytes (16.9 GiB) plus MTP when the base has it; one layer is
453017600 bytes. Rebuilding the base blob from `hi + scale + bias` and `lo` reproduces the base's
`stride`-byte expert blob exactly, padding included.

## split_manifest.json

Canonical JSON written last (atomic rename), so a directory without it is incomplete. Keys: `format`
(`m1moe-bitplanes`), `format_version`, `complete`, `split_id`, `scope`, `inventory`, `base`, `model`,
`alignment`, `planes` (bit order, decode rules), `geometry`, `files` (`bytes`, `kind`, `sha256` per file),
`layers`, `build` (informational, excluded from identity).

`layers[]` is ordered main layers ascending, then `mtp_00`: `layer`, `mtp`, `slot` (index in this list),
`hi_file`, `lo_file`, `expert_ids` (strictly ascending), `experts_present`, `hi_crc32[]` / `lo_crc32[]`
(CRC32 of each present expert's hi record / lo blob, aligned to `expert_ids`), and the base binding for that
file: `base_file`, `base_file_bytes`, `base_file_sha256`, `base_blob_crc32[]` (aligned to `expert_ids`).

`split_id` is the first 16 bytes of the SHA-256 of the canonical identity (format, version, base `pack_id`,
base manifest SHA-256, scope, bit order, every covered `(layer, mtp, expert_ids)` and the geometry). Every
header repeats it, so files from different splits cannot be mixed.

### Scope is a derived fact, not a request

| `scope`         | meaning                                                                                      |
|-----------------|----------------------------------------------------------------------------------------------|
| `all_layers`    | every expert of every expert file of the base pack (main layers, and MTP when the base has it) |
| `layer_subset`  | whole layers only, not every base expert file                                                   |
| `expert_subset` | some covered files hold only the listed experts (sparse)                                        |

The writer derives the scope from what it actually wrote; the verifier and the C reader re-derive it from
`layers[].expert_ids` and the base inventory and reject a manifest whose claim differs. `inventory` records
`base_main_layers`, `base_with_mtp`, `base_expert_files`, `covered_expert_files`, `covered_main_layers`,
`covered_mtp`, `experts_per_covered_file`, `experts_per_base_file`, `complete_inventory`. A fixture or
partial run therefore cannot present itself as the full model.

### Binding to the base pack

`base` holds the base `pack_id`, SHA-256, CRC32 and byte size of the base `manifest.json`, `with_mtp`,
`main_layers` and `experts_per_file`. The base manifest in turn carries every expert file's size, SHA-256
and per-blob CRC32, so a split is bound to the exact bytes it was derived from. `split.py verify` and
`q4bp_open(split_dir, base_dir, ...)` compare all of it; `q4bp_open(split_dir, NULL, ...)` skips the base and
reports `base_verified = 0`. Neither re-hashes whole base files unless asked (`verify --base-sha256`).

## Commands

```
split.py convert --pack <base pack dir> --out <new dir>
                 [--layers all|0,1,..] [--with-mtp] [--experts all|3,7,..] [--jobs N] [--min-free-gib G]
split.py verify  --pack <base pack dir> --split <split dir>
                 [--experts-per-layer all|N] [--seed S] [--base-sha256] [--report report.json]
```

`convert` reads the base only (one expert blob per `pread`), checks each blob against the base manifest CRC32
before use, proves its rebuild equals that CRC32 before writing, writes `*.partial` then renames, fsyncs, and
refuses a non-empty `--out` or a volume with less than the output size plus `--min-free-gib` (default 50).
A failed run leaves `*.partial` files and no `split_manifest.json`; delete the directory and rerun. Output
bytes do not depend on `--jobs`. `--layers` selects main layers (`--with-mtp` adds `mtp_00`); with
`--layers all` the MTP file follows the base. `--experts` makes sparse files (`expert_subset`).

`verify` checks: base manifest validity; geometry re-derived from `hidden`/`inter`; scope and inventory;
base binding; `split_id` re-derived; file inventory (no stray, missing or `.partial` files); per file size,
header CRC, kind, `split_id`, layer and expert list; per expert hi/lo CRC32; zero page padding and zero
holes; and a byte-exact rebuild of each base blob with an independent bit-arithmetic unpacker (no shared
tables with the writer), compared with the base file bytes and the base manifest CRC32. Exit 0 = all pass,
1 = a check failed, 2 = unusable input.

## C reader (`include/q4_bitplanes.h`)

`q4bp_open` validates the manifest, every file header page, size, kind, `split_id` and the full geometry
before exposing an offset, and never scans payload. Views expose borrowed `pread`-only fds and absolute
page-aligned ranges: `q4bp_layer` (whole-file expert regions for mmap), `q4bp_expert` (one hi record, one lo
blob, matrix offsets, stored CRC32s), `q4bp_expert_by_key` / `q4bp_key` (dense key `slot * experts + expert`),
`q4bp_has_expert`, `q4bp_metadata_bytes`. `q4bp_verify_expert`, `q4bp_rebuild_base_expert` and
`q4bp_verify_roundtrip` are bounded `pread` checks (scratch at most 1 MiB). Error codes below 6 match
`PACKFMT_*`; `Q4BP_BASE_MISMATCH` (6) means the split was not derived from the given base pack. The inline
helpers `q4bp_code`, `q4bp_spread2` and `q4bp_merge4` define the bit order for shader and CPU ports.

The Metal bitcache maps each validated `hi_experts` region read-only as one
buffer per dense sidecar slot, with expert 0 at buffer offset 0. It does not
read or check high payloads at startup; use `verify` or `q4bp_verify_expert`
to check payload integrity explicitly. Keep the mapped files unmodified while
the cache is in use. The memory budget still charges the full mapped span,
including sparse holes, as high weights are part of the decode working set.
An absent expert remains ineligible for decode; a hole is not a weight.
The low slab still uses uncached reads and verifies each loaded blob's CRC32.

## Tests

`phase1/pack/tests/test_split.py` (synthetic scaled checkpoint, element-wise reference codec, scope
derivation, tamper detection in files, manifest and base, determinism across `--jobs`, base immutability,
and the real model's layer 0 when a staged base pack exists, found via `M1MOE_REAL_PACK` or
`~/m1moe/models/*/manifest.json`). `tests/test_bitplanes.c` is the C harness the tests compile and run
against the same splits.
