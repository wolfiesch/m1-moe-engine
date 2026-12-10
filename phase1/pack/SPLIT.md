# m1moe-bitplanes: split storage for the bit-plane opt-in

A **split** is a sidecar derived from one immutable `m1moe-pack` base pack (`FORMAT.md`). It keeps **hi2**
and affine metadata in one file and streams a refinement plane from another. The default **v1** stores
**lo2** with the original F16 metadata and can reconstruct the base expert exactly. Opt-in **v2** stores
**lo1** with compact affine metadata; even with refinement it is lossy.
Opt-in **v3** stores a fitted 3-bit gate_up with F16 metadata and leaves down exact as in v1.
Opt-in **v4** holds v3 records in the main layers below a cutoff and v1 records in the others.
The base pack is never modified, rewritten or moved; a split is a separate directory that can be deleted
and rebuilt at any time. Nothing here changes the base pack's identity or its readers.

Writer and verifier: `phase1/pack/split.py`. C reader: `src/packfmt/bitplanes.c` behind
`include/q4_bitplanes.h` (`q4bp_*`).

## v1 encoding (default)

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

## v2 encoding (lossy)

The hi2 plane is unchanged. `lo1 = (c >> 1) & 1` drops the lowest q4 bit; element `k` is bit
`k % 8` of byte `k / 8`, with `cols / 8` bytes per row. V2 compresses each row's F16 group metadata
using the F16 row maxima `scale_max = max(scale)` and `bias_max = max(abs(bias))`. Scales must be
finite and nonnegative, and biases must be finite.

| plane | stored group code | reconstructed metadata (fp32) |
|-------|-------------------|-------------------------------|
| scale | `u8(clip(rint(255 * scale / scale_max), 0, 255))` | `scale_u8 * (scale_max / 255)` |
| bias  | `i8(clip(rint(127 * bias / bias_max), -127, 127))` | `bias_i8 * (bias_max / 127)` |

`rint` rounds ties to even. A zero maximum (including an all-negative-zero row) is stored as F16
positive zero, and its group codes are all zero; no division is performed. The two maxima planes
have one little-endian F16 value per row. With the reconstructed scale and bias, v2 uses
`(4 * hi2 + 2 * lo1 + 0.5) * scale + bias` when lo1 is present (`refined`) and
`(4 * hi2 + 1.5) * scale + bias` otherwise (`hi_only`). Neither mode reconstructs base Q4 exactly.

## v3 encoding (fitted gate_up, exact down)

V3 reads `gate_up` from an affine 3-bit `m1-subq4-store-v1` fitted store. The store uses checkpoint row
order, all gate rows followed by all up rows. The split uses the base pack's interleave: row `2i` is
gate row `i` and row `2i+1` is up row `i`. The row mapping applies to codes, scales and biases.

The fitted code `c3` decodes in the store as `c3 * s + b`. The split stores `hi2 = c3 >> 1` using v1
hi2 packing and `lo1 = c3 & 1` using v2 lo1 packing. The F16 metadata is `scale = s / 2` and
`bias = b - s / 4`, each computed exactly from the stored F16 inputs then rounded once to F16,
nearest ties to even. Codes above 7 and non-finite metadata inputs or results are rejected. The down
codes and F16 metadata are byte-identical to the v1 planes of the same base pack.

| rule | projection | formula (fp32) |
|------|------------|----------------|
| `refined` | gate_up | `w = (4 * hi2 + 2 * lo1 + 0.5) * scale + bias` |
| `exact` | down | `w = (lo2 \| hi2 << 2) * scale + bias` |
| `hi_only` | both | `w = (4 * hi2 + 1.5) * scale + bias` |

Before F16 metadata rounding, the refined gate_up rule equals the fitted store decode. It is not a
reconstruction of the base pack's gate_up. If the halved scale is exactly representable, only bias
rounding changes that result; a scale near zero can also round when halved.

V3 has the v1 hi record layout and 16384-byte expert alignment, with no row maxima. The lo blob
concatenates gate_up lo1 and down lo2. For the real model (`hidden` 2048, `inter` 512, 256 experts):

| item | hi record (`record_bytes` 983040, stride 983040) | lo blob (`blob_bytes` 524288, stride 524288) |
|------|--------------------------------------------------|---------------------------------------------|
| gate_up (1024 x 2048) | hi 0 / 524288, scale 524288 / 65536, bias 589824 / 65536 | lo 0 / 262144 |
| down (2048 x 512) | hi 655360 / 262144, scale 917504 / 32768, bias 950272 / 32768 | lo 262144 / 262144 |

The v3 hi and lo files are 251674624 and 134234112 bytes per layer including header pages.
A full 40-layer v3 split is 15436349440 bytes of layer files and does not cover MTP.

## v4 encoding (cutoff hybrid)

V4 picks the record kind of each main layer from one manifest integer, `fit_layers` (`K`, with
`0 < K <` the base pack's main layer count). A covered main layer below `K` holds v3 records, and a
covered main layer at or past `K` holds v1 records. V4 does not cover MTP. A split need not cover
every layer; the rule applies to the layers it does cover, and slot numbers still follow `layers[]`.

Beyond the header page, a v4 layer file is byte-identical to the same layer of a v3 split built from the
same fitted store (below `K`) or of a v1 split (from `K` on). Every hi and lo header carries wire version
4, and its JSON metadata is that of the layer's own record kind: the v3 encoding fields below `K`, none of
them from `K` on.

| layers | gate_up | down | base rebuild |
|--------|---------|------|--------------|
| below `K` | `refined`, fitted 3-bit code | `exact` | lossy |
| `K` and later | `exact` | `exact` | byte-exact |

For the real model with `K = 32`, 32 layers use the v3 file sizes above and 8 layers use the v1 sizes
(251674624 and 201342976 bytes). The 40 layers are 15973220352 bytes of layer files.

## Files

```
<split>/split_manifest.json
<split>/hi/layer_LL.bin   <split>/hi/mtp_00.bin      hi2 + affine metadata, per expert
<split>/lo/layer_LL.bin   <split>/lo/mtp_00.bin      lo2 (v1), lo1 (v2), or gate_up lo1 and down lo2 (v3)
```

One hi and one lo file per covered base expert file (`layer_LL` main layers, `mtp_00` the MTP block).
Only v1 and v2 can cover `mtp_00`. Both files use the base pack's file discipline: a 16384-byte
header page (magic `M1MOEBP\0`, `kind` 4 = hi /
5 = lo, `split_id` in the id slot, declared file size, JSON metadata, zero fill, trailing CRC32 of the page).
The header version must match the manifest version. Expert `e` lives at `16384 + e * stride`.
The whole expert region is page-aligned in every version; strides are page multiples except for some
v2 hi files. The v2 hi stride uses 256-byte alignment when `experts * hi_record_bytes` is a multiple of 16384,
otherwise it rounds up to 16384. Here `hi_record_bytes` already includes final 256-byte rounding.
Bytes between planes or after the record within its slot are zero. Absent expert slots stay zero
(file holes) and have no checksums, but still count toward the logical file size.

Per-expert layout, derived from `hidden`, `moe_intermediate` and `experts` (nothing is read from disk to
derive it; the manifest repeats it and readers refuse a mismatch). Real model (`hidden` 2048, `inter` 512,
256 experts), v1:

| item                            | hi record (`record_bytes` 983040, stride 983040)       | lo blob (`blob_bytes` 786432, stride 786432) |
|---------------------------------|---------------------------------------------------------|-----------------------------------------------|
| gate_up (1024 x 2048)           | hi 0 / 524288, scale 524288 / 65536, bias 589824 / 65536 | lo 0 / 524288                                 |
| down (2048 x 512)               | hi 655360 / 262144, scale 917504 / 32768, bias 950272 / 32768 | lo 524288 / 262144                      |

(`offset / bytes`, relative to the slot start.) Planes start on 256-byte boundaries. A full real-model split
is `40 * (251674624 + 201342976)` = 18120704000 bytes (16.9 GiB) plus MTP when the base has it; one layer is
453017600 bytes. Rebuilding the base blob from `hi + scale + bias` and `lo` reproduces the base's
`stride`-byte expert blob exactly, padding included.

The v2 hi tensor ranges occur in order `hi`, `scale`, `bias`, `scale_max`, `bias_max`, first for
`gate_up`, then `down`. Every hi range starts on a 256-byte boundary; lo ranges are concatenated.
For the same model:

| item | hi record (`record_bytes` 897024, stride 897024) | lo blob (`blob_bytes` 393216, stride 393216) |
|------|--------------------------------------------------|---------------------------------------------|
| gate_up (1024 x 2048) | hi 0 / 524288, scale 524288 / 32768, bias 557056 / 32768, scale_max 589824 / 2048, bias_max 591872 / 2048 | lo 0 / 262144 |
| down (2048 x 512) | hi 593920 / 262144, scale 856064 / 16384, bias 872448 / 16384, scale_max 888832 / 4096, bias_max 892928 / 4096 | lo 262144 / 131072 |

The v2 hi and lo files are 229654528 and 100679680 bytes per layer including header pages. A full
40-layer v2 split is 13213368320 bytes of layer files, plus MTP when present.

## split_manifest.json

Canonical JSON written last (atomic rename), so a directory without it is incomplete. Keys: `format`
(`m1moe-bitplanes`), `format_version`, `complete`, `split_id`, `scope`, `inventory`, `base`, `model`,
`alignment`, `planes` (bit order, decode rules), `geometry`, `files` (`bytes`, `kind`, `sha256` per file),
`layers`, `build` (informational, excluded from identity).

In v2, `geometry` and both layer header JSON objects add `hi_bits: 2`, `lo_bits: 1`,
`scale_format: "u8_superscale"`, and `expert_align: 256` or `16384`. They retain `plane_bits: 2`.
The v2 geometry and hi headers include `scale_max` and `bias_max` tensor ranges; lo headers only
describe the lo ranges. The v2 `planes` object describes `refined` and `hi_only` and has no `exact` rule.
V1 does not gain any of these fields, and its wire layout and `split_id` are unchanged.

In v3, `geometry` and both layer header JSON objects carry `plane_bits: 2`, `hi_bits: 2`, `lo_bits: 1`,
`down_lo_bits: 2`, `scale_format: "f16"` and `expert_align: 16384`. Tensor objects use the v1 key
sets. The `planes` object describes `refined` for gate_up, `exact` for down, and `hi_only` for both.
The manifest adds `gate_up_fit`, with `format: "m1-subq4-store-v1"`, `kind: "affine"`, `bits: 3`, and
`layers`, an object keyed by covered main layer index as a decimal string. Each layer value contains
`q`, `s`, and `b`, the lowercase SHA-256 digests of the complete gate_up `.npy` files.

In v4, `geometry` is the v3 geometry and describes the layers below `fit_layers`. The manifest adds
`fit_layers` and `tail_geometry`, the v1 geometry of the other layers. `gate_up_fit` lists only the
covered layers below `fit_layers`. The `planes` object names which layers each decode rule applies to.

`layers[]` is ordered main layers ascending, then `mtp_00`: `layer`, `mtp`, `slot` (index in this list),
`hi_file`, `lo_file`, `expert_ids` (strictly ascending), `experts_present`, `hi_crc32[]` / `lo_crc32[]`
(CRC32 of each present expert's hi record / lo blob, aligned to `expert_ids`), and the base binding for that
file: `base_file`, `base_file_bytes`, `base_file_sha256`, `base_blob_crc32[]` (aligned to `expert_ids`).

`split_id` is the first 16 bytes of the SHA-256 of the canonical identity (format, version, base `pack_id`,
base manifest SHA-256, scope, bit order, every covered `(layer, mtp, expert_ids)` and the geometry).
V3 and v4 also include the full `gate_up_fit` object in the identity, and v4 adds `fit_layers` and
`tail_geometry`. Every header repeats the ID, so files
from different splits cannot be mixed.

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
                 [--scale-format f16|u8_superscale] [--lo-bits 2|1] [--gate-up-fit DIR [--fit-layers K]]
split.py verify  --pack <base pack dir> --split <split dir>
                 [--experts-per-layer all|N] [--seed S] [--base-sha256] [--gate-up-fit DIR] [--report report.json]
```

`convert` checks each base expert blob against the base manifest CRC32 before use. V1 and v2 read
only the base; v1 also checks the CRC32 of the rebuilt blob before writing. Use
`--scale-format u8_superscale --lo-bits 1` to opt into v2; the default is `--scale-format f16 --lo-bits 2`,
and mixed profiles are rejected. `convert` writes `*.partial`, fsyncs and renames, and refuses a non-empty
`--out`. The disk guard budgets both header pages per layer and the slot strides of present experts plus
`--min-free-gib` (default 50); the command reports logical layer-file bytes, including sparse holes.
A failed run lacks a complete `split_manifest.json`. Layer-file bytes do not depend on `--jobs`.
`--layers` selects main layers (`--with-mtp` adds `mtp_00`); with `--layers all` the MTP file follows
the base. `--experts` makes sparse files (`expert_subset`).
For v3, add `--gate-up-fit DIR` with the default `--scale-format f16 --lo-bits 2`. Both gate_up shape
and expert count must match the base, and each selected main layer must be listed as complete in the
store's `meta.json`. If the base has MTP, select main layers explicitly (for example `--layers 0,1`).
`--gate-up-fit` cannot be used with `--with-mtp` or implicit MTP coverage from `--layers all`.
For v4, add `--fit-layers K` to a `--gate-up-fit` command, with `K` from 1 to one below the base pack's
main layer count. Only the selected layers below `K` need to be complete in the store.

`verify` checks the manifest and base bindings, re-derived geometry and `split_id`, file inventory, each
file header (including version and geometry), selected expert hi/lo CRC32s, record and stride padding,
and zero holes. V1 byte-exactly rebuilds selected base blobs with an independent unpacker. V2 instead
checks the base blob's CRC32 and verifies both bit planes against source nibbles and the compact metadata
against the source F16 groups with independent integer round-to-even arithmetic. V3 verifies down
against the base with the independent unpacker. With `verify --gate-up-fit DIR`, it also checks the
SHA-256 of all covered fitted plane files and uses independent integer rounding and bit extraction
to check selected gate_up payloads. Without the store, it explicitly reports that gate_up payload
was checked only against its CRC32, not against its source. Source checks detect payload changes even
when checksums have been refreshed. V4 runs the v3 checks on the layers below `fit_layers` and the v1
byte-exact rebuild on the others, and reports each with its own expert count.
Exit 0 = all pass, 1 = a check failed, 2 = unusable input.

## C reader (`include/q4_bitplanes.h`)

`q4bp_open` validates the manifest, every file header page, size, kind, `split_id` and the full geometry
before exposing an offset, and never scans payload. Views expose borrowed `pread`-only fds and absolute
ranges: `q4bp_layer` (page-aligned expert regions for mmap), `q4bp_expert` (one hi record, one lo blob,
matrix offsets, stored CRC32s), `q4bp_expert_by_key` / `q4bp_key` (dense key `slot * experts + expert`),
`q4bp_has_expert`, and `q4bp_metadata_bytes`. A v2 hi expert offset need not be page-aligned.
`q4bp_verify_expert` checks stored CRC32s. `q4bp_rebuild_base_expert` and `q4bp_verify_roundtrip` are
exact for v1 records and return `Q4BP_LOSSY` for v2 and v3 records. On v3, `lo_bits` describes gate_up and
`down_lo_bits` describes down; the reader requires the manifest's `gate_up_fit` object but does not open
the fitted store. On v4, `q4bp_info.geometry` is the v3 geometry of the layers below `q4bp_info.fit_layers`;
call `q4bp_layer_geometry(sc, slot)` for the geometry of one slot and pass that to the rebuild calls, which
are exact on the v1 layers. `fit_layers` is 0 for every other version.
`Q4BP_BASE_MISMATCH` means the split was not derived from the given base pack. Inline bit helpers
in `q4_bitplanes.h` define the bit order for shader and CPU ports.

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
