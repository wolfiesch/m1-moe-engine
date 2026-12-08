# Option A secondary target: speculative-decode sidecar

Scope: exact greedy verification and rollback interfaces, tests, a feasibility verdict for a baked MTP /
DFlash2 draft, and (below) the native MTP block executed on Metal. No speedup is claimed or projected.

## Verdict

**No compatible baked (ANE) draft exists today, so no ANE draft executor or MIL prototype was staged.**
The native MTP block does run on Metal (section "Native MTP on Metal"); DFlash2 has no executor.

- Native MTP weights are not in the pack. Pack `8efc6d13` has `with_mtp=False`; the 31 `mtp.*` tensors are
  listed under `omitted`. They are staged separately as `mtp.safetensors` (BF16, 1,717,249,536 B, 31 tensors)
  and quantized on the host at load time with the pack's own rules (`mtp_weights.c`, checked against
  `phase1/pack/quant.py`: `test_mtp_quant`, 28 matrices, 0 mismatches).
- DFlash2 is a separately trained artifact: `RadixArk/Qwen4-35B-A3B-Dflash2`, `model.safetensors`
  790,326,352 B (recorded from the HF tree API in `phase0/results/m4-baseline/raw/splash_feasibility.json`).
  It is not on disk, no digest is recorded, and `qwen4exp.cpp` carries only the layer-input hook for it
  (`t_layer_inp`, lines 344-356, 505-511). `sd_draft_check` refuses a draft whose `target_identity` differs
  from the target's or whose `artifact_sha256` is not 64 lowercase hex digits. There is no substitution of
  one draft for another.
- A strictly baked whole-block MTP is not representable (below). The executable deliverable is the
  device-independent verify / commit / rollback layer a real draft plugs into.

## Native MTP on Metal (`src/draft/mtp.{h,m,metal}`, `mtp_draft.h`, `mtp_weights.{h,c}`, `mtp_oracle.{h,c}`)

`Q4MTP` is the blk.40 block: `eh_proj` fusion, one trunk-identical sparse-attention + MoE layer
(`q4_layer_encode`), the head hyper-connection mixer, the target's `lm_head`, full-vocabulary greedy argmax.
Row `p` consumes the target's final residual `h_p` and the embedding of `x_{p+1}` and predicts `x_{p+2}`.
`Q4MTPDraft` (`mtp_draft.h`) is the draft-side protocol: `appendTile` (causal tile, n <= 32), `chainToken`
(<= 8 open rows), `truncateToLength` (a length equal to the current one commits the open chain rows; a
shorter one rolls the speculative KV and indexer state back and rebuilds the kept rows), `resetWithCapacity`.
Every call is synchronous; all errors are returned (no fallback). Embedding and `lm_head` are read in place from the target's resident buffer.

Build needs: `mtp.m`, `mtp_weights.c`, `mtp.metal` in the Metal library next to the trunk kernels (affine,
deltanet, sparse_attn, hc_engram, moe) and the runtime edges kernels, plus `packfmt` and `-lz`.
`mtp_oracle.c` is a CPU double-precision reference used only by the witness.

Witness: `bash phase2/tests/draft/run_mtp.sh [PACK [MTP]]` (builds in a temp dir, GPU, about 45 s;
SKIP when the pack or MTP shard is absent). Final run: 434 checks, 0 failures. Scenarios: real layer-3
hidden rows from fixture `L03` (tile of 7, 3-token chain, accept 1, bit-identical replay over the full
vocabulary); Gaussian hidden at tiles 1/6/32/3, chain, replay-truncate, commit, rollback; error paths and
capacity limits. Every GPU result is compared with the double oracle fed the same packed weights.

Observed against the oracle (kernel tolerance `5e-5` rel_max on activations and logits; worst observed
activation `1.83e-6`, logits `1.05e-6`, so about 27x margin; GPU argmax equals the oracle argmax in every
case and the kernel argmax equals the host argmax of its own logits).

Packed (4b/8b g64) versus BF16 source weights, oracle only, is a different question: logits rel_max
`0.38` on real layer-3 hidden rows (argmax agreement 3 of 4) and `0.33` on Gaussian rows (2 of 4). The
Metal path is faithful to the packed weights; the quantization drift against BF16 is large, and the
acceptance rate of this draft against the target has not been measured.

Wall time, synchronous, includes `lm_head` + argmax, best of 5, shared M5 (run-to-run spread up to about
1.5x at small n): `appendTile` n=1 13.8 ms, n=2 12.6, n=4 16.4, n=8 22.4, n=16 31.7, n=32 51.1;
`chainToken` 13.2 ms best (13.5 mean) over 4-row chains. These are draft-step costs only.

## What was built (`src/draft/`, C11, host only)

| file | contract |
|---|---|
| `spec_verify.[ch]` | `sd_argmax_{f32,f16,bf16,rows}` (first maximum wins, NaN is `SD_ERR_NAN`, row stride honoured, +0/-0 tie); `sd_plan_round` (k = min(requested, remaining-1, room-1)); `sd_verify` / `sd_verify_logits`: emitted tokens are exactly `target[0..m-1]` (accepted drafts, then the target's correction or bonus), truncated at the first EOS or the length limit; verdict carries matched, first mismatch, emitted, keep, pending, stop reason |
| `spec_state.[ch]` | `sd_ledger`: begin / consumed(role) / resolve(keep) / abort over registered components. Each ends as if only its first `min(consumed, keep)` inputs were applied. A failing component aborts the others and leaves the ledger failed (refuses new rounds). Host references: `sd_pos_cache` (positional KV / indexer rows, length reset, optional 0xDD poison of rejected rows) and `sd_rec_state` (recurrent state: snapshot + replay, or per-input checkpoint slots) |
| `spec_loop.[ch]` | `sd_decode`: plan, optional draft `sync`, begin, `propose`, target `verify`, verdict, `resolve(keep)`, emit. `draft == NULL` is plain greedy, chosen by the caller only; a failed callback or ledger error restores committed state and is returned (no fallback) |

Device executors implement `sd_component_ops` over their own buffers and `sd_target.verify` /
`sd_draft.propose`; the same driver then runs unchanged. Draft and target components must be disjoint between
begin and resolve; resolve is the single join point and requires fenced device work.

## Checks (local M5 host, stdlib Python, no numpy)

`TMPDIR=$(mktemp -d) make -C phase2/tests/draft test` (add `CFLAGS="-O1 -g -std=c11 -Wall -Wextra -Werror
-fsanitize=address,undefined"` for the sanitizer build).

- `test_verify`: argmax vs an independent float reference, rotated, with ties at the maximum and signed zeros;
  accept-all / first mismatch at every position / later "lucky" drafts not rescuing a round / EOS inside drafts
  / EOS as bonus / length limit mid-round / context limit / argument errors.
- `test_state`: pos cache and recurrent state (snapshot+replay and checkpoint slots) across (consumed, keep)
  pairs; poison proves rejected rows are never visible; per-role keep clamping, mis-reported counts, a draft
  that never reports, begin/resolve failures, abort, and concurrent draft and target executors on threads.
- `test_loop`: toy target + toy drafts (exact, about 1/4 disagreeing, always different, failing) over a grid
  of k, limits and EOS sets: the stream equals plain greedy through the same driver; the matrix is checked
  to contain matches, rejections and every stop kind; identity/digest gate refuses incompatible drafts with
  nothing emitted; target/draft failures, NaN logits and miscounts leave committed state restored.
- `test_real_logits` via `run_real_logits.py`: 20 real Qwen4 BF16 logit rows
  (`phase2/oracle/results/logits`, per-case sha256 checked first). Expected argmax is computed in Python
  independently; verification rounds are built from real rows (all-accept, mismatch at each position, EOS =
  real argmax of row 1, padded row stride, planted ties and NaN). Prints SKIP if the payload is absent.
  These are target rows only: they say nothing about a draft's acceptance.
- `test_mtp_inventory.py`: 31 tensors, 1,717,249,536 B BF16, names digest `9321ec63...`, expert shapes, one
  full-attention layer, no embed/lm_head inside the group.
- Mutation spot-check (temporary copies, not committed): 13 single-line mutations of verify/state/loop
  (match comparison, bonus cap, EOS break, k clamp, tie rule for f32 and 16-bit, keep rule, restore, slot index,
  replay count, consumed check) each fail at least one test. One (16-bit tie) first survived `test_verify`,
  so a tie-at-maximum case was added.

## MTP inventory and sizes (from `real_tensors.json.gz`, FORMAT.md class rules)

BF16 source 1,717,249,536 B: experts 1,610,612,736 (gate_up [256,1024,2048], down [256,2048,512]);
attention + indexer 57,148,928; hyper-connections 25,346,048; router + shared expert 7,344,128; fusion
`fc_embedding`/`fc_hidden` [2048,2048] and two norms 16,797,696. Default plan packed estimate 494.5 MB
(experts 452,984,832 + 16 KiB header = FORMAT's `mtp_00.bin`; other 41.5 MB = FORMAT's +0.04 GiB resident).

Weight bytes read per MTP step (default plan, 4b/8b g64): attention q/k/v/o 15.3 MB, fusion 8.9 MB, hc 13.4 MB,
indexer 1.4 MB, router 0.6 MB, shared expert 1.8 MB, routed top-8 of 256 experts 14.2 MB (1.77 MB each):
**55.6 MB**, plus the shared `lm_head` 286.1 MB (272.8 MiB, 4b) if every step scores the full vocabulary.

## Structure and dependencies (llama `graph_mtp`, `qwen4exp.cpp` 322-334, 590-683)

Inputs: the committed token (trunk `embed_tokens`) and the trunk's final residual h (hc x H = 8192, hc = 4
streams of 2048) at the previous position. Steps: RMS norm of h (`pre_fc_norm_hidden`, 8192) and of the token
embedding (`pre_fc_norm_embedding`, 2048, repeated across the 4 streams), per-stream concat [2x2048] into the
fusion projection (`fc_embedding`/`fc_hidden`, 2048 outputs), hyper-connection mix, one full-attention QSA layer
with its **own** KV and indexer cache (no recurrent layer), combine, mix, MoE (router top-8 of 256 plus shared
expert), combine; that residual (8192) is the next draft step's h; then a head hyper-connection mix and the
shared `lm_head`. HF modeling ignores `mtp.*`; the repo has no MTP golden.

- Draft token 1 of a round needs the trunk hidden state at the last committed position: that comes out of the
  previous verify pass, so d1 cannot overlap the verify it depends on. Chained d2.. use the MTP block's own
  output state and are sequential among themselves.
- True overlap needs run-ahead under an all-accept assumption (feed the MTP's own h instead of the trunk's).
  That changes which tokens are proposed, never which tokens are emitted: the verdict emits only target tokens,
  so exactness is independent of the draft. Acceptance of such run-ahead is unmeasured.
- Draft and target positional/recurrent state is disjoint (separate MTP KV + indexer), so concurrent
  begin..resolve windows are legal in the ledger; the MTP cache keeps `min(consumed, keep)` of its own inputs.

## Why a strictly baked whole-block MIL is not available

1. **Weights absent** from the pack (above); nothing local can be baked.
2. **Expert routing is data dependent.** Baked weights are static. Covering top-8 of 256 means either all 256
   experts as 1.61 GB FP16 at 32x the FLOPs, or the experts staying on Metal. Only the dense remainder
   (106.6 MB BF16, about the same in FP16) is a candidate for baking, and it is interleaved with the routed
   MoE and the cache.
3. **Dynamic state**: the QSA layer's KV + indexer cache grows every step; a baked graph needs it as an input
   surface. Phase 0.5 shows dynamic-weight projections passing at S=1..512, but Gate 1 is 0/6 dynamic prefill
   shape/chunk pairs, baked 512x2048 failed at S=1 and 4, and the multi-model load budget is unestablished
   (PLAN.md 153-165).
4. **Shared dependencies**: embedding and `lm_head` are the trunk's (4b packed, 272.8 MiB each); a baked FP16
   head would be about 1.02 GB. ANE evidence so far is FP16 projections only, not 4b group-quantized weights.

## Gated design (to enable a real draft)

1. A compatible artifact with digest and `target_identity` equal to the pack manifest identity (DFlash2
   download, or a pack built `--with-mtp` from the pinned shards plus an MTP golden). Both are blocked here.
2. Kernel-owner hooks the ledger needs:
   - sparse attention cache (`src/kernels/sparse_attn.h`): contiguous append only, header says "no rollback";
     needs a truncate / length reset, plus invalidation of compressed-key blocks incomplete at the new length;
   - DeltaNet: state is updated in place. Per layer 2,097,152 B (fp32 [32,128,128]) + 98,304 B conv =
     2,195,456 B; x30 layers = 65,863,680 B. Either one snapshot per round (65.9 MB copy, replay of the kept
     inputs on a partial keep) or per-input checkpoint slots (65.9 MB x (1+k) slots, no replay).
   - verify pass must export, for each input position, the logits row (or device argmax) and the tap states the
     draft consumes (trunk h for MTP; the layer-input rows for DFlash2).
3. Acceptance must be measured against Metal-only decoding on the same prompts before any speed statement.

## Caveats

- Exactness is relative to the target's verify-pass logits. It equals plain greedy decoding only if the
  verify kernels give the same argmax for a (1+k)-row batch as for single-row steps (batch invariance); near
  ties in BF16 logits are where a mismatch would appear. Not measured here (0 of 20 oracle rows have a tied
  maximum).
- The host tests exercise protocol semantics, not Metal or ANE buffers. No M4, ANE, network or worker was used.
