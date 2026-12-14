/* Estimate of the memory a split-budget run needs besides the expert cache (its "state"), term by term.
 *
 * With `auto` as STATE_MIB the harness reserves this much of the budget and gives the rest to the expert cache, so a
 * term that is too small pushes the peak footprint over the budget and a term that is too large costs cache. Every
 * term below names the allocation it stands for. Sizes that follow from the model dimensions or from a shared helper
 * are computed from them; the few that do not are measured constants, marked as such with how they were measured.
 *
 * Verified on one model (qwen4_moe_text: 40 layers, hidden 2048, 256 experts of intermediate 512) against an
 * allocation trace of every MTLBuffer alive at the footprint peak: the buffer terms sum to 751.5 MiB where the trace
 * lists 751.6 for long_ledger (2,693 tokens) with dense prefill, 332.6 against 332.1 without it, and 181.6 against
 * 181.5 without streaming prefill. For chat_sky (39 tokens) the trace lists 75.3 MiB against 89.9 charged: none of
 * the 14.1 MiB of stream chunk buffers charged was alive at that run's footprint peak. */
#ifndef M1MOE_STATE_ESTIMATE_H
#define M1MOE_STATE_ESTIMATE_H
#import <Foundation/Foundation.h>
#import "../../../src/kernels/moe_cpu_shared.h"
#import "../../../src/kernels/dense_experts.h"
#import "../../../src/kernels/sparse_attn.h"
#import "../../../src/runtime/decoder.h"

enum { STATE_TERMS_MAX = 24 };

typedef struct { const char *name; uint64_t bytes; } state_term;

typedef struct {
    state_term terms[STATE_TERMS_MAX];
    unsigned count;
    uint64_t bufferBytes; /* sum of the terms that are MTLBuffers (or buffer-like allocations) */
    uint64_t hostBytes;   /* sum of the measured allowances for memory outside MTLBuffers */
    uint64_t headroomBytes;
    uint64_t totalBytes;  /* what `auto` reserves: buffers + host allowances + headroom, rounded up to a whole MiB */
} state_estimate;

/* Model dimensions, from config.json's text_config. */
typedef struct {
    uint64_t hidden, hcCount, hcLowrank, expertIntermediate, sharedIntermediate, expertsPerToken;
    uint64_t layers, fullAttentionLayers, attentionHeads, kvHeads, headDim;
    uint64_t indexHeads, indexDim, indexRatio, indexBudget;
    uint64_t linearKeyHeads, linearValueHeads, linearKeyDim, linearValueDim, convKernel;
} state_model;

/* Reads the dimensions from text_config; NO when one is missing or zero. The full-attention layers are counted from
 * layer_types, the list the decoder's binder validates. */
static inline BOOL state_model_from_config(NSDictionary *cfg, state_model *m) {
    struct { NSString *key; uint64_t *field; } keys[] = {
        {@"hidden_size", &m->hidden}, {@"hc_count", &m->hcCount}, {@"hc_lowrank", &m->hcLowrank},
        {@"moe_intermediate_size", &m->expertIntermediate},
        {@"shared_expert_intermediate_size", &m->sharedIntermediate}, {@"num_experts_per_tok", &m->expertsPerToken},
        {@"num_hidden_layers", &m->layers}, {@"num_attention_heads", &m->attentionHeads},
        {@"num_key_value_heads", &m->kvHeads}, {@"head_dim", &m->headDim},
        {@"indexer_n_heads", &m->indexHeads}, {@"indexer_head_dim", &m->indexDim},
        {@"indexer_compress_ratio", &m->indexRatio}, {@"indexer_budget", &m->indexBudget},
        {@"linear_num_key_heads", &m->linearKeyHeads}, {@"linear_num_value_heads", &m->linearValueHeads},
        {@"linear_key_head_dim", &m->linearKeyDim}, {@"linear_value_head_dim", &m->linearValueDim},
        {@"linear_conv_kernel_dim", &m->convKernel},
    };
    for (size_t i = 0; i < sizeof keys / sizeof *keys; ++i) {
        *keys[i].field = [cfg[keys[i].key] respondsToSelector:@selector(unsignedLongLongValue)] ?
            [cfg[keys[i].key] unsignedLongLongValue] : 0;
        if (!*keys[i].field) return NO;
    }
    NSArray *types = cfg[@"layer_types"];
    if (![types isKindOfClass:NSArray.class] || types.count != m->layers) return NO;
    m->fullAttentionLayers = 0;
    for (id type in types) m->fullAttentionLayers += [type isEqual:@"full_attention"];
    return YES;
}

typedef struct {
    uint64_t cap;       /* longest prompt + new tokens: the KV capacity */
    uint64_t maxPrompt; /* longest prompt */
    uint64_t streamM;   /* tokens per streaming-prefill chunk; 0 without streaming prefill */
    BOOL dense;         /* dense (wide) streaming prefill is active */
    uint64_t tileLimit; /* --target-tile-limit */
    BOOL rollback;      /* one shared native transaction snapshot, independent of prefix checkpoints */
    BOOL taps;          /* the draft's target taps are captured during prefill */
    BOOL cpuZ;          /* the DeltaNet z product of long chunks runs on the CPU (q4_decoder_stream_cpu_z_enabled) */
    BOOL cpuRouted;    /* largest routed experts share the CPU worker with the shared expert */
} state_run;

/* ---- Measured constants. Each is exact bytes (or MiB) read off the allocation trace of the long_ledger run
 * (2693 tokens, dense prefill) unless its comment says otherwise. ---- */

/* Bytes per row of one Phase 1 tile (B rows) of streaming prefill, summed over the buffers it allocates: the HC-mix,
 * router/shared-expert and DeltaNet workspaces, the premixed/pre-block/inject rows. Linear in B: the same 254,496
 * bytes per row at B = 32 (no dense prefill) and B = 512 (dense). */
static const uint64_t StateTileRowBytes = 254496;
/* Everything else that is small and constant: the bit cache, the logit/embedding edges, PLE tables and the part of the
 * layer reset buffers that is not DeltaNet state (the long_ledger and chat_sky traces: 6.6 MiB, rounded up). */
static const uint64_t StateSmallBuffersBytes = 7ull << 20;
/* Tile rows (--target-tile-limit) the traces behind StateSmallBuffersBytes ran with, and the cost of each row beyond
 * them that is not in the sparse caches: the shared bind scratch and the decoder residuals, carried over from the
 * earlier estimate (878,708 bytes per row minus the caches' 496,640). Not re-measured: only tile limit 5 was run. */
static const uint64_t StateTraceTileRows = 5;
static const uint64_t StateTileExtraRowBytes = 382068;

/* ---- Memory outside MTLBuffers. State at the footprint peak (peak footprint minus the budget the cache and trunk
 * were given) minus the buffer terms above, on untraced runs with the expert cache full. It is not attributed to
 * anything: footprint(1) and vmmap(1) could not be run here, and the allocation trace shows every MTLBuffer alive at
 * the peak, so it is memory the driver, frameworks and process hold that the trace does not list. It is also net of
 * buffer pages that are not yet touched at the peak. Measured on one model and machine, with --target-tile-limit 5;
 * each allowance is the largest value seen, rounded up, so a run it does not cover can exceed it. ---- */

/* Runs without dense prefill: 77.1 MiB (chat_sky, 39 tokens), 85.5 (long_ledger, --no-target-dense-prefill), 91.1 and
 * 92.4 (chat_sky and long_ledger, --no-target-stream-prefill). Main b2dc93e, before the blocked router projection of
 * fe4d6d9, gave the same states within 0.7 MiB. chat_sky's is lower only because none of the 14.1 MiB of stream chunk
 * buffers charged was alive at its peak. */
#define STATE_HOST_MIB 93.0
/* Runs with dense prefill, per streamed chunk of M tokens: 113.7 to 115.9 MiB at M = 424, 110.0 to 111.8 at 454, 131.6
 * at 913 and 192.8 to 196.3 at 2,693 (across repeats and builds); the envelope is DENSE_BASE + DENSE_PER_TOKEN * M,
 * with 3 to 9 MiB to spare at those points. The intercept
 * is a fit, not a quantity: it includes the 20 MiB that fe4d6d9 added to long_ledger's peak (9,209 to 9,210 MiB on main
 * b2dc93e, 9,229 to 9,230 with the router), whose mechanism was not found: the allocation trace lists the same buffers
 * with and without it, and the footprint rises by that much when the first blocked router dispatch runs. */
#define STATE_HOST_DENSE_BASE_MIB 104.0
#define STATE_HOST_DENSE_PER_TOKEN_MIB 0.036
/* Margin kept below the budget on top of everything above. The peak varied by at most 3.4 MiB between repeats of the
 * same run; the rest is for runs the allowances were not measured on (other prompt lengths, --target-tile-limit,
 * heavyExact, other models). */
#define STATE_HEADROOM_MIB 32.0

static inline void state_add(state_estimate *e, const char *name, uint64_t bytes) {
    if (e->count < STATE_TERMS_MAX) e->terms[e->count++] = (state_term){name, bytes};
    e->bufferBytes += bytes;
}

static inline uint64_t state_mib(double mib) { return (uint64_t)(mib * 1048576.0 + 0.5); }

/* Q4Decoder opens a transaction for batched verification and for guarded split
 * appends. Heavy recovery shares the same arena. Causal drafts only append. */
static inline BOOL state_needs_rollback(const q4_decoder_options *options, BOOL speculative) {
    return options->heavyExact || (speculative && !options->commitOnlyLo2) ||
           (options->expertMode == Q4DecoderExpertSplitExact && !options->forceExactSplit);
}

static inline void state_add_deltanet(state_estimate *e, state_model m, BOOL rollback) {
    const uint64_t f = sizeof(float);
    /* DeltaNet: one recurrent matrix and one conv window per non-full-attention layer (+ the rollback copies). */
    const uint64_t deltaLayerBytes = (m.linearValueHeads * m.linearKeyDim * m.linearValueDim +
                                      (2 * m.linearKeyHeads * m.linearKeyDim + m.linearValueHeads * m.linearValueDim) *
                                          (m.convKernel - 1)) * f;
    const uint64_t deltaLayers = m.layers - m.fullAttentionLayers;
    state_add(e, "deltanet_state", deltaLayers * deltaLayerBytes);
    if (rollback) state_add(e, "deltanet_rollback_snapshots", deltaLayers * deltaLayerBytes);
}

static inline state_estimate state_estimate_compute(state_model m, state_run r) {
    state_estimate e = {0};
    const uint64_t f = sizeof(float);
    state_add_deltanet(&e, m, r.rollback);
    state_add(&e, "small_buffers", StateSmallBuffersBytes);

    /* Sparse-attention caches, one per full-attention layer, sized for `cap` tokens and a tile of tileLimit rows:
     * K and V, the pooled index blocks, the tile's gated queries and index scratch, and the index tail. */
    const uint64_t tile = MIN(r.tileLimit, r.cap);
    const uint64_t kvWords = m.kvHeads * m.headDim, queryWords = m.attentionHeads * m.headDim;
    const uint64_t blocks = r.cap / m.indexRatio;
    const uint64_t sparseStart = (m.indexBudget / m.indexRatio + 1) * m.indexRatio - 1;
    const uint64_t cacheSparseRows = sparseStart < r.cap ? MIN(tile, r.cap - sparseStart) : 0;
    const uint64_t cacheBytes = 2 * r.cap * kvWords * f + blocks * m.indexDim * f +
                                tile * (3 * queryWords + m.indexDim) * f + MIN(r.cap, m.indexRatio - 1) * m.indexDim * f +
                                cacheSparseRows * (m.indexHeads * m.indexDim + blocks + m.indexBudget / m.indexRatio) * f;
    state_add(&e, "sparse_attention_caches", m.fullAttentionLayers * cacheBytes);
    if (tile > StateTraceTileRows) state_add(&e, "tile_extra_rows", (tile - StateTraceTileRows) * StateTileExtraRowBytes);

    if (r.streamM) {
        const uint64_t M = r.streamM, B = MIN(M, r.dense ? 512ull : 32ull);
        const uint64_t assignments = MIN(1536ull, M * m.expertsPerToken);
        const uint64_t stored = r.dense ? q4_dense_storage_rows(assignments) : assignments;
        /* appendStreaming's chunk buffers: HC stream, MLP input, MoE output, injection, top-k, token IDs; the compacted
         * expert activations and down outputs. */
        state_add(&e, "stream_chunk_rows", M * ((m.hcCount * m.hidden + 2 * m.hidden + m.hcCount) * f +
                                                 m.expertsPerToken * 2 * sizeof(uint32_t) + sizeof(uint32_t)));
        state_add(&e, "stream_expert_compact", stored * (m.expertIntermediate + m.hidden) * f);
        /* The five tapped layers' outputs for the chunk, kept for the draft. */
        if (r.taps) state_add(&e, "stream_taps", Q4_DFLASH2_TAP_COUNT * M * m.hidden * f);
        state_add(&e, "stream_tile_scratch", B * StateTileRowBytes);
        /* The shared sparse-attention scratch is created for the whole prompt: queries per tile row, then the index
         * scores and selection for the rows past the sparse start. */
        const uint64_t len = r.maxPrompt, scratchBlocks = len / m.indexRatio;
        const uint64_t scratchSparseRows = sparseStart < len ? MIN(B, len - sparseStart) : 0;
        state_add(&e, "stream_sparse_scratch",
                  B * (3 * queryWords + m.indexDim) * f +
                      scratchSparseRows * (m.indexHeads * m.indexDim + scratchBlocks + m.indexBudget / m.indexRatio) * f);
        if (r.dense) {
            const moe_shape shape = {(q4_u32)m.hidden, (q4_u32)m.expertIntermediate, (q4_u32)m.sharedIntermediate, 0};
            state_add(&e, "dense_experts", q4_dense_experts_bytes(shape, stored));
            /* Dense prefill expands one layer's attention projections to FP32 in a buffer that grows to the largest layer
             * set once, at the first layer: a DeltaNet layer's qkv, z, out and the a/b gate projections (33,685,504
             * floats), larger than a full-attention layer's. */
            state_add(&e, "dense_affine_expand",
                      m.hidden * (2 * m.linearKeyHeads * m.linearKeyDim + 3 * m.linearValueHeads * m.linearValueDim +
                                  2 * m.linearValueHeads) * f);
            /* Decoded HC mix weights of one layer (attention and MLP): (2 * lowrank + hc) rows of hc * hidden. */
            state_add(&e, "dense_hc_mix_weights", 2 * (2 * m.hcLowrank + m.hcCount) * (m.hcCount * m.hidden) * f);
            state_add(&e, "dense_shared_expert_fp32", 3 * m.hidden * m.sharedIntermediate * f);
            /* A chunk of Q4_DECODER_STREAM_CPU_Z_MIN_TOKENS or more tokens keeps the attention mixes, their injection
             * rows and the z products of a DeltaNet layer in shared buffers for the CPU. */
            if (r.cpuZ && M >= Q4_DECODER_STREAM_CPU_Z_MIN_TOKENS)
                state_add(&e, "stream_cpu_z", M * (m.hidden + m.linearValueHeads * m.linearValueDim + m.hcCount) * f);
            /* The CPU shared expert: its output and sigmoid gate for every row, and the host scratch of one block. */
            state_add(&e, "stream_cpu_shared_out", M * (m.hidden + 1) * f);
            state_add(&e, "stream_cpu_shared_scratch", moe_cpu_shared_scratch_floats((q4_u32)m.sharedIntermediate) * f);
            if (r.cpuRouted)
                state_add(&e, "stream_cpu_routed", moe_cpu_routed_floats(M, m.hidden, m.expertIntermediate) * f);
            /* Wide attention tiles: the stacked score matrix, whose rows reach the keys up to the end of the last
             * chunk, and the tile's packed queries and outputs. */
            state_add(&e, "dense_attention_scratch",
                      q4_sparse_attn_dense_score_words((q4_u32)len, (q4_u32)B) * f + 2 * B * queryWords * f);
        }
        e.hostBytes = state_mib(r.dense ? STATE_HOST_DENSE_BASE_MIB + STATE_HOST_DENSE_PER_TOKEN_MIB * (double)M
                                        : STATE_HOST_MIB);
    } else {
        e.hostBytes = state_mib(STATE_HOST_MIB);
    }
    e.headroomBytes = state_mib(STATE_HEADROOM_MIB);
    e.totalBytes = (e.bufferBytes + e.hostBytes + e.headroomBytes + (1ull << 20) - 1) >> 20 << 20;
    return e;
}
#endif
