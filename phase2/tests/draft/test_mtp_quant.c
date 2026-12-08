/* Loads the real MTP weights, quantizes them with the host packer and prints
 * "<name> <crc32(q|scale|bias)> <bits>" for every packed matrix. test_mtp_quant.py recomputes the
 * same checksums with phase1/pack/quant.py and compares. Usage: test_mtp_quant <mtp dir>
 * Also reports packed/source error stats on stderr. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <zlib.h>

#include "mtp_weights.h"

static uint32_t crc_of(const mtp_matrix *m) {
    const size_t qb = (size_t)m->rows * m->cols * m->bits / 8, sb = (size_t)m->rows * (m->cols / 64) * 2;
    uint32_t c = (uint32_t)crc32(0, m->q, (uInt)qb);
    c = (uint32_t)crc32(c, (const Bytef *)m->scale, (uInt)sb);
    return (uint32_t)crc32(c, (const Bytef *)m->bias, (uInt)sb);
}

static void line(const char *name, const mtp_matrix *m) {
    printf("%s %08x %u\n", name, crc_of(m), m->bits);
}

int main(int argc, char **argv) {
    if (argc != 2) return fprintf(stderr, "usage: %s <mtp dir>\n", argv[0]), 2;
    mtp_weights w;
    char err[256];
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    if (mtp_weights_load(argv[1], &w, err, sizeof err)) return fprintf(stderr, "load failed: %s\n", err), 1;
    clock_gettime(CLOCK_MONOTONIC, &b);
    fprintf(stderr, "load+quantize %.2f s, resident %zu B, experts %zu B\n",
            (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9, w.resident_bytes, w.expert_bytes);
    const mtp_model *m = &w.packed;
    line("mtp.fc_embedding.weight", &m->fc_embedding);
    line("mtp.fc_hidden.weight", &m->fc_hidden);
    line("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", &m->attn_hc.down);
    line("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", &m->attn_hc.up);
    line("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", &m->attn_hc.inject);
    line("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", &m->mlp_hc.down);
    line("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", &m->mlp_hc.up);
    line("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", &m->mlp_hc.inject);
    line("mtp.hyper_connection_mixer.input_mix_weight_down.weight", &m->head_hc.down);
    line("mtp.hyper_connection_mixer.input_mix_weight_up.weight", &m->head_hc.up);
    line("mtp.layers.0.self_attn.q_proj.weight", &m->q);
    line("mtp.layers.0.self_attn.k_proj.weight", &m->k);
    line("mtp.layers.0.self_attn.v_proj.weight", &m->v);
    line("mtp.layers.0.self_attn.o_proj.weight", &m->o);
    line("mtp.layers.0.self_attn.indexer.index_qk_proj.weight", &m->index_qk);
    line("mtp.layers.0.mlp.gate.weight", &m->router);
    line("mtp.layers.0.mlp.shared_expert.gate_proj.weight", &m->shared_gate);
    line("mtp.layers.0.mlp.shared_expert.up_proj.weight", &m->shared_up);
    line("mtp.layers.0.mlp.shared_expert.down_proj.weight", &m->shared_down);
    line("mtp.layers.0.mlp.shared_expert_gate.weight", &m->shared_router);
    /* raw norms: crc of the bytes in the resident arena must equal the source bytes */
    const mtp_vec pk[] = {m->norm_embedding, m->norm_hidden, m->attn_hc.norm, m->mlp_hc.norm, m->head_hc.norm,
                          m->q_norm, m->k_norm, m->index_q_norm, m->index_k_norm};
    const mtp_vec sr[] = {w.source.norm_embedding, w.source.norm_hidden, w.source.attn_hc.norm, w.source.mlp_hc.norm,
                          w.source.head_hc.norm, w.source.q_norm, w.source.k_norm, w.source.index_q_norm,
                          w.source.index_k_norm};
    for (size_t i = 0; i < sizeof pk / sizeof pk[0]; i++)
        if (pk[i].n != sr[i].n || memcmp(pk[i].w, sr[i].w, (size_t)pk[i].n * 2)) {
            fprintf(stderr, "raw norm %zu differs from the source bytes\n", i);
            return 1;
        }
    static const int ids[] = {0, 1, 137, 255};
    for (size_t i = 0; i < sizeof ids / sizeof ids[0]; i++) {
        char name[96];
        snprintf(name, sizeof name, "expert.%d.gate_up", ids[i]);
        line(name, &m->gate_up[ids[i]]);
        snprintf(name, sizeof name, "expert.%d.down", ids[i]);
        line(name, &m->down[ids[i]]);
    }
    mtp_weights_free(&w);
    return 0;
}
