/* Prints what dflash2_weights.m derived for model.safetensors in `dir`, one line per tensor in
 * file order: name file_offset nbytes rank shape... first-4-bf16-hex. Used by test_weights.py,
 * which compares every field against an independent Python parse of the same header/bytes.
 * Exit 2 + "ERR: ..." on stderr when dflash2_weights_open rejects the directory.
 *   test_weights <dir> [--sha256] */
#import <Foundation/Foundation.h>
#include <stdio.h>
#include <string.h>

#include "../../src/draft/dflash2_weights.h"

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) return 64;
        unsigned flags = 0;
        for (int i = 2; i < argc; i++) {
            if (!strcmp(argv[i], "--sha256")) flags |= DFLASH2_OPEN_VERIFY_SHA256;
        }
        dflash2_weights w;
        char err[512] = "";
        if (dflash2_weights_open(argv[1], flags, &w, err, sizeof err)) {
            fprintf(stderr, "ERR: %s\n", err);
            return 2;
        }
        for (int i = 0; i < DFLASH2_TENSOR_COUNT; i++) {
            const dflash2_tensor *t = dflash2_weights_at(&w, i);
            printf("%s %llu %llu %u", t->name, (unsigned long long)t->file_offset,
                   (unsigned long long)t->nbytes, t->rank);
            for (uint32_t r = 0; r < t->rank; r++) printf(" %llu", (unsigned long long)t->shape[r]);
            printf(" %04x%04x%04x%04x", t->bf16[0], t->bf16[1], t->bf16[2], t->bf16[3]);
            if (dflash2_weights_find(&w, t->name) != t) {
                fprintf(stderr, "ERR: find(%s) mismatch\n", t->name);
                return 3;
            }
            printf("\n");
        }
        /* typed views must alias the same table entries */
        const dflash2_model_weights *m = &w.model;
        if (dflash2_weights_find(&w, "layers.4.mlp.down_proj.weight") != &m->layer[4].down_proj ||
            dflash2_weights_find(&w, "fc.weight") != &m->fc ||
            dflash2_weights_find(&w, "candidate_selector.successor_codebook") != &m->successor ||
            dflash2_weights_find(&w, "layers.0.attention_conv.base_kernel") != &m->layer[0].attn_conv_base ||
            dflash2_weights_find(&w, "no.such.tensor") != NULL) {
            fprintf(stderr, "ERR: typed view mismatch\n");
            return 3;
        }
        dflash2_weights_close(&w);
    }
    return 0;
}
