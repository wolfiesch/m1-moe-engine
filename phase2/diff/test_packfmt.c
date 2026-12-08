#include "../../src/packfmt/packfmt.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    assert(argc == 3 || argc == 4);
    char error[256];
    packfmt *p;
    int rc = packfmt_open(argv[1], &p, error, sizeof error);
    if (rc) fprintf(stderr, "%s\n", error);
    int expected = atoi(argv[2]);
    assert(rc == expected);
    if (rc) {
        assert(!p);
        return 0;
    }
    int damaged = argc == 4 ? atoi(argv[3]) : 0;
    uint8_t id[16];
    assert(packfmt_pack_id(p, id) == PACKFMT_OK && id[0] == 0x01 && id[15] == 0xef);
    packfmt_resident_view r;
    assert(packfmt_resident(p, "weights.mix", &r) == PACKFMT_OK && r.is_affine);
    assert(r.tensor.dtype == Q4_DTYPE_BF16 && r.tensor.rank == 2 && r.tensor.shape[1] == 64);
    assert(r.affine.bits == 5 && r.affine.q.offset == 16384 && r.affine.q.bytes == 40);
    assert(r.affine.scale.offset == 16640 && r.affine.bias.offset == 16896);
    assert(packfmt_verify_resident(&r) == (damaged == 1 ? PACKFMT_CHECKSUM : PACKFMT_OK));
    assert(packfmt_resident(p, "weights.scalar", &r) == PACKFMT_OK && !r.is_affine);
    assert(r.tensor.dtype == Q4_DTYPE_I64 && !r.tensor.rank && r.tensor.range.offset == 17152);
    assert(r.tensor.range.bytes == 8 && packfmt_verify_resident(&r) == PACKFMT_OK);
    assert(packfmt_resident(p, "weights.missing", &r) == PACKFMT_NOT_FOUND);
    packfmt_expert_view e;
    assert(packfmt_expert(p, 1, false, 1, &e) == PACKFMT_OK);
    assert(e.blob.offset == 32768 && e.blob.bytes == 16384);
    assert(e.gate_up.rows == 128 && e.gate_up.cols == 64 && e.gate_up.q.offset == e.blob.offset);
    assert(e.down.q.offset == 37376 && e.down.bias.offset == 39680);
    assert(packfmt_verify_expert(&e) == (damaged == 2 ? PACKFMT_CHECKSUM : PACKFMT_OK));
    assert(packfmt_expert(p, 1, false, 2, &e) == PACKFMT_NOT_FOUND);
    assert(packfmt_expert(p, 1, true, 0, &e) == PACKFMT_NOT_FOUND);
    assert(packfmt_expert(p, 2, false, 0, &e) == PACKFMT_NOT_FOUND);
    packfmt_engram_view n;
    assert(packfmt_engram_row(p, 1, 55, &n) == PACKFMT_OK && n.row.offset == 20344);
    assert(packfmt_engram_row(p, 1, 56, &n) == PACKFMT_OK && n.row.offset == 20480);
    assert(packfmt_engram_row(p, 1, 60, &n) == PACKFMT_OK && n.row.offset == 32768);
    assert(n.is_affine && n.row.bytes == 72 && n.affine.scale.offset == 32832 && n.affine.bias.offset == 32836);
    assert(packfmt_verify_engram_section(&n) == (damaged == 3 ? PACKFMT_CHECKSUM : PACKFMT_OK));
    assert(packfmt_engram_row(p, 1, 120, &n) == PACKFMT_NOT_FOUND);
    assert(packfmt_engram_row(p, 0, 0, &n) == PACKFMT_NOT_FOUND);
    assert(packfmt_engram_row(p, 2, 0, &n) == PACKFMT_NOT_FOUND);
    assert(q4_nibble(0xa3, 0) == 3 && q4_nibble(0xa3, 1) == 10);
    packfmt_close(p);
    return 0;
}
