"""Decode native pack planes with the independent Phase 1 verifier, never the Metal kernel."""
import numpy as np
import torch

from phase1.pack.verify import decode_affine, unpack_codes
from phase1.reference import model as ref
from phase1.reference.st_reader import DTYPES
from phase2.oracle.forward import SparseExperts, SparseRows


def raw(data, dtype, shape):
    # Copy tiny verbatim tensors to writable owned storage, retaining exact BF16/integer values.
    t = torch.frombuffer(bytearray(data), dtype=DTYPES[dtype]).reshape(shape)
    return t.float() if t.is_floating_point() else t


def affine(q, scale, bias, rows, cols, bits):
    packed = np.frombuffer(q, np.uint8).reshape(rows, cols*bits//8)
    scales = np.frombuffer(scale, '<f2').reshape(rows,cols//64)
    biases = np.frombuffer(bias, '<f2').reshape(scales.shape)
    out = np.empty((rows,cols), dtype=np.float32)
    for lo in range(0,rows,128):
        sl = slice(lo,lo+128)
        codes = unpack_codes(packed[sl],bits,cols)
        out[sl] = decode_affine(codes,scales[sl],biases[sl])
    return torch.from_numpy(out)


def make_layer(cfg, index, resident, experts, ple):
    """resident: local HF names -> decoded tensors; experts: id -> (interleaved gate/up, down)."""
    layer = ref.build_meta_layer(cfg,index)
    # Remove only the two modules with storage outside resident.bin before strict parameter matching.
    del layer.mlp.experts
    if layer.ple is not None:
        del layer.ple.ple_embedding.ngram_embedding
    layer.load_state_dict(resident,strict=True,assign=True)
    ids = sorted(experts)
    # Reverse the native row interleave into HF's [gate; up] convention before the reference matmul.
    gate_up = [torch.cat((experts[i][0][0::2],experts[i][0][1::2])) for i in ids]
    layer.mlp.experts = SparseExperts(cfg,ids,gate_up,[experts[i][1] for i in ids])
    if layer.ple is not None:
        rows = sorted(ple)
        layer.ple.ple_embedding.ngram_embedding = SparseRows(rows,torch.stack([ple[i] for i in rows]))
    elif ple:
        raise ValueError(f'PLE rows supplied for non-PLE layer {index}')
    if any(t.is_meta for t in (*layer.parameters(), *layer.buffers())):
        raise ValueError('missing materialized reference state')
    return layer.requires_grad_(False).eval()
