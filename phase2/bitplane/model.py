"""Packed-target model pieces: every tensor is decoded from the Phase 1 pack, none from the BF16 checkpoint.

The decoder layer, router, attention, hyper-connections and the mixer are the unmodified HF `Qwen4MoeText*` modules,
run in float32. Only two things are replaced, exactly as in the Phase 2 oracle: the routed experts (`MissExperts`,
decoded lazily from `experts/layer_NN.bin`, q4 or hi2 per the miss policy) and the Engram n-gram table
(`PackedRows`, rows decoded from `engram/layer_01.bin`).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from phase1.reference import model as ref

from .miss import MissExperts
from .pack import EngramRows, Pack


class PackedRows(nn.Module):
    """Drop-in for the Engram `nn.Embedding`: decodes exactly the requested rows from the packed table."""

    def __init__(self, table: EngramRows):
        super().__init__()
        self.table = table
        self.weight = torch.empty(0)       # `.device` is read by the HF forward

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).cpu().numpy().astype(np.int64)
        uniq, inverse = np.unique(flat, return_inverse=True)
        rows = self.table.decode(uniq)
        return rows[torch.from_numpy(inverse.astype(np.int64))].reshape(*ids.shape, -1)


def build_layer(cfg, pack: Pack, idx: int) -> nn.Module:
    layer = ref.build_meta_layer(cfg, idx)
    del layer.mlp.experts                               # storage outside resident.bin
    if layer.ple is not None:
        del layer.ple.ple_embedding.ngram_embedding
    layer.load_state_dict(pack.layer_tensors(idx), strict=True, assign=True)
    layer.mlp.experts = MissExperts(cfg, pack.experts(idx))
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = PackedRows(pack.engram(idx))
    elif any(e['layer'] == idx for e in pack.manifest['engram']):
        raise ValueError(f'pack has an engram table for layer {idx}, which has no PLE module')
    if any(p.is_meta for p in layer.parameters()) or any(b.is_meta for b in layer.buffers()):
        raise ValueError(f'layer {idx}: tensors left on the meta device')
    return layer.requires_grad_(False).eval()


def build_mixer(cfg, pack: Pack) -> nn.Module:
    with torch.device('meta'):
        mixer = ref._hf().Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    mixer.load_state_dict(pack.mixer_tensors(), strict=True, assign=True)
    return mixer.requires_grad_(False).eval()
