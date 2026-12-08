"""Group-64 affine fake quantisation and tensor classes for the reference search.

The rule is the packer's (`phase1/pack/quant.py`): groups of 64 along the last (contiguous input) dimension, per group
`b = min`, `s = (max - min) / (2^bits - 1)`, both rounded to fp16 *before* the codes are derived,
`q = clamp(rint((w - b) / s), 0, 2^bits - 1)` in fp32 (ties to even), decode `w' = q * s + b` in fp32. A group whose fp16
scale is zero stores `s = 1.0` and keeps the codes the formula gives (the bias already holds the group minimum).
`tests/test_quant_parity.py` pins this module bit-for-bit against the packer when the packer is present.

Class membership mirrors the packer's `classify`; the engram tables are classified here because they are
streamed by row and never appear as one tensor in the packer's name table.
"""
from __future__ import annotations

import re

import torch

GROUP = 64
SEARCH_BITS = (4, 5, 6, 8)

CLASSES = (
    'embedding', 'lm_head', 'router', 'shared_expert', 'hyper_connections', 'deltanet_proj',
    'deltanet_ab', 'attn_proj', 'indexer', 'engram_fusion', 'engram_table', 'mtp_fc',
)
# Classes the HF text forward exercises. `mtp_fc` belongs to the multi-token-prediction head that is never run by
# the text model's forward, so it has no logits to measure against.
SEARCHABLE = tuple(c for c in CLASSES if c != 'mtp_fc')

_BLOCK_CLASS = {
    'mlp.gate.weight': 'router',
    'mlp.shared_expert.gate_proj.weight': 'shared_expert',
    'mlp.shared_expert.up_proj.weight': 'shared_expert',
    'mlp.shared_expert.down_proj.weight': 'shared_expert',
    'mlp.shared_expert_gate.weight': 'shared_expert',
    'linear_attn.in_proj_qkv.weight': 'deltanet_proj',
    'linear_attn.in_proj_z.weight': 'deltanet_proj',
    'linear_attn.out_proj.weight': 'deltanet_proj',
    'linear_attn.in_proj_a.weight': 'deltanet_ab',
    'linear_attn.in_proj_b.weight': 'deltanet_ab',
    'self_attn.q_proj.weight': 'attn_proj',
    'self_attn.k_proj.weight': 'attn_proj',
    'self_attn.v_proj.weight': 'attn_proj',
    'self_attn.o_proj.weight': 'attn_proj',
    'self_attn.indexer.index_qk_proj.weight': 'indexer',
    'ple.key_proj.weight': 'engram_fusion',
    'ple.value_proj.weight': 'engram_fusion',
    'ple.ple_embedding.ngram_embedding.weight': 'engram_table',
}
for _hc in ('attn_hyper_connection', 'mlp_hyper_connection'):
    for _t in ('input_mix_weight_down', 'input_mix_weight_up', 'block_inject_weight'):
        _BLOCK_CLASS[f'{_hc}.{_t}.weight'] = 'hyper_connections'

_LAYER = re.compile(r'^(?:model\.language_model\.layers|mtp\.layers)\.(\d+)\.(.+)$')
_NGRAM_SHARD = re.compile(r'^(.*\.ngram_embedding)\.shard_\d+\.weight$')
_MIXER = re.compile(r'^(?:model\.language_model|mtp)\.hyper_connection_mixer\.'
                    r'(input_mix_weight_down|input_mix_weight_up)\.weight$')


def classify(name: str) -> str | None:
    """Class of a checkpoint tensor name (`layers.N.` names; `ngram_embedding.shard_K.weight` count as the table).

    None means the tensor is never quantised (norms, convolutions, recurrence constants, routed experts, vision).
    """
    if name == 'model.language_model.embed_tokens.weight':
        return 'embedding'
    if name == 'lm_head.weight':
        return 'lm_head'
    if name in ('mtp.fc_embedding.weight', 'mtp.fc_hidden.weight'):
        return 'mtp_fc'
    if _MIXER.match(name):
        return 'hyper_connections'
    shard = _NGRAM_SHARD.match(name)
    if shard:
        name = shard.group(1) + '.weight'
    m = _LAYER.match(name)
    if m:
        return _BLOCK_CLASS.get(m.group(2))
    return None


def classify_layer_param(name: str) -> str | None:
    """Class of a parameter name inside one decoder layer module (`mlp.gate.weight`, `linear_attn.out_proj.weight`)."""
    return _BLOCK_CLASS.get(name)


def quantize_affine(w: torch.Tensor, bits: int):
    """w[..., K] (any float dtype, K % 64 == 0) -> (q uint8 [..., K], scale fp16 [..., K/64], bias fp16 [..., K/64])."""
    if bits not in (4, 5, 6, 8):
        raise ValueError(f'bits {bits} not in {SEARCH_BITS}')
    k = w.shape[-1]
    if k % GROUP:
        raise ValueError(f'last dimension {k} is not a multiple of {GROUP}')
    levels = (1 << bits) - 1
    g = w.detach().to(torch.float32).reshape(*w.shape[:-1], k // GROUP, GROUP)
    mn = g.amin(dim=-1, keepdim=True)
    mx = g.amax(dim=-1, keepdim=True)
    bias16 = mn.to(torch.float16)
    scale16 = ((mx - mn) / levels).to(torch.float16)
    if not (torch.isfinite(bias16).all() and torch.isfinite(scale16).all()):
        raise ValueError('non-finite value or fp16 overflow in group statistics')
    scale16 = torch.where(scale16 == 0, torch.ones_like(scale16), scale16)
    q = torch.round((g - bias16.to(torch.float32)) / scale16.to(torch.float32)).clamp_(0, levels)
    return q.to(torch.uint8).reshape(w.shape), scale16.squeeze(-1), bias16.squeeze(-1)


def dequantize_affine(q: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    k = q.shape[-1]
    g = q.reshape(*q.shape[:-1], k // GROUP, GROUP).to(torch.float32)
    out = g * scale.to(torch.float32).unsqueeze(-1) + bias.to(torch.float32).unsqueeze(-1)
    return out.reshape(q.shape)


_CHUNK_ELEMS = 1 << 26


def fake_quant(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Quantise then dequantise: the fp32 weights the engine would reconstruct. Chunked over dim 0 for big matrices."""
    if w.numel() <= _CHUNK_ELEMS or w.ndim < 2:
        return dequantize_affine(*quantize_affine(w, bits))
    out = torch.empty(w.shape, dtype=torch.float32)
    rows = max(1, _CHUNK_ELEMS // (w.numel() // w.shape[0]))
    for lo in range(0, w.shape[0], rows):
        out[lo:lo + rows] = dequantize_affine(*quantize_affine(w[lo:lo + rows], bits))
    return out
