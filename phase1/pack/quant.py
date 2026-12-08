"""Affine group quantizer and tensor classes for the m1moe-pack format (numpy only).

One quantization rule for every packed matrix (experts, resident weights, Engram rows):

* groups of 64 consecutive elements along the last (contiguous input) dimension;
* per group ``b = min`` and ``s = (max - min) / (2**bits - 1)``, both rounded to fp16 *before*
  the codes are computed, so the decoder sees exactly the values the encoder used;
* ``q = clip(rint((w - b) / s), 0, 2**bits - 1)`` in fp32 (true division, ties to even);
* a degenerate group (fp16(s) == 0) stores ``s = 1.0`` and takes its codes from the same formula (the bias
  already holds the group minimum), so decode stays within the usual bound;
* decode is ``q * s + b`` in fp32.

Codes are packed little endian inside each group: element ``k`` occupies bits
``[k*bits, (k+1)*bits)`` of the group's ``8*bits`` bytes (4-bit: low nibble first).
This is a uniform affine grid; it is not GGUF IQ4_NL (non-linear grid, group 32).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

GROUP = 64
QUANT_BITS = (4, 5, 6, 8)
RAW_BITS = 16  # plan value meaning "store the BF16 source bytes verbatim"
EXPERT_BITS = 4

CLASSES = (
    'embedding', 'lm_head', 'router', 'shared_expert', 'hyper_connections', 'deltanet_proj',
    'deltanet_ab', 'attn_proj', 'indexer', 'engram_fusion', 'engram_table', 'mtp_fc',
)

# Provisional: PLAN's 4-bit resident budget, with the small recurrent/routing classes kept at 8 bit
# until the Phase 1 KL search records a measured frontier per class.
DEFAULT_CLASS_BITS = {
    'embedding': 4, 'lm_head': 4, 'router': 8, 'shared_expert': 4, 'hyper_connections': 8,
    'deltanet_proj': 4, 'deltanet_ab': 8, 'attn_proj': 4, 'indexer': 8, 'engram_fusion': 8,
    'engram_table': 4, 'mtp_fc': 8,
}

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
}
for _hc in ('attn_hyper_connection', 'mlp_hyper_connection'):
    for _t in ('input_mix_weight_down', 'input_mix_weight_up', 'block_inject_weight'):
        _BLOCK_CLASS[f'{_hc}.{_t}.weight'] = 'hyper_connections'

_LAYER = re.compile(r'^(?:model\.language_model\.layers|mtp\.layers)\.(\d+)\.(.+)$')
_MIXER = re.compile(r'^(?:model\.language_model|mtp)\.hyper_connection_mixer\.'
                    r'(input_mix_weight_down|input_mix_weight_up)\.weight$')


def classify(name: str) -> str | None:
    """Plan class of an HF tensor name; None means the tensor is always stored verbatim."""
    if name == 'model.language_model.embed_tokens.weight':
        return 'embedding'
    if name == 'lm_head.weight':
        return 'lm_head'
    if name in ('mtp.fc_embedding.weight', 'mtp.fc_hidden.weight'):
        return 'mtp_fc'
    if _MIXER.match(name):
        return 'hyper_connections'
    m = _LAYER.match(name)
    if m:
        return _BLOCK_CLASS.get(m.group(2))
    return None


def resolve_plan(path: str | Path | None = None) -> dict:
    """Effective per-class bits. Missing classes take the provisional default."""
    classes = dict(DEFAULT_CLASS_BITS)
    plan = {'version': 1, 'group': GROUP, 'provisional': True, 'source': 'default', 'classes': classes}
    if path is None:
        return plan
    raw = json.loads(Path(path).read_text())
    if raw.get('version') != 1 or raw.get('group', GROUP) != GROUP:
        raise ValueError(f'{path}: quant plan must have version 1 and group {GROUP}')
    for key, bits in raw.get('classes', {}).items():
        if key not in CLASSES:
            raise ValueError(f'{path}: unknown quant class {key!r}; known: {", ".join(CLASSES)}')
        if bits not in QUANT_BITS + (RAW_BITS,):
            raise ValueError(f'{path}: class {key!r} bits {bits!r} not in {QUANT_BITS + (RAW_BITS,)}')
        classes[key] = bits
    plan['provisional'] = bool(raw.get('provisional', False))
    plan['source'] = str(path)
    return plan


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def quantize_affine(x: np.ndarray, bits: int):
    """x [..., K] -> (q uint8 [..., K], scale f16 [..., K/64], bias f16 [..., K/64])."""
    if bits not in QUANT_BITS:
        raise ValueError(f'bits {bits} not in {QUANT_BITS}')
    x = np.asarray(x, dtype=np.float32)
    k = x.shape[-1]
    if k % GROUP:
        raise ValueError(f'last dimension {k} is not a multiple of {GROUP}')
    g = x.reshape(*x.shape[:-1], k // GROUP, GROUP)
    levels = (1 << bits) - 1
    mn = g.min(axis=-1)
    mx = g.max(axis=-1)
    with np.errstate(over='ignore'):                       # overflow is detected explicitly below
        bias = mn.astype(np.float16)
        scale = ((mx - mn) / np.float32(levels)).astype(np.float16)
    if not (np.isfinite(mn).all() and np.isfinite(mx).all() and np.isfinite(bias).all()
            and np.isfinite(scale).all()):
        raise ValueError('non-finite value or fp16 overflow in group statistics')
    scale = np.where(scale == 0, np.float16(1.0), scale)
    q = np.rint((g - bias.astype(np.float32)[..., None]) / scale.astype(np.float32)[..., None])
    np.clip(q, 0, levels, out=q)
    return q.astype(np.uint8).reshape(x.shape), scale, bias


def dequantize_affine(q: np.ndarray, scale: np.ndarray, bias: np.ndarray) -> np.ndarray:
    k = q.shape[-1]
    g = q.reshape(*q.shape[:-1], k // GROUP, GROUP).astype(np.float32)
    out = g * scale.astype(np.float32)[..., None] + bias.astype(np.float32)[..., None]
    return out.reshape(q.shape)


def packed_row_bytes(k: int, bits: int) -> int:
    return k * bits // 8


def pack_bits(q: np.ndarray, bits: int) -> np.ndarray:
    """q uint8 [..., K] (codes < 2**bits) -> uint8 [..., K*bits/8]."""
    k = q.shape[-1]
    if k % GROUP:
        raise ValueError(f'last dimension {k} is not a multiple of {GROUP}')
    if bits == 8:
        return np.ascontiguousarray(q)
    if bits == 4:
        return (q[..., 0::2] | (q[..., 1::2] << 4)).astype(np.uint8)
    g = q.reshape(*q.shape[:-1], k // GROUP, GROUP)
    planes = (g[..., None] >> np.arange(bits, dtype=np.uint8)) & 1
    packed = np.packbits(planes.reshape(*g.shape[:-1], GROUP * bits), axis=-1, bitorder='little')
    return packed.reshape(*q.shape[:-1], k * bits // 8)


def unpack_bits(p: np.ndarray, bits: int, k: int) -> np.ndarray:
    if bits == 8:
        return p
    if bits == 4:
        out = np.empty((*p.shape[:-1], k), dtype=np.uint8)
        out[..., 0::2] = p & 15
        out[..., 1::2] = p >> 4
        return out
    g = p.reshape(*p.shape[:-1], k // GROUP, GROUP * bits // 8)
    bit = np.unpackbits(g, axis=-1, bitorder='little').reshape(*g.shape[:-1], GROUP, bits)
    q = (bit << np.arange(bits, dtype=np.uint8)).sum(axis=-1, dtype=np.uint16).astype(np.uint8)
    return q.reshape(*p.shape[:-1], k)
