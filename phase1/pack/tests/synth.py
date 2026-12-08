"""Scaled-down synthetic Qwen4-35B-A3B checkpoint with the *real* tensor names, dtypes and structure.

Dimensions are shrunk (H=128, I=64, E=8, L=4, 4-way Engram split with the real 128-wide row) so a full
convert + verify cycle runs in seconds, but every code path of the real layout is exercised: three
linear-attention layers and one full-attention layer, the PLE/Engram layer (index 1, ``ple_layer_ids=[2]``)
with the real head-prime and multiplier buffers, MTP and vision tensors, hyper-connection matrices,
1-D/3-D/int64 verbatim tensors, several safetensors shards and a ``.source.json`` receipt.
``real_tensor_table()`` loads the *unscaled* 1466-tensor table captured from the real checkpoint headers
for planner-only tests.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import struct
import zlib
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / 'data'
NUM_SHARDS = 3


def real_config() -> dict:
    return json.loads((DATA / 'config.json').read_text())


def real_tensor_table() -> dict:
    with gzip.open(DATA / 'real_tensors.json.gz', 'rt') as fh:
        return json.load(fh)


def scaled_config() -> dict:
    cfg = real_config()
    cfg['text_config'].update(
        hidden_size=128, moe_intermediate_size=64, num_experts=8, num_experts_per_tok=2, num_hidden_layers=4,
        layer_types=['linear_attention'] * 3 + ['full_attention'], vocab_size=1000, hc_lowrank=64,
        ple_embed_dim=512, heads_per_ngram=2, split_ngram_parts=4, ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=128, ple_layer_ids=[2],
    )
    return cfg


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def spec_tensors(cfg: dict, with_mtp: bool = True, with_vision: bool = True) -> list[tuple[str, str, tuple]]:
    """(name, dtype, shape) for every tensor of the scaled checkpoint, in real naming."""
    t = cfg['text_config']
    H, I, E, L, V = t['hidden_size'], t['moe_intermediate_size'], t['num_experts'], t['num_hidden_layers'], t['vocab_size']
    hc, lr, ped = t['hc_count'], t['hc_lowrank'], t['ple_embed_dim']
    HC = hc * H
    NV, QKV, Z, Q, KV, O, IDX = 8, 256, 128, 256, 64, 128, 64
    n_heads = (t['ngram_size'] - 1) * t['heads_per_ngram']
    dim = ped // n_heads
    shard_rows = _padded_rows(t) // t['split_ngram_parts']
    out: list[tuple[str, str, tuple]] = []

    def add(name, shape, dtype='BF16'):
        out.append((name, dtype, tuple(shape)))

    def hyper(prefix, inject=True):
        if inject:
            add(f'{prefix}.block_inject_weight.weight', (hc, HC))
        add(f'{prefix}.hc_norm.weight', (HC,))
        add(f'{prefix}.input_mix_weight_down.weight', (lr, HC))
        add(f'{prefix}.input_mix_weight_up.weight', (HC, lr))

    def moe(p):
        add(f'{p}.mlp.experts.gate_up_proj', (E, 2 * I, H))
        add(f'{p}.mlp.experts.down_proj', (E, H, I))
        add(f'{p}.mlp.gate.weight', (E, H))
        add(f'{p}.mlp.shared_expert.down_proj.weight', (H, I))
        add(f'{p}.mlp.shared_expert.gate_proj.weight', (I, H))
        add(f'{p}.mlp.shared_expert.up_proj.weight', (I, H))
        add(f'{p}.mlp.shared_expert_gate.weight', (1, H))

    def full_attn(p):
        add(f'{p}.self_attn.indexer.index_qk_proj.weight', (IDX, H))
        add(f'{p}.self_attn.indexer.k_layernorm.weight', (32,))
        add(f'{p}.self_attn.indexer.q_layernorm.weight', (32,))
        add(f'{p}.self_attn.k_norm.weight', (64,))
        add(f'{p}.self_attn.k_proj.weight', (KV, H))
        add(f'{p}.self_attn.o_proj.weight', (H, O))
        add(f'{p}.self_attn.q_norm.weight', (64,))
        add(f'{p}.self_attn.q_proj.weight', (Q, H))
        add(f'{p}.self_attn.v_proj.weight', (KV, H))

    add('lm_head.weight', (V, H))
    add('model.language_model.embed_tokens.weight', (V, H))
    hyper('model.language_model.hyper_connection_mixer', inject=False)
    for layer in range(L):
        p = f'model.language_model.layers.{layer}'
        hyper(f'{p}.attn_hyper_connection')
        hyper(f'{p}.mlp_hyper_connection')
        if t['layer_types'][layer] == 'linear_attention':
            add(f'{p}.linear_attn.A_log', (NV,))
            add(f'{p}.linear_attn.conv1d.weight', (QKV, 1, 4))
            add(f'{p}.linear_attn.dt_bias', (NV,))
            add(f'{p}.linear_attn.in_proj_a.weight', (NV, H))
            add(f'{p}.linear_attn.in_proj_b.weight', (NV, H))
            add(f'{p}.linear_attn.in_proj_qkv.weight', (QKV, H))
            add(f'{p}.linear_attn.in_proj_z.weight', (Z, H))
            add(f'{p}.linear_attn.norm.weight', (64,))
            add(f'{p}.linear_attn.out_proj.weight', (H, Z))
        else:
            full_attn(p)
        moe(p)
        if layer + 1 in t['ple_layer_ids']:
            add(f'{p}.ple.conv1d.weight', (HC, 1, 4))
            add(f'{p}.ple.key_proj.weight', (HC, ped))
            for n in ('norm_conv', 'norm_key', 'norm_query'):
                add(f'{p}.ple.{n}.weight', (HC,))
            add(f'{p}.ple.ple_embedding.layer_multipliers', (t['ngram_size'],), 'I64')
            for s in range(t['split_ngram_parts']):
                add(f'{p}.ple.ple_embedding.ngram_embedding.shard_{s}.weight', (shard_rows, dim))
            add(f'{p}.ple.ple_embedding.ngram_heads_offsets', (n_heads,), 'I64')
            add(f'{p}.ple.ple_embedding.ngram_heads_vocab_sizes', (n_heads,), 'I64')
            add(f'{p}.ple.value_proj.weight', (H, ped))
    if with_mtp:
        add('mtp.fc_embedding.weight', (H, H))
        add('mtp.fc_hidden.weight', (H, H))
        hyper('mtp.hyper_connection_mixer', inject=False)
        p = 'mtp.layers.0'
        hyper(f'{p}.attn_hyper_connection')
        hyper(f'{p}.mlp_hyper_connection')
        full_attn(p)
        moe(p)
        add('mtp.pre_fc_norm_embedding.weight', (H,))
        add('mtp.pre_fc_norm_hidden.weight', (HC,))
    if with_vision:
        add('model.visual.patch_embed.proj.weight', (64, 3, 2, 4, 4))
        add('model.visual.patch_embed.proj.bias', (64,))
        add('model.visual.blocks.0.attn.qkv.weight', (192, 64))
        add('model.visual.blocks.0.attn.qkv.bias', (192,))
    return out


def _model_cfg(t: dict):
    import packfmt
    return packfmt.ModelCfg.from_config({'text_config': t})


def _padded_rows(t: dict) -> int:
    import packfmt
    return packfmt.expected_engram_heads(_model_cfg(t), 0)[2]


def _weights(name: str, shape: tuple) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    x = rng.standard_normal(shape).astype(np.float32) * np.float32(0.02)
    if len(shape) == 1:
        return 1.0 + x
    flat = x.reshape(-1, shape[-1])
    if shape[-1] >= 64 and len(flat) > 4:
        flat *= rng.uniform(0.2, 3.0, size=(len(flat), 1)).astype(np.float32)   # per-row dynamic range
        flat[0] = 0.0                  # all-zero row: degenerate groups (s == 0)
        flat[1, :64] = 0.25            # constant non-zero group
        flat[3, 5] = 40.0              # an outlier stretching its group's scale
    return x


def tensor_bytes(name: str, dtype: str, shape: tuple, cfg: dict) -> bytes:
    if dtype == 'I64':
        import packfmt
        mc = _model_cfg(cfg['text_config'])
        key = name.rsplit('.', 1)[1]
        if key == 'layer_multipliers':
            vals = packfmt.expected_layer_multipliers(mc, 0)
        else:
            sizes, offsets, _ = packfmt.expected_engram_heads(mc, 0)
            vals = sizes if key == 'ngram_heads_vocab_sizes' else offsets
        return np.asarray(vals, dtype='<i8').tobytes()
    return f32_to_bf16(_weights(name, shape)).tobytes()


def write_safetensors(path: Path, tensors: list[tuple[str, str, tuple, bytes]]) -> None:
    header, off = {'__metadata__': {'format': 'pt'}}, 0
    for name, dtype, shape, data in tensors:
        header[name] = {'dtype': dtype, 'shape': list(shape), 'data_offsets': [off, off + len(data)]}
        off += len(data)
    raw = json.dumps(header, separators=(',', ':')).encode()
    raw += b' ' * (-len(raw) % 8)
    with open(path, 'wb') as fh:
        fh.write(struct.pack('<Q', len(raw)))
        fh.write(raw)
        for *_, data in tensors:
            fh.write(data)


def build_source(root: Path, with_mtp: bool = True, with_vision: bool = True, cfg: dict | None = None) -> dict:
    """Write config.json, index, shards and .source.json under root; returns the scaled config."""
    cfg = cfg or scaled_config()
    root.mkdir(parents=True, exist_ok=True)
    spec = spec_tensors(cfg, with_mtp, with_vision)
    names = [f'model-{i + 1:05d}-of-{NUM_SHARDS:05d}.safetensors' for i in range(NUM_SHARDS)]
    shards: dict[str, list] = {n: [] for n in names}
    weight_map, total = {}, 0
    for name, dtype, shape in spec:
        data = tensor_bytes(name, dtype, shape, cfg)
        shard = names[zlib.crc32(name.encode()) % NUM_SHARDS]
        shards[shard].append((name, dtype, shape, data))
        weight_map[name] = shard
        total += len(data)
    receipt = {'repo': 'test/synth-qwen4-scaled', 'revision': '0' * 40, 'files': {}}
    for shard, items in shards.items():
        write_safetensors(root / shard, items)
        raw = (root / shard).read_bytes()
        receipt['files'][shard] = {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
    (root / 'config.json').write_text(json.dumps(cfg, indent=1))
    (root / 'model.safetensors.index.json').write_text(json.dumps(
        {'metadata': {'total_size': total}, 'weight_map': weight_map}, indent=1))
    (root / '.source.json').write_text(json.dumps(receipt, indent=1))
    return cfg
