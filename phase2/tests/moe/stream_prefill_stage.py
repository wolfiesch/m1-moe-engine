#!/usr/bin/env python3
"""Build a tiny 4-layer synthetic m1moe-pack + exact lo2 split sidecar + fitted v3 sidecar (< 20 MiB total)
for Layer-Major Streaming Prefill parity and I/O testing.

Geometry:
  layers=4 (L0,L1,L2 DeltaNet; L3 SparseAttention; L1 PLE/Engram)
  hidden=512, intermediate=512, shared_intermediate=512, experts=32, topk=8
  vocab=256, hc_count=4, hc_lowrank=64
"""
from __future__ import annotations

import hashlib
import json
import sys
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'phase1' / 'pack'))
sys.path.insert(0, str(REPO / 'phase1' / 'pack' / 'tests'))

import convert
import packfmt
import split as split_mod
import synth


def make_config() -> dict:
    cfg = synth.real_config()
    cfg['text_config'].update(
        hidden_size=512,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        num_experts=32,
        num_experts_per_tok=8,
        num_hidden_layers=4,
        layer_types=['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'],
        vocab_size=256,
        eos_token_id=255,
        max_position_embeddings=1024,
        hc_count=4,
        hc_lowrank=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        indexer_n_heads=2,
        indexer_head_dim=64,
        indexer_kv_heads=1,
        indexer_compress_ratio=4,
        indexer_budget=32,
        ple_embed_dim=512,
        ngram_size=3,
        heads_per_ngram=2,
        split_ngram_parts=4,
        ngram_vocab_size_base=256,
        make_ngram_vocab_size_divisible_by=128,
        ple_conv_kernel_size=4,
        ple_layer_ids=[2],
    )
    return cfg


def spec_tensors(cfg: dict) -> list[tuple[str, str, tuple]]:
    t = cfg['text_config']
    H, I, E, L, V = t['hidden_size'], t['moe_intermediate_size'], t['num_experts'], t['num_hidden_layers'], t['vocab_size']
    hc, lr, ped = t['hc_count'], t['hc_lowrank'], t['ple_embed_dim']
    HC = hc * H
    KH, VH, KD, VD = t['linear_num_key_heads'], t['linear_num_value_heads'], t['linear_key_head_dim'], t['linear_value_head_dim']
    QKV = 2 * KH * KD + VH * VD
    Z = VH * VD
    Q = 2 * t['num_attention_heads'] * t['head_dim']
    KV = t['num_key_value_heads'] * t['head_dim']
    O = t['num_attention_heads'] * t['head_dim']
    IDX = (t['indexer_n_heads'] + 1) * t['indexer_head_dim']
    n_heads = (t['ngram_size'] - 1) * t['heads_per_ngram']
    dim = ped // n_heads
    mc = packfmt.ModelCfg.from_config(cfg)
    shard_rows = packfmt.expected_engram_heads(mc, 0)[2] // t['split_ngram_parts']
    out: list[tuple[str, str, tuple]] = []

    def add(name, shape, dtype='BF16'):
        out.append((name, dtype, tuple(shape)))

    def hyper(prefix, inject=True):
        if inject:
            add(f'{prefix}.block_inject_weight.weight', (hc, HC))
        add(f'{prefix}.hc_norm.weight', (HC,))
        add(f'{prefix}.input_mix_weight_down.weight', (lr, HC))
        add(f'{prefix}.input_mix_weight_up.weight', (HC, lr))

    add('lm_head.weight', (V, H))
    add('model.language_model.embed_tokens.weight', (V, H))
    hyper('model.language_model.hyper_connection_mixer', inject=False)
    for layer in range(L):
        p = f'model.language_model.layers.{layer}'
        hyper(f'{p}.attn_hyper_connection')
        hyper(f'{p}.mlp_hyper_connection')
        if t['layer_types'][layer] == 'linear_attention':
            add(f'{p}.linear_attn.A_log', (VH,))
            add(f'{p}.linear_attn.conv1d.weight', (QKV, 1, t['linear_conv_kernel_dim']))
            add(f'{p}.linear_attn.dt_bias', (VH,))
            add(f'{p}.linear_attn.in_proj_a.weight', (VH, H))
            add(f'{p}.linear_attn.in_proj_b.weight', (VH, H))
            add(f'{p}.linear_attn.in_proj_qkv.weight', (QKV, H))
            add(f'{p}.linear_attn.in_proj_z.weight', (Z, H))
            add(f'{p}.linear_attn.norm.weight', (VD,))
            add(f'{p}.linear_attn.out_proj.weight', (H, Z))
        else:
            add(f'{p}.self_attn.indexer.index_qk_proj.weight', (IDX, H))
            add(f'{p}.self_attn.indexer.k_layernorm.weight', (t['indexer_head_dim'],))
            add(f'{p}.self_attn.indexer.q_layernorm.weight', (t['indexer_head_dim'],))
            add(f'{p}.self_attn.k_norm.weight', (t['head_dim'],))
            add(f'{p}.self_attn.k_proj.weight', (KV, H))
            add(f'{p}.self_attn.o_proj.weight', (H, O))
            add(f'{p}.self_attn.q_norm.weight', (t['head_dim'],))
            add(f'{p}.self_attn.q_proj.weight', (Q, H))
            add(f'{p}.self_attn.v_proj.weight', (KV, H))
        add(f'{p}.mlp.experts.gate_up_proj', (E, 2 * I, H))
        add(f'{p}.mlp.experts.down_proj', (E, H, I))
        add(f'{p}.mlp.gate.weight', (E, H))
        add(f'{p}.mlp.shared_expert.down_proj.weight', (H, I))
        add(f'{p}.mlp.shared_expert.gate_proj.weight', (I, H))
        add(f'{p}.mlp.shared_expert.up_proj.weight', (I, H))
        add(f'{p}.mlp.shared_expert_gate.weight', (1, H))
        if layer + 1 in t['ple_layer_ids']:
            add(f'{p}.ple.conv1d.weight', (HC, 1, t['ple_conv_kernel_size']))
            add(f'{p}.ple.key_proj.weight', (HC, ped))
            for n in ('norm_conv', 'norm_key', 'norm_query'):
                add(f'{p}.ple.{n}.weight', (HC,))
            add(f'{p}.ple.ple_embedding.layer_multipliers', (t['ngram_size'],), 'I64')
            for s in range(t['split_ngram_parts']):
                add(f'{p}.ple.ple_embedding.ngram_embedding.shard_{s}.weight', (shard_rows, dim))
            add(f'{p}.ple.ple_embedding.ngram_heads_offsets', (n_heads,), 'I64')
            add(f'{p}.ple.ple_embedding.ngram_heads_vocab_sizes', (n_heads,), 'I64')
            add(f'{p}.ple.value_proj.weight', (H, ped))
    return out


def small_weights(name: str, shape: tuple) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    if len(shape) == 1:
        # Keep norm weights near 0 (effective scale = 1 + w) and A_log modest so activations stay well-scaled.
        if name.endswith('A_log'):
            return rng.uniform(-1.5, -0.5, size=shape).astype(np.float32)
        return (rng.standard_normal(shape) * 0.05).astype(np.float32)
    # Use a slightly skewed router scale so some experts are hot and others cold (realistic routing diversity).
    scale = 0.08 if name.endswith('mlp.gate.weight') else 0.03
    x = (rng.standard_normal(shape) * scale).astype(np.float32)
    if name.endswith('mlp.gate.weight'):
        # Gently bias lower experts so routing has both hot experts and broad tail coverage across 32 experts.
        bias = np.linspace(0.06, -0.06, shape[0], dtype=np.float32)[:, None]
        x = x + bias * 0.3
    return x


def write_fit(fit_dir: Path, cfg: dict) -> None:
    """A 3-bit gate_up store with arbitrary codes: the prefill test compares decode paths, not quality."""
    t = cfg['text_config']
    shape = (t['num_experts'], 2 * t['moe_intermediate_size'])
    layers = list(range(t['num_hidden_layers']))
    fit_dir.mkdir()
    for layer in layers:
        rng = np.random.default_rng(1000 + layer)
        lo, hi = (rng.integers(0, 8, (*shape, t['hidden_size'] // 2), dtype=np.uint8) for _ in range(2))
        scale = rng.uniform(0.004, 0.012, (*shape, t['hidden_size'] // split_mod.GROUP)).astype('<f2')
        planes = {'q': lo | hi << 4, 's': scale, 'b': (-3.5 * scale).astype('<f2')}
        for key, value in planes.items():
            np.save(fit_dir / f'layer_{layer:02d}.gate_up.{key}.npy', value)
    (fit_dir / 'meta.json').write_text(json.dumps({
        'format': split_mod.FIT_FORMAT, 'kind': split_mod.FIT_KIND, 'bits': split_mod.FIT_BITS,
        'experts': shape[0], 'tensors': {'gate_up': {'rows': shape[1], 'k': t['hidden_size']}}, 'layers': layers}))


def build_all(out_root: Path) -> None:
    src_dir = out_root / 'source'
    pack_dir = out_root / 'pack'
    split_dir = out_root / 'split'
    cfg = make_config()
    src_dir.mkdir(parents=True, exist_ok=True)
    spec = spec_tensors(cfg)
    shard_name = 'model-00001-of-00001.safetensors'
    tensors = []
    weight_map = {}
    total = 0
    mc = packfmt.ModelCfg.from_config(cfg)
    for name, dtype, shape in spec:
        if dtype == 'I64':
            key = name.rsplit('.', 1)[1]
            if key == 'layer_multipliers':
                vals = packfmt.expected_layer_multipliers(mc, 0)
            else:
                sizes, offsets, _ = packfmt.expected_engram_heads(mc, 0)
                vals = sizes if key == 'ngram_heads_vocab_sizes' else offsets
            data = np.asarray(vals, dtype='<i8').tobytes()
        else:
            data = synth.f32_to_bf16(small_weights(name, shape)).tobytes()
        tensors.append((name, dtype, shape, data))
        weight_map[name] = shard_name
        total += len(data)
    synth.write_safetensors(src_dir / shard_name, tensors)
    raw = (src_dir / shard_name).read_bytes()
    receipt = {
        'repo': 'test/stream-prefill-synth',
        'revision': '0' * 40,
        'files': {shard_name: {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}},
    }
    (src_dir / 'config.json').write_text(json.dumps(cfg, indent=1))
    (src_dir / 'model.safetensors.index.json').write_text(json.dumps(
        {'metadata': {'total_size': total}, 'weight_map': weight_map}, indent=1))
    (src_dir / '.source.json').write_text(json.dumps(receipt, indent=1))
    (out_root / 'config.json').write_text(json.dumps(cfg, indent=1))

    convert.main(['--source', str(src_dir), '--out', str(pack_dir), '--min-free-gib', '0'])
    split_mod.main(['convert', '--pack', str(pack_dir), '--out', str(split_dir), '--layers', 'all', '--min-free-gib', '0'])
    write_fit(out_root / 'fit', cfg)
    split_mod.main(['convert', '--pack', str(pack_dir), '--out', str(out_root / 'split_v3'), '--layers', 'all',
                    '--min-free-gib', '0', '--gate-up-fit', str(out_root / 'fit')])
    split_mod.main(['convert', '--pack', str(pack_dir), '--out', str(out_root / 'split_v4'), '--layers', 'all',
                    '--min-free-gib', '0', '--gate-up-fit', str(out_root / 'fit'), '--fit-layers', '2'])


if __name__ == '__main__':
    build_all(Path(sys.argv[1]))
