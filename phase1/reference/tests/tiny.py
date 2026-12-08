"""A tiny random Qwen4-MoE text model written as a checkpoint with the real tensor names, dtypes and shard layout.

Shapes are scaled down but keep every structural property the streaming code depends on: all four layer kinds in the
repeating pattern, one PLE layer, hyper-connections (hc_count 4), shard-split n-gram table (`shard_i.weight`, int64
hash buffers), fused expert tensors, BF16 storage, extra `mtp.*` / `model.visual.*` tensors, and every group-64 quantised
tensor having an input dimension divisible by 64.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

TEXT = dict(
    vocab_size=544, hidden_size=128, num_hidden_layers=4,
    layer_types=['linear_attention'] * 3 + ['full_attention'], full_attention_interval=4,
    hc_count=4, hc_lowrank=64, head_dim=64, num_attention_heads=4, num_key_value_heads=2,
    linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
    linear_conv_kernel_dim=4, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64,
    shared_expert_intermediate_size=64, ple_layer_ids=[2], ngram_size=3, heads_per_ngram=8, ple_embed_dim=1024,
    ngram_vocab_size_base=1009, make_ngram_vocab_size_divisible_by=16, split_ngram_parts=4, ple_conv_kernel_size=4,
    indexer_budget=16, indexer_compress_ratio=4, indexer_head_dim=16, indexer_n_heads=2, indexer_kv_heads=1,
    eos_token_id=3, bos_token_id=3, pad_token_id=None, tie_word_embeddings=False, partial_rotary_factor=0.25,
    rope_parameters={'mrope_interleaved': True, 'mrope_section': [3, 3, 2], 'partial_rotary_factor': 0.25,
                     'rope_theta': 10000.0, 'rope_type': 'default'},
    max_position_embeddings=4096, mtp_num_hidden_layers=0, dtype='bfloat16',
)


def make_config():
    from transformers import Qwen4MoeConfig
    return Qwen4MoeConfig(text_config=dict(TEXT))


def _randomise(model: torch.nn.Module, seed: int):
    """HF init leaves several tensors constant (zero norms, zero PLE conv, uniform dt_bias): make every one matter."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith('A_log'):
                p.copy_(torch.empty(p.shape).uniform_(0.2, 2.0, generator=g).log())
            elif name.endswith('dt_bias'):
                p.copy_(torch.randn(p.shape, generator=g) * 0.5)
            elif name.endswith('norm.weight') or '.hc_norm.' in name or 'norm_' in name or 'layernorm' in name \
                    or name.endswith('q_norm.weight') or name.endswith('k_norm.weight'):
                p.copy_(torch.randn(p.shape, generator=g) * 0.2)
            elif 'conv1d' in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.4)
            elif 'experts' in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.15)
            elif name == 'embed_tokens.weight' or 'ngram_embedding' in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.7)
            else:
                p.copy_(torch.randn(p.shape, generator=g) * 0.12)
            p.copy_(p.to(torch.bfloat16).to(p.dtype))  # the checkpoint is BF16: the model must hold BF16 values


def make_tiny_checkpoint(root: Path, seed: int = 0):
    """Write `root/{config.json,model.safetensors.index.json,model-0000N-of-00002.safetensors}`; return (cfg, model)."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
    root.mkdir(parents=True, exist_ok=True)
    cfg = make_config()
    cfg.save_pretrained(root)
    tc = cfg.get_text_config()
    tc._attn_implementation = 'sdpa'
    tc._experts_implementation = 'eager'
    torch.manual_seed(seed)
    model = hf.Qwen4MoeTextModel(tc).eval()
    _randomise(model, seed)
    g = torch.Generator().manual_seed(seed + 1)
    lm_head = (torch.randn(tc.vocab_size, tc.hidden_size, generator=g) * 0.12).to(torch.bfloat16)
    tensors: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        v = v.detach().clone()
        v = v.to(torch.bfloat16) if v.is_floating_point() else v
        if k.endswith('ngram_embedding.weight'):
            base = k[:-len('weight')]
            parts = tc.split_ngram_parts
            rows = v.shape[0] // parts
            assert rows * parts == v.shape[0]
            for i in range(parts):
                tensors[f'model.language_model.{base}shard_{i}.weight'] = v[i * rows:(i + 1) * rows].contiguous()
        else:
            tensors[f'model.language_model.{k}'] = v.contiguous()
    tensors['lm_head.weight'] = lm_head
    tensors['mtp.fc_hidden.weight'] = torch.randn(128, 128, generator=g).to(torch.bfloat16)
    tensors['model.visual.patch_embed.proj.weight'] = torch.randn(8, 8, generator=g).to(torch.bfloat16)
    names = sorted(tensors)
    half = len(names) // 2
    files = {'model-00001-of-00002.safetensors': names[:half], 'model-00002-of-00002.safetensors': names[half:]}
    weight_map = {}
    for fname, group in files.items():
        save_file({n: tensors[n] for n in group}, str(root / fname), metadata={'format': 'pt'})
        weight_map.update({n: fname for n in group})
    (root / 'model.safetensors.index.json').write_text(json.dumps({'metadata': {}, 'weight_map': weight_map}))
    model.requires_grad_(False)
    return tc, model, lm_head


def tiny_prompts() -> list[dict]:
    """Four synthetic prompts (ids inside the tiny vocab) with eval positions, mixed domains, three flagged for search."""
    g = torch.Generator().manual_seed(7)
    spec = [('p_chat', 'chat', True, 37), ('p_code', 'code', True, 24), ('p_math', 'math', False, 53),
            ('p_long', 'long', True, 71)]
    out = []
    for name, domain, search, n in spec:
        ids = torch.randint(0, TEXT['vocab_size'], (n,), generator=g).tolist()
        pos = list(range(n // 2, n - 1))
        out.append({'name': name, 'domain': domain, 'search': search, 'ids': ids, 'eval_positions': pos[:20],
                    'n_trainable_positions': len(pos), 'has_tools': False})
    return out


def tiny_argv(source, out, *extra: str) -> list[str]:
    return ['--source', str(source), '--out', str(out), '--allow-unpinned-tokenizer', '--rss-limit-gib', '64',
            '--threads', '4', *extra]


SPECIAL_NAMES = (
    '<|endoftext|>', '<|im_start|>', '<|im_end|>', '<|object_ref_start|>', '<|object_ref_end|>', '<|box_start|>',
    '<|box_end|>', '<|quad_start|>', '<|quad_end|>', '<|vision_start|>', '<|vision_end|>', '<|vision_pad|>',
    '<|image_pad|>', '<|video_pad|>', '<tool_call>', '</tool_call>', '<|fim_prefix|>', '<|fim_middle|>',
    '<|fim_suffix|>', '<|fim_pad|>', '<|repo_name|>', '<|file_sep|>', '<tool_response>', '</tool_response>',
    '<think>', '</think>', '<|audio_start|>', '<|audio_end|>', '<tts_pad>', '<tts_text_bos>', '<tts_text_eod>',
    '<tts_text_bos_single>', '<|audio_pad|>',
)
MERGES = (b'th', b'he', b'in', b'er', b'an', b're', b'on', b'at', b'en', b'nd', b'ti', b'es')
TINY_BASE_TOKENS = 256 + len(MERGES)


def write_tiny_tokenizer(root: Path):
    """A synthetic byte-level tiktoken.model (256 bytes + 12 merges = 268 ranks) and the real special-token layout, so
    `Qwen4Tokenizer(root)` gives vocab_size 268 + 276 = 544 = the tiny model's vocabulary."""
    import base64
    root.mkdir(parents=True, exist_ok=True)
    ranks = [bytes([i]) for i in range(256)] + list(MERGES)
    (root / 'tiktoken.model').write_text(''.join(f'{base64.b64encode(t).decode()} {r}\n' for r, t in enumerate(ranks)))
    added = {str(TINY_BASE_TOKENS + i): {'content': n, 'special': True} for i, n in enumerate(SPECIAL_NAMES)}
    (root / 'tokenizer_config.json').write_text(json.dumps({'added_tokens_decoder': added}))
