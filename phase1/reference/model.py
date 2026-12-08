"""Layer-streaming HF Qwen4-MoE text forward.

Every computation is the transformers `Qwen4MoeText*` module code; this file only decides *when weights exist*:

* one decoder layer at a time is built on the meta device and given real tensors read straight from the safetensors
  shards (`st_reader`), so peak memory is one layer plus the activations, never the checkpoint;
* the `ple_embedding.ngram_embedding` table (160,003,584 x 128 BF16 = 40,960,917,504 bytes, ~38.15 GiB, in 128 shards)
  is never materialised. HF concatenates `shard_0..shard_{N-1}` along dim 0 and looks up rows; `RowSelectEmbedding`
  reads exactly the looked-up rows from the same shards;
* masks, rotary tables, the PLE token handling, the hyper-connection mixer and the `lm_head` follow
  `Qwen4MoeTextModel.forward` / `Qwen4MoeForCausalLM.forward`, with `attention_mask=None`, no cache.

`tests/test_model_equivalence.py` compares this stream against the unmodified HF model, layer by layer.
"""
from __future__ import annotations

import hashlib
import os
import resource
from dataclasses import dataclass

import torch
from torch import nn

from .quant import classify_layer_param, fake_quant
from .st_reader import SafetensorsSource, ShardedRows

LM_PREFIX = 'model.language_model.'
NGRAM_TAIL = 'ple.ple_embedding.ngram_embedding.'


def rss_gib() -> float:
    try:
        with open('/proc/self/statm') as f:
            return int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 2**30
    except OSError:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2**30 if os.uname().sysname == 'Darwin' else peak / 2**20


def _hf():
    from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
    return hf


def load_text_config(source):
    """The text config of a pinned HF directory, with the implementations the golden pins (sdpa attention, the
    reference eager expert loop)."""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(str(source), trust_remote_code=False).get_text_config()
    cfg._attn_implementation = 'sdpa'
    cfg._experts_implementation = 'eager'
    return cfg


def eos_token_id(cfg) -> int:
    eos = cfg.eos_token_id
    return eos[0] if isinstance(eos, list) else eos


class RowSelectEmbedding(nn.Module):
    """Drop-in for `nn.Embedding(padded_rows, dim)` over the shard-concatenated table, reading only requested rows.

    With `fake_bits` the rows are group-64 quantised along `dim` before use: rows are independent, so quantising the
    gathered rows equals quantising the table and gathering.
    """

    def __init__(self, rows: ShardedRows, dtype: torch.dtype, fake_bits: int | None = None):
        super().__init__()
        self.rows = rows
        self.dtype = dtype
        self.fake_bits = fake_bits
        self.weight = torch.empty(0)  # `.device` is read by the HF forward
        self.num_embeddings = rows.num_rows
        self.record = False
        self.last_ids: torch.Tensor | None = None

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if self.record:
            self.last_ids = ids.detach().cpu()
        flat = ids.reshape(-1).cpu()
        uniq, inverse = torch.unique(flat, return_inverse=True)
        w = self.rows.read_rows(uniq)
        w = fake_quant(w, self.fake_bits) if self.fake_bits else w
        return w.to(self.dtype)[inverse].reshape(*ids.shape, -1)


def _to_dtype(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return t.to(dtype) if t.is_floating_point() and t.dtype != dtype else t


def _hash_tensor(h, t: torch.Tensor):
    h.update(memoryview(t.contiguous().view(torch.uint8).numpy()))


@dataclass
class LayerLoad:
    layer: nn.Module
    index: int
    tensor_sha256: dict[str, str]
    ngram_rows: ShardedRows | None


def build_meta_layer(cfg, idx: int) -> nn.Module:
    hf = _hf()
    with torch.device('meta'):
        return hf.Qwen4MoeTextDecoderLayer(cfg, idx)


def _check_ngram_identity(cfg, layer, tensors: dict[str, torch.Tensor]):
    """The checkpoint's hash constants must be what the HF module derives from the config."""
    hf = _hf()
    emb = layer.ple.ple_embedding
    want = {
        'layer_multipliers': hf._build_layer_multipliers(emb.unigram_vocab_size, emb.ngram_size,
                                                          emb.ple_layer_index, emb.seed),
        'ngram_heads_vocab_sizes': torch.tensor(emb.head_vocab_sizes, dtype=torch.long),
        'ngram_heads_offsets': torch.tensor(emb.head_offsets, dtype=torch.long),
    }
    for k, v in want.items():
        got = tensors[f'ple.ple_embedding.{k}']
        if got.shape != v.shape or not torch.equal(got.to(torch.long), v):
            raise ValueError(f'checkpoint ple_embedding.{k} disagrees with the value derived from the config')


def load_layer(src: SafetensorsSource, cfg, idx: int, dtype: torch.dtype, *, ngram_fake_bits: int | None = None,
               hash_tensors: bool = False) -> LayerLoad:
    """Materialise decoder layer `idx` with weights cast to `dtype` (floating tensors only)."""
    layer = build_meta_layer(cfg, idx)
    prefix = f'{LM_PREFIX}layers.{idx}.'
    ngram_rows = None
    ngram_padded = None
    if layer.ple is not None:
        ngram_padded = layer.ple.ple_embedding.ngram_embedding.weight.shape[0]
        ngram_rows = ShardedRows(src, prefix + NGRAM_TAIL)
        if ngram_rows.num_rows != ngram_padded:
            raise ValueError(f'layer {idx}: ngram shards hold {ngram_rows.num_rows} rows, HF expects {ngram_padded}')
        if ngram_rows.row_shape != (cfg.ple_embed_dim // layer.ple.ple_embedding.ngram_heads,):
            raise ValueError(f'layer {idx}: ngram row width {ngram_rows.row_shape} disagrees with config')
        layer.ple.ple_embedding.ngram_embedding = RowSelectEmbedding(ngram_rows, dtype, ngram_fake_bits)
    want = layer.state_dict()
    have = {k[len(prefix):] for k in src.names(prefix) if not k.startswith(prefix + NGRAM_TAIL)}
    if set(want) != have:
        raise ValueError(f'layer {idx}: checkpoint/module tensor names differ: '
                         f'missing {sorted(set(want) - have)[:5]}, unexpected {sorted(have - set(want))[:5]}')
    tensors, digests = {}, {}
    for name, meta in want.items():
        info = src.info(prefix + name)
        if tuple(info.shape) != tuple(meta.shape):
            raise ValueError(f'{prefix}{name}: checkpoint shape {tuple(info.shape)} != module shape {tuple(meta.shape)}')
        t = src.read(prefix + name)
        if hash_tensors:
            h = hashlib.sha256()
            _hash_tensor(h, t)
            digests[prefix + name] = h.hexdigest()
        tensors[name] = _to_dtype(t, dtype)
    if layer.ple is not None:
        _check_ngram_identity(cfg, layer, tensors)
    layer.load_state_dict(tensors, strict=True, assign=True)
    if any(p.is_meta for p in layer.parameters()) or any(b.is_meta for b in layer.buffers()):
        raise ValueError(f'layer {idx}: tensors left on the meta device')
    layer.requires_grad_(False)
    layer.eval()
    return LayerLoad(layer, idx, digests, ngram_rows)


def layer_class_params(layer: nn.Module) -> dict[str, list[str]]:
    """class -> parameter names of this layer that belong to a searched class (the table is handled by row reads)."""
    out: dict[str, list[str]] = {}
    for name, _ in layer.named_parameters():
        cls = classify_layer_param(name)
        if cls is not None:
            out.setdefault(cls, []).append(name)
    if layer.ple is not None:
        out.setdefault('engram_table', [])
    return out


def load_mixer(src: SafetensorsSource, cfg, dtype: torch.dtype):
    hf = _hf()
    with torch.device('meta'):
        mixer = hf.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    prefix = f'{LM_PREFIX}hyper_connection_mixer.'
    sd = {k: _to_dtype(src.read(prefix + k), dtype) for k in mixer.state_dict()}
    extra = {k[len(prefix):] for k in src.names(prefix)} - set(sd)
    if extra:
        raise ValueError(f'unexpected hyper_connection_mixer tensors {sorted(extra)}')
    mixer.load_state_dict(sd, strict=True, assign=True)
    mixer.requires_grad_(False)
    return mixer.eval()


def embed_tokens(src: SafetensorsSource, ids: torch.Tensor, dtype: torch.dtype, fake_bits: int | None = None):
    """Rows of `embed_tokens.weight` for `ids` [..]: -> [.., hidden] in `dtype` (optionally group-64 fake quantised)."""
    flat = ids.reshape(-1)
    uniq, inverse = torch.unique(flat, return_inverse=True)
    w = src.read_rows(f'{LM_PREFIX}embed_tokens.weight', uniq)
    w = fake_quant(w, fake_bits) if fake_bits else w
    return w.to(dtype)[inverse].reshape(*ids.shape, -1)


def load_lm_head(src: SafetensorsSource, dtype: torch.dtype) -> torch.Tensor:
    return _to_dtype(src.read('lm_head.weight'), dtype)


@dataclass
class PromptContext:
    ple_ids: torch.Tensor       # [1, T] long: the ids themselves (no padding mask => no eos substitution)
    position_embeddings: tuple  # (cos, sin) in the compute dtype
    attention_mask: torch.Tensor  # indexed-attention compression counts
    conv_mask: torch.Tensor | None


def make_rotary(cfg):
    return _hf().Qwen4MoeTextRotaryEmbedding(config=cfg)


def build_context(cfg, rotary, ids: torch.Tensor, embeds: torch.Tensor) -> PromptContext:
    """Everything `Qwen4MoeTextModel.forward` derives from the ids before the layer loop (no padding, no cache)."""
    from transformers.masking_utils import (
        create_compression_mask,
        create_recurrent_attention_mask,
    )
    t = embeds.shape[1]
    position_ids = torch.arange(t).view(1, 1, -1).expand(4, embeds.shape[0], -1)[1:]
    mask_kwargs = dict(config=cfg, inputs_embeds=embeds, attention_mask=None, cache=None)
    attn_mask = create_compression_mask(**mask_kwargs)
    conv_mask = create_recurrent_attention_mask(**mask_kwargs)
    ple_ids = ids
    if cfg.ple_layer_ids and conv_mask is not None:
        ple_ids = torch.where(conv_mask.bool(), ids, eos_token_id(cfg))
    pos = rotary(embeds, position_ids)
    return PromptContext(ple_ids, pos, attn_mask, conv_mask)


def initial_stream(embeds: torch.Tensor, hc_count: int) -> torch.Tensor:
    return embeds.repeat(1, 1, hc_count)


def run_layer(layer: nn.Module, h: torch.Tensor, ctx: PromptContext) -> torch.Tensor:
    with torch.no_grad():
        return layer(h, position_embeddings=ctx.position_embeddings, attention_mask=ctx.attention_mask,
                     conv_mask=ctx.conv_mask, cache=None, ple_input_ids=ctx.ple_ids)


def run_mixer(mixer: nn.Module, h: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return mixer(h)


def audit_checkpoint(src: SafetensorsSource, cfg) -> dict:
    """Header-only audit: every tensor the HF text model needs exists with the module's exact shape, nothing text-side is
    unaccounted for. Returns counts and what is deliberately not loaded (vision tower, MTP head)."""
    hf = _hf()
    problems = []
    seen: set[str] = set()
    for idx in range(cfg.num_hidden_layers):
        layer = build_meta_layer(cfg, idx)
        prefix = f'{LM_PREFIX}layers.{idx}.'
        want = {k: tuple(v.shape) for k, v in layer.state_dict().items()}
        if layer.ple is not None:
            rows = ShardedRows(src, prefix + NGRAM_TAIL)
            seen.update(rows.names)
            exp = layer.ple.ple_embedding.ngram_embedding.weight.shape
            if (rows.num_rows,) + rows.row_shape != tuple(exp):
                problems.append(f'{prefix}ngram table {(rows.num_rows,) + rows.row_shape} != {tuple(exp)}')
            want.pop('ple.ple_embedding.ngram_embedding.weight')
        for k, shape in want.items():
            if prefix + k not in src.weight_map:
                problems.append(f'missing {prefix}{k}')
                continue
            seen.add(prefix + k)
            got = tuple(src.info(prefix + k).shape)
            if got != shape:
                problems.append(f'{prefix}{k}: {got} != {shape}')
    with torch.device('meta'):
        mixer = hf.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    for k, v in mixer.state_dict().items():
        name = f'{LM_PREFIX}hyper_connection_mixer.{k}'
        seen.add(name)
        if name not in src.weight_map:
            problems.append(f'missing {name}')
        elif tuple(src.info(name).shape) != tuple(v.shape):
            problems.append(f'{name}: {tuple(src.info(name).shape)} != {tuple(v.shape)}')
    for name, shape in ((f'{LM_PREFIX}embed_tokens.weight', (cfg.vocab_size, cfg.hidden_size)),
                        ('lm_head.weight', (cfg.vocab_size, cfg.hidden_size))):
        seen.add(name)
        if name not in src.weight_map:
            problems.append(f'missing {name}')
        elif tuple(src.info(name).shape) != shape:
            problems.append(f'{name}: {tuple(src.info(name).shape)} != {shape}')
    rest = sorted(set(src.weight_map) - seen)
    unloaded = {'mtp': sum(k.startswith('mtp.') for k in rest),
                'visual': sum(k.startswith('model.visual.') for k in rest)}
    other = [k for k in rest if not k.startswith(('mtp.', 'model.visual.'))]
    return {'problems': problems, 'unloaded_prefix_counts': unloaded, 'unclassified_tensors': other,
            'text_tensors_checked': len(seen)}
