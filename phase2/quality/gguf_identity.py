#!/usr/bin/env python3
"""Structural identity check between a GGUF shard-0 header and the pinned HF config.json (reads headers only).

Uses the gguf-py reader from the pinned llama.cpp tree. Every compared field is mapped explicitly; the output
records observed GGUF values next to the HF values so a reader can audit the mapping, and `all_equal` is
true only when every mapped field matches. Weight provenance is not checkable from a GGUF header and is not
claimed here."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def mapping(tc: dict, a: str) -> list[tuple[str, str, object]]:
    lt = tc['layer_types']
    recurrent = [t == 'linear_attention' for t in lt] + [False] * tc['mtp_num_hidden_layers']
    return [
        ('general.architecture', 'architecture name (no HF counterpart; recorded)', None),
        (f'{a}.block_count', 'num_hidden_layers + mtp_num_hidden_layers', tc['num_hidden_layers'] + tc['mtp_num_hidden_layers']),
        (f'{a}.nextn_predict_layers', 'mtp_num_hidden_layers', tc['mtp_num_hidden_layers']),
        (f'{a}.context_length', 'max_position_embeddings', tc['max_position_embeddings']),
        (f'{a}.embedding_length', 'hidden_size', tc['hidden_size']),
        (f'{a}.attention.head_count', 'num_attention_heads', tc['num_attention_heads']),
        (f'{a}.attention.head_count_kv', 'num_key_value_heads', tc['num_key_value_heads']),
        (f'{a}.attention.key_length', 'head_dim', tc['head_dim']),
        (f'{a}.attention.value_length', 'head_dim', tc['head_dim']),
        (f'{a}.attention.layer_norm_rms_epsilon', 'rms_norm_eps (float32)', float(np.float32(tc['rms_norm_eps']))),
        (f'{a}.expert_count', 'num_experts', tc['num_experts']),
        (f'{a}.expert_used_count', 'num_experts_per_tok', tc['num_experts_per_tok']),
        (f'{a}.expert_feed_forward_length', 'moe_intermediate_size', tc['moe_intermediate_size']),
        (f'{a}.expert_shared_feed_forward_length', 'shared_expert_intermediate_size', tc['shared_expert_intermediate_size']),
        (f'{a}.full_attention_interval', 'full_attention_interval', tc['full_attention_interval']),
        (f'{a}.attention.recurrent_layers', "layer_types == linear_attention (+ False for each MTP layer)", recurrent),
        (f'{a}.hyper_connection.count', 'hc_count', tc['hc_count']),
        (f'{a}.hyper_connection.low_rank', 'hc_lowrank', tc['hc_lowrank']),
        (f'{a}.attention.indexer.head_count', 'indexer_n_heads', tc['indexer_n_heads']),
        (f'{a}.attention.indexer.key_length', 'indexer_head_dim', tc['indexer_head_dim']),
        (f'{a}.attention.indexer.top_k', 'indexer_budget', tc['indexer_budget']),
        (f'{a}.ssm.conv_kernel', 'linear_conv_kernel_dim', tc['linear_conv_kernel_dim']),
        (f'{a}.ssm.state_size', 'linear_key_head_dim', tc['linear_key_head_dim']),
        (f'{a}.ssm.group_count', 'linear_num_key_heads', tc['linear_num_key_heads']),
        (f'{a}.ssm.time_step_rank', 'linear_num_value_heads', tc['linear_num_value_heads']),
        (f'{a}.ssm.inner_size', 'linear_num_value_heads * linear_value_head_dim', tc['linear_num_value_heads'] * tc['linear_value_head_dim']),
        (f'{a}.rope.freq_base', 'rope_parameters.rope_theta', float(tc['rope_parameters']['rope_theta'])),
        (f'{a}.rope.dimension_count', 'head_dim * partial_rotary_factor', int(tc['head_dim'] * tc['partial_rotary_factor'])),
        (f'{a}.ple.ngram_size', 'ngram_size', tc['ngram_size']),
        (f'{a}.ple.heads_per_ngram', 'heads_per_ngram', tc['heads_per_ngram']),
        (f'{a}.ple.conv_kernel', 'ple_conv_kernel_size', tc['ple_conv_kernel_size']),
    ]


def plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.generic,)):
        return v.item()
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, bytes):
        return v.decode('utf-8', 'replace')
    return v


def same(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(b)))
    return a == b


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gguf', required=True, help='shard 00001 of the GGUF')
    ap.add_argument('--gguf-py', required=True, help='gguf-py directory of the pinned llama.cpp tree')
    ap.add_argument('--hf-config', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.gguf_py)
    from gguf import GGUFReader

    cfg = json.loads(Path(args.hf_config).read_text())
    tc = cfg['text_config']
    r = GGUFReader(args.gguf)
    fields = {k: plain(f.contents()) for k, f in r.fields.items() if not k.startswith(('tokenizer.ggml.tokens', 'tokenizer.ggml.merges',
                                                                                     'tokenizer.ggml.token_type', 'tokenizer.chat_template'))}
    arch = fields['general.architecture']
    rows = []
    for key, hf_name, expect in mapping(tc, arch):
        got = fields.get(key)
        rows.append({'gguf_key': key, 'hf_field': hf_name, 'gguf': got, 'hf': expect,
                     'equal': None if expect is None else (got is not None and same(got, expect))})
    ntok = len(r.fields['tokenizer.ggml.tokens'].data)
    tensors = {t.name: {'shape': [int(x) for x in t.shape], 'type': t.tensor_type.name} for t in r.tensors
               if t.name in ('token_embd.weight', 'output.weight', 'output_norm.weight')}
    emb = tensors.get('token_embd.weight', {}).get('shape')
    head = tensors.get('output.weight', {}).get('shape')
    checks = {
        'n_vocab_tokens_equals_hf_vocab_size': ntok == tc['vocab_size'],
        'token_embd_shape_is_hidden_by_vocab': emb == [tc['hidden_size'], tc['vocab_size']],
        'output_shape_is_hidden_by_vocab': head == [tc['hidden_size'], tc['vocab_size']],
        'untied_output_head': 'output.weight' in tensors and not cfg.get('tie_word_embeddings', False),
        'all_mapped_fields_equal': all(x['equal'] is not False for x in rows),
    }
    doc = {'format': 'gguf-identity-v1', 'gguf_shard0': Path(args.gguf).name, 'gguf_shard0_sha256': sha_file(Path(args.gguf)),
           'hf_config_sha256': sha_file(Path(args.hf_config)), 'architecture': arch, 'n_tensors_in_shard0_header': len(r.tensors),
           'n_vocab_tokens': ntok, 'tensors': tensors, 'fields': rows, 'checks': checks, 'all_equal': all(checks.values()),
           'recorded_only': {k: fields[k] for k in sorted(fields) if k.startswith(('general.', 'quantize.', 'split.', 'GGUF.'))
                             or k.endswith(('ple.layers', 'ple.layer_multipliers'))},
           'note': 'header-structure identity only; weight provenance (which HF snapshot the quantiser read) is not recoverable from a GGUF'}
    Path(args.out).write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + '\n')
    bad = [x['gguf_key'] for x in rows if x['equal'] is False]
    print(f'gguf-identity: all_equal={doc["all_equal"]} mismatched fields={bad} checks={checks}')
    return 0 if doc['all_equal'] else 1


if __name__ == '__main__':
    sys.exit(main())
