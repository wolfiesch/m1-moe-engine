"""Independent CPU/fp32 sublayer targets from decoded native weights, with the released HF forward.

Pass actual BF16 layer-entry streams to capture(); model outputs are measured separately
against BF16 goldens. No router override, K reduction, or substitution of missing experts.
"""
from __future__ import annotations

from copy import copy

import torch
from torch import nn
from phase1.reference import model as ref


class SparseExperts(nn.Module):
    """Call the unmodified eager HF expert loop on a compact, order-preserving ID map."""
    def __init__(self, cfg, ids, gate_up, down):
        super().__init__()
        if ids != sorted(set(ids)) or len(ids) != len(gate_up) or len(ids) != len(down):
            raise ValueError('expert slice is not a sorted, one-to-one subset')
        self.remap = torch.full((cfg.num_experts,), -1, dtype=torch.int64)
        self.remap[ids] = torch.arange(len(ids))
        local_cfg = copy(cfg)
        local_cfg.num_experts = len(ids)
        with torch.device('meta'):
            self.local = ref._hf().Qwen4MoeTextExperts(local_cfg)
        self.local.load_state_dict({'gate_up_proj':torch.stack(gate_up), 'down_proj':torch.stack(down)}, assign=True)

    def forward(self, x, selected, weights):
        ix = self.remap[selected]
        if (ix < 0).any():
            raise ValueError(f'missing native expert blob(s): {selected[ix < 0].unique().tolist()}')
        return self.local(x, ix, weights)


class SparseRows(nn.Module):
    def __init__(self, ids, rows):
        super().__init__()
        self.ids = torch.tensor(ids, dtype=torch.long)
        self.weight = rows
        if ids != sorted(set(ids)) or len(ids) != len(rows):
            raise ValueError('PLE row map is not sorted and unique')

    def forward(self, ids):
        loc = torch.searchsorted(self.ids, ids)
        if (loc >= len(self.ids)).any() or not torch.equal(self.ids[loc], ids):
            raise ValueError('PLE requested rows outside the real fixture')
        return self.weight[loc]


@torch.inference_mode()
def capture(cfg, layer, hidden, token_ids):
    """Capture only values actually consumed/produced during this layer's real HF invocation."""
    if hidden.shape != (1,token_ids.numel(),cfg.hidden_size * cfg.hc_count) or token_ids.ndim != 2:
        raise ValueError('expected a single sequence, [1,T,HC*H] state')
    vals, hooks = {}, []
    def keep(key, value):
        if isinstance(value, (tuple,list)):
            for n, v in enumerate(value):
                keep(f'{key}.{n}', v)
        elif isinstance(value, torch.Tensor):
            vals[key] = value.detach().contiguous()
    def hook(name, module):
        def observe(_m, args, kwargs, result):
            keep(name + '.in', args[0] if args else kwargs.get('hidden_states'))
            keep(name + '.out', result)
        hooks.append(module.register_forward_hook(observe, with_kwargs=True))

    hook('hc.attn',layer.attn_hyper_connection)
    hook('hc.mlp',layer.mlp_hyper_connection)
    hook('moe',layer.mlp)
    hook('moe.router',layer.mlp.gate)
    hook('moe.routed',layer.mlp.experts)
    hook('moe.shared',layer.mlp.shared_expert)
    hook('moe.shared_gate',layer.mlp.shared_expert_gate)
    if layer.ple is not None:
        hook('ple',layer.ple)
        hook('ple.embedding',layer.ple.ple_embedding)
        hook('ple.rows',layer.ple.ple_embedding.ngram_embedding)
    attn = layer.linear_attn if layer.layer_type == 'linear_attention' else layer.self_attn
    hook('attn',attn)
    for name, mod in attn.named_children():
        hook('attn.'+name,mod)
    try:
        ctx = ref.build_context(cfg,ref.make_rotary(cfg),token_ids,hidden[..., :cfg.hidden_size])
        keep('rope',ctx.position_embeddings)
        keep('tokens',token_ids)
        keep('layer.in',hidden)
        keep('layer.out',ref.run_layer(layer,hidden,ctx))
    finally:
        for h in hooks:
            h.remove()
    if not all(t.isfinite().all() for t in vals.values() if t.is_floating_point()):
        raise ValueError('non-finite reference tensor')
    return vals
