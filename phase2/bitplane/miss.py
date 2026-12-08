"""Deterministic expert-miss policies and the routed-expert module that serves missed experts from `hi2`.

A missed (token, selected-expert) slot is computed with the 2-bit midpoint decode of that expert's own packed weights
(`pack.HI2`) instead of the exact 4-bit decode; routing, routing weights and every other expert are untouched. The
decision never depends on which variant is running: it is a pure function of (seed, prompt, layer, token position[,
expert id]) and of the routing slot, so a variant that routes differently still faces the same miss decisions wherever
the hashed key is the same.

    rank:p      bottom-ranked slot (slot top_k-1 of the descending top-k, the lowest routing weight) is missed at a
                position when u(seed, prompt, layer, position) < p. Sets are nested across p. Expected slot miss rate
                is p / top_k (p=0.25 -> 3.125%, p=0.96 -> 12.0%, p=1 -> 12.5%).
    uniform:p   exactly round(p * N * top_k) of the N*top_k selected slots of a (prompt, layer), the ones with the
                smallest hash key of (seed, prompt, layer, position, expert id).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN

from .pack import HI2, Q4, ExpertFile

M64 = (1 << 64) - 1
GAMMA, MUL1, MUL2 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB
K_PROMPT, K_LAYER, K_POS = 0xD6E8FEB86659FD93, 0xA0761D6478BD642F, 0xE7037ED1A0B428DB


def splitmix_int(x: int) -> int:
    x = (x + GAMMA) & M64
    x = ((x ^ (x >> 30)) * MUL1) & M64
    x = ((x ^ (x >> 27)) * MUL2) & M64
    return x ^ (x >> 31)


def splitmix_vec(x: np.ndarray) -> np.ndarray:
    with np.errstate(over='ignore'):
        x = x.astype(np.uint64) + np.uint64(GAMMA)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(MUL1)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(MUL2)
        return x ^ (x >> np.uint64(31))


def unit(h: np.ndarray) -> np.ndarray:
    """uint64 hash -> float64 uniform in [0, 1) with 53 bits."""
    return (h >> np.uint64(11)).astype(np.float64) * 2.0 ** -53


def stream_base(seed: int, prompt: int, layer: int) -> int:
    h = splitmix_int(seed & M64)
    h = splitmix_int(h ^ (((prompt + 1) * K_PROMPT) & M64))
    return splitmix_int(h ^ (((layer + 1) * K_LAYER) & M64))


def position_keys(seed: int, prompt: int, layer: int, positions: np.ndarray) -> np.ndarray:
    """uint64 key per token position, independent of routing."""
    base = np.uint64(stream_base(seed, prompt, layer))
    with np.errstate(over='ignore'):
        return splitmix_vec(base ^ ((positions.astype(np.uint64) + np.uint64(1)) * np.uint64(K_POS)))


class Policy:
    """Base policy: exact Q4 everywhere."""

    id = 'q4'
    exact = True

    def mask(self, prompt: int, layer: int, selected: torch.Tensor) -> torch.Tensor | None:
        return None

    def describe(self) -> dict:
        return {'id': self.id, 'kind': 'exact', 'miss_decode': None}


class RankPolicy(Policy):
    exact = False

    def __init__(self, p: float, seed: int, top_k: int, rank: int | None = None):
        if not 0.0 <= p <= 1.0:
            raise ValueError('p must be in [0, 1]')
        self.p, self.seed, self.top_k = float(p), seed, top_k
        self.rank = top_k - 1 if rank is None else rank
        self.id = f'rank_{p:g}'

    def mask(self, prompt, layer, selected):
        n = selected.shape[0]
        u = unit(position_keys(self.seed, prompt, layer, np.arange(n)))
        out = torch.zeros(selected.shape, dtype=torch.bool)
        out[torch.from_numpy(u < self.p), self.rank] = True
        return out

    def describe(self):
        return {'id': self.id, 'kind': 'rank', 'p': self.p, 'slot': self.rank, 'top_k': self.top_k,
                'expected_slot_rate': self.p / self.top_k,
                'rule': 'slot `slot` (lowest routing weight of the descending top-k) is served by hi2 when '
                        'u(seed, prompt, layer, position) < p; nested across p', 'miss_decode': 'hi2'}


class UniformPolicy(Policy):
    exact = False

    def __init__(self, p: float, seed: int, num_experts: int):
        if not 0.0 <= p <= 1.0:
            raise ValueError('p must be in [0, 1]')
        self.p, self.seed, self.num_experts = float(p), seed, num_experts
        self.id = f'uniform_{p:g}'

    def mask(self, prompt, layer, selected):
        n, k = selected.shape
        want = int(round(self.p * n * k))
        out = torch.zeros(selected.shape, dtype=torch.bool)
        if want == 0:
            return out
        base = position_keys(self.seed, prompt, layer, np.arange(n))[:, None]
        with np.errstate(over='ignore'):
            keys = splitmix_vec(base ^ ((selected.numpy().astype(np.uint64) + np.uint64(1)) * np.uint64(K_POS)))
        flat = keys.reshape(-1)
        if want >= flat.size:
            return torch.ones(selected.shape, dtype=torch.bool)
        # exact quota; ties in a 64-bit key are broken by flat index, which is deterministic
        chosen = np.lexsort((np.arange(flat.size), flat))[:want]
        out.view(-1)[torch.from_numpy(chosen)] = True
        return out

    def describe(self):
        return {'id': self.id, 'kind': 'uniform', 'p': self.p, 'expected_slot_rate': self.p,
                'rule': 'exactly round(p*N*top_k) selected slots per (prompt, layer) with the smallest '
                        'hash(seed, prompt, layer, position, expert)', 'miss_decode': 'hi2'}


def parse_variant(spec: str, *, seed: int, top_k: int, num_experts: int) -> Policy:
    if spec == 'q4':
        return Policy()
    kind, _, arg = spec.partition(':')
    if kind == 'rank':
        return RankPolicy(float(arg), seed, top_k)
    if kind == 'uniform':
        return UniformPolicy(float(arg), seed, num_experts)
    raise ValueError(f'unknown variant {spec!r}: expected q4, rank:P or uniform:P')


class MissExperts(nn.Module):
    """Eager routed-expert loop (same arithmetic as `Qwen4MoeTextExperts`) over lazily decoded packed experts."""

    def __init__(self, cfg, store: ExpertFile):
        super().__init__()
        self.store = store
        self.num_experts = cfg.num_experts
        self.act_fn = ACT2FN[cfg.hidden_act]
        self.cache: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {Q4: {}, HI2: {}}
        self.call: tuple[Policy, int, int] | None = None   # (policy, prompt index, layer) of the running forward
        self.last: dict | None = None

    def weights(self, e: int, mode: str):
        c = self.cache[mode]
        if e not in c:
            c[e] = self.store.decode(e, mode)
        return c[e]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        policy, prompt, layer = self.call
        k = top_k_index.shape[1]
        miss = policy.mask(prompt, layer, top_k_index)
        self.last = {'selected': top_k_index.detach(), 'miss': miss}
        out = torch.zeros_like(hidden_states)
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.num_experts)
        ends = counts.cumsum(0)
        flat_miss = None if miss is None else miss.reshape(-1)
        for e in counts.nonzero().flatten().tolist():
            sel = order[int(ends[e] - counts[e]):int(ends[e])]
            tok, pos = sel // k, sel % k
            if flat_miss is None:
                groups = [(Q4, tok, pos)]
            else:
                m = flat_miss[sel]
                groups = [(Q4, tok[~m], pos[~m]), (HI2, tok[m], pos[m])]
            for mode, t, p in groups:
                if t.numel() == 0:
                    continue
                gu, dn = self.weights(e, mode)
                gate, up = F.linear(hidden_states[t], gu).chunk(2, dim=-1)
                cur = F.linear(self.act_fn(gate) * up, dn) * top_k_weights[t, p, None]
                out.index_add_(0, t, cur.to(out.dtype))
        return out
