"""Logit-distribution metrics for the search, all in float64.

KL is the forward KL from the reference distribution, `KL(P || Q) = sum_v P(v) (log P(v) - log Q(v))`, with P the
softmax of the BF16 golden logits (or of the FP32 baseline logits for the isolated variant) and Q the softmax of the
variant's logits, measured at each eval position (the position whose next token is trainable assistant output).

Aggregation is explicit and never hidden in a single number:

* `macro`   - mean over prompts of the per-prompt mean KL. Every prompt weighs the same, so the 2765-token ledger
              prompt cannot drown the short ones. This is the PRIMARY figure used for ranking and the optional budget.
* `pooled`  - mean over all eval positions of all prompts (long answers weigh more).
* `domains` - macro mean within each prompt domain.
* `p50/p90/p99/max` - quantiles of the pooled per-position KL (tail behaviour that a mean hides).
"""
from __future__ import annotations

import numpy as np
import torch


def log_softmax64(logits: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits.to(torch.float64), dim=-1)


def kl_from_logp(logp_ref: torch.Tensor, logp_var: torch.Tensor) -> torch.Tensor:
    """Per-row KL(ref || var) from log-probabilities [n, V] -> [n] float64."""
    return (logp_ref.exp() * (logp_ref - logp_var)).sum(-1)


def kl_rows(ref_logits: torch.Tensor, var_logits: torch.Tensor) -> torch.Tensor:
    return kl_from_logp(log_softmax64(ref_logits), log_softmax64(var_logits))


def aggregate(per_prompt: dict[str, np.ndarray], domains: dict[str, str]) -> dict:
    """Aggregate per-position KL arrays (one per prompt) into the reported statistics."""
    names = list(per_prompt)
    means = {n: float(per_prompt[n].mean()) for n in names}
    pooled = np.concatenate([per_prompt[n] for n in names]) if names else np.zeros(0)
    dom: dict[str, list[float]] = {}
    for n in names:
        dom.setdefault(domains[n], []).append(means[n])
    return {
        'macro': float(np.mean(list(means.values()))) if names else float('nan'),
        'pooled': float(pooled.mean()) if pooled.size else float('nan'),
        'p50': float(np.quantile(pooled, 0.5)), 'p90': float(np.quantile(pooled, 0.9)),
        'p99': float(np.quantile(pooled, 0.99)), 'max': float(pooled.max()),
        'domains': {d: float(np.mean(v)) for d, v in sorted(dom.items())},
        'per_prompt': means, 'n_positions': int(pooled.size),
    }


def agreement(per_prompt: dict[str, np.ndarray]) -> dict:
    """Fraction of positions where the arg-max token matches: `macro` over prompts and `pooled`."""
    names = list(per_prompt)
    return {'macro': float(np.mean([per_prompt[n].mean() for n in names])),
            'pooled': float(np.concatenate([per_prompt[n] for n in names]).mean())}
