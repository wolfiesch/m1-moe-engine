"""Candidate sub-4-bit codes for routed experts, derived from the packed 4-bit codes (no BF16 source involved).

Every code keeps the pack's layout: groups of 64 weights along a row, one fp16 scale and one fp16 bias per group, with
`c` the packed 4-bit code of a weight:

    q4    c * s + b                       the pack's own decode
    hi2   (4 * (c >> 2) + 1.5) * s + b    2 bits: the top two planes with the pack's scale and bias
    n3    (2 * (c >> 1) + 0.5) * s + b    3 bits: the top three planes with the pack's scale and bias
    r3    3-bit affine code refit to the q4 decode: codes, scale and bias chosen per group, scale and bias stored fp16
    r2    the same refit with 2-bit codes
    w3    the r3 refit with each weight's squared error weighted by its input column's importance (the imatrix)
    w2    the same weighted refit with 2-bit codes

The refit starts from the q4 decode, so its error against BF16 includes the pack's own 4-bit error; a code refit from
BF16 can only be closer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from phase2.bitplane.pack import GROUP

Q4, HI2, N3, R3, R2, W3, W2 = 'q4', 'hi2', 'n3', 'r3', 'r2', 'w3', 'w2'
BITS = {Q4: 4, HI2: 2, N3: 3, R3: 3, R2: 2, W3: 3, W2: 2}
WEIGHTED = (W3, W2)
REFIT_ITERS = 6
PROJECTIONS = ('gate_up', 'down')
SHORT = {'gu': 'gate_up', 'dn': 'down'}
# one expert of the pack: 4-bit code bytes per projection, and the fp16 scale + bias planes of both projections
Q4_CODE_BYTES = {'gate_up': 1048576, 'down': 524288}
SCALE_BIAS_BYTES = 196608


def refit(w: torch.Tensor, bits: int, iters: int = REFIT_ITERS, h: torch.Tensor | None = None) -> torch.Tensor:
    """float32 [..., GROUP] -> its `bits`-bit affine code per group, decoded: alternating least squares from min/max.

    `h` (positive, broadcastable to `w`) weights each weight's squared error; None weights them equally.
    """
    top = (1 << bits) - 1
    lo, hi = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
    s, b = (hi - lo) / top, lo
    if h is None:
        n = w.shape[-1]

        def tot(x):
            return x.sum(-1, keepdim=True)
    else:
        h = h.expand_as(w)
        n = h.sum(-1, keepdim=True)

        def tot(x):
            return (x * h).sum(-1, keepdim=True)
    mean_w = tot(w) / n

    def codes(s, b):
        return ((w - b) / torch.where(s == 0, torch.ones_like(s), s)).round_().clamp_(0, top)

    for _ in range(iters):
        c = codes(s, b)
        mean_c = tot(c) / n
        dc = c - mean_c
        var = tot(dc * dc)
        s = torch.where(var > 0, tot(dc * (w - mean_w)) / var.clamp_min(1e-30), s)
        b = mean_w - s * mean_c
    s, b = s.half().float(), b.half().float()
    return codes(s, b) * s + b


def decode(codes: torch.Tensor, s16: np.ndarray, b16: np.ndarray, mode: str,
           col_weight: np.ndarray | None = None) -> torch.Tensor:
    """4-bit codes uint8 [rows, k], fp16 scale/bias [rows, k/GROUP] -> float32 [rows, k] under `mode`.

    `col_weight` [k] is the importance of each input column; only the weighted refits read it.
    """
    rows, k = codes.shape
    s = torch.from_numpy(np.array(s16, dtype='<f2')).float().reshape(rows, k // GROUP, 1)
    b = torch.from_numpy(np.array(b16, dtype='<f2')).float().reshape(rows, k // GROUP, 1)
    c = codes.reshape(rows, k // GROUP, GROUP)
    if mode == Q4:
        v = c.float()
    elif mode == HI2:
        v = (c >> 2).float() * 4 + 1.5
    elif mode == N3:
        v = (c >> 1).float() * 2 + 0.5
    elif mode in (R3, R2, W3, W2):
        h = None
        if mode in WEIGHTED:
            if col_weight is None:
                raise ValueError(f'code {mode!r} needs the per-column importance')
            h = torch.from_numpy(np.asarray(col_weight, dtype=np.float32)).reshape(1, k // GROUP, GROUP)
        return refit(c.float() * s + b, BITS[mode], h=h).reshape(rows, k)
    else:
        raise ValueError(f'unknown code {mode!r}')
    return (v * s + b).reshape(rows, k)


@dataclass(frozen=True)
class Arm:
    """One candidate: `mode` on the named projections of layers [first, last], exact q4 everywhere else."""

    id: str
    mode: str
    projections: tuple[str, ...]
    first: int
    last: int

    def modes(self, layer: int) -> dict[str, str]:
        on = self.first <= layer <= self.last
        return {p: self.mode if on and p in self.projections else Q4 for p in PROJECTIONS}

    def expert_bytes(self, layers: int) -> float:
        """Mean stored bytes of one expert over `layers` layers (bit planes of the code plus scale and bias)."""
        total = 0
        for layer in range(layers):
            m = self.modes(layer)
            total += sum(Q4_CODE_BYTES[p] * BITS[m[p]] // 4 for p in PROJECTIONS) + SCALE_BIAS_BYTES
        return total / layers


def parse_arm(spec: str, layers: int) -> Arm:
    """`MODE[/gu|/dn][@FIRST-LAST]`, e.g. `q4`, `r3`, `r3/gu`, `n3@20-39`, `r2/dn@0-9`."""
    head, _, span = spec.partition('@')
    mode, _, proj = head.partition('/')
    if mode not in BITS:
        raise ValueError(f'{spec!r}: unknown code {mode!r}, expected one of {sorted(BITS)}')
    if proj and proj not in SHORT:
        raise ValueError(f'{spec!r}: projection must be gu or dn')
    first, last = 0, layers - 1
    if span:
        a, _, z = span.partition('-')
        first, last = int(a), int(z)
        if not 0 <= first <= last < layers:
            raise ValueError(f'{spec!r}: layer range outside 0-{layers - 1}')
    return Arm(spec, mode, (SHORT[proj],) if proj else PROJECTIONS, first, last)
