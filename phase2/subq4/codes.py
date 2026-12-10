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

The refit starts from the q4 decode, so its error against BF16 includes the pack's own 4-bit error. `fit_affine` and
`fit_lut` are the same least-squares fits on any weights: `fit.py` runs them on the BF16 weights and writes candidate
stores (`store.py`), which the harness reads as arms named after the store.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from phase2.bitplane.pack import GROUP

Q4, HI2, N3, R3, R2, W3, W2 = 'q4', 'hi2', 'n3', 'r3', 'r2', 'w3', 'w2'
BITS = {Q4: 4, HI2: 2, N3: 3, R3: 3, R2: 2, W3: 3, W2: 2}
WEIGHTED = (W3, W2)
# fraction of the mean diagonal added to the input second moments before the error-feedback fit factors them
FEEDBACK_DAMP = 0.01
REFIT_ITERS = 6
LUT_ITERS = 8
# starting ranges the BF16 fits try, as fractions of a group's min-max range
SHRINK = (1.0, 0.92, 0.84, 0.76)
PROJECTIONS = ('gate_up', 'down')
SHORT = {'gu': 'gate_up', 'dn': 'down'}
# one expert of the pack: 4-bit code bytes per projection, and the fp16 scale + bias planes of both projections
Q4_CODE_BYTES = {'gate_up': 1048576, 'down': 524288}
SCALE_BIAS_BYTES = 196608


def _weighting(w: torch.Tensor, h: torch.Tensor | None):
    """-> (total weight of a group, weighted sum over a group) for squared-error weights `h`; None weights equally."""
    if h is None:
        return w.shape[-1], lambda x: x.sum(-1, keepdim=True)
    h = h.expand_as(w)
    return h.sum(-1, keepdim=True), lambda x: (x * h).sum(-1, keepdim=True)


def fit_affine(w: torch.Tensor, bits: int, iters: int = REFIT_ITERS, h: torch.Tensor | None = None,
               shrink: tuple[float, ...] = (1.0,)) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """float32 [..., GROUP] -> (codes uint8 [..., GROUP], scale, bias [..., 1]) with decode `c * s + b`.

    Alternating least squares per group on sum h * (w - c*s - b)^2; scale and bias come back holding fp16 values.
    `h` (positive, broadcastable to `w`) weights each weight's squared error; None weights them equally. `shrink` lists
    the starting ranges tried, as centred fractions of the group's min-max range; the one with the least error is refined.
    """
    top = (1 << bits) - 1
    n, tot = _weighting(w, h)
    lo, hi = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
    mean_w = tot(w) / n

    def codes(s, b):
        return ((w - b) / torch.where(s == 0, torch.ones_like(s), s)).round_().clamp_(0, top)

    s = b = best = None
    for a in shrink:
        sa, ba = (hi - lo) * a / top, lo + (hi - lo) * ((1 - a) / 2)
        if len(shrink) == 1:
            s, b = sa, ba
            break
        ea = tot((w - codes(sa, ba) * sa - ba) ** 2)
        if best is None:
            s, b, best = sa, ba, ea
        else:
            take = ea < best
            s, b, best = torch.where(take, sa, s), torch.where(take, ba, b), torch.where(take, ea, best)
    for _ in range(iters):
        c = codes(s, b)
        mean_c = tot(c) / n
        dc = c - mean_c
        var = tot(dc * dc)
        s = torch.where(var > 0, tot(dc * (w - mean_w)) / var.clamp_min(1e-30), s)
        b = mean_w - s * mean_c
    s, b = s.half().float(), b.half().float()
    return codes(s, b).to(torch.uint8), s, b


def refit(w: torch.Tensor, bits: int, iters: int = REFIT_ITERS, h: torch.Tensor | None = None) -> torch.Tensor:
    """float32 [..., GROUP] -> its `bits`-bit affine code per group (`fit_affine` from the min-max range), decoded."""
    c, s, b = fit_affine(w, bits, iters, h)
    return c.float() * s + b


def fit_lut(w: torch.Tensor, bits: int, iters: int = LUT_ITERS, h: torch.Tensor | None = None,
            shrink: tuple[float, ...] = SHRINK) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """float32 [luts, groups, GROUP] -> (codes uint8, scale, bias [luts, groups, 1], table [luts, 2^bits]).

    Decode is `table[c] * s + b`: every leading index owns one table of increasing levels from 0 to 2^bits - 1 shared by
    its groups, and each group keeps its own scale and bias. Starts from the affine fit (the table 0, 1, 2, ...) and
    alternates least squares on the levels, nearest-level codes, and scale and bias. All three come back holding fp16.
    """
    top = (1 << bits) - 1
    luts = w.shape[0]
    n, tot = _weighting(w, h)
    hw = torch.ones_like(w) if h is None else h.expand_as(w)
    mean_w = tot(w) / n
    c, s, b = fit_affine(w, bits, h=h, shrink=shrink)
    c = c.long()
    lut = torch.arange(top + 1, dtype=torch.float32).repeat(luts, 1)
    slot = (torch.arange(luts) * (top + 1)).reshape(luts, 1, 1)

    def codes(s, b, lut):
        u = (w - b) / torch.where(s == 0, torch.ones_like(s), s)
        return torch.searchsorted((lut[:, 1:] + lut[:, :-1]) / 2, u.reshape(luts, -1)).reshape(w.shape)

    for _ in range(iters):
        # levels given codes, scale and bias: level j is the least-squares fit over the weights coded j
        idx = (c + slot).flatten()
        num = torch.bincount(idx, (hw * s * (w - b)).flatten().double(), minlength=luts * (top + 1))
        den = torch.bincount(idx, (hw * (s * s)).flatten().double(), minlength=luts * (top + 1))
        new = torch.where(den > 0, num / den.clamp_min(1e-300), lut.flatten().double())
        new = new.float().reshape(luts, top + 1).sort(-1).values
        l0, span = new[:, :1], new[:, -1:] - new[:, :1]
        ok = span > 0
        l0, span = torch.where(ok, l0, torch.zeros_like(l0)), torch.where(ok, span, torch.full_like(span, top))
        lut = torch.where(ok, (new - l0) * (top / span), lut)
        # the table's own offset and range move into each group's bias and scale
        b = b + s * l0[:, None]
        s = s * (span / top)[:, None]
        c = codes(s, b, lut)
        v = torch.gather(lut, 1, c.reshape(luts, -1)).reshape(w.shape)
        mean_v = tot(v) / n
        dv = v - mean_v
        var = tot(dv * dv)
        s = torch.where(var > 0, tot(dv * (w - mean_w)) / var.clamp_min(1e-30), s)
        b = mean_w - s * mean_v
    s, b, lut = s.half().float(), b.half().float(), lut.half().float()
    return codes(s, b, lut).to(torch.uint8), s, b, lut


def decode_fit(codes: torch.Tensor, s: torch.Tensor, b: torch.Tensor, lut: torch.Tensor | None = None) -> torch.Tensor:
    """codes uint8 [rows, k], scale/bias [rows, k/GROUP], table [1 or rows, levels] or None -> float32 [rows, k]."""
    rows, k = codes.shape
    v = codes.float() if lut is None else torch.gather(lut.expand(rows, -1), 1, codes.long())
    return (v.reshape(rows, k // GROUP, GROUP) * s.reshape(rows, -1, 1) + b.reshape(rows, -1, 1)).reshape(rows, k)


def _scale_bias_on_table(w: torch.Tensor, h: torch.Tensor, s: torch.Tensor, b: torch.Tensor,
                         lut: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`fit_affine`'s alternation from (s, b) with the levels of `lut` [rows, 2^bits] in place of the codes.

    w [rows, 1, GROUP], weights `h` broadcastable to it, s and b [rows, 1, 1]; scale and bias come back holding fp16.
    """
    n, tot = _weighting(w, h)
    mean_w = tot(w) / n
    mid = (lut[:, 1:] + lut[:, :-1]) / 2
    for _ in range(REFIT_ITERS):
        t = (w - b) / torch.where(s == 0, torch.ones_like(s), s)
        v = torch.gather(lut, 1, torch.searchsorted(mid, t.reshape(len(lut), -1))).reshape(w.shape)
        mean_v = tot(v) / n
        dv = v - mean_v
        var = tot(dv * dv)
        s = torch.where(var > 0, tot(dv * (w - mean_w)) / var.clamp_min(1e-30), s)
        b = mean_w - s * mean_v
    return s.half().float(), b.half().float()


def fit_feedback(w: torch.Tensor, hess: torch.Tensor, bits: int, damp: float = FEEDBACK_DAMP,
                 shrink: tuple[float, ...] = SHRINK,
                 lut: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """float32 [rows, k], input second moments [k, k] -> (codes uint8 [rows, k], scale, bias [rows, k/GROUP]).

    Minimises (w - w_hat) hess (w - w_hat)^T per row by error feedback: columns are coded in order and each column's
    error is spread over the columns not yet coded, through the Cholesky factor of the inverse of `hess` (with `damp`
    times its mean diagonal added). A group's scale and bias are fitted when its first column is reached, on the
    weights as the feedback has moved them. Decode stays `c * s + b`, or `lut[c] * s + b` when a table of increasing
    levels `lut` [1 or rows, 2^bits] is given (`fit_lut`'s, from 0 to 2^bits - 1); the table is held as given.
    """
    rows, k = w.shape
    top = (1 << bits) - 1
    h = hess.double()
    h = h + torch.eye(k, dtype=torch.float64) * (damp * h.diagonal().mean())
    u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    col_weight = hess.diagonal().float().clamp_min(1e-30).reshape(1, k // GROUP, GROUP)
    if lut is not None:
        lut = lut.expand(rows, -1).contiguous()
        lut64 = lut.double()
        mid64 = (lut64[:, 1:] + lut64[:, :-1]) / 2
    cur = w.double().clone()
    codes = torch.empty((rows, k), dtype=torch.uint8)
    scale, bias = torch.empty((rows, k // GROUP)), torch.empty((rows, k // GROUP))
    for g in range(k // GROUP):
        lo, hi = g * GROUP, (g + 1) * GROUP
        wg, hg = cur[:, lo:hi].float().reshape(rows, 1, GROUP), col_weight[:, g:g + 1]
        _, s, b = fit_affine(wg, bits, h=hg, shrink=shrink)
        if lut is not None:
            s, b = _scale_bias_on_table(wg, hg, s, b, lut)
        s, b = s.reshape(rows), b.reshape(rows)
        scale[:, g], bias[:, g] = s, b
        s64, b64 = torch.where(s == 0, torch.ones_like(s), s).double(), b.double()
        err = torch.empty((rows, GROUP), dtype=torch.float64)
        for j in range(lo, hi):
            t = (cur[:, j] - b64) / s64
            if lut is None:
                c = v = t.round_().clamp_(0, top)
            else:
                c = torch.searchsorted(mid64, t[:, None])
                v, c = torch.gather(lut64, 1, c)[:, 0], c[:, 0]
            codes[:, j] = c.to(torch.uint8)
            e = (cur[:, j] - (v * s.double() + b64)) / u[j, j]
            cur[:, j + 1:hi] -= e[:, None] * u[j, j + 1:hi]
            err[:, j - lo] = e
        cur[:, hi:] -= err @ u[lo:hi, hi:]
    return codes, scale, bias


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
    """One candidate: a code per projection on layers [first, last], exact q4 everywhere else.

    `coded` names each projection's code in `PROJECTIONS` order and `code_bytes` what one expert stores for it (bit
    planes and tables).
    """

    id: str
    coded: tuple[str, ...]
    first: int
    last: int
    code_bytes: tuple[int, ...]

    def modes(self, layer: int) -> dict[str, str]:
        on = self.first <= layer <= self.last
        return dict(zip(PROJECTIONS, self.coded if on else (Q4,) * len(PROJECTIONS)))

    def expert_bytes(self, layers: int) -> float:
        """Mean stored bytes of one expert over `layers` layers (the code of each projection plus scale and bias)."""
        on = self.last - self.first + 1
        return (on * sum(self.code_bytes) + (layers - on) * sum(Q4_CODE_BYTES.values())) / layers + SCALE_BIAS_BYTES


def parse_arm(spec: str, layers: int, stores: dict | None = None) -> Arm:
    """`MODE[/gu|/dn][@FIRST-LAST]` or `GATE_UP+DOWN[@FIRST-LAST]`, e.g. `q4`, `r3`, `r3/gu`, `n3@20-39`, `r3+n3`.

    A code is one of this module's or the name of a candidate store in `stores` (`store.Store` by name). `MODE/gu`
    is `MODE+q4`, `MODE/dn` is `q4+MODE`.
    """
    head, _, span = spec.partition('@')
    if '+' in head:
        coded = tuple(head.split('+'))
        if len(coded) != len(PROJECTIONS):
            raise ValueError(f'{spec!r}: expected GATE_UP+DOWN')
    else:
        mode, _, proj = head.partition('/')
        if proj and proj not in SHORT:
            raise ValueError(f'{spec!r}: projection must be gu or dn')
        coded = tuple(mode if not proj or SHORT[proj] == p else Q4 for p in PROJECTIONS)
    code_bytes = []
    for mode, p in zip(coded, PROJECTIONS):
        if stores and mode in stores:
            code_bytes.append(stores[mode].code_bytes(p))
        elif mode in BITS:
            code_bytes.append(Q4_CODE_BYTES[p] * BITS[mode] // 4)
        else:
            raise ValueError(f'{spec!r}: unknown code {mode!r}, expected one of {sorted(BITS) + sorted(stores or ())}')
    first, last = 0, layers - 1
    if span:
        a, _, z = span.partition('-')
        first, last = int(a), int(z)
        if not 0 <= first <= last < layers:
            raise ValueError(f'{spec!r}: layer range outside 0-{layers - 1}')
    return Arm(spec, coded, first, last, tuple(code_bytes))
