"""Independent Sprint 3C blueprint §2–3 oracle; native source offsets from FORMAT.md §6.

Uses eight CRC-checked layer-0 experts. The same group-aligned slices are
used for both high alignments, so no full layer, resident file, or production
split/decode implementation is needed.
"""

import json
import math
import random
import struct
import sys
import zlib
from itertools import chain
from pathlib import Path

PAGE, GROUP = 16384, 64
H, I, S, B = 384, 128, 64, 9
IDS = (0, 2, 7, 12, 31, 63, 127, 255)   # Source IDs, remapped to local IDs 0…7.
ROUTE = (6, 2, 4, 7, 1, 3, 0, 5)        # Kernel-visible IDs in rank order.
MIXED = 0x89                            # Missing ranks 0, 3, 7.


def align(n, a):
    return (n + a - 1) // a * a


def pack(bits, codes, shift=0):
    mask, per_byte = (1 << bits) - 1, 8 // bits
    return bytes(sum(((q >> shift) & mask) << (k * bits) for k, q in enumerate(codes[i:i + per_byte]))
                 for i in range(0, len(codes), per_byte))


def write_floats(path, values):
    path.write_bytes(struct.pack(f'<{len(values)}f', *values))


def codes_probe(out):
    # Every position in an 8-element word sees every source Q4 nibble, and
    # positions differ within a word to detect swapped hi/lo lanes.
    words = [tuple((w + 5 * i) % 16 for i in range(8)) for w in range(16)]
    samples = sum(words, ())
    (out / 'probe-hi').write_bytes(pack(2, samples, 2))
    (out / 'probe-lo2').write_bytes(pack(2, samples))
    (out / 'probe-lo1').write_bytes(pack(1, samples, 1))
    golden = []
    for q in words:
        mid3 = tuple(2 * (v // 2) + 0.5 for v in q)
        mid2 = tuple(4 * (v // 4) + 1.5 for v in q)
        golden.extend(q + q + mid3 + mid3 + mid2 + mid2 + mid2 + mid2)
    write_floats(out / 'probe-gold', golden)


def expert_matrices(blob, tensors):
    # The source gate/up is already interleaved. Slice intermediates [64,192)
    # in both matrices, and the same hidden features [128,512) in and out.
    for name, first_row, first_col, rows, cols in (
        ('gate_up', 128, 128, 2 * I, H), ('down', 128, 64, H, I),
    ):
        spec = tensors[name]
        stride = spec['k'] // 2
        q, scale, bias = (spec['planes'][p][0] for p in ('q', 'scale', 'bias'))
        for row in range(first_row, first_row + rows):
            start = q + row * stride + first_col // 2
            codes = tuple(c for b in blob[start:start + cols // 2] for c in (b % 16, b // 16))
            meta = 2 * (row * spec['k'] + first_col) // GROUP
            fmt = f'<{cols // GROUP}e'
            yield name, codes, struct.unpack_from(fmt, blob, scale + meta), struct.unpack_from(fmt, blob, bias + meta)


def fit_store(rows, np):
    # The fitted store keeps checkpoint row order [gate; up] and nibble-packed 3-bit codes. Its code
    # here is v // 2 with scale 2 * s and bias b, which decodes to the v3hit weights above.
    wire = [row for row in rows if row[0] == 'gate_up']
    source = wire[0::2] + wire[1::2]
    q = np.array([[a // 2 | (b // 2) << 4 for a, b in zip(r[1][0::2], r[1][1::2])] for r in source], dtype='u1')
    s = np.array([[2 * x for x in r[2]] for r in source], dtype='<f2')
    assert np.isfinite(s).all()
    return q, s, np.array([r[3] for r in source], dtype='<f2')


def padded_planes(planes, a, end):
    out = bytearray()
    for p in planes:
        out.extend(bytes(-len(out) % a))
        out.extend(p)
    out.extend(bytes(-len(out) % end))
    return out


def f16(x):
    return struct.unpack('<e', struct.pack('<e', x))[0]


def mode_data(rows):
    # Construct raw record planes and independent FP64 affine weights. The
    # oracle does not decode its own packed bytes to produce expected output.
    native, hi1, hi2, hi3 = [], [], [], []
    lo1, lo2, lo3 = bytearray(), bytearray(), bytearray()
    weights = {mode: [] for mode in ('exact', 'v1mid', 'mid3', 'mid2', 'v3hit', 'v3mid')}
    for name in ('gate_up', 'down'):
        q4, high, scales, biases, biases3, qs, qb, ms, mb = (bytearray() for _ in range(9))
        wk = {mode: [] for mode in weights}
        fitted = name == 'gate_up'
        for _, q, s, b in (row for row in rows if row[0] == name):
            smax, bmax = max(s), max(map(abs, b))
            sc = tuple(round(x / smax * 255) if smax else 0 for x in s)
            bc = tuple(round(x / bmax * 127) if bmax else 0 for x in b)
            q4.extend(pack(4, q))
            high.extend(pack(2, q, 2))
            lo2.extend(pack(2, q))
            lo1.extend(pack(1, q, 1))
            # v3 gate_up: the fitted 3-bit code is v // 2 with scale 2 * s and bias b, so the record keeps
            # s and stores b - s / 2 rounded once to F16. v3 down is v1.
            b3 = tuple(f16(y - x / 2) for x, y in zip(s, b)) if fitted else b
            lo3.extend(pack(1, q, 1) if fitted else pack(2, q))
            scales.extend(struct.pack(f'<{len(s)}e', *s))
            biases.extend(struct.pack(f'<{len(b)}e', *b))
            biases3.extend(struct.pack(f'<{len(b3)}e', *b3))
            qs.extend(bytes(sc))
            qb.extend(bytes(x % 256 for x in bc))
            ms.extend(struct.pack('<e', smax))
            mb.extend(struct.pack('<e', bmax))
            for mode, transform, ss, bb in (
                ('exact', int, s, b),
                ('v1mid', lambda v: 4 * (v // 4) + 1.5, s, b),
                ('mid3', lambda v: 2 * (v // 2) + 0.5, [x * smax / 255 for x in sc], [x * bmax / 127 for x in bc]),
                ('mid2', lambda v: 4 * (v // 4) + 1.5, [x * smax / 255 for x in sc], [x * bmax / 127 for x in bc]),
                ('v3hit', (lambda v: 2 * (v // 2) + 0.5) if fitted else int, s, b3),
                ('v3mid', lambda v: 4 * (v // 4) + 1.5, s, b3),
            ):
                wk[mode].append(tuple(transform(v) * ss[i // GROUP] + bb[i // GROUP] for i, v in enumerate(q)))
        native.extend((q4, scales, biases))
        hi1.extend((high, scales, biases))
        hi2.extend((high, qs, qb, ms, mb))
        hi3.extend((high, scales, biases3))
        for mode, matrices in weights.items():
            matrices.append(wk[mode])
    return (padded_planes(native, 256, PAGE), padded_planes(hi1, 256, PAGE), padded_planes(hi2, 256, 256),
            padded_planes(hi3, 256, PAGE), lo2, lo1, lo3, weights)


def projection_gold(out, mode, hit, miss, mask, weights, inputs):
    activated, down, shared, output = [], [], [], []
    for x in inputs:
        xsum = sum(x)
        # Synthetic resident weights: Q4 gate -1/128, Q8 up 1/256,
        # Q4 down 1/128 and zero shared-router logit.
        g, u = -xsum / 128, xsum / 256
        sa = (g / (1 + math.exp(-g))) * u
        so = (S * sa) / 128
        shared.extend([so] * H)
        rank_weights = [math.exp((8 - r) * xsum / 1024) for r in range(8)]
        z = sum(rank_weights)
        merged = [0.5 * so] * H
        for rank, expert in enumerate(ROUTE):
            gu, dw = weights[expert][miss if (mask >> rank) & 1 else hit]
            ab = [math.sumprod(row, x) for row in gu]
            a = [(g / (1 + math.exp(-g))) * u for g, u in zip(ab[::2], ab[1::2])]
            d = [math.sumprod(row, a) for row in dw]
            activated.extend(a)
            down.extend(d)
            rw = rank_weights[rank] / z
            merged = [y + rw * v for y, v in zip(merged, d)]
        activated.extend([sa] * S)
        output.extend(merged)
    write_floats(out / f'{mode}-gold', activated + down + shared + output)


def main(out, base):
    # Exercise the real writer at the Metal boundary. Keep the independent
    # scalar reference for bit packing, coefficients, and projection goldens.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'phase1/pack'))
    import split
    import numpy as np
    compact = split.split_geometry(H, I, len(IDS), version=2)
    fitted = split.split_geometry(H, I, len(IDS), version=3)
    spec = json.loads((base / 'manifest.json').read_text())
    assert spec['pack_id'] == '8efc6d133ee4afebcfb5b526ab2cf6c7'
    experts = spec['experts']
    layer = experts['files'][0]
    assert layer['layer'] == 0 and not layer['mtp']
    geometry = experts['geometry']
    assert geometry['bits'] == 4 and geometry['group'] == GROUP
    native, v1hi, v2hi, v3hi, v1lo, v2lo, v3lo, weights = ([] for _ in range(8))
    with (base / layer['file']).open('rb') as f:
        for eid in IDS:
            f.seek(experts['first_offset'] + eid * geometry['stride'])
            blob = f.read(geometry['stride'])
            assert len(blob) == geometry['stride'] and zlib.crc32(blob) == layer['blob_crc32'][eid]
            rows = list(expert_matrices(blob, geometry['tensors']))
            n, h1, h2, h3, l1, l2, l3, w = mode_data(rows)
            fit_hi, fit_lo = split.split_blob(n, fitted, gate_up_fit=fit_store(rows, np))
            assert fit_hi + bytes(-len(fit_hi) % PAGE) == h3 and fit_lo == l3, f'fitted wire mismatch for source expert {eid}'
            packed_hi, packed_lo = split.split_blob(n, compact)
            assert packed_hi == h2 and packed_lo == l2, f'compact wire mismatch for source expert {eid}'
            native.append(n)
            v1hi.append(h1)
            v2hi.append(packed_hi)
            v1lo.append(l1)
            v2lo.append(packed_lo)
            v3hi.append(h3)
            v3lo.append(l3)
            weights.append(w)
    for name, records in (
        ('base', native), ('v1hi', [bytes(PAGE), *v1hi]), ('v3hi', [bytes(PAGE), *v3hi]),
        ('v1lo', [p + bytes(-len(p) % PAGE) for p in reversed(v1lo)]),
        ('v2lo', [p + bytes(-len(p) % PAGE) for p in reversed(v2lo)]),
        ('v3lo', [p + bytes(-len(p) % PAGE) for p in reversed(v3lo)]),
    ):
        (out / name).write_bytes(b''.join(records))
    for count in (8, 16):
        size = len(v2hi[0])
        stride = size if count * size % PAGE == 0 else align(size, PAGE)
        assert (stride == size) == (count == 16)
        prefix = [bytes(PAGE)] if count == 8 else []  # compact v2 layer as seen by the cache
        hi = [*prefix, *(p + bytes(stride - size) for p in v2hi), bytes((count - 8) * stride)]
        (out / f'v2hi{count}').write_bytes(b''.join(hi))
    rng = random.Random(20261208)
    inputs = [[rng.randrange(-64, 128) / 128 for _ in range(H)] for _ in range(B)]
    write_floats(out / 'inputs', tuple(chain.from_iterable(inputs)))
    codes_probe(out)
    for name, hit, miss, mask in (
        ('exact', 'exact', 'exact', 0), ('v1-mixed', 'exact', 'v1mid', MIXED),
        ('v2-hit', 'mid3', 'mid2', 0), ('v2-mixed', 'mid3', 'mid2', MIXED), ('v2-miss', 'mid3', 'mid2', 0xff),
        ('v3-hit', 'v3hit', 'v3mid', 0), ('v3-mixed', 'v3hit', 'v3mid', MIXED), ('v3-miss', 'v3hit', 'v3mid', 0xff),
    ):
        projection_gold(out, name, hit, miss, mask, weights, inputs)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
