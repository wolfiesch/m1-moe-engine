"""Native test packs: real captured rows in sparse files, plus a small exact-logit case."""
import ctypes
import ctypes.util
import json
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'diff'))
from test_contract import PAGE, RULE, header, make_pack

ROOT = Path(__file__).resolve().parents[2] / 'fixtures'
LM = 'model.language_model.'
PLE = 'layers.1.ple.'
libz = ctypes.CDLL(ctypes.util.find_library('z'))
combine = libz.crc32_combine
combine.argtypes = [ctypes.c_ulong, ctypes.c_ulong, ctypes.c_int64]
combine.restype = ctypes.c_ulong


def aligned(n, multiple):
    return (n + multiple - 1) // multiple * multiple


def zero_crc(n):
    result, span, crc = 0, 1, zlib.crc32(b'\0')
    while n:
        if n & 1:
            result = combine(result, crc, span)
        crc = combine(crc, crc, span)
        span *= 2
        n >>= 1
    return result


def write_sparse(f, size, patches, start):
    cursor, crc = 0, 0
    for offset, data in sorted(patches):
        assert cursor <= offset and offset + len(data) <= size
        gap = offset - cursor
        crc = combine(crc, zero_crc(gap), gap)
        crc = zlib.crc32(data, crc)
        f.seek(start + offset)
        f.write(data)
        cursor = offset + len(data)
    gap = size - cursor
    return combine(crc, zero_crc(gap), gap)


class Capture:
    def __init__(self, layer):
        d = ROOT / f'L{layer:02}'
        self.entries = json.loads((d / 'index.json').read_text())['tensors']
        self.payload = (d / 'payload.bin').open('rb')

    def read(self, key):
        v = self.entries[key]
        self.payload.seek(v['offset'])
        data = self.payload.read(v['bytes'])
        assert len(data) == v['bytes']
        return data

    def ids(self, base):
        return [v[0] for v in struct.iter_unpack('<q', self.read(base + '.ids'))]

    def planes(self, base):
        return [self.read(base + '.' + plane) for plane in ('q', 'scale', 'bias')]


class Resident:
    def __init__(self, root, manifest):
        self.f = (root / 'resident.bin').open('w+b')
        self.manifest, self.tensors, self.offset = manifest, [], PAGE

    def tensor(self, name, dtype, shape, cls, specs):
        planes, crc = {}, 0
        for key, (size, patches) in specs.items():
            self.offset = aligned(self.offset, PAGE if size >= (1 << 20) else 256)
            parts = write_sparse(self.f, size, patches, self.offset)
            crc = combine(crc, parts, size)
            planes[key] = [self.offset, size]
            self.offset += size
        t = dict(name=name, dtype=dtype, shape=shape, planes=planes, crc32=crc, **{'class': cls})
        if cls == 'verbatim':
            t['storage'] = 'raw'
        else:
            t.update(storage='affine', bits=self.manifest['quant']['classes'][cls])
        self.tensors.append(t)

    def raw(self, name, dtype, shape, data):
        self.tensor(name, dtype, shape, 'verbatim', dict(data=(len(data), [(0, data)])))

    def matrix(self, name, cls, rows, cols, patches=(), ids=None):
        default_bits = self.manifest['quant']['classes'][cls]
        width = [cols * default_bits // 8, cols // 32, cols // 32]
        specs = {}
        for i, plane in enumerate(('q', 'scale', 'bias')):
            w = width[i]
            if not patches:
                spans = []
            elif ids is None:
                assert len(patches[i]) == rows * w
                spans = [(0, patches[i])]
            else:
                assert len(patches[i]) == len(ids) * w
                spans = [(row * w, patches[i][j*w:(j+1)*w]) for j, row in enumerate(ids)]
            specs[plane] = (rows * w, spans)
        self.tensor(name, 'BF16', [rows, cols], cls, specs)

    def finish(self):
        size = aligned(self.offset, PAGE)
        self.f.seek(0)
        self.f.write(header(1, size, dict(tensors=len(self.tensors), quant_rule=RULE,
                                         plan=self.manifest['quant']['classes'], manifest='manifest.json')))
        self.f.truncate(size)
        self.f.close()
        self.manifest['resident'] = dict(file='resident.bin', bytes=size, tensors=self.tensors)
        self.manifest['files']['resident.bin']['bytes'] = size


def real_pack(root):
    m, _ = make_pack(root)
    config = json.loads((ROOT / 'common' / 'config.json').read_text())['text_config']
    h, r, v = (config[k] for k in ('hidden_size', 'hc_lowrank', 'vocab_size'))
    a, b = Capture(0), Capture(1)
    m['quant']['classes'].update(embedding=4, lm_head=4, hyper_connections=8, engram_fusion=8)
    m['model'].update(ngram_size=3, heads_per_ngram=8, ple_embed_dim=2048)
    resident = Resident(root, m)
    resident.matrix(LM + 'embed_tokens.weight', 'embedding', v, h,
                    a.planes('embed_tokens.rows'), a.ids('embed_tokens.rows'))
    # No full checkpoint/head is needed to validate ingress or PLE. Register a
    # structurally valid zero head; the independent small pack tests egress.
    resident.matrix('lm_head.weight', 'lm_head', v, h)
    tail = 'hyper_connection_mixer.'
    raw = 'hc_norm.weight'
    mix_source = 'layers.1.attn_hyper_connection.'
    resident.raw(LM + tail + raw, 'BF16', [4*h], b.read(mix_source + raw))
    for w, dims in [('down', (r, 4*h)), ('up', (4*h, r))]:
        name = f'input_mix_weight_{w}.weight'
        resident.matrix(LM + tail + name, 'hyper_connections', *dims, b.planes(mix_source + name))
    for w, dims in [('key', (4*h, 2048)), ('value', (h, 2048))]:
        name = f'{w}_proj.weight'
        resident.matrix(LM + PLE + name, 'engram_fusion', *dims, b.planes(PLE + name))
    for name in ('norm_key.weight', 'norm_query.weight', 'norm_conv.weight', 'conv1d.weight',
                 'ple_embedding.layer_multipliers', 'ple_embedding.ngram_heads_offsets',
                 'ple_embedding.ngram_heads_vocab_sizes'):
        src = b.entries[PLE + name]
        resident.raw(LM + PLE + name, src['dtype'], src['shape'], b.read(PLE + name))
    resident.finish()
    base = PLE + 'ple_embedding.ngram_embedding.rows'
    ids = b.ids(base)
    q, scale, bias = b.planes(base)
    total = 160_003_584
    name = 'engram/layer_01.bin'
    path = root / name
    sections, start = [], PAGE
    with path.open('w+b') as f:
        for shard in range(2):
            row_start, rows = shard * (total//2), total//2
            pages = (rows + 55) // 56
            length = aligned(pages * 4096, PAGE)
            patches = []
            for i, row in enumerate(ids):
                if row_start <= row < row_start + rows:
                    j = row - row_start
                    patches.append((j//56 * 4096 + (j%56) * 72,
                                    q[i*64:(i+1)*64] + scale[i*4:(i+1)*4] + bias[i*4:(i+1)*4]))
            crc = write_sparse(f, length, patches, start)
            sections.append(dict(shard=shard, row_start=row_start, rows=rows, pages=pages,
                                 offset=start, bytes=length, crc32=crc))
            start += length
        geometry = m['engram'][0]['geometry']
        keys = ('row_start', 'rows', 'pages', 'offset', 'bytes')
        meta = geometry | dict(layer=1, rows=total, shards=2, sections=[[s[k] for k in keys] for s in sections])
        f.seek(0)
        f.write(header(3, start, meta))
        f.truncate(start)
    m['engram'][0].update(rows=total, bytes=start, sections=sections)
    m['files'][name]['bytes'] = start
    (root / 'manifest.json').write_text(json.dumps(m))


def logits_pack(root):
    m, _ = make_pack(root)
    m['quant']['classes'].update(embedding=4, lm_head=4, hyper_connections=8)
    v, h, r = 513, 64, 64
    resident = Resident(root, m)
    resident.matrix(LM + 'embed_tokens.weight', 'embedding', v, h)
    q = bytearray(v*h//2)
    scale, bias = bytearray(), bytearray()
    for token in range(v):
        pos, neg = token in (17, 401), token in (3, 450)
        q[token*h//2] = 3 if pos else 0 if neg else 1
        scale += struct.pack('<e', .5 if pos else .25)
        bias += struct.pack('<e', -.5 if pos else -1.0 if neg else 0.0)
    resident.matrix('lm_head.weight', 'lm_head', v, h, [q, scale, bias])
    prefix = LM + 'hyper_connection_mixer.'
    resident.raw(prefix + 'hc_norm.weight', 'BF16', [4*h], bytes(8*h))
    resident.matrix(prefix + 'input_mix_weight_down.weight', 'hyper_connections', r, 4*h)
    resident.matrix(prefix + 'input_mix_weight_up.weight', 'hyper_connections', 4*h, r)
    resident.finish()
    (root / 'manifest.json').write_text(json.dumps(m))


out = Path(sys.argv[1])
for name, fn in [('real', real_pack), ('logits', logits_pack)]:
    root = out / name
    root.mkdir()
    fn(root)
