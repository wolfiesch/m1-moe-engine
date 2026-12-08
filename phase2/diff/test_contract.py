"""Small synthetic tests only; use layer-diff --check on extracted model fixtures."""

import copy
import hashlib
import json
import os
import struct
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent.parent / 'src' / 'packfmt'
PAGE = 16384
ID = '0123456789abcdef0123456789abcdef'
RULE = 'affine-u-g64-f16sb-rne-v1'


def header(kind, size, meta, pack_id=ID):
    doc = json.dumps(meta, separators=(',', ':'), sort_keys=True).encode()
    pre = struct.pack('<8sII16sQQII', b'M1MOEPK\0', 1, kind, bytes.fromhex(pack_id), size, PAGE, len(doc), 0)
    prefix = (pre + doc).ljust(PAGE - 4, b'\0')
    return prefix + struct.pack('<I', zlib.crc32(prefix))


def make_pack(root):
    (root / 'experts').mkdir()
    (root / 'engram').mkdir()
    model = dict(hidden=64, moe_intermediate=64, experts=2, layers=2,
                 ple_layer_ids=[2], split_ngram_parts=2, ple_embed_dim=128, ngram_size=2, heads_per_ngram=1)
    classes = dict(hyper_connections=5, engram_table=4)
    manifest = dict(format='m1moe-pack', format_version=1, pack_id=ID, complete=True, with_mtp=False,
                    alignment=dict(page=PAGE, plane=256, big_plane=1 << 20, engram_page=4096), model=model,
                    quant=dict(rule=RULE, group=64, expert_bits=4, scale_bias_dtype='float16', classes=classes),
                    files={}, engram=[])
    metas = {}

    def put(name, kind, meta, payload):
        size = PAGE + len(payload)
        manifest['files'][name] = dict(kind=['resident', 'experts', 'engram'][kind-1], bytes=size)
        metas[name] = meta
        (root / name).write_bytes(header(kind, size, meta) + payload)
        return dict(bytes=size, file=name)

    resident = bytearray(PAGE)
    q, scale, bias = b'\x34' * 40, b'\x00\x3c', b'\x00\x40'
    resident[:40] = q
    resident[256:258] = scale
    resident[512:514] = bias
    struct.pack_into('<q', resident, 768, -42)
    t = [dict(name='weights.mix', dtype='BF16', shape=[1, 64], storage='affine', bits=5,
              planes=dict(q=[PAGE, 40], scale=[PAGE+256, 2], bias=[PAGE+512, 2]), crc32=zlib.crc32(q + scale + bias),
              **{'class': 'hyper_connections'}),
         dict(name='weights.scalar', dtype='I64', shape=[], storage='raw', planes=dict(data=[PAGE+768, 8]),
              crc32=zlib.crc32(resident[768:776]), **{'class': 'verbatim'})]
    manifest['resident'] = put('resident.bin', 1, dict(tensors=2, quant_rule=RULE, plan=classes,
                                                      manifest='manifest.json'), resident) | dict(tensors=t)
    geo = dict(bits=4, group=64, stride=PAGE, blob_bytes=7168,
               tensors=dict(gate_up=dict(rows=128, k=64, planes=dict(q=[0, 4096], scale=[4096, 256], bias=[4352, 256])),
                            down=dict(rows=64, k=64, planes=dict(q=[4608, 2048], scale=[6656, 128], bias=[6912, 128]))))
    expert_files = []
    for layer in range(2):
        meta = geo | dict(layer=layer, mtp=False, hidden=64, inter=64, experts=2, first_offset=PAGE,
                          gate_up_interleave='row 2i=gate_i, row 2i+1=up_i')
        expert = bytearray(PAGE * 2)
        expert[0], expert[PAGE] = 5, 6
        crcs = [zlib.crc32(expert[:PAGE]), zlib.crc32(expert[PAGE:])]
        expert_files.append(put(f'experts/layer_{layer:02d}.bin', 2, meta, expert) |
                            dict(layer=layer, mtp=False, blob_crc32=crcs))
    manifest['experts'] = dict(geometry=geo, experts_per_file=2, first_offset=PAGE, files=expert_files)
    geo = dict(dim=128, bits=4, q_bytes=64, scale_bytes=4, row_bytes=72, rows_per_page=56, page_bytes=4096)
    sections, table = [], bytearray(PAGE * 2)
    table[PAGE] = 9
    for i in range(2):
        sections.append(dict(shard=i, row_start=i*60, rows=60, pages=2, offset=PAGE*(i+1), bytes=PAGE,
                             crc32=zlib.crc32(table[i*PAGE:(i+1)*PAGE])))
    keys = ('row_start', 'rows', 'pages', 'offset', 'bytes')
    meta = geo | dict(layer=1, rows=120, shards=2, sections=[[s[k] for k in keys] for s in sections])
    manifest['engram'].append(put('engram/layer_01.bin', 3, meta, table) |
                              dict(layer=1, rows=120, ple_layer_index=0, geometry=geo, sections=sections))
    (root / 'manifest.json').write_text(json.dumps(manifest))
    return manifest, metas


def put_fixture(root, views, layer=1):
    payload = bytearray()
    tensors = {}
    for name, (dtype, shape, data) in views.items():
        payload += bytes(-len(payload) % 16)
        tensors[name] = dict(dtype=dtype, shape=shape, offset=len(payload), bytes=len(data),
                             sha256=hashlib.sha256(data).hexdigest())
        payload += data
    (root / 'payload.bin').write_bytes(payload)
    index = dict(format='m1moe-fixture', version=1, pack_id=ID, layer=layer, tensors=tensors, alignment=16,
                 payload=dict(file='payload.bin', bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()))
    (root / 'index.json').write_text(json.dumps(index, sort_keys=True))
    return index


class ContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = tempfile.TemporaryDirectory(prefix='m1moe-contract-')
        cls.addClassCleanup(cls.build.cleanup)
        cls.packcheck = Path(cls.build.name) / 'packcheck'
        cls.diff = Path(cls.build.name) / 'layer-diff'
        cc = [os.environ.get('CC', 'clang'), '-std=c11', '-Wall', '-Wextra', '-Werror', '-pedantic']
        subprocess.run([*cc, HERE / 'test_packfmt.c', NATIVE / 'packfmt.c', NATIVE / 'internal.c',
                        '-lz', '-o', cls.packcheck], check=True)
        subprocess.run([*cc, HERE / 'main.c', HERE / 'fixture.c', HERE / 'diff.c', NATIVE / 'internal.c',
                        '-lm', '-o', cls.diff], check=True)

    def setUp(self):
        d = tempfile.TemporaryDirectory(prefix='m1moe-cases-')
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def run_expected(self, command, expected=0, contains=''):
        proc = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, expected, proc.stdout + proc.stderr)
        self.assertIn(contains, proc.stdout + proc.stderr)
        return proc.stdout

    def test_pack_offsets_and_payload_crcs(self):
        make_pack(self.root)
        self.run_expected([self.packcheck, self.root, '0'])
        for i, (name, at) in enumerate((('resident.bin', PAGE), ('experts/layer_01.bin', PAGE*2),
                                       ('engram/layer_01.bin', PAGE*2)), 1):
            with (self.root / name).open('r+b') as file:
                file.seek(at)
                original = file.read(1)
                file.seek(at)
                file.write(b'\xff')
            self.run_expected([self.packcheck, self.root, '0', str(i)])
            with (self.root / name).open('r+b') as file:
                file.seek(at)
                file.write(original)

    def test_pack_rejects_bad_headers_sizes_and_manifest(self):
        manifest, metas = make_pack(self.root)
        native = self.root / 'engram/layer_01.bin'
        good = native.read_bytes()
        native.write_bytes(good[:-1])
        self.run_expected([self.packcheck, self.root, '2'], contains='engram')
        native.write_bytes(good[:90] + bytes([good[90] ^ 1]) + good[91:])
        self.run_expected([self.packcheck, self.root, '4'], contains='header CRC32')
        native.write_bytes(header(3, len(good), metas['engram/layer_01.bin'], 'ab'*16) + good[PAGE:])
        self.run_expected([self.packcheck, self.root, '2'], contains='engram')
        bad_head = copy.deepcopy(metas['engram/layer_01.bin'])
        bad_head['sections'][1][3] += 4096
        native.write_bytes(header(3, len(good), bad_head) + good[PAGE:])
        self.run_expected([self.packcheck, self.root, '2'], contains='engram')
        native.write_bytes(good)
        bad_manifest = self.root / 'manifest.json'
        bad_manifest.write_text(json.dumps(manifest)[:-1] + ',"complet\\u0065":false}')
        self.run_expected([self.packcheck, self.root, '2'], contains='manifest.json')
        manifest['resident']['tensors'][0]['planes']['scale'][0] = PAGE
        bad_manifest.write_text(json.dumps(manifest))
        self.run_expected([self.packcheck, self.root, '2'], contains='resident.bin')

    def call_diff(self, *bounds, expected=0, contains=''):
        return self.run_expected([self.diff, self.root, 'candidate', self.root, 'golden', self.root,
                                  'packed', *bounds], expected, contains)

    def test_diff_separates_math_from_quant_drift(self):
        put_fixture(self.root, {'packed': ('F32', [2], struct.pack('<ff', 2, 0)),
                                'golden': ('BF16', [2], struct.pack('<HH', 0x3f80, 0)),
                                'candidate': ('F32', [2], struct.pack('<ff', 2.125, 0.25))})
        out = self.call_diff('0.25', '0.14', '0.5', '0.5')
        self.assertIn('kernel_math maxabs=0.25 rel_l2=0.13975424859373686 max_point_rel=0.5', out)
        self.assertIn('quant_drift maxabs=1 rel_l2=1 max_point_rel=1', out)
        self.assertIn('total_vs_bf16 maxabs=1.125', out)
        self.call_diff('0.125', '0.14', '0.5', '0.5', expected=1, contains='exceeds budget')
        self.call_diff('1', '0.14', '0.5', expected=1, contains='max_point_rel=inf')

    def test_diff_fp16_subnormals_zero_shapes_dtypes_and_nonfinite(self):
        entries = {'packed': ('F16', [2], struct.pack('<HH', 1, 0x8000)),
                   'golden': ('BF16', [2], struct.pack('<HH', 0, 0)),
                   'candidate': ('F16', [2], struct.pack('<HH', 1, 0))}
        put_fixture(self.root, entries)
        self.call_diff('0', '0', '0', contains='quant_drift maxabs=5.9604644775390625e-08 rel_l2=inf')
        for candidate, message in (
            (('F16', [1, 2], entries['candidate'][2]), 'exact shape'),
            (('BF16', [2], entries['candidate'][2]), 'candidate/packed dtype'),
            (('F16', [2], struct.pack('<HH', 0x7e00, 0)), 'candidate has NaN/Inf at flat element 0'),
        ):
            put_fixture(self.root, entries | {'candidate': candidate})
            self.call_diff('1', '1', '1', expected=2, contains=message)
        put_fixture(self.root, {name: (dtype, [0], b'') for name, (dtype, _, _) in entries.items()})
        self.call_diff('1', '1', '1', expected=2, contains='nonempty dense tensors')

    def test_reader_rejects_truncated_bad_hash_and_overlap(self):
        index = put_fixture(self.root, {'a': ('U8', [1], b'a'), 'b': ('I16', [], b'\xff\xff')})
        payload = self.root / 'payload.bin'
        good = payload.read_bytes()
        self.run_expected([self.diff, '--check', self.root], contains='layer=1 tensors=2')
        payload.write_bytes(good[:-1])
        self.run_expected([self.diff, '--check', self.root], 2, 'payload size/metadata mismatch')
        payload.write_bytes(b'X' + good[1:])
        self.run_expected([self.diff, '--check', self.root], 2, 'tensor SHA256 mismatch')
        payload.write_bytes(good)
        index['tensors']['b']['offset'] = 0
        (self.root / 'index.json').write_text(json.dumps(index))
        self.run_expected([self.diff, '--check', self.root], 2, 'overlapping payload range')


if __name__ == '__main__':
    unittest.main()
