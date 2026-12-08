"""Stage only the selected real fixture blobs; other offsets are sparse, never requested.

The disposable FORMAT.md §§2/6 envelope retains original offsets and CRCs.
Its resident and Engram payloads are empty: this is not an inference pack.
"""
import gzip
import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path

PAGE = 16384
SELECTED = {0: (2, 5, 8, 21, 25, 48), 1: (21, 25, 48)}


def header(kind, size, meta, pack_id):
    doc = json.dumps(meta, separators=(',', ':'), sort_keys=True).encode()
    assert len(doc) <= PAGE - 60
    prefix = struct.pack('<8sII16sQQII', b'M1MOEPK\0', 1, kind, bytes.fromhex(pack_id), size, PAGE, len(doc), 0)
    prefix = (prefix + doc).ljust(PAGE - 4, b'\0')
    return prefix + struct.pack('<I', zlib.crc32(prefix))


def write_pack(repo, destination):
    with gzip.open(repo / 'phase1/results/packed-manifest.json.gz', 'rt') as stream:
        source = json.load(stream)
    pack_id, quant = source['pack_id'], source['quant']
    ex, model = source['experts'], source['model']
    geo, first, count = ex['geometry'], ex['first_offset'], ex['experts_per_file']
    stride = geo['stride']
    size = first + count * stride
    model = {key: model[key] for key in ('hidden', 'moe_intermediate', 'experts')}
    model['layers'] = len(SELECTED)
    model['ple_layer_ids'] = []
    manifest = {key: source[key] for key in ('format', 'format_version', 'pack_id', 'complete', 'alignment', 'quant')}
    manifest.update(model=model, with_mtp=False, engram=[], files={},
                    resident={'file': 'resident.bin', 'bytes': PAGE, 'tensors': []},
                    experts={'geometry': geo, 'first_offset': first, 'experts_per_file': count, 'files': []})
    destination.mkdir()
    (destination / 'experts').mkdir()
    meta = {'tensors': 0, 'quant_rule': quant['rule'], 'plan': quant['classes'], 'manifest': 'manifest.json'}
    (destination / 'resident.bin').write_bytes(header(1, PAGE, meta, pack_id))
    manifest['files']['resident.bin'] = {'kind': 'resident', 'bytes': PAGE}

    for layer, ids in SELECTED.items():
        file = next(entry for entry in ex['files'] if entry['layer'] == layer and not entry['mtp'])
        rel = file['file']
        assert file['bytes'] == size
        manifest['files'][rel] = {'kind': 'experts', 'bytes': size}
        manifest['experts']['files'].append(file)
        meta = geo | {'layer': layer, 'mtp': False, 'hidden': model['hidden'], 'inter': model['moe_intermediate'],
                      'experts': count, 'first_offset': first, 'gate_up_interleave': 'row 2i=gate_i, row 2i+1=up_i'}
        fixture = repo / 'phase2/fixtures' / f'L{layer:02d}'
        index = json.loads((fixture / 'index.json').read_text())
        assert index['pack_id'] == pack_id
        with (fixture / 'payload.bin').open('rb') as payload, (destination / rel).open('wb') as out:
            out.write(header(2, size, meta, pack_id))
            for expert in ids:
                blob = bytearray(stride)
                start = first + expert * stride
                for tensor, matrix in geo['tensors'].items():
                    for plane, (offset, length) in matrix['planes'].items():
                        entry = index['tensors'][f'layers.{layer}.experts.{expert}.{tensor}.{plane}']
                        provenance = entry['source']
                        assert (provenance['file'], provenance['offset'], provenance['blob_offset']) == (rel, start + offset, start)
                        assert length == entry['bytes'] == provenance['bytes']
                        payload.seek(entry['offset'])
                        data = payload.read(length)
                        assert hashlib.sha256(data).hexdigest() == entry['sha256']
                        blob[offset:offset + length] = data
                assert zlib.crc32(blob) == file['blob_crc32'][expert]
                out.seek(start)
                out.write(blob)
            out.truncate(size)
    (destination / 'manifest.json').write_text(json.dumps(manifest))


if __name__ == '__main__':
    write_pack(Path(sys.argv[1]), Path(sys.argv[2]))
