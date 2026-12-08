"""L00 packed token 0: materialize only its eight original expert blobs.

Reuse the native sparse test envelope (FORMAT.md §§2/6); produce the actual
sidecar through the production split converter (SPLIT.md expert-subset scope).
"""
import hashlib
import json
import struct
import sys
from pathlib import Path


def selected_experts(oracle):
    index = json.loads((oracle / 'index.json').read_text())
    entry = index['tensors']['moe.router.out.2']
    assert index['layer'] == 0 and entry['dtype'] == 'I64' and entry['shape'] == [8, 8]
    with (oracle / 'payload.bin').open('rb') as payload:
        payload.seek(entry['offset'])
        routes = payload.read(entry['bytes'])
    assert hashlib.sha256(routes).hexdigest() == entry['sha256']
    ids = struct.unpack_from('<8q', routes)
    assert len(set(ids)) == len(ids) and all(0 <= i < 256 for i in ids)
    return ids


def main(repo, scratch):
    sys.path.insert(0, str(repo / 'phase2/tests/cache'))
    import stage as native_fixture
    sys.path.insert(0, str(repo / 'phase1/pack'))
    import split

    experts = selected_experts(repo / 'phase2/oracle/results/L00')
    base = scratch / 'base'
    native_fixture.SELECTED = {0: experts}
    native_fixture.write_pack(repo, base)
    split.build_split(base, scratch / 'split', layers=[0], experts=list(experts), mtp=False, min_free_gib=0)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
