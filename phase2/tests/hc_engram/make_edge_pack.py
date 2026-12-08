"""Mark rows around page/shard edges in the native pack contract fixture."""
import json
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'diff'))
from test_contract import PAGE, make_pack

root = Path(sys.argv[1])
root.mkdir()
manifest, _ = make_pack(root)
engram = manifest['engram'][0]
path = root / engram['file']
payload = bytearray(path.read_bytes())
for row in (55, 56, 59, 60, 119):
    section = engram['sections'][row // 60]
    local = row % 60
    offset = section['offset'] + (local // 56) * 4096 + (local % 56) * 72
    payload[offset:offset + 72] = bytes([row]) * 64 + bytes([row+1]) * 4 + bytes([row+2]) * 4
for section in engram['sections']:
    offset = section['offset']
    section['crc32'] = zlib.crc32(payload[offset:offset + PAGE])
path.write_bytes(payload)
(root / 'manifest.json').write_text(json.dumps(manifest))
