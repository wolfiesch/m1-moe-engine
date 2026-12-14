#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo=$(CDPATH= cd -- "$here/../../.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/q4-bitcache-test.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

python3 "$here/stage.py" "$repo" "$tmp/base"
uv run --offline --with numpy python3 "$repo/phase1/pack/split.py" convert \
    --pack "$tmp/base" --out "$tmp/split" --layers 0,1 --experts 21,25,48 --min-free-gib 0
uv run --offline --with numpy python3 - "$repo" "$tmp/fit" << 'PY'
import json, sys
from pathlib import Path
import numpy as np
repo, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / 'phase1' / 'pack'))
import split as split_mod
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
experts, rows, k = 256, 1024, 2048
lo = rng.integers(0, 8, size=(experts, rows, k // 2), dtype=np.uint8)
hi = rng.integers(0, 8, size=(experts, rows, k // 2), dtype=np.uint8)
s = rng.uniform(0.01, 0.05, size=(experts, rows, k // split_mod.GROUP)).astype('<f2')
b = (-3.5 * s).astype('<f2')
np.save(out / 'layer_00.gate_up.q.npy', lo | (hi << 4))
np.save(out / 'layer_00.gate_up.s.npy', s)
np.save(out / 'layer_00.gate_up.b.npy', b)
(out / 'meta.json').write_text(json.dumps({
    'format': split_mod.FIT_FORMAT, 'kind': split_mod.FIT_KIND, 'bits': split_mod.FIT_BITS,
    'experts': experts, 'tensors': {'gate_up': {'rows': rows, 'k': k}}, 'layers': [0],
}))
PY
uv run --offline --with numpy python3 "$repo/phase1/pack/split.py" convert \
    --pack "$tmp/base" --out "$tmp/split_v4" --layers 0,1 --experts 21,25,48 \
    --gate-up-fit "$tmp/fit" --fit-layers 1 --min-free-gib 0
xcrun clang -std=c11 -Wall -Wextra -Werror -O2 -fobjc-arc \
    "$here/test_bitcache.m" "$repo/src/cache/bitcache.m" "$repo/src/cache/slab.m" "$repo/src/cache/budget.c" \
    "$repo/src/cache/pressure.m" "$repo/src/cache/pressure_policy.c" \
    "$repo/src/packfmt/bitplanes.c" "$repo/src/packfmt/packfmt.c" "$repo/src/packfmt/internal.c" \
    -framework Foundation -framework Metal -lz -o "$tmp/test_bitcache"
MTL_DEBUG_LAYER=1 "$tmp/test_bitcache" "$tmp/base" "$tmp/split" "$tmp/split_v4"
