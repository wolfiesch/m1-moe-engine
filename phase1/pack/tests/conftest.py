import sys
from pathlib import Path

PACK = Path(__file__).resolve().parent.parent
for p in (PACK, PACK / 'tests'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
