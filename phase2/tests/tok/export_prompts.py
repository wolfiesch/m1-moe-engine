#!/usr/bin/env python3
"""Export the 20 phase1 prompt specs as raw OpenAI-style chat inputs (messages + tools only, no token IDs) so the
C tokenizer starts from the conversation, not from pretokenized data.

    python3 phase2/tests/tok/export_prompts.py [OUT.json]    (default: phase2/tests/tok/data/prompts_in.json)

Needs only the standard library plus the repo's phase1.reference.prompts (which imports tiktoken at import time).
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from phase1.reference.prompts import build_specs  # noqa: E402


def main() -> int:
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'phase2/tests/tok/data/prompts_in.json'
    specs = build_specs()
    doc = {'format': 'q4-prompt-inputs-v1',
           'source': 'phase1/reference/prompts.py build_specs()',
           'prompts': [{'name': s.name, 'domain': s.domain, 'messages': s.messages, 'tools': s.tools or None}
                       for s in specs]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f'wrote {out} ({len(specs)} prompts)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
