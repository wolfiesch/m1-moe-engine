#!/usr/bin/env python3
"""Derive the frozen generation-side cases from the Phase 1 locked prompt set (phase1/reference/prompts.py build_specs()).

Only the FIRST user request of tool_weather, tool_event, tool_roundtrip and tool_json_extract is kept as model input.
Everything authored after it (assistant answers, reasoning, tool results, the roundtrip summary) is excluded from the
input and only its first assistant turn is read as the expectation:
  * tool cases: the single authored tool call (function name + arguments);
  * tool_json_extract: the authored strict-JSON assistant content (parsed into the expected field map).

    uv run --with tiktoken,numpy,tokenizers,jinja2 python3 phase2/tests/tool_quality/derive_cases.py [--check]

Writes cases.json beside this file; --check re-derives and fails if the committed cases.json differs.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

NAMES = ('tool_weather', 'tool_event', 'tool_roundtrip', 'tool_json_extract')
INVOICE_KEYS = ['vendor', 'invoice_number', 'date', 'total_eur']


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def derive():
    from phase1.reference.prompts import TOOLS, build_specs
    specs = {s.name: s for s in build_specs()}
    cases = []
    for name in NAMES:
        spec = specs[name]
        user, authored = spec.messages[0], spec.messages[1:]
        assert user['role'] == 'user' and set(user) == {'role', 'content'}, name
        assert authored and authored[0]['role'] == 'assistant', name
        first = authored[0]
        if spec.tools:
            assert spec.tools == TOOLS, name
            calls = first['tool_calls']
            assert len(calls) == 1 and not first.get('content'), name
            fn = calls[0]['function']
            kind, expected = 'tool_call', {'function': fn['name'], 'arguments': fn['arguments']}
        else:
            assert name == 'tool_json_extract' and 'tool_calls' not in first, name
            fields = json.loads(first['content'])
            assert list(fields) == INVOICE_KEYS, fields
            kind, expected = 'strict_json', {'format': 'one JSON object, no other text', 'fields': fields}
        cases.append({
            'name': name, 'kind': kind, 'search_in_phase1': spec.search,
            'tools_offered': bool(spec.tools), 'user_message': user, 'expected': expected,
            'excluded_authored_turns': {'roles': [m['role'] for m in authored],
                                        'sha256': hashlib.sha256(canon(authored).encode()).hexdigest()},
        })
    return {'schema': 'tool-quality-cases/1',
            'source': 'phase1/reference/prompts.py build_specs(); first user request only, expectation from the first authored assistant turn',
            'tools': TOOLS, 'cases': cases}


def main():
    out = HERE / 'cases.json'
    text = json.dumps(derive(), indent=1, ensure_ascii=False) + '\n'
    if '--check' in sys.argv:
        if out.read_text() != text:
            sys.exit('cases.json differs from build_specs() derivation')
        print('cases.json equals the build_specs() derivation')
    else:
        out.write_text(text)
        print('wrote', out)


if __name__ == '__main__':
    main()
