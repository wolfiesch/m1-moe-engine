#!/usr/bin/env python3
"""Render and lock the generation inputs of the tool-quality gate with the C-native ChatML renderer (m1moe chat --gen-prompt).

For every (mode, case) cell: write messages/<case>.json (exactly [first user request]) and tools.json, run
    m1moe chat --messages messages/<case>.json [--tools tools.json] --gen-prompt --format json [--thinking 0]
verify the rendered prompt STRUCTURALLY contains no authored assistant answer / history / tool result (roles are exactly
system, user, assistant; the assistant segment is only the generation prefix; the user segment decodes to the authored
request; no <tool_call>, </tool_call>, <tool_response> after the system block), cross-check against the pinned Python
encoder and the Phase 1 golden prompt prefix when those Python dependencies are importable, then write
inputs/<mode>/<case>.ids.json (the raw id array `generate` reads on stdin), inputs.json and lock.json.

    bash phase2/tests/tool_quality/make_inputs.sh            # build tokenizer-only m1moe, run this under uv (full cross-checks)
    python3 make_inputs.py --m1moe BIN [--out DIR] [--check] [--require-reference]

--check renders again and fails if any committed file differs. Digests are {path, sha256} records only.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import gate

LOGICAL = 'phase2/tests/tool_quality'
MODES = {'think': [], 'nothink': ['--thinking', '0']}
CONTROL_TEXT = {'im_start': '<|im_start|>', 'im_end': '<|im_end|>', 'endoftext': '<|endoftext|>', 'think_open': '<think>',
                'think_close': '</think>', 'tool_call_open': '<tool_call>', 'tool_call_close': '</tool_call>',
                'tool_response_open': '<tool_response>', 'tool_response_close': '</tool_response>'}
CAP = 256
LOCKED_SCRIPTS = ('derive_cases.py', 'make_inputs.py', 'gate.py', 'run_gate.py')
LOCKED_SOURCES = ('phase1/reference/prompts.py', 'phase2/fixtures/common/tokenizer/tiktoken.model',
                  'phase2/fixtures/common/tokenizer/tokenizer_config.json', 'phase2/fixtures/common/tokenizer/encoding_qwen4.py',
                  'phase2/fixtures/common/generation_config.json')
BUILD_SOURCES = ('phase2/tests/runtime/generate.m', 'phase2/tests/runtime/fresh_build.py', 'src/main.c', 'src/tok/chat.c',
                 'src/tok/chat.h', 'src/tok/bpe.c', 'src/tok/bpe.h', 'src/tok/json.c', 'src/tok/util.c', 'src/tok/utf8.c', 'src/tok/ucd.c')


class Writer:
    """Writes files under --out, or (--check) compares them with what is already there."""

    def __init__(self, out, check):
        self.out, self.check, self.written = out, check, {}

    def put(self, rel, text):
        self.written[rel] = text
        path = self.out / rel
        if self.check:
            if not path.exists() or path.read_text() != text:
                raise SystemExit(f'--check: {rel} differs from a fresh render')
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def record(self, rel):
        return {'path': f'{LOGICAL}/{rel}', 'sha256': hashlib.sha256(self.written[rel].encode()).hexdigest()}


def dump(obj, indent=None):
    return json.dumps(obj, indent=indent, ensure_ascii=False, separators=None if indent else (',', ':')) + '\n'


def source_record(rel):
    return {'path': rel, 'sha256': hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()}


def chat_argv(base, case, mode_args):
    """The m1moe chat arguments for one cell; base is the directory the committed files live in (logical or physical)."""
    argv = ['chat', '--messages', f'{base}/messages/{case["name"]}.json']
    if case['tools_offered']:
        argv += ['--tools', f'{base}/tools.json']
    return argv + ['--gen-prompt', '--format', 'json'] + mode_args


def control_ids(m1moe):
    replies = m1moe.batch('tokenize-batch', [{'text': t, 'special': True} for t in CONTROL_TEXT.values()])
    ids = {}
    for key, reply in zip(CONTROL_TEXT, replies):
        if len(reply['ids']) != 1:
            raise SystemExit(f'{CONTROL_TEXT[key]} must encode to one id, got {reply}')
        ids[key] = reply['ids'][0]
    if len(set(ids.values())) != len(ids):
        raise SystemExit('control ids are not distinct')
    return ids


def split_segments(ids, im_start):
    cuts = [i for i, t in enumerate(ids) if t == im_start]
    if not cuts or cuts[0] != 0:
        raise SystemExit('prompt does not start with <|im_start|>')
    return [ids[a:b] for a, b in zip(cuts, cuts[1:] + [len(ids)])]


def check_structure(m1moe, ids, text, case, mode, ctl, tools):
    """Raise unless the prompt is system + exactly the first user request + the bare generation prefix."""
    label = f'{case["name"]}/{mode}'
    segs = split_segments(ids, ctl['im_start'])
    roles = [m1moe.batch('decode-batch', [{'ids': s[1:2]}])[0]['text'] for s in segs]
    if roles != ['system', 'user', 'assistant']:
        raise SystemExit(f'{label}: roles {roles}, want system,user,assistant')
    system, user, assistant = segs
    newline = m1moe.batch('tokenize-batch', [{'text': '\n'}])[0]['ids']
    header = [ctl['im_start']] + m1moe.batch('tokenize-batch', [{'text': 'assistant\n'}])[0]['ids']
    if assistant[:len(header)] != header:
        raise SystemExit(f'{label}: last segment is not an assistant header')
    prefill = assistant[len(header):]
    want_prefill = [ctl['think_open']] + ([ctl['think_close']] if mode == 'nothink' else [])
    if prefill != want_prefill:
        raise SystemExit(f'{label}: assistant segment holds {prefill}, want only the generation prefix {want_prefill}')
    if user[-1 - len(newline):-len(newline)] != [ctl['im_end']] or user[-len(newline):] != newline:
        raise SystemExit(f'{label}: user segment is not closed by <|im_end|> + newline')
    content = m1moe.batch('decode-batch', [{'ids': user[1 + 1 + len(newline):-1 - len(newline)]}])[0]['text']
    if content != case['user_message']['content']:
        raise SystemExit(f'{label}: user segment differs from the authored first user request')
    forbidden = {ctl[k] for k in ('tool_call_open', 'tool_call_close', 'tool_response_open', 'tool_response_close')}
    leaked = [t for seg in (user, assistant) for t in seg if t in forbidden]
    if leaked or ctl['tool_response_open'] in system or ctl['tool_response_close'] in system:
        raise SystemExit(f'{label}: tool-call/tool-response control ids outside the system tool block: {leaked}')
    if text.count('<|im_start|>assistant') != 1 or text.count('<|im_start|>user') != 1 or text.count('<tool_response>'):
        raise SystemExit(f'{label}: more than one user/assistant turn, or a tool response, rendered')
    offered = bool(case['tools_offered'])
    if text.count('\n<tools>\n') != int(offered) or text.count('\n</tools>\n') != int(offered):
        raise SystemExit(f'{label}: tools block presence does not match tools_offered')
    lines = set(text.split('\n'))
    for tool in tools:
        if (json.dumps(tool, ensure_ascii=False) in lines) != offered:
            raise SystemExit(f'{label}: signature of {tool["function"]["name"]} presence does not match tools_offered')
    return {'roles': roles, 'system_ids': len(system), 'user_ids': len(user), 'assistant_ids': len(assistant),
            'authored_assistant_turns_rendered': 0, 'tool_results_rendered': 0}, prefill


def reference_checks(cases, rendered, require):
    """Python encoder equality + Phase 1 golden prefix; None per cell when the Python dependencies are missing."""
    try:
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / 'phase2/tests/tok'))
        import common
        from phase1.reference.prompts import build_specs
        from phase1.reference.tokenizer import render_chat
        enc, tok = common.py_encoder(), common.py_tok()
    except ImportError as exc:
        if require:
            raise SystemExit(f'--require-reference: Python reference dependencies unavailable ({exc}); run via uv, see make_inputs.sh')
        return {k: None for k in rendered}
    specs = {s.name: s for s in build_specs()}
    note = ('python_encoder_equal (required): ids and text equal the pinned Python encoder. phase1_golden_prefix_equal '
            '(informational): the prompt is a prefix of the Phase 1 teacher-forced rendering of the full authored conversation.')
    out = {}
    for case in cases['cases']:
        spec = specs[case['name']]
        golden, _ = render_chat(tok, spec.messages, spec.tools)
        for mode in MODES:
            ids, text = rendered[(mode, case['name'])]
            segs = enc.encode([case['user_message']], cases['tools'] if case['tools_offered'] else None, add_generation_prompt=True,
                              enable_thinking=False if mode == 'nothink' else None, reasoning_effort=None, preserve_thinking=True)
            py_ids, _ = enc.to_tokens_and_labels(segs)
            out[(mode, case['name'])] = {'python_encoder_equal': py_ids == ids and ''.join(s.text for s in segs) == text,
                                         'phase1_golden_prefix_equal': golden[:len(ids)] == ids, 'note': note}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--m1moe', type=Path, required=True, help='tokenizer-capable m1moe binary (make -C phase2/tests/tok BUILD=DIR all)')
    ap.add_argument('--out', type=Path, default=HERE)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--require-reference', action='store_true')
    args = ap.parse_args()
    m1moe = gate.M1moe(args.m1moe)
    cases = gate.read_json(HERE / 'cases.json')
    w = Writer(args.out.resolve(), args.check)
    ctl = control_ids(m1moe)
    eos = json.loads((ROOT / 'phase2/fixtures/common/generation_config.json').read_text())['eos_token_id']
    if sorted(eos) != sorted([ctl['im_end'], ctl['endoftext']]):
        raise SystemExit(f'generation_config eos_token_id {eos} is not {{<|im_end|>, <|endoftext|>}}')

    w.put('tools.json', dump(cases['tools']))
    for case in cases['cases']:
        w.put(f'messages/{case["name"]}.json', dump([case['user_message']]))
    rendered, rows = {}, []
    for mode, mode_args in MODES.items():
        for case in cases['cases']:
            name = case['name']
            run = subprocess.run([m1moe.binary, *chat_argv(str(w.out), case, mode_args), '--tokenizer', str(gate.TOKENIZER_DIR)],
                                 capture_output=True, cwd=ROOT, check=False)
            if run.returncode:
                raise SystemExit(f'm1moe chat failed for {mode}/{name}: {run.stderr.decode()[:300]}')
            chat = json.loads(run.stdout)
            ids, text = chat['ids'], chat['text']
            structure, prefill = check_structure(m1moe, ids, text, case, mode, ctl, cases['tools'])
            rendered[(mode, name)] = (ids, text)
            w.put(f'inputs/{mode}/{name}.ids.json', json.dumps(ids) + '\n')
            rows.append({
                'mode': mode, 'case': name, 'kind': case['kind'], 'command': 'm1moe ' + ' '.join(chat_argv(LOGICAL, case, mode_args)),
                'messages_file': w.record(f'messages/{name}.json'),
                'tools_file': w.record('tools.json') if case['tools_offered'] else None,
                'ids_file': w.record(f'inputs/{mode}/{name}.ids.json'), 'n_tokens': len(ids),
                'body_prefill_ids': prefill, 'rendered_text': text, 'structure': structure})
    refs = reference_checks(cases, rendered, args.require_reference)
    for row in rows:
        row['reference'] = refs[(row['mode'], row['case'])]
        if row['reference'] and not row['reference']['python_encoder_equal']:
            raise SystemExit(f'{row["mode"]}/{row["case"]}: C-rendered ids differ from the pinned Python encoder')

    inputs = {'schema': 'tool-quality-inputs/1', 'gate': gate.GATE_VERSION, 'cap': CAP, 'eos_ids': eos, 'control_ids': ctl,
              'generator': 'phase2/tests/runtime/generate.m: `generate PACK 256 < ids.json`, fixed-count greedy; ids after the first EOS are ignored',
              'modes': {'think': 'renderer defaults: generation prefix ends with <think>',
                        'nothink': '--thinking 0: generation prefix ends with <think></think>'},
              'cases_file': {'path': f'{LOGICAL}/cases.json', 'sha256': gate.sha256_file(HERE / 'cases.json')},
              'cells': rows}
    w.put('inputs.json', dump(inputs, indent=1))
    lock = {'schema': 'tool-quality-lock/1', 'gate': gate.GATE_VERSION,
            'inputs': [w.record(rel) for rel in sorted(w.written)] + [inputs['cases_file']],
            'scripts': [{'path': f'{LOGICAL}/{s}', 'sha256': gate.sha256_file(HERE / s)} for s in LOCKED_SCRIPTS],
            'sources': [source_record(s) for s in LOCKED_SOURCES],
            'build_sources': [source_record(s) for s in BUILD_SOURCES],
            'note': 'inputs, scripts and sources must match exactly (gate.verify_lock). build_sources (renderer and generator code) drift is '
                    'reported only: the decisive checks are re-rendering every cell with the run\'s own m1moe and comparing ids, and the '
                    'fresh-build receipt of the run\'s own generate binary'}
    w.put('lock.json', dump(lock, indent=1))
    print(f'{"checked" if args.check else "wrote"} {len(rows)} cells, lock with {len(lock["inputs"])} input files')


if __name__ == '__main__':
    main()
