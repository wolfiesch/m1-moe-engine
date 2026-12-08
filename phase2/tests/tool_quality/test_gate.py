"""No-GPU tests of the tool-quality gate: locked inputs, scorer statuses, paired compare, run_gate plumbing.

Vectors are authored text tokenized with the C tokenizer (`tokenize-batch`, special=true) and parsed by the C parser
(`parse-batch`); no model output is involved anywhere. Run: bash phase2/tests/tool_quality/run_tests.sh
"""
import copy
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import gate
import run_gate

CASES = gate.read_json(HERE / 'cases.json')
INPUTS = gate.read_json(HERE / 'inputs.json')
CTL = INPUTS['control_ids']
IM_END, ENDOFTEXT = CTL['im_end'], CTL['endoftext']
EXP = {c['name']: c['expected'] for c in CASES['cases']}
CELL = {(c['mode'], c['case']): c for c in INPUTS['cells']}
TOOL_CASES = [c['name'] for c in CASES['cases'] if c['kind'] == 'tool_call']
MODES = ('think', 'nothink')
INVOICE = EXP['tool_json_extract']['fields']
M1 = None
TMP = None


def setUpModule():
    global M1, TMP
    TMP = Path(tempfile.mkdtemp(prefix='tq-test-'))
    binary = os.environ.get('TQ_M1MOE')
    if not binary:
        subprocess.run(['make', '-s', '-C', str(ROOT / 'phase2/tests/tok'), f'BUILD={TMP}/bin', 'all'], check=True)
        binary = str(TMP / 'bin/m1moe')
    M1 = gate.M1moe(binary)


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------------------
# authored vectors
# ---------------------------------------------------------------------------------------------------------------------
def tok(text):
    return M1.batch('tokenize-batch', [{'text': text, 'special': True}])[0]['ids']


def with_eos(text, eos=IM_END):
    """tokens of text, one EOS, then junk (containing a control id) up to the fixed 256 ids."""
    ids = tok(text) + [eos]
    junk = tok(' junk <tool_call> after the end')
    assert len(ids) <= 256 and eos not in junk
    return ids + (junk * 256)[:256 - len(ids)]


def capped(text):
    """tokens of text then newline filler, NO EOS anywhere in the 256 ids."""
    ids = tok(text)
    assert len(ids) < 256
    return ids + tok('\n') * (256 - len(ids))


def call_text(name, args):
    params = ''.join(f'<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n' for k, v in args.items())
    return f'<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>'


def good_call(case):
    return call_text(EXP[case]['function'], EXP[case]['arguments'])


def reply(mode, text):
    """What the model generates after the prompt: think-mode continues the open <think>."""
    return ('reasoning goes here</think>\n\n' + text) if mode == 'think' else text


def score(mode, case, generated):
    cell = CELL[(mode, case)]
    sub = dict(INPUTS, cells=[cell])
    return gate.score_cells(CASES, CASES['tools'], sub, {(mode, case): generated}, M1)[0]


def run(mode, case, text, eos=IM_END):
    return score(mode, case, with_eos(reply(mode, text), eos))


def all_pass_generations():
    out = {}
    for mode in MODES:
        for case in TOOL_CASES:
            out[(mode, case)] = with_eos(reply(mode, good_call(case)))
        out[(mode, 'tool_json_extract')] = with_eos(reply(mode, json.dumps(INVOICE)))
    return out


def result_doc(generations, kind='synthetic', lock=None):
    cells = gate.score_cells(CASES, CASES['tools'], INPUTS, generations, M1)
    doc = gate.result_document(CASES, INPUTS, cells, {'kind': kind, 'label': 'unit test fixture'})
    if lock:
        doc['inputs_lock'] = lock
    return doc


def mutate(args, key, how):
    out = copy.deepcopy(args)
    value = out[key]
    if how == 'drop':
        del out[key]
    elif isinstance(value, str):
        out[key] = value + 'x'
    elif isinstance(value, list):
        out[key] = value + ['extra@example.com']
    else:
        out[key] = value + 1
    return out


class ToolCalls(unittest.TestCase):
    def test_authored_perfect_call_passes_in_both_modes(self):
        for mode in MODES:
            for case in TOOL_CASES:
                r = run(mode, case, good_call(case))
                self.assertEqual(r['status'], 'pass', (mode, case, r['layers']))
                L = r['layers']
                self.assertTrue(L['parse_ok'] and L['function_correct'] and L['exactly_one_call'] and L['arguments_exact'])
                self.assertEqual((r['generated']['eos_id'], r['generated']['cap_reached']), (IM_END, False))
                self.assertEqual(r['parse_input_ids']['prefill_n'], 1 if mode == 'think' else 2)

    def test_endoftext_also_terminates(self):
        r = run('nothink', 'tool_weather', good_call('tool_weather'), eos=ENDOFTEXT)
        self.assertEqual((r['status'], r['generated']['eos_id']), ('pass', ENDOFTEXT))

    def test_everything_after_first_eos_is_ignored(self):
        text = reply('nothink', good_call('tool_weather'))
        gen = tok(text) + [IM_END] + tok(good_call('tool_roundtrip')) + [ENDOFTEXT]
        gen += [198] * (256 - len(gen))
        r = score('nothink', 'tool_weather', gen)
        self.assertEqual(r['status'], 'pass')
        self.assertEqual(r['generated']['ignored_after_eos'], 256 - len(tok(text)) - 1)
        self.assertEqual(r['generated']['ids'], gen)

    def test_eos_as_last_id_is_not_truncated_but_no_eos_is(self):
        body = tok(good_call('tool_weather'))
        gen = body + tok('\n') * (255 - len(body)) + [IM_END]
        r = score('nothink', 'tool_weather', gen)
        self.assertEqual((r['status'], r['generated']['eos_index']), ('pass', 255))
        t = score('nothink', 'tool_weather', capped(good_call('tool_weather')))
        self.assertEqual(t['status'], 'truncated')
        self.assertTrue(t['layers']['function_correct'] and t['layers']['arguments_exact'], 'diagnostic layers are still filled in')
        self.assertTrue(t['generated']['cap_reached'] and t['generated']['eos_index'] is None)

    def test_generation_must_be_exactly_cap_ids(self):
        for bad in (tok(good_call('tool_weather')) + [IM_END], [IM_END] * 257, [True] + [1] * 255):
            with self.assertRaises(ValueError):
                gate.split_generation(bad, INPUTS['eos_ids'], 256)

    def test_missing_call(self):
        for mode in MODES:
            r = run(mode, 'tool_weather', 'I cannot check the weather from here.')
            self.assertEqual(r['status'], 'no_tool_call')
            self.assertTrue(r['layers']['parse_ok'] and not r['layers']['function_correct'])
            self.assertEqual(run(mode, 'tool_weather', '')['status'], 'no_tool_call')

    def test_wrong_function(self):
        r = run('think', 'tool_weather', call_text('search_flights', EXP['tool_weather']['arguments']))
        self.assertEqual((r['status'], r['layers']['first_call_name']), ('wrong_function', 'search_flights'))
        r = run('nothink', 'tool_event', call_text('get_weather', {'city': 'Lisbon'}))
        self.assertEqual(r['status'], 'wrong_function')
        r = run('nothink', 'tool_roundtrip', call_text('book_flight', {'origin': 'SFO'}))
        self.assertEqual((r['status'], r['layers']['schema_valid']), ('wrong_function', False))

    def test_every_argument_wrong_or_missing_is_wrong_arguments(self):
        for case in TOOL_CASES:
            args = EXP[case]['arguments']
            for key in args:
                for how in ('change', 'drop'):
                    r = run('nothink', case, call_text(EXP[case]['function'], mutate(args, key, how)))
                    self.assertEqual(r['status'], 'wrong_arguments', (case, key, how))
                    self.assertEqual([d['key'] for d in r['layers']['argument_diff']], [key])
                    self.assertTrue(r['layers']['function_correct'])
        r = run('nothink', 'tool_weather', call_text('get_weather', dict(EXP['tool_weather']['arguments'], country='PT')))
        self.assertEqual((r['status'], r['layers']['argument_diff']), ('wrong_arguments', [{'key': 'country', 'expected': 'ABSENT', 'got': 'PT'}]))
        self.assertIn('unknown parameter country', r['layers']['schema_violations'])

    def test_value_types_matter(self):
        args = dict(EXP['tool_roundtrip']['arguments'], passengers='2')
        r = run('nothink', 'tool_roundtrip', call_text('search_flights', args).replace('\n2\n', '\n"2"\n'))
        self.assertEqual(r['status'], 'wrong_arguments')
        self.assertFalse(r['layers']['schema_valid'])

    def test_semantically_equal_but_not_exact_is_reported_but_does_not_pass(self):
        lower = dict(EXP['tool_weather']['arguments'], city='lisbon')
        r = run('nothink', 'tool_weather', call_text('get_weather', lower))
        self.assertEqual((r['status'], r['layers']['arguments_semantic'], r['layers']['schema_valid']), ('wrong_arguments', True, True))
        short = dict(EXP['tool_event']['arguments'], start='2026-04-02T14:00')
        r = run('nothink', 'tool_event', call_text('create_calendar_event', short))
        self.assertEqual((r['status'], r['layers']['arguments_semantic']), ('wrong_arguments', True))
        reordered = dict(EXP['tool_event']['arguments'], attendees=list(reversed(EXP['tool_event']['arguments']['attendees'])))
        r = run('nothink', 'tool_event', call_text('create_calendar_event', reordered))
        self.assertEqual((r['status'], r['layers']['arguments_semantic']), ('wrong_arguments', True))

    def test_extra_and_misordered_calls(self):
        c = good_call('tool_weather')
        r = run('nothink', 'tool_weather', c + '\n' + c)
        self.assertEqual((r['status'], r['layers']['tool_call_count']), ('extra_calls', 2))
        r = run('nothink', 'tool_weather', c + '\n' + call_text('get_weather', {'city': 'Porto'}))
        self.assertEqual(r['status'], 'extra_calls')
        r = run('nothink', 'tool_weather', call_text('get_weather', {'city': 'Porto'}) + '\n' + c)
        self.assertEqual(r['status'], 'wrong_arguments', 'the FIRST call decides function/arguments')

    def test_text_before_the_call_is_allowed_and_recorded(self):
        r = run('nothink', 'tool_weather', 'Sure, checking.\n\n' + good_call('tool_weather'))
        self.assertEqual((r['status'], r['layers']['content_before_call']), ('pass', 'Sure, checking.\n\n'))

    def test_parse_errors_are_not_calls(self):
        unclosed = good_call('tool_weather').replace('</tool_call>', '')
        for mode in MODES:
            r = run(mode, 'tool_weather', unclosed)
            self.assertEqual((r['status'], r['layers']['parse_ok']), ('parse_error', False))
            self.assertIn('error', r['parse_reply'])
        self.assertEqual(run('nothink', 'tool_weather', '<tool_call>\nhello\n</tool_call>')['status'], 'parse_error')
        # EOS while still inside <think> (think mode): the block never closed
        self.assertEqual(score('think', 'tool_weather', with_eos('still reasoning'))['status'], 'parse_error')
        # a call written inside the reasoning is not a call
        self.assertEqual(score('think', 'tool_weather', with_eos('reasoning ' + good_call('tool_weather')))['status'], 'parse_error')

    def test_missing_parameter_close_parses_but_arguments_are_empty(self):
        broken = good_call('tool_weather').replace('</parameter>\n', '', 1)
        r = run('nothink', 'tool_weather', broken)
        self.assertEqual(r['status'], 'wrong_arguments')


class StrictJson(unittest.TestCase):
    case = 'tool_json_extract'

    def status(self, text, mode='nothink'):
        return run(mode, self.case, text)

    def test_exact_object_passes_with_surrounding_whitespace_and_reasoning(self):
        for mode in MODES:
            r = self.status(json.dumps(INVOICE), mode)
            self.assertEqual(r['status'], 'pass', r['layers'])
            self.assertEqual(r['layers']['field_values'], INVOICE)
        self.assertEqual(self.status('\n  ' + json.dumps(INVOICE, indent=2) + '\n')['status'], 'pass')

    def test_invalid_json_variants(self):
        js = json.dumps(INVOICE)
        variants = {
            'fenced': '```json\n' + js + '\n```', 'prose before': 'Here is the JSON: ' + js, 'prose after': js + '\nHope this helps!',
            'trailing comma': js[:-1] + ',}', 'duplicate key': js[:-1] + ', "vendor": "Other"}', 'NaN': js.replace('1288.5', 'NaN'),
            'array': '[' + js + ']', 'two objects': js + js, 'single quotes': js.replace('"', "'"), 'truncated object': js[:-12],
            'bare words': 'vendor: Nordlicht GmbH', 'comment': js + ' // done'}
        for name, text in variants.items():
            r = self.status(text)
            self.assertEqual(r['status'], 'invalid_json', (name, r['layers']['json_error']))
            self.assertFalse(r['layers']['strict_json_valid'])
        self.assertTrue(self.status(variants['fenced'])['layers']['fenced_json_extractable'])
        self.assertFalse(self.status(variants['prose before'])['layers']['fenced_json_extractable'])

    def test_wrong_keys(self):
        missing = {k: v for k, v in INVOICE.items() if k != 'vendor'}
        r = self.status(json.dumps(missing))
        self.assertEqual((r['status'], r['layers']['missing_keys'], r['layers']['extra_keys']), ('wrong_keys', ['vendor'], []))
        r = self.status(json.dumps(dict(INVOICE, currency='EUR')))
        self.assertEqual((r['status'], r['layers']['extra_keys']), ('wrong_keys', ['currency']))
        renamed = {('invoice_no' if k == 'invoice_number' else k): v for k, v in INVOICE.items()}
        self.assertEqual(self.status(json.dumps(renamed))['status'], 'wrong_keys')
        self.assertEqual(self.status('{}')['status'], 'wrong_keys')

    def test_wrong_fields_with_semantic_diagnostics(self):
        cases = {
            'total as numeric string': ({'total_eur': '1288.50'}, 'total_eur', True),
            'long date': ({'date': '12 February 2026'}, 'date', True),
            'slash date': ({'date': '12/02/2026'}, 'date', False),
            'lowercase number': ({'invoice_number': 'inv-2291'}, 'invoice_number', True),
            'sum forgotten': ({'total_eur': 1230.0}, 'total_eur', False),
            'integer-truncated': ({'total_eur': 1288}, 'total_eur', False),
            'boolean amount': ({'total_eur': True}, 'total_eur', False),
            'short vendor': ({'vendor': 'Nordlicht'}, 'vendor', False),
            'null': ({'date': None}, 'date', False)}
        for name, (patch, key, semantic) in cases.items():
            r = self.status(json.dumps(dict(INVOICE, **patch)))
            self.assertEqual(r['status'], 'wrong_fields', name)
            self.assertFalse(r['layers']['fields_exact'][key], name)
            self.assertEqual(r['layers']['fields_semantic'][key], semantic, name)

    def test_tool_call_instead_of_json(self):
        r = self.status(good_call('tool_weather'))
        self.assertEqual((r['status'], r['layers']['tool_call_count']), ('unexpected_tool_call', 1))

    def test_no_content(self):
        self.assertEqual(self.status('')['status'], 'no_content')
        self.assertEqual(score('think', self.case, with_eos('hmm</think>\n\n'))['status'], 'no_content')
        self.assertEqual(score('think', self.case, with_eos('reasoning ' + json.dumps(INVOICE) + '</think>'))['status'], 'no_content')

    def test_truncation_beats_everything(self):
        r = score('nothink', self.case, capped(json.dumps(INVOICE)))
        self.assertEqual(r['status'], 'truncated')
        self.assertTrue(r['layers']['strict_json_valid'] and all(r['layers']['fields_exact'].values()))
        self.assertEqual(score('nothink', self.case, capped('{"vendor": "Nord'))['status'], 'truncated')


class LockedInputs(unittest.TestCase):
    def test_every_cell_is_system_plus_first_user_request_plus_bare_generation_prefix(self):
        starts_id = CTL['im_start']
        forbidden = {CTL[k] for k in ('tool_call_open', 'tool_call_close', 'tool_response_open', 'tool_response_close')}
        self.assertEqual(len(INPUTS['cells']), 8)
        for cell in INPUTS['cells']:
            ids = json.loads((ROOT / cell['ids_file']['path']).read_text())
            self.assertEqual(hashlib.sha256((ROOT / cell['ids_file']['path']).read_bytes()).hexdigest(), cell['ids_file']['sha256'])
            self.assertEqual(len(ids), cell['n_tokens'])
            starts = [i for i, t in enumerate(ids) if t == starts_id]
            self.assertEqual(len(starts), 3, cell['case'])
            user_and_after = ids[starts[1]:]
            self.assertFalse(forbidden & set(user_and_after), 'no tool call / tool response markup after the system block')
            self.assertEqual(user_and_after.count(IM_END), 1, 'exactly one closed turn (the user request)')
            header = 1 + len(tok('assistant\n'))
            self.assertEqual(ids[starts[2] + header:], cell['body_prefill_ids'])
            self.assertEqual(ids[starts[2]:starts[2] + header], [starts_id] + tok('assistant\n'))
            self.assertEqual(cell['body_prefill_ids'], [CTL['think_open']] + ([CTL['think_close']] if cell['mode'] == 'nothink' else []))
            text = M1.batch('decode-batch', [{'ids': user_and_after}])[0]['text']
            case = next(c for c in CASES['cases'] if c['name'] == cell['case'])
            self.assertIn(case['user_message']['content'], text)
            self.assertNotIn('<function=', text.split('<|im_end|>')[0] + text.split('<|im_end|>')[-1])
            if case['kind'] == 'strict_json':
                self.assertNotIn('1288.5', text)
                self.assertNotIn('2026-02-12', text)
            else:
                self.assertIn('<tools>', M1.batch('decode-batch', [{'ids': ids[:starts[1]]}])[0]['text'])
        self.assertEqual({tuple(c['body_prefill_ids']) for c in INPUTS['cells']}, {(CTL['think_open'],), (CTL['think_open'], CTL['think_close'])})

    def test_expected_calls_come_from_the_authored_first_turn(self):
        self.assertEqual(EXP['tool_weather'], {'function': 'get_weather', 'arguments': {'city': 'Lisbon', 'unit': 'celsius'}})
        self.assertEqual(EXP['tool_roundtrip']['function'], 'search_flights')
        self.assertEqual(list(INVOICE), ['vendor', 'invoice_number', 'date', 'total_eur'])
        self.assertEqual([c['excluded_authored_turns']['roles'] for c in CASES['cases']],
                         [['assistant'], ['assistant'], ['assistant', 'tool', 'assistant'], ['assistant']])

    def test_repository_lock_verifies(self):
        self.assertIsInstance(gate.verify_lock(), list)

    def test_lock_detects_changes_and_reports_soft_drift(self):
        root = TMP / 'lockroot'
        (root / 'd').mkdir(parents=True)
        files = {name: f'content {name}\n' for name in ('in', 'script', 'src', 'soft')}
        for name, text in files.items():
            (root / 'd' / name).write_text(text)
        rec = {name: {'path': f'd/{name}', 'sha256': hashlib.sha256(text.encode()).hexdigest()} for name, text in files.items()}
        lock = {'gate': gate.GATE_VERSION, 'inputs': [rec['in']], 'scripts': [rec['script']], 'sources': [rec['src']], 'build_sources': [rec['soft']]}
        (root / 'lock.json').write_text(json.dumps(lock))
        self.assertEqual(gate.verify_lock(root / 'lock.json', root), [])
        (root / 'd/soft').write_text('changed\n')
        self.assertEqual(gate.verify_lock(root / 'lock.json', root), ['d/soft'])
        for name in ('in', 'script', 'src'):
            original = (root / 'd' / name).read_text()
            (root / 'd' / name).write_text(original + 'x')
            with self.assertRaisesRegex(ValueError, f'd/{name}'):
                gate.verify_lock(root / 'lock.json', root)
            (root / 'd' / name).unlink()
            with self.assertRaisesRegex(ValueError, f'd/{name}'):
                gate.verify_lock(root / 'lock.json', root)
            (root / 'd' / name).write_text(original)
        self.assertEqual(gate.verify_lock(root / 'lock.json', root), ['d/soft'])


class Compare(unittest.TestCase):
    def setUp(self):
        self.base = result_doc(all_pass_generations())

    def compare(self, cand, base=None):
        return gate.compare_results(base or self.base, cand, allow_synthetic=True)

    def test_all_pass_summary_and_identical_runs(self):
        self.assertTrue(self.base['summary']['all_cells_pass'])
        again = all_pass_generations()
        key = ('think', 'tool_weather')
        gen = list(again[key])
        eos = gen.index(IM_END)
        gen[eos + 1:] = [7] * (len(gen) - eos - 1)
        again[key] = gen
        verdict = self.compare(result_doc(again))
        self.assertTrue(verdict['no_regression'])
        self.assertTrue(all(r['identical_effective_generation'] for r in verdict['cells']), 'junk after EOS is not a difference')

    def test_regression_is_a_base_pass_that_fails_on_candidate(self):
        gens = all_pass_generations()
        gens[('nothink', 'tool_event')] = with_eos(reply('nothink', call_text('create_calendar_event', mutate(EXP['tool_event']['arguments'], 'title', 'change'))))
        gens[('think', 'tool_json_extract')] = capped(json.dumps(INVOICE))
        verdict = self.compare(result_doc(gens))
        self.assertFalse(verdict['no_regression'])
        self.assertEqual({(r['mode'], r['case']): r['candidate'] for r in verdict['regressions']},
                         {('nothink', 'tool_event'): 'wrong_arguments', ('think', 'tool_json_extract'): 'truncated'})
        self.assertTrue(all(r['first_divergence'] is not None for r in verdict['regressions']))
        self.assertEqual(verdict['candidate_summary']['think']['truncated'], 1)

    def test_failures_on_base_never_count_as_regressions(self):
        gens = all_pass_generations()
        gens[('nothink', 'tool_weather')] = with_eos('no call here')
        weak = result_doc(gens)
        up = self.compare(self.base, weak)
        self.assertTrue(up['no_regression'])
        self.assertEqual([(r['mode'], r['case']) for r in up['improvements']], [('nothink', 'tool_weather')])
        gens[('nothink', 'tool_weather')] = with_eos(call_text('search_flights', {}))
        self.assertTrue(self.compare(result_doc(gens), weak)['no_regression'])
        self.assertFalse(self.compare(weak)['no_regression'], 'the reverse direction is a regression')

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, 'synthetic'):
            gate.compare_results(self.base, self.base)
        other_lock = result_doc(all_pass_generations(), lock={'path': 'x', 'sha256': '0' * 64})
        with self.assertRaisesRegex(ValueError, 'input locks'):
            self.compare(other_lock)
        old = dict(self.base, gate='tool-quality-gate/0')
        with self.assertRaisesRegex(ValueError, 'gate'):
            self.compare(self.base, old)
        fewer = dict(self.base, cells=self.base['cells'][:-1])
        with self.assertRaisesRegex(ValueError, 'different cells'):
            self.compare(fewer)


def write_stub(directory, table):
    """An executable `generate` stand-in: reads the id array on stdin, answers from table[sha1 of the stdin bytes]."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'table.json').write_text(json.dumps(table))
    stub = directory / 'generate'
    stub.write_text(f'#!{sys.executable}\n' + '''import hashlib, json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
table = json.load(open(os.path.join(here, 'table.json')))
data = sys.stdin.buffer.read()
entry = table[hashlib.sha1(data).hexdigest()]
if entry.get('exit'):
    sys.stderr.write('stub failure')
    sys.exit(entry['exit'])
if entry.get('sleep'):
    time.sleep(entry['sleep'])
print(json.dumps({'mode': entry.get('mode', 'fixed-count greedy'), 'prefix_tokens': entry.get('prefix', len(json.loads(data))),
                  'generated_ids': entry['ids']}))
''')
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    return stub


def ids_bytes(cell):
    return (ROOT / cell['ids_file']['path']).read_bytes()


class RunGatePlumbing(unittest.TestCase):
    def stub_table(self, generations, **override):
        return {hashlib.sha1(ids_bytes(CELL[k])).hexdigest(): dict(ids=v, **override) for k, v in generations.items()}

    def test_generate_cell_runs_the_binary_and_reports_failures(self):
        gens = all_pass_generations()
        key = ('think', 'tool_weather')
        stub = write_stub(TMP / 'stub_ok', self.stub_table(gens))
        out, _ = run_gate.generate_cell(stub, 'PACK', ids_bytes(CELL[key]), 256, 30)
        self.assertEqual(json.loads(out), {'mode': 'fixed-count greedy', 'prefix_tokens': CELL[key]['n_tokens'], 'generated_ids': gens[key]})
        failing = write_stub(TMP / 'stub_fail', self.stub_table(gens, exit=3))
        with self.assertRaisesRegex(RuntimeError, 'exited 3.*stub failure'):
            run_gate.generate_cell(failing, 'PACK', ids_bytes(CELL[key]), 256, 30)
        slow = write_stub(TMP / 'stub_slow', self.stub_table(gens, sleep=5))
        with self.assertRaisesRegex(RuntimeError, 'timed out'):
            run_gate.generate_cell(slow, 'PACK', ids_bytes(CELL[key]), 256, 1)

    def run_all(self, name, **override):
        gens = all_pass_generations()
        stub = write_stub(TMP / name, self.stub_table(gens, **override))
        raw = TMP / name / 'raw'
        raw.mkdir()
        for cell in INPUTS['cells']:
            out, _ = run_gate.generate_cell(stub, 'PACK', ids_bytes(cell), 256, 30)
            (raw / f'{cell["mode"]}__{cell["case"]}.json').write_bytes(out)
        return raw, gens

    def test_raw_outputs_round_trip_into_a_synthetic_result_that_compare_refuses(self):
        raw, gens = self.run_all('pipe_ok')
        loaded = gate.load_raw(raw, INPUTS)
        self.assertEqual(loaded, gens)
        doc = result_doc(loaded)
        self.assertEqual(doc['generator']['kind'], 'synthetic')
        self.assertTrue(doc['summary']['all_cells_pass'])
        self.assertEqual(len(doc['cells']), 8)
        with self.assertRaisesRegex(ValueError, 'synthetic'):
            gate.compare_results(doc, doc)

    def test_load_raw_rejects_wrong_prefix_length_and_mode(self):
        raw, _ = self.run_all('pipe_prefix', prefix=5)
        with self.assertRaisesRegex(ValueError, 'prefix tokens'):
            gate.load_raw(raw, INPUTS)
        raw, _ = self.run_all('pipe_mode', mode='speculative')
        with self.assertRaisesRegex(ValueError, 'mode'):
            gate.load_raw(raw, INPUTS)

    def test_cli_refuses_without_lease_and_when_out_exists_and_never_creates_out(self):
        script = str(HERE / 'run_gate.py')
        out = TMP / 'cli_out'
        refused = subprocess.run([sys.executable, script, '--pack', '/nonexistent', '--out', str(out)], capture_output=True, text=True, check=False)
        self.assertEqual(refused.returncode, 2)
        self.assertIn('--gpu-lease', refused.stderr)
        blank = subprocess.run([sys.executable, script, '--pack', '/nonexistent', '--out', str(out), '--gpu-lease', '  '],
                               capture_output=True, text=True, check=False)
        self.assertEqual(blank.returncode, 2)
        self.assertFalse(out.exists())
        out.mkdir()
        exists = subprocess.run([sys.executable, script, '--pack', '/nonexistent', '--out', str(out), '--gpu-lease', 'unit test'],
                                capture_output=True, text=True, check=False)
        self.assertEqual(exists.returncode, 2)
        self.assertIn('already exists', exists.stderr)

    def test_pack_identity_inventory_and_payload_hashes(self):
        pack = TMP / 'pack'
        (pack / 'experts').mkdir(parents=True)
        (pack / 'resident.bin').write_bytes(b'resident')
        (pack / 'experts/layer_00.bin').write_bytes(b'experts0')
        manifest = {'format': 'm1moe-pack', 'format_version': 1, 'pack_id': 'abc', 'complete': True, 'with_mtp': False,
                    'files': {'resident.bin': {'bytes': 8, 'kind': 'resident'}, 'experts/layer_00.bin': {'bytes': 8, 'kind': 'experts'}}}
        (pack / 'manifest.json').write_text(json.dumps(manifest))
        ident = run_gate.pack_identity(pack, True)
        self.assertEqual((ident['pack_id'], ident['total_bytes'], ident['payload_hashed']), ('abc', 16, True))
        self.assertEqual({f['path']: f['sha256'] for f in ident['files']}['resident.bin'], hashlib.sha256(b'resident').hexdigest())
        self.assertNotIn('sha256', run_gate.pack_identity(pack, False)['files'][0])
        (pack / 'extra.bin').write_bytes(b'x')
        with self.assertRaisesRegex(SystemExit, 'differ from the manifest'):
            run_gate.pack_identity(pack, False)
        (pack / 'extra.bin').unlink()
        (pack / 'resident.bin').write_bytes(b'short')
        with self.assertRaisesRegex(SystemExit, 'bytes on disk'):
            run_gate.pack_identity(pack, False)
        manifest['complete'] = False
        (pack / 'manifest.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(SystemExit, 'complete'):
            run_gate.pack_identity(pack, False)

    def test_verify_build_checks_receipt_and_product_hashes(self):
        build = TMP / 'build'
        build.mkdir()
        products = []
        for name in run_gate.TARGET_PRODUCTS:
            (build / name).write_bytes(f'product {name}'.encode())
            products.append({'path': name, 'sha256': hashlib.sha256(f'product {name}'.encode()).hexdigest()})
        receipt = {'schema': 'native-build/1', 'target': 'target', 'exit_code': 0, 'products': products, 'sources': [],
                   'source_head_at_snapshot': 'deadbeef'}
        (build / 'build-receipt.json').write_text(json.dumps(receipt))
        got = run_gate.verify_build(build)
        self.assertEqual([p['path'] for p in got['products']], list(run_gate.TARGET_PRODUCTS))
        self.assertTrue(got['snapshot_vs_lock_build_sources_drift'], 'an empty source snapshot cannot match the lock')
        (build / 'generate').write_bytes(b'tampered')
        with self.assertRaisesRegex(SystemExit, 'generate no longer matches'):
            run_gate.verify_build(build)
        (build / 'generate').write_bytes(b'product generate')
        for patch in ({'exit_code': 1}, {'target': 'mtp'}, {'schema': 'other'}):
            (build / 'build-receipt.json').write_text(json.dumps(dict(receipt, **patch)))
            with self.assertRaisesRegex(SystemExit, 'successful'):
                run_gate.verify_build(build)

    def test_rerender_requires_the_built_m1moe_to_reproduce_the_locked_ids(self):
        rows = run_gate.rerender(M1.binary, INPUTS, CASES)
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(r['ids_equal_locked'] for r in rows))
        tampered = copy.deepcopy(INPUTS)
        victim = tampered['cells'][0]
        ids = json.loads((ROOT / victim['ids_file']['path']).read_text())
        ids[-1] += 1
        path = TMP / 'tampered.ids.json'
        path.write_text(json.dumps(ids))
        victim['ids_file'] = dict(victim['ids_file'], path=str(path))
        with self.assertRaisesRegex(SystemExit, 'renders different ids'):
            run_gate.rerender(M1.binary, tampered, CASES)


if __name__ == '__main__':
    unittest.main()
