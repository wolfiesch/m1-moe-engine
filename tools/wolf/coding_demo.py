"""Exercise a local Wolf server with two real tool edits to a disposable pagination fixture."""
import argparse
import ast
import http.client
import json
import operator
import os
from pathlib import Path
import re
import sys
import tempfile


TOOL = {"type": "function", "function": {
    "name": "edit_expression",
    "description": "Replace only the integer return expression in pages(n, size) and run tests.",
    "parameters": {"type": "object", "additionalProperties": False,
                   "properties": {"expression": {"type": "string", "description":
                       "Integer expression only. The sole allowed conditional is 'a if n == 0 else b'."}},
                   "required": ["expression"]},
}}
SYSTEM = ("Make exactly one edit_expression function call per reply, including after test feedback. "
          "No prose. Use a Python integer expression with n, size, small nonnegative integer literals, "
          "+, -, *, //, %, and parentheses. No calls or imports.")
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
CASES = [(n, size) for size in (1, 2, 3, 7, 10, 31, 100) for n in range(0, 205)]
CASES += [(10**9 + 1, 99), (999_999_999, 10**9)]


def parse_expression(text):
    """Validate the whole tree, including unreachable branches, before writing anything."""
    if not isinstance(text, str) or not 1 <= len(text) <= 128 or not re.fullmatch(r'[a-z0-9 +*/%()=\-]+', text):
        raise ValueError('expected a single short integer expression')
    try:
        tree = ast.parse(text.strip(), mode='eval').body
    except SyntaxError:
        raise ValueError('invalid expression syntax') from None

    def validate(node, depth):
        if depth > 12:
            raise ValueError('expression too deep')
        if isinstance(node, ast.Name) and node.id in ('n', 'size'):
            return
        if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value <= 10000:
            return
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            validate(node.operand, depth + 1)
            return
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            validate(node.left, depth + 1)
            validate(node.right, depth + 1)
            return
        if isinstance(node, ast.IfExp) and ast.unparse(node.test) == 'n == 0':
            validate(node.body, depth + 1)
            validate(node.orelse, depth + 1)
            return
        raise ValueError('unsupported expression')

    validate(tree, 0)
    return tree


def interpret(node, n, size):
    if isinstance(node, ast.Name):
        return n if node.id == 'n' else size
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.IfExp):
        return interpret(node.body if n == 0 else node.orelse, n, size)
    if isinstance(node, ast.UnaryOp):
        return -interpret(node.operand, n, size)
    value = BINARY[type(node.op)](interpret(node.left, n, size), interpret(node.right, n, size))
    if value.bit_length() > 63:
        raise ArithmeticError('integer too large')
    return value


def grade(path, empty_page):
    tree = parse_expression(path.read_text(encoding='ascii'))
    failures = []
    for n, size in CASES:
        q, rem = divmod(n, size)
        expected = 1 if n == 0 and empty_page else q + int(rem != 0)
        try:
            got = interpret(tree, n, size)
        except ArithmeticError:
            got = 'arithmetic error'
        if got != expected:
            failures.append(dict(n=n, size=size, expected=expected, actual=got))
    return dict(tests=len(CASES), failed=len(failures), first_failure=next(iter(failures), None))


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate JSON field')
    return obj


def completion(port, key, messages):
    # Literal loopback connection: no proxy discovery, redirects, or model-supplied destinations.
    body = json.dumps(dict(model='wolf', messages=messages, tools=[TOOL], temperature=0,
                           stream=False, max_tokens=512)).encode()
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=300)
    try:
        conn.request('POST', '/v1/chat/completions', body,
                     {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f'Wolf HTTP status {response.status}')
        data = response.read(65537)
        if len(data) > 65536:
            raise ValueError('oversized Wolf response')
        return json.loads(data, object_pairs_hook=unique_object)
    finally:
        conn.close()


def read_edit(reply):
    choice, = reply['choices']
    msg = choice['message']
    if choice['finish_reason'] != 'tool_calls' or msg['role'] != 'assistant':
        raise ValueError('expected a completed assistant tool call')
    call, = msg['tool_calls']
    fn = call['function']
    if call['type'] != 'function' or fn['name'] != 'edit_expression' or not isinstance(call['id'], str) or not call['id']:
        raise ValueError('unexpected tool call')
    args = json.loads(fn['arguments'], object_pairs_hook=unique_object)
    if type(args) is not dict or args.keys() != {'expression'}:
        raise ValueError('edit_expression takes exactly one expression')
    expr = args['expression']
    parse_expression(expr)
    usage = reply['usage']
    prompt = usage['prompt_tokens']
    cached = usage['prompt_tokens_details']['cached_tokens']
    if type(prompt) is not int or type(cached) is not int or not (0 <= cached <= prompt and 0 < prompt <= 4096-512):
        raise ValueError('invalid prompt or cached token counts')
    return msg, call['id'], expr, dict(prompt_tokens=prompt, cached_tokens=cached)


def exercise(port, key):
    with tempfile.TemporaryDirectory(prefix='wolf-pages-') as tmp:
        path = Path(tmp) / 'pages.expr'
        path.write_text('n // size', encoding='ascii')
        initial = grade(path, False)
        task = (f"Fix def pages(n, size): return {path.read_text(encoding='ascii')}. "
                "For n >= 0 items and size > 0 items per page, count partial pages; zero items means zero pages. "
                f"First failure: {json.dumps(initial['first_failure'])}")
        messages = [dict(role='system', content=SYSTEM), dict(role='user', content=task)]
        turns = []
        for i in range(2):
            msg, call_id, expr, usage = read_edit(completion(port, key, messages))
            path.write_text(expr, encoding='ascii')
            result = grade(path, i == 1)
            turns.append(dict(turn=i + 1, expression=expr, **usage, **result))
            if i == 0:
                revised = grade(path, True)
                feedback = dict(original_tests=result, revised_tests=revised,
                                requirement='New edge case: print one blank page when n == 0. For n > 0 keep ceiling division. Correct the expression now.')
                messages += [msg, dict(role='tool', tool_call_id=call_id, content=json.dumps(feedback))]
        corrected = revised['failed'] > 0 and turns[1]['failed'] == 0
        return dict(initial=initial, turns=turns, feedback=feedback, corrected=corrected,
                    final_tests_passed=turns[1]['failed'] == 0, reuse_observed=turns[1]['cached_tokens'] > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True, type=int)
    args = parser.parse_args()
    key = os.environ.get('WOLF_API_KEY')
    if not key or not key.isascii() or not key.isprintable() or not 1 <= args.port <= 65535:
        parser.error('set WOLF_API_KEY and provide a loopback port in 1..65535')
    try:
        report = exercise(args.port, key)
    except (OSError, http.client.HTTPException, KeyError, TypeError, ValueError, RecursionError) as exc:
        # Neither raw API errors nor headers belong in an evidence log.
        print(json.dumps({'error': type(exc).__name__, 'corrected': False}), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0 if report['corrected'] else 1


if __name__ == '__main__':
    sys.exit(main())
