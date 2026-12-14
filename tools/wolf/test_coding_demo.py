import copy
import http.server
import json
from pathlib import Path
import tempfile
import threading
import unittest

if __package__:
    from . import coding_demo as demo
else:
    import coding_demo as demo


def reply(expression, cached=0):
    call = dict(id='call-1', type='function', function=dict(name='edit_expression', arguments=json.dumps({'expression': expression})))
    return dict(choices=[dict(finish_reason='tool_calls', message=dict(role='assistant', content=None, tool_calls=[call]))],
                usage=dict(prompt_tokens=250, prompt_tokens_details=dict(cached_tokens=cached)))


class CodingExercise(unittest.TestCase):
    def test_graded_scratch_edits(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pages.expr'
            path.write_text('n // size')
            self.assertGreater(demo.grade(path, False)['failed'], 0)
            path.write_text('(n + size - 1) // size')
            self.assertEqual(demo.grade(path, False)['failed'], 0)
            self.assertEqual(demo.grade(path, True)['first_failure'], dict(n=0, size=1, expected=1, actual=0))
            path.write_text('1 if n == 0 else -(-n // size)')
            self.assertEqual(demo.grade(path, True)['failed'], 0)
            path.write_text('n // 0')
            self.assertEqual(demo.grade(path, True)['failed'], len(demo.CASES))

    def test_reject_untrusted_expression(self):
        for expr in ('open(n)', 'n.real', '__import__("os")', '[n][0]', 'n ** size', 'n << size',
                     'n/size', 'n;exit()', 'n\nsize', 'n # comment', 'n if n == 0 else exit()',
                     '1 if size == 0 else n', 'n if n == 0 else unknown', '9'*129, '1+'*15+'n',
                     'True', 1, None, {}, ['n']):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                demo.read_edit(reply(expr))

    def test_tool_and_usage_contract(self):
        for args in ('{"expression":"n","path":"../../x"}', '{"expression":"n","expression":"size"}', '[]'):
            r = reply('n')
            r['choices'][0]['message']['tool_calls'][0]['function']['arguments'] = args
            with self.assertRaises(ValueError): demo.read_edit(r)
        r = reply('n')
        calls = r['choices'][0]['message']['tool_calls']
        calls.append(copy.deepcopy(calls[0]))
        with self.assertRaises(ValueError): demo.read_edit(r)
        calls.pop()
        calls[0]['function']['name'] = 'shell'
        with self.assertRaises(ValueError): demo.read_edit(r)
        for cached in (-1, True, 251, '20'):
            with self.assertRaises(ValueError): demo.read_edit(reply('n', cached))
        r = reply('n')
        del r['usage']['prompt_tokens_details']
        with self.assertRaises(KeyError): demo.read_edit(r)

    def test_loopback_reports_a_bad_correction_even_with_reuse(self):
        # An HTTP protocol fixture, never a substitute for a real model run.
        received = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                received.append((self.path, self.headers['Authorization'], req))
                data = json.dumps(reply('(n + size - 1) // size', 0 if len(received)==1 else 120)).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        with http.server.HTTPServer(('127.0.0.1', 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01})
            worker.start()
            try:
                result = demo.exercise(server.server_port, 'test-only')
            finally:
                server.shutdown()
                worker.join()
        self.assertFalse(result['corrected'])
        self.assertFalse(result['final_tests_passed'])
        self.assertTrue(result['reuse_observed'])
        self.assertEqual([t['cached_tokens'] for t in result['turns']], [0,120])
        for path, auth, req in received:
            self.assertEqual((path,auth),('/v1/chat/completions','Bearer test-only'))
            self.assertEqual((req['model'],req['temperature'],req['stream']),('wolf',0,False))
        msg = received[1][2]['messages']
        self.assertEqual([m['role'] for m in msg], ['system','user','assistant','tool'])
        self.assertEqual(msg[-1]['tool_call_id'],msg[-2]['tool_calls'][0]['id'])
        feedback = json.loads(msg[-1]['content'])
        self.assertEqual(feedback['revised_tests']['first_failure']['n'],0)
        self.assertEqual(feedback['original_tests']['failed'],0)


if __name__ == '__main__':
    unittest.main()
