"""Black-box tests of wolf.py against a scripted JSONL worker: no model, GPU or network.

    python3 tools/wolf/test_wolf.py        (or: python3 -m unittest tools/wolf/test_wolf.py)

Server tests run the real `wolf.py serve` in a child process; the worker is this file run with
--fake-worker.
"""
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
WOLF = os.path.join(HERE, 'wolf.py')
FAKE = [sys.executable, os.path.abspath(__file__), '--fake-worker']
ROUTE = '/v1/chat/completions'
KEY = 'test-key-5f2c'
PROMPT_TOKENS, CACHED_TOKENS = 37, 21  # reported by every fake completion
CALLS = [dict(id='call_a', type='function', function=dict(name='read_file', arguments='{"path":"a.py"}')),
         dict(id='call_b', type='function', function=dict(name='run_tests', arguments='{}'))]
TRICKY = 'line1\nline2 "quoted" \\ data: [DONE]\n\n日本語 😀 \u2028 é'
CONTROLS = 'a\x1b[31mred\x07\x08\x9b0m\r日本語 😀 é'  # terminal control characters around printable text


def fake_worker(marker):
    """Worker double. The content of the last message is `COMMAND [ARGUMENT]`."""
    signal.alarm(90)  # a failed run never leaves this process behind
    open(marker, 'w').close()  # proof that the adapter started a worker

    def emit(*events):  # one write, so several events can share one pipe read
        sys.stdout.write(''.join(json.dumps(event) + '\n' for event in events))
        sys.stdout.flush()

    def delta(content):
        return dict(type='delta', content=content)

    def done(content, finish='stop', tokens=1, **message):
        return dict(type='done', message=dict(role='assistant', content=content, **message), finish_reason=finish,
                    prompt_tokens=PROMPT_TOKENS, cached_tokens=CACHED_TOKENS, completion_tokens=tokens)

    served = 0
    for line in sys.stdin:
        request = json.loads(line)
        served += 1
        command, _, argument = request['messages'][-1]['content'].partition(' ')
        if command == 'say':  # one delta per character, each in its own write
            for character in argument:
                emit(delta(character))
            emit(done(argument, tokens=len(argument)))
        elif command == 'state':  # what the worker is and what it received
            text = json.dumps(dict(pid=os.getpid(), served=served, request=request,
                                   has_key='WOLF_API_KEY' in os.environ))
            emit(delta(text), done(text))
        elif command == 'empty':
            emit(done(''))
        elif command == 'length':
            emit(delta('cut'), done('cut', finish='length'))
        elif command == 'tools':
            emit(done('', finish='tool_calls', tool_calls=CALLS))
        elif command == 'big':  # one event far larger than a pipe read
            text = 'x' * int(argument)
            emit(delta(text), done(text))
        elif command == 'burst':  # many events in one pipe write
            text = ''.join(str(i % 10) for i in range(int(argument)))
            emit(*map(delta, text), done(text, tokens=len(text)))
        elif command == 'error':
            emit(dict(type='error', error=argument))
        elif command == 'late-error':
            emit(delta('partial'))
            emit(dict(type='error', error=argument))
        elif command == 'slow':  # streams until killed and never looks at stdin
            emit(delta(str(os.getpid())))
            while True:
                emit(delta('.'))
                time.sleep(0.02)
        elif command == 'stall':  # silent, as during a long prefill
            time.sleep(80)
        elif command == 'exit':
            sys.exit(3)
        elif command == 'late-exit':
            emit(delta('partial'))
            sys.exit(3)
        elif command == 'exit-after':
            emit(done('bye'))
            sys.exit(0)
        elif command == 'raw':  # ARGUMENT verbatim as one stdout line
            sys.stdout.write(argument + '\n')
            sys.stdout.flush()
        elif command == 'controls':  # sent from here: a line of stdin cannot carry a carriage return intact
            emit(delta(CONTROLS), done(CONTROLS))
        else:  # fail the test now instead of leaving the adapter waiting
            emit(dict(type='error', error=f'fake worker: unknown command {command!r}'))


class Reply:
    def __init__(self, raw):
        head, _, self.body = raw.partition(b'\r\n\r\n')
        lines = head.decode('latin1').split('\r\n')
        self.status = int(lines[0].split()[1]) if raw else None  # None: closed without an HTTP response
        self.headers = {name.lower(): value.strip() for name, _, value in (line.partition(':') for line in lines[1:])}

    def json(self):
        return json.loads(self.body)

    def events(self):
        """SSE payloads in order; fails on anything that is not `data: ...` plus a blank line."""
        blocks = self.body.decode('utf-8').split('\n\n')
        assert blocks.pop() == '', 'stream does not end with a blank line'
        assert all(block.startswith('data: ') for block in blocks), blocks
        return [block[6:] if block == 'data: [DONE]' else json.loads(block[6:]) for block in blocks]


def request_bytes(port, body, *, auth='Bearer ' + KEY, host=None, length=True, extra=(), method='POST', path=ROUTE,
                  version='HTTP/1.1'):
    """One request. auth/host None and length False omit that header; extra adds (name, value) pairs."""
    if not isinstance(body, bytes):
        body = json.dumps(body).encode()
    headers = [('Content-Type', 'application/json'), *extra]
    if host is not False:
        headers.append(('Host', host or f'127.0.0.1:{port}'))
    if auth is not None:
        headers.append(('Authorization', auth))
    if length is not False:
        headers.append(('Content-Length', str(len(body)) if length is True else length))
    head = ''.join(f'{name}: {value}\r\n' for name, value in headers)
    return f'{method} {path} {version}\r\n{head}\r\n'.encode('latin1') + body


def call(port, body, *, half_close=False, **options):
    with socket.create_connection(('127.0.0.1', port), timeout=40) as sock:
        sock.sendall(request_bytes(port, body, **options))
        if half_close:
            sock.shutdown(socket.SHUT_WR)
        received = bytearray()
        try:
            while chunk := sock.recv(65536):
                received += chunk
        except ConnectionResetError:
            pass
    return Reply(bytes(received))


def payload(content, **fields):
    return dict(model='wolf', messages=[dict(role='user', content=content)], **fields)


def ask(port, content, **fields):
    return call(port, payload(content, **fields))


def state(port):
    reply = ask(port, 'state')
    assert reply.status == 200, (reply.status, reply.body)
    return json.loads(reply.json()['choices'][0]['message']['content'])


def content_of(events):
    return ''.join(e['choices'][0]['delta'].get('content', '') for e in events if isinstance(e, dict) and e.get('choices'))


def gone(pid, timeout=10):
    """True once no process has this pid (a zombie still counts as present)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def exited(pid, timeout=10):
    """True once the process has ended, reaped or not."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = subprocess.run(['ps', '-o', 'stat=', '-p', str(pid)], capture_output=True, text=True).stdout.strip()
        if not status or status.startswith('Z'):
            return True
        time.sleep(0.05)
    return False


def kill(pid):
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def default_sigint():
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # a background test runner starts children with SIGINT ignored


def read_until(read, pattern, timeout=15):
    """Accumulate read() output until `pattern` matches; returns the match."""
    data, deadline = b'', time.monotonic() + timeout
    while time.monotonic() < deadline:
        chunk = read()
        if not chunk:
            break
        data += chunk
        match = re.search(pattern, data)
        if match:
            return match
    raise AssertionError(f'{pattern!r} not found in {data[-300:]!r}')


class Wolf:
    """A running `wolf.py serve` over the fake worker (or over `worker`)."""
    def __init__(self, worker=None, key=KEY):
        self.directory = tempfile.TemporaryDirectory()
        self.marker = os.path.join(self.directory.name, 'worker-started')
        self.stderr = open(os.path.join(self.directory.name, 'stderr'), 'w+')
        self.port = free_port()
        command = [sys.executable, WOLF, 'serve', '--port', str(self.port), '--', *(worker or [*FAKE, self.marker])]
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=self.stderr, text=True,
                                        env=dict(os.environ, WOLF_API_KEY=key), preexec_fn=default_sigint)
        banner = self.process.stdout.readline()
        if f'127.0.0.1:{self.port}' not in banner:
            self.stop()
            raise AssertionError(f'wolf.py serve did not start: {banner!r} {self.errors()!r}')

    def errors(self):
        self.stderr.seek(0)
        return self.stderr.read()

    def stop(self, sig=signal.SIGINT):
        """Signal the server and return its exit status."""
        if self.process.poll() is None:
            self.process.send_signal(sig)
        try:
            return self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            return self.process.wait()
        finally:
            self.process.stdout.close()

    def close(self):
        self.stop()
        self.stderr.close()
        self.directory.cleanup()


class ApiCase(unittest.TestCase):
    quiet_server = False  # True: the server must log no traceback during the whole class

    @classmethod
    def setUpClass(cls):
        cls.wolf = Wolf()
        cls.port = cls.wolf.port

    @classmethod
    def tearDownClass(cls):
        cls.wolf.stop()
        errors = cls.wolf.errors()
        cls.wolf.close()
        if cls.quiet_server and 'Traceback' in errors:
            raise AssertionError('server logged an unhandled exception:\n' + errors)

    def assertRefused(self, reply, status):
        self.assertEqual(reply.status, status, reply.body)
        self.assertIsInstance(reply.json()['error']['message'], str)

    def assertWorkerNeverStarted(self):
        self.assertFalse(os.path.exists(self.wolf.marker), 'a refused request reached the worker')

    def open_slow_stream(self):
        """Start a streaming reply that never ends; returns the socket and the worker pid."""
        sock = socket.create_connection(('127.0.0.1', self.port), timeout=15)
        self.addCleanup(sock.close)
        sock.sendall(request_bytes(self.port, payload('slow', stream=True)))
        pid = int(read_until(lambda: sock.recv(4096), rb'"content":"(\d+)"').group(1))
        self.addCleanup(kill, pid)
        return sock, pid


class SecurityTest(ApiCase):
    """Every request here is refused, so the worker must never start."""
    quiet_server = True

    def test_bearer_key_is_required(self):
        import base64
        wrong = [None, '', 'Bearer', 'Bearer ', 'Bearer wrong', 'Bearer ' + KEY + 'x', 'Bearer ' + KEY[:-1],
                 'Bearer ' + KEY.upper(), KEY, 'Basic ' + base64.b64encode(KEY.encode()).decode(),
                 'Bearer \xff\xfe', 'Bearer ' + KEY + ' extra']
        for auth in wrong:
            with self.subTest(auth=auth):
                self.assertRefused(call(self.port, payload('state'), auth=auth), 401)
        self.assertWorkerNeverStarted()

    def test_duplicate_authorization_is_refused(self):
        for second in ('Bearer ' + KEY, 'Bearer wrong'):
            with self.subTest(second=second):
                self.assertRefused(call(self.port, payload('state'), extra=[('Authorization', second)]), 401)
        self.assertWorkerNeverStarted()

    def test_browser_origins_are_refused_even_with_the_key(self):
        origins = ['http://evil.example', f'http://127.0.0.1:{self.port}', f'http://localhost:{self.port}', 'null', '']
        for name in ('Origin', 'origin'):
            for origin in origins:
                with self.subTest(header=name, origin=origin):
                    self.assertRefused(call(self.port, payload('state'), extra=[(name, origin)]), 401)
        self.assertWorkerNeverStarted()

    def test_host_must_name_the_loopback_listener(self):
        port = self.port
        hosts = ['evil.example', f'evil.example:{port}', '127.0.0.1', 'localhost', f'127.0.0.1:{port + 1}',
                 f'[::1]:{port}', f'127.0.0.1.evil.example:{port}', f'127.0.0.1:{port}.evil.example', False]
        for host in hosts:
            with self.subTest(host=host):
                self.assertRefused(call(port, payload('state'), host=host), 403)
        with self.subTest('two Host headers'):
            self.assertRefused(call(port, payload('state'), extra=[('Host', f'127.0.0.1:{port}')]), 403)
        self.assertWorkerNeverStarted()

    def test_other_routes_and_methods_are_refused(self):
        for path in ('/', '/v1', '/v1/completions', ROUTE + '/', ROUTE + '?x=1', '/V1/CHAT/COMPLETIONS'):
            with self.subTest(path=path):
                self.assertRefused(call(self.port, payload('state'), path=path), 404)
        for method in ('GET', 'PUT', 'DELETE', 'PATCH', 'OPTIONS', 'HEAD'):
            with self.subTest(method=method):
                self.assertGreaterEqual(call(self.port, payload('state'), method=method).status, 400)
        self.assertWorkerNeverStarted()


class ValidationTest(ApiCase):
    """Every request here is authorized and refused with 400, so the worker must never start."""
    quiet_server = True

    def refuse(self, body, **options):
        reply = call(self.port, body, **options)
        self.assertRefused(reply, 400)
        return reply.json()['error']['message']

    def test_unsupported_fields_are_named(self):
        fields = dict(top_p=1, n=1, stop=None, tool_choice='auto', parallel_tool_calls=True, max_completion_tokens=64,
                      response_format={'type': 'text'}, seed=1, user='u', logprobs=False, presence_penalty=0,
                      frequency_penalty=0, logit_bias={}, functions=[], function_call='auto', reasoning_effort='low',
                      top_k=40, store=False, metadata={})
        for name, value in fields.items():
            with self.subTest(field=name):
                self.assertIn(name, self.refuse(payload('state', **{name: value})))
        message = self.refuse(payload('state', top_p=1, seed=2))
        self.assertIn('top_p', message)
        self.assertIn('seed', message)
        self.assertWorkerNeverStarted()

    def test_only_greedy_temperature_is_accepted(self):
        for value in (0.7, 1, -1, 1e-9, '0', True, False, None, [0]):
            with self.subTest(temperature=value):
                self.refuse(payload('state', temperature=value))
        for literal in (b'NaN', b'Infinity'):
            with self.subTest(temperature=literal):
                self.refuse(b'{"model":"wolf","messages":[{"role":"user","content":"state"}],"temperature":%s}' % literal)
        self.assertWorkerNeverStarted()

    def test_model_must_be_wolf(self):
        for model in ('gpt-4o', 'Wolf', '', None, ['wolf']):
            with self.subTest(model=model):
                self.refuse(dict(payload('state'), model=model))
        self.refuse(dict(messages=[dict(role='user', content='state')]))
        self.assertWorkerNeverStarted()

    def test_messages_must_be_a_nonempty_array(self):
        for messages in ([], 'state', {}, None, 1):
            with self.subTest(messages=messages):
                self.refuse(dict(model='wolf', messages=messages))
        self.refuse(dict(model='wolf'))
        self.assertWorkerNeverStarted()

    def test_max_tokens_must_be_a_positive_integer(self):
        for value in (0, -1, 1.5, 1.0, '5', True, None, [5]):
            with self.subTest(max_tokens=value):
                self.refuse(payload('state', max_tokens=value))
        self.assertWorkerNeverStarted()

    def test_tools_must_be_an_array(self):
        for tools in ({}, 'x', None, 1):
            with self.subTest(tools=tools):
                self.refuse(payload('state', tools=tools))
        self.assertWorkerNeverStarted()

    def test_stream_fields_are_strict(self):
        for fields in (dict(stream='true'), dict(stream=1), dict(stream=None),
                       dict(stream_options=dict(include_usage=True)),
                       dict(stream=False, stream_options=dict(include_usage=True)),
                       dict(stream=True, stream_options=dict(include_usage='yes')),
                       dict(stream=True, stream_options=dict(include_usage=True, include_obfuscation=False)),
                       dict(stream=True, stream_options=None), dict(stream=True, stream_options=[])):
            with self.subTest(fields=fields):
                self.refuse(payload('state', **fields))
        self.assertWorkerNeverStarted()

    def test_malformed_bodies_are_refused(self):
        good = json.dumps(payload('state')).encode()
        nested = b'{"model":"wolf","messages":' + b'[' * 100000 + b']' * 100000 + b'}'
        for name, body in (('not json', b'{"model":'), ('array', b'[]'), ('string', b'"wolf"'), ('empty object', b'{}'),
                           ('invalid utf-8', good.replace(b'state', b'\xff\xfe')), ('too deep', nested)):
            with self.subTest(body=name):
                self.refuse(body)
        self.assertWorkerNeverStarted()

    def test_body_framing_is_strict(self):
        good = json.dumps(payload('state')).encode()
        for name, options in (('no length', dict(length=False)), ('empty', dict(length='0')),
                              ('not a number', dict(length='abc')), ('negative', dict(length='-1')),
                              ('over the limit', dict(length='1048577')),
                              ('two lengths', dict(extra=[('Content-Length', str(len(good)))])),
                              ('chunked', dict(extra=[('Transfer-Encoding', 'chunked')])),
                              ('body shorter than declared', dict(length=str(len(good) + 5), half_close=True))):
            with self.subTest(framing=name):
                self.refuse(good, **options)
        self.assertWorkerNeverStarted()


class CompletionTest(ApiCase):
    quiet_server = True

    def test_non_stream_reply_and_exact_usage(self):
        reply = ask(self.port, 'say hello wolf')
        self.assertEqual(reply.status, 200, reply.body)
        self.assertEqual(reply.headers['content-type'], 'application/json')
        self.assertEqual(int(reply.headers['content-length']), len(reply.body))
        data = reply.json()
        self.assertEqual((data['object'], data['model']), ('chat.completion', 'wolf'))
        self.assertTrue(data['id'].startswith('chatcmpl-'))
        self.assertEqual(data['choices'], [dict(index=0, message=dict(role='assistant', content='hello wolf'),
                                                finish_reason='stop')])
        self.assertEqual(data['usage'], dict(prompt_tokens=PROMPT_TOKENS, completion_tokens=10,
                                             total_tokens=PROMPT_TOKENS + 10,
                                             prompt_tokens_details=dict(cached_tokens=CACHED_TOKENS)))
        self.assertTrue(os.path.exists(self.wolf.marker))  # the marker the refusal tests rely on does appear

    def test_worker_receives_the_request_unchanged(self):
        tools = [dict(type='function', function=dict(name='read_file', description='Read é', parameters=dict(
            type='object', properties=dict(path=dict(type='string')), required=['path'])))]
        messages = [dict(role='system', content='Be brief. 日本語'),
                    dict(role='user', content='open a.py'),
                    dict(role='assistant', content=None, tool_calls=CALLS[:1]),
                    dict(role='tool', tool_call_id='call_a', content='x = 1\n'),
                    dict(role='user', content='state')]
        reply = call(self.port, dict(model='wolf', messages=messages, tools=tools, max_tokens=77, temperature=0))
        seen = json.loads(reply.json()['choices'][0]['message']['content'])
        self.assertEqual(seen['request'], dict(messages=messages, tools=tools, max_tokens=77, reuse=True))
        self.assertFalse(seen['has_key'], 'the worker inherited WOLF_API_KEY')

    def test_absent_tools_are_not_sent_to_the_worker(self):
        self.assertNotIn('tools', state(self.port)['request'])

    def test_greedy_temperature_spellings_are_accepted(self):
        for value in (0, 0.0, -0.0):
            with self.subTest(temperature=value):
                self.assertEqual(ask(self.port, 'say ok', temperature=value).status, 200)

    def test_loopback_host_names_are_accepted(self):
        for host in (f'localhost:{self.port}', f'LOCALHOST:{self.port}'):
            with self.subTest(host=host):
                self.assertEqual(call(self.port, payload('say ok'), host=host).status, 200)

    def test_tool_calls_non_stream(self):
        choice = ask(self.port, 'tools').json()['choices'][0]
        self.assertEqual(choice['finish_reason'], 'tool_calls')
        self.assertEqual(choice['message']['tool_calls'], CALLS)

    def test_length_finish_reason_in_both_modes(self):
        self.assertEqual(ask(self.port, 'length').json()['choices'][0]['finish_reason'], 'length')
        events = ask(self.port, 'length', stream=True).events()
        self.assertEqual([e['choices'][0]['finish_reason'] for e in events[:-1]], [None, None, 'length'])

    def test_stream_framing(self):
        reply = ask(self.port, 'say hey', stream=True)
        self.assertEqual(reply.status, 200, reply.body)
        self.assertEqual(reply.headers['content-type'], 'text/event-stream')
        events = reply.events()
        self.assertEqual(events[-1], '[DONE]')
        chunks = events[:-1]
        self.assertEqual({(c['id'], c['object'], c['model']) for c in chunks},
                         {(chunks[0]['id'], 'chat.completion.chunk', 'wolf')})
        self.assertEqual([c['choices'][0]['delta'] for c in chunks],
                         [dict(role='assistant'), dict(content='h'), dict(content='e'), dict(content='y'), {}])
        self.assertEqual([c['choices'][0]['finish_reason'] for c in chunks], [None, None, None, None, 'stop'])
        self.assertTrue(all('usage' not in c or c['usage'] is None for c in chunks))

    def test_stream_usage_chunk_is_exact(self):
        events = ask(self.port, 'say hey', stream=True, stream_options=dict(include_usage=True)).events()
        self.assertEqual(events[-1], '[DONE]')
        self.assertEqual(events[-2]['choices'], [])
        self.assertEqual(events[-2]['usage'], dict(prompt_tokens=PROMPT_TOKENS, completion_tokens=3,
                                                   total_tokens=PROMPT_TOKENS + 3,
                                                   prompt_tokens_details=dict(cached_tokens=CACHED_TOKENS)))
        self.assertEqual(events[-3]['choices'][0]['finish_reason'], 'stop')
        off = ask(self.port, 'say hey', stream=True, stream_options=dict(include_usage=False)).events()
        self.assertTrue(all(e == '[DONE]' or e['choices'] for e in off))

    def test_stream_tool_calls(self):
        events = ask(self.port, 'tools', stream=True).events()
        self.assertEqual(events[-1], '[DONE]')
        calls = [call for e in events[:-1] for call in e['choices'][0]['delta'].get('tool_calls', [])]
        self.assertEqual(calls, [dict(CALLS[0], index=0), dict(CALLS[1], index=1)])
        self.assertEqual(events[-2]['choices'][0]['finish_reason'], 'tool_calls')
        self.assertEqual(events[0]['choices'][0]['delta'], dict(role='assistant'))

    def test_stream_without_deltas_is_still_complete(self):
        events = ask(self.port, 'empty', stream=True).events()
        self.assertEqual([e if e == '[DONE]' else (e['choices'][0]['delta'], e['choices'][0]['finish_reason'])
                          for e in events], [(dict(role='assistant'), None), ({}, 'stop'), '[DONE]'])

    def test_text_that_looks_like_framing_round_trips(self):
        self.assertEqual(ask(self.port, 'say ' + TRICKY).json()['choices'][0]['message']['content'], TRICKY)
        events = ask(self.port, 'say ' + TRICKY, stream=True).events()
        self.assertEqual(events.count('[DONE]'), 1)
        self.assertEqual(events[-1], '[DONE]')
        self.assertEqual(content_of(events), TRICKY)

    def test_event_larger_than_a_pipe_read(self):
        size = 300000
        self.assertEqual(ask(self.port, f'big {size}').json()['choices'][0]['message']['content'], 'x' * size)
        self.assertEqual(content_of(ask(self.port, f'big {size}', stream=True).events()), 'x' * size)

    def test_many_events_in_one_pipe_read(self):
        expected = ''.join(str(i % 10) for i in range(3000))
        events = ask(self.port, 'burst 3000', stream=True).events()
        self.assertEqual(content_of(events), expected)
        self.assertEqual(events[-1], '[DONE]')

    def test_concurrent_clients_each_get_their_own_reply(self):
        replies = {}

        def client(name):
            replies[name] = ask(self.port, f'say reply for {name}')

        threads = [threading.Thread(target=client, args=(f'client-{i}',)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual({name: reply.json()['choices'][0]['message']['content'] for name, reply in replies.items()},
                         {f'client-{i}': f'reply for client-{i}' for i in range(4)})


class WorkerFailureTest(ApiCase):
    def assertServedByNewWorker(self, old_pid):
        after = state(self.port)
        self.assertNotEqual(after['pid'], old_pid)
        self.assertEqual(after['served'], 1)

    def test_worker_error_is_reported_and_the_worker_kept(self):
        before = state(self.port)
        reply = ask(self.port, 'error context is full')
        self.assertRefused(reply, 422)
        self.assertEqual(reply.json()['error']['message'], 'context is full')
        after = state(self.port)
        self.assertEqual((after['pid'], after['served']), (before['pid'], before['served'] + 2))

    def test_stream_error_before_any_text_is_an_http_error(self):
        reply = ask(self.port, 'error context is full', stream=True)
        self.assertRefused(reply, 422)
        self.assertEqual(reply.headers['content-type'], 'application/json')

    def test_stream_error_after_text_is_an_error_event(self):
        events = ask(self.port, 'late-error out of memory', stream=True).events()
        self.assertEqual(content_of(events[:-1]), 'partial')
        self.assertEqual(events[-1], dict(error=dict(message='out of memory')))
        self.assertTrue(all(e['choices'][0]['finish_reason'] is None for e in events[:-1]))

    def test_worker_exit_during_a_request_is_reported_then_replaced(self):
        old = state(self.port)['pid']
        self.assertRefused(ask(self.port, 'exit'), 422)
        self.assertServedByNewWorker(old)

    def test_worker_exit_during_a_stream_is_an_error_event(self):
        old = state(self.port)['pid']
        events = ask(self.port, 'late-exit', stream=True).events()
        self.assertEqual(content_of(events[:-1]), 'partial')
        self.assertIn('error', events[-1])
        self.assertNotIn('[DONE]', events)
        self.assertServedByNewWorker(old)

    def test_worker_that_died_while_idle_is_reported_then_replaced(self):
        old = state(self.port)['pid']
        self.assertEqual(ask(self.port, 'exit-after').json()['choices'][0]['message']['content'], 'bye')
        self.assertTrue(exited(old))
        self.assertRefused(ask(self.port, 'say hello'), 422)
        self.assertServedByNewWorker(old)

    def test_lines_outside_the_protocol_are_reported(self):
        for line in ('loading model...', '{}', '[]', '7', 'null', '{"type":"hello"}', '{"type":"error"}'):
            with self.subTest(line=line):
                self.assertRefused(ask(self.port, 'raw ' + line), 422)
                self.assertEqual(ask(self.port, 'say ok').json()['choices'][0]['message']['content'], 'ok')

    def assertFaultReported(self, reply, stream):
        """A worker fault is an HTTP error, or an error event once a stream has begun."""
        self.assertIsNotNone(reply.status, 'connection closed without an HTTP response')
        if stream and reply.status == 200:
            last = reply.events()[-1:]
            self.assertTrue(last and 'error' in last[0], f'the stream ended with {last}, not an error event')
        else:
            self.assertGreaterEqual(reply.status, 400, reply.body)
            self.assertIsInstance(reply.json()['error']['message'], str)

    def test_incomplete_done_event_is_reported(self):
        message = '"message":{"role":"assistant","content":"x"}'
        counts = '"prompt_tokens":1,"cached_tokens":0,"completion_tokens":1'
        for line in ('{"type":"done"}', '{"type":"done",%s,"finish_reason":"stop"}' % message,
                     '{"type":"done","finish_reason":"stop",%s}' % counts,
                     '{"type":"done","message":"x","finish_reason":"stop",%s}' % counts):
            for stream in (False, True):
                with self.subTest(line=line, stream=stream):
                    self.assertFaultReported(ask(self.port, 'raw ' + line, stream=stream), stream)

    def test_delta_without_content_is_reported(self):
        self.assertFaultReported(ask(self.port, 'raw {"type":"delta"}', stream=True), True)

    def test_non_finite_number_is_refused_without_costing_the_worker(self):
        before = state(self.port)
        body = b'{"model":"wolf","messages":[{"role":"user","content":"state","weight":NaN}]}'
        reply = call(self.port, body)
        self.assertIn(reply.status, (400, 422), reply.body)
        self.assertEqual(state(self.port)['pid'], before['pid'], 'a malformed client request restarted the worker')

    def test_missing_worker_program_is_reported(self):
        wolf = Wolf(worker=[os.path.join(self.wolf.directory.name, 'no-such-worker')])
        self.addCleanup(wolf.close)
        reply = ask(wolf.port, 'say hello')
        self.assertIsNotNone(reply.status, 'connection closed without an HTTP response')
        self.assertGreaterEqual(reply.status, 400)
        self.assertIsInstance(reply.json()['error']['message'], str)


class DisconnectTest(ApiCase):
    def test_disconnect_mid_stream_retires_the_worker(self):
        sock, old = self.open_slow_stream()
        sock.close()
        self.assertTrue(gone(old), 'the worker of an abandoned stream is still running')
        after = state(self.port)
        self.assertNotEqual(after['pid'], old)
        self.assertEqual(after['served'], 1)

    def test_disconnect_while_the_worker_is_silent_retires_it(self):
        old = state(self.port)['pid']
        self.addCleanup(kill, old)
        with socket.create_connection(('127.0.0.1', self.port), timeout=15) as sock:
            sock.sendall(request_bytes(self.port, payload('stall')))
        self.assertTrue(gone(old), 'the worker of an abandoned request is still running')
        self.assertNotEqual(state(self.port)['pid'], old)

    def test_queued_client_is_served_after_an_earlier_one_leaves(self):
        sock, old = self.open_slow_stream()
        replies = []
        queued = threading.Thread(target=lambda: replies.append(ask(self.port, 'say after you')))
        queued.start()
        time.sleep(0.3)  # let the second request reach the listen queue behind the stream
        sock.close()
        queued.join(30)
        self.assertEqual(replies[0].json()['choices'][0]['message']['content'], 'after you')
        self.assertTrue(gone(old))

    def test_reply_after_a_disconnect_carries_no_leftover_text(self):
        sock, _ = self.open_slow_stream()
        sock.close()
        events = ask(self.port, 'say clean', stream=True).events()
        self.assertEqual(content_of(events), 'clean')
        self.assertEqual(events[-1], '[DONE]')


class LifecycleTest(unittest.TestCase):
    def serve(self, *arguments, key=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        marker = os.path.join(directory.name, 'worker-started')
        env = {name: value for name, value in os.environ.items() if name != 'WOLF_API_KEY'}
        if key is not None:
            env['WOLF_API_KEY'] = key
        command = [sys.executable, WOLF, 'serve', *arguments, '--', *FAKE, marker]
        done = subprocess.run(command, capture_output=True, text=True, env=env, timeout=20)
        return done, os.path.exists(marker)

    def test_refuses_to_start_without_a_usable_key(self):
        for key in (None, '', '   ', 'ключ', 'two\nlines', 'tab\tbed'):
            with self.subTest(key=key):
                done, started = self.serve('--port', str(free_port()), key=key)
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertIn('WOLF_API_KEY', done.stderr)
                self.assertNotIn('Listening', done.stdout)
                self.assertFalse(started)

    def test_refuses_an_unusable_port(self):
        for port in ('0', '65536', '-1'):
            with self.subTest(port=port):
                done, started = self.serve('--port', port, key=KEY)
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertFalse(started)

    def test_refuses_to_start_without_a_worker_command(self):
        done = subprocess.run([sys.executable, WOLF, 'serve', '--port', str(free_port())], capture_output=True,
                              text=True, env=dict(os.environ, WOLF_API_KEY=KEY), timeout=20)
        self.assertEqual(done.returncode, 2, done.stderr)

    def test_listens_on_ipv4_loopback_only(self):
        wolf = Wolf()
        self.addCleanup(wolf.close)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            try:
                probe.connect(('192.0.2.1', 9))  # no packet is sent; this only picks the outbound address
                address = probe.getsockname()[0]
            except OSError:
                address = '127.0.0.1'
        self.assertEqual(ask(wolf.port, 'say up').status, 200)
        with self.assertRaises(OSError):
            socket.create_connection(('::1', wolf.port), timeout=2).close()
        if address.startswith('127.'):
            self.skipTest('this machine has no non-loopback IPv4 address')
        with self.assertRaises(OSError):
            socket.create_connection((address, wolf.port), timeout=2).close()

    def test_interrupt_stops_an_idle_worker(self):
        wolf = Wolf()
        self.addCleanup(wolf.close)
        pid = state(wolf.port)['pid']
        self.addCleanup(kill, pid)
        self.assertEqual(wolf.stop(signal.SIGINT), 0, wolf.errors())
        self.assertTrue(gone(pid), 'the worker outlived the server')

    def test_interrupt_during_a_reply_stops_the_worker(self):
        wolf = Wolf()
        self.addCleanup(wolf.close)
        sock = socket.create_connection(('127.0.0.1', wolf.port), timeout=15)
        self.addCleanup(sock.close)
        sock.sendall(request_bytes(wolf.port, payload('slow', stream=True)))
        pid = int(read_until(lambda: sock.recv(4096), rb'"content":"(\d+)"').group(1))
        self.addCleanup(kill, pid)
        self.assertEqual(wolf.stop(signal.SIGINT), 0, wolf.errors())
        self.assertTrue(gone(pid), 'the worker outlived the server')

    def test_termination_stops_a_silent_worker(self):
        wolf = Wolf()
        self.addCleanup(wolf.close)
        pid = state(wolf.port)['pid']
        self.addCleanup(kill, pid)
        sock = socket.create_connection(('127.0.0.1', wolf.port), timeout=15)
        self.addCleanup(sock.close)
        sock.sendall(request_bytes(wolf.port, payload('stall')))
        time.sleep(0.5)  # the worker is now inside the silent request
        wolf.stop(signal.SIGTERM)
        self.assertTrue(gone(pid, timeout=5), 'the worker outlived the terminated server')


class ChatTest(unittest.TestCase):
    def chat(self, text, *options):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.marker = os.path.join(directory.name, 'worker-started')
        done = subprocess.run([sys.executable, WOLF, 'chat', *options, '--', *FAKE, self.marker],
                              input=text.encode(), capture_output=True, timeout=60,
                              env=dict(os.environ, PYTHONUTF8='1'))
        # Decoded here: text mode would turn a printed carriage return into a newline.
        done.stdout, done.stderr = done.stdout.decode(), done.stderr.decode()
        self.assertEqual(done.returncode, 0, done.stderr)
        return done

    @staticmethod
    def states(output):
        return [json.loads(text) for text in re.findall(r'wolf> (\{.*\})', output)]

    def test_turns_carry_the_conversation(self):
        first, second = self.states(self.chat('state\nstate\n', '--max-tokens', '9').stdout)
        self.assertEqual(first['request'], dict(messages=[dict(role='user', content='state')], max_tokens=9, reuse=False))
        self.assertEqual(second['pid'], first['pid'])
        self.assertEqual(second['request']['messages'][:2], [dict(role='user', content='state'),
                                                             dict(role='assistant', content=json.dumps(first))])
        self.assertEqual(second['request']['messages'][2:], [dict(role='user', content='state')])
        self.assertTrue(second['request']['reuse'])

    def test_reset_starts_a_new_conversation(self):
        _, second = self.states(self.chat('state\n/reset\nstate\n').stdout)
        self.assertEqual(second['request']['messages'], [dict(role='user', content='state')])
        self.assertFalse(second['request']['reuse'])

    def test_quit_ends_the_session_before_later_input(self):
        self.assertEqual(self.states(self.chat('/quit\nstate\n').stdout), [])
        self.assertFalse(os.path.exists(self.marker))

    def test_reply_and_usage_are_shown(self):
        output = self.chat('say hello there\n').stdout
        self.assertIn('hello there', output)
        self.assertIn(f'{CACHED_TOKENS}/{PROMPT_TOKENS}', output)

    def test_worker_error_is_shown_and_the_turn_dropped(self):
        done = self.chat('say one\nerror context is full\nstate\n')
        self.assertIn('context is full', done.stderr)
        self.assertEqual(self.states(done.stdout)[0]['request']['messages'],
                         [dict(role='user', content='say one'), dict(role='assistant', content='one'),
                          dict(role='user', content='state')])

    def test_terminal_control_characters_are_not_printed(self):
        output = self.chat('controls\n').stdout
        for control in ('\x1b', '\x07', '\x08', '\x9b', '\r'):
            self.assertNotIn(control, output)
        for text in ('[31mred', '0m', '日本語 😀 é'):
            self.assertIn(text, output)

    def test_interrupt_cancels_the_reply_and_keeps_the_session(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        errors = open(os.path.join(directory.name, 'stderr'), 'w+')
        self.addCleanup(errors.close)
        process = subprocess.Popen([sys.executable, WOLF, 'chat', '--', *FAKE, os.path.join(directory.name, 'marker')],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                                   preexec_fn=default_sigint, env=dict(os.environ, PYTHONUTF8='1'))
        self.addCleanup(process.kill)
        process.stdin.write(b'slow\n')
        process.stdin.flush()
        old = int(read_until(lambda: os.read(process.stdout.fileno(), 4096), rb'wolf> (\d+)\.').group(1))
        self.addCleanup(kill, old)
        process.send_signal(signal.SIGINT)
        process.stdin.write(b'state\n')
        process.stdin.close()
        output = process.stdout.read().decode()
        self.assertEqual(process.wait(timeout=30), 0)
        process.stdout.close()
        errors.seek(0)
        self.assertIn('Cancelled', errors.read())
        self.assertTrue(gone(old), 'the cancelled worker is still running')
        after = self.states(output)[-1]
        self.assertNotEqual(after['pid'], old)
        self.assertEqual(after['request']['messages'], [dict(role='user', content='state')])


if __name__ == '__main__':
    if sys.argv[1:2] == ['--fake-worker']:
        fake_worker(sys.argv[2])
    else:
        unittest.main()
