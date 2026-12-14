"""Single-user, greedy Qwen4 chat over a persistent local Wolf worker."""
import argparse
import contextlib
import hmac
import json
import os
import select
import signal
import socket
import subprocess
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer


class WorkerError(Exception):
    pass


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(',', ':')).encode('ascii')


def terminal_text(text):
    return ''.join(c for c in text if c in '\n\t' or c.isprintable())


class Worker:
    """One child, one in-flight request. Never reuse a partially consumed stream."""
    def __init__(self, command):
        self.command = command
        self.child = None

    def close(self):
        child, self.child = self.child, None
        if child is None:
            return
        with contextlib.suppress(BrokenPipeError):
            child.stdin.close()
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        child.stdout.close()

    def events(self, request, client=None):
        try:
            line = encode(request) + b'\n'
        except (ValueError, RecursionError) as exc:
            raise WorkerError('Invalid JSON request value') from exc
        if self.child is None:
            env = os.environ.copy()
            env.pop('WOLF_API_KEY', None)
            self.child = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        child = self.child
        finished = False
        try:
            try:
                child.stdin.write(line)
                child.stdin.flush()
            except BrokenPipeError as exc:
                raise WorkerError('Worker exited before reading the request') from exc
            pending = bytearray()
            while True:
                readers = [child.stdout] if client is None else [child.stdout, client]
                ready, _, _ = select.select(readers, [], [], 300)
                if not ready:
                    raise WorkerError('No worker output for 300 seconds')
                if client in ready:
                    # HTTP/1.0, one request per connection. Refuse pipelining.
                    if client.recv(1, socket.MSG_PEEK):
                        raise WorkerError('Unexpected bytes after request body')
                    raise ConnectionAbortedError('Client disconnected')
                chunk = os.read(child.stdout.fileno(), 65536)
                if not chunk:
                    raise WorkerError('Worker exited before completing the request; check its stderr')
                pending.extend(chunk)
                while (end := pending.find(b'\n')) >= 0:
                    event = json.loads(pending[:end])
                    validate_event(event, raw='input_ids' in request)
                    del pending[:end + 1]
                    if event['type'] == 'error':
                        finished = True
                        raise WorkerError(event['error'])
                    if event['type'] == 'done':
                        finished = True
                        yield event
                        return
                    yield event
        except (ValueError, KeyError, TypeError, RecursionError) as exc:
            raise WorkerError('Invalid worker protocol or JSON value') from exc
        finally:
            if not finished:
                self.close()


def validate_event(event, raw):
    """Reject malformed events before committing a turn or starting an SSE response."""
    kind = event['type']
    if kind == 'error' and isinstance(event['error'], str):
        return
    if kind == 'delta' and not raw and isinstance(event['content'], str):
        return
    if kind != 'done' or event['finish_reason'] not in ('length', 'stop', 'tool_calls'):
        raise WorkerError('Unexpected worker event')
    if any(type(event[k]) is not int for k in ('prompt_tokens', 'completion_tokens', 'cached_tokens')) or \
            not 0 <= event['cached_tokens'] <= event['prompt_tokens'] or event['completion_tokens'] < 1:
        raise WorkerError('Invalid worker token counts')
    if raw:
        if not isinstance(event['tokens'], list) or len(event['tokens']) != event['completion_tokens']:
            raise WorkerError('Invalid worker token list')
        return
    message = event['message']
    if message['role'] != 'assistant' or not isinstance(message['content'], str):
        raise WorkerError('Invalid assistant message')
    calls = message.get('tool_calls', [])
    if not isinstance(calls, list) or bool(calls) != (event['finish_reason'] == 'tool_calls') or \
            any(not isinstance(call, dict) for call in calls):
        raise WorkerError('Invalid worker tool calls')


def parse_request(body):
    data = json.loads(body)
    if not isinstance(data, dict) or data.get('model') != 'wolf':
        raise ValueError('Expected an object with model wolf')
    unknown = data.keys() - {'model', 'messages', 'tools', 'temperature', 'stream', 'max_tokens', 'stream_options'}
    if unknown:
        raise ValueError('Unsupported fields: ' + ', '.join(sorted(unknown)))
    if type(data.get('temperature', 0)) not in (int, float) or data.get('temperature', 0) != 0:
        raise ValueError('Only greedy decoding (temperature 0) is supported')
    if not isinstance(data.get('messages'), list) or not data['messages']:
        raise ValueError('Provide a nonempty messages array')
    if 'tools' in data and not isinstance(data['tools'], list):
        raise ValueError('tools must be an array')
    stream = data.get('stream', False)
    opts = data.get('stream_options', {})
    if type(stream) is not bool or not isinstance(opts, dict) or opts.keys() - {'include_usage'} or \
            type(opts.get('include_usage', False)) is not bool or (opts and not stream):
        raise ValueError('Expected boolean stream and optional stream_options.include_usage')
    maximum = data.get('max_tokens', 256)
    if type(maximum) is not int or maximum < 1:
        raise ValueError('max_tokens must be a positive integer')
    request = dict(messages=data['messages'], max_tokens=maximum, reuse=True)
    if 'tools' in data:
        request['tools'] = data['tools']
    return request, stream, opts.get('include_usage', False)


def usage(done):
    return dict(prompt_tokens=done['prompt_tokens'], completion_tokens=done['completion_tokens'],
                total_tokens=done['prompt_tokens'] + done['completion_tokens'],
                prompt_tokens_details={'cached_tokens': done['cached_tokens']})


class ChatHandler(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, *args):
        pass  # Do not log request URLs or client-supplied data.

    def reply(self, status, data):
        body = encode(data)
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != '/v1/chat/completions':
            return self.reply(404, {'error': {'message': 'Unknown route'}})
        port = self.server.server_port
        hosts = self.headers.get_all('Host', [])
        if len(hosts) != 1 or hosts[0].lower() not in (f'127.0.0.1:{port}', f'localhost:{port}'):
            return self.reply(403, {'error': {'message': 'Loopback Host required'}})
        auth = self.headers.get_all('Authorization', [])
        if 'Origin' in self.headers or len(auth) != 1 or not hmac.compare_digest(
                auth[0].encode('latin1'), self.server.authorization):
            return self.reply(401, {'error': {'message': 'Local bearer authorization required'}})
        try:
            if 'Transfer-Encoding' in self.headers or len(self.headers.get_all('Content-Length', [])) != 1:
                raise ValueError('One Content-Length is required')
            if not self.headers['Content-Length'].isascii() or not self.headers['Content-Length'].isdigit():
                raise ValueError('Expected a decimal Content-Length')
            size = int(self.headers['Content-Length'])
            if not 0 < size <= 1048576:
                raise ValueError('Request must be between 1 and 1048576 bytes')
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError('Incomplete request')
            request, stream, include_usage = parse_request(body)
        except (ValueError, RecursionError) as exc:
            return self.reply(400, {'error': {'message': str(exc)}})
        info = dict(id='chatcmpl-' + uuid.uuid4().hex, created=int(time.time()), model='wolf',
                    object='chat.completion.chunk' if stream else 'chat.completion')
        started = False

        def send(delta, finish=None):
            chunk = dict(info, choices=[dict(index=0, delta=delta, finish_reason=finish)])
            self.wfile.write(b'data: ' + encode(chunk) + b'\n\n')

        try:
            with contextlib.closing(self.server.worker.events(request, self.connection)) as events:
                for event in events:
                    if stream and not started:
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/event-stream')
                        self.send_header('Cache-Control', 'no-cache')
                        self.end_headers()
                        started = True
                        send({'role': 'assistant'})
                    if event['type'] == 'delta':
                        if stream:
                            send({'content': event['content']})
                        continue
                    message, finish = event['message'], event['finish_reason']
                    if not stream:
                        choice = dict(index=0, message=message, finish_reason=finish)
                        return self.reply(200, dict(info, choices=[choice], usage=usage(event)))
                    if message.get('tool_calls'):
                        send({'tool_calls': [dict(call, index=i) for i, call in enumerate(message['tool_calls'])]})
                    send({}, finish)
                    if include_usage:
                        self.wfile.write(b'data: ' + encode(dict(info, choices=[], usage=usage(event))) + b'\n\n')
                    self.wfile.write(b'data: [DONE]\n\n')
        except (ConnectionError, TimeoutError):
            self.server.worker.close()
        except (WorkerError, OSError, UnicodeError) as exc:
            error = {'error': {'message': str(exc)}}
            if started:
                self.wfile.write(b'data: ' + encode(error) + b'\n\n')
            else:
                self.reply(422 if isinstance(exc, WorkerError) else 500, error)


def chat(worker, maximum):
    messages = []
    while True:
        try:
            line = input('you> ').strip()
        except EOFError:
            return
        if line == '/quit':
            return
        if line == '/reset':
            messages.clear()
            continue
        if not line:
            continue
        prompt = [*messages, {'role': 'user', 'content': line}]
        print('wolf> ', end='', flush=True)
        try:
            with contextlib.closing(worker.events(dict(messages=prompt, max_tokens=maximum, reuse=bool(messages)))) as events:
                for event in events:
                    if event['type'] == 'delta':
                        print(terminal_text(event['content']), end='', flush=True)
                    else:
                        messages = [*prompt, event['message']]
                        print(f"\n[{event['cached_tokens']}/{event['prompt_tokens']} prompt tokens reused, {event['finish_reason']}]")
        except (KeyboardInterrupt, WorkerError) as exc:
            print('\n' + terminal_text(str(exc) or 'Cancelled'), file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, usage='%(prog)s {chat,serve} [options] -- WORKER PACK SPLIT DRAFT Q4DRAFT TOKENIZER [worker options]',
        epilog='Pass worker options after TOKENIZER. With wolf_worker, use fixed16 routing and prefix checkpoints '
               'by default. Add --selective-prefill to opt in or --routing legacy --selective-prefill for the previous defaults.')
    parser.add_argument('mode', choices=['serve', 'chat'])
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--max-tokens', type=int, default=256, help='chat output limit per turn')
    argv = sys.argv[1:]
    split = argv.index('--') if '--' in argv else len(argv)
    args = parser.parse_args(argv[:split])
    command = argv[split + 1:]
    if not command or args.max_tokens < 1 or not 1 <= args.port <= 65535:
        parser.error('Supply a worker command after --, a positive token limit and a port in 1..65535')
    try:
        with contextlib.closing(Worker(command)) as worker:
            if args.mode == 'chat':
                return chat(worker, args.max_tokens)
            key = os.getenv('WOLF_API_KEY', '')
            if not key.isascii() or not key.isprintable() or not key.strip():
                parser.error('Set WOLF_API_KEY to a private printable ASCII bearer token')
            with HTTPServer(('127.0.0.1', args.port), ChatHandler) as server:
                server.worker = worker
                server.authorization = ('Bearer ' + key).encode('ascii')
                print(f'Listening on http://127.0.0.1:{args.port}/v1 (model loads on first request)', flush=True)
                server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    def terminate(signum, frame):
        # Unwind the worker context even during a silent prefill.
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    main()
