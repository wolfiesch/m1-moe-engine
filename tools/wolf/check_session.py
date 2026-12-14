"""Live, local correctness check. Pass the same worker argv as for wolf.py after --."""
import contextlib
import http.client
import json
import secrets
import signal
import sys
import threading
from http.server import HTTPServer

from wolf import ChatHandler, Worker, WorkerError, encode
from coding_demo import exercise


def require(condition, why):
    if not condition:
        raise RuntimeError(why)


def check_tokens(worker, prompt):
    def generate(ids, reuse=True, limit=12):
        events = list(worker.events(dict(input_ids=ids, reuse=reuse, max_tokens=limit)))
        require(len(events) == 1 and events[0]['type'] == 'done', 'Expected one raw result')
        row = events[0]
        require(row['prompt_tokens'] == len(ids) and len(row['tokens']) == row['completion_tokens'] > 0,
                'Prompt or generated length mismatch')
        return row

    first = generate(prompt, False)
    require(first['cached_tokens'] == 0 and len(first['tokens']) > 1, 'Need a cold multi-token first turn')
    # Include the previous pending token in the next input, then a fresh user turn.
    extended = prompt + first['tokens'] + [248046, 198, 248045, 846, 198, 30, 248046, 198, 248045, 74455, 198, 248068]
    warm = generate(extended)
    cold = generate(extended, False)
    require(warm['cached_tokens'] == len(prompt) + len(first['tokens']) - 1, 'Wrong reusable prefix')
    require(cold['cached_tokens'] == 0 and warm['tokens'] == cold['tokens'] and
            warm['finish_reason'] == cold['finish_reason'], 'Retained continuation diverged from fresh decoding')
    edited = extended + cold['tokens'] + [198]
    edited[3] += 1
    changed = generate(edited, limit=1)
    require(changed['cached_tokens'] == 0, 'Reused state across edited history')
    one = generate(edited + changed['tokens'], limit=1)
    require(one['cached_tokens'] == len(edited), 'Incorrect one-token boundary')
    require(one['tokens'] == generate(edited + changed['tokens'], False, 1)['tokens'], 'One-token divergence')
    return dict(first=first, retained=warm, fresh=cold, edited=changed, one_token=one)


def check_shared_prefix(worker):
    """Branch twice from the same tool schema, then replace the schema."""
    def ask(number, reuse, tool='lookup'):
        messages = [dict(role='system', content='Do not call tools. Answer with just the integer.'),
                    dict(role='user', content=f'{number} + 3 = ?')]
        tools = [dict(type='function', function=dict(name=tool, parameters=dict(type='object', properties={})))]
        events = list(worker.events(dict(messages=messages, tools=tools, reuse=reuse, max_tokens=64)))
        result = events[-1]
        # Greedy output can be a complete tool call even on a fresh run.
        # Compare the function and arguments, excluding per-response UUIDs.
        calls = result['message'].get('tool_calls', [])
        if calls:
            require(result['finish_reason'] == 'tool_calls' and
                    all(call['function']['name'] == tool and json.loads(call['function']['arguments']) == {}
                        for call in calls), 'Unexpected tool call after prompt edit')
            for call in calls:
                del call['id']
        else:
            require(result['message']['content'].strip() == str(number + 3), 'Incorrect answer after prompt edit')
        return result

    seed = ask(11, False)
    left = ask(12, True)
    right = ask(13, True)
    fresh = ask(13, False)
    changed = ask(14, True, 'search')
    fresh_left = ask(12, False)
    require(seed['cached_tokens'] == fresh['cached_tokens'] == fresh_left['cached_tokens'] == changed['cached_tokens'] == 0,
            'Unexpected cache hit after a reset or schema edit')
    require(0 < left['cached_tokens'] == right['cached_tokens'] < right['prompt_tokens'],
            'Did not restore the shared system/tool state twice')
    require(fresh_left == dict(left, cached_tokens=0) and fresh == dict(right, cached_tokens=0),
            'Checkpoint replay diverged from fresh decoding')
    return dict(left=left, right=right, fresh=fresh, changed=changed)


def check_conversation(worker):
    """Grow one real chat history, then replay the last prompt without sequence reuse."""
    history = [dict(role='system', content='Answer each addition with just the resulting integer.')]
    turns = []
    for i in range(10):
        history.append(dict(role='user', content=f'{10+i} + 3 = ?'))
        request = dict(messages=history, reuse=i > 0, max_tokens=16)
        events = list(worker.events(request))
        done = events[-1]
        text = ''.join(event['content'] for event in events[:-1])
        require(done['finish_reason'] == 'stop' and text == done['message']['content'] and
                text.strip() == str(13+i), f'Unexpected streamed answer on turn {i+1}: {text!r}')
        expected = turns[-1]['prompt_tokens'] + turns[-1]['completion_tokens'] - 1 if turns else 0
        require(done['cached_tokens'] == expected, f'Lost committed history on turn {i+1}')
        turns.append(done)
        if i == 9:
            cold = list(worker.events(dict(request, reuse=False)))[-1]
            require(cold == dict(done, cached_tokens=0), 'Final chat turn diverged from fresh replay')
        history.append(done['message'])
    return turns


def check_cancel(worker):
    prompt = [dict(role='user', content='Count upwards from 1 to 1000, separated by spaces.')]
    cancelled = False
    try:
        for event in worker.events(dict(messages=prompt, reuse=False, max_tokens=512)):
            if not cancelled and event['type'] == 'delta':
                worker.child.send_signal(signal.SIGUSR1)
                cancelled = True
    except WorkerError as exc:
        require(cancelled and 'cancel' in str(exc).lower(), 'Expected a cancellation error')
    else:
        raise RuntimeError('Cancellation did not interrupt the active turn')
    retry = list(worker.events(dict(messages=prompt, reuse=True, max_tokens=4)))[-1]
    require(retry['cached_tokens'] == 0 and retry['completion_tokens'] > 0, 'Unclean cancellation recovery')
    return retry


def check_server(worker):
    key = secrets.token_hex(24)
    with HTTPServer(('127.0.0.1', 0), ChatHandler) as server:
        server.worker = worker
        server.authorization = ('Bearer ' + key).encode()
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            body = dict(model='wolf', messages=[dict(role='user', content='What is two plus two? Reply with just the number.')],
                        temperature=0, max_tokens=16, stream=True, stream_options=dict(include_usage=True))
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=300)
            with contextlib.closing(conn):
                conn.request('POST', '/v1/chat/completions', encode(body), {'Authorization': 'Bearer ' + key})
                response = conn.getresponse()
                require(response.status == 200, 'SSE request failed')
                lines = [line[6:].strip() for line in response if line.startswith(b'data: ')]
                require(lines and lines[-1] == b'[DONE]', 'Missing SSE end marker')
                chunks = [json.loads(line) for line in lines[:-1]]
                choices = [choice for chunk in chunks for choice in chunk['choices']]
                text = ''.join(choice['delta'].get('content', '') for choice in choices)
                require(text.strip() and choices[-1]['finish_reason'] in ('stop', 'length') and
                        chunks[-1]['usage']['completion_tokens'] > 0, 'Incomplete streamed reply')
                print(json.dumps(dict(stream=text, usage=chunks[-1]['usage'])), flush=True)
            report = exercise(port, key)
            print(json.dumps(report), flush=True)
            require(report['corrected'] and not report['turns'][0]['failed'], 'Coding task failed')
            require(report['reuse_observed'], 'No prefix reused in the tool follow-up')
        finally:
            server.shutdown()
            thread.join()


if __name__ == '__main__':
    if len(sys.argv) < 4 or sys.argv[2] != '--':
        sys.exit('usage: check_session.py GEN20_JSON -- WORKER PACK SPLIT DRAFT Q4DRAFT TOKENIZER [options]')
    with open(sys.argv[1], encoding='utf8') as f:
        prompt = json.load(f)['chat_sky']['input_ids']
    with contextlib.closing(Worker(sys.argv[3:])) as worker:
        print(json.dumps(check_tokens(worker, prompt)), flush=True)
        print(json.dumps(dict(shared_prefix=check_shared_prefix(worker))), flush=True)
        print(json.dumps(dict(cancel_retry=check_cancel(worker))), flush=True)
        check_server(worker)
        print(json.dumps(dict(conversation=check_conversation(worker))), flush=True)
