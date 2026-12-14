"""Exercise the actual worker defaults and overrides on an edited chat prefix."""
import json
import os
import subprocess
import sys

from check_session import require


def exercise(command, flags, routing, checkpoint, selective, stable=None):
    env = os.environ.copy()
    env.pop('WOLF_API_KEY', None)
    env.pop('M1MOE_STABLE_PREFIX', None)
    if stable is not None:
        env['M1MOE_STABLE_PREFIX'] = stable
    system = dict(role='system', content='Reply with just the integer. Ignore the padding.' + ' padding' * 128)
    requests = [dict(messages=[system, dict(role='user', content=f'{n} + 3 = ?')], max_tokens=16, reuse=reuse)
                for n, reuse in [(11, False), (12, True), (12, False)]]
    run = subprocess.run([*command, *flags], input=''.join(json.dumps(r) + '\n' for r in requests),
                         env=env, text=True, capture_output=True, timeout=180)
    expected = f'routing={routing} checkpoint={checkpoint} selective={selective}'
    require(run.returncode == 0 and expected in run.stderr, f'Expected {expected}: {run.stderr}')
    answers, text = [], ''
    for line in run.stdout.splitlines():
        event = json.loads(line)
        if event['type'] == 'delta':
            text += event['content']
            continue
        require(event['type'] == 'done' and event['message']['content'] == text, f'Bad stream: {event}')
        answers.append(event)
        text = ''
    require(len(answers) == 3 and not text, 'Incomplete or extra worker responses')
    seed, edit, fresh = answers
    require(seed['cached_tokens'] == fresh['cached_tokens'] == 0, 'Unexpected reuse on a fresh request')
    hit = edit['cached_tokens']
    require((64 <= hit < edit['prompt_tokens']) if checkpoint == 'on' else hit == 0, f'{expected}: hit {hit}')
    if routing == 'fixed16':
        require(dict(edit, cached_tokens=0) == fresh, 'Edited fixed16 answer differs from fresh decoding')
    print(expected, 'cached tokens:', hit, flush=True)
    return answers


def check(command):
    default = exercise(command, [], 'fixed16', 'on', 'off')
    explicit = exercise(command, ['--routing', 'fixed16', '--prefix-checkpoint', '--no-selective-prefill'],
                        'fixed16', 'on', 'off', stable='0')
    require(default == explicit, 'Default worker differs from explicit fixed16 with prefix checkpoints')
    uncached = exercise(command, ['--no-prefix-checkpoint'], 'fixed16', 'off', 'off', stable='1')
    require(uncached == [dict(row, cached_tokens=0) for row in default], 'Disabling checkpoints changed decoding')
    legacy = exercise(command, ['--routing', 'legacy', '--selective-prefill'], 'legacy', 'on', 'on', stable='1')
    inherited = exercise(command, ['--selective-prefill'], 'legacy', 'on', 'on', stable='0')
    require(legacy == inherited, 'Legacy environment switch and CLI rollback disagree')
    for flags in (['--routing', 'invalid'], ['--routing'], ['--routing', 'legacy', '--routing', 'fixed16'],
                  ['--prefix-checkpoint', '--no-prefix-checkpoint'], ['--no-selective-prefill', '--selective-prefill']):
        child = subprocess.run([*command, *flags], stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
        option = flags[0] if flags[0] == '--routing' else flags[-1]
        require(child.returncode != 0 and option.encode() in child.stderr, f'Expected rejection of {flags}')


if __name__ == '__main__':
    if len(sys.argv) != 8 or sys.argv[1] != '--':
        sys.exit('usage: check_defaults.py -- WORKER PACK SPLIT DRAFT Q4DRAFT TOKENIZER')
    check(sys.argv[2:])
