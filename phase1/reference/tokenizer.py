"""Qwen4 tiktoken tokenizer and the chat-encoding subset the golden prompts need.

`Qwen4Tokenizer` mirrors the pinned `tokenization_qwen4.py` protocol (tiktoken ranks from `tiktoken.model`, 276 special/
reserved slots starting right after the base ranks, named from `tokenizer_config.json` added_tokens_decoder).
`render_chat` mirrors the segment rules of the pinned `encoding_qwen4.py`: scaffold segments recognise control tokens,
data segments never do, and every token carries a `trainable` flag (assistant body + closing `<|im_end|>`).
Only the features the prompt set uses are implemented; anything else raises instead of silently diverging.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import tiktoken
from tiktoken.load import load_tiktoken_bpe

PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
NUM_RESERVED_SPECIAL = 276
IM_START, IM_END = '<|im_start|>', '<|im_end|>'
TOOL_CALL_O, TOOL_CALL_C = '<tool_call>', '</tool_call>'
THINK_O, THINK_C = '<think>', '</think>'


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


class Qwen4Tokenizer:
    def __init__(self, source: str | Path):
        source = Path(source)
        self.vocab_file = source / 'tiktoken.model'
        self.vocab_sha256 = sha256_file(self.vocab_file)
        cfg = json.loads((source / 'tokenizer_config.json').read_text())
        known = {int(k): (v['content'] if isinstance(v, dict) else str(v))
                 for k, v in cfg.get('added_tokens_decoder', {}).items()}
        ranks = load_tiktoken_bpe(str(self.vocab_file))
        self.num_base_tokens = len(ranks)
        specials = {known.get(i, f'<|reserved_token_{i}|>'): i
                    for i in range(self.num_base_tokens, self.num_base_tokens + NUM_RESERVED_SPECIAL)}
        self.special_tokens = specials
        self.vocab_size = self.num_base_tokens + NUM_RESERVED_SPECIAL
        self.model = tiktoken.Encoding(name='tiktoken.model', pat_str=PAT_STR, mergeable_ranks=ranks,
                                       special_tokens=specials)

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f'text must be str, got {type(text).__name__}')
        if allow_special:
            return self.model.encode(text, allowed_special='all')
        return self.model.encode(text, disallowed_special=())

    def decode(self, ids) -> str:
        return self.model.decode(list(ids))


# ---- chat encoding ------------------------------------------------------------------------------------------------
def _as_text(v) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def _tool_call_body(tc: dict) -> str:
    fn = tc['function']
    args = fn.get('arguments') or {}
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict):
        raise TypeError('tool arguments must be a dict or JSON object string')
    body = ['<function=', fn['name'], '>\n']
    for k, v in args.items():
        body.extend(('<parameter=', _as_text(k), '>\n', _as_text(v), '\n</parameter>\n'))
    body.append('</function>\n')
    return ''.join(body)


_TOOLS_PROSE = ('# Tools\n\nYou may call one or more functions to assist with the user query.\n\n'
                'You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n')
_TOOLS_PROSE2 = '</tools>\n\nIf you choose to call a function, use exactly this format:\n'
_TOOLS_EXAMPLE = ('<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n'
                  '</function>\n')


def render_segments(messages: list[dict], tools: list[dict] | None = None, reasoning_effort: str = 'high'):
    """messages -> [(text, allow_special, trainable)] following encoding_qwen4.Qwen4ChatEncoder (no generation prompt)."""
    if reasoning_effort not in ('high', 'low', 'xhigh'):
        raise ValueError('only reasoning_effort high/low/xhigh implemented')
    for m in messages:
        if m['role'] not in ('system', 'user', 'assistant', 'tool'):
            raise ValueError(f"unsupported role {m['role']!r}")
        extra = set(m) - {'role', 'content', 'reasoning_content', 'tool_calls'}
        if extra:
            raise ValueError(f'unsupported message fields {sorted(extra)} (tool-call ids etc. are not implemented)')
    msgs = [dict(m) for m in messages]
    msgs.insert(0, {'role': 'system', 'content': f'Reasoning effort is set to {reasoning_effort}.'})
    tools_norm = [t if t.get('type') == 'function' else {'type': 'function', 'function': t} for t in (tools or [])]

    segs: list[tuple[str, bool, bool]] = []

    def sp(text, trainable=False):
        if text:
            segs.append((text, True, trainable))

    def dt(text, trainable=False):
        if text:
            segs.append((text, False, trainable))

    for i, m in enumerate(msgs):
        role = m['role']
        if role == 'system':
            sp(f'{IM_START}system\n')
            content = m.get('content') or ''
            dt(content)
            if tools_norm and i == 0:
                if content:
                    sp('\n\n')
                sp(_TOOLS_PROSE)
                for t in tools_norm:
                    dt(json.dumps(t, ensure_ascii=False))
                    sp('\n')
                sp(_TOOLS_PROSE2)
                sp(f'{TOOL_CALL_O}\n')
                dt(_TOOLS_EXAMPLE)
                sp(TOOL_CALL_C)
            sp(f'{IM_END}\n')
        elif role == 'user':
            sp(f'{IM_START}user\n')
            dt(_as_text(m.get('content') or ''))
            sp(f'{IM_END}\n')
        elif role == 'tool':
            sp(f'{IM_START}tool\n')
            dt(_as_text(m.get('content') or ''))
            sp(f'\n{IM_END}\n')
        else:
            sp(f'{IM_START}assistant\n')
            content = m.get('content')
            content = '' if content is None else _as_text(content)
            reasoning = (m.get('reasoning_content') or '').strip()
            sp(THINK_O)
            dt(reasoning, trainable=True)
            sp(THINK_C, trainable=True)
            dt(content.strip(), trainable=True)
            for tc in m.get('tool_calls') or []:
                sp(f'{TOOL_CALL_O}\n', True)
                dt(_tool_call_body(tc), True)
                sp(TOOL_CALL_C, True)
            sp(IM_END, True)
            sp('\n')
    return segs


def render_chat(tok: Qwen4Tokenizer, messages, tools=None, reasoning_effort: str = 'high'):
    ids: list[int] = []
    trainable: list[bool] = []
    for text, allow_special, train in render_segments(messages, tools, reasoning_effort):
        piece = tok.tokenize_segment(text, allow_special=allow_special)
        ids.extend(piece)
        trainable.extend([train] * len(piece))
    return ids, trainable


def eval_positions(trainable: list[bool]) -> list[int]:
    """Positions t whose logits predict a trainable token t+1."""
    return [t for t in range(len(trainable) - 1) if trainable[t + 1]]
