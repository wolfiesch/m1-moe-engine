"""Absolute-quality reference: the shipped UD-Q4_K_XL GGUF against the BF16 golden, full vocabulary, teacher-forced.

    tokens   vocabulary equivalence between the GGUF (as libllama exposes it) and the oracle tiktoken tokenizer, plus a
             diagnostic retokenisation of every locked prompt (`tokenizer-equivalence.json`)
    prereg   freeze the comparison basis, identity, coverage and tokenizer-ID rules BEFORE any logit row exists
             (immutable: refuses to overwrite; writes a `.sha256` sidecar)
    run      stream the locked token ids through `llama_logit_stream` (pinned llama.cpp, CPU, one ubatch per prompt) and
             reduce every fp32 logits row on arrival against the BF16 golden row: KL(golden || GGUF) in float64 and arg-max
             agreement. Rows are never stored except the first eval position of each prompt.
    report   receipt (json + md): absolute numbers, per prompt and per domain; INFORMATIONAL paired comparison with the
             routed-Q4 base pack and, optionally, a candidate pack. No pass/fail line exists for the GGUF.

The relative candidate-vs-base gate stays in `phase2/bitplane/quality_gate.py`; nothing here feeds or changes it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

FORMAT = 'udq4-kl-prereg-v1'
VARIANT = 'udq4'
REPEAT_SUFFIX = '#repeat'
MAGIC_ROW, MAGIC_DONE = 0x31574F52, 0x454E4F44
HDR = struct.Struct('<IIII')
CHAIN_SEED = b'udq4-chain-v1'
ROWS_FORMAT = 'udq4-llama-logit-rows-fp32-v1'
REPO = Path(__file__).resolve().parents[2]
DEFAULT_PREREG = REPO / 'phase2/results/udq4-kl-prereg.json'
BASE_FINAL = REPO / 'phase2/results/quality-gate/base-q4-final.npz'
LOCK = REPO / 'phase1/reference/prompts_v1.lock.json'
QUALITY_PREREG = REPO / 'phase2/results/quality-prereg.json'
SHARD_NAMES = ('Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf', 'Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf')
PINNED_SHARD_SHA256 = {   # phase0 baseline shard receipts (`phase0/results/m4-baseline/raw/pc_sha256.txt`)
    SHARD_NAMES[0]: 'df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6',
    SHARD_NAMES[1]: '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4'}
LLAMA_REV = 'aa16847d7c49c1094d076dc8e1cdd2413b485a98'
N_VOCAB = 248320
N_BOOT, BOOT_SEED = 10000, 0
DETERMINISM_PROMPT = 'chat_status'

BASIS = {
    'reference': 'BF16 golden logits (`golden/final.safetensors`, `{prompt}/logits`, bf16 -> fp32) at the locked eval positions '
                 'of the 20 locked prompts (2442 positions)',
    'candidate': 'UD-Q4_K_XL GGUF (2 shards, sha256 pinned) run by the pinned llama.cpp CPU backend through the libllama '
                 'C API: the locked token ids of one prompt are decoded as ONE batch (single ubatch, positions 0..T-1, '
                 'sequence 0, memory cleared per prompt, no retokenisation, no sampling); logits are requested only at the '
                 'locked eval positions; fp32 rows are taken as returned. KV cache type and flash-attention mode are the '
                 'libllama defaults (recorded in the run meta)',
    'position_semantics': 'row at eval position p is the next-token distribution after tokens 0..p (same rows the golden '
                          'records); teacher-forced on the locked ids',
    'metric': 'forward KL(P_golden || Q_gguf) in nats = sum_v P(v) (log P(v) - log Q(v)); both log-softmaxes in float64 over '
              'the FULL vocabulary row (no top-k truncation, no token masking, no renormalisation); top-1 = argmax of the '
              'GGUF row equals argmax of the golden row (torch argmax of the float64 log-probabilities, as the base-pack '
              'arrays use); aggregation = phase1.reference.metrics.aggregate / agreement (macro over prompts primary, '
              'pooled, domains, p50/p90/p99/max)',
    'vocab_dimension': f'both sides must have exactly {N_VOCAB} logits per row (libllama n_vocab and the golden width); '
                       'a different width is an incompatibility, not something to crop or pad',
}
TOKENIZER_RULES = {
    'ids': 'the locked prompt token ids (tokenizer sha256 0962a705...) are injected directly; the GGUF tokenizer never '
           'tokenises a scored prompt',
    'table_precondition': 'every id 0..n_vocab-1 is compared and must denote the same thing on both sides. Base ids 0..248043: '
                          'byte string (GGUF byte-level BPE text decoded through the GPT-2 byte map vs tiktoken.model rank bytes). '
                          'Named specials 248044..248076 (tokenizer_config.json added_tokens_decoder): literal token text. Remaining '
                          'ids (248077..n_vocab-1): padding slots; the oracle has no token there and the GGUF must label each '
                          '`[PAD<id>]` (llama.cpp HF-converter padding, attr UNUSED). Every locked prompt id must be below the first '
                          'padding slot. Any other difference makes the result `incompatible`: no KL is reported',
    'padding_columns': 'padding slots are logit columns present on both sides; they stay in the full-vocabulary softmax unmasked '
                       '(masking them would change the metric away from the stated full-vocab KL) and the probability mass each side '
                       'puts on them is reported per position as a diagnostic, never as a score input',
    'retokenisation': 'diagnostic only: every locked prompt is decoded to text with the oracle tokenizer and re-tokenised by '
                      'libllama (parse_special=true, add_special=false); disagreement is reported with positions and does '
                      'not change scoring, because the locked ids are what is scored',
}
MODEL_IDENTITY_RULES = {
    'file_identity': 'both GGUF shards must hash to the phase0-pinned sha256 digests (no download, no re-quantisation)',
    'structure': 'the shard-0 header (architecture, 41 blocks = 40 + 1 MTP, 256 experts / 8 used, hidden 2048, hyper-connections, '
                 'indexer, SSM, RoPE and PLE fields, vocab 248320, untied Q6_K head) must equal the pinned HF config.json whose sha256 '
                 'equals the golden manifest source config (checked by gguf_identity.py; every mapped field listed in its receipt)',
    'forward_scope': 'the scored path is the 40 main blocks plus head; the nextn/MTP block is loaded but not part of the logits',
    'weight_provenance': 'not recoverable from a GGUF: the file records the Unsloth quantiser and imatrix, not the HF snapshot read. '
                         'The result is therefore reported as "UD-Q4_K_XL GGUF vs the pinned BF16 golden" and any residual is '
                         'quantisation plus any upstream weight difference; it is never attributed to quantisation alone',
    'if_unequal': 'a header or digest mismatch makes the prereg status `incompatible`: no scoring, evidence reported instead',
}
COVERAGE_RULES = {
    'required': 'all 20 prompts and all 2442 eval positions present, in order, each row n_vocab wide and finite',
    'otherwise': 'status `partial` or `failed`: per-position numbers that exist are kept, no headline (macro) figure is '
                 'computed, nothing is imputed or dropped',
}
DETERMINISM = {
    'check': f'prompt `{DETERMINISM_PROMPT}` is decoded a second time at the end of the same process; its rows are compared '
             'to the first pass by sha256',
    'rule': 'identical rows: bitwise deterministic. Otherwise the max |delta logit| and the KL between the two passes are '
            'reported as the measurement noise of this setup; the score is the first pass either way',
}
REPORTING = {
    'gating': 'NONE. The UD-Q4_K_XL numbers are an absolute reference for the pack frontier and carry no pass/fail line. '
              'The candidate-vs-base pack gate is `quality_gate.py` and is evaluated independently.',
    'informational': 'paired comparison pack - UD per prompt and per position, macro delta with prompt bootstrap '
                     f'({N_BOOT} resamples, seed {BOOT_SEED}); positive delta = the pack is farther from BF16 than the GGUF',
    'not_controlled': 'the GGUF forward (llama.cpp: quantised activations in dot products, f16 KV cache, its own kernels, '
                      'imatrix-calibrated mixed quant plan) and the pack forward (fp32 torch on dequantised weights) differ '
                      'in many ways beyond weight bits; the comparison is a reference point, not an attribution',
}


# ---- generic helpers --------------------------------------------------------------------------------------------------
def sha_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canon_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_json(path: Path, obj) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(obj, indent=1, sort_keys=True) + '\n').encode()
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def utc_now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


# ---- tokenizer equivalence --------------------------------------------------------------------------------------------
def gpt2_unicode_to_byte() -> dict[str, int]:
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def parse_vocab_dump(path: Path) -> tuple[int, dict[int, tuple[bytes, int]]]:
    """`--mode vocab` output -> (n_vocab, {id: (token text bytes as libllama stores it, attr)})."""
    lines = Path(path).read_text().splitlines()
    head = lines[0].split()
    if head[0] != 'n_vocab':
        raise ValueError(f'{path}: not a vocab dump')
    out = {}
    for ln in lines[1:]:
        i, hx, attr = ln.split(' ')
        out[int(i)] = (bytes.fromhex(hx), int(attr))
    return int(head[1]), out


def padding_label(i: int) -> str:
    """Label llama.cpp's HF converter gives a logit slot the source tokenizer has no token for (attr UNUSED)."""
    return f'[PAD{i}]'


def vocab_equivalence(n_vocab: int, llama: dict[int, tuple[bytes, int]], ranks: dict[bytes, int], added: dict[int, str]) -> dict:
    """Compare libllama's token table with the oracle tokenizer's, id by id.

    Three id classes: base BPE ranks (bytes must be equal), named specials from `added_tokens_decoder` (text must be equal)
    and unassigned padding slots (the oracle has no token; the GGUF must say `[PAD<id>]`, i.e. also no token). A padding
    slot is a logit column that exists on both sides, carries no token and is never a locked prompt id."""
    by_rank = {r: b for b, r in ranks.items()}
    n_base, n_named = len(ranks), len(added)
    n_assigned = n_base + n_named
    u2b = gpt2_unicode_to_byte()
    problems, base_ok, named_ok, pad_ok = [], 0, 0, 0
    exp_lines, got_lines, pad_attrs = [], [], {}
    if sorted(by_rank) != list(range(n_base)):
        problems.append({'id': None, 'kind': 'tiktoken ranks are not contiguous from 0'})
    if sorted(added) != list(range(n_base, n_assigned)):
        problems.append({'id': None, 'kind': 'added tokens are not contiguous after the base ranks'})
    if n_assigned > n_vocab:
        problems.append({'id': None, 'kind': f'oracle assigns {n_assigned} ids, GGUF n_vocab is {n_vocab}'})
    for i in range(n_vocab):
        text, attr = llama.get(i, (None, None))
        if text is None:
            problems.append({'id': i, 'kind': 'missing in libllama table'})
            continue
        if i < n_base:
            exp = by_rank.get(i)
            try:
                got = bytes(u2b[c] for c in text.decode('utf-8'))
            except (KeyError, UnicodeDecodeError):
                got = None
            exp_lines.append(f'{i}\tbase\t{exp.hex() if exp is not None else "?"}')
            got_lines.append(f'{i}\tbase\t{got.hex() if got is not None else "!" + text.hex()}')
            if got == exp and exp is not None:
                base_ok += 1
            else:
                problems.append({'id': i, 'kind': 'base token bytes differ', 'expected_hex': None if exp is None else exp.hex(), 'llama_text_hex': text.hex()})
        elif i < n_assigned:
            exp = added.get(i, '?').encode()
            exp_lines.append(f'{i}\tnamed\t{exp.hex()}')
            got_lines.append(f'{i}\tnamed\t{text.hex()}')
            if text == exp:
                named_ok += 1
            else:
                problems.append({'id': i, 'kind': 'named special text differs', 'expected': exp.decode(), 'llama_text': text.decode('utf-8', 'replace')})
        else:
            exp = padding_label(i).encode()
            exp_lines.append(f'{i}\tpadding\t{exp.hex()}')
            got_lines.append(f'{i}\tpadding\t{text.hex()}')
            pad_attrs[attr] = pad_attrs.get(attr, 0) + 1
            if text == exp:
                pad_ok += 1
            else:
                problems.append({'id': i, 'kind': 'padding slot carries a different label', 'expected': exp.decode(), 'llama_text': text.decode('utf-8', 'replace')})
    return {'n_vocab': n_vocab, 'n_base_ids': n_base, 'n_named_special_ids': n_named, 'n_assigned_ids': n_assigned,
            'n_padding_slots': n_vocab - n_assigned, 'base_equal': base_ok, 'named_special_equal': named_ok, 'padding_labelled_equal': pad_ok,
            'padding_attr_counts': {str(k): v for k, v in sorted(pad_attrs.items())},
            'n_mismatch': len(problems), 'mismatches_first_20': problems[:20],
            'expected_table_sha256': hashlib.sha256('\n'.join(exp_lines).encode()).hexdigest(),
            'llama_table_sha256': hashlib.sha256('\n'.join(got_lines).encode()).hexdigest(),
            'equal': not problems}


def cmd_tokens(args) -> int:
    from tiktoken.load import load_tiktoken_bpe
    from phase1.reference.tokenizer import Qwen4Tokenizer
    tokdir = Path(args.tokenizer_dir)
    n_vocab, llama = parse_vocab_dump(args.vocab_dump)
    ranks = load_tiktoken_bpe(str(tokdir / 'tiktoken.model'))
    cfg = load_json(tokdir / 'tokenizer_config.json')
    added = {int(k): (v['content'] if isinstance(v, dict) else str(v)) for k, v in cfg.get('added_tokens_decoder', {}).items()}
    table = vocab_equivalence(n_vocab, llama, ranks, added)
    ids_used = sorted({i for p in load_json(Path(args.golden) / 'prompts.json')['prompts'] for i in p['ids']})
    table['locked_ids'] = {'distinct': len(ids_used), 'max': ids_used[-1], 'all_below_first_padding_slot': ids_used[-1] < table['n_assigned_ids'],
                           'special_ids_used': [i for i in ids_used if i >= table['n_base_ids']]}
    table['equal'] = table['equal'] and table['locked_ids']['all_below_first_padding_slot']
    tok = Qwen4Tokenizer(tokdir)
    prompts = load_json(Path(args.golden) / 'prompts.json')
    lines, texts = [], {}
    for p in prompts['prompts']:
        text = tok.decode(p['ids'])
        texts[p['name']] = text
        lines.append(f'{p["name"]} {text.encode().hex()}')
    tfile = Path(args.out).with_suffix('.texts')
    tfile.write_text('\n'.join(lines) + '\n')
    proc = subprocess.run([args.binary, '--mode', 'tokenize', '--model', args.model, '--texts', str(tfile)], capture_output=True, text=True,
                          env={**os.environ, 'LD_LIBRARY_PATH': args.lib_dir})
    tfile.unlink()
    if proc.returncode != 0:
        raise RuntimeError(f'tokenize mode failed: {proc.stderr[-400:]}')
    got = {ln.split(' ')[0]: [int(x) for x in ln.split(' ')[1:]] for ln in proc.stdout.splitlines() if ln}
    retok = []
    for p in prompts['prompts']:
        a, b = p['ids'], got.get(p['name'], [])
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))
        retok.append({'prompt': p['name'], 'n_locked': len(a), 'n_llama': len(b), 'identical': a == b, 'first_divergence': first,
                      'locked_ids_sha256': hashlib.sha256(json.dumps(a).encode()).hexdigest()})
    doc = {'format': 'udq4-tokenizer-equivalence-v1', 'created_utc': utc_now(), 'vocab_dump_sha256': sha_file(args.vocab_dump),
           'tiktoken_model_sha256': sha_file(tokdir / 'tiktoken.model'), 'tokenizer_config_sha256': sha_file(tokdir / 'tokenizer_config.json'),
           'prompts_sha256': sha_file(Path(args.golden) / 'prompts.json'), 'table': table,
           'retokenisation_diagnostic': {'identical_prompts': sum(r['identical'] for r in retok), 'of': len(retok), 'per_prompt': retok}}
    write_json(args.out, doc)
    print(f'tokenizer-equivalence: table equal={table["equal"]} mismatches={table["n_mismatch"]}; '
          f'retokenisation identical {doc["retokenisation_diagnostic"]["identical_prompts"]}/{len(retok)}')
    return 0 if table['equal'] else 1


# ---- streaming reduction ----------------------------------------------------------------------------------------------
def write_prompts_file(prompts: list[dict], path: Path) -> str:
    """Prompt file for `llama_logit_stream`, run order = lock order, plus the determinism repeat as the last entry."""
    entries = [(p['name'], p) for p in prompts]
    rep = next(p for p in prompts if p['name'] == DETERMINISM_PROMPT)
    entries.append((DETERMINISM_PROMPT + REPEAT_SUFFIX, rep))
    out = ['M1PROMPTS 1', str(len(entries))]
    for name, p in entries:
        out += [f'{name} {len(p["ids"])} {len(p["eval_positions"])}', ' '.join(map(str, p['ids'])), ' '.join(map(str, p['eval_positions']))]
    Path(path).write_text('\n'.join(out) + '\n')
    return sha_file(path)


def read_exact(stream, n: int, what: str) -> bytes:
    buf = stream.read(n)
    if len(buf) != n:
        raise EOFError(f'stream ended inside {what} ({len(buf)} of {n} bytes)')
    return buf


def read_records(stream, n_vocab: int):
    """Yield (prompt index, position, raw fp32 row bytes, 16-byte header) until the DONE record; verify the row count."""
    row_bytes = n_vocab * 4
    n = 0
    while True:
        head = stream.read(8)
        if len(head) < 8:
            raise EOFError('stream ended before the DONE record')
        magic, second = struct.unpack('<II', head)
        if magic == MAGIC_DONE:
            if second != n:
                raise ValueError(f'DONE says {second} rows, {n} were read')
            return
        if magic != MAGIC_ROW:
            raise ValueError(f'bad record header {head.hex()}')
        hdr = head + read_exact(stream, 8, 'a row header')
        _, pi, pos, nv = HDR.unpack(hdr)
        if nv != n_vocab:
            raise ValueError(f'row width {nv} != {n_vocab}')
        raw = read_exact(stream, row_bytes, 'a row')
        n += 1
        yield pi, pos, raw, hdr


class Reducer:
    """Reduces rows one at a time. `golden(name)` returns that prompt's bf16 logits [n_eval, vocab] (torch)."""

    def __init__(self, entries: list[dict], golden, n_vocab: int = N_VOCAB, n_assigned: int | None = None):
        self.entries, self.golden, self.n_vocab = entries, golden, n_vocab
        self.n_assigned = n_vocab if n_assigned is None else n_assigned   # ids >= n_assigned are padding slots
        self.cache: tuple[int, object] | None = None
        self.chain = hashlib.sha256(CHAIN_SEED)
        self.rows: dict[int, dict] = {}      # entry index -> per-position lists
        self.kept: dict[str, np.ndarray] = {}  # first-position fp32 row per prompt (main pass)
        self.repeat_ref: dict[int, np.ndarray] = {}
        self.repeat_cmp: list[dict] = []
        self.count = 0

    def _glog(self, pi: int):
        if self.cache is None or self.cache[0] != pi:
            self.cache = (pi, self.golden(self.entries[pi]['name'].split(REPEAT_SUFFIX)[0]))
        return self.cache[1]

    def feed(self, pi: int, pos: int, raw: bytes, hdr: bytes):
        import torch
        from phase1.reference.metrics import kl_from_logp, log_softmax64
        e = self.entries[pi]
        r = self.rows.setdefault(pi, {k: [] for k in ('position', 'row_sha256', 'finite', 'kl', 'top1', 'cand_argmax', 'golden_argmax',
                                                      'golden_argmax_rank_in_candidate', 'cand_logsumexp', 'cand_max_logit',
                                                      'pad_mass_golden', 'pad_mass_candidate')})
        k = len(r['position'])
        if k >= len(e['eval_positions']) or e['eval_positions'][k] != pos:
            raise ValueError(f'{e["name"]}: unexpected row for position {pos} (expected {e["eval_positions"][k:k + 1]})')
        row = np.frombuffer(raw, dtype='<f4')
        sha = hashlib.sha256(raw).hexdigest()
        finite = bool(np.isfinite(row).all())
        g = self._glog(pi)
        if g.shape != (len(e['eval_positions']), self.n_vocab):
            raise ValueError(f'{e["name"]}: golden logits {tuple(g.shape)} != ({len(e["eval_positions"])}, {self.n_vocab})')
        lp_g = log_softmax64(g[k].float())
        t = torch.from_numpy(row.astype(np.float32, copy=True))
        lp_c = log_softmax64(t)
        kl = float(kl_from_logp(lp_g, lp_c)) if finite else float('nan')
        top_c, top_g = int(lp_c.argmax()), int(lp_g.argmax())
        r['position'].append(pos)
        r['row_sha256'].append(sha)
        r['finite'].append(finite)
        r['kl'].append(kl)
        r['top1'].append(bool(top_c == top_g))
        r['pad_mass_golden'].append(float(lp_g[self.n_assigned:].exp().sum()))
        r['pad_mass_candidate'].append(float(lp_c[self.n_assigned:].exp().sum()) if finite else float('nan'))
        r['cand_argmax'].append(top_c)
        r['golden_argmax'].append(top_g)
        r['golden_argmax_rank_in_candidate'].append(int((t > t[top_g]).sum()) + 1 if finite else -1)
        r['cand_logsumexp'].append(float(torch.logsumexp(t.double(), -1)) if finite else float('nan'))
        r['cand_max_logit'].append(float(t.max()) if finite else float('nan'))
        self.chain.update(hdr + bytes.fromhex(sha) + struct.pack('<d', kl))
        self.count += 1
        if e['name'] == DETERMINISM_PROMPT:
            self.repeat_ref[k] = row.copy()
        if e['name'].endswith(REPEAT_SUFFIX):
            ref = self.repeat_ref[k]
            diff = np.abs(row.astype(np.float64) - ref.astype(np.float64))
            self.repeat_cmp.append({'position': pos, 'identical': bool(np.array_equal(row.view(np.uint32), ref.view(np.uint32))),
                                    'max_abs_delta_logit': float(diff.max()),
                                    'kl_pass1_vs_pass2': float(kl_from_logp(log_softmax64(torch.from_numpy(ref.copy())), lp_c))})
        if k == 0 and not e['name'].endswith(REPEAT_SUFFIX):
            self.kept[e['name']] = row.copy()

    def coverage(self, lock: list[dict]) -> dict:
        main = {e['name']: i for i, e in enumerate(self.entries) if not e['name'].endswith(REPEAT_SUFFIX)}
        missing, nonfinite, wrong_n = [], 0, []
        positions = 0
        for p in lock:
            i = main.get(p['name'])
            r = self.rows.get(i) if i is not None else None
            n = len(r['position']) if r else 0
            if n != p['n_eval_positions']:
                wrong_n.append({'prompt': p['name'], 'rows': n, 'expected': p['n_eval_positions']})
            if r:
                nonfinite += sum(not f for f in r['finite'])
                positions += n
            else:
                missing.append(p['name'])
        ok = not missing and not wrong_n and not nonfinite
        return {'prompts_expected': len(lock), 'prompts_with_rows': len(lock) - len(missing), 'positions_expected':
                sum(p['n_eval_positions'] for p in lock), 'positions_with_rows': positions, 'non_finite_rows': nonfinite,
                'prompt_row_count_mismatches': wrong_n, 'complete': ok}

    def determinism(self) -> dict:
        c = self.repeat_cmp
        return {'prompt': DETERMINISM_PROMPT, 'positions': len(c), 'bitwise_identical': bool(c) and all(x['identical'] for x in c),
                'max_abs_delta_logit': max((x['max_abs_delta_logit'] for x in c), default=None),
                'max_kl_pass1_vs_pass2': max((x['kl_pass1_vs_pass2'] for x in c), default=None)}


def write_logit_rows(out: Path, rows: dict[str, np.ndarray], prompts: list[dict], binary_sha: str) -> dict:
    d = Path(out) / 'ud_logit_rows'
    d.mkdir(parents=True, exist_ok=True)
    entries, off = [], 0
    with open(d / 'payload.bin.tmp', 'wb') as f:
        for p in prompts:
            row = rows[p['name']].astype('<f4', copy=False)
            raw = row.tobytes()
            f.write(raw)
            entries.append({'name': p['name'], 'eval_position': p['eval_positions'][0], 'prefix_token_count': p['eval_positions'][0] + 1,
                            'vocab': int(row.size), 'dtype': 'FP32', 'offset': off, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(),
                            'argmax': int(row.argmax()), 'max_logit': float(row.max())})
            off += len(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(d / 'payload.bin.tmp', d / 'payload.bin')
    idx = {'format': ROWS_FORMAT, 'variant': 'UD-Q4_K_XL GGUF, llama.cpp CPU, single-ubatch teacher-forced', 'tool_binary_sha256': binary_sha,
           'selection': 'first recorded logit position per prompt, every vocabulary entry; same positions as the BF16 oracle index',
           'payload_sha256': sha_file(d / 'payload.bin'), 'cases': entries}
    write_json(d / 'index.json', idx)
    return {'dir': 'ud_logit_rows', 'payload_sha256': idx['payload_sha256'], 'rows': len(entries)}


def independent_check(rows: dict[str, np.ndarray], golden, reducer_rows: dict[int, dict], entries: list[dict]) -> dict:
    """Numpy float64 re-derivation of the first-position KL of each prompt, against the streaming (torch) number."""
    from phase2.bitplane.quality_gate import row_kl
    worst = 0.0
    for i, e in enumerate(entries):
        if e['name'] not in rows or e['name'].endswith(REPEAT_SUFFIX):
            continue
        g = golden(e['name'])[0]
        gref = np.asarray(g.float().numpy(), dtype=np.float32)
        kl = row_kl(gref, rows[e['name']])
        worst = max(worst, abs(kl - reducer_rows[i]['kl'][0]))
    return {'rows': len(rows), 'max_abs_diff_numpy_vs_torch_kl': worst, 'method': 'numpy float64 row_kl (quality_gate) vs torch float64 stream'}


# ---- prereg -----------------------------------------------------------------------------------------------------------
def library_hashes(lib_dir: Path) -> dict:
    out = {}
    for p in sorted(Path(lib_dir).glob('lib*.so*')):
        if p.is_file() and not p.is_symlink():
            out[p.name] = sha_file(p)
    return out


def build_prereg(args) -> dict:
    gdir = Path(args.golden)
    equiv = load_json(args.tokenizer_equivalence)
    shas = {}
    for ln in Path(args.gguf_sha256).read_text().splitlines():
        h, n = ln.split()
        shas[n] = h
    shard_dir = Path(args.model_dir)
    shards = [{'name': n, 'bytes': (shard_dir / n).stat().st_size, 'sha256': shas[n], 'pinned_sha256_phase0': PINNED_SHARD_SHA256[n],
               'matches_pinned': shas[n] == PINNED_SHARD_SHA256[n]} for n in SHARD_NAMES]
    lock = load_json(LOCK)
    ident = load_json(args.gguf_identity)
    golden_cfg_sha = load_json(gdir / 'golden' / 'manifest.json')['source']['files']['config.json']['sha256']
    doc = {
        'format': FORMAT, 'created_utc': utc_now(),
        'statement': 'Frozen before any UD-Q4_K_XL logit row was reduced. Absolute reference only: it has no pass/fail line and does '
                     'not touch the relative candidate-vs-base gate in quality-prereg.json.',
        'subject': {'model': 'Qwen4-35B-A3B UD-Q4_K_XL GGUF (Unsloth, imatrix)', 'architecture': 'qwen4exp', 'shards': shards,
                    'identity_rule': 'both shard sha256 equal the phase0-pinned digests; no download, no re-quantisation'},
        'runtime': {'llama_cpp_revision': LLAMA_REV, 'llama_cpp_tree_clean': True, 'cli_version': args.cli_version,
                    'libraries_sha256': library_hashes(args.lib_dir), 'backend': 'CPU only (n_gpu_layers=0), mmap load',
                    'tool_source_sha256': sha_file(REPO / 'phase2/quality/llama_logit_stream.cpp'), 'tool_binary_sha256': sha_file(args.binary),
                    'compile': args.compile_cmd,
                    'invocation': {'threads': args.threads, 'n_batch': args.n_batch, 'n_ctx': args.n_batch, 'n_ubatch': args.n_batch,
                                   'n_seq_max': 1, 'n_outputs_max': 'largest per-prompt eval count', 'per_prompt': 'one decode call, one ubatch'}},
        'reference': {'golden_manifest_sha256': sha_file(gdir / 'golden' / 'manifest.json'),
                      'golden_final_sha256': sha_file(gdir / 'golden' / 'final.safetensors'),
                      'prompts_sha256': sha_file(gdir / 'prompts.json'), 'prompt_lock_sha256': sha_file(LOCK),
                      'prompts': len(lock['prompts']), 'positions': sum(p['n_eval_positions'] for p in lock['prompts'])},
        'identity_receipt': {'sha256': sha_file(args.gguf_identity), 'all_equal': ident['all_equal'], 'fields_compared': len(ident['fields']),
                             'hf_config_sha256': ident['hf_config_sha256'], 'golden_source_config_sha256': golden_cfg_sha,
                             'hf_config_matches_golden_source': ident['hf_config_sha256'] == golden_cfg_sha, 'architecture': ident['architecture']},
        'basis': BASIS, 'tokenizer_ids': TOKENIZER_RULES, 'model_identity': MODEL_IDENTITY_RULES, 'coverage': COVERAGE_RULES,
        'determinism': DETERMINISM, 'reporting': REPORTING,
        'tokenizer_equivalence_receipt': {'sha256': sha_file(args.tokenizer_equivalence), 'table_equal': equiv['table']['equal'],
                                          'table_mismatches': equiv['table']['n_mismatch'],
                                          'llama_table_sha256': equiv['table']['llama_table_sha256'],
                                          'expected_table_sha256': equiv['table']['expected_table_sha256'],
                                          'assigned_ids': equiv['table']['n_assigned_ids'], 'padding_slots': equiv['table']['n_padding_slots'],
                                          'locked_ids_max': equiv['table']['locked_ids']['max'],
                                          'retokenisation_identical': equiv['retokenisation_diagnostic']['identical_prompts']},
        'base_pack_reference': {'final_npz_sha256': sha_file(BASE_FINAL), 'quality_prereg_sha256': sha_file(QUALITY_PREREG),
                                'note': 'routed-Q4 base pack scores used only for the informational paired comparison'},
        'bootstrap': {'resamples': N_BOOT, 'seed': BOOT_SEED},
        'code': {'udq4_kl_py_sha256': sha_file(Path(__file__)), 'phase1_metrics_sha256': sha_file(REPO / 'phase1/reference/metrics.py'),
                 'quality_gate_sha256': sha_file(REPO / 'phase2/bitplane/quality_gate.py'),
                 'gguf_identity_py_sha256': sha_file(Path(__file__).with_name('gguf_identity.py'))},
        'status': 'frozen' if (equiv['table']['equal'] and all(s['matches_pinned'] for s in shards) and ident['all_equal']
                               and ident['hf_config_sha256'] == golden_cfg_sha) else 'incompatible',
    }
    return doc


def check_prereg(path: Path, expect_sha: str | None = None) -> dict:
    pre = load_json(path)
    if pre.get('format') != FORMAT:
        raise ValueError(f'{path}: not a {FORMAT} file')
    side = Path(str(path) + '.sha256')
    actual = sha_file(path)
    if side.exists() and side.read_text().split()[0] != actual:
        raise ValueError(f'{path} does not match its .sha256 sidecar')
    if expect_sha and expect_sha != actual:
        raise ValueError(f'prereg sha256 {actual} != expected {expect_sha}')
    return pre


def cmd_prereg(args) -> int:
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f'{out} exists; the prereg is immutable')
    doc = build_prereg(args)
    sha = write_json(out, doc)
    Path(str(out) + '.sha256').write_text(f'{sha}  {out.name}\n')
    print(f'prereg {out} status={doc["status"]} sha256={sha}')
    return 0 if doc['status'] == 'frozen' else 1


# ---- run --------------------------------------------------------------------------------------------------------------
def free_gib(path: Path) -> float:
    s = shutil.disk_usage(path)
    return s.free / 2 ** 30


def cmd_run(args) -> int:
    import torch
    from safetensors import safe_open
    pre = check_prereg(args.prereg, args.expect_prereg_sha256)
    if pre['status'] != 'frozen':
        raise ValueError('prereg status is not `frozen` (incompatible model or tokenizer table); nothing to score')
    gdir = Path(args.golden)
    ref = pre['reference']
    for key, p in (('golden_manifest_sha256', gdir / 'golden' / 'manifest.json'), ('golden_final_sha256', gdir / 'golden' / 'final.safetensors'),
                   ('prompts_sha256', gdir / 'prompts.json'), ('prompt_lock_sha256', LOCK)):
        if sha_file(p) != ref[key]:
            raise ValueError(f'{p} differs from the preregistered {key}')
    if sha_file(args.binary) != pre['runtime']['tool_binary_sha256']:
        raise ValueError('tool binary differs from the preregistered binary')
    me = {'udq4_kl_py_sha256': sha_file(Path(__file__)), 'phase1_metrics_sha256': sha_file(REPO / 'phase1/reference/metrics.py'),
          'quality_gate_sha256': sha_file(REPO / 'phase2/bitplane/quality_gate.py'),
          'gguf_identity_py_sha256': sha_file(Path(__file__).with_name('gguf_identity.py'))}
    if me != pre['code']:
        raise ValueError(f'reducer code differs from the preregistered code hashes: {me} vs {pre["code"]}')
    inv = pre['runtime']['invocation']
    if (args.threads, args.n_batch) != (inv['threads'], inv['n_batch']):
        raise ValueError('--threads/--n-batch differ from the preregistered invocation')
    for s in pre['subject']['shards']:
        if (Path(args.model_dir) / s['name']).stat().st_size != s['bytes']:
            raise ValueError(f'{s["name"]} size differs from the preregistered size')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'udq4-final.npz').exists():
        raise FileExistsError(f'{out}/udq4-final.npz exists; use a fresh --out')
    if free_gib(out) < args.min_free_gib:
        raise RuntimeError(f'only {free_gib(out):.1f} GiB free under {out}; need {args.min_free_gib}')

    lock = load_json(LOCK)['prompts']
    gp = {p['name']: p for p in load_json(gdir / 'prompts.json')['prompts']}
    prompts = [gp[p['name']] for p in lock]
    for p, lk in zip(prompts, lock):
        if len(p['ids']) != lk['n_tokens'] or len(p['eval_positions']) != lk['n_eval_positions']:
            raise ValueError(f'{p["name"]} differs from the prompt lock')
    entries = [{'name': p['name'], 'eval_positions': p['eval_positions']} for p in prompts] + \
              [{'name': DETERMINISM_PROMPT + REPEAT_SUFFIX, 'eval_positions': gp[DETERMINISM_PROMPT]['eval_positions']}]
    pfile = out / 'prompts.m1p'
    pfile_sha = write_prompts_file(prompts, pfile)
    gold = safe_open(str(gdir / 'golden' / 'final.safetensors'), 'pt')
    red = Reducer(entries, lambda n: gold.get_tensor(f'{n}/logits'), N_VOCAB, pre['tokenizer_equivalence_receipt']['assigned_ids'])

    cmd = [str(args.binary), '--mode', 'logits', '--model', str(Path(args.model_dir) / SHARD_NAMES[0]), '--prompts', str(pfile),
           '--threads', str(args.threads), '--n-batch', str(args.n_batch)]
    env = {**os.environ, 'LD_LIBRARY_PATH': str(args.lib_dir)}
    log = open(out / 'udq4-stream.stderr.log', 'wb')
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, env=env, bufsize=1 << 22)
    try:
        for pi, pos, raw, hdr in read_records(proc.stdout, N_VOCAB):
            red.feed(pi, pos, raw, hdr)
            if red.count % 100 == 0:
                print(f'rows {red.count}  elapsed {time.time() - t0:.0f}s', flush=True)
    finally:
        proc.stdout.close()
        rc = proc.wait()
        log.close()
    elapsed = time.time() - t0
    events = [json.loads(x) for x in (out / 'udq4-stream.stderr.log').read_text().splitlines() if x.startswith('{')]
    cov = red.coverage(lock)
    arrays, per_pos = {}, {}
    for p in lock:
        i = next(j for j, e in enumerate(entries) if e['name'] == p['name'])
        r = red.rows.get(i)
        if not r:
            continue
        arrays[f'kl_g/{VARIANT}/{p["name"]}'] = np.asarray(r['kl'], dtype=np.float64)
        arrays[f'top1_g/{VARIANT}/{p["name"]}'] = np.asarray(r['top1'], dtype=bool)
        per_pos[p['name']] = r
    if cov['complete']:
        tmp = out / 'udq4-final.npz.tmp.npz'
        np.savez(tmp, **arrays)
        os.replace(tmp, out / 'udq4-final.npz')
    else:
        np.savez(out / 'udq4-partial.npz', **arrays)
    write_json(out / 'udq4-positions.json', {'format': 'udq4-positions-v1', 'prompts': per_pos,
                                             'repeat_pass': {'prompt': DETERMINISM_PROMPT, 'rows': red.repeat_cmp}})
    rows_meta = write_logit_rows(out, red.kept, prompts, pre['runtime']['tool_binary_sha256']) if cov['complete'] else None
    check = independent_check(red.kept, lambda n: gold.get_tensor(f'{n}/logits'), red.rows, entries) if cov['complete'] else None
    meta = {'format': 'udq4-run-meta-v1', 'prereg_sha256': sha_file(args.prereg), 'created_utc': utc_now(), 'command': cmd,
            'returncode': rc, 'elapsed_s': elapsed, 'prompts_file_sha256': pfile_sha, 'rows_reduced': red.count,
            'chain_digest_sha256': red.chain.hexdigest(), 'coverage': cov, 'determinism': red.determinism(), 'first_position_rows': rows_meta,
            'independent_kl_check': check, 'stream_events': events, 'torch': torch.__version__, 'numpy': np.__version__, 'python': sys.version.split()[0],
            'code_sha256': me, 'positions_json_sha256': sha_file(out / 'udq4-positions.json'),
            'final_npz_sha256': sha_file(out / 'udq4-final.npz') if cov['complete'] else None}
    write_json(out / 'udq4-run-meta.json', meta)
    print(f'run done rc={rc} rows={red.count} complete={cov["complete"]} elapsed={elapsed:.0f}s chain={meta["chain_digest_sha256"]}')
    return 0 if rc == 0 and cov['complete'] else 1


# ---- report -----------------------------------------------------------------------------------------------------------
def load_pop(npz: Path, key_variant: str, lock: list[dict]) -> dict:
    a = np.load(npz)
    kl = {p['name']: np.asarray(a[f'kl_g/{key_variant}/{p["name"]}'], dtype=np.float64) for p in lock}
    top = {p['name']: np.asarray(a[f'top1_g/{key_variant}/{p["name"]}'], dtype=bool) for p in lock}
    return {'kl': kl, 'top1': top}


def absolute_stats(pop: dict, lock: list[dict]) -> dict:
    from phase1.reference.metrics import agreement, aggregate
    domains = {p['name']: p['domain'] for p in lock}
    search = [p['name'] for p in lock if p['search']]
    held = [p['name'] for p in lock if not p['search']]
    a = aggregate(pop['kl'], domains)
    t = agreement(pop['top1'])
    pp = a['per_prompt']
    return {'kl': a, 'top1': t, 'top1_per_prompt': {n: float(pop['top1'][n].mean()) for n in pop['top1']},
            'kl_macro_search12': float(np.mean([pp[n] for n in search])), 'kl_macro_heldout8': float(np.mean([pp[n] for n in held]))}


def cmd_report(args) -> int:
    from phase2.bitplane.quality_gate import paired
    run = Path(args.run_dir)
    meta = load_json(run / 'udq4-run-meta.json')
    pre = check_prereg(args.prereg, args.expect_prereg_sha256)
    if meta['prereg_sha256'] != sha_file(args.prereg):
        raise ValueError('run was made under a different prereg file')
    lock = load_json(LOCK)['prompts']
    receipt = {'format': 'udq4-receipt-v1', 'created_utc': utc_now(), 'prereg_sha256': meta['prereg_sha256'],
               'prereg_status': pre['status'], 'gating': REPORTING['gating'], 'reporting': REPORTING, 'subject': pre['subject'],
               'runtime': pre['runtime'], 'basis': BASIS, 'tokenizer_ids': TOKENIZER_RULES, 'model_identity_rules': MODEL_IDENTITY_RULES,
               'model_identity': pre['identity_receipt'],
               'tokenizer_equivalence': pre['tokenizer_equivalence_receipt'], 'coverage': meta['coverage'], 'determinism': meta['determinism'],
               'reduction_receipt': {'chain_digest_sha256': meta['chain_digest_sha256'], 'rows_reduced': meta['rows_reduced'],
                                     'positions_json_sha256': meta['positions_json_sha256'], 'final_npz_sha256': meta['final_npz_sha256'],
                                     'first_position_rows': meta['first_position_rows'], 'independent_kl_check': meta['independent_kl_check'],
                                     'run_meta': 'udq4-run-meta.json', 'per_position': 'udq4-positions.json (row sha256, KL, top-1, ranks)',
                                     'row_storage': 'none except the first eval position of each prompt (ud_logit_rows/)'},
               'forward': {'elapsed_s': meta['elapsed_s'], 'returncode': meta['returncode'],
                           'prompt_decode_seconds': {e['name']: e['decode_seconds'] for e in meta['stream_events'] if e.get('event') == 'prompt'},
                           'load': next((e for e in meta['stream_events'] if e.get('event') == 'load'), None),
                           'system_info': next((e['text'] for e in meta['stream_events'] if e.get('event') == 'system_info'), None)}}
    if not meta['coverage']['complete'] or not (run / 'udq4-final.npz').exists():
        receipt['status'] = 'partial'
        write_json(run / 'udq4-receipt.json', receipt)
        (run / 'udq4-receipt.md').write_text('# UD-Q4_K_XL KL receipt\n\nstatus: partial; no headline figure (see coverage in the json).\n')
        print('receipt: partial')
        return 1
    ud = load_pop(run / 'udq4-final.npz', VARIANT, lock)
    receipt['status'] = 'measured'
    pos = load_json(run / 'udq4-positions.json')['prompts']
    mass = {k: np.concatenate([np.asarray(v[f'pad_mass_{k}'], dtype=np.float64) for v in pos.values()]) for k in ('golden', 'candidate')}
    receipt['padding_columns'] = {'assigned_ids': pre['tokenizer_equivalence_receipt']['assigned_ids'],
                                  'slots': pre['tokenizer_equivalence_receipt']['padding_slots'],
                                  **{f'{k}_mass': {'max': float(m.max()), 'mean': float(m.mean()), 'positions': int(m.size)} for k, m in mass.items()}}
    receipt['absolute'] = absolute_stats(ud, lock)
    base = load_pop(BASE_FINAL, 'q4', lock)
    receipt['base_pack'] = absolute_stats(base, lock)
    receipt['paired_basepack_minus_ud'] = paired(ud, base, lock, N_BOOT, BOOT_SEED)
    if args.candidate_final:
        cand = load_pop(args.candidate_final, 'q4', lock)
        receipt['candidate'] = absolute_stats(cand, lock)
        receipt['paired_candidate_minus_ud'] = paired(ud, cand, lock, N_BOOT, BOOT_SEED)
    write_json(run / 'udq4-receipt.json', receipt)
    (run / 'udq4-receipt.md').write_text(render_md(receipt))
    a = receipt['absolute']
    print(f'receipt: measured macro KL {a["kl"]["macro"]:.5f} top1 {a["top1"]["macro"]:.5f}; basepack-ud macro delta '
          f'{receipt["paired_basepack_minus_ud"]["macro"]["delta"]:+.5f}')
    return 0


def _g(x, n=4) -> str:
    return '-' if x is None else f'{x:.{n}g}'


def render_md(r: dict) -> str:
    a, b = r['absolute'], r['base_pack']
    pa = r['paired_basepack_minus_ud']
    L = ['# UD-Q4_K_XL (llama.cpp, CPU) against the BF16 golden', '',
         f'Status **{r["status"]}**. Prereg `{r["prereg_sha256"]}`. {REPORTING["gating"]}', '',
         '## Basis', '', f'- Reference: {BASIS["reference"]}.', f'- Candidate: {BASIS["candidate"]}.', f'- Metric: {BASIS["metric"]}.', '',
         f'Model identity: GGUF header equals the pinned HF config on {r["model_identity"]["fields_compared"]} mapped fields = '
         f'{r["model_identity"]["all_equal"]} (config sha256 matches golden source: {r["model_identity"]["hf_config_matches_golden_source"]}); '
         f'weight provenance is not checkable ({MODEL_IDENTITY_RULES["weight_provenance"]}).', '',
         f'Tokenizer table equal on all {N_VOCAB} ids: {r["tokenizer_equivalence"]["table_equal"]} '
         f'({r["tokenizer_equivalence"]["table_mismatches"]} mismatches); locked ids injected; retokenisation diagnostic identical on '
         f'{r["tokenizer_equivalence"]["retokenisation_identical"]}/20 prompts.', '',
         f'Padding slots (ids >= {r["tokenizer_equivalence"]["assigned_ids"]}, {r["tokenizer_equivalence"]["padding_slots"]} columns, unmasked in the '
         f'softmax): probability mass golden max {_g(r["padding_columns"]["golden_mass"]["max"])} / mean {_g(r["padding_columns"]["golden_mass"]["mean"])}, '
         f'GGUF max {_g(r["padding_columns"]["candidate_mass"]["max"])} / mean {_g(r["padding_columns"]["candidate_mass"]["mean"])}.', '',
         f'Coverage: {r["coverage"]["prompts_with_rows"]}/{r["coverage"]["prompts_expected"]} prompts, '
         f'{r["coverage"]["positions_with_rows"]}/{r["coverage"]["positions_expected"]} positions, {r["coverage"]["non_finite_rows"]} non-finite rows. '
         f'Determinism repeat ({r["determinism"]["prompt"]}): bitwise identical = {r["determinism"]["bitwise_identical"]}, max |dlogit| = '
         f'{_g(r["determinism"]["max_abs_delta_logit"])}.', '',
         '## Absolute (KL(golden || model), nats; top-1 vs golden)', '',
         '| | UD-Q4_K_XL | routed-Q4 base pack |', '|---|---:|---:|',
         f'| macro KL | {_g(a["kl"]["macro"], 5)} | {_g(b["kl"]["macro"], 5)} |',
         f'| search-12 macro KL | {_g(a["kl_macro_search12"], 5)} | {_g(b["kl_macro_search12"], 5)} |',
         f'| held-out-8 macro KL | {_g(a["kl_macro_heldout8"], 5)} | {_g(b["kl_macro_heldout8"], 5)} |',
         f'| pooled KL | {_g(a["kl"]["pooled"], 5)} | {_g(b["kl"]["pooled"], 5)} |',
         f'| p50 / p90 / p99 / max | {_g(a["kl"]["p50"])} / {_g(a["kl"]["p90"])} / {_g(a["kl"]["p99"])} / {_g(a["kl"]["max"])} | '
         f'{_g(b["kl"]["p50"])} / {_g(b["kl"]["p90"])} / {_g(b["kl"]["p99"])} / {_g(b["kl"]["max"])} |',
         f'| top-1 macro | {_g(a["top1"]["macro"], 5)} | {_g(b["top1"]["macro"], 5)} |',
         f'| top-1 pooled | {_g(a["top1"]["pooled"], 5)} | {_g(b["top1"]["pooled"], 5)} |', '',
         '| domain | UD-Q4_K_XL KL | base pack KL |', '|---|---:|---:|']
    L += [f'| {d} | {_g(v, 4)} | {_g(b["kl"]["domains"][d], 4)} |' for d, v in a['kl']['domains'].items()]
    L += ['', '## Per prompt', '', '| prompt | UD KL | base-pack KL | UD top-1 | base top-1 |', '|---|---:|---:|---:|---:|']
    L += [f'| {n} | {_g(v, 4)} | {_g(b["kl"]["per_prompt"][n], 4)} | {_g(a["top1_per_prompt"][n], 4)} | {_g(b["top1_per_prompt"][n], 4)} |'
          for n, v in a['kl']['per_prompt'].items()]
    ci = pa['macro']['bootstrap']
    L += ['', '## Informational: base pack - UD-Q4_K_XL (paired per prompt)', '',
          f'Macro KL delta {_g(pa["macro"]["delta"], 4)} (CI95 {_g(ci["ci95"][0], 4)} .. {_g(ci["ci95"][1], 4)}; positive = the pack is '
          f'farther from BF16). Top-1 macro drop {_g(pa["top1"]["macro_drop_pp"], 3)} pp. {REPORTING["not_controlled"]}.', '']
    if 'paired_candidate_minus_ud' in r:
        pc = r['paired_candidate_minus_ud']
        ci = pc['macro']['bootstrap']
        L += ['## Informational: candidate - UD-Q4_K_XL', '',
              f'Macro KL delta {_g(pc["macro"]["delta"], 4)} (CI95 {_g(ci["ci95"][0], 4)} .. {_g(ci["ci95"][1], 4)}); candidate macro KL '
              f'{_g(r["candidate"]["kl"]["macro"], 5)}, top-1 {_g(r["candidate"]["top1"]["macro"], 5)}.', '']
    rr = r['reduction_receipt']
    L += ['## Reduction receipt', '', f'Rows reduced {rr["rows_reduced"]}; chain digest `{rr["chain_digest_sha256"]}`; final arrays '
          f'`{rr["final_npz_sha256"]}`; per-position records `{rr["positions_json_sha256"]}`; independent numpy KL check max |diff| '
          f'{_g(rr["independent_kl_check"]["max_abs_diff_numpy_vs_torch_kl"])}.', '']
    return '\n'.join(L) + '\n'


# ---- cli ----------------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(s, *names):
        for n in names:
            s.add_argument(f'--{n}', type=Path, required=True)

    s = sub.add_parser('tokens')
    common(s, 'vocab-dump', 'tokenizer-dir', 'golden', 'binary', 'model', 'lib-dir', 'out')
    s.set_defaults(fn=cmd_tokens)
    s = sub.add_parser('prereg')
    common(s, 'golden', 'tokenizer-equivalence', 'gguf-sha256', 'gguf-identity', 'model-dir', 'binary', 'lib-dir')
    s.add_argument('--out', type=Path, default=DEFAULT_PREREG)
    s.add_argument('--cli-version', required=True)
    s.add_argument('--compile-cmd', required=True)
    s.add_argument('--threads', type=int, default=32)
    s.add_argument('--n-batch', type=int, default=3072)
    s.set_defaults(fn=cmd_prereg)
    s = sub.add_parser('run')
    common(s, 'golden', 'model-dir', 'binary', 'lib-dir', 'out')
    s.add_argument('--prereg', type=Path, default=DEFAULT_PREREG)
    s.add_argument('--expect-prereg-sha256')
    s.add_argument('--threads', type=int, default=32)
    s.add_argument('--n-batch', type=int, default=3072)
    s.add_argument('--min-free-gib', type=float, default=20.0)
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser('report')
    s.add_argument('--run-dir', type=Path, required=True)
    s.add_argument('--prereg', type=Path, default=DEFAULT_PREREG)
    s.add_argument('--expect-prereg-sha256')
    s.add_argument('--candidate-final', type=Path)
    s.set_defaults(fn=cmd_report)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == '__main__':
    raise SystemExit(main())
