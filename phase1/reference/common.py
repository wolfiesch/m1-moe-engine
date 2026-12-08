"""Run plumbing shared by the golden capture and the search: atomic files, hashes, source identity, memory guard,
prompt acquisition and the argument-derived run context."""
from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors.torch import save_file

from .model import load_text_config, rss_gib
from .prompts import LOCK_PATH, build_prompts, search_subset, verify_lock
from .quant import classify
from .st_reader import SafetensorsSource
from .tokenizer import Qwen4Tokenizer, sha256_file

SOURCE_FILES = ('config.json', 'model.safetensors.index.json', 'tokenizer_config.json', 'tiktoken.model',
                'generation_config.json', '.source.json')


# ---- files -------------------------------------------------------------------------------------------------------
def write_json(path: Path, obj) -> str:
    """Atomic JSON write; returns the sha256 of the bytes written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(obj, indent=1, sort_keys=True) + '\n').encode()
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def save_tensors(path: Path, tensors: dict[str, torch.Tensor], metadata: dict | None = None) -> dict:
    """Atomic safetensors write; returns `{bytes, sha256, tensors: {name: {shape, dtype}}}` read back from disk.

    Metadata is stored as one sorted JSON string (`m1`): safetensors orders multiple metadata keys by hash-map
    iteration, which would make identical content hash differently between processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp), metadata={'m1': json.dumps(metadata, sort_keys=True)} if metadata else {})
    digest = sha256_file(tmp)
    os.replace(tmp, path)
    return {'bytes': path.stat().st_size, 'sha256': digest,
            'tensors': {k: {'shape': list(v.shape), 'dtype': str(v.dtype).replace('torch.', '')}
                        for k, v in sorted(tensors.items())}}


def header_sha256(path: Path) -> str:
    with open(path, 'rb') as f:
        (n,) = struct.unpack('<Q', f.read(8))
        return hashlib.sha256(f.read(n)).hexdigest()


def file_record(path: Path) -> dict:
    return {'bytes': path.stat().st_size, 'sha256': sha256_file(path)}


# ---- memory ------------------------------------------------------------------------------------------------------
class MemGuard:
    """Fail loudly (never swap-thrash) when the process crosses the RSS limit."""

    def __init__(self, limit_gib: float):
        self.limit = limit_gib
        self.peak = 0.0

    def check(self, where: str) -> float:
        r = rss_gib()
        if r > self.limit:
            gc.collect()
            r = rss_gib()
        self.peak = max(self.peak, r)
        if r > self.limit:
            raise MemoryError(f'RSS {r:.2f} GiB exceeds the {self.limit:.2f} GiB limit at {where}')
        return r


# ---- identity ----------------------------------------------------------------------------------------------------
def versions() -> dict:
    import numpy
    import safetensors
    import tiktoken
    import transformers
    return {'python': platform.python_version(), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'safetensors': safetensors.__version__, 'tiktoken': tiktoken.__version__, 'numpy': numpy.__version__,
            'platform': platform.platform(), 'cpu_count': os.cpu_count(), 'torch_threads': torch.get_num_threads(),
            'env': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'HF_HUB_OFFLINE',
                                                  'USE_HUB_KERNELS')}}


def source_identity(source: Path, src: SafetensorsSource) -> dict:
    """What the golden and the search were computed from: pinned metadata files, `.source.json` receipt when staged,
    and the header hash and size of every weight shard (the weights themselves are hashed by the stager)."""
    files = {n: file_record(source / n) for n in SOURCE_FILES if (source / n).exists()}
    receipt = None
    if (source / '.source.json').exists():
        r = json.loads((source / '.source.json').read_text())
        receipt = {'repo': r.get('repo'), 'revision': r.get('revision')}
    shards = {s: {'bytes': (source / s).stat().st_size, 'header_sha256': header_sha256(source / s)}
              for s in sorted(set(src.weight_map.values()))}
    return {'files': files, 'receipt': receipt, 'shards': shards}


def identity_key(identity: dict) -> dict:
    """The comparable core of `source_identity` (what must match between golden and search)."""
    return {'files': {k: v['sha256'] for k, v in identity['files'].items()},
            'shards': {k: v['header_sha256'] for k, v in identity['shards'].items()}}


def class_inventory(src: SafetensorsSource) -> dict:
    """Per class: tensors and parameters in the checkpoint (header-only), for sizing the frontier."""
    out: dict[str, dict] = {}
    for name in src.weight_map:
        c = classify(name)
        if c is None:
            continue
        e = out.setdefault(c, {'tensors': 0, 'params': 0})
        e['tensors'] += 1
        e['params'] += src.info(name).numel
    return out


# ---- run context -------------------------------------------------------------------------------------------------
@dataclass
class Run:
    args: object
    source: Path
    out: Path
    src: SafetensorsSource
    cfg: object
    guard: MemGuard
    prompts: list[dict]
    prompt_lock: dict
    prompt_lock_verified: bool
    tokenizer_sha256: str
    identity: dict
    t0: float = field(default_factory=time.time)

    @property
    def prompts_by_name(self) -> dict[str, dict]:
        return {p['name']: p for p in self.prompts}

    def log(self, msg: str):
        print(f'[{time.strftime("%H:%M:%S")}] [{time.time() - self.t0:8.1f}s] rss={rss_gib():5.2f}G  {msg}', flush=True)


def acquire_prompts(source: Path, *, allow_unpinned: bool, names: list[str] | None, prompts=None):
    """Tokenise the locked prompt set with the source's tokenizer and check it against `prompts_v1.lock.json`.

    `prompts` (tests only) replaces the tokenised set; it is then never lock-verified.
    """
    if prompts is not None:
        tok = None
        allp, lock, verified = prompts, {'version': 'injected'}, False
    else:
        tok = Qwen4Tokenizer(source)
        allp = build_prompts(tok)
        lock = json.loads(LOCK_PATH.read_text())
        if tok.vocab_sha256 == lock['tokenizer']['vocab_sha256']:
            verify_lock(tok, allp, lock)
            verified = True
        elif allow_unpinned:
            lock, verified = {'version': 'unverified', 'tokenizer': {'vocab_sha256': tok.vocab_sha256}}, False
        else:
            raise ValueError(f'{source}/tiktoken.model sha256 {tok.vocab_sha256} is not the tokenizer the prompt lock '
                             f'was built with ({lock["tokenizer"]["vocab_sha256"]}); refusing to run '
                             f'(--allow-unpinned-tokenizer is for synthetic test sources only)')
    if names:
        have = {p['name'] for p in allp}
        missing = [n for n in names if n not in have]
        if missing:
            raise ValueError(f'unknown prompt names {missing}')
        allp = [p for p in allp if p['name'] in set(names)]
    return allp, lock, verified, (tok.vocab_sha256 if tok else 'injected')


def build_run(args, *, prompts=None) -> Run:
    source, out = Path(args.source).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    threads = args.threads or int(os.environ.get('OMP_NUM_THREADS') or os.cpu_count() or 1)
    torch.set_num_threads(threads)
    src = SafetensorsSource(source)
    cfg = load_text_config(source)
    names = [n for n in (args.prompt_names or '').split(',') if n] or None
    plist, lock, verified, tok_sha = acquire_prompts(source, allow_unpinned=args.allow_unpinned_tokenizer, names=names,
                                                 prompts=prompts)
    if args.max_prompts:
        plist = plist[:args.max_prompts]
    return Run(args=args, source=source, out=out, src=src, cfg=cfg, guard=MemGuard(args.rss_limit_gib), prompts=plist,
               prompt_lock=lock, prompt_lock_verified=verified, tokenizer_sha256=tok_sha,
               identity=source_identity(source, src))


def prompts_digest(prompts: list[dict]) -> list[dict]:
    """Per-prompt identity that goes into manifests (the ids themselves live in `prompts.json`)."""
    return [{'name': p['name'], 'domain': p['domain'], 'search': p['search'], 'n_tokens': len(p['ids']),
             'n_eval_positions': len(p['eval_positions']),
             'ids_sha256': hashlib.sha256(json.dumps(p['ids'], separators=(',', ':')).encode()).hexdigest(),
             'eval_positions_sha256': hashlib.sha256(
                 json.dumps(p['eval_positions'], separators=(',', ':')).encode()).hexdigest()} for p in prompts]


def select_search_prompts(run: Run) -> list[dict]:
    return run.prompts if run.args.search_prompts == 'all' else search_subset(run.prompts)
