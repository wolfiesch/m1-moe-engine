"""Pinned HF safetensors directory: strict header/index validation and bounded pread access.

Nothing here maps or loads a whole shard. Headers are parsed once (a few hundred KB each) and tensors are
read with pread into caller-sized buffers.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from packfmt import ITEMSIZE, PackError, T

READ_CHUNK = 64 << 20
INDEX_NAME = 'model.safetensors.index.json'
RECEIPT_NAME = '.source.json'


@dataclass(frozen=True)
class Shard:
    name: str
    path: str
    bytes: int
    header_sha256: str
    receipt_sha256: str | None


@dataclass
class Source:
    root: Path
    config: dict
    config_sha256: str
    index_sha256: str
    shards: dict
    tensors: dict
    receipt: dict | None
    index_total_size: int | None

    def identity(self) -> dict:
        """Everything that distinguishes this source: pin, shard sizes/digests, config and index."""
        r = self.receipt or {}
        return {
            'repo': r.get('repo'), 'revision': r.get('revision'),
            'config_sha256': self.config_sha256, 'index_sha256': self.index_sha256,
            'shards': {n: [s.bytes, s.header_sha256, s.receipt_sha256] for n, s in sorted(self.shards.items())},
        }

    def tensor_list(self) -> list[T]:
        return list(self.tensors.values())


def parse_header(path: str):
    """Return (data_base, {name: (dtype, shape, lo, hi)}, size, header_sha256). Strict: exact file size."""
    size = os.stat(path).st_size
    name = os.path.basename(path)
    if size < 8:
        raise PackError(f'{name}: {size} bytes, too short for a safetensors header (truncated?)')
    fd = os.open(path, os.O_RDONLY)
    try:
        (n,) = struct.unpack('<Q', os.pread(fd, 8, 0))
        if n > 100 << 20 or 8 + n > size:
            raise PackError(f'{name}: header claims {n} bytes but the file is {size} bytes (truncated or corrupt)')
        raw = os.pread(fd, n, 8)
    finally:
        os.close(fd)
    if len(raw) != n:
        raise PackError(f'{name}: short read of the header')
    try:
        doc = json.loads(raw)
    except ValueError as e:
        raise PackError(f'{name}: header is not valid JSON: {e}') from None
    base = 8 + n
    out = {}
    end = 0
    for tname, meta in doc.items():
        if tname == '__metadata__':
            continue
        dtype, shape = meta['dtype'], tuple(meta['shape'])
        lo, hi = meta['data_offsets']
        if dtype not in ITEMSIZE:
            raise PackError(f'{name}: tensor {tname} has unsupported dtype {dtype}')
        numel = 1
        for d in shape:
            numel *= d
        if hi - lo != numel * ITEMSIZE[dtype]:
            raise PackError(f'{name}: tensor {tname} byte range disagrees with {dtype} {list(shape)}')
        out[tname] = (dtype, shape, lo, hi)
        end = max(end, hi)
    spans = sorted((v[2], v[3]) for v in out.values())
    cursor = 0
    for lo, hi in spans:
        if lo != cursor:
            raise PackError(f'{name}: tensor data is not contiguous at byte {lo}')
        cursor = hi
    if base + end > size:
        raise PackError(f'{name}: truncated: header describes {base + end} bytes, file has {size}')
    if base + end < size:
        raise PackError(f'{name}: {size - base - end} unexplained trailing bytes after the last tensor')
    return base, out, size, hashlib.sha256(struct.pack('<Q', n) + raw).hexdigest()


def open_source(root) -> Source:
    root = Path(root)
    if not root.is_dir():
        raise PackError(f'source {root} is not a directory')
    for need in (INDEX_NAME, 'config.json'):
        if not (root / need).is_file():
            raise PackError(f'source {root} has no {need}')
    config_raw = (root / 'config.json').read_bytes()
    index_raw = (root / INDEX_NAME).read_bytes()
    index = json.loads(index_raw)
    weight_map = index['weight_map']
    receipt = None
    if (root / RECEIPT_NAME).is_file():
        receipt = json.loads((root / RECEIPT_NAME).read_text())
    shards, tensors = {}, {}
    for shard in sorted(set(weight_map.values())):
        path = root / shard
        if not path.is_file():
            part = root / (shard + '.part')
            hint = ' (a .part file exists: the download has not finished)' if part.exists() else ''
            raise PackError(f'shard {shard} is missing from {root}{hint}')
        base, hdr, size, hsha = parse_header(str(path))
        rsha = None
        if receipt is not None:
            item = receipt.get('files', {}).get(shard)
            if item is None:
                raise PackError(f'{shard} is not listed in {RECEIPT_NAME}')
            if item['bytes'] != size:
                raise PackError(f'{shard}: {size} bytes on disk but {RECEIPT_NAME} records {item["bytes"]}')
            rsha = item.get('sha256')
        shards[shard] = Shard(shard, str(path), size, hsha, rsha)
        for tname, (dtype, shape, lo, hi) in hdr.items():
            if weight_map.get(tname) != shard:
                raise PackError(f'{shard} holds {tname} but the index maps it to {weight_map.get(tname)}')
            tensors[tname] = T(tname, dtype, shape, hi - lo, shard, base + lo)
    missing = sorted(set(weight_map) - set(tensors))
    if missing:
        raise PackError(f'{len(missing)} indexed tensors absent from shard headers, e.g. {missing[0]}')
    total = index.get('metadata', {}).get('total_size')
    return Source(root, json.loads(config_raw), hashlib.sha256(config_raw).hexdigest(),
                  hashlib.sha256(index_raw).hexdigest(), shards, tensors, receipt,
                  int(total) if total is not None else None)


_fds: dict[str, int] = {}


def _fd(path: str, flags=os.O_RDONLY) -> int:
    fd = _fds.get((path, flags))
    if fd is None:
        fd = os.open(path, flags)
        _fds[(path, flags)] = fd
    return fd


def pread_exact(path: str, offset: int, nbytes: int) -> np.ndarray:
    """Read exactly nbytes at offset into a fresh uint8 array, dropping page cache for big reads."""
    fd = _fd(path)
    buf = np.empty(nbytes, dtype=np.uint8)
    view = memoryview(buf)
    done = 0
    while done < nbytes:
        n = os.preadv(fd, [view[done:done + min(READ_CHUNK, nbytes - done)]], offset + done)
        if n <= 0:
            raise PackError(f'{os.path.basename(path)}: short read at byte {offset + done} (file truncated?)')
        done += n
    if nbytes >= READ_CHUNK // 4 and hasattr(os, 'posix_fadvise'):
        os.posix_fadvise(fd, offset, nbytes, os.POSIX_FADV_DONTNEED)
    return buf
