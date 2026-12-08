"""Streaming safetensors reader: pread only, no mmap, no whole-file loads.

Reads individual tensors (or row ranges / explicit row sets) from a pinned HF directory
that follows `model.safetensors.index.json`. Every read is bounded by the tensor it
fetches, and page cache is dropped after large reads so a 113 GB checkpoint does not
accumulate cache pressure on the worker.
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import torch

DTYPES = {
    'BF16': torch.bfloat16, 'F16': torch.float16, 'F32': torch.float32, 'F64': torch.float64,
    'I64': torch.int64, 'I32': torch.int32, 'I16': torch.int16, 'I8': torch.int8, 'U8': torch.uint8,
    'BOOL': torch.bool,
}
ITEMSIZE = {'BF16': 2, 'F16': 2, 'F32': 4, 'F64': 8, 'I64': 8, 'I32': 4, 'I16': 2, 'I8': 1, 'U8': 1, 'BOOL': 1}
CHUNK = 64 << 20


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shard: str
    dtype: str
    shape: tuple
    start: int  # absolute byte offset in the shard file
    nbytes: int

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


class SafetensorsSource:
    """Index plus lazily parsed shard headers for one HF directory."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        index = json.loads((self.root / 'model.safetensors.index.json').read_text())
        self.weight_map: dict[str, str] = index['weight_map']
        self._headers: dict[str, dict[str, TensorInfo]] = {}
        self._fds: dict[str, int] = {}

    def close(self):
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _fd(self, shard: str) -> int:
        fd = self._fds.get(shard)
        if fd is None:
            fd = os.open(self.root / shard, os.O_RDONLY)
            self._fds[shard] = fd
        return fd

    def header(self, shard: str) -> dict[str, TensorInfo]:
        got = self._headers.get(shard)
        if got is not None:
            return got
        fd = self._fd(shard)
        (n,) = struct.unpack('<Q', os.pread(fd, 8, 0))
        raw = json.loads(os.pread(fd, n, 8))
        base = 8 + n
        out = {}
        size = os.fstat(fd).st_size
        for name, meta in raw.items():
            if name == '__metadata__':
                continue
            lo, hi = meta['data_offsets']
            if base + hi > size:
                raise ValueError(f'{shard}: tensor {name} ends past EOF ({base + hi} > {size})')
            if (hi - lo) != ITEMSIZE[meta['dtype']] * _prod(meta['shape']):
                raise ValueError(f'{shard}: tensor {name} byte size disagrees with shape/dtype')
            out[name] = TensorInfo(name, shard, meta['dtype'], tuple(meta['shape']), base + lo, hi - lo)
        self._headers[shard] = out
        return out

    def info(self, name: str) -> TensorInfo:
        shard = self.weight_map.get(name)
        if shard is None:
            raise KeyError(name)
        return self.header(shard)[name]

    def names(self, prefix: str = '') -> list[str]:
        return [k for k in self.weight_map if k.startswith(prefix)]

    # ---- reads -------------------------------------------------------------------
    def _pread_into(self, fd: int, buf: torch.Tensor, offset: int):
        view = memoryview(buf.numpy())
        done = 0
        total = len(view)
        while done < total:
            n = os.preadv(fd, [view[done:done + min(CHUNK, total - done)]], offset + done)
            if n <= 0:
                raise OSError(f'short read at {offset + done}')
            done += n
        if total >= CHUNK and hasattr(os, 'posix_fadvise'):
            os.posix_fadvise(fd, offset, total, os.POSIX_FADV_DONTNEED)

    def read(self, name: str) -> torch.Tensor:
        ti = self.info(name)
        buf = torch.empty(ti.nbytes, dtype=torch.uint8)
        self._pread_into(self._fd(ti.shard), buf, ti.start)
        return buf.view(DTYPES[ti.dtype]).reshape(ti.shape)

    def read_slice0(self, name: str, lo: int, hi: int) -> torch.Tensor:
        """Rows [lo, hi) along dim 0 (contiguous in the file)."""
        ti = self.info(name)
        rows = ti.shape[0]
        if not 0 <= lo <= hi <= rows:
            raise IndexError(f'{name}: slice [{lo},{hi}) outside {rows} rows')
        rowbytes = ti.nbytes // rows if rows else 0
        buf = torch.empty((hi - lo) * rowbytes, dtype=torch.uint8)
        self._pread_into(self._fd(ti.shard), buf, ti.start + lo * rowbytes)
        return buf.view(DTYPES[ti.dtype]).reshape((hi - lo,) + ti.shape[1:])

    def read_rows(self, name: str, rows) -> torch.Tensor:
        """Gather explicit dim-0 rows (any order, duplicates allowed) with one pread per run of adjacent rows."""
        ti = self.info(name)
        rows = torch.as_tensor(rows, dtype=torch.long).reshape(-1)
        nrows = ti.shape[0]
        if rows.numel() and (int(rows.min()) < 0 or int(rows.max()) >= nrows):
            raise IndexError(f'{name}: row outside [0,{nrows})')
        rowbytes = ti.nbytes // nrows
        uniq, inverse = torch.unique(rows, return_inverse=True)
        buf = torch.empty(uniq.numel() * rowbytes, dtype=torch.uint8)
        fd = self._fd(ti.shard)
        view = memoryview(buf.numpy())
        u = uniq.tolist()
        i = 0
        while i < len(u):
            j = i
            while j + 1 < len(u) and u[j + 1] == u[j] + 1 and (j + 1 - i) * rowbytes < CHUNK:
                j += 1
            n = os.preadv(fd, [view[i * rowbytes:(j + 1) * rowbytes]], ti.start + u[i] * rowbytes)
            if n != (j + 1 - i) * rowbytes:
                raise OSError(f'short row read in {name}')
            i = j + 1
        packed = buf.view(DTYPES[ti.dtype]).reshape((uniq.numel(),) + ti.shape[1:])
        return packed[inverse]


class ShardedRows:
    """Row-addressable view over `<prefix>shard_{0..n-1}<suffix>`: the dim-0 concatenation HF's loader builds.

    The transformers conversion for this checkpoint concatenates shards in natural numeric order; only rows named by
    `rows` are ever read, so the multi-GB table is never materialised.
    """

    def __init__(self, src: SafetensorsSource, prefix: str, suffix: str = '.weight'):
        self.src = src
        names = [k for k in src.weight_map if k.startswith(prefix) and k.endswith(suffix)]
        shard_of = {}
        for k in names:
            mid = k[len(prefix):len(k) - len(suffix)]
            if not mid.startswith('shard_') or not mid[6:].isdigit():
                raise ValueError(f'unexpected shard tensor name {k}')
            shard_of[int(mid[6:])] = k
        if not shard_of or sorted(shard_of) != list(range(len(shard_of))):
            raise ValueError(f'{prefix}: shard ids are not contiguous from 0')
        self.names = [shard_of[i] for i in range(len(shard_of))]
        infos = [src.info(n) for n in self.names]
        self.dtype = infos[0].dtype
        self.row_shape = infos[0].shape[1:]
        for ti in infos:
            if ti.dtype != self.dtype or ti.shape[1:] != self.row_shape:
                raise ValueError(f'{ti.name}: shard dtype/width disagrees with shard_0')
        self.offsets = [0]
        for ti in infos:
            self.offsets.append(self.offsets[-1] + ti.shape[0])
        self.num_rows = self.offsets[-1]
        self._offsets_t = torch.tensor(self.offsets, dtype=torch.long)

    def read_rows(self, rows) -> torch.Tensor:
        rows = torch.as_tensor(rows, dtype=torch.long).reshape(-1)
        if rows.numel() and (int(rows.min()) < 0 or int(rows.max()) >= self.num_rows):
            raise IndexError(f'row outside [0,{self.num_rows})')
        which = torch.bucketize(rows, self._offsets_t[1:], right=True)
        out = torch.empty((rows.numel(),) + tuple(self.row_shape), dtype=DTYPES[self.dtype])
        for s in torch.unique(which).tolist():
            sel = (which == s).nonzero().reshape(-1)
            out[sel] = self.src.read_rows(self.names[s], rows[sel] - self.offsets[s])
        return out


def _prod(shape) -> int:
    n = 1
    for d in shape:
        n *= d
    return n
