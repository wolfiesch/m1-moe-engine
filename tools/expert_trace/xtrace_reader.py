#!/usr/bin/env python3
"""Reader (and a reference writer for tests) for the dflash2_run --expert-trace format "M1XTRC01".

Format (gzip stream, little-endian; the C writer is src/cache/xtrace.c):
  magic "M1XTRC01" | u32 header_len | header JSON | records
  0x01 TURN    u32 turn, u32 prompt_tokens
  0x02 TILE    u8 kind (0 append, 1 verify), u16 n, u32 cursor, u32 seq
  0x03 LAYER   u8 layer, u16 n, u16 ids[n*K], u8 flags[n*K], u16 nvict, {u16 layer, u16 expert}[nvict]
  0x04 RESOLVE u16 pending, u16 keep
flags = access | evicted << 3 with access HIT 0, PENDING 1, MISS 2, PROMOTED 3, DUP 4.
Ids are the routed experts in request order (token-major, then rank): the order the cache saw them.
A killed run leaves a gzip stream cut after the last finished turn; read_trace() keeps everything decodable.
"""
import gzip
import json
import struct
import sys
import zlib
from dataclasses import dataclass, field

import numpy as np

MAGIC = b"M1XTRC01"
HIT, PENDING, MISS, PROMOTED, DUP = range(5)
ACCESS_NAMES = ("hit", "pending", "miss", "promoted", "dup")
KIND_APPEND, KIND_VERIFY = 0, 1


@dataclass
class Trace:
    header: dict
    experts_per_layer: int
    layers: int
    router_k: int
    truncated: bool
    # One entry per access, in engine order (duplicates inside one layer call included).
    key: np.ndarray        # int32  layer * experts_per_layer + expert
    flag: np.ndarray       # uint8  access | evicted << 3
    victim: np.ndarray     # int32  key the access displaced, -1 for none
    call: np.ndarray       # int32  layer-call index
    tile: np.ndarray       # int32  tile index
    pos: np.ndarray        # int16  token position inside the tile
    dup: np.ndarray        # bool   repeated key inside its layer call (recomputed, not taken from flags)
    # One entry per tile.
    tile_turn: np.ndarray   # int32
    tile_kind: np.ndarray   # uint8
    tile_n: np.ndarray      # int32
    tile_cursor: np.ndarray  # int64 committed sequence length at the tile
    tile_seq: np.ndarray    # int64
    tile_keep: np.ndarray   # int32 accepted tokens of this tile from a RESOLVE record, -1 if none
    # One entry per turn record.
    turn_id: np.ndarray        # int32
    turn_prompt_tokens: np.ndarray  # int32
    anomalies: dict = field(default_factory=dict)

    @property
    def universe(self):
        return self.layers * self.experts_per_layer

    @property
    def access(self):
        return self.flag & 7

    @property
    def evicted(self):
        return (self.flag & 8) != 0

    def turn_of_access(self):
        return self.tile_turn[self.tile]

    def prompt_tokens_of_turn(self, turn):
        hit = np.nonzero(self.turn_id == turn)[0]
        return int(self.turn_prompt_tokens[hit[-1]]) if hit.size else 0

    def decode_tile_mask(self):
        """Tiles that extend the sequence past the prompt (decode steps and verifies); the rest are prefill."""
        prompt = np.zeros(len(self.tile_turn), dtype=np.int64)
        for turn in np.unique(self.tile_turn):
            prompt[self.tile_turn == turn] = self.prompt_tokens_of_turn(int(turn))
        return self.tile_cursor >= prompt


def _read_all(path):
    with open(path, "rb") as f:
        raw = f.read()
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    out = bytearray()
    complete = True
    try:
        out += d.decompress(raw)
        out += d.flush()
        complete = d.eof
    except zlib.error:
        complete = False
    return bytes(out), not complete


def read_trace(path):
    data, truncated = _read_all(path)
    if data[:8] != MAGIC:
        raise ValueError("not an M1XTRC01 trace: %r" % data[:8])
    hlen, = struct.unpack_from("<I", data, 8)
    header = json.loads(data[12:12 + hlen].decode())
    K = int(header.get("router_k", 8))
    E = int(header.get("experts_per_layer", 256))
    L = int(header.get("layers", 40))
    off = 12 + hlen
    n_data = len(data)

    key_chunks, flag_chunks, call_chunks, tile_chunks, pos_chunks = [], [], [], [], []
    victim_chunks = []
    tile_turn, tile_kind, tile_n, tile_cursor, tile_seq, tile_keep = [], [], [], [], [], []
    turn_id, turn_prompt = [], []
    anomalies = {"tile_before_turn": 0, "layer_before_tile": 0, "unmatched_resolve": 0, "victim_count_mismatch": 0}
    cur_turn = 0
    ncalls = 0
    while off < n_data:
        rec = data[off]
        if rec == 1:
            if off + 9 > n_data:
                truncated = True
                break
            t, p = struct.unpack_from("<II", data, off + 1)
            turn_id.append(t)
            turn_prompt.append(p)
            cur_turn = t
            off += 9
        elif rec == 2:
            if off + 12 > n_data:
                truncated = True
                break
            kind, n, cursor, seq = struct.unpack_from("<BHII", data, off + 1)
            if not turn_id:
                anomalies["tile_before_turn"] += 1
            tile_turn.append(cur_turn)
            tile_kind.append(kind)
            tile_n.append(n)
            tile_cursor.append(cursor)
            tile_seq.append(seq)
            tile_keep.append(-1)
            off += 12
        elif rec == 3:
            if off + 4 > n_data:
                truncated = True
                break
            layer, n = struct.unpack_from("<BH", data, off + 1)
            keys = n * K
            end_ids = off + 4 + 2 * keys
            end_flags = end_ids + keys
            if end_flags + 2 > n_data:
                truncated = True
                break
            nvict, = struct.unpack_from("<H", data, end_flags)
            end = end_flags + 2 + 4 * nvict
            if end > n_data:
                truncated = True
                break
            if not tile_turn:
                anomalies["layer_before_tile"] += 1
                break
            ids = np.frombuffer(data, dtype="<u2", count=keys, offset=off + 4).astype(np.int32)
            flags = np.frombuffer(data, dtype=np.uint8, count=keys, offset=end_ids)
            vict = np.frombuffer(data, dtype="<u2", count=2 * nvict, offset=end_flags + 2).astype(np.int32)
            victim = np.full(keys, -1, dtype=np.int32)
            ev = np.nonzero(flags & 8)[0]
            if len(ev) == nvict:
                victim[ev] = vict[0::2] * E + vict[1::2]
            else:
                anomalies["victim_count_mismatch"] += 1
            key_chunks.append(layer * E + ids)
            flag_chunks.append(flags)
            victim_chunks.append(victim)
            call_chunks.append(np.full(keys, ncalls, dtype=np.int32))
            tile_chunks.append(np.full(keys, len(tile_turn) - 1, dtype=np.int32))
            pos_chunks.append(np.repeat(np.arange(n, dtype=np.int16), K))
            ncalls += 1
            off = end
        elif rec == 4:
            if off + 5 > n_data:
                truncated = True
                break
            pending, keep = struct.unpack_from("<HH", data, off + 1)
            off += 5
            j, total = len(tile_turn) - 1, 0
            group = []
            while j >= 0 and total < pending and tile_keep[j] < 0 and tile_turn[j] == cur_turn:
                group.append(j)
                total += tile_n[j]
                j -= 1
            if total != pending or not group:
                anomalies["unmatched_resolve"] += 1
                continue
            remaining = keep
            for j in reversed(group):  # oldest tile first: the kept prefix fills tiles front to back
                tile_keep[j] = min(remaining, tile_n[j])
                remaining = max(0, remaining - tile_n[j])
        else:
            raise ValueError("unknown record 0x%02x at byte %d" % (rec, off))

    def cat(chunks, dtype):
        return np.concatenate(chunks).astype(dtype, copy=False) if chunks else np.zeros(0, dtype=dtype)

    key = cat(key_chunks, np.int32)
    call = cat(call_chunks, np.int32)
    dup = np.zeros(len(key), dtype=bool)
    if len(key):
        U = L * E
        combined = call.astype(np.int64) * U + key
        order = np.argsort(combined, kind="stable")
        sc = combined[order]
        first = np.empty(len(sc), dtype=bool)
        first[0] = True
        first[1:] = sc[1:] != sc[:-1]
        dup[order[~first]] = True
    return Trace(
        header=header, experts_per_layer=E, layers=L, router_k=K, truncated=truncated,
        key=key, flag=cat(flag_chunks, np.uint8), victim=cat(victim_chunks, np.int32), call=call,
        tile=cat(tile_chunks, np.int32), pos=cat(pos_chunks, np.int16), dup=dup,
        tile_turn=np.array(tile_turn, dtype=np.int32), tile_kind=np.array(tile_kind, dtype=np.uint8),
        tile_n=np.array(tile_n, dtype=np.int32), tile_cursor=np.array(tile_cursor, dtype=np.int64),
        tile_seq=np.array(tile_seq, dtype=np.int64), tile_keep=np.array(tile_keep, dtype=np.int32),
        turn_id=np.array(turn_id, dtype=np.int32), turn_prompt_tokens=np.array(turn_prompt, dtype=np.int32),
        anomalies=anomalies)


class TraceWriter:
    """Python twin of src/cache/xtrace.c, used by tests and synthetic-trace generators."""

    def __init__(self, path, header):
        self.gz = gzip.open(path, "wb", compresslevel=1)
        self.K = int(header.get("router_k", 8))
        blob = json.dumps(header, sort_keys=True).encode()
        self.gz.write(MAGIC + struct.pack("<I", len(blob)) + blob)
        self.seq = 0

    def turn(self, turn, prompt_tokens):
        self.gz.write(struct.pack("<BII", 1, turn, prompt_tokens))
        self.gz.flush()

    def tile(self, verify, cursor, n):
        self.gz.write(struct.pack("<BBHII", 2, 1 if verify else 0, n, cursor, self.seq))
        self.seq += 1

    def layer(self, layer, ids, flags, victims=()):
        """ids and flags are flat, n*K long. victims = [(layer, expert), ...] in request order."""
        ids = np.asarray(ids, dtype="<u2")
        flags = np.asarray(flags, dtype=np.uint8)
        n = len(ids) // self.K
        assert len(ids) == n * self.K == len(flags)
        assert int(np.count_nonzero(flags & 8)) == len(victims)
        out = struct.pack("<BBH", 3, layer, n) + ids.tobytes() + flags.tobytes() + struct.pack("<H", len(victims))
        for vl, ve in victims:
            out += struct.pack("<HH", vl, ve)
        self.gz.write(out)

    def resolve(self, pending, keep):
        self.gz.write(struct.pack("<BHH", 4, pending, keep))

    def close(self):
        self.gz.close()


def main(argv):
    if len(argv) != 2:
        print("usage: xtrace_reader.py TRACE.gz", file=sys.stderr)
        return 2
    t = read_trace(argv[1])
    acc = t.access
    print(json.dumps({
        "header": t.header, "truncated": t.truncated, "turns": int(len(t.turn_id)), "tiles": int(len(t.tile_turn)),
        "layer_calls": int(t.call.max() + 1) if len(t.call) else 0, "keys": int(len(t.key)),
        "by_access": {n: int(np.count_nonzero(acc == i)) for i, n in enumerate(ACCESS_NAMES)},
        "evictions": int(np.count_nonzero(t.evicted)), "anomalies": t.anomalies}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
