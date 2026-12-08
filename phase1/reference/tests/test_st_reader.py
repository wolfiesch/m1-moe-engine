"""The pread-based safetensors reader returns exactly what `safetensors` does, reads only what it is asked for and
refuses inconsistent headers."""
from __future__ import annotations

import json
import struct

import pytest
import torch
from safetensors import safe_open

from phase1.reference.st_reader import SafetensorsSource, ShardedRows

from .tiny import make_tiny_checkpoint

NGRAM = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.'


@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp('tiny')
    _, model, _ = make_tiny_checkpoint(root)
    return root, model


def test_every_tensor_equals_the_safetensors_library(tiny):
    root, _ = tiny
    with SafetensorsSource(root) as src:
        seen = 0
        for shard in sorted(set(src.weight_map.values())):
            with safe_open(str(root / shard), 'pt') as f:
                for name in f.keys():  # noqa: SIM118 - safe_open is not a Mapping
                    want = f.get_tensor(name)
                    got = src.read(name)
                    assert got.dtype == want.dtype and got.shape == want.shape, name
                    assert torch.equal(got.view(torch.uint8) if got.dtype == torch.bfloat16 else got,
                                       want.view(torch.uint8) if want.dtype == torch.bfloat16 else want), name
                    seen += 1
        assert seen == len(src.weight_map)


def test_slice_and_row_gathers_match_full_reads(tiny):
    root, _ = tiny
    with SafetensorsSource(root) as src:
        name = 'model.language_model.embed_tokens.weight'
        full = src.read(name)
        assert torch.equal(src.read_slice0(name, 5, 17), full[5:17])
        assert src.read_slice0(name, 3, 3).shape == (0, full.shape[1])
        rows = [9, 3, 3, 4, 5, 200, 0, 543]            # unordered, duplicated, adjacent runs
        assert torch.equal(src.read_rows(name, rows), full[rows])
        assert src.read_rows(name, []).shape == (0, full.shape[1])
        with pytest.raises(IndexError):
            src.read_slice0(name, 0, full.shape[0] + 1)
        with pytest.raises(IndexError):
            src.read_rows(name, [full.shape[0]])
        with pytest.raises(IndexError):
            src.read_rows(name, [-1])
        with pytest.raises(KeyError):
            src.read('model.language_model.nope.weight')


def test_sharded_rows_is_the_dim0_concatenation_of_the_shards(tiny):
    root, model = tiny
    table = model.state_dict()['layers.1.ple.ple_embedding.ngram_embedding.weight'].to(torch.bfloat16)
    with SafetensorsSource(root) as src:
        sr = ShardedRows(src, NGRAM)
        assert len(sr.names) > 1 and sr.num_rows == table.shape[0]
        rows = torch.tensor([sr.num_rows - 1, 0, sr.offsets[1], sr.offsets[1] - 1, 7, 7])
        got = sr.read_rows(rows)
        assert torch.equal(got.view(torch.uint8), table[rows].view(torch.uint8))
        with pytest.raises(IndexError):
            sr.read_rows([sr.num_rows])


def test_sharded_rows_rejects_gaps_in_the_shard_ids(tiny, tmp_path):
    root, _ = tiny
    idx = json.loads((root / 'model.safetensors.index.json').read_text())
    gone = f'{NGRAM}shard_0.weight'
    idx['weight_map'].pop(gone)
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps(idx))
    with SafetensorsSource(tmp_path) as src, pytest.raises(ValueError, match='contiguous'):
        ShardedRows(src, NGRAM)


def _write_shard(path, header: dict, payload: bytes):
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack('<Q', len(raw)) + raw + payload)


def _source(tmp_path, header, payload):
    _write_shard(tmp_path / 's.safetensors', header, payload)
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'t': 's.safetensors'}}))
    return SafetensorsSource(tmp_path)


def test_header_whose_tensor_runs_past_eof_is_rejected(tmp_path):
    header = {'t': {'dtype': 'F32', 'shape': [4], 'data_offsets': [0, 16]}}
    with _source(tmp_path, header, b'\0' * 8) as src, pytest.raises(ValueError, match='past EOF'):
        src.info('t')


def test_header_whose_byte_size_disagrees_with_shape_is_rejected(tmp_path):
    header = {'t': {'dtype': 'F32', 'shape': [4], 'data_offsets': [0, 12]}}
    with _source(tmp_path, header, b'\0' * 16) as src, pytest.raises(ValueError, match='disagrees'):
        src.info('t')


def test_non_bf16_dtypes_round_trip(tmp_path):
    vals = torch.arange(6, dtype=torch.int64).reshape(2, 3) - 2
    f32 = torch.tensor([[1.5, -2.25], [0.0, 3.0]])
    header = {'a': {'dtype': 'I64', 'shape': [2, 3], 'data_offsets': [0, 48]},
              'b': {'dtype': 'F32', 'shape': [2, 2], 'data_offsets': [48, 64]}}
    _write_shard(tmp_path / 's.safetensors', header, vals.numpy().tobytes() + f32.numpy().tobytes())
    (tmp_path / 'model.safetensors.index.json').write_text(
        json.dumps({'weight_map': {'a': 's.safetensors', 'b': 's.safetensors'}}))
    with SafetensorsSource(tmp_path) as src:
        assert torch.equal(src.read('a'), vals) and torch.equal(src.read('b'), f32)
        assert torch.equal(src.read_rows('a', [1, 0, 1]), vals[[1, 0, 1]])
