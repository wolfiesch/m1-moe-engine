"""A fitted split sidecar (wire v3, v4) as a KL arm: its wire bytes decode to the fitted gate_up the candidate store holds."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from phase2.bitplane.pack import GROUP
from phase2.subq4.codes import decode_fit, fit_affine
from phase2.subq4.store import SplitStore, split_gate_up

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'phase1/pack'))
import split  # noqa: E402


def test_split_gate_up_decodes_the_fitted_code_within_half_an_fp16_step_of_the_bias():
    hidden, inter = 2 * GROUP, GROUP
    rows, groups = 2 * inter, hidden // GROUP
    geom = split.split_geometry(hidden, inter, 1, version=3)
    w = torch.randn(rows, groups, GROUP, generator=torch.Generator().manual_seed(3)) * 0.02
    codes, s, b = fit_affine(w, 3)
    codes, s, b = codes.reshape(rows, hidden), s.reshape(rows, groups), b.reshape(rows, groups)
    assert (codes & 1).any() and (codes >> 1).any()
    s16, b16 = s.numpy().astype('<f2'), b.numpy().astype('<f2')
    fit = ((codes[:, 0::2] | codes[:, 1::2] << 4).numpy(), s16, b16)
    hi, lo = split.split_blob(bytes(geom['base']['blob_bytes']), geom, gate_up_fit=fit)

    got = split_gate_up(np.frombuffer(hi, dtype=np.uint8), np.frombuffer(lo, dtype=np.uint8), geom)
    want = decode_fit(codes, s, b)
    # The sidecar keeps s / 2 and the bias b - s / 4 rounded once to fp16; nothing else may move a weight.
    stored_bias = (b16.astype(np.float64) - s16.astype(np.float64) / 4).astype('<f2')
    bound = torch.from_numpy(np.spacing(np.abs(stored_bias)).astype(np.float64) / 2 + 2.0 ** -24)
    err = (got - want).abs().reshape(rows, groups, GROUP).amax(-1).double()
    assert (err <= bound).all()
    assert float(err.max()) < float(s.min()) / 100


def test_split_store_serves_only_the_fitted_layers_of_a_v4_split(tmp_path):
    geom = split.split_geometry(2 * GROUP, GROUP, 1, version=3)
    t = geom['tensors']['gate_up']
    rng = np.random.default_rng(4)
    codes = rng.integers(0, 8, (t['rows'], t['cols']), dtype=np.uint8)
    affine = (rng.uniform(low, 1, (t['rows'], t['cols'] // GROUP)).astype('<f2') for low in (0.25, -1))
    hi, lo = split.split_blob(bytes(geom['base']['blob_bytes']), geom, gate_up_fit=(codes[:, 0::2] | codes[:, 1::2] << 4, *affine))
    files = {}
    for kind, record in (('hi', hi), ('lo', lo)):
        files[f'{kind}_file'] = f'{kind}/layer_00.bin'
        (tmp_path / kind).mkdir()
        (tmp_path / files[f'{kind}_file']).write_bytes(bytes(geom[kind]['first']) + record)
    layers = [{'layer': layer, 'mtp': False, 'expert_ids': [0], **files} for layer in (0, 1)]
    (tmp_path / 'split_manifest.json').write_text(json.dumps(
        {'format_version': 4, 'complete': True, 'fit_layers': 1, 'geometry': geom, 'layers': layers}))
    store = SplitStore(tmp_path)
    want = split_gate_up(np.frombuffer(hi, dtype=np.uint8), np.frombuffer(lo, dtype=np.uint8), geom)
    assert torch.equal(store.weight(0, 0, 'gate_up'), want)
    with pytest.raises(KeyError, match='gu@0-0'):
        store.weight(1, 0, 'gate_up')
