"""Layer-streaming forward == the unmodified HF Qwen4MoeTextModel, layer by layer, in BF16 and FP32."""
from __future__ import annotations

import copy

import pytest
import torch

from phase1.reference import model as M
from phase1.reference.st_reader import SafetensorsSource

from .tiny import make_tiny_checkpoint

IDS = [5, 17, 3, 200, 17, 5, 9, 9, 9, 88, 301, 3, 12, 400, 17, 5, 17, 3, 44, 45, 46, 47, 48, 3, 77, 78, 79, 80, 81, 2]


@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp('tiny')
    tc, model, lm_head = make_tiny_checkpoint(root)
    return root, tc, model, lm_head


def hf_stream(model, tc, ids, dtype):
    """Per-layer outputs, mixer output and logits from the real HF module graph."""
    m = copy.deepcopy(model).to(dtype)
    # from_pretrained(dtype=bf16) keeps the (non-persistent) rotary inv_freq in fp32; a bare .to(bf16) would round it
    m.rotary_emb = type(model.rotary_emb)(config=tc)
    outs = []
    hooks = [layer.register_forward_hook(lambda mod, a, out: outs.append(out.detach().clone()))
             for layer in m.layers]
    gates = []
    ghooks = [layer.mlp.gate.register_forward_hook(lambda mod, a, out: gates.append((out[0].clone(), out[2].clone())))
              for layer in m.layers]
    with torch.no_grad():
        last = m(input_ids=torch.tensor([ids])).last_hidden_state
    for h in hooks + ghooks:
        h.remove()
    return outs, last, gates


def stream(root, tc, ids, dtype, hook_gates=None):
    src = SafetensorsSource(root)
    ids_t = torch.tensor([ids])
    embeds = M.embed_tokens(src, ids_t, dtype)
    ctx = M.build_context(tc, M.make_rotary(tc), ids_t, embeds)
    h = M.initial_stream(embeds, tc.hc_count)
    outs = []
    for i in range(tc.num_hidden_layers):
        ll = M.load_layer(src, tc, i, dtype)
        if hook_gates is not None:
            ll.layer.mlp.gate.register_forward_hook(lambda mod, a, out: hook_gates.append((out[0].clone(), out[2].clone())))
        h = M.run_layer(ll.layer, h, ctx)
        outs.append(h.clone())
    mixer = M.load_mixer(src, tc, dtype)
    return outs, M.run_mixer(mixer, h), src


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_stream_matches_hf_every_layer_and_router(tiny, dtype):
    root, tc, model, lm_head = tiny
    want, want_last, want_gates = hf_stream(model, tc, IDS, dtype)
    gates = []
    got, got_last, _ = stream(root, tc, IDS, dtype, hook_gates=gates)
    assert len(got) == len(want) == tc.num_hidden_layers
    tol = dict(rtol=0, atol=0)  # identical module code on identical weights: bit-for-bit
    for i, (a, b) in enumerate(zip(got, want)):
        assert a.dtype == dtype and a.shape == (1, len(IDS), tc.hc_count * tc.hidden_size)
        torch.testing.assert_close(a, b, **tol, msg=lambda m, i=i: f'layer {i}: {m}')
    torch.testing.assert_close(got_last, want_last, **tol)
    for (gl, gi), (wl, wi) in zip(gates, want_gates):
        torch.testing.assert_close(gl, wl, **tol)
        assert torch.equal(gi, wi)
    logits = got_last[0, [3, 7, 20]] @ lm_head.to(dtype).T
    want_logits = want_last[0, [3, 7, 20]] @ lm_head.to(dtype).T
    torch.testing.assert_close(logits, want_logits, **tol)


def test_ple_rows_come_from_the_shard_concatenation(tiny):
    """The row-selected lookup equals indexing the dim-0 concatenation of the shards the HF loader builds."""
    root, tc, model, _ = tiny
    src = SafetensorsSource(root)
    rows = M.ShardedRows(src, f'{M.LM_PREFIX}layers.1.{M.NGRAM_TAIL}')
    full = model.layers[1].ple.ple_embedding.ngram_embedding.weight.detach().to(torch.bfloat16)
    pick = torch.tensor([0, 1, 4207, 4208, 16831, 77, 77])
    assert torch.equal(rows.read_rows(pick), full[pick])
    assert rows.num_rows == full.shape[0]


def test_audit_accounts_for_every_text_tensor(tiny):
    root, tc, *_ = tiny
    with SafetensorsSource(root) as src:
        a = M.audit_checkpoint(src, tc)
    assert a['problems'] == [] and a['unclassified_tensors'] == []
    assert a['unloaded_prefix_counts'] == {'mtp': 1, 'visual': 1}


def test_audit_flags_wrong_shape(tiny, tmp_path):
    root, tc, *_ = tiny
    import json
    import shutil
    bad = tmp_path / 'bad'
    shutil.copytree(root, bad)
    idx = json.loads((bad / 'model.safetensors.index.json').read_text())
    del idx['weight_map']['model.language_model.layers.2.mlp.gate.weight']
    (bad / 'model.safetensors.index.json').write_text(json.dumps(idx))
    with SafetensorsSource(bad) as src:
        a = M.audit_checkpoint(src, tc)
    assert any('layers.2.mlp.gate.weight' in p for p in a['problems'])
