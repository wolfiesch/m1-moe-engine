import unittest

import torch

from phase1.reference import model as ref
from phase1.reference.tests.tiny import _randomise, make_config
from phase2.oracle.forward import SparseExperts, SparseRows, capture


class CompactOracleTest(unittest.TestCase):
    def test_native_eager_layer_and_subset_agree(self):
        cfg = make_config().get_text_config()
        cfg._attn_implementation, cfg._experts_implementation = 'sdpa','eager'
        model = ref._hf().Qwen4MoeTextModel(cfg).eval()
        _randomise(model, 11)
        ids = torch.tensor([[53, 8, 245, 4]])
        hidden = ref.initial_stream(model.embed_tokens(ids), cfg.hc_count)
        ctx = ref.build_context(cfg, ref.make_rotary(cfg), ids, hidden[..., :cfg.hidden_size])
        for i, layer in enumerate(model.layers):
            refs = capture(cfg,layer,hidden,ids)
            active = sorted(set(refs['moe.router.out.2'].flatten().tolist()))
            original = layer.mlp.experts
            layer.mlp.experts = SparseExperts(cfg,active,[original.gate_up_proj[j] for j in active],
                                              [original.down_proj[j] for j in active])
            measured = capture(cfg,layer,hidden,ids)
            self.assertTrue(torch.equal(measured['layer.out'],refs['layer.out']))
            self.assertTrue(torch.equal(measured['layer.out'],ref.run_layer(layer,hidden,ctx)))
            self.assertEqual('ple.rows.out' in measured, i == 1)
            remaining = active[1:]
            layer.mlp.experts = SparseExperts(cfg,remaining,[original.gate_up_proj[j] for j in remaining],
                                              [original.down_proj[j] for j in remaining])
            with self.assertRaisesRegex(ValueError,'missing native expert'):
                capture(cfg,layer,hidden,ids)
            hidden = refs['layer.out']

    def test_noncontiguous_ple_row_ids(self):
        rows = SparseRows([2,4],torch.tensor([[1.0],[3.0]]))
        self.assertEqual(rows(torch.tensor([4,2,4])).tolist(),[[3.0],[1.0],[3.0]])
        for missing in (1,3,5):
            with self.assertRaisesRegex(ValueError,'outside the real fixture'):
                rows(torch.tensor([missing]))
