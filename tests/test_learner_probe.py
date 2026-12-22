import unittest

from vla_adapt.learner_probe import action_parameter


class LearnerScopeTests(unittest.TestCase):
    def test_only_action_expert_and_action_projections_are_trainable(self):
        for name in ['action_in_proj.weight', 'action_out_proj.bias', 'time_mlp_in.weight',
                     'llm.layers.0.attn.q_proj.1.weight', 'llm.layers.17.mlps.1.gate_proj.weight',
                     'llm.layers.3.pre_attention_norms.1.dense.weight', 'llm.final_norms.1.scale']:
            self.assertTrue(action_parameter(name), name)
        for name in ['img.head.weight', 'llm.embedder.weight', 'llm.layers.0.attn.q_proj.0.weight',
                     'llm.layers.17.mlps.0.gate_proj.weight', 'llm.final_norms.0.scale', 'rlt_module.weight']:
            self.assertFalse(action_parameter(name), name)


if __name__ == '__main__':
    unittest.main()
