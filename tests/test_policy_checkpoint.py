import copy
import importlib.util
import unittest

from vla_adapt.policy_checkpoint import apply_parameters, check_evaluation_config


class ConfigurationTests(unittest.TestCase):
    def test_only_declared_training_to_evaluation_changes_are_allowed(self):
        training = {'model_path': 'base-hash', 'precision': 'fp32',
                    'openpi': {'task': 'sft', 'embed_dtype': 'fp32', 'eval_seed': 123,
                               'train_expert_only': True, 'action_horizon': 10, 'use_rlt': False},
                    'openpi_data': {'norm_stats_path': 'norm-hash', 'default_prompt': 'insert'}}
        evaluation = copy.deepcopy(training)
        evaluation.update(model_path='/local/base', precision='bf16')
        evaluation['openpi'].update(task='eval', embed_dtype='bf16', eval_seed=None, train_expert_only=False)
        evaluation['openpi_data']['norm_stats_path'] = '/local/norm_stats.json'
        check_evaluation_config(training, evaluation, 'base-hash', 'norm-hash')
        changed = copy.deepcopy(evaluation)
        changed['openpi']['action_horizon'] = 5
        with self.assertRaisesRegex(AssertionError, 'configurations differ'):
            check_evaluation_config(training, changed, 'base-hash', 'norm-hash')
        with self.assertRaisesRegex(AssertionError, 'configurations differ'):
            check_evaluation_config(training, evaluation, 'base-hash', 'different-normalization')


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Torch runs in the Narval runtime')
class PolicyParameterTests(unittest.TestCase):
    def test_action_weights_are_cast_exactly_and_frozen_weights_are_preserved(self):
        import torch
        model = torch.nn.Module()
        model.add_module('img', torch.nn.Linear(2, 2))
        model.add_module('action_in_proj', torch.nn.Linear(2, 2).to(torch.bfloat16))
        model.eval().requires_grad_(False)
        frozen = model.img.weight.detach().clone()
        parameters = {'action_in_proj.weight': torch.tensor([[.12345, .98765], [.45678, .67891]]),
                      'action_in_proj.bias': torch.tensor([.33333, .66667])}
        with self.assertRaisesRegex(AssertionError, 'parameter set differs'):
            apply_parameters(model, {'action_in_proj.weight': parameters['action_in_proj.weight']})
        ledger = apply_parameters(model, parameters)
        self.assertTrue(torch.equal(model.img.weight, frozen))
        self.assertTrue(torch.equal(model.action_in_proj.weight, parameters['action_in_proj.weight'].bfloat16()))
        self.assertTrue(torch.equal(model.action_in_proj.bias, parameters['action_in_proj.bias'].bfloat16()))
        self.assertEqual(sum(v['before'] != v['after'] for v in ledger.values()), 2)
        self.assertEqual(sum(v['loaded_from_sft'] for v in ledger.values()), 2)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
