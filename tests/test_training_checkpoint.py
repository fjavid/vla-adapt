import importlib.util
from pathlib import Path
import random
import tempfile
import unittest

from vla_adapt.sft_smoke import select_windows
from vla_adapt.training_checkpoint import load_checkpoint, rng_state, save_checkpoint, state_digest


class SelectionTests(unittest.TestCase):
    def test_complete_windows_use_only_original_training_indices(self):
        metadata = [{'episode_index': i, 'length': 20} for i in range(20)]
        groups = {'train': list(range(1, 17)), 'validation': [0, 17], 'test': [18, 19]}
        samples = select_windows(metadata, groups)
        self.assertEqual([s['episode'] for s in samples], groups['train'])
        self.assertEqual([s['global_index'] for s in samples], [20 * i + 5 for i in groups['train']])
        self.assertTrue(all(s['frame'] == 5 for s in samples))


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('numpy'),
                     'Torch/NumPy run in the Narval runtime')
class CheckpointTests(unittest.TestCase):
    def test_fresh_model_resume_preserves_adam_rng_and_rejects_changed_contract(self):
        import numpy as np
        import torch

        def build():
            model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 1))
            model[0].requires_grad_(False)
            return model, torch.optim.AdamW(model[1].parameters(), lr=.01)

        def update(model, optimizer):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(torch.randn(2, 3)) - random.random() - float(np.random.rand())).square().mean()
            loss.backward()
            optimizer.step()
            return float(loss)

        random.seed(3)
        np.random.seed(3)
        torch.manual_seed(3)
        model, optimizer = build()
        frozen = {k: v.clone() for k, v in model[0].state_dict().items()}
        update(model, optimizer)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'step-1.pt'
            contract = {'base': 'toy', 'data': 'train', 'optimizer': 'AdamW'}
            save_checkpoint(path, model, optimizer, 1, contract)
            expected_loss = update(model, optimizer)
            expected_model = state_digest(model.state_dict())
            expected_optimizer = state_digest(optimizer.state_dict())
            expected_rng = state_digest(rng_state())
            restored, restored_optimizer = build()
            restored[0].load_state_dict(frozen)
            with self.assertRaisesRegex(AssertionError, 'Resume contract differs'):
                load_checkpoint(path, restored, restored_optimizer, {**contract, 'data': 'changed'})
            step = load_checkpoint(path, restored, restored_optimizer, contract)
            self.assertEqual(step, 1)
            self.assertEqual(update(restored, restored_optimizer), expected_loss)
            self.assertEqual(state_digest(restored.state_dict()), expected_model)
            self.assertEqual(state_digest(restored_optimizer.state_dict()), expected_optimizer)
            self.assertEqual(state_digest(rng_state()), expected_rng)


if __name__ == '__main__':
    unittest.main()
