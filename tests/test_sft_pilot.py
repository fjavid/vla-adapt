from collections import Counter
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

from vla_adapt.evaluation import main as evaluate
from vla_adapt.provenance import write_json
from vla_adapt.sft_pilot import PLAN_PATH, choose_checkpoint, fixed_training_probe, learning_rate, sample_schedule, summarize
from vla_adapt.training_checkpoint import contract_digest, rng_state, state_digest


class PilotTests(unittest.TestCase):
    def test_schedule_covers_training_episodes_without_crossing_boundaries(self):
        metadata = [{'episode_index': i, 'length': 20} for i in range(5)]
        groups = {'train': [0, 2, 4], 'validation': [1], 'test': [3]}
        schedule = sample_schedule(metadata, groups, 10, 42)
        self.assertEqual(schedule, sample_schedule(metadata, groups, 10, 42))
        self.assertEqual(sorted(Counter(s['episode'] for s in schedule).values()), [3, 3, 4])
        for sample in schedule:
            self.assertIn(sample['episode'], groups['train'])
            self.assertTrue(0 <= sample['frame'] <= 10)
            self.assertEqual(sample['global_index'], 20 * sample['episode'] + sample['frame'])

    def test_learning_rate_matches_warmup_and_cosine_boundaries(self):
        plan = json.loads(PLAN_PATH.read_text())
        self.assertAlmostEqual(learning_rate(1, plan), 5e-7)
        self.assertAlmostEqual(learning_rate(50, plan), 2.5e-5)
        self.assertAlmostEqual(learning_rate(525, plan), 1.375e-5)
        self.assertAlmostEqual(learning_rate(1000, plan), 2.5e-6)

    def test_validation_dry_run_uses_manifest_step_and_ten_fixed_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / 'pin.json', {'step': 500})
            captured = io.StringIO()
            with redirect_stdout(captured):
                evaluate(['--rlinf', 'unused', '--checkpoint', 'unused', '--sft-checkpoint', 'unused',
                          '--sft-manifest', str(root / 'pin.json'), '--validation-episodes', '10',
                          '--output', str(root / 'output'), '--dry-run'])
            plan = json.loads(captured.getvalue())
            self.assertEqual(plan['policy'], 'sft_step_500')
            self.assertEqual(plan['environment_seeds'], list(range(200000, 200010)))
            self.assertEqual(plan['max_control_ticks'], 3010)
            self.assertFalse((root / 'output').exists())

    def test_selection_prefers_success_then_earlier_training_step(self):
        rows = [{'step': 500, 'successes': 2}, {'step': 1000, 'successes': 3}]
        self.assertEqual(choose_checkpoint(rows)['step'], 1000)
        rows[0]['successes'] = 3
        self.assertEqual(choose_checkpoint(list(reversed(rows)))['step'], 500)

    def test_summary_binds_checkpoints_and_distinguishes_selected_from_final(self):
        plan = json.loads(PLAN_PATH.read_text())
        contract = {'plan': plan, 'base_sha256': 'base'}
        digest = contract_digest(contract)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / 'training/contract.json', contract)
            write_json(root / 'training/training.json', {
                'status': 'passed', 'initial_step': 0, 'completed_step': 1000,
                'physical_optimizer_updates': 1000, 'contract_sha256': digest, 'training_probes': {}})
            for step in (0, 500, 1000):
                label = 'base' if step == 0 else f'evaluation-{step}'
                evaluation = {'status': 'passed', 'test_episodes_run': 0, 'weights_sha256': 'base',
                    'manifest_sha256': {'norm': 'fixed'}, 'packages': {'torch': 'fixed'},
                    'plan': {'environment_seeds': plan['validation_seeds'], 'deadline_ticks': 300,
                             'gamma_per_tick': .99, 'policy_seed_offset': 1000000},
                    'total_control_ticks': 3006,
                    'episodes': [{'environment_seed': seed, 'success': i < 3 and step > 0,
                                  'clipped_action_values': 2, 'executed_action_values': 2400}
                                 for i, seed in enumerate(plan['validation_seeds'])]}
                if step:
                    write_json(root / f'training/step-{step}.manifest.json', {'step': step, 'sha256': str(step)})
                    evaluation['sft_loading'] = {'checkpoint_sha256': str(step),
                        'training_contract_sha256': digest, 'training_step': step}
                write_json(root / label / 'validation.json', evaluation)
            with redirect_stdout(io.StringIO()):
                summarize(root)
            result = json.loads((root / 'comparison.json').read_text())
            self.assertEqual(result['selected_step'], 500)
            self.assertEqual(result['final_training_step'], 1000)
            self.assertEqual(result['total_control_ticks'], 9018)
            self.assertTrue(json.loads((root / 'selected_checkpoint.json').read_text())['provisional_pilot_only'])


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('numpy'),
                     'Torch/NumPy run in the Narval runtime')
class TrainingProbeTests(unittest.TestCase):
    def test_fixed_probe_repeats_noise_and_preserves_training_rng(self):
        import torch
        torch.manual_seed(17)
        before = state_digest(rng_state())
        batches = [(torch.ones(3), torch.zeros(3))] * 2
        def model(*, data):
            return (data[0] * torch.randn_like(data[0]) - data[1]).square().mean()
        first = fixed_training_probe(model, batches, 9001)
        second = fixed_training_probe(model, batches, 9001)
        self.assertEqual(first, second)
        self.assertEqual(before, state_digest(rng_state()))


if __name__ == '__main__':
    unittest.main()
