from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from vla_adapt.evaluation import main as evaluate, run_episode
from vla_adapt.provenance import file_digest, write_json
from vla_adapt.rollout_diagnostics import (
    DISTANCES, EVENTS, SNAPSHOT_TICKS, compare_replay, gripper_summary, inspect_saved,
    summarize_task_trace, task_snapshot,
)


def trace_rows():
    rows, before = [], [[0.] * 7 + [.04, .04]]
    for tick, (gripper, width) in enumerate([(-1.2, 0.), (-1.1, 0.), (1.1, .04)], 1):
        after = [[0.] * 7 + [width / 2, width / 2]]
        raw = [0.] * 7 + [gripper]
        rows.append({'tick': tick, 'previous_state': before, 'final_state': after,
                     'issued_action': [raw], 'controller_input': [[max(-1, min(1, x)) for x in raw]],
                     'clipped_action_values': 1})
        before = after
    return rows


class DiagnosticsTests(unittest.TestCase):
    def test_gripper_analysis_distinguishes_command_clipping_from_finger_position(self):
        result = gripper_summary(trace_rows(), [.014, .014])
        self.assertEqual(result['gripper_clips_below'], 2)
        self.assertEqual(result['gripper_clips_above'], 1)
        self.assertEqual(result['closing_clips_with_previous_width_under_1mm'], 1)
        self.assertEqual(result['post_step_width_under_1mm_ticks'], 2)
        self.assertEqual(result['first_width_under_1mm_tick'], 1)
        self.assertEqual(result['previous_finger1_below_train_q01_ticks'], 2)
        self.assertEqual(result['final_finger_separation_m'], .04)
        self.assertAlmostEqual(result['max_gripper_command_excess'], .2)

    def test_task_events_are_independent_and_current_occupancy_is_not_ever_true(self):
        rows = []
        for tick in range(1, 4):
            info = {key: False for key in EVENTS}
            info.update({key: .04 / tick for key in DISTANCES})
            info['prealigned_current'] = tick == 1
            info['is_grasped_current'] = tick == 2
            original = dict(info)
            rows.append({'tick': tick, 'task_diagnostics': task_snapshot(info)})
            self.assertEqual(info, original)
        rows[1]['observation_snapshot'] = {'main_image': 'tick_002.png'}
        result = summarize_task_trace(rows)
        self.assertEqual(result['event_first_tick']['prealigned_current'], 1)
        self.assertEqual(result['event_first_tick']['is_grasped_current'], 2)
        self.assertEqual(result['event_tick_count']['is_grasped_current'], 1)
        self.assertIsNone(result['event_first_tick']['consecutive_grasp_current'])
        self.assertFalse(result['final']['is_grasped_current'])
        self.assertAlmostEqual(result['minimum_distance_m']['tcp_peg_dist'], .04 / 3)
        self.assertNotIn('peg_head_hole_x', result['minimum_distance_m'])
        self.assertEqual(result['snapshot_ticks'], [2])

    def test_instrumented_episode_preserves_actions_stop_tick_and_reward(self):
        class Env:
            def __init__(self):
                self.commands = []

            def step(self, command, auto_reset):
                self.commands.append(command)
                tick = len(self.commands)
                info = {key: False for key in EVENTS}
                info.update({key: .1 for key in DISTANCES})
                info.update(success=tick == 3, success_current=tick == 3,
                            is_grasped_current=tick >= 2)
                return tick, float(tick == 3), tick == 3, False, info

        results = []
        for enabled in (False, True):
            env, rows = Env(), []
            def record(row, before, after, issued, command, info):
                if enabled:
                    row['task_diagnostics'] = task_snapshot(info)
                rows.append(row)
            result, endpoint = run_episode(env, 0, lambda obs: [(i, i) for i in range(10)],
                deadline=300, cutoff=300, gamma=.99, record_step=record)
            results.append((result, endpoint, env.commands))
            if enabled:
                self.assertEqual(summarize_task_trace(rows)['event_first_tick']['is_grasped_current'], 2)
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[1][2], [0, 1, 2])

    def test_dry_run_labels_selected_failures_and_preserves_default_cases(self):
        for options, purpose, seeds in [([], 'validation', [200000, 200001]),
                                        (['--failure-diagnosis'], 'failure_diagnosis', [200000, 200009])]:
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / 'output'
                stream = io.StringIO()
                with redirect_stdout(stream):
                    evaluate(['--rlinf', 'unused', '--checkpoint', 'unused', '--output', str(output),
                              '--dry-run'] + options)
                plan = json.loads(stream.getvalue())
                self.assertEqual(plan['purpose'], purpose)
                self.assertEqual(plan['environment_seeds'], seeds)
                self.assertEqual(plan['max_control_ticks'], 610)
                self.assertEqual(plan['diagnostic_snapshot_ticks'], SNAPSHOT_TICKS if options else [])
                self.assertFalse(output.exists())

    def test_saved_analysis_reads_traces_and_records_input_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root, rows = Path(directory), trace_rows()
            norm = Path('manifests/insertion_train_norm_stats.json')
            for label in ['base', 'evaluation-500', 'evaluation-1000']:
                path = root / label / 'validation_000/ticks.jsonl'
                path.parent.mkdir(parents=True)
                path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                write_json(root / label / 'validation.json', {
                    'status': 'passed', 'test_episodes_run': 0,
                    'manifest_sha256': {str(norm): file_digest(norm)},
                    'episodes': [{'episode_id': 'validation_000', 'environment_seed': 200000,
                        'control_ticks': 3, 'clipped_action_values': 3,
                        'initial_observation': {'state': rows[0]['previous_state']},
                        'endpoint_observation': {'state': rows[-1]['final_state']}}]})
            result = inspect_saved(root)
            self.assertEqual(len(result['input_sha256']), 7)
            self.assertEqual(result['policies']['evaluation-1000']['totals']['closing_clips_with_previous_width_under_1mm'], 1)

    def test_replay_parity_matches_by_seed_and_rejects_changed_action(self):
        with tempfile.TemporaryDirectory() as directory:
            original, replay = Path(directory) / 'original', Path(directory) / 'replay'
            task = {**{key: False for key in EVENTS}, **{key: .1 for key in DISTANCES}}
            for label in ['base', 'evaluation-500', 'evaluation-1000']:
                for root in [original, replay]:
                    episodes = []
                    for seed, index in [(200000, 0), (200009, 9 if root == original else 1)]:
                        episode_id = f'validation_{index:03d}'
                        case = root / label / episode_id
                        case.mkdir(parents=True)
                        rows = trace_rows()
                        if root == replay:
                            for row in rows:
                                row['task_diagnostics'] = task
                        (case / 'ticks.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
                        for name in ['initial-main.png', 'initial-wrist.png', 'final-main.png', 'final-wrist.png']:
                            (case / name).write_bytes(b'fixed fixture image bytes')
                        episodes.append({'environment_seed': seed, 'episode_id': episode_id, 'control_ticks': 3,
                            'initial_observation': {'main_image': 'initial-main.png', 'wrist_image': 'initial-wrist.png'},
                            'endpoint_observation': {'main_image': 'final-main.png', 'wrist_image': 'final-wrist.png'}})
                    write_json(root / label / 'validation.json', {'status': 'passed', 'test_episodes_run': 0,
                        'weights_sha256': 'base', 'manifest_sha256': {}, 'packages': {},
                        'upstream': {'commit': 'pinned'}, 'total_control_ticks': 12, 'episodes': episodes,
                        'plan': {'purpose': 'failure_diagnosis' if root == replay else 'validation',
                            'environment_seeds': [200000, 200009], 'policy': label,
                            'deadline_ticks': 300, 'gamma_per_tick': .99, 'policy_seed_offset': 1000000}})
            result = compare_replay(original, replay)
            self.assertEqual(result['status'], 'passed')
            self.assertEqual(len(result['checks']), 6)
            path = replay / 'evaluation-1000/validation_001/ticks.jsonl'
            rows = [json.loads(s) for s in path.read_text().splitlines()]
            rows[0]['issued_action'][0][0] = .01
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            with self.assertRaises(AssertionError):
                compare_replay(original, replay)


if __name__ == '__main__':
    unittest.main()
