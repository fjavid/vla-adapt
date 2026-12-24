"""Read-only task measurements and offline analysis of saved action traces."""

import argparse
import json
import math
from pathlib import Path

from .provenance import file_digest, write_json

SNAPSHOT_TICKS = [10, 20, 30, 40, 50, 100, 200, 300]
EVENTS = ['is_grasped_current', 'consecutive_grasp_current',
          'prealigned_current', 'partial_insert_current', 'success_current']
DISTANCES = ['tcp_peg_dist', 'peg_head_goal_yz_dist', 'peg_body_goal_yz_dist',
             'peg_head_hole_x', 'peg_head_hole_abs_y', 'peg_head_hole_abs_z', 'hole_radii']
NEAR_ZERO_WIDTH_M = .001


def task_snapshot(info):
    """Read single-environment native info, without another simulator step."""
    snapshot = {key: bool(info[key]) for key in EVENTS}
    snapshot.update({key: float(info[key]) for key in DISTANCES})
    assert all(math.isfinite(snapshot[key]) for key in DISTANCES)
    return snapshot


def record_task_diagnostics(row, info, snapshot, snapshot_ticks):
    """Attach existing info and, at selected ticks, the post-step observation."""
    row['task_diagnostics'] = task_snapshot(info)
    assert row['task_diagnostics']['success_current'] == row['success']
    if row['tick'] in snapshot_ticks:
        row['observation_snapshot'] = snapshot(f'tick_{row["tick"]:03d}')


def summarize_task_trace(rows):
    """Report events separately: geometric alignment need not follow a grasp."""
    assert rows
    return {
        'event_first_tick': {key: next((row['tick'] for row in rows
                                       if row['task_diagnostics'][key]), None) for key in EVENTS},
        'event_tick_count': {key: sum(row['task_diagnostics'][key] for row in rows) for key in EVENTS},
        'minimum_distance_m': {key: min(row['task_diagnostics'][key] for row in rows)
                               for key in DISTANCES if key not in ['peg_head_hole_x', 'hole_radii']},
        'final': rows[-1]['task_diagnostics'],
        'distance_units': 'metres; peg_head_hole_x is signed in the hole frame',
        'snapshot_ticks': [row['tick'] for row in rows if 'observation_snapshot' in row],
    }


def validate_diagnostic_episode(episode, rows, directory):
    """A complete replay includes reached snapshots and consistent summaries."""
    assert rows and [row['tick'] for row in rows] == list(range(1, episode['control_ticks'] + 1))
    expected = [tick for tick in SNAPSHOT_TICKS if tick <= episode['control_ticks']]
    assert [row['tick'] for row in rows if 'observation_snapshot' in row] == expected, 'Snapshot schedule mismatch'
    for row in rows:
        assert task_snapshot(row['task_diagnostics']) == row['task_diagnostics']
        assert row['task_diagnostics']['success_current'] == row['success']
        if 'observation_snapshot' in row:
            snapshot = row['observation_snapshot']
            assert snapshot['state'] == row['final_state'], 'Snapshot is not the post-step state'
            for view in ['main_image', 'wrist_image']:
                assert (directory / snapshot[view]).is_file(), (row['tick'], view)
    assert episode['failure_diagnosis'] == summarize_task_trace(rows), 'Diagnostic summary mismatch'


def gripper_summary(rows, finger_q01):
    """Finger separation is measured joint position, not a grasp detector."""
    assert rows and [row['tick'] for row in rows] == list(range(1, len(rows) + 1))
    assert all(a['final_state'] == b['previous_state'] for a, b in zip(rows, rows[1:]))
    for row in rows:
        raw, applied = row['issued_action'][0], row['controller_input'][0]
        assert len(raw) == len(applied) == 8
        assert len(row['previous_state'][0]) == len(row['final_state'][0]) == 9
        assert all(math.isfinite(x) for x in raw + applied + row['previous_state'][0] + row['final_state'][0])
        assert applied == [max(-1., min(1., x)) for x in raw]
        assert row['clipped_action_values'] == sum(a != b for a, b in zip(raw, applied))
    below = [row for row in rows if row['issued_action'][0][7] < -1]
    above = [row for row in rows if row['issued_action'][0][7] > 1]
    widths = [sum(row['final_state'][0][7:9]) for row in rows]
    return {
        'ticks': len(rows),
        'clipped_components': sum(row['clipped_action_values'] for row in rows),
        'gripper_clips_below': len(below), 'gripper_clips_above': len(above),
        'closing_clips_with_previous_width_under_1mm': sum(
            sum(row['previous_state'][0][7:9]) < NEAR_ZERO_WIDTH_M for row in below),
        'post_step_width_under_1mm_ticks': sum(w < NEAR_ZERO_WIDTH_M for w in widths),
        'first_width_under_1mm_tick': next((i + 1 for i, w in enumerate(widths) if w < NEAR_ZERO_WIDTH_M), None),
        'previous_finger1_below_train_q01_ticks': sum(row['previous_state'][0][7] < finger_q01[0] for row in rows),
        'previous_finger2_below_train_q01_ticks': sum(row['previous_state'][0][8] < finger_q01[1] for row in rows),
        'final_finger_separation_m': widths[-1],
        'max_gripper_command_excess': max((abs(row['issued_action'][0][7]) - 1 for row in below + above), default=0.),
    }


def inspect_saved(root):
    norm_path = Path('manifests/insertion_train_norm_stats.json')
    norm = json.loads(norm_path.read_text())['norm_stats']
    hashes = {str(norm_path): file_digest(norm_path)}
    result = {'source_root': str(root), 'near_zero_width_threshold_m': NEAR_ZERO_WIDTH_M,
              'training_finger_q01_m': norm['state']['q01'][7:9], 'policies': {}}
    totals = ['ticks', 'clipped_components', 'gripper_clips_below', 'gripper_clips_above',
              'closing_clips_with_previous_width_under_1mm', 'post_step_width_under_1mm_ticks',
              'previous_finger1_below_train_q01_ticks', 'previous_finger2_below_train_q01_ticks']
    for label in ['base', 'evaluation-500', 'evaluation-1000']:
        report_path = root / label / 'validation.json'
        report = json.loads(report_path.read_text())
        assert report['status'] == 'passed' and not report['test_episodes_run']
        assert report['manifest_sha256'][str(norm_path)] == hashes[str(norm_path)]
        hashes[str(report_path)] = file_digest(report_path)
        episodes = []
        for episode in report['episodes']:
            path = root / label / episode['episode_id'] / 'ticks.jsonl'
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            summary = gripper_summary(rows, result['training_finger_q01_m'])
            assert summary['ticks'] == episode['control_ticks']
            assert summary['clipped_components'] == episode['clipped_action_values']
            assert rows[0]['previous_state'] == episode['initial_observation']['state']
            assert rows[-1]['final_state'] == episode['endpoint_observation']['state']
            hashes[str(path)] = file_digest(path)
            episodes.append({'environment_seed': episode['environment_seed'], **summary})
        result['policies'][label] = {'episodes': episodes,
                                   'totals': {key: sum(e[key] for e in episodes) for key in totals}}
    result['input_sha256'] = hashes
    result['limitations'] = ['Finger separation does not establish grasp or contact.',
                            'The original traces lack task-stage metrics and intermediate images.',
                            'Clipping correlation does not identify the cause of failure.']
    return result


def compare_replay(original_root, replay_root):
    """Require existing case behavior and initial/final PNGs to match exactly."""
    checks = []
    total_ticks, images = 0, list(replay_root.rglob('*.png'))
    assert len(images) <= 156
    for label in ['base', 'evaluation-500', 'evaluation-1000']:
        before = json.loads((original_root / label / 'validation.json').read_text())
        after = json.loads((replay_root / label / 'validation.json').read_text())
        assert before['status'] == after['status'] == 'passed'
        assert not before['test_episodes_run'] and not after['test_episodes_run']
        assert after['plan']['purpose'] == 'failure_diagnosis'
        assert after['plan']['diagnostic_snapshot_ticks'] == SNAPSHOT_TICKS
        assert after['plan']['environment_seeds'] == [200000, 200009]
        assert [e['environment_seed'] for e in after['episodes']] == [200000, 200009]
        for key in ['weights_sha256', 'manifest_sha256', 'packages']:
            assert before[key] == after[key], key
        assert before['upstream']['commit'] == after['upstream']['commit']
        assert before.get('sft_loading', {}).get('checkpoint_sha256') == after.get('sft_loading', {}).get('checkpoint_sha256')
        for key in ['policy', 'deadline_ticks', 'gamma_per_tick', 'policy_seed_offset']:
            assert before['plan'][key] == after['plan'][key], key
        total_ticks += after['total_control_ticks']
        original = {e['environment_seed']: e for e in before['episodes']}
        for episode in after['episodes']:
            seed = episode['environment_seed']
            old_episode = original[seed]
            old = original_root / label / old_episode['episode_id']
            new = replay_root / label / episode['episode_id']
            old_rows = [json.loads(s) for s in (old / 'ticks.jsonl').read_text().splitlines()]
            new_rows = [json.loads(s) for s in (new / 'ticks.jsonl').read_text().splitlines()]
            assert len(old_rows) == len(new_rows) == episode['control_ticks']
            validate_diagnostic_episode(episode, new_rows, new)
            for old_row, new_row in zip(old_rows, new_rows):
                comparable = {k: v for k, v in new_row.items()
                              if k not in ['task_diagnostics', 'observation_snapshot']}
                assert old_row == comparable, (label, seed, old_row['tick'])
            for endpoint in ['initial_observation', 'endpoint_observation']:
                for view in ['main_image', 'wrist_image']:
                    assert file_digest(old / old_episode[endpoint][view]) == file_digest(new / episode[endpoint][view]), (label, seed, endpoint, view)
            checks.append({'policy': label, 'environment_seed': seed, 'ticks': len(new_rows),
                           'trace_fields_equal': True, 'initial_final_pngs_equal': True,
                           'original_trace_sha256': file_digest(old / 'ticks.jsonl'),
                           'diagnostic_trace_sha256': file_digest(new / 'ticks.jsonl')})
    assert total_ticks <= 1830
    return {'status': 'passed', 'original_root': str(original_root), 'replay_root': str(replay_root),
            'checks': checks, 'total_control_ticks': total_ticks, 'png_files': len(images),
            'purpose': 'exploratory diagnosis; no training or new performance estimate'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replay', type=Path, help='Compare this diagnostic replay to --root instead of analyzing gripper traces')
    args = parser.parse_args()
    assert not args.output.exists(), 'Use a new analysis output path'
    result = compare_replay(args.root, args.replay) if args.replay else inspect_saved(args.root)
    write_json(args.output, result)
    summary = result if args.replay else {label: row['totals'] for label, row in result['policies'].items()}
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
