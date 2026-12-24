"""Single-environment, finite-task evaluation without automatic reset."""

import argparse
import csv
import json
from pathlib import Path


def discounted_return(rewards, gamma):
    return sum(gamma ** i * reward for i, reward in enumerate(rewards))


def write_episode_csv(path, episodes, plan):
    fields = ['purpose', 'policy', 'episode_id', 'environment_seed', 'policy_seed',
              'control_ticks', 'policy_calls', 'success', 'stop_reason', 'reward_sum',
              'discounted_return', 'completion_ticks', 'clipped_action_values', 'executed_action_values']
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows({**episode, 'purpose': plan['purpose'], 'policy': plan['policy']}
                         for episode in episodes)


def run_episode(env, observation, propose, *, deadline, cutoff, gamma, record_step):
    """The cutoff limits collection; only task endings suppress bootstrapping."""
    assert deadline > 0 and cutoff > 0
    rewards, calls = [], 0
    while len(rewards) < min(deadline, cutoff):
        actions = propose(observation)
        assert len(actions) > 0
        calls += 1
        for issued, command in actions:
            previous = observation
            observation, native_reward, native_term, native_trunc, info = env.step(command, auto_reset=False)
            tick = len(rewards) + 1
            success = bool(info['success'])
            # A native timeout before our declared deadline would be a different task.
            assert not bool(native_trunc) or tick >= deadline
            reward = float(success)
            assert float(native_reward) == reward, 'Native reward differs from sparse success'
            reason = ('success' if success else 'failure' if bool(native_term)
                      else 'deadline' if tick >= deadline else 'collection_cutoff' if tick >= cutoff else None)
            terminal = reason in ('success', 'failure')
            truncated = reason in ('deadline', 'collection_cutoff')
            bootstrap = reason not in ('success', 'failure', 'deadline')
            row = {'tick': tick, 'reward': reward, 'native_reward': float(native_reward),
                   'native_terminated': bool(native_term), 'native_truncated': bool(native_trunc),
                   'success': success, 'terminated': terminal, 'truncated': truncated,
                   'horizon_exhausted': reason == 'deadline', 'bootstrap_allowed': bootstrap,
                   'remaining_task_ticks': max(0, deadline - tick), 'end_reason': reason}
            record_step(row, previous, observation, issued, command, info)
            rewards.append(reward)
            if reason is not None:
                return {'control_ticks': tick, 'policy_calls': calls, 'success': success,
                        'stop_reason': reason, 'task_complete': reason != 'collection_cutoff',
                        'reward_sum': sum(rewards), 'discounted_return': discounted_return(rewards, gamma),
                        'bootstrap_allowed': bootstrap, 'completion_ticks': tick if success else None}, observation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rlinf', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sft-checkpoint', type=Path, help='Action-expert checkpoint identified by --sft-manifest')
    parser.add_argument('--sft-manifest', type=Path, default=Path('manifests/insertion_sft_smoke_checkpoint.json'))
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument('--validation-episodes', type=int, default=2)
    cases.add_argument('--failure-diagnosis', action='store_true',
                       help='Inspect existing validation cases 200000/200009 with task metrics and extra images')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    seeds = json.loads(Path('manifests/insertion_online_seeds.json').read_text())
    contract = json.loads(Path('manifests/insertion_reward_contract.json').read_text())
    groups = list(seeds['splits'].values()) + [seeds['diagnostic_seeds']]
    values = [seed for group in groups for seed in group]
    assert len(values) == len(set(values))
    assert 1 <= args.validation_episodes <= len(seeds['splits']['validation'])
    environment_seeds = (seeds['splits']['validation'][:args.validation_episodes]
                         if not args.failure_diagnosis else [200000, 200009])
    assert set(environment_seeds) <= set(seeds['splits']['validation'])
    from .rollout_diagnostics import SNAPSHOT_TICKS
    pin = json.loads(args.sft_manifest.read_text()) if args.sft_checkpoint else None
    plan = {'split': 'validation', 'environment_seeds': environment_seeds,
            'purpose': 'failure_diagnosis' if args.failure_diagnosis else 'validation',
            'diagnostic_snapshot_ticks': SNAPSHOT_TICKS if args.failure_diagnosis else [],
            'policy_seed_offset': seeds['policy_seed_offset'], 'deadline_ticks': contract['deadline_ticks'],
            'gamma_per_tick': contract['gamma_per_tick'],
            'max_control_ticks': len(environment_seeds) * contract['deadline_ticks'] + 10,
            'diagnostic_seeds': seeds['diagnostic_seeds'], 'test_episodes_run': 0,
            'policy': f'sft_step_{pin["step"]}' if pin else 'pi05_base',
            'sft_checkpoint': str(args.sft_checkpoint) if args.sft_checkpoint else None,
            'sft_manifest': str(args.sft_manifest) if pin else None}
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    from .evaluation_gpu import run
    run(args, plan)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
