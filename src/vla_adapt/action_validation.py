"""Bounded native transform/controller checks. Run only in the Narval GPU job."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import time

from .gpu_smoke import build_configs
from .provenance import file_digest, read_lock, verify_upstream, write_json
from .smoke import bound_actions, rollout_steps


def check_transforms(observation, checkpoint, norm_path):
    import numpy as np
    import torch
    from openpi import transforms
    from openpi.shared import normalize
    from rlinf.models.embodiment.openpi.modules.model import Observation
    from rlinf.models.embodiment.openpi.transforms.apply import apply_input_transform, apply_output_transform
    from rlinf.models.embodiment.openpi.transforms.pipeline import build_openpi_transforms

    stats = normalize.deserialize_json(norm_path.read_text())
    # Include values beyond the normalization quantiles: these must round-trip
    # without clipping in model coordinates, before applying controller bounds.
    state = np.stack([stats['state'].q01, stats['state'].mean, stats['state'].q99])
    raw = np.stack([stats['actions'].q01, stats['actions'].mean, stats['actions'].q99])
    raw[0, 0] = -1.5
    raw[2, 0] = 1.5
    actions = np.repeat(raw[:, None, :], 10, axis=1)
    inputs, outputs = build_openpi_transforms(str(checkpoint), 'pi05_rlt_maniskill_joint',
                                            {'norm_stats_path': str(norm_path)})
    normalizers = [t for t in inputs if isinstance(t, transforms.Normalize)]
    assert len(normalizers) == 1 and normalizers[0].use_quantiles
    batch = {'observation/state': state, 'actions': actions,
             'observation/image': np.repeat(observation['main_images'].cpu().numpy(), 3, axis=0),
             'observation/wrist_image': np.repeat(observation['wrist_images'].cpu().numpy(), 3, axis=0),
             'prompt': observation['task_descriptions'] * 3}
    processed = apply_input_transform(transforms.compose(inputs), batch)
    assert tuple(processed['state'].shape) == (3, 32)
    assert tuple(processed['actions'].shape) == (3, 10, 32)
    assert not processed['state'][:, 9:].any() and not processed['actions'][:, :, 8:].any()
    assert tuple(processed['tokenized_prompt'].shape) == (3, 200)
    for key, valid in [('base_0_rgb', True), ('left_wrist_0_rgb', True), ('right_wrist_0_rgb', False)]:
        assert tuple(processed['image'][key].shape) == (3, 224, 224, 3)
        assert torch.all(processed['image_mask'][key] == valid)
    native_observation = Observation.from_dict(processed)
    for image in native_observation.images.values():
        assert image.dtype == torch.float32 and float(image.min()) >= -1 and float(image.max()) <= 1
    model_actions = processed['actions'].float().clone()
    model_actions[:, :, 8:] = 123  # Padded model channels must never reach the robot.
    decoded = apply_output_transform(transforms.compose(outputs),
                {'actions': model_actions, 'state': processed['state']}, action_chunk=10)['actions']
    assert tuple(decoded.shape) == (3, 10, 8)
    action_error = float(np.abs(decoded.numpy() - actions).max())
    restored_state = transforms.Unnormalize({'state': stats['state']}, use_quantiles=True)(
        {'state': processed['state'].float().numpy()})['state'][:, :9]
    state_error = float(np.abs(restored_state - state).max())
    assert action_error < 2e-6 and state_error < 2e-6
    clipped = bound_actions(decoded, torch.full((8,), -1.), torch.full((8,), 1.))
    assert np.allclose(clipped.numpy(), np.clip(actions, -1, 1), atol=2e-6, rtol=0)
    return {'action_round_trip_max_error': action_error, 'state_round_trip_max_error': state_error,
            'input_transforms': [type(t).__name__ for t in inputs],
            'output_transforms': [type(t).__name__ for t in outputs],
            'state_shape': list(processed['state'].shape), 'actions_shape': list(model_actions.shape),
            'decoded_shape': list(decoded.shape), 'token_shape': list(processed['tokenized_prompt'].shape),
            'clipping_after_unnormalization_passed': True, 'padded_channels_discarded': True}


def instrument(env, trace):
    original_step = env.step

    def recorded_step(action, auto_reset=True):
        assert len(trace) < 100, 'Validation control-tick budget exceeded'
        # A single-environment reset can rebuild the robot and its controllers.
        arm = env.env.unwrapped.agent.controller.controllers['arm']
        gripper = env.env.unwrapped.agent.controller.controllers['gripper']
        before = arm.qpos.clone()
        result = original_step(action, auto_reset=auto_reset)
        obs, reward, terminated, truncated, _ = result
        trace.append({'action': action.cpu().tolist(), 'arm_before': before.cpu().tolist(),
                      'state': obs['states'].cpu().tolist(),
                      'arm_target': arm._target_qpos.cpu().tolist(),
                      'gripper_target': gripper._target_qpos.cpu().tolist(),
                      'reward': float(reward), 'terminated': bool(terminated), 'truncated': bool(truncated)})
        return result

    env.step = recorded_step


def check_physical_controls(env):
    import torch

    agent = env.env.unwrapped.agent
    controllers = agent.controller.controllers
    arm, gripper = controllers['arm'], controllers['gripper']
    assert list(agent.controller.action_mapping.items()) == [('arm', (0, 7)), ('gripper', (7, 8))]
    assert arm.config.use_delta and not arm.config.use_target and arm.config.normalize_action
    assert not gripper.config.use_delta and gripper.config.normalize_action
    assert arm.config.lower == -0.1 and arm.config.upper == 0.1
    assert gripper.config.lower == -0.01 and gripper.config.upper == 0.04
    positive_checks = []
    for joint in range(7):
        env.reset(seed=0)
        arm = env.env.unwrapped.agent.controller.controllers['arm']
        before = arm.qpos.clone()
        action = torch.zeros((1, 8), device=env.device)
        action[0, joint], action[0, 7] = 0.25, 1.
        _, _, terminated, truncated, _ = env.step(action, auto_reset=False)
        assert not terminated.any() and not truncated.any()
        target_delta = arm._target_qpos - before
        expected = action[:, :7] * 0.1
        assert torch.allclose(target_delta, expected, atol=1e-6, rtol=0), (joint, target_delta, expected)
        movement = float((arm.qpos - before)[0, joint])
        assert movement > 0, f'Joint {joint + 1} did not move positively'
        positive_checks.append({'joint': joint + 1, 'target_delta_rad': float(target_delta[0, joint]),
                                'observed_delta_rad': movement})
    env.reset(seed=0)
    arm = env.env.unwrapped.agent.controller.controllers['arm']
    gripper = env.env.unwrapped.agent.controller.controllers['gripper']
    widths, targets = {}, {}
    for label, command in [('closed', -1.), ('open', 1.)]:
        for _ in range(10):
            action = torch.zeros((1, 8), device=env.device)
            action[0, 7] = command
            _, _, terminated, truncated, _ = env.step(action, auto_reset=False)
            assert not terminated.any() and not truncated.any()
        widths[label] = float(gripper.qpos.sum())
        targets[label] = gripper._target_qpos.cpu().tolist()
        expected = gripper.config.lower if command == -1 else gripper.config.upper
        assert torch.allclose(gripper._target_qpos, torch.full_like(gripper._target_qpos, expected), atol=1e-7)
    assert widths['open'] > widths['closed'] + 0.005
    return {'positive_joints': positive_checks, 'gripper_width_m': widths, 'gripper_targets_m': targets,
            'joint_names': [j.name for j in arm.joints] + [j.name for j in gripper.joints]}


def check_chunk_parity(env, trace, episode_limit):
    import numpy as np
    import torch

    chunk = torch.zeros((1, 10, 8), device=env.device)
    chunk[0, :, 0] = torch.linspace(-0.2, 0.2, 10, device=env.device)
    chunk[0, :, 1] = 0.1
    chunk[0, :, 7] = 1.
    space = env.env.unwrapped.single_action_space
    chunk = bound_actions(chunk, torch.as_tensor(space.low, device=env.device),
                          torch.as_tensor(space.high, device=env.device))
    first_obs, _ = env.reset(seed=0)
    initial_state = first_obs['states'].clone()
    start = len(trace)
    adapter = rollout_steps(env, first_obs, lambda _: list(chunk.unbind(dim=1)), max_ticks=10,
                            record_step=lambda *args: None)
    adapter_trace = trace[start:]
    second_obs, _ = env.reset(seed=0)
    assert torch.allclose(second_obs['states'], initial_state, atol=1e-7, rtol=0)
    start = len(trace)
    observations, rewards, terminals, truncations, _ = env.chunk_step(chunk)
    native_trace = trace[start:]
    expected_ticks = min(10, episode_limit)
    assert len(adapter_trace) == len(native_trace) == adapter['control_ticks'] == expected_ticks
    max_errors = {}
    for key in ('action', 'state', 'arm_before', 'arm_target', 'gripper_target', 'reward'):
        a, b = np.asarray([x[key] for x in adapter_trace]), np.asarray([x[key] for x in native_trace])
        error = float(np.max(np.abs(a - b)))
        assert error < 1e-4, (key, error)
        max_errors[key] = error
    for key in ('terminated', 'truncated'):
        assert [x[key] for x in adapter_trace] == [x[key] for x in native_trace]
    if episode_limit < 10:
        assert adapter['stop_reason'] == 'truncated' and bool(truncations[0, episode_limit - 1])
        assert int(truncations.sum()) == 1 and not terminals.any()
        assert not rewards[:, episode_limit:].any()
        for obs in observations[episode_limit:]:
            assert torch.equal(obs['states'], observations[episode_limit - 1]['states'])
    else:
        assert adapter['stop_reason'] == 'interaction_cap' and not terminals.any() and not truncations.any()
    return {'episode_limit': episode_limit, 'actual_ticks_per_route': expected_ticks,
            'max_errors': max_errors, 'adapter_stop_reason': adapter['stop_reason'],
            'native_returned_slots': len(observations), 'reference_chunk': chunk.cpu().tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rlinf', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--norm-stats', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    native_norm = args.output / 'normalization/norm_stats.json'
    native_norm.parent.mkdir()
    native_norm.write_bytes(args.norm_stats.read_bytes())
    upstream = verify_upstream(args.rlinf, read_lock('upstream.lock.json'))
    sys.path.insert(0, str(args.rlinf.resolve()))
    import torch
    from omegaconf import OmegaConf
    from rlinf.envs.sim.maniskill.maniskill_rlt_env import ManiskillRLTEnv

    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    request = {'rlinf': str(args.rlinf), 'stage': 'simulator', 'seed': 0, 'output': str(args.output)}
    trace, parity = [], []
    report = {'upstream': upstream, 'norm_stats_sha256': file_digest(args.norm_stats),
              'code_sha256': {p: file_digest(Path(__file__).parent / p)
                             for p in ['action_validation.py', 'smoke.py', 'gpu_smoke.py']},
              'packages': {p: importlib.metadata.version(p)
                           for p in ['torch', 'mani_skill', 'sapien', 'rlinf-openpi']}}
    for limit in (500, 3):
        cfg, _ = build_configs(request)
        cfg.init_params.max_episode_steps = limit
        env = ManiskillRLTEnv(cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None)
        try:
            instrument(env, trace)
            obs, _ = env.reset(seed=0)
            base = env.env.unwrapped
            assert base.control_freq == 10 and base.sim_freq == 100
            assert tuple(base.single_action_space.shape) == (8,)
            assert (base.single_action_space.low == -1).all() and (base.single_action_space.high == 1).all()
            if limit == 500:
                write_json(args.output / 'env_config.json', OmegaConf.to_container(cfg, resolve=True))
                report['task'] = env.env.spec.id
                report['transforms'] = check_transforms(obs, args.checkpoint, native_norm.resolve())
                report['physical'] = check_physical_controls(env)
                print('Native transforms and physical controls passed', flush=True)
            parity.append(check_chunk_parity(env, trace, limit))
            print(f'Chunk parity passed with episode limit {limit}', flush=True)
        finally:
            write_json(args.output / 'trace.json', trace)
            write_json(args.output / 'partial.json', report)
            env.env.close()
    report.update(status='passed', control_ticks=len(trace), parity=parity,
                  elapsed_seconds=time.monotonic() - started, training_run=False, weights_loaded=False)
    write_json(args.output / 'trace.json', trace)
    write_json(args.output / 'validation.json', report)
    print(json.dumps({'status': 'passed', 'control_ticks': len(trace), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
