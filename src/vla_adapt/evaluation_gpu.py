"""Narval frozen-policy evaluation and separately labeled native fixtures."""

import csv
import importlib.metadata
import json
from pathlib import Path
import sys
import time

from .evaluation import run_episode
from .gpu_smoke import build_configs
from .policy_checkpoint import load_policy_checkpoint
from .provenance import file_digest, read_lock, verify_upstream, write_json
from .rollout_diagnostics import summarize_task_trace, task_snapshot
from .smoke import bound_actions


def run(args, plan):
    started = time.monotonic()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    lock = read_lock('upstream.lock.json')
    upstream = verify_upstream(args.rlinf, lock)
    weight_hash = file_digest(args.checkpoint / 'model.safetensors')
    assert weight_hash == lock['base_checkpoint']['converted_weights_sha256']
    norm = (output / 'normalization/norm_stats.json').resolve()
    norm.parent.mkdir()
    norm.write_bytes(Path('manifests/insertion_train_norm_stats.json').read_bytes())
    sys.path.insert(0, str(args.rlinf.resolve()))
    import torch
    from omegaconf import OmegaConf
    from PIL import Image
    from rlinf.envs.sim.maniskill.maniskill_rlt_env import ManiskillRLTEnv
    from rlinf.models.embodiment.openpi import get_model

    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    request = {'rlinf': str(args.rlinf), 'stage': 'model', 'seed': 0, 'output': str(output),
               'checkpoint': str(args.checkpoint), 'checkpoint_kind': 'base', 'norm_stats': str(norm)}
    cfg, model_cfg = build_configs(request)
    cfg.init_params.max_episode_steps = cfg.max_episode_steps = plan['deadline_ticks']
    model_cfg.openpi.eval_seed = None  # Each episode supplies its own generator.
    write_json(output / 'model_config.json', OmegaConf.to_container(model_cfg, resolve=True))
    write_json(output / 'env_config.json', OmegaConf.to_container(cfg, resolve=True))
    paths = ['manifests/insertion_online_seeds.json', 'manifests/insertion_reward_contract.json',
             'manifests/insertion_train_norm_stats.json', 'manifests/insertion_action_contract.json']
    report = {'status': 'running', 'plan': plan, 'upstream': upstream, 'weights_sha256': weight_hash,
              'manifest_sha256': {p: file_digest(p) for p in paths},
              'code_sha256': {p: file_digest(Path(__file__).parent / p)
                             for p in ['evaluation.py', 'evaluation_gpu.py', 'gpu_smoke.py',
                                       'policy_checkpoint.py', 'learner_probe.py', 'training_checkpoint.py',
                                       'rollout_diagnostics.py']},
              'packages': {p: importlib.metadata.version(p) for p in ['torch', 'mani_skill', 'sapien', 'rlinf-openpi']},
              'diagnostics': [], 'episodes': [], 'training_run': False, 'test_episodes_run': 0}
    write_json(output / 'progress.json', report)
    used_ticks = 0

    def episode(env, obs, *, label, seed, deadline, cutoff, propose, owner, policy_seed=None):
        nonlocal used_ticks
        assert used_ticks + min(deadline, cutoff) <= plan['max_control_ticks']
        directory = output / label
        directory.mkdir()

        def snapshot(observation, label):
            for key in ['main_images', 'wrist_images']:
                Image.fromarray(observation[key][0].cpu().numpy()).save(directory / f'{label}_{key}.png')
            return {'state': observation['states'].cpu().tolist(),
                    'main_image': f'{label}_main_images.png', 'wrist_image': f'{label}_wrist_images.png'}

        initial = snapshot(obs, 'initial')
        clipped_values = 0
        diagnostic_rows = []
        with (directory / 'ticks.jsonl').open('w') as trace:
            def record(row, before, after, issued, command, info):
                nonlocal used_ticks, clipped_values
                used_ticks += 1
                clipped = int((issued != command).sum())
                clipped_values += clipped
                for key in ['intervene_flag', 'rlt_switch_flags']:
                    assert not torch.as_tensor(info.get(key, False)).any(), key
                row.update(previous_state=before['states'].cpu().tolist(),
                           final_state=after['states'].cpu().tolist(),
                           issued_action=issued.cpu().tolist(), controller_input=command.cpu().tolist(),
                           action_owner=owner, expert_takeover=False, clipped_action_values=clipped)
                if plan['purpose'] == 'failure_diagnosis' and owner != 'diagnostic_fixture':
                    row['task_diagnostics'] = task_snapshot(info)
                    assert row['task_diagnostics']['success_current'] == row['success']
                    if row['tick'] in plan['diagnostic_snapshot_ticks']:
                        row['observation_snapshot'] = snapshot(after, f'tick_{row["tick"]:03d}')
                    diagnostic_rows.append(row)
                trace.write(json.dumps(row) + '\n')
            result, endpoint = run_episode(env, obs, propose, deadline=deadline, cutoff=cutoff,
                                           gamma=plan['gamma_per_tick'], record_step=record)
        result.update(episode_id=label, environment_seed=seed, policy_seed=policy_seed,
                      deadline_ticks=deadline, collection_cap_ticks=cutoff, action_owner=owner,
                      clipped_action_values=clipped_values, executed_action_values=8 * result['control_ticks'],
                      initial_observation=initial, endpoint_observation=snapshot(endpoint, 'endpoint'))
        if diagnostic_rows:
            result['failure_diagnosis'] = summarize_task_trace(diagnostic_rows)
        write_json(directory / 'episode.json', result)
        return result

    def zero_chunk(obs):
        action = torch.zeros((1, 8), device='cuda:0')
        action[0, 7] = 1
        return [(action, action)] * 10

    for name, seed, deadline, cutoff in [
        ('native_deadline', plan['diagnostic_seeds'][0], 3, 10),
        ('collection_cutoff', plan['diagnostic_seeds'][1], 300, 2),
        ('arranged_success', plan['diagnostic_seeds'][2], 300, 1),
    ]:
        diagnostic_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        diagnostic_cfg.init_params.max_episode_steps = diagnostic_cfg.max_episode_steps = deadline
        env = ManiskillRLTEnv(diagnostic_cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None)
        try:
            obs, _ = env.reset(seed=seed)
            if name == 'arranged_success':
                base = env.env.unwrapped
                base.peg.set_pose(base.goal_pose)
                base.peg.set_linear_velocity(torch.zeros((1, 3), device=env.device))
                base.peg.set_angular_velocity(torch.zeros((1, 3), device=env.device))
                base.scene._gpu_apply_all()
                base.scene._gpu_fetch_all()
                assert bool(base.evaluate()['success'])
                obs = env._wrap_obs(base.get_obs(), infos=base.get_info())
            result = episode(env, obs, label=name, seed=seed, deadline=deadline, cutoff=cutoff,
                             propose=zero_chunk, owner='diagnostic_fixture')
            expected = {'native_deadline': 'deadline', 'collection_cutoff': 'collection_cutoff', 'arranged_success': 'success'}[name]
            assert result['stop_reason'] == expected, result
            report['diagnostics'].append(result)
            write_json(output / 'progress.json', report)
            print(f'Diagnostic passed: {name}', flush=True)
        finally:
            env.env.close()

    torch.cuda.reset_peak_memory_stats()
    load_started = time.monotonic()
    model = get_model(model_cfg).eval().requires_grad_(False).to('cuda:0')
    torch.cuda.synchronize()
    report['model_load_seconds'] = time.monotonic() - load_started
    report['all_parameters_frozen'] = all(not p.requires_grad for p in model.parameters())
    assert report['all_parameters_frozen']
    env = ManiskillRLTEnv(cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None)
    try:
        space = env.env.unwrapped.single_action_space
        low, high = torch.as_tensor(space.low, device=env.device), torch.as_tensor(space.high, device=env.device)
        for index, seed in enumerate(plan['environment_seeds']):
            policy_seed = seed + plan['policy_seed_offset']
            rng = torch.Generator(device='cuda:0').manual_seed(policy_seed)
            inference_times = []
            obs, _ = env.reset(seed=seed)
            first_sft_action = None
            if args.sft_checkpoint and index == 0:
                def paired_prediction():
                    with torch.inference_mode():
                        action, _ = model.predict_action_batch(obs, mode='eval', rng=
                            torch.Generator(device='cuda:0').manual_seed(policy_seed))
                    assert tuple(action.shape) == (1, 10, 8) and torch.isfinite(action).all()
                    return action

                base_action = paired_prediction()
                load_started = time.monotonic()
                assert model.embed_dtype == torch.bfloat16
                report['sft_loading'], ledger = load_policy_checkpoint(
                    args.sft_checkpoint, model, OmegaConf.to_container(model_cfg, resolve=True),
                    weight_hash, upstream['commit'], args.sft_manifest)
                torch.cuda.synchronize()
                report['sft_loading']['seconds'] = time.monotonic() - load_started
                write_json(output / 'sft_parameter_checks.json', ledger)
                first_sft_action = paired_prediction()
                difference = float((first_sft_action - base_action).abs().max())
                assert difference > 0, 'Updated weights did not change the paired prediction'
                report['paired_prediction'] = {
                    'environment_seed': seed, 'policy_seed': policy_seed,
                    'base_action': base_action.cpu().tolist(), 'sft_action': first_sft_action.cpu().tolist(),
                    'max_absolute_difference': difference, 'extra_control_ticks': 0}
                write_json(output / 'progress.json', report)

            def propose(observation):
                torch.cuda.synchronize()
                begin = time.monotonic()
                with torch.inference_mode():
                    raw, _ = model.predict_action_batch(observation, mode='eval', rng=rng)
                torch.cuda.synchronize()
                if first_sft_action is not None and not inference_times:
                    assert torch.equal(raw, first_sft_action), 'First rollout proposal differs from the loaded-policy check'
                    report['paired_prediction']['first_rollout_proposal_exact'] = True
                inference_times.append(time.monotonic() - begin)
                assert tuple(raw.shape) == (1, 10, 8) and torch.isfinite(raw).all()
                raw = raw.to(env.device)
                command = bound_actions(raw, low, high)
                assert torch.all(command >= low) and torch.all(command <= high)
                return [(raw[:, i], command[:, i]) for i in range(10)]

            result = episode(env, obs, label=f'validation_{index:03d}', seed=seed,
                             deadline=plan['deadline_ticks'], cutoff=plan['deadline_ticks'],
                             propose=propose, owner=f'frozen_{plan["policy"]}',
                             policy_seed=policy_seed)
            result['inference_seconds'] = inference_times
            report['episodes'].append(result)
            write_json(output / 'progress.json', report)
            print(f'Validation seed {seed}: {result["stop_reason"]}, {result["control_ticks"]} ticks', flush=True)
    finally:
        env.env.close()
    fields = ['episode_id', 'environment_seed', 'policy_seed', 'control_ticks', 'policy_calls',
              'success', 'stop_reason', 'reward_sum', 'discounted_return', 'completion_ticks',
              'clipped_action_values', 'executed_action_values']
    with (output / 'episodes.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(report['episodes'])
    report.update(status='passed', total_control_ticks=used_ticks,
                  elapsed_seconds=time.monotonic() - started,
                  torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  scope=('Selected existing validation failures; exploratory diagnosis, not a new performance estimate'
                         if plan['purpose'] == 'failure_diagnosis' else
                         f'{len(report["episodes"])} nominal validation episodes from one policy, not a full M1 or final study'))
    write_json(output / 'validation.json', report)
    print(json.dumps({'status': 'passed', 'control_ticks': used_ticks, 'output': str(output)}))
