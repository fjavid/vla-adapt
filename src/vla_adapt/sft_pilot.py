"""Bounded action-expert SFT over the complete frozen training partition."""

import argparse
from collections import Counter
import dataclasses
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time

from .demonstrations import read_jsonl, verify_source_file
from .gpu_smoke import build_configs
from .learner_probe import action_parameter, measure, parameter_hashes
from .loader_validation import partition_indices
from .provenance import file_digest, read_lock, verify_upstream, write_json
from .training_checkpoint import contract_digest, load_checkpoint, restore_rng, rng_state, save_checkpoint, state_digest

PLAN_PATH = Path('manifests/insertion_sft_pilot_plan.json')


def sample_schedule(metadata, groups, updates, seed):
    _, bounds = partition_indices(metadata, groups)
    generator = random.Random(seed)
    schedule = []
    while len(schedule) < updates:
        order = list(groups['train'])
        generator.shuffle(order)
        for episode in order:
            start, end = bounds[episode]
            assert end - start >= 10
            frame = generator.randrange(end - start - 9)
            schedule.append({'episode': episode, 'frame': frame, 'global_index': start + frame})
            if len(schedule) == updates:
                break
    return schedule


def learning_rate(update, plan):
    assert 1 <= update <= plan['updates']
    peak = plan['optimizer']['lr']
    warmup = plan['warmup_updates']
    if update <= warmup:
        return peak * update / warmup
    progress = (update - warmup) / (plan['updates'] - warmup)
    floor = plan['final_learning_rate']
    return floor + .5 * (peak - floor) * (1 + math.cos(math.pi * progress))


def fixed_training_probe(model, batches, seed):
    import torch
    saved = rng_state()
    digest = state_digest(saved)
    torch.manual_seed(seed)
    with torch.no_grad():
        losses = [float(model(data=batch)) for batch in batches]
    assert all(math.isfinite(loss) for loss in losses)
    restore_rng(saved)
    assert state_digest(rng_state()) == digest
    return {'mean_loss': statistics.mean(losses), 'losses': losses, 'seed': seed,
            'rng_preserved': True, 'optimizer_updates': 0, 'split': 'train'}


def checkpoint_pin(path, record, contract):
    return {'format': contract['format'], 'source_job': os.environ.get('SLURM_JOB_ID'),
            'source_path': str(path), 'selection': 'predeclared pilot interval; not yet validation-selected',
            'step': record['step'], 'bytes': record['bytes'], 'sha256': record['sha256'],
            'contract_sha256': record['contract_sha256'],
            'parameters_sha256': record['state_sha256']['parameters'],
            'base_sha256': contract['base_sha256'], 'upstream_commit': contract['upstream_commit']}


def run(args):
    plan = json.loads(PLAN_PATH.read_text())
    if args.dry_run:
        print(json.dumps({**plan, 'output': str(args.output),
                          'resume': str(args.resume) if args.resume else None}, indent=2))
        return
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'plan.json', plan)
    lock = read_lock('upstream.lock.json')
    upstream = verify_upstream(args.rlinf, lock)
    weight_path = args.checkpoint / 'model.safetensors'
    weight_hash = file_digest(weight_path)
    assert weight_hash == lock['base_checkpoint']['converted_weights_sha256']
    paths = [Path('manifests') / name for name in [
        'insertion_demonstrations_source.json', 'insertion_demonstrations_split.json',
        'insertion_train_norm_stats.json', 'insertion_action_contract.json',
        'insertion_online_seeds.json', 'insertion_reward_contract.json']] + [PLAN_PATH]
    source, split = [json.loads(p.read_text()) for p in paths[:2]]
    assert split['source_manifest_sha256'] == file_digest(paths[0])
    seeds = json.loads(paths[4].read_text())
    assert plan['validation_seeds'] == seeds['splits']['validation'][:10]
    root = args.dataset.resolve()
    for entry in source['files']:
        verify_source_file(root / entry['path'], entry)
    metadata = read_jsonl(root / 'meta/episodes.jsonl')
    samples = sample_schedule(metadata, split['episodes'], plan['updates'], plan['seed'])
    counts = Counter(s['episode'] for s in samples)
    coverage = {str(ep): counts[ep] for ep in split['episodes']['train']}
    assert min(coverage.values()) >= plan['updates'] // len(coverage)
    assert set(s['episode'] for s in samples) == set(split['episodes']['train'])
    native_norm = (args.output / 'normalization/norm_stats.json').resolve()
    native_norm.parent.mkdir()
    native_norm.write_bytes(paths[2].read_bytes())
    sys.path.insert(0, str(args.rlinf.resolve()))
    import numpy as np
    import torch
    from openpi.shared import normalize
    from openpi.training import data_loader
    from omegaconf import OmegaConf
    from rlinf.models.embodiment.openpi import get_model
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    config = get_openpi_config('pi05_rlt_maniskill_joint', repo_id=str(root),
                              data_kwargs={'norm_stats_path': str(native_norm)})
    data_config = config.data.create(config.assets_dirs, config.model)
    frozen = normalize.deserialize_json(paths[2].read_text())
    for key in ('state', 'actions'):
        for field in ('mean', 'std', 'q01', 'q99'):
            assert np.array_equal(getattr(data_config.norm_stats[key], field), getattr(frozen[key], field))
    dataset = data_loader.create_torch_dataset(data_config, 10, config.model)
    selected = torch.utils.data.Subset(dataset, [s['global_index'] for s in samples])
    for i, sample in enumerate(samples):
        raw = selected[i]
        assert int(raw['episode_index']) == sample['episode'] and int(raw['frame_index']) == sample['frame']
        assert int(raw['index']) == sample['global_index'] and not raw['actions_is_pad'].any()
    transformed = data_loader.transform_dataset(selected, data_config)
    loader = data_loader.TorchDataLoader(transformed, local_batch_size=1, num_batches=plan['updates'],
                                        num_workers=0, shuffle=False, framework='pytorch')
    # This fixed pilot caches ~1.8 GiB of deterministic CPU inputs before restoring RNG.
    batches = []
    for observation, actions in data_loader.DataLoaderImpl(data_config, loader):
        observation = dataclasses.replace(observation, state=observation.state.float())
        actions = actions.float()
        assert tuple(actions.shape) == (1, 10, 32) and torch.isfinite(actions).all()
        assert tuple(observation.state.shape) == (1, 32) and torch.isfinite(observation.state).all()
        for image in observation.images.values():
            assert tuple(image.shape) == (1, 3, 224, 224) and image.dtype == torch.float32
            assert torch.isfinite(image).all() and float(image.min()) >= -1 and float(image.max()) <= 1
        batches.append((observation, actions))
    assert len(batches) == plan['updates']
    request = {'rlinf': str(args.rlinf), 'stage': 'model', 'seed': plan['seed'], 'output': str(args.output),
               'checkpoint': str(args.checkpoint), 'checkpoint_kind': 'base', 'norm_stats': str(native_norm)}
    _, model_cfg = build_configs(request)
    model_cfg.precision = 'fp32'
    model_cfg.openpi.task = 'sft'
    model_cfg.openpi.embed_dtype = 'fp32'
    model_cfg.openpi.train_expert_only = True
    resolved = OmegaConf.to_container(model_cfg, resolve=True)
    write_json(args.output / 'model_config.json', resolved)
    torch.manual_seed(plan['seed'])
    model, load_profile = measure(lambda: get_model(model_cfg).to('cuda:0'))
    model.train()
    model.freeze_vlm()
    model.gradient_checkpointing_enable({'use_reentrant': False})
    named = dict(model.named_parameters())
    assert all(p.requires_grad == action_parameter(name) for name, p in named.items())
    assert all(p.dtype == torch.float32 for p in named.values())
    trainable = [p for p in named.values() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, **plan['optimizer'])
    before = parameter_hashes(model)
    resolved['model_path'] = weight_hash
    resolved['openpi_data']['norm_stats_path'] = file_digest(paths[2])
    contract = {'format': 'vla-adapt-action-expert-sft', 'base_sha256': weight_hash,
                'upstream_commit': upstream['commit'], 'manifest_sha256': {str(p): file_digest(p) for p in paths},
                'code_sha256': {name: file_digest(Path(__file__).parent / name) for name in [
                    'sft_pilot.py', 'training_checkpoint.py', 'learner_probe.py', 'gpu_smoke.py',
                    'loader_validation.py', 'demonstrations.py', 'provenance.py']},
                'plan': plan, 'samples': samples, 'model': resolved, 'gradient_checkpointing': True,
                'loss': 'native full 10x32 flow-matching MSE with training augmentations',
                'batch_sha256': [state_digest((dataclasses.asdict(obs), actions)) for obs, actions in batches],
                'packages': {p: importlib.metadata.version(p) for p in [
                    'torch', 'torchvision', 'rlinf-openpi', 'rlinf-transformer-openpi', 'lerobot',
                    'datasets', 'numpy', 'pillow']},
                'numerics': {'gpu': torch.cuda.get_device_name(), 'cuda': torch.version.cuda,
                             'cudnn': torch.backends.cudnn.version(), 'deterministic_algorithms': True,
                             'float32_matmul_precision': torch.get_float32_matmul_precision()}}
    write_json(args.output / 'contract.json', contract)
    random.seed(plan['seed'])
    np.random.seed(plan['seed'])
    torch.manual_seed(plan['seed'])
    step = load_checkpoint(args.resume, model, optimizer, contract) if args.resume else 0
    assert step in (0, plan['checkpoint_steps'][0])
    initial_step = step
    report = {'status': 'running', 'contract_sha256': contract_digest(contract), 'initial_step': step,
              'resumed_from_sha256': file_digest(args.resume) if args.resume else None,
              'trainable_parameters': sum(p.numel() for p in trainable),
              'frozen_parameters': sum(p.numel() for p in named.values() if not p.requires_grad),
              'scheduled_episode_visits': coverage, 'scheduled_unique_windows': len({s['global_index'] for s in samples}),
              'load_profile': load_profile, 'training_probes': {}, 'checkpoints': {}, 'updates': []}
    probe_batches = batches[:plan['training_probe_windows']]
    report['training_probes'][str(step)] = fixed_training_probe(model, probe_batches, plan['training_probe_seed'])
    print(f'Prepared {len(samples)} windows over {len(coverage)} training episodes; starting at update {step}', flush=True)
    write_json(args.output / 'progress.json', report)
    with (args.output / 'updates.jsonl').open('w') as trace:
        while step < plan['updates']:
            for group in optimizer.param_groups:
                group['lr'] = learning_rate(step + 1, plan)
            observation, actions = batches[step]

            def update():
                optimizer.zero_grad(set_to_none=True)
                loss = model(data=(observation, actions))
                assert loss.ndim == 0 and torch.isfinite(loss)
                loss.backward()
                for name, p in named.items():
                    if p.requires_grad:
                        assert p.grad is not None and torch.isfinite(p.grad).all(), name
                    else:
                        assert p.grad is None, name
                norm = torch.nn.utils.clip_grad_norm_(trainable, plan['clip_grad_norm'], error_if_nonfinite=True)
                assert norm > 0
                optimizer.step()
                assert all(torch.isfinite(p).all() for p in trainable)
                return {'step': step + 1, 'sample': samples[step], 'loss': float(loss.detach()),
                        'gradient_norm_before_clip': float(norm), 'learning_rate': optimizer.param_groups[0]['lr']}

            entry, profile = measure(update)
            step += 1
            entry['profile'] = profile
            report['updates'].append(entry)
            trace.write(json.dumps(entry) + '\n')
            trace.flush()
            optimizer.zero_grad(set_to_none=True)
            assert all(float(s['step']) == step for s in optimizer.state.values())
            if step in plan['checkpoint_steps']:
                report['training_probes'][str(step)] = fixed_training_probe(model, probe_batches, plan['training_probe_seed'])
                path = args.output / f'step-{step}.pt'
                record, save_profile = measure(lambda: save_checkpoint(path, model, optimizer, step, contract))
                write_json(path.with_suffix('.manifest.json'), checkpoint_pin(path, record, contract))
                report['checkpoints'][str(step)] = {**record, 'profile': save_profile}
            if step % 50 == 0:
                write_json(args.output / 'progress.json', report)
                print(json.dumps({'step': step, 'mean_recent_loss': statistics.mean(x['loss'] for x in report['updates'][-50:])}), flush=True)
    after = parameter_hashes(model)
    assert all(before[name] == after[name] for name, p in named.items() if not p.requires_grad)
    assert any(before[name] != after[name] for name, p in named.items() if p.requires_grad)
    assert file_digest(weight_path) == weight_hash
    assert sum(c['bytes'] for c in report['checkpoints'].values()) < plan['max_checkpoint_bytes']
    write_json(args.output / 'parameter_checks.json', {
        name: {'trainable': p.requires_grad, 'before': before[name], 'after': after[name]}
        for name, p in named.items()})
    report.update(status='passed', completed_step=step, physical_optimizer_updates=step - initial_step,
                  actual_episode_visits=dict(Counter(x['sample']['episode'] for x in report['updates'])),
                  actual_unique_windows=len({x['sample']['global_index'] for x in report['updates']}),
                  frozen_parameters_unchanged=True, node_local_base_unchanged=True,
                  elapsed_seconds=time.monotonic() - started)
    write_json(args.output / 'training.json', report)


def choose_checkpoint(candidates):
    return max(candidates, key=lambda row: (row['successes'], -row['step']))


def summarize(root):
    plan = json.loads(PLAN_PATH.read_text())
    training = json.loads((root / 'training/training.json').read_text())
    assert training['status'] == 'passed' and training['initial_step'] == 0
    assert training['completed_step'] == training['physical_optimizer_updates'] == plan['updates']
    contract = json.loads((root / 'training/contract.json').read_text())
    assert contract['plan'] == plan and contract_digest(contract) == training['contract_sha256']
    rows, total_ticks = [], 0
    for step in [0] + plan['checkpoint_steps']:
        directory = root / ('base' if step == 0 else f'evaluation-{step}')
        evaluation = json.loads((directory / 'validation.json').read_text())
        assert evaluation['status'] == 'passed' and not evaluation['test_episodes_run']
        assert evaluation['weights_sha256'] == contract['base_sha256']
        assert evaluation['plan']['environment_seeds'] == plan['validation_seeds']
        assert [e['environment_seed'] for e in evaluation['episodes']] == plan['validation_seeds']
        settings = {k: evaluation[k] for k in ['manifest_sha256', 'packages']}
        settings['task'] = {k: evaluation['plan'][k] for k in ['deadline_ticks', 'gamma_per_tick', 'policy_seed_offset']}
        if step == 0:
            baseline_settings = settings
        assert settings == baseline_settings
        total_ticks += evaluation['total_control_ticks']
        if step:
            pin = json.loads((root / f'training/step-{step}.manifest.json').read_text())
            assert evaluation['sft_loading']['checkpoint_sha256'] == pin['sha256']
            assert evaluation['sft_loading']['training_contract_sha256'] == training['contract_sha256']
            assert evaluation['sft_loading']['training_step'] == step
        rows.append({'step': step, 'successes': sum(e['success'] for e in evaluation['episodes']),
                     'episodes': len(evaluation['episodes']), 'report': str(directory / 'validation.json'),
                     'clipped_components': sum(e['clipped_action_values'] for e in evaluation['episodes']),
                     'executed_components': sum(e['executed_action_values'] for e in evaluation['episodes'])})
    assert total_ticks <= plan['max_total_control_ticks']
    selected = choose_checkpoint(rows[1:])
    selected_pin = json.loads((root / f'training/step-{selected["step"]}.manifest.json').read_text())
    selected_pin['selection'] = plan['selection_rule']
    selected_pin['validation'] = selected
    selected_pin['provisional_pilot_only'] = True
    write_json(root / 'selected_checkpoint.json', selected_pin)
    result = {'status': 'passed', 'plan_sha256': file_digest(PLAN_PATH), 'policies': rows,
              'selected_step': selected['step'], 'final_training_step': plan['updates'],
              'selection_rule': plan['selection_rule'], 'total_control_ticks': total_ticks,
              'training_updates': training['physical_optimizer_updates'], 'test_episodes_run': 0,
              'training_probes': training['training_probes'], 'provisional_pilot_only': True}
    write_json(root / 'comparison.json', result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('run')
    train.add_argument('--rlinf', type=Path, default=Path('external/RLinf'))
    train.add_argument('--checkpoint', type=Path, default=Path('artifacts/checkpoints/pi05_base_openpi'))
    train.add_argument('--dataset', type=Path, default=Path('artifacts/datasets/insertion-400'))
    train.add_argument('--output', type=Path, required=True)
    train.add_argument('--resume', type=Path)
    train.add_argument('--dry-run', action='store_true')
    summary = commands.add_parser('summarize')
    summary.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'run':
        run(args)
    else:
        summarize(args.root)


if __name__ == '__main__':
    main()
