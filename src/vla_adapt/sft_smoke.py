"""Sixteen native SFT updates and exact fresh-process checkpoint continuation."""

import argparse
import dataclasses
import importlib.metadata
import json
from pathlib import Path
import random
import sys
import time

from .demonstrations import read_jsonl, verify_source_file
from .gpu_smoke import build_configs
from .learner_probe import action_parameter, measure, parameter_hashes
from .loader_validation import partition_indices
from .provenance import file_digest, read_lock, verify_upstream, write_json
from .training_checkpoint import contract_digest, load_checkpoint, save_checkpoint, state_digest

STEPS = 16
SEED = 123
OPTIMIZER = {'lr': 2.5e-5, 'betas': (.9, .95), 'eps': 1e-8, 'weight_decay': 1e-10, 'foreach': False}


def select_windows(metadata, episode_groups):
    _, bounds = partition_indices(metadata, episode_groups)
    selected = []
    for episode in episode_groups['train'][:STEPS]:
        start, end = bounds[episode]
        assert end - start >= 10
        frame = (end - start - 10) // 2
        selected.append({'episode': episode, 'frame': frame, 'global_index': start + frame})
    assert len(selected) == STEPS
    return selected


def run(args):
    plan = {'updates': STEPS, 'batch_size': 1, 'checkpoint_steps': [8, 16],
            'seed': SEED, 'output': str(args.output), 'resume': str(args.resume) if args.resume else None,
            'checkpoint': str(args.checkpoint), 'dataset': str(args.dataset), 'rlinf': str(args.rlinf),
            'scope': 'action expert only; first 16 training episodes, one complete centered window each',
            'optimizer': OPTIMIZER, 'gradient_clip': 1., 'scheduler': None}
    if args.dry_run:
        print(json.dumps(plan, indent=2))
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
        'insertion_train_norm_stats.json', 'insertion_action_contract.json']]
    source, split = [json.loads(p.read_text()) for p in paths[:2]]
    assert split['source_manifest_sha256'] == file_digest(paths[0])
    root = args.dataset.resolve()
    for entry in source['files']:
        verify_source_file(root / entry['path'], entry)
    samples = select_windows(read_jsonl(root / 'meta/episodes.jsonl'), split['episodes'])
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
        assert int(raw['episode_index']) == sample['episode']
        assert int(raw['frame_index']) == sample['frame'] and int(raw['index']) == sample['global_index']
        assert not raw['actions_is_pad'].any()
    transformed = data_loader.transform_dataset(selected, data_config)
    loader = data_loader.TorchDataLoader(transformed, local_batch_size=1, num_batches=STEPS,
                                        num_workers=0, shuffle=False, framework='pytorch')
    batches = []
    for observation, actions in data_loader.DataLoaderImpl(data_config, loader):
        observation = dataclasses.replace(observation, state=observation.state.float())
        actions = actions.float()
        assert tuple(actions.shape) == (1, 10, 32) and torch.isfinite(actions).all()
        assert tuple(observation.state.shape) == (1, 32) and torch.isfinite(observation.state).all()
        for image in observation.images.values():
            assert image.dtype == torch.float32 and tuple(image.shape) == (1, 3, 224, 224)
            assert torch.isfinite(image).all() and float(image.min()) >= -1 and float(image.max()) <= 1
        batches.append((observation, actions))
    assert len(batches) == STEPS
    request = {'rlinf': str(args.rlinf), 'stage': 'model', 'seed': SEED, 'output': str(args.output),
               'checkpoint': str(args.checkpoint), 'checkpoint_kind': 'base', 'norm_stats': str(native_norm)}
    _, model_cfg = build_configs(request)
    model_cfg.precision = 'fp32'
    model_cfg.openpi.task = 'sft'
    model_cfg.openpi.embed_dtype = 'fp32'
    model_cfg.openpi.train_expert_only = True
    resolved = OmegaConf.to_container(model_cfg, resolve=True)
    write_json(args.output / 'model_config.json', resolved)
    model, load_profile = measure(lambda: get_model(model_cfg).to('cuda:0'))
    model.train()
    model.freeze_vlm()
    model.gradient_checkpointing_enable({'use_reentrant': False})
    named = dict(model.named_parameters())
    assert all(p.requires_grad == action_parameter(name) for name, p in named.items())
    assert all(p.dtype == torch.float32 for p in named.values())
    trainable = [p for p in named.values() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, **OPTIMIZER)
    assert {id(p) for g in optimizer.param_groups for p in g['params']} == {id(p) for p in trainable}
    before = parameter_hashes(model)
    resolved['model_path'] = weight_hash
    resolved['openpi_data']['norm_stats_path'] = file_digest(paths[2])
    code_paths = [Path(__file__).parent / name for name in [
        'sft_smoke.py', 'training_checkpoint.py', 'learner_probe.py', 'gpu_smoke.py',
        'loader_validation.py', 'demonstrations.py', 'provenance.py']]
    contract = {'format': 'vla-adapt-action-expert-sft', 'base_sha256': weight_hash,
                'upstream_commit': upstream['commit'], 'manifest_sha256': {str(p): file_digest(p) for p in paths},
                'code_sha256': {p.name: file_digest(p) for p in code_paths},
                'samples': samples, 'steps': STEPS, 'seed': SEED, 'model': resolved,
                'optimizer': {**OPTIMIZER, 'betas': list(OPTIMIZER['betas'])},
                'clip_grad_norm': 1., 'scheduler': None, 'gradient_checkpointing': True,
                'loss': 'native full 10x32 flow-matching MSE with training augmentations',
                'batch_sha256': [state_digest((dataclasses.asdict(obs), actions)) for obs, actions in batches],
                'packages': {p: importlib.metadata.version(p) for p in [
                    'torch', 'torchvision', 'rlinf-openpi', 'rlinf-transformer-openpi', 'lerobot',
                    'datasets', 'numpy', 'pillow']},
                'numerics': {'gpu': torch.cuda.get_device_name(), 'cuda': torch.version.cuda,
                             'cudnn': torch.backends.cudnn.version(), 'deterministic_algorithms': True,
                             'float32_matmul_precision': torch.get_float32_matmul_precision()}}
    write_json(args.output / 'contract.json', contract)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    step = load_checkpoint(args.resume, model, optimizer, contract) if args.resume else 0
    assert step in (0, 8), 'This bounded smoke accepts only a halfway checkpoint'
    initial_step = step
    report = {'status': 'running', 'contract_sha256': contract_digest(contract), 'initial_step': step,
              'resumed_from_sha256': file_digest(args.resume) if args.resume else None,
              'trainable_parameters': sum(p.numel() for p in trainable),
              'frozen_parameters': sum(p.numel() for p in named.values() if not p.requires_grad),
              'load_profile': load_profile, 'updates': [], 'checkpoints': {}}
    write_json(args.output / 'progress.json', report)
    print(f'Training from update {step} through {STEPS}', flush=True)
    while step < STEPS:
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
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
            assert norm > 0
            optimizer.step()
            assert all(torch.isfinite(p).all() for p in trainable)
            return {'step': step + 1, 'sample': samples[step], 'loss': float(loss.detach()),
                    'gradient_norm_before_clip': float(norm)}

        entry, profile = measure(update)
        step += 1
        entry['profile'] = profile
        report['updates'].append(entry)
        optimizer.zero_grad(set_to_none=True)
        assert all(float(s['step']) == step for s in optimizer.state.values())
        if step in (8, 16):
            record, profile = measure(lambda: save_checkpoint(
                args.output / f'step-{step}.pt', model, optimizer, step, contract))
            report['checkpoints'][str(step)] = {**record, 'profile': profile}
        write_json(args.output / 'progress.json', report)
        print(json.dumps({'step': step, 'loss': entry['loss']}), flush=True)
    after = parameter_hashes(model)
    assert all(before[name] == after[name] for name, p in named.items() if not p.requires_grad)
    assert any(before[name] != after[name] for name, p in named.items() if p.requires_grad)
    assert file_digest(weight_path) == weight_hash
    write_json(args.output / 'parameter_checks.json', {
        name: {'trainable': p.requires_grad, 'before': before[name], 'after': after[name]}
        for name, p in named.items()})
    report.update(status='passed', completed_step=step, physical_optimizer_updates=step - initial_step,
                  frozen_parameters_unchanged=True, source_checkpoint_unchanged=True,
                  elapsed_seconds=time.monotonic() - started)
    write_json(args.output / 'validation.json', report)


def compare(reference, resumed, output):
    ref, res = [json.loads((p / 'validation.json').read_text()) for p in (reference, resumed)]
    assert ref['status'] == res['status'] == 'passed'
    assert ref['initial_step'] == 0 and res['initial_step'] == 8
    assert ref['completed_step'] == res['completed_step'] == STEPS
    assert ref['contract_sha256'] == res['contract_sha256']
    assert res['resumed_from_sha256'] == ref['checkpoints']['8']['sha256']
    assert ref['checkpoints']['16']['state_sha256'] == res['checkpoints']['16']['state_sha256']
    for expected, actual in zip(ref['updates'][8:], res['updates']):
        for key in ('step', 'sample', 'loss', 'gradient_norm_before_clip'):
            assert expected[key] == actual[key], (key, expected, actual)
    assert len(res['updates']) == 8
    parameter_checks = [json.loads((p / 'parameter_checks.json').read_text()) for p in (reference, resumed)]
    assert parameter_checks[0] == parameter_checks[1]
    total_bytes = sum(c['bytes'] for report in (ref, res) for c in report['checkpoints'].values())
    assert total_bytes < 20 * 1024**3
    result = {'status': 'passed', 'comparison': 'exact, same GPU/runtime, fresh process',
              'completed_step': STEPS, 'physical_optimizer_updates':
                  ref['physical_optimizer_updates'] + res['physical_optimizer_updates'],
              'continuation_losses_equal': True, 'all_parameter_hashes_equal': True,
              'optimizer_and_rng_hashes_equal': True, 'contract_sha256': ref['contract_sha256'],
              'checkpoint_bytes_total': total_bytes}
    write_json(output, result)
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
    comparison = commands.add_parser('compare')
    comparison.add_argument('--reference', type=Path, required=True)
    comparison.add_argument('--resumed', type=Path, required=True)
    comparison.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'run':
        run(args)
    else:
        compare(args.reference, args.resumed, args.output)


if __name__ == '__main__':
    main()
