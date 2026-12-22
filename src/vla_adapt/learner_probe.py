"""One native SFT update of the action expert; this is not a training recipe."""

import argparse
import dataclasses
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import sys
import time

from .demonstrations import read_jsonl, verify_source_file
from .gpu_smoke import build_configs
from .loader_validation import partition_indices
from .provenance import file_digest, read_lock, verify_upstream, write_json


def action_parameter(name):
    if name.split('.')[0] in {'action_in_proj', 'action_out_proj', 'state_proj',
                             'action_time_mlp_in', 'action_time_mlp_out', 'time_mlp_in', 'time_mlp_out'}:
        return True
    return name.startswith('llm.final_norms.1.') or bool(re.fullmatch(
        r'llm\.layers\.\d+\.(?:pre_attention_norms|pre_ffw_norms|mlps|attn\.(?:q_proj|k_proj|v_proj|o_proj))\.1\..+', name))


def parameter_hashes(model):
    import torch
    return {name: hashlib.sha256(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
            for name, p in model.named_parameters()}


def measure(function):
    import torch
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    result = function()
    torch.cuda.synchronize()
    return result, {'seconds': time.monotonic() - started,
                    'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rlinf', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    lock = read_lock('upstream.lock.json')
    upstream = verify_upstream(args.rlinf, lock)
    weight_path = args.checkpoint / 'model.safetensors'
    weight_hash = file_digest(weight_path)
    assert weight_hash == lock['base_checkpoint']['converted_weights_sha256']
    root = args.dataset.resolve()
    source_path = Path('manifests/insertion_demonstrations_source.json')
    split_path = Path('manifests/insertion_demonstrations_split.json')
    norm_path = Path('manifests/insertion_train_norm_stats.json')
    source, split = json.loads(source_path.read_text()), json.loads(split_path.read_text())
    assert split['source_manifest_sha256'] == file_digest(source_path)
    for entry in source['files']:
        verify_source_file(root / entry['path'], entry)
    indices, _ = partition_indices(read_jsonl(root / 'meta/episodes.jsonl'), split['episodes'])
    native_norm = (args.output / 'normalization/norm_stats.json').resolve()
    native_norm.parent.mkdir()
    native_norm.write_bytes(norm_path.read_bytes())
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
    torch.manual_seed(0)
    config = get_openpi_config('pi05_rlt_maniskill_joint', repo_id=str(root),
                              data_kwargs={'norm_stats_path': str(native_norm)})
    data_config = config.data.create(config.assets_dirs, config.model)
    frozen = normalize.deserialize_json(norm_path.read_text())
    for key in ('state', 'actions'):
        for field in ('mean', 'std', 'q01', 'q99'):
            assert np.array_equal(getattr(data_config.norm_stats[key], field), getattr(frozen[key], field))
    dataset = data_loader.create_torch_dataset(data_config, 10, config.model)
    selected = torch.utils.data.Subset(dataset, indices['train'][:1])
    raw = selected[0]
    assert int(raw['episode_index']) in split['episodes']['train']
    assert not raw['actions_is_pad'].any()  # One complete window, no repeat-tail target in this probe.
    transformed = data_loader.transform_dataset(selected, data_config)
    loader = data_loader.TorchDataLoader(transformed, local_batch_size=1, num_batches=1,
                                        num_workers=0, shuffle=False, framework='pytorch')
    observation, actions = next(iter(data_loader.DataLoaderImpl(data_config, loader)))
    input_dtypes = {'state': str(observation.state.dtype), 'actions': str(actions.dtype)}
    observation = dataclasses.replace(observation, state=observation.state.float())
    actions = actions.float()
    assert tuple(actions.shape) == (1, 10, 32)
    assert tuple(observation.images['base_0_rgb'].shape) == (1, 3, 224, 224)
    request = {'rlinf': str(args.rlinf), 'stage': 'model', 'seed': 0, 'output': str(args.output),
               'checkpoint': str(args.checkpoint), 'checkpoint_kind': 'base', 'norm_stats': str(native_norm)}
    _, model_cfg = build_configs(request)
    model_cfg.precision = 'fp32'
    model_cfg.openpi.task = 'sft'
    model_cfg.openpi.embed_dtype = 'fp32'
    model_cfg.openpi.train_expert_only = True  # Recorded intent; applied explicitly with freeze_vlm below.
    write_json(args.output / 'model_config.json', OmegaConf.to_container(model_cfg, resolve=True))
    model, load_profile = measure(lambda: get_model(model_cfg).to('cuda:0'))
    model.train()
    model.freeze_vlm()
    model.gradient_checkpointing_enable({'use_reentrant': False})
    named = dict(model.named_parameters())
    assert all(p.requires_grad == action_parameter(name) for name, p in named.items())
    assert all(p.dtype == torch.float32 for p in named.values())
    trainable = [p for p in named.values() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=2.5e-5, betas=(.9, .95), eps=1e-8,
                                 weight_decay=1e-10, foreach=False)
    assert {id(p) for g in optimizer.param_groups for p in g['params']} == {id(p) for p in trainable}
    report = {'status': 'running', 'upstream': upstream, 'weights_sha256_before': weight_hash,
              'scope': 'one action-expert-only fp32 SFT update; frozen vision/language backbone; RLT disabled',
              'trainable_parameters': sum(p.numel() for p in trainable),
              'frozen_parameters': sum(p.numel() for p in named.values() if not p.requires_grad),
              'sample': {'global_index': int(raw['index']), 'episode': int(raw['episode_index']),
                         'frame': int(raw['frame_index']), 'padded_actions': 0},
              'input_dtypes': input_dtypes, 'learner_input_dtype': 'float32', 'image_layout': 'BCHW, native SFT handles conversion',
              'loss': 'native full 10x32 flow-matching MSE, train augmentations, no additional masking',
              'optimizer': {'type': 'AdamW', 'lr': 2.5e-5, 'betas': [.9, .95], 'eps': 1e-8,
                            'weight_decay': 1e-10, 'clip_grad_norm': 1., 'foreach': False, 'scheduler': None},
              'gradient_checkpointing': True, 'seed': 0, 'profiles': {'load': load_profile},
              'manifest_sha256': {str(p): file_digest(p) for p in [source_path, split_path, norm_path]},
              'code_sha256': file_digest(Path(__file__)),
              'training_run': True, 'optimizer_updates': 0, 'full_training_run': False}
    write_json(args.output / 'progress.json', report)
    before = parameter_hashes(model)
    print(f'Loaded model: {report["trainable_parameters"]} trainable, {report["frozen_parameters"]} frozen parameters', flush=True)
    optimizer.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    loss, report['profiles']['forward'] = measure(lambda: model(data=(observation, actions)))
    assert loss.ndim == 0 and torch.isfinite(loss)
    report['loss_before'] = float(loss.detach())
    _, report['profiles']['backward'] = measure(loss.backward)
    gradients = {}
    for name, p in named.items():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            gradients[name] = float(p.grad.abs().max())
        else:
            assert p.grad is None, name
    assert max(gradients.values()) > 0
    grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
    report['gradient_norm_before_clip'] = float(grad_norm)
    _, report['profiles']['optimizer'] = measure(optimizer.step)
    report['optimizer_updates'] = 1
    after = parameter_hashes(model)
    changed = [name for name in named if before[name] != after[name]]
    assert changed and all(named[name].requires_grad for name in changed)
    assert all(before[name] == after[name] for name, p in named.items() if not p.requires_grad)
    assert all(torch.isfinite(p).all() for p in trainable)
    write_json(args.output / 'parameter_checks.json', {
        name: {'trainable': p.requires_grad, 'numel': p.numel(), 'before': before[name],
               'after': after[name], 'gradient_max_abs': gradients.get(name)} for name, p in named.items()})
    optimizer.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    with torch.no_grad():
        after_loss, report['profiles']['post_update_forward'] = measure(lambda: model(data=(observation, actions)))
    assert torch.isfinite(after_loss)
    assert file_digest(weight_path) == weight_hash
    report.update(status='passed', loss_after=float(after_loss), changed_parameter_tensors=len(changed),
                  frozen_tensors_unchanged=True, source_checkpoint_unchanged=True,
                  packages={p: importlib.metadata.version(p) for p in ['torch', 'torchvision', 'rlinf-openpi', 'lerobot', 'datasets']},
                  elapsed_seconds=time.monotonic() - started)
    write_json(args.output / 'validation.json', report)
    print(json.dumps({'status': 'passed', 'updates': 1, 'loss_before': report['loss_before'],
                      'loss_after': report['loss_after'], 'output': str(args.output)}))


if __name__ == '__main__':
    main()
