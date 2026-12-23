"""Load the pinned SFT action expert into native mixed-precision evaluation."""

import copy
import json
from pathlib import Path

from .learner_probe import action_parameter, parameter_hashes
from .provenance import file_digest
from .training_checkpoint import contract_digest, state_digest

MANIFEST = Path('manifests/insertion_sft_smoke_checkpoint.json')


def check_evaluation_config(training, evaluation, base_sha256, norm_sha256):
    expected = copy.deepcopy(training)
    expected['precision'] = 'bf16'
    expected['openpi'].update(task='eval', embed_dtype='bf16', eval_seed=None, train_expert_only=False)
    actual = copy.deepcopy(evaluation)
    actual['model_path'] = base_sha256
    actual['openpi_data']['norm_stats_path'] = norm_sha256
    assert actual == expected, 'SFT and evaluation model/transform configurations differ'


def apply_parameters(model, parameters):
    import torch
    named = dict(model.named_parameters())
    selected = {name: p for name, p in named.items() if action_parameter(name)}
    assert selected.keys() == parameters.keys(), 'Action-expert parameter set differs'
    assert all(not p.requires_grad for p in named.values())
    for name, p in selected.items():
        saved = parameters[name]
        assert saved.shape == p.shape and saved.dtype == torch.float32, name
        assert torch.isfinite(saved).all(), name
    before = parameter_hashes(model)
    with torch.no_grad():
        for name, p in selected.items():
            converted = parameters[name].to(device=p.device, dtype=p.dtype)
            p.copy_(converted)
            assert torch.equal(p, converted), name
    after = parameter_hashes(model)
    assert all(before[name] == after[name] for name in named if name not in selected)
    changed = [name for name in named if before[name] != after[name]]
    assert changed and all(name in selected for name in changed)
    return {name: {'loaded_from_sft': name in selected, 'dtype': str(p.dtype),
                   'before': before[name], 'after': after[name]} for name, p in named.items()}


def load_policy_checkpoint(path, model, model_config, base_sha256, upstream_commit, manifest_path=MANIFEST):
    import torch
    pin = json.loads(manifest_path.read_text())
    assert base_sha256 == pin['base_sha256'] and upstream_commit == pin['upstream_commit']
    assert path.stat().st_size == pin['bytes'] and file_digest(path) == pin['sha256']
    state = torch.load(path, map_location='cpu', weights_only=True)
    contract = state['contract']
    assert contract_digest(contract) == pin['contract_sha256']
    assert contract['format'] == pin['format'] and state['step'] == pin['step']
    assert contract['base_sha256'] == base_sha256 and contract['upstream_commit'] == upstream_commit
    for name, digest in contract['manifest_sha256'].items():
        assert file_digest(name) == digest, name
    norm_hash = file_digest(model_config['openpi_data']['norm_stats_path'])
    assert norm_hash == contract['manifest_sha256']['manifests/insertion_train_norm_stats.json']
    check_evaluation_config(contract['model'], model_config, base_sha256, norm_hash)
    assert list(state['parameters']) == state['parameter_names']
    assert state_digest(state['parameters']) == pin['parameters_sha256']
    # Training optimizer and RNG state are deliberately not installed in evaluation.
    del state['optimizer'], state['rng']
    ledger = apply_parameters(model, state['parameters'])
    return {'manifest': str(manifest_path), 'manifest_sha256': file_digest(manifest_path),
            'checkpoint_sha256': pin['sha256'], 'training_step': state['step'],
            'training_contract_sha256': pin['contract_sha256'],
            'fp32_parameters_sha256': pin['parameters_sha256'],
            'loaded_parameter_tensors': sum(v['loaded_from_sft'] for v in ledger.values()),
            'changed_parameter_tensors': sum(v['before'] != v['after'] for v in ledger.values()),
            'frozen_parameters_unchanged': True, 'post_cast_copy_exact': True,
            'optimizer_or_rng_restored': False}, ledger
