"""Offline native LeRobot/OpenPI partition and action-window validation."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import time

from .demonstrations import read_jsonl, verify_source_file
from .provenance import file_digest, read_lock, verify_upstream, write_json


def partition_indices(metadata, episode_groups):
    """Keep original global indices; native windows are built lazily after selection."""
    bounds, offset = {}, 0
    for episode in metadata:
        length = episode['length']
        bounds[episode['episode_index']] = (offset, offset + length)
        offset += length
    selected = [i for group in episode_groups.values() for i in group]
    assert len(selected) == len(set(selected)) and set(selected) == set(bounds)
    indices = {name: [frame for i in group for frame in range(*bounds[i])]
               for name, group in episode_groups.items()}
    return indices, bounds


def check_windows(dataset, partitions, metadata, bounds, info, root, episode_groups):
    import numpy as np
    import polars as pl

    checks = []
    for name, subset in partitions.items():
        offset = 0
        for i in episode_groups[name]:
            start, end = bounds[i]
            length = end - start
            assert int(dataset.episode_data_index['from'][i]) == start
            assert int(dataset.episode_data_index['to'][i]) == end
            path = root / info['data_path'].format(episode_index=i, episode_chunk=i // info['chunks_size'])
            table = pl.read_parquet(path, columns=['actions', 'state'])
            actions, states = table['actions'].to_numpy(), table['state'].to_numpy()
            for frame in sorted({0, max(0, length - 10), length - 1}):
                sample = subset[offset + frame]
                assert int(sample['episode_index']) == i and int(sample['frame_index']) == frame
                assert int(sample['index']) == start + frame
                expected_frames = np.minimum(np.arange(frame, frame + 10), length - 1)
                assert np.array_equal(sample['actions'].numpy(), actions[expected_frames])
                assert np.array_equal(sample['state'].numpy(), states[frame])
                assert np.array_equal(sample['actions_is_pad'].numpy(), np.arange(frame, frame + 10) >= length)
                assert sample['task'] == 'insert the peg in the hole'
                checks.append({'partition': name, 'episode': i, 'frame': frame,
                               'padded_actions': int(sample['actions_is_pad'].sum())})
            offset += length
        assert offset == len(subset)
        print(f'Checked native boundaries: {name}, {len(episode_groups[name])} episodes', flush=True)
    assert len(checks) == 3 * len(metadata)
    return checks


def check_batch(subset, data_config):
    import numpy as np
    import torch
    from openpi.training import data_loader

    # Exercise a normal first frame and the final frame (nine repeated tail actions).
    examples = torch.utils.data.Subset(subset, [0, len(subset) - 1])
    raw = [examples[i] for i in range(2)]
    transformed = data_loader.transform_dataset(examples, data_config)
    native = data_loader.TorchDataLoader(transformed, local_batch_size=2, shuffle=False,
                                        num_workers=0, num_batches=1, framework='pytorch')
    batches = list(data_loader.DataLoaderImpl(data_config, native))
    assert len(batches) == 1
    observation, actions = batches[0]
    assert tuple(actions.shape) == (2, 10, 32) and tuple(observation.state.shape) == (2, 32)
    assert not actions[:, :, 8:].any() and not observation.state[:, 9:].any()
    errors = {}
    for key, actual, width in [('state', observation.state, 9), ('actions', actions, 8)]:
        stats = data_config.norm_stats[key]
        values = np.stack([x[key].numpy() for x in raw])
        expected = 2 * (values - stats.q01) / (stats.q99 - stats.q01 + 1e-6) - 1
        error = float(np.abs(actual.numpy()[..., :width] - expected).max())
        assert np.isfinite(actual.numpy()).all() and error < 2e-6
        errors[key] = error
    assert tuple(observation.tokenized_prompt.shape) == (2, 200)
    assert tuple(observation.tokenized_prompt_mask.shape) == (2, 200)
    for key, valid in [('base_0_rgb', True), ('left_wrist_0_rgb', True), ('right_wrist_0_rgb', False)]:
        image = observation.images[key]
        assert tuple(image.shape) == (2, 3, 224, 224)
        assert image.dtype == torch.float32 and torch.isfinite(image).all()
        assert float(image.min()) >= -1 and float(image.max()) <= 1
        assert torch.all(observation.image_masks[key] == valid)
    # Native repacking discards this mask: document repeat-last targets, not masked loss.
    assert 'actions_is_pad' not in transformed[1]
    assert int(raw[1]['actions_is_pad'].sum()) == 9
    return {'sample_indices': [int(x['index']) for x in raw],
            'episode_indices': [int(x['episode_index']) for x in raw],
            'action_shape': list(actions.shape), 'state_shape': list(observation.state.shape),
            'action_dtype': str(actions.dtype), 'state_dtype': str(observation.state.dtype),
            'image_dtype': str(observation.images['base_0_rgb'].dtype),
            'image_shape': list(observation.images['base_0_rgb'].shape),
            'token_shape': list(observation.tokenized_prompt.shape),
            'normalization_max_errors': errors, 'last_frame_padding': 9}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rlinf', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.dataset.resolve()
    source_path = Path('manifests/insertion_demonstrations_source.json')
    split_path = Path('manifests/insertion_demonstrations_split.json')
    norm_path = Path('manifests/insertion_train_norm_stats.json')
    source, split = json.loads(source_path.read_text()), json.loads(split_path.read_text())
    assert split['source_manifest_sha256'] == file_digest(source_path)
    for entry in source['files']:
        verify_source_file(root / entry['path'], entry)
    print('Pinned source hashes verified', flush=True)
    metadata = read_jsonl(root / 'meta/episodes.jsonl')
    info = json.loads((root / 'meta/info.json').read_text())
    assert [x['episode_index'] for x in metadata] == list(range(400))
    indices, bounds = partition_indices(metadata, split['episodes'])
    assert {key: len(group) for key, group in indices.items()} == split['frames']
    assert sum(map(len, indices.values())) == info['total_frames'] == 28681
    upstream = verify_upstream(args.rlinf, read_lock('upstream.lock.json'))
    sys.path.insert(0, str(args.rlinf.resolve()))
    import numpy as np
    import torch
    from openpi.shared import normalize
    from openpi.training import data_loader
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    torch.set_num_threads(4)
    native_norm = (args.output / 'normalization/norm_stats.json').resolve()
    native_norm.parent.mkdir()
    native_norm.write_bytes(norm_path.read_bytes())
    config = get_openpi_config('pi05_rlt_maniskill_joint', repo_id=str(root),
                              data_kwargs={'norm_stats_path': str(native_norm)})
    data_config = config.data.create(config.assets_dirs, config.model)
    assert config.model.action_horizon == 10 and config.model.action_dim == 32
    assert data_config.use_quantile_norm and not data_config.prompt_from_task
    frozen_stats = normalize.deserialize_json(norm_path.read_text())
    for key in ('state', 'actions'):
        for field in ('mean', 'std', 'q01', 'q99'):
            assert np.array_equal(getattr(data_config.norm_stats[key], field), getattr(frozen_stats[key], field))
    dataset = data_loader.create_torch_dataset(data_config, 10, config.model)
    assert dataset.episodes is None and dataset.delta_indices == {'actions': list(range(10))}
    assert len(dataset) == 28681
    partitions = {name: torch.utils.data.Subset(dataset, group) for name, group in indices.items()}
    checks = check_windows(dataset, partitions, metadata, bounds, info, root, split['episodes'])
    write_json(args.output / 'window_checks.json', checks)
    batches = {name: check_batch(subset, data_config) for name, subset in partitions.items()}
    report = {'status': 'passed', 'upstream': upstream, 'episodes': len(metadata),
              'frames': len(dataset), 'partitions': {k: len(v) for k, v in partitions.items()},
              'window_checks': len(checks), 'batches': batches,
              'manifests_sha256': {str(p): file_digest(p) for p in [source_path, split_path, norm_path]},
              'code_sha256': file_digest(Path(__file__)),
              'packages': {p: importlib.metadata.version(p) for p in
                           ['lerobot', 'datasets', 'pyarrow', 'pandas', 'av', 'fsspec',
                            'torch', 'torchvision', 'numpy', 'rlinf-openpi']},
              'selection': 'original global frame indices via Subset before lazy native windows',
              'tail_padding': 'repeat last action; native repack drops actions_is_pad',
              'normalization': 'explicit frozen train stats; aggregated LeRobot metadata stats unused',
              'training_run': False, 'weights_loaded': False,
              'elapsed_seconds': time.monotonic() - started}
    write_json(args.output / 'validation.json', report)
    print(json.dumps({'status': 'passed', 'window_checks': len(checks), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
