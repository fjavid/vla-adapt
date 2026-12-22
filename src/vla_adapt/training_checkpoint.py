"""Action-expert and AdamW persistence, tied to a pinned base and run contract."""

import hashlib
import json
from pathlib import Path
import random

from .provenance import file_digest, write_json


def contract_digest(contract):
    return hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def state_digest(value):
    import torch
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().contiguous().cpu()
            digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(b'dict')
            for key in sorted(item, key=repr):
                visit(key)
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(type(item).__name__.encode())
            for element in item:
                visit(element)
        else:
            digest.update(repr(item).encode())
        digest.update(b'\0')

    visit(value)
    return digest.hexdigest()


def rng_state():
    import numpy as np
    import torch
    numpy_state = np.random.get_state()
    return {'python': random.getstate(),
            'numpy': [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state['python'])
    name, keys, position, has_gauss, cached = state['numpy']
    np.random.set_state((name, np.array(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def save_checkpoint(path, model, optimizer, step, contract):
    import torch
    path = Path(path)
    assert not path.exists()
    parameters = {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}
    state = {'contract': contract, 'step': step, 'parameter_names': list(parameters),
             'parameters': parameters, 'optimizer': optimizer.state_dict(), 'rng': rng_state()}
    temporary = path.with_suffix('.tmp')
    assert not temporary.exists()
    torch.save(state, temporary)
    assert temporary.stat().st_size < 6 * 1024**3
    temporary.rename(path)
    record = {'step': step, 'bytes': path.stat().st_size, 'sha256': file_digest(path),
              'contract_sha256': contract_digest(contract),
              'state_sha256': {key: state_digest(state[key]) for key in ('parameters', 'optimizer', 'rng')}}
    write_json(path.with_suffix('.json'), record)
    return record


def load_checkpoint(path, model, optimizer, contract):
    import torch
    path = Path(path)
    record = json.loads(path.with_suffix('.json').read_text())
    assert record['contract_sha256'] == contract_digest(contract), 'Resume contract differs'
    assert file_digest(path) == record['sha256'], 'Checkpoint digest differs'
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert state['contract'] == contract and state['step'] == record['step']
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert list(parameters) == state['parameter_names'] and parameters.keys() == state['parameters'].keys()
    with torch.no_grad():
        for name, parameter in parameters.items():
            saved = state['parameters'][name]
            assert parameter.shape == saved.shape and parameter.dtype == saved.dtype
            parameter.copy_(saved)
    optimizer.load_state_dict(state['optimizer'])
    restore_rng(state['rng'])
    return state['step']
