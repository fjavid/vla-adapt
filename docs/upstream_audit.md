# Upstream audit for the first feasibility run

Audited 2026-12-20. Source: [RLinf at c663d6f](https://github.com/RLinf/RLinf/tree/c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf).
Verified the full commit using a shallow Git fetch and `git rev-parse FETCH_HEAD`.
The remote main branch has advanced; this project does not follow it implicitly.

## Interfaces inspected

- `rlinf/envs/sim/maniskill/maniskill_rlt_env.py`: `ManiskillRLTEnv` accepts
  config, environment count, seed offset, process count, and worker info.
  `reset` returns observations/info; `step` returns the five Gym values.
- `peg_insertion_side_variants.py`: the joint wrapper resolves the requested
  wide-clearance task to its joint-observer variant and the Panda wrist-camera
  robot. It produces main/wrist RGB, nine qpos values, and task descriptions.
- `examples/embodiment/config/env/maniskill_rlt.yaml`: GPU simulation, sparse
  reward, 10 Hz control, 100 Hz physics, 384px cameras, eight controller actions.
- `rlinf/models/embodiment/openpi/__init__.py`: `get_model` accepts an OmegaConf
  model config and installs input/output transforms. Use `openpi.task=eval`.
- `openpi/tasks/eval.py`: `predict_action_batch(..., mode="eval")` returns an
  environment-space action chunk and auxiliary outputs. Do not normalize twice.
- `openpi/checkpoint.py`: Stage-1 full weights include the learned token module.
  The full-weight loader checks it when `use_rlt=True`; the base safetensors
  loader can leave extra modules random. A base smoke must disable the RLT head.
- `examples/sft/config/maniskill_rlt_stage1_sft_openpi_pi05.yaml`: the joint
  recipe uses horizon 10, action dimension 8, and `pi05_rlt_maniskill_joint`.
- `requirements/install.sh`: default Python 3.11.14; OpenPI install target is
  `embodied --model openpi --env maniskill_libero`. The installer changes some
  dependency files. Its Linux/GPU compatibility on Narval remains untested.
- `requirements/embodied/models/openpi.txt`: JAX 0.5.3 and Orbax 0.11.13.
  ManiSkill is installed at v3.0.0b22 with SAPIEN 3.0.1 on Linux x86_64.

## Asset and cluster constraints

`upstream.lock.json` pins the reference dataset and tokenizer source revisions.
It is a source lock, not a claim that all runtime dependencies are installed or
fully resolved. Record the actual Python package inventory on the cluster.
No task-trained checkpoint has been identified locally. Base weights need the
audited conversion/preprocessing route; they do not demonstrate insertion skill.

[Narval documentation](https://docs.alliancecan.ca/wiki/Narval/en) lists A100
40 GB GPUs (four per node), Slurm scheduling, and no internet on compute nodes.
Stage model/tokenizer/simulator assets before jobs. Test Vulkan rendering in a
GPU allocation; CUDA visibility alone does not establish rendering support.

SAPIEN [3.0.1 PhysX loader](https://github.com/haosulab/SAPIEN/blob/3.0.1/python/py_package/physx/__init__.py)
uses `Path.home()/.sapien/physx/<version>/libPhysXGpu_64.so` and downloads if it is
absent. `PHYSX_DIR` from the upstream download shell script does not relocate the
Python loader. Our preflight requires a native-cache link to the staged library.
OpenPI's 0.1.1 wheel was also inspected: its tokenizer downloader respects
`OPENPI_DATA_HOME` and the `big_vision/paligemma_tokenizer.model` cache suffix.
