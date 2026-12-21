# First run on Narval

This is the M0 handoff. See [the status report](../reports/M0_status.md) for
completed Narval checks and their limits. Simulator checks do not establish
checkpoint compatibility, model memory requirements, or task competence.

## 1. Connect and inspect

Connect with `ssh fjavid@narval.alliancecan.ca` and complete Duo interactively.
Do not put a password, Duo code, or token in this repository or in a Slurm file.

On the login node, inspect available modules, the Slurm allocation/account,
quotas, and available software. Use a project directory for persistent assets;
scratch is temporary and purged. GPU tests belong in allocated jobs.

After transferring this reviewed code, run the lightweight inventory:

```bash
cd /path/to/vla-adapt
PYTHONPATH=src python3 -m vla_adapt.cli doctor --output artifacts/login-doctor.json
module spider python
module spider cuda
```

Choose real paths and the allocation account after inspecting the cluster.
Do not copy the macOS `.venv` to Linux.

## 2. Prepare the Linux runtime and source

The target is Python 3.11, RLinf/OpenPI, ManiSkill v3.0.0b22, and SAPIEN 3.0.1.
Confirm CUDA-driver and Vulkan availability before selecting modules or an
Apptainer image. A100 CUDA support does not by itself prove renderer support.

For the separate base-model inference environment and official checkpoint
conversion, follow [the π0.5 setup](pi05_on_narval.md).

The simulator-only environment on Narval uses `StdEnv/2023`, `python/3.11.5`,
and a separate `.venv` in `/home/fjavid/projects/def-mmehride/fjavid/vla-adapt`.
The setup below uses the package versions captured after the successful run:

```bash
module load python/3.11.5
export VLA_REPO=/home/fjavid/projects/def-mmehride/fjavid/vla-adapt
cd "$VLA_REPO"
export UV_CACHE_DIR="$VLA_REPO/artifacts/uv-cache"
# Create only if this environment does not already exist.
uv venv --python "$(command -v python)" .venv
export VLA_PYTHON="$VLA_REPO/.venv/bin/python"
uv pip install --python "$VLA_PYTHON" --only-binary :all: \
  --constraint requirements/narval-simulator.txt \
  --default-index https://download.pytorch.org/whl/cu126 \
  'torch==2.7.1' 'torchvision==0.22.1'
# This small pure-Python package has no compatible wheel.
uv pip install --python "$VLA_PYTHON" --constraint requirements/narval-simulator.txt \
  'antlr4-python3-runtime==4.9.3'
uv pip install --python "$VLA_PYTHON" --only-binary :all: \
  --requirement requirements/narval-simulator.txt
uv pip check --python "$VLA_PYTHON"
uv pip freeze --python "$VLA_PYTHON" > artifacts/narval-simulator-freeze.txt
```

This installs binary native dependencies and builds only the pure-Python ANTLR
package. It does not install OpenPI or the full RLinf training stack. The
resolved package list is saved in `requirements/narval-simulator.txt` and
alongside the run artifacts. These pins cover the simulator environment only.
Torch 2.7.1 was selected to match OpenPI 0.1.1's later requirement. Model-runtime
compatibility still needs its own validation.

Fetch the audited source into a new directory on internet-enabled storage:

```bash
export RLINF_ROOT=/path/to/RLinf
git init "$RLINF_ROOT"
git -C "$RLINF_ROOT" fetch --depth=1 https://github.com/RLinf/RLinf.git c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf
git -C "$RLINF_ROOT" checkout --detach FETCH_HEAD
```

For the later model stage, the upstream installer entry point is:

```bash
# Review against the cluster environment before running. It installs large dependencies.
cd "$RLINF_ROOT"
bash requirements/install.sh embodied --model openpi --env maniskill_libero
```

That installer is upstream's Linux recipe, not a verified Narval recipe. It may
need a compatible container or module configuration. Decide this on the cluster;
do not perform heavy builds on the login node. Record the resolved environment
and ensure it works without downloads in a compute job. The installer can modify
`pyproject.toml` and `uv.lock`; our provenance record reports these changes.

Use the resulting runtime's absolute interpreter path:

```bash
export VLA_PYTHON=/path/to/RLinf/.venv/bin/python
export VLA_REPO=/path/to/vla-adapt
cd "$VLA_REPO"
PYTHONPATH=src "$VLA_PYTHON" -m vla_adapt.cli lock-upstream --rlinf "$RLINF_ROOT"
```

## 3. Stage offline assets

Narval compute nodes have no internet. Download assets on an internet-enabled
host and place them on the shared filesystem before submission. Neither `doctor`
nor `smoke` downloads assets. The expected asset layout is:

```text
ASSET_ROOT/
  .maniskill/                       # additional simulator assets, if required
  .sapien/physx/105.1-physx-5.3.1.patch0/*.so
  .cache/openpi/big_vision/paligemma_tokenizer.model
```

The PhysX library release used by the pinned installer is
[105.1-physx-5.3.1.patch0/linux-so.zip](https://github.com/sapien-sim/physx-precompiled/releases/download/105.1-physx-5.3.1.patch0/linux-so.zip).
Extract that archive into the matching `.sapien/physx/` directory above.
SAPIEN 3.0.1 ignores `PHYSX_DIR`; it loads from the real user's home directory.
When assets are stored elsewhere, create this link during preparation:

```bash
export VLA_ASSET_ROOT=/path/to/shared/assets
mkdir -p "$HOME/.sapien/physx"
ln -sT "$VLA_ASSET_ROOT/.sapien/physx/105.1-physx-5.3.1.patch0" \
  "$HOME/.sapien/physx/105.1-physx-5.3.1.patch0"
```

If that native cache already exists, inspect it first; the command intentionally
does not replace it. The preflight requires the native library to resolve to
the staged library, and fails before GPU imports if the link is missing.
The Panda model is supplied by ManiSkill; check any additional asset requests in
the simulator-only job and stage them before trying the model job.

Download the pinned tokenizer with the runtime's Hugging Face CLI:

```bash
export VLA_ASSET_ROOT=/path/to/shared/assets
hf download RLinf/openpi_tokenizer --revision befaa248e4f82954b625a421658f933dfd1a97a0 \
  --local-dir "$VLA_ASSET_ROOT/.cache/openpi"
```

The OpenPI 0.1.1 tokenizer uses `OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model`.
The worker sets this cache root and `MS_ASSET_DIR` explicitly and verifies the
native PhysX cache link. It
also disables Hugging Face online access and sets JAX to CPU, leaving the GPU
for the PyTorch model and simulator. These flags are not a network firewall;
all non-Hugging-Face assets still need to be staged.

For a model run, supply one of:

- `--checkpoint-kind stage1`: a compatible full actor checkpoint with
  `model_state_dict/full_weights.pt` (or `full_weights.pt`) and learned RLT weights.
- `--checkpoint-kind base`: compatible RLinf/OpenPI base safetensors, used only
  to check loading/inference. This disables the learned RLT module and does not
  demonstrate peg-insertion competence.

Both require the matching `--norm-stats` file with nine state and eight action
values. Confirm the checkpoint's Panda joint-control training provenance before
calling it task-trained. A generic end-effector checkpoint is not a substitute.
The native horizon here is ten; use the audited conversion route if conversion
is necessary. No compatible task checkpoint has been identified locally yet.

The reference dataset revision is in `upstream.lock.json`. Its supplied stats
can support the upstream reproduction when they match the selected checkpoint.
For the later controlled study, fit stats on the project's training split only.
Do not treat dataset-wide reference stats as proof of a clean experimental split.

## 4. Dry run and allocated checks

Dry runs validate arguments and print the worker command/request. They do not
validate remote files, load GPU packages, create a run directory, or submit jobs:

```bash
cd "$VLA_REPO"
PYTHONPATH=src "$VLA_PYTHON" -m vla_adapt.cli smoke --stage simulator \
  --rlinf "$RLINF_ROOT" --asset-root "$VLA_ASSET_ROOT" --dry-run
```

First check the real simulator, with zero controller inputs and no model:

```bash
export RLINF_ROOT="$VLA_REPO/external/RLinf"
export VLA_ASSET_ROOT="$VLA_REPO/artifacts/assets"
sbatch --account=def-mmehride_gpu scripts/narval/smoke.sbatch --stage simulator
```

Then check the selected real model:

```bash
sbatch --account=def-mmehride_gpu scripts/narval/smoke.sbatch --stage model \
  --checkpoint /path/to/compatible/actor --checkpoint-kind stage1 \
  --norm-stats /path/to/matching/norm_stats.json
```

The job inherits `VLA_REPO`, `VLA_PYTHON`, `RLINF_ROOT`, and `VLA_ASSET_ROOT` from
the submission shell. Initial requests are one full A100, four CPUs, 64 GB host
RAM, and 15 minutes. These are test requests, not measured requirements. The
worker defaults to 20 control ticks and a 600-second wall cap, including hashing,
imports, model loading, and rollout. A timeout is an incomplete run (exit 124).
No optimizer or training loop runs.

The separate preflight allows 120 seconds for a cold PyTorch import/CUDA probe;
other inventory commands retain a 20-second limit. All steps are also bounded
by the Slurm job's 15-minute allocation.

## 5. Inspect evidence

Read `slurm-JOB_ID.out` and `artifacts/narval-JOB_ID/smoke/`:

- `run.json` / `worker.log`: completion, failure, or timeout.
- `request.json`, resolved configs, `assets.json`, `packages.json`: provenance.
- `main_images.png`, `wrist_images.png`: actual rendered observations.
- `steps.jsonl`: each issued action, reward, and termination flag.
- `result.json`: resolved task/robot, timings, counters, and PyTorch memory peaks.

Memory figures exclude external Vulkan/PhysX allocations. Compare them with
Slurm accounting and the Narval portal before selecting larger jobs. The native
wrapper resolves the requested task to `PegInsertionSideWideClearanceObserverWideWrist-v1`
and `panda_wristcam_wide`; the result records this explicitly.

An episode ending successfully or unsuccessfully stops immediately. A 20-tick
budget cutoff is recorded separately; this check is not a success-rate estimate.
M0 passes only after a real checkpoint loads and a bounded GPU rollout completes.
