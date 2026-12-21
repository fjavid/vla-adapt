# π0.5 base-model check on Narval

This checks the official base model with the intended Panda observation/action
mapping. It does not establish insertion skill. The reference task statistics
exercise that mapping; they are not a claim about the base model's training data.
See [M0 status](../reports/M0_status.md) for measured results and remaining gates.

## Runtime

Keep the validated simulator `.venv` separate. Use `StdEnv/2023` and
`module load python/3.11.5`, then create the model environment in ignored storage:

```bash
export VLA_REPO=/home/fjavid/projects/def-mmehride/fjavid/vla-adapt
cd "$VLA_REPO"
export RLINF_ROOT="$VLA_REPO/external/RLinf"
export VLA_ASSET_ROOT="$VLA_REPO/artifacts/assets"
export VLA_MODEL_PYTHON="$VLA_REPO/artifacts/venvs/pi05/bin/python"
export UV_CACHE_DIR="$VLA_REPO/artifacts/uv-cache"
uv venv --python 3.11 artifacts/venvs/pi05
uv pip install --python "$VLA_MODEL_PYTHON" --only-binary :all: \
  --default-index https://download.pytorch.org/whl/cu126 \
  'torch==2.7.1' 'torchvision==0.22.1'
uv pip install --python "$VLA_MODEL_PYTHON" 'antlr4-python3-runtime==4.9.3'
uv pip install --python "$VLA_MODEL_PYTHON" --no-deps --only-binary :all: \
  --requirement requirements/narval-pi05-inference.txt
```

Run environment creation only for a new destination. The final package list is
an inference subset: OpenPI 0.1.1 declares LeRobot and Gym-Aloha dependencies
that are deliberately absent. `uv pip check` reports those two missing packages.
Training/data-collection paths are unvalidated. JAX 0.5.3 runs on CPU; model
inference uses PyTorch 2.7.1/CUDA 12.6. No upstream source edits are required.

## Assets and conversion

On the internet-enabled login node, download the official base from the fixed
GCS object generations in `manifests/pi05_base_source.json`:

```bash
timeout 1800 "$VLA_MODEL_PYTHON" scripts/narval/download_pi05_base.py \
  --manifest manifests/pi05_base_source.json \
  --destination artifacts/checkpoints/pi05_base_jax
```

The downloader checks every source file's size and CRC32C, records SHA-256,
and writes `source_manifest.json` only after all 29 files pass. It uses four
download threads; the original checkpoint occupies about 12.4 GB.

Stage the pinned tokenizer and task normalization:

```bash
mkdir -p "$VLA_ASSET_ROOT/.cache/openpi/big_vision" artifacts/pi05-preparation
curl --fail --location \
  https://huggingface.co/RLinf/openpi_tokenizer/resolve/befaa248e4f82954b625a421658f933dfd1a97a0/big_vision/paligemma_tokenizer.model \
  -o "$VLA_ASSET_ROOT/.cache/openpi/big_vision/paligemma_tokenizer.model"
curl --fail --location \
  https://huggingface.co/datasets/RLinf/rlt-maniskill-PegInsertionSide-v1-400-succ/resolve/2b92d5ef3fe274d30219130133f9e34c7ab91ebf/norm_stats.json \
  -o artifacts/pi05-preparation/norm_stats.json
sbatch --account=def-mmehride_cpu scripts/narval/convert_pi05.sbatch
```

The conversion job checks runtime imports and source revision, then invokes the
pinned RLinf `jax_to_openpi` converter on CPU. It requests eight CPUs, 96 GiB RAM,
and 15 minutes. The network output width remains 32; the task adapter selects
eight actions. The configured horizon is ten. The converter writes fp32
safetensors with a bf16 runtime hint; inference applies RLinf's selective mixed
precision. The output directory must be new so an earlier result is preserved.

The tokenizer SHA-256 is
`8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6`;
the reference normalization SHA-256 is
`d5d6a96be65d2066b6dc0fd547e2eeb25473ea32558e819bbddd78f811aadfbd`.
The PhysX cache from the simulator setup is also required.

## Bounded model job

After conversion completes successfully:

```bash
export VLA_PYTHON="$VLA_MODEL_PYTHON"
sbatch --account=def-mmehride_gpu scripts/narval/smoke.sbatch \
  --stage model --checkpoint-kind base \
  --checkpoint "$VLA_REPO/artifacts/checkpoints/pi05_base_openpi" \
  --norm-stats "$VLA_REPO/artifacts/checkpoints/pi05_base_openpi/task/norm_stats.json"
```

The existing worker uses one environment, at most 20 control ticks, and a
600-second cap. It freezes all model parameters, disables RLT and expert
takeover, and records source/weight hashes, resolved settings, images, actions,
timing, and PyTorch memory peaks. Check both Slurm accounting and the saved
`run.json`/`result.json`; a timeout is incomplete evidence. No optimizer runs.
