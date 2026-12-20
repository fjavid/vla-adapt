#!/bin/bash
#SBATCH --job-name=vla-m0
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=slurm-%j.out

set -euo pipefail

: "${SLURM_JOB_ID:?Submit this script with sbatch inside Narval}"
: "${VLA_REPO:?Set VLA_REPO to the project checkout}"
: "${VLA_PYTHON:?Set VLA_PYTHON to the absolute Linux runtime Python path}"
: "${RLINF_ROOT:?Set RLINF_ROOT to the pinned RLinf checkout}"
: "${VLA_ASSET_ROOT:?Set VLA_ASSET_ROOT to the staged asset root}"

cd "$VLA_REPO"
export PYTHONPATH="$VLA_REPO/src:$RLINF_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false

"$VLA_PYTHON" -m vla_adapt.cli doctor --require-gpu \
    --output "artifacts/narval-${SLURM_JOB_ID}/doctor.json"

exec "$VLA_PYTHON" -m vla_adapt.cli smoke \
    --rlinf "$RLINF_ROOT" --asset-root "$VLA_ASSET_ROOT" \
    --max-control-ticks 20 --max-wall-seconds 600 \
    --output "artifacts/narval-${SLURM_JOB_ID}/smoke" "$@"
