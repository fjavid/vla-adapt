#!/bin/bash
#SBATCH --job-name=vla-pi05-convert
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --output=artifacts/convert-%j.log

set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${VLA_REPO:?Set the project checkout}"
: "${VLA_MODEL_PYTHON:?Set the isolated model runtime interpreter}"
: "${RLINF_ROOT:?Set the pinned RLinf checkout}"
cd "$VLA_REPO"
export PYTHONPATH="$VLA_REPO/src:$RLINF_ROOT"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled

test -f artifacts/checkpoints/pi05_base_jax/source_manifest.json
test ! -e artifacts/checkpoints/pi05_base_openpi
"$VLA_MODEL_PYTHON" -m vla_adapt.cli lock-upstream --rlinf "$RLINF_ROOT" \
  --output "artifacts/conversion-source-${SLURM_JOB_ID}.json"
timeout 180 "$VLA_MODEL_PYTHON" -u -c \
  'from rlinf.models.embodiment.openpi import get_model; from rlinf.models.embodiment.openpi.pi0 import Pi0; from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config; print("Model runtime imports passed")'

exec "$VLA_MODEL_PYTHON" -u -m rlinf.utils.ckpt_convertor.openpi.convert \
  --mode jax_to_openpi \
  --input-model "$VLA_REPO/artifacts/checkpoints/pi05_base_jax" \
  --input-norm-stats "$VLA_REPO/artifacts/pi05-preparation/norm_stats.json" \
  --output-model "$VLA_REPO/artifacts/checkpoints/pi05_base_openpi" \
  --output-norm-stats "$VLA_REPO/artifacts/checkpoints/pi05_base_openpi/task/norm_stats.json" \
  --action-dim 32 --action-horizon 10 --max-token-len 200
