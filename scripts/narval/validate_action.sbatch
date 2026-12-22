#!/bin/bash
#SBATCH --job-name=vla-action-check
#SBATCH --account=def-mmehride_gpu
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=artifacts/action-validation-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${SLURM_TMPDIR:?Narval node-local temporary directory is required}"
archive="$PWD/artifacts/venvs/pi05-runtime.tar"
printf 'Unpacking inference runtime to node-local storage\n'
mkdir "$SLURM_TMPDIR/pi05-runtime"
timeout 180 tar --extract --file="$archive" --directory="$SLURM_TMPDIR/pi05-runtime" --blocking-factor=2048
VLA_ACTION_PYTHON="$SLURM_TMPDIR/pi05-runtime/bin/python"
export PYTHONPATH="$PWD/src:$PWD/external/RLinf"
export OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENPI_DATA_HOME="$PWD/artifacts/assets/.cache/openpi"
export MS_ASSET_DIR="$PWD/artifacts/assets/.maniskill"
"$VLA_ACTION_PYTHON" -m unittest discover -s tests -v
timeout 600 "$VLA_ACTION_PYTHON" -m vla_adapt.action_validation \
    --rlinf "$PWD/external/RLinf" \
    --checkpoint "$PWD/artifacts/checkpoints/pi05_base_openpi" \
    --norm-stats "$PWD/manifests/insertion_train_norm_stats.json" \
    --output "artifacts/action-validation-${SLURM_JOB_ID}"
