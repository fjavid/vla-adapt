#!/bin/bash
#SBATCH --job-name=vla-loader-check
#SBATCH --account=def-mmehride_cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=artifacts/loader-validation-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${SLURM_TMPDIR:?}"
mkdir "$SLURM_TMPDIR/pi05-runtime" "$SLURM_TMPDIR/loader-packages"
timeout 180 tar -xf artifacts/venvs/pi05-runtime.tar -C "$SLURM_TMPDIR/pi05-runtime" --blocking-factor=2048
timeout 180 tar -xf artifacts/loader-packages.tar -C "$SLURM_TMPDIR/loader-packages"
VLA_LOADER_PYTHON="$SLURM_TMPDIR/pi05-runtime/bin/python"
export PYTHONPATH="$PWD/src:$PWD/external/RLinf:$SLURM_TMPDIR/loader-packages"
export HF_HOME="$SLURM_TMPDIR/huggingface" HF_DATASETS_CACHE="$SLURM_TMPDIR/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OPENPI_DATA_HOME="$PWD/artifacts/assets/.cache/openpi"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4
"$VLA_LOADER_PYTHON" -m unittest discover -s tests -v
timeout 1400 "$VLA_LOADER_PYTHON" -m vla_adapt.loader_validation \
    --rlinf "$PWD/external/RLinf" \
    --dataset "$PWD/artifacts/datasets/insertion-400" \
    --output "artifacts/loader-validation-${SLURM_JOB_ID}"
