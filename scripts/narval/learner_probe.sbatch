#!/bin/bash
#SBATCH --job-name=vla-learner-probe
#SBATCH --account=def-mmehride_gpu
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=artifacts/learner-probe-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${SLURM_TMPDIR:?}"
mkdir "$SLURM_TMPDIR/pi05-runtime" "$SLURM_TMPDIR/loader-packages"
timeout 180 tar -xf artifacts/venvs/pi05-runtime.tar -C "$SLURM_TMPDIR/pi05-runtime" --blocking-factor=2048
timeout 60 tar -xf artifacts/loader-packages.tar -C "$SLURM_TMPDIR/loader-packages"
timeout 180 cp -a artifacts/checkpoints/pi05_base_openpi "$SLURM_TMPDIR/checkpoint"
export PYTHONPATH="$PWD/src:$PWD/external/RLinf:$SLURM_TMPDIR/loader-packages"
export HF_HOME="$SLURM_TMPDIR/huggingface" HF_DATASETS_CACHE="$SLURM_TMPDIR/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OPENPI_DATA_HOME="$PWD/artifacts/assets/.cache/openpi"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4
"$SLURM_TMPDIR/pi05-runtime/bin/python" -m unittest discover -s tests -v
timeout 1000 "$SLURM_TMPDIR/pi05-runtime/bin/python" -m vla_adapt.learner_probe \
    --rlinf "$PWD/external/RLinf" --checkpoint "$SLURM_TMPDIR/checkpoint" \
    --dataset "$PWD/artifacts/datasets/insertion-400" \
    --output "artifacts/learner-probe-${SLURM_JOB_ID}"
