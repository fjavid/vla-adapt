#!/bin/bash
#SBATCH --job-name=vla-evaluate-sft
#SBATCH --account=def-mmehride_gpu
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --output=artifacts/evaluation-sft-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${SLURM_TMPDIR:?}"
mkdir "$SLURM_TMPDIR/pi05-runtime"
timeout 180 tar -xf artifacts/venvs/pi05-runtime.tar -C "$SLURM_TMPDIR/pi05-runtime" --blocking-factor=2048
timeout 180 cp -a artifacts/checkpoints/pi05_base_openpi "$SLURM_TMPDIR/checkpoint"
timeout 120 cp artifacts/sft-smoke-13000734/reference/step-16.pt "$SLURM_TMPDIR/sft-step-16.pt"
export PYTHONPATH="$PWD/src:$PWD/external/RLinf" OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled JAX_PLATFORMS=cpu
export OPENPI_DATA_HOME="$PWD/artifacts/assets/.cache/openpi" MS_ASSET_DIR="$PWD/artifacts/assets/.maniskill"
"$SLURM_TMPDIR/pi05-runtime/bin/python" -m unittest discover -s tests -v
timeout 660 "$SLURM_TMPDIR/pi05-runtime/bin/python" -m vla_adapt.evaluation \
    --rlinf "$PWD/external/RLinf" --checkpoint "$SLURM_TMPDIR/checkpoint" \
    --sft-checkpoint "$SLURM_TMPDIR/sft-step-16.pt" \
    --output "artifacts/evaluation-sft-${SLURM_JOB_ID}"
