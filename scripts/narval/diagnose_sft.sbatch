#!/bin/bash
#SBATCH --job-name=vla-diagnose-sft
#SBATCH --account=def-mmehride_gpu
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=artifacts/failure-diagnosis-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${SLURM_TMPDIR:?}"
mkdir "$SLURM_TMPDIR/pi05-runtime"
timeout 180 tar -xf artifacts/venvs/pi05-runtime.tar -C "$SLURM_TMPDIR/pi05-runtime" --blocking-factor=2048
timeout 180 cp -a artifacts/checkpoints/pi05_base_openpi "$SLURM_TMPDIR/checkpoint"
export PYTHONPATH="$PWD/src:$PWD/external/RLinf" OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled JAX_PLATFORMS=cpu
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENPI_DATA_HOME="$PWD/artifacts/assets/.cache/openpi" MS_ASSET_DIR="$PWD/artifacts/assets/.maniskill"
vla_python="$SLURM_TMPDIR/pi05-runtime/bin/python"
vla_output="artifacts/failure-diagnosis-${SLURM_JOB_ID}"
mkdir "$vla_output"
timeout 120 "$vla_python" -m unittest discover -s tests -v
timeout 300 "$vla_python" -m vla_adapt.evaluation --rlinf external/RLinf \
    --checkpoint "$SLURM_TMPDIR/checkpoint" --failure-diagnosis --output "$vla_output/base"
for vla_step in 500 1000; do
    timeout 90 cp "artifacts/sft-pilot-13070725/training/step-${vla_step}.pt" "$SLURM_TMPDIR/pilot-step-${vla_step}.pt"
    timeout 300 "$vla_python" -m vla_adapt.evaluation --rlinf external/RLinf \
        --checkpoint "$SLURM_TMPDIR/checkpoint" --failure-diagnosis \
        --sft-checkpoint "$SLURM_TMPDIR/pilot-step-${vla_step}.pt" \
        --sft-manifest "artifacts/sft-pilot-13070725/training/step-${vla_step}.manifest.json" \
        --output "$vla_output/evaluation-${vla_step}"
done
timeout 30 "$vla_python" -m vla_adapt.rollout_diagnostics \
    --root artifacts/sft-pilot-13070725 --replay "$vla_output" \
    --output "$vla_output/replay_parity.json"
