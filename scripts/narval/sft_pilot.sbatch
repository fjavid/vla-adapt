#!/bin/bash
#SBATCH --job-name=vla-sft-pilot
#SBATCH --account=def-mmehride_gpu
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=artifacts/sft-pilot-%j.log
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
export OPENPI_DATA_HOME="$PWD/artifacts/assets/.cache/openpi" MS_ASSET_DIR="$PWD/artifacts/assets/.maniskill"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
vla_python="$SLURM_TMPDIR/pi05-runtime/bin/python"
vla_output="artifacts/sft-pilot-${SLURM_JOB_ID}"
mkdir "$vla_output"
"$vla_python" -m unittest discover -s tests -v
timeout 1200 "$vla_python" -m vla_adapt.sft_pilot run \
    --checkpoint "$SLURM_TMPDIR/checkpoint" --output "$vla_output/training"
export PYTHONPATH="$PWD/src:$PWD/external/RLinf"
timeout 480 "$vla_python" -m vla_adapt.evaluation --rlinf external/RLinf \
    --checkpoint "$SLURM_TMPDIR/checkpoint" --validation-episodes 10 --output "$vla_output/base"
for vla_step in 500 1000; do
    timeout 90 cp "$vla_output/training/step-${vla_step}.pt" "$SLURM_TMPDIR/pilot-step-${vla_step}.pt"
    timeout 480 "$vla_python" -m vla_adapt.evaluation --rlinf external/RLinf \
        --checkpoint "$SLURM_TMPDIR/checkpoint" --validation-episodes 10 \
        --sft-checkpoint "$SLURM_TMPDIR/pilot-step-${vla_step}.pt" \
        --sft-manifest "$vla_output/training/step-${vla_step}.manifest.json" \
        --output "$vla_output/evaluation-${vla_step}"
done
"$vla_python" -m vla_adapt.sft_pilot summarize --root "$vla_output"
