#!/bin/bash
#SBATCH --job-name=vla-sft-resume
#SBATCH --account=def-mmehride_gpu
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=artifacts/sft-smoke-%j.log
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
export CUBLAS_WORKSPACE_CONFIG=:4096:8
vla_python="$SLURM_TMPDIR/pi05-runtime/bin/python"
vla_output="artifacts/sft-smoke-${SLURM_JOB_ID}"
mkdir "$vla_output"
"$vla_python" -m unittest discover -s tests -v
timeout 500 "$vla_python" -m vla_adapt.sft_smoke run \
    --checkpoint "$SLURM_TMPDIR/checkpoint" --output "$vla_output/reference"
timeout 500 "$vla_python" -m vla_adapt.sft_smoke run \
    --checkpoint "$SLURM_TMPDIR/checkpoint" --output "$vla_output/resumed" \
    --resume "$vla_output/reference/step-8.pt"
"$vla_python" -m vla_adapt.sft_smoke compare \
    --reference "$vla_output/reference" --resumed "$vla_output/resumed" \
    --output "$vla_output/comparison.json"
