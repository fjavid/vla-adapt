#!/bin/bash
#SBATCH --job-name=vla-data-check
#SBATCH --account=def-mmehride_cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=artifacts/data-validation-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${VLA_MODEL_PYTHON:?Set the inference runtime Python path}"
export PYTHONPATH="$PWD/src"
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK}"
export OMP_NUM_THREADS=1
"$VLA_MODEL_PYTHON" -m unittest discover -s tests -v
"$VLA_MODEL_PYTHON" -m vla_adapt.cli validate-data --task insertion \
    --dataset artifacts/datasets/insertion-400 \
    --output "artifacts/data-validation-${SLURM_JOB_ID}"
