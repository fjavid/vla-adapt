#!/bin/bash
#SBATCH --job-name=vla-runtime-pack
#SBATCH --account=def-mmehride_cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=artifacts/runtime-pack-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${VLA_MODEL_PYTHON:?Set the existing inference runtime Python path}"
runtime_root="$(dirname "$(dirname "$VLA_MODEL_PYTHON")")"
archive="$PWD/artifacts/venvs/pi05-runtime.tar"
test ! -e "$archive"
tar --create --file="$archive.partial" --directory="$runtime_root" \
    --exclude='*/__pycache__' --exclude='*.pyc' .
mv "$archive.partial" "$archive"
sha256sum "$archive" > "$archive.sha256"
stat --format='Runtime archive: %s bytes' "$archive"
