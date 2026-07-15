#!/usr/bin/env bash
# Compute SFEM scalar-mean and node-level ridge regression baselines from the packet cache.

#SBATCH --job-name=sfem_reg
#SBATCH --partition=cpu
#SBATCH --account=cai_leg
#SBATCH --time=04:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=16
#SBATCH --chdir=/path/to/sfem-surrogate-modeling
#SBATCH --output=/path/to/sfem-surrogate-modeling/logs/sfem_reg_%j.out
#SBATCH --error=/path/to/sfem-surrogate-modeling/logs/sfem_reg_%j.err

set -euo pipefail
set -x

PROJECT_DIR="${PROJECT_DIR:-/path/to/sfem-surrogate-modeling}"
CACHE_ROOT="${CACHE_ROOT:-${PROJECT_DIR}/sfem_cache}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/sfem_regression_report}"
VENV_DIR="${VENV_DIR:-/path/to/venvs/sfem_regression_py312}"
PIP_CACHE="${PIP_CACHE:-/path/to/pip-cache}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-0}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:-0}"
MAX_TRAIN_NODES="${MAX_TRAIN_NODES:-750000}"
MODEL_CACHE="${MODEL_CACHE:-gnn}"

mkdir -p "${PROJECT_DIR}/logs" "${PIP_CACHE}"
cd "${PROJECT_DIR}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONUNBUFFERED=1

module purge
module load python/3.12.4

if [[ ! -d "${VENV_DIR}" ]]; then
  python3 -m venv "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
unset PYTHONPATH
export PYTHONNOUSERSITE=1
unset PYTHONUSERBASE PIP_TARGET PIP_PREFIX
export PIP_CONFIG_FILE=/dev/null
export PIP_DISABLE_PIP_VERSION_CHECK=1

python -m pip install -U pip wheel "setuptools<82" --cache-dir "${PIP_CACHE}" --no-input
python -m pip install numpy pyyaml torch --cache-dir "${PIP_CACHE}" --no-input

python -u analyze_sfem_regression.py \
  --cache-root "${CACHE_ROOT}" \
  --out-dir "${OUT_DIR}" \
  --model-cache "${MODEL_CACHE}" \
  --max-train-samples "${MAX_TRAIN_SAMPLES}" \
  --max-eval-samples "${MAX_EVAL_SAMPLES}" \
  --max-train-nodes "${MAX_TRAIN_NODES}"
