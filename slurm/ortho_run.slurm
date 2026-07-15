#!/bin/bash
#SBATCH --job-name=ortho_run
#SBATCH --partition=gpu
#SBATCH --account=cai_leg
#SBATCH --time=0-23:30:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=12
#SBATCH --gpus=1
#SBATCH --chdir=/path/to/sfem-surrogate-modeling
#SBATCH --output=/path/to/sfem-surrogate-modeling/logs/%x_%j.out
#SBATCH --error=/path/to/sfem-surrogate-modeling/logs/%x_%j.err
#SBATCH --open-mode=append

set -euo pipefail
set -x

# ---------- Paths ----------
PROJECT_DIR="/path/to/sfem-surrogate-modeling"
LOG_DIR="/path/to/sfem-surrogate-modeling/logs"
VENV_DIR="/path/to/venvs/morl_env_py312"
PIP_CACHE="/path/to/pip-cache"
mkdir -p "$LOG_DIR" "$PIP_CACHE"

# ---------- Threads ----------
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ---------- Modules ----------
module purge
module load python/3.12.4

# ---------- Venv ----------
if [ -d "$VENV_DIR" ]; then
  echo "[INFO] Reusing venv at $VENV_DIR"
else
  echo "[SETUP] Creating venv at $VENV_DIR"
  python3 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"

# ---------- Keep installs inside venv only ----------
unset PYTHONPATH
export PYTHONNOUSERSITE=1
unset PYTHONUSERBASE PIP_TARGET PIP_PREFIX
export PIP_CONFIG_FILE=/dev/null
export PIP_DISABLE_PIP_VERSION_CHECK=1

python -m pip install -U pip wheel setuptools --cache-dir "$PIP_CACHE" --no-input

# ---------- Core stack (Torch first; no requirements.txt pass) ----------
python - <<'PY'
import subprocess, sys
def pip(*args): subprocess.check_call([sys.executable,'-m','pip',*args])

# 1) Torch + CUDA 12.4 (bundled, no CUDA module needed)
pip('install',
    'datasets==4.6.0',
    'deepxde==1.15.0',
    'matplotlib==3.10.8',
    'pyyaml==6.0.3',
    'scikit-learn==1.8.0',
    'scipy==1.17.1',
    'numpy==2.4.2',
    'h5py==3.15.1',
    'wandb'
)

# PyTorch Geometric compiled extensions (matching torch==2.5.1+cu124)
pip('install',
    'pyg_lib==0.4.0+pt25cu124',
    'torch_scatter==2.1.2+pt25cu124',
    'torch_sparse==0.6.18+pt25cu124',
    'torch_cluster==1.6.3+pt25cu124',
    'torch_spline_conv==1.2.2+pt25cu124',
    '-f', 'https://data.pyg.org/whl/torch-2.5.1+cu124.html'
)

# PyG main package (pure python)
pip('install', 'torch_geometric==2.7.0')
PY

# ---------- Print where things actually are ----------
python - <<'PY'
import sys, torch, numpy
print("[PYTHON]", sys.executable)
print("[NUMPY ]", numpy.__version__)
print("[TORCH ]", torch.__version__, "cuda?", torch.cuda.is_available(), "GPUs:", torch.cuda.device_count())
if torch.cuda.is_available(): print("[GPU   ]", torch.cuda.get_device_name(0))

PY





# ---------- Weights & Biases (assumes you've run `wandb login` once) ----------
: "${WANDB_API_KEY:?Set WANDB_API_KEY in the job environment or log in with wandb before submission}"
export WANDB_PROJECT="vt2-orthosense"
export WANDB_ENTITY="tobr2000-zhaw"
export WANDB_MODE=online
export WANDB_DIR="$LOG_DIR/wandb"
export WANDB_NAME="Ortho_${SLURM_JOB_ID}"
export WANDB_TAGS="vt2, orthosense"

export CUBLAS_WORKSPACE_CONFIG=:4096:8

# ---------- Run ----------
cd "$PROJECT_DIR"
echo "[RUN] Start $(date)"
python -u sfem_orchestrator_ffn.py

echo "[RUN] End $(date)"
