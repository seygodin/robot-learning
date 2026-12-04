#!/bin/bash
# Usage: sbatch slurm/eval.sbatch <ckpt_dir> [seed] [extra args...]
#   e.g. sbatch slurm/eval.sbatch checkpoint/act_baseline 42
#SBATCH --job-name=piper_eval
#SBATCH --partition=A6000
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
CKPT=${1:?ckpt dir required}
SEED=${2:-42}
shift $(( $# >= 2 ? 2 : 1 ))

cd "${SLURM_SUBMIT_DIR}"
PY=/home1/kus0505/miniconda3/envs/piper_sim/bin/python   # explicit: a .venv on PATH overrides conda activate
unset DISPLAY                 # force headless EGL via gl_select.py
unset LD_LIBRARY_PATH         # system CUDA 13.1 cuDNN 9.17 clashes with torch-bundled cuDNN 9.19
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONNOUSERSITE=1

echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) ckpt=${CKPT} seed=${SEED}"
"$PY" evaluate_multitask.py --ckpt-dir "${CKPT}" --seed "${SEED}" "$@"
