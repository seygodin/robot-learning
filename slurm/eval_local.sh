#!/bin/bash
# Run evaluation on a local GPU (no Slurm submission).
# Usage: slurm/eval_local.sh <gpu_id> <ckpt_dir> <seed> [extra args...]
set -euo pipefail
GPU=$1; CKPT=$2; SEED=$3; shift 3
cd "$(dirname "$0")/.."
mkdir -p logs
NAME=$(basename "$CKPT")
exec env -u DISPLAY -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="$GPU" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
  /home1/kus0505/miniconda3/envs/piper_sim/bin/python evaluate_multitask.py \
  --ckpt-dir "$CKPT" --seed "$SEED" "$@" > "logs/eval_${NAME}_seed${SEED}.log" 2>&1
