#!/bin/bash
# Train on a local GPU (no Slurm). Logs wall-clock time for manifest.json's train_hours.
# Usage: slurm/train_local.sh <gpu_id> <model_name> <out_dir> <seed> [extra train.py args...]
set -euo pipefail
GPU=$1; MODEL=$2; OUT=$3; SEED=$4; shift 4
cd "$(dirname "$0")/.."
mkdir -p logs
LOG="logs/train_$(basename "$OUT")_seed${SEED}.log"
{
  echo "start=$(date -Is) host=$(hostname) gpu=$GPU model=$MODEL out=$OUT seed=$SEED args=$*"
  echo "git=$(git rev-parse --short HEAD) dirty=$(git status --porcelain model.py | wc -l)"
  T0=$(date +%s)
  env -u DISPLAY -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="$GPU" \
    /home1/kus0505/miniconda3/envs/piper_sim/bin/python train.py \
    --model "$MODEL" --out "$OUT" --seed "$SEED" "$@"
  T1=$(date +%s)
  echo "end=$(date -Is) train_seconds=$((T1-T0)) train_hours=$(awk "BEGIN{printf \"%.2f\", ($T1-$T0)/3600}")"
} > "$LOG" 2>&1
