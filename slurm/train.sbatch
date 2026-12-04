#!/bin/bash
# Train in a separate Slurm job (survives interactive-session drops).
# Data + image cache are copied to the job node's local /tmp (NFS random reads are ~100x slower)
# and removed when the job ends.
# Usage: sbatch -J <name> slurm/train.sbatch <model_name> <out_dir> <seed> [extra train.py args...]
#   e.g. sbatch -J act_sg_e200 slurm/train.sbatch act_sg checkpoint/act_sg_e200 0 --epochs 200
#SBATCH --partition=A6000
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/slurm_%x_%j.out

set -euo pipefail
MODEL=$1; OUT=$2; SEED=$3; shift 3
cd "${SLURM_SUBMIT_DIR}"
SRC="${SLURM_SUBMIT_DIR}"
LOCAL="/tmp/piper_${SLURM_JOB_ID}"
cleanup() { rm -rf "${LOCAL}"; }
trap cleanup EXIT

echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) job=${SLURM_JOB_ID}"
mkdir -p "${LOCAL}"
T0=$(date +%s)
cp -a "${SRC}/piper_data" "${LOCAL}/" & cp -a "${SRC}/piper_data_cache" "${LOCAL}/" & wait
echo "copied data to ${LOCAL} in $(( $(date +%s) - T0 ))s"

# Same launcher as local runs (explicit env python, no LD_LIBRARY_PATH, no ~/.local site);
# it writes logs/train_<basename OUT>_seed<SEED>.log including train_hours.
CUDA_VISIBLE_DEVICES_SAVED=${CUDA_VISIBLE_DEVICES:-0}
slurm/train_local.sh "${CUDA_VISIBLE_DEVICES_SAVED}" "${MODEL}" "${OUT}" "${SEED}" \
  --data "${LOCAL}/piper_data" "$@"
grep -E "best val|train_hours" "logs/train_$(basename "${OUT}")_seed${SEED}.log"
