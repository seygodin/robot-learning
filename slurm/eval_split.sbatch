#!/bin/bash
# Split evaluation (tools/eval_split.sh: 10 tasks in parallel, resumable) as its own Slurm job.
# Usage: sbatch -J eval_<name> slurm/eval_split.sbatch <ckpt_dir> [seed=42] [tasks=0,...,9]
#SBATCH --partition=A6000
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm_%x_%j.out

set -euo pipefail
CKPT=${1:?ckpt dir required}; SEED=${2:-42}; TASKS=${3:-0,1,2,3,4,5,6,7,8,9}
cd "${SLURM_SUBMIT_DIR}"
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) ckpt=${CKPT} seed=${SEED} start=$(date -Iseconds)"
tools/eval_split.sh "${CKPT}" "${SEED}" "${CUDA_VISIBLE_DEVICES:-0}" "${TASKS}" | tee "logs/split_$(basename "${CKPT}")_seed${SEED}.summary"
echo "end=$(date -Iseconds)"
