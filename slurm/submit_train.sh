#!/bin/bash
# Submit a training job plus a split-eval job (seed 42) that starts only if training succeeds.
# Usage: slurm/submit_train.sh <job_name> <model_name> <out_dir> <seed> [extra train.py args...]
set -euo pipefail
NAME=$1; MODEL=$2; OUT=$3; SEED=$4; shift 4
cd "$(dirname "$0")/.."
TJ=$(sbatch --parsable -J "$NAME" slurm/train.sbatch "$MODEL" "$OUT" "$SEED" "$@")
EJ=$(sbatch --parsable -J "eval_$NAME" --dependency=afterok:"$TJ" slurm/eval_split.sbatch "$OUT" 42)
echo "train job $TJ -> eval job $EJ ($OUT)"
