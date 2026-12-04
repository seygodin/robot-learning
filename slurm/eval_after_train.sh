#!/bin/bash
# Wait until a training log reports completion, then evaluate that checkpoint.
# Usage: slurm/eval_after_train.sh <gpu_id> <name> <train_seed> <eval_seed>
set -u
GPU=$1; NAME=$2; TSEED=$3; ESEED=$4
cd "$(dirname "$0")/.."
LOG="logs/train_${NAME}_seed${TSEED}.log"
until grep -qE "train_hours=|Traceback" "$LOG" 2>/dev/null; do sleep 60; done
grep -q Traceback "$LOG" && { echo "training failed: $LOG"; exit 1; }
exec slurm/eval_local.sh "$GPU" "checkpoint/$NAME" "$ESEED"
