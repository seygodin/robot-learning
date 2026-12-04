#!/bin/bash
# Evaluate one checkpoint with tasks split into parallel processes over several GPUs.
# Resumable: finished tasks are skipped, unfinished ones continue from their last episode.
# Usage: tools/eval_split.sh <ckpt_dir> <seed> <gpu_list e.g. 4,6> [task_list, default 0..9]
set -euo pipefail
CKPT=$1; SEED=$2; IFS=, read -ra GPUS <<< "$3"; TASKS=${4:-0,1,2,3,4,5,6,7,8,9}
cd "$(dirname "$0")/.."
NAME=$(basename "$CKPT"); OUT="logs/split_${NAME}_seed${SEED}"; mkdir -p "$OUT"
PY=/home1/kus0505/miniconda3/envs/piper_sim/bin/python
IFS=, read -ra TL <<< "$TASKS"; i=0; pids=()
for t in "${TL[@]}"; do
  [ -f "$OUT/task$t.json" ] && { echo "task $t already done, skipping"; continue; }
  g=${GPUS[$(( i % ${#GPUS[@]} ))]}; i=$((i+1))
  env -u DISPLAY -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="$g" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
    "$PY" tools/eval_tasks.py --ckpt-dir "$CKPT" --seed "$SEED" --tasks "$t" --json "$OUT/task$t.json" >> "$OUT/task$t.log" 2>&1 &
  pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
"$PY" - "$OUT" <<'PY'
import json, glob, sys
r = {}
for f in glob.glob(sys.argv[1] + "/task*.json"):
    d = json.load(open(f)); r.update({int(k): v for k, v in d["tasks"].items()})
for t in sorted(r): print(f"task {t}: {r[t]['success']}/{r[t]['episodes']}  ({r[t]['seconds']:.0f}s)")
if len(r) == 10: print(f"AVERAGE over 10 tasks: {sum(v['success']/v['episodes'] for v in r.values())/10:.1%}")
PY
exit $fail
