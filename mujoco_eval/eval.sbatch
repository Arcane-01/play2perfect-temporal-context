#!/bin/bash
# Zero-shot MuJoCo eval of the tight_insertion policies (CPU only; resumable after preemption).
#   sbatch mujoco_eval/eval.sbatch                         # all policies x all conditions
#   POLICIES="released" CONDS="nominal" EPISODES=50 sbatch mujoco_eval/eval.sbatch
#SBATCH --job-name=mujoco-eval
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/scripts/paths.sh"   # paths, python, checkpoints (CKPT)
PY=$MUJOCO_PY
OUT=${OUT:-$RESULTS/mujoco}
EPISODES=${EPISODES:-200}
cd "$REPO"
echo "host=$(hostname) cpus=$SLURM_CPUS_PER_TASK"
for c in ${CONDS:-nominal train obsdelay6 obsdelay10 actdelay6}; do
  for p in ${POLICIES:-released bptt32 hist12}; do
    f="$OUT/${p}_${c}.json"
    if [ -f "$f" ] && grep -q '"success_rate"' "$f"; then echo "skip $p $c (done)"; continue; fi
    echo "=== $p $c"
    "$PY" mujoco_eval/run_eval.py --ckpt "${CKPT[$p]}" --cond "$c" --episodes "$EPISODES" \
      --workers "$SLURM_CPUS_PER_TASK" --out "$f" 2>&1 | grep --line-buffered -E "SUCCESS|resuming|Error|Traceback" || true
  done
done
"$PY" mujoco_eval/summarize.py "$OUT"
