#!/bin/bash
# MuJoCo counterpart of superdex_eval/ablate.sbatch "clear": hole clearance 0.5 -> 2 mm per side, nominal, all policies.
#   sbatch mujoco_eval/ablate.sbatch
#SBATCH --job-name=mj-clear
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/scripts/paths.sh"   # paths, python, checkpoints (CKPT)
PY=$MUJOCO_PY
OUT=${OUT:-$RESULTS/mujoco_ablate/clear}
cd "$REPO"
for p in hist12 released bptt32; do
  f="$OUT/${p}_nominal.json"
  if [ -f "$f" ] && grep -q '"success_rate"' "$f"; then echo "skip $p"; continue; fi
  echo "=== $p"
  "$PY" mujoco_eval/run_eval.py --ckpt "${CKPT[$p]}" --cond nominal --episodes 200 \
    --workers "$SLURM_CPUS_PER_TASK" --phys hole_widen=0.0015 --out "$f" 2>&1 \
    | grep --line-buffered -E "SUCCESS|resuming|Error|error|\[[0-9]+0/" || true
done
