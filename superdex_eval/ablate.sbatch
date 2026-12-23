#!/bin/bash
# Physics ablations of the SuperDex zero-shot gap (nominal condition, all policies). One check per job:
#   for a in fric contact hull clear; do ABL=$a sbatch --job-name=sdx-$a superdex_eval/ablate.sbatch; done
#   fric    fingertip friction 1.5 -> 2.0, so the geometric-mean grip friction = 1.0 (= Isaac's average)
#   contact penalty ramp 1 mm -> 0.1 mm (smoothing 0.5 -> 0.05 mm) with 4x substeps (480 Hz)
#   hull    robot links collide as convex hulls (as PhysX and MuJoCo) instead of open-mesh SDFs
#   clear   hole clearance 0.5 -> 2 mm per side
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/scripts/paths.sh"   # paths, python, checkpoints (CKPT)
PY=$SUPERDEX_PY
declare -A PHYS=(
  [fric]="--phys fingertip_friction=2.0"
  [contact]="--phys smoothing=5e-05 --phys substeps=8"
  [hull]="--phys hull=1"
  [clear]="--phys hole_widen=0.0015"
)
ABL=${ABL:?set ABL to one of ${!PHYS[*]}}
OUT=${OUT:-$RESULTS/superdex_ablate/$ABL}
COND=${COND:-nominal}
EPISODES=${EPISODES:-200}
WORKERS=$(( SLURM_CPUS_PER_TASK / 2 ))
cd "$REPO"
echo "host=$(hostname) abl=$ABL phys=${PHYS[$ABL]} workers=$WORKERS"
for p in ${POLICIES:-hist12 released bptt32}; do
  f="$OUT/${p}_${COND}.json"
  if [ -f "$f" ] && grep -q '"success_rate"' "$f"; then echo "skip $p (done)"; continue; fi
  echo "=== $p"
  # shellcheck disable=SC2086
  "$PY" superdex_eval/run_eval.py --ckpt "${CKPT[$p]}" --cond "$COND" --episodes "$EPISODES" \
    --workers "$WORKERS" --threads 2 ${PHYS[$ABL]} --out "$f" 2>&1 \
    | grep --line-buffered -vE "WARN|SDF sign|closed surface|open boundar|collider mesh|^\s*$" \
    | grep --line-buffered -E "SUCCESS|resuming|Error|error|\[[0-9]+0/" || true
done
