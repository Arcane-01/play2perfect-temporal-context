#!/bin/bash
# SuperDex (superdex_eval) with two changes on top of the coarse-mesh zero-shot setup: dense peg/hole
# meshes and "clear" contact (PhysicsCfg defaults on branch superdex-dense-mesh-clear-contact), on
# Isaac's 1024 recorded start states. No overlap filter; scoring = eval_offline (<100-step episodes dropped).
#   Isaac starts: $ISAAC_STARTS (scripts/paths.sh), downloaded with `download_checkpoints.py --what memory`.
#   for c in nominal train obsdelay6 obsdelay10 actdelay6 objdelay15 objdelay20 objnoise2x objnoise3x; do
#     COND=$c sbatch --job-name=sdx-isaac-$c superdex_eval/isaac_starts.sbatch; done
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
source "$REPO/scripts/paths.sh"   # paths, python, checkpoints (CKPT)
PY=$SUPERDEX_PY
D=${OUT:-$RESULTS/superdex_dense_clear_isaac_starts}
REF=$ISAAC_STARTS
# RUNS="cond:policy cond:policy ..." runs those in order in this one job; otherwise COND x POLICIES.
if [ -z "${RUNS:-}" ]; then
  COND=${COND:?set COND or RUNS}
  RUNS=$(for p in ${POLICIES:-released bptt32 hist12}; do echo -n "$COND:$p "; done)
fi
EPISODES=${EPISODES:-1024}   # first EPISODES Isaac starts (ids 0..EPISODES-1); raising it later resumes the same file
WORKERS=$(( SLURM_CPUS_PER_TASK / 2 ))
cd "$REPO"
echo "host=$(hostname) runs=$RUNS workers=$WORKERS"
for run in $RUNS; do
  c=${run%%:*}; p=${run##*:}
  f="$D/${p}_${c}.json"
  if [ -f "$f" ] && "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if 'success_rate' in d and d['n_total'] >= int(sys.argv[2]) else 1)" "$f" "$EPISODES"; then
    echo "skip $run (done)"; continue; fi
  echo "=== $run"
  "$PY" superdex_eval/run_eval.py --ckpt "${CKPT[$p]}" --cond "$c" --ref "$REF" --seed0 0 --episodes "$EPISODES" \
    --workers "$WORKERS" --threads 2 --out "$f" 2>&1 \
    | grep --line-buffered -vE "WARN|SDF sign|closed surface|open boundar|collider mesh|^\s*$" \
    | grep --line-buffered -E "SUCCESS|resuming|Error|Traceback|\[[0-9]+0/" || true
done
