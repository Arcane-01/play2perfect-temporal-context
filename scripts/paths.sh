# Paths shared by the MuJoCo / SuperDex eval scripts. Sourced by the sbatch files; override any of
# these from the environment, e.g. `RESULTS=/scratch/me/results sbatch superdex_eval/eval.sbatch`.
#
#   REPO          repo root (default: the directory sbatch was called from)
#   WORK          results, logs and caches (default: $REPO/work)
#   RESULTS       eval results, one subdirectory per simulator/setup (default: $WORK/results)
#   MEMORY_CKPTS  LSTM-32 / History-12 checkpoints, see `download_checkpoints.py --what memory`
#   ISAAC_STARTS  Isaac's recorded start states for tight insertion (downloaded with the checkpoints)
#   SUPERDEX_PY / MUJOCO_PY   python of the environment with SuperDex / MuJoCo installed

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
WORK=${WORK:-$REPO/work}
RESULTS=${RESULTS:-$WORK/results}
MEMORY_CKPTS=${MEMORY_CKPTS:-$REPO/pretrained_memory}
ISAAC_STARTS=${ISAAC_STARTS:-$MEMORY_CKPTS/isaac_ref_tight_insertion_n1024_s0.npz}
SUPERDEX_PY=${SUPERDEX_PY:-python}
MUJOCO_PY=${MUJOCO_PY:-python}
export TMPDIR=${TMPDIR:-$WORK/tmp}
mkdir -p "$TMPDIR"

declare -A CKPT=(
  [released]=$REPO/pretrained_assembly/tight_insertion/model.pth
  [bptt32]=$MEMORY_CKPTS/lstm32_tight_insertion/model.pth
  [hist12]=$MEMORY_CKPTS/hist12_tight_insertion/model.pth
)
