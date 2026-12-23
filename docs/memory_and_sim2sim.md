# Memory variants and sim-to-sim evaluation

This fork extends Play2Perfect's tight-insertion task with two questions:

1. **Does a longer memory make the policy more robust to sensing and actuation delays?** We
   fine-tune two memory variants from the Play2Perfect play policy and test them under delays
   and noise larger than those seen in training.
2. **Do the Isaac Lab-trained policies transfer to other simulators?** We evaluate the released
   policy and both memory variants zero-shot in MuJoCo and SuperDex.

<p align="center"><img src="media/three_sims.jpg" alt="The tight-insertion policy in Isaac Lab, MuJoCo and SuperDex" width="100%"></p>

## Policies

| Name | What changes | Checkpoint |
|---|---|---|
| Released | Play2Perfect's released tight-insertion policy (LSTM, 16-step BPTT) | `pretrained_assembly/tight_insertion/model.pth` |
| LSTM-32 | Same network, trained with a 32-step BPTT window (`horizon_length = seq_length = 32`) | `pretrained_memory/lstm32_tight_insertion/model.pth` |
| History-12 | Also gives the actor the last 12 steps of `keypoints_rel_goal`, `keypoints_rel_palm` and `prev_action_targets` (53 dims per step) | `pretrained_memory/hist12_tight_insertion/model.pth` |

Both variants start from the Stage-1 play policy (`pretrained_policy/model.pth`), not from the
released specialist, and are trained with the released Stage-2 SAPG setup for the same frame
budget as the released policy (about 27.4B frames). For History-12, the input weights of the new
history features start at zero
([`pad_checkpoint.py`](../scripts/history_experiment/pad_checkpoint.py)), so at the start of
fine-tuning it behaves exactly like the play policy.

## Results

Tight-insertion success rate (%). Each row changes one perturbation from its training value
and keeps the rest of the training randomization. In training, observations and actions are
delayed by 0–2 control steps and the object pose by 0–9 steps (policy at 60 Hz, so 9 steps =
150 ms), with object-pose noise of 1 cm / 5°.

| Condition | Simulator | Released | LSTM-32 | History-12 |
|---|---|:-:|:-:|:-:|
| Training conditions | Isaac Lab | 98.4 | **99.0** | 98.4 |
|  | MuJoCo | 94.5 | **95.8** | 89.9 |
|  | SuperDex | 87.9 | **92.3** | 90.6 |
| Obj. pose delay 0–19 | Isaac Lab | 97.5 | **98.8** | 98.7 |
|  | MuJoCo | **93.9** | 93.3 | 85.1 |
|  | SuperDex | 89.2 | **94.0** | 89.4 |
| Obj. pose noise 3× | Isaac Lab | 97.8 | **98.6** | 98.0 |
|  | MuJoCo | 94.5 | **95.2** | 89.1 |
|  | SuperDex | 80.7 | **93.7** | 91.6 |
| Obs. delay 0–5 | Isaac Lab | 83.1 | **97.5** | 95.2 |
|  | MuJoCo | 86.0 | **89.1** | 83.2 |
|  | SuperDex | 57.3 | 79.2 | **80.5** |
| Obs. delay 0–9 | Isaac Lab | 27.9 | **77.0** | 59.0 |
|  | MuJoCo | 46.1 | **73.9** | 60.6 |
|  | SuperDex | 26.6 | 40.7 | **41.7** |
| Action delay 0–5 | Isaac Lab | 86.2 | **97.9** | 97.2 |
|  | MuJoCo | 88.3 | **94.5** | 87.6 |
|  | SuperDex | 69.7 | **88.0** | 83.4 |

Isaac: 1024 episodes; MuJoCo: 200 sampled initial states; SuperDex: Isaac's first 256 recorded
start states, dense meshes. Episodes that end within 100 steps without success (bad
initializations) are excluded, as in Play2Perfect's evaluation.

In short, both memory variants hold up much better than the released policy under observation
and action delay, in all three simulators, and LSTM-32 also transfers best under the training
conditions. Explicit history mostly does not beat the longer LSTM window.

## Setup

Follow the main [installation](../README.md#installation) for Isaac Lab, then:

```bash
python download_checkpoints.py --what play       # Stage-1 play policy
python download_checkpoints.py --what assembly   # released policies (Released baseline)
python download_checkpoints.py --what memory     # LSTM-32, History-12, Isaac start states
```

The memory checkpoints are attached to this repo's
[v1.0 release](https://github.com/Arcane-01/play2perfect/releases/tag/v1.0) (with SHA-256 sums)
and are saved to `pretrained_memory/<name>/model.pth`. In Isaac Lab, LSTM-32 runs like the released
policy. History-12 needs its observation history turned on: `--override env.obs.history_len 12`
for `evaluation/eval_isaacsim.py`, or `--override env.obs.history_len=12` for
`evaluation/eval_offline.py`. The MuJoCo and SuperDex evaluations read the input size from the
checkpoint and need no extra flags.

The MuJoCo and SuperDex evaluations are CPU-only and use their own Python environments:

```bash
# MuJoCo
uv venv mujoco_venv && uv pip install --python mujoco_venv mujoco torch numpy imageio imageio-ffmpeg
# SuperDex: see https://github.com/facebookresearch/project_superdex
uv venv superdex_venv && uv pip install --python superdex_venv superdex==1.1.0 torch numpy
```

All scripts read their paths from the environment (see [`scripts/paths.sh`](../scripts/paths.sh)
and [`scripts/history_experiment/common.sh`](../scripts/history_experiment/common.sh)).
Results, logs and caches go to `work/` by default:

```bash
export MUJOCO_PY=$PWD/mujoco_venv/bin/python SUPERDEX_PY=$PWD/superdex_venv/bin/python
export RESULTS=$PWD/work/results           # optional; this is the default
```

The `.sbatch` files are Slurm jobs. Add your cluster's partition and account on the command line
(`sbatch -p <partition> -A <account> ...`). Run them from the repo root.

## Training the memory variants

```bash
bash scripts/history_experiment/prepare.sh   # downloads the play policy, builds padded checkpoints

VARIANTS="bptt32 hist12" PROBLEMS=tight_insertion SEEDS=42 RUN_TAG=long \
  MAX_FRAMES=27400000000 CHAIN=8 PARTITION=<partition> ACCOUNT=<account> \
  bash scripts/history_experiment/submit_all.sh
```

Each run needs one GPU (24576 environments; the SAPG play checkpoint requires this number).
`CHAIN=n` queues `n` back-to-back jobs that each resume the previous one's checkpoint; pick `n`
from your cluster's job time limit (one run takes several days on an H100). Variant
names are `baseline | bptt<N> | hist<K>[_full][_bptt<N>]`; see
[`common.sh`](../scripts/history_experiment/common.sh). Design notes are in
[`NOTES_history_experiment.md`](../NOTES_history_experiment.md).

To make a smaller release copy of a checkpoint (drops per-environment buffers, keeps the weights
and optimizer):

```bash
python scripts/history_experiment/export_checkpoint.py --in <run>/last/model.pth --out <out>/model.pth
```

## Evaluation

**Isaac Lab** robustness sweep (one policy per job, GPU):

```bash
sbatch --export=ALL,VARIANT=bptt32,PROBLEM=tight_insertion,SEED=42,CKPT=pretrained_memory/lstm32_tight_insertion/model.pth \
  scripts/history_experiment/perturb_eval.sbatch
sbatch --export=ALL,VARIANT=baseline,PROBLEM=tight_insertion,SEED=released,CKPT=pretrained_assembly/tight_insertion/model.pth \
  scripts/history_experiment/perturb_eval.sbatch
python scripts/history_experiment/perturb_table.py
```

**MuJoCo** (all policies × conditions, resumable):

```bash
sbatch mujoco_eval/eval.sbatch
CONDS="nominal obsdelay10" POLICIES="released bptt32" EPISODES=50 sbatch mujoco_eval/eval.sbatch
```

**SuperDex** from Isaac's recorded start states (dense meshes):

```bash
for c in train obsdelay6 obsdelay10 actdelay6 objdelay20 objnoise3x; do
  COND=$c EPISODES=256 sbatch --job-name=sdx-$c superdex_eval/isaac_starts.sbatch
done
python superdex_eval/plot_dense_clear.py   # bar charts -> $RESULTS/plots/superdex_dense_clear/
```

Condition names: `train` (training randomization), `obsdelay6` / `obsdelay10` (observation delay
0–5 / 0–9 steps), `actdelay6` (action delay 0–5), `objdelay15` / `objdelay20` (object-pose delay
0–14 / 0–19), `objnoise2x` / `objnoise3x` (object-pose noise), `nominal` (no delays or noise).

Single-episode tools: `mujoco_eval/record_episode.py` and `superdex_eval/record_episode.py`
(videos / GIFs), `superdex_eval/visualize_scene.py` (Rerun recordings, see
[`STUDIO_ON_LAPTOP.md`](../superdex_eval/STUDIO_ON_LAPTOP.md)).
`superdex_eval/ablate.sbatch` and `mujoco_eval/ablate.sbatch` run the physics ablations (friction,
contact stiffness, convex-hull collisions, wider hole) that we used to find the source of the
SuperDex gap.

### Simulator notes

- **MuJoCo**: policy at 60 Hz; each 120 Hz physics step is split into 8 substeps. Initial
  states are sampled from the same ranges as in Isaac.
- **SuperDex**: policy at 60 Hz, 2 physics substeps (120 Hz). With the coarse collision meshes
  from Play2Perfect's URDFs, the peg passes through the hole walls (SuperDex samples contact at
  points on each triangle), so tight insertion succeeds only about 17% of the time. Rebuilding the
  peg and hole as dense meshes (about 2 mm triangles) and using a 0.1 mm contact threshold
  restores most of the success rate. The task setup is documented in
  [`ISAAC_TASK_SPEC.md`](../superdex_eval/ISAAC_TASK_SPEC.md).

## Attribution

Everything outside `scripts/history_experiment/`, `mujoco_eval/` and `superdex_eval/` is from
the original [Play2Perfect](https://arxiv.org/abs/2606.26428) release (MIT license).
