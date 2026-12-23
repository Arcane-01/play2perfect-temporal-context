# Temporal Context for Delay-Robust Dexterous Insertion and Sim-to-Sim Transfer

**[Blog post](https://arcane-01.github.io/play2perfect-temporal-context/)** · [Checkpoints](https://github.com/Arcane-01/play2perfect-temporal-context/releases/tag/v1.0) · [Full results](docs/memory_and_sim2sim.md)

This is a fork of [Play2Perfect](https://arxiv.org/abs/2606.26428) (Lum, Kedia et al., 2026),
which pretrains a dexterous arm-hand policy with RL on task-agnostic "play" and then fine-tunes
it on precise assembly. It was done as part of a course project for 16-831 Introduction to Robot Learning
at Carnegie Mellon University (Fall 2026), and adds:

- **Memory variants** of the tight-insertion policy (0.5 mm clearance): one trained with a 32-step
  LSTM window instead of 16 (**LSTM-32**), and one that also receives an explicit history of the
  last 12 observations and actions (**History-12**). Both are much more robust to sensing and
  actuation delays than the released policy.
- **Zero-shot sim-to-sim evaluation** of the Isaac Lab-trained policies in **MuJoCo** and
  **SuperDex**.

<p align="center"><img src="docs/media/three_sims.jpg" alt="The same tight-insertion policy in Isaac Lab (training), MuJoCo and SuperDex" width="100%"></p>
<p align="center"><sub>The same tight-insertion policy in Isaac Lab (where it was trained), MuJoCo and SuperDex.</sub></p>

## Results

Tight-insertion success rate (%) under training conditions and with observation delays up to
9 control steps (150 ms), larger than the 0–2 steps seen in training:

| Condition | Simulator | Released | LSTM-32 | History-12 |
|---|---|:-:|:-:|:-:|
| Training conditions | Isaac Lab | 98.4 | **99.0** | 98.4 |
| | MuJoCo | 94.5 | **95.8** | 89.9 |
| | SuperDex | 87.9 | **92.3** | 90.6 |
| Obs. delay 0–9 steps | Isaac Lab | 27.9 | **77.0** | 59.0 |
| | MuJoCo | 46.1 | **73.9** | 60.6 |
| | SuperDex | 26.6 | 40.7 | **41.7** |

The gains under delay carry over zero-shot to both unseen simulators, and the same holds for
action delays. Full results (six conditions), setup, training and evaluation commands are in
**[docs/memory_and_sim2sim.md](docs/memory_and_sim2sim.md)**.

## Quick start

Install Isaac Lab as in the [original instructions](#installation), then:

```bash
python download_checkpoints.py --what play       # Stage-1 play policy
python download_checkpoints.py --what assembly   # released policies (baseline)
python download_checkpoints.py --what memory     # LSTM-32, History-12, Isaac start states
                                                 # (from this repo's v1.0 release)

# Watch a memory policy in the interactive viewer (http://localhost:8080)
python evaluation/eval_isaacsim.py \
  --checkpoint-path pretrained_memory/lstm32_tight_insertion/model.pth \
  --problem tight_insertion --port 8080
# History-12 also needs its 12-step observation history turned on:
python evaluation/eval_isaacsim.py \
  --checkpoint-path pretrained_memory/hist12_tight_insertion/model.pth \
  --problem tight_insertion --port 8080 --override env.obs.history_len 12

# Zero-shot evaluation in MuJoCo / SuperDex (Slurm, CPU; see the docs for the environments)
sbatch mujoco_eval/eval.sbatch
COND=obsdelay10 EPISODES=256 sbatch superdex_eval/isaac_starts.sbatch
```

## What's new in this fork

| Path | Contents |
|---|---|
| [`scripts/history_experiment/`](scripts/history_experiment/) | Training the memory variants (Slurm), checkpoint padding/export, Isaac Lab robustness sweep, plots and renders |
| [`mujoco_eval/`](mujoco_eval/) | MuJoCo scene of the tight-insertion task, zero-shot evaluation, physics ablations, episode recording |
| [`superdex_eval/`](superdex_eval/) | SuperDex scene, evaluation from Isaac's recorded start states, ablations, Rerun visualization |
| [`scripts/paths.sh`](scripts/paths.sh) | Paths shared by the eval scripts (results dir, Python environments, checkpoints) |
| [`docs/memory_and_sim2sim.md`](docs/memory_and_sim2sim.md) | Results, method details and full instructions |
| [`download_checkpoints.py`](download_checkpoints.py) | New `--what memory` option (checkpoints are attached to the [v1.0 release](https://github.com/Arcane-01/play2perfect-temporal-context/releases/tag/v1.0)) |

If you use this code, please cite the original Play2Perfect paper ([citation](#citation)).

---

## Original Play2Perfect README

*Play2Perfect: What Matters in Dexterous Play Pretraining for Precise Assembly?* The
rest of this README is the original authors' and applies unchanged to this fork.

Official code release for **Play2Perfect**, a 2-stage reinforcement-learning pipeline for
contact-rich robotic assembly with dexterous hands, released for **two arm + hand setups**:
a KUKA iiwa 14 with a Sharpa hand and a Flexiv Rizon 4s with a Wuji Hand 2.

📄 **Paper:** https://arxiv.org/abs/2606.26428

<p align="center"><img src="docs/media/teaser.gif" alt="Kuka+Sharpa screwing and Flexiv+Wuji beam assembly" width="100%"></p>

### Overview

Play2Perfect learns precise, contact-rich assembly in two stages:

1. **Play** — pretrain a policy by playing with random objects in free space.
2. **Finetune** — finetune the play policy on a contact-rich assembly task.

This repository provides:

- **Two robot setups**, each with its own play and assembly environments and checkpoints
  (see [Robot setups](#robot-setups)).
- **Training** code for both stages in Isaac Sim (Isaac Lab).
- **Interactive (viser) evaluation** for four assembly tasks plus two everyday-object
  insertions, using our released checkpoints, with a robot switch in the GUI.
- A **minimal sim-to-real deployment** reference.

### Project structure

```
play2perfect/
├── isaacsimenvs/          # Training: Stage-1 play env + Stage-2 precise-assembly env
│   ├── train.py           # Single training entry point (both stages)
│   ├── cfg/               # Hydra task + train configs
│   └── tasks/{play,precise_assembly}/
├── evaluation/         # Released tasks: problem registry + viser evaluation
│   ├── problems/          # peg-in-hole, fabrica beam parts 0 & 2, furniture-bench, fork & plug
│   └── eval_isaacsim.py   # Interactive viser evaluation
├── rl_games/              # Vendored RL library (PPO + SAPG)
├── deployment/            # Minimal sim-to-real reference
├── assets/urdf/           # Robots (KUKA+Sharpa, Flexiv+Wuji) + task assets
└── docs/                  # Installation + deployment guides
```

### Robot setups

| Setup | Arm + hand | Play task | Assembly task | Released checkpoints |
|-------|------------|-----------|---------------|----------------------|
| `kuka_sharpa` | KUKA LBR iiwa 14 + Sharpa hand | `Isaacsimenvs-Play-Direct-v0` | `Isaacsimenvs-PreciseAssembly-Direct-v0` | play + all six tasks (paper setup) |
| `flexiv_wuji_right_human_like` | Flexiv Rizon 4s + right Wuji Hand 2 | `Isaacsimenvs-PlayFlexivWujiRight-Direct-v0` | `Isaacsimenvs-PreciseAssemblyFlexivWujiRight-Direct-v0` | play + every task except screwing (snapshots of runs still training) |

Both setups share the same two-stage recipe, task definitions and evaluation tools; only the
robot (and its table placement) changes.

### Tasks: four assembly tasks + two everyday-object insertions

The four assembly tasks from the paper, plus two insertions with real-world-scale everyday
objects, finetuned from the same Stage-1 play policy with the same environment and settings:

| Demo | Task | Type | `problem` key |
|:----:|------|------|----------------|
| <img src="docs/media/tasks/tight_insertion.gif" width="220" alt="Tight insertion (L-peg, 0.5 mm tolerance)"> | Tight insertion (L-peg, 0.5 mm tolerance)<br><sub>shown on KUKA + Sharpa</sub> | Assembly | `tight_insertion` |
| <img src="docs/media/tasks/beam_assembly_step1.gif" width="220" alt="Beam assembly — step 1"> | Beam assembly — step 1<br><sub>shown on KUKA + Sharpa</sub> | Assembly | `beam_assembly_step1` |
| <img src="docs/media/tasks/beam_assembly_step2.gif" width="220" alt="Beam assembly — step 2"> | Beam assembly — step 2<br><sub>shown on Flexiv + Wuji</sub> | Assembly | `beam_assembly_step2` |
| <img src="docs/media/tasks/screwing.gif" width="220" alt="Screwing (furniture leg)"> | Screwing (furniture leg)<br><sub>shown on KUKA + Sharpa</sub> | Assembly | `screwing` |
| <img src="docs/media/tasks/fork_insertion.gif" width="220" alt="Fork into a flatware holder (YCB fork scan, handle first, 1 mm clearance)"> | Fork into a flatware holder (YCB fork scan, handle first, 1 mm clearance)<br><sub>shown on Flexiv + Wuji</sub> | Everyday object | `fork_insertion` |
| <img src="docs/media/tasks/plug_insertion.gif" width="220" alt="USB-C wall plug into a power-strip socket (1.5 mm blades, 0.5 mm clearance)"> | USB-C wall plug into a power-strip socket (1.5 mm blades, 0.5 mm clearance)<br><sub>shown on Flexiv + Wuji</sub> | Everyday object | `plug_insertion` |

### Installation

See [docs/isaacsim_installation.md](docs/isaacsim_installation.md) for the full Isaac Sim /
Isaac Lab setup (Python 3.11, `.venv_isaacsim`).

### Quick start

#### 1. Download checkpoints

```bash
# Stage-1 play policy + the finetuned assembly policies (KUKA iiwa 14 + Sharpa hand)
python download_checkpoints.py

# The same for the Flexiv Rizon 4s + right Wuji Hand 2 (no screwing policy yet)
python download_checkpoints.py --robot flexiv_wuji_right_human_like
```

#### 2. Interactive evaluation (viser)

```bash
# One problem from a single checkpoint
python evaluation/eval_isaacsim.py \
  --checkpoint-path pretrained_assembly/tight_insertion/model.pth \
  --problem tight_insertion \
  --port 8080

# ...or load all downloaded policies and switch between them in the GUI
python evaluation/eval_isaacsim.py --policies-dir pretrained_assembly --port 8080

# With both robots' checkpoints downloaded, no policy args gives a Robot dropdown too;
# the policy is fixed by the chosen robot and problem
python evaluation/eval_isaacsim.py --port 8080
```

Open `http://localhost:8080` in a browser to watch the policy roll out the insertion.

#### Offline success-rate evaluation

Headless, batched eval that scores each problem over many parallel envs (one
i.i.d. first-episode trial per env) and prints a success-rate table:

```bash
python evaluation/eval_offline.py --policies-dir pretrained_assembly
```

#### 3. Train Stage 1 (play)

```bash
python isaacsimenvs/train.py \
  --task Isaacsimenvs-Play-Direct-v0 \
  --agent rl_games_cfg_entry_point \
  --headless
```

For the Flexiv + Wuji setup, use `--task Isaacsimenvs-PlayFlexivWujiRight-Direct-v0`.

#### 4. Finetune Stage 2 (precise assembly)

```bash
python isaacsimenvs/train.py \
  --task Isaacsimenvs-PreciseAssembly-Direct-v0 \
  --agent rl_games_cfg_entry_point \
  --checkpoint pretrained_policy/model.pth \
  env.precise_assembly.problem=tight_insertion \
  --headless
```

For the Flexiv + Wuji setup, use `--task Isaacsimenvs-PreciseAssemblyFlexivWujiRight-Direct-v0`
and start from `pretrained_policy_flexiv_wuji/model.pth`.

### Deployment

See [docs/deployment.md](docs/deployment.md) for the minimal sim-to-real reference.

### Formatting

```bash
./format.sh   # ruff over the Python packages + xmllint over URDFs
```

### Acknowledgements

This codebase builds on excellent prior work:

- [**rl_games**](https://github.com/Denys88/rl_games) — the high-throughput RL library our
  training loop is built on (vendored here).
- [**SAPG**](https://sapg-rl.github.io/) — Split and Aggregate Policy Gradients, the
  large-scale PPO variant we use for training.
- [**SimToolReal**](https://github.com/tylerlum/simtoolreal) — our prior work on
  object-centric tool manipulation, which the Stage-1 "play" pretraining is based on.

### Citation

```bibtex
@misc{lum2026play2perfectmattersdexterousplay,
      title={Play2Perfect: What Matters in Dexterous Play Pretraining for Precise Assembly?},
      author={Tyler Ga Wei Lum and Kushal Kedia and C. Karen Liu and Jeannette Bohg},
      year={2026},
      eprint={2606.26428},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2606.26428},
}
```

### Contact

- Kushal Kedia — kk837@cornell.edu
- Tyler Lum — tylerlum@stanford.edu
