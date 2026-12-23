"""Print the SuperDex zero-shot table next to the Isaac perturbation results.

    python superdex_eval/summarize.py [results/superdex]
"""

import os
import json
import math
import sys
from pathlib import Path

R = Path(os.environ.get("RESULTS", Path(__file__).resolve().parents[1] / "work/results"))
d = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "superdex"
isaac = R / "perturb"   # Isaac perturbation results (scripts/history_experiment/perturb_eval.sbatch)
POL = {"released": "0_baseline_tight_insertion_sreleased", "bptt32": "0_bptt32_tight_insertion_s42_long",
       "hist12": "0_hist12_tight_insertion_s42_long"}
CONDS = ["nominal", "train", "obsdelay6", "obsdelay10", "actdelay6"]


def cell(sr, n):
    ci = 1.96 * math.sqrt(max(sr * (1 - sr), 1e-9) / max(n, 1)) * 100
    return f"{sr * 100:5.1f}% ±{ci:4.1f} (n={n})"


print(f"{'condition':11s}" + "".join(f"{p + ' SuperDex':>26s}{p + ' Isaac':>24s}" for p in POL))
for c in CONDS:
    line = f"{c:11s}"
    for p, stem in POL.items():
        f = d / f"{p}_{c}.json"
        r = json.loads(f.read_text()) if f.exists() else {}
        line += f"{cell(r['success_rate'], r['n_valid']) if 'success_rate' in r else '-':>26s}"
        fi = isaac / f"{stem}_{c}.json"
        ri = json.loads(fi.read_text())[0] if fi.exists() else {}
        line += f"{cell(ri['success_rate'], ri['n_first_episodes']) if ri else '-':>24s}"
    print(line)
