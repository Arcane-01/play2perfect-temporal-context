"""Bar charts for SuperDex with only the dense-mesh + "clear"-contact fixes (this branch), same style as
plot_bars.py. Isaac start ids 0-255 (first 256 of isaac_ref_tight_insertion_n1024_s0); episodes shorter
than 100 steps without success, and max_steps ones, are dropped.

    python superdex_eval/plot_dense_clear.py  ->  ~/16831/p2p_results/plots/superdex_dense_clear/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from superdex_eval.plot_bars import CONDS, POLICIES, contact_sheet, plot_h  # noqa: E402

RES = Path.home() / "16831/p2p_results/superdex_dense_clear_isaac_starts"
OUT = Path.home() / "16831/p2p_results/plots/superdex_dense_clear"
N_STARTS = 256


def load(f: Path):
    eps = [e for e in json.loads(f.read_text())["episodes"] if e["seed"] < N_STARTS]
    v = [e for e in eps if e["reason"] != "max_steps" and (e["steps"] >= 100 or e["successes"] >= 2)]
    k = sum(e["successes"] >= 2 for e in v)
    return k / len(v), k, len(v)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pngs = []
    for i, (c, title) in enumerate(CONDS):
        files = [RES / f"{p}_{c}.json" for p, _, _ in POLICIES]
        if not all(f.exists() for f in files):
            print("skip (missing):", c)
            continue
        out = OUT / f"{i:02d}_{c}.png"
        plot_h([(label, col, *load(f)) for f, (_, label, col) in zip(files, POLICIES)], f"SuperDex: {title}", out, counts=False)
        pngs.append(out)
        print(out)
    contact_sheet(pngs, OUT / "all_conditions.png")
    contact_sheet([p for p in pngs if "_obj" in p.name], OUT / "object_pose_conditions.png")


if __name__ == "__main__":
    main()
