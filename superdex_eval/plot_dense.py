"""Bar charts for SuperDex with the dense-mesh fix (teammate's sim2sim code, "clear" contact), same style
as plot_bars.py. Clean starts of the shared 1024 Isaac starts; nominal from sim2sim_fixed/, the latency and
noise conditions from sim2sim_fixed/latency/.

    python superdex_eval/plot_dense.py  ->  ~/16831/p2p_results/plots/superdex_dense/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from superdex_eval.plot_bars import CONDS, POLICIES, contact_sheet, plot_h  # noqa: E402

RES = Path.home() / "16831/p2p_results/sim2sim_fixed"
OUT = Path.home() / "16831/p2p_results/plots/superdex_dense"
REF = "isaac_ref_tight_insertion_n1024_s0"


def result(cond: str, pol: str) -> Path:
    if cond == "nominal":
        return RES / f"superdex_clear_{pol}_{REF}.json"
    return RES / "latency" / f"superdex_clear_{cond}_{pol}_{REF}.json"


def load(f: Path):
    s = json.loads(f.read_text())["summary"]
    n = s["clean_n_valid"]
    k = round(s["clean_success_rate"] * n)
    return k / n, k, n


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pngs = []
    for i, (c, title) in enumerate(CONDS):
        files = [result(c, p) for p, _, _ in POLICIES]
        if not all(f.exists() for f in files):
            print("skip (missing):", c)
            continue
        out = OUT / f"{i:02d}_{c}.png"
        plot_h([(label, col, *load(f)) for f, (_, label, col) in zip(files, POLICIES)], f"SuperDex: {title}", out)
        pngs.append(out)
        print(out)
    contact_sheet(pngs, OUT / "all_conditions.png")
    contact_sheet([p for p in pngs if "_obj" in p.name], OUT / "object_pose_conditions.png")


if __name__ == "__main__":
    main()
