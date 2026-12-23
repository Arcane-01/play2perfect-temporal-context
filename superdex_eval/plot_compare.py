"""SuperDex before vs after the dense-mesh fix, one bar per policy: the solid part is the success rate with
the original coarse meshes, the lighter hatched extension is the additional success with 2 mm meshes.
Same style as plot_bars.py.

    python superdex_eval/plot_compare.py  ->  ~/16831/p2p_results/plots/superdex_compare/
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from superdex_eval import plot_bars as pb  # noqa: E402
from superdex_eval import plot_dense as pd  # noqa: E402

OLD = Path.home() / "16831/p2p_results/superdex"
OUT = Path.home() / "16831/p2p_results/plots/superdex_compare"
SUB = {"History": "last 12 steps"}


def light(col, f=0.55):
    return tuple(c + (1 - c) * f for c in to_rgb(col))


def plot(rows, title, out):
    fig, ax = plt.subplots(figsize=(3.1, 2.05), dpi=300)
    ys = list(range(len(rows)))[::-1]
    for y, (label, col, old, new) in zip(ys, rows):
        lo, hi = min(old, new) * 100, max(old, new) * 100
        ax.barh(y, lo, height=0.7, color=col, zorder=2)
        ax.barh(y, hi - lo, left=lo, height=0.7, color=light(col), edgecolor=col, hatch="////",
                linewidth=0, zorder=2)
        ax.annotate(f"{old*100:.1f}% → {new*100:.1f}%", (hi, y), xytext=(2, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=6.5, color="#222")
    ax.set_yticks(ys, [""] * len(ys))
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for y, (label, *_r) in zip(ys, rows):
        main = label.split("\n")[0]
        sub = SUB.get(main)
        ax.text(-0.03, y + (0.13 if sub else 0), main, transform=tr, ha="right", va="center", fontsize=7, color="#222")
        if sub:
            ax.text(-0.03, y - 0.22, sub, transform=tr, ha="right", va="center", fontsize=5, color="#555")
    ax.set_xlim(0, 150)
    ax.set_xticks(range(0, 101, 25))
    ax.tick_params(axis="x", labelsize=7, length=2)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Success (%)", fontsize=7.5)
    ax.set_title(title, fontsize=8.5)
    ax.grid(axis="x", color="#e6e6e6", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["bottom"].set_bounds(0, 100)
    leg = ax.legend(handles=[Patch(color="#777", label="Coarse meshes"),
                       Patch(facecolor=light("#777"), edgecolor="#777", hatch="////", lw=0, label="+ dense meshes")],
              fontsize=6, loc="upper center", bbox_to_anchor=(0.4, -0.42), ncol=2, frameon=False, handlelength=1.4,
              columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pngs = []
    for i, (c, title) in enumerate(pb.CONDS):
        old = [OLD / f"{p}_{c}.json" for p, _, _ in pb.POLICIES]
        new = [pd.result(c, p) for p, _, _ in pb.POLICIES]
        if not all(f.exists() for f in old + new):
            print("skip (missing):", c)
            continue
        rows = [(label, col, pb.load(fo)[0], pd.load(fn)[0])
                for fo, fn, (_, label, col) in zip(old, new, pb.POLICIES)]
        out = OUT / f"{i:02d}_{c}.png"
        plot(rows, f"SuperDex: {title}", out)
        pngs.append(out)
        print(out)
    pb.contact_sheet(pngs, OUT / "all_conditions.png")
    pb.contact_sheet([p for p in pngs if "_obj" in p.name], OUT / "object_pose_conditions.png")


if __name__ == "__main__":
    main()
