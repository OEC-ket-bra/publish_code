"""The routes of a ``seeds`` run: one strip per reservoir seed of the rank-1 label (measure_point) along rho(s), the target's strip on top, the
RC's Hopf points (C+ down-triangle, C- up-triangle) and the class of each route on the right.
    python scripts/plot_seed_routes.py [--experiment lorenz_partial_observe/seeds]  ->  figures/<group>/<run>/seed_routes.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_partial_line import RHO_ATTR, RHO_HOPF  # noqa: E402
from plot_style import LABEL_COLOURS, OUTPUTS, colour, figure_dir, read_json  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="lorenz_partial_observe/seeds")
    args = ap.parse_args()
    d = read_json(OUTPUTS / args.experiment / "metrics" / "routes.json")
    res = d["seeds"]
    rA, rB = d["train_points"]
    grid = np.array(sorted({g for r in res for g, _ in r["events"]["labels"]}))
    step = float(np.min(np.diff(grid))) if grid.size > 1 else 0.5
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    height = 0.32 * (len(res) + 2) + 1.6
    fig, ax = plt.subplots(figsize=(13, height))
    y = len(res)
    for g in grid:
        ax.barh(
            y,
            step,
            left=g - step / 2,
            height=0.8,
            color=colour("chaotic" if g >= RHO_ATTR else "fixed point"),
            linewidth=0,
        )
    ax.plot([RHO_HOPF], [y], "kv", ms=5)
    ax.text(grid.min() - 0.6, y, "truth", ha="right", va="center", fontsize=8)
    for i, r in enumerate(res):
        yy = len(res) - 1 - i
        ev = r["events"]
        for g, m in ev["labels"]:
            ax.barh(yy, step, left=g - step / 2, height=0.8, color=colour(m), linewidth=0)
        for v in ev["hopf_C+"]:
            ax.plot([v], [yy + 0.25], "kv", ms=4)
        for v in ev["hopf_C-"]:
            ax.plot([v], [yy - 0.25], "k^", ms=4)
        ax.text(grid.min() - 0.6, yy, f"seed {r['seed']}", ha="right", va="center", fontsize=8)
        ax.text(grid.max() + 0.6, yy, f"{r['route_class']}: {r['route_description']}", ha="left", va="center", fontsize=7)
    for v in (rA, rB):
        ax.axvline(v, color="k", lw=0.8)
    ax.axvline(RHO_HOPF, color="0.5", lw=0.6, ls="--")
    ax.axvline(RHO_ATTR, color="0.5", lw=0.6, ls="--")
    for lab, c in LABEL_COLOURS.items():
        ax.plot([], [], "s", color=c, label=lab)
    ax.plot([], [], "s", color="#e67e22", label="period-k")
    ax.plot([], [], "kv", ms=4, label="RC's Hopf at C+ (v) / C- (^)")
    # below the axes at any number of seeds (tight_layout leaves it room)
    fig.legend(fontsize=7, ncol=8, loc="lower center")
    ax.set_yticks([])
    ax.set_ylim(-0.7, len(res) + 0.7)
    ax.set_xlim(grid.min() - 3.5, grid.max() + 20)
    ax.set_xlabel("rho(s)")
    ax.set_title(
        f"pair ({rA:g}, {rB:g}), model mixing, {len(res)} reservoir seeds (A_0 and W_in's direction only): rank-1 label along rho(s); black lines = the training points, dashed = truth's end of chaos 24.06 / Hopf 24.74",
        fontsize=9,
    )
    out = figure_dir(args.experiment) / "seed_routes.png"
    fig.tight_layout(rect=(0, 0.4 / height, 1, 1))
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
