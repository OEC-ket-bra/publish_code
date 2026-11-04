"""The input-strength comparison of a ``rossler_models`` run on a list of points: for every point (row) and input strength (column)
the closed loop's label (colour; a cross where it differs from the target's, whose label is the first column), and, below, the
reservoir's operating point (median |s| and the fraction of units beyond 0.9) and the valid prediction time per strength.
    python scripts/plot_rossler_strengths.py [--experiment rossler_ac_models]  ->  figures/<experiment>/input_strengths.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_rossler_models import PLANE_COLOURS  # noqa: E402
from plot_style import OUTPUTS, figure_dir, read_csv  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--experiment", default="rossler_ac_models"); args = ap.parse_args()
    rows = read_csv(OUTPUTS / args.experiment / "metrics" / "single_models.csv")
    gains = sorted({r["gain"] for r in rows}); pts = []
    for r in rows:
        if (r["a"], r["c"]) not in pts:
            pts.append((r["a"], r["c"]))
    get = {(r["gain"], r["a"], r["c"]): r for r in rows}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig = plt.figure(figsize=(7.0, 6.4)); gs = fig.add_gridspec(2, 3, height_ratios=[1.6, 1.0], hspace=0.45, wspace=0.45)
    ax = fig.add_subplot(gs[0, :])
    cols = ["target"] + [f"{g:g}" for g in gains]
    for i, (a, c) in enumerate(pts):
        t = get[(gains[0], a, c)]["truth_label"]
        ax.add_patch(plt.Rectangle((0 - 0.45, i - 0.4), 0.9, 0.8, color=PLANE_COLOURS.get(t, "k"))); ax.text(0, i, t, ha="center", va="center", fontsize=6)
        for j, g in enumerate(gains, start=1):
            r = get[(g, a, c)]
            ax.add_patch(plt.Rectangle((j - 0.45, i - 0.4), 0.9, 0.8, color=PLANE_COLOURS.get(r["label"], "k")))
            ax.text(j, i, r["label"] + ("" if r["match"] else "  x"), ha="center", va="center", fontsize=6, fontweight="normal" if r["match"] else "bold")
    ax.set_xlim(-0.6, len(gains) + 0.6); ax.set_ylim(len(pts) - 0.5, -0.5); ax.set_xticks(range(len(cols))); ax.set_xticklabels(["target"] + [f"input strength {g:g}" for g in gains])
    ax.set_yticks(range(len(pts))); ax.set_yticklabels([f"({a:g}, {c:g})" for a, c in pts]); ax.set_ylabel("(a, c)"); ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("label of the closed loop trained at the point alone (x = differs from the target)", fontsize=9)
    for k, (key, ylabel, logy) in enumerate((("state_median", "median |s| (training rows)", True), ("saturated_fraction", "fraction of units with |s| > 0.9", False),
                                             ("vpt_lyapunov_times", "valid prediction time (Lyapunov times)", False))):
        axk = fig.add_subplot(gs[1, k])
        for a, c in pts:
            y = [get[(g, a, c)][key] for g in gains]; ok = [get[(g, a, c)]["match"] for g in gains]
            axk.plot(gains, y, "-", color="0.75", lw=0.7)
            axk.plot([g for g, o in zip(gains, ok) if o], [v for v, o in zip(y, ok) if o], "o", color="k", ms=3)
            axk.plot([g for g, o in zip(gains, ok) if not o], [v for v, o in zip(y, ok) if not o], "x", color="#c0392b", ms=5, mew=1.2)
        axk.set_xscale("log"); axk.set_xticks(gains); axk.set_xticklabels([f"{g:g}" for g in gains]); axk.set_xlabel("input strength"); axk.set_ylabel(ylabel)
        if logy:
            axk.set_yscale("log")
    fig.axes[1].plot([], [], "o", color="k", ms=3, label="agrees"); fig.axes[1].plot([], [], "x", color="#c0392b", ms=5, label="differs"); fig.axes[1].legend(loc="upper left", frameon=False)
    out = figure_dir(args.experiment) / "input_strengths.png"; fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig); print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
