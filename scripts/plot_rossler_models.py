"""The single-model check on the Rossler (a, c) plane, from the committed metrics of a ``rossler_models`` run on a grid:
    top     the target's label at every grid point, and the label of the closed loop trained at that point alone, for each input
            strength of the run (one map each)
    bottom  where the loop's label differs from the target's (one marker per strength), the valid prediction time and the reservoir's
            operating point (median |s| over the training rows) at the first strength
The triangle of the plane experiment and the textbook point are drawn for orientation.
    python scripts/plot_rossler_models.py [--experiment rossler_ac_models_grid]  ->  figures/<experiment>/single_models.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import OUTPUTS, figure_dir, read_csv  # noqa: E402

PLANE_COLOURS = {"chaotic": "#c0392b", "fixed point": "#1f4e9c", "period-1": "#2ca02c", "period-2": "#f0b400", "period-3": "#17becf",
                 "period-4": "#e377c2", "period-5": "#8c564b", "period-6": "#bcbd22", "period-7": "#9edae5", "period-8": "#ff7f0e",
                 "unresolved": "#8e44ad", "diverged": "0.55", "saturated": "0.35", "record leaves": "white"}
TRIANGLE = ((0.12, 2.0), (0.35, 2.0), (0.12, 7.0))
TEXTBOOK = (0.2, 5.7)


def cells(ax, rows, key, da, dc, colour_of):
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    rects, cols = [], []
    for r in rows:
        rects.append(Rectangle((r["a"] - da / 2, r["c"] - dc / 2), da, dc)); cols.append(colour_of(r[key]))
    ax.add_collection(PatchCollection(rects, facecolors=cols, edgecolors="0.85", linewidths=0.3))


def frame(ax, rows, da, dc):
    a = [r["a"] for r in rows]; c = [r["c"] for r in rows]
    ax.set_xlim(min(a) - da, max(a) + da); ax.set_ylim(min(c) - dc, max(c) + dc); ax.set_xlabel("$a$"); ax.set_ylabel("$c$")
    tri = np.array(TRIANGLE + TRIANGLE[:1]); ax.plot(tri[:, 0], tri[:, 1], "k-", lw=0.9); ax.plot(*TEXTBOOK, "k*", ms=7)


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--experiment", default="rossler_ac_models_grid"); args = ap.parse_args()
    rows = read_csv(OUTPUTS / args.experiment / "metrics" / "single_models.csv")
    gains = sorted({r["gain"] for r in rows}); first = [r for r in rows if r["gain"] == gains[0]]
    da = float(np.min(np.diff(sorted({r["a"] for r in first})))); dc = float(np.min(np.diff(sorted({r["c"] for r in first}))))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
    ncol = 1 + len(gains); fig, axes = plt.subplots(2, max(ncol, 3), figsize=(3.2 * max(ncol, 3), 6.6), squeeze=False)
    colour = lambda lab: PLANE_COLOURS.get(lab, "k")  # noqa: E731
    cells(axes[0, 0], first, "truth_label", da, dc, colour); frame(axes[0, 0], first, da, dc); axes[0, 0].set_title("target", fontsize=9)
    for k, g in enumerate(gains):
        rr = [r for r in rows if r["gain"] == g]; ax = axes[0, k + 1]
        cells(ax, rr, "label", da, dc, colour); frame(ax, rr, da, dc)
        live = [r for r in rr if r["label"] != "record leaves"]; n = len(live); m = sum(1 for r in live if r["match"] is True)
        ax.set_title(f"single models, input strength {g:g}: {m}/{n} agree", fontsize=9)
    for k in range(ncol, axes.shape[1]):
        axes[0, k].axis("off")
    present = [lab for lab in PLANE_COLOURS if any(r["truth_label"] == lab or r["label"] == lab for r in rows)]
    for lab in present:
        axes[0, 0].plot([], [], "s", color=PLANE_COLOURS[lab], mec="0.6", ms=5, label=lab)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=int(np.ceil(len(present) / 2)), bbox_to_anchor=(0.5, 1.0), frameon=False)
    # bottom: disagreements, valid time and operating point
    ax = axes[1, 0]; cells(ax, first, "truth_label", da, dc, lambda lab: "0.93" if lab != "record leaves" else "white"); frame(ax, first, da, dc)
    for g, mk in zip(gains, ("o", "x", "^", "s")):
        bad = [r for r in rows if r["gain"] == g and r["match"] is False]
        ax.plot([r["a"] for r in bad], [r["c"] for r in bad], mk, mfc="none", color="k", ms=6, mew=0.9, label=f"disagrees at {g:g}")
    ax.legend(loc="upper left", frameon=True, framealpha=0.6, edgecolor="none"); ax.set_title("where the loop's label differs", fontsize=9)
    for ax, key, title, cmap, norm in ((axes[1, 1], "vpt_lyapunov_times", f"valid prediction time (Lyapunov times), strength {gains[0]:g}", "viridis", None),
                                       (axes[1, 2], "state_median", f"median |s| over the training rows, strength {gains[0]:g}", "magma", None)):
        vals = [r[key] for r in first if r[key] is not None]; lo, hi = (min(vals), max(vals)) if vals else (0, 1)
        cm = plt.get_cmap(cmap); nrm = plt.Normalize(lo, hi)
        cells(ax, first, key, da, dc, lambda v: "white" if v is None else cm(nrm(v))); frame(ax, first, da, dc); ax.set_title(title, fontsize=9)
        sm = plt.cm.ScalarMappable(cmap=cm, norm=nrm); sm.set_array([]); fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
    for k in range(3, axes.shape[1]):
        axes[1, k].axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.93)); out = figure_dir(args.experiment) / "single_models.png"; fig.savefig(out, dpi=200); plt.close(fig); print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
