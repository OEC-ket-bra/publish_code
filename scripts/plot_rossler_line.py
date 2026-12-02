"""The bifurcation diagram along a line of the Fig. 2 plane in the a direction (the ``c_line`` runs: c = 5), one panel per run on
one axis of a -- the target, the RC (the mixture of the triangle's vertex models) and the baseline with a random input layer: the x
maxima of the rank-1 attractor coloured by its label (the colours of the plane), a fixed point at its x (the last sample of its
orbit, raw/tails.npz; the target's stable equilibrium where its record leaves), a diverged point as a grey mark on the axis; shaded
where the line is outside the triangle. From the committed plane.csv and raw/ of the three runs (no new computation).
    python scripts/plot_rossler_line.py [--truth rossler_full_observe/c_line_truth] [--mixture ...c_line_mixture]
        [--baseline ...c_line_mixture_random] [--out-file PATH]  ->  figures/rossler_full_observe/c_line.png, .pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotting.files import OUTPUTS, figure_dir, read_csv, save_figure  # noqa: E402
from plotting.rossler import LINE_PANELS, ORDER, colour, stable_equilibrium  # noqa: E402
from plotting.style import LEG, is_orbit  # noqa: E402

OUTSIDE_GREY = "0.93"  # the shade of the stretches of the line that lie outside the triangle
DIVERGED_GREY = "0.6"  # the mark of a point whose every orbit left the target
# the panels' fixed parameter: the RC's (c-hat, as a-hat on the axis) told apart from the target's
FIXED_PARAMETER = {"truth": "c", "mixture": r"\hat c", "baseline": r"\hat c"}


def load_run(name):
    """A run of the line: its rows (in the order of a), the x maxima (raw/attractors.npz) and the orbits (raw/tails.npz)."""
    base = OUTPUTS / name
    rows = sorted(read_csv(base / "metrics" / "plane.csv"), key=lambda r: float(r["a"]))
    maxima = np.load(base / "raw" / "attractors.npz")
    tails = np.load(base / "raw" / "tails.npz")
    return rows, maxima, tails


def fixed_point_x(r, tails):
    """The x of the fixed point a row rests on: the last sample of its orbit, or (the target where its record leaves) its stable
    equilibrium (plotting.rossler.stable_equilibrium); None when neither is there."""
    key = f"tail_{int(r['index']):05d}"
    if key in tails.files:
        return float(tails[key][-1, 0])
    q = stable_equilibrium(r)
    return None if q is None else float(q[0])


def draw_panel(ax, rows, maxima, tails, inside, step):
    """One panel: the x maxima at every point, a fixed point's x, the diverged points, the shade outside the triangle. Returns the
    labels drawn."""
    present = set()
    diverged = []
    for r in rows:
        a, lab = float(r["a"]), r["label"]
        if lab == "diverged":
            diverged.append(a)
            continue
        elif lab == "fixed point":
            x = fixed_point_x(r, tails)
            v = np.zeros(0) if x is None else np.array([x])
            size = 3.0
        elif is_orbit(lab):  # an orbit that oscillates: its x maxima
            key = f"sec_{int(r['index']):05d}"
            v = np.asarray(maxima[key], float) if key in maxima.files else np.zeros(0)
            size = 0.6
        else:
            raise ValueError(f"unknown label {lab!r}")
        if v.size:
            ax.scatter(np.full(v.size, a), v, s=size, color=colour(lab), linewidths=0, rasterized=True)
            present.add(lab)
    if diverged:
        ax.plot(
            diverged,
            np.zeros(len(diverged)),
            "|",
            color=DIVERGED_GREY,
            ms=4,
            mew=0.8,
            transform=ax.get_xaxis_transform(),
            clip_on=False,
        )
        present.add("diverged")
    out = [a for a, ok in inside.items() if ok is not True]
    for a in out:
        ax.axvspan(a - step / 2, a + step / 2, color=OUTSIDE_GREY, lw=0, zorder=0)
    return present


def legend(fig, present):
    """The legend above the panels: the labels drawn, in the plane's order, and the shade of 'outside the triangle'."""
    import matplotlib.pyplot as plt

    handles = []
    for lab in ORDER:
        if lab not in present:
            continue
        elif lab == "diverged":
            handles.append(plt.Line2D([], [], marker="|", ls="", color=DIVERGED_GREY, ms=6, mew=1.0, label="diverged"))
        elif lab == "fixed point" or is_orbit(lab):  # a label with marks
            handles.append(plt.Line2D([], [], marker="s", ls="", color=colour(lab), ms=4, label=lab))
        else:
            raise ValueError(f"unknown label {lab!r}")
    handles.append(plt.Rectangle((0, 0), 1, 1, color=OUTSIDE_GREY, label="outside the triangle"))
    fig.legend(
        handles=handles, loc="upper center", ncol=min(len(handles), 7), bbox_to_anchor=(0.5, 1.0), fontsize=6.5, **LEG
    )


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", default="rossler_full_observe/c_line_truth")
    ap.add_argument("--mixture", default="rossler_full_observe/c_line_mixture")
    ap.add_argument("--baseline", default="rossler_full_observe/c_line_mixture_random")
    ap.add_argument("--out-file", default=None, help="the path of the figure, without the extension (a paper figure)")
    args = ap.parse_args()
    runs = {"truth": load_run(args.truth), "mixture": load_run(args.mixture), "baseline": load_run(args.baseline)}
    c0 = float(runs["truth"][0][0]["c"])
    inside = {float(r["a"]): r.get("inside") for r in runs["mixture"][0]}
    a_grid = np.array(sorted(inside))
    step = float(np.min(np.diff(a_grid))) if a_grid.size > 1 else 0.01
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 5.0), sharex=True, sharey=True)
    present = set()
    for ax, (key, name) in zip(axes, LINE_PANELS):
        rows, maxima, tails = runs[key]
        present |= draw_panel(ax, rows, maxima, tails, inside, step)
        ax.text(0.01, 0.95, f"{name}, ${FIXED_PARAMETER[key]}$ = {c0:g}", transform=ax.transAxes, va="top", fontsize=8)
        ax.set_ylabel("$x$ maxima")
    axes[-1].set_xlabel(r"$\hat a$ (RC), $a$ (target)")
    axes[-1].set_xlim(a_grid.min() - step, a_grid.max() + step)
    legend(fig, present)
    fig.tight_layout(h_pad=0.4, rect=(0, 0, 1, 0.94))  # the top strip holds the legend
    paths = save_figure(fig, figure_dir("rossler_full_observe") / "c_line", args.out_file)
    plt.close(fig)
    print("saved", *paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
