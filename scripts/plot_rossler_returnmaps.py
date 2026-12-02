"""The first-return maps of Fig. 2 at three points -- a spiral, a screw and a funnel attractor -- for the target (top) and the RC (bottom),
from the committed section metrics (``rossler_sections`` runs of the target and of the mixture) and the sequences in raw/sections.npz:
the section -y at the local minima of y, s_n -> s_{n+1}, with the binned medians and the extrema counted. Every
panel is square, with the same range and ticks on both axes.
The three points, all on the plane's grid: the spiral (0.23, 4) and the screw (0.33, 4) on the line c = 4, and (0.38, 3.0).
A known exception to "nothing is computed in a figure": the binned medians and the extrema counted on them are computed here,
by the sections run's own routine (rcbif.rossler_full_observe.return_map.return_map_extrema, with the run's settings), from the
sequence in raw/; a table of them would let the figure read them instead.
    python scripts/plot_rossler_returnmaps.py [--points "spiral:sections_plane:0.23,4 screw:sections_plane:0.33,4 funnel:sections_plane:0.38,3"]
        ->  figures/rossler_full_observe/return_maps.png and .pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotting.files import OUTPUTS, figure_dir, read_csv, read_json, save_figure  # noqa: E402

from rcbif.rossler_full_observe.return_map import return_map_extrema  # noqa: E402

POINTS = "spiral:sections_plane:0.23,4 screw:sections_plane:0.33,4 funnel:sections_plane:0.38,3"
# the point of a panel's map, by whose map it is: the RC's parameters are told apart from the target's
POINT_NAMES = {"target": "$(a, c)$", "RC": r"$(\hat a, \hat c)$"}


def draw_return_map(ax, base, a, c, kind, who, col):
    """One panel: the first-return map of the sections run ``base`` at the grid point (a, c) -- the pairs (s_n, s_{n+1}), the binned
    medians the extrema are counted on, the diagonal -- or 'none' when the run has no section there. ``kind`` is the kind the
    point was chosen for: a note is printed when the table says otherwise."""
    from matplotlib.ticker import MaxNLocator

    rows = read_csv(base / "metrics" / "sections.csv")
    z = np.load(base / "raw" / "sections.npz")
    r = min(rows, key=lambda q: abs(q["a"] - a) + abs(q["c"] - c))
    i = int(r["index"])
    if abs(r["a"] - a) > 1e-6 or abs(r["c"] - c) > 1e-6 or f"y_{i:05d}" not in z.files:
        ax.text(0.5, 0.5, "none", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    s = np.asarray(z[f"y_{i:05d}"], float)
    settings = read_json(base / "metrics" / "config_snapshot.json")["config"]["classifier"]["return_map"]
    res = return_map_extrema(s, settings)
    ax.scatter(s[:-1], s[1:], s=1.2, color=col, linewidths=0, alpha=0.6, rasterized=True)
    m = res["mask"]
    ax.plot(res["centres"][m], res["medians"][m], "-", color="k", lw=0.6)
    lo, hi = s.min(), s.max()
    ax.plot([lo, hi], [lo, hi], color="0.7", lw=0.5)
    ax.set_title(
        f"{who}: {r['kind']} ({res['count']} extrema)\n" + f"{POINT_NAMES[who]} = ({r['a']:.3f}, {r['c']:.2f})",
        fontsize=7.5,
    )
    # a square panel: the same range and the same ticks on both axes
    pad = 0.03 * (hi - lo)
    ticks = [t for t in MaxNLocator(nbins=5).tick_values(lo, hi) if lo - pad <= t <= hi + pad]
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_aspect("equal")
    ax.set_xlabel("$s_n = -y_n$")
    ax.set_ylabel("$s_{n+1} = -y_{n+1}$")
    if r["kind"] != kind:
        print(f"note: {who} at ({a:g}, {c:g}) is {r['kind']}, not {kind}")


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--points", default=POINTS, help="kind:sections run (without _truth / _mixture):a,c, space-separated"
    )
    ap.add_argument(
        "--out-file",
        default=None,
        help="write the figure to this path (without the extension) instead of figures/<group>/",
    )
    ap.add_argument("--group", default="rossler_full_observe")
    args = ap.parse_args()
    points = []
    for item in args.points.split():
        kind, run, ac = item.split(":")
        a, c = (float(v) for v in ac.split(","))
        points.append((kind, run, a, c))
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig, axes = plt.subplots(2, len(points), figsize=(2.4 * len(points), 4.8))
    for j, (kind, run, a, c) in enumerate(points):
        for row, (model, who, col) in enumerate((("truth", "target", "0.35"), ("mixture", "RC", "#c0392b"))):
            draw_return_map(axes[row, j], OUTPUTS / args.group / f"{run}_{model}", a, c, kind, who, col)
    fig.tight_layout()
    saved = save_figure(fig, figure_dir(args.group) / "return_maps", args.out_file)
    plt.close(fig)
    print("saved", saved[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
