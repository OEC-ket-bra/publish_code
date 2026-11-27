"""The separatrix method drawn: the two branches of the origin's unstable manifold of Fig. 1's line at the grid points on either side
of its homoclinic explosion (the run ``lorenz_full_branches``: raw/branches.npz, separatrix.csv, fixed_points.csv), in (x, y, z),
the panels in one box. Below the explosion each branch comes back to its own side and comes to rest on the C+- there; above it,
each goes over to the other side at its first return and comes to rest on the C+- there. The RC's origin and C+- are drawn
(filled: stable, hollow: unstable), and each panel names the sides of the origin the branches' first maxima of z lie on
(separatrix.csv: R where x is above the origin's, L below). Each branch is drawn over its first ``--show`` time units.
    python scripts/plot_lorenz_separatrix.py [--run lorenz_full_observe/branches] [--show 20]  ->  figures/<group>/separatrix.png
        and .pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotting import space  # noqa: E402
from plotting.files import OUTPUTS, figure_dir, read_csv, read_json, save_figure  # noqa: E402
from plotting.lorenz import RHO_HAT  # noqa: E402
from plotting.style import LEG  # noqa: E402

BRANCH_NAMES = {"+": "plus", "-": "minus"}  # the name of a branch in raw/branches.npz


def branches_at(run, k, steps):
    """The two branches at the k-th point of the run, over their first ``steps`` samples: {'+': orbit, '-': orbit}."""
    z = np.load(OUTPUTS / run / "raw" / "branches.npz")
    return {b: np.asarray(z[f"branch_{k}_{name}"], float)[:steps] for b, name in BRANCH_NAMES.items()}


def fixed_points_at(fps, x):
    """The RC's origin and mirror pair at the point x: [(readout, stable)]."""
    return [
        (np.atleast_1d(f["readout"]).astype(float), bool(f["stable"]))
        for f in fps
        if f["x"] == x and f["class"] in ("origin", "mirror pair")
    ]


def sides_text(rows, x, n=6):
    """The sides of the origin the first ``n`` maxima of z of each branch lie on, at the point x, as one line."""
    return ",  ".join(
        f"branch {space.BRANCH_NAMES[r['branch']]}: " + str(r["sides"])[:n] + "..."
        for r in sorted((r for r in rows if r["x"] == x and r["applies"]), key=lambda r: r["branch"] != "+")
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="lorenz_full_observe/branches")
    ap.add_argument("--show", type=float, default=20.0, help="the time units of each branch drawn, from its start")
    ap.add_argument("--elev", type=float, default=22.0)
    ap.add_argument("--azim", type=float, default=-58.0)
    ap.add_argument(
        "--out-file",
        default=None,
        help="write the figure to this path (without the extension) instead of figures/<group>/",
    )
    args = ap.parse_args()
    m = OUTPUTS / args.run / "metrics"
    snap = read_json(m / "config_snapshot.json")["config"]
    xs = [float(v) for v in np.load(OUTPUTS / args.run / "raw" / "branches.npz")["x"]]
    steps = int(round(args.show / float(snap["data"]["dt"])))
    branches = [branches_at(args.run, k, steps) for k in range(len(xs))]
    fps, rows = read_csv(m / "fixed_points.csv"), read_csv(m / "separatrix.csv")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7})
    box = space.box_of(
        [U for bs in branches for U in bs.values()] + [r for x in xs for r, _ in fixed_points_at(fps, x)]
    )
    fig = plt.figure(figsize=(3.4 * len(xs), 3.5))
    where = {0: "below", len(xs) - 1: "above"}
    for k, (x, bs) in enumerate(zip(xs, branches)):
        ax = fig.add_subplot(1, len(xs), k + 1, projection="3d")
        space.draw_branches(ax, bs)
        for r, stable in fixed_points_at(fps, x):
            space.fixed_point(ax, r, stable)
        space.set_box(ax, box, args.elev, args.azim)
        ax.set_title(
            f"({'abcdefgh'[k]}) {RHO_HAT} = {x:g}"
            + (f", {where[k]} the explosion" if k in where else "")
            + "\n"
            + sides_text(rows, x),
            fontsize=8.5,
        )
        if k == 0:
            ax.plot([], [], "o", color="k", ms=3.2, label="stable fixed point ($C_\\pm$)")
            ax.plot([], [], "o", color="k", mfc="white", ms=3.2, mew=0.7, label="unstable fixed point (origin)")
            ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.0), **LEG)
    saved = save_figure(
        fig,
        figure_dir(args.run.split("/")[0]) / "separatrix",
        args.out_file,
        extra_artists=[a.zaxis.label for a in fig.axes if hasattr(a, "zaxis")],
    )
    plt.close(fig)
    print("saved", saved[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
