"""The records Fig. 2's vertex models are trained on, in (x, y, z), from records.csv of the ``rossler_plane`` mixture run: one panel per
vertex (a, c) of the triangle, the record from its start (a dot) -- the warm-up rows that only wash the reservoir out dotted, the rows
the readout is fitted on solid -- and the target's equilibria there (P2 inner, P1 outer; filled when stable, hollow when not, as the
target's plane run reads them, plane.csv of plane_truth) where they lie in the panel's box. Every panel in its own box, the
record's, drawn as a cube (the axes not to one scale: the orbit at (0.12, 2) is flat in z): the vertices' orbits differ in size,
and P1 lies far off them (y = -x / a).
    python scripts/plot_rossler_records.py [--run rossler_full_observe/plane_mixture] [--truth rossler_full_observe/plane_truth]
        ->  figures/<group>/records.png and .pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotting import paper, space  # noqa: E402
from plotting.files import OUTPUTS, figure_dir, read_csv, read_json, save_figure  # noqa: E402

COLOUR = "#1b9e77"  # the record's colour


def record_at(rows, a, c):
    """The record at the vertex (a, c): (its rows in order, the number of warm-up rows)."""
    q = sorted((r for r in rows if r["a"] == a and r["c"] == c), key=lambda r: r["step"])
    return np.array([[r["x"], r["y"], r["z"]] for r in q]), int(sum(bool(r["warm"]) for r in q))


def equilibria_at(truth_rows, a, c):
    """The target's P2 and P1 at (a, c) as its plane run read them: [(name, readout, stable)]."""
    row = next((r for r in truth_rows if abs(r["a"] - a) < 1e-9 and abs(r["c"] - c) < 1e-9), None)
    if row is None:
        raise SystemExit(f"the vertex ({a:g}, {c:g}) is not a point of the target's plane run")
    return [
        (name, np.array([row[f"{name}_x"], row[f"{name}_y"], row[f"{name}_z"]]), bool(row[f"{name}_stable"]))
        for name in ("P2", "P1")
        if row[f"{name}_found"]
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="rossler_full_observe/plane_mixture")
    ap.add_argument("--truth", default="rossler_full_observe/plane_truth")
    ap.add_argument(
        "--out-file",
        default=None,
        help="write the figure to this path (without the extension) instead of figures/<group>/",
    )
    ap.add_argument("--elev", type=float, default=25.0)
    ap.add_argument("--azim", type=float, default=-60.0)
    args = ap.parse_args()
    m = OUTPUTS / args.run / "metrics"
    rows = read_csv(m / "records.csv")
    truth_rows = read_csv(OUTPUTS / args.truth / "metrics" / "plane.csv")
    config = read_json(m / "config_snapshot.json")["config"]
    vertices = [(float(a), float(c)) for a, c in config["triangle"]]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paper.use(plt)
    fig = plt.figure(figsize=(paper.WIDTH, 2.6))
    present = []  # whether each equilibrium drawn is stable
    for j, (a, c) in enumerate(vertices):
        U, n_warm = record_at(rows, a, c)
        eq = equilibria_at(truth_rows, a, c)
        ax = fig.add_subplot(1, len(vertices), j + 1, projection="3d")
        ax.plot(U[: n_warm + 1, 0], U[: n_warm + 1, 1], U[: n_warm + 1, 2], lw=0.6, color=COLOUR, ls=":")
        ax.plot(U[n_warm:, 0], U[n_warm:, 1], U[n_warm:, 2], lw=0.4, color=COLOUR)
        ax.plot([U[0, 0]], [U[0, 1]], [U[0, 2]], "o", color=COLOUR, ms=2.5, mew=0)
        box = space.box_of([U])
        for _, r, stable in eq:
            if all(lo <= v <= hi for v, (lo, hi) in zip(r, box)):  # an equilibrium off the record's box is not drawn
                present.append(space.fixed_point(ax, r, stable, "fixed point"))
        space.set_box(ax, box, args.elev, args.azim, zoom=1.15, to_scale=False)
        ax.set_title(f"({'abc'[j]}) $(a, c)$ = ({a:g}, {c:g})", pad=-2)
    space.fixed_point_legend(fig.axes[0], present)
    fig.subplots_adjust(left=0.02, right=0.95, bottom=0.0, top=0.9, wspace=0.12)
    saved = save_figure(
        fig,
        figure_dir(args.run.split("/")[0]) / "records",
        args.out_file,
        extra_artists=[a.zaxis.label for a in fig.axes if hasattr(a, "zaxis")],
    )
    plt.close(fig)
    print("saved", saved[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
