"""The separatrix method drawn: the two branches of the origin's unstable manifold of Fig. 1's line at the grid points on either side
of its homoclinic explosion (the run ``lorenz_full_branches``: raw/branches.npz, separatrix.csv, fixed_points.csv), in (x, y, z),
the panels in one box. Below the explosion each branch comes back to its own side and comes to rest on the C+- there; above it,
each goes over to the other side at its first return and comes to rest on the C+- there. The RC's origin and C+- are drawn
(filled: stable, hollow: unstable), and each panel names the sides of the origin the branches' first maxima of z lie on
(separatrix.csv: R where x is above the origin's, L below) and which side of the explosion the point is on (no branch changes
side: below; every branch does: above). Each branch is drawn over its first ``--show`` time units.
    python scripts/plot_lorenz_separatrix.py [--run lorenz_full_observe/branches] [--show 20]  ->  figures/<group>/separatrix.png
        and .pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotting import paper, space  # noqa: E402
from plotting.files import OUTPUTS, figure_dir, read_csv, read_json, save_figure  # noqa: E402
from plotting.lorenz import RHO_HAT  # noqa: E402
from plotting.placement import below  # noqa: E402
from plotting.style import LEG  # noqa: E402

BRANCH_KEYS = {"+": "plus", "-": "minus"}  # a branch's name in the keys of raw/branches.npz
# characters: the line of the branches' sides in a panel's title is broken between the branches beyond this
TITLE_WIDTH = 36


def branches_at(run, k, steps):
    """The two branches at the k-th point of the run, over their first ``steps`` samples: {'+': orbit, '-': orbit}."""
    z = np.load(OUTPUTS / run / "raw" / "branches.npz")
    return {b: np.asarray(z[f"branch_{k}_{key}"], float)[:steps] for b, key in BRANCH_KEYS.items()}


# the classes of fixed_points.csv drawn, as plotting.space names their kinds; those of the other classes are not drawn
KINDS = {"origin": "origin", "mirror pair": "C+-"}
NOT_DRAWN = ("other", "z-axis")


def fixed_points_at(fps, x):
    """The RC's origin and mirror pair at the point x: [(kind, readout, stable)]."""
    drawn = []
    for f in fps:
        if f["x"] != x:
            continue
        if f["class"] in KINDS:
            drawn.append((KINDS[f["class"]], np.atleast_1d(f["readout"]).astype(float), bool(f["stable"])))
        elif f["class"] in NOT_DRAWN:
            pass
        else:
            raise ValueError(f"unknown class of fixed point {f['class']!r}")
    return drawn


def sides_text(rows, x, n=6):
    """The sides of the origin the first ``n`` maxima of z of each branch lie on, at the point x, as one line."""
    return ",  ".join(
        f"branch {space.BRANCH_NAMES[r['branch']]}: " + str(r["sides"])[:n] + "..."
        for r in sorted((r for r in rows if r["x"] == x and r["applies"]), key=lambda r: r["branch"] != "+")
    )


def side_of_explosion(rows, x):
    """Which side of the homoclinic explosion the point x lies on, as separatrix.csv reads it (as the line's events read it,
    rcbif.lorenz_route.events): 'below' where no branch the method applies to changes side (``switches`` 0), 'above' where every
    one does. A point where the branches disagree lies on neither: an error."""
    switched = {r["switches"] > 0 for r in rows if r["x"] == x and r["applies"] and not r["diverged"]}
    if switched == {False}:
        return "below"
    elif switched == {True}:
        return "above"
    else:
        raise ValueError(
            f"the branches at {x:g} do not agree on the side of the explosion (changes of side: {switched})"
        )


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="lorenz_full_observe/branches")
    ap.add_argument("--show", type=float, default=20.0, help="the time units of each branch drawn, from its start")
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
    paper.use(plt)
    box = space.box_of(
        [U for bs in branches for U in bs.values()] + [r for x in xs for _, r, _ in fixed_points_at(fps, x)]
    )
    fig = plt.figure(figsize=(paper.WIDTH, 3.6))
    for k, (x, bs) in enumerate(zip(xs, branches)):
        ax = fig.add_subplot(1, len(xs), k + 1, projection="3d")
        space.draw_branches(ax, bs)
        for kind, r, stable in fixed_points_at(fps, x):
            space.fixed_point(ax, r, stable, kind)
        space.set_box(ax, box, *space.LORENZ_VIEW, zoom=1.3, zlabel=k == len(xs) - 1)
        head = f"({'abcdefgh'[k]}) {RHO_HAT} = {x:g}, {side_of_explosion(rows, x)} the explosion"
        ax.set_title(head + "\n" + paper.wrap(sides_text(rows, x), TITLE_WIDTH, ",  "), pad=-2)
        if k == 0:
            ax.plot([], [], space.marker_of("C+-"), color="k", ms=4, label="stable fixed point ($C_\\pm$)")
            ax.plot(
                [],
                [],
                space.marker_of("origin"),
                color="k",
                mfc="white",
                ms=4,
                mew=0.8,
                label="unstable fixed point (origin)",
            )
    fig.subplots_adjust(left=0.03, right=0.93, bottom=0.0, top=0.86, wspace=0.08)
    # under the panels, clear of the orbits: the branches' colours and the fixed points' dots
    below(fig, *fig.axes[0].get_legend_handles_labels(), ncol=2, **LEG)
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
