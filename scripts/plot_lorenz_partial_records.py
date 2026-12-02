"""The records Fig. 3's training-point models are trained on, from records.csv of the ``lorenz_partial`` line run: for each training
point rho, the target's orbit on its attractor in (x, y, z) above (the target's equilibria on it: filled when stable, hollow when
not), and below it the series x(t) the loop is given -- the warm-up rows that only wash the reservoir out dotted, the rows the
readout is fitted on solid. What is observed (x) and what is not (y, z) on one figure.
    python scripts/plot_lorenz_partial_records.py [--run lorenz_partial_observe/line]  ->  figures/<group>/records.png and .pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotting import paper, space  # noqa: E402
from plotting.files import OUTPUTS, figure_dir, read_csv, read_json, save_figure  # noqa: E402

COLOUR = space.STARTS[0]  # the record's colour: a record alone, as the first start's in Fig. 1


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="lorenz_partial_observe/line")
    ap.add_argument(
        "--out-file",
        default=None,
        help="write the figure to this path (without the extension) instead of figures/<group>/",
    )
    args = ap.parse_args()
    m = OUTPUTS / args.run / "metrics"
    rows = read_csv(m / "records.csv")
    config = read_json(m / "config_snapshot.json")["config"]
    beta, sigma, dt = (float(config["data"][k]) for k in ("beta", "sigma", "dt"))
    rhos = sorted({r["rho"] for r in rows})
    records = {}
    for rho in rhos:
        (records[rho],) = space.records_at(rows, rho)  # one record at each training point (an error if there are more)
    box = space.box_of([U for U, _ in records.values()])
    paper.use(plt)
    fig = plt.figure(figsize=(paper.WIDTH, 4.8))
    grid = fig.add_gridspec(
        2, len(rhos), height_ratios=[2.5, 1.0], hspace=0.36, wspace=0.12, left=0.12, right=0.965, bottom=0.1, top=0.95
    )
    first, present, panels = None, [], []  # the series share one ordinate; whether each equilibrium drawn is stable
    for j, rho in enumerate(rhos):
        U, n_warm = records[rho]
        ax = fig.add_subplot(grid[0, j], projection="3d")
        panels.append(ax)
        ax.plot(U[: n_warm + 1, 0], U[: n_warm + 1, 1], U[: n_warm + 1, 2], lw=0.5, color=COLOUR, ls=":")
        ax.plot(U[n_warm:, 0], U[n_warm:, 1], U[n_warm:, 2], lw=0.3, color=COLOUR)
        present += space.target_equilibria(ax, rho, beta, sigma)
        space.set_box(ax, box, *space.LORENZ_VIEW, zoom=1.25, zlabel=j == len(rhos) - 1)
        ax.set_title(f"({'ab'[j]}) target, $\\rho$ = {rho:g}: $(x, y, z)$", pad=-2)
        bx = fig.add_subplot(grid[1, j], sharey=first)
        first = first or bx
        t = np.arange(U.shape[0]) * dt
        bx.plot(t[: n_warm + 1], U[: n_warm + 1, 0], lw=0.5, color=COLOUR, ls=":")
        bx.plot(t[n_warm:], U[n_warm:, 0], lw=0.5, color=COLOUR)
        bx.set_xlabel("$t$", labelpad=1)
        if j == 0:  # the series side by side share the ordinate and its name
            bx.set_ylabel("$x$")
        else:
            bx.tick_params(labelleft=False)
        bx.set_xlim(t[0], t[-1])
        bx.text(0.01, 0.95, f"({'cd'[j]})", transform=bx.transAxes, va="top")
    space.fixed_point_legend(panels[0], present, bbox_to_anchor=(-0.12, 1.02))  # on the first panel, clear of the orbit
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
