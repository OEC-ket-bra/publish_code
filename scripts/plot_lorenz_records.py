"""The records Fig. 1's models are trained on, in (x, y, z), from records.csv of a ``lorenz_full`` run (the line holds both training points): one
panel per training point rho, the four orbits from (+-1, +-1, 0) and (+-1, +-1, 10) (colour = start; the warm-up rows that only wash the
reservoir out are drawn thin and light, the rows the readout is fitted on solid), the starts marked, and the target's equilibria (the
origin and C+-) at that rho. Below the chaos (rho < 24.06) every record spirals onto C+- or leaves the origin: the models never see a
chaotic orbit.
    python scripts/plot_lorenz_records.py [--run lorenz_full_observe/line]  ->  figures/<group>/records.png and .pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotting.files import OUTPUTS, figure_dir, read_csv, read_json  # noqa: E402

STARTS = ("#1b9e77", "#d95f02", "#7570b3", "#e7298a")  # the colour of a record, by its start


def draw_records(ax, rows, rho, beta):
    """One panel: the records at the training point ``rho`` (the rows of records.csv there), each from its start (a dot) -- the
    warm-up rows light, the fitted rows solid -- and the target's equilibria at that rho."""
    for k in sorted({r["start"] for r in rows}):
        q = sorted((r for r in rows if r["start"] == k), key=lambda r: r["step"])
        U = np.array([[r["x"], r["y"], r["z"]] for r in q])
        n_warm = int(np.array([bool(r["warm"]) for r in q]).sum())
        col = STARTS[int(k) % len(STARTS)]
        ax.plot(U[: n_warm + 1, 0], U[: n_warm + 1, 1], U[: n_warm + 1, 2], lw=0.6, color=col, alpha=0.35)
        ax.plot(
            U[n_warm:, 0],
            U[n_warm:, 1],
            U[n_warm:, 2],
            lw=0.8,
            color=col,
            label=f"from ({U[0, 0]:+.0f}, {U[0, 1]:+.0f}, {U[0, 2]:.0f})",
        )
        ax.plot([U[0, 0]], [U[0, 1]], [U[0, 2]], "o", color=col, ms=3.5)
    c = np.sqrt(beta * (rho - 1.0)) if rho > 1.0 else 0.0  # the target's C+- = (+-c, +-c, rho - 1)
    ax.plot([0.0], [0.0], [0.0], "x", color="k", ms=5, mew=1.2, label="target's origin")
    if c > 0:
        ax.plot([c, -c], [c, -c], [rho - 1.0, rho - 1.0], "+", color="k", ms=8, mew=1.4, label="target's $C_\\pm$")
    ax.set_xlabel("$x$", labelpad=-2)
    ax.set_ylabel("$y$", labelpad=-2)
    ax.set_zlabel("$z$", labelpad=-2)
    ax.tick_params(pad=-2)
    ax.set_title(f"records at $\\rho$ = {rho:g}", fontsize=9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="lorenz_full_observe/line")
    ap.add_argument("--elev", type=float, default=22.0)
    ap.add_argument("--azim", type=float, default=-58.0)
    args = ap.parse_args()
    m = OUTPUTS / args.run / "metrics"
    rows = read_csv(m / "records.csv")
    config = read_json(m / "config_snapshot.json")["config"]
    rhos = sorted({r["rho"] for r in rows})
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5}
    )
    fig = plt.figure(figsize=(3.4 * len(rhos), 3.6))
    for j, rho in enumerate(rhos):
        ax = fig.add_subplot(1, len(rhos), j + 1, projection="3d")
        draw_records(ax, [r for r in rows if r["rho"] == rho], rho, float(config["data"]["beta"]))
        ax.view_init(elev=args.elev, azim=args.azim)
        if j == 0:
            ax.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.02), fontsize=6.5, frameon=False)
    records = config["rc"]["records"]
    fig.text(
        0.5,
        0.02,
        f"each record: {records['warm']} warm-up rows (light) + {records['rows']} fitted rows, dt = {config['data']['dt']}",
        ha="center",
        fontsize=7.5,
    )
    out = figure_dir(args.run.split("/")[0])
    for ext in ("png", "pdf"):
        fig.savefig(out / f"records.{ext}", dpi={"png": 300, "pdf": None}[ext], bbox_inches="tight")
    plt.close(fig)
    print("saved", out / "records.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
