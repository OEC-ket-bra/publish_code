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
from plot_style import OUTPUTS, figure_dir, read_csv, read_json  # noqa: E402

BETA = 8.0 / 3.0
STARTS = ("#1b9e77", "#d95f02", "#7570b3", "#e7298a")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="lorenz_full_observe/line")
    ap.add_argument("--elev", type=float, default=22.0)
    ap.add_argument("--azim", type=float, default=-58.0)
    args = ap.parse_args()
    m = OUTPUTS / args.run / "metrics"
    rows = read_csv(m / "records.csv")
    snap = read_json(m / "config_snapshot.json")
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
        for k in sorted({r["start"] for r in rows if r["rho"] == rho}):
            q = sorted((r for r in rows if r["rho"] == rho and r["start"] == k), key=lambda r: r["step"])
            U = np.array([[r["x"], r["y"], r["z"]] for r in q])
            w = np.array([bool(r["warm"]) for r in q])
            nw = int(w.sum())
            col = STARTS[int(k) % len(STARTS)]
            ax.plot(U[: nw + 1, 0], U[: nw + 1, 1], U[: nw + 1, 2], lw=0.6, color=col, alpha=0.35)
            ax.plot(
                U[nw:, 0],
                U[nw:, 1],
                U[nw:, 2],
                lw=0.8,
                color=col,
                label=f"from ({U[0, 0]:+.0f}, {U[0, 1]:+.0f}, {U[0, 2]:.0f})",
            )
            ax.plot([U[0, 0]], [U[0, 1]], [U[0, 2]], "o", color=col, ms=3.5)
        c = np.sqrt(BETA * (rho - 1.0)) if rho > 1.0 else 0.0
        ax.plot([0.0], [0.0], [0.0], "x", color="k", ms=5, mew=1.2, label="target's origin")
        if c > 0:
            ax.plot([c, -c], [c, -c], [rho - 1.0, rho - 1.0], "+", color="k", ms=8, mew=1.4, label="target's $C_\\pm$")
        ax.view_init(elev=args.elev, azim=args.azim)
        ax.set_xlabel("$x$", labelpad=-2)
        ax.set_ylabel("$y$", labelpad=-2)
        ax.set_zlabel("$z$", labelpad=-2)
        ax.tick_params(pad=-2)
        ax.set_title(f"records at $\\rho$ = {rho:g}", fontsize=9)
        if j == 0:
            ax.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.02), fontsize=6.5, frameon=False)
    rec = snap["config"]["rc"]["records"]
    fig.text(
        0.5,
        0.02,
        f"each record: {rec['warm']} warm-up rows (light) + {rec['rows']} fitted rows, dt = {snap['config']['data']['dt']}",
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
