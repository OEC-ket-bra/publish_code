"""Fig. 1 from the committed metrics of the ``lorenz_full`` runs: two columns -- left, the model of one record set at feedback gain
eps; right, the models of two record sets mixed along rho, with the target laid under it -- and three rows: the bifurcation diagram
(z maxima of the rank-1 attractor, colour = label; the RC's C+- at their z, filled = stable; a fixed point is drawn as its C+- marker
only), the leading Lyapunov exponent, and the three moving eigenvalues of the closed loop along the sweep (all real here, so drawn
against the sweep variable; on the line beside exp(dt eig L(rho)), L the linear part of the Lorenz field at the origin).
    python scripts/plot_lorenz_full.py [--line lorenz_full_observe/line --gain lorenz_full_observe/gain --truth lorenz_full_observe/truth]
        ->  figures/lorenz_full_observe/fig1.png and .pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_rossler_plane import COLOURS  # noqa: E402
from plot_style import LEG, OUTPUTS, figure_dir, read_csv, read_json  # noqa: E402

SIGMA, BETA, DT = 10.0, 8.0 / 3.0, 0.02
RHO_EVENTS = ((1.0, "pitchfork"), (13.926, "homoclinic"), (24.06, "end of chaos"), (24.7368, "Hopf"))
HOPF_BLUE = "#1f4e9c"


TRANSIENT = "#f1948a"                                # transient chaos (as in the partial-observation figure)


def colour(lab):
    if lab == "transient chaos":
        return TRANSIENT
    return COLOURS.get(lab, "#ff7f0e" if str(lab).startswith("period") else "k")


def load(name):
    m = OUTPUTS / name / "metrics"
    if not (m / "points.csv").exists():
        return None
    return {"points": read_csv(m / "points.csv"), "maxima": read_csv(m / "maxima.csv"), "fps": read_csv(m / "fixed_points.csv"), "locus": read_csv(m / "root_locus.csv"),
            "events": read_json(m / "events.json"), "snap": read_json(m / "config_snapshot.json")}


def readout_z(f):
    v = f["readout"]
    return float(np.atleast_1d(v)[2]) if v is not None else np.nan


def scatter_maxima(ax, d, grey=False):
    for q in d["maxima"]:
        if q["label"] == "fixed point" and not grey:
            continue                                  # the RC's fixed points are drawn as their C+- markers
        v = np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0)
        if v.size:
            ax.scatter(np.full(v.size, q["x"]), v, s=1.2 if grey else 1.0, color="0.72" if grey else colour(q["label"]), linewidths=0, rasterized=True)


def draw_column(axes, d, xlabel, truth=None, events=()):
    axa, axb, axc = axes
    if truth is not None:
        scatter_maxima(axa, {"maxima": [q for q in truth["maxima"] if q["label"] not in ("fixed point", "transient chaos")]}, grey=True)
        for f in truth["fps"]:
            if f["class"] == "mirror pair" and f["stable"]:
                axa.plot(f["x"], readout_z(f), ".", color="0.72", ms=2.5)
    scatter_maxima(axa, d)
    for f in d["fps"]:
        if f["class"] == "mirror pair" and f["saturation"] < 0.5:
            axa.plot(f["x"], readout_z(f), "o", color="k", mfc="k" if f["stable"] else "none", ms=1.8, mew=0.4)
    for x, lab in events:
        for ax in (axa, axb, axc):
            ax.axvline(x, color="0.55", lw=0.5, ls="--")
    for ev in d["events"].get("hopf", []):
        for ax in (axa, axb):
            ax.axvline(ev, color=HOPF_BLUE, lw=0.6, ls=":")
    for x0, x1 in d["events"].get("homoclinic", []):
        axa.axvspan(x0, x1, color=HOPF_BLUE, alpha=0.25, lw=0)
    pts = d["points"]; x = np.array([p["x"] for p in pts]); l1 = np.array([p["lambda1"] if p["lambda1"] is not None else np.nan for p in pts], float)
    axb.plot(x, l1, "o", color="#c0392b", ms=1.6)
    if truth is not None:
        tx = np.array([p["x"] for p in truth["points"]]); tl = np.array([p["lambda1"] if p["lambda1"] is not None else np.nan for p in truth["points"]], float)
        axb.plot(tx, tl, "-", color="0.55", lw=0.9)
    axb.axhline(0, color="0.85", lw=0.5, zorder=0); axb.set_ylabel(r"$\lambda_1$"); axa.set_ylabel("$z$ maxima")
    for ax in (axa, axb):
        ax.tick_params(labelbottom=False)
    lx = np.array([q["x"] for q in d["locus"]]); lr = np.array([q["re"] for q in d["locus"]]); li = np.array([q["im"] for q in d["locus"]])
    real = np.abs(li) <= 1e-9
    axc.plot(lx[real], lr[real], ".", color="k", ms=1.5, label="RC: moving eigenvalues")
    if (~real).any():
        axc.plot(lx[~real], np.hypot(lr, li)[~real], "o", color="k", mfc="none", ms=2.0, mew=0.4, label="RC: complex pair (modulus)")
    axc.axhline(1.0, color="0.6", lw=0.6); axc.set_xlabel(xlabel); axc.set_ylabel("eigenvalue")


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--line", default="lorenz_full_observe/line"); ap.add_argument("--gain", default="lorenz_full_observe/gain"); ap.add_argument("--truth", default="lorenz_full_observe/truth")
    ap.add_argument("--out", default="lorenz_full_observe"); args = ap.parse_args()
    line, gain, truth = load(args.line), load(args.gain), load(args.truth)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig = plt.figure(figsize=(7.2, 6.8)); gs = fig.add_gridspec(3, 2, height_ratios=[1.5, 0.8, 1.0], hspace=0.1, wspace=0.28)
    cols = []
    for j in range(2):
        a = fig.add_subplot(gs[0, j]); b = fig.add_subplot(gs[1, j], sharex=a); c = fig.add_subplot(gs[2, j], sharex=a); cols.append((a, b, c))
    if gain is not None:
        draw_column(cols[0], gain, r"feedback gain $\varepsilon$")
        cols[0][0].set_title(f"(a) one record set (rho = {gain['snap']['config']['samples'][0]:g}) at feedback gain eps", fontsize=8.5, loc="left")
    if line is not None:
        draw_column(cols[1], line, r"$\rho(s)$", truth=truth, events=RHO_EVENTS)
        rA, rB = line["snap"]["config"]["samples"]
        for ax in cols[1]:
            for v in (rA, rB):
                ax.axvline(v, color="k", lw=0.9)
        rho = np.linspace(min(q["x"] for q in line["locus"]), max(q["x"] for q in line["locus"]), 300)
        ref = np.array([np.sort(np.exp(DT * np.linalg.eigvals(np.array([[-SIGMA, SIGMA, 0.0], [r, -1.0, 0.0], [0.0, 0.0, -BETA]]))).real) for r in rho])
        for k in range(3):
            cols[1][2].plot(rho, ref[:, k], "-", color="0.55", lw=0.8, zorder=0, label=r"$e^{\Delta t\,\lambda(L(\rho))}$" if k == 0 else None)
        cols[1][0].set_title(f"(b) two record sets (rho = {rA:g}, {rB:g}) mixed", fontsize=8.5, loc="left")
    for ax in (cols[0][2], cols[1][2]):
        ax.legend(loc="upper left", **LEG)
    labs = sorted({q["label"] for d in (line, gain) if d for q in d["maxima"]} - {"fixed point", "diverged", "saturated"}, key=lambda s: list(COLOURS).index(s) if s in COLOURS else 99)
    for ax, d in ((cols[0][0], gain), (cols[1][0], line)):                    # the far, unphysical fixed points (if any) do not set the scale
        if d is not None:
            top = [np.max(np.atleast_1d(q["values"])) for dd in (d, truth if d is line else None) if dd for q in dd["maxima"] if q["values"] is not None and np.size(q["values"])]
            fz = [readout_z(f) for f in d["fps"] if f["class"] == "mirror pair" and f["saturation"] < 0.5]
            if top:
                ax.set_ylim(-2.0, 1.08 * max(max(top), max([z for z in fz if z < 1.5 * max(top)], default=0.0)))
    hs = [plt.Line2D([], [], marker="s", ls="", color=colour(l)) for l in labs] + [plt.Line2D([], [], marker="o", ls="", color="k", ms=3), plt.Line2D([], [], marker="o", ls="", color="k", mfc="none", ms=3),
                                                                             plt.Line2D([], [], marker="s", ls="", color="0.72"), plt.Line2D([], [], color=HOPF_BLUE, ls=":"), plt.Rectangle((0, 0), 1, 1, color=HOPF_BLUE, alpha=0.25)]
    names = [f"RC: {l}" for l in labs] + ["RC's $C_\\pm$ (stable)", "RC's $C_\\pm$ (unstable)", "target", "RC: Hopf", "RC: homoclinic explosion"]
    fig.legend(hs, names, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    out = figure_dir(args.out)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig1.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig); print("saved", out / "fig1.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
