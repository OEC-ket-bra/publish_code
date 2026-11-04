"""Fig. 1 from the committed metrics of the ``lorenz_full`` runs: two columns -- left, method 2 (the model of one record set at feedback
gain eps); right, method 1 (the models of two record sets mixed along rho, with the target laid under it) -- and three rows: the
bifurcation diagram (z maxima of the rank-1 attractor, colour = label; the RC's C+- at their z, filled = stable), the leading Lyapunov
exponent, and the root locus (the three moving eigenvalues along the sweep, colour = the sweep variable).
    python scripts/plot_lorenz_full.py [--line lorenz_full_line --gain lorenz_full_gain --truth lorenz_full_truth]
        ->  figures/lorenz_full/fig1.png and .pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_rossler_plane import COLOURS  # noqa: E402
from plot_style import LEG, OUTPUTS, figure_dir, read_csv, read_json  # noqa: E402

RHO_EVENTS = ((1.0, "pitchfork"), (13.926, "homoclinic"), (24.06, "end of chaos"), (24.7368, "Hopf"))


def colour(lab):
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


def draw_column(axes, d, xlabel, truth=None, events=()):
    axa, axb, axc = axes
    if truth is not None:
        for q in truth["maxima"]:
            v = np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0)
            if v.size:
                axa.scatter(np.full(v.size, q["x"]), v, s=1.2, color="0.72", linewidths=0, rasterized=True)
        for f in truth["fps"]:
            if f["class"] == "mirror pair" and f["stable"]:
                axa.plot(f["x"], readout_z(f), ".", color="0.72", ms=2.5)
    for q in d["maxima"]:
        v = np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0)
        if v.size:
            axa.scatter(np.full(v.size, q["x"]), v, s=1.0, color=colour(q["label"]), linewidths=0, rasterized=True)
    for f in d["fps"]:
        if f["class"] == "mirror pair" and f["saturation"] < 0.5:
            axa.plot(f["x"], readout_z(f), "o", color="k", mfc="k" if f["stable"] else "none", ms=1.8, mew=0.4)
    for x, lab in events:
        for ax in (axa, axb):
            ax.axvline(x, color="0.55", lw=0.5, ls="--")
    for ev in d["events"].get("hopf", []):
        for ax in (axa, axb):
            ax.axvline(ev, color="#1f4e9c", lw=0.6, ls=":")
    pts = d["points"]; x = np.array([p["x"] for p in pts]); l1 = np.array([p["lambda1"] if p["lambda1"] is not None else np.nan for p in pts], float)
    axb.plot(x, l1, "o", color="#c0392b", ms=1.6)
    if truth is not None:
        tx = np.array([p["x"] for p in truth["points"]]); tl = np.array([p["lambda1"] if p["lambda1"] is not None else np.nan for p in truth["points"]], float)
        axb.plot(tx, tl, "-", color="0.55", lw=0.9)
    axb.axhline(0, color="0.85", lw=0.5, zorder=0); axb.set_ylabel(r"$\lambda_1$"); axb.set_xlabel(xlabel); axa.set_ylabel("$z$ maxima")
    plt_setp(axa)
    th = np.linspace(0, 2 * np.pi, 400); axc.plot(np.cos(th), np.sin(th), color="0.75", lw=0.6)
    import matplotlib.pyplot as plt
    xs = np.array([q["x"] for q in d["locus"]]); cmap = plt.get_cmap("viridis"); norm = plt.Normalize(xs.min(), xs.max())
    axc.scatter([q["re"] for q in d["locus"]], [q["im"] for q in d["locus"]], c=cmap(norm(xs)), s=2, linewidths=0)
    axc.set_aspect("equal"); axc.set_xlabel("Re"); axc.set_ylabel("Im")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([]); cb = plt.colorbar(sm, ax=axc, fraction=0.046, pad=0.04); cb.set_label(xlabel, fontsize=7)


def plt_setp(ax):
    import matplotlib.pyplot as plt
    plt.setp(ax.get_xticklabels(), visible=False)


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--line", default="lorenz_full_line"); ap.add_argument("--gain", default="lorenz_full_gain"); ap.add_argument("--truth", default="lorenz_full_truth")
    ap.add_argument("--out", default="lorenz_full"); args = ap.parse_args()
    line, gain, truth = load(args.line), load(args.gain), load(args.truth)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig = plt.figure(figsize=(7.2, 6.8)); gs = fig.add_gridspec(3, 2, height_ratios=[1.5, 0.8, 1.3], hspace=0.12, wspace=0.28)
    cols = []
    for j in range(2):
        a = fig.add_subplot(gs[0, j]); b = fig.add_subplot(gs[1, j], sharex=a); c = fig.add_subplot(gs[2, j]); cols.append((a, b, c))
    if gain is not None:
        draw_column(cols[0], gain, r"feedback gain $\varepsilon$")
        cols[0][0].set_title(f"(a) one record set (rho = {gain['snap']['config']['samples'][0]:g}), gain eps", fontsize=8.5)
        cols[0][2].set_xlim(0.85, 1.4); cols[0][2].set_ylim(-0.3, 0.3)
    if line is not None:
        draw_column(cols[1], line, r"$\rho(s)$", truth=truth, events=RHO_EVENTS)
        rA, rB = line["snap"]["config"]["samples"]
        for ax in cols[1][:2]:
            for v in (rA, rB):
                ax.axvline(v, color="k", lw=0.9)
        cols[1][0].set_title(f"(b) two record sets (rho = {rA:g}, {rB:g}) mixed", fontsize=8.5)
        cols[1][2].set_xlim(0.85, 1.4); cols[1][2].set_ylim(-0.3, 0.3)
    labs = sorted({q["label"] for d in (line, gain) if d for q in d["maxima"]}, key=lambda s: list(COLOURS).index(s) if s in COLOURS else 99)
    hs = [plt.Line2D([], [], marker="s", ls="", color=colour(l)) for l in labs] + [plt.Line2D([], [], marker="s", ls="", color="0.72")]
    fig.legend(hs, [f"RC: {l}" for l in labs] + ["target"], loc="upper center", ncol=len(labs) + 1, frameon=False, bbox_to_anchor=(0.5, 1.0))
    out = figure_dir(args.out)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig1.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig); print("saved", out / "fig1.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
