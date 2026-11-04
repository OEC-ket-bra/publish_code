"""The diagonal of the triangle in Fig. 2 (from the vertex with the smallest a through the textbook point to c = 12), from the committed
metrics of the ``rossler_plane`` runs on the path: (a) the bifurcation diagram (x maxima on the rank-1 attractor; the target grey, the
RC coloured by its label) with the period-doubling cascade, (b) the leading Lyapunov exponent of both, (c) the root locus of the mixture
along the path (the three moving eigenvalues of A + W_in W_out(a, c), colour = c), with the unit circle.
    python scripts/plot_rossler_diag.py  ->  figures/rossler_ac_diag/diagonal.png and .pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_rossler_plane import COLOURS  # noqa: E402
from plot_style import LEG, OUTPUTS, figure_dir, read_csv, read_json  # noqa: E402


def colour(lab):
    return COLOURS.get(lab, "#ff7f0e" if str(lab).startswith("period") else "k")


def parse_complex(v):
    if v is None:
        return np.zeros(0, complex)
    if isinstance(v, (float, int)):
        return np.array([complex(v)])
    return np.array([complex(s.replace(" ", "")) for s in str(v).split("|")])


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--truth", default="rossler_ac_diag_truth"); ap.add_argument("--mixture", default="rossler_ac_diag_mixture")
    ap.add_argument("--out", default="rossler_ac_diag"); args = ap.parse_args()
    T = {k: read_csv(OUTPUTS / v / "metrics" / f) for k, v in (("truth", args.truth), ("mixture", args.mixture)) for f in ("plane.csv",)}
    MX = {k: read_csv(OUTPUTS / v / "metrics" / "maxima.csv") for k, v in (("truth", args.truth), ("mixture", args.mixture))}
    snap = read_json(OUTPUTS / args.mixture / "metrics" / "config_snapshot.json"); path = snap["config"]["path"]; tri = np.array(snap["config"]["triangle"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig = plt.figure(figsize=(7.2, 5.6)); gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1.0], height_ratios=[1.6, 1.0], hspace=0.12, wspace=0.3)
    axa = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[1, 0], sharex=axa); axc = fig.add_subplot(gs[:, 1])
    for q in MX["truth"]:
        v = np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0)
        if v.size:
            axa.scatter(np.full(v.size, q["c"]), v, s=1.4, color="0.6", linewidths=0, rasterized=True)
    for q in MX["mixture"]:
        v = np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0)
        if v.size:
            axa.scatter(np.full(v.size, q["c"]) + 0.012, v, s=1.0, color=colour(q["label"]), linewidths=0, rasterized=True)
    labs = sorted({q["label"] for q in MX["mixture"]}, key=lambda s: list(COLOURS).index(s) if s in COLOURS else 99)
    for lab in labs:
        axa.plot([], [], "s", color=colour(lab), ms=4, label=f"RC: {lab}")
    axa.scatter([], [], s=8, color="0.6", label="target")
    for ax in (axa, axb):
        ax.axvline(5.7, color="k", lw=0.6, ls="--")
        ax.axvline(path["start"][1], color="k", lw=0.9)
    axa.text(5.7, 1.01, " textbook point", transform=axa.get_xaxis_transform(), fontsize=7, ha="left", va="bottom")
    axa.text(path["start"][1], 1.01, "record", transform=axa.get_xaxis_transform(), fontsize=7, ha="center", va="bottom")
    axa.set_ylabel("$x$ maxima"); axa.legend(ncol=3, loc="upper left", **LEG); plt.setp(axa.get_xticklabels(), visible=False)
    axa.set_title(f"(a) along the diagonal from ({path['start'][0]:g}, {path['start'][1]:g}) through (0.2, 5.7) to ({path['end'][0]:.3f}, {path['end'][1]:g})", fontsize=8.5)
    for k, (lab, mk, col) in enumerate((("truth", "-", "0.45"), ("mixture", "o", "#c0392b"))):
        rows = T[lab]; c = np.array([r["c"] for r in rows]); l1 = np.array([r["lambda1"] if r["lambda1"] is not None else np.nan for r in rows], float)
        axb.plot(c, l1, mk, color=col, ms=2.2, lw=1.0, label="target" if lab == "truth" else "RC")
    axb.axhline(0, color="0.8", lw=0.5, zorder=0); axb.set_ylabel(r"$\lambda_1$"); axb.set_xlabel("$c$ along the diagonal"); axb.legend(loc="upper left", **LEG); axb.set_title("(b)", fontsize=8.5, loc="left")
    th = np.linspace(0, 2 * np.pi, 400); axc.plot(np.cos(th), np.sin(th), color="0.75", lw=0.6)
    cmap = plt.get_cmap("viridis"); cs = np.array([r["c"] for r in T["mixture"]]); norm = plt.Normalize(cs.min(), cs.max())
    for r in T["mixture"]:
        e = parse_complex(r.get("moving_eigs"))
        axc.plot(e.real, e.imag, ".", color=cmap(norm(r["c"])), ms=2.5)
    axc.set_xlim(0.8, 1.15); axc.set_ylim(-0.25, 0.25); axc.set_aspect("equal"); axc.set_xlabel("Re"); axc.set_ylabel("Im"); axc.set_title("(c) root locus of the RC", fontsize=8.5)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([]); cb = fig.colorbar(sm, ax=axc, fraction=0.05, pad=0.04, orientation="horizontal"); cb.set_label("$c$ along the diagonal", fontsize=7.5)
    out = figure_dir(args.out)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"diagonal.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig); print("saved", out / "diagonal.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
