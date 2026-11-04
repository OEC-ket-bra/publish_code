"""The diagonal of the triangle in Fig. 2 (from the vertex with the smallest a through the textbook point to c = 12), from the committed
metrics of the ``rossler_plane`` runs on the path: (a) the bifurcation diagram (x maxima on the rank-1 attractor; the target grey, the
RC coloured by its label; shaded where every orbit of the RC diverged; the dash-dot line where the path leaves the triangle) with the
period-doubling cascade, (b) the leading Lyapunov exponent of both, (c, d) the root locus of the mixture along the path -- the three
moving eigenvalues of A + W_in W_out(a, c), colour = c: (c) the complex pair (upper branch) beside the unit circle, (d) the real one
against c -- each beside exp(dt eig L(a, c)), L the linear part of the Rossler field (the pair's modulus exp(a dt / 2), the real
eigenvalue exp(-c dt)).
    python scripts/plot_rossler_diag.py  ->  figures/rossler_full_observe/diagonal.png and .pdf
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
    if isinstance(v, (float, int, complex)):
        return np.array([complex(v)])
    return np.asarray(v, complex).ravel()          # read_csv has parsed the '|'-joined list


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--truth", default="rossler_full_observe/diag_truth"); ap.add_argument("--mixture", default="rossler_full_observe/diag_mixture")
    ap.add_argument("--out", default="rossler_full_observe"); args = ap.parse_args()
    T = {k: read_csv(OUTPUTS / v / "metrics" / f) for k, v in (("truth", args.truth), ("mixture", args.mixture)) for f in ("plane.csv",)}
    MX = {k: read_csv(OUTPUTS / v / "metrics" / "maxima.csv") for k, v in (("truth", args.truth), ("mixture", args.mixture))}
    snap = read_json(OUTPUTS / args.mixture / "metrics" / "config_snapshot.json"); path = snap["config"]["path"]; tri = np.array(snap["config"]["triangle"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig = plt.figure(figsize=(7.2, 5.6)); gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1.0], height_ratios=[1.6, 1.0], hspace=0.2, wspace=0.3)
    axa = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[1, 0], sharex=axa); axc = fig.add_subplot(gs[0, 1]); axd = fig.add_subplot(gs[1, 1], sharex=axb)
    for q in MX["truth"]:
        v = np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0)
        if v.size:
            axa.scatter(np.full(v.size, q["c"]), v, s=1.4, color="0.6", linewidths=0, rasterized=True)
    for q in MX["mixture"]:
        v = np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0)
        if v.size:
            axa.scatter(np.full(v.size, q["c"]) + 0.012, v, s=1.0, color=colour(q["label"]), linewidths=0, rasterized=True)
    labs = sorted({q["label"] for q in MX["mixture"]} - {"diverged"}, key=lambda s: list(COLOURS).index(s) if s in COLOURS else 99)
    for lab in labs:
        axa.plot([], [], "s", color=colour(lab), ms=4, label=f"RC: {lab}")
    axa.scatter([], [], s=8, color="0.6", label="target")
    mix = T["mixture"]; cm = np.array([r["c"] for r in mix]); gone = np.array([r["label"] == "diverged" for r in mix])
    out_tri = [r["c"] for r in mix if r.get("inside") is False]; c_exit = min(out_tri) if out_tri else None
    runs, k = [], 0                                  # the runs of grid points where every orbit of the RC diverged
    while k < len(cm):
        if gone[k]:
            j = k
            while j + 1 < len(cm) and gone[j + 1]:
                j += 1
            h = 0.5 * (cm[1] - cm[0]); runs.append((cm[k] - h, cm[j] + h)); k = j + 1
        else:
            k += 1
    for ax in (axa, axb):
        for lo, hi in runs:
            ax.axvspan(lo, hi, color="0.93", lw=0, zorder=0)
        ax.axvline(5.7, color="k", lw=0.6, ls="--")
        if c_exit is not None:
            ax.axvline(c_exit, color="#1f4e9c", lw=0.8, ls="-.")
    axa.fill_between([], [], color="0.93", label="RC: diverged (every orbit)")
    axa.text(5.7, 0.015, " textbook\n point", transform=axa.get_xaxis_transform(), fontsize=6.5, ha="left", va="bottom")
    if c_exit is not None:
        axa.text(c_exit, 0.015, "leaves the\ntriangle ", transform=axa.get_xaxis_transform(), fontsize=6.5, ha="right", va="bottom", color="#1f4e9c")
    axa.set_ylabel("$x$ maxima"); axa.legend(ncol=2, loc="upper left", **LEG); plt.setp(axa.get_xticklabels(), visible=False)
    axa.set_xlim(path["start"][1] - 0.1, path["end"][1] + 0.1)
    axa.set_title(f"(a) the diagonal ({path['start'][0]:g}, {path['start'][1]:g}) - (0.2, 5.7) - ({path['end'][0]:.3f}, {path['end'][1]:g})", fontsize=8.5, loc="left")
    for k, (lab, mk, col) in enumerate((("truth", "-", "0.45"), ("mixture", "o", "#c0392b"))):
        rows = T[lab]; c = np.array([r["c"] for r in rows]); l1 = np.array([r["lambda1"] if r["lambda1"] is not None else np.nan for r in rows], float)
        axb.plot(c, l1, mk, color=col, ms=2.2, lw=1.0, label="target" if lab == "truth" else "RC")
    axb.axhline(0, color="0.8", lw=0.5, zorder=0); axb.set_ylabel(r"$\lambda_1$"); axb.set_xlabel("$c$ along the diagonal ($a$ = 0.12 + 0.0216 ($c$ - 2))"); axb.legend(loc="upper left", bbox_to_anchor=(0.05, 1.0), **LEG)
    axb.text(0.008, 0.96, "(b)", transform=axb.transAxes, fontsize=8.5, va="top")
    # (c) the complex pair (upper branch), (d) the real eigenvalue against c; + / line: exp(dt eig L(a, c)), L the linear part of the
    # Rossler field (the pair's modulus is exp(a dt / 2), the real eigenvalue exp(-c dt))
    dt = float(snap["dt"]); cmap = plt.get_cmap("viridis"); cs = np.array([r["c"] for r in T["mixture"]]); norm = plt.Normalize(cs.min(), cs.max())
    pr, pi, rr, ref = [], [], [], []
    for r in T["mixture"]:
        e = parse_complex(r.get("moving_eigs")); up = e[e.imag > 1e-9]; re = e[np.abs(e.imag) <= 1e-9]
        Lin = np.array([[0.0, -1.0, -1.0], [1.0, r["a"], 0.0], [0.0, 0.0, -r["c"]]]); mu = np.exp(dt * np.linalg.eigvals(Lin))
        pr.append(up[0].real if up.size else np.nan); pi.append(up[0].imag if up.size else np.nan); rr.append(re[0].real if re.size else np.nan)
        ref.append((mu[mu.imag > 1e-9][0], float(mu[np.abs(mu.imag) <= 1e-9][0].real)))
    pr, pi, rr = np.array(pr), np.array(pi), np.array(rr)
    th = np.linspace(-0.2, 0.2, 400); axc.plot(np.cos(th), np.sin(th), color="0.6", lw=0.6, label="unit circle")
    axc.scatter(pr, pi, c=cmap(norm(cs)), s=4, linewidths=0, label="RC")
    axc.plot([m.real for m, _ in ref], [m.imag for m, _ in ref], "-", color="k", lw=0.7, label=r"$e^{\Delta t\,\lambda(L)}$")
    pad = 0.0015; axc.set_xlim(min(np.nanmin(pr), 1.0) - pad, max(np.nanmax(pr), max(m.real for m, _ in ref)) + pad)
    axc.set_ylim(min(np.nanmin(pi), min(m.imag for m, _ in ref)) - pad, max(np.nanmax(pi), max(m.imag for m, _ in ref)) + pad)
    axc.set_xlabel("Re", labelpad=1); axc.set_ylabel("Im"); axc.set_title("(c) the complex pair", fontsize=8.5, loc="left"); axc.legend(loc="lower left", **LEG)
    axc.tick_params(labelsize=6)
    axd.scatter(cs, rr, c=cmap(norm(cs)), s=4, linewidths=0, label="RC")
    axd.plot(cs, [v for _, v in ref], "-", color="k", lw=0.7, label=r"$e^{-c\,\Delta t}$")
    for x, ls, col in ((5.7, "--", "k"),) + (((c_exit, "-.", "#1f4e9c"),) if c_exit is not None else ()):
        axd.axvline(x, color=col, lw=0.6, ls=ls)
    axd.set_xlabel("$c$"); axd.set_ylabel("real eigenvalue"); axd.text(0.03, 0.05, "(d)", transform=axd.transAxes, fontsize=8.5); axd.legend(loc="upper right", **LEG)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([]); cb = fig.colorbar(sm, ax=axc, fraction=0.05, pad=0.03); cb.set_label("$c$", fontsize=7.5)
    out = figure_dir(args.out)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"diagonal.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig); print("saved", out / "diagonal.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
