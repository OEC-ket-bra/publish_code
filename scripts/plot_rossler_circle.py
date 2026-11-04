"""Tokunaga's picture for the Rossler (a, c) plane, from the committed metrics of a ``rossler_circle`` run:
    (a) the points on the ellipse through the triangle's vertices in the (a, c) plane (the circle of the triangle's normalised
        coordinates), coloured by their angle; the vertices marked; points whose record leaves (no model) hollow
    (b) the same points in the plane of the first two principal components of M = W_out W~_in (one machine per point), in the
        same colours, joined in the order of the angle
    (c) the same points in the plane of the two entries of M the parameters enter the vector field through: M22 (dy/dt = x + a y)
        and M33 (dz/dt = b + z (x - c)); (d), (e) M22 against a and M33 against c
    python scripts/plot_rossler_circle.py [--experiment rossler_ac_circle]  ->  figures/<experiment>/M_pca.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import LEG, OUTPUTS, figure_dir, read_json  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--experiment", default="rossler_ac_circle"); args = ap.parse_args()
    m = OUTPUTS / args.experiment / "metrics"; d = read_json(m / "circle.json"); pca = read_json(m / "pca.json"); rows = d["rows"]
    var = pca["explained_variance_ratio"]; tri = np.array([[r["a"], r["c"]] for r in sorted([r for r in rows if r["vertex"] >= 0], key=lambda r: r["vertex"])])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
    cmap = plt.get_cmap("twilight"); th = np.array([r["theta"] for r in rows]); col = lambda t: cmap(((t - th.min()) / (2 * np.pi)) % 1.0)  # noqa: E731
    fig, axes = plt.subplots(1, 5, figsize=(14.5, 3.0), gridspec_kw={"width_ratios": [1.0, 1.2, 1.2, 0.9, 0.9]})
    ax = axes[0]; tt = np.linspace(0, 2 * np.pi, 300); cen = np.array(d["centre"]); scale = np.ptp(tri, axis=0); r0 = d["radius_normalised"]
    ax.plot(cen[0] + r0 * scale[0] * np.cos(tt), cen[1] + r0 * scale[1] * np.sin(tt), color="0.8", lw=0.8, ls="--")
    ax.plot(*np.vstack([tri, tri[:1]]).T, "k-", lw=0.8)
    for r in rows:
        live = "pc1" in r
        ax.plot(r["a"], r["c"], "o", color=col(r["theta"]), mfc=col(r["theta"]) if live else "none", mec="k" if r["vertex"] >= 0 else col(r["theta"]), ms=8 if r["vertex"] >= 0 else 5.5, mew=1.2 if r["vertex"] >= 0 else 0.8)
    ax.set_xlabel("$a$"); ax.set_ylabel("$c$"); ax.set_title("(a) points on the ellipse through the triangle", fontsize=8.5)
    ax.plot([], [], "o", color="0.5", mec="k", ms=7, mew=1.2, label="vertex of the triangle")
    if any("pc1" not in r for r in rows):
        ax.plot([], [], "o", color="0.5", mfc="none", ms=5, label="record leaves (no model)")
    ax.legend(loc="upper right", **LEG)
    ax = axes[1]; live = [r for r in sorted(rows, key=lambda r: r["k"])]
    seg = []
    for r in live + live[:1]:                         # the closed loop in angle order, broken where a point has no model
        if "pc1" in r:
            seg.append((r["pc1"], r["pc2"]))
        elif seg:
            ax.plot(*np.array(seg).T, "-", color="0.75", lw=0.8); seg = []
    if len(seg) > 1:
        ax.plot(*np.array(seg).T, "-", color="0.75", lw=0.8)
    for r in live:
        if "pc1" in r:
            ax.plot(r["pc1"], r["pc2"], "o", color=col(r["theta"]), mec="k" if r["vertex"] >= 0 else col(r["theta"]), ms=8 if r["vertex"] >= 0 else 5.5, mew=1.2 if r["vertex"] >= 0 else 0.8)
            ax.annotate(f"{r['k']}", (r["pc1"], r["pc2"]), xytext=(3, 3), textcoords="offset points", fontsize=6, color="0.35")
    ax.set_xlabel(f"PC1 of M ({100 * var[0]:.1f} %)"); ax.set_ylabel(f"PC2 of M ({100 * var[1]:.2f} %)"); ax.set_title(r"(b) $M = W_{\rm out}\tilde W_{\rm in}$ of the " + f"{sum(1 for r in rows if 'pc1' in r)} machines", fontsize=8.5)
    cr = pca["entry_correlations"]
    ax = axes[2]; seg = []
    for r in live + live[:1]:
        if "M" in r:
            seg.append((r["M"][4], r["M"][8]))
        elif seg:
            ax.plot(*np.array(seg).T, "-", color="0.75", lw=0.8); seg = []
    if len(seg) > 1:
        ax.plot(*np.array(seg).T, "-", color="0.75", lw=0.8)
    for r in live:
        if "M" in r:
            ax.plot(r["M"][4], r["M"][8], "o", color=col(r["theta"]), mec="k" if r["vertex"] >= 0 else col(r["theta"]), ms=8 if r["vertex"] >= 0 else 5.5, mew=1.2 if r["vertex"] >= 0 else 0.8)
    ax.set_xlabel("$M_{22}$"); ax.set_ylabel("$M_{33}$"); ax.set_title("(c) the entries $a$ and $c$ enter through", fontsize=8.5)
    for ax, x, j, xl, yl, ttl in ((axes[3], "a", 4, "$a$", "$M_{22}$", f"(d) r = {cr['M22']['a']:+.3f}"), (axes[4], "c", 8, "$c$", "$M_{33}$", f"(e) r = {cr['M33']['c']:+.3f}")):
        for r in live:
            if "M" in r:
                ax.plot(r[x], r["M"][j], "o", color=col(r["theta"]), mec="k" if r["vertex"] >= 0 else col(r["theta"]), ms=7 if r["vertex"] >= 0 else 5, mew=1.0 if r["vertex"] >= 0 else 0.6)
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(ttl, fontsize=8.5)
    fig.tight_layout(); out = figure_dir(args.experiment) / "M_pca.png"; fig.savefig(out, dpi=200); plt.close(fig); print("saved", out, "| explained variance", np.round(var[:4], 4).tolist())
    return 0


if __name__ == "__main__":
    sys.exit(main())
