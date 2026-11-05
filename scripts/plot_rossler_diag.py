"""The diagonal of the triangle in Fig. 2 (from the vertex with the smallest a through the textbook point to c = 12), from the committed
metrics of the ``rossler_plane`` runs on the path: (a) the bifurcation diagram (x maxima on the rank-1 attractor; the target grey, the
RC coloured by its label; shaded where every orbit of the RC diverged; the dash-dot line where the path leaves the triangle) with the
period-doubling cascade, (b) the leading Lyapunov exponent of both, (c, d) the root locus of the mixture along the path: (c) the
eigenvalues of the closed loop A + W_in W_out(a, c) -- the N - 3 that training leaves where A_0 has them (spectrum.csv) and the three it
moves, at every point of the path, colour = c -- with the unit circle; (d) the moved complex pair (upper branch) enlarged. Nothing of
the target is drawn on (c, d).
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
    axa = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[1, 0], sharex=axa); axc = fig.add_subplot(gs[0, 1]); axd = fig.add_subplot(gs[1, 1])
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
    # (c) the eigenvalues of the closed loop A + W_in W_out(a, c) along the path: the N - 3 that training leaves where A_0 has them (grey,
    # from spectrum.csv) and the three it moves at every point of the path, colour = c; (d) the moved complex pair (upper branch) enlarged
    cmap = plt.get_cmap("viridis"); cs = np.array([r["c"] for r in T["mixture"]]); norm = plt.Normalize(cs.min(), cs.max())
    spec = OUTPUTS / args.mixture / "metrics" / "spectrum.csv"
    fixed = np.array([complex(r["re"], r["im"]) for r in read_csv(spec) if not r["moved_by_training"]]) if spec.exists() else np.zeros(0, complex)
    mov = [(float(r["c"]), parse_complex(r.get("moving_eigs"))) for r in T["mixture"]]
    allc = np.concatenate([np.full(e.size, c) for c, e in mov]); alle = np.concatenate([e for _, e in mov])
    th = np.linspace(0.0, 2.0 * np.pi, 720)
    for ax in (axc, axd):
        ax.plot(np.cos(th), np.sin(th), color="0.6", lw=0.6, label="unit circle")
    if fixed.size:
        axc.scatter(fixed.real, fixed.imag, s=2.5, color="0.4", linewidths=0, label=f"{fixed.size} not moved by training")
    else:
        print("no spectrum.csv in the mixture run: only the moved eigenvalues are drawn on (c)")
    axc.scatter(alle.real, alle.imag, c=cmap(norm(allc)), s=3, linewidths=0, label="the 3 moved by training")
    axc.set_aspect("equal"); axc.set_xlim(-1.12, 1.12); axc.set_ylim(-1.12, 1.12)
    axc.set_xlabel("Re", labelpad=1); axc.set_ylabel("Im"); axc.set_title("(c) eigenvalues of $A + W_{\\rm in} W_{\\rm out}$", fontsize=8.5, loc="left"); axc.legend(loc="lower left", **LEG)
    axc.tick_params(labelsize=6)
    up = alle[alle.imag > 1e-9]; upc = allc[alle.imag > 1e-9]
    axd.scatter(up.real, up.imag, c=cmap(norm(upc)), s=4, linewidths=0)
    pad = 0.0015; axd.set_xlim(min(float(up.real.min()), 1.0) - pad, float(up.real.max()) + pad); axd.set_ylim(float(up.imag.min()) - pad, float(up.imag.max()) + pad)
    axd.set_xlabel("Re", labelpad=1); axd.set_ylabel("Im"); axd.set_title("(d) the moved complex pair", fontsize=8.5, loc="left"); axd.tick_params(labelsize=6); axd.legend(loc="lower left", **LEG)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([]); cb = fig.colorbar(sm, ax=axd, fraction=0.05, pad=0.03); cb.set_label("$c$", fontsize=7.5)
    out = figure_dir(args.out)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"diagonal.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig); print("saved", out / "diagonal.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
