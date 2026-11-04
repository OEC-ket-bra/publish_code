"""The partial-observation figure of the paper (Lorenz, x observed, two samples mixed along rho(s)), from the committed metrics
of a ``pair`` run. Five panels:
    (a) the bifurcation diagram along rho(s): |x| maxima on the rank-1 attractor (colour = label; a coexisting rank-2 attractor
        lighter), the target's (grey: the attractor's maxima, or |x| of C+- below 24.06), the RC's C+ and C- (filled = stable, hollow = unstable),
        the two samples (black lines), the target's end of chaos 24.06 and Hopf 24.74 (dashed), the RC's end of chaos and Hopf (dotted)
    (b) the first three Lyapunov exponents of the rank-1 attractor (colour and marker = exponent; rank 2 lighter) and the target's three (grey lines); symlog axis
    (c) the readout in the invariant subspace, M(s) = W_out(s) W~_in = (1 - s) M_A + s M_B (three straight lines along rho(s))
    (d) the spectrum of the preshaped A and the three eigenvalues the input subspace W~_in is built on, with the unit circle
    (e) the root locus: the three moving eigenvalues of A + W_in W_out(s) along rho(s) (colour = rho(s)), the samples marked
    python scripts/plot_partial_line.py [--experiment lorenz_partial_observe/pair] [--width 7.0 --height 8.4]
        -> figures/<experiment>/partial_line.png and .pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import LE_STYLE, LEG, OUTPUTS, colour, figure_dir, read_csv, read_json  # noqa: E402

ZOOM = ((0.6, 1.5), (-0.45, 0.45))   # the window of the root locus (e)
TRANSIENT = "#f1948a"                 # the RC's transient chaos (a long transient that lands on another attractor; not an attractor)
RHO_ATTR, RHO_HOPF = 24.06, 24.7368


def c_pm_rows(fps, rho):
    """The RC's fixed points standing for C+ and C- at rho (the nearest to the target's x among those within 15 %): [(x, stable)]."""
    c = np.sqrt(8.0 / 3.0 * (rho - 1.0)) if rho > 1.0 else 0.0; out = []
    for eq, e in (("C+", c), ("C-", -c)):
        cand = [(f["x"], f["stable"]) for f in fps if f["rho"] == rho and f["eq"] == eq]
        if cand:
            out.append(min(cand, key=lambda v: abs(v[0] - e)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--experiment", default="lorenz_partial_observe/pair"); ap.add_argument("--width", type=float, default=7.0); ap.add_argument("--height", type=float, default=8.4); args = ap.parse_args()
    m = OUTPUTS / args.experiment / "metrics"; ev = read_json(m / "events.json"); rA, rB = ev["pair"]
    pts = read_csv(m / "points.csv"); atts = read_csv(m / "attractors.csv"); fps = read_csv(m / "fixed_points.csv"); locus = read_csv(m / "root_locus.csv"); maxima = read_csv(m / "maxima.csv"); truth = read_csv(m / "truth.csv"); spec = read_csv(m / "spectrum.csv")
    grid = np.array(sorted({p["rho"] for p in pts})); ss = (grid - rA) / (rB - rA); MA, MB = np.array(ev["M_A"]), np.array(ev["M_B"]); M_s = np.array([(1.0 - s) * MA + s * MB for s in ss])
    hopf = [min(ev[k], key=lambda v: abs(v - RHO_HOPF)) for k in ("hopf_C+", "hopf_C-") if ev[k]]; rc_end = ev["end_of_chaos"]
    hopf_txt = f"{np.mean(hopf):.2f}" if hopf and np.ptp(hopf) < 0.01 else "/".join(f"{v:.2f}" for v in hopf)   # one value when C+ and C- agree to the grid's resolution
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    fig = plt.figure(figsize=(args.width, args.height)); outer = fig.add_gridspec(2, 1, height_ratios=[3.5, 1.9], hspace=0.22)
    top = outer[0].subgridspec(3, 1, height_ratios=[1.6, 1.25, 0.7], hspace=0.08); bottom = outer[1].subgridspec(1, 2, wspace=0.32)
    axa = fig.add_subplot(top[0]); axb = fig.add_subplot(top[1], sharex=axa); axc = fig.add_subplot(top[2], sharex=axa); axd = fig.add_subplot(bottom[0]); axe = fig.add_subplot(bottom[1])
    # (a) the bifurcation diagram
    for q in maxima:
        v = np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0); rho = q["rho"]
        if not v.size:
            continue
        if q["source"] == "truth":
            axa.scatter(np.full(v.size, rho), v, s=1.0 if v.size > 1 else 14, color="0.72", linewidths=0, rasterized=True)
        elif q["source"] == "rank1":
            axa.scatter(np.full(v.size, rho), v, s=1.6, color=colour(q["label"]), linewidths=0, rasterized=True)
        elif q["source"] == "transient":
            axa.scatter(np.full(v.size, rho) - 0.08, v, s=1.0, color=TRANSIENT, alpha=0.6, linewidths=0, rasterized=True)
        else:
            axa.scatter(np.full(v.size, rho) + 0.08, v, s=1.2, color=colour(q["label"]), alpha=0.35, linewidths=0, rasterized=True)
    for rho in grid:
        for x, st in c_pm_rows(fps, rho):
            axa.plot(rho, abs(x), "o", color="k", mfc="k" if st else "none", ms=2.6, mew=0.7)
    for ax in (axa, axb, axc):
        for v in (rA, rB):
            ax.axvline(v, color="k", lw=0.8)
        for v in (RHO_ATTR, RHO_HOPF):
            ax.axvline(v, color="0.45", lw=0.6, ls="--")
    order = ("chaotic", "fixed point", "unresolved")
    for lab in sorted({a["label"] for a in atts if int(a["rank"]) == 1}, key=lambda v: order.index(v) if v in order else 9):
        axa.plot([], [], "s", color=colour(lab), ms=4, label=f"RC: {lab}")
    if any(int(a["rank"]) > 1 for a in atts):
        axa.plot([], [], "s", color="0.5", alpha=0.35, ms=4, label="RC: coexisting attractor")
    if any(q["source"] == "transient" for q in maxima):
        axa.plot([], [], "s", color=TRANSIENT, alpha=0.6, ms=4, label="RC: transient chaos")
    axa.scatter([], [], s=8, color="0.72", label="truth"); axa.plot([], [], "ko", mfc="k", ms=2.6, label="RC's $C_\\pm$ (stable)"); axa.plot([], [], "ko", mfc="none", ms=2.6, mew=0.7, label="RC's $C_\\pm$ (unstable)")
    axa.plot([], [], color="0.45", lw=0.6, ls="--", label=f"truth: end of chaos {RHO_ATTR:.2f}, Hopf {RHO_HOPF:.2f}")
    for v in ([rc_end] if rc_end is not None else []) + hopf:
        axa.axvline(v, color="#1f4e9c", lw=0.6, ls=":")
    axa.plot([], [], color="#1f4e9c", lw=0.6, ls=":", label=f"RC: end of chaos {'none' if rc_end is None else format(rc_end, 'g')}, Hopf {hopf_txt}")
    axa.legend(ncol=2, loc="upper left", bbox_to_anchor=(0.04, 1.0), **LEG); axa.set_ylabel(r"$|x|$ maxima"); axa.set_ylim(0, 42); axa.text(0.005, 0.97, "(a)", transform=axa.transAxes, va="top", fontsize=9)
    for v, lab in ((rA, r"$\rho_A$"), (rB, r"$\rho_B$")):
        axa.text(v, 42.5, lab, ha="center", va="bottom", fontsize=8)
    # (b) the Lyapunov exponents
    for j, (c, mk, ls) in enumerate(LE_STYLE):
        tl = [(t["rho"], t[f"le{j + 1}"]) for t in truth if t[f"le{j + 1}"] is not None and np.isfinite(t[f"le{j + 1}"])]
        axb.plot([v[0] for v in tl], [v[1] for v in tl], ls, color="0.55", lw=1.0, label=f"truth $\\lambda_{j + 1}$")
        for a in atts:
            v = a[f"le{j + 1}"]
            if v is not None and np.isfinite(v):
                r1 = int(a["rank"]) == 1; axb.plot(a["rho"] + (0.0 if r1 else 0.08), v, mk, color=c, ms=2.2 if r1 else 1.8, mew=0.4, mfc=c, alpha=0.9 if r1 else 0.35)
        axb.plot([], [], mk, color=c, ms=3.5, label=f"RC $\\lambda_{j + 1}$")
    axb.set_yscale("symlog", linthresh=1.0, linscale=1.2); axb.set_ylim(-40, 2.5); axb.set_yticks([-30, -10, -3, -1, 0, 1, 2])
    axb.set_ylabel("Lyapunov exponents"); axb.legend(ncol=3, loc="upper right", bbox_to_anchor=(1.0, 0.40), **LEG); axb.text(0.005, 0.97, "(b)", transform=axb.transAxes, va="top", fontsize=9)
    # (c) the readout in the invariant subspace along the line
    for j, ls in enumerate(("-", "--", ":")):
        axc.plot(grid, M_s[:, j], ls, color="k", lw=1.0, label=f"$M_{j + 1}$")
    axc.set_ylabel(r"$M = W_{\rm out}\,\tilde{W}_{\rm in}$"); axc.legend(ncol=3, loc="center left", bbox_to_anchor=(0.0, 0.42), **LEG)
    axc.text(0.005, 0.95, "(c)", transform=axc.transAxes, va="top", fontsize=9); axc.set_xlabel(r"$\rho(s) = \rho_A + s\,(\rho_B - \rho_A)$"); axa.set_xlim(grid.min() - 0.3, grid.max() + 0.3)
    for ax in (axa, axb):
        plt.setp(ax.get_xticklabels(), visible=False)
    # (d) the spectrum of A
    th = np.linspace(0, 2 * np.pi, 400); axd.plot(np.cos(th), np.sin(th), color="0.75", lw=0.6)
    axd.plot([e["re"] for e in spec], [e["im"] for e in spec], ".", color="0.55", ms=2.5, label="eigenvalues of $A$")
    moved = [e for e in spec if e["moved_by_training"]]; axd.plot([e["re"] for e in moved], [e["im"] for e in moved], "o", color="k", ms=4, label="eigenvalues used for input subspace $\\tilde{W}_{\\rm in}$")
    axd.set_xlim(-1.15, 1.6); axd.set_ylim(-1.15, 1.15); axd.set_aspect("equal"); axd.set_xlabel("Re"); axd.set_ylabel("Im"); axd.legend(loc="lower left", **LEG)
    axd.text(0.02, 0.97, "(d)", transform=axd.transAxes, va="top", fontsize=9)
    # (e) the root locus
    cmap = plt.get_cmap("viridis"); norm = plt.Normalize(grid.min(), grid.max()); axe.plot(np.cos(th), np.sin(th), color="0.75", lw=0.6)
    for e in locus:
        axe.plot(e["re"], e["im"], ".", color=cmap(norm(e["rho"])), ms=3)
    for v, mk, lab in ((rA, "s", r"$\rho_A$"), (rB, "D", r"$\rho_B$")):
        near = grid[int(np.argmin(np.abs(grid - v)))]; e = [q for q in locus if q["rho"] == near]
        axe.plot([q["re"] for q in e], [q["im"] for q in e], mk, color="k", mfc="none", ms=6, mew=0.8, label=lab)
    axe.set_xlim(*ZOOM[0]); axe.set_ylim(*ZOOM[1]); axe.set_aspect("equal"); axe.set_xlabel("Re"); axe.set_ylabel("Im"); axe.legend(loc="lower left", **LEG)
    axe.text(0.02, 0.97, "(e)", transform=axe.transAxes, va="top", fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([]); cb = fig.colorbar(sm, ax=axe, fraction=0.046, pad=0.04); cb.set_label(r"$\rho(s)$", fontsize=7.5); cb.ax.tick_params(labelsize=7)
    out = figure_dir(args.experiment)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"partial_line.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig); print("saved", out / "partial_line.png", "| RC end of chaos", rc_end, "Hopf", hopf_txt, "| M_A", np.round(MA, 4).tolist(), "M_B", np.round(MB, 4).tolist())
    return 0


if __name__ == "__main__":
    sys.exit(main())
