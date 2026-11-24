"""The partial-observation figure of the paper (Lorenz, x observed, two training points mixed along rho(s)), from the committed metrics
of a ``pair`` run. Four panels:
    (a) the bifurcation diagram along rho(s): |x| maxima on the rank-1 attractor (colour = label; a coexisting rank-2 attractor
        lighter), the target's (grey: the attractor's maxima, or |x| of C+- below 24.06), the RC's C+ and C- (filled = stable, hollow = unstable),
        the two training points (black lines), the target's end of chaos 24.06 and Hopf 24.74 (dashed), the RC's end of chaos and Hopf (dotted)
    (b) the first three Lyapunov exponents of the rank-1 attractor (colour and marker = exponent; rank 2 lighter) and the target's three (grey lines); symlog axis
    (c) the eigenvalues of the closed loop A + W_in W_out(s) along rho(s): the N - 3 that training leaves where the preshaped A has
        them (grey, spectrum.csv) and the three it moves at every grid point (colour = rho(s)), with the unit circle
    (d) the root locus: the three moving eigenvalues of A + W_in W_out(s) along rho(s) (colour = rho(s)), the training points marked
    and, under (b), two bands of the rank-1 label at every grid point, the target's above the RC's (a fixed point by its name: C+-,
    the origin, other), so that the diverged, saturated and unresolved points are seen too
    (no panel of M = W_out W~_in: the author, 2026-11-05)
    python scripts/plot_partial_line.py [--experiment lorenz_partial_observe/pair] [--width 7.0 --height 7.6]
        -> figures/<experiment>/partial_line.png and .pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import LE_STYLE, LEG, OUTPUTS, band_legend, colour, figure_dir, label_band, read_csv, read_json  # noqa: E402

ZOOM = ((0.6, 1.5), (-0.45, 0.45))  # the window of the root locus (d)
RHO_ATTR, RHO_HOPF = 24.06, 24.7368


def c_pm_rows(fps, rho):
    """The RC's fixed points standing for C+ and C- at rho (the nearest to the target's x among those within 15 %): [(x, stable)]."""
    c = np.sqrt(8.0 / 3.0 * (rho - 1.0)) if rho > 1.0 else 0.0
    out = []
    for eq, e in (("C+", c), ("C-", -c)):
        cand = [(f["x"], f["stable"]) for f in fps if f["rho"] == rho and f["eq"] == eq]
        if cand:
            out.append(min(cand, key=lambda v: abs(v[0] - e)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="lorenz_partial_observe/pair")
    ap.add_argument("--width", type=float, default=7.0)
    ap.add_argument("--height", type=float, default=7.6)
    args = ap.parse_args()
    m = OUTPUTS / args.experiment / "metrics"
    ev = read_json(m / "events.json")
    rA, rB = ev["train_points"]
    pts = read_csv(m / "points.csv")
    atts = read_csv(m / "attractors.csv")
    fps = read_csv(m / "fixed_points.csv")
    locus = read_csv(m / "root_locus.csv")
    maxima = read_csv(m / "maxima.csv")
    truth = read_csv(m / "truth.csv")
    spec = read_csv(m / "spectrum.csv")
    grid = np.array(sorted({p["rho"] for p in pts}))
    MA, MB = np.array(ev["M_A"]), np.array(ev["M_B"])
    hopf = [min(ev[k], key=lambda v: abs(v - RHO_HOPF)) for k in ("hopf_C+", "hopf_C-") if ev[k]]
    rc_end = ev["end_of_chaos"]
    hopf_txt = (
        f"{np.mean(hopf):.2f}" if hopf and np.ptp(hopf) < 0.01 else "/".join(f"{v:.2f}" for v in hopf)
    )  # one value when C+ and C- agree to the grid's resolution
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5}
    )
    fig = plt.figure(figsize=(args.width, args.height + 0.55))
    outer = fig.add_gridspec(2, 1, height_ratios=[3.45, 1.9], hspace=0.33)
    top = outer[0].subgridspec(3, 1, height_ratios=[1.6, 1.25, 0.34], hspace=0.08)
    bottom = outer[1].subgridspec(1, 2, wspace=0.32)
    axa = fig.add_subplot(top[0])
    axb = fig.add_subplot(top[1], sharex=axa)
    axl = fig.add_subplot(top[2], sharex=axa)
    axd = fig.add_subplot(bottom[0])
    axe = fig.add_subplot(bottom[1])
    # (a) the bifurcation diagram
    for q in maxima:
        v = np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0)
        rho = q["rho"]
        if not v.size or q["source"] not in ("truth", "rank1", "rank2"):
            continue
        if q["source"] == "truth":
            axa.scatter(
                np.full(v.size, rho), v, s=1.0 if v.size > 1 else 14, color="0.72", linewidths=0, rasterized=True
            )
        elif q["source"] == "rank1":
            axa.scatter(np.full(v.size, rho), v, s=1.6, color=colour(q["label"]), linewidths=0, rasterized=True)
        elif q["source"] == "rank2":
            axa.scatter(
                np.full(v.size, rho) + 0.08,
                v,
                s=1.2,
                color=colour(q["label"]),
                alpha=0.35,
                linewidths=0,
                rasterized=True,
            )
    for rho in grid:
        for x, st in c_pm_rows(fps, rho):
            axa.plot(rho, abs(x), "o", color="k", mfc="k" if st else "none", ms=2.6, mew=0.7)
    for ax in (axa, axb):
        for v in (rA, rB):
            ax.axvline(v, color="k", lw=0.8)
        for v in (RHO_ATTR, RHO_HOPF):
            ax.axvline(v, color="0.45", lw=0.6, ls="--")
    order = ("chaotic", "fixed point", "unresolved")  # these first, the other labels after them by name
    for lab in sorted(
        {a["label"] for a in atts if int(a["rank"]) == 1},
        key=lambda v: (order.index(v) if v in order else len(order), v),
    ):
        axa.plot([], [], "s", color=colour(lab), ms=4, label=f"RC: {lab}")
    if any(int(a["rank"]) > 1 for a in atts):
        axa.plot([], [], "s", color="0.5", alpha=0.35, ms=4, label="RC: coexisting attractor")
    axa.scatter([], [], s=8, color="0.72", label="truth")
    axa.plot([], [], "ko", mfc="k", ms=2.6, label="RC's $C_\\pm$ (stable)")
    axa.plot([], [], "ko", mfc="none", ms=2.6, mew=0.7, label="RC's $C_\\pm$ (unstable)")
    axa.plot([], [], color="0.45", lw=0.6, ls="--", label=f"truth: end of chaos {RHO_ATTR:.2f}, Hopf {RHO_HOPF:.2f}")
    for v in ([rc_end] if rc_end is not None else []) + hopf:
        axa.axvline(v, color="#1f4e9c", lw=0.6, ls=":")
    axa.plot(
        [],
        [],
        color="#1f4e9c",
        lw=0.6,
        ls=":",
        label=f"RC: end of chaos {'none' if rc_end is None else format(rc_end, 'g')}, Hopf {hopf_txt}",
    )
    axa.legend(ncol=2, loc="upper left", bbox_to_anchor=(0.04, 1.0), **LEG)
    axa.set_ylabel(r"$|x|$ maxima")
    axa.set_ylim(0, 42)
    axa.text(0.005, 0.97, "(a)", transform=axa.transAxes, va="top", fontsize=9)
    for v, lab in ((rA, r"$\rho_A$"), (rB, r"$\rho_B$")):
        axa.text(v, 42.5, lab, ha="center", va="bottom", fontsize=8)
    # (b) the Lyapunov exponents
    for j, (c, mk, ls) in enumerate(LE_STYLE):
        tl = [
            (t["rho"], t[f"le{j + 1}"]) for t in truth if t[f"le{j + 1}"] is not None and np.isfinite(t[f"le{j + 1}"])
        ]
        axb.plot([v[0] for v in tl], [v[1] for v in tl], ls, color="0.55", lw=1.0, label=f"truth $\\lambda_{j + 1}$")
        for a in atts:
            v = a[f"le{j + 1}"]
            if v is not None and np.isfinite(v):
                r1 = int(a["rank"]) == 1
                axb.plot(
                    a["rho"] + (0.0 if r1 else 0.08),
                    v,
                    mk,
                    color=c,
                    ms=2.2 if r1 else 1.8,
                    mew=0.4,
                    mfc=c,
                    alpha=0.9 if r1 else 0.35,
                )
        axb.plot([], [], mk, color=c, ms=3.5, label=f"RC $\\lambda_{j + 1}$")
    axb.set_yscale("symlog", linthresh=1.0, linscale=1.2)
    axb.set_ylim(-40, 2.5)
    axb.set_yticks([-30, -10, -3, -1, 0, 1, 2])
    axb.set_ylabel("Lyapunov exponents")
    axb.legend(ncol=3, loc="upper right", bbox_to_anchor=(1.0, 0.40), **LEG)
    axb.text(0.005, 0.97, "(b)", transform=axb.transAxes, va="top", fontsize=9)
    axa.set_xlim(grid.min() - 0.3, grid.max() + 0.3)
    plt.setp(axa.get_xticklabels(), visible=False)
    plt.setp(axb.get_xticklabels(), visible=False)
    # the bands: the rank-1 label of the truth (above) and of the RC (below) at every grid point
    tkind = {
        "attractor": "chaotic",
        "transient": "fixed point",
    }  # the target's orbit from (1, 1, 1) stays on the attractor, or lands on C+-
    keys = label_band(
        axl,
        1.0,
        [t["rho"] for t in truth],
        [tkind.get(t["kind"], t["kind"]) for t in truth],
        ["mirror pair" if t["rho"] > 1.0 else "origin" for t in truth],
    )
    name = {"C+": "mirror pair", "C-": "mirror pair", "origin": "origin"}
    top1 = {a["rho"]: a for a in atts if int(a["rank"]) == 1}
    keys |= label_band(
        axl,
        0.0,
        [p["rho"] for p in pts],
        [p["label"] for p in pts],
        [name.get((top1.get(p["rho"]) or {}).get("fixed_point_class"), "other") for p in pts],
    )
    for v in (rA, rB):
        axl.axvline(v, color="k", lw=0.8)
    axl.set_yticks([0.0, 1.0])
    axl.set_yticklabels(["RC", "truth"], fontsize=7)
    axl.tick_params(axis="y", length=0)
    axl.set_ylim(-0.5, 1.5)
    axl.set_xlabel(r"$\rho(s) = \rho_A + s\,(\rho_B - \rho_A)$")
    band_legend(axl, keys, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -1.15), fontsize=6.5, **LEG)
    # (c) the eigenvalues of the closed loop along the line: the N - 3 not moved (grey) and the three moved at every grid point (colour = rho(s))
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(grid.min(), grid.max())
    th = np.linspace(0, 2 * np.pi, 400)
    axd.plot(np.cos(th), np.sin(th), color="0.75", lw=0.6, label="unit circle")
    fixed = [e for e in spec if not e["moved_by_training"]]
    axd.plot(
        [e["re"] for e in fixed],
        [e["im"] for e in fixed],
        ".",
        color="0.45",
        ms=2.5,
        label=f"{len(fixed)} not moved by training",
    )
    axd.scatter(
        [e["re"] for e in locus],
        [e["im"] for e in locus],
        c=[cmap(norm(e["rho"])) for e in locus],
        s=4,
        linewidths=0,
        label="the 3 moved by training",
    )
    axd.set_xlim(-1.15, 1.6)
    axd.set_ylim(-1.15, 1.15)
    axd.set_aspect("equal")
    axd.set_xlabel("Re")
    axd.set_ylabel("Im")
    axd.legend(loc="lower left", **LEG)
    axd.text(0.02, 0.97, "(c)", transform=axd.transAxes, va="top", fontsize=9)
    # (d) the root locus
    axe.plot(np.cos(th), np.sin(th), color="0.75", lw=0.6)
    for e in locus:
        axe.plot(e["re"], e["im"], ".", color=cmap(norm(e["rho"])), ms=3)
    for v, mk, lab in ((rA, "s", r"$\rho_A$"), (rB, "D", r"$\rho_B$")):
        near = grid[int(np.argmin(np.abs(grid - v)))]
        e = [q for q in locus if q["rho"] == near]
        axe.plot([q["re"] for q in e], [q["im"] for q in e], mk, color="k", mfc="none", ms=6, mew=0.8, label=lab)
    axe.set_xlim(*ZOOM[0])
    axe.set_ylim(*ZOOM[1])
    axe.set_aspect("equal")
    axe.set_xlabel("Re")
    axe.set_ylabel("Im")
    axe.legend(loc="lower left", **LEG)
    axe.text(0.02, 0.97, "(d)", transform=axe.transAxes, va="top", fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axe, fraction=0.046, pad=0.04)
    cb.set_label(r"$\rho(s)$", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    out = figure_dir(args.experiment)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"partial_line.{ext}", dpi={"png": 300, "pdf": None}[ext], bbox_inches="tight")
    plt.close(fig)
    print(
        "saved",
        out / "partial_line.png",
        "| RC end of chaos",
        rc_end,
        "Hopf",
        hopf_txt,
        "| M_A",
        np.round(MA, 4).tolist(),
        "M_B",
        np.round(MB, 4).tolist(),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
