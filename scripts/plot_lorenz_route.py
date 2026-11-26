"""The Lorenz route from the committed metrics of the ``lorenz_full`` runs (Fig. 1) or of the ``lorenz_partial`` runs (Fig. 3: the
loop reads out x alone, the ordinate of the bifurcation diagram is then the maxima of |x| and a fixed point is drawn at its |x|), one
figure per method:
the line (the models of two record sets mixed along rho(s), the target laid under it) -> fig1_line, and the gain (the model of one record
set at feedback gain eps) -> fig1_gain. Four panels each:
    (a) the bifurcation diagram: z maxima of the rank-1 attractor (colour = label), the target's (grey:
        the attractor's maxima, or z of its stable C+- below the chaos), the RC's C+ and C- at their z (filled = stable, hollow = unstable;
        a stable fixed point that is neither of them nor the origin, hollow diamond),
        the training points (black lines), the target's homoclinic explosion, chaotic attractor and Hopf (dashed), the RC's (dotted; its
        homoclinic explosion shaded between the grid points where the origin's unstable branch changes side -- Fig. 1 only: the
        figures of Fig. 3 do not show the separatrix method's reading, plot_style.SHOWS_SEPARATRIX)
    (b) the three Lyapunov exponents of the rank-1 attractor: the RC's (colour and marker = exponent) and the target's (grey lines); symlog
    (c) the eigenvalues of the closed loop A + W_in W_out along the sweep: the N - 3 that training leaves where A_0 has them (grey,
        spectrum.csv) and the three it moves at every point (colour = the sweep variable), with the unit circle. For the control with
        a random input layer, which moves every eigenvalue: grey = the closed loop's eigenvalues inside the disc of A_0 at the
        training points' models, colour = those outside that disc at every point, the disc drawn dashed
    (d) the root locus: the moving eigenvalues enlarged (colour = the sweep variable), the training points marked
The line's figure also carries two bands under (b): the rank-1 label at every grid point, the target's above the RC's (a fixed point
by its name: C+-, the origin, other), so that the diverged, saturated and unresolved points are seen too.
    python scripts/plot_lorenz_route.py [--line lorenz_full_observe/line --gain lorenz_full_observe/gain --truth lorenz_full_observe/truth]
        [--out lorenz_full_observe] [--prefix fig1]  ->  figures/<out>/<prefix>_<run>.png and .pdf (<run> = the run's name: line, gain,
        line_random, ...)
    python scripts/plot_lorenz_route.py --line lorenz_partial_observe/line --gain none --truth lorenz_partial_observe/truth
        --out lorenz_partial_observe --prefix fig3        (Fig. 3)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import (  # noqa: E402
    LE_STYLE,
    LEG,
    OUTPUTS,
    SHOWS_SEPARATRIX,
    band_legend,
    colour,
    figure_dir,
    label_band,
    read_csv,
    read_json,
)

HOPF_BLUE = "#1f4e9c"
ORDINATE = {"z": "$z$", "x": "$|x|$"}  # the ordinate of the bifurcation diagram, by the section of the run
RHO_HOM, RHO_ATTR, RHO_HOPF = 13.926, 24.06, 24.7368


def load(name):
    m = OUTPUTS / name / "metrics"
    if not (m / "points.csv").exists():
        return None
    d = {
        "points": read_csv(m / "points.csv"),
        "maxima": read_csv(m / "maxima.csv"),
        "fps": read_csv(m / "fixed_points.csv"),
        "locus": read_csv(m / "root_locus.csv"),
        "events": read_json(m / "events.json"),
        "snap": read_json(m / "config_snapshot.json"),
    }
    d["spectrum"] = read_csv(m / "spectrum.csv") if (m / "spectrum.csv").exists() else []
    return d


def readout(f):
    return np.atleast_1d(f["readout"]).astype(float) if f["readout"] is not None else np.full(3, np.nan)


def height(r, section):
    """Where a fixed point is drawn in the bifurcation diagram of a run whose section is on ``section``: at its z, or at |x|."""
    r = np.atleast_1d(r).astype(float)
    if section == "z":
        return float(r[2])
    elif section == "x":
        return float(abs(r[0]))
    else:
        raise ValueError(f"unknown section {section!r}")


def c_pm(fps, x):
    """The RC's fixed points standing for C+ and C- at x: of the mirror pair (not saturated), on each side of x = 0 the nearest to the
    origin (not a far, spurious one). [(readout, stable)]."""
    out = []
    for sign in (1.0, -1.0):
        cand = [
            f
            for f in fps
            if f["x"] == x and f["class"] == "mirror pair" and f["saturation"] < 0.5 and sign * readout(f)[0] > 0
        ]
        if cand:
            f = min(cand, key=lambda q: float(np.linalg.norm(readout(q))))
            out.append((readout(f), bool(f["stable"])))
    return out


def other_stable(d, ylim, section):
    """The RC's stable, unsaturated fixed points that are neither the origin nor of the mirror pair (e.g. the members of a pair the
    census does not name C+-, being too asymmetric), within the axis. [(x, z)]."""
    return [
        (f["x"], height(readout(f), section))
        for f in d["fps"]
        if f["stable"]
        and f["saturation"] < 0.5
        and f["class"] not in ("origin", "mirror pair")
        and ylim[0] <= height(readout(f), section) <= ylim[1]
    ]


def events_text(ev, separatrix):
    """The RC's events as one legend entry; the homoclinic explosion (the separatrix method's reading) when ``separatrix``."""
    hop = ev.get("hopf") or []
    hom = (ev.get("homoclinic") or []) if separatrix else []
    parts = []
    if hom:
        parts.append(f"homoclinic {0.5 * (hom[0][0] + hom[0][1]):.2f}")
    parts.append(f"chaos from {'none' if ev.get('chaos_from') is None else format(ev['chaos_from'], 'g')}")
    parts.append(
        "Hopf "
        + ("none" if not hop else (f"{np.mean(hop):.2f}" if np.ptp(hop) < 0.01 else "/".join(f"{v:.2f}" for v in hop)))
    )
    return ", ".join(parts)


def draw(d, truth, method, xlabel, train_points, mark, args):
    import matplotlib.pyplot as plt

    pts = d["points"]
    grid = np.array(sorted({p["x"] for p in pts}))
    ev = d["events"]
    section = d["snap"]["config"]["classifier"]["section"]
    ordinate = ORDINATE[section]
    separatrix = SHOWS_SEPARATRIX[d["snap"]["config"]["kind"]]
    bands = method == "line"  # the line's figure carries the bands of the rank-1 label, the target's above the RC's
    fig = plt.figure(figsize=(args.width, args.height + (0.55 if bands else 0.0)))
    outer = fig.add_gridspec(2, 1, height_ratios=[3.45 if bands else 2.9, 2.0], hspace=0.33 if bands else 0.2)
    top = outer[0].subgridspec(
        3 if bands else 2, 1, height_ratios=[1.6, 1.25, 0.34] if bands else [1.6, 1.25], hspace=0.08
    )
    bottom = outer[1].subgridspec(1, 2, wspace=0.34)
    axa = fig.add_subplot(top[0])
    axb = fig.add_subplot(top[1], sharex=axa)
    axl = fig.add_subplot(top[2], sharex=axa) if bands else None
    axc = fig.add_subplot(bottom[0])
    axd = fig.add_subplot(bottom[1])
    # (a) the bifurcation diagram
    if truth is not None:
        for q in truth["maxima"]:
            v = np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0)
            if v.size and q["source"] == "rank1" and q["label"] != "fixed point":
                axa.scatter(np.full(v.size, q["x"]), v, s=1.0, color="0.72", linewidths=0, rasterized=True)
        for f in truth["fps"]:
            if f["class"] == "mirror pair" and f["stable"]:
                axa.plot(f["x"], height(readout(f), section), ".", color="0.72", ms=2.5)
    labs = []
    for q in d["maxima"]:
        v = np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0)
        if not v.size or q["source"] != "rank1" or q["label"] == "fixed point":
            continue  # the rank-1 attractor's maxima; the RC's fixed points are drawn as their C+- markers
        axa.scatter(np.full(v.size, q["x"]), v, s=1.4, color=colour(q["label"]), linewidths=0, rasterized=True)
        lab = q["label"]
        if lab not in labs:
            labs.append(lab)
    zs = []
    for x in grid:
        for r, st in c_pm(d["fps"], x):
            axa.plot(x, height(r, section), "o", color="k", mfc="k" if st else "none", ms=2.0, mew=0.5)
            zs.append(height(r, section))
    for ax in (axa, axb):
        for v in train_points:
            ax.axvline(v, color="k", lw=0.8)
        if method == "line":
            for v in (RHO_HOM, RHO_ATTR, RHO_HOPF):
                ax.axvline(v, color="0.45", lw=0.6, ls="--")
        for v in ev.get("hopf") or []:
            ax.axvline(v, color=HOPF_BLUE, lw=0.6, ls=":")
        if ev.get("chaos_from") is not None:
            ax.axvline(ev["chaos_from"], color=HOPF_BLUE, lw=0.6, ls=":")
        if separatrix:
            for x0, x1 in ev.get("homoclinic") or []:
                ax.axvspan(x0, x1, color=HOPF_BLUE, alpha=0.18, lw=0)
    order = ("chaotic", "fixed point", "unresolved", "diverged", "saturated")
    shown = []
    for lab in sorted(labs, key=lambda v: order.index(v) if v in order else 1.5):
        name = "period-k" if str(lab).startswith("period") else lab  # the periods share one colour, so one entry
        if lab not in ("diverged", "saturated") and name not in shown:
            axa.plot([], [], "s", color=colour(lab), ms=4, label=f"RC: {name}")
            shown.append(name)
    if truth is not None:
        axa.scatter([], [], s=8, color="0.72", label="target")
    axa.plot([], [], "ko", mfc="k", ms=2.6, label="RC's $C_\\pm$ (stable)")
    axa.plot([], [], "ko", mfc="none", ms=2.6, mew=0.7, label="RC's $C_\\pm$ (unstable)")
    if method == "line":
        axa.plot(
            [],
            [],
            color="0.45",
            lw=0.6,
            ls="--",
            label=f"target: homoclinic {RHO_HOM:.2f}, chaos from {RHO_ATTR:.2f}, Hopf {RHO_HOPF:.2f}",
        )
    axa.plot([], [], color=HOPF_BLUE, lw=0.6, ls=":", label=f"RC: {events_text(ev, separatrix)}")
    axa.set_ylabel(f"{ordinate} maxima")
    axa.text(0.005, 0.97, "(a)", transform=axa.transAxes, va="top", fontsize=9)
    sets = [
        np.atleast_1d(q["values"])
        for dd in (d, truth)
        if dd
        for q in dd["maxima"]
        if q["values"] is not None and np.size(q["values"]) and q["label"] != "fixed point"
    ]
    med = (
        float(np.median([np.median(v) for v in sets])) if sets else 1.0
    )  # a set whose median is far above the others' is a far attractor
    near = [float(np.max(v)) for v in sets if np.median(v) <= 2.5 * med] or [1.0]
    zmax = max(max(near), max([z for z in zs if z < 1.5 * max(near)], default=1.0))
    ytop = 1.45 * zmax
    axa.set_ylim(min(-2.0, min(zs, default=0.0) - 1.0), ytop)
    far = [
        (q["x"], float(np.median(np.atleast_1d(q["values"]))))
        for q in d["maxima"]
        if q["source"] == "rank1"
        and q["values"] is not None
        and np.size(q["values"])
        and float(np.max(np.atleast_1d(q["values"]))) > ytop
    ]
    far += [(x, height(r, section)) for x in grid for r, _ in c_pm(d["fps"], x) if height(r, section) > ytop]
    if far:  # a far attractor or fixed point of the RC: marked at the top edge, not allowed to set the scale
        fx = sorted({x for x, _ in far})
        fz = [z for _, z in far]
        axa.plot(
            fx,
            np.full(len(fx), 0.985 * ytop),
            "^",
            color="k",
            ms=3,
            label=f"RC: attractor above the axis ({ordinate} {min(fz):.0f}-{max(fz):.0f})",
        )
    other = other_stable(d, axa.get_ylim(), section)
    if other:  # stable fixed points that are neither C+- nor the origin (e.g. the members of an asymmetric pair)
        axa.plot(
            [x for x, _ in other],
            [z for _, z in other],
            "D",
            color="0.25",
            mfc="none",
            ms=2.2,
            mew=0.6,
            label="RC: other stable fixed point",
        )
    axa.legend(
        **{
            "line": dict(ncol=2, loc="upper left", bbox_to_anchor=(0.03, 1.0)),
            "gain": dict(ncol=1, loc="upper left", bbox_to_anchor=(0.04, 1.0), labelspacing=0.2),
        }[method],
        **LEG,
    )  # clear of the data
    for v, lab in zip(train_points, mark):
        axa.text(v, 1.0, lab, transform=axa.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
    # (b) the three Lyapunov exponents
    for j, (c, mk, ls) in enumerate(LE_STYLE):
        if truth is not None:
            tl = np.array(  # NaN where the target has no exponent (a fixed point): the line breaks there
                [
                    (p["x"], np.nan if p[f"lambda{j + 1}"] is None else p[f"lambda{j + 1}"])
                    for p in sorted(truth["points"], key=lambda p: p["x"])
                ],
                float,
            )
            if np.isfinite(tl[:, 1]).any():
                axb.plot(tl[:, 0], tl[:, 1], ls, color="0.55", lw=1.0, label=f"target $\\lambda_{j + 1}$")
        ml = np.array(
            [
                (p["x"], p[f"lambda{j + 1}"])
                for p in pts
                if p[f"lambda{j + 1}"] is not None and np.isfinite(p[f"lambda{j + 1}"])
            ]
        )
        if ml.size:
            axb.plot(ml[:, 0], ml[:, 1], mk, color=c, ms=1.8, mew=0.3, label=f"RC $\\lambda_{j + 1}$")
    axb.set_yscale("symlog", linthresh=1.0, linscale=1.2)
    axb.set_ylim(-40, 2.5)
    axb.set_yticks([-30, -10, -3, -1, 0, 1, 2])
    axb.axhline(0.0, color="0.85", lw=0.5, zorder=0)
    axb.set_ylabel("Lyapunov exponents")
    axb.legend(
        **{"line": dict(ncol=3, loc="lower left", bbox_to_anchor=(0.0, 0.3)), "gain": dict(ncol=3, loc="best")}[method],
        **LEG,
    )
    axb.text(0.005, 0.97, "(b)", transform=axb.transAxes, va="top", fontsize=9)
    plt.setp(axa.get_xticklabels(), visible=False)
    if axl is not None:  # the bands: the rank-1 label of the target (above) and of the RC (below) at every grid point
        plt.setp(axb.get_xticklabels(), visible=False)
        keys = set()
        if truth is not None:
            tp = truth["points"]
            keys |= label_band(
                axl, 1.0, [p["x"] for p in tp], [p["label"] for p in tp], [p["fixed_point_class"] for p in tp]
            )
        keys |= label_band(
            axl, 0.0, [p["x"] for p in pts], [p["label"] for p in pts], [p["fixed_point_class"] for p in pts]
        )
        for v in train_points:
            axl.axvline(v, color="k", lw=0.8)
        axl.set_yticks([0.0, 1.0] if truth is not None else [0.0])
        axl.set_yticklabels(["RC", "target"] if truth is not None else ["RC"], fontsize=7)
        axl.tick_params(axis="y", length=0)
        axl.set_ylim(-0.5, 1.5 if truth is not None else 0.5)
        axl.set_xlabel(xlabel)
        band_legend(axl, keys, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -1.15), fontsize=6.5, **LEG)
    else:
        axb.set_xlabel(xlabel)
    axa.set_xlim(grid.min() - 0.01 * np.ptp(grid), grid.max() + 0.01 * np.ptp(grid))
    # (c) the closed loop's spectrum along the sweep; (d) the root locus
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(grid.min(), grid.max())
    rsv = d["snap"].get("reservoir", {})
    rnd = rsv.get("input_layer") == "random"
    sr = float(rsv.get("spectral_radius", 0.0))
    fixed = (
        np.array([complex(r["re"], r["im"]) for r in d["spectrum"] if not r["moved_by_training"]])
        if d["spectrum"]
        else np.zeros(0, complex)
    )
    lx = np.array([q["x"] for q in d["locus"]])
    le = np.array([complex(q["re"], q["im"]) for q in d["locus"]])
    th = np.linspace(0.0, 2.0 * np.pi, 720)
    for ax in (axc, axd):
        ax.plot(np.cos(th), np.sin(th), color="0.6", lw=0.6, label="unit circle")
    if rnd:
        axc.plot(
            sr * np.cos(th), sr * np.sin(th), color="0.3", lw=0.6, ls="--", label=f"disc of $A_0$ ($|\\mu|$ = {sr:g})"
        )
    if fixed.size:
        axc.scatter(
            fixed.real,
            fixed.imag,
            s=2.5,
            color="0.4",
            linewidths=0,
            label="inside the disc ($W_{\\rm cl}$ at the training points)"
            if rnd
            else f"{fixed.size} not moved by training",
        )
    axc.scatter(
        le.real,
        le.imag,
        c=cmap(norm(lx)),
        s=4,
        linewidths=0,
        label="outside the disc" if rnd else "the 3 moved by training",
    )
    R = max(1.12, float(np.max(np.abs(le))) + 0.06)
    axc.set_aspect("equal")
    axc.set_xlim(-R, R)
    axc.set_ylim(-R, R)
    axc.set_xlabel("Re", labelpad=1)
    axc.set_ylabel("Im")
    axc.legend(loc="lower left", **LEG)
    axc.text(0.02, 0.97, "(c)", transform=axc.transAxes, va="top", fontsize=9)
    axd.scatter(le.real, le.imag, c=cmap(norm(lx)), s=4, linewidths=0)
    for v, mk, lab in zip(train_points, ("s", "D"), mark):
        near = grid[int(np.argmin(np.abs(grid - v)))]
        e = le[lx == near]
        axd.plot(e.real, e.imag, mk, color="k", mfc="none", ms=6, mew=0.8, label=lab)
    span = max(np.ptp(le.real), np.ptp(le.imag), 0.05)
    cx, cy = 0.5 * (le.real.min() + le.real.max()), 0.0
    axd.set_xlim(cx - 0.6 * span, cx + 0.6 * span)
    axd.set_ylim(cy - 0.6 * span, cy + 0.6 * span)
    axd.set_aspect("equal")
    axd.set_xlabel("Re", labelpad=1)
    axd.set_ylabel("Im")
    axd.legend(loc="lower left", **LEG)
    axd.text(0.02, 0.97, "(d)", transform=axd.transAxes, va="top", fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axd, fraction=0.046, pad=0.04)
    cb.set_label(xlabel.split(" = ")[0] + ("$" if " = " in xlabel else ""), fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    if rnd:
        axa.set_title(
            f"control: random input layer (W_in dense uniform, column norm {rsv.get('input_scale'):g})",
            fontsize=8.5,
            pad=13,
        )
    return fig


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", default="lorenz_full_observe/line")
    ap.add_argument("--gain", default="lorenz_full_observe/gain")
    ap.add_argument("--truth", default="lorenz_full_observe/truth")
    ap.add_argument("--out", default="lorenz_full_observe")
    ap.add_argument("--prefix", default="fig1", help="the figure's name starts with this (fig3 for the runs of Fig. 3)")
    ap.add_argument("--width", type=float, default=7.0)
    ap.add_argument("--height", type=float, default=7.0)
    args = ap.parse_args()
    line, gain, truth = load(args.line), load(args.gain), load(args.truth)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5}
    )
    out = figure_dir(args.out)
    for name, run, d in (("line", args.line, line), ("gain", args.gain, gain)):
        if d is None:
            continue
        if name == "line":
            rA, rB = (float(v) for v in d["snap"]["config"]["train_points"])
            fig = draw(
                d,
                truth,
                "line",
                r"$\rho(s) = \rho_A + s\,(\rho_B - \rho_A)$",
                (rA, rB),
                (r"$\rho_A$", r"$\rho_B$"),
                args,
            )
        elif name == "gain":
            fig = draw(d, None, "gain", r"feedback gain $\varepsilon$", (1.0,), (r"$\varepsilon = 1$",), args)
        for ext in ("png", "pdf"):
            fig.savefig(
                out / f"{args.prefix}_{Path(run).name}.{ext}", dpi={"png": 300, "pdf": None}[ext], bbox_inches="tight"
            )
        plt.close(fig)
        shown = events_text(d["events"], SHOWS_SEPARATRIX[d["snap"]["config"]["kind"]])
        print("saved", out / f"{args.prefix}_{Path(run).name}.png", "| RC:", shown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
