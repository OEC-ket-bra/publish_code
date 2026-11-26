"""The animated sweep of a run of the Lorenz route (``lorenz_full``, Fig. 1: the line, with the target laid under it, or the gain;
``lorenz_partial``, Fig. 3: the line of a loop that reads out x alone -- its orbits and the target's are then drawn in delay
coordinates (x(t), x(t - tau), x(t - 2 tau)), the maxima are those of |x|), one frame per grid point
(every ``--every``-th), from the committed metrics and the orbit tails in raw/tails.npz:
    top left     the orbits in (x, y, z): the target's (grey; the line only) and the RC's rank-1 attractor (coloured by its label) overlaid,
                 the RC's C+ and C- (filled = stable, hollow = unstable)
    top middle   the first-return map of the z maxima (z_n -> z_{n+1}, the Lorenz map): the target grey, the RC coloured, the diagonal
    top right    the eigenvalues of the closed loop A + W_in W_out at this point: the N - 3 that training leaves where A_0 has them (grey,
                 spectrum.csv) and the three it moves (enlarged; their moduli in the legend), the unit circle; with a random input layer
                 (which moves every eigenvalue) the disc of A_0, the closed loop at the training points inside it (grey) and this point's
                 eigenvalues outside it (enlarged), as in fig1_<run>'s (c)
    middle       the bifurcation diagram along the sweep (z maxima; the target grey, the RC by label, its C+-), the training points, the cursor
    bottom       the three Lyapunov exponents along the sweep (the RC's markers, the target's grey lines; symlog), the cursor
    python scripts/gif_lorenz_route.py [--run lorenz_full_observe/line] [--truth lorenz_full_observe/truth] [--every 2] [--frames "24 30"] [--dpi 80]
        -> figures/<group>/<run>.gif, or one png per value of --frames (figures/<group>/<run>_<value>.png); a seed of the seed study,
        --run lorenz_full_observe/seeds/s01/line, -> figures/lorenz_full_observe/seeds_s01_line.gif
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_lorenz_route import HOPF_BLUE, ORDINATE, RHO_ATTR, RHO_HOM, RHO_HOPF, c_pm, events_text, height, load  # noqa: E402
from plot_style import LE_STYLE, OUTPUTS, SHOWS_SEPARATRIX, colour, figure_dir  # noqa: E402

VIEW = (22.0, -58.0)
TAU = 5  # the delay, in samples, of the delay coordinates a loop that reads out x alone is drawn in


def delay(x):
    """An x series in delay coordinates: the columns x(t), x(t - TAU), x(t - 2 TAU)."""
    x = np.asarray(x, float).ravel()
    return np.column_stack([x[2 * TAU :], x[TAU:-TAU], x[: -2 * TAU]])


def point3(r):
    """A fixed point in the orbit panel: its (x, y, z), or (x, x, x) in delay coordinates."""
    r = np.atleast_1d(r).astype(float)
    return r if r.size == 3 else np.full(3, r[0])


def tails_of(name):
    p = OUTPUTS / name / "raw" / "tails.npz"
    if not p.exists():
        return {}
    z = np.load(p)
    xs = z["x"]
    return {
        round(float(x), 6): np.asarray(z[f"tail_{k:05d}"], float)
        for k, x in enumerate(xs)
        if f"tail_{k:05d}" in z.files
    }


def maxima_of(d):
    out = {}
    for q in d["maxima"]:
        if q["source"] != "rank1":  # the rank-1 attractor's maxima only
            continue
        v = np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0)
        out.setdefault(round(float(q["x"]), 6), {})[q["source"]] = (q["label"], v)
    return out


def limits(tails):
    if not tails:
        return (-25, 25), (-30, 30), (0, 70)
    lo = np.array([t.min(axis=0) for t in tails])
    hi = np.array([t.max(axis=0) for t in tails])
    L = np.percentile(lo, 2, axis=0) - 1.0
    H = np.percentile(hi, 98, axis=0) + 1.0
    return (L[0], H[0]), (L[1], H[1]), (min(0.0, L[2]), H[2])


def draw(run, truth, x, ctx):
    import matplotlib.pyplot as plt

    d = run
    grid = ctx["grid"]
    key = round(float(x), 6)
    method = ctx["method"]
    train_points, marks = ctx["train_points"], ctx["marks"]
    p = next(q for q in d["points"] if round(float(q["x"]), 6) == key)
    lab = p["label"]
    col = colour(lab)
    fig = plt.figure(figsize=(13.5, 10.6))
    gs = fig.add_gridspec(
        3,
        3,
        height_ratios=[1.75, 1.0, 0.8],
        width_ratios=[1.6, 1.0, 1.0],
        hspace=0.3,
        wspace=0.42,
        left=0.05,
        right=0.98,
        top=0.93,
        bottom=0.06,
    )
    ax3 = fig.add_subplot(gs[0, 0], projection="3d")
    axr = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[0, 2])
    axa = fig.add_subplot(gs[1, :])
    axb = fig.add_subplot(gs[2, :], sharex=axa)
    # the orbits in (x, y, z)
    xl, yl, zl = ctx["lims"]
    tt = ctx["truth_tails"].get(key) if truth is not None else None
    tr = ctx["tails"].get(key)
    if tt is not None:
        ax3.plot(tt[:, 0], tt[:, 1], tt[:, 2], lw=0.45, color="0.4", alpha=0.85, label="target")
    if tr is not None and np.all(np.isfinite(tr)):
        if np.ptp(tr, axis=0).max() >= 1e-3:
            ax3.plot(tr[:, 0], tr[:, 1], tr[:, 2], lw=0.55, color=col, alpha=0.9, label=f"RC: {lab}")
        xl = (min(xl[0], tr[:, 0].min() - 1), max(xl[1], tr[:, 0].max() + 1))
        yl = (min(yl[0], tr[:, 1].min() - 1), max(yl[1], tr[:, 1].max() + 1))
        zl = (min(zl[0], tr[:, 2].min() - 1), max(zl[1], tr[:, 2].max() + 1))
        if np.ptp(tr, axis=0).max() < 1e-3:  # the orbit sits on a fixed point: mark it
            ax3.plot(
                [tr[-1, 0]],
                [tr[-1, 1]],
                [tr[-1, 2]],
                "o",
                color=col,
                ms=8,
                label=f"RC: fixed point at ({tr[-1, 0]:.1f}, {tr[-1, 1]:.1f}, {tr[-1, 2]:.1f})",
            )
    else:
        ax3.text2D(0.5, 0.5, f"RC: {lab}", transform=ax3.transAxes, ha="center", fontsize=11, color="0.4")
    for r, st in c_pm(d["fps"], p["x"]):
        q3 = point3(r)
        ax3.plot([q3[0]], [q3[1]], [q3[2]], "o", color="k", mfc="k" if st else "none", mew=1.4, ms=7)
    ax3.plot([], [], "ko", mfc="k", ms=6, label="RC's $C_\\pm$: stable")
    ax3.plot([], [], "ko", mfc="none", mew=1.4, ms=6, label="RC's $C_\\pm$: unstable")
    ax3.set_xlim(*xl)
    ax3.set_ylim(*yl)
    ax3.set_zlim(*zl)
    ax3.view_init(elev=VIEW[0], azim=VIEW[1])
    ax3.set_box_aspect((1.0, 1.0, 1.0), zoom=1.15)
    ax3.set_xlabel(ctx["axes3"][0], labelpad=1)
    ax3.set_ylabel(ctx["axes3"][1], labelpad=1)
    ax3.set_zlabel(ctx["axes3"][2], labelpad=1)
    ax3.tick_params(labelsize=7, pad=0)
    leg = ax3.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    for h in leg.get_lines():
        h.set_linewidth(2.0)  # the orbits are drawn thin; their legend keys need not be
    tl_ = ""
    if truth is not None:
        tp = next((q for q in truth["points"] if round(float(q["x"]), 6) == key), None)
        tl_ = f"target: {tp['label'] if tp else '-'};  "
    ax3.set_title(f"{tl_}RC: {lab}", fontsize=10)
    # the Lorenz map of the z maxima
    allv = []
    for mx, cc, ms, who in (
        (ctx["truth_max"].get(key, {}) if truth is not None else {}, "0.45", 3.0, "target"),
        (ctx["max"].get(key, {}), col, 2.4, "RC"),
    ):
        lv = mx.get("rank1")
        if lv is not None and lv[0] != "fixed point" and lv[1].size > 2:
            v = lv[1]
            axr.plot(v[:-1], v[1:], ".", color=cc, ms=ms, alpha={"target": 0.75, "RC": 0.9}[who], label=who)
            allv.append(v)
    if allv:
        v = np.concatenate(allv)
        lo, hi = v.min() - 1.0, v.max() + 1.0
        axr.plot([lo, hi], [lo, hi], color="0.8", lw=0.6)
        axr.set_xlim(lo, hi)
        axr.set_ylim(lo, hi)
        axr.legend(fontsize=8, loc="lower right")
    else:
        axr.text(
            0.5,
            0.5,
            "no oscillating attractor",
            transform=axr.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            color="0.45",
        )
    axr.set_aspect("equal", adjustable="box")
    axr.set_xlabel(f"{ctx['ordinate']} maxima, $n$")
    axr.set_ylabel(f"{ctx['ordinate']} maxima, $n + 1$")
    axr.set_title(f"the Lorenz map of the {ctx['ordinate']} maxima", fontsize=9.5)
    # the closed loop's spectrum at this point
    me = np.array([complex(q["re"], q["im"]) for q in d["locus"] if round(float(q["x"]), 6) == key])
    fixed = ctx["fixed"]
    th = np.linspace(0, 2 * np.pi, 400)
    axc.plot(np.cos(th), np.sin(th), color="0.78", lw=0.7)
    if ctx["rnd"]:  # a random input layer moves every eigenvalue; drawn as fig1_<run>'s (c)
        axc.plot(
            ctx["sr"] * np.cos(th),
            ctx["sr"] * np.sin(th),
            color="0.3",
            lw=0.6,
            ls="--",
            label=f"disc of $A_0$ ($|\\mu|$ = {ctx['sr']:g})",
        )
    axc.scatter(
        fixed.real,
        fixed.imag,
        s=3,
        color="0.55",
        linewidths=0,
        label="inside the disc ($W_{\\rm cl}$ at the training points)"
        if ctx["rnd"]
        else f"{fixed.size} not moved by training",
    )
    if me.size:
        top = ", ".join(f"{abs(v):.3f}" for v in sorted(me, key=abs, reverse=True)[:3])
        axc.scatter(
            me.real,
            me.imag,
            s=46,
            color="#1f77b4",
            edgecolors="k",
            linewidths=0.6,
            label=f"{me.size} outside the disc: |.| = {top}" + (", ..." if me.size > 3 else "")
            if ctx["rnd"]
            else "the 3 moved: |.| = " + top,
        )
    axc.set_aspect("equal")
    axc.set_xlim(-ctx["R"], ctx["R"])
    axc.set_ylim(-ctx["R"], ctx["R"])
    axc.set_xlabel("Re")
    axc.set_ylabel("Im")
    axc.set_title("eigenvalues of $A + W_{\\rm in} W_{\\rm out}$", fontsize=9.5)
    axc.legend(fontsize=7, loc="lower left")
    # the bifurcation diagram
    if truth is not None:
        for kx, mx in ctx["truth_max"].items():
            lv = mx.get("rank1")
            if lv is not None and lv[0] != "fixed point" and lv[1].size:
                axa.scatter(np.full(lv[1].size, kx), lv[1], s=0.8, color="0.75", linewidths=0, rasterized=True)
        for f in truth["fps"]:
            if f["class"] == "mirror pair" and f["stable"]:
                axa.plot(f["x"], height(f["readout"], ctx["section"]), ".", color="0.75", ms=2.0)
    for kx, mx in ctx["max"].items():
        for src, (lb, v) in mx.items():
            if v.size and lb != "fixed point":
                axa.scatter(np.full(v.size, kx), v, s=1.0, color=colour(lb), linewidths=0, rasterized=True)
    for gx in grid:
        for r, st in c_pm(d["fps"], gx):
            axa.plot(gx, height(r, ctx["section"]), "o", color="k", mfc="k" if st else "none", ms=1.8, mew=0.4)
    for v in train_points:
        axa.axvline(v, color="k", lw=0.9)
    if method == "line":
        for v in (RHO_HOM, RHO_ATTR, RHO_HOPF):
            axa.axvline(v, color="0.5", lw=0.6, ls="--")
    for v in d["events"].get("hopf") or []:
        axa.axvline(v, color=HOPF_BLUE, lw=0.6, ls=":")
    for lb in ("chaotic", "unresolved"):
        axa.plot([], [], "s", color=colour(lb), label=f"RC: {lb}")
    axa.plot([], [], "s", color="#e67e22", label="RC: period-k")
    axa.plot([], [], "ko", mfc="k", ms=3, label="RC's $C_\\pm$ stable")
    axa.plot([], [], "ko", mfc="none", ms=3, label="RC's $C_\\pm$ unstable")
    if truth is not None:
        axa.scatter([], [], s=6, color="0.75", label="target")
        axa.plot(
            [],
            [],
            color="0.5",
            lw=0.6,
            ls="--",
            label=f"target: homoclinic {RHO_HOM:.2f}, chaos from {RHO_ATTR:.2f}, Hopf {RHO_HOPF:.2f}",
        )
    separatrix = SHOWS_SEPARATRIX[d["snap"]["config"]["kind"]]
    axa.plot([], [], color=HOPF_BLUE, lw=0.6, ls=":", label=f"RC: {events_text(d['events'], separatrix)}")
    ytop = ctx["zlim"][1]
    far = sorted(
        {
            kx
            for kx, mx in ctx["max"].items()
            for src, (lb, v) in mx.items()
            if src == "rank1" and v.size and float(np.max(v)) > ytop
        }
    )
    if far:  # a far attractor of the RC: marked at the top edge, not allowed to set the scale
        axa.plot(far, np.full(len(far), 0.985 * ytop), "^", color="k", ms=3, label="RC: attractor above the axis")
    axa.legend(fontsize=7, ncol=5, loc="upper left")
    axa.set_ylabel(f"{ctx['ordinate']} maxima")
    axa.set_ylim(*ctx["zlim"])
    # the exponents
    for j, (c, mk, ls) in enumerate(LE_STYLE):
        if truth is not None:
            tl = np.array(  # NaN where the target has no exponent (a fixed point): the line breaks there
                [
                    (q["x"], np.nan if q[f"lambda{j + 1}"] is None else q[f"lambda{j + 1}"])
                    for q in sorted(truth["points"], key=lambda q: q["x"])
                ],
                float,
            )
            if np.isfinite(tl[:, 1]).any():
                axb.plot(tl[:, 0], tl[:, 1], ls, color="0.6", lw=1.1, label=f"target $\\lambda_{j + 1}$")
        ml = np.array(
            [
                (q["x"], q[f"lambda{j + 1}"])
                for q in d["points"]
                if q[f"lambda{j + 1}"] is not None and np.isfinite(q[f"lambda{j + 1}"])
            ]
        )
        if ml.size:
            axb.plot(ml[:, 0], ml[:, 1], mk, color=c, ms=2.6, mew=0.4, label=f"RC $\\lambda_{j + 1}$")
    axb.set_yscale("symlog", linthresh=1.0, linscale=1.2)
    axb.set_ylim(-40, 2.5)
    axb.set_yticks([-30, -10, -3, -1, 0, 1, 2])
    axb.axhline(0, color="0.85", lw=0.5, zorder=0)
    axb.set_ylabel("Lyapunov exponents")
    axb.legend(fontsize=7, ncol=6, loc="lower left", bbox_to_anchor=(0.0, 0.28))
    axb.set_xlabel(ctx["xlabel"])
    for ax in (axa, axb):
        ax.axvline(p["x"], color="k", lw=2.4, alpha=0.45)
    import matplotlib.pyplot as _plt

    _plt.setp(axa.get_xticklabels(), visible=False)
    axa.set_xlim(grid.min() - 3 * ctx["dx"], grid.max() + 3 * ctx["dx"])
    for v, mk in zip(train_points, marks):
        axa.text(v, 1.0, mk, transform=axa.get_xaxis_transform(), ha="center", va="bottom", fontsize=9)
    fig.suptitle(f"{ctx['title']}: {ctx['var']} = {p['x']:g}", fontsize=11)
    return fig


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="lorenz_full_observe/line")
    ap.add_argument("--truth", default="lorenz_full_observe/truth")
    ap.add_argument(
        "--every", type=int, default=0, help="every n-th grid point (default: 2 on the line, 1 on the gain)"
    )
    ap.add_argument("--frames", default="", help="space-separated values: save those frames as png and no gif")
    ap.add_argument("--dpi", type=int, default=80)
    args = ap.parse_args()
    d = load(args.run)
    method = d["snap"]["config"]["method"]
    if method == "line":
        truth = load(args.truth)
    elif method == "gain":
        truth = None
    else:
        raise ValueError(f"unknown method {method!r}")
    grid = np.array(sorted({float(q["x"]) for q in d["points"]}))
    smp = [float(v) for v in d["snap"]["config"]["train_points"]]
    if method == "line":
        train_points, marks, xlabel, var = (
            smp,
            (r"$\rho_A$", r"$\rho_B$"),
            r"$\rho(s) = \rho_A + s\,(\rho_B - \rho_A)$",
            "rho(s)",
        )
        title = f"the line: the models of rho = {smp[0]:g} and {smp[1]:g} mixed"
    elif method == "gain":
        train_points, marks, xlabel, var = [1.0], (r"$\varepsilon = 1$",), r"feedback gain $\varepsilon$", "eps"
        title = f"the gain: the model of rho = {smp[0]:g} at feedback gain eps"
    rsv = d["snap"].get("reservoir", {})
    rnd = rsv.get("input_layer") == "random"
    if rnd:
        title = (
            f"control, random input layer (seed {rsv.get('seed')}, W_in dense uniform, column norm {rsv.get('input_scale'):g}); "
            + title
        )
    tails = tails_of(args.run)
    ttails = tails_of(args.truth) if truth is not None else {}
    axes3 = ("$x$", "$y$", "$z$")
    if (
        tails and next(iter(tails.values())).shape[1] == 1
    ):  # a loop that reads out x alone: delay coordinates, the target's from its x
        tails = {k: delay(t[:, 0]) for k, t in tails.items()}
        ttails = {k: delay(t[:, 0]) for k, t in ttails.items()}
        axes3 = ("$x(t)$", f"$x(t - {TAU}\\,\\Delta t)$", f"$x(t - {2 * TAU}\\,\\Delta t)$")
    sets = [v for mx in maxima_of(d).values() for lb, v in mx.values() if lb != "fixed point" and v.size] + (
        [v for mx in maxima_of(truth).values() for lb, v in mx.values() if lb != "fixed point" and v.size]
        if truth is not None
        else []
    )
    med = (
        float(np.median([np.median(v) for v in sets])) if sets else 1.0
    )  # a set whose median is far above the others' is a far attractor
    zvals = np.concatenate([v for v in sets if np.median(v) <= 2.5 * med] or [np.zeros(1)])
    me = np.array([complex(q["re"], q["im"]) for q in d["locus"]])
    spec = d["spectrum"]
    ctx = {
        "grid": grid,
        "method": method,
        "train_points": train_points,
        "marks": marks,
        "xlabel": xlabel,
        "var": var,
        "title": title,
        "tails": tails,
        "truth_tails": ttails,
        "axes3": axes3,
        "section": d["snap"]["config"]["classifier"]["section"],
        "ordinate": ORDINATE[d["snap"]["config"]["classifier"]["section"]],
        "max": maxima_of(d),
        "truth_max": maxima_of(truth) if truth is not None else {},
        "lims": limits([t for t in list(tails.values()) + list(ttails.values()) if np.all(np.isfinite(t))]),
        "zlim": (min(0.0, float(np.min(zvals)) - 2.0), 1.3 * float(np.max(zvals)) + 4.0),
        "dx": 0.3 * (grid[1] - grid[0]) if grid.size > 1 else 0.0,
        "fixed": np.array([complex(r["re"], r["im"]) for r in spec if not r["moved_by_training"]])
        if spec
        else np.zeros(0, complex),
        "R": max(1.12, float(np.max(np.abs(me))) + 0.06) if me.size else 1.12,
        "rnd": rnd,
        "sr": float(rsv.get("spectral_radius", 0.0)),
    }
    group, name = args.run.split("/")[0], "_".join(args.run.split("/")[1:])
    out = figure_dir(group)  # named by the run (line, line_random, seeds_s01_line, ...)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.frames:
        for v in (float(s) for s in args.frames.split()):
            x = grid[int(np.argmin(np.abs(grid - v)))]
            fig = draw(d, truth, x, ctx)
            fn = out / f"{name}_{x:g}.png"
            fig.savefig(fn, dpi=args.dpi)
            plt.close(fig)
            print("saved", fn)
        return 0
    every = args.every or {"line": 2, "gain": 1}[method]
    from PIL import Image

    frames = []
    for x in grid[::every]:
        fig = draw(d, truth, x, ctx)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=args.dpi)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    fn = out / f"{name}.gif"
    frames[0].save(fn, save_all=True, append_images=frames[1:], duration=60, loop=0)
    print("saved", fn, len(frames), "frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
