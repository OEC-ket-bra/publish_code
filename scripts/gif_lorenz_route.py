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
    middle       the bifurcation diagram along the sweep (z maxima, or |x| for Fig. 3, whose target is Fig. 1's; the target grey, the RC
                 by label, its C+-), the training points, the cursor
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
from plotting.files import figure_dir  # noqa: E402
from plotting.lorenz import (  # noqa: E402
    ORDINATE,
    RC_EVENTS_BLUE,
    RHO_HAT,
    SHOWS_SEPARATRIX,
    c_pm,
    event_marks,
    events_text,
    height,
    line_section,
    load,
    maxima_of,
    model_exponent,
    not_far,
    random_input_layer,
    run_grid,
    saturation_limit,
    sweep_axis,
    tails_of,
    target_exponent,
)
from plotting.style import LE_STYLE, PERIOD_COLOUR, colour  # noqa: E402

VIEW = (22.0, -58.0)  # the elevation and the azimuth of the orbit panel
TAU = 5  # the delay, in samples, of the delay coordinates a loop that reads out x alone is drawn in
FRAME_MS = 60  # how long a frame of the animation is shown, in milliseconds


def delay(x):
    """An x series in delay coordinates: the columns x(t), x(t - TAU), x(t - 2 TAU)."""
    x = np.asarray(x, float).ravel()
    return np.column_stack([x[2 * TAU :], x[TAU:-TAU], x[: -2 * TAU]])


def point3(r):
    """A fixed point in the orbit panel: its (x, y, z), or (x, x, x) in delay coordinates."""
    r = np.atleast_1d(r).astype(float)
    return r if r.size == 3 else np.full(3, r[0])


def limits(tails):
    """The limits of the orbit panel's three axes, shared by every frame: from the 2nd and the 98th percentile of the orbits'
    extents (an orbit far outside them widens its own frame only)."""
    if not tails:
        return (-25, 25), (-30, 30), (0, 70)
    lo = np.array([t.min(axis=0) for t in tails])
    hi = np.array([t.max(axis=0) for t in tails])
    L = np.percentile(lo, 2, axis=0) - 1.0
    H = np.percentile(hi, 98, axis=0) + 1.0
    return (L[0], H[0]), (L[1], H[1]), (min(0.0, L[2]), H[2])


def sweep_context(d, truth, run, truth_run):
    """What every frame of a run shares, read once: the grid and the sweep's axis, the title, the orbits (in delay coordinates for
    a loop that reads out x alone), the maxima at every grid point, the limits of the panels, the eigenvalues training leaves in
    place. ``truth`` is the target's tables, or None for a sweep the target is not laid under."""
    method = d["snap"]["config"]["method"]
    grid = np.array(sorted({float(q["x"]) for q in d["points"]}))
    xlabel, train_points, marks = sweep_axis(d, method)
    rhos = [float(v) for v in d["snap"]["config"]["train_points"]]
    if method == "line":
        var, title = RHO_HAT, f"the line: the models of rho = {rhos[0]:g} and {rhos[1]:g} mixed"
    elif method == "gain":
        var, title = "eps", f"the gain: the model of rho = {rhos[0]:g} at feedback gain eps"
    else:
        raise ValueError(f"unknown method {method!r}")
    rsv = d["snap"].get("reservoir", {})
    random_layer = random_input_layer(d)
    if random_layer:
        title = (
            f"baseline, random input layer (seed {rsv.get('seed')}, W_in dense uniform, column norm {rsv.get('input_scale'):g}); "
            + title
        )
    tails = tails_of(run)
    truth_tails = tails_of(truth_run) if truth is not None else {}
    axes3 = ("$x$", "$y$", "$z$")
    if (
        tails and next(iter(tails.values())).shape[1] == 1
    ):  # a loop that reads out x alone: delay coordinates, the target's from its x
        tails = {k: delay(t[:, 0]) for k, t in tails.items()}
        truth_tails = {k: delay(t[:, 0]) for k, t in truth_tails.items()}
        axes3 = ("$x(t)$", f"$x(t - {TAU}\\,\\Delta t)$", f"$x(t - {2 * TAU}\\,\\Delta t)$")
    maxima = maxima_of(d)
    truth_maxima = maxima_of(truth) if truth is not None else {}
    sets = [v for mx in maxima.values() for lb, v in mx.values() if lb != "fixed point" and v.size] + [
        v for mx in truth_maxima.values() for lb, v in mx.values() if lb != "fixed point" and v.size
    ]
    zvals = np.concatenate(not_far(sets) or [np.zeros(1)])
    moving = np.array([complex(q["re"], q["im"]) for q in d["locus"]])
    spec = d["spectrum"]
    section = d["snap"]["config"]["classifier"]["section"]
    return {
        "grid": grid,
        "method": method,
        "train_points": train_points,
        "marks": marks,
        "xlabel": xlabel,
        "var": var,
        "title": title,
        "tails": tails,
        "truth_tails": truth_tails,
        "axes3": axes3,
        "section": section,
        "ordinate": ORDINATE[section],
        "saturation": saturation_limit(d),
        "max": maxima,
        "truth_max": truth_maxima,
        "lims": limits([t for t in list(tails.values()) + list(truth_tails.values()) if np.all(np.isfinite(t))]),
        "zlim": (min(0.0, float(np.min(zvals)) - 2.0), 1.3 * float(np.max(zvals)) + 4.0),
        "dx": 0.3 * (grid[1] - grid[0]) if grid.size > 1 else 0.0,
        "fixed": np.array([complex(r["re"], r["im"]) for r in spec if not r["moved_by_training"]])
        if spec
        else np.zeros(0, complex),
        "R": max(1.12, float(np.max(np.abs(moving))) + 0.06) if moving.size else 1.12,
        "rnd": random_layer,
        "sr": float(rsv.get("spectral_radius", 0.0)),
    }


# ---------------------------------------------------------------------------------------------------- the panels of a frame


def orbits(ax, d, truth, p, ctx):
    """Top left: the orbits at the grid point ``p`` -- the target's (grey) and the RC's rank-1 attractor (coloured by its label; a
    dot where it rests on a fixed point), and the RC's C+ and C-."""
    key = round(float(p["x"]), 6)
    lab = p["label"]
    col = colour(lab)
    xl, yl, zl = ctx["lims"]
    tt = ctx["truth_tails"].get(key) if truth is not None else None
    tr = ctx["tails"].get(key)
    if tt is not None:
        ax.plot(tt[:, 0], tt[:, 1], tt[:, 2], lw=0.45, color="0.4", alpha=0.85, label="target")
    if tr is not None and np.all(np.isfinite(tr)):
        xl = (min(xl[0], tr[:, 0].min() - 1), max(xl[1], tr[:, 0].max() + 1))
        yl = (min(yl[0], tr[:, 1].min() - 1), max(yl[1], tr[:, 1].max() + 1))
        zl = (min(zl[0], tr[:, 2].min() - 1), max(zl[1], tr[:, 2].max() + 1))
        if np.ptp(tr, axis=0).max() >= 1e-3:
            ax.plot(tr[:, 0], tr[:, 1], tr[:, 2], lw=0.55, color=col, alpha=0.9, label=f"RC: {lab}")
        else:  # the orbit sits on a fixed point: mark it
            ax.plot(
                [tr[-1, 0]],
                [tr[-1, 1]],
                [tr[-1, 2]],
                "o",
                color=col,
                ms=8,
                label=f"RC: fixed point at ({tr[-1, 0]:.1f}, {tr[-1, 1]:.1f}, {tr[-1, 2]:.1f})",
            )
    else:  # the RC has no orbit to draw here (it diverged): its label alone
        ax.text2D(0.5, 0.5, f"RC: {lab}", transform=ax.transAxes, ha="center", fontsize=11, color="0.4")
    for r, stable in c_pm(d["fps"], p["x"], ctx["saturation"]):
        q3 = point3(r)
        ax.plot([q3[0]], [q3[1]], [q3[2]], "o", color="k", mfc="k" if stable else "none", mew=1.4, ms=7)
    ax.plot([], [], "ko", mfc="k", ms=6, label="RC's $C_\\pm$: stable")
    ax.plot([], [], "ko", mfc="none", mew=1.4, ms=6, label="RC's $C_\\pm$: unstable")
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_zlim(*zl)
    ax.view_init(elev=VIEW[0], azim=VIEW[1])
    ax.set_box_aspect((1.0, 1.0, 1.0), zoom=1.15)
    ax.set_xlabel(ctx["axes3"][0], labelpad=1)
    ax.set_ylabel(ctx["axes3"][1], labelpad=1)
    ax.set_zlabel(ctx["axes3"][2], labelpad=1)
    ax.tick_params(labelsize=7, pad=0)
    leg = ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    for h in leg.get_lines():
        h.set_linewidth(2.0)  # the orbits are drawn thin; their legend keys need not be
    target_label = ""
    if truth is not None:
        tp = next((q for q in truth["points"] if round(float(q["x"]), 6) == key), None)
        target_label = f"target: {tp['label'] if tp else '-'};  "
    ax.set_title(f"{target_label}RC: {lab}", fontsize=10)


def return_map(ax, truth, p, ctx):
    """Top middle: the first-return map of the maxima at the grid point ``p`` (the Lorenz map), the target's (grey) and the RC's
    (coloured by its label), with the diagonal; a square panel with the same range on both axes."""
    key = round(float(p["x"]), 6)
    allv = []
    for mx, cc, ms, who in (
        (ctx["truth_max"].get(key, {}) if truth is not None else {}, "0.45", 3.0, "target"),
        (ctx["max"].get(key, {}), colour(p["label"]), 2.4, "RC"),
    ):
        lv = mx.get("rank1")
        if lv is not None and lv[0] != "fixed point" and lv[1].size > 2:
            v = lv[1]
            ax.plot(v[:-1], v[1:], ".", color=cc, ms=ms, alpha={"target": 0.75, "RC": 0.9}[who], label=who)
            allv.append(v)
    if allv:
        v = np.concatenate(allv)
        lo, hi = v.min() - 1.0, v.max() + 1.0
        ax.plot([lo, hi], [lo, hi], color="0.8", lw=0.6)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.legend(fontsize=8, loc="lower right")
    else:  # neither the target nor the RC oscillates here
        ax.text(
            0.5,
            0.5,
            "no oscillating attractor",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            color="0.45",
        )
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"{ctx['ordinate']} maxima, $n$")
    ax.set_ylabel(f"{ctx['ordinate']} maxima, $n + 1$")
    ax.set_title(f"the Lorenz map of the {ctx['ordinate']} maxima", fontsize=9.5)


def spectrum(ax, d, p, ctx):
    """Top right: the eigenvalues of the closed loop at the grid point ``p`` -- those training leaves in place (grey) and those it
    moves (enlarged, their moduli in the legend); with a random input layer, as in the figure's panel (c)."""
    key = round(float(p["x"]), 6)
    me = np.array([complex(q["re"], q["im"]) for q in d["locus"] if round(float(q["x"]), 6) == key])
    fixed = ctx["fixed"]
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), color="0.78", lw=0.7)
    if ctx["rnd"]:  # a random input layer moves every eigenvalue; drawn as fig1_<run>'s (c)
        ax.plot(
            ctx["sr"] * np.cos(th),
            ctx["sr"] * np.sin(th),
            color="0.3",
            lw=0.6,
            ls="--",
            label=f"disc of $A_0$ ($|\\mu|$ = {ctx['sr']:g})",
        )
    ax.scatter(
        fixed.real,
        fixed.imag,
        s=3,
        color="0.55",
        linewidths=0,
        label="inside the disc ($W_{\\rm cl}$ at the training points)"
        if ctx["rnd"]
        else f"{fixed.size} not shifted by training",
    )
    if me.size:
        top = ", ".join(f"{abs(v):.3f}" for v in sorted(me, key=abs, reverse=True)[:3])
        ax.scatter(
            me.real,
            me.imag,
            s=46,
            color="#1f77b4",
            edgecolors="k",
            linewidths=0.6,
            label=f"{me.size} outside the disc: |.| = {top}" + (", ..." if me.size > 3 else "")
            if ctx["rnd"]
            else "the 3 shifted: |.| = " + top,
        )
    ax.set_aspect("equal")
    ax.set_xlim(-ctx["R"], ctx["R"])
    ax.set_ylim(-ctx["R"], ctx["R"])
    ax.set_xlabel("Re")
    ax.set_ylabel("Im")
    ax.set_title("eigenvalues of $A + W_{\\rm in} W_{\\rm out}$", fontsize=9.5)
    ax.legend(fontsize=7, loc="lower left")


def diagram(ax, d, truth, ctx):
    """Middle: the bifurcation diagram along the whole sweep -- the target (grey), the RC's maxima by label and its C+-, the
    training points, the target's events (along rho) and the RC's Hopf points."""
    if truth is not None:
        for kx, mx in ctx["truth_max"].items():
            lv = mx.get("rank1")
            if lv is not None and lv[0] != "fixed point" and lv[1].size:
                ax.scatter(np.full(lv[1].size, kx), lv[1], s=0.8, color="0.75", linewidths=0, rasterized=True)
        for f in truth["fps"]:
            if f["class"] == "mirror pair" and f["stable"]:
                ax.plot(f["x"], height(f["readout"], ctx["section"]), ".", color="0.75", ms=2.0)
    for kx, mx in ctx["max"].items():
        for src, (lb, v) in mx.items():
            if v.size and lb != "fixed point":
                ax.scatter(np.full(v.size, kx), v, s=1.0, color=colour(lb), linewidths=0, rasterized=True)
    for gx in ctx["grid"]:
        for r, stable in c_pm(d["fps"], gx, ctx["saturation"]):
            ax.plot(gx, height(r, ctx["section"]), "o", color="k", mfc="k" if stable else "none", ms=1.8, mew=0.4)
    for v in ctx["train_points"]:
        ax.axvline(v, color="k", lw=0.9)
    if ctx["method"] == "line" and truth is not None:  # the target's events, read off its own run
        for v in event_marks(truth["events"]):
            ax.axvline(v, color="0.5", lw=0.6, ls="--")
    for v in d["events"].get("hopf") or []:
        ax.axvline(v, color=RC_EVENTS_BLUE, lw=0.6, ls=":")
    diagram_legend_entries(ax, d, truth)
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
        ax.plot(far, np.full(len(far), 0.985 * ytop), "^", color="k", ms=3, label="RC: attractor above the axis")
    ax.legend(fontsize=7, ncol=5, loc="upper left")
    ax.set_ylabel(f"{ctx['ordinate']} maxima")
    ax.set_ylim(*ctx["zlim"])


def diagram_legend_entries(ax, d, truth):
    """The legend entries of the diagram that no drawn mark carries: the RC's labels, its C+-, the target and its events (when
    the target is laid under the sweep), the RC's events."""
    for lb in ("chaotic", "unresolved"):
        ax.plot([], [], "s", color=colour(lb), label=f"RC: {lb}")
    ax.plot([], [], "s", color=PERIOD_COLOUR, label="RC: period-k")
    ax.plot([], [], "ko", mfc="k", ms=3, label="RC's $C_\\pm$ stable")
    ax.plot([], [], "ko", mfc="none", ms=3, label="RC's $C_\\pm$ unstable")
    if truth is not None:
        ax.scatter([], [], s=6, color="0.75", label="target")
        ax.plot(
            [],
            [],
            color="0.5",
            lw=0.6,
            ls="--",
            label=f"target: {events_text(truth['events'], True, run_grid(truth))}",
        )
    separatrix = SHOWS_SEPARATRIX[d["snap"]["config"]["kind"]]
    ax.plot(
        [], [], color=RC_EVENTS_BLUE, lw=0.6, ls=":", label=f"RC: {events_text(d['events'], separatrix, run_grid(d))}"
    )


def exponents(ax, d, truth, ctx):
    """Bottom: the three Lyapunov exponents along the whole sweep, the RC's (markers) and the target's (grey lines); symlog."""
    for j, (c, marker, line) in enumerate(LE_STYLE):
        if truth is not None:
            tl = target_exponent(truth["points"], j + 1)
            if np.isfinite(tl[:, 1]).any():
                ax.plot(tl[:, 0], tl[:, 1], line, color="0.6", lw=1.1, label=f"target $\\lambda_{j + 1}$")
        ml = model_exponent(d["points"], j + 1)
        if ml.size:
            ax.plot(ml[:, 0], ml[:, 1], marker, color=c, ms=2.6, mew=0.4, label=f"RC $\\lambda_{j + 1}$")
    ax.set_yscale("symlog", linthresh=1.0, linscale=1.2)
    ax.set_ylim(-40, 2.5)
    ax.set_yticks([-30, -10, -3, -1, 0, 1, 2])
    ax.axhline(0, color="0.85", lw=0.5, zorder=0)
    ax.set_ylabel("Lyapunov exponents")
    ax.legend(fontsize=7, ncol=6, loc="lower left", bbox_to_anchor=(0.0, 0.28))
    ax.set_xlabel(ctx["xlabel"])


def draw(d, truth, x, ctx):
    """The frame at the grid point ``x``: the three panels of that point above, the diagram and the exponents of the whole sweep
    below with the cursor at ``x``."""
    import matplotlib.pyplot as plt

    grid = ctx["grid"]
    key = round(float(x), 6)
    p = next(q for q in d["points"] if round(float(q["x"]), 6) == key)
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
    orbits(ax3, d, truth, p, ctx)
    return_map(axr, truth, p, ctx)
    spectrum(axc, d, p, ctx)
    diagram(axa, d, truth, ctx)
    exponents(axb, d, truth, ctx)
    for ax in (axa, axb):
        ax.axvline(p["x"], color="k", lw=2.4, alpha=0.45)
    plt.setp(axa.get_xticklabels(), visible=False)
    axa.set_xlim(grid.min() - 3 * ctx["dx"], grid.max() + 3 * ctx["dx"])
    for v, mark in zip(ctx["train_points"], ctx["marks"]):
        axa.text(v, 1.0, mark, transform=axa.get_xaxis_transform(), ha="center", va="bottom", fontsize=9)
    fig.suptitle(f"{ctx['title']}: {ctx['var']} = {p['x']:g}", fontsize=11)
    return fig


# --------------------------------------------------------------------------------------------------------------- the files


def save_frames(d, truth, ctx, values, out, name, dpi):
    """One png per value: the frame at the grid point nearest to it."""
    import matplotlib.pyplot as plt

    grid = ctx["grid"]
    for v in values:
        x = grid[int(np.argmin(np.abs(grid - v)))]
        fig = draw(d, truth, x, ctx)
        fn = out / f"{name}_{x:g}.png"
        fig.savefig(fn, dpi=dpi)
        plt.close(fig)
        print("saved", fn)


def save_animation(d, truth, ctx, every, out, name, dpi):
    """The animation: one frame per ``every``-th grid point, each shown FRAME_MS milliseconds, looping."""
    import matplotlib.pyplot as plt
    from PIL import Image

    frames = []
    for x in ctx["grid"][::every]:
        fig = draw(d, truth, x, ctx)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    fn = out / f"{name}.gif"
    frames[0].save(fn, save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0)
    print("saved", fn, len(frames), "frames")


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
    if method == "line":  # the target runs along the same axis and is laid under the line, its maxima on the line's section
        truth = load(args.truth, line_section(d))
    elif method == "gain":
        truth = None
    else:
        raise ValueError(f"unknown method {method!r}")
    ctx = sweep_context(d, truth, args.run, args.truth)
    group, name = args.run.split("/")[0], "_".join(args.run.split("/")[1:])
    out = figure_dir(group)  # named by the run (line, line_random, seeds_s01_line, ...)
    import matplotlib

    matplotlib.use("Agg")
    if args.frames:
        save_frames(d, truth, ctx, [float(s) for s in args.frames.split()], out, name, args.dpi)
    else:  # no frames named: the whole animation
        save_animation(d, truth, ctx, args.every or {"line": 2, "gain": 1}[method], out, name, args.dpi)
    return 0


if __name__ == "__main__":
    sys.exit(main())
