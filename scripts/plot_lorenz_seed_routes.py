"""The routes of the ``lorenz_full_seeds`` runs (Fig. 1 over reservoir seeds) or of the ``lorenz_partial_seeds`` runs (Fig. 3: the
line alone, the class of each seed's route beside its number), one row of panels per run -- the analytic input layer (seeds) above
its baseline with a random input layer (seeds_random): for each method of the study (the line along rho, the gain along eps), one strip per seed of the
rank-1 label along the sweep, the target's strip on top of the line's; a fixed point is painted by its name (the origin, the mirror
pair C+-, other -- off the z axis and not the target's pair: no mirror image (a model that breaks x -> -x) or a mirror pair away from
the target's C+- -- or on the z axis); marked on each strip the origin's pitchfork (a diamond: its real multiplier through +1
with a stable fixed point born on each side of it), the RC's Hopf points (C+ down-triangle, C- up-triangle), and where the
origin's unstable branch starts or stops going over to the other side (the homoclinic explosion; Fig. 1 only -- the figures of
Fig. 3 do not show the separatrix method's reading, plotting.lorenz.SHOWS_SEPARATRIX). A run without committed tables is skipped.
    python scripts/plot_lorenz_seed_routes.py [--experiments "lorenz_full_observe/seeds lorenz_full_observe/seeds_random"]
        [--truth lorenz_full_observe/truth]        (Fig. 3: the two runs of lorenz_partial_observe; the target is Fig. 1's)
        ->  figures/<group>/seed_routes.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotting import paper  # noqa: E402
from plotting.files import OUTPUTS, figure_dir, read_json, save_figure  # noqa: E402
from plotting.lorenz import LINE_AXIS, SHOWS_SEPARATRIX, event_marks, gain_scale  # noqa: E402
from plotting.placement import below  # noqa: E402
from plotting.style import FIXED_NAMES, FIXED_STYLE, LABEL_COLOURS, LEG, PERIOD_COLOUR, colour  # noqa: E402

HOMOCLINIC_YELLOW = "#f1c40f"  # where the origin's unstable branch starts or stops going over to the other side
# the origin's real multiplier through +1 without a stable fixed point born on each side of it (events.json's origin_losses)
REAL_NOT_PITCHFORK = ("real, one-sided", "real, no stable fixed point near", "real, origin not continued")
METHOD_NAMES = {"line": "Method 1", "gain": "Method 2"}  # the panels' titles, as the paper names the two methods
ROW_INCHES = 0.105  # the height of one strip: the figure is drawn at the paper's size, 7 inches wide
MARK = {"diamond": 3.5, "triangle": 3.0, "homoclinic_lw": 1.6}  # the marks on the strips, at that size
# every this many trials is named on the axis (a tick at each): the names at the paper's size need the room
NAMED_EVERY = 5
TARGET_GAP = 1  # the target's strip this many rows above the first trial's, so that its name and the trial's stay apart
LEGEND_WIDTH = 30  # characters: a longer legend entry is broken over lines
GAIN_TICKS_NARROW = (0.1, 0.02)  # the ticks' spacing of the gain's axis below eps = 1 and above it


def strip(ax, y, ev, step, separatrix):
    """One strip at height ``y``: the rank-1 label at every grid point of a sweep (its events ``ev``; a fixed point painted by its
    name where the table has one), with the pitchfork of the origin, the Hopf points of C+ and C- and, when ``separatrix``, the
    homoclinic explosion marked on it."""
    names = {round(float(x), 6): c for x, c in ev.get("fixed_point_class", [])}
    for x, lab in ev["labels"]:
        c, h = colour(lab), None  # a label by its colour; a fixed point by its name, where the table has one
        if lab == "fixed point":
            c, h = FIXED_STYLE.get(names.get(round(float(x), 6)), (c, h))
        ax.barh(y, step, left=x - step / 2, height=0.8, color=c, linewidth=0, hatch=h, edgecolor="white" if h else None)
    for d in ev.get("origin_losses", []):  # where the origin loses its stability: only a pitchfork is marked
        if d["kind"] == "pitchfork":
            ax.plot([d["x"]], [y], "D", ms=MARK["diamond"], mec="k", mew=0.7, mfc="k")
        elif d["kind"] in REAL_NOT_PITCHFORK:  # its real multiplier through +1 without a pitchfork: not marked
            pass
        elif d["kind"] in ("Hopf", "flip"):  # the origin losing stability otherwise: not marked
            pass
        else:
            raise ValueError(f"unknown kind of the origin's loss of stability {d['kind']!r}")
    for v in ev.get("hopf_C+", []):
        ax.plot([v], [y + 0.25], "kv", ms=MARK["triangle"])
    for v in ev.get("hopf_C-", []):
        ax.plot([v], [y - 0.25], "k^", ms=MARK["triangle"])
    if (
        separatrix
    ):  # between which grid points the origin's unstable branch starts or stops going over to the other side
        for x0, x1 in ev.get("homoclinic") or []:
            ax.plot([(x0 + x1) / 2] * 2, [y - 0.4, y + 0.4], color=HOMOCLINIC_YELLOW, lw=MARK["homoclinic_lw"])


def draw_run(axes, exp, d, truth, tags):
    """One row of panels: the seed study ``exp`` (its seeds.json, ``d``), one panel per method with a strip per seed; ``truth``,
    the target's events, is the strip on top of the line's panel. A panel is titled by its letter (``tags``) and its method
    (and the input layer, for the baseline); the trials are named on the first panel of the row (the others share its rows)."""
    seeds = d["seeds"]
    config = read_json(OUTPUTS / exp / "metrics" / "config_snapshot.json")["config"]
    separatrix = SHOWS_SEPARATRIX[config["kind"]]
    random_layer = config["rc"]["reservoir"]["input_layer"] == "random"
    for k, (ax, m) in enumerate(zip(axes, config["methods"])):
        if m not in METHOD_NAMES:
            raise ValueError(f"unknown method {m!r}")
        train_points = [float(v) for v in config["methods"][m]["train_points"]]
        rows = {r["seed"]: r for r in d["rows"] if r["method"] == m}
        xs = np.array(sorted({x for r in rows.values() for x, _ in r["events"]["labels"]}))
        step = float(np.min(np.diff(xs))) if xs.size > 1 else 1.0
        ticks, names, minor = [], [], []
        if (
            m == "line"
        ):  # the target along the same axis (on its own grid -- Fig. 1's for Fig. 3 --, within the line's range)
            shown = dict(truth, labels=[(x, q) for x, q in truth["labels"] if xs.min() - 1e-9 <= x <= xs.max() + 1e-9])
            tx = np.array([x for x, _ in shown["labels"]])
            tstep = float(np.min(np.diff(tx))) if tx.size > 1 else step
            strip(ax, len(seeds) + TARGET_GAP, shown, tstep, separatrix)
            ticks.append(len(seeds) + TARGET_GAP)
            names.append("target")
        for i, s in enumerate(seeds):
            if s in rows:
                yy = len(seeds) - 1 - i
                strip(ax, yy, rows[s]["events"], step, separatrix)
                minor.append(yy)
                if i % NAMED_EVERY == 0:
                    cls = f" ({rows[s]['route']['class']})" if rows[s].get("route") else ""  # Fig. 3: the route's class
                    ticks.append(yy)
                    names.append(f"{s}{cls}")
        if m == "line":
            for v in train_points:
                ax.axvline(v, color="k", lw=0.7)
            for v in event_marks(truth):  # the target's events, read off its own run
                ax.axvline(v, color="0.5", lw=0.5, ls="--")
            ax.set_xlabel(LINE_AXIS)
        elif m == "gain":  # eps above 1 drawn wider than below it, as in Fig. 2 (fewer ticks: the panel is narrow)
            gain_scale(ax, xs.min(), xs.max(), ticks=GAIN_TICKS_NARROW)
            ax.axvline(1.0, color="k", lw=0.7)
            ax.set_xlabel(r"feedback gain $\varepsilon$")
        # the random input layer (W_in) on a line of its own: the titles of a row side by side stay apart
        ax.set_title(f"({next(tags)}) {METHOD_NAMES[m]}" + (",\nrandom $W_{\\rm in}$" if random_layer else ""))
        if k == 0:  # the trials named on the first panel of the row, a tick at each
            ax.set_yticks(ticks)
            ax.set_yticklabels(names)
            ax.set_yticks(minor, minor=True)
            ax.tick_params(axis="y", which="major", length=3, pad=2)
            ax.tick_params(axis="y", which="minor", length=1.5)
            ax.set_ylabel("trial")
        else:
            ax.set_yticks([])
        ax.set_xlim(xs.min() - 0.01 * np.ptp(xs), xs.max() + 0.01 * np.ptp(xs))
        ax.set_ylim(-0.8, len(seeds) + TARGET_GAP + 0.8)


def figure_legend(fig, ax, separatrix):
    """The legend under the panels: the names of the fixed points, the other labels, and the marks of the strips (their handles
    are made on ``ax``, the first panel)."""
    from matplotlib.patches import Patch

    fixed = [
        (Patch(facecolor=c, hatch=h, edgecolor="white" if h else c), FIXED_NAMES[name])
        for name, (c, h) in FIXED_STYLE.items()
    ]
    for lab, c in LABEL_COLOURS.items():
        if lab != "fixed point":
            ax.plot([], [], "s", color=c, label=lab)
    ax.plot([], [], "s", color=PERIOD_COLOUR, label="period-k")
    ax.plot([], [], "D", ms=MARK["diamond"], mec="k", mfc="k", label="pitchfork of the origin")
    ax.plot([], [], "kv", ms=MARK["triangle"], label="Hopf of $C_+$")
    ax.plot([], [], "k^", ms=MARK["triangle"], label="Hopf of $C_-$")
    if separatrix:
        ax.plot([], [], color=HOMOCLINIC_YELLOW, lw=MARK["homoclinic_lw"], label="homoclinic explosion")
    handles, labels = ax.get_legend_handles_labels()
    below(
        fig,
        [p for p, _ in fixed] + handles,
        [paper.wrap(n, LEGEND_WIDTH) for n in [n for _, n in fixed] + labels],
        ncol=3,
        markerscale=1.4,
        labelspacing=0.3,
        handlelength=1.5,
        **{**LEG, "columnspacing": 0.8},
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", default="lorenz_full_observe/seeds lorenz_full_observe/seeds_random")
    ap.add_argument("--truth", default="lorenz_full_observe/truth")
    ap.add_argument(
        "--out-file",
        default=None,
        help="write the figure to this path (without the extension) instead of figures/<group>/",
    )
    args = ap.parse_args()
    runs = [
        (e, read_json(OUTPUTS / e / "metrics" / "seeds.json"))
        for e in args.experiments.split()
        if (OUTPUTS / e / "metrics" / "seeds.json").exists()
    ]
    truth = read_json(OUTPUTS / args.truth / "metrics" / "events.json")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paper.use(plt)
    # the strips (the target's and the gap above them), the title and the axis' name
    heights = [ROW_INCHES * (len(d["seeds"]) + 2 + TARGET_GAP) + 1.0 for _, d in runs]
    first = read_json(OUTPUTS / runs[0][0] / "metrics" / "config_snapshot.json")["config"]
    methods = list(first["methods"])
    fig, axs = plt.subplots(
        len(runs),
        len(methods),
        figsize=(paper.WIDTH, sum(heights)),
        gridspec_kw={"width_ratios": [1.6, 1.0][: len(methods)], "height_ratios": heights},
        squeeze=False,
    )
    tags = iter("abcdefgh")
    for (exp, d), axes in zip(runs, axs):
        draw_run(axes, exp, d, truth, tags)
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    figure_legend(fig, axs[0, 0], SHOWS_SEPARATRIX[first["kind"]])
    out = save_figure(fig, figure_dir(Path(runs[0][0]).parent) / "seed_routes", args.out_file)[0]
    plt.close(fig)
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
