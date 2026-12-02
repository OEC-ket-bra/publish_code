"""The routes of the ``lorenz_full_seeds`` runs (Fig. 1 over reservoir seeds) or of the ``lorenz_partial_seeds`` runs (Fig. 3: the
line alone), one row of panels per run -- the analytic input layer (seeds) above its baseline with a random input layer
(seeds_random): for each method of the study (the line along rho, the gain along eps), one strip per seed of the
rank-1 label along the sweep, the target's strip on top of the line's; a fixed point is painted by the name it is drawn under
(plotting.style.DRAWN_AS: the origin, the mirror pair C+-, other -- not the target's pair: no mirror image (a model that breaks
x -> -x), a mirror pair away from the target's C+-, or on the z axis); the legend names the colours drawn and the marks;
marked on each strip the origin's pitchfork (a diamond: its real multiplier through +1
with a stable fixed point born on each side of it), the RC's Hopf points (C+ down-triangle, C- up-triangle), and where the
origin's unstable branch starts or stops going over to the other side (the homoclinic explosion; Fig. 1 only -- the figures of
Fig. 3 do not show the separatrix method's reading, plotting.lorenz.SHOWS_SEPARATRIX). Every run named must have committed
tables.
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
from plotting.files import figure_dir, read_json, save_figure, table_path  # noqa: E402
from plotting.lorenz import LINE_AXIS, SHOWS_SEPARATRIX, event_marks, gain_scale, model_hopf  # noqa: E402
from plotting.placement import below  # noqa: E402
from plotting.style import LEG, band_entries, label_band  # noqa: E402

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


def strip(ax, y, ev, step, separatrix, hopf):
    """One strip at height ``y``: the rank-1 label at every grid point of a sweep (its events ``ev``; a fixed point painted by the
    name it is drawn under: plotting.style.label_band), with the pitchfork of the origin, the Hopf points of C+ and C- (``hopf``:
    {'C+': [...], 'C-': [...]}, those shown, plotting.lorenz.model_hopf) and, when ``separatrix``, the homoclinic explosion marked
    on it. Returns the colour classes drawn (plotting.style.band_key)."""
    # the fixed points' names in the tables (a grid point without one is no fixed point)
    names = {round(float(x), 6): c for x, c in ev["fixed_point_class"]}
    xs = [x for x, _ in ev["labels"]]
    labels = [lab for _, lab in ev["labels"]]
    keys = label_band(ax, y, xs, labels, [names.get(round(float(x), 6)) for x in xs], step=step)
    for loss in ev["origin_losses"]:  # where the origin loses its stability: only a pitchfork is marked
        if loss["kind"] == "pitchfork":
            ax.plot([loss["x"]], [y], "D", ms=MARK["diamond"], mec="k", mew=0.7, mfc="k")
        elif loss["kind"] in REAL_NOT_PITCHFORK:  # its real multiplier through +1 without a pitchfork: not marked
            pass
        elif loss["kind"] in ("Hopf", "flip"):  # the origin losing stability otherwise: not marked
            pass
        else:
            raise ValueError(f"unknown kind of the origin's loss of stability {loss['kind']!r}")
    for v in hopf["C+"]:
        ax.plot([v], [y + 0.25], "kv", ms=MARK["triangle"])
    for v in hopf["C-"]:
        ax.plot([v], [y - 0.25], "k^", ms=MARK["triangle"])
    # between which grid points the origin's unstable branch starts or stops going over to the other side
    if separatrix:
        for x0, x1 in ev["homoclinic"]:
            ax.plot([(x0 + x1) / 2] * 2, [y - 0.4, y + 0.4], color=HOMOCLINIC_YELLOW, lw=MARK["homoclinic_lw"])
    return keys


def draw_run(axes, d, config, truth, tags):
    """One row of panels: a seed study (its seeds.json, ``d``, and its configuration, ``config``), one panel per method with a
    strip per seed; ``truth``, the target's events, is the strip on top of the line's panel. A panel is titled by its letter
    (``tags``) and its method (and the input layer, for the baseline); the trials are named by their numbers on the first panel
    of the row (the others share its rows). Returns the colour classes drawn."""
    seeds = d["seeds"]
    separatrix = SHOWS_SEPARATRIX[config["kind"]]
    random_layer = config["rc"]["reservoir"]["input_layer"] == "random"
    keys = set()
    for k, (ax, m) in enumerate(zip(axes, config["methods"])):
        if m not in METHOD_NAMES:
            raise ValueError(f"unknown method {m!r}")
        train_points = [float(v) for v in config["methods"][m]["train_points"]]
        rows = {r["seed"]: r for r in d["rows"] if r["method"] == m}
        xs = np.array(sorted({x for r in rows.values() for x, _ in r["events"]["labels"]}))
        step = float(np.min(np.diff(xs))) if xs.size > 1 else 1.0
        ticks, names, minor = [], [], []
        # the target along the same axis (on its own grid -- Fig. 1's for Fig. 3 --, within the line's range)
        if m == "line":
            shown = dict(truth, labels=[(x, q) for x, q in truth["labels"] if xs.min() - 1e-9 <= x <= xs.max() + 1e-9])
            tx = np.array([x for x, _ in shown["labels"]])
            tstep = float(np.min(np.diff(tx))) if tx.size > 1 else step
            target_hopf = {s: [float(v) for v in truth[f"hopf_{s}"]] for s in ("C+", "C-")}  # every one of the target's
            keys |= strip(ax, len(seeds) + TARGET_GAP, shown, tstep, separatrix, target_hopf)
            ticks.append(len(seeds) + TARGET_GAP)
            names.append("target")
        for i, s in enumerate(seeds):
            if s in rows:
                yy = len(seeds) - 1 - i
                ev = rows[s]["events"]
                keys |= strip(ax, yy, ev, step, separatrix, model_hopf(ev, config["kind"], truth))
                minor.append(yy)
                if i % NAMED_EVERY == 0:
                    ticks.append(yy)
                    names.append(f"{s}")
        if m == "line":
            for v in train_points:
                ax.axvline(v, color="k", lw=0.7)
            for v in event_marks(truth):  # the target's events, read off its own run
                ax.axvline(v, color="0.5", lw=0.5, ls="--")
            ax.set_xlabel(LINE_AXIS)
        elif m == "gain":  # eps above 1 drawn wider than below it, as in Fig. 2 (fewer ticks: the panel is narrow)
            gain_scale(ax, xs.min(), xs.max(), ticks=GAIN_TICKS_NARROW)
            ax.axvline(1.0, color="k", lw=0.7)
            ax.set_xlabel(r"gain $\varepsilon$")
        else:
            raise ValueError(f"unknown method {m!r}")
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
    return keys


def figure_legend(fig, ax, separatrix, keys):
    """The legend under the panels: the colour classes drawn on the strips (``keys``, plotting.style.band_entries), then the marks
    of the strips (their handles made on ``ax``, the first panel)."""
    patches, classes = band_entries(keys)
    ax.plot([], [], "D", ms=MARK["diamond"], mec="k", mfc="k", label="pitchfork of the origin")
    ax.plot([], [], "kv", ms=MARK["triangle"], label="Hopf of $C_+$")
    ax.plot([], [], "k^", ms=MARK["triangle"], label="Hopf of $C_-$")
    if separatrix:
        ax.plot([], [], color=HOMOCLINIC_YELLOW, lw=MARK["homoclinic_lw"], label="homoclinic explosion")
    handles, labels = ax.get_legend_handles_labels()
    below(
        fig,
        patches + handles,
        [paper.wrap(n, LEGEND_WIDTH) for n in classes + labels],
        ncol=3,
        markerscale=1.4,
        labelspacing=0.3,
        handlelength=1.5,
        **{**LEG, "columnspacing": 0.8},
    )


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", default="lorenz_full_observe/seeds lorenz_full_observe/seeds_random")
    ap.add_argument("--truth", default="lorenz_full_observe/truth")
    ap.add_argument(
        "--out-file",
        default=None,
        help="write the figure to this path (without the extension) instead of figures/<group>/",
    )
    args = ap.parse_args()
    # every run named must be there: (its name, its seeds.json, its configuration)
    runs = [
        (e, read_json(table_path(e, "seeds.json")), read_json(table_path(e, "config_snapshot.json"))["config"])
        for e in args.experiments.split()
    ]
    truth = read_json(table_path(args.truth, "events.json"))
    paper.use(plt)
    # the strips (the target's and the gap above them), the title and the axis' name
    heights = [ROW_INCHES * (len(d["seeds"]) + 2 + TARGET_GAP) + 1.0 for _, d, _ in runs]
    first = runs[0][2]
    methods = list(first["methods"])
    fig, axs = plt.subplots(
        len(runs),
        len(methods),
        figsize=(paper.WIDTH, sum(heights)),
        gridspec_kw={"width_ratios": [1.6, 1.0][: len(methods)], "height_ratios": heights},
        squeeze=False,
    )
    tags = iter("abcdefgh")
    keys = set()  # the colour classes drawn on any panel
    for (_, d, config), axes in zip(runs, axs):
        keys |= draw_run(axes, d, config, truth, tags)
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    figure_legend(fig, axs[0, 0], SHOWS_SEPARATRIX[first["kind"]], keys)
    out = save_figure(fig, figure_dir(Path(runs[0][0]).parent) / "seed_routes", args.out_file)[0]
    plt.close(fig)
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
