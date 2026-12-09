"""What the figures of the Lorenz route (Figs. 1 and 3) read off a run: its committed tables (:func:`load`), the orbits of raw/
(:func:`tails_of`), the maxima at every grid point (:func:`maxima_of`, :func:`values_of`), which fixed points are drawn and where
(:func:`c_pm`, :func:`height`), the exponents along the sweep, the legend line of the events -- the RC's and the target's,
both read off their runs by the one procedure (:func:`event_marks`), but for which chaotic attractor is marked, chosen by the kind
of the run (:func:`shown_chaos`). Nothing is computed here: every number comes from a table.
How the panels are drawn from these: plotting.lorenz_panels.
"""

from __future__ import annotations

import numpy as np

from plotting.files import OUTPUTS, read_csv, read_json, table_path

RC_EVENTS_BLUE = "#1f4e9c"  # the lines that mark the RC's own events
ORDINATE = {"z": "$z$", "x": "$|x|$"}  # the ordinate of the bifurcation diagram, by the section of the run
# whether the figures of a run show the separatrix method's reading (where the origin's unstable branch starts to go over to
# the other side: the homoclinic explosion), by the kind of the run. The tables of every Lorenz run hold it
SHOWS_SEPARATRIX = {
    "lorenz_full": True,
    "lorenz_full_seeds": True,
    "lorenz_partial": False,
    "lorenz_partial_seeds": False,
}


def load(name, section=None):
    """The tables of the run outputs/<name>/ (a run without them is an error: plotting.files.table_path): the points, the maxima,
    the fixed points, the root locus, the events, the configuration snapshot, and the spectrum where the run has one.
    ``section``: the section the maxima are wanted on when it is not the run's own -- the target of Fig. 1 laid under Fig. 3's
    line, whose diagram is drawn over |x| (``x``): maxima_<section>.csv instead of maxima.csv."""
    m = table_path(name, "points.csv").parent
    snap = read_json(m / "config_snapshot.json")
    own = snap["config"]["classifier"]["section"]
    maxima = m / ("maxima.csv" if section in (None, own) else f"maxima_{section}.csv")
    if not maxima.exists():
        raise FileNotFoundError(f"{name} has no maxima on the section {section!r} ({maxima.name})")
    d = {
        "points": read_csv(m / "points.csv"),
        "maxima": read_csv(maxima),
        "fps": read_csv(m / "fixed_points.csv"),
        "locus": read_csv(m / "root_locus.csv"),
        "events": read_json(m / "events.json"),
        "snap": snap,
    }
    d["spectrum"] = read_csv(m / "spectrum.csv") if (m / "spectrum.csv").exists() else []
    return d


def line_section(d):
    """The section a run's diagram is drawn over: z, or x (|x|) for a loop that reads out x alone."""
    return d["snap"]["config"]["classifier"]["section"]


def shows_separatrix(d):
    """Whether the figures of the run ``d`` show the separatrix method's reading, by the kind of the run (:data:`SHOWS_SEPARATRIX`)."""
    kind = d["snap"]["config"]["kind"]
    if kind not in SHOWS_SEPARATRIX:
        raise ValueError(f"no rule for the separatrix of a run of kind {kind!r}")
    return SHOWS_SEPARATRIX[kind]


# the line's parameter: the RC's, rho-hat = rho_a + s (rho_b - rho_a), which sets the weights of the two models, is told apart from
# the target's rho; the target laid under the RC is drawn at rho = rho-hat
RHO_HAT = r"$\hat\rho$"
LINE_AXIS = r"$\hat\rho$ (RC), $\rho$ (target)"
# the names of a line's two training points, by the kind of its run: rho_a, rho_b fully observed (10, 20); rho_c, rho_d observed
# through x (25, 30), so that the two pairs are not taken for one
TRAIN_POINT_NAMES = {
    "lorenz_full": (r"$\rho_a$", r"$\rho_b$"),
    "lorenz_partial": (r"$\rho_c$", r"$\rho_d$"),
}


# the name of what a run sweeps, in the figures' labels: the RC, or the gain's reference -- the Lorenz system X plus kappa
# times the Euler field E, named as the paper names that family
MODEL_NAMES = {"line": "RC", "gain": "RC", "reference": r"$X + \kappa E$"}


def model_name(d):
    """What the run ``d`` sweeps, as the figures name it (:data:`MODEL_NAMES`)."""
    method = d["snap"]["config"]["method"]
    if method not in MODEL_NAMES:
        raise ValueError(f"no name for the runs of method {method!r}")
    return MODEL_NAMES[method]


def sweep_axis(d, method):
    """The sweep variable of a run's figures: the label of its axis, where the training points sit on it and how they are named."""
    if method == "line":
        config = d["snap"]["config"]
        if config["kind"] not in TRAIN_POINT_NAMES:
            raise ValueError(f"no names of the training points of a run of kind {config['kind']!r}")
        rA, rB = (float(v) for v in config["train_points"])
        return LINE_AXIS, (rA, rB), TRAIN_POINT_NAMES[config["kind"]]
    elif method == "gain":
        return r"gain $\varepsilon$", (1.0,), (r"$\varepsilon = 1$",)
    elif method == "reference":  # the gain's eps, for the Lorenz system plus kappa E
        return r"$\varepsilon$ ($\kappa = \ln\varepsilon / \Delta t$)", (1.0,), (r"$\varepsilon = 1$",)
    else:
        raise ValueError(f"unknown method {method!r}")


# the gain's axis: eps above GAIN_BREAK = 1 takes the share GAIN_SHARE of the width (its attractors are there)
GAIN_BREAK, GAIN_SHARE = 1.0, 0.5
GAIN_TICKS = (0.05, 0.01)  # the ticks' spacing below eps = 1 and above it


def gain_scale(ax, lo, hi, ticks=GAIN_TICKS):
    """The axis of the gain eps on ``ax`` (and the panels sharing it): linear on each side of eps = 1, the stretch from 1 to ``hi``
    taking GAIN_SHARE of the width and the stretch from ``lo`` to 1 the rest, each with its own ticks (``ticks``: their spacing
    below 1 and above it; wider in a narrow panel). Only the drawing: the grid of the sweep is what its run has."""
    from matplotlib.ticker import FormatStrFormatter, NullLocator

    below, above = GAIN_BREAK - lo, hi - GAIN_BREAK

    def forward(x):
        x = np.asarray(x, float)
        return np.where(
            x <= GAIN_BREAK,
            (x - lo) / below * (1.0 - GAIN_SHARE),
            1.0 - GAIN_SHARE + (x - GAIN_BREAK) / above * GAIN_SHARE,
        )

    def inverse(y):
        y = np.asarray(y, float)
        return np.where(
            y <= 1.0 - GAIN_SHARE,
            lo + y / (1.0 - GAIN_SHARE) * below,
            GAIN_BREAK + (y - 1.0 + GAIN_SHARE) / GAIN_SHARE * above,
        )

    ax.set_xscale("function", functions=(forward, inverse))
    step_below, step_above = ticks
    ticks = np.concatenate([np.arange(lo, GAIN_BREAK - 1e-9, step_below), np.arange(GAIN_BREAK, hi + 1e-9, step_above)])
    ax.set_xticks(np.round(ticks, 6))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.xaxis.set_minor_locator(NullLocator())


def sweep_name(method):
    """The RC's sweep variable alone (the colour bar of the eigenvalues, a title): rho-hat along the line, eps along the gain."""
    if method == "line":
        return RHO_HAT
    elif method in ("gain", "reference"):
        return r"$\varepsilon$"
    else:
        raise ValueError(f"unknown method {method!r}")


def tails_of(name):
    """The orbit of the rank-1 attractor at the grid points of the run outputs/<name>/ that have one (raw/tails.npz): {x: orbit};
    empty when the run has no raw/."""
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


def values_of(q):
    """The maxima of a row of maxima.csv (those of the rank-1 attractor at one grid point) as an array, empty where it has none."""
    return np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0)


def maxima_of(d):
    """The maxima of the rank-1 attractor at every grid point of a run: {x: (label, values)}."""
    return {round(float(q["x"]), 6): (q["label"], values_of(q)) for q in d["maxima"]}


def not_far(sets):
    """Of sets of maxima (one per grid point), those of the attractors that do not lie far above the rest: a set whose median is
    more than 2.5 times the median of all the sets' medians is a far attractor, which is not allowed to set the diagram's scale."""
    med = float(np.median([np.median(v) for v in sets])) if sets else 1.0
    return [v for v in sets if np.median(v) <= 2.5 * med]


def saturation_limit(d):
    """The saturation above which a fixed point of the run is not used: the classifier's threshold, from the run's snapshot."""
    return float(d["snap"]["config"]["classifier"]["thresholds"]["saturation"])


def readout(f):
    """The readout of a row of fixed_points.csv as an array (NaN when the row has none)."""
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


def c_pm(fps, x, saturation):
    """The RC's fixed points standing for C+ and C- at the grid point x: of the mirror pair, not saturated (``saturation``, the
    run's threshold), on each side of x = 0 the nearest to the origin. [(readout, stable)]."""
    out = []
    for sign in (1.0, -1.0):
        cand = [
            f
            for f in fps
            if f["x"] == x
            and f["class"] == "mirror pair"
            and f["saturation"] <= saturation
            and sign * readout(f)[0] > 0
        ]
        if cand:
            f = min(cand, key=lambda q: float(np.linalg.norm(readout(q))))
            out.append((readout(f), bool(f["stable"])))
    return out


def target_exponent(points, k):
    """The target's k-th Lyapunov exponent along the sweep, rows of (x, value) in the order of x: NaN where the target has none
    (a fixed point), so that a line drawn through them breaks there."""
    return np.array(
        [
            (p["x"], np.nan if p[f"lambda{k}"] is None else p[f"lambda{k}"])
            for p in sorted(points, key=lambda p: p["x"])
        ],
        float,
    )


def model_exponent(points, k):
    """The RC's k-th Lyapunov exponent at the grid points that have one, rows of (x, value)."""
    return np.array(
        [(p["x"], p[f"lambda{k}"]) for p in points if p[f"lambda{k}"] is not None and np.isfinite(p[f"lambda{k}"])]
    )


def event_marks(ev):
    """Where a run's events are marked along the sweep (its events.json): the pitchfork of the origin, the homoclinic explosion
    (the middle of the first interval where the origin's unstable branch starts to go over to the other side), the onset of chaos
    (the first grid point whose rank-1 attractor is chaotic) and the Hopf points; an event the run lacks is left out. For the
    target, these are read by the procedure that reads the RC's, so the two compare on one footing: its chaos is read a little
    below the 24.06 at which the chaotic set starts to attract, because just below 24.06 the chaos is a transient that outlives
    the long-transient test (classifier.json)."""
    marks = []
    if ev.get("pitchfork") is not None:
        marks.append(float(ev["pitchfork"]))
    hom = ev.get("homoclinic") or []
    if hom:
        marks.append(0.5 * (hom[0][0] + hom[0][1]))
    if ev.get("chaos_from") is not None:
        marks.append(float(ev["chaos_from"]))
    marks += sorted({float(v) for v in ev.get("hopf") or []})
    return marks


def run_grid(d):
    """The grid points of a run (its points.csv)."""
    return np.unique([float(p["x"]) for p in d["points"]])


def grid_cell(v, grid):
    """The two neighbouring grid points a crossing lies between. The table holds the crossing interpolated linearly between the
    two grid points where the modulus passes 1, so it lies strictly inside their interval; a value on a grid point cannot be
    placed and is an error."""
    g = np.asarray(grid, float)
    if np.any(np.isclose(g, v, rtol=0.0, atol=1e-9)):
        raise ValueError(f"a crossing at {v:g}, on a grid point: its interval is not read off the table")
    return float(g[g < v].max()), float(g[g > v].min())


def grid_decimals(grid):
    """The decimals a grid point is written with: as many as the grid needs (0.1: 1, 0.25: 2, 0.0005: 4)."""
    return next(k for k in range(7) if np.allclose(np.round(grid, k), grid, rtol=0.0, atol=1e-9))


def interval_text(a, b, k):
    """A grid interval as the figures write it: 'a-b' (an en dash), ``k`` decimals."""
    return f"{a:.{k}f}–{b:.{k}f}"


# which chaotic attractor the figures of a run mark, by the kind of the run: along the fully observed routes, where chaos is
# first found going up (``chaos_from``, the first grid point whose rank-1 attractor is chaotic), as along the target's; along the
# line observed through x, where the chaos at the lower training point ends going down (``end_of_chaos`` of the route's flags,
# by which the class of a route is read: rcbif.lorenz_partial_observe.routes). Observed through x, the RC can have a chaotic
# grid point apart from that chaos, among the stable C+- far below it; where chaos is first found going up would mark that
# point. The target's chaos ends going down where it is first found going up, so the two marks compare the same thing
CHAOS_SHOWN = {
    "lorenz_full": "first going up",
    "lorenz_full_seeds": "first going up",
    "lorenz_partial": "end going down",
    "lorenz_partial_seeds": "end going down",
}


def shown_chaos(d):
    """Where the figures of the run ``d`` mark its chaotic attractor (:data:`CHAOS_SHOWN`), as a dict: ``rule``; ``at``, the grid
    point marked, the lowest of the chaos (None when there is none to mark: no grid point is chaotic, or, going down, none at the
    lower training point); ``below``, the grid point under it, without that chaos (None when the grid ends first);
    ``train_point``, the lower training point, from which the chaos is followed down (None for 'first going up')."""
    kind = d["snap"]["config"]["kind"]
    ev = d["events"]
    if kind not in CHAOS_SHOWN:
        raise ValueError(f"no rule for the chaotic attractor marked in a run of kind {kind!r}")
    elif CHAOS_SHOWN[kind] == "first going up":
        c = ev.get("chaos_from")
        if c is None:
            return {"rule": "first going up", "at": None, "below": None, "train_point": None}
        grid = run_grid(d)
        lower = grid[grid < float(c) - 1e-9]
        below = float(lower.max()) if lower.size else None
        return {"rule": "first going up", "at": float(c), "below": below, "train_point": None}
    elif CHAOS_SHOWN[kind] == "end going down":
        flags = ev["route_flags"]
        end, free = flags["end_of_chaos"], flags["chaos_free_below"]
        return {
            "rule": "end going down",
            "at": None if end is None else float(end),
            "below": None if free is None else float(free),
            "train_point": float(min(d["snap"]["config"]["train_points"])),
        }
    else:
        raise ValueError(f"unknown rule {CHAOS_SHOWN[kind]!r}")


def chaotic_attractor_text(chaos, k):
    """The chaotic attractor a run's figures mark (``chaos``, :func:`shown_chaos`) as the legend writes it: between the grid point
    under it and it; 'at or below' it when the grid ends first; 'none' when there is none to mark (going down: 'none at' the lower
    training point). (The chaotic invariant set is born earlier, at the homoclinic explosion; what is marked is a grid point where
    it is found attracting.) ``k``: the decimals of the grid."""
    if chaos["at"] is None and chaos["rule"] == "first going up":
        return "chaotic attractor none"
    elif chaos["at"] is None and chaos["rule"] == "end going down":
        return f"chaotic attractor none at {chaos['train_point']:.{k}f}"
    elif chaos["below"] is None:
        return f"chaotic attractor at or below {chaos['at']:.{k}f}"
    else:
        return f"chaotic attractor {interval_text(chaos['below'], chaos['at'], k)}"


# which of the RC's Hopf points of C+ and C- its figures show, by the kind of its run: along the fully observed routes every
# one; along the line observed through x, of each fixed point only the crossing nearest the target's own Hopf point -- the one
# its seed study follows (hopf_C+_nearest, hopf_C-_nearest in seeds.csv); the crossings far from it have no counterpart in the
# target and the paper does not discuss them
HOPF_SHOWN = {
    "lorenz_full": "all",
    "lorenz_full_seeds": "all",
    "lorenz_partial": "nearest the target's",
    "lorenz_partial_seeds": "nearest the target's",
}
# how the RC's fixed points are named where a Hopf point is written: by the signs of the fixed points crossing in one interval
HOPF_NAMES = {
    frozenset({"+"}): r"$\hat C_+$",
    frozenset({"-"}): r"$\hat C_-$",
    frozenset({"+", "-"}): r"$\hat C_\pm$",
}


def model_hopf(ev, kind, target_ev):
    """The RC's Hopf points of C+ and C- its figures show (its events ``ev``; ``kind``, the kind of its run, :data:`HOPF_SHOWN`),
    as {'C+': [...], 'C-': [...]}. ``target_ev``: the target's events, whose Hopf point the nearest crossing is chosen by (None
    where every crossing is shown)."""
    points = {s: sorted(float(v) for v in ev.get(f"hopf_{s}") or []) for s in ("C+", "C-")}
    if kind not in HOPF_SHOWN:
        raise ValueError(f"no rule for the Hopf points shown of a run of kind {kind!r}")
    elif HOPF_SHOWN[kind] == "all":
        return points
    elif HOPF_SHOWN[kind] == "nearest the target's":
        target = [float(v) for v in (target_ev or {}).get("hopf") or []]
        if not target:
            raise ValueError("the crossing nearest the target's Hopf point needs the target's events")
        return {s: [min(vs, key=lambda v: min(abs(v - t) for t in target))] if vs else [] for s, vs in points.items()}
    else:
        raise ValueError(f"unknown rule {HOPF_SHOWN[kind]!r}")


def shown_hopf(d, truth):
    """The Hopf points the figures of the run ``d`` write and mark: the RC's by fixed point (:func:`model_hopf`; ``truth``, the
    target's tables laid under it, or None); None for the gain's reference, whose C+ and C- lose stability together, as the
    target's do (written as the target's are, :func:`events_text`)."""
    method = d["snap"]["config"]["method"]
    if method in ("line", "gain"):  # the RC
        return model_hopf(d["events"], d["snap"]["config"]["kind"], truth["events"] if truth is not None else None)
    elif method == "reference":
        return None
    else:
        raise ValueError(f"no Hopf points shown for the runs of method {method!r}")


def hopf_text(hopf, grid, k):
    """The RC's Hopf points (``hopf``, :func:`model_hopf`) as the legend writes them: each crossing's grid interval after the
    name of its fixed point (:data:`HOPF_NAMES`; both where C+ and C- cross in one interval), along the sweep."""
    cells = {}
    for sign in ("+", "-"):
        for v in hopf[f"C{sign}"]:
            cells.setdefault(grid_cell(v, grid), set()).add(sign)
    if not cells:
        return "Hopf none"
    return "Hopf " + ", ".join(
        f"{HOPF_NAMES[frozenset(s)]} {interval_text(a, b, k)}" for (a, b), s in sorted(cells.items())
    )


def events_text(ev, separatrix, grid, chaos, hopf=None):
    """The events of a run as one legend entry, each between the grid points it is read between (``grid``, the run's: no
    interpolation is shown): the pitchfork of the origin (the last grid point where the origin is stable and the next) when the
    run has one, the homoclinic explosion (the separatrix method's first interval, joined with the intervals that touch it) when
    ``separatrix``, the chaotic attractor marked (``chaos``, :func:`shown_chaos`; :func:`chaotic_attractor_text`), and the
    Hopf points: the RC's (``hopf``, :func:`shown_hopf`) by fixed point (:func:`hopf_text`); the target's and the gain's
    reference's (``hopf`` None), whose C+ and C- lose stability together, each crossing's grid interval once."""
    parts = []
    k = grid_decimals(grid)
    if ev.get("pitchfork_between") is not None:
        parts.append(f"pitchfork {interval_text(*ev['pitchfork_between'], k)}")
    hom = sorted((ev.get("homoclinic") or []) if separatrix else [])
    if hom:
        a, b = hom[0]
        for x0, x1 in hom[1:]:
            if abs(x0 - b) < 1e-9:  # an interval that touches it: one branch goes over a grid point after the other
                b = x1
            else:  # a later interval, apart from the first
                break
        parts.append(f"homoclinic {interval_text(a, b, k)}")
    parts.append(chaotic_attractor_text(chaos, k))
    if hopf is None:  # the target's or the gain's reference's: C+ and C- lose stability together
        cells = sorted({grid_cell(float(v), grid) for v in ev.get("hopf") or []})
        parts.append("Hopf " + ("/".join(interval_text(a, b, k) for a, b in cells) if cells else "none"))
    else:  # the RC's, by fixed point
        parts.append(hopf_text(hopf, grid, k))
    return ", ".join(parts)
