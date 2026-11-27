"""What the figures of the Lorenz route (Figs. 1 and 3) read off a run: its committed tables (:func:`load`), the orbits of raw/
(:func:`tails_of`), the maxima at every grid point (:func:`maxima_of`), which fixed points are drawn and where (:func:`c_pm`,
:func:`other_stable`, :func:`height`), the exponents along the sweep, the legend line of the events -- the RC's and the target's,
both read off their runs by the one procedure (:func:`event_marks`). Nothing is computed here: every number comes from a table.
"""

from __future__ import annotations

import numpy as np

from plotting.files import OUTPUTS, read_csv, read_json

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


def load(name):
    """The tables of the run outputs/<name>/ (None when it has none): the points, the maxima, the fixed points, the root locus, the
    events, the configuration snapshot, and the spectrum where the run has one."""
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


# the line's parameter: the RC's, rho-hat = rho_A + s (rho_B - rho_A), which sets the weights of the two models, is told apart from
# the target's rho; the target laid under the RC is drawn at rho = rho-hat
RHO_HAT = r"$\hat\rho$"
LINE_AXIS = r"$\hat\rho$ (RC), $\rho$ (target)"


def sweep_axis(d, method):
    """The sweep variable of a run's figures: the label of its axis, where the training points sit on it and how they are named."""
    if method == "line":
        rA, rB = (float(v) for v in d["snap"]["config"]["train_points"])
        return LINE_AXIS, (rA, rB), (r"$\rho_A$", r"$\rho_B$")
    elif method == "gain":
        return r"feedback gain $\varepsilon$", (1.0,), (r"$\varepsilon = 1$",)
    else:
        raise ValueError(f"unknown method {method!r}")


def sweep_name(method):
    """The RC's sweep variable alone (the colour bar of the eigenvalues, a title): rho-hat along the line, eps along the gain."""
    if method == "line":
        return RHO_HAT
    elif method == "gain":
        return r"$\varepsilon$"
    else:
        raise ValueError(f"unknown method {method!r}")


def random_input_layer(d):
    """Whether the run is a baseline with a random input layer (which moves every eigenvalue of the closed loop)."""
    return d["snap"].get("reservoir", {}).get("input_layer") == "random"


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


def maxima_of(d):
    """The maxima of the rank-1 attractor at every grid point of a run: {x: {'rank1': (label, values)}}."""
    out = {}
    for q in d["maxima"]:
        if q["source"] != "rank1":  # the rank-1 attractor's maxima only
            continue
        v = np.atleast_1d(q["values"]) if q["values"] is not None else np.zeros(0)
        out.setdefault(round(float(q["x"]), 6), {})[q["source"]] = (q["label"], v)
    return out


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


def other_stable(d, ylim, section):
    """The RC's stable, unsaturated fixed points that are neither the origin nor of the mirror pair (e.g. the members of a pair the
    census does not name C+-, being too asymmetric), within the axis. [(x, height)]."""
    saturation = saturation_limit(d)
    return [
        (f["x"], height(readout(f), section))
        for f in d["fps"]
        if f["stable"]
        and f["saturation"] <= saturation
        and f["class"] not in ("origin", "mirror pair")
        and ylim[0] <= height(readout(f), section) <= ylim[1]
    ]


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
    """Where a run's events are marked along the sweep (its events.json): the homoclinic explosion (the middle of the first
    interval where the origin's unstable branch starts to go over to the other side), the onset of chaos (the first grid point
    whose rank-1 attractor is chaotic) and the Hopf points; an event the run lacks is left out. For the target, these are read
    by the procedure that reads the RC's, so the two compare on one footing: its chaos is read a little below the 24.06 at which
    the chaotic set starts to attract, because just below 24.06 the chaos is a transient that outlives the long-transient test
    (classifier.json)."""
    marks = []
    hom = ev.get("homoclinic") or []
    if hom:
        marks.append(0.5 * (hom[0][0] + hom[0][1]))
    if ev.get("chaos_from") is not None:
        marks.append(float(ev["chaos_from"]))
    marks += sorted({float(v) for v in ev.get("hopf") or []})
    return marks


def event_digits(d):
    """The decimals the events of a run are written with in a legend: one more than its grid step has (0.1 and 0.25: 2;
    0.0005: 4)."""
    xs = np.unique([p["x"] for p in d["points"]])
    step = float(np.min(np.diff(xs))) if xs.size > 1 else 0.1
    return max(2, int(round(-np.log10(step))) + 1)


def events_text(ev, separatrix, digits=2):
    """The RC's events as one legend entry, to ``digits`` decimals (:func:`event_digits`); the homoclinic explosion (the separatrix
    method's reading) when ``separatrix``. Hopf points closer than the last decimal are written as one."""
    hop = ev.get("hopf") or []
    hom = (ev.get("homoclinic") or []) if separatrix else []
    parts = []
    if hom:
        parts.append(f"homoclinic {0.5 * (hom[0][0] + hom[0][1]):.{digits}f}")
    parts.append(f"chaos from {'none' if ev.get('chaos_from') is None else format(ev['chaos_from'], 'g')}")
    parts.append(
        "Hopf "
        + (
            "none"
            if not hop
            else (
                f"{np.mean(hop):.{digits}f}"
                if np.ptp(hop) < 10.0**-digits
                else "/".join(f"{v:.{digits}f}" for v in hop)
            )
        )
    )
    return ", ".join(parts)
