"""Fig. 2, the bifurcation curves of the plane: the target's Hopf curves of P2 and P1, its fold and its Zero-Hopf point, analytic
(:func:`analytic_curves`), and the Hopf crossings of P2 and P1 read off the census of a plane run (:func:`census_crossings`).
"""

from __future__ import annotations

import numpy as np

from rcbif.systems import Rossler


def pair_real_part(a, c, which, b):
    """The real part of the complex pair of the target's Jacobian at P1 / P2 (nan when the equilibrium or the pair does not exist)."""
    system = Rossler(a=float(a), b=float(b), c=float(c))
    eq = system.equilibria().get({"P2": "inner", "P1": "outer"}[which])
    if eq is None:
        return np.nan
    ev = np.linalg.eigvals(system.jacobian(eq))
    cp = ev[np.abs(ev.imag) > 1e-12]
    return float(cp.real.max()) if cp.size else np.nan


def analytic_curves(b, a_range=(0.02, 0.40), c_range=(0.1, 12.0), dc=0.01):
    """The target's Hopf curves of P2 and P1 (a(c), from the zero of the real part of the complex pair, bracketed on a fine a grid and
    refined by bisection), the fold c = 2 sqrt(a b) and the Zero-Hopf point (b, 2b)."""
    from scipy.optimize import brentq

    out = {
        "fold": [[float(a), float(2.0 * np.sqrt(a * b))] for a in np.linspace(a_range[0], a_range[1], 200)],
        "zero_hopf": [b, 2.0 * b],
    }
    ag = np.linspace(0.001, 0.6, 1200)
    for which in ("P2", "P1"):
        pts = []
        for c in np.arange(c_range[0], c_range[1] + 1e-9, dc):
            f = np.array([pair_real_part(a, c, which, b) for a in ag])
            for k in np.flatnonzero(np.isfinite(f[:-1]) & np.isfinite(f[1:]) & (np.sign(f[:-1]) != np.sign(f[1:]))):
                pts.append(
                    [float(brentq(lambda a: pair_real_part(a, c, which, b), ag[k], ag[k + 1], xtol=1e-10)), float(c)]
                )
        out[f"hopf_{which}"] = pts
    return out


def census_crossings(rows, which):
    """Where the census's complex pair of P1 / P2 crosses the unit circle along a, row by row in c (linear interpolation of |mu| between
    two neighbouring points of the grid -- one step of a apart -- where the entry is found): the model's Hopf curve, as (a, c)
    points."""
    a_values = sorted({round(float(r["a"]), 6) for r in rows})
    step = min(a1 - a0 for a0, a1 in zip(a_values[:-1], a_values[1:]))  # the grid's step of a
    by_c = {}
    for r in rows:
        if r.get(f"{which}_found") in (True, "True") and r.get(f"{which}_pair_mod") not in (None, ""):
            by_c.setdefault(round(float(r["c"]), 6), []).append((float(r["a"]), float(r[f"{which}_pair_mod"])))
    pts = []
    for c, lst in sorted(by_c.items()):
        lst.sort()
        for (a0, m0), (a1, m1) in zip(lst[:-1], lst[1:]):
            if (m0 - 1.0) * (m1 - 1.0) < 0 and a1 - a0 < 1.5 * step:
                pts.append([a0 + (1.0 - m0) * (a1 - a0) / (m1 - m0), c])
    return pts
