"""Fig. 2, one prediction point of the (a, c) plane, read by the one procedure (:func:`rcbif.multistart.measure_point`).

* :func:`measure_truth_point`: the target at (a, c), from states of its record (where the record leaves, only the census of
  the equilibria is taken, and the label is 'fixed point' if one of them is stable, else 'diverged');
* :class:`Triangle`: the three training-point models (one readout each from its record; the reservoir and the input layer
  shared) and their mixture s' = sum_k w_k(a, c) tanh((A + W_in W_k) s + b), sum_k w_k = 1, w_k = 1 at vertex k (barycentric
  weights); :func:`measure_mixture_point` reads it at (a, c) from states evenly spread over each vertex's training states, the
  same number from every vertex (``starts_per_vertex``);
* the fixed points are named by the target's equilibria (:func:`namer`): P1 (outer, x near c) and P2 (inner, the one the
  attractor winds around); :func:`fixed_point_summary` is the census entry standing for one of them, with its stability and
  multipliers (the Hopf curves of the plane are where the complex pair crosses the unit circle).
"""

from __future__ import annotations

import numpy as np

from rcbif import multistart
from rcbif.closed_loop import CloopMix
from rcbif.reference_map import ReferenceMap
from rcbif.rossler_full_observe import train_point
from rcbif.rossler_full_observe.setup import Setup
from rcbif.run_reservoir import even_rows, listen_seed, reach_of
from rcbif.systems import stable_equilibria


def namer(setup: Setup, a, c, reach):
    """Names a fixed point of a model of the point (a, c) by the target's equilibrium it stands for: 'P2' (inner), 'P1' (outer),
    or 'other'. An equilibrium's name goes to one fixed point only: the nearest to it, if nearer than ``equilibrium_fraction`` of the reach
    (near the fold, where P1 and P2 are close, each still gets its own)."""
    eq = setup.system(a, c).equilibria()  # none before the saddle-node c^2 = 4ab

    def name(readout, others):
        r = np.asarray(readout, float)
        for nm, key in (("P2", "inner"), ("P1", "outer")):
            if key not in eq:
                continue
            distance = float(np.linalg.norm(r - eq[key]))
            nearest = all(float(np.linalg.norm(np.asarray(o, float) - eq[key])) >= distance for o in others)
            if distance < setup.th.equilibrium_fraction * reach and nearest:
                return nm
        return "other"

    return name


def fixed_point_summary(fps, name):
    """The census entry named ``name`` (P1 / P2): found, stable, the modulus and argument of its complex pair and its real multiplier
    (the three multipliers of largest modulus; for a loop these are the moving ones), and its readout."""
    cand = [f for f in fps if f["class"] == name]
    if not cand:
        return {f"{name}_found": False}
    f = cand[0]
    mu = np.asarray(f["multipliers"])
    mu = mu[np.argsort(-np.abs(mu))][:3]
    cp = mu[np.abs(mu.imag) > 1e-9]
    re = mu[np.abs(mu.imag) <= 1e-9]
    r = np.atleast_1d(f["readout"])
    return {
        f"{name}_found": True,
        f"{name}_stable": bool(f["stable"]),
        f"{name}_pair_mod": float(np.abs(cp[0])) if cp.size else None,
        f"{name}_pair_arg": float(abs(np.angle(cp[0]))) if cp.size else None,
        f"{name}_real": float(re.real[np.argmax(np.abs(re))]) if re.size else None,
        f"{name}_x": float(r[0]),
        f"{name}_y": float(r[1]),
        f"{name}_z": float(r[2]),
    }


def point_row(out, a, c):
    """One measured point: the rank-1 / rank-2 reading, the counts and the P1 / P2 census entries; and, separately, the rank-1
    attractor's end state (for the long sections), the x maxima of its tail (for the bifurcation diagrams) and the tail itself, in
    (x, y, z) (for the panels of the orbits; None where no orbit settled)."""
    p = out["point"]
    row = {
        "a": float(a),
        "c": float(c),
        "label": p["rank1_label"],
        "period": p.get("rank1_period"),
        "lambda1": p.get("rank1_lambda1"),
        "lambda2": p.get("rank1_lambda2"),
        "lambda3": p.get("rank1_lambda3"),
        "rank2_label": p.get("rank2_label"),
        "n_attractors": p["n_attractors"],
        "n_starts": p["n_starts"],
        "n_diverged": p["n_diverged"],
        "n_extensions": p.get("rank1_n_extensions"),
        **fixed_point_summary(out["fixed_points"], "P2"),
        **fixed_point_summary(out["fixed_points"], "P1"),
    }
    end = out["attractors"][0].get("end_state") if out["attractors"] else None
    sec = out["section"]
    tail = out["tails"][0] if out["tails"] else None
    return row, end, sec, tail


def measure_truth_point(setup: Setup, a, c):
    u = train_point.record(setup, a, c)
    if u is None:
        fps = ReferenceMap(system=setup.system(a, c), dt=setup.dt, substeps=setup.substeps, reach=1.0).fixed_points()
        nm = namer(setup, a, c, 1.0)
        for f in fps:
            f["class"] = nm(f["readout"], [g["readout"] for g in fps if g is not f])
            f["stable"] = bool(f["max_modulus"] < 1.0)
        # a stable equilibrium the record does not reach is the point's attractor
        stable = [f for f in fps if f["stable"]]
        row = {
            "a": float(a),
            "c": float(c),
            "label": "fixed point" if stable else "diverged",
            "n_attractors": len(stable),
            "record": "leaves",
            **fixed_point_summary(fps, "P2"),
            **fixed_point_summary(fps, "P1"),
        }
        return row, None, np.zeros(0), None
    w, n = setup.warm, setup.rows
    train = u[w : w + n]
    reach = reach_of(train)
    ref = ReferenceMap(
        system=setup.system(a, c),
        dt=setup.dt,
        substeps=setup.substeps,
        reach=reach,
        training_series=train,
    )
    out = multistart.measure_point(
        ref,
        even_rows(train, setup.n_starts),
        setup.windows,
        setup.th,
        setup.channel,
        [],  # no seeds: the target's fixed points are its equilibria
        namer=namer(setup, a, c, reach),
        keep_tails=1,
    )
    return point_row(out, a, c)


class Triangle:
    """The three vertex models and their barycentric mixture (see the module docstring)."""

    def __init__(self, setup: Setup, res, vertices):
        self.setup = setup
        self.res = res
        self.vertices = np.asarray(vertices, float)
        n = setup.rows
        W, S, T, reach, rows = [], [], [], [], []
        for a, c in self.vertices:
            u = train_point.record(setup, a, c)
            if u is None:
                raise ValueError(f"the record of the vertex ({a}, {c}) leaves")
            w_out, fit, Sv, Tv, info = train_point.train(setup, res, u)
            W.append(w_out)
            S.append(Sv[:n])
            T.append(Tv[:n])
            reach.append(reach_of(Tv[:n]))
            rows.append({"a": float(a), "c": float(c), "fit": fit, "reach": reach[-1], "readout": info})
        self.W = W
        self.S = np.vstack(S)
        self.T = np.vstack(T)
        self.reach = float(max(reach))
        self.vertex_rows = rows
        # the same number of starts from every vertex: evenly spread over each vertex's training states
        self.starts = np.vstack([even_rows(s, setup.starts_per_vertex) for s in S])
        self._M = np.array([self.vertices[:, 0], self.vertices[:, 1], np.ones(3)])

    def weights(self, a, c):
        return np.linalg.solve(self._M, np.array([float(a), float(c), 1.0]))

    def loop(self, a, c):
        return CloopMix(
            self.res,
            self.W,
            self.weights(a, c),
            dt=self.setup.dt,
            reach=self.reach,
            training_series=self.T,
        )

    def w_out(self, a, c):
        w = self.weights(a, c)
        return sum(wk * Wk for wk, Wk in zip(w, self.W))

    def moving_eigs(self, a, c):
        """The three eigenvalues of A + W_in W_out(a, c) that training moves (W_out(a, c) = sum_k w_k W_k): the root locus."""
        return self.res.moving_eigs(self.w_out(a, c))


def measure_mixture_point(tri, a, c):
    """The triangle's mixture at (a, c), read by the one procedure from the training starts. Newton starts from the origin of state
    space, four of the starts, and the states the reservoir reaches by listening to each of the target's equilibria at (a, c) (a
    constant input, for the records' warm-up length). An orbit has left the target outside the box of the target's own record at
    (a, c) (from the records' start, the rows after the warm-up), widened by ``target_margin``. Where that record leaves but an
    equilibrium of the target is stable (a fixed point the record does not reach, just above the fold), the box is that of the
    stable equilibria, widened by ``target_margin`` of the training data's reach at least; where it leaves and none is stable
    (the target has nothing bounded there: below its fold, or past its Hopf curves), the box of the training data, the records at
    the triangle's vertices, widened by ``target_margin`` (:class:`rcbif.multistart.TargetBounds`). Orbits also start from the
    states the reservoir reaches by listening to each of the target's stable equilibria at (a, c)."""
    setup = tri.setup
    loop = tri.loop(a, c)
    u = train_point.record(setup, a, c)
    stable = stable_equilibria(setup.system(a, c))
    if u is not None:  # the target's record: its box
        bounds = multistart.TargetBounds([u[setup.warm :]], setup.th.target_margin)
    elif stable:  # the record leaves, a stable equilibrium does not: its neighbourhood
        bounds = multistart.TargetBounds([np.array(stable)], setup.th.target_margin, floor=tri.reach)
    else:  # the record leaves and no equilibrium is stable, the target has nothing bounded here: the training data's box
        bounds = multistart.TargetBounds([tri.T], setup.th.target_margin)
    seeds = [np.zeros(loop.size)]
    seeds += list(even_rows(tri.starts, min(4, len(tri.starts))))
    seeds += [listen_seed(tri.res, v, setup.warm) for v in setup.system(a, c).equilibria().values()]
    out = multistart.measure_point(
        loop,
        tri.starts,
        setup.windows,
        setup.th,
        setup.channel,
        seeds,
        namer=namer(setup, a, c, tri.reach),
        keep_tails=1,
        bounds=bounds,
        eq_starts=[listen_seed(tri.res, v, setup.warm) for v in stable],
    )
    row, end, sec, tail = point_row(out, a, c)
    w = tri.weights(a, c)
    row.update(
        w0=float(w[0]),
        w1=float(w[1]),
        w2=float(w[2]),
        sum_abs_w=float(np.abs(w).sum()),
        inside=bool(np.all(w >= -1e-12)),
    )
    return row, end, sec, tail
