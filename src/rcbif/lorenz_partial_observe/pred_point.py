"""Fig. 3, one prediction point: the mixture of the two training-point models at rho(s) = rho_A + s (rho_B - rho_A), and the walk
over the grid.

At every grid point the loop ``(1 - s) Phi_A + s Phi_B`` is measured by the one procedure of the repository
(:func:`rcbif.multistart.measure_point`): Newton for the fixed points from the equilibrium seeds, a batched rollout from the
training starts and from the unstable directions of every fixed point, the grouping of the tails into attractors, the
reading of each (settling, extensions, Lyapunov exponents, the classifier on the maxima of x) and their ranking -- rank 1
is the most complex attractor reached from the data, the others coexist with it. The grid point's label is the rank-1
label. The point also carries the |x| maxima on each attractor and its representative orbit; the target at a rho
(:func:`truth_at`: its maxima and, on a coarser grid, its exponents) is the other half of what the bifurcation figure draws.

The sweep (:func:`sweep_pair`) walks away from the training points: down from rho_A and up from rho_A, and can stop a direction
at the first grid point outside [rho_A, rho_B] where nothing bounded is left (every orbit diverged).
"""

from __future__ import annotations

import numpy as np

from rcbif import multistart
from rcbif.closed_loop import CloopMix
from rcbif.lorenz_partial_observe.return_map import tent_distance, xmax_series
from rcbif.lorenz_partial_observe.setup import Setup
from rcbif.run_reservoir import even_rows, listen_seed


def truth_shape(setup: Setup, rho, total_tu):
    """The target's |x| maxima over ``long_tail`` steps of the attractor at rho (after the transient) and its lambda_1
    (``total_tu``)."""
    traj = setup.attractor_record(rho, setup.records["long_tail"])
    return {
        "xmax": xmax_series(traj[:, 0]).tolist(),
        "lambda1": setup.true_lyapunov(rho, traj[-1], total_tu=total_tu)[0],
    }


def truth_at(setup: Setup, rho, lyap, total_tu):
    """The target at rho over one window of the sweep (``rollout_steps`` samples, the tail after ``rollout_transient`` kept): an
    x series (the attractor after its transient, or the transient from the attractor start), the |x| maxima of the invariant set
    that orbit reaches (the attractor's maxima over the window, or the single value |x| of C+-), and its three Lyapunov
    exponents: the Benettin routine over ``total_tu`` on the attractor (only when ``lyap``), the real parts of the eigenvalues
    of J(C+-) (J(0) below the pitchfork) at an equilibrium."""
    n, keep_from = setup.windows.rollout_steps, setup.windows.rollout_transient
    rec = setup.attractor_record(rho, n)
    if setup.on_attractor(rec[:, 0]):
        return {
            "x": rec[keep_from:, 0],
            "kind": "attractor",
            "xmax": xmax_series(rec[:, 0]),
            "les": setup.true_lyapunov(rho, rec[-1], total_tu=total_tu) if lyap else None,
        }
    x = setup.trajectory(rho, setup.attractor_start, n)[:, 0]
    ev = np.linalg.eigvals(
        setup.system(rho).jacobian(setup.equilibria(rho)["C+"])
    )  # the origin at and below the pitchfork
    return {
        "x": x,
        "kind": "transient",
        "xmax": np.array([abs(rec[-1, 0])]),
        "les": sorted((float(v) for v in ev.real), reverse=True),
    }


# ------------------------------------------------------------------------------------------------------- one grid point
def invariant_maxima(label, tail, fp_x=None):
    """|x| maxima on an attractor from its representative tail (the tail read by the procedure, after any extension): the fixed
    point's |x| for 'fixed point', the maxima over the whole tail for 'chaotic' / 'torus', the maxima of the last third of the
    tail for 'period-k' / 'unresolved'."""
    tail = np.asarray(tail, float).ravel()
    if label == "fixed point":
        return np.array([abs(float(fp_x)) if fp_x is not None else abs(tail[-1])])
    elif label in ("chaotic", "torus"):
        return xmax_series(tail)
    elif label.startswith("period-") or label == "unresolved":
        return xmax_series(tail[-(tail.size // 3) :])
    else:
        raise ValueError(f"an attractor's label: {label!r}")


def fp_entry(f):
    """A fixed point of the census as a row: x, which equilibrium it stands for (the census's name), stability, multipliers."""
    mu = np.asarray(f["multipliers"])
    mu = mu[np.argsort(-np.abs(mu))][:3]
    mp = mu[np.abs(mu.imag) > 1e-9]
    return {
        "x": float(np.atleast_1d(f["readout"])[0]),
        "eq": f["class"],
        "stable": bool(f["stable"]),
        "saturation": float(f["saturation"]),
        "pair": [float(abs(mp[0])), float(abs(np.angle(mp[0])))] if mp.size else None,
        "mods": [float(v) for v in np.abs(mu)],
    }


def measure_point(setup: Setup, res, WA, WB, rA, rB, rho, starts, reach, truth_shapes):
    """The loop (1 - s) Phi_A + s Phi_B at rho(s) = rho, measured from the training ``starts`` by :func:`rcbif.multistart.measure_point`
    with the setup's windows, gates and long-transient test (a chaos its orbits leave is not an attractor). Newton starts from
    the origin of state space, four of the starts, and the states the reservoir reaches by listening to the x of each of the
    target's equilibria at rho (a constant input). The row carries what the figures draw -- the |x| maxima on the rank-1 and
    rank-2 attractors and their orbits -- and, at the rho of ``truth_shapes``, the distance of the rank-1 attractor's return map
    from the target's."""
    s = (rho - rA) / (rB - rA)
    th = setup.thresholds()
    loop = CloopMix(res, [WA, WB], [1.0 - s, s], dt=setup.dt, reach=reach)
    starts = np.asarray(starts, float)
    seeds = [np.zeros(loop.size)]
    seeds += list(even_rows(starts, min(4, len(starts))))
    seeds += [listen_seed(res, x, setup.records["warm_attractor"]) for x in setup.equilibrium_xs(rho)]

    def namer(readout, others):
        return setup.which_equilibrium(readout, rho)

    out = multistart.measure_point(
        loop,
        starts,
        setup.windows,
        th,
        setup.channel,
        seeds,
        namer=namer,
        keep_tails=2,
        transient_steps=setup.transient_steps,
    )
    point, atts, fps, tails = out["point"], out["attractors"], out["fixed_points"], out["tails"]
    fp_rows = [fp_entry(f) for f in fps]
    row = {
        "rho": float(rho),
        "s": float(s),
        "label": point["rank1_label"],
        "n_starts": point["n_starts"],
        "n_diverged": point["n_diverged"],
        "n_saturated": point["n_saturated"],
        "n_attractors": point["n_attractors"],
        "attractors": [
            {
                "rank": k + 1,
                "label": a["label"],
                "lambda1": a.get("lambda1"),
                "lambda2": a.get("lambda2"),
                "lambda3": a.get("lambda3"),
                "period": a.get("period"),
                "n_orbits": a.get("n_orbits"),
                "started_from": a.get("started_from"),
                "n_extensions": a.get("n_extensions"),
                "fixed_point_class": a.get("fixed_point_class"),
                "amplitude": a.get("amplitude"),
            }
            for k, a in enumerate(atts)
        ],
        "fixed_points": fp_rows,
        "moving_eigs": [[float(v.real), float(v.imag)] for v in res.moving_eigs((1.0 - s) * WA + s * WB)],
    }
    row["labels"] = [a["label"] for a in row["attractors"]] or [row["label"]]  # every attractor's label (rank order)
    key = next((k for k in truth_shapes if abs(rho - float(k)) < 1e-9), None)
    if key is not None and atts and atts[0]["label"] == "chaotic":
        # the return map of the rank-1 attractor over a long rollout from where its reading left it
        long = loop.rollout(np.asarray(atts[0]["end_state"], float)[None, :], setup.records["long_tail"])
        x = long["observations"][:, 0, :]
        left = long["diverged_at"] >= 0 or multistart.left_target(loop, x, long["final_states"][0], th, reach, 0.0)
        if left:
            row["tent" + key] = [float("nan"), 0.0]
        else:
            target_maxima = np.asarray(truth_shapes[key]["xmax"], float)
            row["tent" + key] = list(tent_distance(xmax_series(x[:, 0]), target_maxima, setup.classifier["return_map"]))
    xm = []
    for k, a in enumerate(atts[:2]):
        fp_x = None
        if a["label"] == "fixed point":
            near = [f for f in fp_rows if f["eq"] == a.get("fixed_point_class")]
            fp_x = min((f["x"] for f in near), key=lambda x: abs(x - tails[k][-1, 0]), default=None)
        xm.append(invariant_maxima(a["label"], tails[k][:, 0], fp_x))
    row["xmax"] = xm
    row["tails"] = [t[:, 0] for t in tails]
    return row


# ------------------------------------------------------------------------------------------------------------ the sweep
def sweep_pair(grid, rA, rB, point, mapper=None, batch=1, stop=True):
    """Measure ``point(rho)`` on the grid, walking away from the training points (down from rho_A, then up), ``batch`` points at a time
    through ``mapper`` (``map`` when None); a walk stops at the first grid point outside [rho_A, rho_B] where every orbit
    diverged (no bounded attractor left), and the points beyond it are dropped. Returns the rows sorted by rho."""
    mapper = map if mapper is None else mapper
    rows = {}
    g = np.asarray(grid, float)
    down = sorted(g[g <= rA + 1e-9], reverse=True)  # from rho_A downwards
    up = sorted(g[g > rA + 1e-9])  # above rho_A upwards
    for walk, outside in ((down, lambda r: r < rA - 1e-9), (up, lambda r: r > rB + 1e-9)):
        i = 0
        while i < len(walk):
            chunk = walk[i : i + max(1, int(batch))]
            got = list(mapper(point, chunk))
            halt = None
            for rho, row in zip(chunk, got):
                rows[rho] = row
                nothing_bounded = row["n_attractors"] == 0 and row["n_diverged"] > 0 and row["n_saturated"] == 0
                if stop and halt is None and outside(rho) and nothing_bounded:
                    halt = rho
            if halt is not None:
                for rho in chunk:
                    if (rho < halt - 1e-9) if walk is down else (rho > halt + 1e-9):
                        rows.pop(rho, None)
                break
            i += len(chunk)
    return [rows[r] for r in sorted(rows)]
