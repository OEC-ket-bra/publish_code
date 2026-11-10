"""Nonlinear analysis of a map: fixed points by Newton, and Lyapunov exponents.

Every routine takes a model with the Map interface (``apply``, ``tangent``, ``readout``, ``size``, ``dt``; see
:mod:`rcbif.closed_loop`), the gain ``eps`` and the matrix ``w_cl`` its ``apply`` / ``tangent`` take (both ignored by a
mixture): the closed loops :class:`~rcbif.closed_loop.CloopEps` and :class:`~rcbif.closed_loop.CloopMix`, and for the Jacobian
and the exponents also the target's map :class:`~rcbif.reference_map.ReferenceMap`. There is one Newton and one Benettin
routine in the repository. Where Newton starts from is the experiment's choice: the parts of a list of seeds are at the end
of the fixed-point section, each experiment writes its own list.
"""

from __future__ import annotations

import numpy as np

AXIS_SEEDS = 10  # points along each coordinate axis of the observation, +-k * reach / 2 for k = 1 .. AXIS_SEEDS

# ---------------------------------------------------------------------------
# fixed points
# ---------------------------------------------------------------------------


def jacobian(model, eps: float, state: np.ndarray, w_cl: np.ndarray | None = None) -> np.ndarray:
    """The Jacobian of the map at ``state``: its tangent step applied to the identity."""
    return model.tangent(state, np.eye(model.size), eps, w_cl)[1]


def newton(
    model, eps: float, guess: np.ndarray, w_cl: np.ndarray | None = None, tol: float = 1e-12, max_iter: int = 200
):
    """Damped Newton for F(s) = s from ``guess``, F the map of ``model``: (state, converged, residual).

    Newton rather than iteration of the map, so unstable fixed points are found and can be followed through their
    bifurcations. Each step solves (DF - I) d = -(F(s) - s) and moves by d, halved (up to 30 times) until the residual
    max |F(s) - s| decreases; converged when the residual is below ``tol``.
    """
    eye = np.eye(model.size)
    state = np.asarray(guess, float).copy()
    residual = np.inf
    with np.errstate(all="ignore"):
        for _ in range(max_iter):
            applied, jac = model.tangent(state, eye, eps, w_cl)
            f = applied - state
            residual = float(np.max(np.abs(f)))
            if not np.isfinite(residual):
                return state, False, residual
            if residual < tol:
                return state, True, residual
            try:
                delta = np.linalg.solve(jac - eye, -f)
            except np.linalg.LinAlgError:
                return state, False, residual
            step = 1.0
            for _ in range(30):  # damping: accept only a decrease of the residual
                trial = state + step * delta
                trial_f = model.apply(trial, eps, w_cl) - trial
                if np.all(np.isfinite(trial_f)) and np.max(np.abs(trial_f)) < residual:
                    break
                step *= 0.5
            else:
                return state, False, residual
            state = trial
    return state, False, residual


def state_saturation(state: np.ndarray, threshold: float = 0.99) -> float:
    """Fraction of reservoir units pinned at tanh's rails (|s| > threshold)."""
    return float(np.mean(np.abs(state) > threshold))


def find_fixed_points(
    model, eps: float, seeds: list[np.ndarray], w_cl: np.ndarray | None = None, merge_tol: float = 1e-6
) -> list[dict]:
    """Every distinct fixed point Newton reaches from ``seeds`` (two closer than ``merge_tol`` in state space are one).

    Each entry carries the reservoir state, the readout, the multipliers (all eigenvalues of the Jacobian), their largest
    modulus, and the saturation of the state.
    """
    found: list[dict] = []
    for seed in seeds:
        state, converged, _ = newton(model, eps, seed, w_cl=w_cl)
        if not converged:
            continue
        if any(np.linalg.norm(state - f["state"]) < merge_tol for f in found):
            continue
        mu = np.linalg.eigvals(jacobian(model, eps, state, w_cl=w_cl))
        found.append(
            {
                "state": state,
                "readout": model.readout(state),
                "multipliers": mu,
                "max_modulus": float(np.abs(mu).max()),
                "saturation": state_saturation(state),
            }
        )
    return found


def leading_multipliers(multipliers: np.ndarray, count: int) -> np.ndarray:
    """The ``count`` multipliers of largest modulus, largest first."""
    mu = np.asarray(multipliers)
    return mu[np.argsort(-np.abs(mu))][:count]


# -- the parts of a list of Newton seeds (reservoir states)


def linear_seed(w_cl: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """The solution of the linearised equation (I - W_cl) s = b of one closed-loop matrix, rescaled into tanh's box."""
    n = w_cl.shape[0]
    try:
        guess = np.linalg.solve(np.eye(n) - w_cl, bias)
    except np.linalg.LinAlgError:
        return np.zeros(n)
    peak = float(np.max(np.abs(guess))) if np.all(np.isfinite(guess)) else np.inf
    if not np.isfinite(peak):
        return np.zeros(n)
    return guess * (0.9 / peak) if peak >= 0.9 else guess


def listen_seed(res, v, steps: int) -> np.ndarray:
    """The state of the reservoir ``res`` after listening to the constant input ``v`` (an equilibrium's observation) for
    ``steps`` steps from the zero state: the fixed point of the driven reservoir, s = tanh(A s + W_in v + b). A fixed point of
    the closed loop whose readout is v satisfies the same equation, so this is the loop's fixed point there if the model
    reproduces the equilibrium."""
    s = np.zeros(res.n)
    wu = res.W_in @ np.atleast_1d(np.asarray(v, float))
    for _ in range(int(steps)):
        s = np.tanh(res.A @ s + wu + res.b)
    return s


def pinv_seeds(w_out: np.ndarray, points) -> list[np.ndarray]:
    """For each observation in ``points``, the state of least norm whose readout it is, pinv(W_out) v, clipped into tanh's
    box. Of all the states with that readout it is the one nearest the origin of state space, not a state near the data."""
    pinv = np.linalg.pinv(w_out)
    return [np.clip(pinv @ np.atleast_1d(np.asarray(v, float)), -0.999, 0.999) for v in points]


def axis_points(n_outputs: int, reach: float, count: int = AXIS_SEEDS) -> list[np.ndarray]:
    """Observations along each coordinate axis, +-k * reach / 2 for k = 1 .. ``count`` (out to five times the reach)."""
    points = []
    for axis in range(n_outputs):
        for k in range(1, count + 1):
            for sign in (1.0, -1.0):
                v = np.zeros(n_outputs)
                v[axis] = sign * k * reach / 2.0
                points.append(v)
    return points


# ---------------------------------------------------------------------------
# Lyapunov exponents
# ---------------------------------------------------------------------------

LE_SKIP = 200  # map steps at the start of the window left out of the average (the frame is aligning)


def lyapunov_spectrum(
    model, eps: float, state: np.ndarray, count: int = 3, steps: int = 4000, w_cl: np.ndarray | None = None
) -> dict:
    """Benettin QR along the orbit of a map from ``state``: the leading ``count`` exponents.

    The routine is the same for the closed loops and the target's map, so the
    predictor's exponents and the target's are one measurement.

    Two passes. First the orbit: ``steps`` applications of the map from
    ``state``, stopping (result invalid) if it blows up or leaves the model's
    range. Then the tangent frame is carried along that stored orbit: at every
    step the Jacobian at the stored state is applied to the frame, the result
    is QR-factorised, and the logarithms of |R_ii| are accumulated from step
    ``LE_SKIP`` on. The exponents are returned per map step and per time unit
    (divided by dt), with the orbit's end state.
    """
    n = int(model.size)
    count = int(min(count, n))
    if steps <= LE_SKIP:
        raise ValueError(f"steps must exceed LE_SKIP = {LE_SKIP}")
    if w_cl is None and hasattr(model, "matrix"):
        w_cl = model.matrix(eps)
    limit = float(getattr(model, "blowup", np.inf))
    nan = {"per_step": [float("nan")] * count, "per_time": [float("nan")] * count, "valid": False}

    def alive(x):
        return bool(np.all(np.isfinite(x)) and np.max(np.abs(x)) <= limit)

    states = np.empty((steps + 1, n))
    states[0] = np.asarray(state, float)
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(steps):  # pass 1: the orbit
            states[t + 1] = model.apply(states[t], eps, w_cl)
            if not alive(states[t + 1]):
                return nan
        frame = np.eye(n, count)
        logs = np.zeros(count)
        for t in range(steps):  # pass 2: QR along it
            _, pushed = model.tangent(states[t], frame, eps, w_cl)
            frame, r = np.linalg.qr(pushed)
            if t >= LE_SKIP:
                logs += np.log(np.maximum(np.abs(np.diag(r)), 1e-300))
    per_step = logs / (steps - LE_SKIP)
    return {
        "per_step": per_step.tolist(),
        "per_time": (per_step / model.dt).tolist(),
        "valid": True,
        "end_state": states[-1],
    }
