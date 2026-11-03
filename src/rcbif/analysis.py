"""Linear and nonlinear analysis of the closed loop: spectra, fixed points, Lyapunov exponents.

All functions take a :class:`~rcbif.readout.ClosedLoop` and a gain ``eps``,
except :func:`lyapunov_spectrum`, which takes any map with the Map interface
(the closed loop or the reference map) and is the one Lyapunov routine of the
repository.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rcbif.readout import ClosedLoop


# ---------------------------------------------------------------------------
# the spectrum of W_cl(eps): anchored and moving eigenvalues
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SpectralSplit:
    """The eps-independent pieces of the closed-loop spectrum.

    With the analytic input layer, V = range(W_in) is invariant under W_res, so
    the spectrum of W_cl(eps) splits into the D' eigenvalues of the reduced block
    ``a_block + eps * m_block`` (which move with eps) and the N - D' eigenvalues
    of W_res on the complement (which do not).
    """

    a_block: np.ndarray       # pinv(W_in) W_res W_in       (D' x D')
    m_block: np.ndarray       # W_out W_in                  (D' x D')
    anchored: np.ndarray      # the N - D' eigenvalues that never move
    invariance_residual: float


def spectral_split(loop: ClosedLoop) -> SpectralSplit:
    pinv = np.linalg.pinv(loop.w_in)
    a_block = pinv @ loop.w_res @ loop.w_in
    residual = float(np.linalg.norm(loop.w_res @ loop.w_in - loop.w_in @ a_block))
    anchored = loop.reservoir.anchored_eigenvalues if loop.reservoir is not None else np.empty(0)
    return SpectralSplit(a_block=a_block, m_block=loop.w_out @ loop.w_in, anchored=anchored,
                         invariance_residual=residual)


def moving_eigenvalues(split: SpectralSplit, eps: float) -> np.ndarray:
    return np.linalg.eigvals(split.a_block + float(eps) * split.m_block)


def match_branches(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Reorder ``current`` so that entry k continues branch k of ``previous`` (nearest neighbour)."""
    remaining = list(range(len(current)))
    order = []
    for value in previous:
        best = min(remaining, key=lambda j: abs(current[j] - value))
        order.append(best)
        remaining.remove(best)
    return np.asarray(current)[order]


# ---------------------------------------------------------------------------
# fixed points of the closed-loop map
# ---------------------------------------------------------------------------

def jacobian(loop: ClosedLoop, eps: float, state: np.ndarray, w_cl: np.ndarray | None = None) -> np.ndarray:
    """Jacobian of ``s -> tanh(W_cl s + b)`` at ``state``: diag(1 - tanh^2) W_cl."""
    w_cl = loop.matrix(eps) if w_cl is None else w_cl
    applied = np.tanh(w_cl @ np.asarray(state, float) + loop.bias)
    return (1.0 - applied ** 2)[:, None] * w_cl


def linear_fixed_point_guess(loop: ClosedLoop, eps: float, w_cl: np.ndarray | None = None) -> np.ndarray:
    """Newton seed from the linearised equation ``(I - W_cl) s = b``, rescaled into tanh's box."""
    w_cl = loop.matrix(eps) if w_cl is None else w_cl
    n = w_cl.shape[0]
    try:
        guess = np.linalg.solve(np.eye(n) - w_cl, loop.bias)
    except np.linalg.LinAlgError:
        return np.zeros(n)
    peak = float(np.max(np.abs(guess))) if np.all(np.isfinite(guess)) else np.inf
    if not np.isfinite(peak):
        return np.zeros(n)
    return guess * (0.9 / peak) if peak >= 0.9 else guess


def fixed_point(loop: ClosedLoop, eps: float, guess: np.ndarray, w_cl: np.ndarray | None = None,
                tol: float = 1e-12, max_iter: int = 200) -> dict:
    """Damped Newton iteration for ``tanh(W_cl s + b) = s`` from ``guess``.

    Newton rather than iteration of the map, so unstable fixed points can be
    followed through their bifurcations. Returns the state, whether it
    converged, and the residual.
    """
    w_cl = loop.matrix(eps) if w_cl is None else w_cl
    n = w_cl.shape[0]
    eye = np.eye(n)
    state = np.asarray(guess, float).copy()
    residual = np.inf
    for iteration in range(1, max_iter + 1):
        applied = np.tanh(w_cl @ state + loop.bias)
        f = applied - state
        residual = float(np.max(np.abs(f)))
        if residual < tol:
            return {"state": state, "converged": True, "residual": residual, "iterations": iteration}
        jac = (1.0 - applied ** 2)[:, None] * w_cl - eye
        try:
            delta = np.linalg.solve(jac, -f)
        except np.linalg.LinAlgError:
            break
        step = 1.0
        for _ in range(30):                      # damping: accept only a decrease of the residual
            trial = state + step * delta
            trial_f = np.tanh(w_cl @ trial + loop.bias) - trial
            if np.all(np.isfinite(trial_f)) and np.max(np.abs(trial_f)) < residual:
                break
            step *= 0.5
        else:
            break
        state = trial
    return {"state": state, "converged": False, "residual": residual, "iterations": max_iter}


def state_saturation(state: np.ndarray, threshold: float = 0.99) -> float:
    """Fraction of reservoir units pinned at tanh's rails (|s| > threshold)."""
    return float(np.mean(np.abs(state) > threshold))


def find_fixed_points(loop: ClosedLoop, eps: float, seeds: list[np.ndarray],
                      w_cl: np.ndarray | None = None, merge_tol: float = 1e-6) -> list[dict]:
    """Every distinct fixed point Newton reaches from ``seeds``, with its multipliers.

    Each entry carries the reservoir state, the readout, the multipliers (eigenvalues
    of the Jacobian), their largest modulus, and the saturation of the state.
    """
    w_cl = loop.matrix(eps) if w_cl is None else w_cl
    found: list[dict] = []
    for seed in seeds:
        fp = fixed_point(loop, eps, seed, w_cl=w_cl)
        if not fp["converged"]:
            continue
        state = fp["state"]
        if any(np.linalg.norm(state - f["state"]) < merge_tol for f in found):
            continue
        mu = np.linalg.eigvals(jacobian(loop, eps, state, w_cl=w_cl))
        found.append({"state": state, "readout": loop.readout(state), "multipliers": mu,
                      "max_modulus": float(np.abs(mu).max()), "saturation": state_saturation(state)})
    return found


# ---------------------------------------------------------------------------
# Lyapunov exponents of the closed loop
# ---------------------------------------------------------------------------

LE_SKIP = 200        # map steps at the start of the window left out of the average (the frame is aligning)


def lyapunov_spectrum(model, eps: float, state: np.ndarray, count: int = 3, steps: int = 4000,
                      w_cl: np.ndarray | None = None) -> dict:
    """Benettin QR along the orbit of a map from ``state``: the leading ``count`` exponents.

    ``model`` is anything with the Map interface (``apply``, ``tangent``, ``dt``,
    ``size``): the closed loop :class:`~rcbif.readout.ClosedLoop` or the reference
    map :class:`~rcbif.reference_map.ReferenceMap`; the routine is the same for both,
    so the predictor's exponents and the target's are one measurement.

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
        for t in range(steps):                                   # pass 1: the orbit
            states[t + 1] = model.apply(states[t], eps, w_cl)
            if not alive(states[t + 1]):
                return nan
        frame = np.eye(n, count)
        logs = np.zeros(count)
        for t in range(steps):                                   # pass 2: QR along it
            _, pushed = model.tangent(states[t], frame, eps, w_cl)
            frame, r = np.linalg.qr(pushed)
            if t >= LE_SKIP:
                logs += np.log(np.maximum(np.abs(np.diag(r)), 1e-300))
    per_step = logs / (steps - LE_SKIP)
    return {"per_step": per_step.tolist(), "per_time": (per_step / model.dt).tolist(),
            "valid": True, "end_state": states[-1]}
