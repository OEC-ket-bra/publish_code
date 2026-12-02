"""Nonlinear analysis of a map: fixed points by Newton, where a multiplier crosses the unit circle along a grid, the branches of
fixed points along a parameter with their fold and Hopf points, and Lyapunov exponents.

The routines for fixed points and exponents take a model with the Map interface (``apply``, ``tangent``, ``readout``,
``size``, ``dt``; see :mod:`rcbif.closed_loop`): the closed loops :class:`~rcbif.closed_loop.CloopEps` and :class:`~rcbif.closed_loop.CloopMix`,
and for the Jacobian and the exponents also the target's map :class:`~rcbif.reference_map.ReferenceMap`. The routines for a
branch take a family of maps as one function (see that section). There is one Newton (:func:`newton`, for any system of
equations) and one Benettin routine in the repository. Where Newton starts from is the experiment's choice: each experiment
writes its own list of seeds (the origin of state space, training states, and the states the reservoir reaches by listening to
the target's equilibria, :func:`rcbif.run_reservoir.listen_seed`).
"""

from __future__ import annotations

import numpy as np

from rcbif.closed_loop import state_saturation

MERGE_TOL = 1e-6  # two fixed points closer than this (state space) are one (every census in the repository)
# a fixed point is found when its residual max |F(s) - s| is below this. Fine enough that the points Newton reaches from different
# seeds for one fixed point lie within MERGE_TOL of each other even where a multiplier is near 1 (next to a pitchfork); at 1e-10
# they do not, and the copies are counted as fixed points of their own
FIXED_POINT_TOL = 1e-12
# a multiplier whose imaginary part is at most this in size is real (the fold's); above it, one of a complex pair (the Hopf point's)
REAL_IMAG = 1e-9
# Newton's iterations for one step along a branch: a step that has not converged within them is tried again at half the arclength
BRANCH_NEWTON_ITER = 20

# ---------------------------------------------------------------------------
# fixed points
# ---------------------------------------------------------------------------


def jacobian(model, state: np.ndarray) -> np.ndarray:
    """The Jacobian of the map at ``state``: its tangent step applied to the identity."""
    return model.tangent(state, np.eye(model.size))[1]


def newton(system, guess: np.ndarray, tol: float = 1e-12, max_iter: int = 200):
    """Damped Newton for G(y) = 0 from ``guess``: (y, converged, residual).

    ``system(y)`` returns G(y) and its Jacobian DG(y). Each step solves DG d = -G and moves by d, halved (up to 30 times)
    until the residual max |G| decreases; converged when the residual is below ``tol``.
    """
    y = np.asarray(guess, float).copy()
    with np.errstate(all="ignore"):
        g, dg = system(y)
        residual = float(np.max(np.abs(g)))
        for _ in range(max_iter):
            if not np.isfinite(residual):
                return y, False, residual
            if residual < tol:
                return y, True, residual
            try:
                delta = np.linalg.solve(dg, -g)
            except np.linalg.LinAlgError:
                return y, False, residual
            step = 1.0
            for _ in range(30):  # damping: accept only a decrease of the residual (nan is none)
                trial = y + step * delta
                trial_g, trial_dg = system(trial)
                trial_residual = float(np.max(np.abs(trial_g)))
                if trial_residual < residual:
                    break
                step *= 0.5
            else:
                return y, False, residual
            y, g, dg, residual = trial, trial_g, trial_dg, trial_residual
    # the last step's residual is judged too (the loop judges a residual only before the next step)
    return y, bool(np.isfinite(residual) and residual < tol), residual


def fixed_point(model, guess: np.ndarray, tol: float = FIXED_POINT_TOL, max_iter: int = 200):
    """Newton for a fixed point F(s) = s of the model's map from ``guess``: (state, converged, residual).

    Newton rather than iteration of the map, so unstable fixed points are found too. The system is G(s) = F(s) - s with
    the Jacobian DF - I.
    """
    eye = np.eye(model.size)

    def system(state):
        image, jac = model.tangent(state, eye)
        return image - state, jac - eye

    return newton(system, guess, tol, max_iter)


def find_fixed_points(model, seeds: list[np.ndarray], merge_tol: float = MERGE_TOL) -> list[dict]:
    """Every distinct fixed point Newton reaches from ``seeds`` (two closer than ``merge_tol`` in state space are one).

    Each entry carries the reservoir state, the readout, the multipliers (all eigenvalues of the Jacobian), their largest
    modulus, and the saturation of the state.
    """
    found: list[dict] = []
    for seed in seeds:
        state, converged, _ = fixed_point(model, seed)
        if not converged:
            continue
        if any(np.linalg.norm(state - f["state"]) < merge_tol for f in found):
            continue
        mu = np.linalg.eigvals(jacobian(model, state))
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


# ---------------------------------------------------------------------------
# a multiplier through the unit circle, read off a grid
# ---------------------------------------------------------------------------


def unit_crossings(points, step):
    """Where a modulus crosses 1 along a grid: ``points`` are (x, modulus) at the grid points where it is known, in increasing
    x. A crossing is read only between two neighbouring grid points (less than 1.5 ``step`` apart), by linear interpolation --
    never across a grid point where the modulus is not known."""
    return [
        x0 + (1.0 - m0) * (x1 - x0) / (m1 - m0)
        for (x0, m0), (x1, m1) in zip(points[:-1], points[1:])
        if (m0 - 1.0) * (m1 - 1.0) < 0 and x1 - x0 < 1.5 * step
    ]


# ---------------------------------------------------------------------------
# a branch of fixed points along one parameter, its fold and Hopf points
# ---------------------------------------------------------------------------
# A family of maps F(s; p) is given as one function ``family(state, p)`` that returns the image F(state; p) and the Jacobian
# DF(state; p) -- for a closed loop built at the parameter p, ``lambda s, p: loop_at(p).tangent(s, np.eye(n))``; with two
# parameters, ``family(state, p, q)``. The other derivatives Newton's matrices need (dF/dp, d(DF)/dp, the second derivative of
# F along a vector) are central differences of that function, below. They enter only Newton's matrices: the equations are
# evaluated without them, so a solution is accurate to Newton's tolerance, not to the differences' error.

# the step of the central differences: in a parameter, and along a vector of state space as a multiple of that vector (the
# vectors are eigenvectors scaled against a reference, not unit vectors: the step in state space is this times their length)
DIFFERENCE_STEP = 1e-6


def parameter_derivatives(family, state: np.ndarray, parameters: np.ndarray, which: int):
    """dF/dp and d(DF)/dp at (state, parameters), p the parameter number ``which``."""
    step = np.zeros(len(parameters))
    step[which] = DIFFERENCE_STEP
    image_above, jac_above = family(state, *(parameters + step))
    image_below, jac_below = family(state, *(parameters - step))
    return (image_above - image_below) / (2.0 * DIFFERENCE_STEP), (jac_above - jac_below) / (2.0 * DIFFERENCE_STEP)


def jacobian_derivative_along(family, state: np.ndarray, parameters: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """The matrix of d/ds (DF(s; p) v) at ``state`` for a fixed ``vector`` v. The second derivative is symmetric, so this is
    d/dt DF(state + t v; p) at t = 0."""
    jac_ahead = family(state + DIFFERENCE_STEP * vector, *parameters)[1]
    jac_behind = family(state - DIFFERENCE_STEP * vector, *parameters)[1]
    return (jac_ahead - jac_behind) / (2.0 * DIFFERENCE_STEP)


def continue_branch(
    family,
    state: np.ndarray,
    p: float,
    heading: float,
    window: tuple[float, float],
    first_step: float = 0.01,
    largest_step: float = 0.03,
    smallest_step: float = 1e-4,
    max_points: int = 2000,
    stop=None,
):
    """The branch of fixed points F(s; p) = s through the fixed point ``state`` at ``p``, by pseudo-arclength continuation.

    The unknown is y = (s, p). From a point y of the branch with unit tangent t, the next point y' at arclength h solves

        F(s'; p') - s' = 0,        t . (y' - y) = h

    by Newton from the predictor y + h t. The parameter is an unknown, so the branch is followed through a fold, where it
    turns back in p. It starts towards smaller p (``heading`` = -1) or larger (+1). h starts at ``first_step``, is halved
    when Newton fails and grows by 1.3 up to ``largest_step`` after a step. The branch ends before the first point whose p
    is outside ``window`` or for which ``stop(state, p)`` returns a reason (a string), when Newton fails at
    ``smallest_step``, or after ``max_points``.

    Returns the points and why the branch ended. A point is ``{"state", "parameter", "heading", "multipliers"}``:
    ``heading`` is the parameter's component of the unit tangent (its sign changes at a fold), ``multipliers`` all
    eigenvalues of DF.
    """
    n = state.size
    eye = np.eye(n)

    def bordered(y, last_row):
        """F - s at y = (s, p), and the matrix [[DF - I, dF/dp], [last_row]]."""
        image, jac = family(y[:n], y[n])
        matrix = np.empty((n + 1, n + 1))
        matrix[:n, :n] = jac - eye
        matrix[:n, n] = parameter_derivatives(family, y[:n], y[n:], 0)[0]
        matrix[n] = last_row
        return image - y[:n], matrix

    def tangent_at(y, previous):
        """The unit tangent of the branch at y, on the side of the tangent ``previous``: (DF - I) t_s + dF/dp t_p = 0."""
        t = np.linalg.solve(bordered(y, previous)[1], np.append(np.zeros(n), 1.0))
        return t / np.linalg.norm(t)

    def point(y, t):
        return {
            "state": y[:n],
            "parameter": float(y[n]),
            "heading": float(t[n]),
            "multipliers": np.linalg.eigvals(family(y[:n], y[n])[1]),
        }

    y = np.append(np.asarray(state, float), float(p))
    try:
        t = tangent_at(y, np.append(np.zeros(n), float(heading)))
    except np.linalg.LinAlgError:
        return [], "no tangent at the start"
    points = [point(y, t)]
    h = float(first_step)
    while len(points) < max_points:

        def system(y_next):
            residual, matrix = bordered(y_next, t)
            return np.append(residual, t @ (y_next - y) - h), matrix

        y_next, converged, _ = newton(system, y + h * t, max_iter=BRANCH_NEWTON_ITER)
        if not converged:
            h *= 0.5
            if h < smallest_step:
                return points, "Newton failed at the smallest step"
            continue
        if not window[0] <= y_next[n] <= window[1]:
            return points, "left the window"
        reason = None if stop is None else stop(y_next[:n], float(y_next[n]))
        if reason is not None:
            return points, reason
        try:
            t = tangent_at(y_next, t)
        except np.linalg.LinAlgError:
            return points, "no tangent"
        y = y_next
        points.append(point(y, t))
        h = min(1.3 * h, float(largest_step))
    return points, "max_points"


def bifurcation_point(
    family, state: np.ndarray, parameters, conditions, tol: float = 1e-12, max_iter: int = 50
) -> dict:
    """The point near (state, parameters) where a fixed point F(s; p) = s meets one condition per free parameter: Newton on the
    augmented system, the fixed-point equation with, for each of ``conditions``,

        "fold":  (DF - I) v = 0,           v0 . v = 1      (a multiplier is 1; the unknown v is its eigenvector)
        "hopf":  DF w = exp(i theta) w,    <w0, w> = 1     (a complex pair of multipliers lies on the unit circle -- for a
                                                           map, Neimark-Sacker; the unknowns are w = w_re + i w_im and theta)

    in the unknowns (s, parameters, the conditions' own). One parameter and ``["fold"]`` or ``["hopf"]``: the fold or the Hopf
    point of a branch (:func:`continue_branch`). Two parameters and both: a Zero-Hopf point. v0 and w0 are the unit
    eigenvectors of DF(state; parameters) Newton starts from: of the real multiplier nearest 1, and of the complex multiplier
    whose modulus is nearest 1 (theta starts at its argument); a multiplier is real when its imaginary part is at most
    ``REAL_IMAG`` in size.

    Returns ``{"state", "parameters", "angle", "converged", "residual"}``; ``angle`` is theta (None without "hopf").
    """
    n, m = state.size, len(conditions)
    parameters = np.asarray(parameters, float)
    eye = np.eye(n)
    failed = {"state": state, "parameters": parameters, "angle": None, "converged": False, "residual": np.inf}
    mu, vectors = np.linalg.eig(family(state, *parameters)[1])
    start, references, angle_at = [state, parameters], [], None
    for condition in conditions:
        if condition == "fold":  # among the real multipliers, the one nearest 1
            chosen = np.flatnonzero(np.abs(mu.imag) <= REAL_IMAG)
            if chosen.size == 0:
                return failed
            v0 = vectors[:, chosen[np.argmin(np.abs(mu[chosen] - 1.0))]].real
            v0 = v0 / np.linalg.norm(v0)
            references.append(v0)
            start.append(v0)
        # among the complex pairs (one of each: positive imaginary part), the one nearest the circle
        elif condition == "hopf":
            chosen = np.flatnonzero(mu.imag > REAL_IMAG)
            if chosen.size == 0:
                return failed
            k = chosen[np.argmin(np.abs(np.abs(mu[chosen]) - 1.0))]
            w0 = vectors[:, k] / np.linalg.norm(vectors[:, k])
            references.append(w0)
            start += [w0.real, w0.imag, [np.angle(mu[k])]]
            angle_at = sum(len(part) for part in start) - 1
        else:
            raise ValueError(f"unknown condition {condition!r} (fold or hopf)")

    def system(y):
        s, p = y[:n], y[n : n + m]
        image, jac = family(s, *p)
        d_image, d_jac = zip(*(parameter_derivatives(family, s, p, j) for j in range(m)))
        equations = [image - s]
        matrix = np.zeros((y.size, y.size))
        matrix[:n, :n] = jac - eye
        matrix[:n, n : n + m] = np.column_stack(d_image)
        row, col = n, n + m  # where the next condition's equations and unknowns begin
        for condition, reference in zip(conditions, references):
            if condition == "fold":
                v = y[col : col + n]
                equations += [jac @ v - v, [reference @ v - 1.0]]
                rows, cols = slice(row, row + n), slice(col, col + n)
                matrix[rows, :n] = jacobian_derivative_along(family, s, p, v)
                matrix[rows, n : n + m] = np.column_stack([dj @ v for dj in d_jac])
                matrix[rows, cols] = jac - eye
                matrix[row + n, cols] = reference
                row, col = row + n + 1, col + n
            elif condition == "hopf":
                w_re, w_im, theta = y[col : col + n], y[col + n : col + 2 * n], y[col + 2 * n]
                cos, sin = np.cos(theta), np.sin(theta)
                equations += [
                    jac @ w_re - (cos * w_re - sin * w_im),  # the real part of DF w - exp(i theta) w
                    jac @ w_im - (sin * w_re + cos * w_im),  # its imaginary part
                    [
                        reference.real @ w_re + reference.imag @ w_im - 1.0,
                        reference.real @ w_im - reference.imag @ w_re,
                    ],
                ]
                rows_re, rows_im = slice(row, row + n), slice(row + n, row + 2 * n)
                cols_re, cols_im, col_theta = slice(col, col + n), slice(col + n, col + 2 * n), col + 2 * n
                matrix[rows_re, :n] = jacobian_derivative_along(family, s, p, w_re)
                matrix[rows_re, n : n + m] = np.column_stack([dj @ w_re for dj in d_jac])
                matrix[rows_re, cols_re] = jac - cos * eye
                matrix[rows_re, cols_im] = sin * eye
                matrix[rows_re, col_theta] = sin * w_re + cos * w_im
                matrix[rows_im, :n] = jacobian_derivative_along(family, s, p, w_im)
                matrix[rows_im, n : n + m] = np.column_stack([dj @ w_im for dj in d_jac])
                matrix[rows_im, cols_re] = -sin * eye
                matrix[rows_im, cols_im] = jac - cos * eye
                matrix[rows_im, col_theta] = -cos * w_re + sin * w_im
                matrix[row + 2 * n, cols_re] = reference.real
                matrix[row + 2 * n, cols_im] = reference.imag
                matrix[row + 2 * n + 1, cols_re] = -reference.imag
                matrix[row + 2 * n + 1, cols_im] = reference.real
                row, col = row + 2 * n + 2, col + 2 * n + 1
            else:
                raise ValueError(f"unknown condition {condition!r} (fold or hopf)")
        return np.concatenate(equations), matrix

    y, converged, residual = newton(system, np.concatenate(start), tol, max_iter)
    return {
        "state": y[:n],
        "parameters": y[n : n + m],
        "angle": None if angle_at is None else float(y[angle_at]),
        "converged": converged,
        "residual": residual,
    }


# ---------------------------------------------------------------------------
# Lyapunov exponents
# ---------------------------------------------------------------------------

LE_SKIP = 200  # map steps at the start of the window left out of the average (the frame is aligning)


def lyapunov_spectrum(model, state: np.ndarray, count: int = 3, steps: int = 4000) -> dict:
    """Benettin QR along the orbit of a map from ``state``: the leading ``count`` exponents per map step and per time unit
    (divided by ``model.dt``), with the orbit's end state. The same routine for the closed loops and the target's map.

    Two passes. First the orbit: ``steps`` applications of the map from ``state``; the result is invalid (nan, ``valid``
    False) as soon as a state is not finite or exceeds ``model.blowup`` in absolute value in any component (the target's map:
    1e3; a closed loop has no ``blowup``, so only a state that is not finite stops it). Then the tangent frame is carried
    along the stored orbit: at every step the Jacobian at the stored state is applied to the frame, the result is
    QR-factorised, and the logarithms of |R_ii| are accumulated from step ``LE_SKIP`` on.
    """
    n = int(model.size)
    count = int(min(count, n))
    if steps <= LE_SKIP:
        raise ValueError(f"steps must exceed LE_SKIP = {LE_SKIP}")
    limit = float(getattr(model, "blowup", np.inf))
    nan = {"per_step": [float("nan")] * count, "per_time": [float("nan")] * count, "valid": False}

    def alive(x):
        return bool(np.all(np.isfinite(x)) and np.max(np.abs(x)) <= limit)

    states = np.empty((steps + 1, n))
    states[0] = np.asarray(state, float)
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(steps):  # pass 1: the orbit
            states[t + 1] = model.apply(states[t])
            if not alive(states[t + 1]):
                return nan
        frame = np.eye(n, count)
        logs = np.zeros(count)
        for t in range(steps):  # pass 2: QR along it
            _, pushed = model.tangent(states[t], frame)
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
