"""The target systems, Lorenz and Rossler (vector field, Jacobian, equilibria), and their time-dt map.

Every time series in this repository is an orbit of flow_map: SUBSTEPS fixed steps of SciPy's DOP853 per dt, no error control.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import DOP853, solve_ivp

INTEGRATOR = "DOP853"  # the adaptive reference (tests only)
RTOL = ATOL = 1e-12
SUBSTEPS = 2  # fixed DOP853 steps per dt in the map
_NO_CONTROL = 1e10  # tolerances so loose that no step is ever rejected: the step stays as set


class System:
    """A 3-D autonomous flow du/dt = f(u); ``rhs`` takes a state or a stack of states (the state on the last axis)."""

    name = "system"

    def rhs(self, u: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Lorenz(System):
    """dx/dt = sigma (y - x),  dy/dt = x (rho - z) - y,  dz/dt = x y - beta z."""

    name = "Lorenz"

    def __init__(self, sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0 / 3.0):
        self.sigma, self.rho, self.beta = float(sigma), float(rho), float(beta)

    def rhs(self, u):
        x, y, z = u[..., 0], u[..., 1], u[..., 2]
        out = np.empty(np.shape(u))
        out[..., 0] = self.sigma * (y - x)
        out[..., 1] = x * (self.rho - z) - y
        out[..., 2] = x * y - self.beta * z
        return out

    def jacobian(self, u):
        x, y, z = u
        return np.array([[-self.sigma, self.sigma, 0.0], [self.rho - z, -1.0, -x], [y, x, -self.beta]])

    def equilibria(self):
        r, b = self.rho, self.beta
        out = {"origin": np.zeros(3)}
        if r > 1.0:
            c = np.sqrt(b * (r - 1.0))
            out["C+"] = np.array([c, c, r - 1.0])
            out["C-"] = np.array([-c, -c, r - 1.0])
        return out


class Rossler(System):
    """dx/dt = -y - z,  dy/dt = x + a y,  dz/dt = b + z (x - c)   (the 1976 form)."""

    name = "Rossler"

    def __init__(self, a: float = 0.2, b: float = 0.2, c: float = 5.7):
        self.a, self.b, self.c = float(a), float(b), float(c)

    def rhs(self, u):
        x, y, z = u[..., 0], u[..., 1], u[..., 2]
        out = np.empty(np.shape(u))
        out[..., 0] = -y - z
        out[..., 1] = x + self.a * y
        out[..., 2] = self.b + z * (x - self.c)
        return out

    def jacobian(self, u):
        x, y, z = u
        return np.array([[0.0, -1.0, -1.0], [1.0, self.a, 0.0], [z, 0.0, x - self.c]])

    def equilibria(self):
        """(x, y, z) = (-a y, y, -y) with a y^2 + c y + b = 0: 'outer' (the minus root, |y| ~ c/a) and 'inner' (the plus root,
        |y| ~ b/c, the one the attractor winds around); none before the saddle-node c^2 = 4ab. The sweeps seed Newton in this order."""
        a, b, c = self.a, self.b, self.c
        disc = c * c - 4.0 * a * b
        if disc < 0:
            return {}
        out = {}
        for name, sign in (("outer", -1.0), ("inner", 1.0)):
            y = (-c + sign * np.sqrt(disc)) / (2.0 * a)
            out[name] = np.array([-a * y, y, -y])
        return out


def integrate(system: System, ic, n: int, dt: float, transient: float = 0.0, substeps: int = SUBSTEPS) -> np.ndarray:
    """``n`` samples of one orbit, ``dt`` apart, after discarding ``transient`` time units.

    The orbit of the time-dt map :func:`flow_map` from ``ic``: the transient is
    ``round(transient / dt)`` applications of the map, the samples are the next
    ``n`` states. Every time series in this repository -- training data, the
    continuation used for the prediction check, the reference map's orbits -- is
    produced by this one map.
    """
    u = np.asarray(ic, float).reshape(1, -1)
    n_transient = int(round(transient / dt))
    for _ in range(n_transient):
        u = flow_map(system, u, dt, substeps)
    out = np.empty((n, u.shape[1]))
    for k in range(n):
        out[k] = u[0]
        u = flow_map(system, u, dt, substeps)
    return out


def integrate_adaptive(
    system: System, ic, n: int, dt: float, transient: float = 0.0, rtol: float = RTOL, atol: float = ATOL
) -> np.ndarray:
    """The adaptive reference: DOP853 at tight tolerances, dense output ``dt`` apart (tests only)."""
    t_eval = transient + np.arange(n) * dt
    sol = solve_ivp(
        lambda t, u: system.rhs(np.asarray(u)),
        (0.0, float(t_eval[-1])),
        np.asarray(ic, float),
        method=INTEGRATOR,
        rtol=rtol,
        atol=atol,
        t_eval=t_eval,
    )
    if not sol.success:
        raise RuntimeError(f"{system.name}: integration failed ({sol.message})")
    return sol.y.T


class _FixedStepDOP853(DOP853):
    """SciPy's DOP853 with its error control switched off.

    The step is set by ``first_step = max_step``; with the error estimate
    returning zero every step is accepted as it is, so the step never changes,
    and a state that overflows passes through as inf/nan, as it would in plain
    arithmetic (the rollouts freeze such a state afterwards).
    """

    def _estimate_error_norm(self, K, h, scale):
        return 0.0


_A, _B = DOP853.A, DOP853.B  # the tableau of SciPy's DOP853 (12 stages)


def _fixed_steps(f, y: np.ndarray, h: float, n: int) -> np.ndarray:
    """``n`` steps of size ``h`` of DOP853 for ``dy/dt = f(y)``, on the flat vector ``y``: SciPy's ``rk_step`` written out (the
    stages, the update with the weights B, the last stage reused as the first of the next step), the same operations in the same
    order as :func:`_scipy_fixed_steps`, whose result it reproduces bit for bit (``tests/test_basic.py``)."""
    K = np.empty((_A.shape[0] + 1, y.size))
    f0 = f(y)
    for _ in range(n):
        K[0] = f0
        for s in range(1, _A.shape[0]):
            K[s] = f(y + np.dot(K[:s].T, _A[s, :s]) * h)
        y = y + h * np.dot(K[:-1].T, _B)
        f0 = f(y)
        K[-1] = f0
    return y


def _scipy_fixed_steps(f, y: np.ndarray, h: float, n: int) -> np.ndarray:
    """The same ``n`` steps by SciPy's solver object (the step fixed, the error estimate zero): the reference of :func:`_fixed_steps`."""
    solver = _FixedStepDOP853(
        lambda t, v: f(v), 0.0, y, n * h, first_step=h, max_step=h, rtol=_NO_CONTROL, atol=_NO_CONTROL
    )
    for _ in range(n):
        message = solver.step()
        if message is not None or solver.step_size != h:  # cannot happen; make sure it is noticed if it does
            raise RuntimeError(f"the step is no longer fixed: {message!r}, {solver.step_size!r} instead of {h!r}")
    return solver.y


def flow_map(system: System, u: np.ndarray, dt: float, substeps: int = SUBSTEPS) -> np.ndarray:
    """The time-dt map phi_dt applied to a state or a stack of states: ``substeps`` fixed DOP853 steps per dt.

    The stack is integrated as one long vector (the stages of an explicit
    Runge-Kutta step act componentwise, so the states stay independent); a
    state that is not finite comes back as nan without being integrated.
    """
    u = np.asarray(u, float)
    rows = u.reshape(-1, u.shape[-1])
    out = np.full_like(rows, np.nan)
    ok = np.all(np.isfinite(rows), axis=1)
    if ok.any():
        sub = rows[ok]
        out[ok] = _fixed_steps(
            lambda v: system.rhs(v.reshape(sub.shape)).ravel(), sub.ravel(), dt / substeps, substeps
        ).reshape(sub.shape)
    return out.reshape(u.shape)
