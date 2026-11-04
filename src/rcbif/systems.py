"""The target systems (Lorenz, Rossler): vector fields, Jacobians, equilibria, and their time-dt maps.

One integrator serves everything: :func:`flow_map` is the time-dt map phi_dt of
the flow, evaluated by ``substeps`` steps of SciPy's DOP853
(:class:`scipy.integrate.DOP853`, the 8th-order Dormand-Prince scheme behind
``solve_ivp``) with the step fixed at dt / substeps and no error control, and
vectorised over many states. The step is SciPy's own (``rk_step`` of
``scipy.integrate._ivp.rk``, with the tableau of :class:`~scipy.integrate.DOP853`)
written out without the solver's bookkeeping, operation for operation, so the map
is bit-for-bit the one of the solver object with ``first_step = max_step`` and its
error estimate set to zero (:func:`_scipy_fixed_steps`, kept for the test), at
about 1.5 times its speed on the small stacks of the measurements. The
training series are orbits of this map (:func:`integrate`), the reference
counterpart of the predictor iterates it (:mod:`rcbif.reference_map`,
U_eps(u) = phi_dt(eps u)), and the teacher's Lyapunov exponents are those of the
same map along the same orbit, with the Jacobian of the map taken by central
differences of the map itself (:meth:`rcbif.reference_map.ReferenceMap.tangent`).
With two substeps the error per dt against an adaptive DOP853 at
rtol = atol = 1e-13 is 8e-12 for Lorenz at dt = 0.02 and 9e-12 for Rossler at
dt = 0.05 (``tests/test_basic.py``); the adaptive integrator
(:func:`integrate_adaptive`) is kept only as that reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import DOP853, solve_ivp

INTEGRATOR = "DOP853"          # the adaptive reference (tests only)
RTOL = ATOL = 1e-12
SUBSTEPS = 2                   # fixed DOP853 steps per dt in the map (see the module docstring)
_NO_CONTROL = 1e10             # tolerances so loose that no step is ever rejected: the step stays as set


@dataclass(frozen=True)
class System:
    """A 3-D autonomous flow ``du/dt = f(u)`` with parameters.

    ``rhs`` and ``divergence`` accept an array whose last axis is the state, so
    they can be evaluated on a whole stack of states at once.
    """

    name: str
    params: dict[str, float]
    canonical_ic: tuple[float, float, float]

    def rhs(self, u: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def jacobian(self, u: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def divergence(self, u: np.ndarray) -> np.ndarray:
        """Trace of the Jacobian (the sum of the Lyapunov exponents equals its time average)."""
        raise NotImplementedError

    def equilibria(self) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def describe(self) -> dict:
        return {"name": self.name, "params": dict(self.params), "canonical_ic": list(self.canonical_ic)}


class Lorenz(System):
    """dx/dt = sigma (y - x),  dy/dt = x (rho - z) - y,  dz/dt = x y - beta z."""

    def __init__(self, sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0 / 3.0):
        object.__setattr__(self, "name", "Lorenz")
        object.__setattr__(self, "params", {"sigma": float(sigma), "rho": float(rho), "beta": float(beta)})
        object.__setattr__(self, "canonical_ic", (-9.7869288, -15.03852, 20.533978))

    def rhs(self, u):
        s, r, b = self.params["sigma"], self.params["rho"], self.params["beta"]
        x, y, z = u[..., 0], u[..., 1], u[..., 2]
        out = np.empty(np.shape(u)); out[..., 0] = s * (y - x); out[..., 1] = x * (r - z) - y; out[..., 2] = x * y - b * z
        return out

    def jacobian(self, u):
        s, r, b = self.params["sigma"], self.params["rho"], self.params["beta"]
        x, y, z = u
        return np.array([[-s, s, 0.0], [r - z, -1.0, -x], [y, x, -b]])

    def divergence(self, u):
        s, b = self.params["sigma"], self.params["beta"]
        return -(s + 1.0 + b) * np.ones(np.shape(u)[:-1])

    def equilibria(self):
        r, b = self.params["rho"], self.params["beta"]
        out = {"origin": np.zeros(3)}
        if r > 1.0:
            c = np.sqrt(b * (r - 1.0))
            out["C+"] = np.array([c, c, r - 1.0])
            out["C-"] = np.array([-c, -c, r - 1.0])
        return out


class Rossler(System):
    """dx/dt = -y - z,  dy/dt = x + a y,  dz/dt = b + z (x - c)   (the 1976 form)."""

    def __init__(self, a: float = 0.2, b: float = 0.2, c: float = 5.7):
        object.__setattr__(self, "name", "Rossler")
        object.__setattr__(self, "params", {"a": float(a), "b": float(b), "c": float(c)})
        object.__setattr__(self, "canonical_ic", (6.5134412, 0.4772013, 0.34164294))

    def rhs(self, u):
        a, b, c = self.params["a"], self.params["b"], self.params["c"]
        x, y, z = u[..., 0], u[..., 1], u[..., 2]
        out = np.empty(np.shape(u)); out[..., 0] = -y - z; out[..., 1] = x + a * y; out[..., 2] = b + z * (x - c)
        return out

    def jacobian(self, u):
        a, c = self.params["a"], self.params["c"]
        x, y, z = u
        return np.array([[0.0, -1.0, -1.0], [1.0, a, 0.0], [z, 0.0, x - c]])

    def divergence(self, u):
        a, c = self.params["a"], self.params["c"]
        return a + np.asarray(u)[..., 0] - c

    def equilibria(self):
        a, b, c = self.params["a"], self.params["b"], self.params["c"]
        disc = c * c - 4.0 * a * b
        if disc < 0:
            return {}
        out = {}
        for name, sign in (("outer", -1.0), ("inner", 1.0)):
            # y = (-c +- sqrt(c^2 - 4ab)) / 2a: the minus sign is the far one (|y| ~ c/a), the plus sign the
            # one the attractor winds around (|y| ~ b/c). The order of the values is unchanged: it is the
            # order the sweep seeds Newton with.
            y = (-c + sign * np.sqrt(disc)) / (2.0 * a)
            out[name] = np.array([-a * y, y, -y])
        return out


def make_system(name: str, params: dict[str, float] | None = None) -> System:
    """Build a system from its name and (optionally) parameter overrides."""
    params = dict(params or {})
    if name.lower() == "lorenz":
        return Lorenz(**params)
    if name.lower() == "rossler":
        return Rossler(**params)
    raise ValueError(f"unknown system {name!r}")


def integrate(system: System, ic, n: int, dt: float, transient: float = 0.0,
              substeps: int = SUBSTEPS) -> np.ndarray:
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


def integrate_adaptive(system: System, ic, n: int, dt: float, transient: float = 0.0,
                       rtol: float = RTOL, atol: float = ATOL) -> np.ndarray:
    """The adaptive reference: DOP853 at tight tolerances, dense output ``dt`` apart (tests only)."""
    t_eval = transient + np.arange(n) * dt
    sol = solve_ivp(lambda t, u: system.rhs(np.asarray(u)), (0.0, float(t_eval[-1])),
                    np.asarray(ic, float), method=INTEGRATOR, rtol=rtol, atol=atol, t_eval=t_eval)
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


_A, _B = DOP853.A, DOP853.B        # the tableau of SciPy's DOP853 (12 stages)


def _fixed_steps(f, y: np.ndarray, h: float, n: int) -> np.ndarray:
    """``n`` steps of size ``h`` of DOP853 for ``dy/dt = f(y)``, on the flat vector ``y``: SciPy's ``rk_step`` written out (the
    stages, the update with the weights B, the last stage reused as the first of the next step), the same operations in the same
    order as :func:`_scipy_fixed_steps`, whose result it reproduces bit for bit (``tests/test_basic.py``)."""
    K = np.empty((_A.shape[0] + 1, y.size)); f0 = f(y)
    for _ in range(n):
        K[0] = f0
        for s in range(1, _A.shape[0]):
            K[s] = f(y + np.dot(K[:s].T, _A[s, :s]) * h)
        y = y + h * np.dot(K[:-1].T, _B)
        f0 = f(y); K[-1] = f0
    return y


def _scipy_fixed_steps(f, y: np.ndarray, h: float, n: int) -> np.ndarray:
    """The same ``n`` steps by SciPy's solver object (the step fixed, the error estimate zero): the reference of :func:`_fixed_steps`."""
    solver = _FixedStepDOP853(lambda t, v: f(v), 0.0, y, n * h, first_step=h, max_step=h,
                              rtol=_NO_CONTROL, atol=_NO_CONTROL)
    for _ in range(n):
        message = solver.step()
        if message is not None or solver.step_size != h:       # cannot happen; make sure it is noticed if it does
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
        out[ok] = _fixed_steps(lambda v: system.rhs(v.reshape(sub.shape)).ravel(), sub.ravel(),
                               dt / substeps, substeps).reshape(sub.shape)
    return out.reshape(u.shape)
