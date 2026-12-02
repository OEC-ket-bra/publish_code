"""The target systems, Lorenz and Rossler (vector field, Jacobian, equilibria), the Lorenz system plus a multiple of the Euler
field (the reference of the gain), and their time-dt map.

Every time series in this repository is an orbit of flow_map: SUBSTEPS fixed steps of SciPy's DOP853 per dt, no error control.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import DOP853

SUBSTEPS = 2  # fixed DOP853 steps per dt in the map


class System:
    """A 3-D autonomous flow du/dt = f(u). Each system writes its own:

    * ``rhs`` -- f, for a state or a stack of states (the state on the last axis): all that :func:`flow_map` and
      :func:`integrate` need;
    * ``jacobian`` -- Df at one state, and ``equilibria`` -- the zeros of f by name, from their closed forms: what the target's
      fixed points need (:meth:`rcbif.reference_map.ReferenceMap.fixed_points`, :func:`stable_equilibria`). A system that is
      only integrated may leave these two out.
    """

    def rhs(self, u: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def jacobian(self, u: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def equilibria(self) -> dict[str, np.ndarray]:
        raise NotImplementedError


class Lorenz(System):
    """dx/dt = sigma (y - x),  dy/dt = x (rho - z) - y,  dz/dt = x y - beta z."""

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


class LorenzEuler(Lorenz):
    """The Lorenz system plus kappa times the Euler field E(u) = u -- the reference of the gain eps (kappa = ln(eps) / dt: at the
    origin its time-dt map has eps times the Jacobian of the Lorenz system's):
    dx/dt = sigma (y - x) + kappa x,  dy/dt = x (rho - z) - y + kappa y,  dz/dt = x y - beta z + kappa z.
    Its equilibria: the origin and, where x^2 > 0, C+- at z = rho - (1 - kappa)(sigma - kappa) / sigma,
    x^2 = sigma (beta - kappa) z / (sigma - kappa), y = (sigma - kappa) x / sigma (kappa = 0: the Lorenz system's)."""

    def __init__(self, sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0 / 3.0, kappa: float = 0.0):
        super().__init__(sigma, rho, beta)
        self.kappa = float(kappa)

    def rhs(self, u):
        return super().rhs(u) + self.kappa * np.asarray(u, float)

    def jacobian(self, u):
        return super().jacobian(u) + self.kappa * np.eye(3)

    def equilibria(self):
        s, r, b, k = self.sigma, self.rho, self.beta, self.kappa
        out = {"origin": np.zeros(3)}
        if s != k:
            z = r - (1.0 - k) * (s - k) / s
            x2 = s * (b - k) * z / (s - k)
            if x2 > 0.0:
                x = np.sqrt(x2)
                y = (s - k) * x / s
                out["C+"] = np.array([x, y, z])
                out["C-"] = np.array([-x, -y, z])
        return out


class Rossler(System):
    """dx/dt = -y - z,  dy/dt = x + a y,  dz/dt = b + z (x - c)   (the 1976 form)."""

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
        """(x, y, z) = (x, -x/a, x/a) with x^2 - c x + a b = 0: 'outer' (P1, the plus root, x ~ c) and 'inner' (P2, the minus root,
        x ~ ab/c, the one the attractor winds around); none before the saddle-node c^2 = 4ab. The sweeps seed Newton in this order."""
        a, b, c = self.a, self.b, self.c
        disc = c * c - 4.0 * a * b
        if disc < 0:
            return {}
        out = {}
        for name, sign in (("outer", 1.0), ("inner", -1.0)):
            x = (c + sign * np.sqrt(disc)) / 2.0
            out[name] = np.array([x, -x / a, x / a])
        return out


def stable_equilibria(system: System) -> list[np.ndarray]:
    """The equilibria of the vector field that are stable (every eigenvalue of the Jacobian with a negative real part): the
    target's fixed points that mean something, in the order of ``equilibria``."""
    return [v for v in system.equilibria().values() if float(np.max(np.linalg.eigvals(system.jacobian(v)).real)) < 0.0]


def integrate(system: System, ic, n: int, dt: float, transient: float = 0.0, substeps: int = SUBSTEPS) -> np.ndarray:
    """``n`` states of the orbit of :func:`flow_map` from ``ic``, ``dt`` apart, after ``round(transient / dt)`` steps discarded."""
    u = np.asarray(ic, float).reshape(1, -1)
    n_transient = int(round(transient / dt))
    for _ in range(n_transient):
        u = flow_map(system, u, dt, substeps)
    out = np.empty((n, u.shape[1]))
    for k in range(n):
        out[k] = u[0]
        u = flow_map(system, u, dt, substeps)
    return out


_A, _B = DOP853.A, DOP853.B  # the tableau of SciPy's DOP853 (12 stages)


def _fixed_steps(f, y: np.ndarray, h: float, n: int) -> np.ndarray:
    """``n`` steps of size ``h`` of DOP853 for ``dy/dt = f(y)``, on the flat vector ``y``: SciPy's ``rk_step`` written out (the
    stages, the update with the weights B, the last stage reused as the first of the next step)."""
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
