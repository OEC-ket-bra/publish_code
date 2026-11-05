"""The slow-spectrum-preshaped reservoir of the partial-observation experiment, and its driving and readout.

A symmetric A_0 (uniform weights symmetrised, scaled to spectral radius ``sr``) is decomposed by ``eigh``; its two largest
eigenvalues are replaced by the pair e^{+-i theta} (Algorithm 1 of the preshaping construction with Y = X: A = A_0 + X (B - X^T
A_0 X) X^T on the orthonormal eigenvectors X), so that A has one slow rotation. The input layer W_in lies in the exact 3-D
invariant subspace Q = [v_N, v_{N-1}, v_{N-2}] of A (the rotated pair and the next eigenvector), with Gaussian coefficients
and the column norm ``gain`` (the series is in physical units). The closed loop W_cl = A + W_in W_out then moves only the
three eigenvalues of R + C M (R = Q^T A Q, C = Q^T W_in, M = W_out Q): the root locus of the paper.

Everything is drawn from an explicit seed (A_0 and the coefficients of W_in from two streams of the seed).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rcbif.readout import ClosedLoop, drive, fit_readout


def fix_signs(v):
    """Each column's entry of largest magnitude made positive (removes the sign ambiguity of eigenvectors)."""
    v = np.array(v, float, copy=True); k = np.argmax(np.abs(v), axis=0)
    return v * np.sign(v[k, np.arange(v.shape[1])])[None, :]


def preshape(a0, x_basis, block):
    """Algorithm 1 with Y = X: A = A_0 + X (B - X^T A_0 X) X^T, for an orthonormal X (the eigenvectors of a symmetric A_0)."""
    X = np.asarray(x_basis, float); B = np.asarray(block, float)
    return a0 + X @ (B - X.T @ a0 @ X) @ X.T


@dataclass
class PreshapedReservoir:
    a: np.ndarray                  # the preshaped matrix A (N x N, not symmetric)
    w_in: np.ndarray               # N x d, column norm = gain
    b: np.ndarray                  # N
    q: np.ndarray                  # N x 3, orthonormal, A Q = Q R
    cfg: dict = field(default_factory=dict)
    lam0: np.ndarray | None = None  # the spectrum of A_0 (ascending)
    a0: np.ndarray | None = None

    def __post_init__(self):
        self.n = self.a.shape[0]; self.d = self.w_in.shape[1]
        self.r = self.q.T @ self.a @ self.q; self.c_in = self.q.T @ self.w_in
        self.invariant_residual = float(np.linalg.norm(self.a @ self.q - self.q @ self.r))
        self.w_in_residual = float(np.linalg.norm(self.w_in - self.q @ self.c_in))

    @property
    def gain(self):
        return float(np.linalg.norm(self.w_in[:, 0]))

    def M(self, w_out):
        """The readout in the invariant subspace, M = W_out Q (d x 3)."""
        return np.asarray(w_out, float) @ self.q

    def moving_eigs(self, w_out):
        """The eigenvalues of A + W_in W_out that training moves. For an input layer in an invariant subspace of A, the three of
        eig(R + C M) (the other N - 3 stay where A has them). For the random input layer (``selection`` "random") no eigenvalue of A
        stays put; the eigenvalues of the whole closed loop outside the disc of A_0 (|mu| > its spectral radius), by decreasing modulus."""
        if self.cfg.get("selection") == "random":
            mu = np.linalg.eigvals(self.a + self.w_in @ np.asarray(w_out, float)); disc = float(np.max(np.abs(self.lam0))) * (1.0 + 1e-6)
            mu = mu[np.abs(mu) > disc]; return mu[np.argsort(-np.abs(mu), kind="stable")]
        return np.linalg.eigvals(self.r + self.c_in @ self.M(w_out))

    def save(self, fn):
        Path(fn).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(fn, A=self.a, W_in=self.w_in, b=self.b, Q=self.q, cfg=json.dumps(self.cfg))

    @staticmethod
    def load(fn):
        z = np.load(fn); cfg = json.loads(str(z["cfg"])) if "cfg" in z else {}
        return PreshapedReservoir(a=z["A"], w_in=z["W_in"], b=np.asarray(z["b"], float).ravel(), q=z["Q"], cfg=cfg)


def symmetric_a0(seed, n=300, sr=0.5):
    """The symmetric reservoir matrix A_0 every experiment starts from: uniform weights in [-1, 1] symmetrised, scaled to spectral
    radius ``sr``; its eigenvalues ``lam`` (ascending), orthonormal eigenvectors ``v`` (sign-fixed), and the generator of the input
    layer's coefficients (the second stream of the seed)."""
    rng_a, rng_in = (np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(2))
    raw = rng_a.uniform(-1.0, 1.0, (n, n)); a0 = (raw + raw.T) / 2.0
    lam, v = np.linalg.eigh(a0); scale = sr / float(np.max(np.abs(lam))); a0 = a0 * scale; lam = lam * scale; v = fix_signs(v)
    return a0, lam, v, rng_in


def build_symmetric(seed, gain=1.0, n=300, sr=0.5, d_in=3, bias=0.01, selection="low"):
    """The reservoir of the full-observation experiments: A = A_0 itself (no preshaping); W_in = gain * [v_1, v_2, v_3], the
    eigenvectors of the three most negative eigenvalues (``"low"``; ``"high"``: the three largest), one per observed coordinate
    (each column of norm ``gain``, the input strength; the series is in physical units). A Q = Q R holds exactly with
    R = diag(lambda_1, lambda_2, lambda_3), so the closed loop A + W_in W_out moves only the three eigenvalues of R + C M.
    ``"random"`` is the control: the conventional dense input layer, uniform entries in [-1, 1] drawn from the second stream of the
    seed (so W_in's seed is A_0's) with each column scaled to norm ``gain`` -- the same column norm, only the directions differ; Q is
    then an orthonormal basis of the columns of W_in, not invariant under A, and the closed loop moves every eigenvalue."""
    a0, lam, v, rng_in = symmetric_a0(seed, n, sr)
    if d_in != 3:
        raise ValueError("the full-observation input layer is one eigenvector per coordinate, d = 3")
    if selection == "random":
        w = rng_in.uniform(-1.0, 1.0, (n, d_in)); w_in = float(gain) * w / np.linalg.norm(w, axis=0, keepdims=True); q = np.linalg.qr(w_in)[0]
        cfg = dict(seed=int(seed), n=n, sr=sr, d_in=d_in, gain=float(gain), bias=bias, selection=selection, kind="symmetric", eigenvalues=None)
        return PreshapedReservoir(a=a0, w_in=w_in, b=bias * np.ones(n), q=q, cfg=cfg, lam0=lam, a0=a0)
    idx = [0, 1, 2] if selection == "low" else [n - 1, n - 2, n - 3]
    q = v[:, idx]; w_in = float(gain) * q
    cfg = dict(seed=int(seed), n=n, sr=sr, d_in=d_in, gain=float(gain), bias=bias, selection=selection, kind="symmetric",
               eigenvalues=[float(lam[i]) for i in idx])
    return PreshapedReservoir(a=a0, w_in=w_in, b=bias * np.ones(n), q=q, cfg=cfg, lam0=lam, a0=a0)


def build_preshaped(seed, gain=1.0, n=300, sr=0.5, theta=np.pi / 32, d_in=1, bias=0.01, rule="top2"):
    """The deterministic preshaped reservoir; ``gain`` is the column norm of W_in (the series is in physical units)."""
    a0, lam, v, rng_in = symmetric_a0(seed, n, sr)
    if rule == "top2":
        i, j, k = n - 1, n - 2, n - 3                         # replaced: the two largest; third direction: the next
    elif rule == "bottom2":
        i, j, k = 0, 1, n - 1
    else:
        raise ValueError(rule)
    block = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    a = preshape(a0, v[:, [i, j]], block)
    q = v[:, [i, j, k]]
    coeff = rng_in.standard_normal((3, d_in)); w = q @ coeff; w_in = float(gain) * w / np.linalg.norm(w, axis=0, keepdims=True)
    cfg = dict(seed=int(seed), n=n, sr=sr, theta=float(theta), d_in=d_in, gain=float(gain), bias=bias, rule=rule,
               replaced=[float(lam[i]), float(lam[j])], third=float(lam[k]), input_coeff=coeff.ravel().tolist())
    return PreshapedReservoir(a=a, w_in=w_in, b=bias * np.ones(n), q=q, cfg=cfg, lam0=lam, a0=a0)


# ------------------------------------------------------------------------------------------- driving and the readout
def drive_series(res, u):
    """states[t] has seen u_0 .. u_{t-1} (states[0] = 0) and predicts u_t, for a series u of shape (T, d); one extra row after the last input."""
    u = np.asarray(u, float)
    s, _ = drive(res.w_in, res.a, res.b, np.vstack([u, u[-1:]]), 0, u.shape[0] + 1)
    return s


def drive_states(res, x):
    """states[t] has seen x_0 .. x_{t-1} (states[0] = 0) and predicts x_t; one extra row after the last input."""
    x = np.asarray(x, float).reshape(-1, 1)
    s, _ = drive(res.w_in, res.a, res.b, np.vstack([x, x[-1:]]), 0, x.shape[0] + 1)
    return s


def fit(pairs):
    """pairs: list of (states, targets) -> W_out (1 x N) by least squares (no ridge, no intercept), the NRMSE, S, T."""
    S = np.vstack([p[0] for p in pairs]); T = np.vstack([p[1] for p in pairs])
    w_out = fit_readout(S, T, 0.0)
    nrmse = float(np.sqrt(np.mean((S @ w_out.T - T) ** 2) / np.mean(np.var(T, axis=0))))
    return w_out, nrmse, S, T


def closed_loop(res, w_out, S, T, dt):
    """The ClosedLoop of one readout (the training rows give the classifier's reach)."""
    return ClosedLoop(w_res=res.a, w_in=res.w_in, bias=res.b, w_out=np.asarray(w_out, float), dt=dt, training_states=np.asarray(S, float),
                      training_series=np.asarray(T, float), gain=res.gain, input_kind="preshaped")
