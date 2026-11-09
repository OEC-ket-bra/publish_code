"""The reservoir every experiment uses: the symmetric matrix A_0, the input layer, and the container :class:`Reservoir`.

A_0 (N x N) has uniform weights in [-1, 1], symmetrised and scaled to the spectral radius of the configuration; it is
decomposed by ``eigh``, so its eigenvalues are real and its eigenvectors orthonormal. Every random object is drawn from an
explicit seed: A_0 from the first stream of the seed, the input layer's coefficients from the second.

* :func:`build_symmetric` -- the reservoir of the fully observed experiments (Fig. 1, Fig. 2): A = A_0 and W_in on the
  eigenvectors of the three most negative eigenvalues, one per observed coordinate (``selection="random"``: the control, a
  dense uniform W_in of the same column norm);
* :func:`rcbif.preshape.build_preshaped` -- the reservoir of the partially observed experiment (Fig. 3), A_0 with its two
  largest eigenvalues replaced by a slow rotation.

In both, W_in lies in a 3-D subspace Q with A Q = Q R, so the closed loop A + W_in W_out moves only the three eigenvalues of
R + C M (C = Q^T W_in, M = W_out Q) and leaves the other N - 3 where A has them: the root locus of the paper.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Reservoir:
    """The reservoir matrix A, the input layer W_in (N x d, column norm = the input strength), the bias b, and an orthonormal
    basis Q (N x 3) of the subspace with A Q = Q R that holds W_in. ``cfg`` records how it was built, ``lam0`` the spectrum
    of A_0 (ascending) and ``a0`` A_0 itself."""

    a: np.ndarray
    w_in: np.ndarray
    b: np.ndarray
    q: np.ndarray
    cfg: dict = field(default_factory=dict)
    lam0: np.ndarray | None = None
    a0: np.ndarray | None = None

    def __post_init__(self):
        self.n = self.a.shape[0]
        self.d = self.w_in.shape[1]
        self.r = self.q.T @ self.a @ self.q
        self.c_in = self.q.T @ self.w_in
        self.invariant_residual = float(np.linalg.norm(self.a @ self.q - self.q @ self.r))
        self.w_in_residual = float(np.linalg.norm(self.w_in - self.q @ self.c_in))

    @property
    def gain(self):
        """The input strength: the norm of a column of W_in."""
        return float(np.linalg.norm(self.w_in[:, 0]))

    def M(self, w_out):
        """The readout in the invariant subspace, M = W_out Q (d x 3)."""
        return np.asarray(w_out, float) @ self.q

    def moving_eigs(self, w_out):
        """The eigenvalues of A + W_in W_out that training moves. For an input layer in an invariant subspace of A, the three
        of eig(R + C M) (the other N - 3 stay where A has them). For the random input layer (``selection`` "random") no
        eigenvalue of A stays put; the eigenvalues of the whole closed loop outside the disc of A_0 (|mu| > its spectral
        radius), by decreasing modulus."""
        if self.cfg.get("selection") == "random":
            mu = np.linalg.eigvals(self.a + self.w_in @ np.asarray(w_out, float))
            disc = float(np.max(np.abs(self.lam0))) * (1.0 + 1e-6)
            mu = mu[np.abs(mu) > disc]
            return mu[np.argsort(-np.abs(mu), kind="stable")]
        return np.linalg.eigvals(self.r + self.c_in @ self.M(w_out))

    def save(self, fn):
        Path(fn).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(fn, A=self.a, W_in=self.w_in, b=self.b, Q=self.q, cfg=json.dumps(self.cfg))

    @staticmethod
    def load(fn):
        z = np.load(fn)
        cfg = json.loads(str(z["cfg"])) if "cfg" in z else {}
        return Reservoir(a=z["A"], w_in=z["W_in"], b=np.asarray(z["b"], float).ravel(), q=z["Q"], cfg=cfg)


def fix_signs(v):
    """Each column's entry of largest magnitude made positive (removes the sign ambiguity of eigenvectors)."""
    v = np.array(v, float, copy=True)
    k = np.argmax(np.abs(v), axis=0)
    return v * np.sign(v[k, np.arange(v.shape[1])])[None, :]


def symmetric_a0(seed, n=300, sr=0.5):
    """The symmetric reservoir matrix A_0 every experiment starts from: uniform weights in [-1, 1] symmetrised, scaled to
    spectral radius ``sr``; its eigenvalues ``lam`` (ascending), orthonormal eigenvectors ``v`` (sign-fixed), and the generator
    of the input layer's coefficients (the second stream of the seed)."""
    rng_a, rng_in = (np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(2))
    raw = rng_a.uniform(-1.0, 1.0, (n, n))
    a0 = (raw + raw.T) / 2.0
    lam, v = np.linalg.eigh(a0)
    scale = sr / float(np.max(np.abs(lam)))
    a0 = a0 * scale
    lam = lam * scale
    v = fix_signs(v)
    return a0, lam, v, rng_in


def build_symmetric(seed, gain=1.0, n=300, sr=0.5, d_in=3, bias=0.01, selection="low"):
    """The reservoir of the full-observation experiments: A = A_0 itself; W_in = gain * [v_1, v_2, v_3], the eigenvectors of
    the three most negative eigenvalues (``"low"``; ``"high"``: the three largest), one per observed coordinate (each column of
    norm ``gain``, the input strength; the series is in physical units). A Q = Q R holds exactly with R = diag(lambda_1,
    lambda_2, lambda_3), so the closed loop A + W_in W_out moves only the three eigenvalues of R + C M. ``"random"`` is the
    control: the conventional dense input layer, uniform entries in [-1, 1] drawn from the second stream of the seed (so W_in's
    seed is A_0's) with each column scaled to norm ``gain`` -- the same column norm, only the directions differ; Q is then an
    orthonormal basis of the columns of W_in, not invariant under A, and the closed loop moves every eigenvalue."""
    a0, lam, v, rng_in = symmetric_a0(seed, n, sr)
    if d_in != 3:
        raise ValueError("the full-observation input layer is one eigenvector per coordinate, d = 3")
    if selection == "random":
        w = rng_in.uniform(-1.0, 1.0, (n, d_in))
        w_in = float(gain) * w / np.linalg.norm(w, axis=0, keepdims=True)
        q = np.linalg.qr(w_in)[0]
        cfg = dict(
            seed=int(seed),
            n=n,
            sr=sr,
            d_in=d_in,
            gain=float(gain),
            bias=bias,
            selection=selection,
            kind="symmetric",
            eigenvalues=None,
        )
        return Reservoir(a=a0, w_in=w_in, b=bias * np.ones(n), q=q, cfg=cfg, lam0=lam, a0=a0)
    idx = [0, 1, 2] if selection == "low" else [n - 1, n - 2, n - 3]
    q = v[:, idx]
    w_in = float(gain) * q
    cfg = dict(
        seed=int(seed),
        n=n,
        sr=sr,
        d_in=d_in,
        gain=float(gain),
        bias=bias,
        selection=selection,
        kind="symmetric",
        eigenvalues=[float(lam[i]) for i in idx],
    )
    return Reservoir(a=a0, w_in=w_in, b=bias * np.ones(n), q=q, cfg=cfg, lam0=lam, a0=a0)
