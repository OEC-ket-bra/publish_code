"""The slow-spectrum-preshaped reservoir of the partial-observation experiment (Fig. 3).

The symmetric A_0 of :func:`rcbif.reservoir.symmetric_a0` is decomposed by ``eigh``; its two largest eigenvalues are replaced by
the pair e^{+-i theta} (Algorithm 1 of the preshaping construction with Y = X: A = A_0 + X (B - X^T A_0 X) X^T on the
orthonormal eigenvectors X), so that A has one slow rotation. The input layer W_in lies in the exact 3-D invariant subspace
Q = [v_N, v_{N-1}, v_{N-2}] of A (the rotated pair and the next eigenvector), with Gaussian coefficients and the column norm
``gain`` (the series is in physical units). The closed loop W_cl = A + W_in W_out then moves only the three eigenvalues of
R + C M (R = Q^T A Q, C = Q^T W_in, M = W_out Q): the root locus of the paper.

Everything is drawn from an explicit seed (A_0 and the coefficients of W_in from two streams of the seed).
"""

from __future__ import annotations

import numpy as np

from rcbif.reservoir import Reservoir, symmetric_a0


def preshape(a0, x_basis, block):
    """Algorithm 1 with Y = X: A = A_0 + X (B - X^T A_0 X) X^T, for an orthonormal X (the eigenvectors of a symmetric A_0)."""
    X = np.asarray(x_basis, float)
    B = np.asarray(block, float)
    return a0 + X @ (B - X.T @ a0 @ X) @ X.T


def build_preshaped(seed, gain=1.0, n=300, sr=0.5, theta=np.pi / 32, d_in=1, bias=0.01, rule="top2"):
    """The deterministic preshaped reservoir; ``gain`` is the column norm of W_in (the series is in physical units)."""
    a0, lam, v, rng_in = symmetric_a0(seed, n, sr)
    if rule == "top2":
        i, j, k = n - 1, n - 2, n - 3  # replaced: the two largest; third direction: the next
    elif rule == "bottom2":
        i, j, k = 0, 1, n - 1
    else:
        raise ValueError(rule)
    block = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    a = preshape(a0, v[:, [i, j]], block)
    q = v[:, [i, j, k]]
    coeff = rng_in.standard_normal((3, d_in))
    w = q @ coeff
    w_in = float(gain) * w / np.linalg.norm(w, axis=0, keepdims=True)
    cfg = dict(
        seed=int(seed),
        n=n,
        sr=sr,
        theta=float(theta),
        d_in=d_in,
        gain=float(gain),
        bias=bias,
        rule=rule,
        replaced=[float(lam[i]), float(lam[j])],
        third=float(lam[k]),
        input_coeff=coeff.ravel().tolist(),
    )
    return Reservoir(a=a, w_in=w_in, b=bias * np.ones(n), q=q, cfg=cfg, lam0=lam, a0=a0)
