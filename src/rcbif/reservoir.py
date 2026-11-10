"""Anchoring RC (doi:10.48550/arXiv.2602.11069) and slow-spectrum preshaping (doi:10.48550/arXiv.2606.24303).

:func:`build_reservoir` makes a reservoir from the hyperparameters of a configuration's ``"reservoir"`` block:

    seed, n                the seed (A_0 from its first stream, W_in from its second) and the number of units
    matrix                 "random_matrix" (entries uniform in [-1, 1]) or "er" (Erdos-Renyi: an edge with probability
                           connection_prob, its weight uniform in [-1, 1])
    connection_prob        "er" only
    symmetric              symmetrise A_0 (for "er" the edges are drawn on the upper triangle and mirrored)
    spectral_radius        A_0 is scaled to it
    bias                   b = bias * (1, ..., 1)
    preshaping             null, or {"eigvals_selection": ..., "eigenvalues": [...]}: the eigenvalues of A_0 picked by the
                           selection are replaced by the listed ones (a number: a real eigenvalue; {"modulus": m,
                           "angle_over_pi": t}: the pair m e^{+-i pi t})
    input_layer            "anchoring" (W_in in the invariant subspace of the eigenvalues picked by eigvals_selection, of
                           dimension subspace_dim) or "random" (entries uniform in [-1, 1])
    eigvals_selection      "real_high", "real_low", "modulus_high" or "modulus_low": the order the eigenvalues are picked in
    subspace_dim           anchoring only
    input_coefficients     anchoring only: "identity" (W_in = the basis itself, one vector per input; as many inputs as
                           subspace_dim) or "gaussian" (W_in = the basis times Gaussian coefficients)
    input_scale            the norm of every column of W_in
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SELECTIONS = ("real_high", "real_low", "modulus_high", "modulus_low")


@dataclass
class Reservoir:
    """The reservoir matrix A, the input layer W_in (N x d), the bias b, and an orthonormal basis Q of the subspace that holds
    W_in, with R = Q^T A Q and C = Q^T W_in. With anchoring A Q = Q R, so the closed loop A + W_in W_out moves only the
    eigenvalues of R + C M (M = W_out Q) and leaves the others where A has them. ``hp`` holds the hyperparameters it was built
    from (with the eigenvalues picked), ``lam0`` the eigenvalues of A_0."""

    A: np.ndarray
    W_in: np.ndarray
    b: np.ndarray
    Q: np.ndarray
    hp: dict = field(default_factory=dict)
    lam0: np.ndarray | None = None

    def __post_init__(self):
        self.n = self.A.shape[0]
        self.R = self.Q.T @ self.A @ self.Q
        self.C = self.Q.T @ self.W_in
        self.invariant_residual = float(np.linalg.norm(self.A @ self.Q - self.Q @ self.R))

    def M(self, W_out):
        """The readout in the subspace, M = W_out Q."""
        return np.asarray(W_out, float) @ self.Q

    def moving_eigs(self, W_out):
        """The eigenvalues of A + W_in W_out that training moves: with anchoring those of R + C M; with the random input layer,
        which moves every eigenvalue, those outside the disc of A_0 (|mu| > its spectral radius), by decreasing modulus."""
        if self.hp["input_layer"] == "random":
            mu = np.linalg.eigvals(self.A + self.W_in @ np.asarray(W_out, float))
            disc = float(np.max(np.abs(self.lam0))) * (1.0 + 1e-6)
            mu = mu[np.abs(mu) > disc]
            return mu[np.argsort(-np.abs(mu), kind="stable")]
        return np.linalg.eigvals(self.R + self.C @ self.M(W_out))

    def save(self, fn):
        Path(fn).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(fn, A=self.A, W_in=self.W_in, b=self.b, Q=self.Q, hp=json.dumps(self.hp))


def build_reservoir(hp: dict, n_inputs: int) -> Reservoir:
    """The reservoir of the hyperparameters ``hp`` (see the module docstring) for ``n_inputs`` observed coordinates."""
    n = int(hp["n"])
    symmetric = bool(hp["symmetric"])
    rng_a, rng_in = (np.random.default_rng(s) for s in np.random.SeedSequence(int(hp["seed"])).spawn(2))
    A0 = _matrix(hp, n, rng_a)
    lam0, basis, left, groups = _spectrum(A0, symmetric)
    scale = float(hp["spectral_radius"]) / float(np.max(np.abs(lam0)))
    A0 = A0 * scale
    lam0 = lam0 * scale
    for g in groups:
        g["mu"] = g["mu"] * scale
    A = A0
    record = dict(hp)
    if hp.get("preshaping"):
        A, groups, record["replaced_eigenvalues"] = _preshape(A0, basis, left, groups, hp["preshaping"])
    if hp["input_layer"] == "anchoring":
        picked = _pick(groups, hp["eigvals_selection"], int(hp["subspace_dim"]))
        Q = basis[:, [k for g in picked for k in g["cols"]]]
        if not symmetric:
            Q = np.linalg.qr(Q)[0]  # an orthonormal basis of the same invariant subspace
        record["anchored_eigenvalues"] = [[float(m.real), float(m.imag)] for g in picked for m in g["mu"]]
        if hp["input_coefficients"] == "identity":
            if n_inputs != Q.shape[1]:
                raise ValueError("input_coefficients 'identity' needs as many inputs as subspace_dim")
            W_in = float(hp["input_scale"]) * Q
        elif hp["input_coefficients"] == "gaussian":
            W = Q @ rng_in.standard_normal((Q.shape[1], n_inputs))
            W_in = float(hp["input_scale"]) * W / np.linalg.norm(W, axis=0, keepdims=True)
        else:
            raise ValueError(f"input_coefficients: {hp['input_coefficients']!r}")
    elif hp["input_layer"] == "random":
        W = rng_in.uniform(-1.0, 1.0, (n, n_inputs))
        W_in = float(hp["input_scale"]) * W / np.linalg.norm(W, axis=0, keepdims=True)
        Q = np.linalg.qr(W_in)[0]  # spans W_in; not invariant under A
    else:
        raise ValueError(f"input_layer: {hp['input_layer']!r}")
    return Reservoir(A=A, W_in=W_in, b=float(hp["bias"]) * np.ones(n), Q=Q, hp=record, lam0=lam0)


def _matrix(hp, n, rng):
    """A_0 before scaling: entries uniform in [-1, 1] (on the edges of an Erdos-Renyi graph for "er"), symmetrised if asked."""
    if hp["matrix"] == "random_matrix":
        raw = rng.uniform(-1.0, 1.0, (n, n))
    elif hp["matrix"] == "er":
        edges = rng.random((n, n)) < float(hp["connection_prob"])
        if hp["symmetric"]:
            edges = np.triu(edges)
            edges = edges | edges.T
        raw = edges * rng.uniform(-1.0, 1.0, (n, n))
    else:
        raise ValueError(f"matrix: {hp['matrix']!r}")
    return (raw + raw.T) / 2.0 if hp["symmetric"] else raw


def _spectrum(A0, symmetric):
    """The eigenvalues of A_0 and its real invariant subspaces: ``basis`` (N x N, real), whose columns span them, ``left`` the
    rows with left @ basis = I (None for a symmetric A_0: the transpose), and one group per real eigenvalue or complex pair,
    ``mu`` its eigenvalue(s) and ``cols`` its columns of ``basis`` (for a pair the real and the imaginary part of its
    eigenvector)."""
    if symmetric:
        lam, V = np.linalg.eigh(A0)
        return lam, _fix_signs(V), None, [{"mu": np.array([lam[k]]), "cols": [k]} for k in range(lam.size)]
    lam, V = np.linalg.eig(A0)
    L = np.linalg.inv(V)  # its rows are the left eigenvectors, L V = I
    cols, rows, groups = [], [], []
    for k in range(lam.size):
        if abs(lam[k].imag) < 1e-10:
            groups.append({"mu": np.array([lam[k].real]), "cols": [len(cols)]})
            cols.append(V[:, k].real)
            rows.append(L[k].real)
        elif (
            lam[k].imag > 0
        ):  # the pair once; with v = x + i y and its left row l: 2 Re l and -2 Im l are dual to x and y
            groups.append({"mu": np.array([lam[k], np.conj(lam[k])]), "cols": [len(cols), len(cols) + 1]})
            cols += [V[:, k].real, V[:, k].imag]
            rows += [2.0 * L[k].real, -2.0 * L[k].imag]
    return lam, np.column_stack(cols), np.vstack(rows), groups


def _fix_signs(V):
    """Each column's entry of largest magnitude made positive (removes the sign ambiguity of eigenvectors)."""
    V = np.array(V, float, copy=True)
    k = np.argmax(np.abs(V), axis=0)
    return V * np.sign(V[k, np.arange(V.shape[1])])[None, :]


def _pick(groups, selection, dim):
    """The groups taken in the order of ``selection`` until their dimensions add up to ``dim`` (a pair that would overshoot is
    passed over)."""
    if selection not in SELECTIONS:
        raise ValueError(f"eigvals_selection: {selection!r} (one of {SELECTIONS})")
    part, side = selection.split("_")
    key = np.array([(g["mu"][0].real if part == "real" else abs(g["mu"][0])) for g in groups])
    order = np.argsort(-key if side == "high" else key, kind="stable")
    picked, total = [], 0
    for k in order:
        d = len(groups[k]["cols"])
        if total + d <= dim:
            picked.append(groups[k])
            total += d
        if total == dim:
            return picked
    raise ValueError(f"cannot pick eigenvalues spanning exactly {dim} dimensions")


def _preshape(A0, basis, left, groups, spec):
    """Algorithm 1 of the preshaping construction: A = A_0 + X (B - Y A_0 X) Y on the real invariant subspace X of the
    eigenvalues picked (Y its left basis, Y X = I), B the real canonical form of the new eigenvalues. The columns X stay a basis
    of A's invariant subspace, now of the new eigenvalues. Returns A, the groups of A (the picked ones replaced by the new
    eigenvalues on the same columns) and the eigenvalues replaced."""
    blocks, mus = [], []
    for e in spec["eigenvalues"]:
        if isinstance(e, dict):
            theta = np.pi * float(e["angle_over_pi"])
            m = float(e["modulus"])
            blocks.append(np.array([[m * np.cos(theta), m * np.sin(theta)], [-(m * np.sin(theta)), m * np.cos(theta)]]))
            mus.append(np.array([m * np.exp(1j * theta), m * np.exp(-1j * theta)]))
        else:
            blocks.append(np.array([[float(e)]]))
            mus.append(np.array([float(e)]))
    dim = sum(b.shape[0] for b in blocks)
    picked = _pick(groups, spec["eigvals_selection"], dim)
    cols = [k for g in picked for k in g["cols"]]
    X = basis[:, cols]
    Y = X.T if left is None else left[cols, :]
    B = np.zeros((dim, dim))
    k = 0
    for blk in blocks:
        B[k : k + blk.shape[0], k : k + blk.shape[0]] = blk
        k += blk.shape[0]
    A = A0 + X @ (B - Y @ A0 @ X) @ Y
    new, k = [], 0
    for blk, mu in zip(blocks, mus):
        new.append({"mu": mu, "cols": cols[k : k + blk.shape[0]]})
        k += blk.shape[0]
    taken = [any(g is p for p in picked) for g in groups]
    first = taken.index(True)
    kept = [g for g, t in zip(groups, taken) if not t]
    replaced = [[float(m.real), float(m.imag)] for g in picked for m in g["mu"]]
    return A, kept[:first] + new + kept[first:], replaced
