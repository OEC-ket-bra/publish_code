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
from scipy.linalg import block_diag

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
        """The eigenvalues of A + W_in W_out that training moves."""
        if self.hp["input_layer"] == "anchoring":  # those of R + C M; the others stay where A has them
            return np.linalg.eigvals(self.R + self.C @ self.M(W_out))
        elif (
            self.hp["input_layer"] == "random"
        ):  # every one moves: those outside the disc of A_0, by decreasing modulus
            mu = np.linalg.eigvals(self.A + self.W_in @ np.asarray(W_out, float))
            disc = float(np.max(np.abs(self.lam0))) * (1.0 + 1e-6)
            mu = mu[np.abs(mu) > disc]
            return mu[np.argsort(-np.abs(mu), kind="stable")]
        else:
            raise ValueError(f"input_layer: {self.hp['input_layer']!r}")

    def spectrum_rows(self, W_outs):
        """The rows of spectrum.csv: the eigenvalues of A, flagged where training moves them (the ones the root locus follows).
        For the random input layer, which moves every eigenvalue, the eigenvalues of A + W_in W_out for each readout of
        ``W_outs`` (``model``: its place in the list), flagged outside the disc of A_0."""
        if self.hp["input_layer"] == "anchoring":
            r_eigs = np.linalg.eigvals(self.R)
            return [
                {"re": float(v.real), "im": float(v.imag), "moved_by_training": bool(np.min(np.abs(r_eigs - v)) < 1e-8)}
                for v in np.linalg.eigvals(self.A)
            ]
        elif self.hp["input_layer"] == "random":
            disc = float(np.max(np.abs(self.lam0))) * (1.0 + 1e-6)
            return [
                {"re": float(v.real), "im": float(v.imag), "moved_by_training": bool(abs(v) > disc), "model": k}
                for k, W in enumerate(W_outs)
                for v in np.linalg.eigvals(self.A + self.W_in @ np.asarray(W, float))
            ]
        else:
            raise ValueError(f"input_layer: {self.hp['input_layer']!r}")

    def save(self, fn):
        Path(fn).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(fn, A=self.A, W_in=self.W_in, b=self.b, Q=self.Q, hp=json.dumps(self.hp))


@dataclass(eq=False)
class Eigenspace:
    """One real invariant subspace of A: its eigenvalue(s) ``mu`` (one real value, or a complex pair) and its columns ``cols``
    in the basis of the spectrum (for a pair: the real and the imaginary part of its eigenvector)."""

    mu: np.ndarray
    cols: list[int]


@dataclass
class Spectrum:
    """The real invariant subspaces of A: ``basis`` (N x N, real), ``left`` the rows dual to it (left @ basis = I; None when A
    is symmetric: basis.T), and the subspaces ``spaces``."""

    basis: np.ndarray
    left: np.ndarray | None
    spaces: list[Eigenspace]


def build_reservoir(hp: dict, n_inputs: int) -> Reservoir:
    """The reservoir of the hyperparameters ``hp`` (see the module docstring) for ``n_inputs`` observed coordinates."""
    rng_matrix, rng_input = (np.random.default_rng(s) for s in np.random.SeedSequence(int(hp["seed"])).spawn(2))
    derived = {}

    # A_0, scaled to the spectral radius, with its spectrum
    A0, lam0, spectrum = scaled_matrix(hp, rng_matrix)

    # slow-spectrum preshaping
    if hp["preshaping"]:
        A, spectrum, derived["replaced_eigenvalues"] = preshape(A0, spectrum, hp["preshaping"])
    else:
        A = A0

    # the input layer
    if hp["input_layer"] == "anchoring":
        W_in, Q, derived["anchored_eigenvalues"] = anchored_input(hp, spectrum, n_inputs, rng_input)
    elif hp["input_layer"] == "random":
        W_in, Q = random_input(hp, n_inputs, rng_input)
    else:
        raise ValueError(f"input_layer: {hp['input_layer']!r}")

    b = float(hp["bias"]) * np.ones(int(hp["n"]))
    return Reservoir(A=A, W_in=W_in, b=b, Q=Q, hp={**hp, **derived}, lam0=lam0)


def scaled_matrix(hp, rng):
    """A_0 scaled to the spectral radius, its eigenvalues and its spectrum. The matrix is decomposed before it is scaled
    (scaling multiplies the eigenvalues and leaves the eigenvectors as they are)."""
    n = int(hp["n"])
    if hp["matrix"] == "random_matrix":
        raw = rng.uniform(-1.0, 1.0, (n, n))
    elif hp["matrix"] == "er":
        edges = rng.random((n, n)) < float(hp["connection_prob"])
        if hp["symmetric"]:  # the edges of the upper triangle, mirrored
            edges = np.triu(edges)
            edges = edges | edges.T
        raw = edges * rng.uniform(-1.0, 1.0, (n, n))
    else:
        raise ValueError(f"matrix: {hp['matrix']!r}")

    if hp["symmetric"]:
        raw = (raw + raw.T) / 2.0
        lam, V = np.linalg.eigh(raw)
        V = fix_signs(V)
    else:
        lam, V = np.linalg.eig(raw)

    scale = float(hp["spectral_radius"]) / float(np.max(np.abs(lam)))
    A0 = raw * scale
    lam0 = lam * scale

    if hp["symmetric"]:  # every eigenvalue real, the eigenvectors orthonormal
        spectrum = Spectrum(basis=V, left=None, spaces=[Eigenspace(np.array([lam0[k]]), [k]) for k in range(lam0.size)])
    else:
        spectrum = real_spectrum(lam0, V)
    return A0, lam0, spectrum


def real_spectrum(lam, V):
    """The real invariant subspaces of a non-symmetric matrix from its eigenvalues ``lam`` and eigenvectors ``V``: a real
    eigenvalue gives its eigenvector, a complex pair the real and the imaginary part of one eigenvector v = x + i y; the left
    rows come from L = V^{-1} (for a pair, 2 Re l and -2 Im l are dual to x and y)."""
    L = np.linalg.inv(V)
    columns, rows, spaces = [], [], []
    for k in range(lam.size):
        if abs(lam[k].imag) < 1e-10:
            spaces.append(Eigenspace(np.array([lam[k].real]), [len(columns)]))
            columns.append(V[:, k].real)
            rows.append(L[k].real)
        elif lam[k].imag > 0:  # each pair once
            spaces.append(Eigenspace(np.array([lam[k], np.conj(lam[k])]), [len(columns), len(columns) + 1]))
            columns += [V[:, k].real, V[:, k].imag]
            rows += [2.0 * L[k].real, -2.0 * L[k].imag]
    return Spectrum(basis=np.column_stack(columns), left=np.vstack(rows), spaces=spaces)


def fix_signs(V):
    """Each column's entry of largest magnitude made positive (removes the sign ambiguity of eigenvectors)."""
    V = np.array(V, float, copy=True)
    k = np.argmax(np.abs(V), axis=0)
    return V * np.sign(V[k, np.arange(V.shape[1])])[None, :]


def pick(spaces, selection, dim):
    """The subspaces taken in the order of ``selection`` until their dimensions add up to ``dim`` (a pair that would overshoot
    is passed over)."""
    if selection not in SELECTIONS:
        raise ValueError(f"eigvals_selection: {selection!r} (one of {SELECTIONS})")
    part, side = selection.split("_")
    if part == "real":
        key = np.array([s.mu[0].real for s in spaces])
    elif part == "modulus":
        key = np.array([abs(s.mu[0]) for s in spaces])
    if side == "high":
        order = np.argsort(-key, kind="stable")
    elif side == "low":
        order = np.argsort(key, kind="stable")
    picked, total = [], 0
    for k in order:
        d = len(spaces[k].cols)
        if total + d <= dim:
            picked.append(spaces[k])
            total += d
        if total == dim:
            return picked
    raise ValueError(f"cannot pick eigenvalues spanning exactly {dim} dimensions")


def preshape(A0, spectrum, spec):
    """Algorithm 1 of the preshaping construction: A = A_0 + X (B - Y A_0 X) Y, with X the real invariant subspace of the
    eigenvalues picked by ``spec["eigvals_selection"]``, Y its left basis (Y X = I) and B the real canonical form of the new
    eigenvalues ``spec["eigenvalues"]``. The columns X stay a basis of A's invariant subspace, now of the new eigenvalues.
    Returns A, the spectrum of A and the eigenvalues replaced."""
    blocks, mus = [], []
    for e in spec["eigenvalues"]:
        if isinstance(e, dict):  # the pair m e^{+-i theta}
            theta = np.pi * float(e["angle_over_pi"])
            m = float(e["modulus"])
            blocks.append(np.array([[m * np.cos(theta), m * np.sin(theta)], [-(m * np.sin(theta)), m * np.cos(theta)]]))
            mus.append(np.array([m * np.exp(1j * theta), m * np.exp(-1j * theta)]))
        else:  # a real eigenvalue
            blocks.append(np.array([[float(e)]]))
            mus.append(np.array([float(e)]))
    B = block_diag(*blocks)

    picked = pick(spectrum.spaces, spec["eigvals_selection"], B.shape[0])
    cols = [k for s in picked for k in s.cols]
    X = spectrum.basis[:, cols]
    Y = X.T if spectrum.left is None else spectrum.left[cols, :]
    A = A0 + X @ (B - Y @ A0 @ X) @ Y

    new, k = [], 0
    for blk, mu in zip(blocks, mus):
        new.append(Eigenspace(mu, cols[k : k + blk.shape[0]]))
        k += blk.shape[0]
    kept = [s for s in spectrum.spaces if s not in picked]
    replaced = [[float(m.real), float(m.imag)] for s in picked for m in s.mu]
    return A, Spectrum(basis=spectrum.basis, left=spectrum.left, spaces=kept + new), replaced


def anchored_input(hp, spectrum, n_inputs, rng):
    """Anchoring: W_in in the real invariant subspace of the eigenvalues picked by ``eigvals_selection`` (of dimension
    ``subspace_dim``), each column of norm ``input_scale``. Returns W_in, the orthonormal basis Q of the subspace and the
    eigenvalues picked."""
    spaces = pick(spectrum.spaces, hp["eigvals_selection"], int(hp["subspace_dim"]))
    Q = spectrum.basis[:, [k for s in spaces for k in s.cols]]
    if not hp["symmetric"]:  # the real and imaginary parts of eigenvectors are not orthonormal
        Q = np.linalg.qr(Q)[0]

    if hp["input_coefficients"] == "identity":  # one basis vector per input
        if n_inputs != Q.shape[1]:
            raise ValueError("input_coefficients 'identity' needs as many inputs as subspace_dim")
        W_in = float(hp["input_scale"]) * Q
    elif hp["input_coefficients"] == "gaussian":
        W = Q @ rng.standard_normal((Q.shape[1], n_inputs))
        W_in = float(hp["input_scale"]) * W / np.linalg.norm(W, axis=0, keepdims=True)
    else:
        raise ValueError(f"input_coefficients: {hp['input_coefficients']!r}")
    return W_in, Q, [[float(m.real), float(m.imag)] for s in spaces for m in s.mu]


def random_input(hp, n_inputs, rng):
    """The random input layer: entries uniform in [-1, 1], each column of norm ``input_scale``. Returns W_in and an
    orthonormal basis Q of its columns (not invariant under A)."""
    W = rng.uniform(-1.0, 1.0, (int(hp["n"]), n_inputs))
    W_in = float(hp["input_scale"]) * W / np.linalg.norm(W, axis=0, keepdims=True)
    return W_in, np.linalg.qr(W_in)[0]
