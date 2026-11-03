"""The reservoir (an Erdos-Renyi random matrix, or a symmetric one), its eigenstructure, and the two input layers.

Every random object is drawn from an explicit seed, so a configuration
reproduces the same reservoir and the same input layer on any machine.

Two topologies: ``"erdos_renyi"`` (the paper's main reservoir: a sparse graph
with uniform weights, a non-normal matrix with a complex spectrum) and
``"symmetric"`` (dense uniform weights symmetrised, a normal matrix with an
all-real spectrum and orthogonal eigenvectors) -- the robustness check of the
main results against the reservoir's eigenvector geometry.

Two input layers are provided:

* :func:`analytic_input_matrix` -- the paper's construction. The columns of
  W_in span an invariant subspace of the reservoir matrix spanned by a few of
  its eigenvectors (one complex pair and one real eigenvector, D' = 3). With
  this choice the closed-loop matrix W_res + eps W_in W_out has exactly D'
  eigenvalues that move with the feedback gain eps, while the other N - D'
  stay at eigenvalues of W_res ("anchored").
* :func:`random_input_matrix` -- the conventional dense random W_in, used as
  the control experiment.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Reservoir:
    """The recurrent matrix (spectral radius already applied) and its eigen-decomposition.

    ``eigenvalues`` are sorted by descending real part (ties broken by
    descending imaginary part); ``groups`` lists the indices as ``[i]`` for a
    real eigenvalue and ``[i, j]`` for a conjugate pair, in that order.
    """

    matrix: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    groups: list[list[int]]
    seed: int
    spectral_radius: float
    er_prob: float
    topology: str = "erdos_renyi"
    selected_groups: list[list[int]] = field(default_factory=list)   # filled by the analytic W_in

    @property
    def size(self) -> int:
        return self.matrix.shape[0]

    @property
    def anchored_eigenvalues(self) -> np.ndarray:
        """The eigenvalues NOT used by the analytic input layer (empty for a random W_in)."""
        used = {i for g in self.selected_groups for i in g}
        return self.eigenvalues[[i for i in range(self.size) if i not in used]]


def erdos_renyi_adjacency(n: int, p: float, seed: int) -> np.ndarray:
    """Symmetric 0/1 adjacency of G(n, p): every pair (i < j) is an edge with probability p.

    Pairs are visited in lexicographic order with Python's ``random.Random(seed)``,
    the same procedure (and therefore the same graph) as ``networkx.gnp_random_graph``.
    """
    rng = random.Random(seed)
    adjacency = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                adjacency[i, j] = adjacency[j, i] = 1.0
    return adjacency


def conjugate_groups(eigenvalues: np.ndarray, eigenvectors: np.ndarray, atol: float = 1e-10) -> list[list[int]]:
    """Group eigenvalue indices into real singles and conjugate pairs, in sorted order."""
    groups: list[list[int]] = []
    used: set[int] = set()
    for i, value in enumerate(eigenvalues):
        if i in used:
            continue
        if abs(value.imag) <= atol:
            groups.append([i])
            used.add(i)
            continue
        for j, other in enumerate(eigenvalues):
            if j == i or j in used:
                continue
            if abs(value.real - other.real) <= atol and abs(value.imag + other.imag) <= atol:
                if not np.allclose((eigenvectors[:, i] + eigenvectors[:, j]).imag, 0.0, atol=atol):
                    raise ValueError(f"eigenvectors {i}, {j} are not a conjugate pair")
                groups.append([i, j])
                used.update((i, j))
                break
    return groups


def build_reservoir(n: int, spectral_radius: float, seed: int, er_prob: float = 0.3,
                    topology: str = "erdos_renyi") -> Reservoir:
    """The reservoir matrix, scaled to the requested spectral radius.

    ``"erdos_renyi"``: the ER graph G(n, er_prob) times uniform weights in [-1, 1].
    ``"symmetric"``: dense uniform weights W in [-1, 1], symmetrised as (W + W^T) / 2
    (``er_prob`` unused); its eigenvalues are real and its eigenvectors orthogonal
    (``numpy.linalg.eigh``), so the anchored / moving split is exactly orthogonal.
    The weights are drawn from ``numpy.random.default_rng(seed)`` in both cases.
    """
    rng = np.random.default_rng(seed)
    if topology == "erdos_renyi":
        adjacency = erdos_renyi_adjacency(n, er_prob, seed)
        weights = rng.random((n, n)) * 2.0 - 1.0
        base = adjacency * weights
    elif topology == "symmetric":
        weights = rng.random((n, n)) * 2.0 - 1.0
        base = (weights + weights.T) / 2.0
    else:
        raise ValueError(f"unknown reservoir topology {topology!r}")
    matrix = base * (spectral_radius / np.max(np.abs(np.linalg.eigvals(base))))
    if topology == "symmetric":
        real_values, real_vectors = np.linalg.eigh(matrix)
        eigenvalues, eigenvectors = real_values.astype(complex), real_vectors.astype(complex)
    else:
        eigenvalues, eigenvectors = np.linalg.eig(matrix)
    order = np.argsort(eigenvalues)[::-1]        # complex sort: by real part, then imaginary
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    return Reservoir(matrix=matrix, eigenvalues=eigenvalues, eigenvectors=eigenvectors,
                     groups=conjugate_groups(eigenvalues, eigenvectors), seed=int(seed),
                     spectral_radius=float(spectral_radius), er_prob=float(er_prob), topology=topology)


def normalize_columns(matrix: np.ndarray) -> np.ndarray:
    out = np.array(matrix, float, copy=True)
    for k in range(out.shape[1]):
        norm = np.linalg.norm(out[:, k])
        if norm > 1e-10:
            out[:, k] /= norm
    return out


def analytic_input_matrix(reservoir: Reservoir, gain: float, dim_inputs: int = 3,
                          selection: str = "low") -> np.ndarray:
    """W_in from eigenvectors of the reservoir spanning an invariant subspace of dimension D' = 3.

    With a complex spectrum (the ER reservoir): one conjugate pair and one real
    eigenvector; ``selection = "low"`` takes the pair and the real eigenvalue
    with the most negative real parts, ``"high"`` the ones with the largest.
    The pair is realified as (Re, Im) of its eigenvector. With an all-real
    spectrum (the symmetric reservoir): the three eigenvectors of the most
    negative (``"low"``) or largest (``"high"``) eigenvalues. Each column is
    normalised to unit norm and the whole matrix is scaled by ``gain`` (the
    input strength). The chosen groups are recorded on the reservoir so the
    anchored / moving split of the closed-loop spectrum can be read off later.
    """
    if dim_inputs != 3:
        raise ValueError("the analytic construction used here is D' = 3")
    if selection not in ("low", "high"):
        raise ValueError(f"unknown selection {selection!r}")
    pairs = [g for g in reservoir.groups if len(g) == 2]
    reals = [g for g in reservoir.groups if len(g) == 1]
    if pairs:                                    # one pair + one real
        if not reals:
            raise ValueError("the reservoir spectrum has no real eigenvalue")
        chosen = [pairs[-1], reals[-1]] if selection == "low" else [pairs[0], reals[0]]
        i, j = chosen[0]
        v_sum = reservoir.eigenvectors[:, i] + reservoir.eigenvectors[:, j]
        v_diff = reservoir.eigenvectors[:, i] - reservoir.eigenvectors[:, j]
        columns = [v_sum.real, v_diff.imag, reservoir.eigenvectors[:, chosen[1][0]].real]
    else:                                        # all-real spectrum: three real eigenvectors
        if len(reals) < 3:
            raise ValueError("fewer than three real eigenvalues")
        chosen = reals[-3:] if selection == "low" else reals[:3]
        columns = [reservoir.eigenvectors[:, g[0]].real for g in chosen]
    basis = normalize_columns(np.column_stack(columns))
    reservoir.selected_groups = chosen
    return gain * normalize_columns(basis)


def random_input_matrix(n: int, dim_inputs: int, seed: int, gain: float) -> np.ndarray:
    """The control: dense uniform W_in in [-1, 1] with unit-norm columns, scaled by ``gain``."""
    rng = np.random.default_rng(seed)
    return gain * normalize_columns(rng.random((n, dim_inputs)) * 2.0 - 1.0)


def constant_bias(n: int, amplitude: float) -> np.ndarray:
    return amplitude * np.ones(n)
