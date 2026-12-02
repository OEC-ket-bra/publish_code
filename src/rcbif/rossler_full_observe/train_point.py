"""Fig. 2, the training-point models: the readout fitted on the target's record at one (a, c) (:func:`train`; the record is
:meth:`rcbif.rossler_full_observe.setup.Setup.record`), and the three training-point models at the vertices of a triangle with
their barycentric mixture (:class:`Triangle`).
"""

from __future__ import annotations

import numpy as np

from rcbif.classify import reach_of
from rcbif.closed_loop import CloopMix
from rcbif.multistart import even_rows
from rcbif.rossler_full_observe.setup import Setup
from rcbif.run_reservoir import drive, fit


def train(setup: Setup, res, u):
    """One readout from a record: teacher forcing from the zero state, the first ``warm`` rows wash it out, the next ``rows``
    (state, next sample) pairs are fitted by least squares. Returns W_out, the fit's NRMSE, the reservoir states of every row after
    the warm-up (training and check), the record's rows they predict, and what the least-squares solve kept
    (:func:`rcbif.run_reservoir.fit`)."""
    w, n = setup.warm, setup.rows
    S = drive(res, u)[w:-1]
    T = u[w:]  # S[k] has seen u_0 .. u_{w+k-1} and predicts u_{w+k}
    w_out, nrmse, _, _, info = fit([(S[:n], T[:n])], setup.ridge, setup.rcond)
    return w_out, nrmse, S, T, info


class Triangle:
    """The three training-point models at the vertices (a_k, c_k) of a triangle of the plane (``vertices``) and their barycentric
    mixture s' = sum_k w_k(a, c) tanh((A + W_in W_k) s + b), sum_k w_k = 1, w_k = 1 at vertex k. The reservoir ``res`` (A, the
    input layer W_in, b) is shared; each model has its own readout W_k, fitted on the target's record at its vertex (:func:`train`).

    Kept for the runs: ``records`` (the target's record at each vertex, from which records.csv is written), ``W`` (the three
    readouts), ``T`` (the training rows of the three records, stacked: the data whose bounding box the continuation stays in),
    ``reach`` (the largest of the three records' reaches over their training
    rows), ``vertex_rows`` (each vertex's fit, reach and what its least-squares solve kept) and ``starts`` (the rollout starts of
    every prediction point: ``starts_per_vertex`` reservoir states from each vertex, evenly spread over its training states)."""

    def __init__(self, setup: Setup, res, vertices):
        self.setup = setup
        self.res = res
        self.vertices = np.asarray(vertices, float)
        n = setup.rows
        records, W, S, T, reaches, rows = [], [], [], [], [], []
        for a, c in self.vertices:
            u = setup.record(a, c)
            if u is None:
                raise ValueError(f"the record of the vertex ({a}, {c}) leaves")
            w_out, nrmse, states, targets, info = train(setup, res, u)
            records.append(u)
            W.append(w_out)
            S.append(states[:n])
            T.append(targets[:n])
            reaches.append(reach_of(targets[:n]))
            rows.append({"a": float(a), "c": float(c), "fit": nrmse, "reach": reaches[-1], "readout": info})
        self.records = records
        self.W = W
        self.T = np.vstack(T)
        self.reach = float(max(reaches))
        self.vertex_rows = rows
        # the same number of starts from every vertex: evenly spread over each vertex's training states
        self.starts = np.vstack([even_rows(s, setup.starts_per_vertex) for s in S])
        self._M = np.array([self.vertices[:, 0], self.vertices[:, 1], np.ones(3)])

    def weights(self, a, c):
        """The barycentric weights (w_0, w_1, w_2) of (a, c): sum_k w_k (a_k, c_k, 1) = (a, c, 1)."""
        return np.linalg.solve(self._M, np.array([float(a), float(c), 1.0]))

    def loop(self, a, c):
        """The mixture at (a, c) as a closed loop (:class:`rcbif.closed_loop.CloopMix`)."""
        return CloopMix(self.res, self.W, self.weights(a, c), dt=self.setup.dt, reach=self.reach)

    def w_out(self, a, c):
        """The mixed readout W_out(a, c) = sum_k w_k(a, c) W_k."""
        w = self.weights(a, c)
        return sum(wk * Wk for wk, Wk in zip(w, self.W))

    def moving_eigs(self, a, c):
        """The eigenvalues of A + W_in W_out(a, c) that training moves, the root locus
        (:meth:`rcbif.configuration_reservoir.Reservoir.moving_eigs`): with the anchored input layer the three eigenvalues of
        R + C M (the others stay where A has them); with the random input layer every eigenvalue moves, and those outside the
        disc of A_0's eigenvalues are given, in any number, largest modulus first."""
        return self.res.moving_eigs(self.w_out(a, c))
