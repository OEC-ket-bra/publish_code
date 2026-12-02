"""The Lorenz route, the training-point model as both groups hand it to a sweep (:class:`TrainedModel`)."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class TrainedModel(NamedTuple):
    """The model of one training point: its readout ``w_out`` (W_out), the NRMSE of its fit (``fit``), the training states
    (the design rows it was fitted on), the samples they predict (the target's, at the training point) and what the
    least-squares solve kept (``readout``) -- the values :func:`rcbif.run_reservoir.fit` returns, in its order."""

    w_out: np.ndarray
    fit: float
    training_states: np.ndarray
    training_series: np.ndarray
    readout: dict
