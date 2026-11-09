"""The experiments behind the figures, one module per group of configurations: :mod:`.lorenz_full_observe` (Fig. 1),
:mod:`.rossler_full_observe` (Fig. 2), :mod:`.lorenz_partial_observe` (Fig. 3). ``KINDS`` maps the ``kind`` of a configuration to
the function that runs it, ``run(cfg, out, workers, smoke)`` (``scripts/run.py``)."""

from rcbif.experiments import lorenz_full_observe, lorenz_partial_observe, rossler_full_observe

KINDS = {**lorenz_full_observe.KINDS, **rossler_full_observe.KINDS, **lorenz_partial_observe.KINDS}
