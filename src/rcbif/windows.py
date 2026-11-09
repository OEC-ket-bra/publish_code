"""Measurement budgets of a rollout (map steps): the window every sweep reads an orbit with."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Windows:
    """Measurement budgets in map steps (matched between systems in Lyapunov times)."""

    rollout_steps: int
    rollout_transient: int
    le_steps: int
    max_extensions: int = 3  # further rollout windows an orbit is followed for while its tail cannot be read

    @staticmethod
    def from_config(cfg: dict) -> "Windows":
        return Windows(
            rollout_steps=int(cfg["rollout_steps"]),
            rollout_transient=int(cfg["rollout_transient"]),
            le_steps=int(cfg["le_steps"]),
            max_extensions=int(cfg.get("max_extensions", 3)),
        )
