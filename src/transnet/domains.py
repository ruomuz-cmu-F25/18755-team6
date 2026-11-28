"""Shared, domain-neutral interface for local transportation decisions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .decision_contract import ActionKind


@dataclass(frozen=True)
class LocalEdge:
    """Normalized 1-hop edge information available to a local student."""

    edge_id: str
    destination: str
    remaining_capacity_ratio: float
    load_ratio: float
    normalized_delay: float
    normalized_cost: float
    available: bool
    destination_progress: float = 0.0
    action_kind: ActionKind = ActionKind.NEXT_HOP

    def features(self) -> np.ndarray:
        return np.array([
            min(max(self.remaining_capacity_ratio, 0.0), 1.0),
            min(max(self.load_ratio, 0.0), 1.0),
            max(0.0, self.normalized_delay),
            max(0.0, self.normalized_cost),
            float(self.available),
            min(max(self.destination_progress, -1.0), 1.0),
        ], dtype=float)


@dataclass(frozen=True)
class LocalObservation:
    current_node: str
    destination_node: str
    local_edges: tuple[LocalEdge, ...]
    observation_radius: int = 1
    masked_feature_indices: tuple[int, ...] = ()
    second_hop_edges: tuple[LocalEdge, ...] = ()

    def with_feature_mask(self, feature_indices: tuple[int, ...]) -> "LocalObservation":
        """Return a controlled partial-information view without changing actions."""
        def mask(edges: tuple[LocalEdge, ...]) -> tuple[LocalEdge, ...]:
            masked = []
            for edge in edges:
                values = edge.features()
                values[list(feature_indices)] = 0.0
                masked.append(LocalEdge(edge.edge_id, edge.destination, *values[:4], bool(values[4]), values[5], edge.action_kind))
            return tuple(masked)
        return LocalObservation(self.current_node, self.destination_node, mask(self.local_edges), self.observation_radius, feature_indices, mask(self.second_hop_edges))


class TransportationDomain(Protocol):
    """Common environment contract for airline, rail, and freight adapters."""

    def reset(self, seed: int | None = None) -> LocalObservation: ...
    def current_observation(self) -> LocalObservation: ...
    def available_actions(self) -> tuple[str, ...]: ...
    def step(self, action: str | None) -> tuple[LocalObservation | None, float, bool, dict[str, float]]: ...
    def apply_disruption(self, seed: int, failure_type: str, intensity: float) -> None: ...


def normalize_capacity(remaining: float, total: float) -> float:
    return 0.0 if total <= 0 else float(np.clip(remaining / total, 0, 1))
