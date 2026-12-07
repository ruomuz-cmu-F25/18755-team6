"""Shared, domain-neutral interface for local transportation decisions."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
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
            np.clip(self.remaining_capacity_ratio, 0, 1),
            np.clip(self.load_ratio, 0, 1),
            max(0.0, self.normalized_delay),
            max(0.0, self.normalized_cost),
            float(self.available),
            np.clip(self.destination_progress, -1, 1),
        ], dtype=float)


@dataclass(frozen=True)
class LocalObservation:
    current_node: str
    destination_node: str
    local_edges: tuple[LocalEdge, ...]
    observation_radius: int = 1
    masked_feature_indices: tuple[int, ...] = ()
    second_hop_edges: tuple[LocalEdge, ...] = ()

    @staticmethod
    def _matrix(edges):
        # Same six normalized values as LocalEdge.features(), normalized in
        # one NumPy operation instead of thousands of scalar np.clip calls.
        values = np.array([(e.remaining_capacity_ratio, e.load_ratio,
            e.normalized_delay, e.normalized_cost, float(e.available), e.destination_progress)
            for e in edges], dtype=float).reshape(-1, 6)
        values[:, :2] = np.clip(values[:, :2], 0., 1.)
        values[:, 2:4] = np.fmax(values[:, 2:4], 0.)
        values[:, 5] = np.clip(values[:, 5], -1., 1.)
        values.setflags(write=False)
        return values

    @cached_property
    def local_feature_matrix(self):
        return self._matrix(self.local_edges)

    @cached_property
    def second_hop_feature_matrix(self):
        return self._matrix(self.second_hop_edges)

    @cached_property
    def neighborhood_context(self):
        first = self.local_feature_matrix
        second = self.second_hop_feature_matrix
        first = first if len(first) else np.zeros((1, 6))
        second = second if len(second) else np.zeros((1, 6))
        result = np.concatenate((first.mean(0), first.max(0), second.mean(0), second.max(0)))
        result.setflags(write=False)
        return result

    def with_feature_mask(self, feature_indices: tuple[int, ...]) -> "LocalObservation":
        """Return a controlled partial-information view without changing actions."""
        def mask_edges(edges, matrix):
            values = matrix.copy()
            values[:, list(feature_indices)] = 0.
            return tuple(LocalEdge(edge.edge_id, edge.destination, *row[:4], bool(row[4]), row[5], edge.action_kind)
                         for edge, row in zip(edges, values))
        return LocalObservation(
            self.current_node, self.destination_node,
            mask_edges(self.local_edges, self.local_feature_matrix),
            self.observation_radius, feature_indices,
            mask_edges(self.second_hop_edges, self.second_hop_feature_matrix),
        )


class TransportationDomain(Protocol):
    """Common environment contract for airline, rail, and freight adapters."""

    def reset(self, seed: int | None = None) -> LocalObservation: ...
    def current_observation(self) -> LocalObservation: ...
    def available_actions(self) -> tuple[str, ...]: ...
    def step(self, action: str | None) -> tuple[LocalObservation | None, float, bool, dict[str, float]]: ...
    def apply_disruption(self, seed: int, failure_type: str, intensity: float) -> None: ...


def normalize_capacity(remaining: float, total: float) -> float:
    return 0.0 if total <= 0 else float(np.clip(remaining / total, 0, 1))
