"""Reusable static-network environment for rail and freight adapters."""
from __future__ import annotations

import numpy as np
import pandas as pd
import networkx as nx

from .domains import LocalEdge, LocalObservation


class StaticFlowDomain:
    """Route one unit through a disrupted directed network using local state only."""

    def __init__(self, edges: pd.DataFrame, origin: str, destination: str) -> None:
        required = {"origin", "destination", "remaining_capacity_ratio", "load_ratio", "normalized_delay", "normalized_cost", "available"}
        missing = required - set(edges.columns)
        if missing:
            raise ValueError(f"Edge table is missing required columns: {sorted(missing)}")
        self.base_edges = edges.reset_index(drop=True).copy()
        self.origin = str(origin)
        self.destination = str(destination)
        self.edges = self.base_edges.copy()
        self.current = self.origin
        self.visited: set[str] = set()
        graph = nx.from_pandas_edgelist(self.base_edges, source="origin", target="destination", create_using=nx.DiGraph)
        self.distance_to_destination = nx.single_source_shortest_path_length(graph.reverse(copy=False), self.destination)

    def reset(self, seed: int | None = None) -> LocalObservation:
        """Restore the undisrupted edge table and place the unit at the origin."""
        self.edges = self.base_edges.copy()
        self.current = self.origin
        self.visited = {self.current}
        return self._observation()

    def available_actions(self) -> tuple[str, ...]:
        """Row ids of live outgoing edges to not-yet-visited nodes."""
        rows = self._available_rows()
        return tuple(str(index) for index in rows.index)

    def current_observation(self) -> LocalObservation:
        """Local observation at the current node (no state change)."""
        return self._observation()

    def step(self, action: str | None) -> tuple[LocalObservation | None, float, bool, dict[str, float]]:
        """Move along edge ``action``.

        Reward: 1 - cost on arrival; otherwise -(cost + delay) + 0.5 x progress, where
        progress is the relative drop in nominal hop distance. An invalid or missing
        action ends the episode with reward -1.
        """
        if action is None or action not in self.available_actions():
            return None, -1.0, True, {"served": 0.0, "cost": 0.0}
        row = self.edges.loc[int(action)]
        before = self.distance_to_destination.get(self.current, np.inf)
        after = self.distance_to_destination.get(str(row.destination), np.inf)
        progress = 0.0 if not np.isfinite(before) or not np.isfinite(after) else (before - after) / max(before, 1)
        self.current = str(row.destination)
        self.visited.add(self.current)
        if self.current == self.destination:
            return None, 1.0 - float(row.normalized_cost), True, {"served": 1.0, "cost": float(row.normalized_cost)}
        return self._observation(), -float(row.normalized_cost + row.normalized_delay) + 0.5 * float(progress), False, {"served": 0.0, "cost": float(row.normalized_cost)}

    def apply_disruption(self, seed: int, failure_type: str, intensity: float) -> None:
        """Mark a share ``intensity`` in (0, 1] of edges unavailable.

        ``random`` samples edges with the given seed; ``targeted`` removes the edges
        with the highest betweenness on the current graph (ties by row id).
        """
        if not 0.0 < intensity <= 1.0:
            raise ValueError("Disruption intensity must be in (0, 1].")
        count = max(1, min(len(self.edges), round(len(self.edges) * intensity)))
        if failure_type == "random":
            indices = self.edges.sample(count, random_state=seed).index
        elif failure_type == "targeted":
            graph = nx.from_pandas_edgelist(self.edges, source="origin", target="destination", create_using=nx.DiGraph)
            centrality = nx.edge_betweenness_centrality(graph, normalized=True)
            indices = sorted(
                self.edges.index,
                key=lambda index: (-centrality.get((self.edges.at[index, "origin"], self.edges.at[index, "destination"]), 0.0), int(index)),
            )[:count]
        else:
            raise ValueError("failure_type must be 'random' or 'targeted'.")
        self.edges.loc[indices, "available"] = False

    def _available_rows(self) -> pd.DataFrame:
        """Edge rows leaving the current node that are live and avoid loops."""
        return self.edges[(self.edges.origin.astype(str) == self.current) & self.edges.available & ~self.edges.destination.astype(str).isin(self.visited)]

    def _observation(self) -> LocalObservation:
        """Build a LocalObservation from the live candidate edges."""
        rows = self._available_rows()
        edges = tuple(
            LocalEdge(str(index), str(row.destination), float(row.remaining_capacity_ratio), float(row.load_ratio), float(row.normalized_delay), float(row.normalized_cost), bool(row.available), self._progress(str(row.destination)))
            for index, row in rows.iterrows()
        )
        return LocalObservation(self.current, self.destination, edges)

    def _progress(self, next_node: str) -> float:
        """Relative reduction in nominal hop distance when moving to ``next_node``."""
        before = self.distance_to_destination.get(self.current, np.inf)
        after = self.distance_to_destination.get(next_node, np.inf)
        if not np.isfinite(before) or not np.isfinite(after):
            return 0.0
        return float((before - after) / max(before, 1))
