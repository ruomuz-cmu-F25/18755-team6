"""Shared network environment for airline routes, rail, and freight edge tables.

An episode routes a sequence of requests (origin, destination) through one
disrupted network.  The local student sees only outgoing edges (and optionally
the edges one hop further), while the teacher plans on the full, current state.

Dynamics modelled on top of the real edge table:
- capacity: each traversal adds ``flow_per_request / relative_capacity`` load;
  an edge at load >= 1 is full and cannot be used;
- congestion: effective delay = delay + cost * 0.15 * load**4 (BPR form);
- changing conditions: with ``dynamic_rate`` per step, one available edge fails,
  one failed edge recovers, and loads receive a small random shock;
- delayed information: the student observes the network as it was
  ``info_delay`` steps ago; choosing an edge that has since failed or filled
  wastes the step (penalty -0.1).
"""
from __future__ import annotations

from collections import deque

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .domains import LocalEdge, LocalObservation

NORMALIZED_COLUMNS = ("origin", "destination", "remaining_capacity_ratio", "load_ratio", "normalized_delay", "normalized_cost", "available")
MAX_SECOND_HOP = 128  # ponytail: truncate 2-hop view at hubs, per-candidate aggregation if radius-2 matters more


class StaticFlowDomain:
    def __init__(
        self,
        edges: pd.DataFrame,
        origin: str,
        destination: str,
        requests: list[tuple[str, str]] | None = None,
        *,
        flow_per_request: float = 0.0,
        dynamic_rate: float = 0.0,
        info_delay: int = 0,
        observation_radius: int = 1,
        feature_mask: tuple[int, ...] = (),
        max_steps_per_request: int = 64,
        seed: int = 0,
    ) -> None:
        missing = set(NORMALIZED_COLUMNS) - set(edges.columns)
        if missing:
            raise ValueError(f"Edge table is missing required columns: {sorted(missing)}")
        self.base_edges = edges.reset_index(drop=True).copy()
        self.src = self.base_edges.origin.astype(str).to_numpy()
        self.dst = self.base_edges.destination.astype(str).to_numpy()
        self.cost = self.base_edges.normalized_cost.to_numpy(float)
        self.base_delay = self.base_edges.normalized_delay.to_numpy(float)
        self.base_load = self.base_edges.load_ratio.to_numpy(float)
        self.base_available = self.base_edges.available.to_numpy(bool)
        relative = self.base_edges.capacity / self.base_edges.capacity.median() if "capacity" in self.base_edges else pd.Series(1.0, index=self.base_edges.index)
        self.load_step = flow_per_request / relative.clip(0.1, 10).to_numpy(float)
        self.dynamic_rate, self.info_delay = dynamic_rate, info_delay
        self.observation_radius, self.feature_mask = observation_radius, tuple(feature_mask)
        self.max_steps = max_steps_per_request
        self.rng = np.random.default_rng(seed)
        self.nodes = sorted(set(self.src) | set(self.dst))
        self.node_index = {node: index for index, node in enumerate(self.nodes)}
        self.src_index = np.array([self.node_index[node] for node in self.src])
        self.dst_index = np.array([self.node_index[node] for node in self.dst])
        self.out: dict[str, np.ndarray] = {node: np.flatnonzero(self.src == node) for node in self.nodes}
        self._base_graph = nx.from_pandas_edgelist(self.base_edges, source="origin", target="destination", create_using=nx.DiGraph).reverse(copy=False)
        self._hops: dict[str, dict[str, int]] = {}
        self.requests = list(requests) if requests else [(str(origin), str(destination))]
        self.reset()

    # ------------------------------------------------------------------ state
    @property
    def edges(self) -> pd.DataFrame:
        frame = self.base_edges.copy()
        frame["available"], frame["load_ratio"] = self.available, self.load
        frame["remaining_capacity_ratio"], frame["normalized_delay"] = 1 - self.load, self.effective_delay()
        return frame

    @property
    def origin(self) -> str:
        return self.requests[self.request_index][0]

    @property
    def destination(self) -> str:
        return self.requests[self.request_index][1]

    def effective_delay(self, load: np.ndarray | None = None) -> np.ndarray:
        load = self.load if load is None else load
        return self.base_delay + self.cost * 0.15 * np.clip(load, 0, 1) ** 4

    def usable(self) -> np.ndarray:
        return self.available & (self.load < 1)

    def reset(self, seed: int | None = None) -> LocalObservation:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.available = self.base_available.copy()
        self.load = self.base_load.copy()
        self.history: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=self.info_delay + 1)
        self.request_index = 0
        self.records: list[dict[str, float]] = []
        self._start_request()
        return self._observation()

    def set_requests(self, requests: list[tuple[str, str]]) -> None:
        self.requests = list(requests)

    def _start_request(self) -> None:
        self.current = self.origin
        self.visited = {self.current}
        self.visited_mask = np.zeros(len(self.nodes), dtype=bool)
        self.visited_mask[self.node_index[self.current]] = True
        self.steps = 0
        self.record = {"served": 0.0, "cost": 0.0, "delay": 0.0, "congestion": 0.0, "hops": 0.0}
        self._snapshot()

    def _snapshot(self) -> None:
        self.history.append((self.available.copy(), self.load.copy()))

    def apply_disruption(self, seed: int, failure_type: str, intensity: float) -> None:
        if not 0.0 < intensity <= 1.0:
            raise ValueError("Disruption intensity must be in (0, 1].")
        count = max(1, min(len(self.cost), round(len(self.cost) * intensity)))
        if failure_type == "random":
            indices = np.random.default_rng(seed).choice(len(self.cost), size=count, replace=False)
        elif failure_type == "targeted":
            if not hasattr(self, "_targeted_order"):
                graph = nx.from_pandas_edgelist(self.base_edges, source="origin", target="destination", create_using=nx.DiGraph)
                centrality = nx.edge_betweenness_centrality(graph, normalized=True, k=min(len(graph), 200), seed=0)
                self._targeted_order = sorted(range(len(self.cost)), key=lambda index: (-centrality.get((self.src[index], self.dst[index]), 0.0), index))
            indices = self._targeted_order[:count]
        else:
            raise ValueError("failure_type must be 'random' or 'targeted'.")
        self.available[np.asarray(indices)] = False
        self.history.clear()
        self._snapshot()

    def _tick(self) -> None:
        if self.dynamic_rate > 0:
            if self.rng.random() < self.dynamic_rate and self.available.any():
                self.available[self.rng.choice(np.flatnonzero(self.available))] = False
            if self.rng.random() < self.dynamic_rate and (~self.available).any():
                self.available[self.rng.choice(np.flatnonzero(~self.available))] = True
            self.load = np.clip(self.load + self.rng.normal(0, 0.02 * self.dynamic_rate, len(self.load)), 0, 1)
        self._snapshot()

    # ------------------------------------------------------------ interaction
    def available_actions(self) -> tuple[str, ...]:
        return tuple(str(index) for index in self._visible())

    def current_observation(self) -> LocalObservation:
        return self._observation()

    def step(self, action: str | None) -> tuple[LocalObservation | None, float, bool, dict[str, float]]:
        visible = self._visible()
        self.steps += 1
        if action is None or int(action) not in visible:
            return self._finish_request(-1.0)
        index = int(action)
        if not self.usable()[index]:
            self._tick()
            if self.steps >= self.max_steps:
                return self._finish_request(-1.0)
            return self._observation(), -0.1, False, {"served": 0.0, "request_done": 0.0, "wasted": 1.0}
        delay = float(self.effective_delay()[index])
        progress = self._progress(self.current, self.dst[index])
        self.load[index] = min(1.0, self.load[index] + self.load_step[index])
        self.current = self.dst[index]
        self.visited.add(self.current)
        self.visited_mask[self.dst_index[index]] = True
        self.record["cost"] += self.cost[index]
        self.record["delay"] += delay
        self.record["congestion"] += self.load[index]
        self.record["hops"] += 1
        if self.current == self.destination:
            self.record["served"] = 1.0
            return self._finish_request(1.0 - float(self.cost[index]))
        self._tick()
        if self.steps >= self.max_steps:
            return self._finish_request(-1.0)
        return self._observation(), -float(self.cost[index] + delay) + 0.5 * progress, False, {"served": 0.0, "request_done": 0.0, "cost": float(self.cost[index])}

    def _finish_request(self, reward: float) -> tuple[LocalObservation | None, float, bool, dict[str, float]]:
        record = dict(self.record)
        self.records.append(record)
        info = {**record, "request_done": 1.0}
        self.request_index += 1
        if self.request_index >= len(self.requests):
            self.request_index = len(self.requests) - 1
            return None, reward, True, info
        self._tick()
        self._start_request()
        return self._observation(), reward, False, info

    # --------------------------------------------------------------- teacher
    def teacher_action_values(self) -> dict[str, float]:
        """Full-information cost-to-go of each visible action (inf if it leads nowhere)."""
        target = self.node_index[self.destination]
        usable = self.usable() & (~self.visited_mask[self.dst_index] | (self.dst_index == target))
        step_cost = self.cost + self.effective_delay()
        rows, columns, weights = self.dst_index[usable], self.src_index[usable], step_cost[usable]
        order = np.argsort(weights, kind="stable")  # keep the cheapest of parallel edges
        _, first = np.unique(rows[order] * len(self.nodes) + columns[order], return_index=True)
        keep = order[first]
        graph = csr_matrix((weights[keep], (rows[keep], columns[keep])), shape=(len(self.nodes), len(self.nodes)))
        to_go = dijkstra(graph, indices=target)
        return {str(index): (float(step_cost[index] + to_go[self.dst_index[index]]) if usable[index] else np.inf) for index in self._visible()}

    def teacher_next_action(self) -> str | None:
        values = self.teacher_action_values()
        best = min(values, key=values.get, default=None)
        return best if best is not None and np.isfinite(values[best]) else None

    def teacher_action_distribution(self, temperature: float = 0.1) -> dict[str, float]:
        values = self.teacher_action_values()
        finite = {key: value for key, value in values.items() if np.isfinite(value)}
        if not finite:
            return {}
        scores = np.exp(-(np.array(list(finite.values())) - min(finite.values())) / temperature)
        return dict(zip(finite, scores / scores.sum()))

    # ----------------------------------------------------------- observation
    def _visible(self) -> np.ndarray:
        available, load = self.history[0]
        candidates = self.out.get(self.current, np.array([], dtype=int))
        keep = available[candidates] & (load[candidates] < 1) & ~self.visited_mask[self.dst_index[candidates]]
        return candidates[keep]

    def _local_edge(self, index: int, from_node: str, load: np.ndarray, delay: np.ndarray) -> LocalEdge:
        return LocalEdge(str(index), self.dst[index], 1 - load[index], load[index], float(delay[index]), float(self.cost[index]), True, self._progress(from_node, self.dst[index]))

    def _observation(self) -> LocalObservation:
        available, load = self.history[0]
        visible = self._visible()
        delay = self.effective_delay(load)
        edges = tuple(self._local_edge(index, self.current, load, delay) for index in visible)
        second: list[LocalEdge] = []
        if self.observation_radius == 2:
            for index in visible:
                head = self.dst[index]
                second.extend(self._local_edge(j, head, load, delay) for j in self.out.get(head, ()) if available[j] and load[j] < 1 and self.dst[j] != self.current)
            second = sorted(second, key=lambda edge: -edge.destination_progress)[:MAX_SECOND_HOP]
        observation = LocalObservation(self.current, self.destination, edges, self.observation_radius, (), tuple(second))
        return observation.with_feature_mask(self.feature_mask) if self.feature_mask else observation

    def _progress(self, from_node: str, to_node: str) -> float:
        hops = self._hops.get(self.destination)
        if hops is None:
            hops = self._hops[self.destination] = nx.single_source_shortest_path_length(self._base_graph, self.destination)
        before, after = hops.get(from_node), hops.get(to_node)
        if before is None or after is None:
            return 0.0
        return float((before - after) / max(before, 1))
