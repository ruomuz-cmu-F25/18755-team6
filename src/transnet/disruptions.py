"""Milestone node-removal disruptions (random or betweenness-targeted) for the airline graph."""
from __future__ import annotations

import math

import networkx as nx
import numpy as np


def removal_count(eligible_count: int, intensity: float) -> int:
    """Number of nodes to remove: ceil(eligible * intensity), at least 1; intensity must be in [0, 1)."""
    if not 0 <= intensity < 1:
        raise ValueError("Disruption intensity must be in [0, 1).")
    return min(eligible_count, max(1, math.ceil(eligible_count * intensity)))


def random_node_removal(graph: nx.DiGraph, intensity: float, seed: int) -> tuple[nx.DiGraph, list[str]]:
    """Remove a seeded uniform random sample of nodes; return (disrupted copy, removed nodes)."""
    count = removal_count(graph.number_of_nodes(), intensity)
    rng = np.random.default_rng(seed)
    removed = rng.choice(list(graph.nodes), size=count, replace=False).tolist()
    disrupted = graph.copy()
    disrupted.remove_nodes_from(removed)
    return disrupted, removed


def targeted_node_removal(graph: nx.DiGraph, intensity: float, ranking: list[str] | None = None) -> tuple[nx.DiGraph, list[str]]:
    """Remove the top-ranked nodes (betweenness on the given graph unless a ranking is passed)."""
    count = removal_count(graph.number_of_nodes(), intensity)
    if ranking is None:
        scores = nx.betweenness_centrality(graph, normalized=True)
        ranking = sorted(scores, key=scores.get, reverse=True)
    removed = ranking[:count]
    disrupted = graph.copy()
    disrupted.remove_nodes_from(removed)
    return disrupted, removed
