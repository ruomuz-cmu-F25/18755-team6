"""Milestone repair strategies: restore failed airports randomly or by centrality priority."""
from __future__ import annotations

import math

import networkx as nx
import numpy as np


def restore_nodes(
    baseline: nx.DiGraph,
    disrupted: nx.DiGraph,
    removed_nodes: list[str],
    strategy: str,
    seed: int,
    fraction: float = 0.5,
) -> nx.DiGraph:
    """Restore a fixed fraction of failed airports and their baseline routes."""
    if strategy not in {"random", "centrality"}:
        raise ValueError("strategy must be 'random' or 'centrality'.")
    restore_count = min(len(removed_nodes), math.ceil(len(removed_nodes) * fraction))
    if strategy == "random":
        rng = np.random.default_rng(seed)
        selected = rng.choice(removed_nodes, size=restore_count, replace=False).tolist()
    else:
        scores = nx.betweenness_centrality(baseline, normalized=True)
        selected = sorted(removed_nodes, key=scores.get, reverse=True)[:restore_count]

    recovered = disrupted.copy()
    recovered.add_nodes_from((node, baseline.nodes[node]) for node in selected)
    for source, destination, attributes in baseline.edges(data=True):
        if source in recovered and destination in recovered:
            recovered.add_edge(source, destination, **attributes)
    return recovered
