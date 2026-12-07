"""Structural resilience metrics for the milestone airline analysis.

All functions take a networkx.DiGraph; fractions use the graph passed in.
"""
from __future__ import annotations

from itertools import islice

import networkx as nx
import numpy as np


def largest_weak_component_fraction(graph: nx.DiGraph) -> float:
    """Size of the largest weakly connected component divided by the current node count."""
    if not graph:
        return 0.0
    largest = max(nx.weakly_connected_components(graph), key=len)
    return len(largest) / graph.number_of_nodes()


def global_efficiency_approximation(graph: nx.DiGraph) -> float:
    """Return unweighted global efficiency on the undirected graph projection."""
    if graph.number_of_nodes() < 2:
        return 0.0
    return nx.global_efficiency(graph.to_undirected())


def frequency_fraction(graph: nx.DiGraph, baseline_frequency: float) -> float:
    """Share of baseline total route frequency still carried by surviving edges."""
    if baseline_frequency == 0:
        return 0.0
    return sum(data.get("frequency", 0.0) for _, _, data in graph.edges(data=True)) / baseline_frequency


def sample_od_pairs(graph: nx.DiGraph, sample_size: int, seed: int) -> list[tuple[str, str]]:
    """Sample distinct ordered (origin, destination) pairs without replacement, reproducibly by seed."""
    candidates = [(source, target) for source in graph for target in graph if source != target]
    if not candidates:
        return []
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(candidates), size=min(sample_size, len(candidates)), replace=False)
    return [candidates[index] for index in selected]


def reachability_fraction(graph: nx.DiGraph, od_pairs: list[tuple[str, str]]) -> float:
    """Share of od_pairs with a directed path; a removed endpoint counts as unreachable."""
    if not od_pairs:
        return 0.0
    reachable = 0
    for source, target in od_pairs:
        if source in graph and target in graph and nx.has_path(graph, source, target):
            reachable += 1
    return reachable / len(od_pairs)


def evaluate_graph(graph: nx.DiGraph, baseline_frequency: float, od_pairs: list[tuple[str, str]]) -> dict[str, float]:
    """Return node/edge counts, LWCC fraction, efficiency, frequency share and OD reachability."""
    return {
        "nodes_remaining": graph.number_of_nodes(),
        "edges_remaining": graph.number_of_edges(),
        "largest_weak_component_fraction": largest_weak_component_fraction(graph),
        "global_efficiency": global_efficiency_approximation(graph),
        "frequency_fraction": frequency_fraction(graph, baseline_frequency),
        "reachability_fraction": reachability_fraction(graph, od_pairs),
    }


def airport_importance(graph: nx.DiGraph) -> list[dict[str, float | str]]:
    """Rank airports by betweenness, degree and flight frequency."""
    betweenness = nx.betweenness_centrality(graph, normalized=True)
    pagerank = nx.pagerank(graph, weight="frequency")
    rows = []
    for airport in graph:
        rows.append({
            "airport": airport,
            "betweenness": betweenness[airport],
            "pagerank": pagerank[airport],
            "in_traffic": float(graph.in_degree(airport, weight="frequency")),
            "out_traffic": float(graph.out_degree(airport, weight="frequency")),
        })
    return sorted(rows, key=lambda row: row["betweenness"], reverse=True)
