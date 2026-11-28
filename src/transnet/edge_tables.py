"""Shared edge-table schema for airline, rail, and freight networks.

Every domain builder writes raw columns in its own units:
    origin, destination, capacity, load, cost, delay, available
and then calls ``normalize_edge_table`` so the student sees the same feature
semantics in every network:
    load_ratio = load / capacity                     (0..1)
    remaining_capacity_ratio = 1 - load_ratio
    normalized_cost  = cost  / median OD shortest-path cost
    normalized_delay = delay / median OD shortest-path cost
Scaling by the typical trip makes one full trip cost about 1 in every network.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

RAW_COLUMNS = ("origin", "destination", "capacity", "load", "cost", "delay", "available")


def typical_trip_cost(edges: pd.DataFrame, sample_sources: int = 100, seed: int = 0) -> float:
    graph = nx.DiGraph()
    for row in edges.itertuples():
        if not graph.has_edge(row.origin, row.destination) or row.cost < graph[row.origin][row.destination]["cost"]:
            graph.add_edge(row.origin, row.destination, cost=float(row.cost))
    nodes = list(graph)
    sources = np.random.default_rng(seed).choice(nodes, size=min(sample_sources, len(nodes)), replace=False)
    lengths = [length for source in sources for target, length in nx.single_source_dijkstra_path_length(graph, source, weight="cost").items() if target != source]
    return float(np.median(lengths)) if lengths else 1.0


def normalize_edge_table(edges: pd.DataFrame) -> pd.DataFrame:
    missing = set(RAW_COLUMNS) - set(edges.columns)
    if missing:
        raise ValueError(f"Edge table is missing raw columns: {sorted(missing)}")
    edges = edges.copy()
    edges["origin"], edges["destination"] = edges.origin.astype(str), edges.destination.astype(str)
    edges = edges[(edges.origin != edges.destination) & (edges.capacity > 0)].reset_index(drop=True)
    scale = typical_trip_cost(edges)
    edges["load_ratio"] = (edges.load / edges.capacity).clip(0, 1)
    edges["remaining_capacity_ratio"] = 1 - edges.load_ratio
    edges["normalized_cost"] = edges.cost / scale
    edges["normalized_delay"] = edges.delay.clip(lower=0) / scale
    edges["available"] = edges.available.astype(bool)
    return edges
