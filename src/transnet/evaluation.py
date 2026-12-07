"""Separate network-resilience and policy-performance measurements."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import networkx as nx
import pandas as pd


@dataclass(frozen=True)
class NetworkResilienceMetrics:
    """Structure-only measures; each is a fraction in [0, 1]."""
    retained_edge_fraction: float
    largest_weak_component_fraction: float
    reachable_od_fraction: float


@dataclass(frozen=True)
class PolicyPerformanceMetrics:
    """Policy outcome measures; costs and delays are None when nothing was served."""
    service_rate: float
    mean_cost_when_served: float | None
    mean_delay_when_served: float | None
    recovery_ratio: float


def static_network_resilience(edges: pd.DataFrame, baseline_edge_count: int) -> NetworkResilienceMetrics:
    """Compute retained-edge share, LWCC share and all-pairs reachability.

    Denominators use every node of the original edge table, so removed or isolated
    nodes still count.
    """
    active = edges[edges.available]
    graph = nx.from_pandas_edgelist(active, source="origin", target="destination", create_using=nx.DiGraph)
    nodes = list(dict.fromkeys([*edges.origin, *edges.destination]))
    graph.add_nodes_from(nodes)
    reachable = sum(len(nx.descendants(graph, source)) for source in nodes)
    denominator = max(1, len(nodes) * (len(nodes) - 1))
    components = list(nx.weakly_connected_components(graph))
    largest = max((len(component) for component in components), default=0)
    return NetworkResilienceMetrics(len(active) / max(1, baseline_edge_count), largest / max(1, len(nodes)), reachable / denominator)


def serialise_metrics(resilience: NetworkResilienceMetrics, performance: PolicyPerformanceMetrics) -> dict[str, dict[str, float | None]]:
    """Return both metric groups as a JSON-ready nested dict."""
    return {"network_resilience": asdict(resilience), "policy_performance": asdict(performance)}
